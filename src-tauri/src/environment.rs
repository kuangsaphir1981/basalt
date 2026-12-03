//! Runtime environment preparation for the Basalt engine.
//!
//! The official Windows release archive ships ONLY the engine binaries —
//! it deliberately omits CUDA libraries and the Python environment. To actually
//! run `basalt serve` we need:
//!   1. cuBLAS 13 DLLs  (cublas64_13.dll, cublasLt64_13.dll)  — from NVIDIA redist
//!   2. nvcudart_hybrid64.dll — shipped with the NVIDIA driver (DriverStore)
//!   3. A Python `.venv` at the archive root with requirements.txt installed.
//!
//! This module checks for those pieces and can prepare them in one click.

use crate::downloader::{fetch_file_silent, FetchEvent};
use crate::engine::basalt_exe;
use crate::state::AppState;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tauri::{ipc::Channel, State};

/// Stream a file through SHA-256 and compare to the expected hex digest.
fn verify_sha256(path: &Path, expected: &str) -> Result<(), String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = format!("{:x}", hasher.finalize());
    if digest.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(format!("SHA-256 不匹配: 期望 {}, 实际 {}", expected, digest))
    }
}

/// cuBLAS Windows redistributable — CUDA 13.0.2.14, the exact version the
/// official Basalt v0.6.2 archive was built against (redistrib_13.0.1.json).
const CUBLAS_VERSION: &str = "13.0.2.14";
const CUBLAS_URL: &str = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.0.2.14-archive.zip";
const CUBLAS_SHA256: &str = "b03fd06fb14fa33e27fc441433fe74ccee9738b62c62a08d39960cb0ce9f1d14";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    /// The engine version this status refers to (empty if none installed).
    pub version: String,
    pub engine_root: String,
    pub cublas_ready: bool,
    pub hybrid_ready: bool,
    pub venv_ready: bool,
    pub all_ready: bool,
    pub missing: Vec<String>,
}

fn engine_root_for(state: &AppState, version: &str) -> Option<PathBuf> {
    let exe = basalt_exe(&state.engines_dir(), version);
    exe.parent()?.parent().map(|p| p.to_path_buf())
}

/// Find nvcudart_hybrid64.dll inside the NVIDIA DriverStore.
fn find_hybrid_dll() -> Option<PathBuf> {
    let driver_store = PathBuf::from(r"C:\Windows\System32\DriverStore\FileRepository");
    let entries = std::fs::read_dir(&driver_store).ok()?;
    // Prefer the newest (last modified) copy if several driver versions exist.
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let candidate = entry.path().join("nvcudart_hybrid64.dll");
        if candidate.is_file() {
            let modified = std::fs::metadata(&candidate)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if best.as_ref().map_or(true, |(t, _)| modified > *t) {
                best = Some((modified, candidate));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn inspect_runtime(state: &AppState) -> Result<RuntimeStatus, String> {
    // Find the newest installed engine version.
    let engines_dir = state.engines_dir();
    let mut versions: Vec<String> = match std::fs::read_dir(&engines_dir) {
        Ok(entries) => entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with('v') && e.path().join("bin").join("basalt.exe").is_file() {
                    Some(name.trim_start_matches('v').to_string())
                } else {
                    None
                }
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    versions.sort_by(|a, b| b.cmp(a));
    let version = versions.first().cloned().unwrap_or_default();
    if version.is_empty() {
        return Ok(RuntimeStatus {
            version: String::new(),
            engine_root: String::new(),
            cublas_ready: false,
            hybrid_ready: false,
            venv_ready: false,
            all_ready: false,
            missing: vec!["尚未安装引擎".to_string()],
        });
    }

    let root = engine_root_for(state, &version).ok_or_else(|| "无法定位引擎目录".to_string())?;
    let bin = root.join("bin");
    let cublas_ready =
        bin.join("cublas64_13.dll").is_file() && bin.join("cublasLt64_13.dll").is_file();
    let hybrid_ready = bin.join("nvcudart_hybrid64.dll").is_file();
    let venv_ready = root.join(".venv").join("Scripts").join("python.exe").is_file();

    let mut missing = Vec::new();
    if !cublas_ready {
        missing.push("CUDA cuBLAS 运行库 (cublas64_13.dll / cublasLt64_13.dll)".to_string());
    }
    if !hybrid_ready {
        missing.push("CUDA 混合运行时 (nvcudart_hybrid64.dll)".to_string());
    }
    if !venv_ready {
        missing.push("Python 虚拟环境 (.venv)".to_string());
    }

    Ok(RuntimeStatus {
        version,
        engine_root: root.to_string_lossy().to_string(),
        cublas_ready,
        hybrid_ready,
        venv_ready,
        all_ready: missing.is_empty(),
        missing,
    })
}

/// Inspect the runtime dependencies of an installed engine.
#[tauri::command]
pub async fn check_runtime(state: State<'_, AppState>) -> Result<RuntimeStatus, String> {
    inspect_runtime(&state)
}

/// Copy hybrid runtime DLL from the NVIDIA DriverStore into the engine bin dir.
fn stage_hybrid_dll(root: &Path, on_event: &Channel<FetchEvent>) -> Result<(), String> {
    let target = root.join("bin").join("nvcudart_hybrid64.dll");
    if target.is_file() {
        return Ok(());
    }
    let _ = on_event.send(FetchEvent::Log {
        line: "从 NVIDIA 驱动目录复制 nvcudart_hybrid64.dll ...".to_string(),
    });
    let src = find_hybrid_dll().ok_or_else(|| {
        "未找到 nvcudart_hybrid64.dll，请确认已安装 NVIDIA R580+ 驱动".to_string()
    })?;
    std::fs::copy(&src, &target).map_err(|e| format!("复制混合运行时失败: {}", e))?;
    let _ = on_event.send(FetchEvent::Log {
        line: "混合运行时已就绪".to_string(),
    });
    Ok(())
}

/// Download and extract cuBLAS 13 DLLs into the engine bin dir.
async fn stage_cublas(
    state: &AppState,
    root: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<(), String> {
    let bin = root.join("bin");
    if bin.join("cublas64_13.dll").is_file() && bin.join("cublasLt64_13.dll").is_file() {
        return Ok(());
    }
    let _ = on_event.send(FetchEvent::Log {
        line: "正在下载 NVIDIA cuBLAS 13 运行库（约 385 MB）...".to_string(),
    });

    let cache_dir = state.data_dir.join("cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| e.to_string())?;
    let zip_path = cache_dir.join(format!(
        "cublas-windows-x86_64-{}-archive.zip",
        CUBLAS_VERSION
    ));

    // Use the shared resumable downloader (aria2, 16 connections, progress events).
    fetch_file_silent(state, CUBLAS_URL, &zip_path, on_event).await?;

    // Verify integrity against NVIDIA's published SHA-256.
    let _ = on_event.send(FetchEvent::Log {
        line: "校验 cuBLAS 压缩包完整性 ...".to_string(),
    });
    if let Err(e) = verify_sha256(&zip_path, CUBLAS_SHA256) {
        let _ = std::fs::remove_file(&zip_path);
        return Err(format!("cuBLAS 校验失败（已删除损坏文件，请重试）: {}", e));
    }

    let _ = on_event.send(FetchEvent::Log {
        line: "cuBLAS 下载完成，正在解压 DLL ...".to_string(),
    });

    let file = std::fs::File::open(&zip_path).map_err(|e| e.to_string())?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("无法打开 cuBLAS 压缩包: {}", e))?;
    let mut extracted = 0;
    for i in 0..archive.len() {
        let mut item = archive.by_index(i).map_err(|e| e.to_string())?;
        let name = match item.enclosed_name().map(|p| p.to_path_buf()) {
            Some(n) => n,
            None => continue,
        };
        let file_name = match name.file_name().and_then(|n| n.to_str()) {
            Some(n) => n,
            None => continue,
        };
        // We only need the two runtime DLLs.
        if !file_name.eq_ignore_ascii_case("cublas64_13.dll")
            && !file_name.eq_ignore_ascii_case("cublasLt64_13.dll")
        {
            continue;
        }
        let out = bin.join(file_name);
        let mut out_file = std::fs::File::create(&out).map_err(|e| e.to_string())?;
        std::io::copy(&mut item, &mut out_file).map_err(|e| e.to_string())?;
        extracted += 1;
        let _ = on_event.send(FetchEvent::Log {
            line: format!("已解压 {}", file_name),
        });
    }
    if extracted < 2 {
        return Err(format!(
            "cuBLAS 压缩包中只找到 {} 个目标 DLL，预期 2 个",
            extracted
        ));
    }
    Ok(())
}

/// Run a command and stream its combined output to the progress channel.
fn run_command_streaming(
    program: &str,
    args: &[&str],
    cwd: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<(), String> {
    use std::io::BufRead;
    let mut command = std::process::Command::new(program);
    crate::process_util::no_window(&mut command);
    let mut child = command
        .args(args)
        .current_dir(cwd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("无法启动 {}: {}", program, e))?;

    let out = child.stdout.take();
    let err = child.stderr.take();
    if let Some(out) = out {
        for line in std::io::BufReader::new(out).lines().flatten() {
            if !line.trim().is_empty() {
                let _ = on_event.send(FetchEvent::Log { line });
            }
        }
    }
    if let Some(err) = err {
        for line in std::io::BufReader::new(err).lines().flatten() {
            if !line.trim().is_empty() {
                let _ = on_event.send(FetchEvent::Log { line });
            }
        }
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("{} 执行失败，退出码 {}", program, status));
    }
    Ok(())
}

/// Find a usable Python launcher (`py -3` preferred on Windows).
fn python_launcher() -> Option<(&'static str, Vec<&'static str>)> {
    let mut py = std::process::Command::new("py");
    crate::process_util::no_window(&mut py);
    if let Ok(output) = py
        .args(["-3", "--version"])
        .output()
    {
        if output.status.success() {
            return Some(("py", vec!["-3"]));
        }
    }
    let mut python = std::process::Command::new("python");
    crate::process_util::no_window(&mut python);
    if let Ok(output) = python
        .arg("--version")
        .output()
    {
        if output.status.success() {
            return Some(("python", vec![]));
        }
    }
    None
}

/// Create the engine's `.venv` and install requirements.txt.
fn stage_venv(root: &Path, on_event: &Channel<FetchEvent>) -> Result<(), String> {
    let venv_python = root.join(".venv").join("Scripts").join("python.exe");
    if venv_python.is_file() {
        return Ok(());
    }
    let (py, py_args) = python_launcher().ok_or_else(|| "未找到 Python 3.10+".to_string())?;

    let _ = on_event.send(FetchEvent::Log {
        line: "正在创建 Python 虚拟环境 (.venv) ...".to_string(),
    });
    let mut create_args: Vec<String> = py_args.iter().map(|s| s.to_string()).collect();
    create_args.extend(["-m".to_string(), "venv".to_string(), ".venv".to_string()]);
    let create_refs: Vec<&str> = create_args.iter().map(|s| s.as_str()).collect();
    run_command_streaming(py, &create_refs, root, on_event)?;

    let _ = on_event.send(FetchEvent::Log {
        line: "正在安装 Python 依赖 (requirements.txt) ...".to_string(),
    });
    let pip = venv_python.to_string_lossy().to_string();
    let pip_args = ["-m", "pip", "install", "-r", "requirements.txt"];
    run_command_streaming(&pip, &pip_args, root, on_event)?;

    let _ = on_event.send(FetchEvent::Log {
        line: "Python 环境已就绪".to_string(),
    });
    Ok(())
}

/// One-click environment preparation. Downloads cuBLAS, stages the hybrid
/// runtime and creates the Python venv. Blocking Python/pip work runs in
/// spawn_blocking so the UI stays responsive.
#[tauri::command]
pub async fn prepare_runtime(
    state: State<'_, AppState>,
    on_event: Channel<FetchEvent>,
) -> Result<RuntimeStatus, String> {
    let status = inspect_runtime(&state)?;
    if status.version.is_empty() {
        return Err("尚未安装引擎，请先下载 Basalt 引擎包".to_string());
    }
    let root = engine_root_for(&state, &status.version)
        .ok_or_else(|| "无法定位引擎目录".to_string())?;

    // Hybrid DLL is a local copy (fast) — do it inline.
    stage_hybrid_dll(&root, &on_event)?;

    // cuBLAS download is async (shared resumable downloader with progress).
    stage_cublas(&state, &root, &on_event).await?;

    // venv creation runs blocking Python/pip commands off the async thread.
    let root_inner = root.clone();
    let on_event_venv = on_event.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        stage_venv(&root_inner, &on_event_venv)?;
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())??;

    let _ = on_event.send(FetchEvent::Done {
        path: root.to_string_lossy().to_string(),
    });

    inspect_runtime(&state)
}
