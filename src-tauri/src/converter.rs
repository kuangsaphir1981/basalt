use crate::state::AppState;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;
use tauri::{ipc::Channel, State};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase", tag = "event", content = "data")]
pub enum ConvertEvent {
    Log { line: String },
    Progress { percent: u32, stage: String },
    Done { path: String },
    Error { message: String },
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufFile {
    pub name: String,
    pub path: String,
    pub size_gb: f64,
    /// True if the file looks like a vision projector (mmproj).
    pub is_mmproj: bool,
    /// Suggested model name derived from file name.
    pub suggested_name: String,
    /// Architecture family guessed from filename, if Basalt supports it.
    pub detected_arch: Option<String>,
}

/// Detect whether a GGUF filename matches a Basalt-supported model family.
fn detect_arch(name: &str) -> Option<String> {
    let lower = name.to_lowercase();
    if lower.contains("deepseek") && lower.contains("flash") { return Some("DeepSeek V4.1 Flash".into()); }
    if lower.contains("qwen3.8") || lower.contains("qwen38") { return Some("Qwen3.8".into()); }
    if lower.contains("inkling") { return Some("Inkling 2 Mini".into()); }
    if lower.contains("hy4") || lower.contains("hy_v4") { return Some("Hy4-flash".into()); }
    if lower.contains("gemma") { return Some("Gemma 4".into()); }
    if lower.contains("ernie") { return Some("ERNIE-5.5".into()); }
    if lower.contains("glm") { return Some("GLM-5.3".into()); }
    None
}

/// Recursively collect .gguf files (max depth 6).
fn collect_gguf_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 6 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            // Skip symlink loops
            collect_gguf_files(&path, depth + 1, out);
        } else if path.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("gguf")) {
            out.push(path);
        }
    }
}

fn is_mmproj(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("mmproj") || lower.contains("vision") || lower.contains("projector")
}

fn suggest_name(name: &str) -> String {
    let mut s = name.trim_end_matches(".gguf").trim_end_matches(".GGUF").to_string();
    // Strip common shard suffixes like -00001-of-00003
    if let Some(pos) = s.rfind("-00001-of-") {
        s.truncate(pos);
    }
    s
}

/// Scan configured model directory for GGUF files.
#[tauri::command]
pub async fn list_gguf_files(state: State<'_, AppState>) -> Result<Vec<GgufFile>, String> {
    let models_dir = state.models_dir();
    let mut files = Vec::new();
    collect_gguf_files(&models_dir, 0, &mut files);

    let mut result: Vec<GgufFile> = files
        .into_iter()
        .map(|path| {
            let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) as f64
                / 1024.0 / 1024.0 / 1024.0;
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
            GgufFile {
                detected_arch: detect_arch(&name),
                suggested_name: suggest_name(&name),
                is_mmproj: is_mmproj(&name),
                name,
                path: path.to_string_lossy().to_string(),
                size_gb: size,
            }
        })
        .collect();
    result.sort_by(|a, b| b.size_gb.partial_cmp(&a.size_gb).unwrap_or(std::cmp::Ordering::Equal));
    Ok(result)
}

/// Check whether the converter toolchain is present locally.
fn toolchain_dir(state: &AppState) -> PathBuf {
    state.data_dir.join("converter")
}

/// Download the official source archive and extract tools/ into our data dir.
async fn ensure_toolchain(state: &AppState, on_event: Option<&Channel<ConvertEvent>>) -> Result<PathBuf, String> {
    let target = toolchain_dir(state);
    let convert_py = target.join("convert").join("convert.py");
    if convert_py.exists() {
        return Ok(target);
    }

    if let Some(ch) = on_event {
        let _ = ch.send(ConvertEvent::Log {
            line: "首次使用，正在下载官方转换工具链...".to_string(),
        });
    }

    let url = "https://github.com/jesdga95/basalt/archive/refs/tags/v0.6.2.tar.gz";
    let client = reqwest::Client::builder()
        .user_agent("basalt-desktop/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let response = client.get(url).send().await.map_err(|e| format!("下载工具链失败: {}", e))?;
    if !response.status().is_success() {
        return Err(format!("下载工具链失败，HTTP {}", response.status()));
    }
    let bytes = response.bytes().await.map_err(|e| e.to_string())?;

    // Use tar to extract (available on Windows 10+ via bsdtar)
    let tmp = state.data_dir.join("basalt-src.tar.gz");
    std::fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;

    let extract_tmp = state.data_dir.join("src-extract");
    let _ = std::fs::remove_dir_all(&extract_tmp);
    std::fs::create_dir_all(&extract_tmp).map_err(|e| e.to_string())?;

    let mut extract = Command::new("tar");
    crate::process_util::no_window(&mut extract);
    let status = extract
        .args(["-xzf", &tmp.to_string_lossy(), "-C", &extract_tmp.to_string_lossy()])
        .status()
        .map_err(|e| format!("解压工具链失败: {}", e))?;
    if !status.success() {
        return Err("解压工具链失败".to_string());
    }

    let src_dir = extract_tmp.join("basalt-0.6.2");
    let src_tools = src_dir.join("tools");
    std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    // Mirror the official tools/ layout directly under `target`:
    // convert.py does sys.path.insert(0, HERE) and HERE.parent, so it needs
    // model_file.py / tokenizer.py as siblings of the convert/ directory.
    copy_dir_recursive(&src_tools, &target)?;

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_dir_all(&extract_tmp);

    if let Some(ch) = on_event {
        let _ = ch.send(ConvertEvent::Log {
            line: "转换工具链就绪".to_string(),
        });
    }
    Ok(target)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in std::fs::read_dir(src).map_err(|e| e.to_string())?.flatten() {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else {
            std::fs::copy(&from, &to).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Find a usable Python interpreter (prefer `py -3`, then `python`).
fn find_python() -> Option<(String, Vec<String>)> {
    let mut py = Command::new("py");
    crate::process_util::no_window(&mut py);
    if py.args(["-3", "--version"]).output().map_or(false, |o| o.status.success()) {
        return Some(("py".to_string(), vec!["-3".to_string()]));
    }
    let mut python = Command::new("python");
    crate::process_util::no_window(&mut python);
    if python.arg("--version").output().map_or(false, |o| o.status.success()) {
        return Some(("python".to_string(), vec![]));
    }
    None
}

/// Ensure the converter's Python dependencies are installed.
fn ensure_deps(python: &str, py_args: &[String], on_event: Option<&Channel<ConvertEvent>>) -> Result<(), String> {
    // Probe for the key third-party modules the converter imports.
    let probe = "import numpy, jinja2, regex, yaml, tqdm, PIL, pypdf, psutil";
    let mut check_cmd = Command::new(python);
    crate::process_util::no_window(&mut check_cmd);
    let check = check_cmd
        .args(py_args)
        .args(["-c", probe])
        .output()
        .map_err(|e| e.to_string())?;
    if check.status.success() {
        return Ok(());
    }

    if let Some(ch) = on_event {
        let _ = ch.send(ConvertEvent::Log {
            line: "缺少 Python 依赖，正在自动安装（首次需要）...".to_string(),
        });
    }
    let mut install = Command::new(python);
    crate::process_util::no_window(&mut install);
    let status = install
        .args(py_args)
        .args(["-m", "pip", "install", "numpy", "jinja2", "regex", "pyyaml", "tqdm", "pillow", "pypdf", "psutil"])
        .status()
        .map_err(|e| format!("安装依赖失败: {}", e))?;
    if !status.success() {
        return Err("Python 依赖安装失败，请手动运行: pip install numpy jinja2 regex pyyaml tqdm pillow pypdf psutil".to_string());
    }
    Ok(())
}

/// Preflight check: run the official converter in --dry-run mode to verify
/// the GGUF is convertible before committing to a long conversion.
#[tauri::command]
pub async fn check_gguf_convertible(
    state: State<'_, AppState>,
    gguf_path: String,
) -> Result<String, String> {
    if !Path::new(&gguf_path).exists() {
        return Err("GGUF 文件不存在".to_string());
    }
    let toolchain = ensure_toolchain(&state, None).await
        .map_err(|e| format!("准备工具链失败: {}", e))?;
    let convert_py = toolchain.join("convert").join("convert.py");
    let (python, python_args) = find_python().ok_or_else(|| "未找到 Python 3.10+".to_string())?;
    ensure_deps(&python, &python_args, None)?;

    let mut preflight = Command::new(&python);
    crate::process_util::no_window(&mut preflight);
    let output = preflight
        .args(&python_args)
        .arg(&convert_py)
        .arg("--gguf").arg(&gguf_path)
        .arg("--no-vision")
        .arg("--out").arg("preflight.basalt")
        .arg("--dry-run")
        .output()
        .map_err(|e| format!("预检运行失败: {}", e))?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let combined = format!("{}{}", stdout, stderr);

    if !output.status.success() {
        // Extract the most informative error line (starts with "convert:")
        let err_line = combined.lines()
            .find(|l| l.trim_start().starts_with("convert:"))
            .unwrap_or_else(|| combined.lines().last().unwrap_or("未知错误"));
        return Err(err_line.trim().to_string());
    }

    Ok(combined.lines().last().unwrap_or("预检通过").to_string())
}

/// Convert a GGUF file to .basalt using the official converter.
#[tauri::command]
pub async fn convert_gguf(
    state: State<'_, AppState>,
    gguf_path: String,
    output_path: String,
    model_name: Option<String>,
    mmproj_path: Option<String>,
    on_event: Channel<ConvertEvent>,
) -> Result<String, String> {
    if !Path::new(&gguf_path).exists() {
        return Err(format!("GGUF 文件不存在: {}", gguf_path));
    }

    let toolchain = ensure_toolchain(&state, Some(&on_event)).await?;
    let convert_py = toolchain.join("convert").join("convert.py");

    let (python, python_args) = find_python().ok_or_else(|| "未找到 Python，请先安装 Python 3.10+".to_string())?;
    ensure_deps(&python, &python_args, Some(&on_event))?;

    // Ensure output directory exists
    let out = Path::new(&output_path);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let _ = on_event.send(ConvertEvent::Progress { percent: 5, stage: "准备转换".to_string() });
    let _ = on_event.send(ConvertEvent::Log {
        line: format!("转换: {} -> {}", gguf_path, output_path),
    });

    let mut cmd = Command::new(&python);
    crate::process_util::no_window(&mut cmd);
    cmd.args(&python_args);
    cmd.arg(&convert_py)
        .arg("--gguf").arg(&gguf_path)
        .arg("--out").arg(&output_path)
        .arg("--force");

    if let Some(mmp) = mmproj_path {
        if !mmp.is_empty() && Path::new(&mmp).exists() {
            cmd.arg("--mmproj").arg(mmp);
        } else {
            cmd.arg("--no-vision");
        }
    } else {
        cmd.arg("--no-vision");
    }

    if let Some(name) = model_name {
        if !name.is_empty() {
            cmd.arg("--name").arg(name);
        }
    }

    // Run converter, capture output line by line
    let mut child = cmd
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("启动转换失败: {}", e))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    // Read streams in threads and forward to channel
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let tx_out = tx.clone();
    std::thread::spawn(move || {
        use std::io::BufRead;
        if let Some(out) = stdout {
            for line in std::io::BufReader::new(out).lines() {
                if let Ok(l) = line { let _ = tx_out.send(l); }
            }
        }
    });
    std::thread::spawn(move || {
        use std::io::BufRead;
        if let Some(err) = stderr {
            for line in std::io::BufReader::new(err).lines() {
                if let Ok(l) = line { let _ = tx.send(format!("[stderr] {}", l)); }
            }
        }
    });

    let mut last_progress = 5u32;
    while let Some(line) = rx.recv().await {
        let _ = on_event.send(ConvertEvent::Log { line: line.clone() });
        // Rough progress from section names
        if line.contains("writing sections:") || line.contains("reading the source") {
            let pct = last_progress.max(15);
            last_progress = pct;
            let _ = on_event.send(ConvertEvent::Progress { percent: pct, stage: "读取并写入数据".to_string() });
        } else if line.starts_with("done:") {
            last_progress = 95;
            let _ = on_event.send(ConvertEvent::Progress { percent: 95, stage: "完成".to_string() });
        }
    }

    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("转换失败，退出码: {}", status));
    }

    let _ = on_event.send(ConvertEvent::Progress { percent: 100, stage: "完成".to_string() });
    let _ = on_event.send(ConvertEvent::Done { path: output_path.clone() });
    Ok(output_path)
}
