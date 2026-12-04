use crate::engine::basalt_exe;
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tauri::State;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerConfig {
    pub engine_version: String,
    pub model_path: String,
    pub port: u16,
    pub kv: String,
    pub gpu: String,
    /// Number of MoE experts kept in VRAM; the rest spill to system RAM.
    /// This is the core of Basalt's small-VRAM design. 0/None = let engine auto-decide.
    pub expert_cache: Option<u32>,
    /// VRAM reserved for CUDA kernels / graphs (MiB, min 256 on Windows).
    pub vram_reserve_mib: Option<u32>,
    /// Longest context in tokens. Agent clients (e.g. WorkBuddy) send large
    /// prompts (40k+ tokens) so this must be large enough; 65536 is the default.
    pub max_context: Option<u32>,
    /// Let Basalt shrink an oversized `max_tokens` to the room left in the
    /// context instead of rejecting the request with HTTP 400.
    pub fit_max_tokens: bool,
    /// Image input mode: `off`, `dynamic`, `cpu`, or a GPU number. `dynamic`
    /// runs the encoder in-engine on the main GPU and holds no VRAM at rest,
    /// which is the recommended mode for vision-capable models on 16GB cards.
    /// Requires a .basalt model with a `vision/mmproj` section.
    pub vision: String,
    /// Deprecated: only Flash-Next uses resident-experts; kept for compatibility.
    pub resident_experts: bool,
    pub api_key: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            engine_version: String::new(),
            model_path: String::new(),
            port: 8080,
            kv: "nvfp4".to_string(),
            gpu: "0".to_string(),
            // Generic 16GB default. Inkling 2 Mini is faster at 1600 with
            // 128K context on this RTX 5070 Ti; the UI preset applies that
            // model-specific value without changing the generic default.
            expert_cache: Some(1200),
            vram_reserve_mib: Some(300),
            max_context: Some(131072),
            fit_max_tokens: true,
            vision: "dynamic".to_string(),
            resident_experts: false,
            api_key: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub running: bool,
    pub pid: Option<u32>,
    /// Set when the engine process has exited (crashed or stopped) but a stale
    /// Child handle was still held. The UI uses this to show the real state.
    pub error: Option<String>,
}

fn config_path(state: &AppState) -> PathBuf {
    state.configs_dir().join("basalt_config.json")
}

/// Write a basalt v2 config file based on user settings.
#[tauri::command]
pub async fn save_config(state: State<'_, AppState>, config: ServerConfig) -> Result<String, String> {
    save_config_inner(&state, &config)
}

/// Shared with the API panel so it can report the configured port/URLs.
pub(crate) fn read_config(state: &AppState) -> Result<Option<ServerConfig>, String> {
    let path = config_path(state);
    if !path.exists() {
        return Ok(None);
    }
    let content = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&content).map_err(|e| e.to_string())?;

    let model_path = v["models"][0]["model"].as_str().unwrap_or("").to_string();
    let gpu = v["models"][0]["gpu"].as_str().unwrap_or("0").to_string();
    let kv = v["models"][0]["kv"].as_str().unwrap_or("nvfp4").to_string();
    let port = v["server"]["port"].as_u64().unwrap_or(8080) as u16;
    let resident = v["engine"]["resident-experts"].as_bool().unwrap_or(false);
    let expert_cache = v["engine"]["expert-cache"].as_u64().map(|n| n as u32);
    let vram_reserve_mib = v["engine"]["vram-reserve-mib"].as_u64().map(|n| n as u32);
    let max_context = v["models"][0]["max-context"].as_u64().map(|n| n as u32);
    let fit_max_tokens = v["engine"]["fit-max-tokens"].as_bool().unwrap_or(true);
    let vision = v["models"][0]["vision"]
        .as_str()
        .unwrap_or("dynamic")
        .to_string();

    let engine_version = {
        let mut versions: Vec<String> = std::fs::read_dir(state.engines_dir())
            .ok()
            .into_iter()
            .flat_map(|d| d.flatten())
            .filter(|e| e.path().join("bin").join("basalt.exe").exists())
            .map(|e| e.file_name().to_string_lossy().trim_start_matches('v').to_string())
            .collect();
        versions.sort_by(|a, b| b.cmp(a));
        versions.into_iter().next().unwrap_or_default()
    };

    Ok(Some(ServerConfig {
        engine_version,
        model_path,
        port,
        kv,
        gpu,
        expert_cache,
        vram_reserve_mib,
            max_context,
            fit_max_tokens,
            vision,
            resident_experts: resident,
            api_key: None,
    }))
}

#[tauri::command]
pub async fn load_config(state: State<'_, AppState>) -> Result<Option<ServerConfig>, String> {
    read_config(&state)
}

#[tauri::command]
pub async fn get_status(state: State<'_, AppState>) -> Result<EngineStatus, String> {
    let mut guard = state.engine_process.lock().map_err(|e| e.to_string())?;
    // The Child handle can remain in memory even after the OS process exits.
    // try_wait() reaps it and tells us the truth instead of showing a phantom
    // "running PID" (the exact bug the desktop UI had).
    if let Some(child) = guard.as_mut() {
        match child.try_wait() {
            Ok(Some(status)) => {
                let code = status.code().unwrap_or(-1);
                let msg = if code == 0 {
                    "引擎进程已正常退出".to_string()
                } else {
                    format!("引擎进程已退出（退出码 {}，0xC0000135=缺少 CUDA/DLL）", code)
                };
                *guard = None; // clear stale handle
                return Ok(EngineStatus {
                    running: false,
                    pid: None,
                    error: Some(msg),
                });
            }
            Ok(None) => {
                return Ok(EngineStatus {
                    running: true,
                    pid: Some(child.id()),
                    error: None,
                });
            }
            Err(e) => {
                *guard = None;
                return Ok(EngineStatus {
                    running: false,
                    pid: None,
                    error: Some(format!("无法查询引擎进程: {}", e)),
                });
            }
        }
    }
    Ok(EngineStatus {
        running: false,
        pid: None,
        error: None,
    })
}

#[derive(Debug)]
struct SpawnOutcome {
    child: Option<std::process::Child>,
    /// Fit-check failure extracted from the captured log, if the engine died
    /// because the context (or the whole model) does not fit on this card.
    fit_failure: Option<FitFailure>,
    /// Raw log tail (for the UI error message).
    log_tail: String,
}

/// Structured view of the engine's own fit-check message. The engine prints
/// "error: <model>: <ctx> needs <N> MiB beside the weights, <M> MiB are free:
/// at most about <K> positions fit" or "spill plan: ... the card is <N> MiB
/// short". When K is present we know exactly how much context fits.
#[derive(Debug)]
struct FitFailure {
    /// The log line that triggered the fit failure.
    line: String,
    /// Maximum context (positions) the engine says fits this card, if it printed one.
    largest_fit: Option<u32>,
}

/// Try to launch the engine once, capturing the log and the process handle.
/// Returns the spawned child on a healthy start (the engine stays alive), or
/// `fit_failure` when the engine printed a context-fitting error and exited
/// within `window_ms`.
fn spawn_once(
    state: &AppState,
    exe: &Path,
    engine_root: &Path,
    cfg_path: &Path,
    log_path: &Path,
    window_ms: u64,
) -> Result<SpawnOutcome, String> {
    std::fs::create_dir_all(state.logs_dir()).map_err(|e| e.to_string())?;
    let log_file = std::fs::File::create(log_path).map_err(|e| e.to_string())?;

    let mut command = Command::new(exe);
    crate::process_util::no_window(&mut command);
    command
        .current_dir(engine_root)
        .arg("serve")
        .arg("--config")
        .arg(cfg_path);

    let key_file = crate::api_key::key_file_path(state);
    if key_file.exists() {
        command.arg("--api-key-file").arg(&key_file);
    }

    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log_file))
        .spawn()
        .map_err(|e| format!("启动失败: {}", e))?;

    // Wait briefly for a healthy start (the engine prints "ready" within a
    // couple of seconds of a working load, or dies with an error). Then check
    // whether the process is still alive.
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                // Process exited: read final log.
                let tail = std::fs::read_to_string(log_path).unwrap_or_default();
                let tail_short: String = tail.lines().rev().take(30).collect::<Vec<&str>>().into_iter().rev().collect::<Vec<&str>>().join("\n");
                let fit_failure = parse_fit_failure(&tail);
                return Ok(SpawnOutcome {
                    child: None,
                    fit_failure,
                    log_tail: tail_short,
                });
            }
            Ok(None) => {
                if start.elapsed().as_millis() as u64 >= window_ms {
                    // Alive and healthy: hand the handle to the caller.
                    return Ok(SpawnOutcome {
                        child: Some(child),
                        fit_failure: None,
                        log_tail: String::new(),
                    });
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Err(_) => {
                // try_wait itself failed; treat as a dead engine and read log.
                let tail = std::fs::read_to_string(log_path).unwrap_or_default();
                let tail_short: String = tail.lines().rev().take(30).collect::<Vec<&str>>().into_iter().rev().collect::<Vec<&str>>().join("\n");
                return Ok(SpawnOutcome {
                    child: None,
                    fit_failure: parse_fit_failure(&tail),
                    log_tail: tail_short,
                });
            }
        }
    }
}

/// Extract the engine's fit-check failure from a captured log. The engine prints
/// e.g. "error: <model>: <ctx> needs <N> MiB beside the weights, <M> MiB are free:
/// at most about <K> positions fit" or "spill plan: even with every expert in RAM
/// the card is <N> MiB short". Both mean "this context is too large for this card"
/// and justify an automatic shrink. `largest_fit` is the context the engine says fits.
fn parse_fit_failure(log: &str) -> Option<FitFailure> {
    let l = log.to_lowercase();
    let is_fit = l.contains("does not fit")
        || (l.contains("needs") && l.contains("mib beside the weights"))
        || (l.contains("short") && l.contains("mib"))
        || l.contains("spill plan");
    if !is_fit {
        return None;
    }
    let line = log.lines().rev().find(|ln| {
        let ll = ln.to_lowercase();
        ll.contains("does not fit") || ll.contains("beside the weights") || ll.contains("spill plan") || (ll.contains("short") && ll.contains("mib"))
    }).unwrap_or("context does not fit").to_string();
    let largest_fit = extract_largest_fit(&line);
    Some(FitFailure { line, largest_fit })
}

/// Parse "at most about <N> positions fit" (or the same phrasing with a comma-
/// separated number like 1,048,576) from a fit-check line.
fn extract_largest_fit(line: &str) -> Option<u32> {
    let l = line.to_lowercase();
    let marker = "at most about";
    let idx = l.find(marker)?;
    let rest = &l[idx + marker.len()..];
    // Take everything up to " positions fit" or end of line.
    let end = rest.find("positions fit").unwrap_or(rest.len());
    let num_str: String = rest[..end].chars().filter(|c| c.is_ascii_digit()).collect();
    num_str.parse::<u32>().ok()
}

fn rewrite_max_context(state: &AppState, new_ctx: u32) -> Result<(), String> {
    let mut cfg = read_config(state)?.ok_or_else(|| "尚未生成配置，请先完成向导".to_string())?;
    cfg.max_context = Some(new_ctx);
    // Re-use the same save path the UI uses so the file stays valid.
    save_config_inner(state, &cfg)?;
    Ok(())
}

/// Save the config to disk (shared by the public `save_config` command and the
/// auto-shrink retry below). Split out so both call sites share one writer.
fn save_config_inner(state: &AppState, config: &ServerConfig) -> Result<String, String> {
    let dir = state.configs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    let mut model_entry = serde_json::json!({
        "model": config.model_path,
        "gpu": config.gpu,
        "kv": config.kv,
    });
    if let Some(ctx) = config.max_context {
        model_entry["max-context"] = serde_json::json!(ctx);
    }
    let vision = if config.vision.trim().is_empty() {
        "off".to_string()
    } else {
        config.vision.trim().to_string()
    };
    model_entry["vision"] = serde_json::json!(vision);

    let mut engine = serde_json::Map::new();
    if let Some(cache) = config.expert_cache {
        engine.insert("expert-cache".to_string(), serde_json::json!(cache));
    }
    if let Some(reserve) = config.vram_reserve_mib {
        engine.insert("vram-reserve-mib".to_string(), serde_json::json!(reserve));
    }
    if config.fit_max_tokens {
        engine.insert("fit-max-tokens".to_string(), serde_json::json!(true));
    }
    if config.resident_experts {
        engine.insert("resident-experts".to_string(), serde_json::json!(true));
    }

    let json = serde_json::json!({
        "version": 2,
        "models": [model_entry],
        "engine": serde_json::Value::Object(engine),
        "server": {
            "host": "127.0.0.1",
            "port": config.port
        }
    });

    let path = config_path(state);
    std::fs::write(&path, serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub async fn start_engine(state: State<'_, AppState>) -> Result<EngineStatus, String> {
    {
        let guard = state.engine_process.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Err("引擎已在运行".to_string());
        }
    }

    let config = read_config(&state)?
        .ok_or_else(|| "尚未生成配置，请先完成向导".to_string())?;

    #[cfg(windows)]
    free_configured_port(config.port);

    if config.engine_version.is_empty() {
        return Err("未找到已安装的引擎，请先下载 Basalt 引擎包".to_string());
    }
    let exe = basalt_exe(&state.engines_dir(), &config.engine_version);
    if !exe.exists() {
        return Err(format!("引擎文件不存在: {}", exe.display()));
    }

    let engine_root = exe.parent().and_then(|p| p.parent()).ok_or_else(|| "无法定位引擎目录".to_string())?;
    let cfg_path = config_path(&state);
    let log_path = state.logs_dir().join("engine.log");

    // Auto-fit retry: when the engine exits with a context-fitting error,
    // shrink the configured max-context and try again. Cap at 5 attempts and
    // never go below 4096 tokens. Mirrors the engine's own "a context refused
    // for want of room names the largest one that fits" guidance.
    let mut attempts = 0u32;
    let mut shrink_log: Vec<String> = Vec::new();

    loop {
        attempts += 1;
        let outcome = spawn_once(&state, &exe, &engine_root, &cfg_path, &log_path, 2500)?;

        if let Some(child) = outcome.child {
            // Healthy start.
            let pid = child.id();
            let mut guard = state.engine_process.lock().map_err(|e| e.to_string())?;
            *guard = Some(child);
            return Ok(EngineStatus {
                running: true,
                pid: Some(pid),
                error: if shrink_log.is_empty() {
                    None
                } else {
                    Some(format!("已自动下调上下文以适配本机：{}", shrink_log.join(" -> ")))
                },
            });
        }

        // Engine exited. Only auto-shrink if it was a context-fitting failure.
        let fit = match outcome.fit_failure {
            Some(f) => f,
            None => {
                // Genuine failure (CUDA, missing DLL, port, ...) — report it.
                let tail_lines: Vec<&str> = outcome.log_tail.lines().collect();
                let start_idx = tail_lines.len().saturating_sub(8);
                return Err(format!(
                    "引擎启动失败: {}\n\n请检查引擎日志或运行环境",
                    tail_lines[start_idx..].join("\n"),
                ));
            }
        };

        // The engine's own fit-check often tells us the largest context that fits.
        if let Some(largest) = fit.largest_fit {
            if largest == 0 {
                // 权重本身都放不下（如 31B 级模型 + 16GB 卡）：继续调 context
                // 无意义，明确告诉用户应该换哪种配置。
                return Err(format!(
                    "该模型无法装入本机显存。\n原始错误：{}\n\n权重本身就放不下 16GB 卡；可尝试：更换更小的模型（如 26B A4B / 12B / Flash-Next / Inkling 系列）、更换 KV 精度，或使用更大显存的硬件。",
                    fit.line,
                ));
            }
            let new_ctx = largest.min(4096 * 1024);
            let current = read_config(&state)?.and_then(|c| c.max_context).unwrap_or(131072);
            if new_ctx < current {
                if attempts >= 5 {
                    return Err(format!(
                        "引擎无法在本机以 {} 上下文启动（自动下钻 5 次后仍失败）。\n原始错误：{}\n\n可尝试：更换模型、更换 KV 精度（nvfp4 → int8/fp8）、或关闭 vision。",
                        read_config(&state)?.and_then(|c| c.max_context).map(|n| n.to_string()).unwrap_or_else(|| "未知".to_string()),
                        fit.line,
                    ));
                }
                shrink_log.push(format!("{}->{}", current, new_ctx));
                rewrite_max_context(&state, new_ctx)?;
                continue;
            }
            // Engine says the current context fits, but it exited anyway — report.
            return Err(format!(
                "引擎启动失败（引擎自报 {} 可装下，但进程仍退出）。\n原始错误：{}\n\n请检查引擎日志或运行环境",
                new_ctx, fit.line,
            ));
        }

        // No usable largest_fit in the log. Fall back to ×0.75 shrink.
        if attempts >= 5 {
            return Err(format!(
                "引擎无法在本机以 {} 上下文启动（自动下钻 5 次后仍失败）。\n原始错误：{}\n\n可尝试：更换模型、更换 KV 精度（nvfp4 → int8/fp8）、或关闭 vision。",
                read_config(&state)?.and_then(|c| c.max_context).map(|n| n.to_string()).unwrap_or_else(|| "未知".to_string()),
                fit.line,
            ));
        }

        let current = read_config(&state)?.and_then(|c| c.max_context).unwrap_or(131072);
        let new_ctx = ((current as u64) * 3 / 4 / 4096 * 4096).max(4096) as u32;
        if new_ctx >= current {
            return Err(format!(
                "上下文 {} 无法在本机启动（{}）；已达到最小值 4096，请检查显存或换用小上下文模型。",
                current, fit.line,
            ));
        }
        shrink_log.push(format!("{}->{}", current, new_ctx));
        rewrite_max_context(&state, new_ctx)?;
    }
}

#[tauri::command]
pub async fn stop_engine(state: State<'_, AppState>) -> Result<EngineStatus, String> {
    let mut guard = state.engine_process.lock().map_err(|e| e.to_string())?;
    if let Some(mut child) = guard.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    Ok(EngineStatus {
        running: false,
        pid: None,
        error: None,
    })
}

fn command_no_window(cmd: &mut Command) {
    crate::process_util::no_window(cmd);
}

#[cfg(windows)]
fn port_owner_pid(port: u16) -> Option<u32> {
    let mut cmd = Command::new("netstat");
    cmd.arg("-ano").arg("-p").arg("TCP");
    command_no_window(&mut cmd);
    let output = cmd.output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let suffix = format!(":{}", port);
    for line in text.lines() {
        if !(line.contains("LISTENING") || line.contains("LISTEN")) {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 5 && parts[1].ends_with(&suffix) {
            if let Ok(pid) = parts[parts.len() - 1].parse::<u32>() {
                if pid != std::process::id() {
                    return Some(pid);
                }
            }
        }
    }
    None
}

#[cfg(windows)]
fn is_basalt_like_process(pid: u32) -> bool {
    let mut cmd = Command::new("tasklist");
    cmd.args([
        "/FI",
        &format!("PID eq {}", pid),
        "/FO",
        "CSV",
        "/NH",
    ]);
    command_no_window(&mut cmd);
    let output = match cmd.output() {
        Ok(o) => o,
        Err(_) => return true,
    };
    let text = String::from_utf8_lossy(&output.stdout).to_ascii_lowercase();
    text.contains("basalt") || text.contains("python")
}

#[cfg(windows)]
fn kill_process_tree(pid: u32) {
    let mut cmd = Command::new("taskkill");
    cmd.arg("/PID").arg(pid.to_string()).arg("/T").arg("/F");
    command_no_window(&mut cmd);
    let _ = cmd.output();
}

#[cfg(windows)]
fn free_configured_port(port: u16) {
    if let Some(pid) = port_owner_pid(port) {
        if is_basalt_like_process(pid) {
            kill_process_tree(pid);
        }
    }
}

/// Kill anything we own before the desktop app exits. Tauri drops the Child
/// handle on close but Windows does not kill the OS process with it; that left
/// the engine listening on 8080 and the next launch failed with "port in use".
pub(crate) fn cleanup_for_exit(state: &AppState) {
    if let Ok(mut guard) = state.engine_process.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    // Kill an in-flight aria2 download by PID. Dropping the Child alone does
    // not terminate the OS process; an orphan aria2 writing with -c while the
    // next session starts a second writer is what corrupts model files.
    if let Ok(mut guard) = state.download_process.lock() {
        if let Some(pid) = guard.take() {
            #[cfg(windows)]
            {
                let mut cmd = std::process::Command::new("taskkill");
                crate::process_util::no_window(&mut cmd);
                let _ = cmd.args(["/PID", &pid.to_string(), "/F"]).output();
            }
            #[cfg(not(windows))]
            {
                let _ = std::process::Command::new("kill")
                    .arg(pid.to_string())
                    .output();
            }
        }
    }
    // Also kill the embedding sidecar (Python uvicorn) so its port is freed.
    if let Ok(mut guard) = state.embedding_process.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    // Kill the image-gen sidecar (holds a WS to ComfyUI) before ComfyUI itself.
    if let Ok(mut guard) = state.image_sidecar_process.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    // Kill ComfyUI too: an orphaned instance keeps 5–10 GB of VRAM pinned.
    if let Ok(mut guard) = state.image_gen_process.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    #[cfg(windows)]
    {
        if let Ok(Some(config)) = read_config(state) {
            free_configured_port(config.port);
        }
    }
}

/// Find the newest official engine log under ~/.cache/basalt/<id>/engine.log.
/// Basalt writes its real per-model engine log there, not to the wrapper's log.
fn newest_engine_log() -> Option<std::path::PathBuf> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    let cache = std::path::Path::new(&home).join(".cache").join("basalt");
    let mut best: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
    for entry in std::fs::read_dir(&cache).ok()?.flatten() {
        let log = entry.path().join("engine.log");
        if !log.is_file() {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&log) {
            if let Ok(modified) = meta.modified() {
                if best.as_ref().map_or(true, |(t, _)| modified > *t) {
                    best = Some((modified, log));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

#[tauri::command]
pub async fn read_log(state: State<'_, AppState>, lines: Option<usize>) -> Result<String, String> {
    // Prefer the official engine log (has the real model load / CUDA messages).
    // Fall back to the wrapper's own log, then merge both so nothing is hidden.
    let mut parts: Vec<String> = Vec::new();
    if let Some(path) = newest_engine_log() {
        if let Ok(content) = std::fs::read_to_string(&path) {
            if !content.trim().is_empty() {
                parts.push(format!("[引擎日志] {}", path.display()));
                parts.push(content);
            }
        }
    }
    let wrapper_log = state.logs_dir().join("engine.log");
    if let Ok(content) = std::fs::read_to_string(&wrapper_log) {
        if !content.trim().is_empty() {
            parts.push("[启动器日志]".to_string());
            parts.push(content);
        }
    }
    let n = lines.unwrap_or(200);
    let merged = parts.join("\n");
    let all: Vec<&str> = merged.lines().collect();
    let start = all.len().saturating_sub(n);
    Ok(all[start..].join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_largest_fit_from_beside_the_weights_line() {
        let log = "error: gemma4: --max-context 262144 needs 10744 MiB beside the weights, 0 MiB are free: at most about 0 positions fit";
        let f = parse_fit_failure(log).expect("should detect fit failure");
        assert_eq!(f.largest_fit, Some(0));
        assert!(f.line.contains("beside the weights"));
    }

    #[test]
    fn parses_largest_fit_from_spill_plan_line() {
        let log = "spill plan: even with every expert in RAM the card is 5415 MiB short (--max-context 1048576)";
        let f = parse_fit_failure(log).expect("should detect spill plan failure");
        assert!(f.largest_fit.is_none(), "spill plan has no positions number");
        assert!(f.line.contains("spill plan"));
    }

    #[test]
    fn parses_comma_separated_positions() {
        let line = "error: model: --max-context 1048576 needs 5000 MiB beside the weights, 4600 MiB are free: at most about 1,048,576 positions fit";
        let f = parse_fit_failure(line).expect("should detect");
        assert_eq!(f.largest_fit, Some(1048576));
    }

    #[test]
    fn no_fit_failure_returns_none() {
        let log = "INFO start server on 127.0.0.1:8080";
        assert!(parse_fit_failure(log).is_none());
    }

    #[test]
    fn short_mib_line_detected() {
        let log = "spill plan: the card is 1831 MiB short (--max-context 786432)";
        assert!(parse_fit_failure(log).is_some());
    }
}
