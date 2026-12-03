use crate::engine::basalt_exe;
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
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
    let dir = state.configs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    // Build the model entry. Basalt's core design spills MoE experts that do
    // not fit in VRAM into system RAM — `expert-cache` controls that split.
    let mut model_entry = serde_json::json!({
        "model": config.model_path,
        "gpu": config.gpu,
        "kv": config.kv,
    });
    if let Some(ctx) = config.max_context {
        model_entry["max-context"] = serde_json::json!(ctx);
    }
    // Vision mode from the UI. `dynamic` keeps no VRAM at rest (it borrows
    // expert-cache slots only while encoding an image), so it is safe to leave
    // on for vision-capable models such as Inkling 2 Mini. `off` rejects all
    // image input at the API with "server was started without image input".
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
    // Agents send huge max_tokens; without this Basalt returns 400 when
    // prompt + max_tokens exceeds the context window.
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

    let path = config_path(&state);
    std::fs::write(&path, serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().to_string())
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

    // A previous desktop session may have exited without killing its engine
    // (or the user may have started a wrapper manually). Clear a stale Basalt
    // listener before binding, otherwise the engine exits with "port in use".
    #[cfg(windows)]
    free_configured_port(config.port);

    if config.engine_version.is_empty() {
        return Err("未找到已安装的引擎，请先下载 Basalt 引擎包".to_string());
    }
    let exe = basalt_exe(&state.engines_dir(), &config.engine_version);
    if !exe.exists() {
        return Err(format!("引擎文件不存在: {}", exe.display()));
    }

    // The engine resolves relative paths against the config file's directory,
    // and looks for .venv at the archive's top directory. We run with cwd = engine root.
    let engine_root = exe.parent().and_then(|p| p.parent()).ok_or_else(|| "无法定位引擎目录".to_string())?;
    let cfg_path = config_path(&state);

    std::fs::create_dir_all(state.logs_dir()).map_err(|e| e.to_string())?;
    let log_path = state.logs_dir().join("engine.log");
    let log_file = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;

    let mut command = Command::new(&exe);
    // basalt.exe is a console-subsystem binary: without this the GUI app
    // flashes a black cmd window over the UI on every start.
    crate::process_util::no_window(&mut command);
    command
        .current_dir(engine_root)
        .arg("serve")
        .arg("--config")
        .arg(&cfg_path);

    // If an API key is configured, pass it via --api-key-file so the secret
    // never appears in the process list (Basalt reads the first line).
    // This makes Basalt enforce the key on /v1/* natively.
    let key_file = crate::api_key::key_file_path(&state);
    if key_file.exists() {
        command.arg("--api-key-file").arg(&key_file);
    }

    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log_file))
        .spawn()
        .map_err(|e| format!("启动失败: {}", e))?;

    let pid = child.id();
    let mut guard = state.engine_process.lock().map_err(|e| e.to_string())?;
    *guard = Some(child);

    Ok(EngineStatus {
        running: true,
        pid: Some(pid),
        error: None,
    })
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
