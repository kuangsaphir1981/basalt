/// Embedding Sidecar lifecycle: start / stop / status / reload model.
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use tauri::{Manager, State};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub openai_base_url: String,
    pub health: Option<String>,
    /// "onnx" = real ONNX vectors, "fallback" = deterministic hash vectors.
    pub mode: Option<String>,
}

const DEFAULT_PORT: u16 = 6001;
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_MODEL: &str = "embeddinggemma-300m-q4";

/// Pick a Python interpreter that can actually run the sidecar.
/// Preference: an interpreter with onnxruntime+numpy installed, then any
/// working interpreter. `py -3` on this machine is 3.14 with NO packages,
/// while `python` is 3.13 WITH onnxruntime — so probing matters.
fn python_launcher() -> Option<(String, Vec<String>)> {
    let candidates: [(&str, Vec<&str>); 2] = [("py", vec!["-3"]), ("python", vec![])];
    let mut fallback: Option<(String, Vec<String>)> = None;
    for (prog, pre) in candidates {
        let mut probe = Command::new(prog);
        crate::process_util::no_window(&mut probe);
        let ok = probe
            .args(&pre)
            .args(["-c", "import sys; print(sys.version)"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !ok {
            continue;
        }
        if fallback.is_none() {
            fallback = Some((prog.to_string(), pre.iter().map(|s| s.to_string()).collect()));
        }
        let mut deps = Command::new(prog);
        crate::process_util::no_window(&mut deps);
        let has_deps = deps
            .args(&pre)
            .args(["-c", "import onnxruntime, numpy"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if has_deps {
            return Some((prog.to_string(), pre.iter().map(|s| s.to_string()).collect()));
        }
    }
    fallback
}

/// Last lines of the sidecar log — surfaced in UI errors so a failed start
/// is never a silent "已停止" with no explanation.
fn log_tail(path: &std::path::Path, max_lines: usize) -> String {
    let content = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
}

fn sidecar_script_path(app_handle: &tauri::AppHandle, data_dir: &PathBuf) -> PathBuf {
    // Check all possible locations where the embedded script may reside:
    // 1. <resource_dir>/embedding_sidecar.py  (Tauri bundled via resources/ in tauri.conf.json)
    // 2. <data_dir>/resources/embedding_sidecar.py  (Tauri extracted resources)
    // 3. <data_dir>/scripts/embedding_sidecar.py    (development)
    // 4. <exe_dir>/resources/embedding_sidecar.py   (production installed)
    // 5. <exe_dir>/scripts/embedding_sidecar.py     (portable)
    let mut candidates: Vec<PathBuf> = vec![
        data_dir.join("resources").join("embedding_sidecar.py"),
        data_dir.join("scripts").join("embedding_sidecar.py"),
        data_dir.join("embedding_sidecar.py"),
    ];
    
    // Add Tauri resource directory if available
    if let Ok(res_dir) = app_handle.path().resource_dir() {
        candidates.insert(0, res_dir.join("embedding_sidecar.py"));
    }
    
    if let Ok(exe) = std::env::current_exe() {
        let exe_dir = exe.parent().unwrap_or(&exe).to_path_buf();
        let mut exe_candidates = vec![
            exe_dir.join("resources").join("embedding_sidecar.py"),
            exe_dir.join("scripts").join("embedding_sidecar.py"),
        ];
        exe_candidates.extend(candidates.iter().cloned());
        for p in exe_candidates {
            if p.exists() {
                return p;
            }
        }
    } else {
        for p in &candidates {
            if p.exists() {
                return p.clone();
            }
        }
    }
    // Return first candidate so we get a meaningful "not found" error
    candidates[0].clone()
}

fn read_persisted_model(data_dir: &PathBuf) -> String {
    let cfg = data_dir.join("embeddings").join("config.json");
    if cfg.exists() {
        if let Ok(s) = std::fs::read_to_string(&cfg) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                if let Some(m) = v.get("modelId").and_then(|x| x.as_str()) {
                    return m.to_string();
                }
            }
        }
    }
    DEFAULT_MODEL.to_string()
}

#[tauri::command]
pub async fn start_embedding_sidecar(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    model_id: Option<String>,
    download: Option<bool>,
) -> Result<EmbeddingStatus, String> {
    // Check if already running — copy value out before releasing guard
    let already_running = {
        let guard = state.embedding_process.lock().map_err(|e| e.to_string())?;
        guard.is_some()
    };
    if already_running {
        return Err("Embedding sidecar 已在运行".to_string());
    }

    let resolved_model = model_id
        .or_else(|| Some(read_persisted_model(&state.data_dir)))
        .unwrap_or(DEFAULT_MODEL.to_string());

    let port = *state.embedding_port.lock().map_err(|e| e.to_string())?;

    let script = sidecar_script_path(&app, &state.data_dir);
    if !script.exists() {
        return Err(format!("找不到 sidecar 脚本: {}", script.display()));
    }

    std::fs::create_dir_all(state.embeddings_dir()).map_err(|e| e.to_string())?;

    let log_path = state.logs_dir().join("embedding_sidecar.log");
    let log_file = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;

    let (py, py_prefix) = python_launcher()
        .ok_or_else(|| "未找到可用的 Python 解释器（请安装 Python 3.10+）".to_string())?;
    let mut cmd = Command::new(&py);
    cmd.args(&py_prefix)
        .arg(&script)
        .arg("--port")
        .arg(port.to_string())
        .arg("--model")
        .arg(&resolved_model)
        .arg("--data-dir")
        .arg(&state.data_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log_file));
    if download.unwrap_or(false) {
        cmd.arg("--download");
    }
    if let Ok(settings) = state.settings.lock() {
        if !settings.hf_token.trim().is_empty() {
            cmd.env("HF_TOKEN", settings.hf_token.trim());
        }
    }
    // GUI app has no console — without this a black cmd window flashes over
    // the UI every time the user clicks "启动".
    crate::process_util::no_window(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动 embedding sidecar 失败: {}", e))?;
    let pid = child.id();

    // Give the interpreter a moment to fail fast (syntax error / missing
    // native DLL / port already in use). Previously we reported success even
    // when the process died instantly, so the UI lied to the user.
    tokio::time::sleep(tokio::time::Duration::from_millis(700)).await;
    if let Ok(Some(status)) = child.try_wait() {
        let tail = log_tail(&log_path, 6);
        return Err(format!(
            "Embedding 侧车启动后立即退出（{}）。日志: {}",
            status,
            if tail.is_empty() { "（空）".to_string() } else { tail }
        ));
    }

    // Persist config
    let cfg_dir = state.data_dir.join("embeddings");
    std::fs::create_dir_all(&cfg_dir).ok();
    let cfg_path = cfg_dir.join("config.json");
    let cfg_val = serde_json::json!({ "modelId": resolved_model.clone(), "port": port });
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_val).map_err(|e| e.to_string())?).ok();

    // Store process and port
    {
        let mut guard = state.embedding_process.lock().map_err(|e| e.to_string())?;
        *guard = Some(child);
    }
    {
        let mut pguard = state.embedding_port.lock().map_err(|e| e.to_string())?;
        *pguard = port;
    }

    let base_url = format!("http://{}:{}{}/v1", DEFAULT_HOST, port, "");
    Ok(EmbeddingStatus {
        running: true,
        pid: Some(pid),
        host: DEFAULT_HOST.to_string(),
        port,
        model_id: resolved_model,
        openai_base_url: base_url,
        health: None,
        mode: None,
    })
}

#[tauri::command]
pub async fn stop_embedding_sidecar(state: State<'_, AppState>) -> Result<EmbeddingStatus, String> {
    {
        let mut guard = state.embedding_process.lock().map_err(|e| e.to_string())?;
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let port = *state.embedding_port.lock().map_err(|e| e.to_string())?;
    let base_url = format!("http://{}:{}{}/v1", DEFAULT_HOST, port, "");
    Ok(EmbeddingStatus {
        running: false,
        pid: None,
        host: DEFAULT_HOST.to_string(),
        port,
        model_id: DEFAULT_MODEL.to_string(),
        openai_base_url: base_url,
        health: None,
        mode: None,
    })
}

#[tauri::command]
pub async fn get_embedding_status(state: State<'_, AppState>) -> Result<EmbeddingStatus, String> {
    // Snapshot: check if process is alive, get pid, clean stale handle — all under lock
    let (running, pid) = {
        let mut guard = state.embedding_process.lock().map_err(|e| e.to_string())?;
        let r = guard.is_some();
        let p = guard.as_ref().map(|c| c.id());
        if r {
            match guard.as_mut().unwrap().try_wait() {
                Ok(Some(_)) => {
                    // Process exited — clear handle
                    *guard = None;
                    (false, None)
                }
                Ok(None) | Err(_) => (r, p),
            }
        } else {
            (false, None)
        }
    };

    let port = *state.embedding_port.lock().map_err(|e| e.to_string())?;
    let mut model_id = read_persisted_model(&state.data_dir);

    // Health check — no lock held during await. Loopback must bypass any
    // system proxy (same rule as api.rs); plain reqwest::get honours HTTP_PROXY
    // and can produce a false "连接失败" on corporate/mitm setups.
    let mut mode: Option<String> = None;
    let mut loaded_model: Option<String> = None;
    let health = if running {
        let url = format!("http://{}:{}/healthz", DEFAULT_HOST, port);
        match reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(3))
            .build()
        {
            Ok(client) => match client.get(&url).send().await {
                Ok(resp) => match resp.json::<serde_json::Value>().await {
                    Ok(body) => {
                        mode = body
                            .get("mode")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string());
                        // /healthz reports the model the sidecar actually loaded.
                        // Prefer it over the persisted config so the UI never
                        // shows a stale/blank model while the service is live.
                        loaded_model = body
                            .get("model")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .map(|s| s.to_string());
                        if body.get("status").and_then(|v| v.as_str()) == Some("ok") {
                            Some("healthy".to_string())
                        } else {
                            Some(format!(
                                "unhealthy: {}",
                                body.to_string().chars().take(60).collect::<String>()
                            ))
                        }
                    }
                    Err(_) => Some("响应解析失败".to_string()),
                },
                Err(_) => Some("连接失败".to_string()),
            },
            Err(e) => Some(format!("HTTP 客户端错误: {}", e)),
        }
    } else {
        None
    };

    if let Some(loaded) = loaded_model.filter(|m| !m.is_empty()) {
        model_id = loaded;
    }

    let base_url = format!("http://{}:{}{}/v1", DEFAULT_HOST, port, "");
    Ok(EmbeddingStatus {
        running,
        pid,
        host: DEFAULT_HOST.to_string(),
        port,
        model_id,
        openai_base_url: base_url,
        health,
        mode,
    })
}

#[tauri::command]
pub async fn reload_embedding_model(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    model_id: String,
) -> Result<String, String> {
    let _ = stop_embedding_sidecar(state.clone()).await;
    let _ = tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    let result = start_embedding_sidecar(app, state, Some(model_id.clone()), Some(true)).await;
    result.map(|_| format!("已切换到模型: {}", model_id))
}

/// Run an embedding test from Rust instead of a raw WebView `fetch`.
/// WebView fetch to loopback is blocked by default capabilities (and honours
/// proxies); api.rs already uses this no_proxy pattern for the same reason.
#[tauri::command]
pub async fn test_embedding(
    state: State<'_, AppState>,
    input: String,
    model: Option<String>,
) -> Result<serde_json::Value, String> {
    let port = *state.embedding_port.lock().map_err(|e| e.to_string())?;
    let model_id = model
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| read_persisted_model(&state.data_dir));

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;

    let url = format!("http://{}:{}/v1/embeddings", DEFAULT_HOST, port);
    let resp = client
        .post(&url)
        .json(&serde_json::json!({ "input": input, "model": model_id }))
        .send()
        .await
        .map_err(|e| format!("请求失败（请确认侧车已启动）: {}", e))?;
    let status = resp.status();
    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("响应解析失败: {}", e))?;
    if !status.is_success() {
        return Err(format!(
            "侧车返回 HTTP {}: {}",
            status,
            body.to_string().chars().take(200).collect::<String>()
        ));
    }

    let first = body
        .get("data")
        .and_then(|d| d.get(0))
        .and_then(|item| item.get("embedding"))
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let dimension = first.as_array().map(|a| a.len()).unwrap_or(0);
    let first20: Vec<serde_json::Value> = first
        .as_array()
        .map(|a| a.iter().take(20).cloned().collect())
        .unwrap_or_default();
    let count = body
        .get("data")
        .and_then(|d| d.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    Ok(serde_json::json!({
        "object": body.get("object").cloned().unwrap_or(serde_json::Value::Null),
        "model": body.get("model").cloned().unwrap_or(serde_json::Value::Null),
        "count": count,
        "dimension": dimension,
        "first20": first20,
        "usage": body.get("usage").cloned().unwrap_or(serde_json::Value::Null),
    }))
}
