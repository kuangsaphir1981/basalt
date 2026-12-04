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
}

const DEFAULT_PORT: u16 = 6001;
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_MODEL: &str = "all-MiniLM-L6-v2";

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
    _download: Option<bool>,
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

    let py = "python";
    let mut cmd = Command::new(py);
    cmd.arg(&script)
        .arg("--port")
        .arg(port.to_string())
        .arg("--model")
        .arg(&resolved_model)
        .arg("--data-dir")
        .arg(&state.data_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log_file));

    let child = cmd.spawn().map_err(|e| format!("启动 embedding sidecar 失败: {}", e))?;
    let pid = child.id();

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
    })
}

#[tauri::command]
pub async fn get_embedding_status(state: State<'_, AppState>) -> Result<EmbeddingStatus, String> {
    // Snapshot: check if process is alive, get pid, clean stale handle — all under lock
    let (mut running, pid) = {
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
    let model_id = read_persisted_model(&state.data_dir);

    // Health check — no lock held during await
    let health = if running {
        let url = format!("http://{}:{}/healthz", DEFAULT_HOST, port);
        match reqwest::get(&url).await {
            Ok(resp) => match resp.text().await {
                Ok(body) if body.contains("\"status\":\"ok\"") => Some("healthy".to_string()),
                Ok(body) => Some(format!("unhealthy: {}", body.chars().take(50).collect::<String>())),
                Err(_) => Some("响应读取失败".to_string()),
            },
            Err(_) => {
                running = false;
                Some("连接失败".to_string())
            }
        }
    } else {
        None
    };

    let base_url = format!("http://{}:{}{}/v1", DEFAULT_HOST, port, "");
    Ok(EmbeddingStatus {
        running,
        pid,
        host: DEFAULT_HOST.to_string(),
        port,
        model_id,
        openai_base_url: base_url,
        health,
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
