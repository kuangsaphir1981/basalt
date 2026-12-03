//! API service helpers: open the Web UI in the system browser and expose
//! Basalt's OpenAI-compatible endpoints to other agents.
//!
//! All HTTP calls use `no_proxy()` because loopback traffic must never be
//! routed through a system HTTP proxy (a very common cause of false failures
//! on Windows machines with a proxy configured).

use crate::service::read_config;
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::{Duration, Instant};
use tauri::State;

/// Result of probing the local OpenAI-compatible API.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiInfo {
    pub port: u16,
    pub base_url: String,
    pub models_url: String,
    pub chat_url: String,
    /// First model id reported by /v1/models, e.g. "Inkling 2 Mini".
    pub model_id: Option<String>,
    pub online: bool,
    pub latency_ms: u64,
    pub error: Option<String>,
}

fn urls(port: u16) -> (String, String, String) {
    let base = format!("http://127.0.0.1:{}/v1", port);
    let models = format!("{}/models", base);
    let chat = format!("{}/chat/completions", base);
    (base, models, chat)
}

/// Probe `/v1/models`. Never fails as a command: transport errors are reported
/// in `error` so the UI can still show the URLs the user should copy.
#[tauri::command]
pub async fn check_api(state: State<'_, AppState>) -> Result<ApiInfo, String> {
    let config = read_config(&state)?
        .ok_or_else(|| "尚未生成配置，请先到「启动控制」保存配置".to_string())?;
    let port = config.port;
    let (base_url, models_url, chat_url) = urls(port);

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(8))
        .build()
        .map_err(|e| e.to_string())?;

    let started = Instant::now();
    let mut req = client.get(&models_url);
    if let Some(key) = crate::api_key::read_key(&state) {
        req = req.bearer_auth(&key);
    }
    match req.send().await {
        Ok(resp) if resp.status().is_success() => {
            let body: serde_json::Value = resp.json().await.unwrap_or(json!({}));
            let model_id = body["data"][0]["id"]
                .as_str()
                .map(|s| s.to_string())
                .filter(|s| !s.is_empty());
            Ok(ApiInfo {
                port,
                base_url,
                models_url,
                chat_url,
                model_id,
                online: true,
                latency_ms: started.elapsed().as_millis() as u64,
                error: None,
            })
        }
        Ok(resp) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            Ok(ApiInfo {
                port,
                base_url,
                models_url,
                chat_url,
                model_id: None,
                online: false,
                latency_ms: started.elapsed().as_millis() as u64,
                error: Some(format!("HTTP {}: {}", status, truncate(&body, 200))),
            })
        }
        Err(e) => Ok(ApiInfo {
            port,
            base_url,
            models_url,
            chat_url,
            model_id: None,
            online: false,
            latency_ms: started.elapsed().as_millis() as u64,
            error: Some(format!("连接失败: {} — 请确认引擎已启动且模型已加载", e)),
        }),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiChatRequest {
    pub port: u16,
    pub model: String,
    pub message: String,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Extra headers, e.g. a session id to enable Basalt's session affinity:
    /// `x-session-id`, `x-llm-flow-id`, `x-claude-code-session-id`.
    #[serde(default)]
    pub headers: Vec<(String, String)>,
}

/// Send one non-streaming chat completion so another agent can verify the API
/// end-to-end without dealing with CORS inside the WebView.
#[tauri::command]
pub async fn test_api_chat(
    state: State<'_, AppState>,
    req: ApiChatRequest,
) -> Result<serde_json::Value, String> {
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", req.port);
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| e.to_string())?;

    let body = json!({
        "model": req.model,
        "messages": [{ "role": "user", "content": req.message }],
        "max_tokens": req.max_tokens.unwrap_or(128),
        "temperature": 0.7,
        "stream": false
    });

    let mut request = client.post(&url).json(&body);
    for (name, value) in &req.headers {
        if name.is_empty() { continue; }
        request = request.header(name.as_str(), value.as_str());
    }
    if let Some(key) = crate::api_key::read_key(&state) {
        request = request.bearer_auth(&key);
    }
    let resp = request
        .send()
        .await
        .map_err(|e| format!("请求失败: {}", e))?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("HTTP {}: {}", status, truncate(&text, 500)));
    }
    serde_json::from_str(&text)
        .map_err(|e| format!("解析响应失败: {} · 原文: {}", e, truncate(&text, 500)))
}

/// One request as reported by Basalt's native stats snapshot.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestRow {
    pub id: String,
    pub endpoint: String,
    pub at_epoch: f64,
    pub duration_s: f64,
    pub finish: String,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub decode_tok_s: Option<f64>,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestSnapshot {
    pub running: usize,
    pub queued: usize,
    pub done: usize,
    pub rows: Vec<RequestRow>,
}

/// Read Basalt's own request history from the first SSE frame of
/// `/api/state/stream`. This is the same source the official stats page uses,
/// so "客户端 / 端点 / 状态 / 词元 / 时长" are real engine figures.
#[tauri::command]
pub async fn fetch_requests(state: State<'_, AppState>) -> Result<RequestSnapshot, String> {
    use futures_util::StreamExt;

    let config = read_config(&state)?
        .ok_or_else(|| "尚未生成配置，请先到「启动控制」保存配置".to_string())?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(6))
        .build()
        .map_err(|e| e.to_string())?;
    let url = format!("http://127.0.0.1:{}/api/state/stream", config.port);
    let mut req = client.get(&url);
    if let Some(key) = crate::api_key::read_key(&state) {
        req = req.bearer_auth(&key);
    }
    let resp = req.send().await.map_err(|e| format!("连接失败: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!("stats HTTP {}", resp.status()));
    }

    // Accumulate until the first blank line terminates the first SSE event.
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let frame = loop {
        match stream.next().await {
            Some(Ok(bytes)) => {
                buf.push_str(&String::from_utf8_lossy(&bytes));
                if let Some(pos) = buf.find("\n\n") {
                    break buf[..pos].to_string();
                }
            }
            Some(Err(e)) => return Err(format!("读取状态流失败: {}", e)),
            None => return Err("状态流提前结束".to_string()),
        }
    };

    let data = frame
        .lines()
        .find_map(|l| l.strip_prefix("data:"))
        .ok_or_else(|| "状态帧缺少 data 字段".to_string())?;
    let v: serde_json::Value =
        serde_json::from_str(data.trim()).map_err(|e| format!("解析状态帧失败: {}", e))?;

    let live = &v["live"];
    let queued = live["queued"].as_u64().unwrap_or(0) as usize;
    let running = v["slots"]
        .as_array()
        .map(|s| s.iter().filter(|x| x["is_processing"].as_bool().unwrap_or(false)).count())
        .unwrap_or(0);

    // In-flight requests are described in live.queue with slot/request info.
    let mut rows: Vec<RequestRow> = Vec::new();
    if let Some(q) = live["queue"].as_array() {
        for item in q {
            rows.push(RequestRow {
                id: item["id"].as_str().unwrap_or("in-flight").to_string(),
                endpoint: item["path"].as_str().unwrap_or("/v1/chat/completions").to_string(),
                at_epoch: item["time"].as_f64().unwrap_or(0.0),
                duration_s: item["duration_s"].as_f64().unwrap_or(0.0),
                finish: "进行中".to_string(),
                prompt_tokens: item["prompt_tokens"].as_u64().unwrap_or(0),
                output_tokens: item["output_tokens"].as_u64().unwrap_or(0),
                decode_tok_s: item["decode_tok_s"].as_f64(),
                active: true,
            });
        }
    }
    // Completed requests: newest first (engine already orders them that way).
    if let Some(reqs) = v["requests"].as_array() {
        for item in reqs {
            rows.push(RequestRow {
                id: item["id"].as_str().unwrap_or("").to_string(),
                endpoint: item["path"].as_str().unwrap_or("").to_string(),
                at_epoch: item["time"].as_f64().unwrap_or(0.0),
                duration_s: item["duration_s"].as_f64().unwrap_or(0.0),
                finish: item["finish"].as_str().unwrap_or("").to_string(),
                prompt_tokens: item["prompt_tokens"].as_u64().unwrap_or(0),
                output_tokens: item["output_tokens"].as_u64().unwrap_or(0),
                decode_tok_s: item["decode_tok_s"].as_f64(),
                active: false,
            });
        }
    }
    let done = rows.iter().filter(|r| !r.active).count();
    Ok(RequestSnapshot { running, queued, done, rows })
}

/// Cheap, CORS-free readiness probe used while the engine is loading weights.
#[tauri::command]
pub fn probe_port(port: u16) -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(800)).is_ok()
}

/// Open a loopback HTTP URL in the user's real default browser.
/// `window.open()` inside a Tauri WebView is unreliable (often swallowed or
/// opened inside the webview), so we delegate to the OS shell instead.
#[tauri::command]
pub fn open_external_url(url: String) -> Result<(), String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("仅允许打开 http/https 地址".to_string());
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::process::Command::new("cmd")
            .creation_flags(CREATE_NO_WINDOW)
            .args(["/C", "start", "", &url])
            .spawn()
            .map_err(|e| format!("打开浏览器失败: {}", e))?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(&url)
            .spawn()
            .map_err(|e| format!("打开浏览器失败: {}", e))?;
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open")
            .arg(&url)
            .spawn()
            .map_err(|e| format!("打开浏览器失败: {}", e))?;
    }

    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    let t: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        format!("{}…", t)
    } else {
        t
    }
}
