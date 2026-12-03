//! Local reverse proxy for Basalt's official Web UI that injects the saved
//! API key into the page's sessionStorage, so the user does not have to paste
//! it on every new browser tab.
//!
//! Why a proxy: the official UI reads `sessionStorage["basalt.key"]` (same
//! origin only) and offers no URL/query way to pre-fill it. A `file://` page
//! cannot write another origin's storage. Serving the official UI through a
//! loopback proxy makes the browser see one origin, so a tiny inline script
//! can set the key before the UI's own app.js reads it.
//!
//! Security: binds to 127.0.0.1 only. The key is injected into the HTML
//! response body (never the URL), and the proxy forwards all API calls to the
//! real engine. No data leaves the machine.

use crate::state::AppState;
use serde::Serialize;
use std::sync::OnceLock;
use tauri::State;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

static PROXY_PORT: OnceLock<u16> = OnceLock::new();

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxyInfo {
    pub port: u16,
    pub url: String,
}

fn http_response(status: &str, body: &[u8], content_type: &str) -> Vec<u8> {
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status, content_type, body.len()
    );
    let mut out = head.into_bytes();
    out.extend_from_slice(body);
    out
}

/// Start (or reuse) the local Web UI proxy. Returns the URL to open.
#[tauri::command]
pub async fn start_web_proxy(state: State<'_, AppState>) -> Result<ProxyInfo, String> {
    if let Some(p) = PROXY_PORT.get() {
        return Ok(ProxyInfo {
            port: *p,
            url: format!("http://127.0.0.1:{}/", p),
        });
    }

    let engine_port: u16 = {
        let path = state.configs_dir().join("basalt_config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("读取配置失败: {}", e))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("配置解析失败: {}", e))?;
        v["server"]["port"].as_u64().unwrap_or(8080) as u16
    };

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("启动本地代理失败: {}", e))?;
    let port = listener.local_addr()
        .map_err(|e| format!("读取代理端口失败: {}", e))?
        .port();
    let _ = PROXY_PORT.set(port);

    // Read key at request time (not only at startup) so key changes take
    // effect without restarting the desktop app.
    let data_dir = state.data_dir.clone();

    tokio::spawn(async move {
        loop {
            let (mut socket, _) = match listener.accept().await {
                Ok(v) => v,
                Err(_) => break,
            };
            let data_dir = data_dir.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 32768];
                let n = match socket.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => return,
                };
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("GET").to_string();
                let mut path = parts.next().unwrap_or("/").to_string();
                // Strip absolute-form URL if a proxy client sends one.
                if path.starts_with("http://") || path.starts_with("https://") {
                    if let Some(pos) = path.find("//") {
                        let rest = &path[pos + 2..];
                        if let Some(slash) = rest.find('/') {
                            path = rest[slash..].to_string();
                        }
                    }
                }

                let key = {
                    let p = data_dir.join("configs").join("api_key.txt");
                    std::fs::read_to_string(p).ok()
                        .and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
                        .filter(|s| !s.is_empty())
                };

                let upstream = format!("127.0.0.1:{}", engine_port);
                let is_stream = path.contains("/stream") || path.contains("events");

                let mut upstream_req = format!("{} {} HTTP/1.1\r\nHost: {}\r\n", method, path, upstream);
                for line in req.lines().skip(1) {
                    if line.is_empty() { break; }
                    let lower = line.to_ascii_lowercase();
                    if lower.starts_with("connection:")
                        || lower.starts_with("proxy-")
                        || lower.starts_with("host:")
                    {
                        continue;
                    }
                    upstream_req.push_str(line);
                    upstream_req.push_str("\r\n");
                }
                if let Some(k) = &key {
                    if !req.to_ascii_lowercase().contains("authorization:") {
                        upstream_req.push_str(&format!("Authorization: Bearer {}\r\n", k));
                    }
                }
                upstream_req.push_str("Connection: close\r\n\r\n");

                let mut stream = match tokio::net::TcpStream::connect(&upstream).await {
                    Ok(s) => s,
                    Err(_) => {
                        let body = b"Basalt engine is not running";
                        let _ = socket.write_all(&http_response("502 Bad Gateway", body, "text/plain; charset=utf-8")).await;
                        return;
                    }
                };
                if stream.write_all(upstream_req.as_bytes()).await.is_err() {
                    return;
                }

                if is_stream {
                    let _ = tokio::io::copy_bidirectional(&mut socket, &mut stream).await;
                    return;
                }

                let mut response = Vec::new();
                if stream.read_to_end(&mut response).await.is_err() {
                    return;
                }

                let header_end = response.windows(4).position(|w| w == b"\r\n\r\n");
                if let Some(he) = header_end {
                    let head = String::from_utf8_lossy(&response[..he]).to_string();
                    let is_html = head.to_ascii_lowercase().contains("text/html");
                    let mut body = response[he + 4..].to_vec();
                    if is_html {
                        if let Some(k) = &key {
                            let script = format!(
                                "<script>try{{sessionStorage.setItem('basalt.key',{});}}catch(e){{}}</script>",
                                serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string())
                            );
                            if let Some(pos) = body.windows(7).position(|w| w == b"</head>") {
                                body.splice(pos..pos, script.as_bytes().iter().copied());
                            } else {
                                let mut merged = script.into_bytes();
                                merged.extend_from_slice(&body);
                                body = merged;
                            }
                        }
                        response = http_response("200 OK", &body, "text/html; charset=utf-8");
                    }
                }
                let _ = socket.write_all(&response).await;
            });
        }
    });

    Ok(ProxyInfo {
        port,
        url: format!("http://127.0.0.1:{}/", port),
    })
}
