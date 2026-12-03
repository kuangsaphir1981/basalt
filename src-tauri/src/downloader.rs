//! Fast, resumable downloader backed by aria2 (multi-connection + resume).
//! Falls back to a simple streaming download if aria2 is unavailable.

use crate::state::AppState;
use futures_util::StreamExt;
use serde::Serialize;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tauri::ipc::Channel;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase", tag = "event", content = "data")]
pub enum FetchEvent {
    Progress {
        downloaded: u64,
        total: u64,
        speed_bps: u64,
        connections: u32,
        engine: String,
    },
    Log { line: String },
    Done { path: String },
    Error { message: String },
}

const ARIA2_URL: &str = "https://github.com/aria2/aria2/releases/download/release-1.37.0/aria2-1.37.0-win-64bit-build1.zip";

fn aria2_path(state: &AppState) -> PathBuf {
    state.data_dir.join("bin").join("aria2c.exe")
}

/// Ensure aria2 binary is present. Downloads it on first use.
async fn ensure_aria2(state: &AppState, on_event: &Channel<FetchEvent>) -> Result<PathBuf, String> {
    let exe = aria2_path(state);
    if exe.exists() {
        return Ok(exe);
    }

    let _ = on_event.send(FetchEvent::Log {
        line: "首次使用，正在下载 aria2 加速下载器...".to_string(),
    });

    let bin_dir = state.data_dir.join("bin");
    std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;
    let zip_path = bin_dir.join("aria2.zip");

    let client = reqwest::Client::builder()
        .user_agent("basalt-desktop/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let response = client.get(ARIA2_URL).send().await.map_err(|e| format!("下载 aria2 失败: {}", e))?;
    if !response.status().is_success() {
        return Err(format!("下载 aria2 失败，HTTP {}", response.status()));
    }
    let bytes = response.bytes().await.map_err(|e| e.to_string())?;
    std::fs::write(&zip_path, &bytes).map_err(|e| e.to_string())?;

    // Extract with the zip crate (same approach as engine.rs).
    let file = File::open(&zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    for i in 0..archive.len() {
        let mut item = archive.by_index(i).map_err(|e| e.to_string())?;
        let name = item.enclosed_name().map(|p| p.to_path_buf());
        if let Some(name) = name {
            if name.file_name().and_then(|n| n.to_str()) == Some("aria2c.exe") {
                let mut out = File::create(&exe).map_err(|e| e.to_string())?;
                std::io::copy(&mut item, &mut out).map_err(|e| e.to_string())?;
                break;
            }
        }
    }
    let _ = std::fs::remove_file(&zip_path);

    if !exe.exists() {
        return Err("aria2 解压失败".to_string());
    }
    let _ = on_event.send(FetchEvent::Log { line: "aria2 就绪".to_string() });
    Ok(exe)
}

/// Parse an aria2 progress line like:
/// [#d07997 10GiB/18GiB(59%) CN:8 DL:120MiB]
/// or with extra trailing parts: [#id 10GiB/18GiB(59%) CN:8 DL:120MiB][FileAlloc:...]
fn parse_progress(line: &str) -> Option<(u64, u64, u32, u64)> {
    fn parse_size(v: &str) -> Option<u64> {
        let v = v.trim();
        if v.is_empty() { return None; }
        // Split trailing unit letter from the numeric part (e.g. "10GiB" -> "10", "G").
        let unit_start = v.find(|c: char| c.is_ascii_alphabetic())?;
        let (num, unit) = v.split_at(unit_start);
        let n: f64 = num.parse().ok()?;
        let u = &v[unit_start..].to_ascii_uppercase();
        let mult = if u.starts_with('T') { 1024.0_f64.powi(4) }
            else if u.starts_with('G') { 1024.0_f64.powi(3) }
            else if u.starts_with('M') { 1024.0_f64.powi(2) }
            else if u.starts_with('K') { 1024.0 }
            else { 1.0 };
        Some((n * mult) as u64)
    }

    // Locate a progress block: either "[#id ...]" or "[FileAlloc:#id ...]".
    let (start, parts_offset) = if let Some(s) = line.find("[#") {
        (s + 2, 1)
    } else if let Some(s) = line.find("[FileAlloc:#") {
        (s + "[FileAlloc:#".len(), 1)
    } else {
        return None;
    };
    let rest = &line[start..];
    let end = rest.find(']')?;
    let inner = &rest[..end];
    let parts: Vec<&str> = inner.split_whitespace().collect();
    if parts.len() < parts_offset + 1 { return None; }

    // parts[0] is the gid, parts[1] is "10GiB/18GiB(59%)".
    let ratio = parts[parts_offset];
    let (dl, total_part) = ratio.split_once('/')?;
    // total may carry a "(59%)" suffix -> strip it.
    let total_clean = total_part.split('(').next().unwrap_or(total_part);

    let downloaded = parse_size(dl)?;
    let total = parse_size(total_clean)?;
    let mut connections = 0u32;
    let mut speed = 0u64;
    for p in &parts[parts_offset + 1..] {
        if let Some(v) = p.strip_prefix("CN:") { connections = v.parse().unwrap_or(0); }
        if let Some(v) = p.strip_prefix("DL:") { speed = parse_size(v).unwrap_or(0); }
    }
    Some((downloaded, total, connections, speed))
}

/// Download via aria2 with 16 connections and resume support.
async fn download_with_aria2(
    state: &AppState,
    url: &str,
    target: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<(), String> {
    let exe = ensure_aria2(state, on_event).await?;
    let dir = target.parent().ok_or_else(|| "无效的输出路径".to_string())?;
    let filename = target.file_name().and_then(|n| n.to_str()).ok_or_else(|| "无效的文件名".to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;

    let _ = on_event.send(FetchEvent::Log {
        line: "使用 aria2 多线程加速下载（16 连接，支持断点续传）".to_string(),
    });

    // On resume, aria2 reports *session* bytes (e.g. 28% of the remaining
    // chunk), while the model list shows *total* on-disk progress (98.7%).
    // To keep one consistent percentage everywhere, measure the real file on
    // disk for progress and use aria2 only for speed/connection count.
    let pre_existing = if target.exists() {
        std::fs::metadata(target).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };
    // Expected total: aria2's session total + bytes already on disk. Updated
    // from the first progress line so we do not depend on the model preset.
    let mut total_bytes: u64 = 0;

    let mut cmd = Command::new(&exe);
    crate::process_util::no_window(&mut cmd);
    let mut child = cmd
        .args([
            "-x16", "-s16", "-k10M",        // 16 connections, 10MiB chunks
            "-c",                            // continue (resume)
            "--max-tries=10",
            "--retry-wait=3",
            "--timeout=60",
            "--console-log-level=warn",
            "--summary-interval=1",
            "--file-allocation=none",        // avoid slow preallocation
            "--quiet=false",
            "-d", &dir.to_string_lossy(),
            "-o", filename,
            url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("启动 aria2 失败: {}", e))?;

    let stdout = child.stdout.take();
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
    let stderr = child.stderr.take();
    std::thread::spawn(move || {
        use std::io::BufRead;
        if let Some(err) = stderr {
            for line in std::io::BufReader::new(err).lines() {
                if let Ok(l) = line { let _ = tx.send(l); }
            }
        }
    });

    while let Some(line) = rx.recv().await {
        if let Some((_session_dl, session_total, connections, speed)) = parse_progress(&line) {
            // aria2's percentage on a resumed run can be computed on the
            // remaining chunk only (e.g. 28% of the last 1.6GiB), while the
            // model list shows total on-disk progress (98.7%). Unify on total
            // progress so the live panel matches the list:
            //   downloaded = real file size on disk (authoritative)
            //   total      = aria2's full size if it already covers the file,
            //                otherwise pre-existing bytes + session total.
            let on_disk = std::fs::metadata(target).map(|m| m.len()).unwrap_or(pre_existing);
            let full_total = if session_total >= on_disk {
                session_total
            } else {
                pre_existing.saturating_add(session_total)
            };
            if full_total > total_bytes { total_bytes = full_total; }
            let total = if total_bytes > 0 { total_bytes } else { on_disk };
            let downloaded = if total > 0 { on_disk.min(total) } else { on_disk };
            let _ = on_event.send(FetchEvent::Progress {
                downloaded, total, speed_bps: speed, connections, engine: "aria2".to_string(),
            });
        } else if line.contains("Download Complete") || line.contains("download finished") {
            let _ = on_event.send(FetchEvent::Log { line: "下载完成".to_string() });
        } else if !line.trim().is_empty() {
            let _ = on_event.send(FetchEvent::Log { line });
        }
    }

    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("aria2 下载失败，退出码: {}", status));
    }
    if !target.exists() {
        return Err("下载完成但文件不存在".to_string());
    }
    Ok(())
}

/// Fallback: single-threaded streaming download with basic resume.
async fn download_with_reqwest(
    url: &str,
    target: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<(), String> {
    let _ = on_event.send(FetchEvent::Log {
        line: "aria2 不可用，使用单线程下载（支持断点续传）".to_string(),
    });

    let client = reqwest::Client::builder()
        .user_agent("basalt-desktop/0.1")
        .build()
        .map_err(|e| e.to_string())?;

    let mut request = client.get(url);
    let mut downloaded = 0u64;
    if target.exists() {
        downloaded = std::fs::metadata(target).map(|m| m.len()).unwrap_or(0);
        if downloaded > 0 {
            request = request.header("Range", format!("bytes={}-", downloaded));
        }
    }

    let response = request.send().await.map_err(|e| format!("下载失败: {}", e))?;
    if !response.status().is_success() && response.status().as_u16() != 206 {
        return Err(format!("下载失败，HTTP {}", response.status()));
    }

    let total = response.content_length().unwrap_or(0) + downloaded;
    let mut file = if downloaded > 0 {
        let f = std::fs::OpenOptions::new().append(true).open(target).map_err(|e| e.to_string())?;
        f
    } else {
        File::create(target).map_err(|e| e.to_string())?
    };
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        file.write_all(&chunk).map_err(|e| e.to_string())?;
        downloaded += chunk.len() as u64;
        let _ = on_event.send(FetchEvent::Progress {
            downloaded, total, speed_bps: 0, connections: 1, engine: "http".to_string(),
        });
    }
    file.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Main entry point: download a URL to a target path with acceleration + resume.
pub async fn fetch_file(
    state: &AppState,
    url: &str,
    target: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<(), String> {
    fetch_file_inner(state, url, target, on_event, true).await
}

/// Like fetch_file but does not emit a Done event (for callers that post-process).
pub async fn fetch_file_silent(
    state: &AppState,
    url: &str,
    target: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<(), String> {
    fetch_file_inner(state, url, target, on_event, false).await
}

async fn fetch_file_inner(
    state: &AppState,
    url: &str,
    target: &Path,
    on_event: &Channel<FetchEvent>,
    emit_done: bool,
) -> Result<(), String> {
    // Try aria2 first; fall back to reqwest if anything fails.
    match download_with_aria2(state, url, target, on_event).await {
        Ok(()) => {
            if emit_done {
                let _ = on_event.send(FetchEvent::Done {
                    path: target.to_string_lossy().to_string(),
                });
            }
            return Ok(());
        }
        Err(e) => {
            let _ = on_event.send(FetchEvent::Log {
                line: format!("aria2 失败({})，回退到内置下载", e),
            });
        }
    }
    download_with_reqwest(url, target, on_event).await?;
    if emit_done {
        let _ = on_event.send(FetchEvent::Done {
            path: target.to_string_lossy().to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_aria2_progress() {
        let cases = [
            ("[#d07997 10GiB/18GiB(59%) CN:8 DL:120MiB]", 10, 18, 8, 120),
            (" [#abc 1.5GiB/19GiB(7%) CN:16 DL:80MiB]", 1, 19, 16, 80),
            ("[#x 500MiB/2GiB(25%) CN:4 DL:10MiB][FileAlloc:#x 1GiB/2GiB]", 0, 2, 4, 10),
            ("[FileAlloc:#x 14GiB/19GiB(73%)]", 14, 19, 0, 0),
        ];
        for (line, edl, etotal, ecn, espeed) in cases {
            let got = parse_progress(line).unwrap_or_else(|| panic!("解析失败: {}", line));
            let gb = 1024.0 * 1024.0 * 1024.0;
            let mb = 1024.0 * 1024.0;
            assert!((got.0 as f64 / gb - edl as f64).abs() < 1.5, "downloaded: {:?}", got);
            assert!((got.1 as f64 / gb - etotal as f64).abs() < 1.5, "total: {:?}", got);
            assert_eq!(got.2, ecn, "connections");
            assert_eq!(got.3, espeed * mb as u64, "speed");
        }
    }
}
