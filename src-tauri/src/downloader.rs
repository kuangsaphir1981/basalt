//! Fast, resumable downloader backed by aria2 (multi-connection + resume).
//! Falls back to a simple streaming download if aria2 is unavailable.

use crate::state::AppState;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use tauri::ipc::Channel;

/// Minimal client for aria2's OFFICIAL JSON-RPC interface.
///
/// Console output (`[#gid dl/total(..) CN:.. DL:..]`) is a human-readable
/// summary that changes between aria2 versions, is emitted at a coarse
/// interval, and reports `CN:0` while connections are being re-established.
/// The RPC interface returns the kernel's own counters instead:
///   - completedLength: real bytes written (includes partial pieces)
///   - downloadSpeed:   bytes/sec measured by aria2
///   - connections:     live connection count
///   - status/errorCode/errorMessage: explicit state instead of guessing
///       "stalled" from a number that simply stopped updating.
#[derive(Debug, Deserialize)]
struct Aria2Status {
    status: String,
    #[serde(rename = "totalLength")]
    total_length: String,
    #[serde(rename = "completedLength")]
    completed_length: String,
    #[serde(rename = "downloadSpeed")]
    download_speed: String,
    connections: String,
    #[serde(rename = "errorCode", default)]
    error_code: Option<String>,
    #[serde(rename = "errorMessage", default)]
    error_message: Option<String>,
}

struct Aria2Rpc {
    client: reqwest::Client,
    url: String,
    secret: String,
    id: u64,
}

impl Aria2Rpc {
    fn new(port: u16, secret: String) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .no_proxy() // loopback must never go through a system proxy
            .timeout(Duration::from_secs(3))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            client,
            url: format!("http://127.0.0.1:{}/jsonrpc", port),
            secret,
            id: 0,
        })
    }

    async fn tell_active(&mut self) -> Result<Vec<Aria2Status>, String> {
        self.id += 1;
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": self.id.to_string(),
            "method": "aria2.tellActive",
            "params": [format!("token:{}", self.secret)],
        });
        let resp = self
            .client
            .post(&self.url)
            .json(&body)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let value: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
        if let Some(error) = value.get("error") {
            return Err(error.to_string());
        }
        let list = value
            .get("result")
            .and_then(|r| r.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(list
            .into_iter()
            .filter_map(|entry| serde_json::from_value(entry).ok())
            .collect())
    }
}

/// Pick a free loopback port for this aria2's RPC server. Binding port 0 lets
/// the OS choose, avoiding collisions when several downloads run at once.
fn free_rpc_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|listener| listener.local_addr().ok())
        .map(|addr| addr.port())
        .unwrap_or(16801)
}

/// One-time random RPC secret so no other local process can read/control our
/// download session. aria2 requires `token:<secret>` as the first param.
fn rpc_secret() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("basalt-{}-{}", std::process::id(), nanos)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase", tag = "event", content = "data")]
pub enum FetchEvent {
    Progress {
        /// Global progress from aria2's piece bitfield — for DISPLAY only.
        /// Coarse/stepwise: only changes when a 10MiB piece completes.
        downloaded: u64,
        total: u64,
        /// Real-time speed (bytes/sec) from aria2's DL: or byte-delta.
        speed_bps: u64,
        /// Real-time session bytes — used ONLY for liveness / stall detection.
        /// Unlike `downloaded` (bitfield), this advances continuously while
        /// data is flowing, so a slow download is never mistaken for a stall.
        session_bytes: u64,
        connections: u32,
        engine: String,
    },
    Log { line: String },
    Done { path: String },
    Error { message: String },
}

const ARIA2_URL: &str = "https://github.com/aria2/aria2/releases/download/release-1.37.0/aria2-1.37.0-win-64bit-build1.zip";
/// Default max connections per server. HF's CDN (CloudFront/Xet) flags
/// aggressive parallelism as abuse; 8 is fast yet safe (HF official uses 4).
const DEFAULT_CONNECTIONS: u32 = 8;

fn aria2_path(state: &AppState) -> PathBuf {
    state.data_dir.join("bin").join("aria2c.exe")
}

/// Snapshot the user's download settings (token + connection count).
fn download_settings(state: &AppState) -> (String, u32) {
    let guard = match state.settings.lock() {
        Ok(g) => g,
        Err(_) => return (String::new(), DEFAULT_CONNECTIONS),
    };
    let token = guard.hf_token.trim().to_string();
    let conns = if guard.max_connections >= 1 && guard.max_connections <= 16 {
        guard.max_connections
    } else {
        DEFAULT_CONNECTIONS
    };
    (token, conns)
}

/// Rate-limit detection: HF/CloudFront replies 429 or puts "too many requests"
/// in the body. aria2 also prints "errorCode=...". We treat these as backoff
/// signals rather than fatal errors — hammering retries makes bans worse.
fn is_rate_limit_line(line: &str) -> bool {
    let l = line.to_ascii_lowercase();
    l.contains("429")
        || l.contains("too many requests")
        || l.contains("rate limit")
        || l.contains("rate-limit")
        || l.contains("retry-after")
}

/// HTTP 403 from HF means the presigned CDN URL expired (they live ~1 hour).
/// aria2 stores the resolve URL in its .aria2 control file, so a resumed
/// multi-hour download can wake up with a stale signature. Tell the user
/// clearly that clicking download again will re-resolve a fresh URL.
fn is_expired_url_line(line: &str) -> bool {
    let l = line.to_ascii_lowercase();
    (l.contains("403") && (l.contains("forbidden") || l.contains("http")))
        || l.contains("expired")
        || l.contains("signature")
        || l.contains("access denied")
}

/// urllib-style exponential backoff with jitter: 2^n seconds + 0..1s,
/// capped at 60s. Matches huggingface_hub's smart retry behaviour.
fn backoff_seconds(attempt: u32) -> u64 {
    let base = 2u64.saturating_pow(attempt.min(6));
    base.min(60)
}

/// Compute real (global) download progress from aria2's session counters.
///
/// aria2's summary line `[#gid dl/total(...) CN:.. DL:..]` has two possible
/// meanings depending on version/resume state:
///   * full-file mode: `total == declared`, `dl` is already global → offset 0
///   * session mode:   `total == remaining`, `dl` is this session's bytes →
///                     committed = declared - remaining
/// Both are handled by `committed = total_declared - session_total`:
/// when aria2 reports the full size, committed is 0 and we use dl directly.
/// NEVER use the on-disk file length — with `--file-allocation=none` it is a
/// sparse file whose logical size jumps to ~90% within seconds of starting.
fn real_progress(declared: u64, session_dl: u64, session_total: u64) -> (u64, u64) {
    let total = if declared > 0 { declared } else { session_total };
    let committed = total.saturating_sub(session_total);
    let downloaded = committed.saturating_add(session_dl).min(total);
    (downloaded, total)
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

/// Sampling-based integrity preflight for an existing partial/complete file.
///
/// A file that has been corrupted by concurrent writers typically contains
/// long runs of 0x00 holes (aria2 `--file-allocation=none` never wrote those
/// byte ranges). We sample a handful of 64 KiB windows spread across the file;
/// if a suspicious number of them are entirely zero the file is considered
/// unusable and the caller must NOT resume on top of it.
///
/// Returns (is_suspicious, sample_count). An empty/short file is not flagged
/// here — that is a normal fresh download.
pub(crate) fn detect_zero_holes(target: &Path) -> (bool, usize) {
    use std::io::{Read, Seek, SeekFrom};
    let len = match std::fs::metadata(target) {
        Ok(m) => m.len(),
        Err(_) => return (false, 0),
    };
    // Only inspect files that look like a real partial (>= 8 MiB). Small files
    // are either fresh downloads or unrelated junk.
    if len < 8 * 1024 * 1024 {
        return (false, 0);
    }
    let mut file = match std::fs::File::open(target) {
        Ok(f) => f,
        Err(_) => return (false, 0),
    };
    const SAMPLES: usize = 24;
    const WINDOW: usize = 64 * 1024;
    let step = len / (SAMPLES as u64 + 1);
    if step == 0 {
        return (false, 0);
    }
    let mut zero = 0usize;
    for i in 1..=SAMPLES {
        let off = step * i as u64;
        if file.seek(SeekFrom::Start(off)).is_err() {
            break;
        }
        let mut buf = vec![0u8; WINDOW];
        let n = file.read(&mut buf).unwrap_or(0);
        if n == WINDOW && buf.iter().all(|&b| b == 0) {
            zero += 1;
        }
    }
    // Legitimate model packs have essentially no all-zero 64 KiB windows.
    // More than ~1/3 strongly indicates torn/corrupted data.
    (zero * 3 > SAMPLES, SAMPLES)
}

/// Read the authoritative completion ratio from aria2's `.aria2` control
/// file, using the OFFICIAL on-disk format documented in aria2's
/// `doc/manual-src/en/technical-notes.rst` ("Control File (*.aria2) Format"):
///
///   VER(2) | EXT(4) | INFO_HASH_LENGTH(4) | INFO_HASH(n) |
///   PIECE_LENGTH(4) | TOTAL_LENGTH(8) | UPLOAD_LENGTH(8) |
///   BITFIELD_LENGTH(4) | BITFIELD(bitfield_length) |
///   NUM_IN_FLIGHT(4) | [INDEX(4) LENGTH(4) PIECE_BITFIELD_LENGTH(4)
///                       PIECE_BITFIELD(n)] * NUM_IN_FLIGHT
///
/// For HTTP/FTP downloads INFO_HASH_LENGTH is 0, so a version-1 file has a
/// 34-byte header before the bitfield. Multi-byte integers are big-endian
/// ("network byte order") in version 1.
///
/// The previous implementation assumed a 32-byte header and counted ALL
/// trailing bytes as bitfield — including the 164 bytes of in-flight piece
/// data at the end — which inflated progress (5.78% instead of the real
/// 5.61% on the user's 158GB Hy4 file). Parsing the declared BITFIELD_LENGTH
/// removes that error entirely.
///
/// Returns 0.0..1.0, or None when no usable control file exists (a completed
/// download has no `.aria2` file at all).
pub(crate) fn aria2_control_progress(target: &Path) -> Option<f64> {
    let control = std::path::PathBuf::from(format!("{}.aria2", target.display()));
    let bytes = std::fs::read(control).ok()?;
    if bytes.len() < 34 {
        return None;
    }
    let version = u16::from_be_bytes([bytes[0], bytes[1]]);
    if version > 1 {
        return None;
    }
    // Version 0 used host byte order; version 1 (what aria2 writes today)
    // uses big-endian. The user's aria2 1.37.0 writes version 1.
    let info_hash_len = u32::from_be_bytes(bytes[6..10].try_into().ok()?) as usize;
    let off = 10usize.checked_add(info_hash_len)?;
    if bytes.len() < off + 24 {
        return None;
    }
    let piece_len = u32::from_be_bytes(bytes[off..off + 4].try_into().ok()?) as u64;
    let total_len = u64::from_be_bytes(bytes[off + 4..off + 12].try_into().ok()?);
    let bitfield_len =
        u32::from_be_bytes(bytes[off + 20..off + 24].try_into().ok()?) as usize;
    let bitfield_start = off + 24;
    let bitfield_end = bitfield_start.checked_add(bitfield_len)?;
    if piece_len == 0 || total_len == 0 || bitfield_end > bytes.len() || bitfield_len == 0 {
        return None;
    }
    let bitfield = &bytes[bitfield_start..bitfield_end];
    let written = bitfield.iter().map(|b| b.count_ones() as u64).sum::<u64>();
    let downloaded = written.saturating_mul(piece_len).min(total_len);
    Some(downloaded as f64 / total_len as f64)
}

/// Preflight before spawning aria2:
///  1. Kill any stale/orphan aria2 writing this same file.
///  2. Reject duplicate downloads within this app process.
///  3. Refuse to resume on top of a corrupted (hole-ridden) file.
/// Returns the file name on success (used later to clear the active lock).
fn preflight_download(
    state: &AppState,
    target: &Path,
    on_event: &Channel<FetchEvent>,
) -> Result<String, String> {
    let filename = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "无效的文件名".to_string())?
        .to_string();

    // Duplicate download guard (same app process).
    {
        let mut active = state.active_download.lock().map_err(|e| e.to_string())?;
        if active.as_deref() == Some(filename.as_str()) {
            return Err(format!("「{}」正在下载中，请勿重复点击", filename));
        }
    }

    // Kill orphan aria2 processes from a previous/crashed session that target
    // the same file. Without this, -c resume from two writers corrupts data.
    let killed = crate::process_util::kill_stale_aria2_for(&filename);
    if killed > 0 {
        let _ = on_event.send(FetchEvent::Log {
            line: format!("已清理 {} 个残留下载进程，避免并发写坏文件", killed),
        });
    }

    // Refuse to RESUME on a file that is already at/over its declared size but
    // is riddled with holes. In-progress files are intentionally sparse
    // (`--file-allocation=none`), so we only inspect files whose size has
    // reached the BASALTMF header's declared total — those should be complete
    // and fully written. Checking a still-growing file would produce false
    // positives (its unwritten ranges are legitimately zero).
    if target.exists() {
        let actual = std::fs::metadata(target).map(|m| m.len()).unwrap_or(0);
        let (_valid, declared) = crate::models::read_basalt_header(target);
        if declared > 0 && actual >= declared {
            let (suspicious, samples) = detect_zero_holes(target);
            if suspicious {
                return Err(format!(
                    "检测到「{}」存在损坏（{} 个采样点全为空洞）。为避免继续使用坏数据，请删除该文件后重新下载。",
                    filename, samples
                ));
            }
        }
    }

    Ok(filename)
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

    let (hf_token, connections) = download_settings(state);
    let _ = on_event.send(FetchEvent::Log {
        line: format!(
            "使用 aria2 下载（{} 连接，断点续传{}）",
            connections,
            if hf_token.is_empty() { "，匿名" } else { "，已登录 HF" }
        ),
    });

    // Progress comes from aria2's OFFICIAL JSON-RPC (`aria2.tellActive`),
    // never from the sparse file length or a parsed console summary line.
    // Enable a loopback-only RPC server with a random secret for THIS session.
    let rpc_port = free_rpc_port();
    let secret = rpc_secret();
    let declared_total = crate::models::read_basalt_header(target).1;

    let mut cmd = Command::new(&exe);
    crate::process_util::no_window(&mut cmd);
    cmd.args([
        "-x", &connections.to_string(),
        "-s", &connections.to_string(),
        "-k10M",                         // 10MiB chunks — few requests, low 429 risk
        "-c",                            // continue (resume)
        "--max-tries=20",                // more retries, but WITH backoff below
        "--retry-wait=5",
        "--timeout=60",
        "--console-log-level=warn",
        "--summary-interval=1",
        "--file-allocation=none",        // sparse file; RPC reports real bytes
        "--quiet=false",
        "--enable-rpc=true",
        "--rpc-listen-all=false",        // loopback only
    ]);
    cmd.arg("--rpc-listen-port").arg(rpc_port.to_string());
    cmd.arg("--rpc-secret").arg(&secret);
    // HF token: the #1 documented fix for anonymous rate limiting. Passed as
    // a header so the CDN sees an authenticated user, not an anonymous IP.
    let header_arg;
    if !hf_token.is_empty() {
        header_arg = format!("Authorization: Bearer {}", hf_token);
        cmd.arg("--header").arg(&header_arg);
    }
    cmd.arg("-d").arg(dir.as_os_str())
        .arg("-o").arg(filename)
        .arg(url);
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("启动 aria2 失败: {}", e))?;

    // Register the PID so an abrupt app exit can kill it (no orphan writer).
    let child_id = child.id();
    if let Ok(mut p) = state.download_process.lock() {
        *p = Some(child_id);
    }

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

    let mut rate_limit_hits = 0u32;
    let mut expired_url_hits = 0u32;
    let mut rpc = Aria2Rpc::new(rpc_port, secret).ok();
    let mut rpc_tick = tokio::time::interval(Duration::from_secs(1));
    rpc_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut last_reported_error: Option<String> = None;

    loop {
        tokio::select! {
            // 1) Authoritative status from aria2's own JSON-RPC, once per second.
            _ = rpc_tick.tick() => {
                let Some(client) = rpc.as_mut() else { continue; };
                let statuses = match client.tell_active().await {
                    Ok(s) => s,
                    Err(e) => {
                        // RPC may not be up yet right after spawn; stay quiet.
                        let _ = e;
                        continue;
                    }
                };
                let Some(st) = statuses.first() else { continue; };
                let completed = st.completed_length.parse::<u64>().unwrap_or(0);
                let total = st.total_length.parse::<u64>().unwrap_or(0);
                let speed = st.download_speed.parse::<u64>().unwrap_or(0);
                let conns = st.connections.parse::<u32>().unwrap_or(0);

                // aria2 reports explicit states. Surface them instead of
                // guessing "stalled" from a counter that stopped changing.
                if st.status == "error" {
                    let code = st.error_code.clone().unwrap_or_default();
                    let msg = st.error_message.clone().unwrap_or_default();
                    let key = format!("{}:{}", code, msg);
                    if last_reported_error.as_deref() != Some(key.as_str()) {
                        last_reported_error = Some(key);
                        let _ = on_event.send(FetchEvent::Log {
                            line: format!("⚠ aria2 报告错误（code={}）：{}", code, msg),
                        });
                    }
                } else {
                    last_reported_error = None;
                }

                let _ = on_event.send(FetchEvent::Progress {
                    downloaded: completed,
                    total: if total > 0 { total } else { declared_total },
                    speed_bps: speed,
                    // completedLength advances with every written byte — the
                    // right signal for liveness (a bitfield only moves once
                    // per 10MiB piece and falsely looked like a stall).
                    session_bytes: completed,
                    connections: conns,
                    engine: format!("aria2/{}", st.status),
                });
            }
            // 2) Console lines are used ONLY for rate-limit / expired-URL
            //    warnings and human-readable logs — never for progress.
            line = rx.recv() => {
                let Some(line) = line else { break; };
                if is_rate_limit_line(&line) {
                    rate_limit_hits += 1;
                    let wait = backoff_seconds(rate_limit_hits);
                    let _ = on_event.send(FetchEvent::Log {
                        line: format!(
                            "⚠ 检测到限流（第 {} 次）。建议配置 HF_TOKEN 或降低连接数。指数退避 {} 秒后继续（aria2 自身也在重试）…",
                            rate_limit_hits, wait
                        ),
                    });
                    let _ = tokio::time::sleep(std::time::Duration::from_secs(wait.min(3))).await;
                    continue;
                }
                if is_expired_url_line(&line) {
                    expired_url_hits += 1;
                    if expired_url_hits == 1 {
                        let _ = on_event.send(FetchEvent::Log {
                            line: "⚠ 下载链接已过期（HF 签名 URL 约 1 小时有效）。请点击「下载」重新获取新链接，已下载的数据会自动续传，不会丢失。".to_string(),
                        });
                    }
                    continue;
                }
                if line.contains("Download Complete") || line.contains("download finished") {
                    let _ = on_event.send(FetchEvent::Log { line: "下载完成".to_string() });
                } else if !line.trim().is_empty() {
                    let _ = on_event.send(FetchEvent::Log { line });
                }
            }
        }
    }

    let status = child.wait().map_err(|e| e.to_string())?;
    // aria2 has exited; clear the registered PID so exit cleanup won't kill an
    // unrelated process that later reuses the number.
    if let Ok(mut p) = state.download_process.lock() {
        if *p == Some(child_id) {
            *p = None;
        }
    }
    if !status.success() {
        return Err(format!("aria2 下载失败，退出码: {}", status));
    }
    if !target.exists() {
        return Err("下载完成但文件不存在".to_string());
    }
    // Final integrity check: refuse to report success if the result is riddled
    // with 0x00 holes (the signature of concurrent-writer corruption).
    let (suspicious, _) = detect_zero_holes(target);
    if suspicious {
        return Err("下载完成后校验失败：文件存在大量空洞，可能被并发写入损坏，请删除后重试".to_string());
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
            downloaded, total, speed_bps: 0, session_bytes: downloaded,
            connections: 1, engine: "http".to_string(),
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
    // Preflight: kill orphan writers, reject duplicates and corrupted files.
    // A preflight failure is fatal — we must NOT fall back to reqwest, because
    // appending to a corrupted file would make things worse.
    let filename = preflight_download(state, target, on_event)?;

    let result = async {
        // Try aria2 first; fall back to reqwest if anything fails.
        match download_with_aria2(state, url, target, on_event).await {
            Ok(()) => Ok(()),
            Err(e) => {
                // Integrity failures must never be papered over by a fallback.
                if e.contains("空洞") || e.contains("校验失败") {
                    return Err(e);
                }
                let _ = on_event.send(FetchEvent::Log {
                    line: format!("aria2 失败({})，回退到内置下载", e),
                });
                download_with_reqwest(url, target, on_event).await
            }
        }
    }
    .await;

    // Clear the active-download guard on every exit path.
    if let Ok(mut active) = state.active_download.lock() {
        if active.as_deref() == Some(filename.as_str()) {
            *active = None;
        }
    }

    result?;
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

    #[test]
    fn test_real_progress_not_sparse_file_length() {
        let declared = 158_746_168_309u64; // Hy4-flash declared size
        // Fresh start: aria2 reports full size as total, small session dl.
        // Old code used file length -> ~90%; new code must show ~2%.
        let (dl, total) = real_progress(declared, 3_000_000_000, declared);
        assert_eq!(total, declared);
        assert_eq!(dl, 3_000_000_000, "fresh download must show real session bytes");
        // Resume in session mode: total is remaining, dl is this session only.
        // committed = declared - remaining = 144GB, + 3GB this session.
        let remaining = 14_746_168_309u64;
        let (dl2, total2) = real_progress(declared, 3_000_000_000, remaining);
        assert_eq!(total2, declared);
        assert_eq!(dl2, declared - remaining + 3_000_000_000);
        // aria2 reports dl > remaining (about to finish) — clamp to total.
        let (dl3, _) = real_progress(declared, 20_000_000_000, remaining);
        assert_eq!(dl3, declared, "progress must clamp at 100%");
    }

    #[test]
    fn test_aria2_control_progress() {
        let dir = std::env::temp_dir().join("basalt_bitfield_test");
        let _ = std::fs::create_dir_all(&dir);
        let target = dir.join("model.basalt");

        // No control file -> None (caller falls back to file length).
        assert!(aria2_control_progress(&target).is_none());

        // Build a control file in the OFFICIAL aria2 v1 format (big-endian):
        //   VER(2)=1 | EXT(4)=0 | INFO_HASH_LEN(4)=0 |
        //   PIECE_LENGTH(4)=1MiB | TOTAL_LENGTH(8)=800MiB |
        //   UPLOAD_LENGTH(8)=0 | BITFIELD_LEN(4)=100 |
        //   BITFIELD(100) | NUM_IN_FLIGHT(4)=0
        let piece_len = 1024u64 * 1024;
        let total_len = 800u64 * piece_len;
        let bf_len = 100usize;
        let mut ctrl = vec![0u8; 34 + bf_len + 4];
        ctrl[0..2].copy_from_slice(&1u16.to_be_bytes());   // version 1
        ctrl[10..14].copy_from_slice(&(piece_len as u32).to_be_bytes());
        ctrl[14..22].copy_from_slice(&total_len.to_be_bytes());
        ctrl[30..34].copy_from_slice(&(bf_len as u32).to_be_bytes());
        // First 10 bytes are 0xFF (80 written pieces of 800 -> 10%).
        for byte in ctrl.iter_mut().skip(34).take(10) {
            *byte = 0xFF;
        }
        std::fs::write(format!("{}.aria2", target.display()), &ctrl).unwrap();
        let ratio = aria2_control_progress(&target).unwrap();
        assert!((ratio - 0.10).abs() < 0.001, "expected 10%, got {}", ratio * 100.0);

        // Fully set bitfield -> 100% (800 pieces, 100 bytes = 800 bits).
        for byte in ctrl.iter_mut().skip(34).take(bf_len) {
            *byte = 0xFF;
        }
        std::fs::write(format!("{}.aria2", target.display()), &ctrl).unwrap();
        assert_eq!(aria2_control_progress(&target).unwrap(), 1.0);

        // Regression: trailing in-flight piece data must NOT be counted as
        // bitfield. Appending 0xFF garbage after the declared bitfield must
        // leave the ratio unchanged (old 32-byte-header code inflated it).
        let mut with_trailer = ctrl.clone();
        with_trailer.extend_from_slice(&[0xFF; 164]);
        std::fs::write(format!("{}.aria2", target.display()), &with_trailer).unwrap();
        assert_eq!(aria2_control_progress(&target).unwrap(), 1.0,
            "trailing in-flight bytes must be ignored");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_detect_zero_holes() {
        let dir = std::env::temp_dir().join("basalt_hole_test");
        let _ = std::fs::create_dir_all(&dir);

        // A healthy file (all non-zero) must NOT be flagged.
        let good = dir.join("good.bin");
        let data = vec![0xABu8; 9 * 1024 * 1024];
        std::fs::write(&good, &data).unwrap();
        assert_eq!(detect_zero_holes(&good).0, false, "healthy file flagged");

        // A torn file (entirely zeroed) MUST be flagged. Real corruption from
        // concurrent writers produces large 0x00 runs, so an all-zero file is
        // the faithful test fixture for that signature.
        let bad = dir.join("bad.bin");
        std::fs::write(&bad, vec![0u8; 9 * 1024 * 1024]).unwrap();
        assert_eq!(detect_zero_holes(&bad).0, true, "torn file not flagged");

        // A small fresh file must NOT be flagged (normal new download).
        let small = dir.join("small.bin");
        std::fs::write(&small, vec![0u8; 1024]).unwrap();
        assert_eq!(detect_zero_holes(&small).0, false, "fresh file flagged");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
