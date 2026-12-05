//! Hardware auto-tuning via Basalt's official `basalt-probe` tool.
//!
//! `basalt-probe` benchmarks the MACHINE (GPU copy rate, CPU expert timing)
//! and prints suggested hardware parameters (e.g. --pool-workers). It is NOT a
//! per-model optimization plan: official per-model recommendations (KV family,
//! context ceiling, expert-cache) live in `suggest.rs`. It is manual: it changes
//! and saves nothing. Some runtimes do not expose PROBE (Inkling 2 Mini reports
//! "has no probe"); that is normal and does not affect the recommendations.

use crate::engine::basalt_exe;
use crate::service::read_config;
use crate::state::AppState;
use serde::Serialize;
use std::process::{Command, Stdio};
use tauri::ipc::Channel;
use tauri::State;

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TuneEvent {
    Log { line: String },
    Done { text: String, unsupported: bool },
    Error { message: String },
}

/// Run `basalt-probe` for the installed engine + currently selected model and
/// stream its output line by line. The caller must have stopped the engine
/// first (PROBE starts its own engine instance and needs the GPU exclusively).
///
/// `model_path` is the UI's current `#cfgModel` value. Clicking "选用" only
/// changes the UI, not the on-disk config, so reading the disk alone would
/// probe a stale model. Falls back to disk when not supplied.
#[tauri::command]
pub async fn run_probe(
    state: State<'_, AppState>,
    model_path: Option<String>,
    on_event: Channel<TuneEvent>,
) -> Result<String, String> {
    let config = read_config(&state)?
        .ok_or_else(|| "尚未生成配置，请先到「启动控制」保存配置".to_string())?;
    let effective_model = model_path
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| config.model_path.clone());
    if config.engine_version.is_empty() {
        return Err("未找到已安装的引擎".to_string());
    }
    let engine_root = state.engines_dir().join(format!("v{}", config.engine_version));
    let probe = engine_root.join("bin").join("basalt-probe.exe");
    let engine = basalt_exe(&state.engines_dir(), &config.engine_version);
    if !probe.exists() {
        return Err(format!("未找到 basalt-probe: {}", probe.display()));
    }
    if !engine.exists() {
        return Err(format!("未找到引擎: {}", engine.display()));
    }
    if effective_model.is_empty() {
        return Err("尚未选择模型".to_string());
    }

    let _ = on_event.send(TuneEvent::Log {
        line: format!("正在启动官方 basalt-probe（模型 {}，会独占显卡，请勿同时运行引擎）...", effective_model),
    });

    // Build args: probe file, then engine flags after `--`.
    let mut cmd = Command::new(&probe);
    crate::process_util::no_window(&mut cmd);
    cmd.current_dir(&engine_root)
        .arg("--model")
        .arg(&effective_model)
        .arg("--engine")
        .arg(&engine)
        .arg("--")
        .arg("--expert-cache")
        .arg(config.expert_cache.unwrap_or(0).to_string())
        .arg("--vram-reserve-mib")
        .arg(config.vram_reserve_mib.unwrap_or(300).to_string())
        .arg("--kv")
        .arg(&config.kv)
        .arg("--max-context")
        .arg(config.max_context.unwrap_or(65536).to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let child = cmd.spawn().map_err(|e| format!("启动 probe 失败: {}", e))?;

    // Read both stdout and stderr to end. Spawn a blocking thread for the
    // process so we don't block the async runtime.
    let handle = tokio::task::spawn_blocking(move || {
        use std::io::{BufRead, BufReader};
        let mut child = child;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let mut all: Vec<String> = Vec::new();

        if let Some(out) = stdout {
            for line in BufReader::new(out).lines().flatten() {
                all.push(line.clone());
                let _ = on_event.send(TuneEvent::Log { line });
            }
        }
        if let Some(err) = stderr {
            for line in BufReader::new(err).lines().flatten() {
                all.push(line.clone());
                let _ = on_event.send(TuneEvent::Log { line });
            }
        }
        let status = child.wait().ok();
        let text = all.join("\n");
        let unsupported = text.contains("has no probe") || text.contains("no probe");
        // A non-zero exit (or an explicit error line) is a real failure. The
        // old code always emitted Done, so the UI showed "已完成" even when
        // probe could not start or pin RAM. Unsupported models are a separate,
        // expected outcome and should stay a Done event with a clear reason.
        let failed = !unsupported
            && (status.map(|s| !s.success()).unwrap_or(true) || text.contains("error:"));
        if failed {
            let message = format!(
                "basalt-probe 运行失败。请确认没有其他 Basalt 引擎占用显卡/内存后重试。\n{}",
                text
            );
            let _ = on_event.send(TuneEvent::Error { message });
        } else {
            let _ = on_event.send(TuneEvent::Done {
                text: text.clone(),
                unsupported,
            });
        }
        text
    });

    let text = handle.await.map_err(|e| format!("probe 线程失败: {}", e))?;
    Ok(text)
}

/// Parse suggested numeric flags from a probe report into key/value pairs.
/// Probe prints lines like `--pool-workers 12` or a table; we extract any
/// `--flag value` tokens so the UI can show what to apply.
pub fn parse_suggestions(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let words: Vec<&str> = text.split_whitespace().collect();
    for i in 0..words.len().saturating_sub(1) {
        let w = words[i];
        if matches!(
            w,
            "--pool-workers"
                | "--adapt-every"
                | "--adapt-swaps"
                | "--adapt-decay"
                | "--prefill-cpu-share"
                | "--expert-profile-save"
        ) {
            let val = words[i + 1].trim_end_matches(',').to_string();
            out.push((w.to_string(), val));
        }
    }
    out
}
