//! Real-world speed benchmark scanner ("实测最快配置").
//!
//! Uses the official `basalt-bench` tool to try a matrix of engine configs
//! (max-context / expert-cache / vram-reserve / kv) for the configured model
//! and reports which one decodes fastest. Unlike `suggest.rs` (which computes
//! a *loadable* config from VRAM math) and `tuning.rs` (`basalt-probe`, which
//! many models don't support), this MEASURES actual tok/s — it is the ground
//! truth, at the cost of needing exclusive GPU access for several minutes.
//!
//! Model-specific grids live in BENCH_PRESETS: the Inkling grid is validated
//! locally (2026-12-04: ctx 131072 + ec 1600 + vr 300 = 95.9 tok/s). Other
//! model families get conservative grids derived from their documented KV
//! format. A config that fails to load is reported as a skipped cell, not a
//! fatal error, so one bad context doesn't abort the whole scan.

use crate::engine::basalt_exe;
use crate::service::read_config;
use crate::state::AppState;
use serde::Serialize;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use tauri::ipc::Channel;
use tauri::State;

/// Events streamed to the UI while the scan runs.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum BenchEvent {
    /// Human-readable progress line (which config is running, log tail...).
    Log { line: String },
    /// One config finished (or failed). Emitted per cell so the UI fills a table.
    Result {
        label: String,
        max_context: u32,
        expert_cache: u32,
        vram_reserve_mib: u32,
        kv: String,
        conv_tps: f64,
        struct_tps: f64,
        prose_tps: f64,
        ok: bool,
        note: String,
    },
    /// Whole scan finished successfully, carries the ranked winners (JSON).
    Done { best_json: String, scanned: usize, successful: usize },
    /// Fatal error (bench missing, model missing, no config loaded at all).
    Error { message: String },
}

/// A single benchmark cell returned to the UI.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchResult {
    pub label: String,
    pub max_context: u32,
    pub expert_cache: u32,
    pub vram_reserve_mib: u32,
    pub kv: String,
    pub conv_tps: f64,
    pub struct_tps: f64,
    pub prose_tps: f64,
    pub ok: bool,
    pub note: String,
}

/// Grid of candidate values for a model family. `kvs` may hold several
/// precisions — decode speed depends on KV width (narrower KV = less memory
/// traffic), so for some families the KV choice matters more than context.
#[derive(Debug, Clone)]
struct BenchGrid {
    kvs: &'static [&'static str],
    contexts: &'static [u32],
    experts: &'static [u32],
    reserves: &'static [u32],
}

const INKLING: BenchGrid = BenchGrid {
    kvs: &["nvfp4"], // only precision Inkling accepts that is both fast and small
    contexts: &[131072, 262144, 524288],
    experts: &[1200, 1600],
    reserves: &[300, 700],
};
const GEMMA: BenchGrid = BenchGrid {
    kvs: &["fp8"], // Gemma4 engines only accept fp16/fp8 (nvfp4 is rejected).
    contexts: &[65536, 131072, 262144],
    experts: &[1200, 1600],
    reserves: &[300, 700],
};
// Official qwen38-flash-next.md: k8v4 816 B/cell < k8v5 928 B < int8 1056 B;
// narrower KV means faster decode. Test all three so the bench finds the real
// winner instead of assuming int8.
const FLASH_NEXT: BenchGrid = BenchGrid {
    kvs: &["k8v4", "k8v5", "int8"],
    contexts: &[131072, 262144],
    experts: &[1200, 1600],
    reserves: &[300],
};
// Official qwen38-27b.md lists nvfp4 as the smallest/fastest KV (18 KiB/pos
// at full attention); int8 is the fallback for packs whose engine rejects it.
const QWEN27: BenchGrid = BenchGrid {
    kvs: &["nvfp4", "int8"],
    contexts: &[65536, 131072, 262144],
    experts: &[1200, 1600],
    reserves: &[300, 700],
};
const FP8_MODELS: BenchGrid = BenchGrid {
    kvs: &["fp8"], // DeepSeek / Hy4 / ERNIE official default
    contexts: &[65536, 131072, 262144],
    experts: &[1200, 1600],
    reserves: &[300, 700],
};
const GENERIC: BenchGrid = BenchGrid {
    kvs: &["fp8"],
    contexts: &[32768, 65536, 131072],
    experts: &[1200, 1600],
    reserves: &[300, 700],
};

fn grid_for(model_file_name: &str) -> (&'static str, BenchGrid) {
    let lower = model_file_name.to_lowercase();
    if lower.contains("inkling") {
        ("inkling", INKLING.clone())
    } else if lower.contains("gemma") {
        ("gemma", GEMMA.clone())
    // Official pack names are `Qwen3.8-FN-*` / `Qwen3.8-Flash-Next-*`.
    // Check this BEFORE the generic `qwen3.8` branch.
    } else if lower.contains("flash-next") || lower.contains("qwen3.8-fn") || lower.contains("-fn-") {
        ("flash-next", FLASH_NEXT.clone())
    } else if lower.contains("qwen3.8") || lower.contains("quasar") || lower.contains("qwen3.6") {
        ("qwen27", QWEN27.clone())
    } else if lower.contains("deepseek")
        || lower.contains("hy4")
        || lower.contains("ernie")
        || lower.contains("glm")
    {
        ("fp8", FP8_MODELS.clone())
    } else {
        ("generic", GENERIC.clone())
    }
}

/// Kill orphaned engine processes. `llama-server` is auto-restarted by some
/// setups, so kill in a few passes; the bench tool starts its own engine and
/// needs the GPU exclusively.
///
/// CRITICAL: never match the Basalt Desktop app process itself. The app's own
/// binary is `basalt-desktop.exe`, which the old `basalt*` wildcard caught —
/// `Stop-Process -Force` on our own PID made the whole app exit the moment a
/// scan started. We match only the engine binaries (`basalt.exe`,
/// `basalt-bench.exe`, `llama-server`, `llama`) by exact name, and additionally
/// exclude the current process PID as a belt-and-braces guard.
fn kill_engines() {
    #[cfg(windows)]
    {
        let own_pid = std::process::id();
        let script = format!(
            "1..3 | ForEach-Object {{ Get-Process -Name 'basalt','basalt-bench','llama-server','llama-cli','llama' -ErrorAction SilentlyContinue | Where-Object {{ $_.Id -ne {own_pid} }} | ForEach-Object {{ Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }}; Start-Sleep -Milliseconds 400 }}"
        );
        let mut cmd = Command::new("powershell");
        crate::process_util::no_window(&mut cmd);
        let _ = cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script]).output();
    }
}

/// Parse `run 1 conv    60.2 tok/s, 1200 tokens` style lines.
fn parse_tps(text: &str) -> (f64, f64, f64) {
    let (mut c, mut s, mut p) = (0.0f64, 0.0f64, 0.0f64);
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        // tokens: ["run","1","conv","60.2","tok/s,..."]
        if words.len() >= 4 && words[0].eq_ignore_ascii_case("run") {
            let val = words[3].parse::<f64>().unwrap_or(0.0);
            match words[2] {
                "conv" => c = val,
                "struct" => s = val,
                "prose" => p = val,
                _ => {}
            }
        }
    }
    (c, s, p)
}

/// Extract a short human error note from bench output (for a skipped cell).
fn error_note(text: &str) -> String {
    for line in text.lines() {
        let l = line.trim();
        if l.contains("error:") || l.contains("needs ") && l.contains("MiB") {
            return l.chars().take(180).collect();
        }
    }
    "加载失败（引擎未就绪）".to_string()
}

/// Run a single bench config to completion. Returns (stdout+stderr, success).
fn run_cell(bench: &std::path::Path, args: &[String], log_dir: &PathBuf) -> (String, bool) {
    kill_engines();
    std::thread::sleep(std::time::Duration::from_millis(400));

    let mut cmd = Command::new(bench);
    crate::process_util::no_window(&mut cmd);
    cmd.current_dir(bench.parent().unwrap_or(bench))
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (format!("启动 bench 失败: {}", e), false),
    };
    let mut all: Vec<String> = Vec::new();
    if let Some(out) = child.stdout.take() {
        for line in BufReader::new(out).lines().flatten() {
            all.push(line);
        }
    }
    if let Some(err) = child.stderr.take() {
        for line in BufReader::new(err).lines().flatten() {
            all.push(line);
        }
    }
    let status = child.wait().ok();
    let text = all.join("\n");
    // Persist per-cell log so the user can inspect failures.
    let log_file = log_dir.join(format!("scan_{}.log", args.iter().map(|s| sanitize(s)).collect::<Vec<_>>().join("_")));
    let _ = std::fs::write(&log_file, &text);
    let success = status.map(|s| s.success()).unwrap_or(false)
        && text.contains("tok/s")
        && !text.contains("error: the engine exited before READY");
    (text, success)
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).take(40).collect()
}

/// Resolve which model path the scan should use: the UI selection wins over
/// the on-disk config. Returns (path, from_ui).
fn resolve_bench_model_path(model_path: Option<String>, disk_path: &str) -> (String, bool) {
    let from_ui = model_path.is_some();
    let selected = model_path.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    (selected.unwrap_or_else(|| disk_path.to_string()), from_ui)
}

/// Run the full benchmark scan for the currently selected model.
/// Streams progress via `on_event`; returns the ranked JSON on success.
///
/// `model_path` comes from the UI's current `#cfgModel` value. It is essential
/// that the frontend passes it: clicking "选用" on a downloaded model only
/// updates the UI (`cfgModel.value`), it does NOT save to disk until the user
/// visits "启动控制" and saves. Reading `read_config().model_path` alone would
/// therefore benchmark a stale model (e.g. always Inkling) even while the user
/// is looking at Hy4-flash. Fall back to the on-disk config for compatibility.
#[tauri::command]
pub async fn run_bench_scan(
    state: State<'_, AppState>,
    model_path: Option<String>,
    on_event: Channel<BenchEvent>,
) -> Result<String, String> {
    let config = read_config(&state)?
        .ok_or_else(|| "尚未生成配置，请先到「启动控制」保存配置".to_string())?;
    // Prefer the explicitly selected model from the UI; fall back to disk.
    let (effective_path, from_ui) = resolve_bench_model_path(model_path, &config.model_path);
    if effective_path.is_empty() {
        return Err("尚未选择模型".to_string());
    }
    let model = PathBuf::from(&effective_path);
    if !model.exists() {
        return Err(format!("模型文件不存在: {}", effective_path));
    }
    let model_name = model.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string();

    let engine_root = state.engines_dir().join(format!("v{}", config.engine_version));
    let bench = engine_root.join("bin").join("basalt-bench.exe");
    if !bench.exists() {
        let _ = on_event.send(BenchEvent::Error { message: format!("未找到 basalt-bench: {}", bench.display()) });
        return Err(format!("未找到 basalt-bench: {}", bench.display()));
    }
    // Keep the engine helper referenced so a future version can pass --engine.
    let _engine = basalt_exe(&state.engines_dir(), &config.engine_version);

    let log_dir = state.logs_dir().join("bench_scan");
    std::fs::create_dir_all(&log_dir).map_err(|e| e.to_string())?;

    let (preset_name, grid) = grid_for(&model_name);
    let total = grid.kvs.len() * grid.contexts.len() * grid.experts.len() * grid.reserves.len();
    let source = if from_ui { "当前选中" } else { "磁盘配置" };
    let _ = on_event.send(BenchEvent::Log {
        line: format!("模型（{}）: {} | 档位: {} | KV 候选 {} | 共 {} 个配置，每个需加载模型约 1-3 分钟，请耐心等待。", source, model_name, preset_name, grid.kvs.join("/"), total),
    });

    // Require the UI to have stopped the engine (same contract as run_probe),
    // but kill orphans defensively here too.
    kill_engines();

    let mut results: Vec<BenchResult> = Vec::new();
    for &kv in grid.kvs {
        for &ctx in grid.contexts {
            for &ec in grid.experts {
                for &vr in grid.reserves {
                    let label = format!("ctx={} ec={} vr={} kv={}", ctx, ec, vr, kv);
                    let _ = on_event.send(BenchEvent::Log { line: format!("⏳ 正在实测: {}", label) });

                    let args = vec![
                        "--model".to_string(), effective_path.clone(),
                        "-t".to_string(), "conv,struct,prose".to_string(),
                        "-r".to_string(), "1".to_string(),
                        "--logs".to_string(), log_dir.to_string_lossy().to_string(),
                        "--".to_string(),
                        "--max-context".to_string(), ctx.to_string(),
                        "--expert-cache".to_string(), ec.to_string(),
                        "--vram-reserve-mib".to_string(), vr.to_string(),
                        "--kv".to_string(), kv.to_string(),
                    ];
                    let (text, ok) = run_cell(&bench, &args, &log_dir);
                    let (c, s, p) = parse_tps(&text);
                    let note = if ok { String::new() } else { error_note(&text) };
                    let line = if ok {
                        format!("✓ {} → conv {:.1} / struct {:.1} / prose {:.1} tok/s", label, c, s, p)
                    } else {
                        format!("✗ {} → 跳过（{}）", label, note)
                    };
                    let _ = on_event.send(BenchEvent::Log { line: line.clone() });
                    let _ = on_event.send(BenchEvent::Result {
                        label: label.clone(),
                        max_context: ctx,
                        expert_cache: ec,
                        vram_reserve_mib: vr,
                        kv: kv.to_string(),
                        conv_tps: c,
                        struct_tps: s,
                        prose_tps: p,
                        ok,
                        note: note.clone(),
                    });
                    results.push(BenchResult {
                        label, max_context: ctx, expert_cache: ec, vram_reserve_mib: vr,
                        kv: kv.to_string(), conv_tps: c, struct_tps: s, prose_tps: p, ok, note,
                    });
                }
            }
        }
    }

    let successful: Vec<&BenchResult> = results.iter().filter(|r| r.ok && r.conv_tps > 0.0).collect();
    if successful.is_empty() {
        let msg = "所有配置均无法加载（模型可能不适合本机显卡，或需要更大显存）。详见日志目录。".to_string();
        let _ = on_event.send(BenchEvent::Error { message: msg.clone() });
        return Err(msg);
    }
    let mut ranked = successful;
    ranked.sort_by(|a, b| b.conv_tps.partial_cmp(&a.conv_tps).unwrap_or(std::cmp::Ordering::Equal));
    let best_json = serde_json::to_string(&ranked).map_err(|e| e.to_string())?;
    let best = ranked[0];
    let _ = on_event.send(BenchEvent::Log {
        line: format!("🏆 最快: {} — conv {:.1} tok/s", best.label, best.conv_tps),
    });
    let _ = on_event.send(BenchEvent::Done {
        best_json: best_json.clone(),
        scanned: results.len(),
        successful: ranked.len(),
    });
    Ok(best_json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bench_output() {
        let text = "  run 1 conv    60.2 tok/s, 1200 tokens\n  run 1 struct  73.8 tok/s, 8192 tokens\n  run 1 prose   61.9 tok/s, 948 tokens";
        assert_eq!(parse_tps(text), (60.2, 73.8, 61.9));
    }

    #[test]
    fn grid_matches_model_family() {
        let (n, g) = grid_for("Inkling-2-Mini-NVFP4-MX8.basalt");
        assert_eq!(n, "inkling");
        assert_eq!(g.kvs, &["nvfp4"]);
        let (n, g) = grid_for("Gemma-4-31B-it-NVFP4-F8.basalt");
        assert_eq!(n, "gemma");
        assert_eq!(g.kvs, &["fp8"]);
        // Flash-Next must get the smaller K8V4/K8V5 candidates (official docs).
        let (n, g) = grid_for("Qwen3.8-FN-NVFP4-DQ6_K.basalt");
        assert_eq!(n, "flash-next");
        assert_eq!(g.kvs, &["k8v4", "k8v5", "int8"]);
        let (n, g) = grid_for("Qwen3.8-Flash-Next-UD-IQ1_S.basalt");
        assert_eq!(n, "flash-next");
        // Qwen 27B gets nvfp4 first (official smallest/fastest KV).
        let (n, g) = grid_for("Qwen3.8-27B-QUASAR-NVFP4.basalt");
        assert_eq!(n, "qwen27");
        assert_eq!(g.kvs, &["nvfp4", "int8"]);
        // DeepSeek/Hy4/ERNIE use fp8 default.
        let (n, g) = grid_for("DeepSeek-V4.1-Flash-NVFP4.basalt");
        assert_eq!(n, "fp8");
        assert_eq!(g.kvs, &["fp8"]);
        // Hy4-flash must NOT fall into the Inkling grid (the reported bug).
        let (n, g) = grid_for("Hy4-flash-UD-Q4_K_XL.basalt");
        assert_eq!(n, "fp8", "Hy4 must use the fp8 grid, not inkling");
        assert_eq!(g.kvs, &["fp8"]);
    }

    #[test]
    fn ui_selected_model_overrides_disk_config() {
        // Clicking "选用" only changes the UI, not the on-disk config:
        // the UI value MUST win or the scan silently benchmarks a stale model.
        let (p, from_ui) = resolve_bench_model_path(
            Some("/models/Hy4-flash-UD-Q4_K_XL.basalt".to_string()),
            "/models/Inkling-2-Mini-NVFP4-MX8.basalt",
        );
        assert!(p.contains("Hy4-flash"), "should benchmark the UI-selected model: {}", p);
        assert!(from_ui);
        // No UI selection -> fall back to disk (backward compatible).
        let (p, from_ui) = resolve_bench_model_path(None, "/models/Inkling-2-Mini.basalt");
        assert!(p.contains("Inkling"));
        assert!(!from_ui);
        // Blank UI value -> fall back to disk too.
        let (p, from_ui) = resolve_bench_model_path(Some("  ".to_string()), "/models/Inkling-2-Mini.basalt");
        assert!(p.contains("Inkling"));
        assert!(from_ui, "blank-but-present still counted as UI-sourced for logging");
    }

    #[test]
    fn bench_event_done_camel_case() {
        let ev = BenchEvent::Done { best_json: "[]".to_string(), scanned: 1, successful: 1 };
        let v = serde_json::to_value(&ev).unwrap();
        assert!(v.get("done").is_some(), "variant name should be camelCase: {}", v);
        assert!(v["done"]["bestJson"].as_str().is_some(), "payload fields should be camelCase: {}", v);
    }
}
