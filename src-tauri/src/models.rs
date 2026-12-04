use crate::downloader::{fetch_file, FetchEvent};
use crate::state::AppState;
use serde::Serialize;
use tauri::{ipc::Channel, State};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelVariant {
    pub id: String,
    pub label: String,
    pub file: String,
    pub size_gb: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPreset {
    pub id: String,
    pub name: String,
    pub repo: String,
    pub context: String,
    pub vram_hint: String,
    /// Verified real filenames from the official HuggingFace repos (v0.6.2).
    pub variants: Vec<ModelVariant>,
}

/// Model catalog with filenames and sizes verified against the official
/// HuggingFace repositories on 2026-12-03.
pub fn model_presets() -> Vec<ModelPreset> {
    vec![
        ModelPreset {
            id: "qwen38-27b".into(),
            name: "Qwen3.8-27B".into(),
            repo: "jesdga/Qwen3.8-27B-Basalt".into(),
            context: "262K".into(),
            vram_hint: "约 24GB 显存 / 大内存".into(),
            variants: vec![ModelVariant {
                id: "qwen38-27b-quasar".into(),
                label: "QUASAR NVFP4".into(),
                file: "Qwen3.8-27B-QUASAR-NVFP4.basalt".into(),
                size_gb: 21.2,
                note: "体积小、易下载，推荐 16GB 显存起步".into(),
            }],
        },
        ModelPreset {
            id: "inkling2-mini".into(),
            name: "Inkling 2 Mini".into(),
            repo: "jesdga/Inkling-2-Mini-Basalt".into(),
            context: "1M".into(),
            vram_hint: "16GB+ 显存".into(),
            variants: vec![ModelVariant {
                id: "inkling2-nvfp4-mx8".into(),
                label: "NVFP4 MX8".into(),
                file: "Inkling-2-Mini-NVFP4-MX8.basalt".into(),
                size_gb: 19.6,
                note: "超长上下文，20GB 即可".into(),
            }],
        },
        ModelPreset {
            id: "qwen38-flash-next".into(),
            name: "Qwen3.8-Flash-Next".into(),
            repo: "jesdga/Qwen3.8-Flash-Next-Basalt".into(),
            context: "262K".into(),
            vram_hint: "16GB+ 显存，专家层在内存".into(),
            variants: vec![
                ModelVariant { id: "fn-iq1s".into(), label: "UD-IQ1_S（最小）".into(), file: "Qwen3.8-FN-UD-IQ1_S.basalt".into(), size_gb: 70.4, note: "最小体积，精度较低".into() },
                ModelVariant { id: "fn-iq1m".into(), label: "UD-IQ1_M".into(), file: "Qwen3.8-FN-UD-IQ1_M.basalt".into(), size_gb: 72.0, note: "平衡体积与质量".into() },
                ModelVariant { id: "fn-iq2xs".into(), label: "UD-IQ2_XS".into(), file: "Qwen3.8-FN-UD-IQ2_XS.basalt".into(), size_gb: 79.9, note: "中等质量".into() },
                ModelVariant { id: "fn-dq6k".into(), label: "NVFP4-DQ6_K（官方推荐）".into(), file: "Qwen3.8-FN-NVFP4-DQ6_K.basalt".into(), size_gb: 131.7, note: "README 示例用的官方包".into() },
                ModelVariant { id: "fn-q80".into(), label: "Q8_0（最高质量）".into(), file: "Qwen3.8-FN-Q8_0.basalt".into(), size_gb: 192.2, note: "最大，需海量磁盘".into() },
            ],
        },
        ModelPreset {
            id: "deepseek41".into(),
            name: "DeepSeek-V4.1-Flash".into(),
            repo: "jesdga/DeepSeek-V4.1-Flash-1017-Basalt".into(),
            context: "1M".into(),
            vram_hint: "多卡或超大内存".into(),
            variants: vec![
                ModelVariant { id: "ds-iq1m".into(), label: "UD-IQ1_M（最小）".into(), file: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt".into(), size_gb: 260.0, note: "仍需 260GB 磁盘".into() },
                ModelVariant { id: "ds-iq2xxs".into(), label: "UD-IQ2_XXS".into(), file: "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt".into(), size_gb: 285.5, note: "较大".into() },
                ModelVariant { id: "ds-nvfp4".into(), label: "NVFP4（旗舰）".into(), file: "DeepSeek-V4.1-Flash-1017-NVFP4.basalt".into(), size_gb: 428.4, note: "428GB，需多卡".into() },
            ],
        },
        // ---- Added 2026-12-04: the remaining 4 repos shown on the user's
        // HuggingFace page. Filenames AND byte sizes verified via HF API. ----
        ModelPreset {
            id: "qwen36-35b-a3b".into(),
            name: "Qwen3.6-35B-A3B".into(),
            repo: "jesdga/Qwen3.6-35B-A3B-Basalt".into(),
            context: "详见模型卡".into(),
            vram_hint: "约 24GB 显存 / 大内存".into(),
            variants: vec![
                ModelVariant { id: "qwen36-nvfp4".into(), label: "NVFP4".into(), file: "Qwen3.6-35B-A3B-NVFP4.basalt".into(), size_gb: 22.64, note: "22.64GB，MoE 稀疏激活".into() },
            ],
        },
        ModelPreset {
            id: "gemma4".into(),
            name: "Gemma 4".into(),
            repo: "jesdga/Gemma-4-Basalt".into(),
            context: "详见模型卡".into(),
            vram_hint: "12B 约 16GB / 31B 约 32GB".into(),
            variants: vec![
                ModelVariant { id: "gemma4-12b-f8".into(), label: "12B-it-F8（最小）".into(), file: "Gemma-4-12B-it-F8.basalt".into(), size_gb: 14.39, note: "14.39GB，单卡 16GB 可跑".into() },
                ModelVariant { id: "gemma4-26b-nvfp4".into(), label: "26B-A4B-it NVFP4-F8".into(), file: "Gemma-4-26B-A4B-it-NVFP4-F8.basalt".into(), size_gb: 18.43, note: "18.43GB，MoE 稀疏激活".into() },
                ModelVariant { id: "gemma4-31b-nvfp4".into(), label: "31B-it NVFP4-F8（最大）".into(), file: "Gemma-4-31B-it-NVFP4-F8.basalt".into(), size_gb: 26.13, note: "26.13GB，需 32GB 显存/内存".into() },
            ],
        },
        ModelPreset {
            id: "hy4-flash".into(),
            name: "Hy4-flash".into(),
            repo: "jesdga/Hy4-flash-Basalt".into(),
            context: "详见模型卡".into(),
            vram_hint: "多卡 / 超大内存（单文件约 159GB）".into(),
            variants: vec![
                ModelVariant { id: "hy4-nvfp4".into(), label: "NVFP4".into(), file: "Hy4-flash-NVFP4.basalt".into(), size_gb: 158.75, note: "⚠ 158.75GB，下载前请确认磁盘空间".into() },
            ],
        },
        ModelPreset {
            id: "qwen38-27b-quasar-ninfer".into(),
            name: "Qwen3.8-27B-QUASAR (NInfer)".into(),
            repo: "jesdga/Qwen3.8-27B-QUASAR-DFlash2-nvfp4-NInfer".into(),
            context: "详见模型卡".into(),
            vram_hint: "需 NInfer 运行时".into(),
            variants: vec![
                ModelVariant { id: "qwen38-quasar-ninfer".into(), label: "NInfer 包（19.62GB）".into(), file: "qwen3_8_27b_quasar.ninfer".into(), size_gb: 19.62, note: "⚠ NInfer 格式，非 .basalt；桌面版暂不能直接加载，仅供下载".into() },
            ],
        },
    ]
}

#[tauri::command]
pub async fn list_models() -> Result<Vec<ModelPreset>, String> {
    Ok(model_presets())
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadedModel {
    pub id: String,
    pub name: String,
    pub path: String,
    pub size_gb: f64,
    /// Whether the file has a valid BASALTMF v2 header.
    pub valid: bool,
    /// Whether the file is fully downloaded (actual size == header declared size).
    pub complete: bool,
    /// Size declared in the .basalt header (bytes), 0 if unreadable.
    pub expected_size: u64,
    /// Download progress 0..100 (100 when complete).
    pub progress: f64,
    /// Variant id to resume download with, if this matches a known preset.
    pub resume_variant_id: Option<String>,
    /// Matched known preset id, if any.
    pub preset_id: Option<String>,
}

/// Recursively collect .basalt files under a directory (max depth 6).
fn collect_basalt_files(dir: &std::path::Path, depth: usize, out: &mut Vec<std::path::PathBuf>) {
    if depth > 6 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_basalt_files(&path, depth + 1, out);
        } else if path.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("basalt")) {
            out.push(path);
        }
    }
}

/// Read the BASALTMF header. Returns (is_valid, declared_total_size_bytes).
/// Header layout: `<8sIIQ40s>` — magic(8), version(4), flags(4), total_size(8).
pub(crate) fn read_basalt_header(path: &std::path::Path) -> (bool, u64) {
    use std::io::Read;
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return (false, 0),
    };
    let mut header = [0u8; 64];
    if file.read_exact(&mut header).is_err() {
        return (false, 0);
    }
    if &header[..8] != b"BASALTMF" {
        return (false, 0);
    }
    // total_size is at offset 16 (after magic 8 + version 4 + flags 4), little-endian u64
    let declared = u64::from_le_bytes([
        header[16], header[17], header[18], header[19],
        header[20], header[21], header[22], header[23],
    ]);
    (true, declared)
}

/// Guess a friendly model name from the file name.
fn guess_name(file_name: &str) -> String {
    let lower = file_name.to_lowercase();
    let known = [
        ("flash-next", "Qwen3.8-Flash-Next"),
        ("qwen3.8", "Qwen3.8"),
        ("qwen3.6", "Qwen3.6-35B-A3B"),
        ("deepseek", "DeepSeek-V4.1-Flash"),
        ("inkling", "Inkling 2 Mini"),
        ("hy4", "Hy4-flash"),
        ("gemma", "Gemma 4"),
        ("quasar", "Qwen3.8-27B-QUASAR (NInfer)"),
        ("ernie", "ERNIE-5.5-Flash"),
        ("glm", "GLM-5.3-Flash"),
    ];
    for (key, name) in known {
        if lower.contains(key) {
            return name.to_string();
        }
    }
    file_name.trim_end_matches(".basalt").to_string()
}

/// Scan the configured model directory for existing .basalt packs.
/// Finds files placed manually or downloaded by other tools.
#[tauri::command]
pub async fn list_downloaded_models(state: State<'_, AppState>) -> Result<Vec<DownloadedModel>, String> {
    let presets = model_presets();
    let models_dir = state.models_dir();
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    collect_basalt_files(&models_dir, 0, &mut files);

    let mut result: Vec<DownloadedModel> = Vec::new();
    for path in files {
        let actual_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let file_name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        let (valid, declared) = read_basalt_header(&path);

        // AUTHORITATIVE progress from aria2's piece bitfield (`.aria2` file).
        // NEVER use `actual_bytes / declared` here: with `--file-allocation=none`
        // the data file is SPARSE and its logical length jumps to ~90% within
        // seconds of starting, so that formula reports a fake 90% when only
        // ~1% of pieces are actually written. The bitfield counts real pieces
        // and survives app restarts / downloads started elsewhere.
        let aria_ratio = crate::downloader::aria2_control_progress(&path);
        let progress = if let Some(ratio) = aria_ratio {
            ratio * 100.0
        } else if declared > 0 {
            // No control file: either complete (file deleted its .aria2 on
            // success) or downloaded by a single-stream tool, where logical
            // length IS the real byte count.
            (actual_bytes as f64 / declared as f64 * 100.0).min(100.0)
        } else if valid {
            100.0
        } else {
            0.0
        };
        // Report the bytes actually written, not the sparse logical length.
        let reported_bytes = if declared > 0 {
            (declared as f64 * (progress / 100.0)) as u64
        } else {
            actual_bytes
        };
        let size = reported_bytes as f64 / 1024.0 / 1024.0 / 1024.0;

        // Determine completeness: file size must reach the header's declared
        // size AND the data must not be torn. A header can be present on a
        // partially downloaded file (aria2 writes it first), so magic alone is
        // NOT proof the model is usable.
        //
        // Never use the presence of the `.aria2` control file as a completeness
        // signal: concurrent writers overwrite the same control file and can
        // delete it while leaving long 0x00 holes in the data.
        //
        // Only sample for holes on files that already look COMPLETE. An in-
        // flight aria2 download is sparse (`--file-allocation=none`) and would
        // be falsely flagged while its unwritten ranges are still zero.
        let (complete, progress) = if declared == 0 {
            let aria2 = std::path::PathBuf::from(format!("{}.aria2", path.display()));
            let looks_done = valid && !aria2.exists();
            let suspicious = looks_done && crate::downloader::detect_zero_holes(&path).0;
            (looks_done && !suspicious, if valid { 100.0 } else { 0.0 })
        } else {
            let size_ok = actual_bytes >= declared;
            let suspicious = size_ok && crate::downloader::detect_zero_holes(&path).0;
            (valid && size_ok && !suspicious, progress)
        };

        // Find matching preset by exact variant filename first, then by repo prefix.
        let matched = presets.iter().find_map(|p| {
            if p.variants.iter().any(|v| v.file.eq_ignore_ascii_case(&file_name)) {
                return Some(p);
            }
            if file_name.to_lowercase().contains(&p.id.replace('-', "_"))
                || file_name.to_lowercase().contains(&p.id) {
                return Some(p);
            }
            None
        });

        // Find the exact variant id so an incomplete download can be resumed.
        let resume_variant_id = matched.and_then(|p| {
            p.variants.iter().find(|v| v.file.eq_ignore_ascii_case(&file_name))
                .map(|v| v.id.clone())
        });

        let id = matched.map(|p| p.id.clone()).unwrap_or_else(|| {
            file_name.trim_end_matches(".basalt").to_string()
        });
        let name = matched.map(|p| p.name.clone()).unwrap_or_else(|| guess_name(&file_name));

        result.push(DownloadedModel {
            id,
            name,
            path: path.to_string_lossy().to_string(),
            size_gb: size,
            valid,
            complete,
            expected_size: declared,
            progress,
            resume_variant_id,
            preset_id: matched.map(|p| p.id.clone()),
        });
    }

    result.sort_by(|a, b| b.size_gb.partial_cmp(&a.size_gb).unwrap_or(std::cmp::Ordering::Equal));
    Ok(result)
}

/// Download a model pack from HuggingFace with aria2 acceleration + resume.
#[tauri::command]
pub async fn download_model(
    state: State<'_, AppState>,
    variant_id: String,
    on_event: Channel<FetchEvent>,
) -> Result<(), String> {
    let found = model_presets().into_iter().find_map(|p| {
        p.variants.into_iter().find(|v| v.id == variant_id).map(|v| (p.repo.clone(), v.file.clone()))
    }).ok_or_else(|| format!("未知模型变体: {}", variant_id))?;
    let (repo, file_name) = found;

    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}?download=true",
        repo, file_name
    );

    let models_dir = state.models_dir();
    std::fs::create_dir_all(&models_dir).map_err(|e| e.to_string())?;
    let target = models_dir.join(&file_name);

    fetch_file(&state, &url, &target, &on_event).await
}
