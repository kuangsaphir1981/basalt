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
    /// Minimum VRAM in GiB this pack needs on a single card (dense weights +
    /// KV + reserve headroom). MoE experts may spill to RAM, dense weights
    /// cannot. The UI compares this against the detected GPU and marks the
    /// variant "cannot run here" BEFORE a multi-GB download is started.
    pub min_vram_gb: f64,
    /// Set when the pack is fundamentally unusable on this machine regardless
    /// of context (dense weights exceed card VRAM, or unsupported runtime).
    pub incompatible_reason: Option<String>,
}

/// Default variant: no hard minimum VRAM is declared. The app targets a
/// 16 GiB card, and official docs confirm the common packs run on 16GB cards
/// (Qwen3.8-27B 16.0 GiB on card; Inkling 1,100 MiB experts in RAM;
/// Gemma-4 26B/12B). Only packs whose dense weights provably exceed a 16GB
/// card declare a minimum below.
fn variant(id: &str, label: &str, file: &str, size_gb: f64, note: &str) -> ModelVariant {
    ModelVariant {
        id: id.into(), label: label.into(), file: file.into(), size_gb, note: note.into(),
        min_vram_gb: 0.0,
        incompatible_reason: None,
    }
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
            vram_hint: "官方 16GB 卡可跑（全权重 16.0 GiB）".into(),
            variants: vec![variant(
                "qwen38-27b-quasar", "QUASAR NVFP4", "Qwen3.8-27B-QUASAR-NVFP4.basalt", 21.2,
                "✅ 官方 16GB 卡可跑：dense 全量 14.0 GiB（无 drafter）/ 16.0 GiB（有 drafter），embedding 留 RAM；用 nvfp4 最省",
            )],
        },
        ModelPreset {
            id: "inkling2-mini".into(),
            name: "Inkling 2 Mini".into(),
            repo: "jesdga/Inkling-2-Mini-Basalt".into(),
            context: "1M".into(),
            vram_hint: "16GB+ 显存".into(),
            variants: vec![variant(
                "inkling2-nvfp4-mx8", "NVFP4 MX8", "Inkling-2-Mini-NVFP4-MX8.basalt", 19.6,
                "✅ 本机实测最快：nvfp4 + 131072 + ec1600 + vr300（95.9 tok/s）",
            )],
        },
        ModelPreset {
            id: "qwen38-flash-next".into(),
            name: "Qwen3.8-Flash-Next".into(),
            repo: "jesdga/Qwen3.8-Flash-Next-Basalt".into(),
            context: "262K".into(),
            vram_hint: "16GB+ 显存，专家层在内存".into(),
            variants: vec![
                variant("fn-iq1s", "UD-IQ1_S（最小）", "Qwen3.8-FN-UD-IQ1_S.basalt", 70.4, "最小体积，精度较低；MoE 专家可放内存，16GB 卡可跑"),
                variant("fn-iq1m", "UD-IQ1_M", "Qwen3.8-FN-UD-IQ1_M.basalt", 72.0, "平衡体积与质量"),
                variant("fn-iq2xs", "UD-IQ2_XS", "Qwen3.8-FN-UD-IQ2_XS.basalt", 79.9, "中等质量"),
                variant("fn-dq6k", "NVFP4-DQ6_K（官方推荐）", "Qwen3.8-FN-NVFP4-DQ6_K.basalt", 131.7, "README 示例用的官方包；支持 k8v4/k8v5 快速 KV"),
                variant("fn-q80", "Q8_0（最高质量）", "Qwen3.8-FN-Q8_0.basalt", 192.2, "最大，需海量磁盘"),
            ],
        },
        ModelPreset {
            id: "deepseek41".into(),
            name: "DeepSeek-V4.1-Flash".into(),
            repo: "jesdga/DeepSeek-V4.1-Flash-1017-Basalt".into(),
            context: "1M".into(),
            vram_hint: "多卡或超大内存".into(),
            variants: vec![
                variant("ds-iq1m", "UD-IQ1_M（最小）", "DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt", 260.0, "仍需 260GB 磁盘；专家可 spill 到内存"),
                variant("ds-iq2xxs", "UD-IQ2_XXS", "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt", 285.5, "较大"),
                variant("ds-nvfp4", "NVFP4（旗舰）", "DeepSeek-V4.1-Flash-1017-NVFP4.basalt", 428.4, "428GB，需多卡"),
            ],
        },
        // ---- Added 2026-12-04: the remaining 4 repos shown on the user's
        // HuggingFace page. Filenames AND byte sizes verified via HF API. ----
        ModelPreset {
            id: "qwen4-35b-a3b".into(),
            name: "Qwen4-35B-A3B".into(),
            repo: "Qwen/Qwen4-35B-A3B".into(),
            context: "1M".into(),
            vram_hint: "16GB 卡可跑（专家 spill 到 RAM，单卡 16GB 实测约 124 tok/s）".into(),
            variants: vec![
                ModelVariant {
                    incompatible_reason: Some(
                        "⛔ 未发布官方 .basalt 包——请先自行转换生成（见下方说明），转换完成后把 .basalt 文件放入模型目录即可识别并使用".into()
                    ),
                    ..variant("qwen4-nvfp4", "需自行转换（官方无包）", "Qwen4-35B-A3B.basalt", 42.3,
                        "⚠ 官方仓库未发布 .basalt；用 `python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --out Qwen4-35B-A3B.basalt` 自行转换（BF16 checkpoint）；或 RadixArk/Qwen4-35B-A3B-NVFP4 同命令转换（精度更贴近 BF16）；或 Qwen/Qwen4-35B-A3B-FP8。DFlash 2 drafter 可从 RadixArk/Qwen4-35B-A3B-Dflash2 附加。16GB 卡实测（RTX 5060 Ti）：13.7 GiB on card + 6.0 GiB experts in RAM，99.5% expert hit，约 124 tok/s；本机 RTX 5070 Ti 16GB 实测未跑，需自行实测")
                },
            ],
        },
        ModelPreset {
            id: "qwen36-35b-a3b".into(),
            name: "Qwen3.6-35B-A3B".into(),
            repo: "jesdga/Qwen3.6-35B-A3B-Basalt".into(),
            context: "详见模型卡".into(),
            vram_hint: "MoE，专家可放内存".into(),
            variants: vec![
                variant("qwen36-nvfp4", "NVFP4", "Qwen3.6-35B-A3B-NVFP4.basalt", 22.64,
                    "22.64GB，MoE 稀疏激活；专家可 spill，16GB 卡可跑"),
            ],
        },
        ModelPreset {
            id: "gemma4".into(),
            name: "Gemma 4".into(),
            repo: "jesdga/Gemma-4-Basalt".into(),
            context: "详见模型卡".into(),
            vram_hint: "12B 官方支持 16GB 卡 / 26B-A4B 官方支持 16GB 卡 / 31B 需 32GB+ 卡".into(),
            variants: vec![
                variant("gemma4-12b-f8", "12B-it-F8（最小）", "Gemma-4-12B-it-F8.basalt", 14.39,
                    "✅ 14.39GB，dense 12B 可装进 16GB 卡（fp8 KV）"),
                variant("gemma4-26b-nvfp4", "26B-A4B-it NVFP4-F8", "Gemma-4-26B-A4B-it-NVFP4-F8.basalt", 18.43,
                    "✅ 18.43GB，MoE 稀疏激活，16GB 卡可跑（fp8 下 83/128 专家在卡上）"),
                ModelVariant {
                    min_vram_gb: 28.0, // 24.3 GiB dense weights + KV + reserve headroom
                    incompatible_reason: Some(
                        "⛔ 本机无法运行：24.3 GiB dense 权重必须整份放进显存，MoE 专家能卸载到内存但 dense 权重不能。16GB 卡实测 16 种参数组合全部被引擎拒绝（needs 2876 MiB, 0 MiB free），需 32GB+ 卡。请勿下载这 26 GB——改选 26B-A4B（MoE）或 12B。".into()
                    ),
                    ..variant("gemma4-31b-nvfp4", "31B-it NVFP4-F8（最大）", "Gemma-4-31B-it-NVFP4-F8.basalt", 26.13,
                        "⛔ 16GB 卡不可运行（需 32GB+），下载前请看清不兼容提示")
                },
            ],
        },
        ModelPreset {
            id: "hy4-flash".into(),
            name: "Hy4-flash".into(),
            repo: "jesdga/Hy4-flash-Basalt".into(),
            context: "详见模型卡".into(),
            vram_hint: "MoE 专家可 spill，需大内存".into(),
            variants: vec![
                variant("hy4-nvfp4", "NVFP4", "Hy4-flash-NVFP4.basalt", 158.75,
                    "⚠ 158.75GB，下载前请确认磁盘空间；MoE 专家可 spill 到 RAM/SSD，越依赖 SSD 越慢（本机 16GB 单卡实测约 10 tok/s，需多卡 peer 或 32GB+ 卡）"),
            ],
        },
        ModelPreset {
            id: "qwen38-27b-quasar-ninfer".into(),
            name: "Qwen3.8-27B-QUASAR (NInfer)".into(),
            repo: "jesdga/Qwen3.8-27B-QUASAR-DFlash2-nvfp4-NInfer".into(),
            context: "详见模型卡".into(),
            vram_hint: "需 NInfer 运行时".into(),
            variants: vec![
                ModelVariant {
                    incompatible_reason: Some("⛔ NInfer 格式，非 .basalt；桌面版无法加载，下载也无用。".into()),
                    ..variant("qwen38-quasar-ninfer", "NInfer 包（19.62GB）", "qwen3_8_27b_quasar.ninfer", 19.62,
                        "⚠ NInfer 格式，非 .basalt；桌面版暂不能直接加载，仅供下载")
                },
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
    /// Hard incompatibility reason detected from the matched variant (e.g.
    /// Gemma-4-31B dense weights > VRAM). Shown in the "downloaded" list so
    /// the user knows a local file exists but cannot actually run here.
    pub incompatible_reason: Option<String>,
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
        ("qwen4", "Qwen4-35B-A3B"),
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

    // Read VRAM once for the whole scan, so a downloaded pack that cannot run
    // on this card can be flagged in the "已下载的模型" list too.
    let vram_mib = crate::gpu::primary_vram_mib();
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

        // Hard incompatibility: explicit reason on the matched variant, or the
        // variant's documented minimum VRAM exceeds this card. Runtime-based
        // incompatibility (NInfer) is always shown; VRAM-based only when we
        // could actually read the GPU.
        let matched_variant = matched.and_then(|p| {
            p.variants.iter().find(|v| v.file.eq_ignore_ascii_case(&file_name))
        });
        let incompatible_reason = matched_variant.and_then(|v| {
            if let Some(reason) = &v.incompatible_reason {
                return Some(reason.clone());
            }
            // No hard floor declared (0.0) => only the explicit reason above can
            // mark a pack incompatible. A declared floor only trips when the GPU
            // reports a VRAM below it.
            if v.min_vram_gb <= 0.0 {
                return None;
            }
            match vram_mib {
                Some(got) if (got as f64 / 1024.0) < v.min_vram_gb => Some(format!(
                    "⛔ 显存不足：该版本需要约 {:.0} GB 显存，本机只有 {:.0} GB；请勿期望能在本机运行。",
                    v.min_vram_gb, got as f64 / 1024.0
                )),
                _ => None,
            }
        });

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
            incompatible_reason,
        });
    }

    result.sort_by(|a, b| b.size_gb.partial_cmp(&a.size_gb).unwrap_or(std::cmp::Ordering::Equal));
    Ok(result)
}

/// Resolve `path` only if it is a real `.basalt` file inside `models_dir`.
/// Canonicalizing both sides defeats `..` traversal and symlinks to files
/// outside the directory (e.g. a link pointing at a system file).
fn validate_deletable_model_path(models_dir: &std::path::Path, path: &str) -> Result<std::path::PathBuf, String> {
    let target = std::path::PathBuf::from(path);
    if !target.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("basalt")) {
        return Err("只能删除 .basalt 模型文件".to_string());
    }
    let root = models_dir.canonicalize().map_err(|e| format!("模型目录不可访问: {}", e))?;
    let resolved = target.canonicalize().map_err(|e| format!("找不到模型文件: {}", e))?;
    if !resolved.starts_with(&root) {
        return Err("拒绝删除模型目录之外的文件".to_string());
    }
    Ok(resolved)
}

/// Delete a downloaded model pack (and its aria2 control file).
///
/// Safety: the target must be a `.basalt` file physically located inside the
/// configured models directory. Symlink / `..` traversal is rejected via
/// canonicalization, and a pack currently being downloaded is refused so we
/// never delete a file an aria2 writer still holds open.
#[tauri::command]
pub async fn delete_downloaded_model(state: State<'_, AppState>, path: String) -> Result<(), String> {
    let resolved = validate_deletable_model_path(&state.models_dir(), &path)?;

    // Refuse to delete a pack that is being downloaded right now.
    let file_name = resolved.file_name().unwrap_or_default().to_string_lossy().to_string();
    if let Ok(active) = state.active_download.lock() {
        if active.as_deref() == Some(file_name.as_str()) {
            return Err("该模型正在下载中，请先取消下载再删除".to_string());
        }
    }

    // Stop any stale aria2 writer targeting this file before removing it,
    // otherwise the writer could recreate the sparse file afterwards.
    crate::process_util::kill_stale_aria2_for(&file_name);

    std::fs::remove_file(&resolved).map_err(|e| format!("删除模型文件失败: {}", e))?;
    // The `.aria2` piece-bitfield control file is left behind for orphaned
    // downloads; remove it too so it cannot poison a future re-download.
    let control = std::path::PathBuf::from(format!("{}.aria2", resolved.display()));
    if control.exists() {
        let _ = std::fs::remove_file(&control);
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma31_marked_incompatible_while_12b_and_26b_are_ok() {
        let gemma = model_presets().into_iter().find(|p| p.id == "gemma4").unwrap();
        let v31 = gemma.variants.iter().find(|v| v.id == "gemma4-31b-nvfp4").unwrap();
        assert_eq!(v31.min_vram_gb, 28.0);
        assert!(v31.incompatible_reason.as_ref().unwrap().contains("24.3"));
        for id in ["gemma4-12b-f8", "gemma4-26b-nvfp4"] {
            let v = gemma.variants.iter().find(|v| v.id == id).unwrap();
            assert!(v.incompatible_reason.is_none(), "{} should be loadable", id);
        }
    }

    #[test]
    fn delete_path_validation_rejects_wrong_extension_and_outside_files() {
        let root = std::env::temp_dir().join(format!("basalt-del-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let inside = root.join("model.basalt");
        std::fs::write(&inside, b"x").unwrap();
        let outside = std::env::temp_dir().join(format!("basalt-outside-{}.basalt", std::process::id()));
        std::fs::write(&outside, b"x").unwrap();

        assert!(validate_deletable_model_path(&root, inside.to_str().unwrap()).is_ok());
        assert!(validate_deletable_model_path(&root, outside.to_str().unwrap()).is_err());
        // Non-basalt file inside the directory is still refused.
        let txt = root.join("notes.txt");
        std::fs::write(&txt, b"x").unwrap();
        assert!(validate_deletable_model_path(&root, txt.to_str().unwrap()).is_err());

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&outside);
    }

    #[test]
    fn every_variant_has_unique_id() {
        let mut ids = std::collections::HashSet::new();
        for p in model_presets() {
            for v in p.variants {
                assert!(ids.insert(v.id.clone()), "duplicate variant id: {}", v.id);
                // A declared minimum must be positive; 0.0 means "no hard floor".
                assert!(v.min_vram_gb >= 0.0);
            }
        }
    }
}
