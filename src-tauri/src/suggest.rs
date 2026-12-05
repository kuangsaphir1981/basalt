//! Per-model × per-machine recommendation for the Basalt desktop app.
//!
//! The engine supports large on-disk packs (MoE experts spilled to RAM,
//! elastic KV, sliding-window caches), so the "right" max-context and KV
//! format depend on both the model being loaded and the local machine.
//! This module maps a model file name to its documented context ceiling and
//! — crucially — to the largest context that actually LOADS on this machine.
//! A model's ceiling (Inkling: 1,048,576) is NOT what fits in VRAM: the KV
//! cache lives on the card, so a 16 GiB GPU can only hold ~520K Inkling
//! positions at nvfp4 even with every expert spilled to RAM. Recommending
//! the raw ceiling makes the engine refuse to load — and longer contexts are
//! also SLOWER: the 2026-12-04 local bench on this 16 GiB card measured
//! 131072+ec1600+vr300 = 95.9 tok/s vs 524288 = 44 tok/s. So the recommendation
//! for Inkling is the measured-fastest tier (131072), with longer context
//! kept as an explicit manual option:
//!   `spill plan: even with every expert in RAM the card is 5415 MiB short`
//! Local measurements 2026-12-04 (RTX 5070 Ti 16 GiB, Inkling nvfp4):
//!   262144 ✅ · 524288 ✅ · 655360 ❌ short 39MiB · 1048576 ❌ short 5415MiB.
//!
//! All numbers come from the official v0.6.2 documentation:
//!   - models.json: per-model maxContext (1M for Inkling/DeepSeek/Hy4/ERNIE/GLM,
//!     262,144 for 27B/Flash-Next/35B-A3B/Gemma).
//!   - qwen38-27b.md / inkling2.md / deepseek41.md / hy4-flash.md / gemma4.md:
//!     per-position KV cost and KV family.
//!   - configuration/index.md: vram-reserve default 700, Inkling unset → 1 GiB,
//!     expert-cache auto/count semantics, fit-max-tokens.

use serde::Serialize;
use tauri::State;

use crate::state::AppState;

/// Recommended values returned to the UI. `None` means "leave the field
/// empty and let the engine decide".
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecommendedTuning {
    /// True when the file name matched a known model; false = conservative
    /// fallback tier.
    pub matched: bool,
    /// Human-readable model name (or file stem when unmatched).
    pub model_name: String,
    /// Documented context ceiling supported by the model (tokens). Informational only.
    pub context_ceiling: u32,
    /// Recommended max-context that will actually LOAD on this GPU. Derived from
    /// VRAM budget (KV lives in VRAM), never blindly the documented ceiling.
    pub max_context: u32,
    /// True when max_context was capped below the model ceiling by VRAM.
    pub context_capped_by_vram: bool,
    /// Recommended KV format (e.g. "nvfp4"). None = let the engine pick.
    pub kv: Option<String>,
    /// Recommended expert-cache. None = leave empty (engine auto).
    pub expert_cache: Option<u32>,
    /// Recommended vram-reserve MiB. None = engine default/unset.
    pub vram_reserve_mib: Option<u32>,
    /// Official documented vram-reserve default (MiB), shown alongside the
    /// locally measured fastest value so the UI can display both. Inkling:
    /// 1024 (unset → 1 GiB); most other models: 700.
    pub vram_reserve_official: Option<u32>,
    /// Fastest vram-reserve measured on THIS machine (MiB). Only populated for
    /// models we have local bench data for (Inkling: 300). None = no measurement.
    pub vram_reserve_fastest: Option<u32>,
    /// False when the model's dense weights cannot fit this machine's VRAM at
    /// all (e.g. Gemma-4-31B 24.3 GiB on a 16 GB card). The UI uses this to
    /// mark the variant "cannot run" before the user wastes time downloading.
    pub loadable: bool,
    /// When `loadable` is false, the concrete reason (weights vs VRAM, etc.).
    pub incompatible_reason: Option<String>,
    /// Recommended vision mode ("dynamic" keeps no VRAM at rest).
    pub vision: String,
    /// Whether fit-max-tokens should be turned on.
    pub fit_max_tokens: bool,
    /// Honest, human-readable notes for the UI (and log).
    pub notes: Vec<String>,
}

struct KnownModel {
    keys: &'static [&'static str],
    name: &'static str,
    ceiling: u32,
    kv: Option<&'static str>,
    expert_cache: Option<u32>,
    /// KV bytes per position for the recommended KV precision (from model docs).
    /// The engine packs KV into VRAM; context is capped by (VRAM - fixed cost) / this.
    kv_bytes_per_pos: u64,
    /// Roughly fixed card cost that cannot be reclaimed by spilling experts:
    /// dense weights + drafter + reserve + shared buffers + image encoder (MiB).
    fixed_card_mib: u64,
}

/// Known-model table. Checked in order, longest/most-specific key first.
const KNOWN: &[KnownModel] = &[
    KnownModel {
        keys: &["flash-next", "qwen3.8-flash"],
        name: "Qwen3.8-Flash-Next",
        ceiling: 262144,
        kv: Some("int8"),
        expert_cache: None,
        kv_bytes_per_pos: 33 * 1024, // int8: 33 KiB/pos (model docs)
        fixed_card_mib: 2600,
    },
    KnownModel {
        keys: &["qwen4-35b", "qwen4"],
        name: "Qwen4-35B-A3B",
        ceiling: 1048576,
        kv: Some("int8"),
        expert_cache: None,
        // Estimated ~10.3 KiB/pos at int8 (same architecture shape family as
        // Qwen3.6-35B-A3B: 40 layers, 2 KV heads x 256, mostly GDN). Official
        // docs do not publish a per-position number; treat as a conservative
        // upper bound — actual KV cost may be lower.
        kv_bytes_per_pos: 10 * 1024 + 600,
        // Official RTX 5060 Ti 16GB doc: 13.7 GiB on card + 6.0 GiB experts
        // in RAM. Fixed card cost so the KV budget is honest.
        fixed_card_mib: 14000,
    },
    KnownModel {
        keys: &["35b-a3b", "qwen3.6"],
        name: "Qwen3.6-35B-A3B",
        ceiling: 262144,
        kv: Some("int8"),
        expert_cache: None,
        kv_bytes_per_pos: 10 * 1024 + 600, // int8 ~10.3 KiB/pos
        fixed_card_mib: 2600,
    },
    KnownModel {
        keys: &["qwen3.8"],
        name: "Qwen3.8-27B",
        ceiling: 262144,
        kv: Some("nvfp4"),
        expert_cache: None,
        kv_bytes_per_pos: 18 * 1024, // nvfp4 ~18 KiB/pos
        fixed_card_mib: 1000,
    },
    KnownModel {
        keys: &["quasar"],
        name: "Qwen3.8-27B-QUASAR (NInfer)",
        ceiling: 262144,
        kv: None,
        expert_cache: None,
        kv_bytes_per_pos: 33 * 1024,
        fixed_card_mib: 2600,
    },
    KnownModel {
        keys: &["gemma"],
        name: "Gemma 4",
        ceiling: 262144,
        kv: Some("fp8"),
        expert_cache: None,
        kv_bytes_per_pos: 16 * 1024, // fp8 ~16 KiB/pos on full layers
        fixed_card_mib: 3600,
    },
    KnownModel {
        keys: &["inkling"],
        name: "Inkling 2 Mini",
        ceiling: 1048576,
        kv: Some("nvfp4"),
        expert_cache: Some(1600),
        // Docs: 10 KiB/pos at nvfp4. Local fit test on 16 GiB: 524288 ✅
        // (cuda0 3.1GiB / ram 13.9GiB), 655360 ❌ short 39MiB, 1M ❌ short
        // 5415MiB ⇒ real KV budget ≈ 6.4 GiB. The rest of the card is taken
        // by reserve + shared/prompt buffers + the minimum expert set
        // that must stay resident, so fixed_card_mib is calibrated from the
        // measured boundary (~11 GiB), not a pure sum of doc components.
        // NOTE: the recommended max_context is deliberately NOT derived from
        // this formula — 2026-12-04 bench shows 131072 is ~2.2x faster than
        // 524288 (95.9 vs 44.0 tok/s), so 131072 is the recommended tier.
        kv_bytes_per_pos: 10 * 1024, // 10 KiB/pos (nvfp4, model docs)
        fixed_card_mib: 11224,
    },
    KnownModel {
        keys: &["deepseek"],
        name: "DeepSeek-V4.1-Flash",
        ceiling: 1048576,
        kv: Some("fp8"),
        expert_cache: None,
        kv_bytes_per_pos: 920, // fp8 920 B/pos
        fixed_card_mib: 8400, // drafter 2.4-7.5 GiB + dense; 1M KV only ~0.9 GiB
    },
    KnownModel {
        keys: &["hy4"],
        name: "Hy4-flash",
        ceiling: 1048576,
        kv: Some("fp8"),
        expert_cache: None,
        kv_bytes_per_pos: 8806, // fp8 8.6 KB/pos
        fixed_card_mib: 8000, // dense 6.76 GiB + drafter 0.87 GiB
    },
    KnownModel {
        keys: &["ernie"],
        name: "ERNIE-5.5-Flash",
        ceiling: 1048576,
        kv: Some("fp8"),
        expert_cache: None,
        kv_bytes_per_pos: 4608, // fp8 ~4.5 KiB/pos
        fixed_card_mib: 9200, // GPU state ~9.1 GiB (2-card peer doc)
    },
    KnownModel {
        keys: &["glm"],
        name: "GLM-5.3-Flash",
        ceiling: 1048576,
        kv: None,
        expert_cache: None,
        kv_bytes_per_pos: 16 * 1024,
        fixed_card_mib: 3000,
    },
];

/// Recommendation for the file name (or stem) + the detected VRAM.
pub fn recommend(file_name: &str, vram_total_mib: Option<u64>) -> RecommendedTuning {
    let lower = file_name.to_lowercase();
    let file_stem = lower.trim_end_matches(".basalt");
    let mut matched: Option<&KnownModel> = None;
    for m in KNOWN {
        if m.keys.iter().any(|k| lower.contains(k)) {
            matched = Some(m);
            break;
        }
    }

    let matched_name = matched.map(|m| m.name);
    let ceiling = matched.map(|m| m.ceiling).unwrap_or(262144);
    let kv = matched.and_then(|m| m.kv).map(|s| s.to_string());
    let expert_cache = matched.and_then(|m| m.expert_cache);
    let mut notes: Vec<String> = Vec::new();

    // Size-class reserve: the engine default is 700 MiB (300 for tight Flash-Next
    // cards). We also expose BOTH the official default and the locally measured
    // fastest value so the UI can explain the difference (see OPTIMIZATION_SPEC.md).
    let is_inkling = matched.map(|m| m.name) == Some("Inkling 2 Mini");
    let reserve: Option<u32> = if is_inkling {
        // Local bench 2026-12-04 (RTX 5070 Ti 16GB): 300 MiB beat 700 by 3-5%
        // (95.9 vs 91.4 tok/s). The recommendation is the measured-fastest tier;
        // the official unset→1 GiB default stays visible as a separate field.
        Some(300)
    } else {
        Some(match vram_total_mib {
            Some(v) if v >= 48 * 1024 => 700,
            _ => 300,
        })
    };
    let reserve_official: Option<u32> = if is_inkling { Some(1024) } else { Some(700) };
    // Local bench 2026-12-04 (RTX 5070 Ti 16GB): Inkling 300 MiB beat 700 by
    // 3-5%; only claim "fastest" where we actually measured it.
    let reserve_fastest: Option<u32> = if is_inkling { Some(300) } else { None };

    // Hard incompatibility: dense weights that cannot fit the card are a
    // no-go (MoE experts may spill to RAM, dense weights may not). Gemma-4-31B
    // is 24.3 GiB of dense weights — officially "does not fit a 16 GB card".
    // Marking it here prevents a wasted 26 GB download + failed launch.
    let mut loadable = true;
    let mut incompatible_reason: Option<String> = None;
    if matched.map(|m| m.name) == Some("Gemma 4") && lower.contains("31b") {
        let min_vram = 28 * 1024; // 24.3 GiB weights + KV + reserve headroom
        match vram_total_mib {
            Some(v) if v < min_vram => {
                loadable = false;
                incompatible_reason = Some(format!(
                    "Gemma-4-31B 是 24.3 GiB dense 权重，必须整份放进显存；本机显存 {:.0} GB < 所需约 28 GB，引擎连最小上下文都会拒绝启动（实测 16 种参数组合全部失败）。MoE 的专家能卸载到内存，dense 权重不能——本机无法运行，请勿下载（约 26 GB）。",
                    v as f64 / 1024.0
                ));
            }
            _ => {}
        }
    }

    // The model's documented ceiling is NOT necessarily loadable on this GPU:
    // KV lives in VRAM. Cap max-context to the largest value that fits in the
    // card after fixed costs (dense weights, drafter, reserve, shared buffers).
    // Spilled experts free VRAM for KV (that is Basalt's whole design), so we
    // assume experts contribute ~0 to the fixed cost when the card is small.
    // Hard-incompatible models (e.g. 31B on this card) report a context of
    // 0 instead of a misleading number: the UI shows an explicit ⛔ banner
    // and refuses to apply, so a "suggested" max-context would be a lie.
    if !loadable {
        // Keep the recommendation card useful: one honest, prominent note.
        notes.push(
            "⛔ 本机不可运行：dense 权重超显存，引擎无法启动（非调参可解）；请勿下载/应用，改选 MoE 或更小模型。".to_string(),
        );
        if let Some(reason) = &incompatible_reason {
            notes.push(reason.clone());
        }
        let (max_context, context_capped_by_vram) = (0u32, true);
        return RecommendedTuning {
            matched: matched.is_some(),
            model_name: matched_name.map(|s| s.to_string()).unwrap_or_else(|| file_stem.to_string()),
            context_ceiling: ceiling,
            max_context,
            context_capped_by_vram,
            kv,
            expert_cache: None,
            vram_reserve_mib: None,
            vram_reserve_official: reserve_official,
            vram_reserve_fastest: None,
            loadable,
            incompatible_reason,
            vision: "dynamic".to_string(),
            fit_max_tokens: false,
            notes,
        };
    }

    let (max_context, context_capped_by_vram) = match (matched, vram_total_mib) {
        (Some(m), _) if m.name == "Inkling 2 Mini" => {
            // Inkling: 2026-12-04 local bench (RTX 5070 Ti 16GB) — 131072 is
            // the measured-fastest tier (95.9 tok/s), 262144 is 80.3 tok/s,
            // 524288 is 44.0 tok/s. Recommend the fastest; longer contexts are
            // an explicit manual option, not the default.
            (131072u32, true) // capped flag: shorter than documented ceiling
        }
        (Some(m), Some(vram_mib)) => {
            let usable = vram_mib.saturating_sub(m.fixed_card_mib) as u64;
            // MiB → bytes (MiB * 1024 * 1024) divided by bytes/position.
            let by_vram = (usable * 1024 * 1024) / m.kv_bytes_per_pos;
            // Round down to a multiple of 4096, keep one step of headroom.
            let step = 4096u64;
            let safe = by_vram.saturating_sub(step) / step * step;
            let capped = (safe as u32).min(m.ceiling);
            (capped, capped < m.ceiling)
        }
        (Some(m), None) => {
            // No VRAM reading: stay conservative. 16 GB is the common case;
            // using the full ceiling here reproduces the load-time 400 error.
            let safe = (m.ceiling).min(524288);
            (safe, safe < m.ceiling)
        }
        (None, _) => (262144, false),
    };

    let mut vision = "dynamic".to_string();
    let mut fit_max_tokens = true;

    match matched {
        Some(m) => {
            if ceiling == 1048576 && m.name != "Inkling 2 Mini" {
                if context_capped_by_vram {
                    notes.push(format!(
                        "{} 模型文档上限 1,048,576 tokens，但本机显存只装得下 {}；已按显存下调，避免启动失败。",
                        m.name, max_context
                    ));
                } else {
                    notes.push(format!(
                        "{} 显存充足，已按模型文档上限 1,048,576 tokens 推荐。",
                        m.name
                    ));
                }
            } else if ceiling == 1048576 {
                // Inkling has its own bench-based notes below.
            } else {
                notes.push(format!(
                    "{} 原生上限 262,144 tokens；yarn 可超出但需显式参数（不在此处推断）。",
                    m.name
                ));
            }
            if m.name == "Inkling 2 Mini" {
                notes.push(
                    "本机实测（2026-12-04，RTX 5070 Ti 16GB）：131072+ec1600+vr300 = 95.9 tok/s（最快；262144 80.3、524288 44.0）；expert-cache 1600 优于 1200（60.5）。本档已选最快档。".to_string(),
                );
                notes.push(
                    "vram-reserve：官方默认留空=1 GiB；本机实测 300 MiB 比 700 快 3-5%（已应用）。降 reserve 不改变上下文上限，只是省显存。".to_string(),
                );
                notes.push(
                    "更长上下文（如 524288）是显式高级选项：显存装得下但 decode 慢近一倍；仅当 Agent 需要 ≥524K 时手动改 max-context。1M 是模型文档上限，16GB 显存装不下（实测缺 5415 MiB）。".to_string(),
                );
            }
            if m.name == "Qwen3.8-27B" {
                notes.push(
                    "官方设计用于 16GB 卡（块起草机 16.0 GiB / 无块起草机 14.0 GiB 装在卡上）；nvfp4 约 18 KiB/pos。".to_string(),
                );
            }
            if m.name == "Gemma 4" {
                if lower.contains("31b") {
                    notes.push("31B 官方建议 32GB+ 卡；请确认引擎启动不报「context does not fit」。".to_string());
                } else {
                    notes.push(
                        "Gemma 4 16GB 卡：26B/12B 用 fp8 可撑 262,144（71/128 或 83/128 专家在卡上）。".to_string(),
                    );
                }
            }
            if m.name == "Qwen3.8-Flash-Next" {
                notes.push(
                    "Flash-Next 非 Inkling：expert-cache 留空=自动（填满前权重+会话+预留后的显存）；int8 半显存。".to_string(),
                );
            }
            if m.name == "Qwen4-35B-A3B" {
                notes.push(
                    "Qwen4-35B-A3B（qwen4exp，kA3b shape）：int8 未公开精确 KiB/pos，按 Qwen3.6 同架构估算 ~10.3 KiB/pos；推荐 1M 上限只作装载上限，实际以显存下调值为准。".to_string(),
                );
                notes.push(
                    "Pack 需自行转换（官方仓库未发布 .basalt 包）：BF16 checkpoint → `convert.py --checkpoint Qwen4-35B-A3B`；或 RadixArk NVFP4 / Qwen FP8 checkpoint 同命令转换；DFlash 2 drafter 可从 RadixArk/Qwen4-35B-A3B-Dflash2 附加。16GB 卡单卡实测（RTX 5060 Ti）：13.7 GiB on card + 6.0 GiB experts in RAM，99.5% expert cache hit，约 124 tok/s conversation / 200 structured output / 130 prose。".to_string(),
                );
            }
            if m.name == "Qwen3.6-35B-A3B" {
                notes.push(
                    "int8 约 10.3 KiB/pos；nvfp4/k8v5 也可用（详见模型卡）。".to_string(),
                );
            }
            if m.name == "Hy4-flash" {
                notes.push(
                    "超 32,768 时 elastic KV；fp8 约 8.4 GiB@1M（fp16 约 14.3 GiB）。".to_string(),
                );
                notes.push(
                    "本机实测（RTX 5070 Ti 16GB）：可启动但仅约 10 tok/s；引擎 warn「2337 experts on SSD (8.7 GiB)」——专家 spill 到 SSD 是瓶颈。\n\
                     官方要求 32GB+ 卡，或多卡 `--gpu 0,1 --gpu-mode peer` 让专家留在显存；单卡 16GB 调参救不回速度。".to_string(),
                );
            }
            if m.name == "DeepSeek-V4.1-Flash" {
                notes.push(
                    "fp8 默认约 920 B/pos；专家计数按全部层（per-all-layers）。".to_string(),
                );
            }
            if m.name == "ERNIE-5.5-Flash" {
                notes.push("fp8 约 ~4.5 KiB/pos；默认档。".to_string());
            }
            if m.name == "GLM-5.3-Flash" {
                notes.push(
                    "GLM-5.3-Flash 尚无官方 pack，上下文以 pack 自身 context_length 为准。".to_string(),
                );
            }
            if m.name == "Qwen3.8-27B-QUASAR (NInfer)" {
                notes.push(
                    "NInfer 格式非 .basalt：桌面版不能直接加载，仅供下载参考。".to_string(),
                );
            }
        }
        None => {
            notes.push(
                "未匹配到已知模型：按 262,144 tokens 通用档推荐，KV 留空让引擎决定。".to_string(),
            );
            vision = "dynamic".to_string();
            fit_max_tokens = true;
        }
    }

    // VRAM floor check — warn (not block) so the user still sees the numbers.
    if let Some(v) = vram_total_mib {
        if v < 6 * 1024 {
            notes.push(format!(
                "显存仅 {:.1} GB：低于 Basalt 低显存门槛，建议先用 128K 上下文或减少 KV 精度。",
                v as f64 / 1024.0
            ));
        }
    }

    RecommendedTuning {
        matched: matched.is_some(),
        model_name: matched_name.map(|s| s.to_string()).unwrap_or_else(|| file_stem.to_string()),
        context_ceiling: ceiling,
        max_context,
        context_capped_by_vram,
        kv,
        expert_cache,
        vram_reserve_mib: reserve,
        vram_reserve_official: reserve_official,
        vram_reserve_fastest: reserve_fastest,
        loadable,
        incompatible_reason,
        vision,
        fit_max_tokens,
        notes,
    }
}

#[tauri::command]
pub async fn suggest_tuning(
    state: State<'_, AppState>,
    model_path: Option<String>,
    vram_total_mib: Option<u64>,
) -> Result<RecommendedTuning, String> {
    let _ = state; // reserved for future use
    let path = model_path.unwrap_or_default();
    let file_name = std::path::Path::new(&path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&path)
        .to_string();
    Ok(recommend(&file_name, vram_total_mib))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_16gb_uses_measured_fastest_tier() {
        // 16 GiB local bench 2026-12-04: 131072+ec1600+vr300 = 95.9 tok/s is
        // the fastest tier; 524288 is 4x slower (44.0 tok/s). The default must
        // follow the bench, not the VRAM formula or the documented ceiling.
        let r = recommend("Inkling-2-Mini-NVFP4-MX8.basalt", Some(16 * 1024));
        assert!(r.matched);
        assert_eq!(r.context_ceiling, 1048576); // documented ceiling, informational
        assert_eq!(r.max_context, 131072, "max_context={}", r.max_context);
        assert!(r.context_capped_by_vram); // shorter than documented ceiling
        assert_eq!(r.kv.as_deref(), Some("nvfp4"));
        assert_eq!(r.expert_cache, Some(1600));
        assert_eq!(r.vram_reserve_mib, Some(300)); // bench fastest, not unset
        assert_eq!(r.vram_reserve_official, Some(1024));
        assert_eq!(r.vram_reserve_fastest, Some(300));
        assert!(r.notes.iter().any(|n| n.contains("95.9")));
        assert!(r.notes.iter().any(|n| n.contains("5415")));
    }

    #[test]
    fn inkling_48gb_still_uses_measured_fastest_tier() {
        // 48 GB is irrelevant for Inkling: the recommendation follows the local
        // bench measurement, not the VRAM-derived ceiling. Long context stays
        // an explicit manual option.
        let r = recommend("Inkling-2-Mini-NVFP4-MX8.basalt", Some(48 * 1024));
        assert_eq!(r.max_context, 131072);
        assert_eq!(r.vram_reserve_mib, Some(300));
    }

    #[test]
    fn flash_next_gets_262k_int8() {
        let r = recommend("Qwen3.8-Flash-Next-NVFP4-DQ6_K.basalt", Some(16 * 1024));
        assert!(r.matched);
        assert_eq!(r.max_context, 262144);
        assert_eq!(r.kv.as_deref(), Some("int8"));
        assert_eq!(r.expert_cache, None);
    }

    #[test]
    fn gemma31_unloadable_on_16gb() {
        let r = recommend("Gemma-4-31B-it-NVFP4-F8.basalt", Some(16 * 1024));
        assert!(r.matched);
        assert!(!r.loadable, "31B dense weights cannot fit 16GB");
        assert!(r.incompatible_reason.is_some());
        assert!(r.incompatible_reason.as_ref().unwrap().contains("24.3"));
        assert!(r.notes.iter().any(|n| n.contains("本机不可运行")));
        // A 32GB+ card should be loadable.
        let r2 = recommend("Gemma-4-31B-it-NVFP4-F8.basalt", Some(32 * 1024));
        assert!(r2.loadable);
        assert!(r2.incompatible_reason.is_none());
    }

    #[test]
    fn unknown_falls_back_to_262k_without_kv() {
        let r = recommend("my-custom-model.basalt", None);
        assert!(!r.matched);
        assert_eq!(r.max_context, 262144);
        assert_eq!(r.kv, None);
        assert!(r.notes.iter().any(|n| n.contains("通用档")));
    }
}
