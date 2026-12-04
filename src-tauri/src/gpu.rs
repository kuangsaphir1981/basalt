use crate::state::AppState;
use serde::Serialize;
use std::path::Path;
use std::process::Command;
use tauri::State;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub name: String,
    pub compute_capability: String,
    pub driver_version: String,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub is_blackwell: bool,
    pub driver_ok: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskInfo {
    pub mount: String,
    pub label: String,
    pub total_gb: f64,
    pub free_gb: f64,
    /// True if this disk holds the configured model download directory.
    pub is_model_disk: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentInfo {
    pub os: String,
    pub gpu: Option<GpuInfo>,
    pub ram_total_gb: f64,
    pub ram_free_gb: f64,
    /// All fixed disks on the system with real usage data.
    pub disks: Vec<DiskInfo>,
    /// The disk that holds the configured model directory (may differ from C:).
    pub model_disk: Option<DiskInfo>,
    pub python_version: Option<String>,
    pub ready: bool,
    pub issues: Vec<String>,
}

fn parse_driver_major(driver: &str) -> u32 {
    driver.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0)
}

/// Total VRAM of the primary GPU in MiB, or None if nvidia-smi is unavailable.
/// Used by the model catalog to flag packs whose dense weights won't fit.
pub(crate) fn primary_vram_mib() -> Option<u64> {
    query_gpu().map(|g| g.vram_total_mib)
}

/// Query the primary NVIDIA GPU via nvidia-smi.
fn query_gpu() -> Option<GpuInfo> {
    let mut smi = Command::new("nvidia-smi");
    crate::process_util::no_window(&mut smi);
    let output = smi
        .args([
            "--query-gpu=name,compute_cap,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let line = String::from_utf8_lossy(&output.stdout);
    let line = line.lines().next()?.trim();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 5 {
        return None;
    }

    let cc = parts[1].parse::<f32>().unwrap_or(0.0);
    let is_blackwell = cc >= 12.0;
    let driver_ok = parse_driver_major(parts[2]) >= 580;

    Some(GpuInfo {
        name: parts[0].to_string(),
        compute_capability: parts[1].to_string(),
        driver_version: parts[2].to_string(),
        vram_total_mib: parts[3].parse().unwrap_or(0),
        vram_free_mib: parts[4].parse().unwrap_or(0),
        is_blackwell,
        driver_ok,
    })
}

fn query_python() -> Option<String> {
    for exe in ["py", "python", "python3"] {
        let mut cmd = Command::new(exe);
        crate::process_util::no_window(&mut cmd);
        if let Ok(output) = cmd.arg("--version").output() {
            if output.status.success() {
                let v = String::from_utf8_lossy(&output.stdout).trim().to_string();
                let v2 = String::from_utf8_lossy(&output.stderr).trim().to_string();
                let version = if !v.is_empty() { v } else { v2 };
                if version.to_lowercase().contains("python") {
                    return Some(version);
                }
            }
        }
    }
    None
}

/// Read all fixed disks with real usage stats, and find the one holding `target_path`.
fn query_disks(target_path: &Path) -> (Vec<DiskInfo>, Option<DiskInfo>) {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let mut result: Vec<DiskInfo> = Vec::new();

    for d in disks.iter() {
        let total = d.total_space();
        if total == 0 {
            continue; // skip empty/virtual drives
        }
        let mount = d.mount_point().to_string_lossy().to_string();
        let label = d.name().to_string_lossy().to_string();
        result.push(DiskInfo {
            mount: mount.clone(),
            label: if label.is_empty() { mount.clone() } else { label },
            total_gb: total as f64 / 1024.0 / 1024.0 / 1024.0,
            free_gb: d.available_space() as f64 / 1024.0 / 1024.0 / 1024.0,
            is_model_disk: false,
        });
    }

    // Match the model directory to its disk by comparing the mount point prefix.
    // Prefer the longest matching mount (e.g. D:\data over D:\).
    let target = target_path.to_string_lossy().to_string().replace('/', "\\");
    let mut best: Option<(usize, String)> = None;
    for disk in &result {
        let m = disk.mount.trim_end_matches('\\').to_string();
        if target.to_uppercase().starts_with(&m.to_uppercase()) {
            let len = m.len();
            if best.as_ref().map_or(true, |(l, _)| len > *l) {
                best = Some((len, disk.mount.clone()));
            }
        }
    }

    let model_disk = best.and_then(|(_, mount)| {
        result.iter_mut()
            .find(|d| d.mount == mount)
            .map(|d| {
                d.is_model_disk = true;
                d.clone()
            })
    });

    if result.is_empty() {
        // Fallback: use available_parallelism-independent raw stats from the target path.
        if let Ok(meta) = std::fs::metadata(target_path) {
            let _ = meta;
        }
    }

    result.sort_by(|a, b| b.free_gb.partial_cmp(&a.free_gb).unwrap_or(std::cmp::Ordering::Equal));
    (result, model_disk)
}

#[tauri::command]
pub fn check_environment(state: State<'_, AppState>) -> EnvironmentInfo {
    let mut issues = Vec::new();

    let gpu = query_gpu();
    match &gpu {
        None => issues.push("未找到 NVIDIA GPU，或 nvidia-smi 不可用。Basalt 需要 NVIDIA Blackwell 显卡。".to_string()),
        Some(g) => {
            if !g.is_blackwell {
                issues.push(format!(
                    "显卡 {} 的计算能力为 {}，Basalt 要求 12.0（Blackwell，如 RTX 50 系）。",
                    g.name, g.compute_capability
                ));
            }
            if !g.driver_ok {
                issues.push(format!(
                    "NVIDIA 驱动 {} 过旧，需要 R580 或更新版本。",
                    g.driver_version
                ));
            }
        }
    }

    let mut sys = sysinfo::System::new_all();
    sys.refresh_all();
    let ram_total_gb = sys.total_memory() as f64 / 1024.0 / 1024.0 / 1024.0;
    let ram_free_gb = sys.available_memory() as f64 / 1024.0 / 1024.0 / 1024.0;

    let model_dir = state.models_dir();
    let (disks, model_disk) = query_disks(&model_dir);

    if let Some(ref md) = model_disk {
        if md.free_gb < 60.0 {
            issues.push(format!(
                "模型目录所在磁盘 {} 可用空间仅 {:.1} GB，建议至少 60 GB 存放模型。",
                md.mount, md.free_gb
            ));
        }
    } else if disks.is_empty() {
        issues.push("无法读取磁盘空间信息。".to_string());
    }

    let python_version = query_python();
    if python_version.is_none() {
        issues.push("未找到 Python 3.10+，服务进程需要它。".to_string());
    }

    let ready = issues.is_empty();

    EnvironmentInfo {
        os: std::env::consts::OS.to_string(),
        gpu,
        ram_total_gb,
        ram_free_gb,
        disks,
        model_disk,
        python_version,
        ready,
        issues,
    }
}
