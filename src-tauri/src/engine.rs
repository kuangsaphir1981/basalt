use crate::downloader::{fetch_file_silent, FetchEvent};
use crate::state::AppState;
use serde::Serialize;
use std::fs::File;
use std::path::{Path, PathBuf};
use tauri::{ipc::Channel, State};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineInfo {
    pub version: String,
    pub installed: bool,
    pub path: Option<String>,
}

fn release_asset_url(version: &str) -> String {
    format!(
        "https://github.com/jesdga95/basalt/releases/download/v{}/basalt-v{}-windows-x64.zip",
        version, version
    )
}

/// List installed engine versions.
#[tauri::command]
pub async fn list_installed_engines(state: State<'_, AppState>) -> Result<Vec<EngineInfo>, String> {
    let mut result = Vec::new();
    let engines_dir = state.engines_dir();
    if !engines_dir.exists() {
        return Ok(result);
    }
    let entries = std::fs::read_dir(&engines_dir).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('v') && entry.path().join("bin").join("basalt.exe").exists() {
            result.push(EngineInfo {
                version: name.trim_start_matches('v').to_string(),
                installed: true,
                path: Some(entry.path().to_string_lossy().to_string()),
            });
        }
    }
    result.sort_by(|a, b| b.version.cmp(&a.version));
    Ok(result)
}

/// Download and extract an official Basalt Windows release archive.
#[tauri::command]
pub async fn download_engine(
    state: State<'_, AppState>,
    version: String,
    on_event: Channel<FetchEvent>,
) -> Result<(), String> {
    let url = release_asset_url(&version);
    let engines_dir = state.engines_dir();
    std::fs::create_dir_all(&engines_dir).map_err(|e| e.to_string())?;

    let zip_path = engines_dir.join(format!("basalt-v{}-windows-x64.zip", version));

    // Download with aria2 acceleration + resume (silent: we emit our own Done after extraction).
    fetch_file_silent(&state, &url, &zip_path, &on_event).await?;

    let _ = on_event.send(FetchEvent::Log {
        line: "下载完成，正在解压...".to_string(),
    });

    let target_dir = engines_dir.join(format!("v{}", version));
    extract_zip(&zip_path, &target_dir)?;

    let _ = on_event.send(FetchEvent::Done {
        path: target_dir.to_string_lossy().to_string(),
    });

    Ok(())
}

/// Detect whether all zip entries share a single top-level folder.
/// Returns that folder name so it can be stripped during extraction.
fn detect_top_level_folder(archive: &mut zip::ZipArchive<File>) -> Option<std::path::PathBuf> {
    let mut first_component: Option<String> = None;
    for i in 0..archive.len() {
        let item = archive.by_index(i).ok()?;
        let path = item.enclosed_name()?;
        let comps: Vec<_> = path.components().collect();
        if comps.len() < 2 {
            return None; // a file at root means no wrapper folder
        }
        let first = comps[0].as_os_str().to_string_lossy().to_string();
        match &first_component {
            None => first_component = Some(first),
            Some(existing) if existing == &first => {}
            _ => return None, // multiple top-level folders
        }
    }
    first_component.map(std::path::PathBuf::from)
}

fn extract_zip(zip_path: &Path, target_dir: &Path) -> Result<(), String> {
    let file = File::open(zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("无法打开压缩包: {}", e))?;

    std::fs::create_dir_all(target_dir).map_err(|e| e.to_string())?;

    // Official archives wrap everything in a single top-level folder
    // (e.g. `basalt-v0.6.2-windows-x64/`). Strip it so files land directly
    // under target_dir (bin/basalt.exe, serve/, ...).
    let strip_prefix = detect_top_level_folder(&mut archive);

    for i in 0..archive.len() {
        let mut item = archive.by_index(i).map_err(|e| e.to_string())?;
        let relative = match item.enclosed_name() {
            Some(p) => p.to_path_buf(),
            None => continue,
        };
        let relative = match &strip_prefix {
            Some(prefix) => match relative.strip_prefix(prefix) {
                Ok(rest) if !rest.as_os_str().is_empty() => rest.to_path_buf(),
                _ => continue,
            },
            None => relative,
        };
        let out_path = target_dir.join(relative);

        if item.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
            continue;
        }

        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Some(mode) = item.unix_mode() {
                let _ = std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode));
            }
        }

        let mut out_file = File::create(&out_path).map_err(|e| e.to_string())?;
        std::io::copy(&mut item, &mut out_file).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Get the path to basalt.exe for a given engine version.
pub fn basalt_exe(engines_dir: &Path, version: &str) -> PathBuf {
    engines_dir
        .join(format!("v{}", version))
        .join("bin")
        .join("basalt.exe")
}
