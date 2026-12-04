use crate::state::{AppState, Settings};
use serde::Serialize;
use std::path::PathBuf;
use tauri::State;
use tauri_plugin_dialog::DialogExt;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PathsInfo {
    pub engines_dir: String,
    pub models_dir: String,
    pub engines_custom: bool,
    pub models_custom: bool,
    /// Effective (resolved) paths actually used by the app.
    pub effective_engines_dir: String,
    pub effective_models_dir: String,
    /// HuggingFace token (masked? no — returned as-is so the field can be
    /// redisplayed; it is stored locally only).
    pub hf_token: String,
    /// Max aria2 connections per server.
    pub max_connections: u32,
}

pub fn load_settings(data_dir: &std::path::Path) -> Settings {
    let path = data_dir.join("settings.json");
    if !path.exists() {
        return Settings::default();
    }
    match std::fs::read_to_string(&path) {
        Ok(content) => serde_json::from_str(&content).unwrap_or_default(),
        Err(_) => Settings::default(),
    }
}

#[tauri::command]
pub async fn get_paths(state: State<'_, AppState>) -> Result<PathsInfo, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    Ok(PathsInfo {
        engines_dir: settings.engines_dir.clone(),
        models_dir: settings.models_dir.clone(),
        engines_custom: !settings.engines_dir.is_empty(),
        models_custom: !settings.models_dir.is_empty(),
            effective_engines_dir: state.engines_dir().to_string_lossy().to_string(),
            effective_models_dir: state.models_dir().to_string_lossy().to_string(),
            hf_token: settings.hf_token.clone(),
            max_connections: settings.max_connections,
        })
}

#[tauri::command]
pub async fn set_paths(
    state: State<'_, AppState>,
    engines_dir: Option<String>,
    models_dir: Option<String>,
    hf_token: Option<String>,
    max_connections: Option<u32>,
) -> Result<PathsInfo, String> {
    {
        let mut settings = state.settings.lock().map_err(|e| e.to_string())?;
        if let Some(v) = engines_dir {
            settings.engines_dir = v.trim().to_string();
        }
        if let Some(v) = models_dir {
            settings.models_dir = v.trim().to_string();
        }
        if let Some(v) = hf_token {
            settings.hf_token = v.trim().to_string();
        }
        if let Some(v) = max_connections {
            settings.max_connections = v.clamp(1, 16);
        }
        let json = serde_json::to_string_pretty(&*settings).map_err(|e| e.to_string())?;
        std::fs::write(state.settings_path(), json).map_err(|e| e.to_string())?;
    }
    get_paths(state).await
}

/// Open a native folder picker dialog. Returns None if the user cancels.
#[tauri::command]
pub async fn pick_folder(
    app: tauri::AppHandle,
    title: Option<String>,
) -> Result<Option<String>, String> {
    let (tx, rx) = tokio::sync::oneshot::channel::<Option<String>>();
    let mut builder = app.dialog().file();
    if let Some(t) = title {
        builder = builder.set_title(t);
    }
    builder.set_directory(std::env::current_dir().unwrap_or_default()).pick_folder(move |result| {
        let _ = tx.send(result.and_then(|p| p.into_path().ok()).map(|p| p.to_string_lossy().to_string()));
    });
    rx.await.map_err(|e| e.to_string())
}

/// Ensure a directory exists, creating it if needed. Used to pre-validate paths.
#[tauri::command]
pub async fn ensure_dir(path: String) -> Result<bool, String> {
    let p = PathBuf::from(&path);
    if p.exists() {
        return Ok(p.is_dir());
    }
    std::fs::create_dir_all(&p).map_err(|e| e.to_string())?;
    Ok(true)
}
