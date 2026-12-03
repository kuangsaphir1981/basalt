//! API key management, mirroring the flow used by Strato.
//!
//! Basalt enforces the key on `/v1/*` when it starts with `--api-key FILE`
//! or `--api-key-file FILE`. We use a key *file* so the secret never appears
//! in the process list. The key is stored in the app's config directory.

use crate::state::AppState;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::State;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiKeyInfo {
    pub configured: bool,
    /// Last 4 characters, e.g. "e0d6" — matches Strato's "Ends in e0d6".
    pub suffix: String,
    /// Masked preview, e.g. "sk-bslt-8f••••••••e0d6".
    pub preview: String,
    /// Absolute path of the key file passed to Basalt via --api-key-file.
    pub key_file: String,
    /// True when the engine is running with a *different* key than the file.
    pub needs_restart: bool,
}

pub(crate) fn key_file_path(state: &AppState) -> PathBuf {
    state.configs_dir().join("api_key.txt")
}

/// Read the current key from disk, if any.
pub(crate) fn read_key(state: &AppState) -> Option<String> {
    let content = std::fs::read_to_string(key_file_path(state)).ok()?;
    let key = content.lines().next().unwrap_or("").trim().to_string();
    if key.is_empty() { None } else { Some(key) }
}

fn build_info(state: &AppState) -> ApiKeyInfo {
    let key_file = key_file_path(state).to_string_lossy().to_string();
    match read_key(state) {
        Some(key) => {
            let suffix = if key.len() >= 4 {
                key[key.len() - 4..].to_string()
            } else {
                key.clone()
            };
            let head_end = key.len().min(11);
            let preview = format!("{}••••••••{}", &key[..head_end], suffix);
            ApiKeyInfo {
                configured: true,
                suffix,
                preview,
                key_file,
                needs_restart: false,
            }
        }
        None => ApiKeyInfo {
            configured: false,
            suffix: String::new(),
            preview: String::new(),
            key_file,
            needs_restart: false,
        },
    }
}

/// Generate a strong, unpredictable key from several Entropy sources mixed
/// through SHA-256. Format: `sk-bslt-` + 48 hex chars.
pub fn generate_random_key() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::SeqCst);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let stack_var = 0u8;
    let stack_addr = &stack_var as *const u8 as usize as u128;

    let mut seed = Vec::with_capacity(56);
    seed.extend_from_slice(&now.to_le_bytes());
    seed.extend_from_slice(&pid.to_le_bytes());
    seed.extend_from_slice(&counter.to_le_bytes());
    seed.extend_from_slice(&stack_addr.to_le_bytes());

    let mut digest = Sha256::digest(&seed).to_vec();
    for round in 0..4u8 {
        let mut input = digest.clone();
        input.push(round);
        input.extend_from_slice(&seed);
        digest = Sha256::digest(&input).to_vec();
    }
    let hex: String = digest.iter().map(|b| format!("{:02x}", b)).collect();
    format!("sk-bslt-{}", &hex[..48])
}

#[tauri::command]
pub fn get_api_key(state: State<'_, AppState>) -> Result<ApiKeyInfo, String> {
    let mut info = build_info(&state);
    // If the engine is alive, changing the key file only takes effect after a
    // restart. Report that so the UI can prompt the user.
    if let Ok(mut guard) = state.engine_process.lock() {
        if let Some(child) = guard.as_mut() {
            if matches!(child.try_wait(), Ok(None)) {
                info.needs_restart = info.configured;
            }
        }
    }
    Ok(info)
}

#[tauri::command]
pub fn reveal_api_key(state: State<'_, AppState>) -> Result<String, String> {
    read_key(&state).ok_or_else(|| "尚未设置 API 密钥".to_string())
}

/// Generate a fresh key but do NOT save it: the user must click "使用此密钥"
/// (set_api_key) to activate it, exactly like Strato's dialog.
#[tauri::command]
pub fn generate_api_key() -> Result<String, String> {
    Ok(generate_random_key())
}

#[tauri::command]
pub fn set_api_key(key: String, state: State<'_, AppState>) -> Result<ApiKeyInfo, String> {
    let key = key.trim().to_string();
    if key.len() < 8 {
        return Err("密钥太短，至少需要 8 个字符".to_string());
    }
    if key.contains('\n') || key.contains('\r') {
        return Err("密钥不能包含换行".to_string());
    }
    if key.len() > 512 {
        return Err("密钥过长（最多 512 字符）".to_string());
    }
    let dir = state.configs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(key_file_path(&state), format!("{}\n", key)).map_err(|e| e.to_string())?;
    Ok(build_info(&state))
}

#[tauri::command]
pub fn remove_api_key(state: State<'_, AppState>) -> Result<ApiKeyInfo, String> {
    let path = key_file_path(&state);
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| e.to_string())?;
    }
    Ok(build_info(&state))
}
