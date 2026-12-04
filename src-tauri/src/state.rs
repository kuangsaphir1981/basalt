use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::Child;
use std::sync::Mutex;

/// Persisted user preferences. Stored as settings.json in the app data dir.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Settings {
    /// Where engine archives are downloaded & extracted. Empty = default (app data dir).
    pub engines_dir: String,
    /// Where model packs are downloaded. Empty = default (app data dir).
    pub models_dir: String,
    /// HuggingFace access token (optional). Sent as `Authorization: Bearer ...`
    /// to aria2 for model downloads. Anonymous downloads are heavily
    /// rate-limited by HF; a free token raises the ceiling dramatically.
    #[serde(default)]
    pub hf_token: String,
    /// Max aria2 connections per server. HF/CDN throttles aggressive
    /// parallelism; 8 is a safe default (huggingface_hub uses 4).
    #[serde(default = "default_connections")]
    pub max_connections: u32,
}

fn default_connections() -> u32 {
    8
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engines_dir: String::new(),
            models_dir: String::new(),
            hf_token: String::new(),
            max_connections: default_connections(),
        }
    }
}

/// Global application state shared across Tauri commands.
pub struct AppState {
    /// The currently running `basalt serve` child process, if any.
    pub engine_process: Mutex<Option<Child>>,
    /// PID of the currently running aria2 download, if any. Held so an abrupt
    /// app exit can terminate it instead of leaving an orphan writer (PID is
    /// stored rather than Child because the child is `wait()`ed in place).
    pub download_process: Mutex<Option<u32>>,
    /// File name currently being downloaded. Used to reject a duplicate
    /// download of the same target within one app process.
    pub active_download: Mutex<Option<String>>,
    /// PID of the running embedding sidecar Python process, if any.
    pub embedding_process: Mutex<Option<Child>>,
    /// Port the embedding sidecar listens on (defaults to 6001).
    pub embedding_port: Mutex<u16>,
    /// PID/handle of the running ComfyUI process for text-to-image, if any.
    pub image_gen_process: Mutex<Option<Child>>,
    /// Port the ComfyUI backend listens on (defaults to 8188).
    pub image_gen_port: Mutex<u16>,
    /// Python sidecar that owns the FLUX3 workflow and WebSocket progress.
    pub image_sidecar_process: Mutex<Option<Child>>,
    /// Port the image-generation sidecar listens on (defaults to 8189).
    pub image_sidecar_port: Mutex<u16>,
    /// Per-user data directory: %APPDATA%/com.basalt.desktop
    pub data_dir: PathBuf,
    /// User-configurable directory settings.
    pub settings: Mutex<Settings>,
}

impl AppState {
    pub fn new(data_dir: PathBuf, settings: Settings) -> Self {
        Self {
            engine_process: Mutex::new(None),
            download_process: Mutex::new(None),
            active_download: Mutex::new(None),
            embedding_process: Mutex::new(None),
            embedding_port: Mutex::new(6001),
            image_gen_process: Mutex::new(None),
            image_gen_port: Mutex::new(8188),
            image_sidecar_process: Mutex::new(None),
            image_sidecar_port: Mutex::new(8189),
            data_dir,
            settings: Mutex::new(settings),
        }
    }

    pub fn settings_path(&self) -> PathBuf {
        self.data_dir.join("settings.json")
    }

    /// Directory for engine archives. Falls back to default if unset.
    pub fn engines_dir(&self) -> PathBuf {
        let custom = self
            .settings
            .lock()
            .ok()
            .map(|s| s.engines_dir.clone())
            .unwrap_or_default();
        if custom.is_empty() {
            self.data_dir.join("engines")
        } else {
            PathBuf::from(custom)
        }
    }

    /// Directory for model packs. Falls back to default if unset.
    pub fn models_dir(&self) -> PathBuf {
        let custom = self
            .settings
            .lock()
            .ok()
            .map(|s| s.models_dir.clone())
            .unwrap_or_default();
        if custom.is_empty() {
            self.data_dir.join("models")
        } else {
            PathBuf::from(custom)
        }
    }

    pub fn configs_dir(&self) -> PathBuf {
        self.data_dir.join("configs")
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.data_dir.join("logs")
    }

    pub fn embeddings_dir(&self) -> PathBuf {
        self.data_dir.join("embeddings")
    }

    pub fn image_gen_dir(&self) -> PathBuf {
        self.data_dir.join("image_gen")
    }
}
