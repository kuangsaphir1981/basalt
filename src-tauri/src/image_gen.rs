/// Text-to-image backend management (ComfyUI, FLUX 3 Image Klein).
///
/// Mirrors `embedding.rs` lifecycle patterns: process managed in AppState,
/// logs to file, no_window on Windows, status verified via HTTP (never by
/// parsing console text), camelCase JSON fields for the frontend.
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tauri::ipc::Channel;
use tauri::{Manager, State};

const DEFAULT_PORT: u16 = 8188;
const SIDECAR_PORT: u16 = 8189;
const DEFAULT_HOST: &str = "127.0.0.1";

/// Progress events streamed to the frontend while a generation runs.
/// The `step`/`totalSteps` come from ComfyUI's WebSocket `progress` event via
/// the Python sidecar — real diffusion steps, never a fabricated percentage.
#[derive(Clone, Serialize)]
// `rename_all` lowercases the variant tag; `rename_all_fields` camelCases the
// payload keys inside each variant (serde needs both for externally tagged enums).
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum GenEvent {
    /// A new job was accepted by the sidecar.
    Started { job_id: String },
    /// A progress snapshot (phase + real step counters + expanding caption).
    Progress {
        job_id: String,
        phase: String,
        progress: f64,
        step: u32,
        total_steps: u32,
        node: String,
        expanded_caption: Option<String>,
    },
    /// Generation finished successfully with the saved images.
    /// Carries the final step/total counters so the UI can render the complete
    /// "N / N" denominator on the done frame without depending on the last
    /// progress event that may have been dropped.
    Done {
        job_id: String,
        images: Vec<GenImage>,
        expanded_caption: Option<String>,
        step: u32,
        total_steps: u32,
    },
    /// Generation failed or was cancelled.
    Error { job_id: String, message: String },
}

/// FLUX 3 Image Klein — the four components verified in P0.
const FLUX3_UNET: &str = "flux3-image-klein-nvfp4.safetensors";
const FLUX3_CLIP: &str = "qwen3vl_4b_int8_convrot.safetensors";
const FLUX3_UPSAMPLER: &str = "qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors";
const FLUX3_VAE: &str = "flux2-vae.safetensors";

/// Where the runtime came from. Drives both the UI message and the start path.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum ImageBackend {
    /// Reuse an installed NV-AI / NVAI-open ComfyUI (registry ModelDir).
    Nvai,
    /// Basalt's own ComfyUI portable runtime in the app data dir.
    Portable,
    /// Nothing found — user must install before generating.
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGenEnv {
    pub backend: ImageBackend,
    pub ready: bool,
    /// Root of the ComfyUI installation (contains main.py).
    pub comfy_root: String,
    /// Python interpreter inside the venv that has torch + CUDA.
    pub python: String,
    /// Directory holding diffusion_models/, text_encoders/, vae/.
    pub models_dir: String,
    /// Human-readable GPU name, if detected.
    pub gpu: Option<String>,
    /// Message shown in UI (why ready / why not).
    pub message: String,
    /// URL of the official portable download, for the "install" button.
    pub install_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGenStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub host: String,
    pub port: u16,
    pub base_url: String,
    /// "healthy" or an error string from /system_stats.
    pub health: Option<String>,
    pub device: Option<String>,
    pub comfyui_version: Option<String>,
    pub backend: ImageBackend,
    /// Python sidecar (workflow + WS progress) state.
    pub sidecar_running: bool,
    pub sidecar_health: Option<String>,
    /// Last lines of the ComfyUI log (for surfacing failures).
    pub log_tail: Option<String>,
}

/// A text-to-image model advertised to the frontend (from image_models.json).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageModel {
    pub id: String,
    pub name: String,
    pub short_name: String,
    pub description: String,
    pub family: String,
    pub defaults: serde_json::Value,
    pub supports_expand: bool,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenParams {
    /// User prompt (Chinese or English). If `expand` is true this is first
    /// rewritten into a full English caption by the Qwen3.5 upsampler.
    pub prompt: String,
    /// Model id from image_models.json; empty = catalog default.
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub negative_prompt: String,
    #[serde(default = "default_size")]
    pub width: u32,
    #[serde(default = "default_size")]
    pub height: u32,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_cfg")]
    pub cfg: f64,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub expand: bool,
    /// Filename prefix for the saved image; defaults to "basalt".
    #[serde(default)]
    pub filename_prefix: String,
}

fn default_size() -> u32 { 1024 }
fn default_steps() -> u32 { 16 }
fn default_cfg() -> f64 { 1.0 }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenResult {
    pub prompt_id: String,
    pub expanded_caption: Option<String>,
    pub images: Vec<GenImage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenImage {
    pub filename: String,
    pub subfolder: String,
    pub image_type: String,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn log_tail(path: &Path, max_lines: usize) -> String {
    let content = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
}

fn http_client() -> Result<reqwest::Client, String> {
    // Loopback must bypass system proxy — same rule as api.rs / embedding.rs.
    reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())
}

fn base_url(port: u16) -> String {
    format!("http://{}:{}", DEFAULT_HOST, port)
}

/// Read a Windows registry value via PowerShell (no winreg dependency).
/// Returns None on non-Windows or if the key/value is absent.
fn registry_value(path: &str, name: &str) -> Option<String> {
    #[cfg(windows)]
    {
        let escaped_path = path.replace('\'', "''");
        let escaped_name = name.replace('\'', "''");
        let script = format!(
            "$v=(Get-ItemProperty -LiteralPath '{p}' -Name '{n}' -ErrorAction SilentlyContinue).'{n}'; if($v){{Write-Output $v}}",
            p = escaped_path,
            n = escaped_name,
        );
        let mut cmd = Command::new("powershell");
        crate::process_util::no_window(&mut cmd);
        let out = cmd
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
    #[cfg(not(windows))]
    {
        let _ = (path, name);
        None
    }
}

fn venv_python(comfy_root: &Path) -> PathBuf {
    #[cfg(windows)]
    let p = comfy_root.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let p = comfy_root.join(".venv").join("bin").join("python");
    p
}

fn path_exists(p: &Path) -> bool {
    p.exists()
}

/// Detect the environment in priority order: NV-AI registry → portable runtime.
/// Pure path/registry logic; GPU detection is added by the command wrapper.
fn detect_environment_inner(data_dir: &Path) -> (ImageGenEnv, u16) {
    // 1) NV-AI installed edition: registry holds ModelDir + InstallDir.
    if let Some(model_dir) = registry_value(r"HKCU:\Software\NV-AI", "ModelDir") {
        if path_exists(Path::new(&model_dir)) {
            if let Some(install_dir) = registry_value(r"HKCU:\Software\NV-AI", "InstallDir") {
                let comfy_root = Path::new(&install_dir).join("external").join("comfyui");
                let python = venv_python(&comfy_root);
                if comfy_root.join("main.py").exists() && python.exists() {
                    let port = registry_value(r"HKCU:\Software\NV-AI", "Port")
                        .and_then(|s| s.parse::<u16>().ok())
                        .map(|_| DEFAULT_PORT)
                        .unwrap_or(DEFAULT_PORT);
                    return (
                        ImageGenEnv {
                            backend: ImageBackend::Nvai,
                            ready: true,
                            comfy_root: comfy_root.to_string_lossy().to_string(),
                            python: python.to_string_lossy().to_string(),
                            models_dir: model_dir.clone(),
                            gpu: None,
                            message: format!("检测到本机 NV-AI 环境，模型目录：{}", model_dir),
                            install_url: None,
                        },
                        port,
                    );
                }
            }
        }
    }

    // 2) Basalt's own portable runtime in app data dir.
    let comfy_root = data_dir.join("runtime").join("comfyui");
    let python = venv_python(&comfy_root);
    let models_dir = comfy_root.join("models");
    if comfy_root.join("main.py").exists() && python.exists() {
        return (
            ImageGenEnv {
                backend: ImageBackend::Portable,
                ready: true,
                comfy_root: comfy_root.to_string_lossy().to_string(),
                python: python.to_string_lossy().to_string(),
                models_dir: models_dir.to_string_lossy().to_string(),
                gpu: None,
                message: "已安装 Basalt 内置 ComfyUI 环境".to_string(),
                install_url: None,
            },
            DEFAULT_PORT,
        );
    }

    // 3) Nothing installed.
    (
        ImageGenEnv {
            backend: ImageBackend::None,
            ready: false,
            comfy_root: comfy_root.to_string_lossy().to_string(),
            python: python.to_string_lossy().to_string(),
            models_dir: models_dir.to_string_lossy().to_string(),
            gpu: None,
            message: "未检测到 ComfyUI 环境。请点击「一键安装」下载 ComfyUI 官方便携版（约 2.1GB），或安装 NV-AI。".to_string(),
            install_url: Some(
                "https://github.com/comfyanonymous/ComfyUI/releases/download/v0.47.0/ComfyUI_windows_portable_nvidia.7z".to_string(),
            ),
        },
        DEFAULT_PORT,
    )
}

/// Build the FLUX3 text-to-image API prompt (verified in P0).
/// Pure function so it can be unit-tested without ComfyUI.
fn build_image_prompt(caption: &str, negative: &str, p: &GenParams) -> Value {
    let seed = p.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
    });
    json!({
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": FLUX3_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": FLUX3_CLIP, "type": "flux3"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX3_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {
            "text": caption, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {
            "text": negative, "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": p.width, "height": p.height, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": p.steps, "cfg": p.cfg,
            "sampler_name": "euler", "scheduler": "simple",
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
            "latent_image": ["6", 0], "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {
            "samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {
            "filename_prefix": if p.filename_prefix.trim().is_empty() {
                "basalt"
            } else {
                p.filename_prefix.trim()
            },
            "images": ["8", 0]}}
    })
}

/// Build the Qwen3.5 prompt-upsampler API prompt (verified in P0).
fn build_expand_prompt(user_prompt: &str, system: &str, width: u32, height: u32) -> Value {
    let canvas = format!("TARGET CANVAS: {}:{}\n{}", width, height, user_prompt);
    json!({
        "1": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": FLUX3_UPSAMPLER, "type": "flux3", "device": "default"}},
        "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": system}},
        "3": {"class_type": "TextGenerate", "inputs": {
            "clip": ["1", 0], "prompt": canvas, "max_length": 3584,
            "sampling_mode": "on",
            "sampling_mode.temperature": 1.0, "sampling_mode.top_k": 1,
            "sampling_mode.top_p": 0.95, "sampling_mode.min_p": 0.0,
            "sampling_mode.repetition_penalty": 1.0, "sampling_mode.seed": 0,
            "sampling_mode.presence_penalty": 1.5,
            "thinking": false, "use_default_template": true, "mtp": "off",
            "system_prompt": ["2", 0]}},
        "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}}
    })
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

/// Detect ComfyUI environment. Safe to call before anything is installed.
#[tauri::command]
pub async fn detect_image_gen_env(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<ImageGenEnv, String> {
    let (mut env, _port) = detect_environment_inner(&state.data_dir);

    // Fill GPU name from the existing gpu module when available.
    env.gpu = crate::gpu::check_environment(state.clone())
        .gpu
        .map(|g| g.name);

    // If NV-AI is detected, persist its paths so a later start() does not
    // depend on the registry being readable again.
    if env.ready {
        let cfg = json!({
            "backend": env.backend,
            "comfyRoot": env.comfy_root,
            "python": env.python,
            "modelsDir": env.models_dir,
            "updatedAt": chrono::Utc::now().to_rfc3339(),
        });
        let cfg_path = state.data_dir.join("image_gen").join("environment.json");
        if let Some(parent) = cfg_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg).unwrap_or_default());
    }

    // Materialize the BFL system prompt into the data dir once, so the
    // generate command always reads the full version even in portable builds
    // where the bundled resource path differs.
    let prompt_dst = state.image_gen_dir().join("flux3_t2i_system.txt");
    if !prompt_dst.exists() {
        let _ = std::fs::create_dir_all(state.image_gen_dir());
        let mut sources: Vec<PathBuf> = Vec::new();
        if let Ok(res) = app.path().resource_dir() {
            sources.push(res.join("flux3_t2i_system.txt"));
        }
        if let Ok(exe) = std::env::current_exe() {
            sources.push(exe.parent().unwrap_or(&exe).join("resources").join("flux3_t2i_system.txt"));
        }
        for src in sources {
            if let Ok(content) = std::fs::read_to_string(&src) {
                if content.contains("prompt upsampler") {
                    let _ = std::fs::write(&prompt_dst, content);
                    break;
                }
            }
        }
    }
    Ok(env)
}

/// Materialize the bundled sidecar script into the data dir (so portable
/// builds with a virtual resource path still work), then launch it with the
/// ComfyUI venv Python which already has aiohttp.
fn start_sidecar(
    app: &tauri::AppHandle,
    state: &AppState,
    env: &ImageGenEnv,
    comfy_port: u16,
) -> Result<(), String> {
    let dir = state.image_gen_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let script_dst = dir.join("image_sidecar.py");

    // Copy a bundled resource into the app-data dir when missing or changed.
    // `rel` is the filename under resources/ (or scripts/ as a dev fallback).
    fn copy_resource(app: &tauri::AppHandle, rel: &str, dst: &Path) {
        let mut sources: Vec<PathBuf> = Vec::new();
        if let Ok(res) = app.path().resource_dir() {
            sources.push(res.join("resources").join(rel));
            sources.push(res.join(rel));
        }
        if let Ok(exe) = std::env::current_exe() {
            sources.push(exe.parent().unwrap_or(&exe).join("resources").join(rel));
        }
        sources.push(PathBuf::from("resources").join(rel));
        sources.push(PathBuf::from("scripts").join(rel));
        for src in &sources {
            if let Ok(meta_src) = std::fs::metadata(src) {
                let should_copy = match std::fs::metadata(dst) {
                    Ok(meta_dst) => meta_src.len() != meta_dst.len(),
                    Err(_) => true,
                };
                if should_copy {
                    if let Ok(content) = std::fs::read(src) {
                        let _ = std::fs::write(dst, content);
                    }
                }
                break;
            }
        }
    }

    copy_resource(app, "image_sidecar.py", &script_dst);
    if !script_dst.exists() {
        return Err("找不到 image_sidecar.py 资源文件".to_string());
    }
    let catalog_dst = dir.join("image_models.json");
    copy_resource(app, "image_models.json", &catalog_dst);

    let system_prompt = dir.join("flux3_t2i_system.txt");
    let sidecar_port = *state.image_sidecar_port.lock().map_err(|e| e.to_string())?;

    let log_dir = state.logs_dir();
    let log_path = log_dir.join("image_sidecar.log");
    let log_file = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;

    let python = PathBuf::from(&env.python);
    let mut cmd = Command::new(&python);
    cmd.arg(&script_dst)
        .arg("--comfy-url")
        .arg(base_url(comfy_port))
        .arg("--port")
        .arg(sidecar_port.to_string())
        .arg("--client-id")
        .arg("basalt-desktop")
        .arg("--system-prompt")
        .arg(&system_prompt)
        .arg("--models-catalog")
        .arg(&catalog_dst)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log_file));
    crate::process_util::no_window(&mut cmd);

    let child = cmd
        .spawn()
        .map_err(|e| format!("启动文生图侧车失败：{}", e))?;
    {
        let mut guard = state.image_sidecar_process.lock().map_err(|e| e.to_string())?;
        *guard = Some(child);
    }
    Ok(())
}

/// Start ComfyUI with the detected runtime. Uses a dedicated port so it never
/// collides with an NV-AI instance the user may already have running.
#[tauri::command]
pub async fn start_image_gen(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<ImageGenStatus, String> {
    let already = {
        let guard = state.image_gen_process.lock().map_err(|e| e.to_string())?;
        guard.is_some()
    };
    if already {
        return Err("文生图服务已在运行".to_string());
    }

    let (env, _port) = detect_environment_inner(&state.data_dir);
    if !env.ready {
        return Err(env.message);
    }

    let port = *state.image_gen_port.lock().map_err(|e| e.to_string())?;
    let comfy_root = PathBuf::from(&env.comfy_root);
    let python = PathBuf::from(&env.python);
    if !comfy_root.join("main.py").exists() {
        return Err(format!("找不到 ComfyUI main.py：{}", comfy_root.display()));
    }
    if !python.exists() {
        return Err(format!("找不到 ComfyUI venv Python：{}", python.display()));
    }

    let log_dir = state.logs_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("comfyui.log");
    let log_file = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;

    let mut cmd = Command::new(&python);
    cmd.current_dir(&comfy_root)
        .arg("main.py")
        .arg("--port")
        .arg(port.to_string())
        .arg("--listen")
        .arg(DEFAULT_HOST)
        .arg("--disable-auto-launch")
        .arg("--feature-flag")
        .arg("local_web_sso=false")
        .arg("--feature-flag")
        .arg("partner_node_token=false")
        .arg("--models-directory")
        .arg(&env.models_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log_file));
    crate::process_util::no_window(&mut cmd);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动 ComfyUI 失败：{}", e))?;
    let pid = child.id();

    // Fail fast: catch syntax errors / missing DLL / bad venv.
    tokio::time::sleep(tokio::time::Duration::from_millis(700)).await;
    if let Ok(Some(status)) = child.try_wait() {
        let tail = log_tail(&log_path, 8);
        return Err(format!(
            "ComfyUI 启动后立即退出（{}）。日志：{}",
            status,
            if tail.is_empty() { "（空）".to_string() } else { tail }
        ));
    }

    {
        let mut guard = state.image_gen_process.lock().map_err(|e| e.to_string())?;
        *guard = Some(child);
    }

    // Plan B: start the Python sidecar that owns the workflow + WS progress.
    // It runs in the SAME venv (has aiohttp) and points back at ComfyUI.
    start_sidecar(&app, &state, &env, port)?;

    Ok(ImageGenStatus {
        running: true,
        pid: Some(pid),
        host: DEFAULT_HOST.to_string(),
        port,
        base_url: base_url(port),
        health: None,
        device: None,
        comfyui_version: None,
        backend: env.backend,
        sidecar_running: true,
        sidecar_health: None,
        log_tail: Some(log_tail(&log_path, 5)),
    })
}

#[tauri::command]
pub async fn stop_image_gen(state: State<'_, AppState>) -> Result<ImageGenStatus, String> {
    // Stop the sidecar first (it holds the WS), then ComfyUI to free VRAM.
    {
        let mut guard = state.image_sidecar_process.lock().map_err(|e| e.to_string())?;
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    {
        let mut guard = state.image_gen_process.lock().map_err(|e| e.to_string())?;
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let (env, _port) = detect_environment_inner(&state.data_dir);
    let port = *state.image_gen_port.lock().map_err(|e| e.to_string())?;
    Ok(ImageGenStatus {
        running: false,
        pid: None,
        host: DEFAULT_HOST.to_string(),
        port,
        base_url: base_url(port),
        health: None,
        device: None,
        comfyui_version: None,
        backend: env.backend,
        sidecar_running: false,
        sidecar_health: None,
        log_tail: None,
    })
}

/// Read the model catalog. Prefers the app-data copy (written at sidecar
/// start), then the bundled resource paths. Never fails: returns [] if absent.
#[tauri::command]
pub async fn list_image_models(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<Vec<ImageModel>, String> {
    let mut candidates = vec![state.image_gen_dir().join("image_models.json")];
    if let Ok(res) = app.path().resource_dir() {
        candidates.push(res.join("resources").join("image_models.json"));
        candidates.push(res.join("image_models.json"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let dir = exe.parent().unwrap_or(&exe);
        candidates.push(dir.join("resources").join("image_models.json"));
    }
    candidates.push(PathBuf::from("resources/image_models.json"));
    candidates.push(PathBuf::from("scripts/image_models.json"));

    for path in candidates {
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(doc) = serde_json::from_str::<Value>(&text) {
                let mut out = Vec::new();
                if let Some(arr) = doc.get("models").and_then(|v| v.as_array()) {
                    for (i, m) in arr.iter().enumerate() {
                        out.push(ImageModel {
                            id: m.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            name: m.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            short_name: m.get("shortName").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            description: m.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            family: m.get("family").and_then(|v| v.as_str()).unwrap_or("flux3").to_string(),
                            defaults: m.get("defaults").cloned().unwrap_or(json!({})),
                            supports_expand: m.get("supportsExpand").and_then(|v| v.as_bool()).unwrap_or(false),
                            is_default: i == 0,
                        });
                    }
                }
                if !out.is_empty() {
                    return Ok(out);
                }
            }
        }
    }
    Ok(Vec::new())
}

#[tauri::command]
pub async fn get_image_gen_status(state: State<'_, AppState>) -> Result<ImageGenStatus, String> {
    let (running, pid) = {
        let mut guard = state.image_gen_process.lock().map_err(|e| e.to_string())?;
        let r = guard.is_some();
        let p = guard.as_ref().map(|c| c.id());
        if r {
            match guard.as_mut().unwrap().try_wait() {
                Ok(Some(_)) => {
                    *guard = None;
                    (false, None)
                }
                Ok(None) | Err(_) => (r, p),
            }
        } else {
            (false, None)
        }
    };

    let port = *state.image_gen_port.lock().map_err(|e| e.to_string())?;
    let sidecar_port = *state.image_sidecar_port.lock().map_err(|e| e.to_string())?;
    let (mut sidecar_running, sidecar_pid) = {
        let mut guard = state.image_sidecar_process.lock().map_err(|e| e.to_string())?;
        let r = guard.is_some();
        let p = guard.as_ref().map(|c| c.id());
        if r {
            match guard.as_mut().unwrap().try_wait() {
                Ok(Some(_)) => { *guard = None; (false, p) }
                Ok(None) | Err(_) => (r, p),
            }
        } else {
            (false, p)
        }
    };
    let _ = sidecar_pid;
    let (env, _port) = detect_environment_inner(&state.data_dir);
    let log_path = state.logs_dir().join("comfyui.log");

    // Authoritative sidear health from its /healthz, never console text.
    let mut sidecar_health = None;
    if sidecar_running {
        if let Ok(client) = http_client() {
            match client.get(format!("{}/healthz", base_url(sidecar_port))).send().await {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<Value>().await {
                        Ok(v) => sidecar_health = Some(
                            v.get("status").and_then(|s| s.as_str()).unwrap_or("ok").to_string()
                        ),
                        Err(_) => sidecar_health = Some("响应解析失败".to_string()),
                    }
                }
                Ok(resp) => sidecar_health = Some(format!("HTTP {}", resp.status())),
                Err(_) => { sidecar_health = Some("连接失败".to_string()); sidecar_running = false; }
            }
        }
    }

    // Authoritative status from ComfyUI itself, never console text.
    let mut health = None;
    let mut device = None;
    let mut version = None;
    if running {
        if let Ok(client) = http_client() {
            match client.get(format!("{}/system_stats", base_url(port))).send().await {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<Value>().await {
                        Ok(stats) => {
                            health = Some("healthy".to_string());
                            version = stats
                                .get("system")
                                .and_then(|s| s.get("comfyui_version"))
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string());
                            device = stats
                                .get("devices")
                                .and_then(|d| d.get(0))
                                .and_then(|v| v.get("name"))
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string());
                        }
                        Err(_) => health = Some("状态响应解析失败".to_string()),
                    }
                }
                Ok(resp) => health = Some(format!("HTTP {}", resp.status())),
                Err(_) => health = Some("连接失败".to_string()),
            }
        }
    }

    Ok(ImageGenStatus {
        running,
        pid,
        host: DEFAULT_HOST.to_string(),
        port,
        base_url: base_url(port),
        health,
        device,
        comfyui_version: version,
        backend: env.backend,
        sidecar_running,
        sidecar_health,
        log_tail: Some(log_tail(&log_path, 5)),
    })
}

/// Generate an image through the Python sidecar, streaming REAL per-step
/// progress to the frontend. The sidecar owns the FLUX3 workflow + the WS
/// listener; this command only submits a job and polls its state at high
/// frequency, forwarding each snapshot as a `GenEvent::Progress`.
#[tauri::command]
pub async fn generate_image(
    state: State<'_, AppState>,
    params: GenParams,
    on_event: Channel<GenEvent>,
) -> Result<GenResult, String> {
    let running = {
        let guard = state.image_gen_process.lock().map_err(|e| e.to_string())?;
        guard.is_some()
    };
    let sidecar_running = {
        let guard = state.image_sidecar_process.lock().map_err(|e| e.to_string())?;
        guard.is_some()
    };
    if !running || !sidecar_running {
        return Err("文生图服务未启动，请先点击「启动服务」".to_string());
    }

    let sidecar_port = *state.image_sidecar_port.lock().map_err(|e| e.to_string())?;
    let client = http_client()?;
    let url = base_url(sidecar_port);

    // Frontend expects these exact param names (camelCase).
    let payload = json!({
        "prompt": params.prompt,
        "model": params.model,
        "negativePrompt": params.negative_prompt,
        "width": params.width,
        "height": params.height,
        "steps": params.steps,
        "cfg": params.cfg,
        "seed": params.seed,
        "expand": params.expand,
        "filenamePrefix": params.filename_prefix,
    });

    let resp = client
        .post(format!("{}/generate", url))
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("提交生成任务失败：{}", e))?;
    let status = resp.status();
    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("提交响应解析失败：{}", e))?;
    if !status.is_success() {
        let msg = body.get("error").and_then(|v| v.as_str()).unwrap_or("未知错误");
        return Err(format!("生成任务被拒绝：{}", msg));
    }
    let job_id = body
        .get("jobId")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "侧车响应缺少 jobId".to_string())?
        .to_string();

    let _ = on_event.send(GenEvent::Started { job_id: job_id.clone() });

    // Poll the sidecar job state. Each snapshot carries the real ComfyUI step.
    const POLL_MS: u64 = 350;
    const MAX_WAIT_SECS: u64 = 600;
    let started = std::time::Instant::now();
    let mut last_caption: Option<String> = None;

    loop {
        if started.elapsed().as_secs() > MAX_WAIT_SECS {
            let _ = on_event.send(GenEvent::Error {
                job_id: job_id.clone(),
                message: "生成超时（10 分钟），请查看 ComfyUI 日志".to_string(),
            });
            return Err("生成超时".to_string());
        }

        let job: Value = match client
            .get(format!("{}/job/{}", url, job_id))
            .send()
            .await
        {
            Ok(resp) => match resp.json::<Value>().await {
                Ok(v) => v,
                Err(_) => {
                    tokio::time::sleep(tokio::time::Duration::from_millis(POLL_MS)).await;
                    continue;
                }
            },
            Err(_) => {
                tokio::time::sleep(tokio::time::Duration::from_millis(POLL_MS)).await;
                continue;
            }
        };

        let phase = job.get("phase").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let progress = job.get("progress").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let step = job.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let total = job.get("totalSteps").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let node = job.get("node").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let caption = job
            .get("expandedCaption")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if caption.is_some() {
            last_caption = caption.clone();
        }

        match phase.as_str() {
            "done" => {
                let mut images = Vec::new();
                if let Some(arr) = job.get("images").and_then(|v| v.as_array()) {
                    for img in arr {
                        images.push(GenImage {
                            filename: img.get("filename").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            subfolder: img.get("subfolder").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                            image_type: img.get("type").and_then(|v| v.as_str()).unwrap_or("output").to_string(),
                        });
                    }
                }
                let _ = on_event.send(GenEvent::Done {
                    job_id: job_id.clone(),
                    images: images.clone(),
                    expanded_caption: last_caption.clone(),
                    step,
                    total_steps: total,
                });
                return Ok(GenResult {
                    prompt_id: job_id,
                    expanded_caption: last_caption,
                    images,
                });
            }
            "error" => {
                let msg = job
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("生成失败")
                    .to_string();
                let _ = on_event.send(GenEvent::Error {
                    job_id: job_id.clone(),
                    message: msg.clone(),
                });
                return Err(msg);
            }
            "cancelled" => {
                let _ = on_event.send(GenEvent::Error {
                    job_id: job_id.clone(),
                    message: "已取消".to_string(),
                });
                return Err("已取消".to_string());
            }
            _ => {
                let _ = on_event.send(GenEvent::Progress {
                    job_id: job_id.clone(),
                    phase,
                    progress,
                    step,
                    total_steps: total,
                    node,
                    expanded_caption: caption,
                });
            }
        }

        tokio::time::sleep(tokio::time::Duration::from_millis(POLL_MS)).await;
    }
}

/// System prompt for expansion — reads bundled resource via current exe / cwd.
fn system_prompt_from_state(state: &AppState) -> String {
    let mut candidates = vec![
        state.image_gen_dir().join("flux3_t2i_system.txt"),
        state.data_dir.join("resources").join("flux3_t2i_system.txt"),
        PathBuf::from("resources/flux3_t2i_system.txt"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        let dir = exe.parent().unwrap_or(&exe);
        candidates.push(dir.join("resources").join("flux3_t2i_system.txt"));
    }
    for p in candidates {
        if let Ok(s) = std::fs::read_to_string(&p) {
            if !s.trim().is_empty() {
                return s;
            }
        }
    }
    "You are the prompt upsampler of a text-to-image model. Expand the user's short request into ONE detailed, self-contained English caption. Output only the caption, no explanations, Markdown, JSON or quotes. Keep every subject, attribute, count and spatial constraint. Open with the medium convention such as 'Full-color outdoor photograph, ...'. Typical length 100 to 350 words.".to_string()
}

async fn submit_prompt(client: &reqwest::Client, url: &str, prompt: Value) -> Result<String, String> {
    let resp = client
        .post(format!("{}/prompt", url))
        .json(&json!({"prompt": prompt, "client_id": "basalt-desktop"}))
        .send()
        .await
        .map_err(|e| format!("提交任务失败：{}", e))?;
    let status = resp.status();
    let body: Value = resp
        .json()
        .await
        .map_err(|e| format!("提交响应解析失败：{}", e))?;
    if !status.is_success() {
        return Err(format!(
            "ComfyUI 拒绝任务（HTTP {}）：{}",
            status,
            body.to_string().chars().take(300).collect::<String>()
        ));
    }
    body.get("prompt_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("提交响应缺少 prompt_id：{}", body))
}

async fn wait_for_text(
    client: &reqwest::Client,
    url: &str,
    prompt_id: &str,
    timeout_secs: u64,
) -> Result<String, String> {
    for _ in 0..timeout_secs {
        let hist: Value = client
            .get(format!("{}/history/{}", url, prompt_id))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        if let Some(item) = hist.get(prompt_id) {
            if item.get("status").and_then(|s| s.get("status_str")).and_then(|v| v.as_str())
                == Some("error")
            {
                return Err("提示词扩写失败，请查看 ComfyUI 日志".to_string());
            }
            if let Some(outputs) = item.get("outputs") {
                for (_node, out) in outputs.as_object().unwrap_or(&serde_json::Map::new()) {
                    if let Some(text) = out.get("text") {
                        let joined = match text {
                            Value::Array(a) => a
                                .iter()
                                .filter_map(|v| v.as_str())
                                .collect::<Vec<_>>()
                                .join("\n"),
                            Value::String(s) => s.clone(),
                            _ => String::new(),
                        };
                        if !joined.trim().is_empty() {
                            return Ok(joined);
                        }
                    }
                }
            }
        }
        tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;
    }
    Err("提示词扩写超时".to_string())
}

async fn wait_for_images(
    client: &reqwest::Client,
    url: &str,
    prompt_id: &str,
    timeout_secs: u64,
) -> Result<Vec<GenImage>, String> {
    for _ in 0..timeout_secs {
        let hist: Value = client
            .get(format!("{}/history/{}", url, prompt_id))
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        if let Some(item) = hist.get(prompt_id) {
            if item.get("status").and_then(|s| s.get("status_str")).and_then(|v| v.as_str())
                == Some("error")
            {
                return Err("出图失败，请查看 ComfyUI 日志".to_string());
            }
            let mut images = Vec::new();
            if let Some(outputs) = item.get("outputs") {
                for (_node, out) in outputs.as_object().unwrap_or(&serde_json::Map::new()) {
                    if let Some(arr) = out.get("images").and_then(|v| v.as_array()) {
                        for img in arr {
                            images.push(GenImage {
                                filename: img.get("filename").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                                subfolder: img.get("subfolder").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                                image_type: img.get("type").and_then(|v| v.as_str()).unwrap_or("output").to_string(),
                            });
                        }
                    }
                }
            }
            if !images.is_empty() {
                return Ok(images);
            }
        }
        tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;
    }
    Err("出图超时".to_string())
}

/// Cancel the running generation. ComfyUI deletes queued items and interrupts
/// the active one, so the GPU is actually released (not just hidden in UI).
#[tauri::command]
pub async fn cancel_image_gen(state: State<'_, AppState>) -> Result<String, String> {
    let sidecar_running = {
        let guard = state.image_sidecar_process.lock().map_err(|e| e.to_string())?;
        guard.is_some()
    };
    if !sidecar_running {
        return Err("文生图服务未启动".to_string());
    }
    let sidecar_port = *state.image_sidecar_port.lock().map_err(|e| e.to_string())?;
    let client = http_client()?;
    // The sidecar sets cancel_requested, clears the queue and interrupts the
    // active ComfyUI prompt so the GPU is actually released.
    match client
        .post(format!("{}/cancel", base_url(sidecar_port)))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => Ok("已取消当前任务".to_string()),
        Ok(resp) => Err(format!("取消失败：HTTP {}", resp.status())),
        Err(e) => Err(format!("取消失败：{}", e)),
    }
}

/// Return a generated image as a base64 data URL so the frontend can render
/// it without needing Tauri's assetProtocol scope (works in portable builds).
#[tauri::command]
pub async fn get_image_gen_image_data(
    state: State<'_, AppState>,
    image: GenImage,
) -> Result<String, String> {
    let path = image_path_inner(&state, &image)?;
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("读取图片失败：{}", e))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    };
    let encoded = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &bytes);
    Ok(format!("data:{};base64,{}", mime, encoded))
}

fn image_path_inner(state: &AppState, image: &GenImage) -> Result<PathBuf, String> {
    let (env, _port) = detect_environment_inner(&state.data_dir);
    if env.backend == ImageBackend::Nvai {
        let data_dir = registry_value(r"HKCU:\Software\NV-AI", "DataDir")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(&env.comfy_root).join("output"));
        let candidate = data_dir
            .join("comfy-main")
            .join("output")
            .join(&image.subfolder)
            .join(&image.filename);
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    let candidate = PathBuf::from(&env.comfy_root)
        .join("output")
        .join(&image.subfolder)
        .join(&image.filename);
    if !candidate.exists() {
        return Err(format!("找不到生成的图片：{}", candidate.display()));
    }
    Ok(candidate)
}

/// Absolute path to a generated image, for the frontend preview `<img src>`.
#[tauri::command]
pub async fn get_image_gen_image_path(
    state: State<'_, AppState>,
    image: GenImage,
) -> Result<String, String> {
    Ok(image_path_inner(&state, &image)?
        .to_string_lossy()
        .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GenEvent must serialize to the exact shape the frontend reads:
    /// externally-tagged variant + camelCase payload fields.
    #[test]
    fn gen_event_serializes_camel_case_payload() {
        let e = GenEvent::Progress {
            job_id: "abc".into(), phase: "sampling".into(), progress: 52.5,
            step: 8, total_steps: 16, node: "7".into(), expanded_caption: None,
        };
        let v = serde_json::to_value(&e).unwrap();
        let payload = v.get("Progress").or_else(|| v.get("progress")).unwrap();
        assert_eq!(payload["jobId"], "abc");
        assert_eq!(payload["step"], 8);
        assert_eq!(payload["totalSteps"], 16);
        assert_eq!(payload["progress"], 52.5);
    }

    /// The Done variant carries the final step/total counters so the frontend
    /// can render "N / N" on the completion frame without relying on the last
    /// progress event that may have been coalesced or dropped.
    #[test]
    fn gen_event_done_carries_final_counters() {
        let e = GenEvent::Done {
            job_id: "abc".into(),
            images: vec![GenImage {
                filename: "basalt_00002_.png".into(),
                subfolder: String::new(),
                image_type: "output".into(),
            }],
            expanded_caption: Some("a caption".into()),
            step: 16,
            total_steps: 16,
        };
        let v = serde_json::to_value(&e).unwrap();
        let payload = v.get("Done").or_else(|| v.get("done")).unwrap();
        assert_eq!(payload["jobId"], "abc");
        assert_eq!(payload["step"], 16);
        assert_eq!(payload["totalSteps"], 16);
        assert_eq!(payload["expandedCaption"], "a caption");
        assert_eq!(payload["images"].as_array().unwrap().len(), 1);
    }

    fn params() -> GenParams {
        GenParams {
            prompt: "一只红狐狸".to_string(),
            model: String::new(),
            negative_prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 16,
            cfg: 1.0,
            seed: Some(123),
            expand: false,
            filename_prefix: String::new(),
        }
    }

    /// The bundled model catalog must parse into frontend-ready ImageModel rows.
    #[test]
    fn bundled_catalog_lists_both_models() {
        let text = std::fs::read_to_string("resources/image_models.json").unwrap();
        let doc: Value = serde_json::from_str(&text).unwrap();
        let arr = doc.get("models").and_then(|v| v.as_array()).unwrap();
        assert!(arr.len() >= 2);
        assert_eq!(arr[0]["id"], "flux3-klein");
        assert_eq!(arr[1]["id"], "qwen-image-2512");
        assert_eq!(arr[1]["defaults"]["steps"], 50);
        assert_eq!(arr[1]["family"], "qwen_image");
    }

    #[test]
    fn image_prompt_has_full_flux3_chain() {
        let v = build_image_prompt("a red fox", "", &params());
        assert_eq!(v["1"]["class_type"], "UNETLoader");
        assert_eq!(v["1"]["inputs"]["unet_name"], FLUX3_UNET);
        assert_eq!(v["2"]["inputs"]["type"], "flux3");
        assert_eq!(v["3"]["inputs"]["vae_name"], FLUX3_VAE);
        assert_eq!(v["6"]["class_type"], "EmptyFlux2LatentImage");
        assert_eq!(v["6"]["inputs"]["width"], 1024);
        assert_eq!(v["7"]["inputs"]["steps"], 16);
        assert_eq!(v["7"]["inputs"]["cfg"], 1.0);
        assert_eq!(v["7"]["inputs"]["seed"], 123);
        assert_eq!(v["9"]["class_type"], "SaveImage");
        assert_eq!(v["9"]["inputs"]["filename_prefix"], "basalt");
    }

    #[test]
    fn image_prompt_uses_custom_prefix_and_caption() {
        let mut p = params();
        p.filename_prefix = "my_art".to_string();
        let v = build_image_prompt("full english caption", "blurry", &p);
        assert_eq!(v["4"]["inputs"]["text"], "full english caption");
        assert_eq!(v["5"]["inputs"]["text"], "blurry");
        assert_eq!(v["9"]["inputs"]["filename_prefix"], "my_art");
    }

    #[test]
    fn expand_prompt_carries_canvas_and_system() {
        let v = build_expand_prompt("中文提示词", "SYS", 1344, 768);
        assert_eq!(v["1"]["inputs"]["clip_name"], FLUX3_UPSAMPLER);
        assert_eq!(v["3"]["class_type"], "TextGenerate");
        assert!(v["3"]["inputs"]["prompt"].as_str().unwrap().contains("TARGET CANVAS: 1344:768"));
        assert!(v["3"]["inputs"]["prompt"].as_str().unwrap().contains("中文提示词"));
        assert_eq!(v["2"]["inputs"]["value"], "SYS");
        assert_eq!(v["4"]["class_type"], "PreviewAny");
    }

    #[test]
    fn default_params_are_flux3_schnell_values() {
        let p = GenParams {
            prompt: "x".to_string(),
            ..serde_json::from_str::<GenParams>(r#"{"prompt":"x"}"#).unwrap()
        };
        assert_eq!(p.width, 1024);
        assert_eq!(p.height, 1024);
        assert_eq!(p.steps, 16);
        assert_eq!(p.cfg, 1.0);
        assert_eq!(p.filename_prefix, "");
    }

    /// On a machine with NV-AI installed (dev machine), registry detection
    /// must resolve to the real ModelDir. Skips silently on other machines.
    #[test]
    fn nvai_registry_detection_on_installed_machine() {
        let Some(model_dir) = registry_value(r"HKCU:\Software\NV-AI", "ModelDir") else {
            eprintln!("NV-AI not installed here — skipping registry assertion");
            return;
        };
        assert!(path_exists(Path::new(&model_dir)), "registry ModelDir invalid: {}", model_dir);
        let (env, port) = detect_environment_inner(Path::new(r"C:\nonexistent-basalt-data"));
        assert_eq!(env.backend, ImageBackend::Nvai);
        assert_eq!(env.models_dir, model_dir);
        assert!(env.ready);
        assert_eq!(port, DEFAULT_PORT);
        assert!(Path::new(&env.python).exists(), "python missing: {}", env.python);
        assert!(Path::new(&env.comfy_root).join("main.py").exists());
    }
}
