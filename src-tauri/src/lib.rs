mod api;
mod api_key;
mod bench;
mod converter;
mod downloader;
mod engine;
mod embedding;
mod environment;
mod gpu;
mod image_gen;
mod models;
mod process_util;
mod service;
mod settings;
mod state;
mod suggest;
mod tuning;
mod update;
mod webproxy;

use state::AppState;
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let data_dir = app.path().app_data_dir().expect("无法获取数据目录");
            std::fs::create_dir_all(&data_dir).expect("无法创建数据目录");
            let loaded = settings::load_settings(&data_dir);
            app.manage(AppState::new(data_dir, loaded));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            api::check_api,
            api::test_api_chat,
            api::fetch_requests,
            api::probe_port,
            api::open_external_url,
            api_key::get_api_key,
            api_key::reveal_api_key,
            api_key::generate_api_key,
            api_key::set_api_key,
            api_key::remove_api_key,
            tuning::run_probe,
            bench::run_bench_scan,
            suggest::suggest_tuning,
            gpu::check_environment,
            engine::download_engine,
            engine::list_installed_engines,
            environment::check_runtime,
            environment::prepare_runtime,
            models::list_models,
            models::list_downloaded_models,
            models::download_model,
            models::delete_downloaded_model,
            service::save_config,
            service::load_config,
            service::get_status,
            service::start_engine,
            service::stop_engine,
            service::read_log,
            settings::get_paths,
            settings::set_paths,
            settings::pick_folder,
            settings::ensure_dir,
            converter::list_gguf_files,
            converter::check_gguf_convertible,
            converter::convert_gguf,
            update::check_update,
            update::get_app_version,
            webproxy::start_web_proxy,
            embedding::start_embedding_sidecar,
            embedding::stop_embedding_sidecar,
            embedding::get_embedding_status,
            embedding::reload_embedding_model,
            embedding::test_embedding,
            image_gen::detect_image_gen_env,
            image_gen::start_image_gen,
            image_gen::stop_image_gen,
            image_gen::get_image_gen_status,
            image_gen::list_image_models,
            image_gen::generate_image,
            image_gen::get_image_gen_image_data,
            image_gen::cancel_image_gen,
            image_gen::get_image_gen_image_path,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    // Normal window close goes through ExitRequested/Exit. Kill the engine and
    // free the configured port so the next launch does not see "port in use".
    app.run(|app_handle, event| match event {
        tauri::RunEvent::ExitRequested { .. } => {
            let state = app_handle.state::<AppState>();
            service::cleanup_for_exit(&state);
        }
        tauri::RunEvent::Exit => {
            let state = app_handle.state::<AppState>();
            service::cleanup_for_exit(&state);
        }
        _ => {}
    });
}
