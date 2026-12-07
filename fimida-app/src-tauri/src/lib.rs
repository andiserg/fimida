mod commands;
#[cfg(test)]
mod dataset_eval;
mod embedding;
mod fileops;
mod hashes;
mod scanner;
mod similarity;

use commands::AppState;
use std::sync::Mutex;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_shell::init())
        .manage(AppState {
            engine: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            commands::find_duplicates,
            commands::count_images,
            commands::read_full_image,
            commands::delete_files,
            commands::move_files,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
