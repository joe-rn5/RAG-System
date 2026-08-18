#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

// 1. Import ShellExt to fix the `.shell()` error
use tauri_plugin_shell::ShellExt;

fn main() {
    tauri::Builder::default()
        // 2. Initialize the shell plugin
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            // 3. Make sure the sidecar name matches "backend" from your tauri.conf.json
            let sidecar_command = app.shell().sidecar("backend").unwrap();
            let (_rx, _child) = sidecar_command.spawn().expect("Failed to launch backend sidecar");
            Ok(())
        })
        // 4. Added the missing '!' for the generate_context macro
        .run(tauri::generate_context!())
        // 5. Changed .error() to .expect() to fix the Result handling error
        .expect("error while running tauri application");
}