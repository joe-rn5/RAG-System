#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use tauri_plugin_shell::ShellExt;
use tauri_plugin_shell::process::CommandEvent;
use std::path::PathBuf;

#[tauri::command]
fn open_archive_file(path: String) -> Result<(), String> {
    let configured_archive = std::env::var_os("RAG_ARCHIVE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .or_else(|| std::env::var_os("HOME"))
                .map(|home| PathBuf::from(home).join("College Archive"))
        })
        .ok_or_else(|| "Could not determine the College Archive folder.".to_string())?;
    let archive_root = configured_archive
        .canonicalize()
        .map_err(|error| format!("Could not access the College Archive folder: {error}"))?;
    let requested_file = PathBuf::from(path)
        .canonicalize()
        .map_err(|error| format!("Could not access that file: {error}"))?;

    if !requested_file.starts_with(&archive_root)
        || !requested_file.is_file()
        || !requested_file
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("pdf"))
    {
        return Err("That file is not a PDF inside your College Archive folder.".to_string());
    }

    tauri_plugin_opener::open_path(requested_file, None::<&str>)
        .map_err(|error| format!("The system could not open the PDF: {error}"))
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .invoke_handler(tauri::generate_handler![open_archive_file])
        .setup(|app| {
            let sidecar_command = app.shell().sidecar("backend").unwrap();
            let (mut rx, _child) = sidecar_command
                .spawn()
                .expect("Failed to launch backend sidecar");

            // Actually surface the backend's output instead of discarding it.
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(line) => {
                            println!("[backend] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Stderr(line) => {
                            eprintln!("[backend ERROR] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Error(err) => {
                            eprintln!("[backend spawn error] {}", err);
                        }
                        CommandEvent::Terminated(payload) => {
                            eprintln!("[backend terminated] exit code: {:?}", payload.code);
                        }
                        _ => {}
                    }
                }
            });

            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
