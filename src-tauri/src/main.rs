#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use serde::Deserialize;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

struct Backend(Mutex<Option<Child>>);

#[derive(Deserialize)]
struct Ready {
    port: u16,
    token: String,
}

fn start_backend(app: &tauri::AppHandle) -> Result<(), Box<dyn std::error::Error>> {
    let runtime = app.path().resource_dir()?.join("runtime");
    let backend = runtime.join("backend");
    let python = runtime.join(if cfg!(windows) { "python/python.exe" } else { "python/bin/python3.12" });
    let ffmpeg = runtime.join("ffmpeg/bin");
    let existing_path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(ffmpeg).chain(std::env::split_paths(&existing_path)))?;
    let data = app.path().app_local_data_dir()?;
    let models = app.path().app_cache_dir()?.join("models");
    let logs = app.path().app_log_dir()?;
    fs::create_dir_all(&logs)?;
    let log = File::options().create(true).append(true).open(logs.join("server.log"))?;
    let mut command = Command::new(&python);
    command.arg("desktop_server.py").current_dir(backend)
        // O AppRun do Linux pode apontar essas variáveis para o diretório usr do AppImage.
        .env_remove("PYTHONHOME").env_remove("PYTHONPATH")
        .env("NINECAST_DATA_DIR", data).env("NINECAST_MODELS_DIR", models)
        .env("NINECAST_QWEN_PYTHON", &python).env("PYTHONUTF8", "1").env("PATH", path)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::from(log));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.spawn()?;
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout configurado"));
    *app.state::<Backend>().0.lock().unwrap() = Some(child);

    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut line = String::new();
        let ready = stdout.read_line(&mut line).and_then(|_| {
            serde_json::from_str::<Ready>(&line).map_err(io::Error::other)
        });
        let _ = tx.send(ready);
        let _ = io::copy(&mut stdout, &mut io::sink());
    });
    let ready = rx.recv_timeout(Duration::from_secs(45))??;
    if ready.port == 0 || ready.token.is_empty() || !ready.token.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        return Err("Sessão local inválida".into());
    }
    let url = format!("http://127.0.0.1:{}/session/{}", ready.port, ready.token).parse()?;
    WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
        .title("NineCast").inner_size(1200.0, 840.0).min_inner_size(390.0, 570.0).build()?;
    Ok(())
}

fn stop_backend(app: &tauri::AppHandle) {
    if let Some(mut child) = app.state::<Backend>().0.lock().unwrap().take() {
        drop(child.stdin.take());
        let timeout = Instant::now() + Duration::from_secs(7);
        while matches!(child.try_wait(), Ok(None)) {
            if Instant::now() > timeout {
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn main() {
    tauri::Builder::default().manage(Backend(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            if let Err(error) = start_backend(&handle) {
                eprintln!("Falha ao iniciar o NineCast: {error}");
                stop_backend(&handle);
                WebviewWindowBuilder::new(&handle, "main", WebviewUrl::App("startup-error.html".into()))
                    .title("NineCast").inner_size(540.0, 300.0).build()?;
            }
            Ok(())
        })
        .build(tauri::generate_context!()).expect("Falha ao criar o NineCast")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                stop_backend(app);
            }
        });
}
