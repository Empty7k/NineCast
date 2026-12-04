#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use serde::Deserialize;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

#[derive(Default)]
struct Backend {
    child: Mutex<Option<Child>>,
    cancelled: AtomicBool,
}

#[derive(Deserialize)]
struct Ready {
    port: u16,
    token: String,
}

fn start_backend(app: &tauri::AppHandle) -> Result<Ready, Box<dyn std::error::Error>> {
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
    let state = app.state::<Backend>();
    let mut stdout = {
        // A saída espera por este mesmo mutex antes de recolher o processo.
        let mut slot = state.child.lock().unwrap();
        if state.cancelled.load(Ordering::Acquire) {
            return Err("Inicialização cancelada.".into());
        }
        let mut child = command.spawn()?;
        let stdout = BufReader::new(child.stdout.take().expect("stdout configurado"));
        *slot = Some(child);
        stdout
    };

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
    Ok(ready)
}

fn stop_backend(app: &tauri::AppHandle) {
    let state = app.state::<Backend>();
    let mut slot = state.child.lock().unwrap();
    if let Some(mut child) = slot.take() {
        drop(child.stdin.take());
        let timeout = Instant::now() + Duration::from_secs(7);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < timeout => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return;
                }
            }
        }
    }
}

fn start_desktop(app: tauri::AppHandle) {
    let state = app.state::<Backend>();
    let main = start_backend(&app).and_then(|ready| {
        if state.cancelled.load(Ordering::Acquire) {
            return Err("Inicialização cancelada.".into());
        }
        let url = format!("http://127.0.0.1:{}/session/{}", ready.port, ready.token).parse()?;
        Ok(WebviewWindowBuilder::new(&app, "main", WebviewUrl::External(url))
            .title("NineCast")
            .inner_size(1200.0, 840.0)
            .min_inner_size(390.0, 570.0)
            .visible(false)
            .build()?)
    });
    let window = match main {
        Ok(window) => window,
        Err(error) => {
            stop_backend(&app);
            if state.cancelled.load(Ordering::Acquire) {
                return;
            }
            eprintln!("Falha ao iniciar o NineCast: {error}");
            match WebviewWindowBuilder::new(&app, "main", WebviewUrl::App("startup-error.html".into()))
                .title("NineCast")
                .inner_size(540.0, 300.0)
                .visible(false)
                .build()
            {
                Ok(window) => window,
                Err(error) => {
                    eprintln!("Falha ao abrir a janela de erro: {error}");
                    app.exit(1);
                    return;
                }
            }
        }
    };
    // O fechamento pelo usuário e a troca de janelas são decididos na thread de UI.
    let handle = app.clone();
    if let Err(error) = app.run_on_main_thread(move || {
        if handle.state::<Backend>().cancelled.load(Ordering::Acquire) {
            let _ = window.destroy();
            return;
        }
        if let Err(error) = window.show() {
            eprintln!("Falha ao mostrar a janela: {error}");
            handle.exit(1);
            return;
        }
        let _ = window.set_focus();
        if let Some(splash) = handle.get_webview_window("splash") {
            let _ = splash.destroy();
        }
    }) {
        eprintln!("Falha na troca de janelas: {error}");
        app.exit(1);
    }
}

fn main() {
    tauri::Builder::default().manage(Backend::default())
        .setup(|app| {
            WebviewWindowBuilder::new(app, "splash", WebviewUrl::App("loading.html".into()))
                .title("NineCast")
                .inner_size(460.0, 280.0)
                .center()
                .resizable(false)
                .build()?;
            let handle = app.handle().clone();
            std::thread::spawn(move || start_desktop(handle));
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == "splash" && matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                window.state::<Backend>().cancelled.store(true, Ordering::Release);
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!()).expect("Falha ao criar o NineCast")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                app.state::<Backend>().cancelled.store(true, Ordering::Release);
                stop_backend(app);
            }
        });
}
