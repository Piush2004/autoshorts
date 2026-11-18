//! Live Clipper: runs the bundled Python pipeline (stream -> moments -> Shorts -> YouTube)
//! as a child process and exposes start / stop / status to the UI.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tauri::Manager;

const CLIPPER_PY: &str = include_str!("../scripts/live_clipper/clipper.py");
const RENDER_PY: &str = include_str!("../scripts/live_clipper/render.py");
const UPLOADER_PY: &str = include_str!("../scripts/live_clipper/uploader.py");
const MAX_LOG_LINES: usize = 400;

#[derive(Default)]
pub struct LiveState {
    child: Mutex<Option<Child>>,
    logs: Arc<Mutex<VecDeque<String>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveConfig {
    pub stream_url: String,
    pub analyze_every_sec: u32,
    pub clip_min_sec: u32,
    pub clip_max_sec: u32,
    pub post: bool,
    pub visibility: String,
    pub max_posts_per_day: u32,
    pub ollama_model: String,
    pub whisper_model: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveClip {
    pub path: String,
    pub name: String,
    pub title: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveStatus {
    pub running: bool,
    pub logs: Vec<String>,
    pub clips: Vec<LiveClip>,
    pub work_dir: String,
}

fn live_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("live")
}

fn find_python() -> Result<String, String> {
    let candidates: &[&str] = if cfg!(windows) { &["python", "py", "python3"] } else { &["python3", "python"] };
    for &cmd in candidates {
        if let Ok(out) = Command::new(cmd).args(["-c", "import faster_whisper"]).output() {
            if out.status.success() {
                return Ok(cmd.to_string());
            }
        }
    }
    Err("Python with faster-whisper not found. Install it with: pip install faster-whisper playwright".into())
}

fn prepare(data_dir: &Path) -> Result<PathBuf, String> {
    let dir = live_dir(data_dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for (name, body) in [("clipper.py", CLIPPER_PY), ("render.py", RENDER_PY), ("uploader.py", UPLOADER_PY)] {
        std::fs::write(dir.join(name), body).map_err(|e| e.to_string())?;
    }
    Ok(dir)
}

fn spawn(python: &str, dir: &Path, args: &[&str]) -> Result<Child, String> {
    let mut cmd = Command::new(python);
    cmd.arg("-u").arg("clipper.py").args(args).current_dir(dir)
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.spawn().map_err(|e| format!("could not start live clipper: {e}"))
}

fn pump_logs(child: &mut Child, logs: &Arc<Mutex<VecDeque<String>>>) {
    fn pump<R: std::io::Read + Send + 'static>(r: R, logs: Arc<Mutex<VecDeque<String>>>) {
        std::thread::spawn(move || {
            for line in BufReader::new(r).lines().map_while(|l| l.ok()) {
                let line = line.trim_end().to_string();
                // skip noisy library warnings
                if line.is_empty() || line.contains("symlinks") || line.contains("warnings.warn") || line.contains("Developer Mode") {
                    continue;
                }
                let mut g = logs.lock().unwrap();
                g.push_back(line);
                while g.len() > MAX_LOG_LINES {
                    g.pop_front();
                }
            }
        });
    }
    if let Some(o) = child.stdout.take() {
        pump(o, logs.clone());
    }
    if let Some(e) = child.stderr.take() {
        pump(e, logs.clone());
    }
}

fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .creation_flags(0x0800_0000)
            .output();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn read_title(txt: &Path) -> String {
    std::fs::read_to_string(txt)
        .ok()
        .and_then(|s| s.lines().next().map(|l| l.to_string()))
        .unwrap_or_default()
}

fn list_clips(dir: &Path) -> Vec<LiveClip> {
    let mut clips = vec![];
    let out = dir.join("output");
    if let Ok(days) = std::fs::read_dir(&out) {
        for day in days.flatten() {
            if let Ok(files) = std::fs::read_dir(day.path()) {
                for f in files.flatten() {
                    let p = f.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("mp4") {
                        clips.push(LiveClip {
                            path: p.to_string_lossy().to_string(),
                            name: p.file_name().unwrap().to_string_lossy().to_string(),
                            title: read_title(&p.with_extension("txt")),
                        });
                    }
                }
            }
        }
    }
    clips.sort_by(|a, b| b.path.cmp(&a.path));
    clips.truncate(50);
    clips
}

fn running(state: &LiveState) -> bool {
    let mut g = state.child.lock().unwrap();
    match g.as_mut() {
        Some(c) => match c.try_wait() {
            Ok(None) => true,
            _ => {
                *g = None;
                false
            }
        },
        None => false,
    }
}

#[tauri::command]
pub fn live_start(app: tauri::AppHandle, state: tauri::State<'_, LiveState>, config: LiveConfig) -> Result<(), String> {
    if running(&state) {
        return Err("Live clipper is already running.".into());
    }
    if !config.stream_url.starts_with("http") {
        return Err("Enter a valid stream URL (starts with http).".into());
    }
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let dir = prepare(&data_dir)?;
    let python = find_python()?;

    let cfg = serde_json::json!({
        "stream_url": config.stream_url,
        "stream_quality": "bv*[height<=1080]+ba/b",
        "segment_sec": 20,
        "buffer_minutes": 30,
        "analyze_every_sec": config.analyze_every_sec.max(60),
        "window_sec": (config.analyze_every_sec.max(60) * 2).max(300),
        "window_overlap_sec": 90,
        "clip_min_sec": config.clip_min_sec,
        "clip_max_sec": config.clip_max_sec.max(config.clip_min_sec + 5),
        "min_score": 0.6,
        "max_clips_per_cycle": 2,
        "whisper_model": config.whisper_model,
        "whisper_task": "transcribe",
        "whisper_language": "",
        "ollama_model": config.ollama_model,
        "ollama_url": "http://localhost:11434",
        "post": config.post,
        "visibility": config.visibility,
        "max_posts_per_day": config.max_posts_per_day,
        "min_gap_minutes": 5,
        "chrome_debug_port": 9333,
        "base_hashtags": ["#shorts", "#viral"],
        "credit_line": "Clip from a live stream: {stream_url}",
        "out_dir": "output",
        "caption_font": "Arial",
        "caption_size": 78
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).map_err(|e| e.to_string())?;

    state.logs.lock().unwrap().clear();
    let mut child = spawn(&python, &dir, &[])?;
    pump_logs(&mut child, &state.logs);
    *state.child.lock().unwrap() = Some(child);
    Ok(())
}

#[tauri::command]
pub fn live_stop(state: tauri::State<'_, LiveState>) -> Result<(), String> {
    if let Some(mut c) = state.child.lock().unwrap().take() {
        kill_tree(&mut c);
        state.logs.lock().unwrap().push_back("Stopped.".into());
    }
    Ok(())
}

/// Opens the helper Chrome (own profile) so the user can sign in to YouTube once.
#[tauri::command]
pub fn live_login(app: tauri::AppHandle) -> Result<(), String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let dir = prepare(&data_dir)?;
    let python = find_python()?;
    if !dir.join("config.json").exists() {
        std::fs::write(dir.join("config.json"), r#"{"stream_url":"https://www.youtube.com/","chrome_debug_port":9333}"#)
            .map_err(|e| e.to_string())?;
    }
    let mut c = spawn(&python, &dir, &["--login"])?;
    std::thread::spawn(move || {
        let _ = c.wait();
    });
    Ok(())
}

#[tauri::command]
pub fn live_status(app: tauri::AppHandle, state: tauri::State<'_, LiveState>) -> Result<LiveStatus, String> {
    let data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let dir = live_dir(&data_dir);
    Ok(LiveStatus {
        running: running(&state),
        logs: state.logs.lock().unwrap().iter().cloned().collect(),
        clips: list_clips(&dir),
        work_dir: dir.join("output").to_string_lossy().to_string(),
    })
}
