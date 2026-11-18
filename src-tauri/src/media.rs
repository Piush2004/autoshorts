use std::{
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{anyhow, Context, Result};
use serde_json::Value;

use crate::models::MediaProbe;

pub fn command_exists(name: &str) -> bool {
    Command::new(name).arg("-version").output().is_ok()
}

pub fn probe_media(path: &str) -> Result<MediaProbe> {
    if !command_exists("ffprobe") {
        return Err(anyhow!("ffprobe is not installed or not available on PATH"));
    }

    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            path,
        ])
        .output()
        .context("running ffprobe")?;

    if !output.status.success() {
        return Err(anyhow!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let json: Value = serde_json::from_slice(&output.stdout).context("parsing ffprobe JSON")?;
    let streams = json
        .get("streams")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let video = streams
        .iter()
        .find(|stream| stream.get("codec_type").and_then(Value::as_str) == Some("video"));
    let audio = streams
        .iter()
        .find(|stream| stream.get("codec_type").and_then(Value::as_str) == Some("audio"));

    let duration_sec = json
        .get("format")
        .and_then(|format| format.get("duration"))
        .and_then(Value::as_str)
        .and_then(|duration| duration.parse::<f64>().ok());

    Ok(MediaProbe {
        duration_sec,
        has_video: video.is_some(),
        width: video
            .and_then(|stream| stream.get("width"))
            .and_then(Value::as_i64),
        height: video
            .and_then(|stream| stream.get("height"))
            .and_then(Value::as_i64),
        video_codec: video
            .and_then(|stream| stream.get("codec_name"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        audio_codec: audio
            .and_then(|stream| stream.get("codec_name"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    })
}

pub fn extract_audio(source_path: &str, project_dir: &Path) -> Result<PathBuf> {
    if !command_exists("ffmpeg") {
        return Err(anyhow!("ffmpeg is not installed or not available on PATH"));
    }

    std::fs::create_dir_all(project_dir)?;
    let output_path = project_dir.join("transcription_audio.wav");

    let output = Command::new("ffmpeg")
        .args(["-y", "-i", source_path, "-vn", "-ac", "1", "-ar", "16000"])
        .arg(&output_path)
        .output()
        .context("running ffmpeg audio extraction")?;

    if !output.status.success() {
        return Err(anyhow!(
            "ffmpeg audio extraction failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    Ok(output_path)
}

/// Streamer face-cam rectangle, as fractions of the source frame.
#[derive(Debug, Clone, Copy)]
pub struct FaceCam {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Find the face-cam overlay (cached in `cache_path`).
/// Env: AUTOSHORTS_FACECAM=off disables it; AUTOSHORTS_FACECAM=x,y,w,h (fractions) forces a region.
pub fn detect_facecam(source_path: &str, cache_path: &Path) -> Option<FaceCam> {
    if let Ok(v) = std::env::var("AUTOSHORTS_FACECAM") {
        let v = v.trim().to_lowercase();
        if v == "off" || v == "0" || v == "false" {
            return None;
        }
        let parts: Vec<f64> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        if parts.len() == 4 {
            return Some(FaceCam { x: parts[0], y: parts[1], w: parts[2], h: parts[3] });
        }
    }

    let parse = |bytes: &[u8]| -> Option<Option<FaceCam>> {
        let v: Value = serde_json::from_slice(bytes).ok()?;
        if v.get("found").and_then(|f| f.as_bool()) == Some(true) {
            Some(Some(FaceCam {
                x: v.get("x")?.as_f64()?,
                y: v.get("y")?.as_f64()?,
                w: v.get("w")?.as_f64()?,
                h: v.get("h")?.as_f64()?,
            }))
        } else {
            Some(None)
        }
    };

    if let Ok(bytes) = std::fs::read(cache_path) {
        if let Some(cached) = parse(&bytes) {
            return cached;
        }
    }

    // Needs python + opencv-python(-headless); silently skipped when unavailable.
    let script_path = cache_path.with_file_name("detect_facecam.py");
    std::fs::write(&script_path, include_str!("../scripts/detect_facecam.py")).ok()?;
    let candidates: &[&str] = if cfg!(windows) { &["python", "py", "python3"] } else { &["python3", "python"] };
    for cmd in candidates {
        let out = Command::new(cmd).arg(&script_path).arg(source_path).arg(cache_path).output();
        if let Ok(o) = out {
            if o.status.success() {
                if let Ok(bytes) = std::fs::read(cache_path) {
                    return parse(&bytes).flatten();
                }
            }
        }
    }
    None
}

/// Output canvas: 1080x1920 (9:16) at 60 fps.
const OUT_W: i64 = 1080;
const OUT_H: i64 = 1920;
const MAX_OUT_FPS: i64 = 60;

/// Frame rate of the first video stream (defaults to 30 when unknown).
fn source_fps(path: &str) -> f64 {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", path])
        .output();
    if let Ok(o) = out {
        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if let Some((n, d)) = s.split_once('/') {
            if let (Ok(n), Ok(d)) = (n.trim().parse::<f64>(), d.trim().parse::<f64>()) {
                if d > 0.0 && n > 0.0 {
                    return n / d;
                }
            }
        }
    }
    30.0
}

pub fn render_flat_clip(
    source_path: &str,
    start_sec: f64,
    end_sec: f64,
    output_path: &Path,
    drawtext_filters: Option<&str>,
    facecam: Option<&FaceCam>,
) -> Result<PathBuf> {
    if !command_exists("ffmpeg") {
        return Err(anyhow!("ffmpeg is not installed or not available on PATH"));
    }

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let start = format!("{start_sec:.3}");
    let duration_sec = (end_sec - start_sec).max(0.1);
    let duration = format!("{duration_sec:.3}");

    let probe = probe_media(source_path).ok();
    let has_video = probe.as_ref().map(|p| p.has_video).unwrap_or(false);
    let src_w = probe.as_ref().and_then(|p| p.width).unwrap_or(1920) as f64;
    let src_h = probe.as_ref().and_then(|p| p.height).unwrap_or(1080) as f64;

    // Follow the source frame rate (capped at 60): no point duplicating frames of 30 fps footage.
    let out_fps = (source_fps(source_path).round() as i64).clamp(24, MAX_OUT_FPS);

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-ss", &start, "-i", source_path, "-t", &duration]);

    let mut filter_file: Option<PathBuf> = None;
    if has_video {
        let tail = match drawtext_filters {
            Some(d) if !d.is_empty() => format!("[v0];[v0]{d}[vout]"),
            _ => "[vout]".to_string(),
        };
        let graph = if let Some(cam) = facecam {
            // Face cam on top, gameplay below: 1080x1920 total.
            let cam_ar = (cam.w * src_w) / (cam.h * src_h).max(1.0);
            let band_h = ((OUT_W as f64 / cam_ar).clamp(600.0, 860.0) / 2.0).round() as i64 * 2;
            let game_h = OUT_H - band_h;
            // Keep the gameplay crop away from the cam side so no sliver of it shows.
            let shift = if cam.x + cam.w / 2.0 > 0.5 { "-0.04*iw" } else { "0.04*iw" };
            format!(
                "[0:v]split=2[s0][s1];\
                 [s0]crop=w='trunc(iw*{cw:.5}/2)*2':h='trunc(ih*{ch:.5}/2)*2':x='trunc(iw*{cx:.5})':y='trunc(ih*{cy:.5})',\
                 scale={ow}:{bh}:force_original_aspect_ratio=increase:flags=lanczos,crop={ow}:{bh}[cam];\
                 [s1]crop=w='min(iw,trunc(ih*{ow}/{gh}/2)*2)':h=ih:x='max(0,min(iw-out_w,(iw-out_w)/2+({shift})))':y=0,\
                 scale={ow}:{gh}:flags=lanczos[game];\
                 [cam][game]vstack=inputs=2,fps={fps}{tail}",
                cw = cam.w, ch = cam.h, cx = cam.x, cy = cam.y,
                ow = OUT_W, bh = band_h, gh = game_h, fps = out_fps, shift = shift, tail = tail,
            )
        } else if std::env::var("AUTOSHORTS_LAYOUT").map(|v| v.trim().eq_ignore_ascii_case("crop")).unwrap_or(false) {
            // Hard 9:16 centre crop (loses the sides of the frame).
            format!(
                "[0:v]crop=w='trunc(min(iw,ih*{ow}/{oh})/2)*2':h=ih:x='(iw-out_w)/2':y=0,\
                 scale={ow}:{oh}:flags=lanczos,fps={fps}{tail}",
                ow = OUT_W, oh = OUT_H, fps = out_fps, tail = tail,
            )
        } else {
            // Default without a face cam: whole 16:9 frame centred over a blurred, zoomed copy of itself.
            format!(
                "[0:v]split=2[bg][fg];\
                 [bg]scale={ow}:{oh}:force_original_aspect_ratio=increase,crop={ow}:{oh},boxblur=40:6,eq=brightness=-0.06[b];\
                 [fg]scale={ow}:-2:flags=lanczos[f];\
                 [b][f]overlay=x=(W-w)/2:y=(H-h)/2,fps={fps}{tail}",
                ow = OUT_W, oh = OUT_H, fps = out_fps, tail = tail,
            )
        };
        // Long caption chains exceed the Windows command-line limit, so pass the graph as a file.
        let path = output_path.with_extension("filter.txt");
        std::fs::write(&path, graph).context("writing ffmpeg filter graph")?;
        cmd.arg("-/filter_complex").arg(&path);
        cmd.args(["-map", "[vout]", "-map", "0:a?"]);
        let fps_arg = out_fps.to_string();
        cmd.args(["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-r", &fps_arg]);
        cmd.args(["-movflags", "+faststart"]);
        filter_file = Some(path);
    } else {
        cmd.arg("-vn");
    }

    cmd.args(["-c:a", "aac", "-b:a", "192k"]);
    cmd.arg(output_path);

    let output = cmd.output().context("running ffmpeg clip render")?;
    if let Some(p) = filter_file {
        let _ = std::fs::remove_file(p);
    }

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        // Keep the useful tail of ffmpeg's output, not the build banner.
        let tail: String = stderr.chars().rev().take(1200).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(anyhow!("ffmpeg clip render failed: {}", tail.trim()));
    }

    Ok(output_path.to_path_buf())
}
