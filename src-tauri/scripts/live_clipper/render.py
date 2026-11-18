"""Cut one moment out of a window video and render a vertical 1080x1920 Short
with the full frame over a blurred background and burned-in word captions."""
import os
import re
import shutil
import subprocess
import tempfile


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _clean(text: str) -> str:
    return re.sub(r"[{}\\]", "", text).strip().upper()


def build_ass(segments, clip_start, clip_end, path, font="Arial", size=78):
    """Word-chunk captions (3 words each) timed from segment text."""
    events = []
    for seg in segments:
        s, e = max(seg["start"], clip_start), min(seg["end"], clip_end)
        if e <= s:
            continue
        words = seg["text"].split()
        if not words:
            continue
        # spread the words across the *whole* segment, keep only those inside the clip
        step = (seg["end"] - seg["start"]) / len(words)
        timed = [(seg["start"] + step * i, seg["start"] + step * (i + 1), w) for i, w in enumerate(words)]
        timed = [(a, b, w) for a, b, w in timed if b > clip_start and a < clip_end]
        for i in range(0, len(timed), 3):
            chunk = timed[i:i + 3]
            a = max(chunk[0][0], clip_start) - clip_start
            b = min(chunk[-1][1], clip_end) - clip_start
            events.append((a, b, _clean(" ".join(w for _, _, w in chunk))))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,"
        "StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        f"Style: Default,{font},{size},&H0000FFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,2,2,60,60,560,1",
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    for a, b, text in events:
        if text:
            lines.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Default,,0,0,0,,{text}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return len(events)


def source_fps(path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
             "-of", "default=nw=1:nk=1", path], capture_output=True, text=True).stdout.strip()
        n, d = out.split("/")
        return min(60.0, float(n) / float(d))
    except Exception:
        return 30.0


def render_clip(window_video, segments, start, end, out_path, font="Arial", size=78):
    """start/end are seconds inside window_video. Returns out_path."""
    work = tempfile.mkdtemp(prefix="lc_render_")
    ass = os.path.join(work, "cap.ass")
    build_ass(segments, start, end, ass, font, size)
    graph = (
        "[0:v]split[a][b];"
        "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=40:6,eq=brightness=-0.06[bg];"
        "[b]scale=1080:-2[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2,subtitles=cap.ass:fontsdir=fonts[v]"
    )
    # copy fonts next to the graph so the filter needs no drive-letter path (colon escaping breaks on Windows)
    fdir = os.path.join(work, "fonts")
    os.makedirs(fdir, exist_ok=True)
    for f in ("arial.ttf", "arialbd.ttf", "impact.ttf"):
        src = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", f)
        if os.path.exists(src):
            shutil.copy(src, fdir)
    gpath = os.path.join(work, "graph.txt")
    with open(gpath, "w", encoding="utf-8") as f:
        f.write(graph)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", os.path.abspath(window_video), "-t", f"{end - start:.3f}",
        "-/filter_complex", "graph.txt", "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-r", f"{source_fps(window_video):g}",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", os.path.abspath(out_path),
    ]
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg render failed: " + proc.stderr[-1200:])
    return out_path
