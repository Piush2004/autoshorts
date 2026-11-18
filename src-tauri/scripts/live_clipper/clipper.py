"""Live stream -> viral clips -> YouTube Shorts, running continuously.

    python clipper.py --login        # one time: log in to YouTube in the helper Chrome
    python clipper.py                # capture, find moments, render (post=false in config: no upload)
    python clipper.py --once         # one analysis cycle on whatever is in the buffer, then exit

Set "post": true in config.json to upload each clip as soon as it is rendered.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render  # noqa: E402
import uploader  # noqa: E402

BUFFER_DIR = os.path.join(HERE, "buffer")
STATE_PATH = os.path.join(HERE, "state.json")


def log(*a):
    print(dt.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- config / state
def load_config():
    path = os.path.join(HERE, "config.json")
    if not os.path.exists(path):
        sys.exit("config.json missing - copy config.example.json to config.json and set stream_url")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_state():
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"used": [], "posts": [], "analyzed_until": 0}


def save_state(st):
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(st, f)


# ---------------------------------------------------------------- capture
class Capture(threading.Thread):
    """Records the live stream into short wall-clock-named .ts segments and prunes old ones."""

    def __init__(self, cfg):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.stop = threading.Event()
        self.proc = None
        self.stream_title = ""

    def _resolve(self):
        out = subprocess.run(
            ["yt-dlp", "-g", "-f", self.cfg.get("stream_quality", "best"), "--print", "%(title)s",
             "--no-warnings", self.cfg["stream_url"]], capture_output=True, text=True)
        lines = [l for l in out.stdout.splitlines() if l.strip()]
        urls = [l for l in lines if l.startswith("http")]
        if out.returncode != 0 or not urls:
            raise RuntimeError("yt-dlp could not resolve the stream (offline?): " + out.stderr.strip()[-300:])
        self.stream_title = next((l for l in lines if not l.startswith("http")), "")
        return urls

    def run(self):
        os.makedirs(BUFFER_DIR, exist_ok=True)
        seg = int(self.cfg.get("segment_sec", 20))
        while not self.stop.is_set():
            try:
                urls = self._resolve()
                cmd = ["ffmpeg", "-nostdin", "-loglevel", "error",
                       "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
                for u in urls:
                    cmd += ["-i", u]
                cmd += ["-map", "0:v:0", "-map", f"{len(urls) - 1}:a:0?", "-c", "copy",
                        "-f", "segment", "-segment_time", str(seg), "-segment_format", "mpegts",
                        "-reset_timestamps", "1", "-strftime", "1",
                        os.path.join(BUFFER_DIR, "seg_%Y%m%d_%H%M%S.ts")]
                log("capture: recording", self.stream_title or self.cfg["stream_url"])
                self.proc = subprocess.Popen(cmd)
                while self.proc.poll() is None and not self.stop.is_set():
                    self._prune()
                    time.sleep(5)
                if self.proc.poll() is None:
                    self.proc.terminate()
                log("capture: ffmpeg exited, retrying in 15s")
            except Exception as exc:
                log("capture error:", exc)
            self.stop.wait(15)

    def _prune(self):
        cutoff = time.time() - self.cfg.get("buffer_minutes", 30) * 60
        for p in glob.glob(os.path.join(BUFFER_DIR, "seg_*.ts")):
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
            except OSError:
                pass


def seg_time(path):
    m = re.search(r"seg_(\d{8})_(\d{6})\.ts$", path)
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp() if m else 0.0


def build_window(start_wall, end_wall):
    """Concatenate finished segments in [start_wall, end_wall]. Returns (path, wall_time_of_first_segment)."""
    segs = sorted(glob.glob(os.path.join(BUFFER_DIR, "seg_*.ts")))
    segs = segs[:-1]  # newest one is still being written
    segs = [s for s in segs if start_wall <= seg_time(s) <= end_wall]
    if len(segs) < 3:
        return None, 0.0
    lst = os.path.join(BUFFER_DIR, "window.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for s in segs:
            f.write("file '" + s.replace("\\", "/") + "'\n")
    out = os.path.join(BUFFER_DIR, "window.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", out], capture_output=True, text=True)
    if r.returncode != 0:
        log("window concat failed:", r.stderr[-300:])
        return None, 0.0
    return out, seg_time(segs[0])


# ---------------------------------------------------------------- transcription
_whisper = None


def transcribe(path, cfg):
    global _whisper
    if _whisper is None:
        try:
            import torch  # noqa: F401  (ships the CUDA DLLs CTranslate2 needs)
            lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if os.path.isdir(lib):
                os.add_dll_directory(lib)
                os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass
        from faster_whisper import WhisperModel
        name = cfg.get("whisper_model", "medium")
        try:
            _whisper = WhisperModel(name, device="cuda", compute_type="float16")
        except Exception as exc:
            log("whisper: GPU unavailable, using CPU:", exc)
            _whisper = WhisperModel(name, device="cpu", compute_type="int8")
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True).stdout
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    segs, _ = _whisper.transcribe(audio, task=cfg.get("whisper_task", "transcribe"),
                                  language=cfg.get("whisper_language") or None,
                                  condition_on_previous_text=False, vad_filter=True, beam_size=1)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs if s.text.strip()]


# ---------------------------------------------------------------- moment finding (Ollama)
def ensure_ollama(cfg):
    try:
        urllib.request.urlopen(cfg["ollama_url"] + "/api/tags", timeout=3)
        return
    except Exception:
        pass
    log("starting ollama")
    exe = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
    subprocess.Popen([exe if os.path.exists(exe) else "ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        time.sleep(1)
        try:
            urllib.request.urlopen(cfg["ollama_url"] + "/api/tags", timeout=2)
            return
        except Exception:
            pass
    raise RuntimeError("ollama did not start")


SCHEMA = {
    "type": "object",
    "properties": {"moments": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "start": {"type": "number"}, "end": {"type": "number"}, "score": {"type": "number"},
            "title": {"type": "string"}, "hook": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["start", "end", "score", "title", "hook", "tags"]}}},
    "required": ["moments"],
}


def find_moments(segments, cfg, stream_title):
    ensure_ollama(cfg)
    lo, hi = cfg.get("clip_min_sec", 25), cfg.get("clip_max_sec", 55)
    transcript = "\n".join(f"[{s['start']:.0f}-{s['end']:.0f}] {s['text']}" for s in segments)[:14000]
    system = (
        "You pick the most viral moments from a live-stream transcript for YouTube Shorts. "
        f"Return up to {cfg.get('max_clips_per_cycle', 2)} moments. Each must be {lo}-{hi} seconds long, start at the "
        "beginning of a thought, end after the punchline or reaction, and make sense with no other context. "
        "Prefer big reactions, funny or shocking lines, strong opinions, surprising reveals and clean stories. "
        "score is 0-1 (be strict; boring talk is below 0.4). title: max 60 chars, specific to what is said, "
        "may use one emoji, never invent events. hook: one short line for the description. "
        "tags: 3 relevant hashtags starting with #. Times are the seconds shown in the transcript.")
    body = {"model": cfg["ollama_model"], "stream": False, "format": SCHEMA, "keep_alive": "2m",
            "options": {"temperature": 0.3, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Stream: {stream_title}\nTranscript:\n{transcript}"}]}
    req = urllib.request.Request(cfg["ollama_url"] + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
    return json.loads(out).get("moments", [])


def fit_moment(m, segments, cfg, win_len):
    """Clamp to window, snap to transcript segment edges, enforce min/max length."""
    lo, hi = cfg.get("clip_min_sec", 25), cfg.get("clip_max_sec", 55)
    s, e = float(m["start"]), float(m["end"])
    starts = [x["start"] for x in segments if x["start"] <= s + 2]
    ends = [x["end"] for x in segments if x["end"] >= e - 2]
    if starts:
        s = max(starts)
    if ends:
        e = min(ends)
    if e - s < lo:
        mid = (s + e) / 2
        s, e = mid - lo / 2, mid + lo / 2
    if e - s > hi:
        e = s + hi
    s, e = max(0.0, s - 0.3), min(win_len, e + 0.5)
    return (s, e) if e - s >= lo * 0.8 else None


def video_len(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


# ---------------------------------------------------------------- posting rules
def can_post(cfg, st):
    now = time.time()
    st["posts"] = [t for t in st["posts"] if now - t < 86400]
    if len(st["posts"]) >= cfg.get("max_posts_per_day", 5):
        return False, "daily cap reached"
    if st["posts"] and now - max(st["posts"]) < cfg.get("min_gap_minutes", 20) * 60:
        return False, "min gap not reached"
    return True, ""


def make_text(m, cfg, stream_title):
    tags = []
    for t in list(m.get("tags", [])) + cfg.get("base_hashtags", []):
        t = "#" + re.sub(r"[^0-9A-Za-z_]", "", t.lstrip("#"))
        if len(t) > 1 and t.lower() not in [x.lower() for x in tags]:
            tags.append(t)
    tags = tags[:6]
    credit = cfg.get("credit_line", "").format(stream_url=cfg["stream_url"])
    desc = f"{m.get('hook', '')}\n\n{credit}\n\n{' '.join(tags)}".strip()
    return m["title"].strip()[:100], desc


# ---------------------------------------------------------------- one cycle
def cycle(cfg, st, cap):
    now = time.time()
    start_wall = max(st["analyzed_until"] - cfg.get("window_overlap_sec", 90), now - cfg.get("window_sec", 600))
    win, wall0 = build_window(start_wall, now)
    if not win:
        log("not enough footage yet")
        return
    st["analyzed_until"] = now
    save_state(st)
    wlen = video_len(win)
    log(f"analyzing {wlen:.0f}s of stream")
    segments = transcribe(win, cfg)
    if not segments:
        log("no speech found")
        return
    made = 0
    for m in sorted(find_moments(segments, cfg, cap.stream_title), key=lambda x: -x.get("score", 0)):
        if m.get("score", 0) < cfg.get("min_score", 0.6):
            continue
        fit = fit_moment(m, segments, cfg, wlen)
        if not fit:
            continue
        s, e = fit
        abs_s, abs_e = wall0 + s, wall0 + e
        if any(abs_s < u[1] + 2 and abs_e > u[0] - 2 for u in st["used"]):
            continue  # already clipped this moment in an earlier window
        title, desc = make_text(m, cfg, cap.stream_title)
        out_dir = os.path.join(HERE, cfg.get("out_dir", "output"), dt.date.today().isoformat())
        n = len(glob.glob(os.path.join(out_dir, "*.mp4"))) + 1
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower())[:40].strip("_")
        out = os.path.join(out_dir, f"{n:03d}_{slug}.mp4")
        log(f"clip {n:03d} score={m['score']:.2f} {e - s:.0f}s: {title}")
        render.render_clip(win, segments, s, e, out, cfg.get("caption_font", "Arial"), cfg.get("caption_size", 78))
        with open(out[:-4] + ".txt", "w", encoding="utf-8") as f:
            f.write(f"{title}\n\n{desc}\n")
        st["used"].append([abs_s, abs_e])
        save_state(st)
        made += 1
        if cfg.get("post"):
            ok, why = can_post(cfg, st)
            if not ok:
                log("not posting:", why, "(clip kept in output folder)")
                continue
            try:
                link = uploader.upload_short(out, title, desc, cfg.get("chrome_debug_port", 9333),
                                           visibility=cfg.get("visibility", "public"))
                st["posts"].append(time.time())
                save_state(st)
                log("POSTED", link or title)
            except uploader.DailyLimit:
                log("YouTube daily upload limit hit - pausing posting for 24h")
                st["posts"] = [time.time()] * cfg.get("max_posts_per_day", 5)
                save_state(st)
            except Exception as exc:
                log("upload failed (clip kept):", exc)
    log(f"cycle done, {made} clip(s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--login", action="store_true", help="open the helper Chrome to log in to YouTube")
    ap.add_argument("--once", action="store_true", help="analyze the current buffer once and exit")
    ap.add_argument("--no-capture", action="store_true", help="with --once: use segments already in buffer/")
    args = ap.parse_args()
    cfg = load_config()

    if args.login:
        uploader.start_chrome(cfg.get("chrome_debug_port", 9333))
        print("Chrome opened. Log in to the YouTube channel you want to post on, then close this window "
              "or just leave Chrome open. You only do this once.")
        return

    st = load_state()
    cap = Capture(cfg)
    if not args.no_capture:
        cap.start()
        if args.once:
            log("recording for", cfg.get("analyze_every_sec", 300), "s before analysis")
    try:
        while True:
            time.sleep(cfg.get("analyze_every_sec", 300) if not args.no_capture else 0)
            try:
                cycle(cfg, st, cap)
            except Exception as exc:
                log("cycle error:", exc)
            if args.once:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.stop.set()
        if cap.proc and cap.proc.poll() is None:
            cap.proc.terminate()


if __name__ == "__main__":
    main()
