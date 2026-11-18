"""GPU transcription helper for AutoShorts (faster-whisper / CTranslate2).

Usage: transcribe_fw.py <audio_path> <output_json_path>

Environment overrides:
  AUTOSHORTS_WHISPER_MODEL     default: large-v3
  AUTOSHORTS_WHISPER_TASK      translate | transcribe   (default: translate -> English text)
  AUTOSHORTS_WHISPER_LANGUAGE  e.g. hi, en             (default: auto-detect)

Writes the app's NormalizedTranscript JSON. Word timings are interpolated
across each segment, which is fast and good enough for captions.
"""
import json
import os
import sys


def _prepare_cuda_dlls():
    # CTranslate2 needs the CUDA 12 runtime DLLs. PyTorch's wheels ship them.
    try:
        import torch  # noqa: F401
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib):
            os.add_dll_directory(lib)
            os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def load_audio(path):
    """Decode to 16 kHz mono float32 with ffmpeg (avoids depending on PyAV)."""
    import subprocess
    import numpy as np

    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
         "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + proc.stderr.decode("utf-8", "ignore"))
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


def main():
    if len(sys.argv) < 3:
        print("Usage: transcribe_fw.py <audio_path> <output_json_path>")
        sys.exit(1)

    audio_path, output_json_path = sys.argv[1], sys.argv[2]
    model_name = os.environ.get("AUTOSHORTS_WHISPER_MODEL", "large-v3")
    task = os.environ.get("AUTOSHORTS_WHISPER_TASK", "translate")
    language = os.environ.get("AUTOSHORTS_WHISPER_LANGUAGE", "").strip() or None

    _prepare_cuda_dlls()
    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
    except Exception as exc:  # no usable GPU -> slower CPU fallback
        print(f"GPU unavailable ({exc}); falling back to CPU int8", file=sys.stderr)
        model = WhisperModel(model_name, device="cpu", compute_type="int8")

    segments, info = model.transcribe(
        load_audio(audio_path),
        task=task,
        language=language,
        condition_on_previous_text=False,
        vad_filter=True,
        beam_size=1,
    )

    out = {
        "language": info.language or "en",
        "duration": 0.0,
        "speakers": ["S1"],
        "words": [],
        "segments": [],
    }
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        out["segments"].append({"start": seg.start, "end": seg.end, "speaker": "S1", "text": text})
        toks = text.split()
        if toks and seg.end > seg.start:
            step = (seg.end - seg.start) / len(toks)
            for i, tok in enumerate(toks):
                out["words"].append({
                    "text": tok,
                    "start": seg.start + step * i,
                    "end": seg.start + step * (i + 1),
                    "speaker": "S1",
                })
        out["duration"] = seg.end

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
