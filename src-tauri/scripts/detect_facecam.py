"""Detect a streamer face-cam overlay in a gameplay recording.

Usage: detect_facecam.py <video_path> <output_json_path>

Samples frames across the video, looks for a face in the four corner regions,
and when the same corner keeps showing a face it derives the cam rectangle
(anchored to the frame edges, like a typical stream overlay).

Output JSON: {"found": bool, "x": f, "y": f, "w": f, "h": f, "hits": n, "samples": n}
(x, y, w, h are fractions of the frame size.) Requires opencv-python(-headless).
"""
import json
import sys

import cv2
import numpy as np

SAMPLES = 24
CAM_WIDTH_PER_FACE = 2.1  # cam width relative to the Haar face box width (box is generous)
CAM_ASPECT = 1.32          # cam width / height
MIN_HIT_RATIO = 0.35


def main():
    video_path, out_path = sys.argv[1], sys.argv[2]
    cap = cv2.VideoCapture(video_path)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    result = {"found": False, "x": 0, "y": 0, "w": 0, "h": 0, "hits": 0, "samples": 0}

    if total <= 0 or width <= 0:
        json.dump(result, open(out_path, "w"))
        return

    cascades = [
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml"),
    ]
    corners = {
        "tl": (0.0, 0.0), "tr": (0.6, 0.0), "bl": (0.0, 0.55), "br": (0.6, 0.55),
    }
    hits = {k: [] for k in corners}
    samples = 0

    for i in range(SAMPLES):
        # skip the first/last 3% (intros/outros), spread the rest evenly
        frac = 0.03 + 0.94 * (i + 0.5) / SAMPLES
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
        ok, frame = cap.read()
        if not ok:
            continue
        samples += 1
        scale = 720.0 / frame.shape[0]
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame
        sh, sw = small.shape[:2]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        for name, (fx, fy) in corners.items():
            x0, y0 = int(fx * sw), int(fy * sh)
            x1, y1 = x0 + int(0.4 * sw), y0 + int(0.45 * sh)
            roi = cv2.equalizeHist(gray[y0:y1, x0:x1])
            found = []
            for c in cascades:
                # sideways-looking streamers are common, so try the profile cascade too
                found.extend(c.detectMultiScale(roi, scaleFactor=1.05, minNeighbors=5, minSize=(60, 60)))
            found = [f for f in found if f[2] / sw < 0.2]  # a cam face is small vs the frame
            if found:
                fx_, fy_, fw, fh = max(found, key=lambda f: f[2] * f[3])
                hits[name].append(((x0 + fx_ + fw / 2) / sw, (y0 + fy_ + fh / 2) / sh, fw / sw))

    result["samples"] = samples
    best = max(hits, key=lambda k: len(hits[k]))
    pts = hits[best]
    result["hits"] = len(pts)
    if samples and len(pts) / samples >= MIN_HIT_RATIO:
        cx = float(np.median([p[0] for p in pts]))
        cy = float(np.median([p[1] for p in pts]))
        fw = float(np.median([p[2] for p in pts]))
        aspect_frame = width / height
        w = min(0.6, fw * CAM_WIDTH_PER_FACE)
        h = min(0.6, w * aspect_frame / CAM_ASPECT)  # fractions of frame height
        x = 1.0 - w if cx > 0.6 else (0.0 if cx < 0.4 else cx - w / 2)
        y = 1.0 - h if cy > 0.6 else (0.0 if cy < 0.4 else cy - h / 2)
        result.update({"found": True, "x": x, "y": y, "w": w, "h": h, "corner": best})

    with open(out_path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
