"""Small web demo for both tasks (the same code that runs on the edge box).

  /                 page with both demos
  POST /api/task2   photo (+ optional example boxes) -> labelled image + counts
  POST /api/task1/upload   short video -> first frame, to click the 4 belt corners
  POST /api/task1/run      corners + belt size -> annotated video + numbers
  POST /api/task1/sample   run the bundled sample clip
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "task1_conveyor"))
sys.path.insert(0, str(ROOT / "task2_classical"))
import conveyor_counter  # noqa: E402
import find_objects  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
WORK = Path(tempfile.gettempdir()) / "guardex_demo"
WORK.mkdir(exist_ok=True)
MAX_SECONDS = 25
LOCK = threading.Lock()  # one heavy job at a time on a small instance


def _cleanup():
    now = time.time()
    for p in WORK.glob("*"):
        if now - p.stat().st_mtime > 1800:
            p.unlink(missing_ok=True)


def _jpeg_b64(img, q=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _to_h264(src, dst):
    """Browser-playable video. Falls back to the raw file if ffmpeg is missing."""
    try:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(dst)],
                       check=True, timeout=180)
        return dst
    except Exception:
        return src


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/healthz")
def health():
    return {"ok": True}


# ----------------------------------------------------------------------------- task 2
@app.post("/api/task2")
def task2():
    _cleanup()
    f = request.files.get("image")
    if f is not None and f.filename:
        path = WORK / f"{uuid.uuid4().hex}.jpg"
        f.save(path)
    elif request.form.get("sample"):
        path = ROOT / "task2_classical" / "samples" / "synthetic.jpg"
    else:
        return jsonify(error="upload a photo"), 400
    examples = None
    raw = request.form.get("examples")  # [{"label": "apple", "box": [x, y, w, h]}, ...]
    if raw:
        examples = [(e["label"], e["box"]) for e in json.loads(raw)]
    with LOCK:
        res, vis = find_objects.run(path, None, examples)
    small, _ = find_objects.resize_max(vis, 1200)
    return jsonify(counts=res["counts"], processing_ms=res["processing_ms"], mode=res["mode"],
                   detections=res["detections"], image=_jpeg_b64(small))


# ----------------------------------------------------------------------------- task 1
@app.post("/api/task1/upload")
def task1_upload():
    _cleanup()
    f = request.files.get("video")
    if f is None or not f.filename:
        return jsonify(error="upload a video"), 400
    vid = uuid.uuid4().hex
    path = WORK / f"{vid}{Path(f.filename).suffix.lower() or '.mp4'}"
    f.save(path)
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    if not ok:
        return jsonify(error="cannot read this video"), 400
    h, w = frame.shape[:2]
    return jsonify(id=path.name, width=w, height=h, frame=_jpeg_b64(frame))


def _run_counter(video, cfg, capped=True):
    cfg_path = WORK / f"{uuid.uuid4().hex}.json"
    cfg_path.write_text(json.dumps(cfg))
    raw = WORK / f"{uuid.uuid4().hex}_raw.mp4"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    args = Namespace(source=str(video), config=str(cfg_path), out=str(raw), log=None, summary=None, show=False,
                     ppc=4.0, min_area=6.0, warmup=15, max_frames=int(MAX_SECONDS * fps) if capped else None, quiet=True)
    with LOCK:
        t0 = time.time()
        summary, per_frame = conveyor_counter.run(args)
        took = time.time() - t0
    final = _to_h264(raw, raw.with_name(raw.stem.replace("_raw", "") + ".mp4"))
    speeds = [r["belt_speed"] for r in per_frame]
    return dict(total_count=summary["total_count"], processing_fps=summary["processing_fps"],
                wall_seconds=round(took, 1), frames=summary["frames"],
                belt_speed_now=speeds[-1] if speeds else None,
                belt_speed_max=max(speeds) if speeds else None,
                belt_speed_timeline=speeds[::max(1, len(speeds) // 120)],
                count_events=summary["count_events"], video=f"/video/{final.name}")


@app.post("/api/task1/run")
def task1_run():
    body = request.get_json(force=True)
    video = WORK / Path(body["id"]).name
    if not video.exists():
        return jsonify(error="video expired, upload again"), 400
    cfg = dict(belt_corners=body["corners"], belt_width_cm=float(body["width_cm"]),
               belt_length_cm=float(body["length_cm"]), count_line=float(body.get("count_line", 0.6)))
    return jsonify(_run_counter(video, cfg))


@app.post("/api/task1/sample")
def task1_sample():
    s = ROOT / "task1_conveyor" / "samples"
    cfg = json.loads((s / "synthetic_config.json").read_text())
    return jsonify(_run_counter(s / "synthetic.mp4", cfg, capped=False))


@app.get("/video/<name>")
def video(name):
    p = WORK / Path(name).name
    if not p.exists():
        return "expired", 404
    return send_file(p, mimetype="video/mp4")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)
