"""Generate a synthetic CCTV-style conveyor video with known ground truth.

Only for testing the pipeline before real footage exists. The real demo video
must be recorded with a real camera.

The scene is built top-down in centimetres, then warped into an off-angle
640x480 camera view with noise, blur, JPEG artefacts and lighting changes.

Usage:
    python tools/make_test_video.py --out samples/synthetic.mp4
Writes samples/synthetic.mp4, samples/synthetic_config.json (belt corners,
belt size) and samples/synthetic_truth.json (true count, belt speed per frame).
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

PPC = 6  # pixels per cm in the top-down render
BELT_W_CM, BELT_L_CM = 40, 100
FPS = 20
DURATION_S = 36
COUNT_LINE = 0.6


def belt_speed_at(t):
    """Belt speed profile in cm/s: run, slow down, stop, restart faster."""
    if t < 10:
        return 18.0
    if t < 13:
        return 18.0 * (13 - t) / 3  # slowing to a stop
    if t < 16:
        return 0.0  # stopped
    if t < 18:
        return 24.0 * (t - 16) / 2  # restarting
    return 24.0


def make_belt_texture(rng, length_px):
    w = BELT_W_CM * PPC
    tex = np.full((length_px, w), 70, np.float32)
    tex += rng.normal(0, 9, tex.shape)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.2)
    for y in range(0, length_px, 37 * PPC // 6):  # transverse seam marks
        tex[y:y + 2, :] -= 25
    for _ in range(length_px // 15):  # scuffs
        x, y = rng.integers(0, w), rng.integers(0, length_px)
        cv2.circle(tex, (int(x), int(y)), int(rng.integers(1, 4)), float(rng.uniform(40, 110)), -1)
    return np.clip(tex, 0, 255).astype(np.uint8)


def spawn_plan(rng):
    """Object spawn times, deliberately uneven, with a few touching pairs."""
    items = []
    t = 0.5
    colors = [(40, 120, 220), (60, 180, 70), (200, 90, 40), (30, 200, 230), (180, 60, 170), (230, 230, 230)]
    while t < DURATION_S - 7:
        gap = float(rng.choice([0.6, 1.0, 1.6, 2.4, 3.5]))
        shape = str(rng.choice(["box", "box", "round"]))
        size = float(rng.uniform(6, 10))
        x = float(rng.uniform(10, BELT_W_CM - 10))
        slip = 1.0
        items.append(dict(t=t, shape=shape, size=size, x=x, color=colors[len(items) % len(colors)], slip=slip))
        if rng.random() < 0.25:  # a touching neighbour right behind it
            items.append(dict(t=t + size / 18.0, shape="box", size=size, x=x + rng.uniform(-2, 2),
                              color=colors[(len(items) + 2) % len(colors)], slip=1.0))
        t += gap
    items[3]["slip"] = 0.6  # one object slips and moves slower than the belt
    for it in items:  # the feeder is linked to the belt: place items by belt distance
        it["d"] = it["t"] * 18.0
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/synthetic.mp4")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    w_px, l_px = BELT_W_CM * PPC, BELT_L_CM * PPC
    tex_len = l_px * 4
    tex = make_belt_texture(rng, tex_len)

    # Camera view: belt seen off-angle (upstream at the top-left, far side smaller).
    cam_w, cam_h = 640, 480
    corners = np.float32([[250, 40], [390, 52], [520, 455], [150, 440]])  # up-L, up-R, down-R, down-L
    src = np.float32([[0, 0], [w_px, 0], [w_px, l_px], [0, l_px]])
    H = cv2.getPerspectiveTransform(src, corners)

    grain = rng.normal(0, 6, (cam_h, cam_w, 1)).astype(np.float32)
    floor = np.clip(np.float32([95, 105, 110]) + grain, 0, 255).astype(np.uint8)
    cv2.rectangle(floor, (0, 0), (cam_w, 30), (60, 60, 65), -1)

    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (cam_w, cam_h))
    items = spawn_plan(rng)
    belt_offset_cm = 0.0
    truth_speed, counted, cross_t = [], set(), []
    n_frames = DURATION_S * FPS
    for i in range(n_frames):
        t = i / FPS
        v = belt_speed_at(t)
        belt_offset_cm += v / FPS

        # Belt surface: texture scrolls with the belt (moves +y = downstream).
        off_px = int(round(belt_offset_cm * PPC)) % (tex_len - l_px)
        start = tex_len - l_px - off_px
        top = cv2.cvtColor(tex[start:start + l_px], cv2.COLOR_GRAY2BGR)

        # move objects: each rides the belt (times its slip factor) but cannot pass
        # through the object ahead of it in the same lane: it gets pushed instead
        live = [it for it in items if belt_offset_cm >= it["d"]]
        for it in live:
            if "y" not in it:
                it["y"] = -it["size"] / 2
            else:
                it["y"] += v * it["slip"] / FPS
        live.sort(key=lambda it: -it["y"])  # most downstream first
        for j, it in enumerate(live):
            for ahead in live[:j]:
                if abs(ahead["x"] - it["x"]) < (ahead["size"] + it["size"]) / 2:
                    limit = ahead["y"] - (ahead["size"] + it["size"]) / 2
                    if it["y"] > limit:
                        it["y"] = limit
        for k, it in enumerate(items):
            if belt_offset_cm < it["d"]:
                continue
            y_cm = it["y"]
            if y_cm > BELT_L_CM + it["size"]:
                continue
            if y_cm >= COUNT_LINE * BELT_L_CM and k not in counted:
                counted.add(k)
                cross_t.append(round(t, 3))
            cx, cy = int(it["x"] * PPC), int(y_cm * PPC)
            s = int(it["size"] * PPC / 2)
            shade = tuple(int(c * 0.55) for c in it["color"])
            if it["shape"] == "box":
                cv2.rectangle(top, (cx - s + 4, cy - s + 6), (cx + s + 4, cy + s + 6), (35, 35, 35), -1)  # shadow
                cv2.rectangle(top, (cx - s, cy - s), (cx + s, cy + s), it["color"], -1)
                cv2.rectangle(top, (cx - s, cy - s), (cx + s, cy + s), shade, 3)
                cv2.line(top, (cx - s, cy), (cx + s, cy), shade, 2)  # tape line
            else:
                cv2.circle(top, (cx + 4, cy + 6), s, (35, 35, 35), -1)
                cv2.circle(top, (cx, cy), s, it["color"], -1)
                cv2.circle(top, (cx - s // 3, cy - s // 3), s // 3, tuple(min(255, c + 50) for c in it["color"]), -1)

        frame = floor.copy()
        warped = cv2.warpPerspective(top, H, (cam_w, cam_h))
        mask = cv2.warpPerspective(np.full((l_px, w_px), 255, np.uint8), H, (cam_w, cam_h))
        frame[mask > 0] = warped[mask > 0]

        # Lighting: slow dimming after 22 s, plus mains flicker and a vignette.
        gain = 1.0 if t < 22 else max(0.62, 1.0 - (t - 22) * 0.08)
        gain *= 1.0 + 0.03 * math.sin(2 * math.pi * 3.1 * t)
        f = frame.astype(np.float32) * gain
        f += rng.normal(0, 5, f.shape)
        f = cv2.GaussianBlur(f, (3, 3), 0.8)
        frame = np.clip(f, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
        frame = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        cv2.putText(frame, f"CAM-03  {int(t // 60):02d}:{t % 60:05.2f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 220, 220), 1)
        vw.write(frame)
        truth_speed.append(round(v, 3))
    vw.release()

    cfg = dict(belt_corners=corners.tolist(), belt_width_cm=BELT_W_CM, belt_length_cm=BELT_L_CM,
               count_line=COUNT_LINE)
    out.with_name(out.stem + "_config.json").write_text(json.dumps(cfg, indent=2))
    out.with_name(out.stem + "_truth.json").write_text(json.dumps(
        dict(fps=FPS, total_count=len(counted), crossing_times=cross_t, belt_speed_cm_s=truth_speed), indent=1))
    print(f"wrote {out} ({n_frames} frames), true count = {len(counted)}")


if __name__ == "__main__":
    main()
