"""Real-time conveyor belt counter for a fixed CCTV camera.

Gives three live numbers:
  1. how many objects have passed (counted once, at a line across the belt)
  2. the speed of each object (cm/s)
  3. the speed of the belt itself (cm/s), measured from the belt surface,
     so it is known even when the belt is empty, slowing or stopped.

Classical CV only (no neural network), so it runs on a small CPU / edge box.

Pipeline per frame
  camera frame -> perspective warp of the belt area to a top-down view in real cm
  -> belt speed: dense optical flow on belt pixels (objects masked out), median
  -> objects: pixels that differ from an adaptive belt colour model (Lab)
  -> touching objects: split blobs whose shape is ~2x the learned product shape
  -> tracker: belt-speed-aware prediction, keeps an object alive while it is merged
  -> count when a track crosses the count line, speed from a fit of its positions

Usage
  python conveyor_counter.py --source video.mp4 --config belt.json --out annotated.mp4
  python conveyor_counter.py --source 0 --config belt.json            # live webcam
  python calibrate.py --source video.mp4 --out belt.json              # click belt corners first
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------- geometry
class BeltGeometry:
    """Maps the slanted belt in the camera image to a top-down view in centimetres."""

    def __init__(self, cfg: dict, ppc: float):
        self.ppc = ppc  # processing pixels per cm
        self.w_cm = float(cfg["belt_width_cm"])
        self.l_cm = float(cfg["belt_length_cm"])
        self.W = int(round(self.w_cm * ppc))
        self.L = int(round(self.l_cm * ppc))
        src = np.float32(cfg["belt_corners"])  # upstream-left, upstream-right, downstream-right, downstream-left
        dst = np.float32([[0, 0], [self.W, 0], [self.W, self.L], [0, self.L]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.Hinv = np.linalg.inv(self.H)
        self.count_y = float(cfg.get("count_line", 0.6)) * self.L
        self.corners = src

    def rectify(self, frame):
        return cv2.warpPerspective(frame, self.H, (self.W, self.L), flags=cv2.INTER_LINEAR)

    def to_camera(self, pts):
        pts = np.float32(pts).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)


# ----------------------------------------------------------------------------- belt speed
class BeltSpeedEstimator:
    """Belt surface speed from phase correlation of the belt texture between frames.

    The belt moves along one axis, so one global shift explains the whole surface.
    Each frame is high-pass filtered and divided by its local contrast, so a change
    in lighting does not change the result; objects are blanked out so items that
    slip or roll do not bias the belt speed. Phase correlation gives a sub-pixel
    shift plus a confidence (peak response); a weak peak (plain belt, no texture)
    falls back to the median speed of the tracked objects.
    """

    def __init__(self, ppc: float, min_response: float = 0.04):
        self.ppc, self.min_response = ppc, min_response
        self.prev = None
        self.window = None
        self.speed = 0.0  # cm/s, smoothed
        self.response = 0.0
        self.source = "surface"

    def _normalise(self, gray, obj_mask):
        g = gray.astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 6)  # keep texture, drop lighting gradients
        local = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 12)) + 2.0
        n = hp / local  # contrast-normalised: same values in bright or dim light
        n[cv2.dilate(obj_mask, np.ones((9, 9), np.uint8)) > 0] = 0.0  # objects out
        return n

    def update(self, gray, obj_mask, dt, fallback_speed=None):
        cur = self._normalise(gray, obj_mask)
        if self.window is None:
            self.window = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
        if self.prev is None or dt <= 0:
            self.prev = cur
            return self.speed
        (dx, dy), resp = cv2.phaseCorrelate(self.prev, cur, self.window)
        self.prev = cur
        self.response = float(resp)
        if resp >= self.min_response:
            raw = dy / self.ppc / dt  # cm/s along the belt (+ = downstream)
            self.source = "surface"
        elif fallback_speed is not None:
            raw = fallback_speed
            self.source = "objects"
        else:
            raw = self.speed
            self.source = "hold"
        if abs(raw) < 0.3:
            raw = 0.0
        self.speed = 0.5 * self.speed + 0.5 * raw
        if abs(self.speed) < 0.3:
            self.speed = 0.0
        return self.speed


# ----------------------------------------------------------------------------- objects
class BeltAppearanceModel:
    """Adaptive colour model of the empty belt in Lab. Pixels far from it are objects.

    Brightness (L) is weighted less than colour (a, b) so shadows and lighting
    changes do not become objects; the mean is updated every frame from belt pixels.
    """

    def __init__(self, warmup: int = 15, thresh: float = 3.2):
        self.samples, self.warmup, self.thresh = [], warmup, thresh
        self.mean = self.std = None

    @property
    def ready(self):
        return self.mean is not None

    def feed_warmup(self, lab):
        self.samples.append(lab.reshape(-1, 3)[::7].astype(np.float32))
        if len(self.samples) >= self.warmup:
            s = np.concatenate(self.samples)
            self.mean = np.median(s, axis=0)
            mad = np.median(np.abs(s - self.mean), axis=0) * 1.4826
            self.std = np.maximum(mad, [6.0, 2.5, 2.5])
            self.samples = []

    def foreground(self, lab):
        d = (lab.astype(np.float32) - self.mean) / self.std
        d[..., 0] *= 0.45  # be lenient on brightness: shadows, flicker, dimming
        dist = np.sqrt((d * d).sum(axis=2))
        return (dist > self.thresh).astype(np.uint8) * 255

    def adapt(self, lab, fg, rate=0.05):
        belt = cv2.erode(255 - fg, np.ones((7, 7), np.uint8)) > 0
        if belt.mean() > 0.2:
            px = lab[belt][::5].astype(np.float32)
            self.mean = (1 - rate) * self.mean + rate * np.median(px, axis=0)


@dataclass
class Detection:
    cx: float
    cy: float  # rectified px, +y = downstream
    box: tuple  # x, y, w, h (rectified px)
    area_cm2: float


def clean_mask(fg):
    fg = cv2.medianBlur(fg, 5)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, cnts, -1, 255, -1)  # fill holes (labels, tape, highlights)
    return filled


class ProductShape:
    """Learns the usual footprint shape (length / width along the belt) of one product.

    Two products touching end to end look like one blob about twice as long for
    its width; side by side, about twice as wide. Using the blob's own aspect
    ratio (not an absolute size) keeps one large item from being split in two,
    even when the line carries mixed sizes. Learned from clean, convex, isolated
    blobs, or fixed in the config ("object_aspect").
    """

    def __init__(self, fixed=None):
        self.fixed = fixed
        self.history = []
        self.areas = []

    def observe(self, aspect, solidity, area_px=None):
        if solidity > 0.9 and 0.3 < aspect < 3.5:
            if self.fixed is None:
                self.history.append(aspect)
                self.history = self.history[-300:]
            if area_px:
                self.areas.append(area_px)
                self.areas = self.areas[-300:]

    @property
    def area(self):
        """Typical footprint of one product in processing pixels (None until learned)."""
        return float(np.median(self.areas)) if len(self.areas) >= 6 else None

    @property
    def value(self):
        if self.fixed is not None:
            return float(self.fixed)
        if len(self.history) < 6:
            return None
        return float(np.median(self.history))


def _parts(comp, k, axis):
    """Cut a blob into k equal parts along an axis (0 = along belt, 1 = across)."""
    size = comp.shape[axis]
    cuts = np.linspace(0, size, k + 1).astype(int)
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        part = comp[c0:c1] if axis == 0 else comp[:, c0:c1]
        ys, xs = np.nonzero(part)
        if len(xs) < 4:
            continue
        if axis == 0:
            yield c0 + ys.min(), xs.min(), ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, len(xs)
        else:
            yield ys.min(), c0 + xs.min(), ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, len(xs)


def watershed_split(comp, typ_area):
    """Split a blob at its necks: one seed per product-sized distance peak, then watershed."""
    d = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    half = 0.5 * np.sqrt(typ_area)  # half the side of a typical product
    r = max(2, int(0.7 * half))
    dil = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    peaks = ((d >= dil - 1e-3) & (d > 0.55 * half)).astype(np.uint8)
    n, markers = cv2.connectedComponents(peaks)
    if n - 1 < 2:
        return [comp]
    markers = markers.astype(np.int32)
    markers[comp == 0] = n  # background label
    relief = cv2.cvtColor(cv2.normalize(-d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(relief, markers)
    return [(markers == k).astype(np.uint8) for k in range(1, n)]


def _box(region):
    ys, xs = np.nonzero(region)
    return ys.min(), xs.min(), ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, len(xs)


def detect(mask, ppc, min_area_cm2, shape: ProductShape, split_ratio=1.5):
    """Blobs -> one Detection per product.

    Touching products are separated two ways: blobs with necks (not convex) are
    cut with a distance-transform watershed; flush blobs with no neck (products
    end to end or side by side) are cut by the learned product shape.
    """
    dets = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_px = min_area_cm2 * ppc * ppc
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_px:
            continue
        comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity = area / max(cv2.contourArea(cv2.convexHull(cnts[0])), 1)
        typ = shape.area
        big = typ is not None and area > 1.4 * typ  # roughly two products or more
        regions = watershed_split(comp, typ) if (big and solidity < 0.86) else [comp]
        for reg in regions:
            ra_px = int(reg.sum())
            if ra_px < 0.5 * min_px or (typ and len(regions) > 1 and ra_px < 0.3 * typ):
                continue  # sliver left by the cut
            ry, rx, rh, rw, ra = _box(reg)
            aspect = rh / max(rw, 1)
            ref = shape.value
            k, axis = 1, 0
            if ref and (typ is None or ra_px > 1.4 * typ):
                if aspect > split_ratio * ref:  # touching end to end
                    k, axis = int(round(aspect / ref)), 0
                elif aspect < ref / split_ratio:  # touching side by side
                    k, axis = int(round(ref / aspect)), 1
            if k <= 1:
                if len(regions) == 1:
                    shape.observe(aspect, solidity, ra_px)
                dets.append(Detection(x + rx + rw / 2, y + ry + rh / 2, (x + rx, y + ry, rw, rh), ra / (ppc * ppc)))
                continue
            sub = reg[ry:ry + rh, rx:rx + rw]
            for py, px, ph, pw, pa in _parts(sub, k, axis):
                dets.append(Detection(x + rx + px + pw / 2, y + ry + py + ph / 2,
                                      (x + rx + px, y + ry + py, pw, ph), pa / (ppc * ppc)))
    return dets


# ----------------------------------------------------------------------------- tracking
@dataclass
class Track:
    tid: int
    cx: float
    cy: float
    box: tuple
    t: float
    hits: int = 1
    misses: int = 0
    counted: bool = False
    speed: float = 0.0  # cm/s, smoothed
    birth_cy: float = 0.0
    last_seen_cy: float = 0.0  # position at the previous real observation
    hist: list = field(default_factory=list)  # (t, y_cm) of real observations


def _overlap(a, b):
    """Share of box a that lies inside box b."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / max(aw * ah, 1e-6)


def _same_product(a, b):
    """Two boxes describe one product: centres almost coincide and one sits inside the other."""
    acx, acy = a[0] + a[2] / 2, a[1] + a[3] / 2
    bcx, bcy = b[0] + b[2] / 2, b[1] + b[3] / 2
    small = min(a[2], a[3], b[2], b[3])
    return np.hypot(acx - bcx, acy - bcy) < 0.3 * small and max(_overlap(a, b), _overlap(b, a)) > 0.6


class Tracker:
    def __init__(self, ppc, count_y, belt_len_px, max_coast_s=2.0, min_hits=3, min_travel_cm=8.0):
        self.ppc, self.count_y, self.belt_len_px = ppc, count_y, belt_len_px
        self.min_travel = min_travel_cm * ppc
        self.max_coast_s, self.min_hits = max_coast_s, min_hits
        self.tracks: list[Track] = []
        self.next_id = 1
        self.count = 0
        self.events = []  # (t, id, speed)

    def step(self, dets, t, dt, belt_speed, fps):
        # 1) predict: move every track with its own speed (or the belt speed if new)
        pred_boxes = []
        for tr in self.tracks:
            # an object rides the belt: unseen (coasting) or new tracks move at the belt
            # speed; seen tracks use their own measured speed (they may slip or roll)
            v = tr.speed if (len(tr.hist) >= 4 and tr.misses == 0) else belt_speed
            tr.prev_cy = tr.cy
            shift = v * dt * self.ppc
            tr.cy += shift
            x, y, w, h = tr.box
            pred_boxes.append((tr, (x, y + shift, w, h)))
        # 2) greedy nearest matching inside a gate
        pairs = []
        for ti, tr in enumerate(self.tracks):
            gate = max(14.0, 0.6 * tr.box[3]) + 0.5 * abs(belt_speed) * dt * self.ppc
            for di, d in enumerate(dets):
                dist = np.hypot(d.cx - tr.cx, (d.cy - tr.cy) * 1.0)
                if dist < gate:
                    pairs.append((dist, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for dist, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr, d = self.tracks[ti], dets[di]
            tr.seen_before_cy = tr.last_seen_cy
            tr.cx, tr.cy, tr.box, tr.t = d.cx, d.cy, d.box, t
            tr.last_seen_cy = d.cy
            tr.hits += 1
            tr.misses = 0
            tr.hist.append((t, d.cy / self.ppc))
            tr.hist = tr.hist[-12:]
            if len(tr.hist) >= 4:
                ts = np.array([h[0] for h in tr.hist])
                ys = np.array([h[1] for h in tr.hist])
                if np.ptp(ts) > 1e-6:
                    slope = float(np.polyfit(ts, ys, 1)[0])
                    tr.speed = slope if tr.hits <= 4 else 0.7 * tr.speed + 0.3 * slope
        # 3) tracks without a detection coast on their prediction (e.g. merged with a neighbour)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.misses += 1
        # 4) new tracks, unless the detection is mostly inside an existing object's
        #    predicted footprint (a fragment from a split frame, not a new product)
        for di, d in enumerate(dets):
            if di not in used_d:
                if any(tr.hits >= 2 and _overlap(d.box, pb) > 0.35 for tr, pb in pred_boxes):
                    continue
                tr = Track(self.next_id, d.cx, d.cy, d.box, t, birth_cy=d.cy, last_seen_cy=d.cy, hist=[(t, d.cy / self.ppc)])
                tr.prev_cy = d.cy
                tr.speed = belt_speed
                self.next_id += 1
                self.tracks.append(tr)
        # 5) two live tracks sitting on the same product: keep the older one
        live = sorted([tr for tr in self.tracks if tr.misses == 0], key=lambda tr: tr.tid)
        drop = set()
        for ai, a in enumerate(live):
            if a.tid in drop:
                continue
            for b in live[ai + 1:]:
                if b.tid not in drop and _same_product(a.box, b.box):
                    a.counted = a.counted or b.counted
                    a.hits = max(a.hits, b.hits)
                    drop.add(b.tid)
        if drop:
            self.tracks = [tr for tr in self.tracks if tr.tid not in drop]
        # 6) count once, when a confirmed track that really travelled crosses the line downstream
        for tr in self.tracks:
            # counted on a real observation past the line whose previous observation was
            # before it (so an object hidden while crossing is counted when seen again)
            if (not tr.counted and tr.misses == 0 and tr.hits >= self.min_hits
                    and getattr(tr, "seen_before_cy", tr.cy) < self.count_y <= tr.cy
                    and tr.cy - tr.birth_cy >= self.min_travel):
                tr.counted = True
                self.count += 1
                self.events.append((round(t, 3), tr.tid, round(tr.speed, 2)))
        # 7) drop lost tracks (coasting too long, or left the belt)
        max_miss = max(3, int(self.max_coast_s * fps))
        self.tracks = [tr for tr in self.tracks
                       if tr.misses <= max_miss and tr.cy < self.belt_len_px + 20
                       and not (tr.hits < self.min_hits and tr.misses > 2)]
        return [tr for tr in self.tracks if tr.misses == 0 and tr.hits >= self.min_hits]


# ----------------------------------------------------------------------------- drawing
def draw(frame, geo: BeltGeometry, visible, belt_speed, belt_src, count, fps_proc, state, rect_view):
    out = frame.copy()
    cv2.polylines(out, [geo.corners.astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
    a, b = geo.to_camera([[0, geo.count_y], [geo.W, geo.count_y]])
    cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (0, 0, 255), 2, cv2.LINE_AA)
    for tr in visible:
        x, y, w, h = tr.box
        poly = geo.to_camera([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).astype(np.int32)
        col = (0, 200, 0) if tr.counted else (0, 220, 255)
        cv2.polylines(out, [poly], True, col, 2, cv2.LINE_AA)
        tx, ty = poly[:, 0].min(), poly[:, 1].min() - 4
        cv2.putText(out, f"#{tr.tid} {tr.speed:.1f}cm/s", (int(tx), int(ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, f"#{tr.tid} {tr.speed:.1f}cm/s", (int(tx), int(ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    col, 1, cv2.LINE_AA)
    # HUD
    h = out.shape[0]
    panel = [f"COUNT: {count}",
             f"BELT: {belt_speed:5.1f} cm/s ({belt_speed * 0.6:4.1f} m/min) [{belt_src}]",
             f"STATE: {state}   OBJECTS ON BELT: {len(visible)}",
             f"PROC: {fps_proc:4.0f} FPS"]
    y0 = h - 16 - 22 * (len(panel) - 1)
    cv2.rectangle(out, (0, y0 - 22), (360, h), (0, 0, 0), -1)
    for i, line in enumerate(panel):
        cv2.putText(out, line, (8, y0 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if i else 0.7,
                    (255, 255, 255) if i else (0, 255, 255), 1 if i else 2, cv2.LINE_AA)
    # picture-in-picture: the top-down belt view the system actually measures in
    if rect_view is not None:
        ph = min(out.shape[0] // 2, rect_view.shape[0])
        pw = int(rect_view.shape[1] * ph / rect_view.shape[0])
        pip = cv2.resize(rect_view, (pw, ph))
        out[30:30 + ph, out.shape[1] - pw - 6:out.shape[1] - 6] = pip
        cv2.rectangle(out, (out.shape[1] - pw - 7, 29), (out.shape[1] - 5, 31 + ph), (255, 200, 0), 1)
    return out


# ----------------------------------------------------------------------------- main loop
def run(args):
    cfg = json.loads(Path(args.config).read_text())
    geo = BeltGeometry(cfg, args.ppc)
    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source}")
    live = isinstance(src, int)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_in <= 1 or fps_in > 120:
        fps_in = 25.0

    model = BeltAppearanceModel(warmup=args.warmup)
    belt = BeltSpeedEstimator(args.ppc)
    plen = ProductShape(cfg.get("object_aspect"))
    tracker = Tracker(args.ppc, geo.count_y, geo.L)
    writer = None
    per_frame = []
    t_prev_wall = time.perf_counter()
    fps_proc, i = 0.0, 0
    proc_times = []

    max_frames = getattr(args, "max_frames", None)
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        t0 = time.perf_counter()
        t = (time.time() if live else i / fps_in)
        dt = (t0 - t_prev_wall) if live else 1.0 / fps_in
        t_prev_wall = t0
        i += 1

        rect = geo.rectify(frame)
        rect_blur = cv2.GaussianBlur(rect, (5, 5), 0)
        lab = cv2.cvtColor(rect_blur, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)

        if not model.ready:
            model.feed_warmup(lab)
            belt.update(gray, np.zeros_like(gray), dt)
            continue

        fg = clean_mask(model.foreground(lab))
        model.adapt(lab, fg)
        dets = detect(fg, args.ppc, args.min_area, plen)
        obj_speeds = [tr.speed for tr in tracker.tracks if tr.hits >= 4 and tr.misses == 0]
        fallback = float(np.median(obj_speeds)) if obj_speeds else None
        v_belt = belt.update(gray, fg, dt, fallback)
        visible = tracker.step(dets, t, dt, v_belt, fps_in)
        state = "STOPPED" if abs(v_belt) < 0.5 else ("REVERSE" if v_belt < 0 else "RUNNING")

        elapsed = time.perf_counter() - t0
        proc_times.append(elapsed)
        fps_proc = 0.9 * fps_proc + 0.1 * (1.0 / max(elapsed, 1e-4)) if fps_proc else 1.0 / max(elapsed, 1e-4)
        per_frame.append(dict(frame=i, t=round(t if not live else i / fps_in, 3), belt_speed=round(v_belt, 2),
                              count=tracker.count, on_belt=len(visible), source=belt.source))

        if args.out or args.show:
            rect_vis = rect.copy()
            cv2.line(rect_vis, (0, int(geo.count_y)), (geo.W, int(geo.count_y)), (0, 0, 255), 2)
            for tr in visible:
                x, y, w, h = tr.box
                cv2.rectangle(rect_vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
            vis = draw(frame, geo, visible, v_belt, belt.source, tracker.count, fps_proc, state, rect_vis)
            if args.out:
                if writer is None:
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if args.show:
                cv2.imshow("conveyor counter", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    summary = dict(total_count=tracker.count,
                   frames=i,
                   mean_processing_ms=round(1000 * float(np.mean(proc_times)), 2) if proc_times else None,
                   processing_fps=round(1.0 / float(np.mean(proc_times)), 1) if proc_times else None,
                   learned_object_aspect=round(plen.value, 2) if plen.value else None,
                   count_events=[dict(t=e[0], id=e[1], speed_cm_s=e[2]) for e in tracker.events])
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        with open(args.log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_frame[0].keys()))
            w.writeheader()
            w.writerows(per_frame)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2))
    if not getattr(args, "quiet", False):
        print(json.dumps({k: v for k, v in summary.items() if k != "count_events"}, indent=2))
    return summary, per_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file path or camera index (0)")
    ap.add_argument("--config", required=True, help="belt calibration JSON (see calibrate.py)")
    ap.add_argument("--out", help="write the annotated video here")
    ap.add_argument("--log", help="per-frame CSV: belt speed, count, objects on belt")
    ap.add_argument("--summary", help="final JSON summary with every count event")
    ap.add_argument("--show", action="store_true", help="show a live window (q to quit)")
    ap.add_argument("--ppc", type=float, default=4.0, help="processing resolution, pixels per cm")
    ap.add_argument("--min-area", type=float, default=6.0, help="smallest object, cm^2")
    ap.add_argument("--warmup", type=int, default=15, help="frames used to learn the belt colour")
    ap.add_argument("--max-frames", type=int, help="stop after this many frames")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
