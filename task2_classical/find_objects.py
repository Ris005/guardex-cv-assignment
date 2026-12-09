"""Find and label every instance of a product in one photo - no detector, no training.

Classical CV, one example per class ("one-shot"), light enough for an edge CPU.

How it searches, describes and decides
  1. Describe: from one example box per class (or a built-in colour prior for
     apples / oranges), build a hue-saturation histogram of the object's inside
     and note its typical size.
  2. Search: back-project each class histogram over the whole image. Every pixel
     gets "how much does this colour look like class X". No sliding window, so
     the cost is one pass per class.
  3. Group: each pixel goes to the class that explains it best; clean the mask,
     then cut touching objects apart with a distance-transform watershed whose
     seeds are spaced by the example's size.
  4. Decide: each region is described again (histogram + size + roundness) and
     accepted only if it matches the class example closely enough. Overlapping
     boxes are merged by non-max suppression.

Usage
  python find_objects.py --image photo.jpg --out result.jpg
        (auto mode: built-in colour priors for apple and orange)
  python find_objects.py --image photo.jpg --out result.jpg \
        --example apple:420,310,90,95 --example orange:700,280,100,100
        (one-shot mode: one box per class, x,y,w,h in pixels - works for any product)
  python find_objects.py --image photo.jpg --select apple --select orange
        (draw the example boxes with the mouse)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

H_BINS, S_BINS = 30, 32
COLORS = [(0, 0, 255), (0, 140, 255), (0, 200, 0), (255, 120, 0), (200, 0, 200), (0, 220, 220)]

# Colour priors used when no example box is given (OpenCV hue is 0-179).
PRIORS = {
    "apple": dict(hue=[(0, 9), (165, 179)], sat=(90, 255), val=(40, 255)),
    "orange": dict(hue=[(10, 24)], sat=(130, 255), val=(90, 255)),
}


def resize_max(img, max_side):
    s = max_side / max(img.shape[:2])
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def inner_mask(h, w):
    """Ellipse inside the example box: the object, not the background in the corners."""
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (max(1, int(w * 0.38)), max(1, int(h * 0.38))), 0, 0, 360, 255, -1)
    return m


class ClassModel:
    def __init__(self, name, hist, size_px):
        self.name, self.hist, self.size_px = name, hist, size_px  # size_px: typical diameter

    @staticmethod
    def from_example(name, hsv, box):
        x, y, w, h = box
        roi = hsv[y:y + h, x:x + w]
        hist = cv2.calcHist([roi], [0, 1], inner_mask(h, w), [H_BINS, S_BINS], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        return ClassModel(name, hist, float(np.sqrt(w * h)))

    @staticmethod
    def from_prior(name, hsv):
        """No example: build the histogram from pixels inside the colour prior, size learned later."""
        p = PRIORS[name]
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in p["hue"]:
            m |= cv2.inRange(hsv, (lo, p["sat"][0], p["val"][0]), (hi, p["sat"][1], p["val"][1]))
        hist = cv2.calcHist([hsv], [0, 1], m, [H_BINS, S_BINS], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        return ClassModel(name, hist, None)


def backproject(hsv, model):
    bp = cv2.calcBackProject([hsv], [0, 1], model.hist, [0, 180, 0, 256], 1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bp = cv2.filter2D(bp, -1, disc)
    return cv2.GaussianBlur(bp, (5, 5), 0)


def split_touching(mask, size_px):
    """Cut touching objects apart.

    Seeds: peaks of the distance transform, about one object apart. Each seed is
    an object centre c with radius r = distance to the edge. Every pixel goes to
    the object whose rim is closest (|p - c| - r): for round products this cuts
    exactly where two of them touch, even when their sizes differ.
    """
    d = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if d.max() < 3:
        return []
    r = max(3, int(0.3 * size_px))
    dil = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    peaks = ((d >= dil - 1e-3) & (d > 0.22 * size_px)).astype(np.uint8)
    n, lab = cv2.connectedComponents(peaks)
    if n <= 2:
        return [mask]
    centres, radii = [], []
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        i = np.argmax(d[ys, xs])
        centres.append((xs[i], ys[i]))
        radii.append(d[ys[i], xs[i]])
    ys, xs = np.nonzero(mask)
    cost = np.stack([np.hypot(xs - cx, ys - cy) - rr for (cx, cy), rr in zip(centres, radii)])
    owner = cost.argmin(0)
    parts = []
    for k in range(len(centres)):
        part = np.zeros_like(mask)
        part[ys[owner == k], xs[owner == k]] = 255
        parts.append(part)
    return parts


def nms(dets, iou_thr=0.3):
    dets = sorted(dets, key=lambda d: -d["score"])
    keep = []
    for d in dets:
        x, y, w, h = d["box"]
        ok = True
        for k in keep:
            X, Y, W, Hh = k["box"]
            iw = max(0, min(x + w, X + W) - max(x, X))
            ih = max(0, min(y + h, Y + Hh) - max(y, Y))
            inter = iw * ih
            if inter / (w * h + W * Hh - inter + 1e-6) > iou_thr:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def find(img, models, min_score=0.35):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    bps = np.stack([backproject(hsv, m) for m in models])  # (classes, H, W)
    best = bps.argmax(0)
    strength = bps.max(0)
    # pixels that clearly belong to some class (Otsu on the class evidence, with a floor)
    thr, _ = cv2.threshold(strength, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (strength > max(thr, 40)).astype(np.uint8)

    dets = []
    for ci, m in enumerate(models):
        mask = ((best == ci) & (fg > 0)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, cnts, -1, 255, -1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(filled)
        areas = st[1:, cv2.CC_STAT_AREA]
        if m.size_px is None:  # auto mode: typical size from the clean, round blobs
            round_areas = []
            for k in range(1, n):
                c, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                a = st[k, cv2.CC_STAT_AREA]
                hull = cv2.contourArea(cv2.convexHull(c[0])) or 1
                if a > 0.0005 * img.shape[0] * img.shape[1] and a / hull > 0.92:
                    round_areas.append(a)
            pool = round_areas or [a for a in areas if a > 0.0005 * img.shape[0] * img.shape[1]]
            if not pool:
                continue
            m.size_px = float(np.sqrt(np.median(pool)))
        min_area = 0.25 * m.size_px ** 2
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < min_area:
                continue
            comp = (lab == k).astype(np.uint8) * 255
            parts = split_touching(comp, m.size_px) if st[k, cv2.CC_STAT_AREA] > 1.4 * m.size_px ** 2 else [comp]
            for part in parts:
                a = int((part > 0).sum())
                if a < min_area:
                    continue
                c, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(c, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(c)
                # describe the region and compare it with the class example
                rh = cv2.calcHist([hsv], [0, 1], part, [H_BINS, S_BINS], [0, 180, 0, 256])
                cv2.normalize(rh, rh, 0, 255, cv2.NORM_MINMAX)
                colour_sim = 1.0 - cv2.compareHist(m.hist, rh, cv2.HISTCMP_BHATTACHARYYA)
                (_, _), rad = cv2.minEnclosingCircle(c)
                roundness = a / (np.pi * rad * rad + 1e-6)
                size_ratio = np.sqrt(a) / (m.size_px + 1e-6)
                size_ok = 0.45 < size_ratio < 1.9
                score = 0.7 * colour_sim + 0.3 * min(1.0, roundness / 0.75)
                if size_ok and score >= min_score:
                    dets.append(dict(label=m.name, box=[int(x), int(y), int(w), int(h)], score=round(float(score), 3),
                                     colour_similarity=round(float(colour_sim), 3),
                                     roundness=round(float(roundness), 3)))
    return nms(dets)


def draw(img, dets, names):
    out = img.copy()
    for d in dets:
        x, y, w, h = d["box"]
        col = COLORS[names.index(d["label"]) % len(COLORS)]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 3)
        txt = f'{d["label"]} {d["score"]:.2f}'
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 6, y), col, -1)
        cv2.putText(out, txt, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    counts = {n: sum(d["label"] == n for d in dets) for n in names}
    summary = "  ".join(f"{n}: {c}" for n, c in counts.items())
    cv2.rectangle(out, (0, 0), (20 + 14 * len(summary), 36), (0, 0, 0), -1)
    cv2.putText(out, summary, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out, counts


def run(image_path, out_path=None, examples=None, classes=("apple", "orange"), max_side=640, select=None):
    img0 = cv2.imread(str(image_path))
    if img0 is None:
        raise SystemExit(f"cannot read {image_path}")
    img, s = resize_max(img0, max_side)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    t0 = time.perf_counter()
    models = []
    if select:
        for name in select:
            box = cv2.selectROI(f"draw one {name}, then Enter", img, showCrosshair=False)
            cv2.destroyAllWindows()
            models.append(ClassModel.from_example(name, hsv, tuple(int(v) for v in box)))
    elif examples:
        for name, box in examples:
            models.append(ClassModel.from_example(name, hsv, tuple(int(round(v * s)) for v in box)))
    else:
        models = [ClassModel.from_prior(c, hsv) for c in classes]
    dets = find(img, models)
    ms = (time.perf_counter() - t0) * 1000
    for d in dets:  # back to original image coordinates
        d["box"] = [int(round(v / s)) for v in d["box"]]
    names = [m.name for m in models]
    vis, counts = draw(img0, dets, names)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis)
    return dict(counts=counts, detections=dets, processing_ms=round(ms, 1),
                mode="one-shot examples" if (examples or select) else "colour priors"), vis


def parse_example(s):
    name, box = s.split(":")
    return name, [float(v) for v in box.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="output/result.jpg")
    ap.add_argument("--json", help="write detections as JSON here")
    ap.add_argument("--example", action="append", type=parse_example, help="name:x,y,w,h (one per class)")
    ap.add_argument("--select", action="append", help="draw an example box for this class with the mouse")
    ap.add_argument("--max-side", type=int, default=640, help="work at this size for speed")
    a = ap.parse_args()
    res, _ = run(a.image, a.out, a.example, max_side=a.max_side, select=a.select)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "detections"}, indent=2))


if __name__ == "__main__":
    main()
