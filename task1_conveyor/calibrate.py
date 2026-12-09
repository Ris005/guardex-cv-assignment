"""One-time camera calibration: click the 4 corners of the belt area.

Order: upstream-left, upstream-right, downstream-right, downstream-left
(upstream = where objects come from). Then give the real size of that area.

    python calibrate.py --source video.mp4 --width-cm 40 --length-cm 100 --out belt.json

Without a screen, pass the corners directly:
    python calibrate.py --corners 250,40,390,52,520,455,150,440 --width-cm 40 --length-cm 100 --out belt.json
"""
import argparse
import json

import cv2
import numpy as np

ORDER = ["upstream-left", "upstream-right", "downstream-right", "downstream-left"]


def click_corners(frame):
    pts = []
    win = "click belt corners: " + ", ".join(ORDER) + "  (r = reset, Enter = done)"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, tuple(p), 5, (0, 255, 255), -1)
            cv2.putText(vis, ORDER[i], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if len(pts) > 1:
            cv2.polylines(vis, [np.int32(pts)], len(pts) == 4, (255, 200, 0), 1)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k in (13, 10) and len(pts) == 4:
            break
        if k == 27:
            raise SystemExit("cancelled")
    cv2.destroyAllWindows()
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file or camera index, to click on its first frame")
    ap.add_argument("--corners", help="x1,y1,...,x4,y4 instead of clicking")
    ap.add_argument("--width-cm", type=float, required=True, help="real width of the marked belt area")
    ap.add_argument("--length-cm", type=float, required=True, help="real length of the marked belt area")
    ap.add_argument("--count-line", type=float, default=0.6, help="where to count, 0 = upstream edge, 1 = downstream")
    ap.add_argument("--out", default="belt.json")
    a = ap.parse_args()
    if a.corners:
        v = [float(x) for x in a.corners.split(",")]
        pts = [v[i:i + 2] for i in range(0, 8, 2)]
    else:
        src = int(a.source) if str(a.source).isdigit() else a.source
        cap = cv2.VideoCapture(src)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("cannot read a frame")
        pts = click_corners(frame)
    cfg = dict(belt_corners=pts, belt_width_cm=a.width_cm, belt_length_cm=a.length_cm, count_line=a.count_line)
    with open(a.out, "w") as f:
        json.dump(cfg, f, indent=2)
    print("saved", a.out, cfg)


if __name__ == "__main__":
    main()
