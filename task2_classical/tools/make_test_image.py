"""Synthetic table photo with 5 apples + 5 oranges (some touching) for testing only.
The real submission photo must be taken with a real camera."""
import json, sys
import cv2, numpy as np

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
H, W = 900, 1200
img = np.zeros((H, W, 3), np.float32)
img[:] = (150, 185, 205)  # light wooden table (BGR)
for y in range(0, H, 3):  # wood grain
    img[y:y + 1] *= 0.93 + 0.07 * np.sin(y / 17.0)
img += rng.normal(0, 4, img.shape)

def fruit(cx, cy, r, base, kind):
    cv2.ellipse(img, (cx + 12, cy + 16), (r, int(r * 0.8)), 0, 0, 360, (90, 110, 125), -1)  # shadow
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    d = np.sqrt(xx ** 2 + yy ** 2) / r
    inside = d <= 1
    light = np.clip(1.15 - 0.55 * np.sqrt(((xx + r * .35) ** 2 + (yy + r * .35) ** 2)) / r, 0.45, 1.2)
    patch = np.array(base, np.float32)[None, None] * light[..., None]
    if kind == "orange":
        patch *= (1 + rng.normal(0, 0.05, light.shape))[..., None]  # peel dimples
    else:
        streak = (np.sin(xx / 4.0) * 0.08 + 1)[..., None]
        patch *= streak
    y0, x0 = cy - r, cx - r
    region = img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
    region[inside] = patch[inside]
    if kind == "apple":
        cv2.line(img, (cx, cy - int(r * .55)), (cx + 6, cy - int(r * .85)), (30, 60, 90), 4)
    return [cx - r, cy - r, 2 * r, 2 * r]

truth = []
spots = [(200, 220, "apple"), (330, 230, "apple"), (620, 200, "orange"), (900, 230, "orange"), (1030, 330, "apple"),
         (250, 560, "orange"), (378, 585, "orange"), (640, 520, "apple"), (850, 640, "orange"), (1000, 700, "apple")]
for cx, cy, k in spots:
    r = int(rng.uniform(60, 72))
    base = (30, 30, 190) if k == "apple" else (20, 135, 245)
    base = tuple(c * rng.uniform(0.9, 1.1) for c in base)
    truth.append(dict(label=k, box=fruit(cx + int(rng.normal(0, 6)), cy, r, base, k)))
cv2.ellipse(img, (560, 780), (90, 40), 20, 0, 360, (60, 150, 60), -1)  # a green leaf: distractor
img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
out = sys.argv[1]
cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
json.dump(truth, open(out.rsplit(".", 1)[0] + "_truth.json", "w"), indent=1)
print("wrote", out, "apples", sum(t["label"] == "apple" for t in truth), "oranges", sum(t["label"] == "orange" for t in truth))
