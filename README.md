# Edge Vision – Conveyor Counter & Detector-free Object Finder

Two classical computer-vision pipelines for factory CCTV, built to run in real time on an
edge CPU: **OpenCV + NumPy only. No GPU, no neural network, no training data.**

| | Task 1 – Conveyor belt counter | Task 2 – Find objects without a detector |
|---|---|---|
| Output | live object count, speed of every object, speed of the belt | every apple / orange (or any product) boxed and labelled |
| Method | perspective rectification → belt speed by phase correlation → adaptive belt model → split touching items → belt-aware tracker | colour-histogram description → back-projection search → rim-distance split → match check + NMS |
| Speed (MacBook CPU, 1 core) | **~90–120 FPS** at 640×480 | **~70–90 ms** per photo |
| Code | [`task1_conveyor/`](task1_conveyor) | [`task2_classical/`](task2_classical) |

There is also a small web demo ([`web/`](web)) that wraps the same scripts.

---

## Task 1 – Real-time conveyor belt counter

```bash
pip install -r requirements.txt
cd task1_conveyor
python calibrate.py --source my_clip.mp4 --width-cm 40 --length-cm 100 --out belt.json   # click 4 belt corners once
python conveyor_counter.py --source my_clip.mp4 --config belt.json --show --out output/annotated.mp4
python conveyor_counter.py --source 0 --config belt.json --show                              # live camera
```

### How it works

1. **Calibrate once.** Four clicked corners of the belt plus its real size give a homography. Every
   frame is warped to a top-down view of the belt in real centimetres (4 px/cm). This removes the
   off-angle perspective, so a speed in pixels becomes a speed in cm/s, and the belt always moves
   along one axis.
2. **Belt speed, measured on the belt surface.** The belt texture is high-pass filtered and divided by
   its local contrast (so dimming or flicker does not change it). Objects are blanked out, then
   **phase correlation** between consecutive frames gives one sub-pixel shift for the whole surface.
   Because it does not need objects, the belt speed is known when the belt is **empty, slowing or
   stopped**. If the belt has no texture (weak correlation peak), it falls back to the median speed of
   tracked objects.
3. **Objects.** An adaptive Lab colour model of the empty belt is learned in the first 15 frames and
   updated every frame from belt pixels. Pixels far from it are objects. Brightness is weighted less
   than colour, so shadows and lighting changes do not become objects.
4. **Touching objects.** This is done two ways, each covering the other's blind spot:
   * blobs with a "neck" (diagonal or round items touching) → distance-transform **watershed**, with
     seeds spaced by the learned product size;
   * flush blobs with no neck (items end to end or side by side) → **shape prior**: one product has a
     learned length/width ratio, and two touching end to end have about twice that. Using the ratio
     rather than absolute size stops one big carton from being split in two.
   Both only run when the blob is ≥1.4× the learned area of one product.
5. **Tracking that knows about the belt.** Unseen tracks coast at the *measured belt speed* (for
   example while two items are merged), fragments that fall inside an existing object's predicted
   footprint do not start new tracks, and duplicate tracks on one product are merged.
6. **Counting.** An item is counted once, when it is seen past the count line after being seen before
   it, and only if it really travelled at least 8 cm (fragments that appear at the line are not
   products). **Object speed** = linear fit of its last 12 positions (cm vs time), smoothed. A slipping
   item shows a lower speed than the belt.

### Results on synthetic CCTV scenes

Real footage has no ground truth, so [`tools/make_test_video.py`](task1_conveyor/tools/make_test_video.py)
renders scenes with known answers. Each scene is off-angle, 640×480, 20 FPS, with JPEG artefacts, sensor
noise, mains flicker and a 38% lighting drop. Each also includes uneven spacing, touching pairs, an object
that slips, and the belt **running 18 cm/s → slowing → stopped 3 s → restarting at 24 cm/s**. Score with
`tools/bench.sh`:

| Scene (seed) | True count | Counted | Correct | Belt speed error (mean) |
|---|---|---|---|---|
| 7 | 22 | 22 | 21 | 0.62 cm/s |
| 11 | 17 | 15 | 15 | 0.74 cm/s |
| 23 | 25 | 23 | 23 | 0.58 cm/s |
| 31 | 15 | 14 | 14 | 0.66 cm/s |
| 42 | 27 | 22 | 21 | 0.65 cm/s |
| 55 | 19 | 17 | 17 | 0.73 cm/s |
| 64 | 17 | 15 | 15 | 0.65 cm/s |
| **All** | **142** | **128** | **126 (89% found, 98% of counts real)** | **≈0.66 cm/s; 0.06 cm/s when stopped** |

The belt-speed estimate holds through the stop, the restart and the lighting drop. Remaining misses are
mostly items that stay pressed together as one block for the whole crossing. The system errs on the side of
*not* double-counting.

### Known limits and what I would add on a real line
* An object the same colour as the belt is invisible to the colour model. Fix: add a depth or edge cue,
  or change the belt/light contrast. This is a site-setup decision.
* Long blocks of identical items pressed flush together can only be split by the learned shape. With a
  known product (one SKU per run), set `object_aspect` in the config for exact splits.
* A belt with no texture at all: belt speed falls back to object motion. A small sticker or mark on the
  belt makes it exact.
* For production: run the pipeline on a cropped belt ROI at camera FPS, publish the three numbers over
  MQTT, and alert on "belt stopped" or "object slower than belt" (a jam or slip).

---

## Task 2 – Find the objects without an object detector

```bash
cd task2_classical
python find_objects.py --image photo.jpg --out output/result.jpg                     # apples + oranges (colour priors)
python find_objects.py --image photo.jpg --example apple:420,310,90,95 \
                       --example orange:700,280,100,100 --out output/result.jpg       # one-shot: one box per class, any product
python find_objects.py --image photo.jpg --select bottle --select carton              # draw the example boxes
```

### How it searches, describes and decides
1. **Describe.** From **one example box per class** (the "new product tomorrow" case), take a
   hue-saturation histogram of the inside of the object (an ellipse, so table pixels in the corners
   are left out) and note its size. For apples and oranges there is also a built-in colour prior, so
   no box is needed.
2. **Search.** Back-project each class histogram over the whole image. Every pixel gets a "looks like
   this class" score in one pass. That is cheaper than a sliding window and does not depend on scale.
3. **Group.** Each pixel goes to the class that explains it best. Otsu's threshold on the evidence
   separates object from background. Then a morphological clean-up and hole filling.
4. **Split touching items.** Seeds are distance-transform peaks about one object apart. Each pixel then
   goes to the object whose **rim** is nearest (`|p − c| − r`), which cuts two touching round
   items exactly at the touch point, even if their sizes differ.
5. **Decide.** Every region is described again and compared with the example: histogram
   similarity (Bhattacharyya), roundness, and size ratio (0.45–1.9× the example). Regions below the
   score, such as leaves, shadows or a red cloth of the wrong size, are rejected. NMS removes duplicates.

On synthetic test photos (5 apples + 5 oranges, two touching pairs, shading, a green distractor)
it finds **10/10 with correct labels on all 3 seeds, in about 85 ms**. Run
`tools/make_test_image.py` to regenerate.

**Limits:** colour is the main cue, so two products of the same colour need the shape or size terms
(or a texture descriptor such as an LBP histogram, which drops into the same "describe" step). Heavy
occlusion (more than half hidden) breaks the roundness check.

---

## Web demo
```bash
pip install -r requirements.txt
cd web && python app.py   # http://localhost:8000
```
Upload a clip and click 4 belt corners, or upload a photo, and get the annotated result back. Deployed
with the included `Dockerfile` / `render.yaml` (CPU only, 512 MB).

## Repository layout
```
task1_conveyor/  conveyor_counter.py  calibrate.py  tools/ (synthetic scenes, evaluation, benchmark)  samples/
task2_classical/ find_objects.py      tools/ (synthetic photo)  samples/
web/             app.py  templates/index.html
Dockerfile  render.yaml  requirements.txt
```
