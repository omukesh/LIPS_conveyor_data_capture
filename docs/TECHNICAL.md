# Technical documentation

## 1. LIPSedge AE400: what is verified and what is not

Sources: the installed **LIPSedge Camera SDK 1.02** (`LIPSedge AE400_AE450 2.4.4.3_v1.5.5`): `OpenNI2/Include/LIPSNICustomProperty.h`, `Redist/OpenNI2/Drivers/*.json`, and the LIPS sample `LIPSCameraMatrix/main.cpp`. Also the previous live integration on this PC (`Downloads/3d cuboid/src/camera/ae400_camera.py`) and the run shown in the reference screen recording. The camera was not connected while this was built. Run `tools/probe_camera.py` on site to fill in the remaining items; it writes `docs/camera_probe.json`.

| Item | Status | Value / source |
|---|---|---|
| Interface | verified | Gigabit Ethernet / PoE; OpenNI2 driver `LIPSedge-AE400_AE450.dll`; Python via `openni` (`openni2.Device.open_any()`) |
| Addressing | verified | IP from env `AE4_DEVICE_IP` (`network.json`); default camera IP `192.168.0.100` |
| RGB | verified | `PIXEL_FORMAT_RGB888`; 1280×720@30 ran live; 640×480@30 used in the site plan. Full mode list → probe |
| Depth | verified | `PIXEL_FORMAT_DEPTH_1_MM` = uint16 **millimetres**, 0 = no data (`param-depthunits: 1000`) |
| RGB/depth registration | verified | `IMAGE_REGISTRATION_DEPTH_TO_COLOR`; registered depth uses the colour intrinsics |
| Hardware RGB/depth sync | verified **unavailable** | `set_depth_color_sync_enabled` is rejected while streaming (seen live). Streams free-run about 18 ms apart, so pairs are matched by device timestamp and pairs further apart than `sync_tolerance_ms` are rejected and counted |
| Intrinsics | verified API | LIPS stream properties 200–203 (fx, fy, cx, cy as `double`), 222/223 distortion (k1–k6, p1/p2), 220/221 extrinsics (`float[3][3]` + `float[3]`). Read values are checked against the FOV; if implausible, FOV-derived values are used (`intrinsics.source` records which) |
| Measured focal length | observed | fx ≈ 913.4, fy ≈ 913.1 at 1280×720 → HFOV ≈ 70°, VFOV ≈ 43° |
| Other controls | in header | laser on/off (307), IMU (204/306–310), sensor temperature (402), low-power mode (403), lens mode (304). Exposure, laser power and white balance are set in `LIPSedge-AE400_AE450.json` |
| Hardware trigger | **not exposed** | no trigger or inter-camera sync property in the LIPS header, so triggering is software (depth-based) |
| Depth range | **unverified** | The SDK preset file points to Intel's D415 preset, which suggests a D415-class module. Not confirmed; the probe records min/max values |
| Point cloud | supported (computed) | LIPS ships a PointCloudViewer sample. Here the cloud is built from registered depth + intrinsics, the same back-projection as OpenNI's `CoordinateConverter` but vectorised |

## 2. Architecture

```
camera ──► capture thread ──► ring buffer (pre-trigger) ──► writer queue ──► writer thread ──► video, raw depth, frames.csv
              │ (reconnect,                        ▲ (only while recording)        │
              │  drop & sync accounting)           │                               └─► save pool ──► object datasets
              ▼                                    │
        latest frame ──► processing thread ── trigger state machine
                          bg subtraction → blobs → tracker → per-object full-res analysis
housekeeping thread: disk free / retention / CPU / RAM            dashboard (Flask) reads status + latest view
```

- **Capture and recording never wait for processing.** The processing thread always takes the newest frame and may skip frames (counted as `frames_not_analyzed`). Every captured frame still goes to the writer while recording.
- **Pre-trigger.** A ring buffer holds `pre_trigger_s` of frames. On trigger, the buffer snapshot and the switch to "recording" happen under one lock, so there is no gap and no duplicate frame.
- **Back-pressure.** Depth PNG encoding runs on a 3-worker pool with a bounded number of in-flight writes. If disk I/O cannot keep up, the writer queue fills and frames are dropped. Drops are counted per event (`writer_dropped_frames`) instead of growing memory without limit.
- **Reconnect.** Any camera error closes the device and reopens it with exponential backoff (1 s → 30 s). An event whose camera disappears is closed with `end_reason: camera_lost`.

## 3. Background foreground and trigger

1. **Background depth model.** The app learns a per-pixel median from `bg_learn_frames` empty-scene depth
   frames, or uses a matching saved calibration background. Pixels outside the ROI are set to unknown and
   are not adapted. At 30 FPS and the configured stride, learning takes about 3 seconds. A median makes
   short-lived objects during learning less likely to contaminate the baseline. The model slowly adapts on
   non-foreground pixels inside the ROI. Learning/relearning requires the capture day to be stopped; its
   frames are cleared from the pre-trigger ring and cannot create event video or object crops.
2. **Foreground, not semantic classification.** At each ROI pixel, `background_depth − current_depth` is
   considered foreground when depth is valid and the difference is between `min_height_mm` and
   `max_height_mm`. This is downscaled for CPU efficiency and morphologically cleaned. Therefore a box model
   is not a trigger prerequisite; any sufficiently large raised object may trigger. This does not classify
   the object as a box. The default configuration disables the trained box model and its shape gate.
   The Windows example and Ubuntu profile both use `box_model: ""`; the operating system does not select a
   different detector. If configured, the model filters depth blobs by requiring sufficient overlap with a
   model detection. It is an AND gate, not a fallback: a model miss suppresses that candidate even if depth
   sees foreground. A model-or-depth fallback would improve recall at the cost of more non-box triggers and
   is intentionally not enabled in the current profiles.
3. **Blobs and trigger debounce.** Connected foreground components below `min_area_px` are discarded. In
   Automatic mode a track must be detected for `trigger_frames` consecutive processed frames. At the
   configured 10 processed FPS, three frames take roughly 0.3 seconds. Tracking uses nearest-centroid
   distance and `exit_frames` misses to avoid flapping.
4. **ROI and thresholds.** If the operator has drawn an ROI, only foreground inside it participates in
   trigger detection; otherwise the full frame is used. The ROI is a detection boundary, not a recording
   crop or overlay. `min_height_mm`, `max_height_mm`, `min_area_px`, invalid-depth policy and the background
   quality affect what becomes foreground.
5. **Automatic events.** A confirmed foreground track starts an event with the `pre_trigger_s` RGB ring
   buffer. Other foreground objects join the same event. When all tracks are gone, the event remains open
   for `post_trigger_s` (30 seconds by default); any newly seen foreground resets this quiet timer. A
   stationary object remains foreground and keeps the event open. The one-hour `max_event_s` is a segment
   safety limit. The event folder is prefixed `Automatic_Event_`; each confirmed object also gets one
   full-frame RGB snapshot in its `Objects/Object_*/RGB/` folder, prefixed with `Automatic_` and its timestamp.
   In the current RGB-only profiles, extra `entry`/`best`/`exit`/sample RGB keyframes are disabled, so each
   confirmed object contributes only that one full-frame snapshot; the event video still records continuously.
   While Automatic is armed, the dashboard indicator remains green (`ONLINE · AUTO`), including while an
   event is being recorded; event state is shown in text rather than a red REC icon.
6. **Manual events.** Starting the day in Manual mode begins an event as soon as the background is ready
   and storage is allowed. It ignores foreground triggers and remains continuous until Stop Day. At the
   one-hour segment limit a new event starts while the day remains active. Detected foreground tracks still
   get one timestamped full-frame RGB snapshot prefixed with `Manual_`; the full event video continues whether
   or not a track is detected.
7. **Stop and prerequisites.** The day must be explicitly started; camera frames must be valid/synchronized;
   background learning must complete; storage must be allowed. Automatic recording starts only when a
   qualifying ROI foreground track is confirmed. It stops on Stop Day, camera loss, low storage, shutdown,
   max segment duration, or (Automatic only) an empty ROI for the post-trigger delay. Free-space threshold
   is configured by `storage.min_free_gb`.

The color dashboard's mask view visualizes the same depth foreground used by the trigger. It is not a model
prediction. Raw depth can be disabled for disk output while still being used by this live detector.

The white side rail in the reference video sits outside the ROI and is in the background model, so it cannot trigger. The previous RGB detector reported that rail as a 992 mm box.

## 4. Measurement

- **Belt plane.** RANSAC plus a least-squares refit on the background point cloud inside the ROI gives `height(p) = n·p + d`. Here `d` is the camera-to-belt distance and the angle of `n` is the camera tilt. It is stored in `calibration.json`, or fitted from the live background if no calibration exists (the metadata records which).
- **Full-resolution mask.** The coarse blob is upsampled and refined with full-resolution depth, closed, and filled. No-depth pixels inside the detected object stay in the mask.
- **L × W × H.**
  - The mask is eroded by `edge_erode_px` to remove flying pixels.
  - Valid pixels are back-projected and their height above the plane is computed.
  - The **top face** is the points within `top_face_tol_mm` of the 95th-percentile height. H is the median top-face height.
  - Top-face points are projected onto the plane, and `minAreaRect` gives L (longer side), W and the angle to the belt axis.
  - Using the top face only avoids perspective growth from visible side walls. Measuring on the plane, not in pixels, keeps results valid for any tilt or position.
- **Confidence** (0–1) is the product of four factors:
  - valid-depth fraction
  - top-face planarity (std of heights)
  - top-face fraction
  - rectangle fill (low for bags and irregular objects)

  It is multiplied by 0.3 when the object is truncated at the ROI edge. Over a pass, untruncated samples with confidence ≥ 0.2 are aggregated by median, and confidence is lowered further when samples disagree.
- **Depth statistics** (min, max, mean, median, std, p5, p95), distance to the camera (top face), height above the belt plane, position on the belt (mm, plane coordinates whose origin is the point on the belt directly below the camera), and the 3D oriented bounding box corners.
- Lens distortion is not applied; the coefficients are recorded. Undistort if validation shows errors growing toward the image edges.

## 5. Colour and appearance

These are computed on the eroded object mask:

- mean, median and std RGB; mean HSV; H18/S8/V8 and RGB16 histograms
- k-means (k = 3) dominant colours with fractions and names
- named-colour fractions (black, white, gray, brown, red, orange, yellow, green, cyan, blue, purple, pink)
- texture: Laplacian variance, Canny edge density, gray std
- specular fraction (near-saturated highlights)

`packaging_class` is one of `brown_cardboard`, `white`, `black`, `colored`, `printed` or `transparent_or_reflective` (the last when depth coverage is below 70% or the specular fraction is high). It is a heuristic for filtering the dataset, not a label.

## 6. Data format

See the README for the folder tree. Key points:

- RGB-only storage is the default: the depth stream remains available to the detector, but `depth_every_n: 0`, `save_depth_video: false`, and `save_object_depth: false` suppress depth files and depth-derived object artifacts on disk. Set `save_object_depth: true` and a positive `depth_every_n` only when those outputs are needed.
- When enabled, raw depth is stored as uint16 mm PNG (lossless), and object keyframes also as `.npy`. A test checks that PNG and NPY are bit-identical.
- `frames.csv` links each video frame to its colour/depth device timestamps, sync delta, host time and (if saved) depth file.
- The event `metadata.json` contains:
  - camera info and intrinsics
  - resolutions, FPS and depth units
  - the calibration snapshot (plane, camera height, tilt, ROI)
  - the settings in force
  - recording duration and codec
  - data quality: camera-dropped frames, rejected sync pairs, writer drops, frames not analysed, max sync delta, write errors
- The object `metadata.json` holds everything listed in the spec (§9). `Analysis/object_metadata.json` keeps every per-frame sample.
- Label map `depth_mask.png`: 0 = belt/background, 1 = this object, 2 = other objects, 3 = invalid depth.
- `data/state/ids.json` stores monotonic event/object counters; `overrides.json` stores dashboard setting overrides. `data/calibration/` stores ROI/background/plane calibration; `data/logs/` stores rolling logs; `data/exports/` stores generated dataset indexes.

## 7. Performance (measured, `tools/benchmark.py`)

The test machine is a 32-thread AMD desktop. The run used 1280×720@30 with continuous recording, the writer's worst case.

| Metric | Value |
|---|---|
| Capture / processing FPS | 30.0 / 29.9 |
| Processing time per frame | 3.2 ms |
| Capture→processed latency | 3.6 ms |
| Writer dropped frames | 0 (peak queue 90) |
| CPU | ~3.2 cores while recording (mostly PNG + video encoding); near idle when the belt is empty |
| Memory | ~0.4 GB pipeline (3 s pre-buffer ≈ 0.4 GB at 720p), excluding the benchmark's pre-rendered frames |
| Disk | 32 MB per recorded second |
| GPU | not used |

Re-run on the site PC (`--source ae400`), because a 4-core office PC will be tighter. If writer drops appear:
- use `depth_every_n: 2`
- or use 640×480
- or use a faster SSD

## 8. Known limitations

- Boxes **touching each other** form one blob, so they are measured as one object. Depth alone cannot separate them. A segmentation model trained on this dataset is the intended fix.
- **Transparent bags** often return little depth. They are detected by their depth-valid parts; `holes_as_foreground: true` improves recall but raises false triggers. Their L/W/H is low-confidence by design.
- The **video codec** is selected from `recording.video_codecs` in order (`mp4v`, then `avc1` in the supplied profiles). Windows setup tests that at least one configured codec can encode and decode a temporary MP4; each event records the selected codec in `metadata.json`, and recording fails explicitly if no writer can open. The video is lossy; RGB object snapshots are lossless PNGs.
- In simulation, L/W show a ~−5 mm bias from edge erosion. On site, use `calibrate.py report` to tune `edge_erode_px` against the real camera's edge artefacts.
