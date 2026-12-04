# Conveyor Recorder: event-triggered capture (LIPSedge AE400)

The app opens the live dashboard with the capture day disarmed. The operator chooses **Automatic** or
**Manual** and clicks **Start day**. The current RGB-only storage profile keeps the depth stream active
internally for foreground detection, but does not write depth frames to disk.

In Automatic mode, a sufficiently large foreground region inside the configured ROI starts recording after
the configured consecutive-frame confirmation. This is object-presence detection, not a box classifier: any
raised object can trigger it. The event stops after the ROI has had no foreground for `post_trigger_s`
(30 seconds by default). A stationary object remains foreground, so it does not stop merely because its
pixels stopped changing.

Manual mode starts recording continuously and keeps recording until **Stop day**. The day can be stopped in
either mode. Long runs are split into one-hour event files and continue automatically while the day remains
active.

In the RGB-only profile, each confirmed foreground track gets one full-frame RGB snapshot and candidate pixel
bounding-box metadata. Extra analysis keyframes are disabled. These candidate boxes are not verified
training labels. Everything runs on CPU.

- Technical details (camera capabilities, algorithms, data format): [docs/TECHNICAL.md](docs/TECHNICAL.md)
- Test plan and on-site validation: [docs/TESTING.md](docs/TESTING.md)

## Install (Windows 10/11, 64-bit Python 3.13)

1. Install Git and 64-bit Python 3.13 on the Windows PC. During Python setup, include the Python Launcher
   (`py`). Then open PowerShell and clone the project:

   ```powershell
   cd $HOME\Projects
   git clone https://github.com/omukesh/LIPS_conveyor_data_capture.git
   cd LIPS_conveyor_data_capture
   ```

2. Install/extract the licensed **LIPSedge AE400/AE450 Camera SDK** on the Windows PC. The vendor SDK and DLLs are
   not included in this project; do not copy or redistribute them unless the SDK license permits it.
3. From PowerShell in the cloned project folder, run this single setup script:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\setup_windows.ps1
   ```

   The setup requires Python 3.13 and creates `.venv` inside this project, installs CPU-only PyTorch and
   `requirements.txt`, searches the SDK folder for `realsense2.dll`, and creates `config/site.yaml`. The
   default search root is the AE450 SDK folder configured on the target PC; accept it or enter another SDK
   root when prompted. The script stores the DLL's containing folder in the
   config. The project keeps the Python environment and default output folders under the project root; the
   SDK itself remains in its licensed installation location.
4. Give the Ethernet adapter an address on the camera subnet, e.g. `192.168.0.50/24`. If Wi-Fi uses the
   same subnet, configure a host route so camera traffic uses Ethernet. Check `ping 192.168.0.100`.
5. Setup installs both Windows desktop shortcuts (**Conveyor Recorder** and **Stop Conveyor Recorder**).
   Rerun `powershell -ExecutionPolicy Bypass -File tools\install_windows_desktop_shortcut.ps1` if you need to
   recreate them, then launch `run_windows.bat` or the Start shortcut.
5. To probe the camera, verify codecs, or run tests, use the project environment:

   ```powershell
   .\.venv\Scripts\python.exe tools\probe_camera.py --config config\site.yaml
   .\.venv\Scripts\python.exe tools\check_video_codecs.py --config config\site.yaml
   .\.venv\Scripts\python.exe -m pytest -q
   ```

The configured camera mode is 848×480 at 30 FPS. Use `tools/probe_camera.py` to check the modes actually
offered by the connected camera before changing resolution.

No camera yet? Everything below also works with `--source sim` (synthetic belt and boxes). Simulator data goes to `*_sim` folders, never into the real dataset.

## Set up on site (once, and after any camera move)

On Windows, keep the generated `config/site.yaml` (it contains the SDK path) and run:

```powershell
.\.venv\Scripts\python.exe tools\calibrate.py roi --config config\site.yaml
.\.venv\Scripts\python.exe tools\calibrate.py background --config config\site.yaml
.\.venv\Scripts\python.exe tools\calibrate.py validate --length 300 --width 200 --height 150 --label "ref box 1"
.\.venv\Scripts\python.exe tools\calibrate.py report
```

On Ubuntu, first copy `config/ubuntu.yaml.example` to the ignored, local `config/ubuntu.yaml` and set
`camera.realsense_bin` to the folder containing `librealsense2.so`. Then run the same `tools/calibrate.py`
commands with the interpreter selected by `tools/run_ubuntu.sh` and `config/ubuntu.yaml`.

Calibration lives in `calibration/` (`calibration.json`, `background_depth.png`, `validation.csv`). Recalibrating never needs a code change. If the camera has moved, the system detects that the stored background no longer matches the scene, relearns it and shows a warning.

## Run

```bash
python run.py --config config/site.yaml          # AE400 + dashboard at http://127.0.0.1:8080
python run.py --source sim --scenario mixed       # demo without hardware
python run.py --source replay --replay Recording/2026-11-19/Event_000001_...   # re-run on recorded data
```

On Ubuntu, keep using the existing Python 3.10 environment. Use `./tools/run_ubuntu.sh` or install the desktop
Start and Stop icons with `./tools/install_ubuntu_desktop_launcher.sh`. The Start launcher detects an existing
dashboard on port 8080 and will open it instead of starting another camera process. The launcher selects
`~/PycharmProjects/focus_algos/cv_venv/bin/python` when present, opens the dashboard, and keeps the app
attached to a terminal. Set `CONVEYOR_PYTHON` to override the interpreter.

On Windows, run `run_windows.bat` or the **Conveyor Recorder** desktop shortcut. The launcher checks that an
already-running dashboard advertises both Automatic and Manual before reusing it; if it finds an older
instance, stop that instance from its original terminal with Ctrl+C, then relaunch. The mode selector and
Start/Stop Day controls appear at the top of the dashboard's Controls panel. The shortcut installer also
creates **Stop Conveyor Recorder**, which requests a graceful shutdown from the local dashboard. It requires the project `.venv` and
`config/site.yaml` created by `tools/setup_windows.ps1`; it does not fall back to a global Python install.
The dashboard's **Stop day** ends capture but leaves the app available. **Stop application** closes the
active event, releases the camera through normal cleanup, and exits. This works from the same dashboard on
Windows and Ubuntu; Ctrl+C in the launcher terminal is also handled as a graceful shutdown.

Use the dashboard buttons to start the day in Automatic or Manual mode and to stop the day. **Automatic**
uses ROI foreground presence, not the box-segmentation model. **Manual** records continuously until stopped.
The dashboard remains available when the day is stopped, so the operator can review the live camera and
status before starting.

The Windows example and Ubuntu config both set `detection.box_model: ""`. Therefore **neither OS currently
uses the box-segmentation model**: Automatic is depth-foreground presence inside the ROI, not verified
box-only capture. Non-box foreground can trigger it, so saved crops are candidate images rather than
validated box labels.

Enabling `detection.box_model` loads the configured OpenVINO/YOLO model on CPU, but it does not currently
provide a depth-only fallback: each trigger candidate must pass both the model and depth-blob match. This
can reduce false positives but makes model false negatives suppress triggers. Improving recall requires
representative images from this camera and its actual viewing angle, followed by validation. A depth-OR-model
fallback would increase recall but could also record non-box objects; it is a separate behavior choice and
is not enabled by these profiles. Model files are not included by the Windows setup script.

Event video tries the OpenCV `mp4v` writer first, then `avc1`; startup of each writer is checked and the
recorder reports an error if neither codec opens. Windows setup runs `tools/check_video_codecs.py`, which
encodes and decodes a temporary MP4 with at least one configured codec before declaring setup complete.
For `avc1`, OpenCV's FFmpeg backend uses Cisco's OpenH264 encoder: setup downloads
`openh264-2.7.0-win64.dll` from Cisco, checks its Cisco code signature, and installs it in `.venv\Scripts`
(the `conveyor` package puts that folder on `PATH`). Without it, OpenCV logs "Failed to load OpenH264 library"
and falls back to Media Foundation. If `opencv-python` is upgraded and asks for a different DLL version,
update `$openh264Version` in `tools/setup_windows.ps1`, delete the old DLL, and rerun setup.
The selected codec is saved in each event's metadata. The order favors timely recording over the slower
Windows Media Foundation `avc1` writer. Actual playback support depends on the Windows player and codecs
installed on that PC, so verify a short test recording on the target machine.

The capture prerequisites and trigger policy are:

1. Camera RGB/depth frames must be arriving and pass the configured synchronization tolerance.
2. The app must finish learning a depth background from an empty scene. Only depth pixels inside the ROI
   are learned; it takes 31 samples, one every 3 frames (about 3 seconds at 30 FPS). Stop the capture day,
   clear the ROI, and choose **Relearn background (empty belt)** if the scene baseline needs refreshing.
   Learning frames are discarded from the pre-trigger buffer and do not produce event video or object crops.
3. Use the drawn ROI (saved in calibration data) or the full image if no ROI has been set. The ROI outline
   is only a dashboard overlay; it is not burned into recorded RGB video.
4. Automatic mode requires a connected depth foreground component of at least
   `detection.min_area_px`, inside the ROI, present for `detection.trigger_frames` consecutive processed
   frames. The box model and rectangularity/side-shape gate are disabled in the default configuration.
5. Storage must be allowed: at least `storage.min_free_gb` free (20 GB by default), unless storage policy
   is changed.

Automatic creates one continuous event video when a confirmed depth-foreground track appears; it does not
create a separate video for each box. The event stays open until the ROI has had no tracked foreground for
`post_trigger_s`. Each confirmed foreground track gets one full-frame RGB snapshot named with mode and timestamp in
its object `RGB/` folder, in both Automatic and Manual modes. The snapshot uses the same depth-foreground
gate as the trigger: `min_height_mm` (15 mm above the learned background), `min_area_px` (650 full-resolution
pixels), and `trigger_frames` (3). In the current RGB-only profiles, no additional per-object RGB analysis
keyframes are written. With the box model disabled, these are foreground candidates, not verified semantic
box detections. In Automatic mode the dashboard stays green
and shows **ONLINE · AUTO** while armed; the recording indicator is not shown for Automatic, including
during an event. The status text distinguishes monitoring from active event capture.

Automatic events stop after there are no tracked foreground objects for `recording.post_trigger_s`
(30 seconds by default). Stop Day closes the current event immediately. Other stop reasons are camera loss,
low storage, process shutdown, or the one-hour `max_event_s` segment limit. Manual mode ignores object
presence and only stops on Stop Day, camera loss, low storage or shutdown; at the one-hour segment limit it
starts the next event while the day remains active.

From the dashboard you can also:

- see live RGB, depth and mask with tracked boxes and live dimensions
- check status: camera, FPS, latency, drops and disk usage
- draw the ROI and set trigger sensitivity and pre/post durations
- relearn the background
- export a dataset index (CSV, optionally zipped)

Settings changed in the dashboard are saved to `state/overrides.json`. The dashboard has no login, so keep `dashboard.host` at `127.0.0.1` unless the network is trusted.

To run it as a service, start `python run.py --config config/site.yaml` with Task Scheduler ("At startup", "restart on failure") or NSSM. Camera reconnects are handled inside the process. If the process is ever killed mid-recording, that event is labelled `interrupted` on the next start.

## Output

```
Recording/2026-11-19/Automatic_Event_000042_20261119T101500/
├── metadata.json            event, camera intrinsics, calibration, settings, data quality
├── RGB/video.mp4            pre-trigger → post-trigger, every frame
├── RGB/frames.csv           frame timestamps, sync delta and optional depth-file path
└── Objects/Object_000101/
    ├── metadata.json        ID, time, candidate pixel bbox and RGB capture metadata
    ├── RGB/                 one full-frame mode_timestamp_frame.png snapshot per confirmed track
```

**What is stored under `data/` on the Ubuntu config:**

- `data/Recording/<date>/<Automatic|Manual>_Event_*/`: original RGB MP4, frame/timestamp CSV, event
  metadata, and one full-frame RGB snapshot per confirmed object. This uses more per-object image storage than
  a crop. Extra analysis keyframes remain disabled by `save_object_rgb_keyframes: false`. New snapshots are prefixed with the
  capture mode and timestamp; older `Event_*` folders remain supported. Old events made before the RGB-only
  setting may also contain raw depth PNGs, a depth preview, annotated duplicate video, masks, point clouds,
  and measurement outputs.
- `data/state/ids.json`: event/object ID counters; `overrides.json`: dashboard settings such as the chosen
  mode and delay.
- `data/calibration/calibration.json`: saved ROI and any camera/background calibration values.
- `data/logs/conveyor.log`: app startup, camera, trigger, stop and writer logs.
- `data/exports/`: exported CSV indexes (and optional zip files).

**RGB-only output is the default:** `depth_every_n: 0`, `save_depth_video: false`, `save_object_depth: false`,
`save_bbox_video: false`. Depth is still required by the current foreground detector and stays in memory;
these settings only prevent depth-derived files from being written. Per-object RGB snapshots remain. For 2D
model training, use RGB images plus reviewed, correct bounding-box annotations. `bbox_px` is a candidate
label only. For 3D grasp positioning, depth and camera-to-robot calibration may be needed later; enable
depth outputs only when that work is in scope.

The original RGB video remains continuous for every event; idle belt time creates no event files in
Automatic mode. Reduce resolution/FPS or use shorter events to reduce RGB storage further. Use
`storage.retention_days` / `max_storage_gb` with `delete_oldest_when_full` to cap accumulated data.
Recording pauses by itself when free space drops below `min_free_gb`.

## Tests and tools

```bash
python -m pytest                       # 20 tests on synthetic scenes (~3 min)
python tools/benchmark.py              # real-time 1280x720 benchmark -> docs/benchmark.json
python tools/soak_test.py --hours 24   # stability test (sim or --source ae400)
```

## Layout

| Path | Purpose |
|---|---|
| `conveyor/camera.py` | AE400 (OpenNI2), simulator and replay sources |
| `conveyor/detection.py` | background depth model, segmentation, tracker |
| `conveyor/analysis.py` | full-res mask, L/W/H, depth stats, colour/appearance |
| `conveyor/pipeline.py` | threads, trigger state machine, per-object aggregation |
| `conveyor/recorder.py` | writer thread, per-object dataset output |
| `conveyor/storage.py` | IDs, retention, disk checks, export |
| `conveyor/dashboard.py` | web UI |
| `conveyor/geometry.py` | deprojection, RANSAC belt plane, PLY |
| `conveyor/sim.py` | synthetic scenes used by the tests and the demo |
| `tools/` | probe, calibration, benchmark, soak test |
