# Test plan

## Automated (synthetic scenes, `python -m pytest`)

The simulator ray-casts a 12°-tilted camera 1000 mm above a belt with a raised white side rail, like the site. It adds AE400-like depth noise, random holes and a 9 ms colour/depth skew. Box dimensions are known exactly.

| Spec test | Automated test | Pass criterion |
|---|---|---|
| 1 Empty belt | `test_empty_belt_never_records` | 0 events (rail in view, outside ROI) |
| 2–4 Small / medium / large | `test_box_triggers_and_is_measured[small,medium,large]` | 1 event, 1 object; L/W ±10 mm, H ±6 mm; pre-trigger = 3 s |
| 5 Consecutive boxes | `test_consecutive_boxes_get_separate_ids` | 2 objects, distinct IDs, heights correct |
| 6 Box stops | `test_stopped_box_is_recorded_once`, `..._past_max_duration_not_duplicated` | recorded once, also when parked longer than `max_event_s` |
| 7 Slow box | `test_slow_box` | 1 object, dims within tolerance |
| 8 Normal speed | the small/medium/large tests (300 mm/s) | as above |
| 9 Colours | `test_colors` | brown_cardboard / white / black / colored |
| 10 Heights | small/medium/large (80/180/300 mm) | H ±6 mm |
| 11 Partial occlusion | `test_partially_outside_roi_is_flagged` | `fully_visible = false`, confidence < 0.5 |
| 12 Reflective / printed | `test_reflective_printed_box` | one object (tape does not split it), dims ±15 mm, flagged |
| 13 Disconnect | `test_camera_disconnect_recovers` | 2 simulated drops → 2 reconnects, recording continues, 0 processing errors |
| 14 24 h | `tools/soak_test.py --hours 24` | 0 processing errors, RSS growth < 20% |
| Data format | `test_dataset_files_and_raw_depth`, `test_replay_of_recorded_event` | uint16 depth, PNG == NPY, video frames == CSV rows == depth files, recorded event replays |

Unit tests cover the belt-plane fit (recovers 1100 mm / 15°), ID persistence, retention (deletes only when enabled), export, PLY and interrupted-event recovery.
Capture-mode tests also check disarmed startup, Manual continuous capture, mode-labelled RGB crops,
ROI-only background learning/adaptation, relearning guards, and that background-learning frames are excluded
from the pre-trigger ring. Automatic dashboard mode stays green/online and suppresses the red REC badge.
RGB-only output is checked for absence of depth, masks, point clouds, and annotated-video artifacts.

## On site with the AE400 (required before trusting the data)

Synthetic tests do not prove real-camera accuracy. Repeat the procedure below with the camera in its final mount.

1. `python tools/probe_camera.py` and keep `docs/camera_probe.json`. Confirm the mode, `intrinsics.source = lips_properties` and the depth range.
2. Calibrate: `calibrate.py roi`, then `calibrate.py background` with the belt empty. Expect plane inliers > 80% and valid depth in ROI > 90%.
3. **Accuracy:** for each of the 50–100 hand-measured reference boxes, run `calibrate.py validate --length .. --width .. --height .. --label ..`, then `calibrate.py report`. Target: |error| ≤ 10 mm (±5 mm stretch). If L/W show a constant bias, adjust `measurement.edge_erode_px` and re-run.
4. **Trigger accuracy:** run `run.py` for one shift. Count the real boxes (manually or from the WMS) and compare with the number of saved objects.
   - missed detections = boxes − true objects
   - false triggers = events with no real object (check `Masks/overlay.png`)
   - Tune `min_height_mm`, `min_area_px` and `trigger_frames` from the dashboard.
5. Run spec tests 1–12 physically: an empty belt for 30 min, then each box type, two boxes back to back, stopping the belt with a box under the camera, slow and normal speed, brown/white/black/printed/taped/polybag items, and a box half outside the ROI.
6. **Disconnect:** unplug the PoE cable for 10 s during a recording and plug it back in. Expect reconnect within about 30 s, the event closed as `camera_lost`, and the next box recorded normally.
7. **Synchronisation:** check `max_sync_delta_ms` (< 33 ms) and `sync_rejected_pairs` in event metadata. Wave a hand quickly and compare the RGB and depth keyframes.
8. Run `tools/benchmark.py --source ae400` on the site PC, then `tools/soak_test.py --source ae400 --hours 24`.

Record the results (counts, errors, benchmark JSON, soak CSV) with the dataset hand-off.
