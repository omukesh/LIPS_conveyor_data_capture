"""End-to-end and unit tests on synthetic RGB-D scenes with known box dimensions.

Covers the spec's test plan items that can be simulated (1-12, 13 via simulated disconnect); item 14
(24 h) is tools/soak_test.py, and everything must still be repeated with the real camera (docs/TESTING.md).
"""
import json
import re
import time
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

from conveyor import sim
from conveyor.camera import ReplayCamera, SimCamera
from conveyor.config import load_config
from conveyor.detection import BackgroundModel
from conveyor.geometry import fit_plane, depth_to_points, tilt_deg, write_ply
from conveyor.pipeline import Pipeline
from conveyor.storage import Housekeeper, IdAllocator, event_dirs, export_dataset

W, H = 640, 360


@pytest.fixture
def cfg(tmp_path):
    c = load_config(use_overrides=False)
    c["camera"].update(source="sim", width=W, height=H, reconnect_initial_s=0.05, reconnect_max_s=0.1)
    c["storage"].update(output_root=str(tmp_path / "rec"), state_dir=str(tmp_path / "state"),
                        calibration_dir=str(tmp_path / "cal"), export_dir=str(tmp_path / "exp"), min_free_gb=0)
    c["roi"]["polygon"] = sim.make_scenario("empty", W, H).roi_polygon()
    c["recording"]["video_codecs"] = ["mp4v"]
    c["recording"].update(post_trigger_s=2.0, max_event_s=120)  # short synthetic runs, not 5-min sessions
    c["recording"].update(depth_every_n=1, save_bbox_video=True, save_depth_video=True, save_object_depth=True)
    c["recording"]["save_object_rgb_keyframes"] = True
    c["recording"]["start_day_on_launch"] = True
    c["detection"]["box_model"] = ""  # synthetic boxes: test the depth path on its own
    c["detection"]["max_process_fps"] = 0  # non-realtime tests must not sleep 100 ms per frame
    return c


def run(cfg, scenario=None, scene=None):
    cam = SimCamera(cfg, scenario=scenario, realtime=False, loop=False, scene=scene)
    p = Pipeline(cfg, cam)
    p.run_offline()
    p.recorder.close()
    root = Path(cfg["storage"]["output_root"])
    events = [json.loads((e / "metadata.json").read_text()) for e in event_dirs(root)]
    objs = [json.loads(m.read_text()) for m in sorted(root.glob("*/*Event_*/Objects/*/metadata.json"))]
    return p, events, objs


def dims(o):
    d = o["dimensions"]
    return d["length_mm"], d["width_mm"], d["height_mm"]


def test_empty_belt_never_records(cfg):  # test 1 (rail in view, outside ROI)
    p, events, objs = run(cfg, "empty")
    assert events == [] and objs == []
    assert p.stats["state"] == "monitoring"


def test_background_learning_and_adaptation_are_limited_to_roi():
    depth = np.full((12, 12), 1000, np.uint16)
    roi = np.zeros(depth.shape, bool)
    roi[3:9, 3:9] = True
    bg = BackgroundModel()
    bg.learn([depth, depth], roi)
    assert np.all(bg.bg[~roi] == 0)
    bg.update(depth, np.zeros(depth.shape, bool), 0.5, roi)
    assert np.all(bg.bg[~roi] == 0)
    assert np.all(bg.bg[roi] == 1000)


def test_learning_frames_are_removed_from_pretrigger_buffer(cfg):
    cam = SimCamera(cfg, scenario="empty", realtime=False, loop=False)
    p = Pipeline(cfg, cam)
    cam.open()
    p._on_open()
    try:
        for _ in range(120):
            f = cam.read()
            p._on_frame(f)
            p.process(f)
            if p.bg.bg is not None:
                break
    finally:
        cam.close()
        p.recorder.close()
    assert p.bg.bg is not None
    assert not p.ring


def test_background_relearning_requires_day_stopped(cfg):
    p = Pipeline(cfg, SimCamera(cfg, scenario="empty", realtime=False, loop=False))
    from conveyor.dashboard import create_app

    client = create_app(p).test_client()
    p.start_day("automatic")
    rejected = client.post("/api/control", json={"relearn_background": True})
    assert rejected.status_code == 400
    assert "stop the capture day" in rejected.json["error"]
    p.stop_day()
    accepted = client.post("/api/control", json={"relearn_background": True})
    assert accepted.status_code == 200
    assert "learning frames are not recorded" in accepted.json["message"]
    assert p.bg.bg is None
    assert p.stats["state"] == "learning background"
    page = client.get("/").get_data(as_text=True)
    assert "ONLINE · AUTO · EVENT" in page
    assert "automatic monitoring" in page
    p.recorder.close()


def test_auto_event_preview_has_no_red_rec_badge():
    from conveyor.dashboard import render
    from conveyor.camera import Frame

    color = np.zeros((360, 640, 3), np.uint8)
    frame = Frame(color, np.ones((360, 640), np.uint16), 1, 1, 1, time.time(), time.monotonic_ns())
    view = (frame, np.zeros((360, 640), bool), [])
    auto = SimpleNamespace(_view=view, latest=frame, roi_poly=[], dets=[], event={"id": 1},
                           recording_mode="automatic", stats={"state": "recording"})
    manual = SimpleNamespace(_view=view, latest=frame, roi_poly=[], dets=[], event={"id": 1},
                             recording_mode="manual", stats={"state": "recording"})
    auto_preview = render(auto, "rgb")
    manual_preview = render(manual, "rgb")
    assert tuple(auto_preview[20, 620]) != (0, 0, 255)
    assert tuple(manual_preview[20, 620]) == (0, 0, 255)


def test_day_starts_disarmed_and_manual_mode_can_be_selected(cfg):
    from conveyor.dashboard import create_app

    cfg["recording"]["start_day_on_launch"] = False
    p = Pipeline(cfg, SimCamera(cfg, scenario="empty", realtime=False, loop=False))
    assert not p.day_active
    client = create_app(p).test_client()
    status = client.get("/api/status").json
    assert status["supported_modes"] == ["automatic", "manual"]
    page = client.get("/").get_data(as_text=True)
    assert 'id="mode"' in page
    assert 'value="automatic"' in page
    assert 'value="manual"' in page
    assert page.index('id="mode"') < page.index('id="tbl"')
    started = client.post("/api/control", json={"start_day": "manual"})
    assert started.status_code == 200
    assert p.day_active and p.recording_mode == "manual" and not p.auto_record
    stopped = client.post("/api/control", json={"stop_day": True})
    assert stopped.status_code == 200
    assert not p.day_active
    assert client.post("/api/control", json={"start_day": "invalid"}).status_code == 400
    p.recorder.close()


def test_dashboard_stop_application_requests_graceful_shutdown(cfg):
    from conveyor.dashboard import create_app

    p = Pipeline(cfg, SimCamera(cfg, scenario="empty", realtime=False, loop=False))
    client = create_app(p).test_client()
    response = client.post("/api/control", json={"shutdown_application": True})
    assert response.status_code == 200
    assert response.json["message"] == "Application is shutting down safely"
    assert p.shutdown_requested.is_set()
    assert "Stop application" in client.get("/").get_data(as_text=True)
    p.recorder.close()


def test_manual_mode_records_empty_scene_until_end_of_stream(cfg):
    cfg["recording"]["start_day_on_launch"] = False
    p = Pipeline(cfg, SimCamera(cfg, scenario="empty", realtime=False, loop=False))
    p.start_day("manual")
    p.run_offline()
    p.recorder.close()
    events = [json.loads((e / "metadata.json").read_text())
              for e in event_dirs(Path(cfg["storage"]["output_root"]))]
    assert len(events) == 1
    assert events[0]["end_reason"] == "end_of_stream"
    assert events[0]["recording"]["frames"] > 0


@pytest.mark.parametrize("name,size", [("small", (150, 100, 80)), ("medium", (300, 220, 180)),
                                       ("large", (500, 380, 300))])
def test_box_triggers_and_is_measured(cfg, name, size):  # tests 2-4, 8, 10
    scene = sim.make_scenario(name, W, H)
    scene.boxes[0].t_enter = 6
    scene.duration += 4
    p, events, objs = run(cfg, scene=scene)
    assert len(events) == 1 and len(objs) == 1
    L, Wd, Ht = dims(objs[0])
    assert abs(L - size[0]) <= 10 and abs(Wd - size[1]) <= 10 and abs(Ht - size[2]) <= 6, (L, Wd, Ht)
    assert objs[0]["dimensions"]["fully_visible"] and objs[0]["dimensions"]["confidence"] > 0.5
    ev = events[0]
    assert ev["end_reason"] == "idle"
    # pre-trigger buffer captured: recording starts ~pre_trigger_s before the trigger
    assert ev["trigger_time"] - ev["recording"]["start_time"] == pytest.approx(cfg["recording"]["pre_trigger_s"], abs=0.1)


def test_dataset_files_and_raw_depth(cfg):
    run(cfg, "medium")
    root = Path(cfg["storage"]["output_root"])
    ev = event_dirs(root)[0]
    assert (ev / "RGB" / "video.mp4").stat().st_size > 0
    depth = cv2.imread(str(next((ev / "Depth").glob("*.png"))), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and 800 < np.median(depth[depth > 0]) < 1300
    n_rows = len((ev / "RGB" / "frames.csv").read_text().splitlines()) - 1
    assert n_rows == len(list((ev / "Depth").glob("*.png")))
    for v in ("RGB/video.mp4", "RGB/video_bbox.mp4", "Depth/depth_video.mp4"):
        assert int(cv2.VideoCapture(str(ev / v)).get(cv2.CAP_PROP_FRAME_COUNT)) == n_rows, v
    plain, boxed = cv2.VideoCapture(str(ev / "RGB" / "video.mp4")), cv2.VideoCapture(str(ev / "RGB" / "video_bbox.mp4"))
    diffs = [cv2.absdiff(plain.read()[1], boxed.read()[1]).max() for _ in range(n_rows)]
    assert diffs[0] < 60 and max(diffs) > 150  # pre-trigger frame has no box; a box is drawn later
    obj = next((ev / "Objects").iterdir())
    for f in ("Masks/object_mask.png", "Masks/depth_mask.png", "Masks/rgb_mask.png", "Masks/overlay.png",
              "PointCloud/object.ply", "Analysis/object_metadata.json", "Analysis/height_map_mm.npy", "metadata.json"):
        assert (obj / f).exists(), f
    names = {p.name.split("_f")[0] for p in (obj / "RGB").glob("*.png")}
    assert {"entry", "exit", "best"} <= names
    npy = next((obj / "Depth").glob("best_*.npy"))
    assert np.array_equal(np.load(npy), cv2.imread(str(npy.with_suffix(".png")), cv2.IMREAD_UNCHANGED))  # lossless
    labels = cv2.imread(str(obj / "Masks" / "depth_mask.png"), cv2.IMREAD_UNCHANGED)
    assert set(np.unique(labels)) <= {0, 1, 2, 3} and (labels == 1).sum() > 1000
    ply = (obj / "PointCloud" / "object.ply").read_bytes()
    assert ply.startswith(b"ply\nformat binary_little_endian")


def test_rgb_only_capture_does_not_write_depth_artifacts(cfg):
    cfg["recording"].update(depth_every_n=0, save_bbox_video=False, save_depth_video=False,
                            save_object_depth=False, save_object_rgb_keyframes=False)
    run(cfg, "medium")
    ev = event_dirs(Path(cfg["storage"]["output_root"]))[0]
    assert ev.name.startswith("Automatic_Event_")
    assert json.loads((ev / "metadata.json").read_text())["capture_mode"] == "automatic"
    assert (ev / "RGB" / "video.mp4").stat().st_size > 0
    assert not (ev / "RGB" / "video_bbox.mp4").exists()
    assert not (ev / "Depth").exists()
    assert not list((ev / "RGB").glob("*.png"))
    assert all(not row.split(",")[6] for row in (ev / "RGB" / "frames.csv").read_text().splitlines()[1:])
    obj = next((ev / "Objects").iterdir())
    assert len(list((obj / "RGB").glob("*.png"))) == 1
    assert not any((obj / name).exists() for name in ("Depth", "Masks", "PointCloud", "Analysis"))
    meta = json.loads((obj / "metadata.json").read_text())
    assert meta["capture_mode"] == "automatic"
    assert meta["output_profile"] == "rgb_only"
    assert meta["note"] == "RGB-only profile; one full-frame snapshot saved"
    assert not ({"dimensions", "depth_mm", "mask", "data_quality"} & meta.keys())
    assert meta["rgb_snapshot"].startswith("RGB/")
    snapshots = list((obj / "RGB").glob("Automatic_*.png"))
    assert len(snapshots) == 1
    assert re.fullmatch(r"Automatic_\d{8}T\d{6}_\d{6}_f\d{7}", snapshots[0].stem)
    snapshot = cv2.imread(str(snapshots[0]))
    assert snapshot is not None and snapshot.shape[:2] == (H, W)


def test_manual_detection_saves_mode_prefixed_rgb_snapshot(cfg):
    cfg["recording"]["start_day_on_launch"] = False
    p = Pipeline(cfg, SimCamera(cfg, scenario="medium", realtime=False, loop=False))
    p.start_day("manual")
    p.run_offline()
    p.recorder.close()
    root = Path(cfg["storage"]["output_root"])
    ev = event_dirs(root)[0]
    assert ev.name.startswith("Manual_Event_")
    assert json.loads((ev / "metadata.json").read_text())["capture_mode"] == "manual"
    obj_meta = json.loads(next(ev.glob("Objects/*/metadata.json")).read_text())
    assert obj_meta["capture_mode"] == "manual"
    assert obj_meta["rgb_snapshot"].startswith("RGB/")
    snapshots = list(ev.glob("Objects/*/RGB/Manual_*.png"))
    assert len(snapshots) == 1
    assert re.fullmatch(r"Manual_\d{8}T\d{6}_\d{6}_f\d{7}", snapshots[0].stem)


def test_rgb_snapshot_is_saved_when_depth_analysis_has_no_samples(cfg, monkeypatch):
    monkeypatch.setattr("conveyor.pipeline.A.measure", lambda *args, **kwargs: None)
    run(cfg, "medium")
    root = Path(cfg["storage"]["output_root"])
    ev = event_dirs(root)[0]
    obj_meta = json.loads(next(ev.glob("Objects/*/metadata.json")).read_text())
    assert obj_meta["saved"] is True
    assert obj_meta["note"] == "RGB snapshot only; no usable depth samples"
    assert len(list(ev.glob("Objects/*/RGB/Automatic_*.png"))) == 1


def test_consecutive_boxes_get_separate_ids(cfg):  # test 5
    p, events, objs = run(cfg, "consecutive")
    assert len(objs) == 2 and len({o["object_id"] for o in objs}) == 2
    assert sorted(round(o["dimensions"]["height_mm"]) for o in objs) == pytest.approx([120, 150], abs=6)


def test_stopped_box_is_recorded_once(cfg):  # test 6
    # box parks 4 s (> post_trigger_s 2 s): the stalemate closes the recording, moving off reopens one
    p, events, objs = run(cfg, "stopped")
    assert len(objs) == 1
    assert [e["end_reason"] for e in events] == ["idle", "idle"]


def test_stopped_box_past_max_duration_not_duplicated(cfg):
    cfg["recording"].update(max_event_s=1.5, post_trigger_s=10)  # long idle: only the split ends events
    p, events, objs = run(cfg, "stopped")
    assert len(objs) == 1 and len(events) >= 2
    assert all(e["end_reason"] == "max_duration" for e in events[:-1])
    assert len({o["event_id"] for o in objs}) == 1


def test_depth_activity_saves_clean_full_frame_snapshots(cfg):
    import cv2
    p, events, objs = run(cfg, "medium")
    ev = event_dirs(Path(cfg["storage"]["output_root"]))[0]
    snaps = sorted((ev / "Activity").glob("Activity_*.png"))
    assert snaps
    img = cv2.imread(str(snaps[0]))
    assert img.shape == (H, W, 3)  # full frame, not a crop
    roi = np.asarray(cfg["roi"]["polygon"], np.int32)
    edge = np.zeros((H, W), np.uint8)
    cv2.polylines(edge, [roi], True, 1, 2)
    assert not np.all(img[edge.astype(bool)] == (255, 200, 0), axis=-1).any()  # no ROI outline drawn


def test_automatic_start_day_records_at_once_and_stops_when_idle(cfg):
    cfg["recording"].update(start_day_on_launch=False, post_trigger_s=1.0)
    cam = SimCamera(cfg, scenario="empty", realtime=False, loop=False)
    p = Pipeline(cfg, cam)
    cam.open()
    p._on_open()
    states = []
    try:
        p.start_day("automatic")
        for _ in range(240):  # empty belt: nothing moves
            f = cam.read()
            p._on_frame(f)
            p.process(f)
            states.append(p.event is not None)
    finally:
        cam.close()
        p.recorder.close()
    evs = [json.loads((e / "metadata.json").read_text()) for e in event_dirs(Path(cfg["storage"]["output_root"]))]
    assert any(states) and not states[-1]  # recorded right after Start Day, then closed
    assert [e["end_reason"] for e in evs] == ["idle"]


def test_slow_box(cfg):  # test 7
    p, events, objs = run(cfg, "slow")
    assert len(objs) == 1
    L, Wd, Ht = dims(objs[0])
    assert abs(L - 300) <= 10 and abs(Wd - 200) <= 10 and abs(Ht - 150) <= 6


def test_colors(cfg):  # test 9
    p, events, objs = run(cfg, "colors")
    assert len(objs) == 4
    classes = [o["color"]["packaging_class"] for o in sorted(objs, key=lambda o: o["first_seen"])]
    assert classes == ["brown_cardboard", "white", "black", "colored"], classes
    assert objs[0]["color"]["dominant_color"] == "brown"


def test_reflective_printed_box(cfg):  # test 12
    p, events, objs = run(cfg, "reflective")
    assert len(objs) == 1
    L, Wd, Ht = dims(objs[0])
    assert abs(L - 320) <= 15 and abs(Wd - 240) <= 15 and abs(Ht - 160) <= 8
    assert objs[0]["color"]["packaging_class"] in ("transparent_or_reflective", "printed")
    assert objs[0]["data_quality"]["valid_depth_fraction"] < 0.95


def test_partially_outside_roi_is_flagged(cfg):  # test 11
    scene = sim.make_scenario("empty", W, H, boxes=[sim.SimBox((300, 220, 150), t_enter=1, y=-20)], duration=12)
    p, events, objs = run(cfg, scene=scene)
    assert len(objs) == 1
    assert objs[0]["dimensions"]["fully_visible"] is False and objs[0]["dimensions"]["confidence"] < 0.5


def test_camera_disconnect_recovers(cfg):  # test 13
    cam = SimCamera(cfg, scenario="medium", realtime=False, loop=False, fail_at=(50, 200))
    p = Pipeline(cfg, cam)
    p.start()
    end = time.time() + 120
    while p.stats["state"] != "source finished" and time.time() < end:
        time.sleep(0.1)
    p.stop()
    assert p.stats["reconnects"] == 2
    assert p.stats["events"] >= 1 and p.stats["processing_errors"] == 0


def test_replay_of_recorded_event(cfg, tmp_path):
    run(cfg, "medium")
    ev = event_dirs(Path(cfg["storage"]["output_root"]))[0]
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["storage"]["output_root"] = str(tmp_path / "rec2")
    cfg2["detection"].update(bg_learn_frames=15, bg_learn_stride=2)
    p = Pipeline(cfg2, ReplayCamera(cfg2, str(ev)))
    p.run_offline()
    p.recorder.close()
    assert p.stats["objects"] == 1


def test_belt_plane_fit_recovers_mount():
    sc = sim.SimScene(W, H, tilt_deg=15, cam_height=1100, boxes=[], rail=False)
    _, depth = sc.render(0)
    pts, _ = depth_to_points(depth, sc.intrinsics, stride=2)
    n, d, inl, rms = fit_plane(pts)
    assert d == pytest.approx(1100, abs=3) and tilt_deg(n) == pytest.approx(15, abs=0.3) and inl > 0.95


def test_ids_persist(tmp_path):
    a = IdAllocator(tmp_path / "ids.json")
    assert [a.next("object"), a.next("object")] == [1, 2]
    assert IdAllocator(tmp_path / "ids.json").next("object") == 3


def test_retention_only_deletes_when_enabled(tmp_path):
    for i in range(3):
        d = tmp_path / "2026-01-01" / f"Event_{i:06d}_x"
        d.mkdir(parents=True)
        (d / "f.bin").write_bytes(b"0" * 1000)
    base = {"retention_days": 0, "max_storage_gb": 0, "min_free_gb": 0, "delete_oldest_when_full": False}
    assert Housekeeper(tmp_path, base).check()["deleted"] == []
    st = Housekeeper(tmp_path, {**base, "max_storage_gb": 1.5e-6, "delete_oldest_when_full": True}).check()
    assert st["deleted"] == ["Event_000000_x", "Event_000001_x"] and st["n_events"] == 1


def test_export_index(cfg):
    run(cfg, "consecutive")
    out = export_dataset(Path(cfg["storage"]["output_root"]), Path(cfg["storage"]["export_dir"]))
    assert len(out.read_text().strip().splitlines()) == 3


def test_ply_roundtrip(tmp_path):
    xyz = np.random.rand(10, 3).astype(np.float32)
    write_ply(tmp_path / "a.ply", xyz, np.zeros((10, 3), np.uint8))
    data = (tmp_path / "a.ply").read_bytes()
    body = data[data.index(b"end_header\n") + 11:]
    assert len(body) == 10 * 15


def test_interrupted_event_is_marked(cfg):
    from conveyor.storage import mark_interrupted
    d = Path(cfg["storage"]["output_root"]) / "2026-01-01" / "Event_000007_x"
    (d / "RGB").mkdir(parents=True)
    assert mark_interrupted(Path(cfg["storage"]["output_root"])) == ["Event_000007_x"]
    assert json.loads((d / "metadata.json").read_text())["end_reason"] == "interrupted"


def test_model_gate_keeps_only_blobs_covering_a_model_box():
    from conveyor.detection import Blob, confirmed_by_model
    blob = lambda x, y, w, h: Blob((x, y, w, h), w * h, (x + w / 2, y + h / 2), None, None, False)
    held = blob(100, 100, 300, 200)      # box + hand: bigger than the model's box
    other = blob(600, 100, 100, 100)     # solid thing the model does not call a box
    dets = [((120, 110, 300, 290), None, 0.9),     # the box
            ((900, 500, 1000, 600), None, 0.9)]    # flat look-alike (floor tile): no depth blob there
    assert confirmed_by_model([held, other], dets, 0.6) == [held]
    assert confirmed_by_model([held], [], 0.6) == []


def test_box_model_finds_box_on_cpu():
    root = Path(__file__).resolve().parents[1]
    model, imgs = root / "models" / "box_seg_openvino_model", sorted((root / "datasets/box_seg/images/val").glob("*.jpg"))
    if not model.exists() or not imgs:
        pytest.skip("trained model / dataset not present (tools/train_box_model.py)")
    from conveyor.detection import BoxModel
    m = BoxModel(model, 0.5, 416)
    assert sum(len(m.detect(cv2.imread(str(p)))) > 0 for p in imgs[:10]) >= 9


def test_box3d_projection_round_trips_through_deproject():
    from conveyor.camera import Intrinsics
    from conveyor.geometry import deproject
    from conveyor.viz import project_points
    intr = Intrinsics(913.0, 913.0, 640.0, 360.0, 1280, 720)
    us, vs, z = np.array([100.0, 640.0, 1200.0]), np.array([50.0, 360.0, 700.0]), np.array([800.0, 1000.0, 1500.0])
    assert np.array_equal(project_points(deproject(us, vs, z, intr), intr), np.stack([us, vs], 1).astype(np.int32))
    assert project_points([[0, 0, -5]], intr) is None  # behind the camera


def test_frames_csv_timestamps_and_no_duplicates_across_split(cfg):
    import csv
    cfg["recording"].update(pre_trigger_s=2.0, post_trigger_s=0.5, max_event_s=2.0)
    scene = sim.make_scenario("empty", W, H, boxes=[
        sim.SimBox((280, 200, 140), t_enter=1.0),
        sim.SimBox((280, 200, 140), t_enter=8.0),
    ], duration=16)
    p, events, objs = run(cfg, scene=scene)
    assert len(events) >= 2
    seen_indices = []
    for ev in event_dirs(Path(cfg["storage"]["output_root"])):
        with open(ev / "RGB" / "frames.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert rows and {"wall_time_iso", "mono_ms", "dt_ms"} <= set(rows[0])
        monos = [float(r["mono_ms"]) for r in rows]
        assert monos[0] == pytest.approx(0.0, abs=1e-3)
        assert all(b > a for a, b in zip(monos, monos[1:]))
        assert all(float(r["dt_ms"]) >= 0 for r in rows)
        seen_indices.extend(int(r["frame_index"]) for r in rows)
    assert len(seen_indices) == len(set(seen_indices))


def test_depth_every_n_zero_writes_videos_only(cfg):
    cfg["recording"]["depth_every_n"] = 0
    p, events, objs = run(cfg, "medium")
    assert len(events) == 1
    ev = event_dirs(Path(cfg["storage"]["output_root"]))[0]
    assert (ev / "RGB" / "video.mp4").stat().st_size > 0
    assert list((ev / "Depth").glob("*.png")) == []


def test_low_storage_stops_active_event(cfg):
    cam = SimCamera(cfg, scenario="medium", realtime=False, loop=False)
    p = Pipeline(cfg, cam)
    p.cam.open()
    p._on_open()
    try:
        for i in range(180):
            f = p.cam.read()
            p._on_frame(f)
            if p.event is not None and i > 100:
                p.storage_ok = False
            p.process(f)
    finally:
        p.cam.close()
        p.recorder.close()
    evs = [json.loads((e / "metadata.json").read_text()) for e in event_dirs(Path(cfg["storage"]["output_root"]))]
    assert len(evs) == 1 and evs[0]["end_reason"] == "storage_low"
