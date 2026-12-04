"""Monitoring pipeline.

capture thread    camera.read() -> pre-trigger ring buffer (+ writer queue while recording); reconnects.
processing thread latest frame -> background subtraction -> blobs -> tracks -> trigger state machine
                  -> per-object full-resolution analysis. Skips frames if it falls behind; recording never does.
writer thread     (recorder.py) video + raw depth + object datasets.
housekeeping      disk space, retention, CPU/RAM stats.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from conveyor import analysis as A
from conveyor.camera import CameraError, EndOfStream, Frame
from conveyor.config import resolve, save_override
from conveyor.detection import (BackgroundModel, BoxModel, Tracker, confirmed_by_model, roi_edge, roi_mask,
                                segment)
from conveyor.geometry import depth_to_points, fit_plane, tilt_deg
from conveyor.recorder import (EventRecorder, rgb_snapshot_filename, save_activity_snapshot, save_object,
                               save_rgb_snapshot)
from conveyor.viz import project_points
from conveyor.storage import Housekeeper, IdAllocator, atomic_write_json, mark_interrupted

log = logging.getLogger(__name__)


def load_calibration(cdir: Path) -> dict:
    p = cdir / "calibration.json"
    calib = json.loads(p.read_text()) if p.exists() else {}
    bgp = cdir / "background_depth.png"
    if bgp.exists():
        calib["background"] = cv2.imread(str(bgp), cv2.IMREAD_UNCHANGED)
    return calib


def save_calibration(cdir: Path, calib: dict, background: np.ndarray | None = None) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cdir / "calibration.json", {k: v for k, v in calib.items() if k != "background"})
    if background is not None:
        cv2.imwrite(str(cdir / "background_depth.png"), np.round(background).astype(np.uint16))


class Pipeline:
    def __init__(self, cfg: dict, camera):
        self.cfg, self.cam = cfg, camera
        self.fps = cfg["camera"]["fps"]
        self.s = cfg["detection"]["downscale"]
        self.root = resolve(cfg["storage"]["output_root"])
        self.cdir = resolve(cfg["storage"]["calibration_dir"])
        self.ids = IdAllocator(resolve(cfg["storage"]["state_dir"]) / "ids.json")
        self.recorder = EventRecorder(cfg["recording"], self.fps)
        self.house = Housekeeper(self.root, cfg["storage"])
        self.calib = load_calibration(self.cdir)
        for name in mark_interrupted(self.root):
            log.warning("event %s was interrupted by a previous shutdown; marked", name)
        self.bg = BackgroundModel()
        self.plane = None
        self.intr = None
        self.roi_poly = cfg["roi"]["polygon"] or self.calib.get("roi") or []
        self._roi = None
        self._roi_full = None
        d = cfg["detection"]
        self.tracker = Tracker(d["trigger_frames"], d["exit_frames"], d["max_match_dist_px"])
        self.box_model = (BoxModel(resolve(d["box_model"]), d["box_model_conf"], d["box_model_imgsz"])
                          if d["box_model"] else None)
        self.dets: list = []  # latest model detections (dashboard + box video)
        if self.box_model:
            log.info("box model: %s (conf %.2f)", d["box_model"], d["box_model_conf"])

        self.cond = threading.Condition()
        self.ring: deque[tuple[int, Frame]] = deque(maxlen=max(1, int(cfg["recording"]["pre_trigger_s"] * self.fps)))
        self.latest: Frame | None = None
        self.seq = 0
        self._last_rec_seq = 0
        self._last_frame_mono: float | None = None
        self._learn_buf: list = []
        self.event: dict | None = None
        self.monitoring = True
        self.recording_mode = cfg["recording"].get("mode", "automatic")
        self.day_active = bool(cfg["recording"].get("start_day_on_launch", True))
        self.auto_record = self.recording_mode == "automatic"
        self._start_now = False  # Start Day in automatic mode: open an event on the next processed frame
        self._motion_ref: tuple[float, np.ndarray] | None = None  # (mono s, downscaled depth) for _depth_motion
        self._event_lock = threading.RLock()
        self.storage_ok = True
        self._stop = threading.Event()
        self.shutdown_requested = threading.Event()
        self._threads: list[threading.Thread] = []
        self._last_ts_us = None
        self._view = None  # (frame, fg_ds, tracks snapshot) for the dashboard
        self._last_proc_t = 0.0  # perf_counter of the last processed frame (max_process_fps)
        self.stats = {"camera_connected": False, "camera_info": {}, "reconnects": 0, "frames_captured": 0,
                      "dropped_frames": 0, "sync_rejects": 0, "processing_skipped": 0, "processing_errors": 0,
                      "capture_fps": 0.0, "processing_fps": 0.0, "latency_ms": 0.0, "process_ms": 0.0,
                      "events": 0, "objects": 0, "motion_px": 0, "state": "starting", "storage": {}, "cpu_pct": 0.0,
                      "ram_mb": 0.0, "last_error": None, "calibration_warning": None}
        self._fps_t = {"cap": deque(maxlen=60), "proc": deque(maxlen=60)}

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        for name, fn in (("capture", self._capture_loop), ("process", self._process_loop),
                         ("housekeep", self._housekeep_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self.shutdown_requested.set()
        self._stop.set()
        with self.cond:
            self.cond.notify_all()
        for t in self._threads:
            t.join(timeout=10)
        with self._event_lock:
            self.day_active = False
            if self.event:
                self._stop_event("shutdown")
        self.recorder.close()

    def request_shutdown(self):
        """Ask the main loop to exit so normal pipeline cleanup can run."""
        self.shutdown_requested.set()

    def run_offline(self, max_frames: int | None = None):
        """Deterministic single-thread run over a finite source (tests, replay, benchmarks)."""
        self.cam.open()
        self._on_open()
        try:
            n = 0
            while max_frames is None or n < max_frames:
                try:
                    f = self.cam.read()
                except EndOfStream:
                    break
                self._on_frame(f)
                self.process(f)
                n += 1
        finally:
            if self.event:
                self._stop_event("end_of_stream")
            self.cam.close()
            self.recorder.wait_idle()

    # ------------------------------------------------------------------ capture side
    def _on_open(self):
        self.intr = self.cam.intrinsics
        self.stats["camera_info"] = {**self.cam.info, "intrinsics": self.intr.to_dict()}
        self._set_roi(self.roi_poly)
        self._last_ts_us = None

    def _capture_loop(self):
        c = self.cfg["camera"]
        backoff = c["reconnect_initial_s"]
        while not self._stop.is_set():
            try:
                self.cam.open()
                self._on_open()
                self.stats["camera_connected"] = True
                backoff = c["reconnect_initial_s"]
                while not self._stop.is_set():
                    self._on_frame(self.cam.read())
            except EndOfStream:
                log.info("source finished")
                self.stats["state"] = "source finished"
                break
            except Exception as e:
                self.stats["last_error"] = f"camera: {e}"
                self.stats["reconnects"] += 1
                log.error("camera error: %s (retry in %.0fs)", e, backoff)
            finally:
                self.stats["camera_connected"] = False
                try:
                    self.cam.close()
                except Exception:
                    pass
            self._stop.wait(backoff)
            backoff = min(backoff * 2, c["reconnect_max_s"])

    def _on_frame(self, f: Frame):
        period = 1e6 / self.fps
        if self._last_ts_us is not None:
            gap = f.ts_depth_us - self._last_ts_us
            if gap > 1.5 * period:
                self.stats["dropped_frames"] += int(round(gap / period)) - 1
        self._last_ts_us = f.ts_depth_us
        if f.sync_delta_ms > self.cfg["camera"]["sync_tolerance_ms"]:
            self.stats["sync_rejects"] += 1
            return
        self.stats["frames_captured"] += 1
        self._last_frame_mono = time.monotonic()
        self._fps_t["cap"].append(time.perf_counter())
        with self.cond:
            self.seq += 1
            self.ring.append((self.seq, f))
            if self.recorder.active:
                self._last_rec_seq = self.seq
                self.recorder.put(f)
            self.latest = f
            self.cond.notify()

    # ------------------------------------------------------------------ processing side
    def _process_loop(self):
        last, last_logged = 0, 0.0
        while not self._stop.is_set():
            with self.cond:
                self.cond.wait_for(lambda: self.seq != last or self._stop.is_set(), timeout=1.0)
                f, seq = self.latest, self.seq
            if seq == last or f is None:
                self._check_stale()
                continue
            cap = self.cfg["detection"].get("max_process_fps") or 0
            if cap > 0:  # leave CPU for the camera driver and the video writers
                wait = 1.0 / cap - (time.perf_counter() - self._last_proc_t)
                if wait > 0:
                    self._stop.wait(wait)
                    with self.cond:
                        f, seq = self.latest, self.seq  # process the newest frame after the pause
                self._last_proc_t = time.perf_counter()
            self.stats["processing_skipped"] += max(0, seq - last - 1)
            last = seq
            try:
                self.process(f)
            except Exception as e:
                self.stats["processing_errors"] += 1
                msg = f"processing: {e!r}"
                if msg != self.stats["last_error"] or time.monotonic() - last_logged > 60:  # no 30 Hz log spam
                    log.exception("processing error")
                    last_logged = time.monotonic()
                self.stats["last_error"] = msg

    def _check_stale(self):
        """Camera lost mid-event: close the recording rather than leave it open."""
        if (self.event and self._last_frame_mono is not None
                and time.monotonic() - self._last_frame_mono > 2 * self.cfg["camera"]["read_timeout_ms"] / 1000):
            self._stop_event("camera_lost")

    def process(self, f: Frame):
        t0 = time.perf_counter()
        d = self.cfg["detection"]
        if self.bg.bg is None:
            self._learn_background(f)
            self._view = (f, None, [])
            return
        fg = self.bg.foreground(f.depth, self.s, self._roi_ds, d["min_height_mm"], d["max_height_mm"],
                                d["holes_as_foreground"])
        # Objects are tracked for snapshots/measurement without requiring a box-like shape or a box-model
        # prediction. Automatic recording itself is driven by depth activity (_depth_motion) or new objects.
        rect = d["min_rectangularity"] if self.box_model else 0.0
        min_side = d["min_side_px"] if self.box_model else 0.0
        blobs = segment(fg, self.s, d["min_area_px"], self._roi_edge, rect, min_side)
        if self.box_model:
            self.dets = self.box_model.detect(f.color)
            blobs = confirmed_by_model(blobs, self.dets, d["box_model_min_cover"])
        active, finished = self.tracker.update(blobs, f.index, f.wall_time)
        for t in finished:
            if t.event_id is not None and self.event and t.event_id == self.event["id"]:
                self._finalize_object(t, "exited")
        confirmed = [t for t in active if t.confirmed]
        self._event_logic(f, confirmed, self._depth_motion(f))
        tracker_boxes = [] if self.box_model else [(t.blob.bbox, self._box_label(t), self._box3d_px(t)) for t in confirmed]
        self.recorder.note_boxes(f.index, tracker_boxes, self.dets)
        with self._event_lock:
            if self.event:
                for t in confirmed:
                    if t.event_id == self.event["id"]:
                        self._analyze(t, f, fg)
        if not self.tracker.tracks and f.index % d["bg_update_every"] == 0:
            self.bg.update(f.depth, fg, d["bg_update_alpha"], self._roi_full)
        self.stats["state"] = ("recording" if self.event else
                               "day stopped" if not self.day_active else
                               "detecting" if confirmed else "monitoring")
        self._view = (f, fg, [(t.tid, t.object_id, t.blob.bbox, t.confirmed, t.data.get("last")) for t in active])
        now = time.perf_counter()
        self._fps_t["proc"].append(now)
        self.stats["process_ms"] = (now - t0) * 1000
        self.stats["latency_ms"] = max(0.0, (time.monotonic_ns() - f.mono_ns) / 1e6)

    def _learn_background(self, f: Frame):
        """Startup: use the calibration background if it still matches the scene, else learn one."""
        self.stats["state"] = "learning background"
        stored = self.calib.get("background")
        if stored is not None and not self._learn_buf:
            if stored.shape == f.depth.shape and self._matches(stored, f.depth):
                self.bg = BackgroundModel(stored)
                self.bg.bg[~self._roi_full] = 0
                self._set_plane()
                self._clear_pretrigger_buffer()
                log.info("using calibrated background")
                return
            self.stats["calibration_warning"] = "stored background does not match the live scene; relearned"
            log.warning(self.stats["calibration_warning"] + " (camera moved? run tools/calibrate.py)")
            self.calib.pop("background")
            self.calib.pop("plane", None)  # same cause invalidates the stored belt plane
        d = self.cfg["detection"]
        if f.index % d["bg_learn_stride"] == 0:
            self._learn_buf.append(f.depth)
        if len(self._learn_buf) >= d["bg_learn_frames"]:
            self.bg.learn(self._learn_buf, self._roi_full)
            self._learn_buf = []
            self._set_plane()
            self._clear_pretrigger_buffer()
            log.info("background learned")

    def _clear_pretrigger_buffer(self):
        with self.cond:
            self.ring.clear()
            self._last_rec_seq = self.seq

    def _matches(self, bg: np.ndarray, depth: np.ndarray) -> bool:
        s = self.s
        b, dd = bg[::s, ::s].astype(np.float32), depth[::s, ::s].astype(np.float32)
        ok = (b > 0) & (dd > 0) & self._roi_ds
        if ok.sum() < 100:
            return False
        return np.median(np.abs(b[ok] - dd[ok])) < self.cfg["detection"]["min_height_mm"]

    def _set_plane(self):
        if "plane" in self.calib:
            self.plane = (np.array(self.calib["plane"]["n"]), self.calib["plane"]["d"])
            return
        roi = roi_mask(self.roi_poly, self.intr.width, self.intr.height)
        pts, _ = depth_to_points(self.bg.bg, self.intr, roi, stride=4)
        n, dd, inl, rms = fit_plane(pts)
        self.plane = (n, dd)
        log.info("belt plane from live background: camera height %.0f mm, tilt %.1f deg, inliers %.0f%%, rms %.1f mm",
                 dd, tilt_deg(n), inl * 100, rms)
        if inl < 0.6:
            self.stats["calibration_warning"] = f"belt plane fit weak ({inl:.0%} inliers): run tools/calibrate.py"

    def _depth_motion(self, f: Frame) -> bool:
        """Activity = depth changed inside the ROI since a reference frame ~motion_ref_s ago.
        Pixels without a depth measurement in either frame are ignored (flicker is not motion)."""
        d, s = self.cfg["detection"], self.s
        cur = f.depth[::s, ::s]
        now = f.mono_ns / 1e9
        moved = False
        ref = self._motion_ref
        if ref is not None and ref[1].shape == cur.shape:
            valid = (ref[1] > 0) & (cur > 0) & self._roi_ds
            changed = np.abs(ref[1].astype(np.int32) - cur.astype(np.int32)) > d["motion_mm"]
            px = int(np.count_nonzero(changed & valid)) * s * s  # full-resolution pixels
            self.stats["motion_px"] = px
            moved = px >= d["motion_min_px"]
        if ref is None or ref[1].shape != cur.shape or now - ref[0] >= d["motion_ref_s"]:
            self._motion_ref = (now, cur.copy())
        return moved

    # ------------------------------------------------------------------ events
    def _event_logic(self, f: Frame, confirmed: list, motion: bool = False):
        with self._event_lock:
            if not self.day_active or not self.monitoring:
                return
            r = self.cfg["recording"]
            if self.event is not None and not self.storage_ok:
                self._stop_event("storage_low")
                return
            new = [t for t in confirmed if t.event_id is None and not t.recorded]
            kick, self._start_now = self._start_now, False
            if self.event is None:
                if self.recording_mode == "manual" and self.storage_ok:
                    self._start_event(f)
                elif (new or motion or kick) and self.recording_mode == "automatic" and self.storage_ok:
                    self._start_event(f)
                else:
                    return
            ev = self.event
            for t in new:
                t.event_id, t.object_id = ev["id"], self.ids.next("object")
                ev["objects"][t.object_id] = None
                stamp = datetime.fromtimestamp(f.wall_time).astimezone()
                obj_name = f"Object_{t.object_id:06d}"
                snapshot_name = rgb_snapshot_filename(ev["mode"], f.wall_time, f.index)
                snapshot_path = f"RGB/{snapshot_name}"
                t.data.update(capture_mode=ev["mode"], capture_time=stamp.isoformat(),
                              capture_frame_index=f.index, rgb_snapshot=snapshot_path)
                obj_dir = ev["dir"] / "Objects" / obj_name
                self.recorder.submit(save_rgb_snapshot, obj_dir, f.color.copy(), snapshot_name)
                log.info("object %d confirmed (%s); RGB snapshot queued: %s",
                         t.object_id, ev["mode"], f"Objects/{obj_name}/{snapshot_path}")
                log.info("foreground object %d entered (event %d)", t.object_id, ev["id"])
            now_m = f.mono_ns / 1e9
            if motion or new:
                ev["last_activity_mono"] = now_m
            every = r.get("activity_snapshot_every_s", 5)
            if (motion and self.recording_mode == "automatic" and every > 0
                    and now_m - ev["last_activity_snap_mono"] >= every):
                ev["last_activity_snap_mono"] = now_m
                name = rgb_snapshot_filename("activity", f.wall_time, f.index)
                self.recorder.submit(save_activity_snapshot, ev["dir"], f.color.copy(), name)
                log.info("depth activity (%d px): snapshot queued: Activity/%s", self.stats["motion_px"], name)
            if self.recording_mode == "automatic" and now_m - ev["last_activity_mono"] > r["post_trigger_s"]:
                self._stop_event("idle")  # no depth change for post_trigger_s: wait for the next activity
            elif now_m - ev["start_mono"] > r["max_event_s"]:
                self._stop_event("max_duration")
                if self.recording_mode == "automatic" and self.storage_ok:
                    self._start_event(f)  # still active: continue in a new file without a gap

    def _box3d_px(self, t):
        m = t.data.get("last")
        return project_points(m["bbox3d_corners_camera_mm"], self.intr) if m else None

    @staticmethod
    def _box_label(t) -> str:
        return f"box #{t.object_id}" if t.object_id else "box"  # no L x W x H until calibrated

    def _start_event(self, f: Frame):
        eid = self.ids.next("event")
        stamp = datetime.fromtimestamp(f.wall_time)
        mode = self.recording_mode
        edir = (self.root / stamp.strftime("%Y-%m-%d")
                / f"{mode.capitalize()}_Event_{eid:06d}_{stamp.strftime('%Y%m%dT%H%M%S')}")
        mono_s = f.mono_ns / 1e9
        self.event = {"id": eid, "dir": edir, "start": f.wall_time, "start_mono": mono_s,
                      "last_activity_mono": mono_s, "last_activity_snap_mono": float("-inf"),
                      "objects": {}, "mode": mode,
                      "stats0": {k: self.stats[k] for k in ("dropped_frames", "sync_rejects", "processing_skipped")}}
        header = {"event_id": eid, "capture_mode": mode, "trigger_time": f.wall_time,
                  "trigger_time_iso": stamp.astimezone().isoformat(),
                  "camera": {"info": self.cam.info, "intrinsics": self.intr.to_dict(),
                             "rgb_resolution": [self.intr.width, self.intr.height],
                             "depth_resolution": list(f.depth.shape[::-1]), "fps": self.fps,
                             "depth_units": "uint16 millimetres, 0 = no measurement",
                             "depth_registered_to_color": self.cfg["camera"].get("register_depth_to_color", True)},
                  "calibration": self._calib_summary(),
                  "settings": {"detection": self.cfg["detection"], "recording": self.cfg["recording"]}}
        with self.cond:  # snapshot ring + switch on recording atomically: no gap, no duplicate frame
            frames = [fr for sq, fr in self.ring if sq > self._last_rec_seq]
            if self.ring:
                self._last_rec_seq = max(self._last_rec_seq, self.ring[-1][0])
            self.recorder.start(edir, frames, header)
        self.stats["events"] += 1
        log.info("event %d triggered", eid)

    def _stop_event(self, reason: str):
        ev = self.event
        for t in self.tracker.tracks:
            if t.event_id == ev["id"] and not t.recorded:
                self._finalize_object(t, reason)
        q = {k: self.stats[k] - v for k, v in ev["stats0"].items()}
        self.event = None
        self.recorder.stop({"end_reason": reason, "objects": [v for v in ev["objects"].values() if v],
                            "data_quality": {"camera_dropped_frames": q["dropped_frames"],
                                             "sync_rejected_pairs": q["sync_rejects"],
                                             "frames_not_analyzed": q["processing_skipped"]}})
        log.info("event %d closed (%s)", ev["id"], reason)

    def _calib_summary(self) -> dict:
        n, d = self.plane
        return {"belt_plane": {"n": [float(v) for v in n], "d": float(d)}, "camera_height_mm": float(d),
                "tilt_deg": tilt_deg(n), "roi_polygon": self.roi_poly,
                "source": "calibration.json" if "plane" in self.calib else "live background",
                "calibrated_at": self.calib.get("created")}

    # ------------------------------------------------------------------ per-object analysis
    def _analyze(self, t, f: Frame, fg_ds: np.ndarray):
        r, d, st = self.cfg["recording"], self.cfg["detection"], t.data
        if (not r.get("save_object_depth", True)
                and not r.get("save_object_rgb_keyframes", True)):
            return
        st.setdefault("samples", [])
        st.setdefault("keyframes", [])
        n_seen = st["n_seen"] = st.get("n_seen", 0) + 1
        if (n_seen - 1) % r["analysis_every_n"]:
            return
        mask, off = A.full_res_mask(f, self.bg.bg, t.blob, self.s, d["min_height_mm"], d["max_height_mm"])
        m = A.measure(f, mask, off, self.plane, self.intr, self.cfg["measurement"], t.blob.touches_edge)
        if m is None:
            return
        m["color"] = A.color_stats(f.color, mask, off, m["quality"]["valid_depth_fraction"],
                                   self.cfg["measurement"]["kmeans_colors"])
        st["samples"].append(m)
        st["last"] = m
        kf = {"frame": f, "mask": mask, "off": off, "fg_ds": fg_ds}
        if "entry" not in st:
            st["entry"] = {**kf, "name": "entry"}
        st["exit"] = {**kf, "name": "exit"}  # overwritten until the object leaves
        if not m["quality"]["truncated"] and m["confidence"] >= st.get("best_conf", -1):
            st["best"], st["best_conf"], st["best_m"] = {**kf, "name": "best"}, m["confidence"], m
        k = len(st["samples"])
        if k % r["keyframe_every_n_samples"] == 0 and len(st["keyframes"]) < r["max_keyframes"]:
            st["keyframes"].append({**kf, "name": "sample"})

    def _finalize_object(self, t, reason: str):
        t.recorded = True
        ev, st = self.event, t.data
        samples = st.get("samples", [])
        obj_dir = ev["dir"] / "Objects" / f"Object_{t.object_id:06d}"
        capture_meta = {
            "object_id": t.object_id, "event_id": ev["id"], "capture_mode": ev["mode"],
            "capture_time": st.get("capture_time", datetime.fromtimestamp(t.first_time).astimezone().isoformat()),
            "first_seen": t.first_time, "last_seen": t.last_time,
            "first_frame_index": t.first_index, "last_frame_index": t.last_index,
            "rgb_snapshot": st.get("rgb_snapshot"),
        }
        if not samples:
            rgb_only_profile = (not self.cfg["recording"].get("save_object_depth", True)
                                and not self.cfg["recording"].get("save_object_rgb_keyframes", True))
            note = ("RGB-only profile; one full-frame snapshot saved"
                    if rgb_only_profile else "RGB snapshot only; no usable depth samples")
            log.info("object %d: %s", t.object_id, note)
            atomic_write_json(obj_dir / "metadata.json", {
                **capture_meta, "visible_duration_s": t.last_time - t.first_time, "end_reason": reason,
                "bbox_px": list(t.blob.bbox), "saved": True,
                **({"output_profile": "rgb_only"} if rgb_only_profile else {}),
                "note": note,
            })
            ev["objects"][t.object_id] = {"object_id": t.object_id, "saved": True,
                                          "folder": f"Objects/{obj_dir.name}",
                                          "rgb_snapshot": f"Objects/{obj_dir.name}/{capture_meta['rgb_snapshot']}",
                                          "reason": note}
            return
        agg = A.aggregate(samples)
        best = st.get("best_m") or samples[len(samples) // 2]
        start = datetime.fromtimestamp(t.first_time)
        meta = {
            **capture_meta, "capture_time": st.get("capture_time", start.astimezone().isoformat()),
            "first_seen": t.first_time, "last_seen": t.last_time, "visible_duration_s": t.last_time - t.first_time,
            "first_frame_index": t.first_index, "last_frame_index": t.last_index, "end_reason": reason,
            "camera_id": self.cam.info.get("uri"), "rgb_resolution": [self.intr.width, self.intr.height],
            "depth_resolution": [self.intr.width, self.intr.height], "fps": self.fps,
            "dimensions": agg,
            "depth_mm": best["depth_mm"], "distance_to_camera_mm": best["distance_to_camera_mm"],
            "height_above_belt_plane_mm": agg["height_mm"], "belt_position_mm": best["belt_position_mm"],
            "bbox_px": best["bbox_px"], "pixel_area": best["pixel_area"],
            "bbox3d_corners_camera_mm": best["bbox3d_corners_camera_mm"],
            "angle_to_belt_axis_deg": best["angle_to_belt_axis_deg"],
            "color": {k: best["color"][k] for k in ("dominant_color", "dominant_colors", "mean_rgb", "std_rgb",
                                                    "mean_hsv", "color_name_fractions", "packaging_class",
                                                    "specular_fraction", "texture")},
            "mask": {"object_mask": "Masks/object_mask.png", "depth_mask": "Masks/depth_mask.png",
                     "depth_mask_labels": {"0": "belt/background", "1": "object", "2": "other objects",
                                           "3": "invalid depth"}, "rgb_mask": "Masks/rgb_mask.png (BGRA)"},
            "data_quality": {**best["quality"], "confidence": agg["confidence"], "n_samples": len(samples)},
            "event_folder": "../..",
        }
        kfs = [st[k] for k in ("entry", "best", "exit") if k in st] + st["keyframes"]
        analysis = {"object_id": t.object_id, "aggregate": agg, "samples": samples}
        self.recorder.submit(save_object, obj_dir, meta, analysis, kfs, self.intr, self.plane,
                             self.cfg["recording"]["save_scene_pointcloud"],
                             self.cfg["recording"].get("save_object_depth", True),
                             self.cfg["recording"].get("save_object_rgb_keyframes", True))
        object_info = {"object_id": t.object_id, "saved": True, "folder": f"Objects/{obj_dir.name}"}
        if self.cfg["recording"].get("save_object_depth", True):
            object_info.update(length_mm=agg["length_mm"], width_mm=agg["width_mm"],
                               height_mm=agg["height_mm"], confidence=agg["confidence"],
                               dominant_color=meta["color"]["dominant_color"])
        ev["objects"][t.object_id] = object_info
        self.stats["objects"] += 1
        t.data = {"last": st.get("last")}  # release frames held for keyframes
        log.info("object %d: L%.0f W%.0f H%.0f mm conf %.2f (%s)", t.object_id, agg["length_mm"], agg["width_mm"],
                 agg["height_mm"], agg["confidence"], reason)

    # ------------------------------------------------------------------ housekeeping & controls
    def _housekeep_loop(self):
        proc = psutil.Process()
        while not self._stop.is_set():
            try:
                st = self.house.check(self.event["dir"] if self.event else None)
                self.storage_ok = st["recording_allowed"]
                if not self.storage_ok:
                    log.error("storage limit reached (free %.1f GB): recording paused", st["free_gb"])
                self.stats["storage"] = st
                self.stats["cpu_pct"] = proc.cpu_percent()
                self.stats["ram_mb"] = proc.memory_info().rss / 2**20
            except Exception as e:
                log.exception("housekeeping error")
                self.stats["last_error"] = f"housekeeping: {e!r}"
            self._stop.wait(self.cfg["storage"]["housekeeping_every_s"])

    def status(self) -> dict:
        def rate(q):
            return (len(q) - 1) / (q[-1] - q[0]) if len(q) > 1 and q[-1] > q[0] else 0.0
        s = dict(self.stats)
        s.update(capture_fps=rate(self._fps_t["cap"]), processing_fps=rate(self._fps_t["proc"]),
                 monitoring=self.monitoring, auto_record=self.auto_record, recording=self.event is not None,
                 day_active=self.day_active, recording_mode=self.recording_mode,
                 supported_modes=["automatic", "manual"],
                 background_ready=self.bg.bg is not None,
                 storage_ok=self.storage_ok, recorder=dict(self.recorder.stats), roi=self.roi_poly,
                 active_objects=len([t for t in self.tracker.tracks if t.confirmed and t.misses == 0]),
                 settings={k: self.cfg[sec][k] for sec, keys in EDITABLE.items() for k in keys})
        if self.event:
            s["current_event"] = {"id": self.event["id"], "elapsed_s": time.time() - self.event["start"],
                                  "idle_s": max(0.0, time.monotonic() - self.event["last_activity_mono"]),
                                  "objects": list(self.event["objects"])}
        return s

    def _set_roi(self, poly):
        self.roi_poly = poly
        w, h = self.intr.width, self.intr.height
        self._roi_full = roi_mask(poly, w, h)
        self._roi_ds = self._roi_full[::self.s, ::self.s].copy()
        self._roi_edge = roi_edge(self._roi_ds)

    def set_roi(self, poly: list):
        if self.intr is None:
            raise RuntimeError("camera not connected yet")
        self._set_roi(poly)
        self.calib["roi"] = poly
        save_calibration(self.cdir, self.calib)
        log.info("ROI updated: %s", poly)

    def update_settings(self, values: dict):
        for sec, keys in EDITABLE.items():
            for k in keys:
                if k in values:
                    cur, v = self.cfg[sec][k], values[k]
                    v = (str(v).lower() in ("1", "true", "on", "yes")) if isinstance(cur, bool) else type(cur)(v)
                    if not isinstance(v, bool) and v < 0:
                        raise ValueError(f"{k} must be >= 0")
                    self.cfg[sec][k] = v
                    save_override(self.cfg, sec, k, v)
        d = self.cfg["detection"]
        self.tracker.trigger_frames, self.tracker.exit_frames = d["trigger_frames"], d["exit_frames"]
        with self.cond:
            self.ring = deque(self.ring, maxlen=max(1, int(self.cfg["recording"]["pre_trigger_s"] * self.fps)))
        self.auto_record = self.cfg["recording"]["auto_record"]
        if "auto_record" in values:
            self.recording_mode = "automatic" if self.auto_record else "manual"
            self.cfg["recording"]["mode"] = self.recording_mode
            save_override(self.cfg, "recording", "mode", self.recording_mode)
        log.info("settings updated: %s", values)

    def start_day(self, mode: str = "automatic"):
        if mode not in ("automatic", "manual"):
            raise ValueError("mode must be 'automatic' or 'manual'")
        if not self.storage_ok:
            raise RuntimeError("recording cannot start: storage limit reached")
        with self._event_lock:
            self.recording_mode = mode
            self.day_active = True
            self.monitoring = True
            self.auto_record = mode == "automatic"
            self._start_now = self.auto_record  # automatic: record from Start Day until the first idle timeout
            self.cfg["recording"]["mode"] = mode
            self.cfg["recording"]["auto_record"] = self.auto_record
            save_override(self.cfg, "recording", "mode", mode)
            save_override(self.cfg, "recording", "auto_record", self.auto_record)
        log.info("day started in %s mode", mode)

    def stop_day(self):
        with self._event_lock:
            self.day_active = False
            self._start_now = False
            if self.event:
                self._stop_event("end_of_day")
        log.info("day stopped")

    def relearn_background(self):
        with self._event_lock:
            if self.day_active or self.event is not None:
                raise RuntimeError("stop the capture day before relearning the background")
            self.calib.pop("background", None)
            self.calib.pop("plane", None)
            self.bg = BackgroundModel()
            self._learn_buf = []
            self.tracker.tracks.clear()
            self._clear_pretrigger_buffer()
            if self.latest is not None:
                self._view = (self.latest, None, [])
            self.stats["state"] = "learning background"
        log.info("relearning empty-belt depth background inside ROI only")


EDITABLE = {"detection": ["min_height_mm", "min_area_px", "min_rectangularity", "min_side_px",
                           "trigger_frames", "exit_frames", "motion_mm", "motion_min_px"],
            "recording": ["pre_trigger_s", "post_trigger_s", "max_event_s", "auto_record",
                          "activity_snapshot_every_s"]}
