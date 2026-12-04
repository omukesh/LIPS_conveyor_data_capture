"""Event recording on a dedicated writer thread, plus per-object dataset output.

Event layout (one event = one continuous recording; it can contain several objects):

    Recording/<YYYY-MM-DD>/Automatic_Event_000042_20261119T101500/
        metadata.json                 event, camera, calibration, data-quality
        RGB/video.mp4                 all frames (pre-trigger .. post-trigger)
        RGB/video_bbox.mp4            same frames with the confirmed box detections drawn
        RGB/frames.csv                per-frame timestamps, sync delta, depth file
        Depth/depth_video.mp4         colour-mapped depth preview (lossy; raw depth is in the PNGs)
        Depth/depth_000001.png        RAW 16-bit depth in mm, lossless, registered to RGB
        Objects/Object_000101/        one folder per detected object (see save_object)
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import json
import logging
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from conveyor.detection import draw_detections
from conveyor.geometry import deproject, write_ply
from conveyor.storage import atomic_write_json
from conveyor.viz import LABEL_COLORS, colorize_depth, label_map, put_text

log = logging.getLogger(__name__)
PNG_FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1]


def rgb_snapshot_filename(capture_mode: str, wall_time: float, frame_index: int) -> str:
    stamp = datetime.fromtimestamp(wall_time).astimezone().strftime("%Y%m%dT%H%M%S_%f")
    return f"{capture_mode.capitalize()}_{stamp}_f{frame_index:07d}.png"


def save_rgb_snapshot(obj_dir: Path, color: np.ndarray, filename: str) -> str:
    """Save one full-frame, lossless RGB snapshot for a confirmed foreground track."""
    relative_path = f"RGB/{filename}"
    target = obj_dir / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    _imwrite(target, color)
    return relative_path


def save_activity_snapshot(event_dir: Path, color: np.ndarray, filename: str) -> str:
    """Save one full-frame, lossless RGB snapshot (camera image only, no ROI/overlay) on depth activity."""
    relative_path = f"Activity/{filename}"
    target = event_dir / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    _imwrite(target, color)
    return relative_path


def _imwrite(path, img, params=PNG_FAST):
    if not cv2.imwrite(str(path), img, params):
        raise OSError(f"failed to write {path}")


class EventRecorder:
    def __init__(self, rcfg: dict, fps: float):
        self.cfg, self.fps = rcfg, fps
        cap = int(max(rcfg["queue_max_s"], rcfg["pre_trigger_s"] + 2) * fps)
        self.q: queue.Queue = queue.Queue(maxsize=cap)
        self.pool = cf.ThreadPoolExecutor(max_workers=3, thread_name_prefix="save")
        self.obj_pool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="obj")
        self._inflight = threading.BoundedSemaphore(int(fps * 2))  # back-pressure on PNG writes
        self._obj_futures: list[cf.Future] = []
        self._flock = threading.Lock()
        self.active = False
        self.stats = {"queue_drops": 0, "events_written": 0, "frames_written": 0, "write_errors": 0,
                      "last_error": None, "queue_len": 0}
        self._ev = None
        self._venc = cf.ThreadPoolExecutor(max_workers=3, thread_name_prefix="venc")  # the 3 videos encode in parallel
        self._boxes: deque = deque(maxlen=cap)  # (frame_index, (boxes, dets)) from the processing thread
        self._block = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="writer", daemon=True)
        self._thread.start()

    # ---- called from capture / processing threads
    def start(self, event_dir: Path, frames: list, header: dict) -> None:
        self.active = True
        self.q.put(("start", (event_dir, header, frames)))

    def put(self, frame) -> None:
        try:
            self.q.put_nowait(("frame", frame))
        except queue.Full:
            self.stats["queue_drops"] += 1
            if self.stats["queue_drops"] % 30 == 1:
                log.warning("writer backlog full: dropping frames (total %d)", self.stats["queue_drops"])

    def note_boxes(self, frame_index: int, boxes: list, dets: list = ()) -> None:
        """Tracked boxes and model detections for one processed frame, drawn into video_bbox.mp4."""
        with self._block:
            self._boxes.append((frame_index, (boxes, dets)))

    def _boxes_for(self, frame_index: int) -> tuple:
        # shortcut: a frame not processed yet reuses the last processed frame's boxes (~1 frame lag);
        # stamp boxes onto Frame objects if exact per-frame boxes are ever needed.
        with self._block:
            for idx, boxes in reversed(self._boxes):
                if idx <= frame_index:
                    return boxes if frame_index - idx <= self.fps / 2 else ([], [])
        return [], []

    def stop(self, meta: dict) -> None:
        self.active = False
        self.q.put(("stop", meta))

    def submit(self, fn, *args) -> cf.Future:
        fut = self.obj_pool.submit(fn, *args)
        with self._flock:
            # Prune completed futures so long multi-day runs don't accumulate Future objects.
            self._obj_futures = [f for f in self._obj_futures if not f.done()]
            self._obj_futures.append(fut)
        return fut

    def wait_idle(self, timeout: float = 120) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._flock:
                pending = any(not f.done() for f in self._obj_futures)
            if self.q.unfinished_tasks == 0 and self._ev is None and not pending:
                return True
            time.sleep(0.05)
        return False

    def close(self) -> None:
        self.q.put(("quit", None))
        self._thread.join(timeout=300)
        self.obj_pool.shutdown(wait=True)
        self.pool.shutdown(wait=True)
        self._venc.shutdown(wait=True)

    # ---- writer thread
    def _loop(self):
        while True:
            kind, x = self.q.get()
            try:
                if kind == "start":
                    event_dir, header, pre_frames = x
                    self._open(event_dir, header)
                    for fr in pre_frames:
                        self._write(fr)
                elif kind == "frame" and self._ev is not None:
                    self._write(x)
                elif kind == "stop" and self._ev is not None:
                    self._close(x)
                elif kind == "quit":
                    if self._ev is not None:
                        self._close({"end_reason": "shutdown"})
                    return
            except Exception as e:
                self.stats["write_errors"] += 1
                self.stats["last_error"] = repr(e)
                log.exception("writer error")
            finally:
                self.stats["queue_len"] = self.q.qsize()
                self.q.task_done()

    def _open(self, event_dir: Path, header: dict):
        for sub in ("RGB", "Objects"):
            (event_dir / sub).mkdir(parents=True, exist_ok=True)
        if self.cfg.get("save_depth_video", True) or int(self.cfg.get("depth_every_n", 1)) > 0:
            (event_dir / "Depth").mkdir(parents=True, exist_ok=True)
        fcsv = open(event_dir / "RGB" / "frames.csv", "w", newline="")
        w = csv.writer(fcsv)
        w.writerow(["n", "frame_index", "ts_color_us", "ts_depth_us", "sync_delta_ms", "wall_time", "depth_file",
                    "wall_time_iso", "mono_ms", "dt_ms"])
        self._ev = {"dir": event_dir, "header": header, "csv": fcsv, "w": w, "video": None, "codec": None,
                    "n": 0, "t0": None, "t1": None, "m0": None, "m_prev": None, "sync_max": 0.0,
                    "drops0": self.stats["queue_drops"], "pending_pngs": 0, "png_cond": threading.Condition(),
                    "write_errors": []}
        log.info("recording started: %s", event_dir.name)

    def _open_writer(self, path: Path, size: tuple):
        for codec in self.cfg["video_codecs"]:
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if vw.isOpened():
                return vw, codec
            vw.release()
        raise OSError("no working video codec among " + ", ".join(self.cfg["video_codecs"]))

    def _open_video(self, frame):
        ev = self._ev
        h, w = frame.color.shape[:2]
        dh, dw = frame.depth.shape
        valid = frame.depth[frame.depth > 0]  # fixed colour range per event so the depth video does not flicker
        lo, hi = (np.percentile(valid, 2), np.percentile(valid, 98)) if valid.size else (0, 1)
        # colour of every possible uint16 depth, computed once: per frame it is a lookup (3x faster at 720p)
        if self.cfg.get("save_depth_video", True):
            ev["depth_lut"] = colorize_depth(np.arange(65536, dtype=np.uint16).reshape(256, 256), lo, hi).reshape(-1, 3)
            ev["video_depth"], _ = self._open_writer(ev["dir"] / "Depth" / "depth_video.mp4", (dw, dh))
        if self.cfg.get("save_bbox_video", True):
            ev["video_bbox"], _ = self._open_writer(ev["dir"] / "RGB" / "video_bbox.mp4", (w, h))
        ev["video"], ev["codec"] = self._open_writer(ev["dir"] / "RGB" / "video.mp4", (w, h))  # last: marks "all open"

    def _write(self, f):
        ev = self._ev
        if ev["video"] is None:
            self._open_video(f)
        boxes, dets = self._boxes_for(f.index)

        futs = [self._venc.submit(ev["video"].write, f.color)]
        if ev.get("video_bbox") is not None:
            if dets or boxes:
                def write_boxed():
                    boxed = f.color.copy()
                    if dets:
                        draw_detections(boxed, dets)
                    for (x, y, w, h), label, _ in boxes:
                        cv2.rectangle(boxed, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
                        put_text(boxed, label, (int(x), max(18, int(y) - 6)), 0.55, (0, 255, 0))
                    ev["video_bbox"].write(boxed)
                futs.append(self._venc.submit(write_boxed))
            else:
                futs.append(self._venc.submit(ev["video_bbox"].write, f.color))
        if ev.get("video_depth") is not None:
            futs.append(self._venc.submit(lambda: ev["video_depth"].write(ev["depth_lut"][f.depth])))

        # one frame at a time (wait for all encoders) keeps every video in frame order
        for fut in futs:
            fut.result()

        n = ev["n"] = ev["n"] + 1
        depth_file = ""
        depth_every_n = int(self.cfg.get("depth_every_n", 1))
        if depth_every_n > 0 and (n - 1) % depth_every_n == 0:
            depth_file = f"Depth/depth_{n:06d}.png"
            self._inflight.acquire()
            with ev["png_cond"]:
                ev["pending_pngs"] += 1
            fut = self.pool.submit(_imwrite, ev["dir"] / depth_file, f.depth)

            def _on_png_done(done_fut, event=ev):
                self._inflight.release()
                exc = done_fut.exception()
                with event["png_cond"]:
                    if exc is not None and len(event["write_errors"]) < 50:
                        event["write_errors"].append(repr(exc))
                    event["pending_pngs"] -= 1
                    if event["pending_pngs"] == 0:
                        event["png_cond"].notify_all()

            fut.add_done_callback(_on_png_done)

        if ev["m0"] is None:
            ev["m0"] = f.mono_ns
            ev["m_prev"] = f.mono_ns
        mono_ms = (f.mono_ns - ev["m0"]) / 1e6
        dt_ms = (f.mono_ns - ev["m_prev"]) / 1e6
        ev["m_prev"] = f.mono_ns
        wall_iso = datetime.fromtimestamp(f.wall_time).astimezone().isoformat(timespec="microseconds")

        ev["w"].writerow([n, f.index, f.ts_color_us, f.ts_depth_us, f"{f.sync_delta_ms:.2f}", f"{f.wall_time:.6f}",
                          depth_file, wall_iso, f"{mono_ms:.3f}", f"{dt_ms:.3f}"])
        if n % 30 == 0:
            ev["csv"].flush()
        ev["t0"] = ev["t0"] or f.wall_time
        ev["t1"] = f.wall_time
        ev["sync_max"] = max(ev["sync_max"], f.sync_delta_ms)
        self.stats["frames_written"] += 1

    def _close(self, meta: dict):
        ev, self._ev = self._ev, None
        for k in ("video", "video_bbox", "video_depth"):
            if ev.get(k) is not None:
                ev[k].release()
        ev["csv"].flush()
        ev["csv"].close()

        with ev["png_cond"]:
            ev["png_cond"].wait_for(lambda: ev["pending_pngs"] == 0, timeout=120.0)
        errors = list(ev["write_errors"])

        # Collect completed object-save futures (don't block closing the video on slow PLY/k-means saves
        # unless shutting down, in which case close() awaits obj_pool.shutdown).
        with self._flock:
            done_objs = [f for f in self._obj_futures if f.done()]
            self._obj_futures = [f for f in self._obj_futures if not f.done()]
        for fut in done_objs:
            if fut.exception() is not None and len(errors) < 50:
                errors.append(repr(fut.exception()))

        self.stats["write_errors"] += len(errors)
        md = {**ev["header"], **meta,
              "recording": {"frames": ev["n"], "start_time": ev["t0"], "end_time": ev["t1"],
                            "duration_s": (ev["t1"] - ev["t0"]) if ev["t0"] else 0.0, "fps": self.fps,
                            "video_codec": ev["codec"], "depth_every_n": self.cfg["depth_every_n"]},
              "data_quality": {**ev["header"].get("data_quality", {}), **meta.get("data_quality", {}),
                               "writer_dropped_frames": self.stats["queue_drops"] - ev["drops0"],
                               "max_sync_delta_ms": ev["sync_max"], "write_errors": errors[:20]}}
        atomic_write_json(ev["dir"] / "metadata.json", md)
        self.stats["events_written"] += 1
        log.info("recording saved: %s (%d frames, %d objects)", ev["dir"].name, ev["n"], len(meta.get("objects", [])))


def save_object(obj_dir: Path, meta: dict, analysis: dict, keyframes: list, intr, plane, save_scene: bool,
                save_depth_data: bool = True, save_rgb_keyframes: bool = True):
    """Write one object's training data. Runs on the save pool."""
    (obj_dir / "RGB").mkdir(parents=True, exist_ok=True)
    if save_depth_data:
        for sub in ("Depth", "Masks", "PointCloud", "Analysis"):
            (obj_dir / sub).mkdir(parents=True, exist_ok=True)
    files, chosen = [], None
    for kf in keyframes:
        f, (x0, y0), m = kf["frame"], kf["off"], kf["mask"]
        tag = f"{kf['name']}_f{f.index:07d}"
        entry = {"name": kf["name"], "frame_index": f.index, "timestamp": f.wall_time}
        if save_rgb_keyframes:
            _imwrite(obj_dir / "RGB" / f"{tag}.png", f.color)
            entry["rgb"] = f"RGB/{tag}.png"
        if save_depth_data:
            full = np.zeros(f.depth.shape, bool)
            full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
            _imwrite(obj_dir / "Depth" / f"{tag}.png", f.depth)       # raw uint16 mm
            np.save(obj_dir / "Depth" / f"{tag}.npy", f.depth)
            _imwrite(obj_dir / "Masks" / f"{tag}_mask.png", full.astype(np.uint8) * 255)
            entry.update(depth_png=f"Depth/{tag}.png", depth_npy=f"Depth/{tag}.npy",
                         mask=f"Masks/{tag}_mask.png")
            if kf["name"] == "best" or chosen is None:
                chosen = (kf, full)
        files.append(entry)
    if save_depth_data:
        kf, full = chosen
        f = kf["frame"]
        lab = label_map(f.depth, full, kf["fg_ds"])
        _imwrite(obj_dir / "Masks" / "object_mask.png", full.astype(np.uint8) * 255)
        _imwrite(obj_dir / "Masks" / "depth_mask.png", lab)
        _imwrite(obj_dir / "Masks" / "depth_mask_vis.png", LABEL_COLORS[lab])
        _imwrite(obj_dir / "Masks" / "rgb_mask.png", np.dstack([f.color, full.astype(np.uint8) * 255]))
        over = cv2.addWeighted(f.color, 0.55, colorize_depth(f.depth), 0.45, 0)
        cnts, _ = cv2.findContours(full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cnts, -1, (0, 255, 0), 2)
        d = meta["dimensions"]
        put_text(over, f"#{meta['object_id']}  L{d['length_mm']:.0f} W{d['width_mm']:.0f} H{d['height_mm']:.0f} mm",
                 (10, 25), 0.7)
        _imwrite(obj_dir / "Masks" / "overlay.png", over)

        n, dd = plane
        vs, us = np.nonzero(full & (f.depth > 0))
        P = deproject(us, vs, f.depth[vs, us], intr)
        write_ply(obj_dir / "PointCloud" / "object.ply", P, f.color[vs, us][:, ::-1])
        if save_scene:
            vs2, us2 = np.nonzero(f.depth[::2, ::2] > 0)
            vs2, us2 = vs2 * 2, us2 * 2
            write_ply(obj_dir / "PointCloud" / "scene.ply", deproject(us2, vs2, f.depth[vs2, us2], intr),
                      f.color[vs2, us2][:, ::-1])
        x, y, w, h = meta["bbox_px"]
        vv, uu = np.mgrid[y:y + h, x:x + w]
        z = f.depth[y:y + h, x:x + w]
        hp = (deproject(uu.ravel(), vv.ravel(), z.ravel(), intr) @ n + dd).reshape(h, w).astype(np.float32)
        hp[(z == 0) | ~full[y:y + h, x:x + w]] = np.nan
        np.save(obj_dir / "Analysis" / "height_map_mm.npy", hp)
        analysis = {**analysis, "keyframes": files, "height_map": {"file": "Analysis/height_map_mm.npy",
                                                                    "origin_px": [x, y], "units": "mm above belt plane"}}
        atomic_write_json(obj_dir / "Analysis" / "object_metadata.json", analysis)
    if not save_depth_data:
        depth_fields = {"dimensions", "depth_mm", "distance_to_camera_mm", "height_above_belt_plane_mm",
                        "belt_position_mm", "bbox3d_corners_camera_mm", "angle_to_belt_axis_deg", "mask",
                        "data_quality"}
        meta = {k: v for k, v in meta.items() if k not in depth_fields}
        meta["output_profile"] = "rgb_only"
    atomic_write_json(obj_dir / "metadata.json", {**meta, "keyframes": files})
