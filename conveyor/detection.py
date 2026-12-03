"""Depth-based foreground detection and multi-object tracking (CPU only, runs on a downscaled grid)."""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)


def roi_mask(polygon, width: int, height: int) -> np.ndarray:
    if not polygon:
        return np.ones((height, width), bool)
    m = np.zeros((height, width), np.uint8)
    cv2.fillPoly(m, [np.asarray(polygon, np.int32)], 1)
    return m.astype(bool)


def fill_enclosed(fg: np.ndarray, invalid: np.ndarray, min_enclosed: float = 0.6) -> np.ndarray:
    """Add no-depth regions that are mostly surrounded by foreground (reflective tape, black print on a
    box) so one box is not split into several objects. A stereo shadow beside a box borders belt on
    one side and stays out."""
    n, lab = cv2.connectedComponents(invalid.astype(np.uint8), connectivity=8)
    if n <= 1:
        return fg
    grown = cv2.dilate(lab.astype(np.float32), K3).astype(np.int32)
    ring = (lab == 0) & (grown > 0)
    total = np.bincount(grown[ring], minlength=n)
    on_fg = np.bincount(grown[ring & fg], minlength=n)
    sizes = np.bincount(lab.ravel(), minlength=n)
    keep = (on_fg >= min_enclosed * np.maximum(total, 1)) & (sizes < 0.25 * fg.size)
    keep[0] = False
    return fg | keep[lab]


class BackgroundModel:
    """Per-pixel empty-belt depth (float32 mm, 0 = unknown). Works for any camera tilt and belt shape."""

    def __init__(self, bg: np.ndarray | None = None):
        self.bg = None if bg is None else bg.astype(np.float32)

    def learn(self, depths: list, roi: np.ndarray | None = None) -> None:
        """Temporal median: boxes passing during learning are rejected as long as each pixel is
        empty for more than half of the sampled frames. Pixels outside the ROI remain unknown."""
        stack = np.stack(depths).astype(np.float32)
        stack[stack == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels -> unknown
            bg = np.nanmedian(stack, 0)
        self.bg = np.nan_to_num(bg, nan=0.0).astype(np.float32)
        if roi is not None:
            self.bg[~roi] = 0

    def foreground(self, depth: np.ndarray, s: int, roi_ds: np.ndarray, min_h: float, max_h: float,
                   holes: bool = False) -> np.ndarray:
        bg = self.bg[::s, ::s]
        d = depth[::s, ::s].astype(np.float32)
        diff = bg - d
        fg = (d > 0) & (bg > 0) & (diff > min_h) & (diff < max_h)
        invalid = (d == 0) & roi_ds
        if holes:
            fg |= invalid & (bg > 0)
        fg &= roi_ds
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, K3).astype(bool)
        fg = fill_enclosed(fg, invalid & ~fg)
        return cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, K5).astype(bool)

    def update(self, depth: np.ndarray, fg_ds: np.ndarray, alpha: float,
               roi: np.ndarray | None = None) -> None:
        """Slow EMA on pixels well away from any object; fills unknown pixels."""
        h, w = depth.shape
        busy = cv2.resize(cv2.dilate(fg_ds.astype(np.uint8), K5, iterations=2), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        d = depth.astype(np.float32)
        ok = (d > 0) & ~busy
        if roi is not None:
            ok &= roi
        unknown = ok & (self.bg == 0)
        self.bg[ok] += alpha * (d[ok] - self.bg[ok])
        self.bg[unknown] = d[unknown]


@dataclass
class Blob:
    bbox: tuple            # x, y, w, h in full-resolution pixels
    area: int              # full-resolution pixel area (approx.)
    centroid: tuple        # full-resolution
    comp: np.ndarray       # bool mask on the downscaled grid, cropped to bbox_ds
    bbox_ds: tuple
    touches_edge: bool     # touches ROI / image boundary -> object may be cut off


def is_box_like(comp: np.ndarray, s: int, min_rectangularity: float, min_side_px: float) -> bool:
    """Box top faces fill their (rotated) bounding rectangle and are wide on both sides; depth-noise
    specks, slivers and ragged regions (people, belt edges) do not."""
    pts = cv2.findNonZero(comp.astype(np.uint8))
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    rw, rh = rw + 1, rh + 1  # pixel-centre extents -> pixel extents
    return min(rw, rh) * s >= min_side_px and len(pts) / (rw * rh) >= min_rectangularity


def segment(fg: np.ndarray, s: int, min_area_px: int, roi_edge_ds: np.ndarray,
            min_rectangularity: float = 0.0, min_side_px: float = 0.0) -> list[Blob]:
    n, labels, stats, cents = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a * s * s < min_area_px:
            continue
        comp = labels[y:y + h, x:x + w] == i
        if not is_box_like(comp, s, min_rectangularity, min_side_px):
            continue
        edge = bool((comp & roi_edge_ds[y:y + h, x:x + w]).any())
        blobs.append(Blob((x * s, y * s, w * s, h * s), int(a * s * s), (cents[i][0] * s, cents[i][1] * s),
                          comp, (x, y, w, h), edge))
    return blobs


class BoxModel:
    """YOLO box segmenter (tools/train_box_model.py), run on the CPU through OpenVINO."""

    def __init__(self, path, conf: float, imgsz: int):
        from ultralytics import YOLO  # heavy import: only when the model is enabled
        self.model, self.conf, self.imgsz = YOLO(str(path), task="segment"), conf, imgsz

    def detect(self, bgr: np.ndarray) -> list[tuple]:
        """Full-resolution [((x0, y0, x1, y1), outline Nx2 int32, score)]."""
        r = self.model(bgr, imgsz=self.imgsz, device="cpu", conf=self.conf, verbose=False)[0]
        if r.masks is None:
            return []
        return [(tuple(b), p.astype(np.int32), c)
                for b, p, c in zip(r.boxes.xyxy.tolist(), r.masks.xy, r.boxes.conf.tolist())]


def draw_detections(img: np.ndarray, dets: list[tuple]) -> None:
    """Model output: red bounding box, green outline, score."""
    for (x0, y0, x1, y1), outline, score in dets:
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
        if len(outline) >= 3:
            cv2.polylines(img, [outline], True, (0, 255, 0), 2)
        cv2.putText(img, f"box {score:.2f}", (int(x0), max(15, int(y0) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2, cv2.LINE_AA)


def confirmed_by_model(blobs: list[Blob], dets: list[tuple], min_cover: float) -> list[Blob]:
    """Keep depth blobs that contain most of a model box. Measured against the model box, not the blob:
    a hand holding the box makes the blob bigger, and flat look-alikes (tiles, screens) have no blob."""
    keep = []
    for b in blobs:
        x, y, w, h = b.bbox
        for (x0, y0, x1, y1), *_ in dets:
            iw = max(0.0, min(x + w, x1) - max(x, x0))
            ih = max(0.0, min(y + h, y1) - max(y, y0))
            if iw * ih >= min_cover * (x1 - x0) * (y1 - y0):
                keep.append(b)
                break
    return keep


def roi_edge(roi_ds: np.ndarray) -> np.ndarray:
    pad = np.pad(roi_ds, 1, constant_values=False).astype(np.uint8)
    return (roi_ds & ~cv2.erode(pad, K3)[1:-1, 1:-1].astype(bool))


_track_ids = itertools.count(1)


@dataclass
class Track:
    tid: int
    blob: Blob
    first_index: int
    last_index: int
    first_time: float
    last_time: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    recorded: bool = False          # already saved: never triggers another recording (dedup)
    event_id: int | None = None
    object_id: int | None = None
    data: dict = field(default_factory=dict)  # analysis state (samples, keyframes)


class Tracker:
    """Greedy nearest-centroid tracker. A track is confirmed after `trigger_frames` consecutive hits
    (temporal filter) and finished after `exit_frames` consecutive misses (debounce on exit)."""

    def __init__(self, trigger_frames: int, exit_frames: int, max_dist: float):
        self.trigger_frames, self.exit_frames, self.max_dist = trigger_frames, exit_frames, max_dist
        self.tracks: list[Track] = []

    def update(self, blobs: list[Blob], index: int, t: float):
        pairs = sorted(
            ((np.hypot(b.centroid[0] - tr.blob.centroid[0], b.centroid[1] - tr.blob.centroid[1]), ti, bi)
             for ti, tr in enumerate(self.tracks) for bi, b in enumerate(blobs)), key=lambda p: p[0])
        used_t, used_b = set(), set()
        for dist, ti, bi in pairs:
            if dist > self.max_dist or ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            tr = self.tracks[ti]
            tr.blob, tr.last_index, tr.last_time, tr.misses = blobs[bi], index, t, 0
            tr.hits += 1
            tr.confirmed |= tr.hits >= self.trigger_frames
        finished, keep = [], []
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.misses += 1
                if not tr.confirmed:
                    continue  # unconfirmed blip: drop silently
                if tr.misses > self.exit_frames:
                    finished.append(tr)
                    continue
            keep.append(tr)
        for bi, b in enumerate(blobs):
            if bi not in used_b:
                keep.append(Track(next(_track_ids), b, index, index, t, t, confirmed=self.trigger_frames <= 1))
        self.tracks = keep
        return [tr for tr in keep if tr.misses == 0], finished

    def flush(self):
        out, self.tracks = [t for t in self.tracks if t.confirmed], []
        return out
