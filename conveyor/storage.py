"""Unique IDs, disk monitoring, retention and dataset export."""
from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import threading
import time
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)


def atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=float))
    os.replace(tmp, path)


class IdAllocator:
    """Monotonic event/object IDs persisted across restarts, so IDs never repeat in the dataset."""

    def __init__(self, path: Path):
        self.path, self._lock = path, threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._state = json.loads(path.read_text()) if path.exists() else {}

    def next(self, kind: str) -> int:
        with self._lock:
            v = self._state.get(kind, 0) + 1
            self._state[kind] = v
            atomic_write_json(self.path, self._state)
            return v


def event_dirs(root: Path) -> list[Path]:
    """All Event_* folders, oldest first (by event id)."""
    if not root.exists():
        return []
    events = (p for p in root.glob("*/*Event_*") if p.is_dir())

    def order(path: Path) -> tuple:
        event_part = path.name.split("Event_", 1)[-1].split("_", 1)[0]
        try:
            return path.parent.name, (0, int(event_part))
        except ValueError:
            return path.parent.name, (1, path.name)

    return sorted(events, key=order)


def mark_interrupted(root: Path) -> list[str]:
    """Events cut off by a hard kill / power loss have no metadata.json: label them so dataset
    loaders can tell them apart. Their frames and depth up to the cut are still valid."""
    fixed = []
    for p in event_dirs(root):
        if not (p / "metadata.json").exists():
            event_part = p.name.split("Event_", 1)[-1].split("_", 1)[0]
            try:
                event_id = int(event_part)
            except ValueError:
                event_id = None
            mode = "manual" if p.name.startswith("Manual_") else "automatic"
            atomic_write_json(p / "metadata.json", {"event_id": event_id, "capture_mode": mode,
                                                    "end_reason": "interrupted",
                                                    "note": "process stopped while recording; see RGB/frames.csv"})
            fixed.append(p.name)
    return fixed


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


class Housekeeper:
    def __init__(self, root: Path, scfg: dict):
        self.root, self.cfg = root, scfg
        self._sizes: dict[str, int] = {}  # cache: finished events never change

    def used_bytes(self, active: Path | None = None) -> int:
        total = 0
        for p in event_dirs(self.root):
            if p == active:
                continue
            if p.name not in self._sizes:
                self._sizes[p.name] = dir_size(p)
            total += self._sizes[p.name]
        return total

    def check(self, active: Path | None = None) -> dict:
        """Apply retention; returns storage status. Deletes only when configured to."""
        self.root.mkdir(parents=True, exist_ok=True)
        c = self.cfg
        deleted = []
        if c["retention_days"] > 0:
            cutoff = time.time() - c["retention_days"] * 86400
            for p in event_dirs(self.root):
                if p != active and p.stat().st_mtime < cutoff:
                    deleted.append(self._delete(p))
        if c["delete_oldest_when_full"]:
            for p in event_dirs(self.root):
                over = c["max_storage_gb"] > 0 and self.used_bytes(active) > c["max_storage_gb"] * 1e9
                low = shutil.disk_usage(self.root).free < c["min_free_gb"] * 1e9
                if p == active or not (over or low):
                    break
                deleted.append(self._delete(p))
        free = shutil.disk_usage(self.root).free
        used = self.used_bytes(active)
        return {"free_gb": free / 1e9, "used_gb": used / 1e9, "n_events": len(event_dirs(self.root)),
                "recording_allowed": free >= c["min_free_gb"] * 1e9
                and not (c["max_storage_gb"] > 0 and used > c["max_storage_gb"] * 1e9),
                "deleted": deleted}

    def _delete(self, p: Path) -> str:
        log.warning("retention: deleting %s", p)
        shutil.rmtree(p, ignore_errors=True)
        self._sizes.pop(p.name, None)
        if p.parent.exists() and not any(p.parent.iterdir()):
            p.parent.rmdir()
        return p.name


INDEX_FIELDS = ["object_id", "event_id", "capture_time", "length_mm", "width_mm", "height_mm", "confidence",
                "fully_visible", "dominant_color", "packaging_class", "mean_depth_mm", "min_depth_mm",
                "max_depth_mm", "distance_to_camera_mm", "duration_s", "path"]


def export_dataset(root: Path, out_dir: Path, day: str | None = None, make_zip: bool = False) -> Path:
    """Write a flat CSV index of every object (optionally one day only) and optionally zip that data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    index = out_dir / f"index_{day or 'all'}_{stamp}.csv"
    events = [p for p in event_dirs(root) if day is None or p.parent.name == day]
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, INDEX_FIELDS)
        w.writeheader()
        for ev in events:
            for meta_path in sorted(ev.glob("Objects/Object_*/metadata.json")):
                m = json.loads(meta_path.read_text())
                dims, col, dep = m["dimensions"], m["color"], m["depth_mm"]
                w.writerow({"object_id": m["object_id"], "event_id": m["event_id"],
                            "capture_time": m["capture_time"], "length_mm": round(dims["length_mm"], 1),
                            "width_mm": round(dims["width_mm"], 1), "height_mm": round(dims["height_mm"], 1),
                            "confidence": round(dims["confidence"], 3), "fully_visible": dims["fully_visible"],
                            "dominant_color": col["dominant_color"], "packaging_class": col["packaging_class"],
                            "mean_depth_mm": round(dep["mean"], 1), "min_depth_mm": dep["min"],
                            "max_depth_mm": dep["max"], "distance_to_camera_mm": round(m["distance_to_camera_mm"], 1),
                            "duration_s": round(m["visible_duration_s"], 2),
                            "path": str(meta_path.parent.relative_to(root))})
    if make_zip:
        zpath = index.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # PNG/MP4 are already compressed
            z.write(index, index.name)
            for ev in events:
                for f in ev.rglob("*"):
                    if f.is_file():
                        z.write(f, f.relative_to(root))
        return zpath
    return index
