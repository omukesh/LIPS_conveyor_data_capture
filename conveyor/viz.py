"""Display helpers (dashboard + saved visualizations). Never used for stored measurement data."""
from __future__ import annotations

import cv2
import numpy as np

LABEL_COLORS = np.array([[40, 40, 40], [60, 200, 60], [200, 120, 40], [0, 0, 220]], np.uint8)  # BGR


def colorize_depth(depth: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    valid = depth > 0
    if lo is None or hi is None:
        vals = depth[valid]
        lo, hi = (np.percentile(vals, 2), np.percentile(vals, 98)) if vals.size else (0, 1)
    norm = np.clip((depth.astype(np.float32) - lo) / max(1.0, hi - lo), 0, 1)
    img = cv2.applyColorMap((255 - norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~valid] = 0
    return img


def label_map(depth: np.ndarray, obj: np.ndarray, fg_ds: np.ndarray) -> np.ndarray:
    """0 belt/background, 1 this object, 2 other objects, 3 invalid depth."""
    h, w = depth.shape
    other = cv2.resize(fg_ds.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) & ~obj
    lab = np.zeros((h, w), np.uint8)
    lab[other] = 2
    lab[obj] = 1
    lab[depth == 0] = 3
    return lab


# analysis.measure corner order: 0-3 rectangle on the belt, 4-7 the same rectangle lifted to the box top
BOX3D_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def project_points(P_mm, intr) -> np.ndarray | None:
    """Camera-frame points (mm, X right, Y down, Z forward) -> int pixel coords; None if any is behind the camera."""
    P = np.asarray(P_mm, np.float64)
    if (P[:, 2] <= 1).any():
        return None
    return np.round(np.stack([P[:, 0] * intr.fx / P[:, 2] + intr.cx, P[:, 1] * intr.fy / P[:, 2] + intr.cy], 1)).astype(np.int32)


def draw_box3d(img, pts: np.ndarray, color=(0, 255, 0)) -> None:
    """3D box from 8 projected corners: belt-level edges thin, top face and verticals thick."""
    for a, b in BOX3D_EDGES:
        cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 1 if b < 4 else 2, cv2.LINE_AA)


def put_text(img, text, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
