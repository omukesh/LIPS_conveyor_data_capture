"""Per-object measurements: full-resolution mask, depth statistics, L/W/H on the calibrated belt plane,
colour/appearance statistics, and aggregation over the frames an object was seen in."""
from __future__ import annotations

import cv2
import numpy as np

from conveyor.camera import Frame, Intrinsics
from conveyor.detection import Blob
from conveyor.geometry import deproject, plane_basis

K5 = np.ones((5, 5), np.uint8)


def full_res_mask(frame: Frame, bg: np.ndarray, blob: Blob, s: int, min_h: float, max_h: float):
    """Refine the coarse detection blob with full-resolution depth. Returns (bool mask crop, (x0, y0))."""
    H, W = frame.depth.shape
    x, y, w, h = blob.bbox
    X0, Y0, X1, Y1 = max(0, x - s), max(0, y - s), min(W, x + w + s), min(H, y + h + s)
    coarse = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    up = cv2.resize(blob.comp.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    cy, cx = y - Y0, x - X0
    coarse[cy:cy + h, cx:cx + w] = up[:Y1 - Y0 - cy, :X1 - X0 - cx]
    grown = cv2.dilate(coarse, np.ones((2 * s + 1, 2 * s + 1), np.uint8))
    d = frame.depth[Y0:Y1, X0:X1].astype(np.float32)
    b = bg[Y0:Y1, X0:X1]
    diff = b - d
    fine = ((d > 0) & (b > 0) & (diff > min_h) & (diff < max_h)).astype(np.uint8) & grown
    fine |= (d == 0).astype(np.uint8) & coarse  # no-depth areas the detector judged part of the object (tape)
    fine = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, K5)
    # fill interior holes (missing depth on tape/print) so the object mask is solid
    cnts, _ = cv2.findContours(fine, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fine)
    if cnts:
        amax = max(cv2.contourArea(c) for c in cnts)
        cv2.drawContours(filled, [c for c in cnts if cv2.contourArea(c) >= 0.1 * amax], -1, 1, cv2.FILLED)
    return filled.astype(bool), (X0, Y0)


def measure(frame: Frame, mask: np.ndarray, off: tuple, plane: tuple, intr: Intrinsics, mcfg: dict,
            truncated: bool) -> dict | None:
    """Geometry of one object in one frame. plane = (n, d): height above belt = n.p + d."""
    x0, y0 = off
    h, w = mask.shape
    d = frame.depth[y0:y0 + h, x0:x0 + w]
    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=mcfg["edge_erode_px"]).astype(bool)
    if er.sum() < 50:
        er = mask
    valid = er & (d > 0)
    if valid.sum() < 50:
        return None
    vs, us = np.nonzero(valid)
    z = d[valid]
    P = deproject(us + x0, vs + y0, z, intr)
    n, dd = plane
    hgt = P @ n + dd
    h_top = np.percentile(hgt, 95)
    top = hgt >= h_top - mcfg["top_face_tol_mm"]
    Ptop = P[top]
    height = float(np.median(hgt[top]))
    planarity = float(np.std(hgt[top]))
    e1, e2 = plane_basis(n)
    uv = np.stack([Ptop @ e1, Ptop @ e2], 1).astype(np.float32)
    (rc_u, rc_v), (a, b), ang = cv2.minAreaRect(uv)
    length, width = max(a, b), min(a, b)
    hull_area = cv2.contourArea(cv2.convexHull(uv)) if len(uv) >= 3 else 0.0
    rect_fill = float(hull_area / (a * b)) if a * b > 0 else 0.0
    # 3D oriented bounding box corners (camera frame, mm): rectangle on the belt lifted to the top height
    origin = -dd * n
    box2d = cv2.boxPoints(((rc_u, rc_v), (a, b), ang))
    corners = [origin + p[0] * e1 + p[1] * e2 + k * n for k in (0.0, height) for p in box2d]
    angle_to_belt = float((ang if a >= b else ang + 90) % 180)

    valid_frac = float((mask & (d > 0)).sum() / max(1, mask.sum()))
    top_frac = float(top.sum() / len(hgt))
    c_valid = np.clip((valid_frac - 0.5) / 0.4, 0, 1)
    c_planar = np.clip(1 - (planarity - 3) / 12, 0.1, 1)
    c_top = np.clip(top_frac / 0.3, 0, 1)
    c_shape = np.clip((rect_fill - 0.5) / 0.35, 0.1, 1)  # non-box shapes (bags) score low
    conf = float(c_valid * c_planar * c_top * c_shape * (0.3 if truncated else 1.0))
    zs = z.astype(np.float64)
    ys, xs = np.nonzero(mask)
    return {
        "frame_index": frame.index,
        "timestamp": frame.wall_time,
        "length_mm": float(length), "width_mm": float(width), "height_mm": height,
        "angle_to_belt_axis_deg": angle_to_belt,
        "depth_mm": {"min": float(zs.min()), "max": float(zs.max()), "mean": float(zs.mean()),
                     "median": float(np.median(zs)), "std": float(zs.std()),
                     "p5": float(np.percentile(zs, 5)), "p95": float(np.percentile(zs, 95))},
        "distance_to_camera_mm": float(np.median(np.linalg.norm(Ptop, axis=1))),
        "top_surface_depth_mm": float(np.median(Ptop[:, 2])),
        "height_above_belt_plane_mm": height,
        "belt_position_mm": {"along": float(rc_u), "across": float(rc_v)},
        "centroid_camera_mm": [float(v) for v in Ptop.mean(0)],
        "bbox_px": [int(x0 + xs.min()), int(y0 + ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
        "pixel_area": int(mask.sum()),
        "bbox3d_corners_camera_mm": [[float(v) for v in c] for c in corners],
        "quality": {"valid_depth_fraction": valid_frac, "top_face_fraction": top_frac,
                    "top_face_planarity_mm": planarity, "rect_fill": rect_fill, "truncated": truncated,
                    "n_points": int(len(P))},
        "confidence": conf,
    }


# ---------------------------------------------------------------- colour / appearance
COLOR_NAMES = ["black", "white", "gray", "brown", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"]


def name_pixels(hsv: np.ndarray) -> np.ndarray:
    """OpenCV HSV (H 0-180) -> index into COLOR_NAMES."""
    H, S, V = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    out = np.full(len(hsv), COLOR_NAMES.index("red"))
    for name, lo, hi in (("orange", 5, 22), ("yellow", 22, 35), ("green", 35, 85), ("cyan", 85, 100),
                         ("blue", 100, 130), ("purple", 130, 150), ("pink", 150, 170)):
        out[(H >= lo) & (H < hi)] = COLOR_NAMES.index(name)
    out[(H >= 5) & (H < 25) & (V <= 210) & (S >= 60)] = COLOR_NAMES.index("brown")
    grey = S < 45
    out[grey] = COLOR_NAMES.index("gray")
    out[grey & (V > 170)] = COLOR_NAMES.index("white")
    out[V < 50] = COLOR_NAMES.index("black")
    return out


def color_stats(color: np.ndarray, mask: np.ndarray, off: tuple, depth_valid_frac: float, k: int = 3,
                seed: int = 0) -> dict:
    x0, y0 = off
    h, w = mask.shape
    crop = color[y0:y0 + h, x0:x0 + w]
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if m.sum() < 30:
        m = mask
    px = crop[m]
    rng = np.random.default_rng(seed)
    if len(px) > 20000:
        px = px[rng.choice(len(px), 20000, replace=False)]
    rgb = px[:, ::-1].astype(np.float32)
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    names = name_pixels(hsv)
    pct = {n: float((names == i).mean()) for i, n in enumerate(COLOR_NAMES) if (names == i).any()}
    sample = rgb[rng.choice(len(rgb), min(4000, len(rgb)), replace=False)]
    kk = min(k, len(sample))
    _, lab, centers = cv2.kmeans(sample, kk, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab.ravel(), minlength=kk)
    c_hsv = cv2.cvtColor(centers[:, ::-1].astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    dom = sorted(({"rgb": [int(v) for v in centers[i]], "fraction": float(counts[i] / counts.sum()),
                   "name": COLOR_NAMES[name_pixels(c_hsv[i:i + 1])[0]]} for i in range(kk)),
                 key=lambda c: -c["fraction"])
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)[m]
    edges = cv2.Canny(gray, 60, 150)[m] > 0
    specular = float(((hsv[:, 2] >= 250) & (hsv[:, 1] < 30)).mean())  # saturated highlights
    edge_density = float(edges.mean())
    return {
        "mean_rgb": [float(v) for v in rgb.mean(0)], "std_rgb": [float(v) for v in rgb.std(0)],
        "median_rgb": [float(v) for v in np.median(rgb, 0)],
        "mean_hsv": [float(v) for v in hsv.mean(0)],
        "hist_h18": _hist(hsv[:, 0], 18, 180), "hist_s8": _hist(hsv[:, 1], 8, 256),
        "hist_v8": _hist(hsv[:, 2], 8, 256),
        "hist_rgb16": {c: _hist(rgb[:, i], 16, 256) for i, c in enumerate("rgb")},
        "color_name_fractions": pct,
        "dominant_colors": dom,
        "dominant_color": dom[0]["name"],
        "texture": {"laplacian_var": float(lap.var()), "edge_density": edge_density,
                    "gray_std": float(gray[m].std())},
        "specular_fraction": specular,
        "packaging_class": packaging_class(pct, specular, depth_valid_frac, edge_density),
    }


def _hist(values, bins: int, top: int) -> list:
    return (np.histogram(values, bins, (0, top))[0] / max(1, len(values))).tolist()


def packaging_class(pct: dict, specular: float, valid_frac: float, edge_density: float) -> str:
    """Heuristic appearance label for dataset filtering, not ground truth."""
    if valid_frac < 0.7 or specular > 0.15:
        return "transparent_or_reflective"
    big = [n for n, f in pct.items() if f >= 0.1]
    if edge_density > 0.06 and len(big) >= 2:
        return "printed"
    for n, label in (("brown", "brown_cardboard"), ("white", "white"), ("black", "black")):
        if pct.get(n, 0) >= 0.5:
            return label
    return "colored"


def aggregate(samples: list[dict]) -> dict:
    """Combine per-frame measurements. Untruncated, confident samples are preferred."""
    good = [s for s in samples if not s["quality"]["truncated"] and s["confidence"] >= 0.2] or samples
    L, W, H = (np.array([s[k] for s in good]) for k in ("length_mm", "width_mm", "height_mm"))
    stab = float(np.clip(1 - (L.std() + W.std() + H.std()) / max(1.0, 0.1 * (L.mean() + W.mean() + H.mean())),
                         0.2, 1))
    conf = float(np.median([s["confidence"] for s in good]) * stab)
    return {"length_mm": float(np.median(L)), "width_mm": float(np.median(W)), "height_mm": float(np.median(H)),
            "std_mm": {"length": float(L.std()), "width": float(W.std()), "height": float(H.std())},
            "n_samples_used": len(good), "n_samples_total": len(samples),
            "fully_visible": any(not s["quality"]["truncated"] for s in samples),
            "confidence": conf}
