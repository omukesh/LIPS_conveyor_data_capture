"""3D helpers: deprojection with camera intrinsics, belt-plane fitting, PLY output. Units: millimetres."""
from __future__ import annotations

import numpy as np

from conveyor.camera import Intrinsics


def deproject(us: np.ndarray, vs: np.ndarray, z: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Pixel (u, v) + depth z (mm) -> N x 3 camera-frame points (X right, Y down, Z forward)."""
    # shortcut: lens distortion ignored (AE400 colour distortion is small and the coefficients are
    # recorded in metadata); undistort here if validation shows errors growing towards the image edge.
    z = z.astype(np.float64)
    return np.stack([(us - intr.cx) * z / intr.fx, (vs - intr.cy) * z / intr.fy, z], 1)


def depth_to_points(depth: np.ndarray, intr: Intrinsics, mask: np.ndarray | None = None, stride: int = 1):
    d = depth[::stride, ::stride]
    valid = d > 0
    if mask is not None:
        valid &= mask[::stride, ::stride]
    vs, us = np.nonzero(valid)
    return deproject(us * stride, vs * stride, d[valid], intr), (vs * stride, us * stride)


def fit_plane(points: np.ndarray, iters: int = 300, thresh_mm: float = 6.0, seed: int = 0):
    """RANSAC + least-squares refine. Returns (n, d, inlier_fraction, rms) with height(p) = n.p + d,
    oriented so the camera (origin) is on the positive side, i.e. d = camera-to-plane distance."""
    rng = np.random.default_rng(seed)
    if len(points) > 30000:
        points = points[rng.choice(len(points), 30000, replace=False)]
    if len(points) < 100:
        raise ValueError("not enough valid depth points to fit the belt plane")
    best_inl, best_count = None, -1
    for _ in range(iters):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        inl = np.abs(points @ n - n @ p[0]) < thresh_mm
        if inl.sum() > best_count:
            best_inl, best_count = inl, inl.sum()
    q = points[best_inl]
    c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][-1]
    d = -n @ c
    if d < 0:
        n, d = -n, -d
    res = q @ n + d
    return n, float(d), float(best_count / len(points)), float(np.sqrt(np.mean(res ** 2)))


def plane_basis(n: np.ndarray):
    """Orthonormal in-plane axes: e1 = image-x projected onto the belt, e2 = n x e1."""
    x = np.array([1.0, 0, 0])
    e1 = x - (x @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def tilt_deg(n: np.ndarray) -> float:
    """Angle between the optical axis and the belt normal (0 = looking straight down)."""
    return float(np.degrees(np.arccos(abs(n[2]))))


def write_ply(path, xyz: np.ndarray, rgb: np.ndarray | None = None) -> None:
    """Binary little-endian PLY, float32 xyz in millimetres (+ uint8 rgb)."""
    n = len(xyz)
    props = "property float x\nproperty float y\nproperty float z\n"
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if rgb is not None:
        props += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        dt += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    arr = np.empty(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = (f"ply\nformat binary_little_endian 1.0\ncomment units mm, camera frame (X right, Y down, Z forward)\n"
              f"element vertex {n}\n{props}end_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
