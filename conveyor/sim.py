"""Synthetic conveyor scene: tilted camera over a flat belt, cuboid boxes moving along it.

World frame: x along the belt (direction of travel), y across, z up; belt surface is z = 0.
Depth is ray-cast exactly (belt plane + oriented boxes via slab test), then noise and holes are added,
so measurement code can be checked against known L/W/H.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from conveyor.camera import Intrinsics

AE400_FX_1280 = 913.4  # measured on the site unit at 1280x720 (3d cuboid log)


@dataclass
class SimBox:
    size: tuple                 # L (along x), W (across), H  in mm
    color_bgr: tuple = (60, 110, 170)   # brown cardboard
    t_enter: float = 0.0        # s
    speed: float = 300.0        # mm/s
    y: float = 200.0            # across-belt centre, mm (200 = centre of view at default tilt)
    yaw_deg: float = 0.0
    x0: float = -1100.0         # start x (off screen)
    stop_at_x: float | None = None
    stop_s: float = 0.0
    reflective: bool = False    # punches depth holes into the top face
    printed: bool = False       # adds a print pattern to the top face

    def x_at(self, t: float):
        dt = t - self.t_enter
        if dt < 0:
            return None
        x = self.x0 + self.speed * dt
        if self.stop_at_x is not None and x >= self.stop_at_x:
            t_reach = (self.stop_at_x - self.x0) / self.speed
            extra = dt - t_reach - self.stop_s
            return self.stop_at_x if extra < 0 else self.stop_at_x + self.speed * extra
        return x


@dataclass
class SimScene:
    width: int = 640
    height: int = 360
    fps: int = 30
    cam_height: float = 1000.0
    tilt_deg: float = 12.0
    boxes: list = field(default_factory=list)
    duration: float = 10.0
    noise_mm: float = 1.5
    hole_frac: float = 0.003
    rail: bool = True
    seed: int = 0

    def __post_init__(self):
        f = AE400_FX_1280 * self.width / 1280
        self.intrinsics = Intrinsics(f, f, self.width / 2, self.height / 2, self.width, self.height, source="sim")
        t = math.radians(self.tilt_deg)
        X = np.array([1.0, 0, 0])
        Y0, Z0 = np.array([0, -1.0, 0]), np.array([0, 0, -1.0])
        Y = math.cos(t) * Y0 + math.sin(t) * Z0
        Z = -math.sin(t) * Y0 + math.cos(t) * Z0
        self.R = np.stack([X, Y, Z], 1)  # world_from_camera rotation
        self.C = np.array([0, 0, self.cam_height])
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        dc = np.stack([(u - self.width / 2) / f, (v - self.height / 2) / f, np.ones_like(u, float)], -1)
        self.rays = dc @ self.R.T  # world directions, camera-z component = 1 so t == camera depth
        self.t_belt = -self.C[2] / self.rays[..., 2]
        rng = np.random.default_rng(self.seed)
        tex = cv2.GaussianBlur(rng.normal(0, 1, (self.height, self.width)).astype(np.float32), (0, 0), 3)
        self.belt_color = np.clip(70 + 25 * tex, 0, 255)[..., None].repeat(3, 2).astype(np.float32)
        self.rng = rng
        # noise banks reused across frames: per-frame full-size normal draws dominated render time
        self._cnoise = rng.normal(0, 4, (4, self.height, self.width, 3)).astype(np.float32)
        self._dnoise = rng.normal(0, 1, (4, self.height, self.width)).astype(np.float32)
        if self.rail:  # long raised white rail near the bottom edge (static, so baked into the background)
            r = self.rays[int(self.height * 0.93), self.width // 2]
            y_rail = (self.C + self.t_belt[int(self.height * 0.93), self.width // 2] * r)[1]
            self._draw(self.t_belt, self.belt_color, None, (0.0, y_rail, 6000.0, 60.0, 90.0, 0.0, (225, 228, 230)))

    def plane_cam(self):
        """Belt plane in camera coords: height(p) = n . p + d (mm)."""
        return self.R.T @ np.array([0, 0, 1.0]), self.cam_height

    def roi_polygon(self):
        """Belt area excluding the rail (bottom 15%)."""
        w, h = self.width, self.height
        return [[0, 0], [w - 1, 0], [w - 1, int(h * 0.85)], [0, int(h * 0.85)]]

    def _window(self, cx, cy, L, W, H, yaw):
        """Image rectangle covering the box's projection (ray-cast only there)."""
        c, s = math.cos(yaw), math.sin(yaw)
        pts = np.array([[cx + c * a - s * b, cy + s * a + c * b, z] for a in (-L / 2, L / 2)
                        for b in (-W / 2, W / 2) for z in (0, H)])
        pc = (pts - self.C) @ self.R  # camera coords
        if (pc[:, 2] <= 1).any():
            return 0, self.height, 0, self.width
        f, i = self.intrinsics.fx, self.intrinsics
        u, v = f * pc[:, 0] / pc[:, 2] + i.cx, f * pc[:, 1] / pc[:, 2] + i.cy
        x0, x1 = max(0, int(u.min()) - 2), min(self.width, int(u.max()) + 3)
        y0, y1 = max(0, int(v.min()) - 2), min(self.height, int(v.max()) + 3)
        return (y0, y1, x0, x1) if x0 < x1 and y0 < y1 else None

    def _draw(self, depth, color, holes, obj, reflective=False, printed=False):
        cx, cy, L, W, H, yaw, col = obj
        win = self._window(cx, cy, L, W, H, yaw)
        if win is None:
            return
        y0, y1, x0, x1 = win
        c, s = math.cos(-yaw), math.sin(-yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        o = Rz @ (self.C - np.array([cx, cy, 0]))
        d = self.rays[y0:y1, x0:x1] @ Rz.T
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        lo, hi = np.array([-L / 2, -W / 2, 0]), np.array([L / 2, W / 2, H])
        t1, t2 = (lo - o) / d, (hi - o) / d
        tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
        tnear, tfar = tmin.max(-1), tmax.min(-1)
        top = tmin.argmax(-1) == 2
        local = o + tnear[..., None] * d
        dz, cz = depth[y0:y1, x0:x1], color[y0:y1, x0:x1]  # views: writes go into the frame
        m = (tnear <= tfar) & (tfar > 0) & (tnear < dz)
        dz[m] = tnear[m]
        base = np.array(col, np.float32) * np.where(top, 1.0, 0.7)[..., None]
        if printed:
            stripe = ((np.floor(local[..., 0] / 40) + np.floor(local[..., 1] / 40)) % 2 == 0) & top
            base = np.where(stripe[..., None], np.array([200, 60, 30], np.float32), base)
        cz[m] = base[m]
        if reflective:  # specular tape: no depth, saturated colour in a band across the top face
            band = top & m & (np.abs(local[..., 1]) < W * 0.2)
            holes[y0:y1, x0:x1] |= band
            cz[band] = 255

    def render(self, t: float):
        depth = self.t_belt.copy()
        color = self.belt_color.copy()
        holes = self.rng.random(depth.shape, dtype=np.float32) < self.hole_frac
        for b in self.boxes:
            x = b.x_at(t)
            if x is not None and -2500 < x < 2500:
                self._draw(depth, color, holes, (x, b.y, *b.size, math.radians(b.yaw_deg), b.color_bgr),
                           b.reflective, b.printed)
        k = self.rng.integers(4)
        color += self._cnoise[k]
        z = depth + self._dnoise[(k + 1) % 4] * self.noise_mm * (depth / 1000.0) ** 2
        z[holes | ~np.isfinite(z)] = 0
        return np.clip(color, 0, 255).astype(np.uint8), np.clip(z, 0, 65535).astype(np.uint16)


def _scene(width, height, fps, boxes, duration, **kw):
    return SimScene(width=width, height=height, fps=fps, boxes=boxes, duration=duration, **kw)


SCENARIOS = {
    "empty": lambda: dict(boxes=[], duration=8),
    "small": lambda: dict(boxes=[SimBox((150, 100, 80), t_enter=2)], duration=12),
    "medium": lambda: dict(boxes=[SimBox((300, 220, 180), t_enter=2)], duration=13),
    "large": lambda: dict(boxes=[SimBox((500, 380, 300), t_enter=2)], duration=14),
    "consecutive": lambda: dict(boxes=[SimBox((300, 200, 150), t_enter=2),
                                       SimBox((250, 250, 120), t_enter=4.5, y=260, color_bgr=(230, 230, 230))],
                                duration=16),
    "stopped": lambda: dict(boxes=[SimBox((300, 200, 150), t_enter=1, stop_at_x=0, stop_s=4)], duration=16),
    "slow": lambda: dict(boxes=[SimBox((300, 200, 150), t_enter=1, speed=120)], duration=22),
    "colors": lambda: dict(boxes=[SimBox((280, 200, 140), t_enter=1, color_bgr=(60, 110, 170)),
                                  SimBox((280, 200, 140), t_enter=6, color_bgr=(235, 235, 235)),
                                  SimBox((280, 200, 140), t_enter=11, color_bgr=(30, 30, 30)),
                                  SimBox((280, 200, 140), t_enter=16, color_bgr=(200, 80, 20))], duration=27),
    "reflective": lambda: dict(boxes=[SimBox((320, 240, 160), t_enter=1, reflective=True, printed=True)],
                               duration=12),
    "mixed": lambda: dict(boxes=[SimBox((300, 220, 180), t_enter=1, yaw_deg=20),
                                 SimBox((150, 100, 80), t_enter=3, y=100, color_bgr=(235, 235, 235)),
                                 SimBox((420, 300, 250), t_enter=9, y=240, printed=True),
                                 SimBox((250, 180, 120), t_enter=15, stop_at_x=100, stop_s=3, reflective=True)],
                          duration=30),
}


def make_scenario(name: str, width=640, height=360, fps=30, **kw) -> SimScene:
    return _scene(width, height, fps, **{**SCENARIOS[name](), **kw})
