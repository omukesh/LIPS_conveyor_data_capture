"""Frame sources.

AE400Camera  - LIPSedge AE400 over PoE via the LIPS OpenNI2 SDK (same path proven live in `3d cuboid`).
LipsRS2Camera - the same camera via the LIPS AE400/AE450 SDK 2.43 (realsense2.dll), camera.driver: realsense.
SimCamera    - synthetic belt + boxes (conveyor/sim.py) so the system runs and is tested without hardware.
ReplayCamera - replays an Event_* folder recorded by this system (re-tune detection on real data).

Every source returns Frame objects with the RAW depth (uint16 millimetres, 0 = no measurement).
"""
from __future__ import annotations

import csv
import ctypes
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    pass


class EndOfStream(Exception):
    pass


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    radial: list = field(default_factory=list)      # k1..k6 (LIPS RadialDistortionCoeffs)
    tangential: list = field(default_factory=list)  # p1, p2
    source: str = "unknown"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Frame:
    color: np.ndarray   # H x W x 3, BGR uint8
    depth: np.ndarray   # H x W, uint16 millimetres, 0 = invalid. Registered to colour.
    index: int          # source frame counter
    ts_color_us: int    # device timestamps (microseconds)
    ts_depth_us: int
    wall_time: float    # host epoch seconds when the pair was received
    mono_ns: int = field(default_factory=time.monotonic_ns)

    @property
    def sync_delta_ms(self) -> float:
        return abs(self.ts_color_us - self.ts_depth_us) / 1000.0


# ---------------------------------------------------------------- LIPSedge AE400 (OpenNI2)
# Property ids and struct layouts from LIPSNICustomProperty.h (SDK 1.02, API 1.6.1); value types as
# used by the LIPS sample LIPSCameraMatrix/main.cpp (fx..cy are double).
LIPS_FOCAL_LENGTH_X, LIPS_FOCAL_LENGTH_Y = 200, 201
LIPS_PRINCIPAL_POINT_X, LIPS_PRINCIPAL_POINT_Y = 202, 203
LIPS_EXTRINSIC_TO_DEPTH, LIPS_EXTRINSIC_TO_COLOR = 220, 221
LIPS_RADIAL_DISTORTION, LIPS_TANGENTIAL_DISTORTION = 222, 223


class _Radial(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in ("k1", "k2", "k3", "k4", "k5", "k6")]


class _Tangential(ctypes.Structure):
    _fields_ = [("p1", ctypes.c_double), ("p2", ctypes.c_double)]


class _Extrinsic(ctypes.Structure):
    _fields_ = [("rotation", ctypes.c_float * 9), ("translation", ctypes.c_float * 3)]


class AE400Camera:
    def __init__(self, cfg: dict):
        self.cfg = cfg["camera"]
        self.intrinsics: Intrinsics | None = None
        self.info: dict = {"model": "LIPSedge AE400"}
        self._dev = self._color = self._depth = None
        self._count = 0
        self._ni = None

    def open(self) -> None:
        from openni import openni2  # imported here so sim/replay work on machines without the SDK
        self._ni = openni2
        c = self.cfg
        if c.get("ip_address"):
            os.environ["AE4_DEVICE_IP"] = c["ip_address"]  # LIPS driver reads this at initialize()
        try:
            openni2.initialize(c["openni_redist"])
            self._dev = openni2.Device.open_any()
            self._color = self._start(openni2.SENSOR_COLOR, openni2.PIXEL_FORMAT_RGB888)
            self._depth = self._start(openni2.SENSOR_DEPTH, openni2.PIXEL_FORMAT_DEPTH_1_MM)
            if c["register_depth_to_color"]:
                self._dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
            try:
                self._dev.set_depth_color_sync_enabled(True)
            except Exception:
                # Observed on this unit: driver rejects it while streaming. Pairs are matched by timestamp.
                log.warning("AE400 hardware depth/colour sync unavailable; pairing by timestamp")
            self.intrinsics = self._read_intrinsics()
            di = self._dev.get_device_info()
            self.info.update(uri=di.uri.decode(errors="replace"), vendor=di.vendor.decode(errors="replace"),
                             name=di.name.decode(errors="replace"), ip=os.environ.get("AE4_DEVICE_IP"),
                             extrinsic_depth_to_color=self._read_extrinsic())
            for _ in range(c["warmup_frames"]):
                self._read_pair()
            log.info("AE400 open: %s %dx%d@%d intrinsics=%s", self.info["uri"], c["width"], c["height"],
                     c["fps"], self.intrinsics.source)
        except Exception as e:
            self.close()
            raise CameraError(f"AE400 open failed: {e}") from e

    def _start(self, sensor, pixel_format):
        c = self.cfg
        stream = self._dev.create_stream(sensor)
        modes = stream.get_sensor_info().videoModes
        for m in modes:
            if (m.resolutionX, m.resolutionY, m.fps, m.pixelFormat) == (c["width"], c["height"], c["fps"], pixel_format):
                stream.set_video_mode(m)
                break
        else:
            avail = sorted({(m.resolutionX, m.resolutionY, m.fps) for m in modes if m.pixelFormat == pixel_format})
            raise CameraError(f"{c['width']}x{c['height']}@{c['fps']} not offered; available: {avail}")
        stream.start()
        return stream

    def _read_intrinsics(self) -> Intrinsics:
        w, h = self.cfg["width"], self.cfg["height"]
        s = self._color if self.cfg["register_depth_to_color"] else self._depth
        fov_fx = (w / 2) / math.tan(s.get_horizontal_fov() / 2)
        fov_fy = (h / 2) / math.tan(s.get_vertical_fov() / 2)
        fallback = Intrinsics(fov_fx, fov_fy, w / 2, h / 2, w, h, source="fov")

        def prop(pid, ctype):
            try:  # the python binding ignores the status code, so unsupported ids come back as zeros
                return s.get_property(pid, ctype)
            except Exception:
                return None

        vals = [prop(p, ctypes.c_double) for p in (LIPS_FOCAL_LENGTH_X, LIPS_FOCAL_LENGTH_Y,
                                                  LIPS_PRINCIPAL_POINT_X, LIPS_PRINCIPAL_POINT_Y)]
        if any(v is None for v in vals):
            log.warning("LIPS intrinsics properties unreadable; using FOV-derived intrinsics")
            return fallback
        fx, fy, cx, cy = (v.value for v in vals)
        plausible = (abs(fx / fov_fx - 1) < 0.15 and abs(fy / fov_fy - 1) < 0.15
                     and 0.3 * w < cx < 0.7 * w and 0.3 * h < cy < 0.7 * h)
        if not plausible:
            log.warning("LIPS intrinsics implausible (fx=%.1f fy=%.1f cx=%.1f cy=%.1f vs FOV fx=%.1f); using FOV",
                        fx, fy, cx, cy, fov_fx)
            return fallback
        rad, tan = prop(LIPS_RADIAL_DISTORTION, _Radial), prop(LIPS_TANGENTIAL_DISTORTION, _Tangential)
        return Intrinsics(fx, fy, cx, cy, w, h,
                          radial=[getattr(rad, k) for k, _ in _Radial._fields_] if rad else [],
                          tangential=[tan.p1, tan.p2] if tan else [], source="lips_properties")

    def _read_extrinsic(self):
        try:
            e = self._depth.get_property(LIPS_EXTRINSIC_TO_COLOR, _Extrinsic)
            return {"rotation": list(e.rotation), "translation": list(e.translation)}
        except Exception:
            return None

    def _read_pair(self):
        color, depth = self._color.read_frame(), self._depth.read_frame()
        # Streams free-run; re-read whichever is a frame behind (max 2 catch-ups). From 3d cuboid.
        lag_us = 750.0 * (1000.0 / self.cfg["fps"])
        for _ in range(2):
            if color.timestamp < depth.timestamp - lag_us:
                color = self._color.read_frame()
            elif depth.timestamp < color.timestamp - lag_us:
                depth = self._depth.read_frame()
            else:
                break
        return color, depth

    def read(self) -> Frame:
        if self._dev is None:
            raise CameraError("camera not open")
        try:
            if self._ni.wait_for_any_stream([self._depth], self.cfg["read_timeout_ms"] / 1000.0) is None:
                raise CameraError(f"no depth frame within {self.cfg['read_timeout_ms']} ms")
            c, d = self._read_pair()
            color = np.frombuffer(c.get_buffer_as_uint8(), np.uint8).reshape(c.height, c.width, 3)[:, :, ::-1].copy()
            depth = np.frombuffer(d.get_buffer_as_uint16(), np.uint16).reshape(d.height, d.width).copy()
        except CameraError:
            raise
        except Exception as e:
            raise CameraError(f"frame read failed: {e}") from e
        self._count += 1
        return Frame(color, depth, self._count, int(c.timestamp), int(d.timestamp), time.time(), time.monotonic_ns())

    def close(self) -> None:
        for s in (self._depth, self._color):
            if s is not None:
                try:
                    s.stop()
                except Exception:
                    pass
        self._depth = self._color = None
        if self._dev is not None:
            try:
                self._dev.close()
            except Exception:
                pass
            self._dev = None
            try:
                self._ni.unload()
            except Exception:
                pass


# ---------------------------------------------------------------- LIPSedge AE400 (LIPS RealSense SDK)
# The LIPS AE400/AE450 SDK 2.43 is a librealsense 2.43 fork that reaches the camera over Ethernet. Its Python
# wrapper only exists for Python 3.6, so this talks to its realsense2.dll through the plain C API with ctypes.
# Enum values and struct layouts are from that SDK's include/librealsense2/h/*.h.
RS2_STREAM_DEPTH, RS2_STREAM_COLOR = 1, 2
RS2_FORMAT_Z16, RS2_FORMAT_BGR8 = 1, 6
_P = ctypes.c_void_p


class _RS2Intrinsics(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("ppx", ctypes.c_float), ("ppy", ctypes.c_float),
                ("fx", ctypes.c_float), ("fy", ctypes.c_float), ("model", ctypes.c_int), ("coeffs", ctypes.c_float * 5)]


class _RS2Extrinsics(ctypes.Structure):
    _fields_ = [("rotation", ctypes.c_float * 9), ("translation", ctypes.c_float * 3)]


_RS2_SIGS = {  # name: (restype, argtypes without the trailing rs2_error**)
    "rs2_get_api_version": (ctypes.c_int, []),
    "rs2_create_context": (_P, [ctypes.c_int]),
    "rs2_query_devices": (_P, [_P]),
    "rs2_get_device_count": (ctypes.c_int, [_P]),
    "rs2_create_device": (_P, [_P, ctypes.c_int]),
    "rs2_get_device_info": (ctypes.c_char_p, [_P, ctypes.c_int]),
    "rs2_create_pipeline": (_P, [_P]),
    "rs2_create_config": (_P, []),
    "rs2_config_enable_stream": (None, [_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int]),
    "rs2_pipeline_start_with_config": (_P, [_P, _P]),
    "rs2_pipeline_try_wait_for_frames": (ctypes.c_int, [_P, ctypes.POINTER(_P), ctypes.c_uint]),
    "rs2_pipeline_stop": (None, [_P]),
    "rs2_create_align": (_P, [ctypes.c_int]),
    "rs2_create_frame_queue": (_P, [ctypes.c_int]),
    "rs2_start_processing_queue": (None, [_P, _P]),
    "rs2_process_frame": (None, [_P, _P]),
    "rs2_try_wait_for_frame": (ctypes.c_int, [_P, ctypes.c_uint, ctypes.POINTER(_P)]),
    "rs2_embedded_frames_count": (ctypes.c_int, [_P]),
    "rs2_extract_frame": (_P, [_P, ctypes.c_int]),
    "rs2_get_frame_stream_profile": (_P, [_P]),
    "rs2_get_stream_profile_data": (None, [_P] + [ctypes.POINTER(ctypes.c_int)] * 5),
    "rs2_get_frame_data": (_P, [_P]),
    "rs2_get_frame_width": (ctypes.c_int, [_P]),
    "rs2_get_frame_height": (ctypes.c_int, [_P]),
    "rs2_get_frame_stride_in_bytes": (ctypes.c_int, [_P]),
    "rs2_get_frame_timestamp": (ctypes.c_double, [_P]),
    "rs2_get_video_stream_intrinsics": (None, [_P, ctypes.POINTER(_RS2Intrinsics)]),
    "rs2_get_extrinsics": (None, [_P, _P, ctypes.POINTER(_RS2Extrinsics)]),
    "rs2_get_frame_sensor": (_P, [_P]),
    "rs2_get_depth_scale": (ctypes.c_float, [_P]),
}
_RS2_NO_ERR = ("rs2_release_frame", "rs2_delete_pipeline", "rs2_delete_config", "rs2_delete_pipeline_profile",
               "rs2_delete_processing_block", "rs2_delete_frame_queue", "rs2_delete_sensor", "rs2_delete_device",
               "rs2_delete_device_list", "rs2_delete_context", "rs2_free_error")
_rs2_lib = None


def _resolve_rs2_lib(bin_dir: str) -> Path:
    """Locate the LIPS librealsense2 shared library (.dll on Windows, .so on Linux/macOS)."""
    lib_name = "realsense2.dll" if sys.platform == "win32" else "librealsense2.so"
    candidates: list[Path] = []
    if bin_dir:
        p = Path(bin_dir)
        candidates.append(p if p.is_file() else p / lib_name)
    root = Path(__file__).resolve().parent.parent
    candidates.extend([
        root / "bin" / lib_name,
        root / "sdk" / "realsense" / lib_name,
    ])
    if sys.platform != "win32":
        candidates.extend([
            Path("/usr/local/lib") / lib_name,
        ])
    for cand in candidates:
        if cand.exists():
            return cand
    searched = ", ".join(str(c) for c in candidates[:3])
    raise CameraError(f"LIPS {lib_name} not found (searched: {searched}; set camera.realsense_bin)")


def _load_rs2(bin_dir: str):
    """Load the LIPS realsense2 library once per process and declare the C signatures used below."""
    global _rs2_lib
    if _rs2_lib is None:
        lib_path = _resolve_rs2_lib(bin_dir)
        if sys.platform == "win32":
            os.add_dll_directory(str(lib_path.parent))
            lib = ctypes.CDLL(str(lib_path))
        else:
            lib = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
        for name, (res, args) in _RS2_SIGS.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, args + [ctypes.POINTER(_P)]
        for name in _RS2_NO_ERR:
            getattr(lib, name).restype, getattr(lib, name).argtypes = None, [_P]
        lib.rs2_get_error_message.restype, lib.rs2_get_error_message.argtypes = ctypes.c_char_p, [_P]
        _rs2_lib = lib
    return _rs2_lib


class LipsRS2Camera:
    """AE400 through the LIPS AE400/AE450 SDK 2.43 (librealsense fork). Same Frame contract as AE400Camera."""

    def __init__(self, cfg: dict):
        self.cfg = cfg["camera"]
        self.intrinsics: Intrinsics | None = None
        self.info: dict = {"model": "LIPSedge AE400", "driver": "lips-realsense"}
        self._rs = None
        self._ctx = self._pipe = self._conf = self._profile = self._align = self._queue = None
        self._depth_scale_mm = 1.0  # raw Z16 units -> millimetres
        self._count = 0
        self._last_ts: tuple[int | None, int | None] = (None, None)

    def _call(self, name, *args):
        err = _P()
        r = getattr(self._rs, name)(*args, ctypes.byref(err))
        if err.value:
            msg = self._rs.rs2_get_error_message(err)
            self._rs.rs2_free_error(err)
            raise CameraError(f"{name}: {msg.decode(errors='replace') if msg else 'unknown error'}")
        return r

    def _write_network_json(self) -> None:
        # The LIPS network backend reads AE4_DEVICE_IP or network.json from the working directory (falling
        # back to C:/Program Files/LIPSToF/network.json); set both so camera.ip_address stays the source.
        ip = self.cfg.get("ip_address")
        if not ip:
            return
        os.environ["AE4_DEVICE_IP"] = str(ip)
        want = {"count": "1", "config": {"ip1": ip}}
        p = Path("network.json")
        try:
            if p.exists() and json.loads(p.read_text()) == want:
                return
        except ValueError:
            pass
        p.write_text(json.dumps(want, indent=4))
        log.info("wrote %s for camera ip %s", p.resolve(), ip)

    def open(self) -> None:
        c = self.cfg
        try:
            self._rs = _load_rs2(c["realsense_bin"])
            self._write_network_json()
            self._ctx = self._call("rs2_create_context", self._call("rs2_get_api_version"))
            self._read_device_info()
            self._pipe = self._call("rs2_create_pipeline", self._ctx)
            self._conf = self._call("rs2_create_config")
            self._call("rs2_config_enable_stream", self._conf, RS2_STREAM_COLOR, 0, c["width"], c["height"],
                       RS2_FORMAT_BGR8, c["fps"])
            self._call("rs2_config_enable_stream", self._conf, RS2_STREAM_DEPTH, 0, c["width"], c["height"],
                       RS2_FORMAT_Z16, c["fps"])
            self._profile = self._call("rs2_pipeline_start_with_config", self._pipe, self._conf)
            if c["register_depth_to_color"]:
                self._align = self._call("rs2_create_align", RS2_STREAM_COLOR)
                self._queue = self._call("rs2_create_frame_queue", 1)
                self._call("rs2_start_processing_queue", self._align, self._queue)
            self._read_calibration()
            for _ in range(c["warmup_frames"]):
                self.read()
            self._count = 0
            log.info("AE400 open (LIPS realsense): %s serial %s fw %s %dx%d@%d depth unit %.3f mm",
                     self.info.get("name"), self.info.get("serial"), self.info.get("firmware"),
                     c["width"], c["height"], c["fps"], self._depth_scale_mm)
        except Exception as e:
            self.close()
            raise CameraError(f"AE400 open failed: {e}") from e

    def _read_device_info(self) -> None:
        lst = self._call("rs2_query_devices", self._ctx)
        try:
            n = self._call("rs2_get_device_count", lst)
            if n < 1:
                raise CameraError(f"no camera found at {self.cfg.get('ip_address')} (is another program using it?)")
            dev = self._call("rs2_create_device", lst, 0)
            try:
                for key, name in ((0, "name"), (1, "serial"), (2, "firmware")):  # RS2_CAMERA_INFO_*
                    try:
                        v = self._call("rs2_get_device_info", dev, key)
                        self.info[name] = v.decode(errors="replace") if v else None
                    except CameraError:
                        pass
            finally:
                self._rs.rs2_delete_device(dev)
        finally:
            self._rs.rs2_delete_device_list(lst)
        self.info.update(uri=f"lips-rs2://{self.cfg.get('ip_address')}", ip=self.cfg.get("ip_address"))

    def _wait_frameset(self):
        fs = _P()
        if not self._call("rs2_pipeline_try_wait_for_frames", self._pipe, ctypes.byref(fs), self.cfg["read_timeout_ms"]):
            raise CameraError(f"no frame within {self.cfg['read_timeout_ms']} ms")
        return fs

    def _frames_by_stream(self, fs) -> dict:
        """{stream_id: frame} extracted from a composite; caller releases each frame."""
        out = {}
        for i in range(self._call("rs2_embedded_frames_count", fs)):
            f = self._call("rs2_extract_frame", fs, i)
            stream, fmt, idx, uid, fps = (ctypes.c_int() for _ in range(5))
            self._call("rs2_get_stream_profile_data", self._call("rs2_get_frame_stream_profile", f),
                       ctypes.byref(stream), ctypes.byref(fmt), ctypes.byref(idx), ctypes.byref(uid), ctypes.byref(fps))
            if stream.value in out:
                self._rs.rs2_release_frame(f)
            else:
                out[stream.value] = f
        return out

    def _read_calibration(self) -> None:
        """Colour intrinsics (aligned depth shares them), depth->colour extrinsics and the depth unit."""
        fs = self._wait_frameset()
        frames = self._frames_by_stream(fs)
        try:
            if RS2_STREAM_COLOR not in frames or RS2_STREAM_DEPTH not in frames:
                raise CameraError(f"camera sent streams {sorted(frames)}, need colour and depth")
            cprof = self._call("rs2_get_frame_stream_profile", frames[RS2_STREAM_COLOR])
            dprof = self._call("rs2_get_frame_stream_profile", frames[RS2_STREAM_DEPTH])
            k = _RS2Intrinsics()
            self._call("rs2_get_video_stream_intrinsics", cprof if self.cfg["register_depth_to_color"] else dprof,
                       ctypes.byref(k))
            co = list(k.coeffs)  # Brown-Conrady order k1, k2, p1, p2, k3
            self.intrinsics = Intrinsics(k.fx, k.fy, k.ppx, k.ppy, k.width, k.height, radial=[co[0], co[1], co[4]],
                                         tangential=[co[2], co[3]], source="lips_realsense")
            e = _RS2Extrinsics()
            try:
                self._call("rs2_get_extrinsics", dprof, cprof, ctypes.byref(e))
                self.info["extrinsic_depth_to_color"] = {"rotation": list(e.rotation),
                                                         "translation_m": list(e.translation)}
            except CameraError:
                self.info["extrinsic_depth_to_color"] = None
            sensor = self._call("rs2_get_frame_sensor", frames[RS2_STREAM_DEPTH])
            try:
                self._depth_scale_mm = float(self._call("rs2_get_depth_scale", sensor)) * 1000.0
            finally:
                self._rs.rs2_delete_sensor(sensor)
        finally:
            for f in frames.values():
                self._rs.rs2_release_frame(f)
            self._rs.rs2_release_frame(fs)

    def read(self) -> Frame:
        if self._pipe is None:
            raise CameraError("camera not open")
        for _ in range(5):
            fs = self._wait_frameset()
            if self._align is not None:
                self._call("rs2_process_frame", self._align, fs)  # takes ownership of fs
                fs = _P()
                if not self._call("rs2_try_wait_for_frame", self._queue, self.cfg["read_timeout_ms"], ctypes.byref(fs)):
                    raise CameraError("depth-to-colour alignment produced no frame")
            frames = self._frames_by_stream(fs)
            try:
                if RS2_STREAM_COLOR not in frames or RS2_STREAM_DEPTH not in frames:
                    raise CameraError(f"incomplete frameset (streams {sorted(frames)})")
                color, ts_c = self._copy(frames[RS2_STREAM_COLOR], np.uint8, 3)
                depth, ts_d = self._copy(frames[RS2_STREAM_DEPTH], np.uint16, 1)
            finally:
                for f in frames.values():
                    self._rs.rs2_release_frame(f)
                self._rs.rs2_release_frame(fs)
            # librealsense syncer can emit an intermediate pair reusing the previous color or depth frame
            if ts_c != self._last_ts[0] and ts_d != self._last_ts[1]:
                self._last_ts = (ts_c, ts_d)
                break
        if abs(self._depth_scale_mm - 1.0) > 1e-6:
            depth = np.clip(np.rint(depth * self._depth_scale_mm), 0, 65535).astype(np.uint16)
        self._count += 1
        return Frame(color, depth, self._count, ts_c, ts_d, time.time(), time.monotonic_ns())

    def _copy(self, f, dtype, channels):
        w, h = self._call("rs2_get_frame_width", f), self._call("rs2_get_frame_height", f)
        stride = self._call("rs2_get_frame_stride_in_bytes", f)
        buf = (ctypes.c_ubyte * (stride * h)).from_address(self._call("rs2_get_frame_data", f))
        row = np.frombuffer(buf, np.uint8).reshape(h, stride)[:, : w * channels * np.dtype(dtype).itemsize]
        img = row.copy().view(dtype)
        img = img.reshape(h, w, channels) if channels > 1 else img.reshape(h, w)
        ts_us = int(round(self._call("rs2_get_frame_timestamp", f) * 1000.0))  # ms -> us
        return img, ts_us

    def close(self) -> None:
        rs = self._rs
        if rs is None:
            return
        if self._pipe is not None and self._profile is not None:
            try:
                self._call("rs2_pipeline_stop", self._pipe)
            except Exception:
                pass
        for attr, fn in (("_align", "rs2_delete_processing_block"), ("_queue", "rs2_delete_frame_queue"),
                         ("_profile", "rs2_delete_pipeline_profile"), ("_conf", "rs2_delete_config"),
                         ("_pipe", "rs2_delete_pipeline"), ("_ctx", "rs2_delete_context")):
            h = getattr(self, attr)
            if h is not None:
                try:
                    getattr(rs, fn)(h)
                except Exception:
                    pass
                setattr(self, attr, None)


class LipsRS2ProcessCamera:
    """Runs LipsRS2Camera in a child process. The LIPS network driver can hang inside a native call without ever
    returning or raising (seen on site: frames stopped, app stayed "connected", camera fine once the process
    exited). A hung native call cannot be interrupted in-process, so on a stall read() raises CameraError and
    close() kills the child, which frees the camera; the pipeline's reconnect loop then starts a fresh one.
    Frames come back through shared memory (a ring of slots; the queue bound keeps the child from overwriting a
    slot the parent has not copied yet)."""

    SLOTS = 6

    def __init__(self, cfg: dict):
        self.full_cfg = cfg
        self.cfg = cfg["camera"]
        self.intrinsics: Intrinsics | None = None
        self.info: dict = {"model": "LIPSedge AE400", "driver": "lips-realsense (child process)"}
        self._proc = self._q = self._stop = None
        self._shm = []

    def open(self) -> None:
        import multiprocessing as mp
        from multiprocessing import shared_memory
        c = self.cfg
        size = c["width"] * c["height"] * 3 + c["width"] * c["height"] * 2
        ctx = mp.get_context("spawn")
        try:
            self._shm = [shared_memory.SharedMemory(create=True, size=size) for _ in range(self.SLOTS)]
            self._q = ctx.Queue(maxsize=self.SLOTS - 2)
            self._stop = ctx.Event()
            self._proc = ctx.Process(target=_rs2_child, name="ae400-camera", daemon=True,
                                     args=(self.full_cfg, [s.name for s in self._shm], self._q, self._stop))
            self._proc.start()
            try:  # the driver must win the CPU over detection / encoding, or it drops frames under load
                import psutil
                prio = psutil.ABOVE_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else -5
                psutil.Process(self._proc.pid).nice(prio)
            except Exception as e:
                log.debug("could not raise camera process priority: %s", e)
            msg = self._get(timeout=60.0, what="camera open")
            if msg[0] != "open":
                raise CameraError(msg[1] if msg[0] == "error" else f"unexpected message {msg[0]!r}")
            self.intrinsics, info = msg[1], msg[2]
            self.info.update(info)
            self.info["driver"] = "lips-realsense (child process)"
            log.info("AE400 open (LIPS realsense, child pid %d): %s serial %s %dx%d@%d", self._proc.pid,
                     info.get("name"), info.get("serial"), c["width"], c["height"], c["fps"])
        except Exception as e:
            self.close()
            raise e if isinstance(e, CameraError) else CameraError(f"AE400 open failed: {e}") from e

    def _get(self, timeout: float, what: str):
        import queue
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            alive = self._proc is not None and self._proc.is_alive()
            raise CameraError(f"{what}: nothing from camera in {timeout:.1f} s"
                              f"{' (driver stalled)' if alive else ' (camera process exited)'}") from None

    def read(self) -> Frame:
        if self._proc is None:
            raise CameraError("camera not open")
        msg = self._get(self.cfg["read_timeout_ms"] / 1000.0, "frame read")
        if msg[0] == "error":
            raise CameraError(msg[1])
        _, slot, index, ts_c, ts_d, wall, mono_ns = msg
        c = self.cfg
        w, h = c["width"], c["height"]
        buf = self._shm[slot].buf
        color = np.ndarray((h, w, 3), np.uint8, buffer=buf).copy()
        depth = np.ndarray((h, w), np.uint16, buffer=buf, offset=w * h * 3).copy()
        return Frame(color, depth, index, ts_c, ts_d, wall, mono_ns)

    def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._proc is not None:
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():  # stuck in the driver: killing it is what frees the camera
                log.warning("camera process did not stop; killing pid %d", self._proc.pid)
                self._proc.kill()
                self._proc.join(timeout=3.0)
            self._proc = None
        if self._q is not None:
            self._q.cancel_join_thread()
            self._q.close()
            self._q = None
        for s in self._shm:
            try:
                s.close()
                s.unlink()
            except Exception:
                pass
        self._shm = []
        self._stop = None


def _rs2_child(cfg: dict, shm_names: list, q, stop) -> None:
    """Child process body for LipsRS2ProcessCamera."""
    from multiprocessing import shared_memory
    import queue
    shms = [shared_memory.SharedMemory(name=n) for n in shm_names]
    cam = LipsRS2Camera(cfg)
    try:
        cam.open()
    except Exception as e:
        q.put(("error", f"AE400 open failed: {e}"))
        return
    c = cfg["camera"]
    w, h = c["width"], c["height"]
    q.put(("open", cam.intrinsics, cam.info))
    i = 0
    try:
        while not stop.is_set():
            try:
                f = cam.read()
            except Exception as e:
                q.put(("error", f"frame read failed: {e}"))
                return
            if f.color.shape != (h, w, 3) or f.depth.shape != (h, w):
                q.put(("error", f"camera sent {f.color.shape}/{f.depth.shape}, expected {w}x{h}"))
                return
            slot = i % len(shms)
            buf = shms[slot].buf
            np.ndarray((h, w, 3), np.uint8, buffer=buf)[:] = f.color
            np.ndarray((h, w), np.uint16, buffer=buf, offset=w * h * 3)[:] = f.depth
            while not stop.is_set():  # parent busy: wait rather than overwrite a slot it has not read
                try:
                    q.put(("frame", slot, f.index, f.ts_color_us, f.ts_depth_us, f.wall_time, f.mono_ns), timeout=0.5)
                    break
                except queue.Full:
                    pass
            i += 1
    finally:
        cam.close()
        for s in shms:
            s.close()


# ---------------------------------------------------------------- synthetic camera
class SimCamera:
    """Renders conveyor/sim.py scenes. realtime=False runs as fast as possible (tests)."""

    def __init__(self, cfg: dict, scenario: str | None = None, realtime: bool = True, loop: bool = True,
                 fail_at: tuple = (), scene=None):
        from conveyor import sim
        c = cfg["camera"]
        self.scene = scene or sim.make_scenario(scenario or c["sim_scenario"], c["width"], c["height"], c["fps"])
        self.intrinsics = self.scene.intrinsics
        self.info = {"model": "simulator", "uri": f"sim://{scenario or c['sim_scenario']}"}
        self.fps, self.realtime, self.loop = c["fps"], realtime, loop
        self.fail_at = set(fail_at)  # frame indices at which to simulate a disconnect
        self._i = 0
        self._open = False
        self._t0 = time.time()
        self._m0 = time.monotonic_ns()

    def open(self):
        self._open = True

    def read(self) -> Frame:
        if not self._open:
            raise CameraError("sim camera not open")
        if self._i in self.fail_at:
            self.fail_at.discard(self._i)
            self._open = False
            raise CameraError(f"simulated disconnect at frame {self._i}")
        t = self._i / self.fps
        if t >= self.scene.duration:
            if not self.loop:
                raise EndOfStream
            self._i, t, self._t0 = 0, 0.0, time.time()
            self._m0 = time.monotonic_ns()
        if self.realtime:
            delay = self._t0 + t - time.time()
            if delay > 0:
                time.sleep(delay)
        color, depth = self.scene.render(t)
        self._i += 1
        ts = int(t * 1e6)
        wall = time.time() if self.realtime else self._t0 + t
        mono_ns = time.monotonic_ns() if self.realtime else self._m0 + int(t * 1e9)
        return Frame(color, depth, self._i, ts, ts + 9000, wall, mono_ns)  # ~9 ms colour/depth skew like the AE400

    def close(self):
        self._open = False


# ---------------------------------------------------------------- replay of recorded events
class ReplayCamera:
    def __init__(self, cfg: dict, path: str | None = None, loop: bool = False):
        self.dir = Path(path or cfg["camera"]["replay_path"])
        meta = json.loads((self.dir / "metadata.json").read_text())
        self.intrinsics = Intrinsics(**meta["camera"]["intrinsics"])
        self.info = {"model": "replay", "uri": str(self.dir), "source_camera": meta["camera"].get("info")}
        with open(self.dir / "RGB" / "frames.csv", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.loop = loop
        self._cap = None

    def open(self):
        self._cap = cv2.VideoCapture(str(self.dir / "RGB" / "video.mp4"))
        self._k = 0
        self._t0 = time.time()

    def read(self) -> Frame:
        while True:
            if self._k >= len(self.rows):
                if not self.loop:
                    raise EndOfStream
                self.close()
                self.open()
            row = self.rows[self._k]
            self._k += 1
            ok, color = self._cap.read()
            if not ok:
                raise EndOfStream
            if row["depth_file"]:  # frames saved without depth (depth_every_n > 1) are skipped
                depth = cv2.imread(str(self.dir / row["depth_file"]), cv2.IMREAD_UNCHANGED)
                mono_ms = row.get("mono_ms")
                mono_ns = int(float(mono_ms) * 1e6) if mono_ms else time.monotonic_ns()
                return Frame(color, depth, int(row["frame_index"]), int(row["ts_color_us"]),
                             int(row["ts_depth_us"]), float(row["wall_time"]), mono_ns)

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def open_camera(cfg: dict, **kw):
    src = cfg["camera"]["source"]
    if src == "ae400":
        if cfg["camera"].get("driver", "openni") == "realsense":
            return LipsRS2ProcessCamera(cfg)
        return AE400Camera(cfg)
    if src == "sim":
        return SimCamera(cfg, **kw)
    if src == "replay":
        return ReplayCamera(cfg, **kw)
    raise ValueError(f"unknown camera.source {src!r}")
