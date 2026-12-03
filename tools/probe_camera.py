"""Verify what the connected AE400 actually offers. Run this first on site.

    python tools/probe_camera.py [--ip 192.168.0.100]

Writes docs/camera_probe.json: device info, every colour/depth/IR video mode, FOVs, LIPS intrinsics,
distortion, depth->colour extrinsics, registration/sync support, and one saved RGB + raw-depth pair.
"""
import argparse
import ctypes
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from conveyor.camera import (LIPS_EXTRINSIC_TO_COLOR, LIPS_FOCAL_LENGTH_X, LIPS_FOCAL_LENGTH_Y,  # noqa: E402
                             LIPS_PRINCIPAL_POINT_X, LIPS_PRINCIPAL_POINT_Y, LIPS_RADIAL_DISTORTION,
                             LIPS_TANGENTIAL_DISTORTION, _Extrinsic, _Radial, _Tangential)
from conveyor.config import load_config  # noqa: E402


def _probe_realsense(full_cfg: dict) -> dict:
    from conveyor.camera import LipsRS2Camera
    cam = LipsRS2Camera(full_cfg)
    cam.open()
    try:
        f = cam.read()
        return {
            "driver": "realsense",
            "device": cam.info,
            "registration_depth_to_color_supported": True,
            "configured_mode_intrinsics": cam.intrinsics.to_dict(),
            "sample": {
                "shape_color": list(f.color.shape),
                "shape_depth": list(f.depth.shape),
                "ts_color_us": f.ts_color_us,
                "ts_depth_us": f.ts_depth_us,
                "sync_delta_ms": f.sync_delta_ms,
                "valid_depth_fraction": float((f.depth > 0).mean()),
                "depth_min_mm": int(f.depth[f.depth > 0].min()) if (f.depth > 0).any() else None,
                "depth_max_mm": int(f.depth.max()),
            },
        }, f
    finally:
        cam.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--ip")
    ap.add_argument("--driver", choices=["realsense", "openni"])
    a = ap.parse_args()
    full_cfg = load_config(a.config)
    cfg = full_cfg["camera"]
    if a.ip:
        cfg["ip_address"] = a.ip
    if a.driver:
        cfg["driver"] = a.driver
    os.environ["AE4_DEVICE_IP"] = cfg["ip_address"]

    if cfg.get("driver", "openni") == "realsense":
        out, f = _probe_realsense(full_cfg)
    else:
        from openni import openni2
        openni2.initialize(cfg["openni_redist"])
        dev = openni2.Device.open_any()
        di = dev.get_device_info()
        out = {"driver": "openni",
               "device": {"uri": di.uri.decode(), "vendor": di.vendor.decode(), "name": di.name.decode(),
                          "usb_vendor_id": di.usbVendorId, "usb_product_id": di.usbProductId,
                          "ip": os.environ["AE4_DEVICE_IP"]},
               "registration_depth_to_color_supported":
                   bool(dev.is_image_registration_mode_supported(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)),
               "sensors": {}}
        for name, sensor in (("color", openni2.SENSOR_COLOR), ("depth", openni2.SENSOR_DEPTH), ("ir", openni2.SENSOR_IR)):
            if not dev.has_sensor(sensor):
                out["sensors"][name] = None
                continue
            modes = dev.get_sensor_info(sensor).videoModes
            entry = {"modes": sorted({(m.resolutionX, m.resolutionY, m.fps, str(m.pixelFormat)) for m in modes})}
            s = dev.create_stream(sensor)
            s.start()
            vm = s.get_video_mode()
            entry["default_mode"] = [vm.resolutionX, vm.resolutionY, vm.fps, str(vm.pixelFormat)]
            entry["hfov_deg"], entry["vfov_deg"] = math.degrees(s.get_horizontal_fov()), math.degrees(s.get_vertical_fov())
            entry["lips_intrinsics"] = {k: s.get_property(p, ctypes.c_double).value for k, p in
                                        (("fx", LIPS_FOCAL_LENGTH_X), ("fy", LIPS_FOCAL_LENGTH_Y),
                                         ("cx", LIPS_PRINCIPAL_POINT_X), ("cy", LIPS_PRINCIPAL_POINT_Y))}
            r, t = s.get_property(LIPS_RADIAL_DISTORTION, _Radial), s.get_property(LIPS_TANGENTIAL_DISTORTION, _Tangential)
            entry["radial"] = [getattr(r, k) for k, _ in _Radial._fields_]
            entry["tangential"] = [t.p1, t.p2]
            e = s.get_property(LIPS_EXTRINSIC_TO_COLOR, _Extrinsic)
            entry["extrinsic_to_color"] = {"rotation": list(e.rotation), "translation": list(e.translation)}
            entry["min_max_pixel_value"] = [s.get_min_pixel_value(), s.get_max_pixel_value()] if name == "depth" else None
            s.stop()
            out["sensors"][name] = entry
        try:
            dev.set_depth_color_sync_enabled(True)
            out["depth_color_sync"] = bool(dev.get_depth_color_sync_enabled())
        except Exception as ex:
            out["depth_color_sync"] = f"unsupported: {ex}"
        # one registered pair at the configured mode
        from conveyor.camera import AE400Camera
        dev.close()
        openni2.unload()
        cam = AE400Camera(full_cfg)
        cam.open()
        f = cam.read()
        out["configured_mode_intrinsics"] = cam.intrinsics.to_dict()
        out["sample"] = {"sync_delta_ms": f.sync_delta_ms, "valid_depth_fraction": float((f.depth > 0).mean()),
                         "depth_min_mm": int(f.depth[f.depth > 0].min()) if (f.depth > 0).any() else None,
                         "depth_max_mm": int(f.depth.max())}
        cam.close()
    (ROOT / "docs").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "docs" / "probe_rgb.png"), f.color)
    cv2.imwrite(str(ROOT / "docs" / "probe_depth.png"), f.depth)
    (ROOT / "docs" / "camera_probe.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
