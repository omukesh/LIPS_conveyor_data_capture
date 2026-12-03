"""Camera / conveyor calibration. Results go to calibration/ and are picked up by run.py; no code changes.

    python tools/calibrate.py roi                      # click the belt corners on a live frame (Enter = save)
    python tools/calibrate.py background               # EMPTY belt: background depth + belt plane + camera height
    python tools/calibrate.py validate --length 300 --width 200 --height 150 [--label "SKU-12"]
                                                       # one known box, standing still inside the ROI
    python tools/calibrate.py report                   # accuracy summary of all validation rows

Add --source sim to try any step without hardware.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from conveyor import analysis as A  # noqa: E402
from conveyor.camera import open_camera  # noqa: E402
from conveyor.config import isolate_sim, load_config, resolve  # noqa: E402
from conveyor.detection import BackgroundModel, roi_edge, roi_mask, segment  # noqa: E402
from conveyor.geometry import depth_to_points, fit_plane, tilt_deg  # noqa: E402
from conveyor.pipeline import load_calibration, save_calibration  # noqa: E402


def grab(cam, n, stride=1):
    out = []
    i = 0
    while len(out) < n:
        f = cam.read()
        if i % stride == 0:
            out.append(f)
        i += 1
    return out


def cmd_roi(cfg, cam, cdir, a):
    f = grab(cam, 5)[-1]
    pts = []
    win = "ROI: click belt corners, Enter = save, Backspace = undo, Esc = cancel"

    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    while True:
        img = f.color.copy()
        if pts:
            cv2.polylines(img, [np.array(pts, np.int32)], len(pts) > 2, (255, 0, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k == 13 and len(pts) >= 3:
            break
        if k == 8 and pts:
            pts.pop()
        if k == 27:
            print("cancelled")
            return
    cv2.destroyAllWindows()
    calib = load_calibration(cdir)
    calib["roi"] = pts
    save_calibration(cdir, calib)
    print("ROI saved:", pts)


def cmd_background(cfg, cam, cdir, a):
    calib = load_calibration(cdir)
    roi = calib.get("roi") or cfg["roi"]["polygon"]
    print(f"capturing {a.frames} frames of the EMPTY belt...")
    frames = grab(cam, a.frames, stride=3)
    bg = BackgroundModel()
    bg.learn([f.depth for f in frames])
    intr = cam.intrinsics
    mask = roi_mask(roi, intr.width, intr.height)
    pts, _ = depth_to_points(bg.bg, intr, mask, stride=2)
    n, d, inl, rms = fit_plane(pts)
    valid = float((bg.bg[mask] > 0).mean())
    calib.update({"created": datetime.now().isoformat(), "camera": cam.info, "intrinsics": intr.to_dict(),
                  "plane": {"n": n.tolist(), "d": d}, "camera_height_mm": d, "tilt_deg": tilt_deg(n),
                  "plane_inlier_fraction": inl, "plane_rms_mm": rms, "roi": roi,
                  "background_valid_fraction": valid, "background_frames": len(frames)})
    calib.pop("background", None)
    save_calibration(cdir, calib, bg.bg)
    cv2.imwrite(str(cdir / "reference_rgb.png"), frames[-1].color)
    print(f"camera-to-belt distance {d:.1f} mm, tilt {tilt_deg(n):.1f} deg, plane inliers {inl:.0%}, "
          f"rms {rms:.1f} mm, valid depth in ROI {valid:.0%}")
    if inl < 0.8:
        print("WARNING: low plane inlier fraction - is the belt empty and the ROI on the belt only?")
    if valid < 0.9:
        print("WARNING: >10% of ROI has no depth - check lighting, laser, reflections")


def measure_static(cfg, cam, cdir, n_frames):
    calib = load_calibration(cdir)
    if "plane" not in calib or "background" not in calib:
        sys.exit("run `calibrate.py background` first")
    d, intr = cfg["detection"], cam.intrinsics
    s = d["downscale"]
    bg = BackgroundModel(calib["background"])
    plane = (np.array(calib["plane"]["n"]), calib["plane"]["d"])
    roi_ds = roi_mask(calib.get("roi") or [], intr.width, intr.height)[::s, ::s].copy()
    edge = roi_edge(roi_ds)
    samples = []
    for f in grab(cam, n_frames):
        fg = bg.foreground(f.depth, s, roi_ds, d["min_height_mm"], d["max_height_mm"])
        blobs = segment(fg, s, d["min_area_px"], edge)
        if not blobs:
            continue
        b = max(blobs, key=lambda b: b.area)
        mask, off = A.full_res_mask(f, bg.bg, b, s, d["min_height_mm"], d["max_height_mm"])
        m = A.measure(f, mask, off, plane, intr, cfg["measurement"], b.touches_edge)
        if m:
            samples.append(m)
    if not samples:
        sys.exit("no box detected inside the ROI")
    return A.aggregate(samples), samples


def cmd_validate(cfg, cam, cdir, a):
    agg, samples = measure_static(cfg, cam, cdir, a.frames)
    truth = {"length": max(a.length, a.width), "width": min(a.length, a.width), "height": a.height}
    row = {"time": datetime.now().isoformat(timespec="seconds"), "label": a.label, "frames": len(samples)}
    for k in ("length", "width", "height"):
        est = agg[f"{k}_mm"]
        row.update({f"{k}_true": truth[k], f"{k}_est": round(est, 1), f"{k}_err": round(est - truth[k], 1),
                    f"{k}_std": round(agg["std_mm"][k], 1)})
    row["confidence"] = round(agg["confidence"], 3)
    row["distance_mm"] = round(float(np.median([s["distance_to_camera_mm"] for s in samples])), 1)
    path = cdir / "validation.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    for k in ("length", "width", "height"):
        print(f"{k:6s} true {row[k + '_true']:7.1f}  est {row[k + '_est']:7.1f}  err {row[k + '_err']:+6.1f} mm "
              f"(std {row[k + '_std']:.1f})")
    print(f"confidence {row['confidence']}, saved to {path}")


def cmd_report(cfg, cam, cdir, a):
    path = cdir / "validation.csv"
    if not path.exists():
        sys.exit("no validation rows yet")
    rows = list(csv.DictReader(open(path)))
    print(f"{len(rows)} validation measurements")
    for k in ("length", "width", "height"):
        e = np.array([float(r[f"{k}_err"]) for r in rows])
        print(f"{k:6s} bias {e.mean():+6.1f} mm  MAE {np.abs(e).mean():5.1f} mm  max |err| {np.abs(e).max():5.1f} mm  "
              f"within 10 mm: {(np.abs(e) <= 10).mean():.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["roi", "background", "validate", "report"])
    ap.add_argument("--config")
    ap.add_argument("--source", choices=["ae400", "sim"])
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--length", type=float)
    ap.add_argument("--width", type=float)
    ap.add_argument("--height", type=float)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.source:
        cfg["camera"]["source"] = a.source
    if cfg["camera"]["source"] == "sim":
        isolate_sim(cfg)
    cdir = resolve(cfg["storage"]["calibration_dir"])
    if a.command == "validate" and None in (a.length, a.width, a.height):
        sys.exit("validate needs --length --width --height (mm, hand-measured)")
    if a.command == "report":
        return cmd_report(cfg, None, cdir, a)
    kw = {}
    if cfg["camera"]["source"] == "sim":  # static scenes for trying the tools without hardware
        from conveyor import sim
        boxes = [] if a.command != "validate" else [sim.SimBox((a.length, a.width, a.height), x0=0, speed=0)]
        kw["scene"] = sim.SimScene(cfg["camera"]["width"], cfg["camera"]["height"], boxes=boxes, duration=1e9)
        kw["realtime"] = False
    cam = open_camera(cfg, **kw)
    cam.open()
    try:
        {"roi": cmd_roi, "background": cmd_background, "validate": cmd_validate}[a.command](cfg, cam, cdir, a)
    finally:
        cam.close()


if __name__ == "__main__":
    main()
