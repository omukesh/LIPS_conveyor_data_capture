"""Verify that at least one configured MP4 codec can encode and decode a frame."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conveyor.config import load_config


def check_codecs(codecs: list[str]) -> list[str]:
    supported = []
    with tempfile.TemporaryDirectory(prefix="conveyor-codec-check-") as temp_dir:
        image = np.zeros((96, 128, 3), dtype=np.uint8)
        image[:, :, 1] = 180
        for codec in codecs:
            path = Path(temp_dir) / f"probe_{codec}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10.0, (128, 96))
            if not writer.isOpened():
                writer.release()
                continue
            writer.write(image)
            writer.release()
            capture = cv2.VideoCapture(str(path))
            try:
                ok, frame = capture.read()
                if ok and frame is not None and frame.shape == image.shape:
                    supported.append(codec)
            finally:
                capture.release()
    if not supported:
        raise RuntimeError(f"No configured MP4 codec could encode and decode a test frame: {codecs}")
    return supported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Application YAML config (defaults to config/default.yaml)")
    args = parser.parse_args()
    config = load_config(args.config, use_overrides=False)
    codecs = config["recording"]["video_codecs"]
    supported = check_codecs(codecs)
    print(f"Usable MP4 codecs (recorder preference order): {', '.join(supported)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
