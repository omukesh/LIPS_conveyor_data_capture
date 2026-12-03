"""YAML configuration with dashboard overrides layered on top."""
from __future__ import annotations

import copy
import json
import logging
import logging.handlers
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path | None = None, use_overrides: bool = True) -> dict:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path and Path(path).resolve() != DEFAULT_CONFIG:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    if use_overrides:
        ov = overrides_path(cfg)
        if ov.exists():
            cfg = deep_merge(cfg, json.loads(ov.read_text()))
    return cfg


def isolate_sim(cfg: dict) -> None:
    """Simulator data must never mix with the real dataset or calibration."""
    for k in ("output_root", "calibration_dir", "state_dir", "export_dir"):
        if not str(cfg["storage"][k]).endswith("_sim"):
            cfg["storage"][k] = str(cfg["storage"][k]) + "_sim"


def overrides_path(cfg: dict) -> Path:
    return resolve(cfg["storage"]["state_dir"]) / "overrides.json"


def save_override(cfg: dict, section: str, key: str, value) -> None:
    p = overrides_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(p.read_text()) if p.exists() else {}
    data.setdefault(section, {})[key] = value
    p.write_text(json.dumps(data, indent=2))


def setup_logging(cfg: dict) -> None:
    lc = cfg["logging"]
    log_dir = resolve(lc["dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)-10s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(
        log_dir / "conveyor.log", maxBytes=lc["max_mb"] * 2**20, backupCount=lc["backups"], encoding="utf-8")
    sh = logging.StreamHandler()
    root = logging.getLogger()
    root.setLevel(lc["level"])
    for h in (fh, sh):
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
