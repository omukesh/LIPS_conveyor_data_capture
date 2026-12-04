"""Run the conveyor recorder.

    python run.py                                 # AE400 (config/default.yaml) + dashboard on :8080
    python run.py --config config/site.yaml
    python run.py --source sim --scenario mixed   # no camera needed
    python run.py --source replay --replay Recording/2026-11-19/Event_000001_...
"""
import argparse
import logging
import signal
import sys
import threading
import webbrowser

from conveyor.camera import open_camera
from conveyor.config import isolate_sim, load_config, setup_logging
from conveyor.pipeline import Pipeline

log = logging.getLogger("run")


def keep_system_awake():
    """Windows: stop idle sleep while this process runs (the screen may still lock/turn off).
    Released automatically when the process exits."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        log.info("idle sleep blocked while recording (screen lock/off still allowed)")
    else:
        log.warning("could not block idle sleep; set Windows power plan sleep to Never")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--source", choices=["ae400", "sim", "replay"])
    ap.add_argument("--scenario", help="sim scenario (see conveyor/sim.py)")
    ap.add_argument("--replay", help="Event_* folder to replay")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--open-dashboard", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.source:
        cfg["camera"]["source"] = a.source
    setup_logging(cfg)
    kw = {}
    if cfg["camera"]["source"] == "sim":
        kw["scenario"] = a.scenario
        isolate_sim(cfg)
        if not cfg["roi"]["polygon"]:  # sim has a side rail like the site: exclude it
            from conveyor import sim
            sc = sim.make_scenario(a.scenario or cfg["camera"]["sim_scenario"], cfg["camera"]["width"],
                                   cfg["camera"]["height"])
            cfg["roi"]["polygon"] = sc.roi_polygon()
    if cfg["camera"]["source"] == "replay":
        kw["path"] = a.replay
    p = Pipeline(cfg, open_camera(cfg, **kw))
    p.start()
    keep_system_awake()  # called on the main thread, which lives until shutdown
    signal.signal(signal.SIGINT, lambda *_: p.request_shutdown())
    signal.signal(signal.SIGTERM, lambda *_: p.request_shutdown())
    if cfg["dashboard"]["enabled"] and not a.no_dashboard:
        from conveyor.dashboard import create_app
        d = cfg["dashboard"]
        app = create_app(p)
        threading.Thread(target=lambda: app.run(d["host"], d["port"], threaded=True, use_reloader=False),
                         name="dashboard", daemon=True).start()
        log.info("dashboard: http://%s:%d", d["host"], d["port"])
        if a.open_dashboard:
            threading.Timer(1.5, lambda: webbrowser.open(f"http://{d['host']}:{d['port']}")).start()
    try:
        p.shutdown_requested.wait()
    finally:
        log.info("shutting down")
        p.stop()


if __name__ == "__main__":
    main()
