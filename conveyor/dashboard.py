"""Monitoring dashboard: live RGB / depth / mask streams, status, and controls. Flask, no build step.
No authentication: bind to 127.0.0.1 (default) or a trusted network only."""
from __future__ import annotations

import logging
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from conveyor.config import resolve
from conveyor.detection import draw_detections
from conveyor.storage import export_dataset
from conveyor.viz import colorize_depth, put_text

log = logging.getLogger(__name__)
STREAM_W = 640


def render(p, kind: str) -> np.ndarray:
    v = p._view
    if v is None:
        img = np.zeros((360, 640, 3), np.uint8)
        put_text(img, p.stats["state"], (20, 40), 0.8)
        return img
    f, fg, tracks = v
    if kind != "mask" and p.latest is not None:
        f = p.latest  # newest camera frame (smooth view); detections come from the last processed frame
    if kind == "depth":
        img = colorize_depth(f.depth)
    elif kind == "mask":
        img = (f.color * 0.35).astype(np.uint8)
        if fg is not None:
            up = cv2.resize(fg.astype(np.uint8), f.depth.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
            img[up] = (0, 220, 0)
        img[f.depth == 0] = (0, 0, 160)
    else:
        img = f.color.copy()
        draw_detections(img, p.dets)
    if p.roi_poly:
        cv2.polylines(img, [np.asarray(p.roi_poly, np.int32)], True, (255, 200, 0), 2)
    # Only the box model's detection is drawn (draw_detections above). The depth tracker still gates the
    # trigger, but its blob rectangle is not drawn: uncalibrated it covers cables/floor and looked like a 2nd box.
    scale = STREAM_W / img.shape[1]
    img = cv2.resize(img, (STREAM_W, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    if p.event and p.recording_mode != "automatic":
        cv2.circle(img, (STREAM_W - 20, 20), 8, (0, 0, 255), -1)
        put_text(img, "REC", (STREAM_W - 70, 26), 0.6, (0, 0, 255))
    put_text(img, f"{kind.upper()}  {p.stats['state']}", (10, 22), 0.6)
    return img


def create_app(p) -> Flask:
    app = Flask(__name__)
    period = 1.0 / p.cfg["dashboard"]["stream_fps"]
    export_dir = resolve(p.cfg["storage"]["export_dir"])

    @app.get("/")
    def index():
        return PAGE

    @app.get("/stream/<kind>")
    def stream(kind):
        def gen():
            while True:
                ok, jpg = cv2.imencode(".jpg", render(p, kind), [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                time.sleep(period)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

    @app.get("/api/status")
    def status():
        return jsonify(p.status())

    @app.post("/api/control")
    def control():
        body = request.get_json(force=True) or {}
        message = "saved"
        try:
            if "start_day" in body:
                p.start_day(body["start_day"])
            if body.get("stop_day"):
                p.stop_day()
            if body.get("shutdown_application"):
                p.request_shutdown()
                message = "Application is shutting down safely"
            if "monitoring" in body:
                p.monitoring = bool(body["monitoring"])
            if "auto_record" in body:
                p.update_settings({"auto_record": bool(body["auto_record"])})
            if "settings" in body:
                p.update_settings(body["settings"])
            if "roi" in body:
                roi = [[int(x), int(y)] for x, y in body["roi"]]
                if roi and len(roi) < 3:
                    raise ValueError("ROI needs at least 3 points (or none for full frame)")
                p.set_roi(roi)
            if body.get("relearn_background"):
                p.relearn_background()
                message = "ROI background learning started; capture day remains stopped and learning frames are not recorded"
        except (ValueError, TypeError, RuntimeError) as e:
            return jsonify(error=str(e)), 400
        return jsonify(ok=True, message=message)

    @app.post("/api/export")
    def export():
        body = request.get_json(force=True) or {}
        day = body.get("day") or None
        if day and not (len(day) == 10 and day.replace("-", "").isdigit()):
            return jsonify(error="day must be YYYY-MM-DD"), 400
        path = export_dataset(p.root, export_dir, day, bool(body.get("zip")))
        return jsonify(file=path.name, url=f"/exports/{path.name}")

    @app.get("/exports/<path:name>")
    def exports(name):
        return send_from_directory(export_dir, name, as_attachment=True)

    return app


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Conveyor Recorder</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#15171a;color:#e6e6e6}
header{padding:10px 16px;background:#1f2328;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:18px;margin:0}.pill{padding:3px 10px;border-radius:12px;background:#333;font-size:13px}
.ok{background:#1d5d2c}.bad{background:#7a1f1f}.rec{background:#b00020}.wait{background:#765b12}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(280px,1fr);gap:12px;padding:12px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:8px}.views img{width:100%;border-radius:4px;background:#000}
#rgbwrap{grid-column:1/3;position:relative}#roi{position:absolute;left:0;top:0;width:100%;height:100%;cursor:crosshair}
section{background:#1f2328;border-radius:6px;padding:10px 12px;margin-bottom:10px}
h2{font-size:14px;margin:0 0 8px;color:#9ab}table{width:100%;font-size:13px;border-collapse:collapse}
td{padding:2px 4px}td:last-child{text-align:right;font-variant-numeric:tabular-nums}
label{display:flex;justify-content:space-between;align-items:center;font-size:13px;margin:4px 0}
input[type=number]{width:80px;background:#111;color:#eee;border:1px solid #444;padding:3px}
select{background:#111;color:#fff;border:1px solid #557;padding:6px;font-size:14px}
button{background:#2d6cdf;color:#fff;border:0;border-radius:4px;padding:6px 10px;margin:3px 2px;cursor:pointer}
button.alt{background:#444}#msg{font-size:12px;color:#fc6;min-height:16px}
@media(max-width:900px){main{grid-template-columns:1fr}.views{grid-template-columns:1fr}#rgbwrap{grid-column:1}}
</style></head><body>
<header><h1>Conveyor Recorder</h1><span id="cam" class="pill">camera</span><span id="state" class="pill">-</span>
<span id="rec" class="pill">idle</span><span id="fps" class="pill">-</span></header>
<main><div class="views">
<div id="rgbwrap"><img id="rgb" src="/stream/rgb"><canvas id="roi"></canvas></div>
<img src="/stream/depth"><img src="/stream/mask"></div>
<div>
<section><h2>Controls</h2>
<label>Capture mode<select id="mode"><option value="automatic">Automatic (records on ROI depth activity)</option>
<option value="manual">Manual (continuous until Stop Day)</option></select></label>
<button id="startDay" onclick="startDay()">Start day</button>
<button id="stopDay" class="alt" onclick="send({stop_day:true})">Stop day</button>
<button id="stopApp" class="alt" onclick="stopApplication()">Stop application</button>
<div style="font-size:12px">Automatic starts recording at Start day, stops after post_trigger_s (30 s) with no depth change in the ROI, and starts a new recording on the next change, until Stop day or Stop application. One full-frame RGB snapshot is saved for each confirmed foreground track. Manual records continuously after background learning. Relearning uses the ROI only and does not save images.</div>
<div style="font-size:12px">Stop application closes any active event, releases the camera, and exits. Use Stop day to end capture but keep the dashboard running.</div>
<button id="relearn" class="alt" onclick="send({relearn_background:true})">Relearn background (empty belt)</button>
<h2 style="margin-top:10px">Trigger &amp; recording</h2><div id="settings"></div>
<button onclick="saveSettings()">Apply settings</button>
<h2 style="margin-top:10px">ROI</h2>
<div style="font-size:12px">Click Edit, click the belt corners on the RGB view, then Apply. Leave the side rails out.</div>
<button class="alt" onclick="editRoi()">Edit</button><button onclick="applyRoi()">Apply</button>
<button class="alt" onclick="roiPts=[];applyRoi()">Full frame</button>
<h2 style="margin-top:10px">Status</h2><table id="tbl"></table>
<h2 style="margin-top:10px">Export</h2>
<label>Day (YYYY-MM-DD, empty = all)<input id="day" style="width:110px"></label>
<button onclick="exp(false)">Index CSV</button><button class="alt" onclick="exp(true)">CSV + zip</button>
<div id="msg"></div></section></div></main>
<script>
let S=null,editing=false,roiPts=[];const cv=document.getElementById('roi'),img=document.getElementById('rgb');
const msg=t=>document.getElementById('msg').textContent=t;
async function send(b){const r=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
 const j=await r.json();msg(j.error||j.message||'saved');poll();}
function startDay(){send({start_day:document.getElementById('mode').value});}
async function stopApplication(){if(!confirm('Safely stop the recorder application?'))return;
 const r=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({shutdown_application:true})});
 const j=await r.json();msg(j.error||j.message||'Application is shutting down safely');
 document.getElementById('stopApp').disabled=true;}
function fmt(v){return typeof v=='number'?(Number.isInteger(v)?v:v.toFixed(1)):v}
async function poll(){S=await (await fetch('/api/status')).json();
 const c=document.getElementById('cam');c.textContent=S.camera_connected?'camera connected':'camera disconnected';c.className='pill '+(S.camera_connected?'ok':'bad');
 const state=document.getElementById('state');
 state.textContent=S.day_active&&S.recording_mode==='automatic'?(S.recording?'automatic event capture':'automatic monitoring'):S.state;
 state.className='pill '+(S.day_active&&S.recording_mode==='automatic'?'ok':'');
 const r=document.getElementById('rec');
 if(!S.camera_connected){r.textContent='OFFLINE';r.className='pill bad';}
 else if(!S.background_ready){r.textContent='LEARNING ROI';r.className='pill wait';}
 else if(S.day_active&&S.recording_mode==='automatic'){
  r.textContent=S.recording?('ONLINE · AUTO · EVENT '+S.current_event.id):'ONLINE · AUTO';r.className='pill ok';}
 else if(S.recording){r.textContent='REC event '+S.current_event.id;r.className='pill rec';}
 else if(S.day_active){r.textContent='ONLINE · MANUAL';r.className='pill ok';}
 else{r.textContent='ONLINE';r.className='pill ok';}
 document.getElementById('fps').textContent=`cap ${S.capture_fps.toFixed(1)} / proc ${S.processing_fps.toFixed(1)} fps`;
 if(document.activeElement!==document.getElementById('mode'))document.getElementById('mode').value=S.recording_mode;
 document.getElementById('startDay').disabled=S.day_active||!S.background_ready||!S.camera_connected;
 document.getElementById('stopDay').disabled=!S.day_active;
 document.getElementById('relearn').disabled=S.day_active||!S.camera_connected;
 const st=S.storage||{};const rows=[['Objects in view',S.active_objects],['Events recorded',S.events],['Objects saved',S.objects],
 ['Day active',S.day_active],['Capture mode',S.recording_mode],
 ['Latency ms',S.latency_ms],['Processing ms',S.process_ms],['Dropped frames',S.dropped_frames],['Sync rejects',S.sync_rejects],
 ['Writer drops',S.recorder.queue_drops],['Writer queue',S.recorder.queue_len],['Reconnects',S.reconnects],['CPU %',S.cpu_pct],['RAM MB',S.ram_mb],
 ['Storage used GB',st.used_gb],['Disk free GB',st.free_gb],['Recording allowed',S.storage_ok],['Warning',S.calibration_warning||'-'],['Last error',S.last_error||'-']];
 document.getElementById('tbl').innerHTML=rows.map(([k,v])=>`<tr><td>${k}</td><td>${v===undefined?'-':fmt(v)}</td></tr>`).join('');
 const sd=document.getElementById('settings');if(!sd.dataset.done){sd.dataset.done=1;
  sd.innerHTML=Object.entries(S.settings).filter(([k])=>k!='auto_record').map(([k,v])=>`<label>${k}<input type=number min="0" step=any id="s_${k}" value="${v}"></label>`).join('');}
 if(!editing){roiPts=S.roi||[];draw();}}
function scale(){const w=S.camera_info.intrinsics.width;return w/cv.clientWidth;}
function draw(){cv.width=cv.clientWidth;cv.height=cv.clientHeight;const g=cv.getContext('2d');if(!S||!S.camera_info.intrinsics)return;
 const k=scale();g.strokeStyle=editing?'#f0f':'transparent';g.lineWidth=2;g.beginPath();
 roiPts.forEach(([x,y],i)=>i?g.lineTo(x/k,y/k):g.moveTo(x/k,y/k));if(roiPts.length>2)g.closePath();g.stroke();
 g.fillStyle='#f0f';roiPts.forEach(([x,y])=>{if(editing)g.fillRect(x/k-3,y/k-3,6,6)});}
function editRoi(){editing=true;roiPts=[];draw();msg('click the ROI corners');}
cv.onclick=e=>{if(!editing||!S.camera_info.intrinsics)return;const k=scale();roiPts.push([Math.round(e.offsetX*k),Math.round(e.offsetY*k)]);draw();}
function applyRoi(){editing=false;send({roi:roiPts});}
function saveSettings(){const o={};Object.keys(S.settings).filter(k=>k!='auto_record').forEach(k=>o[k]=document.getElementById('s_'+k).value);send({settings:o});}
async function exp(z){msg('exporting...');const r=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({day:document.getElementById('day').value,zip:z})});const j=await r.json();
 msg(j.error||'');if(j.url)location.href=j.url;}
poll();setInterval(poll,1000);window.onresize=draw;
</script></body></html>"""
