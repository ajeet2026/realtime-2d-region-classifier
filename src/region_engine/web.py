"""Tiny web viewer (standard library only): `region-engine --serve` -> http://localhost:8000

The Python engine does all the work. The browser page only draws what it receives:
  GET /             the page
  GET /api/scene    region outlines and view bounds (JSON)
  GET /api/stream   one Server-Sent Event per sensor reading, paced in real time
"""
from __future__ import annotations

import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .config import AppConfig, with_overrides
from .sensor import build_path
from .simulation import Simulation, summarize

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Region classifier</title>
<style>
  body{font-family:system-ui,sans-serif;margin:0;background:#101418;color:#e6e6e6}
  main{max-width:820px;margin:0 auto;padding:12px}
  #status{font-size:40px;font-weight:700;margin:4px 0;transition:color .1s}
  canvas{width:100%;background:#171c22;border-radius:8px;display:block;margin-bottom:10px}
  .row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;color:#9aa4ae;font-size:14px}
  button{background:#2b333c;color:#e6e6e6;border:0;border-radius:6px;padding:6px 12px;cursor:pointer}
  #summary{white-space:pre;font-family:monospace;color:#c8d0d8;margin-top:8px}
</style></head><body><main>
<div id="status">...</div>
<div class="row"><span id="info"></span><button id="restart">Restart</button></div>
<canvas id="map" width="800" height="520"></canvas>
<canvas id="dist" width="800" height="180"></canvas>
<div id="summary"></div>
</main>
<script>
const COL = {"Unknown":"#cccccc","Outside":"#888888","In A":"#4aa3ff","In B":"#ff9a3c"};
const map = document.getElementById("map"), mc = map.getContext("2d");
const dist = document.getElementById("dist"), dc = dist.getContext("2d");
let scene, es, trail, hist;

function tf(p){const b=scene.bounds, W=map.width, H=map.height, pad=20;
  const s=Math.min((W-2*pad)/(b[2]-b[0]), (H-2*pad)/(b[3]-b[1]));
  return [W/2+(p[0]-(b[0]+b[2])/2)*s, H/2-(p[1]-(b[1]+b[3])/2)*s];}

function drawMap(cur){
  mc.clearRect(0,0,map.width,map.height);
  scene.regions.forEach((r,i)=>{
    const c = i==0 ? COL["In A"] : COL["In B"];
    mc.beginPath(); r.outline.forEach((p,k)=>{const q=tf(p); k?mc.lineTo(...q):mc.moveTo(...q);});
    mc.closePath(); mc.globalAlpha=.25; mc.fillStyle=c; mc.fill(); mc.globalAlpha=1;
    mc.strokeStyle=c; mc.lineWidth=2; mc.stroke();
    const m=r.outline.reduce((a,p)=>[a[0]+p[0]/r.outline.length,a[1]+p[1]/r.outline.length],[0,0]);
    const q=tf(m); mc.fillStyle=c; mc.font="bold 22px sans-serif"; mc.textAlign="center";
    mc.fillText(r.name, q[0], q[1]+8);});
  mc.beginPath(); trail.forEach((p,k)=>{const q=tf(p); k?mc.lineTo(...q):mc.moveTo(...q);});
  mc.strokeStyle="#5b6670"; mc.lineWidth=1.5; mc.stroke();
  const q=tf([cur.x,cur.y]); mc.beginPath(); mc.arc(q[0],q[1],9,0,7);
  mc.fillStyle=COL[cur.est]; mc.fill(); mc.strokeStyle="#fff"; mc.lineWidth=2; mc.stroke();
}

function drawDist(){
  dc.clearRect(0,0,dist.width,dist.height);
  if(!hist.length) return;
  const t1=hist[hist.length-1].t, t0=t1-20;
  const ymax=Math.max(1,...hist.map(h=>Math.max(h.da,h.db)))*1.1;
  [["da",COL["In A"]],["db",COL["In B"]]].forEach(([k,c])=>{
    dc.beginPath(); hist.forEach((h,i)=>{const x=(h.t-t0)/20*dist.width, y=dist.height-6-h[k]/ymax*(dist.height-12);
      i?dc.lineTo(x,y):dc.moveTo(x,y);}); dc.strokeStyle=c; dc.lineWidth=2; dc.stroke();});
  dc.fillStyle="#9aa4ae"; dc.font="12px sans-serif"; dc.textAlign="left";
  dc.fillText("get_dist_a() blue   get_dist_b() orange   (last 20 s)",8,14);
}

function start(){
  if(es) es.close();
  trail=[]; hist=[]; document.getElementById("summary").textContent="";
  es = new EventSource("/api/stream"+location.search);
  es.onmessage = e => {
    const d = JSON.parse(e.data);
    trail.push([d.x,d.y]); if(trail.length>500) trail.shift();
    hist.push(d); while(hist[0].t < d.t-20) hist.shift();
    const st=document.getElementById("status"); st.textContent=d.est; st.style.color=COL[d.est];
    document.getElementById("info").textContent =
      `t=${d.t.toFixed(1)}s  speed=${d.speed.toFixed(2)}  (hidden truth: ${d.truth})`;
    drawMap(d); drawDist();
  };
  es.addEventListener("done", e => { es.close();
    const s=JSON.parse(e.data);
    document.getElementById("summary").textContent =
      `Finished. accuracy ${(s.accuracy*100).toFixed(2)}%   region changes: true ${s.true_transitions}, detected ${s.detected_transitions}`; });
}
document.getElementById("restart").onclick = start;
fetch("/api/scene").then(r=>r.json()).then(s=>{scene=s; start();});
</script></body></html>
"""


def scene_json(cfg: AppConfig) -> dict:
    shapes = cfg.shapes()
    path = build_path(cfg.motion)
    pts = [path.position(i * 8 * math.pi / 4000) for i in range(4001)]
    pts += [p for s in shapes for p in s.outline()]
    xs, ys = zip(*pts)
    return {
        "regions": [{"name": n, "outline": s.outline()} for n, s in zip("AB", shapes)],
        "bounds": [min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1],
    }


class _Handler(BaseHTTPRequestHandler):
    cfg: AppConfig  # set by make_server

    def log_message(self, *args) -> None:  # keep the console quiet
        pass

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/scene":
            self._send(json.dumps(scene_json(self.cfg)).encode(), "application/json")
        elif url.path == "/api/stream":
            self._stream(parse_qs(url.query))
        else:
            self.send_error(404)

    def _stream(self, query: dict) -> None:
        def num(key, cast):
            return cast(query[key][0]) if key in query else None

        try:
            cfg = with_overrides(self.cfg, seed=num("seed", int), noise=num("noise", float),
                                 time_scale=num("speed", float))
        except ValueError:
            self.send_error(400, "bad query value")
            return
        sim = Simulation(cfg)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        period = cfg.simulation.dt / cfg.simulation.time_scale
        ticks, start = [], time.perf_counter()
        try:
            for tk in sim.ticks():
                ticks.append(tk)
                data = {"t": tk.t, "x": tk.x, "y": tk.y, "speed": tk.speed, "da": tk.dist_a,
                        "db": tk.dist_b, "est": tk.estimate.value, "truth": tk.truth.value}
                self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()
                wait = start + (tk.index + 1) * period - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            done = summarize(ticks, cfg.simulation.dt)
            self.wfile.write(f"event: done\ndata: {json.dumps(done)}\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser tab closed


def make_server(cfg: AppConfig, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"cfg": cfg})
    return ThreadingHTTPServer((host, port), handler)


def serve(cfg: AppConfig, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = make_server(cfg, host, port)
    print(f"Open  http://localhost:{server.server_address[1]}  in your browser. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()
