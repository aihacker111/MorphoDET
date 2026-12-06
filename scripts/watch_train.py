#!/usr/bin/env python3
"""Mobile-friendly live training & GNU screen dashboard with one-click public HTTPS link.

Zero third-party Python dependencies (pure Python 3 stdlib). Monitors:
  - Live GNU ``screen`` terminal snapshot (non-intrusive ``hardcopy`` — never interrupts training!)
  - Live GPU utilization, VRAM, temperature & power via ``nvidia-smi``
  - Parsed ``metrics.csv`` + ``logs.txt`` + ``plasticity_history.json``
  - Auto-served ICCV 300-DPI plots (``plots/*.png``) with on-demand refresh button
  - Optional public HTTPS URL for mobile viewing via ``cloudflared`` (free, no signup)
    or built-in ``ssh -R`` tunnel (``localhost.run``, zero install, no sudo).

Example usage on server (run in its own screen, e.g. ``screen -S monitor``):
    python scripts/watch_train.py --save-dir outputs/rg_morphopde_pico_1.2m_v5 --screen train --public
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read_gpu_stats() -> List[Dict[str, str]]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
        gpus: List[Dict[str, str]] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                gpus.append(
                    {
                        "index": parts[0],
                        "name": parts[1],
                        "util": parts[2],
                        "mem_used": parts[3],
                        "mem_total": parts[4],
                        "temp": parts[5],
                        "power": parts[6],
                    }
                )
        return gpus
    except Exception:
        return []


def _list_screen_sessions() -> List[str]:
    if shutil.which("screen") is None:
        return []
    try:
        proc = subprocess.run(
            ["screen", "-ls"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=3,
            text=True,
        )
        sessions: List[str] = []
        for line in proc.stdout.splitlines():
            m = re.match(r"^\s*(\d+\.\S+)", line)
            if m:
                sessions.append(m.group(1))
        return sessions
    except Exception:
        return []


def _capture_screen(screen_name: str, max_lines: int = 45) -> Dict[str, Any]:
    if not screen_name:
        return {"active": False, "target": "", "text": "(No --screen specified; showing logs.txt below)", "sessions": _list_screen_sessions()}
    if shutil.which("screen") is None:
        return {"active": False, "target": screen_name, "text": "(GNU screen not found on this host)", "sessions": []}

    sessions = _list_screen_sessions()
    target = screen_name
    if sessions and not any(s == screen_name or s.endswith(f".{screen_name}") for s in sessions):
        # Try partial match
        matches = [s for s in sessions if screen_name in s]
        if matches:
            target = matches[0]

    tmp_file = Path(tempfile.gettempdir()) / f"morpho_screen_{os.getpid()}.txt"
    try:
        if tmp_file.exists():
            tmp_file.unlink()
        proc = subprocess.run(
            ["screen", "-S", target, "-X", "hardcopy", "-h", str(tmp_file)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
            text=True,
        )
        if proc.returncode != 0 or not tmp_file.exists():
            # Fallback without -h (some screen versions)
            subprocess.run(
                ["screen", "-S", target, "-X", "hardcopy", str(tmp_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3,
                text=True,
            )
        if not tmp_file.exists():
            return {
                "active": False,
                "target": target,
                "text": f"(Could not capture screen '{target}'. Active sessions: {', '.join(sessions) or 'none'})",
                "sessions": sessions,
            }
        raw = tmp_file.read_text(encoding="utf-8", errors="replace")
        lines = [ln.rstrip() for ln in raw.splitlines()]
        # Strip trailing blank lines from terminal buffer
        while lines and not lines[-1].strip():
            lines.pop()
        tail = lines[-max_lines:] if len(lines) > max_lines else lines
        return {"active": True, "target": target, "text": "\n".join(tail), "sessions": sessions}
    except Exception as exc:
        return {"active": False, "target": target, "text": f"(Screen capture error: {exc})", "sessions": sessions}
    finally:
        try:
            if tmp_file.exists():
                tmp_file.unlink()
        except Exception:
            pass


def _read_metrics(save_dir: Path) -> Dict[str, Any]:
    csv_path = save_dir / "metrics.csv"
    rows: List[Dict[str, Any]] = []
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        rows.append(
                            {
                                "epoch": int(float(r["epoch"])),
                                "lr": float(r.get("lr", 0.0)),
                                "train_loss": float(r.get("train_loss", 0.0)),
                                "regen_loss": float(r.get("regen_loss", 0.0)),
                                "val_loss": float(r.get("val_loss", 0.0)),
                                "val_top1": float(r.get("val_top1", 0.0)) * 100.0,
                                "val_top5": float(r.get("val_top5", 0.0)) * 100.0,
                                "best_top1": float(r.get("best_top1", 0.0)) * 100.0,
                                "params": int(float(r.get("params", 0))),
                                "gflops": float(r.get("gflops", 0.0)),
                                "epoch_time_s": float(r.get("epoch_time_s", 0.0)),
                                "dna": r.get("dna", ""),
                            }
                        )
                    except (KeyError, ValueError):
                        continue
        except Exception:
            pass

    # Deduplicate by epoch
    by_ep = {r["epoch"]: r for r in rows}
    rows = [by_ep[k] for k in sorted(by_ep.keys())]

    logs_tail = ""
    log_path = save_dir / "logs.txt"
    if log_path.exists():
        try:
            all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            logs_tail = "\n".join(all_lines[-60:])
        except Exception:
            pass

    events: List[Dict[str, Any]] = []
    ev_path = save_dir / "plasticity_history.json"
    if ev_path.exists():
        try:
            data = json.loads(ev_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                events = data[-10:]
        except Exception:
            pass

    plots_dir = save_dir / "plots"
    plot_files = []
    if plots_dir.exists():
        for name in ("training_curves.png", "evolution_dynamics.png", "morphology_heatmap.png"):
            p = plots_dir / name
            if p.exists():
                plot_files.append({"name": name, "mtime": int(p.stat().st_mtime)})

    return {
        "save_dir": str(save_dir),
        "latest": rows[-1] if rows else None,
        "history": rows[-30:],
        "total_logged_epochs": len(rows),
        "logs_tail": logs_tail,
        "events": events,
        "plots": plot_files,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=2">
<title>MorphoPDE Live Monitor</title>
<style>
  :root {
    --bg: #0b1120; --card: #111827; --border: #1f2937;
    --text: #f3f4f6; --muted: #9ca3af; --accent: #38bdf8;
    --green: #34d399; --amber: #fbbf24; --purple: #a78bfa; --red: #f87171;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 12px; max-width: 1080px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  h1 { font-size: 1.15rem; font-weight: 700; color: var(--accent); }
  .pill { font-size: 0.75rem; background: #1e293b; border: 1px solid #334155; padding: 4px 10px; border-radius: 999px; color: var(--muted); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 12px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
  .k { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 4px; }
  .v { font-size: 1.35rem; font-weight: 700; }
  .sub { font-size: 0.75rem; color: var(--muted); margin-top: 3px; word-break: break-all; }
  .green { color: var(--green); } .amber { color: var(--amber); } .purple { color: var(--purple); } .accent { color: var(--accent); }
  .section { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; margin-bottom: 12px; }
  .sec-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 8px; flex-wrap: wrap; }
  .sec-title { font-size: 0.92rem; font-weight: 700; color: #e2e8f0; }
  button { background: #1d4ed8; color: #fff; border: none; border-radius: 8px; padding: 6px 12px; font-size: 0.78rem; font-weight: 600; cursor: pointer; }
  button:active { opacity: 0.8; }
  pre { background: #020617; border: 1px solid #1e293b; border-radius: 8px; padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.72rem; line-height: 1.38; overflow-x: auto; white-space: pre; color: #cbd5e1; max-height: 360px; overflow-y: auto; }
  .gpu-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .gpu-chip { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 8px 10px; font-size: 0.78rem; flex: 1 1 210px; }
  .plots { display: grid; grid-template-columns: 1fr; gap: 10px; }
  .plots img { width: 100%; border-radius: 8px; border: 1px solid #1e293b; background: #fff; }
  .ev-item { font-size: 0.76rem; padding: 6px 8px; border-left: 3px solid var(--amber); background: #0f172a; border-radius: 4px; margin-bottom: 6px; font-family: ui-monospace, monospace; word-break: break-word; }
  .bar-bg { height: 6px; background: #1e293b; border-radius: 99px; overflow: hidden; margin-top: 6px; }
  .bar-fg { height: 100%; background: linear-gradient(90deg, #2563eb, #34d399); transition: width 0.3s; }
</style>
</head>
<body>
<header>
  <h1>MorphoPDE Live Monitor</h1>
  <div style="display:flex;gap:8px;align-items:center;">
    <span class="pill" id="status-pill">Connecting...</span>
    <button onclick="refreshNow()">Refresh</button>
  </div>
</header>

<div class="grid">
  <div class="card">
    <div class="k">Epoch</div>
    <div class="v accent" id="m-ep">--</div>
    <div class="bar-bg"><div class="bar-fg" id="m-bar" style="width:0%"></div></div>
  </div>
  <div class="card">
    <div class="k">Best Top-1</div>
    <div class="v green" id="m-best">--</div>
    <div class="sub" id="m-top5">Top-5: --</div>
  </div>
  <div class="card">
    <div class="k">Latest Top-1</div>
    <div class="v" id="m-top1">--</div>
    <div class="sub" id="m-loss">Loss: --</div>
  </div>
  <div class="card">
    <div class="k">Model Size</div>
    <div class="v purple" id="m-params">--</div>
    <div class="sub" id="m-gflops">GFLOPs: --</div>
  </div>
</div>

<div class="section">
  <div class="sec-head">
    <span class="sec-title">Live Screen Terminal</span>
    <span class="pill" id="scr-pill">--</span>
  </div>
  <pre id="scr-box">Loading screen output...</pre>
</div>

<div class="section">
  <div class="sec-head"><span class="sec-title">GPU Telemetry</span></div>
  <div class="gpu-row" id="gpu-box"><span class="sub">Reading nvidia-smi...</span></div>
</div>

<div class="section">
  <div class="sec-head">
    <span class="sec-title">Recent Autopoietic Evolution</span>
    <span class="pill" id="dna-pill">--</span>
  </div>
  <div id="ev-box"><span class="sub">No evolution events yet.</span></div>
</div>

<div class="section">
  <div class="sec-head">
    <span class="sec-title">Paper Plots (Auto-Generated)</span>
    <button onclick="regenPlots()">Rebuild Plots Now</button>
  </div>
  <div class="plots" id="plots-box"><span class="sub">Plots appear after Epoch 10 or click Rebuild.</span></div>
</div>

<div class="section">
  <div class="sec-head"><span class="sec-title">logs.txt (Latest 60 Lines)</span></div>
  <pre id="log-box">Waiting for logs.txt...</pre>
</div>

<script>
const TOKEN = new URLSearchParams(window.location.search).get("token") || "";
const TOTAL_EP = __TOTAL_EPOCHS__;
function q(path) { return TOKEN ? path + (path.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(TOKEN) : path; }

async function refreshNow() {
  try {
    const r = await fetch(q("/api/status"));
    if (!r.ok) { document.getElementById("status-pill").textContent = "Auth / Error " + r.status; return; }
    const d = await r.json();
    document.getElementById("status-pill").textContent = "Updated " + d.metrics.timestamp;

    const lat = d.metrics.latest;
    if (lat) {
      document.getElementById("m-ep").textContent = lat.epoch + " / " + TOTAL_EP;
      document.getElementById("m-bar").style.width = Math.min(100, (lat.epoch / Math.max(1, TOTAL_EP)) * 100).toFixed(1) + "%";
      document.getElementById("m-best").textContent = lat.best_top1.toFixed(2) + "%";
      document.getElementById("m-top5").textContent = "Top-5: " + lat.val_top5.toFixed(2) + "% | LR: " + lat.lr.toExponential(2);
      document.getElementById("m-top1").textContent = lat.val_top1.toFixed(2) + "%";
      document.getElementById("m-loss").textContent = "Tr: " + lat.train_loss.toFixed(3) + " | Val: " + lat.val_loss.toFixed(3);
      document.getElementById("m-params").textContent = (lat.params / 1e6).toFixed(3) + "M";
      document.getElementById("m-gflops").textContent = lat.gflops.toFixed(3) + "G | " + Math.round(lat.epoch_time_s) + "s/ep";
      document.getElementById("dna-pill").textContent = lat.dna || "--";
    }

    document.getElementById("scr-pill").textContent = d.screen.target ? ("screen: " + d.screen.target) : "no screen";
    const scrBox = document.getElementById("scr-box");
    scrBox.textContent = d.screen.text || "";
    scrBox.scrollTop = scrBox.scrollHeight;

    const logBox = document.getElementById("log-box");
    logBox.textContent = d.metrics.logs_tail || "(empty)";
    logBox.scrollTop = logBox.scrollHeight;

    const gpuBox = document.getElementById("gpu-box");
    if (d.gpus && d.gpus.length) {
      gpuBox.innerHTML = d.gpus.map(g =>
        `<div class="gpu-chip"><b>GPU ${g.index}</b> (${g.name})<br>Util: <b class="green">${g.util}%</b> · VRAM: <b>${g.mem_used}/${g.mem_total} MiB</b> · ${g.temp}°C · ${g.power}W</div>`
      ).join("");
    } else {
      gpuBox.innerHTML = '<span class="sub">No NVIDIA GPU detected</span>';
    }

    const evBox = document.getElementById("ev-box");
    if (d.metrics.events && d.metrics.events.length) {
      evBox.innerHTML = d.metrics.events.slice().reverse().map(ev =>
        `<div class="ev-item"><b>Ep ${ev.epoch}</b> [${String(ev.phase||"").toUpperCase()}] ${(ev.actions||[]).join(", ")} | ${(ev.total_params/1e6).toFixed(3)}M (${ev.gflops||0}G)</div>`
      ).join("");
    }

    const pBox = document.getElementById("plots-box");
    if (d.metrics.plots && d.metrics.plots.length) {
      pBox.innerHTML = d.metrics.plots.map(p =>
        `<a href="${q('/plots/' + p.name + '?t=' + p.mtime)}" target="_blank"><img src="${q('/plots/' + p.name + '?t=' + p.mtime)}" alt="${p.name}"></a>`
      ).join("");
    }
  } catch (e) {
    document.getElementById("status-pill").textContent = "Offline / Retrying...";
  }
}

async function regenPlots() {
  document.getElementById("status-pill").textContent = "Rebuilding plots...";
  await fetch(q("/api/regen_plots"), { method: "POST" });
  await refreshNow();
}

refreshNow();
setInterval(refreshNow, 5000);
</script>
</body>
</html>
"""


def _start_public_tunnel(port: int, token: str) -> Optional[subprocess.Popen]:
    """Launch a zero-config public HTTPS tunnel (prefers cloudflared, falls back to localhost.run)."""
    suffix = f"/?token={token}" if token else "/"

    def _watch_stream(proc: subprocess.Popen, pattern: str, label: str) -> None:
        assert proc.stdout is not None
        found = False
        for line in proc.stdout:
            m = re.search(pattern, line)
            if m and not found:
                url = m.group(0).rstrip("/")
                found = True
                print("\n" + "=" * 72, flush=True)
                print(f"  PUBLIC MOBILE LINK ({label}):", flush=True)
                print(f"  {url}{suffix}", flush=True)
                print("=" * 72 + "\n", flush=True)

    if shutil.which("cloudflared") is not None:
        print("Starting Cloudflare Quick Tunnel (free, no signup)...", flush=True)
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(
            target=_watch_stream,
            args=(proc, r"https://[a-zA-Z0-9\-]+\.trycloudflare\.com", "Cloudflare"),
            daemon=True,
        ).start()
        return proc

    if shutil.which("ssh") is not None:
        print("cloudflared not found -> falling back to SSH tunnel (localhost.run, zero install)...", flush=True)
        proc = subprocess.Popen(
            [
                "ssh",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ServerAliveInterval=30",
                "-R",
                f"80:127.0.0.1:{port}",
                "nokey@localhost.run",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(
            target=_watch_stream,
            args=(proc, r"https://[a-zA-Z0-9\-\.]+\.(?:lhr\.life|localhost\.run)", "localhost.run"),
            daemon=True,
        ).start()
        return proc

    print("WARNING: Neither cloudflared nor ssh found. Running locally only.", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Live mobile training & GNU screen web monitor.")
    parser.add_argument("--save-dir", type=str, required=True, help="Training save dir (e.g. outputs/rg_morphopde_pico_1.2m_v5)")
    parser.add_argument("--screen", type=str, default="", help="GNU screen session name to capture live (optional)")
    parser.add_argument("--total-epochs", type=int, default=300, help="Total planned epochs for progress bar")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (use 127.0.0.1 with --public)")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port")
    parser.add_argument("--token", type=str, default="", help="Secret URL token (auto-generated if --public and omitted)")
    parser.add_argument("--no-token", action="store_true", help="Disable token auth (not recommended for public links)")
    parser.add_argument("--public", action="store_true", help="Open a public HTTPS link viewable on any phone")
    args = parser.parse_args()

    save_dir = Path(args.save_dir).resolve()
    token = "" if args.no_token else (args.token or (secrets.token_urlsafe(9) if args.public else ""))
    page_bytes = DASHBOARD_HTML.replace("__TOTAL_EPOCHS__", str(max(1, args.total_epochs))).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            return  # Keep terminal clean

        def _check_auth(self, parsed: Any) -> bool:
            if not token:
                return True
            qs = parse_qs(parsed.query)
            provided = (qs.get("token") or [""])[0]
            return secrets.compare_digest(provided, token)

        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if not self._check_auth(parsed):
                self.send_error(HTTPStatus.FORBIDDEN, "Missing or invalid ?token=...")
                return

            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if parsed.path == "/api/status":
                data = {
                    "metrics": _read_metrics(save_dir),
                    "screen": _capture_screen(args.screen),
                    "gpus": _read_gpu_stats(),
                }
                self._send_json(data)
                return

            if parsed.path.startswith("/plots/"):
                fname = Path(parsed.path).name
                if fname not in ("training_curves.png", "evolution_dynamics.png", "morphology_heatmap.png"):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                fpath = save_dir / "plots" / fname
                if not fpath.exists():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if not self._check_auth(parsed):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if parsed.path == "/api/regen_plots":
                try:
                    from scripts.plot_training_report import generate_paper_plots

                    generate_paper_plots(save_dir, total_epochs=args.total_epochs)
                    self._send_json({"ok": True})
                except Exception as exc:
                    self._send_json({"ok": False, "error": html.escape(str(exc))}, code=500)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    local_suffix = f"/?token={token}" if token else "/"
    print(f"MorphoPDE Live Monitor listening on http://{args.host}:{args.port}{local_suffix}", flush=True)
    print(f"Watching save_dir: {save_dir} | screen: {args.screen or '(none)'}", flush=True)

    tunnel_proc = _start_public_tunnel(args.port, token) if args.public else None
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MorphoPDE Live Monitor...", flush=True)
    finally:
        server.server_close()
        if tunnel_proc is not None:
            tunnel_proc.terminate()


if __name__ == "__main__":
    main()
