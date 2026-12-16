"""One-command launcher for the Autonomous FPV RC Car Smartphone Web App.

Usage:
    python start.py
    python start.py --source sim --track course_mat
    python start.py --source video --video videos/20260629103348.mp4
    python start.py --source car
"""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import urllib.request
import webbrowser

import uvicorn


def _detect_lan_ip() -> str:
    """Return this PC's local Wi-Fi IP address so phones can connect easily."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _open_browser_when_ready(url: str, timeout_s: float = 20.0) -> None:
    """Wait until FastAPI responds 200 on /api/status, then open the browser."""
    deadline = time.monotonic() + timeout_s
    health_url = url.rstrip("/") + "/api/status"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the Autonomous FPV RC Car Web App.")
    parser.add_argument("--source", choices=["sim", "video", "car"], default="sim", help="Initial frame source")
    parser.add_argument("--track", default="course_mat", help="Initial simulator track preset")
    parser.add_argument("--video", default="", help="Initial video path when --source video")
    parser.add_argument("--host", default="0.0.0.0", help="Server bind host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--open", action="store_true", help="Open browser automatically once server is ready")
    args = parser.parse_args()

    os.environ["RC_SOURCE"] = args.source
    os.environ["RC_TRACK"] = args.track
    if args.video:
        os.environ["RC_VIDEO"] = args.video

    lan_ip = _detect_lan_ip()
    local_url = f"http://127.0.0.1:{args.port}"
    print("\n========================================================")
    print("  The Amazing Race — Autonomous FPV RC Car Web App")
    print(f"  Initial source : {args.source} ({args.track if args.source == 'sim' else args.video or 'live'})")
    print(f"  Local PC URL   : {local_url}")
    print(f"  Smartphone URL : http://{lan_ip}:{args.port}")
    print("========================================================\n")

    if args.open:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(local_url,),
            name="browser-opener",
            daemon=True,
        ).start()

    uvicorn.run("src.web_app.main:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
