"""Serve model files to a phone or emulator on USB, for testing Offline mode's download locally.

Listens on 127.0.0.1 only (the device reaches it through `adb reverse tcp:8765 tcp:8765`), supports
HTTP Range (resume), and can slow down so a download can be paused mid-way. Nothing leaves this PC.

    python tools/serve_model.py mobile/out [--port 8765] [--kbps 20000]
    adb reverse tcp:8765 tcp:8765
    python tools/serve_model.py --manifest mobile/out/anulm_omni_onefile_v11 > model_manifest.json
    adb push model_manifest.json /sdcard/Android/data/ai.anulm.mobile/files/   # debug builds read it
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def manifest(stem: str, port: int) -> dict:
    files = []
    for name, ext in (("anulm.json", ".json"), ("anulm.pte", ".pte")):
        p = Path(stem + ext)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files.append({"name": name, "url": f"http://127.0.0.1:{port}/{p.name}", "sha256": h.hexdigest(), "size": p.stat().st_size})
    return {"version": "local-test", "files": files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default="mobile/out")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--kbps", type=int, default=0, help="limit speed (kilobytes/s), 0 = no limit")
    ap.add_argument("--manifest", help="print a manifest for <stem>.pte/.json and exit")
    a = ap.parse_args()
    if a.manifest:
        print(json.dumps(manifest(a.manifest, a.port), indent=1))
        return
    root = Path(a.root).resolve()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            p = (root / self.path.lstrip("/").split("?")[0]).resolve()
            if root not in p.parents or not p.is_file():
                self.send_error(404); return
            size = p.stat().st_size
            start = 0
            m = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range", ""))
            if m:
                start = int(m.group(1))
                if start >= size:
                    self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
                self.send_response(206); self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(size - start)); self.send_header("Accept-Ranges", "bytes"); self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                t0, sent = time.time(), 0
                try:
                    for chunk in iter(lambda: f.read(1 << 16), b""):
                        self.wfile.write(chunk); sent += len(chunk)
                        if a.kbps:
                            ahead = sent / (a.kbps * 1024) - (time.time() - t0)
                            if ahead > 0:
                                time.sleep(ahead)
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                    pass

        def log_message(self, fmt, *args):
            sys.stderr.write(f"{self.address_string()} {fmt % args} range={self.headers.get('Range')}\n")

    print(f"serving {root} on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
