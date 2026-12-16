"""Shared helpers for the open study-material builders (fetch_*.py, clean_chunk.py).

Everything downloaded goes under data/edtech/open/<source>/ (git-ignored). Downloads are untrusted data:
they are only parsed as JSON / HTML / text by our own code here, never executed.

Network etiquette: one User-Agent with no personal details, a fixed pause between requests per host,
`maxlag` on Wikimedia APIs, and a disk cache so a rebuild does not fetch a page twice.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPEN = ROOT / "data" / "edtech" / "open"
UA = "AnuLM-edu-research/0.1"
TODAY = _dt.date.today().isoformat()

_last: dict[str, float] = {}


def _pause(host: str, gap: float) -> None:
    t = _last.get(host, 0.0)
    wait = gap - (time.time() - t)
    if wait > 0:
        time.sleep(wait)
    _last[host] = time.time()


def http(url: str, data: bytes | None = None, headers: dict | None = None, gap: float = 1.0,
         tries: int = 4, timeout: int = 90) -> bytes:
    """GET (or POST when data is given) with our User-Agent and a per-host pause.

    Some hosts fail Python's certificate store here (a TLS-inspecting root that only the Windows store
    knows); for those we fall back to curl, which still verifies the certificate with the Windows store.
    """
    host = urllib.parse.urlsplit(url).netloc
    h = {"User-Agent": UA, "Accept-Encoding": "identity"}
    h.update(headers or {})
    err = None
    for k in range(tries):
        _pause(host, gap)
        try:
            req = urllib.request.Request(url, data=data, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            err = e
            if e.code in (429, 503):
                ra = e.headers.get("Retry-After")
                time.sleep(min(120, int(ra) if ra and ra.isdigit() else 10 * (k + 1)))
                continue
            if e.code in (404, 410, 400, 401, 403):
                raise
            time.sleep(5 * (k + 1))
        except urllib.error.URLError as e:
            err = e
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                return _curl(url, data, h, timeout)
            time.sleep(5 * (k + 1))
        except (TimeoutError, ConnectionError) as e:
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed after {tries} tries: {url}: {err}")


def _curl(url, data, headers, timeout) -> bytes:
    cmd = ["curl", "-sS", "--fail", "-L", "--max-time", str(timeout)]
    for k, v in headers.items():
        cmd += ["-H", f"{k}: {v}"]
    if data is not None:
        cmd += ["--data-binary", "@-"]
    cmd.append(url)
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout + 30)
    if p.returncode != 0:
        raise RuntimeError(f"curl failed ({p.returncode}): {url}: {p.stderr[:300]!r}")
    return p.stdout


def get_json(url: str, **kw):
    return json.loads(http(url, **kw).decode("utf-8"))


def cached(path: Path, fetch, binary: bool = False):
    """Return the cached file at `path`, or call fetch() and store its result there."""
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes() if binary else path.read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    v = fetch()
    if binary:
        path.write_bytes(v)
    else:
        path.write_text(v, encoding="utf-8")
    return v


def safe_name(s: str, n: int = 80) -> str:
    base = re.sub(r"[^0-9A-Za-z._-]+", "_", s)[:n].strip("_") or "x"
    return f"{base}_{hashlib.sha1(s.encode('utf-8')).hexdigest()[:8]}"


def save_licence_check(source: str, entries: list[dict]) -> Path:
    """Record what licence the source's own official page states, with the URL and the date checked."""
    p = OPEN / source / "licence_check.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"source": source, "checked": TODAY, "entries": entries}, ensure_ascii=False,
                            indent=1), encoding="utf-8")
    return p


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
