"""Download the official NCERT Class 1-10 core books (English and Hindi) into a PRIVATE reference folder.

    python -X utf8 -I experiments/tutor/fetch_ncert_private.py

Owner's decision, 19 Dec 2026. The books are all rights reserved; NCERT's notice allows downloading them for reference but
not republishing them or using them in digital content packages or software. So they are only read to see which
topics a chapter covers and to check facts. Their text is never trained on, shown, packed, committed or uploaded.
Reads data/edtech/private_ncert/books.json (code, class, subject, title, url, bytes); writes zips/<code>.zip and status.json.
"""
import hashlib
import json
import os
import re
import time
import urllib.request
import zipfile
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data" / "edtech" / "private_ncert"
CORE = {"English", "Hindi", "Mathematics", "Science", "Social Science", "The World Around Us"}


def wanted(b):
    m = re.search(r"\(([^()]*)\)\s*$", b["title"])
    other = m and m[1].strip().lower() not in ("english", "hindi")
    return b["subject"] in CORE and not b.get("skip") and not other and b["code"][1] != "u" and b.get("bytes")   # ?u??? = Urdu


def main():
    books = [b for b in json.load(open(D / "books.json", encoding="utf-8")) if wanted(b)]
    books.sort(key=lambda b: ({10: 0, 7: 1, 8: 2, 9: 3, 6: 4}.get(b["class"], 5 + b["class"]), b["bytes"]))
    (D / "zips").mkdir(exist_ok=True)
    status = {}
    print(f"{len(books)} books, {sum(b['bytes'] for b in books) / 1e9:.2f} GB", flush=True)
    for b in books:
        assert b["url"].startswith("https://ncert.nic.in/")
        out, part = D / "zips" / f"{b['code']}.zip", D / "zips" / f"{b['code']}.part"
        err = None
        for attempt in range(12):           # the server cuts long downloads off: go on from the bytes already here
            if out.exists():
                break
            try:
                have = part.stat().st_size if part.exists() else 0
                if have > b["bytes"]:
                    part.unlink()
                    have = 0
                if have < b["bytes"]:
                    req = urllib.request.Request(b["url"], headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes={have}-"} if have else {})})
                    with urllib.request.urlopen(req, timeout=90) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                        while chunk := r.read(1 << 18):
                            f.write(chunk)
                if part.stat().st_size < b["bytes"]:
                    raise OSError(f"cut off at {part.stat().st_size} of {b['bytes']}")
                with zipfile.ZipFile(part) as z:
                    if z.testzip() or not any(n.lower().endswith(".pdf") for n in z.namelist()):
                        z.close()
                        part.unlink()           # whole but damaged: start again
                        raise ValueError("bad zip")
                os.replace(part, out)
            except Exception as e:      # noqa: BLE001  (recorded, retried, then reported)
                err = repr(e)
                time.sleep(min(30, 3 * (attempt + 1)))
        ok = out.exists()
        status[b["code"]] = {**{k: b[k] for k in ("class", "subject", "title", "url")}, "ok": ok, "error": None if ok else err}
        if ok:
            with zipfile.ZipFile(out) as z:
                status[b["code"]]["pdfs"] = sum(n.lower().endswith(".pdf") for n in z.namelist())
            status[b["code"]].update(bytes=out.stat().st_size, sha256=hashlib.file_digest(open(out, "rb"), "sha256").hexdigest())
        json.dump(status, open(D / "status.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(b["class"], b["code"], b["title"][:40], "ok" if ok else "FAILED " + str(err), flush=True)
        time.sleep(1)
    bad = [c for c, s in status.items() if not s["ok"]]
    print(f"DONE ok {len(status) - len(bad)} failed {bad}")


if __name__ == "__main__":
    main()
