"""Builds the five Class 6 demo packs (edtech/packs/class6_<subject>/) into data/packs/ and the app's assets.

    python -X utf8 edtech/packs/class6_build.py [subject ...] [--no-vectors] [--no-assets]

For each subject: class6_check.py must pass; the demo's page-scan, copy-check and answer-sheet examples (demo.json)
are drawn as photos (page_<lang>.jpg, copy_<lang>.jpg, sheet_<lang>.jpg) by headless Chrome, which lays out Hindi correctly (PIL
here cannot), then tilted and softened a little like a phone photo; the chunks get EmbeddingGemma vectors
(edtech/packs/vectors/embed.py, as class10_maths_hi --vectors); the pack zip has manifest.json, chunks.jsonl,
questions.jsonl, learn.jsonl, qa.jsonl, demo.json, the photos and vectors.f16, every file with its sha256 in the manifest.
qa.jsonl is the answer bank: our own Class 6 Q&A for the subject (edtech/qa/class6/, QA_SPEC.md), which the app
answers from when a question matches one closely (Assistant.fromBank). Calculator steps "<<a=b>>" are written out
as "a = b". English and Hindi rows get chapter_no 0 (any chapter): their packs teach grammar chapters, not the
book's, so the Q&A's book chapter numbers do not fit; Cambridge extra rows too. MCQ and fill-in rows are left out.
All text is our own (edtech/licences.json source anulm_written).
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data" / "packs"
ASSETS = ROOT / "mobile" / "android" / "app" / "src" / "main" / "assets" / "packs"
SUBJECTS = ["maths", "science", "english", "hindi", "social"]
TITLES = {"maths": "Maths", "science": "Science", "english": "English", "hindi": "Hindi", "social": "Social Science"}
VERSION = 1
CREATED = "2026-12-16"
DIMS = 256
MIN_COSINE = 0.40
CHROME = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)
VENV_PY = os.environ.get("ANULM_EMBED_PY", "C:/Users/mobirizer/.venvs/train/Scripts/python.exe")   # PIL, onnxruntime


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def page_html(heading: str, lines: list[str], lang: str) -> tuple[str, int]:
    font = "'Nirmala UI', 'Mangal', sans-serif" if lang == "hi" else "Georgia, 'Times New Roman', serif"
    body = "".join(f"<p>{html.escape(l)}</p>" for l in lines)
    h = 230 + 66 * len(lines)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#f6f3ec}} .pg{{width:1080px;height:{h}px;box-sizing:border-box;padding:80px 90px;font-family:{font};color:#1b1b20}}
h1{{font-size:50px;margin:0 0 34px;font-weight:700}} p{{font-size:38px;line-height:66px;margin:0}}
</style></head><body><div class="pg"><h1>{html.escape(heading)}</h1>{body}</div></body></html>""", h


def copy_html(lines: list[str], lang: str) -> tuple[str, int]:
    # Comic Sans: a hand-lettered look with plain digits (the phone's reader took the 9 of Ink Free and of Segoe
    # Print for the Bengali digit seven); Devanagari in an English copy falls back to Nirmala UI.
    font = "'Nirmala UI', sans-serif" if lang == "hi" else "'Comic Sans MS', 'Nirmala UI', cursive"
    size = 46 if lang == "hi" else 46
    body = "".join(f'<p style="margin-left:{(i * 7) % 18}px">{html.escape(l)}</p>' for i, l in enumerate(lines))
    h = 200 + 96 * len(lines)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0}} .pg{{width:1080px;height:{h}px;box-sizing:border-box;padding:70px 60px 0 130px;font-family:{font};color:#1d3a8a;
background:#fcfcf6 repeating-linear-gradient(#fcfcf6 0 94px,#a9c4e4 94px 96px);background-position:0 54px;position:relative}}
.pg:before{{content:"";position:absolute;left:100px;top:0;bottom:0;width:2px;background:#e3a0a0}}
p{{font-size:{size}px;line-height:96px;margin:0;white-space:nowrap}}
</style></head><body><div class="pg">{body}</div></body></html>""", h


def shoot(doc: str, h: int, png: Path, work: Path) -> None:
    f = work / (png.stem + ".html")
    f.write_text(doc, encoding="utf-8")
    r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        f"--user-data-dir={work / 'chrome'}", "--no-first-run", "--no-default-browser-check",
                        f"--window-size=1080,{h}", f"--screenshot={png}", f.as_uri()], capture_output=True, text=True, timeout=120)
    if not png.exists():
        raise SystemExit(f"Chrome made no screenshot for {png.name}: {r.stderr[-800:]}")


PHOTO = r"""
import sys, random
from PIL import Image, ImageFilter
src, dst, seed, kind = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
random.seed(seed)
im = Image.open(src).convert("RGB")
bg = (246, 243, 236) if kind == "page" else (252, 252, 246)   # copy and sheet: ruled paper
angle = random.choice([-1, 1]) * random.uniform(0.5, 1.1)
im = im.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=bg).filter(ImageFilter.GaussianBlur(0.6))
im.save(dst, quality=86, optimize=True)
"""


def photos(subject: str, demo: dict, work: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    script = work / "photo.py"
    script.write_text(PHOTO, encoding="utf-8")
    for lang in ("en", "hi"):
        ps = demo["page_scan"][lang]
        doc, h = page_html(ps["heading"], ps["lines"], lang)
        shoot(doc, h, work / f"page_{lang}.png", work)
        cc = demo["copy_check"][lang]
        doc, h = copy_html(cc["handwritten"], lang)
        shoot(doc, h, work / f"copy_{lang}.png", work)
        kinds = ["page", "copy"]
        sh = demo.get("answer_sheet", {}).get(lang)
        if sh:   # the demo answer sheet: numbered answers in the same handwriting as the copy
            doc, h = copy_html(sh["handwritten"], lang)
            shoot(doc, h, work / f"sheet_{lang}.png", work)
            kinds.append("sheet")
        for kind in kinds:
            jpg = work / f"{kind}_{lang}.jpg"
            subprocess.run([VENV_PY, "-I", str(script), str(work / f"{kind}_{lang}.png"), str(jpg), f"{subject}-{kind}-{lang}", kind], check=True)
            out[jpg.name] = jpg.read_bytes()
    return out


def vectors(subject: str, chunks_file: Path, n: int) -> tuple[bytes, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"class6_{subject}_v{VERSION}.vectors.f16"
    r = subprocess.run([VENV_PY, "-X", "utf8", str(HERE / "vectors" / "embed.py"), "vectors", str(chunks_file), str(DIMS), str(out)],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("embedding failed:\n" + r.stderr[-2000:])
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    b = out.read_bytes()
    assert len(b) == n * DIMS * 2 and meta["count"] == n
    return b, {
        "model": meta["model"], "revision": meta["revision"],
        "licence": "Gemma Terms of Use (https://gemma.ai/resources/terms); notice: Gemma is provided under and subject to the "
                   "Gemma Terms of Use found at gemma.ai/resources/terms",
        "model_sha256": meta["model_sha256"], "file": "vectors.f16", "dtype": "float16", "dims": DIMS, "count": n,
        "normalised": True, "prompt_doc": meta["prompt_doc"], "prompt_query": meta["prompt_query"],
        "prompt_version": meta.get("prompt_version"),
        "pooling": "model output sentence_embedding, first dims kept, L2-normalised again",
        "fusion": {"method": "rrf", "k": 60, "depth": 20}, "min_cosine": MIN_COSINE,
    }


# A child's question matches a bank question by meaning when the cosine reaches this and the other rules hold
# (AnswerBank.byMeaning). Picked on our own rewordings (edtech/packs/vectors/qa_bench.py, qa_paraphrases.jsonl):
# 0.70 took 19 of 24 rewordings and none wrongly; lower let off-topic questions through.
QA_MIN_COSINE = 0.70


def qa_vectors(subject: str, qa: bytes) -> tuple[bytes, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    src, out = OUT / f"class6_{subject}_v{VERSION}.qa.jsonl", OUT / f"class6_{subject}_v{VERSION}.qa_vectors.f16"
    src.write_bytes(qa)
    r = subprocess.run([VENV_PY, "-X", "utf8", str(HERE / "vectors" / "embed.py"), "qvectors", str(src), str(DIMS), str(out)],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("embedding the answer bank failed:\n" + r.stderr[-2000:])
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    n = qa.count(b"\n")
    b = out.read_bytes()
    assert len(b) == n * DIMS * 2 and meta["count"] == n
    return b, {"file": "qa_vectors.f16", "dtype": "float16", "dims": DIMS, "count": n, "normalised": True,
               "model_sha256": meta["model_sha256"], "prompt": meta["prompt"], "prompt_version": meta["prompt_version"],
               "min_cosine": QA_MIN_COSINE}


QA = ROOT / "edtech" / "qa" / "class6"
CALC = __import__("re").compile(r"<<(.*?)=([^=<>]*?)>>")


def qa_bank(subject: str) -> bytes:
    """The subject's answer bank (qa.jsonl) from edtech/qa/class6/<subject>.jsonl and cambridge_extra.jsonl."""
    rows = [json.loads(l) for l in (QA / f"{subject}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    extra = QA / "cambridge_extra.jsonl"
    if extra.exists():
        rows += [r for r in (json.loads(l) for l in extra.read_text(encoding="utf-8").splitlines() if l.strip()) if r["subject"] == subject]
    by_chapter = subject in ("maths", "science", "social")
    out, seen = [], set()
    for r in rows:
        if r["kind"] in ("mcq", "fill"):        # options and blanks are no answer to a child's own question
            continue
        assert r["src"] == "anulm_written" and r["id"] not in seen, r["id"]
        seen.add(r["id"])
        # "<<7 × 7=49>>" -> "7 × 7 = 49"; a comparison step "<<64 > 49=yes>>" -> "64 > 49"
        ans = CALC.sub(lambda m: m.group(1).strip() if m.group(2).strip() == "yes"
                       else f"{m.group(1).strip()} = {m.group(2).strip()}", r["answer"]).strip()
        assert "<<" not in ans and ">>" not in ans and ans and r["question"].strip(), r["id"]
        out.append({"id": r["id"], "chapter_no": int(r.get("chapter_no") or 0) if by_chapter and r["board"] != "cambridge" else 0,
                    "lang": r["lang"], "kind": r["kind"], "question": r["question"].strip(), "answer": ans, "src": r["src"]})
    return "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out).encode("utf-8")


def build(subject: str, with_vectors: bool) -> Path:
    d = HERE / f"class6_{subject}"
    r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "class6_check.py"), subject], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"class6_check.py {subject} failed:\n{r.stdout}")
    data = {f: (d / f).read_bytes() for f in ("chunks.jsonl", "questions.jsonl", "demo.json")}
    if (d / "learn.jsonl").exists(): data["learn.jsonl"] = (d / "learn.jsonl").read_bytes()
    data["qa.jsonl"] = qa_bank(subject)
    demo = json.loads(data["demo.json"])
    chunks = [json.loads(l) for l in data["chunks.jsonl"].decode("utf-8").splitlines() if l.strip()]
    qs = [json.loads(l) for l in data["questions.jsonl"].decode("utf-8").splitlines() if l.strip()]
    work = Path(tempfile.mkdtemp(prefix=f"c6_{subject}_"))
    try:
        data.update(photos(subject, demo, work))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    embedding = qa_embedding = None
    if with_vectors:
        data["vectors.f16"], embedding = vectors(subject, d / "chunks.jsonl", len(chunks))
        data["qa_vectors.f16"], qa_embedding = qa_vectors(subject, data["qa.jsonl"])
    manifest = {
        "pack_id": f"class6_{subject}", "class": 6, "subject": subject, "lang": "hi+en",
        "title": f"Class 6 {TITLES[subject]}", "version": VERSION, "created": CREATED, "demo": True,
        "licence": {"src": sorted({x["src"] for x in chunks + qs}),
                    "summary": "Own work of the AnuLM team (edtech/licences.json source 'anulm_written'): explanations, questions, "
                               "the example page and the example copy written for this demo, and the Q&A answer bank; no NCERT, Bihar Board or UP Board text."},
        "counts": {"chunks": len(chunks), "questions": len(qs), "learn_steps": data.get("learn.jsonl", b"").count(b"\n"),
                   "qa": data["qa.jsonl"].count(b"\n"), "chapters": len({x["chapter_no"] for x in chunks})},
        "files": {f: {"sha256": sha(b), "size": len(b)} for f, b in data.items()},
        "min_app_version": "0.3.0",
        "retrieval": "bm25-v1+vec-rrf-v1" if embedding else "bm25-v1",
        "embedding": embedding,
        **({"qa_embedding": qa_embedding} if qa_embedding else {}),
    }
    mbytes = (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"class6_{subject}_v{VERSION}.pack"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, b in [("manifest.json", mbytes)] + list(data.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 16, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED if name.endswith(".jpg") else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, b)
    b = path.read_bytes()
    print(f"{path.name}  {len(b):,} bytes  sha256 {sha(b)}  chunks {len(chunks)} questions {len(qs)}")
    return path


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not CHROME:
        raise SystemExit("needs Chrome or Edge for the example photos")
    for s in args or SUBJECTS:
        p = build(s, "--no-vectors" not in sys.argv)
        if "--no-assets" not in sys.argv:
            ASSETS.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, ASSETS / p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
