"""Verify, unpack and index LibriSpeech train-clean-360 (CC BY 4.0).
  python -I prep_ls360.py C:/workspace/AnuLM
Archive: data/raw/openslr__librispeech/train-clean-360.tar.gz (md5 from openslr md5sum.txt)
Unpacks only .flac / .trans.txt members with safe relative paths under LibriSpeech/train-clean-360/.
Manifest data/next/speech_ls360.jsonl: {text (lowercased), audio (abs flac path), seconds}, 0.4-20 s,
the shape omni_data.librispeech_rows writes for train-clean-100."""
import collections, hashlib, json, sys, tarfile
from pathlib import Path, PurePosixPath

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(sys.argv[1])
RAW = ROOT / "data" / "raw" / "openslr__librispeech"
TAR = RAW / "train-clean-360.tar.gz"
OUT = RAW / "LibriSpeech" / "train-clean-360"
MIN_S, MAX_S = 0.4, 20.0


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main():
    want = {l.split()[1]: l.split()[0] for l in open(RAW / "md5sum.txt") if l.strip()}["train-clean-360.tar.gz"]
    got = md5(TAR)
    print("md5", got, "OK" if got == want else f"MISMATCH (want {want})", flush=True)
    if got != want:
        sys.exit(1)
    n = 0
    with tarfile.open(TAR) as t:
        for m in t:
            pp = PurePosixPath(m.name)
            if not m.isfile() or ".." in pp.parts or pp.is_absolute() or pp.parts[:2] != ("LibriSpeech", "train-clean-360"):
                continue
            if not (m.name.endswith(".flac") or m.name.endswith(".trans.txt")):
                continue
            dest = RAW.joinpath(*pp.parts)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(t.extractfile(m).read())
            n += 1
            if n % 20000 == 0:
                print(f"  unpacked {n}", flush=True)
    print(f"unpacked {n} files", flush=True)
    import soundfile as sf
    rows, skipped = [], collections.Counter()
    speakers = set()
    for tr in sorted(OUT.rglob("*.trans.txt")):
        for line in tr.read_text(encoding="utf-8").splitlines():
            utt, _, text = line.partition(" ")
            flac = tr.parent / f"{utt}.flac"
            if not text.strip() or not flac.exists():
                skipped["missing"] += 1; continue
            info = sf.info(str(flac))
            dur = info.frames / info.samplerate
            if not (MIN_S <= dur <= MAX_S):
                skipped["duration"] += 1; continue
            speakers.add(utt.split("-")[0])
            rows.append({"text": text.strip().lower(), "audio": str(flac.resolve()), "seconds": round(dur, 2)})
    dest = ROOT / "data" / "next" / "speech_ls360.jsonl"
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # held-out check: LibriSpeech dev/test speakers must not appear
    held = set()
    for split in ("dev-clean", "dev-other", "test-clean", "test-other"):
        d = ROOT / "data" / "librispeech" / "LibriSpeech" / split
        if d.exists():
            held |= {p.name for p in d.iterdir()}
    dc = ROOT / "data" / "speech_devclean.jsonl"
    if dc.exists():
        held |= {Path(json.loads(l)["audio"].replace("\\", "/")).name.split("-")[0] for l in open(dc, encoding="utf-8")}
    stats = {"clips": len(rows), "hours": round(sum(r["seconds"] for r in rows) / 3600, 2), "skipped": dict(skipped),
             "speakers": len(speakers), "speaker_overlap_with_local_dev_test": len(speakers & held),
             "local_dev_test_speaker_dirs_checked": len(held)}
    json.dump(stats, open(dest.with_suffix(".stats.json"), "w"), indent=1)
    print(stats)


if __name__ == "__main__":
    main()
