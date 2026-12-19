"""One folder with every clean dataset the current AnuLM line is trained and tested on.

    python -X utf8 tools/build_data_root.py [--root ../AnuLM-data] [--no-media]

Reads datasets/registry.json and writes, under the root:
  1_tokenizer/  2_pretrain/  3_finetune/  4_posttrain/  5_speech_image/  6_tests/  media/  DATASETS.json  README.md
- Every dataset is JSONL in ONE row format (anulm/data/standard.py): pretraining text {"text", ...}, everything else {"messages", ...},
  each row with source, license, language, class, subject and split. Every converted row is turned back and compared with its original.
- Duplicates, broken rows and training rows that are also in a test set are dropped (tools/data_registry.py scan).
- 2_pretrain/<name>/text/*.jsonl.zst is the pretraining text, decoded exactly from the token files; tokens/ is the same text ready for
  tools/reproduce.py. Token files and media are HARD LINKS: no extra disk space here, a real copy when the folder is copied elsewhere.
- SKIP below names what is left out and why (older versions inside newer ones, raw sources already built into a corpus).
- Never in the root: the originals, NCERT books (data/edtech/private_ncert) and the private tutor tests (data/edtech/eval_private).
Safe to run again: lists are rebuilt, existing links and finished text shards are kept. Token counts use the model's own 32k tokenizer.
"""
import argparse
import collections
import datetime as dt
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import data_registry as R            # noqa: E402
from anulm.data.standard import from_standard, to_standard   # noqa: E402

STAGE = {"tokenizer": "1_tokenizer", "pretrain": "2_pretrain", "sft": "3_finetune", "post": "4_posttrain", "multimodal": "5_speech_image", "test": "6_tests"}
SKIP = {
    "corpus_v2": "corpus_v3 has the same English and Hindi, with permissively licensed code instead",
    "tok_hi16k_v2": "early Hindi models only", "tok_code32k": "early code models only",
    "chat_v1": "inside chat_v6", "dolly": "inside chat_v6", "multistep": "replaced by multistep_v10", "reasoning": "replaced by calc_v12",
    "toolchoice_v16": "inside toolchoice_v18", "toolchoice_v17": "inside toolchoice_v18",
    "corpus_pilot_math": "experiment: a re-encoded sample of the main corpus for the 400M maths pilot", "tok_multi32k_digits": "experiment: digit-splitting tokenizer, no released model",
    "cmudict": "raw source of ls460_phones", "multistep_test_composed": "older wording of multistep_test", "reasoning_validation": "replaced by calc_v12_validation",
    "gsm8k_indic_hi_therajasekhar_test": "another machine translation of the GSM8K test; gsm8k_hi_nvidia_test is the human-checked one",
    "gsm8k_hindi_bingbangboom_test_main": "same", "gsm8k_hindi_bingbangboom_test_socratic": "same", "indic_gsm8k_hi_ai4bharat_test": "same",
    "gsm8k_socratic_test": "same questions as gsm8k_main_test",
    "gsm8k_indic_hi_therajasekhar": "raw source of math_hindi_clean", "gsm8k_hindi_bingbangboom": "raw source of math_hindi_clean",
    "orca_math_hindi_genvr": "raw source of math_hindi_clean", "orca_math_200k_microsoft": "raw source of math_orca_en_clean",
}
MAIN = Path(os.environ.get("ANULM_MAIN", ROOT.parent / "AnuLM"))     # the checkout that holds the recordings, photos and released tokenizer
MEDIA = (MAIN / "data", ROOT / "data")


OWN_SRC = {"anulm_written"}
# training messages found close to a test message (tests/test_multiquery.py)
NEAR_TEST = ("Set an alarm for 1 am today, then mute the phone, then can you call the ambulance please",)
BYSA, BY, OWN = "CC-BY-SA-4.0", "CC-BY-4.0", "own (AnuLM)"
CORPUS = {"english": ("HuggingFaceFW/fineweb-edu", "ODC-BY-1.0", "en"), "hindi_web": ("HuggingFaceFW/fineweb-2 hin_Deva", "ODC-BY-1.0", "hi"),
          "hindi_wiki": ("wikimedia/wikipedia 20231101.hi", BYSA, "hi"), "python": ("codeparrot/github-code-clean (permissive licences only; repository and licence on every row)", "MIT/Apache-2.0/BSD/ISC/CC0/Unlicense", "python")}
MATHS = {"math_worked_v2_clean": ("openai/gsm8k", "MIT", "en"), "math_orca_en_clean": ("microsoft/orca-math-word-problems-200k", "MIT", "en"),
         "math_hindi_clean": ("gsm8k-indic, gsm8k-hindi, Aryabhatta-Orca-Maths-Hindi", "MIT", "hi")}


def origin(name: str, r: dict, dolly: set, lic: dict) -> tuple[str, str]:
    """(source, licence) of one row."""
    media = str(r.get("audio") or r.get("image") or "")
    src = str(r.get("src") or "")
    if "massive-" in src:                    # also "onestep|massive-...": the sentence is from MASSIVE
        return "AmazonScience/massive", BY
    if src in lic and src != "anulm_written":
        return src, (r.get("licence") or lic[src]).replace("CC BY-SA 4.0", BYSA).replace("CC BY 4.0", BY)
    if src and src not in OWN_SRC and (r.get("licence") or r.get("attribution")):
        raise ValueError(f"{name}: unknown source {src!r}")
    if name.startswith("chat"):
        return ("databricks-dolly-15k", "CC-BY-SA-3.0") if r["question"] in dolly else ("oasst2, Aya, Hindi Wikipedia pairs, own identity rows", "Apache-2.0 and CC-BY-SA-4.0")
    if name.startswith("reading"):
        return ("SQuAD v1.1, Wikipedia passages", BYSA) if r["lang"].endswith("en") else ("MLQA, Wikipedia passages", "CC-BY-SA-3.0 and CC-BY-SA-4.0")
    if name.startswith("intent"):
        return ("BANKING77", BY) if r["lang"] == "en" else ("AmazonScience/massive", BY)
    if "kathbath" in media:
        return "ai4bharat/Kathbath (gated)", BY
    if "mucs" in media:
        return "MUCS 2021, OpenSLR 104", BYSA
    if "fleurs" in media:
        return "google/fleurs hi_in", BY
    if name == "speechocean762":
        return "speechocean762", BY
    if name.startswith(("asr_en", "ls460")):
        return ("LibriSpeech", BY) if name.startswith("asr") else ("LibriSpeech, CMUdict", "CC-BY-4.0 and BSD-2-Clause")
    if name.startswith(("caption", "vqa")):
        return {"textvqa": ("TextVQA, Open Images photos", "CC-BY-4.0, photos CC-BY-2.0"), "docci": ("DOCCI", BY), "localized_narratives": ("Localized Narratives, Open Images photos", "CC-BY-4.0, photos CC-BY-2.0")}.get(r.get("source"), ("VizWiz-VQA", BY))
    if name == "golden_hindi":
        return "Hindi " + str(r.get("source")), BYSA
    if name == "gsm8k_hi_nvidia_test":
        return "nvidia/GSM8K-Hi", BY
    if name.startswith("gsm8k"):
        return "openai/gsm8k", "MIT"
    return "anulm_written", OWN


def dump(r: dict) -> str:
    """One JSON line. The three line breaks str.splitlines() knows and JSON leaves alone are escaped."""
    return json.dumps(r, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085") + "\n"


def text_shard(job) -> dict:
    """Decode one range of a token file into documents, one JSON line each. Checks that some documents encode back to the same ids."""
    import compression.zstd as zstd

    import numpy as np

    from anulm.hf_tok import load_tokenizer
    src, lo, hi, tok_path, meta, dst = job
    note = Path(str(dst) + ".json")
    if note.exists() and Path(dst).exists():
        return json.load(open(note, encoding="utf-8"))
    tok = load_tokenizer(tok_path)
    size = max(tok.vocab) + 1
    parts = [tok.vocab.get(i, b"") for i in range(size)]
    lens = np.array([len(p) for p in parts] + [0] * (65536 - size), dtype=np.int64)
    flat = np.frombuffer(b"".join(parts), dtype=np.uint8)
    at = np.concatenate([[0], np.cumsum(lens)[:-1]])
    m = np.memmap(src, dtype=np.uint16, mode="r")
    docs = bad = wrong = n_bytes = 0
    tmp = str(dst) + ".tmp"
    with zstd.open(tmp, "wt", encoding="utf-8", newline="\n", level=6) as f:
        pos = lo
        while pos < hi:
            ids = np.asarray(m[pos:min(hi, pos + 4_000_000)])
            ends = np.flatnonzero(ids == tok.eos_id)
            if pos + len(ids) < hi:
                assert len(ends), "a document longer than 4M tokens"
                ids = ids[:ends[-1] + 1]
            elif not len(ends) or ends[-1] != len(ids) - 1:
                ends = np.append(ends, len(ids))
            n = lens[ids]
            stop = np.cumsum(n)
            raw = flat[np.repeat(at[ids] - (stop - n), n) + np.arange(stop[-1])].tobytes()
            stop = np.concatenate([[0], stop])
            a = 0
            for e in ends.tolist():
                b = raw[stop[a]:stop[e]]
                if b:
                    try:
                        t = b.decode("utf-8")
                    except UnicodeDecodeError:
                        t, bad = b.decode("utf-8", errors="replace"), bad + 1
                    if docs % 20000 == 0 and e - a < 3000:
                        wrong += list(tok.encode(t)) != ids[a:e].tolist()
                    f.write(dump({"text": t, **meta}))
                    docs += 1
                    n_bytes += len(b)
                a = e + 1
            pos += len(ids)
    os.replace(tmp, dst)
    out = {"docs": docs, "tokens": int(hi - lo), "text_bytes": n_bytes, "bad_utf8": bad, "not_same_ids": wrong}
    json.dump(out, open(note, "w", encoding="utf-8"))
    return out


def code_credits(folder: Path) -> dict:
    """md5 of a file's text -> (repository and path, licence), from the filtered GitHub shards corpus_v3 was built from."""
    import hashlib

    import pyarrow.parquet as pq
    out = {}
    for f in sorted(folder.glob("part-*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(4000):
            for r in b.to_pylist():
                for piece in r["text"].split("<|endoftext|>"):      # 8 files hold the end marker itself and became several documents
                    out[hashlib.md5(piece.encode("utf-8")).digest()] = (f"github.com/{r['repo_name']}/{r['path']}", r["license"])
    return out


def credit_shard(job) -> dict:
    """Give every Python row its own repository and licence in place of the collection's."""
    import compression.zstd as zstd
    import hashlib
    path, credits = job
    note = json.load(open(str(path) + ".json", encoding="utf-8"))
    missing = 0
    with zstd.open(path, "rt", encoding="utf-8") as src, zstd.open(str(path) + ".tmp", "wt", encoding="utf-8", newline="\n", level=6) as dst:
        for line in src:
            r = json.loads(line)
            c = credits.get(hashlib.md5(r["text"].encode("utf-8")).digest())
            missing += c is None
            if c:
                r["source"], r["license"] = c
            dst.write(dump(r))
    os.replace(str(path) + ".tmp", path)
    note.update(credited=note["docs"] - missing, no_credit=missing)
    json.dump(note, open(str(path) + ".json", "w", encoding="utf-8"))
    return note


def pretrain_text(name: str, src: Path, dst: Path, workers: int) -> dict:
    import numpy as np
    m = json.load(open(src / "meta.json", encoding="utf-8"))
    sources = [(k, *CORPUS[k], v["train_tokens"], v["val_tokens"]) for k, v in m["sources"].items()] if name == "corpus_v3" else [("all", *MATHS[name], m["train_tokens"], m["val_tokens"])]
    (dst / "text").mkdir(parents=True, exist_ok=True)
    if (src / "LICENSES.md").exists():
        link(src / "LICENSES.md", dst / "LICENSES.md")
    jobs, eos = [], m["eos_id"]
    for split, col in (("train", 4), ("val", 5)):
        ids, lo = np.memmap(src / f"{split}.u16", dtype=np.uint16, mode="r"), 0
        assert sum(s[col] for s in sources) == len(ids) == m[f"{split}_tokens"], (name, split)
        for s in sources:
            end, part = lo + s[col], 0
            while lo < end:
                hi = min(end, lo + 250_000_000)
                if hi < end:
                    hi += int(np.flatnonzero(ids[hi:hi + 4_000_000] == eos)[0]) + 1
                meta = {"dataset": name, "source": s[1], "license": s[2], "language": s[3], "class": None, "subject": "maths" if name != "corpus_v3" else None, "split": "train" if split == "train" else "validation"}
                jobs.append((str(src / f"{split}.u16"), lo, hi, str(ROOT / m["tokenizer"]), meta, str(dst / "text" / f"{split}-{s[0]}-{part:03d}.jsonl.zst")))
                lo, part = hi, part + 1
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        done = []
        for job, r in zip(jobs, ex.map(text_shard, jobs)):
            done.append(r)
            print("   ", Path(job[5]).name, r, flush=True)
    assert not sum(r["not_same_ids"] for r in done), f"{name}: some text does not encode back to its tokens"
    if name == "corpus_v3":
        code = [(i, j[5]) for i, j in enumerate(jobs) if "-python-" in j[5] and done[i].get("no_credit", 1)]
        if code:
            credits = code_credits(MAIN / "data" / "code_clean")
            with ProcessPoolExecutor(min(4, workers)) as ex:
                for (i, p), r in zip(code, ex.map(credit_shard, [(p, credits) for _, p in code])):
                    done[i] = r
                    print("   ", Path(p).name, r, flush=True)
        left = sum(r.get("no_credit", 0) for r in done)
        assert not left, f"{left} Python files without a repository and licence"
        for f in ("train.u16", "val.u16", "meta.json"):
            link(src / f, dst / "tokens" / f)
    return {"rows": sum(r["docs"] for r in done), "tokens": m["train_tokens"], "val_tokens": m["val_tokens"], "text_bytes": sum(r["text_bytes"] for r in done),
            "bad_utf8": sum(r["bad_utf8"] for r in done), "shards": len(done), "tokenizer": m["tokenizer"], "sources": m["sources"] if name == "corpus_v3" else None}


def near_test(r: dict) -> bool:
    return any(m in str(r.get("question") or "") for m in NEAR_TEST)


def speechocean(src: Path) -> list[dict]:
    """The 5,000 recordings with their text and expert scores; `half` is the set's own train / test division."""
    scores = json.load(open(src / "resource" / "scores.json", encoding="utf-8"))
    rows = []
    for half in ("train", "test"):
        text = dict(l.split(maxsplit=1) for l in open(src / half / "text", encoding="utf-8"))
        for l in open(src / half / "wav.scp", encoding="utf-8"):
            i, p = l.split()
            rows.append({"audio": p, "text": text[i].strip().lower(), "id": i, "half": half, "scores": scores[i]})
    return rows


def language(name: str, r: dict) -> str:
    """For rows that carry no language: from the script, else from the set."""
    if "mucs" in str(r.get("audio")):
        return "hi-en"
    t = str(r.get("text") or r.get("q") or r.get("question") or r.get("prefix") or "")
    return "hi" if any("\u0900" <= c <= "\u097f" for c in t) else "hi-Latn" if name == "agent_hinglish" else "en"


def link(src: Path, dst: Path):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:                     # another drive, or the file system has no hard links
            shutil.copy2(src, dst)


def counter():
    """tokens(list of texts) with the fast tokenizer, after checking it gives the project tokenizer's ids."""
    from tokenizers import Tokenizer

    from anulm.hf_tok import load_tokenizer
    fast, own = Tokenizer.from_file(str(MAIN / "release/AnuLM-Base-400M/tokenizer.json")), load_tokenizer(ROOT / "data/multi32k.json")
    for t in ["Ravi has 45 mangoes; 18 are sold.", "फ़रीदा ने ७१ अमरूद तोड़े। बाकी कितने?", "Kal subah 6 baje alarm laga do", "def f(x):\n    return x + 1\n"]:
        assert fast.encode(t, add_special_tokens=False).ids == list(own.encode(t)), t
    return lambda ts: sum(len(e.ids) for e in fast.encode_batch(ts, add_special_tokens=False))


TITLES = {"pretrain": "Pretraining text", "sft": "Chat, reading and intent", "post": "Tools, calculator steps and tutoring", "multimodal": "Speech and images", "test": "Tests and validation (never trained on)"}


def big(n: int) -> str:
    return f"{n / 1e9:.2f} billion" if n >= 1e9 else f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n:,}"


def readme(out: Path):
    """README.md of the folder, from DATASETS.json."""
    s = json.load(open(out / "DATASETS.json", encoding="utf-8"))
    items = [i for i in s["datasets"] if not i.get("missing")]
    total = sum(i.get("tokens") or 0 for i in items if i["stage"] != "test")
    L = ["# AnuLM clean data", "",
         f"Every dataset the AnuLM model is trained and tested on, in one place and one format. **{big(total)} training tokens** (AnuLM's 32k tokenizer), {s['media_files']:,} recordings and photos ({s['media_bytes'] / 1e9:.0f} GB).",
         f"Made {s['made'][:10]} by `tools/build_data_root.py`; `DATASETS.json` has the builder, source, licence and checksum of every set.", "",
         "## Totals", "", "| | datasets | rows | tokens |", "|---|---|---|---|"]
    for k, t in TITLES.items():
        g = [i for i in items if i["stage"] == k]
        L.append(f"| {t} | {len(g)} | {sum(i.get('rows') or 0 for i in g):,} | {big(sum(i.get('tokens') or 0 for i in g))} |")
    L += ["", "## The one format", "", "JSON lines, UTF-8. Pretraining text is compressed (`.jsonl.zst`):", "", "```json",
          '{"text": "...", "dataset": "corpus_v3", "source": "...", "license": "...", "language": "hi", "class": null, "subject": null, "split": "train"}', "```", "",
          "Everything else is a conversation; speech and image rows add `media`, a path relative to this folder:", "", "```json",
          '{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "dataset": "...", "source": "...", "license": "...",',
          ' "language": "hi-Latn", "class": 6, "subject": "maths", "split": "train", "form": "qa", "extra": {}}', "```", "",
          "Languages: `en`, `hi`, `hi-Latn` (Hindi in Roman letters), `hi-en` (mixed), `python`. `form` and `extra` keep the original fields: `anulm.data.standard.from_standard(row)` gives the original row back.",
          "Duplicates, broken rows and training rows that are also in a test set are already dropped.", "",
          "`2_pretrain/corpus_v3/tokens/` holds the same text as token ids (u16), ready to train on."]
    for k, t in TITLES.items():
        L += ["", f"## {t}", "", "| dataset | rows | tokens | size | languages | licence of the rows |", "|---|---|---|---|---|---|"]
        for i in (x for x in items if x["stage"] == k):
            lic = "; ".join(i["row_licences"]) if i.get("row_licences") else str(i.get("licence") or "")
            lang = i.get("languages") or (dict.fromkeys(["en", "hi", "python"]) if i["name"] == "corpus_v3" else {"hi": 0} if "hindi" in i["name"] else {"en": 0})
            L.append(f"| {i['name']} | {i.get('rows') or 0:,} | {big(i.get('tokens') or 0)} | {i.get('bytes', 0) / 1e6:,.1f} MB | {', '.join(lang)} | {lic.replace('|', '/')} |")
    src = next((i.get("sources") for i in items if i["name"] == "corpus_v3"), None)
    if src:
        L += ["", "## What is in corpus_v3", "", "| part | source | licence | tokens |", "|---|---|---|---|"]
        L += [f"| {k} | {CORPUS[k][0]} | {CORPUS[k][1]} | {big(v['train_tokens'])} |" for k, v in src.items()]
    gated = [(i["name"], i["gated_rows"]) for i in items if i.get("gated_rows")]
    L += ["", "## Left out", "", "NCERT and state board books and the private tutor test are never in this folder."]
    if gated:
        L += ["", "**Before a public copy:** Kathbath recordings need the user to accept its terms on Hugging Face, so a public copy must leave these rows and files out: "
              + ", ".join(f"{n} ({c:,} rows)" for n, c in gated) + "."]
    L += ["", "| not here | why |", "|---|---|"] + [f"| {k} | {v} |" for k, v in s["left_out"].items()]
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT.parent / "AnuLM-data"))
    ap.add_argument("--readme", action="store_true", help="only write README.md again from DATASETS.json")
    ap.add_argument("--no-media", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="a trial: these datasets only, no folder summary")
    a = ap.parse_args()
    if a.readme:
        return readme(Path(a.root))
    out, tokens, tests = Path(a.root), counter(), R.test_keys()
    items, media = [], {}
    lic = {e["id"]: e["licence"] for e in json.load(open(ROOT / "edtech" / "licences.json", encoding="utf-8"))["sources"]}
    dolly = {r["question"] for r in R.rows(ROOT / "data" / "dolly_train.jsonl")}

    def relative(r: dict, folder: Path) -> dict:
        for k in ("audio", "image"):
            if r.get(k):
                src = Path(r[k])
                if not src.is_absolute():       # some test lists are relative to their own folder
                    src = (folder / src).resolve()
                r = {**r, k: "media/" + next(src.relative_to(b) for b in MEDIA if src.is_relative_to(b)).as_posix()}
                media[r[k]] = src
        return r

    for d in R.registry():
        src, name = ROOT / d["path"], d["name"]
        if name in SKIP or (a.only and name not in a.only):
            continue
        item = {"name": name, "stage": d["stage"], "licence": d.get("licence"), "source": d.get("source"), "builder": d.get("builder"), "registry_path": d["path"]}
        items.append(item)
        if not src.exists():
            item["missing"] = True
            continue
        base = out / STAGE[d["stage"]]
        if d["stage"] == "tokenizer":
            dst = base / f"{name}{src.suffix}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        elif d["stage"] == "pretrain":
            dst = base / name
            item.update(pretrain_text(name, src, dst, a.workers))
        else:
            if src.suffix == ".jsonl":
                if d["stage"] == "test":
                    kept = list(R.rows(src))
                else:
                    kept, dup, leaks, broken = R.scan(d, tests)
                    item["dropped"] = {"duplicates": dup, "also in a test": sum(v for k, v in leaks.items() if not k.startswith("filtered")),
                                       "close to a test": sum(near_test(r) for r in kept), "filtered": sum(v for k, v in leaks.items() if k.startswith("filtered")), "broken": broken}
                    kept = [r for r in kept if not near_test(r)]
            elif src.suffix == ".parquet":
                import pyarrow.parquet as pq
                kept = pq.read_table(src).to_pylist()
            else:
                kept = speechocean(src)
            split = "validation" if "validation" in name or name in ("wordgate_v1_dev", "reading_heldout", "chat_heldout", "calc_v12_scoring") else "test" if d["stage"] == "test" else "train"
            rows = []
            for r in kept:
                r = relative(r, src if src.is_dir() else src.parent)
                source, licence = origin(name, r, dolly, lic)
                x = to_standard(r, dataset=name, source=source, license=licence, split=split, language=language(name, r))
                assert from_standard(x) == r, (name, r)
                rows.append(x)
            dst = base / f"{name}.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(map(dump, rows))
            os.replace(tmp, dst)
            n = 0
            for i in range(0, len(rows), 20000):
                n += tokens([m["content"] for x in rows[i:i + 20000] for m in x["messages"] if m["content"]])
            item.update(rows=len(rows), tokens=n, row_licences=dict(collections.Counter(x["license"] for x in rows)), languages=dict(collections.Counter(str(x["language"]) for x in rows)),
                        gated_rows=sum("(gated)" in x["source"] for x in rows))
        item["path"] = dst.relative_to(out).as_posix()
        item["bytes"] = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) if dst.is_dir() else dst.stat().st_size
        item["sha256"], item["partial_hash"] = R.sha(dst)
        print(f"{d['stage']:10} {name:34} rows {item.get('rows', ''):>8} tokens {item.get('tokens', 0):>14,} dropped {item.get('dropped', '')}", flush=True)

    if a.only:
        json.dump(items, open(out / "ONLY.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)       # for tools/update_release.py
        return
    if not a.no_media:
        dirs = {(out / k).parent for k in media}
        for p in dirs:
            p.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda kv: link(kv[1], out / kv[0]), media.items(), chunksize=500))
        gone = sum(not (out / k).exists() for k in media)
        assert not gone, f"{gone} media files missing"
    media_bytes = sum(p.stat().st_size for p in media.values())
    tot = collections.Counter()
    for i in items:
        tot[i["stage"]] += i.get("tokens") or 0
    summary = {"made": dt.datetime.now().isoformat(timespec="seconds"), "tool": "tools/build_data_root.py", "tokens_by_stage": dict(tot),
               "media_files": len(media), "media_bytes": media_bytes, "bytes": sum(i.get("bytes", 0) for i in items) + media_bytes, "left_out": SKIP, "datasets": items}
    json.dump(summary, open(out / "DATASETS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    readme(out)

    # tokens, rows and checksum go back into the registry, one entry per line as before
    by = {i["name"]: i for i in items}
    L = R.REG.read_text(encoding="utf-8").split("\n")
    for n, l in enumerate(L):
        if l.strip().startswith('{"name"'):
            e = json.loads(l.strip().rstrip(","))
            i = by.get(e["name"])
            if i and not i.get("missing"):
                e["clean"] = {k: i[k] for k in ("path", "rows", "tokens", "val_tokens", "sha256", "partial_hash") if i.get(k) not in (None, False)}
            elif e["name"] in SKIP:
                e["left_out"] = SKIP[e["name"]]
            L[n] = "    " + json.dumps(e, ensure_ascii=False) + ("," if l.rstrip().endswith(",") else "")
    json.loads("\n".join(L))
    R.REG.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("tokens by stage", {k: f"{v:,}" for k, v in tot.items()}, "| media", len(media), f"{media_bytes / 1e9:.1f} GB | all {summary['bytes'] / 1e9:.1f} GB | missing", [i["name"] for i in items if i.get("missing")])


if __name__ == "__main__":
    main()
