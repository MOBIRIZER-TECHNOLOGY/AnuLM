"""Pronunciation step 1 against speechocean762's expert scores (eval only, never trained on).

    run    --split train|test   features per sentence -> logs/pron/so762_<split>.jsonl
                                (with --baseline also the app's current check: free decode, then word match)
    report --split train|test [--frozen logs/pron/choice.json]

Selection rule: every choice (which feature, which sentence formula, thresholds) is made on the
*train* half and written to choice.json; the *test* half is reported once with those frozen choices.

Python: the train venv (torch + CUDA). GPU only when no TRAINING.lock.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SO = ROOT / "data/speech_eval/speechocean762"
OUT = ROOT / "logs/pron"
FEATS = ["lp", "lp_min", "gop"]
GOOD_FLAG_MAX = 0.10          # kid-friendly: at most 1 good word in 10 is sent back (fixed before any test look)
HEARD_PENALTY = [0.5, 1, 2, 3, 5]


def values(R, f):
    """Word scores for feature f; "lp_min+heard<p>" also subtracts p when the free decode missed the word."""
    if "+heard" in f:
        base, p = f.split("+heard")
        return np.array([w[base] - (0 if h else float(p)) for r in R for w, h in zip(r["words"], r["heard"])])
    return np.array([w[f] for r in R for w in r["words"]])


def rows(split):
    text = dict(l.rstrip("\n").split("\t", 1) for l in open(SO / split / "text", encoding="utf-8"))
    wav = dict(l.split(None, 1) for l in open(SO / split / "wav.scp", encoding="utf-8"))
    sc = json.load(open(SO / "resource/scores.json", encoding="utf-8"))
    for k in sorted(text):
        yield k, text[k].strip(), SO / wav[k].strip(), sc[k]


def run(a):
    import torch
    from anulm.multimodal.audio_codec import read_wav
    from anulm.multimodal.speech_encoder import load_trained, transcribe
    from anulm.inference.pron_score import score, words_of
    if (ROOT / "logs/agent_multistep/TRAINING.lock").exists():
        raise SystemExit("TRAINING.lock: the GPU is busy")
    sm, enc, tok = load_trained(str(ROOT / a.ckpt), "cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"so762_{a.split}.jsonl"
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for i, (k, t, w, s) in enumerate(rows(a.split)):
            if k in done or (a.limit and i >= a.limit):
                continue
            audio = read_wav(str(w), 16000)
            r = score(sm, enc, tok, audio, t)
            r.update(id=k, text=t, expert={x: s[x] for x in ("accuracy", "fluency", "completeness", "prosodic", "total")},
                     expert_words=[int(x["accuracy"]) for x in s["words"]])
            if a.baseline:
                heard = set(words_of(transcribe(sm, enc, tok, audio)))
                r["heard"] = [x["w"] in heard for x in r["words"]]
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                print(a.split, i, flush=True)


def auc(pos, neg):
    """P(score of a bad word < score of a good word): pos = scores of bad words."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # ties: average ranks
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    rp = ranks[: len(pos)].sum()
    return float(1 - (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pcc(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])



def report(a):
    R = [json.loads(l) for l in open(OUT / f"so762_{a.split}.jsonl", encoding="utf-8")]
    ew = np.array([e for r in R for e in r["expert_words"]])
    res = {"split": a.split, "sentences": len(R), "words": int(len(ew)),
           "bad_words(<6)": int((ew < 6).sum()), "imperfect(<10)": int((ew < 10).sum())}
    word = {}
    for f in FEATS:
        v = np.array([w[f] for r in R for w in r["words"]])
        word[f] = {"pcc": round(pcc(v, ew), 3), "auc_bad": round(auc(v[ew < 6], v[ew >= 6]), 3),
                   "auc_imperfect": round(auc(v[ew < 10], v[ew == 10]), 3)}
    res["word"] = word
    if all("heard" in r for r in R):
        h = np.array([x for r in R for x in r["heard"]], float)
        res["baseline_app_match"] = {"pcc": round(pcc(h, ew), 3), "auc_bad": round(auc(h[ew < 6], h[ew >= 6]), 3),
                                     "auc_imperfect": round(auc(h[ew < 10], h[ew == 10]), 3),
                                     "bad_words_missed": round(float(h[ew < 6].mean()), 3),
                                     "good_words_flagged": round(float(1 - h[ew >= 6].mean()), 3)}
    cands = FEATS + ([f"lp_min+heard{p}" for p in HEARD_PENALTY] if all("heard" in r for r in R) else [])
    for f in cands[3:]:
        v = values(R, f)
        word[f] = {"pcc": round(pcc(v, ew), 3), "auc_bad": round(auc(v[ew < 6], v[ew >= 6]), 3),
                   "auc_imperfect": round(auc(v[ew < 10], v[ew == 10]), 3)}

    def at_rate(v):                               # threshold flagging GOOD_FLAG_MAX of good words
        return float(np.quantile(v[ew >= 6], GOOD_FLAG_MAX))
    if a.frozen:
        ch = json.load(open(a.frozen, encoding="utf-8"))
    else:                                         # choose on this split (train only)
        assert a.split == "train", "choices are made on train only; pass --frozen for test"
        caught = lambda f: (values(R, f)[ew < 6] < at_rate(values(R, f))).mean()
        best = max(FEATS, key=caught)              # a combination with the free decode costs a second decode:
        combo = max(cands[3:], key=caught, default=None)   # only if it catches 2 points more
        if combo and caught(combo) >= caught(best) + 0.02:
            best = combo
        ch = {"feature": best, "threshold": at_rate(values(R, best)), "rule": f"good words flagged <= {GOOD_FLAG_MAX}"}
        json.dump(ch, open(OUT / "choice.json", "w"), indent=1)
    f, t = ch["feature"], ch["threshold"]
    v = values(R, f)
    flag = v < t
    res["caught_at_10pct_good_flagged"] = {c: round(float((values(R, c)[ew < 6] < at_rate(values(R, c))).mean()), 3)
                                          for c in cands}
    res["chosen"] = {**ch, "bad_words_caught": round(float(flag[ew < 6].mean()), 3),
                     "good_words_flagged": round(float(flag[ew >= 6].mean()), 3)}
    # sentences: mean word score vs expert accuracy/total; pauses vs fluency
    sm = [np.mean([w[f.split("+heard")[0]] - (0 if "+heard" not in f or h else float(f.split("+heard")[1]))
                   for w, h in zip(r["words"], r.get("heard", [True] * len(r["words"])))]) for r in R]
    res["sentence"] = {k: round(pcc(sm, [r["expert"][k] for r in R]), 3) for k in ("accuracy", "total")}
    res["sentence"]["fluency~pauses"] = round(pcc([-r["pauses"] for r in R], [r["expert"]["fluency"] for r in R]), 3)
    res["sentence"]["fluency~longest_pause"] = round(pcc([-r["longest_pause"] for r in R], [r["expert"]["fluency"] for r in R]), 3)
    res["sentence"]["fluency~rate"] = round(pcc([r["rate"] for r in R], [r["expert"]["fluency"] for r in R]), 3)
    if "baseline_app_match" in res:                # like for like: step 1 at the app check's good-word flag rate
        rate = res["baseline_app_match"]["good_words_flagged"]
        tt = float(np.quantile(v[ew >= 6], rate))
        res["chosen_at_app_rate"] = {"good_words_flagged": rate, "bad_words_caught": round(float((v[ew < 6] < tt).mean()), 3),
                                     "app_bad_words_caught": round(1 - res["baseline_app_match"]["bad_words_missed"], 3)}
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUT / f"report_{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--split", required=True); r.add_argument("--ckpt", default="ckpt_omni_tools.pt")
    r.add_argument("--limit", type=int, default=0); r.add_argument("--baseline", action="store_true")
    q = sub.add_parser("report"); q.add_argument("--split", required=True); q.add_argument("--frozen")
    a = p.parse_args()
    run(a) if a.cmd == "run" else report(a)
