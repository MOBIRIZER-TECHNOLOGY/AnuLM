"""Honest answers to questions an offline phone cannot know (today's news, a match result, the weather, prices).

    python -X utf8 experiments/tutor/build_live_refusals.py

Writes data/edtech/live_v1/{train,validation}.jsonl: rows {question, answer, lang, src} in the tutor format
(make_qa.PROMPTS), every row our own writing generated from the templates below (src anulm_written).
v11-v13 made up a winner for "आज क्रिकेट मैच कौन जीता?"; the app now catches such questions first
(LiveGuard in mobile/android/.../AnswerBank.kt), and these rows teach the model the same, for the questions a
pattern misses. Paired with study questions that look alike but are answerable ("मौसम क्या होता है?" is not
refused), so the model does not learn to refuse everything with "आज" or "weather" in it: those come from the
Class 6 Q&A, which the training mix already has.

Validation: every 10th question by hash. Checks: no duplicate question, both languages, none of the questions
in any eval set (exact or shared 8-word run, mobile/agent/distill eval files and data/edtech/eval_private).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "edtech" / "live_v1"

EN_Q = [
    "Who won the cricket match today?", "Who won yesterday's match?", "What is the score of the match right now?",
    "What is today's news?", "Tell me the latest news.", "What are today's headlines?", "Is it going to rain today?",
    "What is the weather like today?", "How hot will it be today in Patna?", "What is the price of gold today?",
    "What is the petrol price today?", "Who won the election yesterday?", "What happened in the news this morning?",
    "Which team is winning the IPL match now?", "What is the Sensex today?", "What is trending today?",
    "Tell me today's weather in Delhi.", "Did India win the match last night?", "What is the latest score?",
    "What is the onion price in the market today?", "Who scored the most runs in today's match?",
    "Will there be a holiday tomorrow because of rain?", "What is the temperature outside right now?",
    "Give me the breaking news.", "Who is winning the football match now?", "What did the news say today about the exam results?",
]
HI_Q = [
    "आज क्रिकेट मैच कौन जीता?", "कल का मैच किसने जीता?", "अभी मैच का स्कोर क्या है?", "आज की ताज़ा ख़बर क्या है?",
    "आज के समाचार सुनाओ।", "आज बारिश होगी क्या?", "आज मौसम कैसा रहेगा?", "आज पटना में कितनी गर्मी है?",
    "आज सोने का भाव क्या है?", "आज पेट्रोल का दाम क्या है?", "कल चुनाव में कौन जीता?", "आज सुबह ख़बरों में क्या आया?",
    "अभी आईपीएल मैच में कौन जीत रहा है?", "आज सब्ज़ी मंडी में प्याज़ का भाव क्या है?", "आज के मैच में सबसे ज़्यादा रन किसने बनाए?",
    "क्या कल बारिश की वजह से छुट्टी होगी?", "अभी बाहर का तापमान कितना है?", "ताज़ा ख़बर बताओ।", "क्या भारत कल रात मैच जीता?",
    "आज दिल्ली का मौसम बताओ।", "अभी फुटबॉल मैच में कौन आगे है?", "आज परीक्षा के नतीजों के बारे में ख़बर में क्या आया?",
    "aaj match kaun jeeta?", "aaj ka mausam kaisa hai?", "aaj ki taaza khabar kya hai?", "abhi score kya hai?",
]
EN_A = [
    "I work offline, without the internet, so I cannot know today's news, scores, weather or prices. "
    "Please check a newspaper, the radio or TV, or ask a grown-up. I can help you with your studies!",
    "I don't have the internet on this phone, so I can't tell what happened today. A newspaper, the radio or a "
    "grown-up can tell you. Ask me anything from your lessons!",
    "That changes every day, and I only know what I learnt before; I have no internet here. Please check the news "
    "or ask someone at home. Shall we study something together?",
]
HI_A = [
    "मैं इंटरनेट के बिना चलता हूँ, इसलिए आज की ख़बरें, मैच के नतीजे, मौसम या भाव मुझे पता नहीं होते। इसके लिए अख़बार, "
    "रेडियो या टीवी देखो, या किसी बड़े से पूछो। पढ़ाई का कोई सवाल हो तो ज़रूर पूछो!",
    "इस फ़ोन पर मेरे पास इंटरनेट नहीं है, इसलिए मुझे नहीं पता कि आज क्या हुआ। अख़बार, रेडियो या घर के किसी बड़े से पूछ लो। "
    "पढ़ाई में मैं तुम्हारी मदद कर सकता हूँ!",
    "यह हर दिन बदलता है और मुझे सिर्फ़ वही पता है जो मैंने पहले सीखा है; यहाँ इंटरनेट नहीं है। ख़बरें देख लो या घर पर किसी से "
    "पूछ लो। चलो, कुछ पढ़ते हैं?",
]


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def rows() -> list[dict]:
    out = []
    for qs, ans, lang in ((EN_Q, EN_A, "en"), (HI_Q, HI_A, "hi")):
        for q in qs:
            out.append({"question": q, "answer": ans[h("a:" + q) % len(ans)], "lang": lang, "src": "anulm_written"})
    return out


def eval_texts() -> list[str]:
    files = list((ROOT / "data" / "omni").glob("multistep_*test*.jsonl")) + list((ROOT / "data" / "omni").glob("multiquery_eval_*.jsonl"))
    files += list((ROOT / "data" / "edtech" / "eval_private").glob("*.jsonl")) + list((ROOT / "mobile" / "eval").glob("*.jsonl"))
    files += [ROOT / "experiments" / "reasoning" / "reasoning_set.jsonl"]
    out = []
    for f in files:
        if f.exists():
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                out.append(line.lower())
    return out


def grams(s: str, n: int = 8) -> set[str]:
    w = s.lower().split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main() -> int:
    rs = rows()
    qs = [r["question"] for r in rs]
    assert len(qs) == len(set(qs)), "duplicate question"
    ev = eval_texts()
    evgrams = set().union(*(grams(e) for e in ev)) if ev else set()
    bad = [q for q in qs if any(q.lower() in e for e in ev) or grams(q) & evgrams]
    if bad:
        print("in an eval set:", bad); return 1
    OUT.mkdir(parents=True, exist_ok=True)
    tr = [r for r in rs if h("val:" + r["question"]) % 10]
    va = [r for r in rs if not h("val:" + r["question"]) % 10]
    random.Random(1216).shuffle(tr)
    for name, part in (("train", tr), ("validation", va)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    print(f"train {len(tr)} validation {len(va)} (en {sum(r['lang'] == 'en' for r in rs)}, hi {sum(r['lang'] == 'hi' for r in rs)}); "
          f"checked against {len(ev)} eval lines: 0 overlaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
