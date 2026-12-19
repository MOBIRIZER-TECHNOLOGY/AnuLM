"""The Phase 1 gate for school word problems: does the model choose the right operation? (19 Dec 2026)

    python -X utf8 experiments/reasoning/build_wordgate_v1.py   -> data/reasoning/wordgate_v1/{dev,gate_test}.jsonl

v17 answered "45 mangoes, 18 sold, how many left" with 2.5: the calculator was right (45 / 18), the operation was not.
Every story is written by hand in English, Hindi and Hinglish; numbers are drawn with a fixed seed and the answer is computed
here. dev and gate_test share no story. gate_test is a TEST set: never train on it, never choose a checkpoint with it.
Numbers are drawn so the wrong operation never gives the right answer.
"""
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "reasoning" / "wordgate_v1"
F = {"left": lambda a, b: a - b, "more": lambda a, b: a + b, "times": lambda a, b: a * b, "share": lambda a, b: a // b,
     "start": lambda a, b: a + b, "left_then_more": lambda a, b, c: a - b + c, "groups_then_left": lambda a, b, c: a * b - c}
DEV = [
    ("left", "A fruit seller had {a} mangoes. {b} were sold. How many are left?", "फलवाले के पास {a} आम थे। {b} बिक गए। कितने आम बचे?", "Phalwale ke paas {a} aam the. {b} bik gaye. Kitne aam bache?"),
    ("left", "There were {a} birds on a tree. {b} flew away. How many birds remained?", "पेड़ पर {a} चिड़ियाँ थीं। {b} उड़ गईं। कितनी चिड़ियाँ रह गईं?", "Ped par {a} chidiya thi. {b} ud gayi. Kitni chidiya reh gayi?"),
    ("left", "Meena had {a} rupees and spent {b} rupees. How much money does she have now?", "मीना के पास {a} रुपये थे। उसने {b} रुपये खर्च कर दिए। अब उसके पास कितने रुपये हैं?", "Meena ke paas {a} rupaye the. Usne {b} rupaye kharch kar diye. Ab uske paas kitne rupaye hain?"),
    ("more", "A bus had {a} passengers. {b} more got on. How many passengers are there now?", "बस में {a} यात्री थे। {b} और चढ़ गए। अब बस में कितने यात्री हैं?", "Bus mein {a} yatri the. {b} aur chadh gaye. Ab bus mein kitne yatri hain?"),
    ("times", "One box holds {a} pencils. How many pencils are in {b} boxes?", "एक डिब्बे में {a} पेंसिलें आती हैं। {b} डिब्बों में कितनी पेंसिलें होंगी?", "Ek dibbe mein {a} pencil aati hain. {b} dibbon mein kitni pencil hongi?"),
    ("share", "{a} laddoos are shared equally among {b} children. How many does each child get?", "{a} लड्डू {b} बच्चों में बराबर बाँटे गए। हर बच्चे को कितने लड्डू मिले?", "{a} laddoo {b} bachchon mein barabar baante gaye. Har bachche ko kitne laddoo mile?"),
    ("start", "After giving away {a} marbles, Raju has {b} left. How many did he have at first?", "{a} कंचे बाँटने के बाद राजू के पास {b} कंचे बचे। शुरू में उसके पास कितने कंचे थे?", "{a} kanche baantne ke baad Raju ke paas {b} kanche bache. Shuru mein uske paas kitne kanche the?"),
    ("left_then_more", "A shop had {a} pens. It sold {b} and then bought {c} more. How many pens are there now?", "दुकान में {a} पेन थे। {b} पेन बिक गए, फिर {c} नए पेन आए। अब कितने पेन हैं?", "Dukaan mein {a} pen the. {b} pen bik gaye, phir {c} naye pen aaye. Ab kitne pen hain?"),
    ("groups_then_left", "There are {a} trays with {b} eggs each. {c} eggs broke. How many good eggs are left?", "{a} ट्रे हैं और हर ट्रे में {b} अंडे हैं। {c} अंडे टूट गए। कितने अंडे ठीक बचे?", "{a} tray hain aur har tray mein {b} ande hain. {c} ande toot gaye. Kitne ande theek bache?"),
]
GATE = [
    ("left", "Farida picked {a} guavas and her goats ate {b} of them. How many guavas are left?", "फ़रीदा ने {a} अमरूद तोड़े। उनमें से {b} बकरियाँ खा गईं। अब कितने अमरूद बचे हैं?", "Farida ne {a} amrood tode. Unmein se {b} bakriyan kha gayi. Ab kitne amrood bache hain?"),
    ("left", "A potter made {a} clay lamps, but {b} cracked in the fire. How many lamps are good?", "कुम्हार ने {a} दीये बनाए, पर {b} दीये भट्ठी में चटक गए। कितने दीये सही हैं?", "Kumhar ne {a} diye banaye, par {b} diye bhatthi mein chatak gaye. Kitne diye sahi hain?"),
    ("left", "A water tank had {a} litres. The family used {b} litres. How many litres remain?", "टंकी में {a} लीटर पानी था। घरवालों ने {b} लीटर इस्तेमाल किया। कितने लीटर पानी बाकी है?", "Tanki mein {a} litre paani tha. Gharwalon ne {b} litre istemaal kiya. Kitne litre paani baaki hai?"),
    ("left", "A story book has {a} pages. Imran has read {b} pages. How many pages are still to be read?", "कहानी की किताब में {a} पन्ने हैं। इमरान {b} पन्ने पढ़ चुका है। कितने पन्ने पढ़ने बाकी हैं?", "Kahani ki kitaab mein {a} panne hain. Imran {b} panne padh chuka hai. Kitne panne padhne baaki hain?"),
    ("more", "Savita saved {a} rupees in June and {b} rupees in July. How much did she save in all?", "सविता ने जून में {a} रुपये और जुलाई में {b} रुपये बचाए। उसने कुल कितने रुपये बचाए?", "Savita ne June mein {a} rupaye aur July mein {b} rupaye bachaye. Usne kul kitne rupaye bachaye?"),
    ("more", "A farmer has {a} hens and buys {b} more at the fair. How many hens does he have now?", "किसान के पास {a} मुर्गियाँ हैं। वह मेले से {b} मुर्गियाँ और ख़रीदता है। अब उसके पास कितनी मुर्गियाँ हैं?", "Kisan ke paas {a} murgiyan hain. Woh mele se {b} murgiyan aur kharidta hai. Ab uske paas kitni murgiyan hain?"),
    ("times", "A row has {a} chairs. There are {b} such rows. How many chairs are there?", "एक कतार में {a} कुर्सियाँ हैं। ऐसी {b} कतारें हैं। कुल कितनी कुर्सियाँ हैं?", "Ek kataar mein {a} kursiyan hain. Aisi {b} kataarein hain. Kul kitni kursiyan hain?"),
    ("times", "A notebook costs {a} rupees. What do {b} notebooks cost?", "एक कॉपी {a} रुपये की है। {b} कॉपियाँ कितने रुपये की होंगी?", "Ek copy {a} rupaye ki hai. {b} copy kitne rupaye ki hongi?"),
    ("share", "{a} flowers are used to make {b} equal garlands. How many flowers are in each garland?", "{a} फूलों से {b} बराबर मालाएँ बनीं। हर माला में कितने फूल हैं?", "{a} phoolon se {b} barabar malayein bani. Har mala mein kitne phool hain?"),
    ("start", "{a} children went home and {b} are still on the playground. How many children were there at first?", "{a} बच्चे घर चले गए और {b} अभी मैदान में हैं। पहले मैदान में कितने बच्चे थे?", "{a} bachche ghar chale gaye aur {b} abhi maidan mein hain. Pehle maidan mein kitne bachche the?"),
    ("left_then_more", "A library had {a} books. {b} were lent out and {c} new ones came. How many books are in the library now?", "पुस्तकालय में {a} किताबें थीं। {b} किताबें बच्चे ले गए और {c} नई किताबें आईं। अब पुस्तकालय में कितनी किताबें हैं?", "Library mein {a} kitabein thi. {b} kitabein bachche le gaye aur {c} nayi kitabein aayi. Ab library mein kitni kitabein hain?"),
    ("groups_then_left", "Mother packed {a} bags with {b} oranges in each. {c} oranges were rotten. How many good oranges are there?", "माँ ने {a} थैलियों में {b}-{b} संतरे रखे। {c} संतरे सड़े निकले। अच्छे संतरे कितने हैं?", "Maa ne {a} thailiyon mein {b}-{b} santre rakhe. {c} santre sade nikle. Achchhe santre kitne hain?"),
]


def draw(kind: str, r: random.Random) -> dict:
    while True:
        if kind in ("times", "groups_then_left"):
            v = {"a": r.randint(3, 12), "b": r.randint(6, 25)}
            if kind == "groups_then_left":
                v["c"] = r.randint(3, 15)
        elif kind == "share":
            b = r.randint(3, 12)
            v = {"a": b * r.randint(4, 20), "b": b}
        else:
            a = r.randint(24, 96)
            v = {"a": a, "b": r.randint(7, a - 6)}
            if kind == "left_then_more":
                v["c"] = r.randint(8, 40)
        x = list(v.values())
        ans = F[kind](*x)
        a, b = x[0], x[1]
        others = [a - b, a + b, a * b, a / b] if len(x) == 2 else [a - b, a + b, a * b, a + b + x[2], a - b - x[2], a * b + x[2]]
        if len(set(x)) == len(x) and ans > 0 and ans not in x and sum(o == ans for o in others) == (1 if len(x) == 2 else 0):
            return {**v, "ans": ans}


def build(stories, per: int, name: str) -> list[dict]:
    rows = []
    for i, (kind, *texts) in enumerate(stories):
        for lang, t in zip(("en", "hi", "hl"), texts):
            r = random.Random(f"wordgate-{name}-{i}-{lang}")
            seen = set()
            while len(seen) < per:
                v = draw(kind, r)
                q = t.format(**v)
                if q not in seen:
                    seen.add(q)
                    rows.append({"id": f"wg-{name}-" + hashlib.sha256(q.encode()).hexdigest()[:10], "kind": kind, "lang": lang, "q": q, "answer": str(v["ans"]), "story": i})
    return rows


def main():
    shape = lambda q: re.sub(r"\s+", " ", re.sub(r"[\d०-९]+", "#", q)).strip().lower()
    dev, gate = build(DEV, 5, "dev"), build(GATE, 8, "gate")
    assert not {shape(r["q"]) for r in dev} & {shape(r["q"]) for r in gate}
    # no story may already be in the training data, whatever its numbers
    seen, files = set(), 0
    for p in sorted((ROOT / "data").glob("reasoning/**/*.jsonl")) + sorted((ROOT / "data/omni").glob("reasoning_*.jsonl")) + sorted((ROOT / "data/edtech").glob("*/train.jsonl")):
        if OUT in p.parents:
            continue
        files += 1
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            seen.add(shape(str(r.get("q") or r.get("question") or r.get("prompt") or "")))
    for name, rows in (("dev", dev), ("gate_test", gate)):
        clash = sorted({r["story"] for r in rows if shape(r["q"]) in seen})
        assert not clash, (name, clash)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("dev", dev), ("gate_test", gate)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"dev {len(dev)} ({len(DEV)} stories), gate_test {len(gate)} ({len(GATE)} stories); compared with {len(seen):,} question shapes in {files} files: 0 shared")


if __name__ == "__main__":
    main()
