"""Word problems built from events: something is there, some is taken away or added, how many now or at first? (19 Dec 2026)

    python -X utf8 experiments/reasoning/build_wordproblems_v3.py [--n 18000]   -> data/reasoning/wordproblems_v3/{train,validation}.jsonl

v19 (v2's whole hand-written stories) knew sentences, not verbs: "sold 17 and then bought 32 more" became 56 + 17. Here a story is an
opening, one or two events from a list of "taken away" and "added" verbs in any order, and a question. The same openings, joining words
and questions go with every event, so only the verb tells which sum is right. English, Hindi and Hinglish; the sum is computed here.
Some verbs (HELD) appear only in validation: they show whether the model has learnt the idea or only the list.
No row shares a 6-word run (numbers masked) with wordgate_v1 dev or gate_test, or uses a thing those stories are about.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from build_wordproblems_v1 import NAMES, SAY, THINGS, fill  # noqa: E402

OUT = ROOT / "data" / "reasoning" / "wordproblems_v3"
ANIMALS = [("ducks", "बत्तख़ें", "battakhein", "f"), ("parrots", "तोते", "tote", "m"), ("sheep", "भेड़ें", "bhedein", "f"), ("monkeys", "बंदर", "bandar", "m"), ("cows", "गायें", "gaayein", "f"), ("pigeons", "कबूतर", "kabootar", "m")]
PEOPLE = [("people", "लोग", "log", "m")]
MONEY = [("rupees", "रुपये", "rupaye", "m")]
# place: things, openings, taken away, added, question now, question at first. {x} number, {o} thing, {n} and {k} names, [m/f] gender of the thing
WORLD = {
"store": (THINGS,
 [("A shop had {x} {o}.", "दुकान में {x} {o} [थे/थीं]।", "Dukaan mein {x} {o} [the/thi]."),
  ("There were {x} {o} in a storeroom.", "गोदाम में {x} {o} [थे/थीं]।", "Godown mein {x} {o} [the/thi]."),
  ("{x} {o} were kept in a room.", "एक कमरे में {x} {o} [रखे थे/रखी थीं]।", "Ek kamre mein {x} {o} [rakhe the/rakhi thi]."),
  ("A cart was loaded with {x} {o}.", "एक ठेले पर {x} {o} [लदे थे/लदी थीं]।", "Ek thele par {x} {o} [lade the/ladi thi].")],
 {"sold": ("{x} were sold", "{x} बिक [गए/गईं]", "{x} bik [gaye/gayi]"),
  "customers": ("customers bought {x}", "ग्राहक {x} ख़रीद ले गए", "customer {x} khareed le gaye"),
  "stolen": ("{x} were stolen", "{x} चोरी हो [गए/गईं]", "{x} chori ho [gaye/gayi]"),
  "thrown": ("{x} were thrown away", "{x} फेंक [दिए गए/दी गईं]", "{x} phenk [diye gaye/di gayi]"),
  "sent": ("{x} were sent to another town", "{x} दूसरे शहर भेज [दिए गए/दी गईं]", "{x} doosre shehar bhej [diye gaye/di gayi]"),
  "free": ("{x} were given away free", "{x} मुफ़्त में बाँट [दिए गए/दी गईं]", "{x} muft mein baant [diye gaye/di gayi]"),
  "out": ("{x} were taken out", "{x} निकाल [लिए गए/ली गईं]", "{x} nikaal [liye gaye/li gayi]"),
  "workers": ("workers carried away {x}", "मज़दूर {x} उठा ले गए", "mazdoor {x} utha le gaye"),
  "missing": ("{x} went missing", "{x} गुम हो [गए/गईं]", "{x} gum ho [gaye/gayi]")},
 {"bought": ("{x} more were bought", "{x} और [ख़रीदे गए/ख़रीदी गईं]", "{x} aur [khareede gaye/khareedi gayi]"),
  "arrived": ("{x} more arrived", "{x} और आ [गए/गईं]", "{x} aur aa [gaye/gayi]"),
  "truck": ("a truck brought {x} more", "ट्रक से {x} और [आए/आईं]", "truck se {x} aur [aaye/aayi]"),
  "put": ("the owner put in {x} more", "मालिक ने {x} और रख [दिए/दीं]", "maalik ne {x} aur rakh [diye/di]"),
  "ordered": ("{x} more were ordered and delivered", "{x} और [मँगवाए गए/मँगवाई गईं]", "{x} aur [mangwaye gaye/mangwayi gayi]"),
  "corner": ("{x} more were found in a corner", "एक कोने में {x} और [मिले/मिलीं]", "ek kone mein {x} aur [mile/mili]"),
  "back": ("{x} were brought back", "{x} वापस आ [गए/गईं]", "{x} waapas aa [gaye/gayi]")},
 [("How many {o} are there now?", "अब वहाँ कितन[े/ी] {o} हैं?", "Ab wahan kitn[e/i] {o} hain?"), ("How many {o} are there in the end?", "आख़िर में कितन[े/ी] {o} [हुए/हुईं]?", "Aakhir mein kitn[e/i] {o} [hue/hui]?")],
 [("How many {o} were there at first?", "शुरू में वहाँ कितन[े/ी] {o} [थे/थीं]?", "Shuru mein wahan kitn[e/i] {o} [the/thi]?"), ("How many {o} were there before that?", "उससे पहले कितन[े/ी] {o} [थे/थीं]?", "Usse pehle kitn[e/i] {o} [the/thi]?")]),
"person": (THINGS,
 [("{n} had {x} {o}.", "{n} के पास {x} {o} [थे/थीं]।", "{n} ke paas {x} {o} [the/thi]."),
  ("{n} had collected {x} {o}.", "{n} ने {x} {o} जमा [किए थे/की थीं]।", "{n} ne {x} {o} jama [kiye the/ki thi]."),
  ("{x} {o} were in {n}'s basket.", "{n} की टोकरी में {x} {o} [थे/थीं]।", "{n} ki tokri mein {x} {o} [the/thi].")],
 {"gave": ("{n} gave {x} to {k}", "{n} ने {x} {k} को दे [दिए/दीं]", "{n} ne {x} {k} ko de [diye/di]"),
  "took": ("{k} took {x} from {n}", "{k} ने {n} से {x} ले [लिए/लीं]", "{k} ne {n} se {x} le [liye/li]"),
  "lost": ("{n} lost {x}", "{n} से {x} खो [गए/गईं]", "{n} se {x} kho [gaye/gayi]"),
  "sold": ("{n} sold {x}", "{n} ने {x} बेच [दिए/दीं]", "{n} ne {x} bech [diye/di]"),
  "used": ("{n} used {x}", "{n} ने {x} इस्तेमाल कर [लिए/लीं]", "{n} ne {x} istemaal kar [liye/li]"),
  "returned": ("{n} returned {x} to the shop", "{n} ने {x} दुकान को लौटा [दिए/दीं]", "{n} ne {x} dukaan ko lauta [diye/di]"),
  "fell": ("{x} fell into the river", "{x} नदी में गिर [गए/गईं]", "{x} nadi mein gir [gaye/gayi]"),
  "shared": ("{n} handed out {x} to friends", "{n} ने {x} दोस्तों में बाँट [दिए/दीं]", "{n} ne {x} doston mein baant [diye/di]")},
 {"bought": ("{n} bought {x} more", "{n} ने {x} और [ख़रीदे/ख़रीदीं]", "{n} ne {x} aur [khareede/khareedi]"),
  "given": ("{k} gave {n} {x} more", "{k} ने {n} को {x} और [दिए/दीं]", "{k} ne {n} ko {x} aur [diye/di]"),
  "found": ("{n} found {x} more", "{n} को {x} और [मिले/मिलीं]", "{n} ko {x} aur [mile/mili]"),
  "gift": ("{n} got {x} as a gift", "{n} को {x} तोहफ़े में [मिले/मिलीं]", "{n} ko {x} tohfe mein [mile/mili]"),
  "market": ("{n} brought {x} from the market", "{n} बाज़ार से {x} और {m:ले आया/ले आई}", "{n} bazaar se {x} aur {m:le aaya/le aayi}"),
  "won": ("{n} won {x} in a game", "{n} ने खेल में {x} जीत [लिए/लीं]", "{n} ne khel mein {x} jeet [liye/li]")},
 [("How many {o} does {n} have now?", "अब {n} के पास कितन[े/ी] {o} हैं?", "Ab {n} ke paas kitn[e/i] {o} hain?"), ("How many {o} does {n} have in the end?", "आख़िर में {n} के पास कितन[े/ी] {o} हैं?", "Aakhir mein {n} ke paas kitn[e/i] {o} hain?")],
 [("How many {o} did {n} have at the start?", "शुरू में {n} के पास कितन[े/ी] {o} [थे/थीं]?", "Shuru mein {n} ke paas kitn[e/i] {o} [the/thi]?"), ("How many {o} did {n} have before?", "पहले {n} के पास कितन[े/ी] {o} [थे/थीं]?", "Pehle {n} ke paas kitn[e/i] {o} [the/thi]?")]),
"vehicle": (PEOPLE,
 [("{x} people were in a train coach.", "ट्रेन के डिब्बे में {x} लोग थे।", "Train ke dibbe mein {x} log the."), ("A boat had {x} people in it.", "एक नाव में {x} लोग थे।", "Ek naav mein {x} log the."),
  ("A tempo was carrying {x} people.", "एक टेम्पो में {x} लोग बैठे थे।", "Ek tempo mein {x} log baithe the.")],
 {"got_off": ("{x} got off", "{x} उतर गए", "{x} utar gaye"), "stepped": ("{x} stepped out at a stop", "{x} एक जगह उतर गए", "{x} ek jagah utar gaye"), "left": ("{x} people left it", "{x} लोग उसे छोड़कर चले गए", "{x} log use chhodkar chale gaye")},
 {"got_on": ("{x} got on", "{x} चढ़े", "{x} chadhe"), "climbed": ("{x} more people climbed in", "{x} लोग और बैठ गए", "{x} log aur baith gaye"), "joined": ("{x} new people joined", "{x} नए लोग सवार हुए", "{x} naye log sawaar hue")},
 [("How many people are in it now?", "अब उसमें कितने लोग हैं?", "Ab usmein kitne log hain?")],
 [("How many people were in it at first?", "शुरू में उसमें कितने लोग थे?", "Shuru mein usmein kitne log the?")]),
"place": (PEOPLE,
 [("{x} people were at a wedding.", "शादी में {x} लोग थे।", "Shaadi mein {x} log the."), ("{x} people were watching a show.", "{x} लोग तमाशा देख रहे थे।", "{x} log tamasha dekh rahe the."), ("A park had {x} people in it.", "पार्क में {x} लोग थे।", "Park mein {x} log the.")],
 {"left": ("{x} people left", "{x} लोग चले गए", "{x} log chale gaye"), "out": ("{x} walked out", "{x} बाहर निकल गए", "{x} bahar nikal gaye"), "sent": ("{x} were sent back", "{x} को वापस भेज दिया गया", "{x} ko waapas bhej diya gaya")},
 {"came": ("{x} more people came", "{x} लोग और आ गए", "{x} log aur aa gaye"), "in": ("{x} walked in", "{x} अंदर आए", "{x} andar aaye"), "joined": ("{x} others joined them", "{x} और लोग जुड़ गए", "{x} aur log jud gaye")},
 [("How many people are there now?", "अब वहाँ कितने लोग हैं?", "Ab wahan kitne log hain?")],
 [("How many people were there at first?", "शुरू में वहाँ कितने लोग थे?", "Shuru mein wahan kitne log the?")]),
"animals": (ANIMALS,
 [("{x} {o} were in a field.", "खेत में {x} {o} [थे/थीं]।", "Khet mein {x} {o} [the/thi]."), ("{x} {o} were sitting near a temple.", "मंदिर के पास {x} {o} [बैठे थे/बैठी थीं]।", "Mandir ke paas {x} {o} [baithe the/baithi thi].")],
 {"away": ("{x} went away", "{x} [चले गए/चली गईं]", "{x} [chale gaye/chali gayi]"), "ran": ("{x} ran off", "{x} भाग [गए/गईं]", "{x} bhaag [gaye/gayi]"), "village": ("{x} left for the next village", "{x} दूसरे गाँव [चले गए/चली गईं]", "{x} doosre gaon [chale gaye/chali gayi]")},
 {"came": ("{x} more came", "{x} और आ [गए/गईं]", "{x} aur aa [gaye/gayi]"), "returned": ("{x} came back", "{x} लौट [आए/आईं]", "{x} laut [aaye/aayi]"), "joined": ("{x} others joined them", "{x} और साथ आ [मिले/मिलीं]", "{x} aur saath aa [mile/mili]")},
 [("How many {o} are there now?", "अब वहाँ कितन[े/ी] {o} हैं?", "Ab wahan kitn[e/i] {o} hain?")],
 [("How many {o} were there at first?", "शुरू में वहाँ कितन[े/ी] {o} [थे/थीं]?", "Shuru mein wahan kitn[e/i] {o} [the/thi]?")]),
"money": (MONEY,
 [("{n} had {x} rupees.", "{n} के पास {x} रुपये थे।", "{n} ke paas {x} rupaye the."), ("There were {x} rupees in {n}'s purse.", "{n} के बटुए में {x} रुपये थे।", "{n} ke batue mein {x} rupaye the."),
  ("{n} left home with {x} rupees.", "{n} घर से {x} रुपये लेकर {m:निकला/निकली}।", "{n} ghar se {x} rupaye lekar {m:nikla/nikli}.")],
 {"spent": ("{n} spent {x} rupees on vegetables", "{n} ने सब्ज़ी पर {x} रुपये खर्च किए", "{n} ne sabzi par {x} rupaye kharch kiye"), "fare": ("{n} paid a fare of {x} rupees", "{n} ने {x} रुपये किराया दिया", "{n} ne {x} rupaye kiraya diya"),
  "fell": ("{x} rupees fell out somewhere", "{x} रुपये कहीं गिर गए", "{x} rupaye kahin gir gaye"), "medicine": ("{n} bought medicine for {x} rupees", "{n} ने {x} रुपये की दवा ली", "{n} ne {x} rupaye ki dawa li"),
  "gave": ("{n} gave {x} rupees to {k}", "{n} ने {k} को {x} रुपये दिए", "{n} ne {k} ko {x} rupaye diye"), "lent": ("{n} lent {x} rupees to {k}", "{n} ने {k} को {x} रुपये उधार दिए", "{n} ne {k} ko {x} rupaye udhaar diye")},
 {"earned": ("{n} earned {x} rupees", "{n} ने {x} रुपये कमाए", "{n} ne {x} rupaye kamaye"), "got": ("{k} gave {n} {x} rupees", "{k} ने {n} को {x} रुपये दिए", "{k} ne {n} ko {x} rupaye diye"),
  "prize": ("{n} got a prize of {x} rupees", "{n} को {x} रुपये का इनाम मिला", "{n} ko {x} rupaye ka inaam mila"), "found": ("{n} found {x} rupees in an old bag", "{n} को पुराने थैले में {x} रुपये मिले", "{n} ko puraane thaile mein {x} rupaye mile"),
  "sold_toy": ("{n} sold an old toy for {x} rupees", "{n} ने पुराना खिलौना {x} रुपये में बेचा", "{n} ne puraana khilauna {x} rupaye mein becha"), "paid_back": ("{k} paid back {x} rupees to {n}", "{k} ने {n} को {x} रुपये लौटाए", "{k} ne {n} ko {x} rupaye lautaye")},
 [("How many rupees does {n} have now?", "अब {n} के पास कितने रुपये हैं?", "Ab {n} ke paas kitne rupaye hain?")],
 [("How many rupees did {n} have at first?", "शुरू में {n} के पास कितने रुपये थे?", "Shuru mein {n} ke paas kitne rupaye the?")]),
}
HELD = {("store", "missing"), ("store", "back"), ("person", "shared"), ("person", "won"), ("vehicle", "left"), ("place", "joined"), ("animals", "village"), ("money", "lent"), ("money", "paid_back")}
GROUPS = {"store": [("A shop had {p} boxes with {q} {o} in each box.", "दुकान में {p} बक्से थे, हर बक्से में {q} {o}।", "Dukaan mein {p} bakse the, har bakse mein {q} {o}."), ("There were {p} baskets in a storeroom, each with {q} {o}.", "गोदाम में {p} टोकरियाँ थीं और हर टोकरी में {q} {o} [थे/थीं]।", "Godown mein {p} tokriyan thi aur har tokri mein {q} {o} [the/thi].")],
          "person": [("{n} had {p} packets of {q} {o} each.", "{n} के पास {p} पैकेट थे, हर पैकेट में {q} {o}।", "{n} ke paas {p} packet the, har packet mein {q} {o}."), ("{n} filled {p} bags and put {q} {o} in every bag.", "{n} ने {p} थैले भरे और हर थैले में {q} {o} [रखे/रखीं]।", "{n} ne {p} thaile bhare aur har thaile mein {q} {o} [rakhe/rakhi].")]}
ONE = [("{e}.", "{e}।", "{e}."), ("Later {e}.", "बाद में {e}।", "Baad mein {e}."), ("Today {e}.", "आज {e}।", "Aaj {e}."), ("Then {e}.", "फिर {e}।", "Phir {e}.")]
TWO = [("{e}. Then {f}.", "{e}। फिर {f}।", "{e}. Phir {f}."), ("{e} and then {f}.", "{e} और फिर {f}।", "{e} aur phir {f}."), ("First {e}, and later {f}.", "पहले {e}, बाद में {f}।", "Pehle {e}, baad mein {f}."),
       ("{e}. After that, {f}.", "{e}। उसके बाद {f}।", "{e}. Uske baad {f}."), ("On Monday {e}, and on Friday {f}.", "सोमवार को {e} और शुक्रवार को {f}।", "Monday ko {e} aur Friday ko {f}.")]
NOW = [("Now there are {y}.", "अब {y} हैं।", "Ab {y} hain."), ("That makes {y} now.", "अब कुल {y} हैं।", "Ab kul {y} hain.")]
LEFT = [("Now {y} are left.", "अब {y} [बचे/बची] हैं।", "Ab {y} [bache/bachi] hain."), *NOW[:1]]
SOME = ("some", "कुछ", "kuchh")
# events of a story, whether it starts with groups, whether the start is asked: share of the rows
SHAPES = {("R",): 8, ("A",): 10, ("R", "A"): 24, ("A", "R"): 12, ("R", "R"): 6, ("A", "A"): 5, ("R", "start"): 11, ("A", "start"): 6, ("groups", "R"): 11, ("groups", "A"): 7}


def story(r: random.Random, shape: tuple, world: str, lang: int):
    """One story: its text, the sum, the answer and the verbs it uses."""
    things, opens, away, added, ask_now, ask_start = WORLD[world]
    thing, (n, k), events = r.choice(things), r.sample(NAMES, 2), [s for s in shape if s in "RA"]
    big = r.choices((40, 100, 500, 2000), (3, 5, 2, 1))[0]
    ops, at_start = {"R": "-", "A": "+"}, shape[-1] == "start"
    if shape[0] == "groups":
        p, q = r.randint(2, 12), r.randint(3, 40)
        have, sum_, used = p * q, f"{p} * {q}", [p, q]
    else:
        have = r.randint(12, big)
        sum_, used = str(have), [] if at_start else [have]
    total, verbs, parts = have, [], []
    for e in events:
        x = r.randint(2, max(2, total - 2)) if e == "R" else r.randint(2, max(6, big // 2))
        total += x if e == "A" else -x
        name = r.choice([v for v in (away if e == "R" else added) if (world, v) not in verbs])
        verbs.append((world, name))
        sum_ += f" {ops[e]} {x}"
        used.append(x)
        parts.append((away if e == "R" else added)[name][lang].replace("{x}", str(x)))
    if at_start:
        used.append(total)
        x = used[0]
        sum_, answer = (f"{total} + {x}", have) if events == ["R"] else (f"{total} - {x}", have)
    else:
        answer = total
    if total < 1 or len(set([*used, answer])) != len(used) + 1:
        return None
    join = r.choice(ONE if len(parts) == 1 else TWO)[lang]
    if lang == 0 and world == "money":                        # "Now 40 rupees are left"
        now = r.choice(["Now {y} rupees are left.", "That leaves {y} rupees."] if events == ["R"] else ["That makes {y} rupees now."])
    else:
        now = r.choice(LEFT if events == ["R"] else NOW)[lang]
    first = r.choice(GROUPS[world])[lang].replace("{p}", str(used[0])).replace("{q}", str(used[1])) if shape[0] == "groups" else r.choice(opens)[lang].replace("{x}", SOME[lang] if at_start else str(have))
    middle = join.replace("{e}", parts[0]).replace("{f}", parts[-1])
    text = " ".join([first, middle, *([now.replace("{y}", str(total))] if at_start else []), r.choice(ask_start if at_start else ask_now)[lang]])
    text = fill(text, {}, ("en", "hi", "hl")[lang], thing, n, k, r)
    text = re.sub(r"(^|[.?] )([a-z])", lambda m: m[1] + m[2].upper(), text)
    return text, sum_, answer, verbs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=18000)
    a = ap.parse_args()
    mask = lambda q: re.sub(r"[^\w\u0900-\u097f ]+", " ", re.sub(r"\d+", "0", q.lower())).split()
    runs = lambda q, n=6: {tuple(mask(q)[i:i + n]) for i in range(len(mask(q)) - n + 1)}
    tests = set()
    for f in ("dev", "gate_test"):
        for line in open(ROOT / f"data/reasoning/wordgate_v1/{f}.jsonl", encoding="utf-8"):
            tests |= runs(json.loads(line)["q"])
    r, seen, hit, out = random.Random(1920), set(), collections.Counter(), {"train": [], "validation": []}
    shapes = list(SHAPES)
    while len(out["train"]) < a.n:
        shape, li = r.choices(shapes, [SHAPES[s] for s in shapes])[0], len(seen) % 3
        s = story(r, shape, r.choice(list(GROUPS)) if shape[0] == "groups" else r.choice(list(WORLD)), li)
        if not s or s[0] in seen:
            continue
        q, sum_, x, verbs = s
        assert eval(sum_) == x > 0, s          # noqa: S307  our own sum
        seen.add(q)
        lang = ("en", "hi", "hl")[li]
        if runs(q) & tests:
            hit[lang] += 1
            continue
        held = any(v in HELD for v in verbs)
        if held and len(out["validation"]) >= 300:
            continue
        out["validation" if held else "train"].append({"question": q, "answer": f"<<{sum_}={x}>> " + r.choice(SAY[lang]).format(x=x), "lang": "hi" if lang == "hi" else "en", "language": lang, "kind": "_".join(shape),
                                                       "key": str(x), "verbs": ["_".join(v) for v in verbs], "src": "anulm_written", "gen": "build_wordproblems_v3"})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        print(name, len(rows), dict(collections.Counter(x["kind"] for x in rows)), dict(collections.Counter(x["language"] for x in rows)))
    print("rows dropped for a shared 6-word run with the tests:", dict(hit), "| verbs", sum(len(w[2]) + len(w[3]) for w in WORLD.values()), "held", len(HELD))


if __name__ == "__main__":
    main()
