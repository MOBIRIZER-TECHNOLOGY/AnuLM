"""Writes questions.jsonl: our own questions on the five Class 6 packs, each with the passages that answer it (gold; empty = not in the books).

dev    60 on science (near_miss_queries.jsonl): rules may be chosen on these
test   60 on social science (same file): reported only
final  40 on all five books, written on 20 Dec 2026 before any rule was changed: reported only
A topic is stored twice, in English and in Hindi; either passage counts as right.
"""
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent
SCI = "03_02 08_01 04_01 05_01 12_01 12_01 09_01 09_02 02_01 11_01 07_01 07_01 03_02 04_01 05_01 12_01 09_01 10_01 08_01 11_01 03_01 03_02 04_01 07_01 12_01 09_01 02_01 05_01 11_01 10_01".split()
SST = "02_01 01_01 11_01 08_01 04_01 06_01 03_01 14_01 12_01 04_01 04_02 12_01 02_01 01_01 03_01 06_01 12_01 11_01 04_01 14_01 04_02 02_01 06_01 11_01 08_01 14_01 01_01 03_01 11_01 04_02".split()
FINAL = [  # language, question, topics that answer it
    ("en", "what do we call an angle smaller than 90 degrees", "mat_02_01"), ("en", "how do I find the HCF of two numbers", "mat_05_02"),
    ("en", "when do we write an instead of a", "eng_05_01"), ("en", "where did Asha's kite get stuck", "eng_10_01"),
    ("en", "how do I add fractions with different denominators", "mat_07_02"), ("en", "what goes at the top of a notice", "eng_09_01"),
    ("en", "which foods give us energy", "sci_03_01"), ("en", "what is the second largest continent", "sst_02_01"),
    ("hi", "आयत का क्षेत्रफल कैसे निकालते हैं", "mat_06_02"), ("hi", "नौ दो ग्यारह होना का क्या मतलब है", "hin_08_01"),
    ("hi", "तालाब के किनारे क्या बिखरा पड़ा था", "hin_10_01"), ("hi", "दादाजी को चिट्ठी में क्या संबोधन लिखें", "hin_09_01"),
    ("hi", "शून्य से छोटी संख्याएँ संख्या रेखा पर कहाँ होती हैं", "mat_10_01"), ("hi", "चुंबक के बीच का भाग कमज़ोर होता है या सिरे", "sci_04_01"),
    ("hl", "visheshan kise kehte hain", "hin_04_01 eng_03_01"), ("hl", "varg ka parimap kaise nikalte hain", "mat_06_01"),
    ("hl", "swar aur vyanjan mein kya antar hai", "hin_01_01"), ("hl", "ret aur namak ko kaise alag karenge", "sci_09_02"),
    ("hl", "gram sabha mein kaun hota hai", "sst_11_01"), ("hl", "sabse chhota mahadweep kaun sa hai", "sst_02_01"),
    ("en", "how do I find the area of a circle", ""), ("en", "what is an adverb", ""), ("en", "how do I multiply two decimals", ""),
    ("en", "who invented the telephone", ""), ("en", "what does the heart do", ""), ("en", "how do I write a formal letter to the bank", ""),
    ("en", "what is the volume of a cube", ""), ("en", "why do volcanoes erupt", ""),
    ("hi", "समास किसे कहते हैं", ""), ("hi", "वृत्त की परिधि कैसे निकालते हैं", ""), ("hi", "अकबर कौन था", ""), ("hi", "बिजली कैसे चमकती है", ""),
    ("hi", "संधि के कितने भेद हैं", ""), ("hi", "त्रिभुज के कोणों का योग कितना होता है", ""),
    ("hl", "pratishat kaise nikalte hain", ""), ("hl", "machhli paani mein saans kaise leti hai", ""), ("hl", "kriya visheshan kya hota hai", ""),
    ("hl", "bharat ka sabse bada rajya kaun sa hai", ""), ("hl", "bhukamp kyu aata hai", ""), ("hl", "dengue kaise failta hai", ""),
]
# What a right answer must say, one pattern for each covered question, in order (checked below against its own passage).
MUST = """vitamin c|विटामिन (c|सी);wind|हवा;pole|ends|ध्रुव|सिर;10 ?(mm|मि)|= 10;reflect|sunlight|परावर्त|सूर्य (के|की);jupiter|बृहस्पति;handpick|हाथ से|बीन|चुन;evaporat|वाष्प
fibrous|झकड़ा;non-renewable|अनवीकरणीय;37;fall|back|नीचे|वापस|गिर;iodine|आयोडीन;repel|प्रतिकर्ष|धकेल|दूर;1,?000;mercury|बुध;winnow|thresh|ओसा|थ्रेश|गहाई|फटक
कोई लक्षण|none of;गरम|गर्म|धूप|हवा|heat|hot|warm;कोयला|coal;grow|repair|बढ़|मरम्मत;ana?emia|एनीमिया|रक्ताल्पता|अरक्तता|ख़ून की कमी;north|उत्तर;110;reflect|own light|अपनी रोशनी|अपना प्रकाश|परावर्त
siev|छान|छन|चाल;fibrous|झकड़ा;metre|meter|मीटर;करोड़|million;बंद|clos|fold
pacific|प्रशांत;prime meridian|मध्याह्न;sarpanch|सरपंच;22;before|earlier|पहले;tank|pool|कुंड|जलाशय|तालाब;fertile|उपजाऊ;tertiary|तृतीयक;people|voters|residents|लोग|मतदाता|जनता
1,?000|हज़ार;name|date|नाम|चित्र|तारीख़;tax|कर ;एशिया|asia;0°;दक्षिण|south;dock|port|गोदी|बंदरगाह;महापौर|मेयर|mayor;18|वयस्क|मतदाता|adult|voter;शताब्दी|century|सदी;प्राथमिक|primary
पांडुलिपि|manuscript;71|70|तीन-चौथाई|three-quarters;ईंट|brick;5|five|पाँच;पोंगल|pongal;द्वितीयक|secondary;अक्षांश|latitude;समतल|चपटा|flat;पंचायत|panchayat;मौखिक|oral|कहानि|stories
acute|न्यून;largest|greatest|biggest|सबसे बड़;vowel|स्वर;mango|आम ;same denominator|equivalent|like|समान|तुल्य;school's name|date|विद्यालय का नाम|स्कूल का नाम;carbohydrate|कार्बोहाइड्रेट;africa|अफ्रीका
लंबाई × चौड़ाई|length × (width|breadth);भाग जाना|run away;प्लास्टिक|plastic;पूज्य|आदरणीय;बाईं|left;सिर|ध्रुव|ends|pole;विशेषता|describ|बताता है|बताते;4 ×;सहायता|मदद|स्वतंत्र|without|help;घोल|dissolv|छान|filter
18|वयस्क|मतदाता|voter|adult;ऑस्ट्रेलिया|australia""".replace("\n", ";").split(";")
rows, left = [], {"class6_science": iter(SCI), "class6_social": iter(SST)}
for r in map(json.loads, open(H.parent / "vectors/near_miss_queries.jsonl", encoding="utf-8")):
    pre = {"class6_science": "sci", "class6_social": "sst"}[r["pack"]]
    rows.append({"part": r["part"], "lang": r["lang"], "q": r["q"], "gold": [f"{pre}_{next(left[r['pack']])}"] if r["in_pack"] else []})
assert all(next(x, None) is None for x in left.values())
rows += [{"part": "final", "lang": a, "q": b, "gold": c.split()} for a, b, c in FINAL]
covered = [r for r in rows if r["gold"]]
assert len(covered) == len(MUST) == 80, (len(covered), len(MUST))
texts = {}
for f in H.parent.glob("class6_*/chunks.jsonl"):
    for c in map(json.loads, open(f, encoding="utf-8")):
        x = c["id"].split("_")
        texts.setdefault(f"{x[0][2:]}_{x[2]}_{x[3]}", []).append(c["text"].lower())
for r, m in zip(covered, MUST):
    r["must"] = m
    for g in r["gold"]:
        if not all(re.search(m, t) for t in texts[g]):
            print("CHECK the key:", r["q"], "|", m, "|", *[t for t in texts[g] if not re.search(m, t)], sep="\n    ")
with open(H / "questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(len(rows))
