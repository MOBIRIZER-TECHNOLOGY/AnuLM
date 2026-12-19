"""Word problems v4: many more verbs, two actions under one subject, more groups and equal shares (19 Dec 2026).

    python -X utf8 experiments/reasoning/build_wordproblems_v4.py [--n 20000]
        -> data/reasoning/wordproblems_v4/{train,validation}.jsonl            the new rows
        -> data/reasoning/wordproblems_v4_all/{train,validation}.jsonl        v2 + v3 + v4: the sum, then the answer
        -> data/reasoning/wordproblems_v4_why/{train,validation}.jsonl        the same rows, each answer first says what went and what came

v20 (v3's 60 verbs) gets 91% on dev and 79% on verbs it never saw: it learnt the list. It also misses short English stories with one
subject for both actions ("had 34 rupees and spent 21"). v3's held-out verbs (won, handed out, missing, brought back, joined, lent ...)
are not used here either, so wordproblems_v3/validation stays a fair test; v4 holds out some verbs of its own.
No row shares a 6-word run (numbers masked) with wordgate_v1 dev or gate_test.
"""
import argparse
import collections
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
_spec = importlib.util.spec_from_file_location("wordproblems_v3_for_v4", Path(__file__).with_name("build_wordproblems_v3.py"))
W = importlib.util.module_from_spec(_spec)            # an own copy: the lists below are added to it
_spec.loader.exec_module(W)
NAMES, SAY, THINGS, fill = W.NAMES, W.SAY, W.THINGS, W.fill

DATA = ROOT / "data" / "reasoning"
V3_HELD = set(W.HELD)
# world: taken away, added. Same form as v3.
MORE = {
"store": (
 {"rotted": ("{x} rotted", "{x} सड़ [गए/गईं]", "{x} sad [gaye/gayi]"), "broke": ("{x} broke", "{x} टूट [गए/गईं]", "{x} toot [gaye/gayi]"),
  "burnt": ("{x} were burnt in a fire", "{x} आग में जल [गए/गईं]", "{x} aag mein jal [gaye/gayi]"), "washed": ("{x} were washed away by rain", "{x} बारिश में बह [गए/गईं]", "{x} baarish mein beh [gaye/gayi]"),
  "spoilt": ("{x} got spoilt", "{x} ख़राब हो [गए/गईं]", "{x} kharaab ho [gaye/gayi]"), "loaded_off": ("{x} were loaded on a truck and sent off", "{x} ट्रक में लादकर भेज [दिए गए/दी गईं]", "{x} truck mein laadkar bhej [diye gaye/di gayi]"),
  "donated": ("{x} were donated to a school", "{x} एक स्कूल को दान कर [दिए गए/दी गईं]", "{x} ek school ko daan kar [diye gaye/di gayi]"), "removed": ("{x} were removed", "{x} हटा [दिए गए/दी गईं]", "{x} hata [diye gaye/di gayi]"),
  "buyer": ("a buyer took {x}", "एक ख़रीदार {x} ले गया", "ek khareedaar {x} le gaya"), "used_up": ("{x} got used up", "{x} इस्तेमाल हो [गए/गईं]", "{x} istemaal ho [gaye/gayi]")},
 {"made": ("{x} more were made", "{x} और [बनाए गए/बनाई गईं]", "{x} aur [banaye gaye/banayi gayi]"), "factory": ("{x} came from the factory", "कारख़ाने से {x} [आए/आईं]", "kaarkhaane se {x} [aaye/aayi]"),
  "unloaded": ("{x} were unloaded there", "वहाँ {x} और [उतारे गए/उतारी गईं]", "wahan {x} aur [utaare gaye/utaari gayi]"), "donor": ("a kind man donated {x} to it", "एक भले आदमी ने वहाँ {x} दान में [दिए/दीं]", "ek bhale aadmi ne wahan {x} daan mein [diye/di]"),
  "added": ("{x} were added", "{x} और जोड़ [दिए गए/दी गईं]", "{x} aur jod [diye gaye/di gayi]"), "supplier": ("a supplier dropped off {x} more", "एक सप्लायर {x} और दे गया", "ek supplier {x} aur de gaya"),
  "extra": ("{x} extra ones came in", "{x} और अंदर [आए/आईं]", "{x} aur andar [aaye/aayi]")}),
"vehicle": (
 {"down": ("{x} people got down", "{x} लोग नीचे उतरे", "{x} log neeche utre"), "dropped": ("{x} people were dropped off", "{x} लोगों को उतार दिया गया", "{x} logon ko utaar diya gaya"),
  "jumped": ("{x} jumped off", "{x} कूदकर उतर गए", "{x} koodkar utar gaye"), "home": ("{x} got out and went home", "{x} उतरकर घर चले गए", "{x} utarkar ghar chale gaye")},
 {"boarded": ("{x} people boarded", "{x} लोग और चढ़ गए", "{x} log aur chadh gaye"), "picked": ("{x} people were picked up on the way", "रास्ते में {x} लोगों को बैठाया गया", "raaste mein {x} logon ko baithaya gaya"),
  "hopped": ("{x} hopped on", "{x} लपककर चढ़ गए", "{x} lapakkar chadh gaye"), "rushed": ("{x} more rushed in", "{x} और लोग दौड़कर चढ़ गए", "{x} aur log daudkar chadh gaye")}),
"place": (
 {"home": ("{x} people went home", "{x} लोग घर चले गए", "{x} log ghar chale gaye"), "departed": ("{x} departed", "{x} विदा हो गए", "{x} vida ho gaye"), "asked": ("{x} were asked to leave", "{x} को जाने को कह दिया गया और वे चले गए", "{x} ko jaane ko keh diya gaya aur ve chale gaye"),
  "slipped": ("{x} people slipped away", "{x} लोग चुपचाप निकल गए", "{x} log chupchaap nikal gaye"), "early": ("{x} returned home early", "{x} जल्दी घर लौट गए", "{x} jaldi ghar laut gaye")},
 {"arrived": ("{x} people arrived", "{x} लोग और पहुँचे", "{x} log aur pahunche"), "entered": ("{x} entered", "{x} और लोग अंदर घुसे", "{x} aur log andar ghuse"), "late": ("{x} came in late", "{x} लोग देर से आए", "{x} log der se aaye"),
  "showed": ("{x} more people showed up", "{x} लोग और आ पहुँचे", "{x} log aur aa pahunche"), "bus": ("a bus brought {x} people", "एक बस {x} लोगों को ले आई", "ek bus {x} logon ko le aayi")}),
"animals": (
 {"wandered": ("{x} wandered off", "{x} भटककर दूर [चले गए/चली गईं]", "{x} bhatakkar door [chale gaye/chali gayi]"), "taken": ("{x} were taken away", "{x} को वहाँ से ले जाया गया", "{x} ko wahan se le jaya gaya"),
  "escaped": ("{x} escaped", "{x} निकल [भागे/भागीं]", "{x} nikal [bhaage/bhaagi]"), "scared": ("a dog scared {x} away", "एक कुत्ते ने {x} को भगा दिया", "ek kutte ne {x} ko bhaga diya")},
 {"arrived": ("{x} more arrived", "{x} और आ [पहुँचे/पहुँचीं]", "{x} aur aa [pahunche/pahunchi]"), "brought": ("{x} were brought there", "वहाँ {x} और [लाए गए/लाई गईं]", "wahan {x} aur [laaye gaye/laayi gayi]"),
  "ran_in": ("{x} more ran in", "{x} और दौड़कर आ [गए/गईं]", "{x} aur daudkar aa [gaye/gayi]"), "followed": ("{x} more followed them there", "{x} और उनके पीछे-पीछे वहाँ आ [गए/गईं]", "{x} aur unke peeche-peeche wahan aa [gaye/gayi]")}),
}
for _w, (_away, _added) in MORE.items():
    assert not set(_away) & set(W.WORLD[_w][2]) and not set(_added) & set(W.WORLD[_w][3])
    W.WORLD[_w][2].update(_away); W.WORLD[_w][3].update(_added)
W.GROUPS.update({
 "vehicle": [("A train had {p} coaches with {q} people in each.", "एक ट्रेन में {p} डिब्बे थे और हर डिब्बे में {q} लोग थे।", "Ek train mein {p} dibbe the aur har dibbe mein {q} log the.")],
 "place": [("{p} buses came to a fair with {q} people each.", "मेले में {p} बसें आईं, हर बस में {q} लोग थे।", "Mele mein {p} basein aayi, har bus mein {q} log the."), ("In a hall there were {p} rows of {q} people.", "हॉल में {p} कतारें थीं, हर कतार में {q} लोग।", "Hall mein {p} kataarein thi, har kataar mein {q} log.")],
 "animals": [("{p} groups of {q} {o} were in a field.", "खेत में {p} झुंड थे, हर झुंड में {q} {o}।", "Khet mein {p} jhund the, har jhund mein {q} {o}.")],
 "money": [("{n} had {p} notes of {q} rupees each.", "{n} के पास {q}-{q} रुपये के {p} नोट थे।", "{n} ke paas {q}-{q} rupaye ke {p} note the."), ("{n} saved {q} rupees a day for {p} days.", "{n} ने {p} दिन तक रोज़ {q} रुपये बचाए।", "{n} ne {p} din tak roz {q} rupaye bachaye.")]})

# what one person did, without the subject: "{n} had 34 rupees and spent 21", "She sold 17 and then bought 32 more". Hindi: all take "ने"
ACT = {
"things": (
 {"gave_away": ("gave away {x}", "{x} दे [दिए/दीं]", "{x} de [diye/di]"), "sold": ("sold {x}", "{x} बेच [दिए/दीं]", "{x} bech [diye/di]"), "lost": ("lost {x}", "{x} खो [दिए/दीं]", "{x} kho [diye/di]"),
  "threw": ("threw away {x}", "{x} फेंक [दिए/दीं]", "{x} phenk [diye/di]"), "used": ("used up {x}", "{x} इस्तेमाल कर [लिए/लीं]", "{x} istemaal kar [liye/li]"), "donated": ("donated {x}", "{x} दान कर [दिए/दीं]", "{x} daan kar [diye/di]"),
  "returned": ("returned {x} to the shop", "{x} दुकान को लौटा [दिए/दीं]", "{x} dukaan ko lauta [diye/di]"), "broke": ("broke {x}", "{x} तोड़ [दिए/दीं]", "{x} tod [diye/di]"), "left": ("left {x} at school", "{x} स्कूल में छोड़ [दिए/दीं]", "{x} school mein chhod [diye/di]"),
  "sent": ("sent {x} to an uncle", "{x} चाचा को भेज [दिए/दीं]", "{x} chacha ko bhej [diye/di]"), "dropped": ("dropped {x} in a well", "{x} कुएँ में गिरा [दिए/दीं]", "{x} kuen mein gira [diye/di]"), "gave_k": ("gave {k} {x}", "{k} को {x} [दिए/दीं]", "{k} ko {x} [diye/di]")},
 {"bought": ("bought {x} more", "{x} और ख़रीद [लिए/लीं]", "{x} aur khareed [liye/li]"), "found": ("found {x} more", "{x} और ढूँढ [लिए/लीं]", "{x} aur dhoondh [liye/li]"), "collected": ("collected {x} more", "{x} और जमा [किए/कीं]", "{x} aur jama [kiye/ki]"),
  "borrowed": ("borrowed {x} from {k}", "{k} से {x} उधार [लिए/लीं]", "{k} se {x} udhaar [liye/li]"), "picked": ("picked up {x} more", "{x} और उठा [लिए/लीं]", "{x} aur utha [liye/li]"), "made": ("got {x} more made", "{x} और बनवा [लिए/लीं]", "{x} aur banwa [liye/li]"),
  "ordered": ("ordered {x} more and received them", "{x} और मँगवा [लिए/लीं]", "{x} aur mangwa [liye/li]"), "took": ("took {x} from {k}", "{k} से {x} ले [लिए/लीं]", "{k} se {x} le [liye/li]"), "received": ("received {x} from an aunt", "मौसी से {x} और [पाए/पाईं]", "mausi se {x} aur [paaye/paayi]")}),
"money": (
 {"spent": ("spent {x} rupees", "{x} रुपये ख़र्च कर दिए", "{x} rupaye kharch kar diye"), "paid": ("paid {x} rupees for a ticket", "टिकट के {x} रुपये दिए", "ticket ke {x} rupaye diye"), "bought": ("bought a book for {x} rupees", "{x} रुपये की किताब ख़रीदी", "{x} rupaye ki kitaab khareedi"),
  "donated": ("donated {x} rupees", "{x} रुपये दान कर दिए", "{x} rupaye daan kar diye"), "lost": ("lost {x} rupees", "{x} रुपये खो दिए", "{x} rupaye kho diye"), "sent": ("sent {x} rupees home", "{x} रुपये घर भेज दिए", "{x} rupaye ghar bhej diye"),
  "tea": ("drank tea for {x} rupees", "{x} रुपये की चाय पी", "{x} rupaye ki chai pi"), "gave_k": ("gave {k} {x} rupees", "{k} को {x} रुपये दिए", "{k} ko {x} rupaye diye")},
 {"earned": ("earned {x} rupees", "{x} रुपये कमाए", "{x} rupaye kamaye"), "borrowed": ("borrowed {x} rupees from {k}", "{k} से {x} रुपये उधार लिए", "{k} se {x} rupaye udhaar liye"), "saved": ("saved {x} rupees more", "{x} रुपये और बचाए", "{x} rupaye aur bachaye"),
  "sold": ("sold an old chair for {x} rupees", "पुरानी कुर्सी {x} रुपये में बेची", "puraani kursi {x} rupaye mein bechi"), "took": ("took {x} rupees from {k}", "{k} से {x} रुपये लिए", "{k} se {x} rupaye liye"), "collected": ("collected {x} rupees more", "{x} रुपये और जमा किए", "{x} rupaye aur jama kiye")}),
}
HELD = V3_HELD | {("store", "spoilt"), ("store", "added"), ("vehicle", "jumped"), ("vehicle", "boarded"), ("place", "slipped"), ("place", "late"), ("animals", "escaped"), ("animals", "brought"),
                  ("act_things", "donated"), ("act_things", "picked"), ("act_money", "donated"), ("act_money", "saved")}
W.HELD = HELD
WHO = {"m": "He", "f": "She"}
# one action; the opening and the action are one sentence or two. {h} he/she, {H} He/She
ACT1 = [("{n} had {x} {o} and {e}.", "{n} के पास {x} {o} [थे/थीं] और उसने {e}।", "{n} ke paas {x} {o} [the/thi] aur usne {e}."), ("{n} had {x} {o}. {H} {e}.", "{n} के पास {x} {o} [थे/थीं]। उसने {e}।", "{n} ke paas {x} {o} [the/thi]. Usne {e}."),
        ("{n}, who had {x} {o}, {e}.", "{n} के पास {x} {o} [थे/थीं], फिर उसने {e}।", "{n} ke paas {x} {o} [the/thi], phir usne {e}.")]
ACT2 = [("{n} had {x} {o}. {H} {e} and {f}.", "{n} के पास {x} {o} [थे/थीं]। उसने {e} और {f}।", "{n} ke paas {x} {o} [the/thi]. Usne {e} aur {f}."), ("{n} had {x} {o}. {H} {e} but later {f}.", "{n} के पास {x} {o} [थे/थीं]। उसने {e}, पर बाद में {f}।", "{n} ke paas {x} {o} [the/thi]. Usne {e}, par baad mein {f}."),
        ("{n} had {x} {o}, {e} and then {f}.", "{n} के पास {x} {o} [थे/थीं]। उसने पहले {e}, फिर {f}।", "{n} ke paas {x} {o} [the/thi]. Usne pehle {e}, phir {f}."), ("{n} had {x} {o}. {H} {e}, and after a week {f}.", "{n} के पास {x} {o} [थे/थीं]। उसने {e} और एक हफ़्ते बाद {f}।", "{n} ke paas {x} {o} [the/thi]. Usne {e} aur ek hafte baad {f}.")]
ACT0 = [("{n} {e} and now has {y} {o}.", "{n} ने {e} और अब उसके पास {y} {o} हैं।", "{n} ne {e} aur ab uske paas {y} {o} hain."), ("{n} {e}. That leaves {h} with {y} {o}.", "{n} ने {e}। अब उसके पास {y} {o} [बचे/बची] हैं।", "{n} ne {e}. Ab uske paas {y} {o} [bache/bachi] hain.")]
ASK = [("How many {o} does {n} have now?", "अब {n} के पास कितन[े/ी] {o} हैं?", "Ab {n} ke paas kitn[e/i] {o} hain?"), ("How many {o} are with {n} now?", "अब उसके पास कितन[े/ी] {o} हैं?", "Ab uske paas kitn[e/i] {o} hain?")]
ASK0 = [("How many {o} did {n} have at first?", "शुरू में {n} के पास कितन[े/ी] {o} [थे/थीं]?", "Shuru mein {n} ke paas kitn[e/i] {o} [the/thi]?")]

# {p} groups, {q} in each, {t} all: equal shares and plain groups
SHARE = [("{t} {o} are packed equally in {p} cartons. How many {o} are in one carton?", "{t} {o} {p} डिब्बों में बराबर [भरे गए/भरी गईं]। एक डिब्बे में कितन[े/ी] {o} हैं?", "{t} {o} {p} dibbon mein barabar [bhare gaye/bhari gayi]. Ek dibbe mein kitn[e/i] {o} hain?"),
 ("A teacher gives {t} {o} to {p} children so that all get the same number. How many does each child get?", "एक शिक्षक ने {t} {o} {p} बच्चों को बराबर [दिए/दीं]। हर बच्चे को कितन[े/ी] [मिले/मिलीं]?", "Ek teacher ne {t} {o} {p} bachchon ko barabar [diye/di]. Har bachche ko kitn[e/i] [mile/mili]?"),
 ("{n} arranges {t} {o} in {p} equal rows. How many {o} are in a row?", "{n} ने {t} {o} {p} बराबर कतारों में [लगाए/लगाईं]। एक कतार में कितन[े/ी] {o} हैं?", "{n} ne {t} {o} {p} barabar kataaron mein [lagaye/lagayi]. Ek kataar mein kitn[e/i] {o} hain?"),
 ("{p} workers together earned {t} rupees and split it evenly. What is the share of one worker?", "{p} मज़दूरों ने मिलकर {t} रुपये कमाए और बराबर बाँटे। एक मज़दूर का हिस्सा कितना है?", "{p} mazdooron ne milkar {t} rupaye kamaye aur barabar baante. Ek mazdoor ka hissa kitna hai?"),
 ("{t} people travel in {p} buses, the same number in each. How many people are in one bus?", "{t} लोग {p} बसों में बराबर-बराबर बैठे। एक बस में कितने लोग हैं?", "{t} log {p} bason mein barabar-barabar baithe. Ek bus mein kitne log hain?"),
 ("{n} reads a book of {t} pages in {p} days, equally each day. How many pages is that a day?", "{n} ने {t} पन्नों की किताब {p} दिन में पढ़ी, हर दिन बराबर। एक दिन में कितने पन्ने पढ़े?", "{n} ne {t} pannon ki kitaab {p} din mein padhi, har din barabar. Ek din mein kitne panne padhe?"),
 ("{p} {o} cost {t} rupees. What does one of them cost?", "{p} {o} {t} रुपये [के/की] हैं। एक का दाम कितना है?", "{p} {o} {t} rupaye [ke/ki] hain. Ek ka daam kitna hai?"),
 ("{t} litres of milk are poured equally into {p} cans. How many litres are in one can?", "{t} लीटर दूध {p} डिब्बों में बराबर भरा गया। एक डिब्बे में कितने लीटर दूध है?", "{t} litre doodh {p} dibbon mein barabar bhara gaya. Ek dibbe mein kitne litre doodh hai?"),
 ("{q} {o} fit in one tray. How many trays do {t} {o} need?", "एक थाली में {q} {o} आ[ते/ती] हैं। {t} {o} के लिए कितनी थालियाँ चाहिए?", "Ek thaali mein {q} {o} aa[te/ti] hain. {t} {o} ke liye kitni thaaliyan chahiye?"),
 ("{n} has {t} rupees. One notebook costs {q} rupees. How many notebooks can {n} buy?", "{n} के पास {t} रुपये हैं। एक कॉपी {q} रुपये की है। {n} कितनी कॉपियाँ ख़रीद सकत{m:ा/ी} है?", "{n} ke paas {t} rupaye hain. Ek copy {q} rupaye ki hai. {n} kitni copy khareed sakt{m:a/i} hai?")]
TIMES = [("{p} cartons have {q} {o} each. How many {o} is that in all?", "{p} डिब्बों में {q}-{q} {o} हैं। कुल कितन[े/ी] {o} [हुए/हुईं]?", "{p} dibbon mein {q}-{q} {o} hain. Kul kitn[e/i] {o} [hue/hui]?"),
 ("One bag holds {q} {o}. How many {o} do {p} such bags hold?", "एक थैले में {q} {o} आ[ते/ती] हैं। ऐसे {p} थैलों में कितन[े/ी] {o} आए[ँगे/ँगी]?", "Ek thaile mein {q} {o} aa[te/ti] hain. Aise {p} thailon mein kitn[e/i] {o} aay[enge/engi]?"),
 ("{n} walks {q} kilometres every week. How far does {n} walk in {p} weeks?", "{n} हर हफ़्ते {q} किलोमीटर चलत{m:ा/ी} है। {p} हफ़्तों में कितने किलोमीटर हुए?", "{n} har hafte {q} kilometre chalt{m:a/i} hai. {p} hafton mein kitne kilometre hue?"),
 ("A hall has {p} rows of {q} chairs. How many chairs are in the hall?", "एक हॉल में कुर्सियों की {p} कतारें हैं, हर कतार में {q}। हॉल में कितनी कुर्सियाँ हैं?", "Ek hall mein kursiyon ki {p} kataarein hain, har kataar mein {q}. Hall mein kitni kursiyan hain?"),
 ("A dairy sells {q} litres of milk a day. How much milk is that in {p} days?", "एक डेयरी रोज़ {q} लीटर दूध बेचती है। {p} दिन में कितना दूध हुआ?", "Ek dairy roz {q} litre doodh bechti hai. {p} din mein kitna doodh hua?")]
FRAME_HELD = {("share", 3), ("share", 8), ("times", 1)}
# kind of story: share of the rows
KINDS = {"events": 34, "act1": 18, "act2": 22, "act0": 7, "share": 11, "times": 8}


def act(r, kind, lang):
    """Stories whose actions belong to one person: text, sum, answer, verbs, shape."""
    world = r.choice(list(ACT))
    thing = W.MONEY[0] if world == "money" else r.choice(THINGS)
    n, k = r.sample(NAMES, 2)
    away, added = ACT[world]
    shape = {"act1": r.choices(["R", "A"], (6, 4))[0], "act2": r.choices(["RA", "AR", "RR", "AA"], (5, 4, 2, 2))[0], "act0": r.choices(["R", "A"], (6, 4))[0]}[kind]
    have = r.randint(12, r.choices((40, 100, 500, 2000), (3, 5, 2, 1))[0])
    total, parts, verbs, sum_, used = have, [], [], str(have), [have]
    for e in shape:
        x = r.randint(2, max(2, total - 2)) if e == "R" else r.randint(2, max(6, have // 2))
        name = r.choice([v for v in (away if e == "R" else added) if ("act_" + world, v) not in verbs])
        verbs.append(("act_" + world, name))
        parts.append((away if e == "R" else added)[name][lang].replace("{x}", str(x)))
        total += -x if e == "R" else x
        sum_ += f" {'-' if e == 'R' else '+'} {x}"
        used.append(x)
    if total < 1 or len({*used, total}) != len(used) + 1 or (kind == "act0" and shape == "A" and total <= used[1]):
        return None
    if kind == "act0":
        frame, ask = r.choice(ACT0 if shape == "R" else ACT0[:1])[lang], r.choice(ASK0)[lang]
        sum_, answer = f"{total} {'+' if shape == 'R' else '-'} {used[1]}", have
        if lang == 0 and world == "things":                      # "Asha lost 5 and now has 7 apples" needs the thing once more
            parts[0] = re.sub(r"(\d+)( more)?", lambda m: m[0] + " {o}", parts[0], count=1)
        elif lang:
            parts[0] = re.sub(r"\d+( और| aur)?", lambda m: m[0] + " {o}", parts[0], count=1) if world == "things" else parts[0]
    else:
        frame, ask, answer = r.choice(ACT1 if kind == "act1" else ACT2)[lang], r.choice(ASK)[lang], total
    text = frame.replace("{e}", parts[0]).replace("{f}", parts[-1]).replace("{x}", str(have)).replace("{y}", str(total))
    text = text.replace("{H}", WHO[n[2]]).replace("{h}", {"m": "him", "f": "her"}[n[2]])
    return fill(text + " " + ask, {}, ("en", "hi", "hl")[lang], thing, n, k, r), sum_, answer, verbs, "_".join(shape) + ("_start" if kind == "act0" else "")


def frame(r, kind, lang):
    i = r.randrange(len(SHARE if kind == "share" else TIMES))
    p, q = r.randint(2, 15), r.randint(3, r.choice((20, 60, 150)))
    if len({p, q, p * q}) < 3:
        return None
    thing, (n, k) = r.choice(THINGS), r.sample(NAMES, 2)
    text = (SHARE if kind == "share" else TIMES)[i][lang]
    for a, b in (("{p}", p), ("{q}", q), ("{t}", p * q)):
        text = text.replace(a, str(b))
    asks_groups = kind == "share" and "{q}" in SHARE[i][0]
    sum_, x = (f"{p * q} / {q if asks_groups else p}", p if asks_groups else q) if kind == "share" else (f"{p} * {q}", p * q)
    return fill(text, {}, ("en", "hi", "hl")[lang], thing, n, k, r), sum_, x, [(kind, i)], kind


def why(kind: str, sum_: str, lang: str) -> str:
    """What went and what came, in words, before the sum; "" for kinds it does not fit."""
    li = ("en", "hi", "hl").index(lang)
    less, more = [("{x} less", "{x} कम", "{x} kam")[li], ("{x} more", "{x} ज़्यादा", "{x} zyada")[li]]
    end = "।" if lang == "hi" else "."
    nums, signs = re.findall(r"\d+", sum_), re.findall(r"[-+*/]", sum_)
    if kind == "share":
        return f"{nums[0]} {('in equal parts', 'के बराबर हिस्से', 'ke barabar hisse')[li]}{end} "
    if kind == "times":
        return f"{nums[0]} {('times', 'बार', 'baar')[li]} {nums[1]}{end} "
    if kind == "start" or kind.endswith("_start"):
        was = (less if signs == ["+"] else more).format(x=nums[1])
        return (f"It was {was}, so go back." if li == 0 else f"{was} हुआ था, पीछे जाएँ।" if li == 1 else f"{was} hua tha, peeche jaayein.") + " "
    if not set(kind.split("_")) <= {"R", "A", "groups", "left", "then", "more", "twice"}:
        return ""
    out = []
    if signs[0] == "*":
        out.append(f"{nums[0]} {('times', 'बार', 'baar')[li]} {nums[1]}")
        nums, signs = nums[1:], signs[1:]
    out += [(less if s == "-" else more).format(x=x) for s, x in zip(signs, nums[1:])]
    return ", ".join(out) + end + " "


def with_why(row: dict) -> dict:
    m = re.match(r"<<(.+?)=", row["answer"])
    lang = row.get("language") or row["lang"]
    return {**row, "answer": (why(row["kind"], m[1], lang) if m else "") + row["answer"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    mask = lambda q: re.sub(r"[^\w\u0900-\u097f ]+", " ", re.sub(r"\d+", "0", q.lower())).split()
    runs = lambda q, n=6: {tuple(mask(q)[i:i + n]) for i in range(len(mask(q)) - n + 1)}
    tests = set()
    for f in ("dev", "gate_test"):
        for line in open(DATA / f"wordgate_v1/{f}.jsonl", encoding="utf-8"):
            tests |= runs(json.loads(line)["q"])
    r, seen, hit, out = random.Random(1921), set(), collections.Counter(), {"train": [], "validation": []}
    shapes = list(W.SHAPES)
    while len(out["train"]) < a.n:
        kind = r.choices(list(KINDS), list(KINDS.values()))[0]
        li = r.choices((0, 1, 2), (46, 27, 27))[0]                 # English is the weakest
        if kind == "events":
            shape = r.choices(shapes, [W.SHAPES[s] * (2 if "groups" in s or s == ("A", "A") else 1) for s in shapes])[0]
            s = W.story(r, shape, r.choice(list(W.GROUPS)) if shape[0] == "groups" else r.choice(list(W.WORLD)), li)
            s = s and (*s, "_".join(shape))
        else:
            s = (frame if kind in ("share", "times") else act)(r, kind, li)
        if not s or s[0] in seen:
            continue
        q, sum_, x, verbs, name = s
        assert eval(sum_) == x > 0 and not re.search(r"[\[\]{}]", q), s          # noqa: S307  our own sum
        seen.add(q)
        lang = ("en", "hi", "hl")[li]
        if runs(q) & tests:
            hit[lang] += 1
            continue
        if any(v in V3_HELD for v in verbs):                       # v3's validation verbs stay unseen
            continue
        held = any(v in HELD | FRAME_HELD for v in verbs)
        if held and len(out["validation"]) >= 300:
            continue
        out["validation" if held else "train"].append({"question": q, "answer": f"<<{sum_}={x}>> " + r.choice(SAY[lang]).format(x=x), "lang": "hi" if lang == "hi" else "en", "language": lang, "kind": name, "form": kind,
                                                       "key": str(x), "verbs": ["_".join(map(str, v)) for v in verbs], "src": "anulm_written", "gen": "build_wordproblems_v4"})
    for folder in ("wordproblems_v4", "wordproblems_v4_all", "wordproblems_v4_why"):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        older = [json.loads(x) for v in ("v2", "v3") for x in open(DATA / f"wordproblems_{v}/{name}.jsonl", encoding="utf-8")]
        for folder, part in (("wordproblems_v4", rows), ("wordproblems_v4_all", older + rows), ("wordproblems_v4_why", [with_why(x) for x in older + rows])):
            with open(DATA / folder / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
        print(name, len(rows), dict(collections.Counter(x["form"] for x in rows)), dict(collections.Counter(x["language"] for x in rows)), "| with why", len(older) + len(rows))
    verbs = {v for rows in out.values() for x in rows for v in x["verbs"]}
    print("rows dropped for a shared 6-word run with the tests:", dict(hit), "| verbs and frames", len(verbs), "held", len(HELD | FRAME_HELD) - len(V3_HELD))


if __name__ == "__main__":
    main()
