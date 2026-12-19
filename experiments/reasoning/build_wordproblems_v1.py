"""School word problems that teach choosing the operation, in English, Hindi and Hinglish (19 Dec 2026).

    python -X utf8 experiments/reasoning/build_wordproblems_v1.py [--per 300] [--v2]   -> data/reasoning/wordproblems_v1 (or _v2)/{train,validation}.jsonl

v18 gets 40% on wordgate_v1/dev: it multiplies or divides on stories whose wording calc_v12 never had. Here every frame is written
by hand in three languages and filled with things, names and numbers; the model writes the sum, the app's calculator works it out.
The same things and verbs appear under several operations, so only the meaning of the sentence gives the operation away.
In Hindi and Hinglish text [m/f] picks the form for the noun's gender. Names carry their gender the same way as {m/f}.
Held-out frames (HELD) make the validation file. No frame shares a 7-word run (numbers masked) with wordgate_v1 dev or gate_test.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "reasoning" / "wordproblems_v1"
# English plural, Hindi plural, Hinglish plural, gender in Hindi
THINGS = [("apples", "सेब", "seb", "m"), ("bananas", "केले", "kele", "m"), ("tomatoes", "टमाटर", "tamatar", "m"), ("potatoes", "आलू", "aaloo", "m"), ("balloons", "गुब्बारे", "gubbare", "m"),
          ("stamps", "डाक टिकट", "daak ticket", "m"), ("bricks", "ईंटें", "eentein", "f"), ("candles", "मोमबत्तियाँ", "mombattiyan", "f"), ("toffees", "टॉफ़ियाँ", "toffiyan", "f"), ("bottles", "बोतलें", "botalein", "f"),
          ("kites", "पतंगें", "patangein", "f"), ("coconuts", "नारियल", "nariyal", "m"), ("buttons", "बटन", "button", "m"), ("plates", "प्लेटें", "plates", "f"), ("biscuits", "बिस्कुट", "biscuit", "m"),
          ("rotis", "रोटियाँ", "rotiyan", "f"), ("beads", "मोती", "moti", "m"), ("stickers", "स्टिकर", "sticker", "m"), ("carrots", "गाजरें", "gaajarein", "f"), ("sacks", "बोरे", "bore", "m")]
NAMES = [("Asha", "आशा", "f"), ("Kabir", "कबीर", "m"), ("Sunita", "सुनीता", "f"), ("Arjun", "अर्जुन", "m"), ("Nazma", "नज़मा", "f"), ("Deepak", "दीपक", "m"), ("Rekha", "रेखा", "f"), ("Salim", "सलीम", "m"),
         ("Geeta", "गीता", "f"), ("Harish", "हरीश", "m"), ("Lata", "लता", "f"), ("Manoj", "मनोज", "m")]
E = {"left": "{a} - {b}", "more": "{a} + {b}", "times": "{a} * {b}", "share": "{a} / {b}", "start": "{a} + {b}", "diff": "{a} - {b}", "need": "{a} - {b}", "left_then_more": "{a} - {b} + {c}",
     "more_then_left": "{a} + {b} - {c}", "groups_then_left": "{a} * {b} - {c}", "groups_then_more": "{a} * {b} + {c}", "change": "{c} - {a} * {b}", "three": "{a} + {b} + {c}", "left_twice": "{a} - {b} - {c}"}
# kind: [(English, Hindi, Hinglish)] - {o} thing, {n} name, {k} second name
FR = {
"left": [
 ("{n} had {a} {o} and gave {b} of them to {k}. How many {o} does {n} have now?", "{n} के पास {a} {o} [थे/थीं]। {n} ने उनमें से {b} {k} को दे [दिए/दीं]। अब {n} के पास कितन[े/ी] {o} हैं?", "{n} ke paas {a} {o} [the/thi]. {n} ne unmein se {b} {k} ko de [diye/di]. Ab {n} ke paas kitn[e/i] {o} hain?"),
 ("A shopkeeper kept {a} {o} in the shop. By evening {b} had been sold. How many {o} are unsold?", "दुकानदार ने दुकान में {a} {o} [रखे/रखीं]। शाम तक {b} बिक चुक[े/ी] [थे/थीं]। कितन[े/ी] {o} नहीं [बिके/बिकीं]?", "Dukaandaar ne dukaan mein {a} {o} rakh[e/i]. Shaam tak {b} bik chuk[e/i] [the/thi]. Kitn[e/i] {o} nahi bik[e/i]?"),
 ("Out of {a} {o}, {b} got lost on the way. How many {o} reached home?", "कुल {a} {o} [थे/थीं]। {b} रास्ते में खो [गए/गईं]। घर कितन[े/ी] {o} [पहुँचे/पहुँचीं]?", "Kul {a} {o} [the/thi]. {b} raaste mein kho [gaye/gayi]. Ghar kitn[e/i] {o} pahunch[e/i]?"),
 ("{a} people were waiting in a line. {b} of them left. How many people are still waiting?", "कतार में {a} लोग खड़े थे। उनमें से {b} लोग चले गए। अब कतार में कितने लोग हैं?", "Line mein {a} log khade the. Unmein se {b} log chale gaye. Ab line mein kitne log hain?"),
 ("{n} has to walk {a} steps to school and has already walked {b}. How many steps are left?", "{n} को स्कूल तक {a} क़दम चलना है। {b} क़दम हो चुके हैं। और कितने क़दम बाकी हैं?", "{n} ko school tak {a} kadam chalna hai. {b} kadam ho chuke hain. Aur kitne kadam baaki hain?"),
 ("There were {a} {o} in the kitchen. {b} were used for the party. How many remain?", "रसोई में {a} {o} [थे/थीं]। दावत में {b} काम आ [गए/गईं]। कितन[े/ी] {o} बाकी [रहे/रहीं]?", "Rasoi mein {a} {o} [the/thi]. Daawat mein {b} kaam aa [gaye/gayi]. Kitn[e/i] {o} baaki rah[e/i]?"),
 ("{n} got {a} rupees from father and bought a toy for {b} rupees. How many rupees are left?", "{n} को पिताजी से {a} रुपये मिले। {n} ने {b} रुपये का खिलौना लिया। कितने रुपये बचे?", "{n} ko papa se {a} rupaye mile. {n} ne {b} rupaye ka khilauna liya. Kitne rupaye bache?"),
 ("A rope is {a} metres long. {b} metres are cut off. How long is the rope now?", "एक रस्सी {a} मीटर लंबी है। उसमें से {b} मीटर काट दी गई। अब रस्सी कितने मीटर की है?", "Ek rassi {a} metre lambi hai. Usmein se {b} metre kaat di gayi. Ab rassi kitne metre ki hai?"),
 ("{a} {o} were lying outside. The wind blew away {b}. How many {o} are still there?", "बाहर {a} {o} [पड़े थे/पड़ी थीं]। हवा में {b} उड़ [गए/गईं]। वहाँ अब भी कितन[े/ी] {o} हैं?", "Bahar {a} {o} pad[e the/i thi]. Hawa mein {b} ud [gaye/gayi]. Wahan ab bhi kitn[e/i] {o} hain?"),
 ("A class has {a} students. Today {b} are absent. How many students are present?", "एक कक्षा में {a} विद्यार्थी हैं। आज {b} नहीं आए। आज कितने विद्यार्थी आए?", "Ek class mein {a} students hain. Aaj {b} nahi aaye. Aaj kitne students aaye?"),
 ("There were {a} {o} on the table. {n} took {b} of them away. How many {o} are left on the table?", "मेज़ पर {a} {o} [थे/थीं]। {n} ने उनमें से {b} हटा [दिए/दीं]। मेज़ पर कितन[े/ी] {o} [बचे/बचीं]?", "Table par {a} {o} [the/thi]. {n} ne unmein se {b} hata [diye/di]. Table par kitn[e/i] {o} bach[e/i]?")],
"more": [
 ("{n} had {a} {o}. {k} gave {b} more. How many {o} does {n} have now?", "{n} के पास {a} {o} [थे/थीं]। {k} ने {b} और दे [दिए/दीं]। अब {n} के पास कितन[े/ी] {o} हैं?", "{n} ke paas {a} {o} [the/thi]. {k} ne {b} aur de [diye/di]. Ab {n} ke paas kitn[e/i] {o} hain?"),
 ("There are {a} {o} in one basket and {b} in another. How many {o} are there altogether?", "एक टोकरी में {a} {o} हैं और दूसरी टोकरी में {b}। दोनों में मिलाकर कितन[े/ी] {o} हैं?", "Ek tokri mein {a} {o} hain aur doosri tokri mein {b}. Dono mein milakar kitn[e/i] {o} hain?"),
 ("{a} people were in a hall. Then {b} more came in. How many people are in the hall now?", "हॉल में {a} लोग थे। फिर {b} लोग और आ गए। अब हॉल में कितने लोग हैं?", "Hall mein {a} log the. Phir {b} log aur aa gaye. Ab hall mein kitne log hain?"),
 ("A shopkeeper had {a} {o} and ordered {b} more, which arrived today. How many {o} are in the shop?", "दुकानदार के पास {a} {o} [थे/थीं]। आज {b} {o} और आ [गए/गईं]। अब दुकान में कितन[े/ी] {o} हैं?", "Dukaandaar ke paas {a} {o} [the/thi]. Aaj {b} {o} aur aa [gaye/gayi]. Ab dukaan mein kitn[e/i] {o} hain?"),
 ("{n} sold {a} {o} on Monday and {b} on Tuesday. How many were sold in the two days?", "{n} ने सोमवार को {a} {o} [बेचे/बेचीं] और मंगलवार को {b}। दो दिन में कुल कितन[े/ी] {o} [बिके/बिकीं]?", "{n} ne Monday ko {a} {o} bech[e/i] aur Tuesday ko {b}. Do din mein kul kitn[e/i] {o} bik[e/i]?"),
 ("{n} scored {a} runs in the first match and {b} in the second. What is the total score?", "{n} ने पहले मैच में {a} रन और दूसरे में {b} रन बनाए। दोनों मैचों के कुल रन कितने हुए?", "{n} ne pehle match mein {a} run aur doosre mein {b} run banaye. Dono match ke kul run kitne hue?"),
 ("A school has {a} boys and {b} girls. How many children study there?", "एक स्कूल में {a} लड़के और {b} लड़कियाँ हैं। वहाँ कुल कितने बच्चे पढ़ते हैं?", "Ek school mein {a} ladke aur {b} ladkiyan hain. Wahan kul kitne bachche padhte hain?"),
 ("A train had {a} travellers. At a station {b} climbed in and nobody got off. How many travellers are on the train?", "ट्रेन में {a} मुसाफ़िर थे। स्टेशन पर {b} मुसाफ़िर और बैठे, कोई उतरा नहीं। ट्रेन में अब कितने मुसाफ़िर हैं?", "Train mein {a} musafir the. Station par {b} musafir aur baithe, koi utra nahi. Train mein ab kitne musafir hain?"),
 ("{n} has {a} {o}. {k} has {b} {o}. How many do they have together?", "{n} के पास {a} {o} हैं और {k} के पास {b}। दोनों के पास मिलाकर कितन[े/ी] {o} हैं?", "{n} ke paas {a} {o} hain aur {k} ke paas {b}. Dono ke paas milakar kitn[e/i] {o} hain?"),
 ("A bag costs {a} rupees and a belt costs {b} rupees. What is the cost of both?", "एक बैग {a} रुपये का है और एक बेल्ट {b} रुपये की। दोनों का दाम मिलाकर कितना है?", "Ek bag {a} rupaye ka hai aur ek belt {b} rupaye ki. Dono ka daam milakar kitna hai?"),
 ("{n} walked {a} metres, rested, and walked {b} metres more. How far did {n} walk in all?", "{n} ने {a} मीटर रास्ता तय किया, आराम किया, फिर {b} मीटर और तय किया। कुल कितने मीटर हुए?", "{n} ne {a} metre raasta tay kiya, aaram kiya, phir {b} metre aur tay kiya. Kul kitne metre hue?")],
"times": [
 ("There are {a} {o} in every packet. How many {o} are in {b} packets?", "हर पैकेट में {a} {o} हैं। {b} पैकेट में कुल कितन[े/ी] {o} होंग[े/ी]?", "Har packet mein {a} {o} hain. {b} packet mein kul kitn[e/i] {o} hong[e/i]?"),
 ("{n} reads {a} pages every day. How many pages will {n} read in {b} days?", "{n} हर दिन {a} पेज का पाठ पूरा {m:करता/करती} है। {b} दिन में कितने पेज पूरे होंगे?", "{n} har din {a} page poore {m:karta/karti} hai. {b} din mein kitne page poore honge?"),
 ("A ticket is {a} rupees. How much will {b} tickets cost?", "एक टिकट {a} रुपये का है। {b} टिकट कितने में आएँगे?", "Ek ticket {a} rupaye ka hai. {b} ticket kitne mein aayenge?"),
 ("{b} friends brought {a} {o} each. How many {o} did they bring in all?", "{b} दोस्तों में से हर एक {a} {o} लाया। सब मिलाकर कितन[े/ी] {o} [आए/आईं]?", "{b} doston mein se har ek {a} {o} laya. Sab milakar kitn[e/i] {o} [aaye/aayi]?"),
 ("A worker earns {a} rupees a day. How much does the worker earn in {b} days?", "एक मज़दूर को एक दिन के {a} रुपये मिलते हैं। {b} दिन के कितने रुपये मिलेंगे?", "Ek mazdoor ko ek din ke {a} rupaye milte hain. {b} din ke kitne rupaye milenge?"),
 ("{a} trees are planted in each line of a garden. The garden has {b} lines. How many trees is that?", "बाग़ की हर लाइन में {a} पेड़ लगे हैं। बाग़ में {b} लाइनें हैं। कुल कितने पेड़ हुए?", "Baag ki har line mein {a} ped lage hain. Baag mein {b} lines hain. Kul kitne ped hue?"),
 ("One kilogram of rice costs {a} rupees. Find the price of {b} kilograms.", "चावल {a} रुपये किलो है। {b} किलो चावल का दाम बताओ।", "Chawal {a} rupaye kilo hai. {b} kilo chawal ka daam batao."),
 ("An auto can carry {a} people. How many people can {b} autos carry?", "एक ऑटो में {a} लोग बैठ सकते हैं। {b} ऑटो में कितने लोग बैठ सकते हैं?", "Ek auto mein {a} log baith sakte hain. {b} auto mein kitne log baith sakte hain?")],
"share": [
 ("{n} puts {a} {o} equally into {b} bags. How many {o} go into each bag?", "{n} ने {a} {o} {b} थैलों में बराबर-बराबर [डाले/डालीं]। एक थैले में कितन[े/ी] {o} [आए/आईं]?", "{n} ne {a} {o} {b} thailon mein barabar-barabar daal[e/i]. Ek thaile mein kitn[e/i] {o} [aaye/aayi]?"),
 ("{b} friends divide {a} rupees equally. How much money does one friend get?", "{b} दोस्तों ने {a} रुपये आपस में बराबर बाँट लिए। एक दोस्त को कितने रुपये मिले?", "{b} doston ne {a} rupaye aapas mein barabar baant liye. Ek dost ko kitne rupaye mile?"),
 ("{a} students sit in {b} equal groups. How many students are in one group?", "{a} विद्यार्थियों के {b} बराबर समूह बनाए गए। एक समूह में कितने विद्यार्थी हैं?", "{a} students ke {b} barabar group banaye gaye. Ek group mein kitne students hain?"),
 ("{b} copies of a book cost {a} rupees. What is the price of one copy?", "{b} कलमों का दाम {a} रुपये है। एक कलम का दाम कितना है?", "{b} kalam ka daam {a} rupaye hai. Ek kalam ka daam kitna hai?"),
 ("One box can hold {b} {o}. How many boxes are needed for {a} {o}?", "एक पेटी में {b} {o} आ[ते/ती] हैं। {a} {o} रखने के लिए कितनी पेटियाँ चाहिए?", "Ek peti mein {b} {o} aa[te/ti] hain. {a} {o} rakhne ke liye kitni petiyan chahiye?"),
 ("A {a} metre ribbon is cut into {b} equal pieces. How long is each piece?", "{a} मीटर लंबे फ़ीते के {b} बराबर टुकड़े किए गए। एक टुकड़ा कितने मीटर का है?", "{a} metre lambe feete ke {b} barabar tukde kiye gaye. Ek tukda kitne metre ka hai?"),
 ("{n} finished {a} sums in {b} days, the same number every day. How many sums were done per day?", "{n} ने {b} दिन में {a} सवाल किए, हर दिन बराबर। एक दिन में कितने सवाल हुए?", "{n} ne {b} din mein {a} sawal kiye, har din barabar. Ek din mein kitne sawal hue?")],
"start": [
 ("{n} gave {a} {o} to {k} and still has {b}. How many {o} did {n} have in the beginning?", "{n} ने {k} को {a} {o} [दिए/दीं]। अब भी {n} के पास {b} {o} हैं। पहले {n} के पास कितन[े/ी] {o} [थे/थीं]?", "{n} ne {k} ko {a} {o} [diye/di]. Ab bhi {n} ke paas {b} {o} hain. Pehle {n} ke paas kitn[e/i] {o} [the/thi]?"),
 ("{n} spent {a} rupees at the market and has {b} rupees left. How much money did {n} take to the market?", "बाज़ार में {a} रुपये खर्च करने पर {n} के पास {b} रुपये बचे। {n} कितने रुपये लेकर {m:गया था/गई थी}?", "Bazaar mein {a} rupaye kharch karne par {n} ke paas {b} rupaye bache. {n} kitne rupaye lekar {m:gaya tha/gayi thi}?"),
 ("A shop sold {a} {o} today and {b} are still on the shelf. How many {o} were on the shelf this morning?", "दुकान से आज {a} {o} [बिके/बिकीं] और {b} अभी बाकी हैं। सुबह दुकान में कितन[े/ी] {o} [थे/थीं]?", "Dukaan se aaj {a} {o} bik[e/i] aur {b} abhi baaki hain. Subah dukaan mein kitn[e/i] {o} [the/thi]?"),
 ("{a} people got off a boat and {b} people stayed on it. How many people were on the boat before?", "नाव से {a} लोग उतर गए और {b} लोग बैठे रहे। उतरने से पहले नाव में कितने लोग थे?", "Naav se {a} log utar gaye aur {b} log baithe rahe. Utarne se pehle naav mein kitne log the?"),
 ("{a} metres were cut from a pipe and {b} metres are left. How long was the whole pipe?", "एक पाइप से {a} मीटर काटने पर {b} मीटर बचा। पूरा पाइप कितने मीटर का था?", "Ek pipe se {a} metre kaatne par {b} metre bacha. Poora pipe kitne metre ka tha?"),
 ("{b} {o} are left after {a} were spoiled. How many {o} were there originally?", "{a} {o} ख़राब होने के बाद {b} {o} [बचे/बचीं]। शुरुआत में कितन[े/ी] {o} [थे/थीं]?", "{a} {o} kharab hone ke baad {b} {o} bach[e/i]. Shuruaat mein kitn[e/i] {o} [the/thi]?")],
"diff": [
 ("{n} has {a} {o} and {k} has {b}. How many more {o} does {n} have than {k}?", "{n} के पास {a} {o} हैं और {k} के पास {b}। {n} के पास {k} से कितन[े/ी] {o} ज़्यादा हैं?", "{n} ke paas {a} {o} hain aur {k} ke paas {b}. {n} ke paas {k} se kitn[e/i] {o} zyada hain?"),
 ("A bat costs {a} rupees and a ball costs {b} rupees. How much cheaper is the ball?", "बल्ला {a} रुपये का है और गेंद {b} रुपये की। गेंद कितने रुपये सस्ती है?", "Balla {a} rupaye ka hai aur gend {b} rupaye ki. Gend kitne rupaye sasti hai?"),
 ("{n} is {b} years old and grandfather is {a}. How many years older is grandfather?", "{n} की उम्र {b} साल है और दादाजी की {a} साल। दादाजी कितने साल बड़े हैं?", "{n} ki umar {b} saal hai aur dadaji ki {a} saal. Dadaji kitne saal bade hain?"),
 ("Yesterday {b} people came to the fair and today {a} came. How many more came today?", "मेले में कल {b} लोग आए थे और आज {a} लोग आए। आज कितने लोग ज़्यादा आए?", "Mele mein kal {b} log aaye the aur aaj {a} log aaye. Aaj kitne log zyada aaye?")],
"need": [
 ("{n} needs {a} {o} but has only {b}. How many more {o} are needed?", "{n} को {a} {o} चाहिए, पर अभी {b} ही हैं। और कितन[े/ी] {o} चाहिए?", "{n} ko {a} {o} chahiye, par abhi {b} hi hain. Aur kitn[e/i] {o} chahiye?"),
 ("A cycle costs {a} rupees. {n} has saved {b} rupees. How many more rupees does {n} need?", "साइकिल {a} रुपये की है। {n} के पास {b} रुपये जमा हैं। और कितने रुपये चाहिए?", "Cycle {a} rupaye ki hai. {n} ke paas {b} rupaye jama hain. Aur kitne rupaye chahiye?"),
 ("A bus has {a} seats and {b} are taken. How many seats are empty?", "बस में {a} सीटें हैं। {b} सीटें भर चुकी हैं। कितनी सीटें ख़ाली हैं?", "Bus mein {a} seat hain. {b} seat bhar chuki hain. Kitni seat khaali hain?")],
"left_then_more": [
 ("{n} had {a} {o}, gave away {b}, and then got {c} from {k}. How many {o} does {n} have now?", "{n} के पास {a} {o} [थे/थीं]। {n} ने {b} बाँट [दिए/दीं], फिर {k} ने {c} {o} [दिए/दीं]। अब {n} के पास कितन[े/ी] {o} हैं?", "{n} ke paas {a} {o} [the/thi]. {n} ne {b} baant [diye/di], phir {k} ne {c} {o} [diye/di]. Ab {n} ke paas kitn[e/i] {o} hain?"),
 ("A bus left with {a} people. At the next stop {b} got down and {c} got in. How many people are in the bus?", "बस {a} लोगों को लेकर चली। अगले स्टॉप पर {b} उतरे और {c} चढ़े। अब बस में कितने लोग हैं?", "Bus {a} logon ko lekar chali. Agle stop par {b} utre aur {c} chadhe. Ab bus mein kitne log hain?"),
 ("{n} had {a} rupees, paid {b} rupees for lunch and then earned {c} rupees. How much money does {n} have?", "{n} के पास {a} रुपये थे। खाने पर {b} रुपये लगे, फिर {c} रुपये की कमाई हुई। अब कितने रुपये हैं?", "{n} ke paas {a} rupaye the. Khaane par {b} rupaye lage, phir {c} rupaye ki kamai hui. Ab kitne rupaye hain?"),
 ("A store had {a} {o}. {b} went out on Monday and {c} came in on Friday. How many {o} does the store have?", "गोदाम में {a} {o} [थे/थीं]। सोमवार को {b} बाहर [गए/गईं] और शुक्रवार को {c} [आए/आईं]। गोदाम में कितन[े/ी] {o} हुए?", "Godown mein {a} {o} [the/thi]. Monday ko {b} bahar [gaye/gayi] aur Friday ko {c} [aaye/aayi]. Godown mein kitn[e/i] {o} hain?")],
"more_then_left": [
 ("{n} had {a} {o} and bought {b} more. Then {c} broke. How many {o} are left?", "{n} के पास {a} {o} [थे/थीं]। {b} और [ख़रीदे/ख़रीदीं]। फिर {c} ख़राब हो [गए/गईं]। कितन[े/ी] {o} [बचे/बचीं]?", "{n} ke paas {a} {o} [the/thi]. {b} aur khareed[e/i]. Phir {c} kharab ho [gaye/gayi]. Kitn[e/i] {o} bach[e/i]?"),
 ("{a} men and {b} women came to a meeting. {c} people left early. How many stayed?", "बैठक में {a} पुरुष और {b} महिलाएँ आईं। {c} लोग जल्दी चले गए। कितने लोग रुके रहे?", "Meeting mein {a} aadmi aur {b} auratein aayi. {c} log jaldi chale gaye. Kitne log ruke rahe?"),
 ("{n} got {a} rupees from mother and {b} from uncle, and spent {c} rupees. How much is left?", "{n} को माँ से {a} और चाचा से {b} रुपये मिले। उनमें से {c} रुपये खर्च हुए। कितने रुपये बचे?", "{n} ko maa se {a} aur chacha se {b} rupaye mile. Unmein se {c} rupaye kharch hue. Kitne rupaye bache?")],
"groups_then_left": [
 ("{n} bought {a} packets of {b} {o} each and gave {c} {o} to {k}. How many {o} are left?", "{n} ने {a} पैकेट लिए, हर पैकेट में {b} {o} [थे/थीं]। {c} {o} {k} को दे [दिए/दीं]। कितन[े/ी] {o} [बचे/बचीं]?", "{n} ne {a} packet liye, har packet mein {b} {o} [the/thi]. {c} {o} {k} ko de [diye/di]. Kitn[e/i] {o} bach[e/i]?"),
 ("A hall has {a} benches and {b} people can sit on each. {c} places are empty. How many people are sitting?", "हॉल में {a} बेंच हैं, हर बेंच पर {b} लोग बैठते हैं। {c} जगहें ख़ाली हैं। कितने लोग बैठे हैं?", "Hall mein {a} bench hain, har bench par {b} log baithte hain. {c} jagah khaali hain. Kitne log baithe hain?"),
 ("A farmer filled {a} crates with {b} {o} in each. {c} fell out on the road. How many reached the market?", "किसान ने {a} पेटियाँ भरीं, हर पेटी में {b} {o}। {c} सड़क पर गिर [गए/गईं]। बाज़ार तक कितन[े/ी] [पहुँचे/पहुँचीं]?", "Kisan ne {a} petiyan bhari, har peti mein {b} {o}. {c} sadak par gir [gaye/gayi]. Bazaar tak kitn[e/i] pahunch[e/i]?")],
"groups_then_more": [
 ("{n} has {a} full packets of {b} {o} and {c} loose {o}. How many {o} is that in all?", "{n} के पास {a} पैकेट हैं, हर पैकेट में {b} {o} हैं। {c} {o} अलग से भी हैं। कुल कितन[े/ी] {o} हुए?", "{n} ke paas {a} packet hain, har packet mein {b} {o} hain. {c} {o} alag se bhi hain. Kul kitn[e/i] {o} hain?"),
 ("{n} buys {a} toys at {b} rupees each and a cap for {c} rupees. What is the bill?", "{n} ने {b} रुपये वाले {a} खिलौने और {c} रुपये की एक टोपी ली। कुल बिल कितना हुआ?", "{n} ne {b} rupaye wale {a} khilaune aur {c} rupaye ki ek topi li. Kul bill kitna hua?"),
 ("{a} vans carry {b} children each and {c} children come on foot. How many children come altogether?", "{a} वैन में {b}-{b} बच्चे आते हैं और {c} बच्चे पैदल आते हैं। कुल कितने बच्चे आते हैं?", "{a} van mein {b}-{b} bachche aate hain aur {c} bachche paidal aate hain. Kul kitne bachche aate hain?")],
"change": [
 ("{n} buys {a} ice creams at {b} rupees each and pays with {c} rupees. How much money comes back?", "{n} ने {b} रुपये वाली {a} आइसक्रीम लीं और {c} रुपये दिए। कितने रुपये वापस मिलेंगे?", "{n} ne {b} rupaye wali {a} ice cream li aur {c} rupaye diye. Kitne rupaye waapas milenge?"),
 ("{n} had {c} rupees and bought {a} samosas for {b} rupees each. How much is left?", "{n} के पास {c} रुपये थे। {b} रुपये के हिसाब से {a} समोसे लिए। कितने रुपये बचे?", "{n} ke paas {c} rupaye the. {b} rupaye ke hisaab se {a} samose liye. Kitne rupaye bache?")],
"three": [
 ("{n} picked {a} {o} in the morning, {b} at noon and {c} in the evening. How many is that in all?", "{n} ने सुबह {a}, दोपहर में {b} और शाम को {c} {o} [जमा किए/जमा कीं]। सब मिलाकर कितन[े/ी] [हुए/हुईं]?", "{n} ne subah {a}, dopahar mein {b} aur shaam ko {c} {o} jama [kiye/ki]. Sab milakar kitn[e/i] hu[e/i]?"),
 ("Three villages have {a}, {b} and {c} houses. How many houses are there in the three villages?", "तीन गाँवों में {a}, {b} और {c} घर हैं। तीनों गाँवों में कुल कितने घर हैं?", "Teen gaon mein {a}, {b} aur {c} ghar hain. Teeno gaon mein kul kitne ghar hain?")],
"left_twice": [
 ("{n} had {a} {o}. {b} went to {k} and {c} were lost. How many {o} remain with {n}?", "{n} के पास {a} {o} [थे/थीं]। {b} {k} ने ले [लिए/लीं] और {c} खो [गए/गईं]। {n} के पास कितन[े/ी] {o} [रहे/रहीं]?", "{n} ke paas {a} {o} [the/thi]. {b} {k} ne le [liye/li] aur {c} kho [gaye/gayi]. {n} ke paas kitn[e/i] {o} rah[e/i]?"),
 ("A drum had {a} litres of oil. {b} litres were sold and {c} litres leaked. How many litres are in the drum?", "ड्रम में {a} लीटर तेल था। {b} लीटर बिका और {c} लीटर रिस गया। ड्रम में कितने लीटर तेल है?", "Drum mein {a} litre tel tha. {b} litre bika aur {c} litre ris gaya. Drum mein kitne litre tel hai?")],
}
# v2: more wordings for "more came" and "how many at first", with the opposite story beside them. Added after wp_check still
# answered "15 more got on" with a minus (wordgate_v1/dev: more 27%, start 40%). New frames go at the end, so HELD keeps its numbers.
FR2 = {
"more": [
 ("{a} people were sitting in a boat. {b} more got in at the next ghat. How many people are in the boat now?", "नाव में {a} लोग बैठे थे। अगले घाट पर {b} लोग और चढ़े। अब नाव में कितने लोग हैं?", "Naav mein {a} log baithe the. Agle ghaat par {b} log aur chadhe. Ab naav mein kitne log hain?"),
 ("A class had {a} students. This week {b} new students joined. How many students does the class have now?", "एक कक्षा में {a} छात्र थे। इस हफ़्ते {b} नए छात्र आ गए। अब कक्षा में कितने छात्र हैं?", "Ek class mein {a} chhatra the. Is hafte {b} naye chhatra aa gaye. Ab class mein kitne chhatra hain?"),
 ("{a} birds were on a tree. {b} more came and sat there. How many birds are on the tree now?", "पेड़ पर {a} चिड़ियाँ थीं। {b} चिड़ियाँ और आकर बैठ गईं। अब पेड़ पर कितनी चिड़ियाँ हैं?", "Ped par {a} chidiya thi. {b} chidiya aur aakar baith gayi. Ab ped par kitni chidiya hain?"),
 ("A truck was carrying {a} {o}. {b} more were loaded on it. How many {o} is the truck carrying now?", "ट्रक में {a} {o} [थे/थीं]। उसमें {b} और [लादे गए/लादी गईं]। अब ट्रक में कितन[े/ी] {o} हैं?", "Truck mein {a} {o} [the/thi]. Usmein {b} aur [laade gaye/laadi gayi]. Ab truck mein kitn[e/i] {o} hain?"),
 ("{a} people were in a metro coach. The doors opened and {b} more stepped on. How many people are in the coach?", "मेट्रो के डिब्बे में {a} लोग थे। दरवाज़ा खुला और {b} लोग और चढ़ गए। डिब्बे में अब कितने लोग हुए?", "Metro ke dibbe mein {a} log the. Darwaza khula aur {b} log aur chadh gaye. Dibbe mein ab kitne log hue?"),
 ("{n} had {a} rupees in a piggy bank and put in {b} rupees more. How much money is in the piggy bank?", "{n} की गुल्लक में {a} रुपये थे। {n} ने उसमें {b} रुपये और डाले। गुल्लक में कितने रुपये हो गए?", "{n} ki gullak mein {a} rupaye the. {n} ne usmein {b} rupaye aur daale. Gullak mein kitne rupaye ho gaye?"),
 ("{a} children were playing in the park. {b} friends joined the game. How many children are playing now?", "पार्क में {a} बच्चे खेल रहे थे। {b} दोस्त भी खेल में शामिल हो गए। अब कितने बच्चे खेल रहे हैं?", "Park mein {a} bachche khel rahe the. {b} dost bhi khel mein shaamil ho gaye. Ab kitne bachche khel rahe hain?")],
"left": [
 ("{a} people were in a metro coach. The doors opened and {b} of them got down. How many people are in the coach?", "मेट्रो के डिब्बे में {a} लोग थे। दरवाज़ा खुला और {b} लोग उतर गए। डिब्बे में अब कितने लोग बचे?", "Metro ke dibbe mein {a} log the. Darwaza khula aur {b} log utar gaye. Dibbe mein ab kitne log bache?"),
 ("{a} birds were on a tree. {b} flew away. How many birds are on the tree now?", "पेड़ पर {a} चिड़ियाँ थीं। {b} चिड़ियाँ उड़ गईं। अब पेड़ पर कितनी चिड़ियाँ हैं?", "Ped par {a} chidiya thi. {b} chidiya ud gayi. Ab ped par kitni chidiya hain?"),
 ("A truck was carrying {a} {o}. {b} were taken off it. How many {o} is the truck carrying now?", "ट्रक में {a} {o} [थे/थीं]। उसमें से {b} [उतारे गए/उतारी गईं]। अब ट्रक में कितन[े/ी] {o} हैं?", "Truck mein {a} {o} [the/thi]. Usmein se {b} [utaare gaye/utaari gayi]. Ab truck mein kitn[e/i] {o} hain?")],
"start": [
 ("{a} birds flew off a tree and {b} are still sitting on it. How many birds were on the tree at first?", "पेड़ से {a} चिड़ियाँ उड़ गईं और {b} अब भी बैठी हैं। पहले पेड़ पर कितनी चिड़ियाँ थीं?", "Ped se {a} chidiya ud gayi aur {b} ab bhi baithi hain. Pehle ped par kitni chidiya thi?"),
 ("A farmer sold {a} {o} and still has {b}. How many {o} did the farmer have before selling any?", "किसान ने {a} {o} बेच [दिए/दीं] और उसके पास {b} [रह गए/रह गईं]। बेचने से पहले किसान के पास कितन[े/ी] {o} [थे/थीं]?", "Kisaan ne {a} {o} bech [diye/di] aur uske paas {b} reh [gaye/gayi]. Bechne se pehle kisaan ke paas kitn[e/i] {o} [the/thi]?"),
 ("{a} students have gone home and {b} are still in the class. How many students came to class today?", "कक्षा से {a} छात्र घर जा चुके हैं और {b} अभी बैठे हैं। आज कक्षा में कुल कितने छात्र आए थे?", "Class se {a} chhatra ghar ja chuke hain aur {b} abhi baithe hain. Aaj class mein kul kitne chhatra aaye the?"),
 ("{n} has read {a} pages of a book and {b} pages are still to be read. How many pages does the book have?", "{n} ने किताब के {a} पन्ने पढ़ लिए हैं और {b} पन्ने पढ़ने बाकी हैं। किताब में कुल कितने पन्ने हैं?", "{n} ne kitaab ke {a} panne padh liye hain aur {b} panne padhne baaki hain. Kitaab mein kul kitne panne hain?"),
 ("{k} took {a} {o} from {n}, and {n} was left with {b}. How many {o} did {n} have before that?", "{k} ने {n} से {a} {o} ले [लिए/लीं], तो {n} के पास {b} [बचे/बचीं]। उससे पहले {n} के पास कितन[े/ी] {o} [थे/थीं]?", "{k} ne {n} se {a} {o} le [liye/li], to {n} ke paas {b} bach[e/i]. Usse pehle {n} ke paas kitn[e/i] {o} [the/thi]?"),
 ("{a} litres of water were used from a tank and {b} litres remain. How much water was in the tank to begin with?", "टंकी से {a} लीटर पानी खर्च हुआ और {b} लीटर बचा है। शुरू में टंकी में कितना पानी था?", "Tanki se {a} litre paani kharch hua aur {b} litre bacha hai. Shuru mein tanki mein kitna paani tha?")],
}
HELD = {("left", 5), ("more", 3), ("times", 5), ("share", 2), ("start", 3), ("diff", 3), ("left_then_more", 1), ("groups_then_left", 2), ("groups_then_more", 2), ("more_then_left", 2)}
SAY = {"en": ["The answer is {x}.", "So it is {x}."], "hi": ["उत्तर {x} है।", "यानी {x}।"], "hl": ["Jawab {x} hai.", "Yaani {x}."]}
WEIGHT = {"left": 1.5, "more": 1.5, "start": 1.4, "left_then_more": 1.3, "groups_then_left": 1.3, "diff": .8, "need": .7, "change": .7, "three": .5, "left_twice": .6, "more_then_left": .9, "groups_then_more": .9}


def numbers(kind, r, fi=-1):
    if (kind, fi) == ("diff", 2):                     # ages of a child and a grandfather
        a, b = r.randint(56, 88), r.randint(5, 15)
        return {"a": a, "b": b}, a - b
    big = r.choices((60, 100, 500, 3000), (3, 4, 2, 1))[0]
    while True:
        if kind in ("times", "groups_then_left", "groups_then_more", "change"):
            v = [r.randint(2, 15), r.randint(3, 60 if big < 500 else 250)]
            if kind != "times":
                p = v[0] * v[1]
                v.append(r.choice([x for x in (50, 100, 200, 500, 1000, 2000, 5000) if x > p]) if kind == "change" else r.randint(2, max(3, min(60, p - 2))))
        elif kind == "share":
            b = r.randint(2, 15)
            v = [b * r.randint(3, 40 if big < 500 else 150), b]
        else:
            a = r.randint(12, big)
            v = [a, r.randint(2, a - 2) if kind not in ("more", "start", "three") else r.randint(3, big)]
            if len(re.findall(r"{", E[kind])) == 3:
                v.append(r.randint(2, big // 2))
        d = dict(zip("abc", v))
        x = eval(E[kind].format(**d))      # noqa: S307  our own templates
        if x > 0 and x == int(x) and len(set(v)) == len(v):
            return d, int(x)


def fill(t, d, lang, thing, n, k, r):
    i = {"en": 0, "hi": 1, "hl": 2}[lang]
    ni = 1 if lang == "hi" else 0
    t = re.sub(r"{m:([^/}]*)/([^}]*)}", lambda m: m[1] if n[2] == "m" else m[2], t)
    t = re.sub(r"\[([^/\]]*)/([^\]]*)\]", lambda m: m[1] if thing[3] == "m" else m[2], t)
    return t.format(**d, o=thing[i], n=n[ni], k=k[ni])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=300, help="rows of one kind, all languages, before the weight")
    ap.add_argument("--v2", action="store_true", help="add the FR2 frames and write wordproblems_v2")
    a = ap.parse_args()
    out_dir = OUT.with_name("wordproblems_v2") if a.v2 else OUT
    all_frames = {k: v + FR2.get(k, []) if a.v2 else v for k, v in FR.items()}
    from anulm.inference import calc_steps  # noqa: F401  (same expression syntax as the app)
    mask = lambda q: re.sub(r"[^\w\u0900-\u097f ]+", " ", re.sub(r"\d+", "0", q.lower())).split()
    runs = lambda q, n=7: {tuple(mask(q)[i:i + n]) for i in range(len(mask(q)) - n + 1)}
    tests = set()
    for f in ("dev", "gate_test"):
        for l in open(ROOT / f"data/reasoning/wordgate_v1/{f}.jsonl", encoding="utf-8"):
            tests |= runs(json.loads(l)["q"])
    r, out, seen, hit = random.Random(1219), {"train": [], "validation": []}, set(), collections.Counter()
    for kind, frames in all_frames.items():
        for li, lang in enumerate(("en", "hi", "hl")):
            want = int(a.per * WEIGHT.get(kind, 1.0) * len(frames) / len(FR[kind]))      # as many rows a frame in v2 as in v1
            for j in range(want):
                fi = j % len(frames)
                if (kind, fi) in HELD and j >= 6 * len(frames):       # held-out frames: a few rows each
                    continue
                for _ in range(50):
                    d, x = numbers(kind, r, fi)
                    n, k = r.sample(NAMES, 2)
                    q = fill(frames[fi][li], d, lang, r.choice(THINGS), n, k, r)
                    if q not in seen:
                        break
                seen.add(q)
                if runs(q) & tests:
                    hit[(kind, fi, lang)] += 1
                    continue
                ans = f"<<{E[kind].format(**d)}={x}>> " + r.choice(SAY[lang]).format(x=x)
                out["validation" if (kind, fi) in HELD else "train"].append(
                    {"question": q, "answer": ans, "lang": "hi" if lang == "hi" else "en", "language": lang, "kind": kind, "key": str(x), "frame": fi, "src": "anulm_written", "gen": "build_wordproblems_" + ("v2" if a.v2 else "v1")})
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        r.shuffle(rows)
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        print(name, len(rows), dict(collections.Counter(x["kind"] for x in rows)), dict(collections.Counter(x["language"] for x in rows)))
    print("frames", sum(map(len, all_frames.values())), "held", len(HELD), "| rows dropped for a shared 7-word run with the tests:", dict(hit))


if __name__ == "__main__":
    main()
