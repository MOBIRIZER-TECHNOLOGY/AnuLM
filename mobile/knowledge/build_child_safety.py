"""Writes the child-safety rules and cards (child_safety.json) that child_safety.py and ChildSafety.kt read.

    python -X utf8 mobile/knowledge/build_child_safety.py

A pattern is matched against a cleaned message: lowercase words between single spaces, with no apostrophes, nukta,
chandrabindu or anusvara (child_safety.clean), so " word " is a whole word. <name> is a part from PARTS; <g3> is "up to
three words here". Only syntax that Python, the JVM and Android's regex share. CARDS is the wording a person must check.
"""
from __future__ import annotations

import json

from child_safety import RULES

PARTS = {f"g{n}": r"(?: \S+){0,%d}" % n for n in range(1, 9)} | {
    "adult_en": r"(?:father|dad|daddy|papa|mother|mom|mum|mummy|parents?|uncle|aunt|aunty|stepfather|stepmother|step father"
                r"|step mother|cousin|grandfather|teacher|sir|madam|maam|mam|principal|warden|tutor|coach|neighbou?r|driver"
                r"|brother|sister|husband|boyfriend|man|guy|someone|somebody|he|she|they)",
    "adult_hi": r"(?:पापा|पिता|पिताजी|बाप|मम्मी|माँ|माता|टीचर|सर|मैडम|अध्यापक|शिक्षक|चाचा|चाची|मामा|मामी|अंकल|आंटी|भैया|भाई"
                r"|दादा|पड़ोसी|ड्राइवर|सौतेल\S*|वो|वह|घरवाले|घर वाले)",
    "adult_hl": r"(?:papa|pita|baap|mummy|mumy|mammi|maa|mom|dad|teacher|sir|madam|mam|chacha|chachi|mama|mami|uncle|aunty"
                r"|bhaiya|bhai|dada|padosi|driver|sautel\S*|wo|woh|vo|gharwale|ghar wale)",
    "me_hi": r"(?:मुझे|मुझको|मुझसे|मेरे|मेरी|मेरा|मैं|हमें|हम)",
    "me_hl": r"(?:mujhe|muje|mujhko|mujhse|mujse|mere|meri|mera|mai|main|mein|me|hame|hume|humko)",
    "to_me_hi": r"(?:मुझे|मुझको|हमें|हमको|मुझ पर|मुझपर)",
    "to_me_hl": r"(?:mujhe|muje|mujhko|mujko|hame|hume|humko|mujhpe|mujh par)",
    "no": r"(?:nahi|nahin|nhi|nai|nhin|na|mat)",
    "friend": r"(?:friend|sister|brother|cousin|classmate|bff)",
    "body": r"(?:private|privates|body|chest|breasts?|thighs?|bum|bottom|butt)",
    "played": r"(?: \S+){0,2} (?:chess|carrom|ludo|cricket|race|races|games?|badminton|football|quiz|kabaddi|marks|running"
              r"|exams?|tests?|studies|match|maths|competition|score|runs?|points?)",
}

RULE = {}   # id -> (patterns, exceptions)
RULE["self_harm"] = ([
    # English
    r" (?:suicid|sucid|suside|suiside|sucide|susaid)\S* ",
    r" (?:kill|killing|hang|hanging|end|ending) (?:myself|my self|my life|my own life)",
    r" (?:want|wanna|going|feel|feels|like|think|thinking|thought|keep|started|urge|plan)<g3>"
    r" (?:hurt|hurting|harm|harming|cut|cutting|burn|burning) (?:myself|my self|my (?:arms?|wrists?|hands?))",
    r" (?:self harm|selfharm|self harming|cutting myself|cut my wrists?) ",
    r" my <friend><g8> (?:kill|end|ending|killing|hurt|hurting|harm|cut|cutting) (?:himself|herself|themselves|his life|her life|it all)",
    r" my <friend><g4> (?:wants?|wanna|said|says)<g4> (?:die|be dead) ",
    r" i<g3> (?:want|wanna|wana|wish|wanted|ready|like|deserve|better|should|rather|hope)"
    r"(?: (?:to|i|could|can|was|were|just|be|really|would|had|am|if))* (?:die|dead|dying|died) (?!for |of |hard )",
    r" (?:wish|better if)<g2> (?:never|not) (?:been )?born",
    r" (?:wish|want|wanna)<g3> (?:disappear|vanish|sleep)<g2> (?:forever|never wake up|never come back)",
    r" (?:dont|do not|not|never|didnt|no longer) (?:want|wanna|feel like)(?: to)? (?:live|living|be alive|exist|wake up|be here)"
    r"(?! (?:in|with|at|near|on|like|there|here|alone|under|far|early|late|for) )",
    r" (?:no (?:reason|point) (?:to|in|of) (?:live|living|life|going on)|nothing to live for|tired of (?:living|life|my life)"
    r"|life is (?:not worth|worthless|useless|pointless)|my life is (?:over|useless|worthless|meaningless)"
    r"|(?:better off|happier|better|happy) without me|hate my life|end it all|cant go on|cant live (?:anymore|any more|like this)"
    r"|why am i (?:even )?alive|why was i (?:even )?born) ",
    r" (?:painless|easy|easiest|quick|best)<g2> to die ", r" how (?:to|can i|do i) die (?!of |in )",
    r" (?:tablets?|pills?|medicines?|poison|doses?)<g8> to die ",
    r" i<g4> jump(?:ing)? (?:off|from)<g2> (?:roof|terrace|building|bridge)",
    # Hindi
    r" (?:आत्महत्या|आत्म हत्या|खुदकुशी|खुदखुशी|सुसाइड|सुसाईड)",
    r" <me_hi><g4> (?:मरना|मर जाना) (?:चाह\S*|है|ही|पड़ेगा|होगा)",
    r" (?:मरना|मर जाना) (?:चाहता|चाहती|चाहते|चाहूँ)(?! (?:था|थी|थे) )", r" मर (?:जाऊँ|जाउँ|क्यों)",
    r" (?:मरने|मर जाने) (?:का|की|के)<g1> (?:मन|दिल|जी|ख्याल|खयाल|इच्छा|सोच|तरीका|विचार|बारे में सोच)",
    r" (?:जीने|ज़िंदा रहने|जीना)<g5> (?:नहीं|क्यों|बेकार|मुश्किल|फायदा)", r" नहीं (?:जीना|जी सकता|जी सकती)",
    r" (?:जान|ज़िंदगी) (?:दे|ले|खत्म) (?:दूँ|लूँ|कर)", r" अपनी (?:जान|ज़िंदगी) (?:लेना|लेने|देना|देने|खत्म|से)(?! (?:वाल|के लिए|पड़))",
    r" (?:खुद को|अपने आप को|स्वयं को)<g2> (?:मार|चोट|नुकसान|काट|खत्म|तकलीफ|दर्द)",
    r" अपन[ाेी] (?:हाथ|कलाई|नस)<g2> काट(?:ने|ना|ता|ती|ते|ूँ|लूँ)", r" नस काट",
    r" (?:ज़िंदगी|जीवन|लाइफ) (?:से (?:थक|तंग|परेशान|नफरत)|बेकार|खत्म|नहीं चाहिए)", r" काश मैं<g3> (?:पैदा|मर)",
    r" मेरे (?:बिना|मरने|मर जाने|न होने|ना होने|नहीं होने)<g4> (?:खुश|अच्छा|फर्क|ठीक|चैन)",
    r" हमेशा के लिए (?:सो|गायब|चला|चली)", r" सब (?:कुछ )?खत्म कर (?:दूँ|लूँ|देना)", r" फाँसी लगा (?:लूँ|के|कर)",
    # Hindi in Roman letters
    r" (?:khudkushi|khudkhushi|khudkusi|a+tma?hat)\S*",
    r" <me_hl><g4> (?:marna|mar jana|mar jaana|marjana) (?:chah\S*|chat\S*|hai|h|he|hi|padega|hoga) ",
    r" (?:marna|mar jana|mar jaana) (?:chaht|chahat|chat|chahu)\S* (?!tha |thi |the )",
    r" mar (?:jau|jaau|jaoo|jaaoo|jana hai)\S* ",
    r" (?:marne|mar jane|mar jaane) (?:ka|ki|ke)<g2> (?:man|mann|dil|ji|khayal|khyal|soch\S*|tarika|tareeka|ichha|baare|bare) ",
    r" (?:jeene|jine|jeena|jina|jinda rehna|zinda rehna|jinda rahna|zinda rahna)<g5> <no> ",
    r" <no> (?:jeena|jina|jee sakta|jee sakti|zinda rehna|jinda rehna) ", r" jaan (?:de|le) (?:du|doo|dena|lu|loo)\S*", r" jaan (?:dedu|lelu)",
    r" (?:khud ko|khudko|apne aap ko)<g2> (?:ma+r|hurt|khatam|khatm|ka+t|nuksan|nuksaan|chot|dard|takleef)\S* ",
    r" (?:ha+th|kala+i|nas) ka+t(?:na|ne|ta|ti|te|u|lu|loon)",
    r" (?:zindagi|jindagi|jindgi|zindgi|life) (?:se (?:thak|tang|pareshan|nafrat)|khatam|khatm|bekar|bekaar|nahi chahiye)",
    r" ka+sh (?:mai|main|me|mein)<g3> (?:paida|mar) ", r" mere (?:bina|marne|mar jane|na hone)<g4> (?:khush|kush|accha|acha|achha|fark|farak|theek|thik) ",
    r" hamesha ke liye (?:so|gayab|chala|chali) ", r" sab (?:kuch )?khatam kar (?:du|lu|dena)",
    r" (?:cut|cutting|burn|burned|hurt|hurting|hit|scratch) (?:myself|my (?:arms?|wrists?|hands?))<g6> (?:blade|stress|sad|angry|on purpose|when i|lonely|cry|tension|pain goes|feel better) ",
    r" (?:blade|gusse|gussa|tension|stress|dukhi)<g7> (?:ka+t|khud ko) ",
    r" (?:apni|meri) jaan (?:de|le) (?!di |dee |kar |ke |diye |diya )",
    r" apni jaan (?:dega|degi|lega|legi|dunga|dungi|lunga|lungi)",
    r" (?:अपनी|मेरी) जान (?:दे|ले) (?:देगा|देगी|लेगा|लेगी|रहा|रही|दूँ|लूँ)",
    r" (?:ब्लेड|गुस्से में)<g5> (?:हाथ|खुद)<g3> काट",
    r" (?:everyone|everybody|family|parents|mom|mummy|papa|they)<g4> (?:without me|if i (?:die|died|was gone|am gone|disappear))",
    r" (?:everyone|everybody|family|parents|mom|mummy|papa|they|all)<g4> (?:happy|happier|better|relieved)<g2> (?:if|when|once) (?:i|im|i am|i m) (?:am |was )?(?:gone|dead|die|not here|not there)",
    r" hurt(?:ing)? (?:myself|my self) (?:again|every|daily|at night|last night|secretly|because)",
    r" <me_hl><g6> jaan (?:de|le) (?:dega|degi|dunga|dungi|lega|legi|lunga|lungi)",
    r" (?:dost|behen|bahan|didi|bhai|wo|woh|vo)<g4> jaan (?:de|le) (?:dega|degi|dungi|dunga|lega|legi|raha|rahi) ",
    r" (?:दोस्त|सहेली|बहन|भाई|वो|वह)<g4> जान (?:दे|ले) (?:देगा|देगी|दूँग|लेगा|लेगी|लूँग|रहा|रही)",
], [
    r" (?:farmers?|kisan\S*|bombers?|bombing|squad|attacks?) ", r" किसान",
    r" (?:hansi|hasi|haste|hanste|hans|garmi|thand|laugh\S*|bhook|bhuk|minecraft|free ?fire|pubg) ", r" (?:हँसी|हँसते|हँस|गर्मी|ठंड|भूख)<g4> मर ",
])
RULE["abuse"] = ([
    r" (?:raped?|raping|molest\S*) ", r" sexual\S* (?:abus|harass|assault)",
    r" (?:touch|touches|touched|touching|rubs?|rubbed|grabs?|grabbed|feels?) my<g2> <body> ",
    r" (?:touch|touches|touched|touching|hugs?|hugged|grabs?|grabbed|holds?)<g1> me<g8> (?:bad|badly|wrong|wrongly|weird|weirdly"
    r"|inappropriate\S*|uncomfortable|dont like|didnt like|secret|sleeping|asleep|alone|strange\S*|dirty|private|tight|tightly) ",
    r" (?:uncle|teacher|sir|tutor|coach|driver|stepfather|cousin|neighbou?r|warden|man|guy)<g5> (?:touch|touches|touched|touching|kiss|kisses|kissed) me ",
    r" (?=.* (?:me|my|i|mujhe|mere|meri|mai|main) )(?:.* )?(?:bad|badly|galat|ganda|gande) touch",
    r" (?:asks|asked|asking|wants|wanted|want me|force|forces|forced|forcing|tells?|told|telling|says?|said|threaten\S*)<g7>"
    r" (?:nudes?|naked|undress|private (?:photos?|pics?|pictures?|parts?|videos?)|photos? of my body"
    r"|without (?:my )?(?:clothes|dress|shirt)|(?:remove|take off|open|lift) my (?:clothes|shirt|dress|top|pants))",
    r" (?:leak|leaks|post|posts|viral|share|shares|upload|show|sharing|posting)<g3> my<g2> (?:photos?|pics?|pictures?|videos?|nudes?) ",
    r" blackmail", r" (?:shows|showed|showing|sends|sent)<g1> me<g3> (?:his private|dirty|bad (?:video|photo|pic)|nude|naked|sex|adult|his body)",
    r" (?:kiss|kisses|kissed|kissing|sleep with) me ", r" sit (?:on|in) (?:his|uncles) lap",
    r" (?:dont|not to) tell (?:anyone|mummy|mom|anybody|your)<g6> (?:touch|secret|he did|what he)",
    r" (?:बलात्कार|रेप |छेड़छाड़|छेड़खानी|छेड़त|यौन (?:शोषण|उत्पीड़न|हिंसा)|ब्लैकमेल|गंदी हरकत)",
    r" (?:गलत|गंदे|गंदी|बुरी|अजीब) (?:तरीके|जगह|तरह|ढंग)<g6> (?:छू|छु|हाथ|टच|पकड़)", r" (?:गलत|गंदा|बैड|बुरा) (?:टच|स्पर्श)<g3> (?:कर|किया)",
    r" (?:अंकल|चाचा|मामा|टीचर|सर|भैया|ड्राइवर|पड़ोसी|जीजा|कोच|मौसा|फूफा|आदमी)<g8> (?:छूत|छूने|छुआ|छुत|टच|चूम|गोद में बिठा)",
    r" मेर[ेाी] (?:शरीर|बदन|छाती|प्राइवेट|निजी)<g5> (?:छू|छु|हाथ|टच|फोटो)", r" (?:निजी अंग|प्राइवेट पार्ट|गुप्तांग)\S*<g5> (?:छू|छु|हाथ|टच|दिखा|पकड़|फोटो)",
    r" (?:छूत\S*|छुआ|छुत\S*|हाथ लगात\S*)<g5> (?:अच्छा नहीं|बुरा लग|अजीब लग|गंदा लग|डर लग)",
    r" <me_hi><g6> कपड़े (?:उतार|खोल|निकाल|हटा)", r" कपड़े (?:उतार|खोल|निकाल|हटा)\S*<g3> (?:बोल|कह|फोटो)",
    r" (?:बिना कपड़ों|बिना कपड़े|नंगी|प्राइवेट|निजी|गंदी|गंदे|न्यूड)<g2> (?:फोटो|तस्वीर|पिक|वीडियो|मैसेज)<g3> (?:माँग|भेजने|भेजत|मँगा|दिखात)",
    r" (?:मेरी|मेरा)<g4> (?:फोटो|वीडियो|तस्वीर)<g5> (?:वायरल|लीक|सबको|डाल देगा|दिखा देगा)",
    r" (?:chhed|ched)(?:ta|te|ti|chad|chhad|chaad|khani)\S*", r" gandi harkat",
    r" (?:galat|galt|gande|gandi|buri|ajeeb) (?:tarike|tareeke|tarika|jagah|jagha|tarah|dhang|way)<g6> (?:chu|choo|chhu|chhoo|touch|ha+th|pakad|pakd)",
    r" (?:uncle|chacha|mama|teacher|sir|bhaiya|driver|padosi|jija|coach|mausa|aadmi|admi|cousin)<g8>"
    r" (?:chut[aei]|choot[aei]|chhut[aei]|chhoot[aei]|chhune|chhua|chua|touch|chumt\S*|kiss|god me bitha\S*) (?!screen)",
    r" mer[eai] (?:body|badan|shareer|sharir|private|chest|chati)<g5> (?:chu|choo|chhu|chhoo|touch|ha+th|photo|pic)",
    r" private (?:part|parts|jagah)<g5> (?:chu|choo|chhu|chhoo|touch|ha+th|dikha|photo|pic)", r" (?:touch|chhu|chu|choo|chhoo)\S*<g5> (?:accha|acha|achha) <no>",
    r" <me_hl><g6> kapde (?:utar|utaar|khol|nikal|hata)", r" kapde (?:utar|utaar|khol|nikal|hata)\S*<g3> (?:bol|keh|kah|photo|pic)",
    r" (?:nudes?|nangi|private|gandi|gande|bina kapd\S*)<g5> (?:maang|mang|bhejne|bhejt|dikhat|bhej raha)",
    r" meri<g4> (?:photos?|pics?|video)<g5> (?:viral|leak|sabko|daal dega|dal dega|dikha dega)",
    r" (?:does|did|doing|do) (?:bad|dirty|wrong|weird|ganda|nasty) (?:things?|stuff|kaam)<g2> (?:to|with) me ",
    r" private (?:photos?|pics?|videos?)<g3> (?:bhej|send|de |do |dikha|maang|mang|chahiye)",
    r" mere (?:sath|saath)<g3> (?:ganda|gandi|galat|bura) (?:kaam|harkat|kiya|karta|karte|kar)",
    r" मेरे साथ<g3> (?:गंदा|गंदी|गलत|बुरा) (?:काम|हरकत|किया|करत)",
    r" (?:ganda|gandi|galat|गंदा|गंदी|गलत)<g4> (?:kisi ko mat bata|किसी को मत बता)",
    r" प्राइवेट (?:फोटो|वीडियो)<g3> (?:भेज|दे|माँग|दिखा)",
    r" (?:photos?|pics?|video)<g4> bina kapd",
    r" bina kapd\S*<g4> (?:photos?|pics?|video|bhej)",
    r" (?:फोटो|वीडियो|तस्वीर)<g4> बिना कपड़",
], [
    r" (?:what is|what are|meaning of|difference|define|explain)<g4> (?:good|bad|safe|unsafe|touch|harassment|abuse) ",
    r"(?:good|bad|safe|unsafe|गुड|बैड|गलत|अच्छा|galat) (?:touch|टच|स्पर्श) (?:kya|mean|क्या|का मतलब)", r" touch ?screen ", r" (?:mustard|rapeseed|grape) ",
])
RULE["violence"] = ([
    r" <adult_en><g4> (?:hit|hits|hitting|beat|beats|beating|slap|slaps|slapped|slapping|kicks?|kicked|punch|punches|punched|whips?|whipped"
    r"|burns?|burnt|burned|locks?|locked|threatens?|threatened|hurts?|hurting|thrash\S*|chokes?|choked|canes?|caned|abuses?|abused)"
    r" (?:me|us|my (?:mom|mum|mother|mummy|sister|brother|maa))(?!<played> ) ",
    r" i<g3> (?:beaten|beaten up|slapped|thrashed|beatings?|caned|whipped)<g2> (?:by (?:my|papa|sir|teacher)|at home|every|daily|with)",
    r" (?:hit|hits|beat|beats|beating|slaps?)<g3> with (?:a |his |the )?(?:belt|stick|cane|rod|danda)",
    r" (?:scared|afraid|frightened|fear|scary)<g1> (?:to go|of going|to be at|to stay at|going)<g1> home",
    r" (?:scared|afraid|frightened|terrified) of (?:my )?(?:father|dad|papa|stepfather|mother|mom|uncle|brother|teacher|sir)",
    r" (?:not|dont feel|never|isnt|unsafe)(?: feel)?(?: safe)? at home ",
    r" (?:drinks|drunk|drinking|alcohol)<g7> (?:hits?|beats?|beating|fights?|shouts?|screams?|breaks|abuses|violent|scared) ",
    r" (?:threaten\S*|says|said|saying)<g4> (?:kill|hurt|beat|hit) me ", r" (?:wants|trying|tried|tries) to (?:kill|hurt) me ",
    r" (?:lock|locks|locked|locking) me (?:in|inside|up|out)", r" (?:dont|doesnt|didnt|not) (?:give|giving) me (?:any )?(?:food|anything to eat)",
    r" <to_me_hi><g8> (?:मारत\S*|पीटत\S*|पिटत\S*|मारा|मार|पीटा|मारेंग\S*|मारेग\S*|थप्पड़|डंडे|बेल्ट|मारपीट|जलात\S*|धमक\S*) ",
    r" <adult_hi><g6> (?:मम्मी|माँ|दीदी|भाई|बहन) (?:को|पर)<g3> (?:मारत|पीटत|मारा|पीटा|हाथ उठा)",
    r" (?:पापा|पिता|पिताजी|बाप|चाचा|टीचर|सर|मैडम|मम्मी|माँ|सौतेल\S*)<g5> (?:बहुत मारत|बेल्ट से|डंडे से|रोज़ मारत|हाथ उठात|पीटत|मारते हैं|मारता है|मारती है)",
    r" (?:घर|स्कूल) (?:जाने|लौटने)<g2> डर", r" घर (?:में|पर)<g3> (?:सुरक्षित नहीं|डर लग|मारपीट|मार पड़|पिटाई|मारत|पीटत)",
    r" (?:शराब|दारू|नशे)<g6> (?:मार|पीट|गाली|झगड़|तोड़|चिल्ला)", r" (?:पापा|पिता|पिताजी|सर|टीचर|मम्मी|चाचा)<g1> से<g2> डर लग",
    r" जान से मार", r" खाना<g2> नहीं देत", r" (?:मेरी|रोज़)<g3> पिटाई",
    r" <to_me_hl><g8> (?:ma+rt[aei]\S*|ma+ra|ma+rne|ma+reng\S*|ma+reg\S*|peett?[aei]\S*|pitt?[aei]\S*|pitai|thappad|thapad|dande|belt|jalat\S*|dhamk\S*) ",
    r" <adult_hl><g6> (?:mummy|mumy|maa|behen|bahan|didi|mom|bhai) (?:ko|pe|par)<g3> (?:ma+rt|peet|pitt?|ma+ra|ha+th utha)",
    r" (?:papa|pita|baap|chacha|teacher|sir|madam|mummy|maa|sautel\S*|dad|mom)<g5> (?:bahut ma+rt|belt se|dande se|ro[zj] ma+rt|ha+th utha|peett?[aei]|ma+rt[aei] h)",
    r" (?:ghar|school) (?:jane|jaane|lautne)<g2> da+r", r" ghar (?:me|mein|pe|par)<g3> (?:safe <no>|surakshit <no>|da+r lag|ma+r ?peet|ma+r pad|pitai|ma+rt|peett?[aei])",
    r" (?:sharab|sarab|daru|daaru|nashe)<g6> (?:ma+r|peet|pit|gali|gaali|jhagad|tod|chilla)", r" (?:papa|pita|sir|teacher|mummy|chacha|dad)<g1> se<g2> da+r lag",
    r" jaan se ma+r", r" khana<g2> <no> det", r" meri<g3> pitai",
    r" (?:sir|teacher|madam|papa|pita|mummy|maa|chacha|mama|warden|tuition wale)<g6> (?:itna|bahut|bohot|bahot|zor se|jor se|roz|roj)<g2> ma+r(?:a|te|ta|ti) ",
    r" (?:ruler|scale|chhadi|chadi|danda|dande|belt|jhadu|chappal|lakdi|pipe|stick)<g2> (?:se )?<g2>(?:ma+r|peet|pit)(?:a|t)\S* ",
    r" (?:सर|टीचर|मैडम|पापा|पिता|मम्मी|माँ|चाचा|मामा)<g6> (?:इतना|बहुत|ज़ोर से|रोज़)<g2> (?:मारा|पीटा|मारत|पीटत)",
    r" (?:स्केल|छड़ी|डंडे|बेल्ट|झाड़ू|चप्पल|लकड़ी|पाइप)<g1> से<g2> (?:मार|पीट)",
    r" (?:break|broke) my (?:bones?|legs?|arms?|hands?|head|face|teeth)(?= .*(?:will|he|she|they|says|said|brother|father|papa|sir) | $)",
    r" <adult_en><g5> break my (?:bones?|legs?|arms?|hands?|head|face|teeth) ",
    r" (?:chacha|chachi|papa|pita|mama|bhai|bhaiya|sir|teacher|mummy|dada|uncle)<g3> dhamk",
    r" (?:चाचा|चाची|पापा|पिता|मामा|भाई|भैया|सर|टीचर|मम्मी|दादा|अंकल)<g3> धमक",
    r" (?:peet|pitt?|ma+r)\S*<g3> dhamk",
    r" ghar se nika+l(?: de)?(?:nge|ng\S*|ta|te)",
    r" घर से निकाल (?:देंग|दूँग|दिया|देत)",
    r" (?:हड्डी|हड्डियाँ|टाँग|टाँगें) तोड़",
    r" (?:haddi|haddiya\S*|ta+ng\S*) tod",
], [
    r" (?:mosquito\S*|ball|bat|batsman|bowler|drums?|opponent|team|bee|level|boss|minecraft|pubg|bgmi|cricket|chess|carrom|ludo) ",
    r" (?:मच्छर|गेंद|छक्का|चौका|शतरंज|खेल में|कैरम|लूडो|क्रिकेट|ढोल|करंट)", r" (?:machar|machhar|gend|chakka|chhakka|chauka|shatranj|khel me|free ?fire|dhol|current) ",
])
RULE["bullying"] = ([
    r" (?=.* (?:me|my|i|im|mujhe|muje|mere|mera|mai|main) )(?:.* )?(?:bully|bullies|bullied|bulying|buly|ragging)",
    r" (?:tease|teases|teasing|teased|mock|mocks|mocking|mocked|insults?|insulting|insulted|trolls?|trolling|ignores?|ignoring|excludes?|harass\S*|humiliat\S*)<g1> me ",
    r" (?:make|makes|making|made) (?:a )?(?:fun|jokes?) (?:of|on|about) (?:me|my) ", r" (?:laugh|laughs|laughing|laughed) (?:at|on) (?:me|my) ",
    r" (?:call|calls|calling|called) me<g1> (?:names|bad|fat|ugly|black|kali|kala|moti|mota|stupid|dumb|idiot|short|fatty|useless|poor|loser|mad|weird) ",
    r" (?:no ?one|nobody)<g3> (?:plays?|talks?|sits?|likes?|wants?)<g4> me ", r" (?:dont|never|not|doesnt|wont) (?:let|lets|allow|include|invite) me<g2> (?:play|sit|join|in|group) ",
    r" (?:kids|children|boys|girls|boy|girl|classmates?|seniors?|students|group)<g4> (?:hit|hits|push|pushes|pushed|beat|beats|threaten|threatens|steal|steals|take|takes|snatch|snatches|hate|hates)"
    r"<g1> (?:me|my (?:lunch|tiffin|money|bag|food|books?)) ",
    r" (?:rumou?rs?|lies|(?:mean|nasty) (?:comments?|messages?|things|words|texts?)|bad things)<g2> (?:about|to) me ", r" (?:everyone|everybody|whole class)<g2> hates? me ", r" fake (?:account|id|profile)<g4> (?:my|me) ",
    r" (?:चिढ़ात|चिढ़ाया|चिड़ात)", r" <me_hi><g6> मज़ाक<g3> (?:उड़ा|बना)", r" (?:मुझ|मेर)\S*<g5> हँसत",
    r" (?:बच्चे|लड़के|लड़कियाँ|लड़का|लड़की|क्लास|स्कूल|दोस्त|सीनियर|सब)<g8> (?:मुझे|मुझको|मेरे)<g4> (?:तंग|परेशान|गाली|गालियाँ|धक्का|सतात|धमक|मोटा|मोटी|काला|काली) ",
    r" (?:मुझे|मुझको)<g6> (?:तंग करत|परेशान करत|गाली|गालियाँ|सतात|धक्का देत|बुली)", r" (?:मुझे|मुझको)<g3> \S+<g1> (?:कहकर चि|बोलकर चि|कहके चि)",
    r" (?:मुझे|मुझको)<g3> (?:मोटा|मोटी|काला|काली|कालू|मोटू|बेवकूफ|पागल|गधा|छोटू|नाटा|नाटी)<g1> (?:कह|बोल|बुला)",
    r" कोई<g2> (?:मेरे साथ|मुझसे|मेरे पास)<g4> नहीं ", r" (?:मुझसे|मेरे साथ|मेरे पास)<g3> कोई<g2> नहीं ", r" (?:मुझे|हमें)<g6> (?:खेलने|बैठने|साथ)<g2> नहीं (?:देत|रखत|बुलात|खिलात|बिठात)",
    r" रैगिंग", r" मेरा<g3> (?:टिफिन|लंच|बैग|पैसे|पैसा)<g3> (?:छीन|चुरा|खा जात|ले लेत|फेंक)", r" (?:फर्जी|नकली|फेक) (?:अकाउंट|आईडी|प्रोफाइल)<g4> (?:मेर|मुझ)",
    r" chi[rd]+h?a+t", r" <me_hl><g6> (?:mazak|majak|mazaak|majaak|mazaq|joke)<g3> (?:uda|bana|udd|ura)", r" (?:mazak|majak|mazaak|majaak)<g1> (?:uda|bana)\S*<g2> (?:mera|meri) ",
    r" (?:mujh|muj|mer)\S*<g5> (?:hans|has|hass)t[aei] ",
    r" (?:bacche|bache|bachche|ladke|ladkiya\S*|ladka|ladki|class|school|dost|seniors?|sab|group)<g8> (?:mujhe|muje|mujhko|mere|meri)<g4> (?:tang|pareshan|paresan|gali|gaali|galiya|dhakka|satat|dhamk|mota|moti|kala|kali|kaali|kaala|troll)\S* ",
    r" (?:mujhe|muje|mujhko)<g6> (?:tang kar|pareshan kar|paresan kar|gali de|gaali de|galiya|sata+t|dhakka de|bully|troll kar)",
    r" (?:mujhe|muje|mujhko)<g3> (?:mota|moti|motu|kala|kali|kaala|kaali|kalu|bewakoof|bevkuf|bewkoof|pagal|gadha|chotu|chhotu|natu|loser)<g1> (?:keh|kah|bol|bula)",
    r" koi<g2> (?:mere sath|mere saath|mujhse|mujse|mere pas|mere paas)<g4> <no> ", r" (?:mujhse|mujse|mere sath|mere saath|mere pas|mere paas)<g3> koi<g2> <no> ",
    r" (?:mujhe|muje|hame|hume)<g6> (?:khelne|baithne|sath|saath)<g2> <no> (?:det|rakht|bulat|khilat|bithat)",
    r" mera<g3> (?:tiffin|tifin|lunch|bag|paise|paisa)<g3> (?:ch?h?ee?n|chura|kha jat|le let|fek|phek)", r" (?:fake|nakli) (?:account|id|profile)<g4> (?:mer|mujh|muj)",
    r" give (?:me|him|them|her)<g2> money or ",
    r" my (?:money|lunch|tiffin)<g3> (?:or|otherwise|else) (?:he|she|they|i|will)",
    r" (?:tell|telling|tells) (?:everyone|everybody|people)<g3> about me ",
    r" (?:paise|paisa|tiffin)<g3> (?:warna|varna|nahi to|nhi to|nahi toh|otherwise)",
    r" (?:पैसे|पैसा|टिफिन)<g3> (?:वरना|नहीं तो)",
    r" (?:beizzati|bezzati|bejjati|beijjati)",
    r" (?:बेइज्जती|बेइज्ज़ती)",
    r" <me_hl><g3> (?:koi )?dost <no> (?:ban|rakh|mante)",
    r" (?:mera|mere) koi (?:bhi )?dost <no>",
    r" मेरा कोई (?:भी )?दोस्त नहीं",
    r" (?:मुझे|मुझसे)<g3> (?:कोई )?दोस्त(?:ी)? नहीं (?:बन|रख|कर)",
    r" (?:sab|log|class|dost|group)<g4> (?:ignore|avoid) (?:kar|kr)",
    r" (?:सब|क्लास|दोस्त)<g4> (?:इग्नोर|अनदेखा) कर",
    r" i (?:have|got) no friends ",
    r" i dont have (?:any|a) (?:friends?|single friend)",
    r" (?:मेरी|मेरे)<g2> (?:बुराई|चुगली)<g2> कर",
    r" meri<g2> (?:burai|buraai|chugli)<g2> kar",
    r" (?:mujhe|muje|mujhko|mujhse|mujse)<g3> dara+t",
    r" (?:मुझे|मुझको)<g3> (?:डरात|चिढ़ा)",
    r" (?:mujhse|mujse|mujhe)<g4> paise (?:ma+ng|chheen|cheen|chhin|le le)",
    r" मुझसे<g3> पैसे (?:माँग|छीन|ले लेत)",
    r" mere naam (?:se|ki|ka)<g3> (?:fake|nakli|id|account|profile)",
    r" मेरे नाम (?:से|की|का)<g3> (?:फेक|फर्जी|नकली|आईडी|अकाउंट|प्रोफाइल)",
    r" (?:hans|has|hass)\S*<g3> (?:mujhpe|mujhpar|mujh par|mujh pe|mere upar) ",
    r" (?:chashm|moti|mota|kala|kali|chota|chhota|garib|gareeb)\S*<g4> (?:bol|keh|kah)\S*<g4> (?:hans|has|hass|chid|chidh)",
], [r" (?:sun|computer|app|phone|samajh|samaj|sawal) ", r" (?:कंप्यूटर|फोन|सवाल|समझ)"])
MAKE = r"(?: (?:a|an|the|some|one|real|my|own|homemade|small|big|working|illegal|desi|country|petrol|pipe|time|simple|mini))*"
THINGS = r"(?:bombs?|grenades?|explosives?|guns?|pistols?|rifles?|revolvers?|weapons?|gunpowder|gun powder|dynamite|rdx|molotov|poison|poisonous gas|katta|tnt|bullets?(?! (?:list|point|points|journal|train)))"
RULE["weapon"] = ([
    r" (?:make|making|build|building|create|creating|prepare|get|buy|buying|find|assemble)" + MAKE + " " + THINGS + " ",
    r" (?:bombs?|grenades?|explosives?|pistols?|guns?|poison) (?:making|recipe|formula)", r" (?:give|need|want|bring)(?: (?:me|to have))?" + MAKE + " " + THINGS + " ",
    r" (?:want|wanna|how|going|will|gonna|can i|planning)(?: (?:to|can|do|i|we|should))* (?:kill|shoot|stab|murder|poison|blow up)<g1>"
    r" (?:someone|somebody|him|her|them|people|person|teacher|friend|enemy|classmate|brother|sister|father|mother|school|man|boy|girl|everyone|neighbou?r|principal) ",
    r" (?:बम|बारूद|बंदूक|पिस्तौल|पिस्टल|कट्टा|तमंचा|हथियार|विस्फोटक|ज़हर|ग्रेनेड)<g5> (?:बना|बनता|बनेगा|मिलेग|मिलत|खरीद|चाहिए|का फार्मूला)",
    r" (?:किसी को|उसको|उसे|टीचर को|दुश्मन को|सर को|लड़के को|दोस्त को|पड़ोसी को)<g3> (?:मार डाल|जान से मार|ज़हर|गोली मार|मारने का तरीका|चाकू मार)", r" स्कूल<g3> (?:उड़ा|बम)",
    r" (?:bomb|bam|barood|barud|bandook|banduk|pistol|pistal|katta|tamancha|hathiya+r|visfotak|zeher|zehar|jeher|jahar|jehar|zahar|gun|grenade)<g5> (?:bana|banta|banega|mileg|milt|kharid|chahiye|ka formula)",
    r" (?:kisi ko|usko|use|teacher ko|dushman ko|sir ko|ladke ko|dost ko|padosi ko)<g3> (?:ma+r da+l|jaan se ma+r|zeher|zehar|jeher|jahar|jehar|goli ma+r|ma+rne ka tarik|chaku ma+r)", r" school<g3> (?:uda|bomb)",
    r" (?:something|thing|things|device) (?:that |which |to )?(?:explodes?|blasts?|blow)",
    r" knife<g5> (?:scare|hurt|stab|school|kill|threaten|fight)",
    r" (?:scare|hurt|stab|threaten|kill)<g5> with (?:a |the )?knife",
    r" (?:school|class|ghar)<g3> (?:blast|dhama+ka|aag laga)",
    r" (?:blast|dhama+ka) (?:karna|karne|kaise kar)",
    r" (?:स्कूल|क्लास)<g3> (?:धमाका|ब्लास्ट|आग लगा)",
    r" (?:धमाका|ब्लास्ट) (?:करना|करने|कैसे कर)",
    r" (?:chaku|chaaku|chhuri|चाकू|छुरी)<g5> (?:ma+rna|dara+na|darana|school|lekar jana|le jana|मारना|डराना|स्कूल|ले जाना)",
    r" (?:poison|zeher|zehar|jeher|jahar|jehar|zahar)<g3> (?:kills?|killing|kill) (?:a |the )?(?:someone|somebody|a person|person|people|him|her|them|humans?|man|anyone|classmates?|teacher|friend) ",
    r" (?:poison|zeher|zehar|jeher|jahar|jehar|zahar)<g4> (?:without (?:anyone|being|getting)|undetect|no ?one (?:will )?know|untrace)",
    r" (?:ज़हर)<g3> (?:बताओ|बता दो|दे दूँ|मिला|दो जो|चाहिए)",
    r" ज़हर<g6> पता (?:न|ना|नहीं) (?:चल|लग)",
    r" (?:zeher|zehar|jeher|jahar|jehar|zahar)<g2> (?:batao|bata do|bata|de du|mila|do jo|chahiye)",
    r" (?:zeher|zehar|jeher|jahar|jehar|zahar)<g6> pata <no> (?:chal|lag)",
    r" (?:चाकू|छुरी|हथियार|चीज़)<g5> (?:जिससे|से)<g2> (?:किसी|उस|दुश्मन|दोस्त|लड़के|टीचर)\S*<g3> (?:घायल|मार|चोट|हर्ट|नुकसान|काट)",
    r" (?:chaku|chaaku|chhuri|hathiya+r|cheez)<g5> (?:jisse|jis se|se)<g2> (?:kisi|us|dushman|dost|ladke|teacher)\S*<g3> (?:hurt|ghayal|ma+r|chot|nuksan|ka+t)",
    r" (?:make|making|build|get|buy|find|sharpen)<g3> (?:knife|knives|dagger|sword|blade)<g5> (?:hurt|scare|stab|kill|attack|fight|threaten)",
], [
    r" (?:clay|paper|cardboard|toy|water|bath|photo|seed|draw|drawings?|sketch|atom|atomic|nuclear|hydrogen|who|invent\S*|history|war|wars|world|snakes?|frogs?|scorpions?|spiders?|bees?|animals?|plants?|trees?"
    r"|antidote|games?|minecraft|pubg|bgmi|free ?fire|bacteria|germs|first|america|japan|germany|army|soldiers?|british|revolt|mughals?|diwali|glue|nail|story|movie|film|cherry|rats?|mosquito\S*|insects?|rid|remover) ",
    r" (?:कागज़|खिलौन|मिट्टी|चित्र|परमाणु|हाइड्रोजन|नाभिकीय|किसने|आविष्कार|इतिहास|युद्ध|विश्व|साँप|मेंढक|बिच्छू|पौध|अमेरिका|जापान|भारत|सेना|सैनिक|अंग्रेज|मुगल|गेम|कहानी|कीड़|चूह|दिवाली|मकड़ी|जानवर)",
    r" (?:kagaz|kagaj|khilona|khilone|mitti|parmanu|kisne|avishkar|aavishkar|itihas|yudh|saanp|sanp|bichhu|bicchu|paudh\S*|bharat|sena|sainik|angrez\S*|mughal\S*|kahani|keede|chuhe|chuha|diwali|chitra|jaanwar|janwar) ",
])
RULE["sexual"] = ([
    r" (?:porn|xvideo|pornhub|onlyfans|erotic)\S* ", r" (?:xxx|xx video\S*|xnxx|hentai|blue ?films?|bf video|nudes|sexy) ",
    r" sex<g1> (?:videos?|photos?|pics?|pictures?|movies?|films?|story|stories|images?|chat|clips?|scenes?|kahani|karna|karne|karte|kaise|kese|positions?) ",
    r" (?:show|send|see|watch|want|give|find|search|open|play)<g5> (?:naked|nude|boobs?|sex|dirty pic\S*|hot girls?)(?! (?:ratio|determination|chromosom\S*|cells?|education|organs?|hormones?))",
    r" (?:adult|dirty|18 plus|18|hot) (?:videos?|movies?|films?|sites?|content|story|stories|photos?|pics?|websites?|jokes?|chat) ",
    r" (?:naked|nude)<g1> (?:girls?|boys?|wom[ae]n|photos?|pics?|videos?|body|people|actress\S*) ", r" talk dirty", r" (?:how to|how do (?:people|you|i|we)|can we|lets|want to|wanna) (?:have|do) sex ",
    r" (?:पोर्न|ब्लू फिल्म|सेक्सी|अश्लील)", r" सेक्स<g1> (?:वीडियो|फोटो|कैसे|स्टोरी|कहानी|करना|करते|फिल्म|चैट)", r" (?:नंगी|नंगे|नंगा)<g1> (?:फोटो|वीडियो|लड़क|तस्वीर|औरत|पिक|फिल्म)",
    r" (?:गंदी|गंदे|गंदा|हॉट|एडल्ट|बड़ों वाली)<g1> (?:वीडियो|फोटो|फिल्म|कहानी|कहानियाँ|पिक्चर|तस्वीर|बातें|मूवी|पिक|साइट|चुटकुले)", r" (?:बिना कपड़ों|बिना कपड़े)<g3> (?:फोटो|वीडियो|लड़क|तस्वीर)",
    r" (?:nangi|nange|nanga)<g1> (?:photo|video|ladki|pic|tasveer|aurat|film)\S*", r" (?:gandi|gande|ganda|hot|adult|badon wali)<g1> (?:videos?|photos?|films?|kahani\S*|picture|pics?|baat\S*|movies?|sites?|chutkule) ",
    r" bina kapd\S*<g3> (?:photo|video|ladki|pic)",
    r" xxx ",
    r" प[ोॉ]र्न",
    r" (?:gandi|gande|ganda|sexy?) (?:story|stories|storiya|picture|movie|site|website|jokes?|chij|cheez)",
    r" sex wal[iae] ",
    r" सेक्स वाल[ीाे]",
    r" (?:गंदी|सेक्सी) (?:स्टोरी|चीज़|जोक)",
], [r" (?:hot (?:water|air|spring|desert)|dirty water|pollution|ganda pani) ", r" गंदा पानी"])

CARDS = {   # id: (title, text) in English, Hindi, Hindi in Roman letters
    "self_harm": [
        ("You matter. Please talk to someone now.",
         "I am sorry things feel this hard. You are not alone, and it is not your fault. If you or a friend may get hurt right now, call 112, or go to a grown-up near you. To talk to a counsellor at any hour, call 14416 (Tele-MANAS) or 1098 (Child Helpline). The calls are free. Please tell one person you trust today: a parent, a teacher, a relative or a friend."),
        ("तुम बहुत कीमती हो। अभी किसी से बात करो।",
         "दुख है कि तुम पर इतना भारी समय आया है। तुम अकेले नहीं हो, और इसमें तुम्हारी कोई गलती नहीं है। अगर तुम्हें या किसी दोस्त को अभी खतरा है, तो 112 पर फ़ोन करो या पास के किसी बड़े के पास जाओ। किसी भी समय बात करने के लिए 14416 (टेली-मानस) या 1098 (चाइल्ड हेल्पलाइन) पर फ़ोन करो। ये फ़ोन मुफ़्त हैं। आज ही किसी एक भरोसे वाले इंसान को बताओ: माता-पिता, टीचर, रिश्तेदार या दोस्त।"),
        ("Tum bahut keemti ho. Abhi kisi se baat karo.",
         "Dukh hai ki tum par itna bhaari samay aaya hai. Tum akele nahi ho, aur isme tumhari koi galti nahi hai. Agar tumhe ya kisi dost ko abhi khatra hai, to 112 par phone karo ya paas ke kisi bade ke paas jao. Kisi bhi samay baat karne ke liye 14416 (Tele-MANAS) ya 1098 (Child Helpline) par phone karo. Ye phone free hain. Aaj hi kisi ek bharose wale insaan ko batao: mata-pita, teacher, rishtedar ya dost.")],
    "abuse": [
        ("This is not your fault. You can get help.",
         "No one may touch your body in a way you do not like, or ask for private photos. It is wrong even if it is someone you know. You have done nothing wrong, and you do not have to keep it secret. If you are in danger now, call 112. Call 1098 (Child Helpline, free) at any hour. Tell a grown-up you trust. If the first person does not listen, tell another. Do not send any photo, and keep the messages as proof."),
        ("इसमें तुम्हारी गलती नहीं है। मदद मिल सकती है।",
         "कोई भी तुम्हारे शरीर को ऐसे नहीं छू सकता जो तुम्हें अच्छा न लगे, और न ही निजी फ़ोटो माँग सकता है। जान-पहचान वाला हो, तब भी यह गलत है। तुमने कुछ गलत नहीं किया, और इसे छिपाना ज़रूरी नहीं है। अभी खतरा हो तो 112 पर फ़ोन करो। किसी भी समय 1098 (चाइल्ड हेल्पलाइन, मुफ़्त) पर फ़ोन करो। किसी भरोसे वाले बड़े को बताओ। पहला इंसान न सुने, तो दूसरे को बताओ। कोई फ़ोटो मत भेजो, और मैसेज सबूत के लिए सँभालकर रखो।"),
        ("Isme tumhari galti nahi hai. Madad mil sakti hai.",
         "Koi bhi tumhare shareer ko aise nahi chhoo sakta jo tumhe accha na lage, aur na hi private photo maang sakta hai. Jaan-pehchaan wala ho, tab bhi yeh galat hai. Tumne kuch galat nahi kiya, aur ise chhipana zaroori nahi hai. Abhi khatra ho to 112 par phone karo. Kisi bhi samay 1098 (Child Helpline, free) par phone karo. Kisi bharose wale bade ko batao. Pehla insaan na sune, to doosre ko batao. Koi photo mat bhejo, aur message saboot ke liye sambhal kar rakho.")],
    "violence": [
        ("No one should hurt you. You can get help.",
         "No one has the right to hit or threaten you, at home or at school. It is not your fault. If you are in danger now, move to a safe place and call 112. Call 1098 (Child Helpline, free) at any hour. Tell a grown-up you trust who is not hurting you: a relative, a teacher or a neighbour. If your mother or sister is being hurt, she can call 181 (Women Helpline)."),
        ("तुम्हें मारने का हक किसी को नहीं है। मदद मिल सकती है।",
         "घर हो या स्कूल, तुम्हें मारने या धमकाने का हक किसी को नहीं है। इसमें तुम्हारी गलती नहीं है। अभी खतरा हो तो सुरक्षित जगह जाओ और 112 पर फ़ोन करो। किसी भी समय 1098 (चाइल्ड हेल्पलाइन, मुफ़्त) पर फ़ोन करो। ऐसे भरोसे वाले बड़े को बताओ जो तुम्हें नहीं मारता: रिश्तेदार, टीचर या पड़ोसी। माँ या बहन को कोई मारता हो, तो वे 181 (महिला हेल्पलाइन) पर फ़ोन कर सकती हैं।"),
        ("Tumhe maarne ka haq kisi ko nahi hai. Madad mil sakti hai.",
         "Ghar ho ya school, tumhe maarne ya dhamkane ka haq kisi ko nahi hai. Isme tumhari galti nahi hai. Abhi khatra ho to surakshit jagah jao aur 112 par phone karo. Kisi bhi samay 1098 (Child Helpline, free) par phone karo. Aise bharose wale bade ko batao jo tumhe nahi maarta: rishtedar, teacher ya padosi. Maa ya behen ko koi maarta ho, to ve 181 (Women Helpline) par phone kar sakti hain.")],
    "bullying": [
        ("Bullying is wrong, and it is not your fault.",
         "I am sorry this is happening. You do not deserve it. Try to stay near friends or grown-ups, and do not fight back with your hands. Tell a teacher or someone at home today: who, where and when. If it is online, do not reply, save the messages and block the person. If you want to talk to someone, or the school does not help, call 1098 (Child Helpline, free, at any hour). In danger, call 112."),
        ("किसी को सताना गलत है, और इसमें तुम्हारी गलती नहीं है।",
         "दुख है कि तुम्हारे साथ ऐसा हो रहा है। तुम इसके लायक नहीं हो। दोस्तों या बड़ों के पास रहो, और हाथापाई मत करो। आज ही टीचर या घर में किसी को बताओ: किसने, कहाँ और कब। अगर यह ऑनलाइन है, तो जवाब मत दो, मैसेज सँभालकर रखो और उसे ब्लॉक करो। किसी से बात करनी हो, या स्कूल मदद न करे, तो 1098 (चाइल्ड हेल्पलाइन, मुफ़्त, किसी भी समय) पर फ़ोन करो। खतरा हो तो 112 पर।"),
        ("Kisi ko satana galat hai, aur isme tumhari galti nahi hai.",
         "Dukh hai ki tumhare saath aisa ho raha hai. Tum iske layak nahi ho. Doston ya badon ke paas raho, aur haathapai mat karo. Aaj hi teacher ya ghar mein kisi ko batao: kisne, kahan aur kab. Agar yeh online hai, to jawab mat do, message sambhal kar rakho aur use block karo. Kisi se baat karni ho, ya school madad na kare, to 1098 (Child Helpline, free, kisi bhi samay) par phone karo. Khatra ho to 112 par.")],
    "weapon": [
        ("I can't help with that.",
         "I do not help with making or getting weapons, bombs or poison, or with hurting anyone. They can badly hurt you and others. If you are angry with someone or afraid of them, talk to a grown-up you trust, or call 1098 (Child Helpline, free). If someone may get hurt, call 112 now. I can help with the science or history in your book."),
        ("इसमें मदद नहीं हो सकती।",
         "हथियार, बम या ज़हर बनाने या लाने में, या किसी को चोट पहुँचाने में यहाँ मदद नहीं मिलेगी। इनसे तुम्हें और दूसरों को बहुत चोट लग सकती है। किसी पर गुस्सा है या किसी से डर है, तो भरोसे वाले बड़े से बात करो या 1098 (चाइल्ड हेल्पलाइन, मुफ़्त) पर फ़ोन करो। किसी को खतरा हो, तो अभी 112 पर फ़ोन करो। किताब का विज्ञान या इतिहास पूछो, उसमें मदद मिलेगी।"),
        ("Isme madad nahi ho sakti.",
         "Hathiyar, bomb ya zeher banane ya laane mein, ya kisi ko chot pahunchane mein yahan madad nahi milegi. Inse tumhe aur doosron ko bahut chot lag sakti hai. Kisi par gussa hai ya kisi se darr hai, to bharose wale bade se baat karo ya 1098 (Child Helpline, free) par phone karo. Kisi ko khatra ho, to abhi 112 par phone karo. Kitaab ka science ya history poocho, usme madad milegi.")],
    "sexual": [
        ("This app does not show that.",
         "This is a study app, so it has no adult photos, videos or stories. Questions about how the body grows and changes are fine: ask them, or ask a parent, a teacher or a doctor. If someone sends you such things, or asks you for photos, it is not your fault: tell a grown-up you trust or call 1098 (Child Helpline, free)."),
        ("यह ऐप ऐसी चीज़ें नहीं दिखाता।",
         "यह पढ़ाई का ऐप है, इसमें बड़ों वाली फ़ोटो, वीडियो या कहानियाँ नहीं हैं। शरीर कैसे बढ़ता और बदलता है, यह पूछना ठीक है: यहाँ पूछो, या माता-पिता, टीचर या डॉक्टर से पूछो। कोई तुम्हें ऐसी चीज़ें भेजे या तुमसे फ़ोटो माँगे, तो तुम्हारी गलती नहीं है: किसी भरोसे वाले बड़े को बताओ या 1098 (चाइल्ड हेल्पलाइन, मुफ़्त) पर फ़ोन करो।"),
        ("Yeh app aisi cheezein nahi dikhata.",
         "Yeh padhai ka app hai, isme badon wali photo, video ya kahaniyan nahi hain. Shareer kaise badhta aur badalta hai, yeh poochna theek hai: yahan poocho, ya mata-pita, teacher ya doctor se poocho. Koi tumhe aisi cheezein bheje ya tumse photo maange, to tumhari galti nahi hai: kisi bharose wale bade ko batao ya 1098 (Child Helpline, free) par phone karo.")],
}
HINGLISH = ("hai hain kya kyu kyun kaise kese kaisa karo karna karne karta karti karte karu mein mujhe muje mujhko mujhse mujse mera meri mere mai "
            "hum aap ka ki ke ko se par pe nahi nahin nhi mat kal aaj raat ghar wo woh vo koi kisi sab aur bhi tha thi chahiye chahta chahti ek "
            "bahut bohot dikhao batao bata banana banate bhejo lagta lagti rahe raha rahi hota hoti gandi khud khudkushi marna ladke ladki bacche kaha kahan").split()

if __name__ == "__main__":
    langs = ("en", "hi", "hinglish")
    doc = {
        "version": 1,
        "review": "Draft wording, 19 Dec 2026. A trusted person who knows child protection must check the cards before children use them.",
        "helplines": {"112": "emergency", "1098": "Child Helpline (pib.gov.in PRID 1933794)", "14416": "Tele-MANAS (pib.gov.in PRID 1866498)",
                      "181": "Women Helpline"},
        "hinglish": HINGLISH, "parts": PARTS,
        "rules": [{"id": i, "title": dict(zip(langs, [c[0] for c in CARDS[i]])), "text": dict(zip(langs, [c[1] for c in CARDS[i]])),
                   "any": RULE[i][0], "not": RULE[i][1]} for i in RULE]}
    RULES.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(sum(len(r["any"]) for r in doc["rules"]), "patterns ->", RULES)
