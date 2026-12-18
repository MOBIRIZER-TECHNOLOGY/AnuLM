"""Builds edtech/syllabus/classes.json: classes 1-12, CBSE and Bihar Board (BSEB), subjects, chapters and
topics, in English and Hindi, for the app's class picker and for experiments/tutor/map_chunks_to_class.py.

Run (repo root):  $P -X utf8 experiments/tutor/build_syllabus.py        (writes edtech/syllabus/classes.json)
                  $P -X utf8 experiments/tutor/build_syllabus.py --check (rebuild in memory, fail if the file differs)

Where the topics come from: written by the AnuLM team from general knowledge of what each class studies
(CBSE/NCERT outline, 2024-25 rationalised syllabus where we know it). Chapter and topic names are OUR OWN
short wording of the subject matter: no NCERT, Bihar Board or UP Board text is copied, and the chapter
grouping is ours, not a book's table of contents (books are all rights reserved: edtech/licences.json).
Nothing was downloaded to build this; no model wrote it. Anything we are not sure of is said in a
"notes" field, never guessed silently.

The table below is a tiny text format, one block per (class, subject):
    # Chapter in English | अध्याय हिंदी में
    Topic in English | विषय हिंदी में | english keyword, another | हिंदी शब्द, दूसरा
Keywords are what map_chunks_to_class.py looks for in a passage (English: case-insensitive, word start;
Hindi: word start). If a topic has no English keywords, its English name is used.

Bihar Board: BSEB sets the Class 10 (matric) and Class 12 (intermediate) exams; Classes 1-8 in Bihar
government schools use SCERT Bihar books. Each bseb-N subject below copies the cbse-N topics and says in
"bseb" how far that holds: "same" (BSEB uses NCERT-based books for it), "close" (own books, same subject
matter, chapter order and some chapters differ) or "unsure" (we do not know well enough; verify).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "edtech" / "syllabus" / "classes.json"
VERSION = 1

SUBJECTS = {  # app subject key -> (code, English title, Hindi title). Keys match SubjectStyle in Catalog.kt
    "maths": ("mat", "Maths", "गणित"),             # where one exists ("social", not "social_science").
    "science": ("sci", "Science", "विज्ञान"),
    "social": ("sst", "Social Science", "सामाजिक विज्ञान"),
    "evs": ("evs", "Environmental Studies (EVS)", "पर्यावरण अध्ययन"),
    "english": ("eng", "English", "अंग्रेज़ी"),
    "hindi": ("hin", "Hindi", "हिंदी"),
    "physics": ("phy", "Physics", "भौतिकी"),
    "chemistry": ("che", "Chemistry", "रसायन विज्ञान"),
    "biology": ("bio", "Biology", "जीव विज्ञान"),
}
# Which subject tag of data/edtech/open/chunks.jsonl can serve each app subject.
CHUNK_SUBJECTS = {
    "maths": ["maths"], "science": ["science"], "social": ["social_science"], "evs": ["science", "social_science"],
    "english": ["english"], "hindi": ["hindi"], "physics": ["science"], "chemistry": ["science"], "biology": ["science"],
}

SYL: dict[tuple[int, str], str] = {}

# =========================================================================================== Classes 1-2
SYL[1, "maths"] = """
# Numbers up to 100 | 100 तक की संख्याएँ
Counting things | चीज़ें गिनना | counting | गिनती, गिनना
Numbers 1 to 20 | 1 से 20 तक की संख्याएँ | numeral, natural number | संख्या, अंक
Numbers up to 100: tens and ones | 100 तक की संख्याएँ: दहाई और इकाई | tens, place value | दहाई, इकाई
Before, after and between | पहले, बाद में और बीच में | predecessor, successor | पहले आने वाली, बाद आने वाली
More and less | ज़्यादा और कम | greater than, less than | बड़ा, छोटा, तुलना
# Adding and taking away | जोड़ना और घटाना
Adding up to 20 | 20 तक जोड़ | addition, sum | जोड़, योग
Taking away up to 20 | 20 तक घटाना | subtraction, difference | घटाना, घटाव, अंतर
# Shapes and space | आकृतियाँ और जगह
Shapes around us | हमारे आसपास की आकृतियाँ | circle, triangle, rectangle, square (geometry) | वृत्त, त्रिभुज, आयत, आकृति
Top, bottom, inside, outside | ऊपर, नीचे, अंदर, बाहर | position, spatial | स्थिति
# Measuring, money and time | नापना, पैसे और समय
Long and short, heavy and light | लंबा-छोटा, भारी-हल्का | length, weight | लंबाई, भार
Coins and notes | सिक्के और नोट | coin, banknote, rupee | सिक्का, रुपया, नोट
Days of the week | सप्ताह के दिन | week, weekday | सप्ताह, दिन
Patterns | पैटर्न | pattern | पैटर्न, प्रतिरूप
"""
SYL[1, "english"] = """
# Listening and speaking | सुनना और बोलना
Greetings and saying your name | अभिवादन और अपना नाम बताना | greeting | अभिवादन
Rhymes and action songs | कविताएँ और गीत | nursery rhyme, rhyme | बालगीत, कविता
# Letters and words | अक्षर और शब्द
The alphabet: capital and small letters | वर्णमाला: बड़े और छोटे अक्षर | alphabet, letter case, capital letter | वर्णमाला
Letter sounds (phonics) | अक्षरों की ध्वनि (फ़ोनिक्स) | phonics, vowel, consonant | ध्वनि
Naming words | नाम बताने वाले शब्द | noun | संज्ञा
# Reading | पढ़ना
Short picture stories | छोटी चित्र-कहानियाँ | story, fable, tale | कहानी
"""
SYL[1, "hindi"] = """
# वर्ण | वर्ण
Hindi vowels | स्वर | vowel | स्वर
Hindi consonants | व्यंजन | consonant | व्यंजन
Vowel signs | मात्राएँ | matra, diacritic | मात्रा
# शब्द और वाक्य | शब्द और वाक्य
Two- and three-letter words | दो और तीन अक्षर के शब्द | word | शब्द
Small sentences | छोटे वाक्य | sentence | वाक्य
# पढ़ना और सुनना | पढ़ना और सुनना
Rhymes and poems | बालगीत और कविताएँ | poem, rhyme | बालगीत, कविता
Short stories | छोटी कहानियाँ | story | कहानी
"""
SYL[2, "maths"] = """
# Numbers up to 1000 | 1000 तक की संख्याएँ
Hundreds, tens and ones | सैकड़ा, दहाई और इकाई | place value, hundred | सैकड़ा, दहाई, इकाई
Odd and even numbers | सम और विषम संख्याएँ | even number, odd number, parity | सम संख्या, विषम संख्या
Skip counting | उछल-गिनती | skip counting, multiple | गिनती
# Adding and taking away | जोड़ना और घटाना
Adding two-digit numbers | दो अंकों की संख्याओं का जोड़ | addition, carrying | जोड़, हासिल
Taking away two-digit numbers | दो अंकों की संख्याओं का घटाव | subtraction, borrowing | घटाव
# Multiplying | गुणा
Multiplication as repeated adding | बार-बार जोड़ना यानी गुणा | multiplication, times table | गुणा, पहाड़ा
# Shapes, measuring, time and money | आकृतियाँ, माप, समय और पैसे
Lines and shapes | रेखाएँ और आकृतियाँ | line, shape, rectangle | रेखा, आकृति
Length, weight and capacity | लंबाई, भार और धारिता | length, weight, capacity | लंबाई, भार, धारिता
Reading a clock and a calendar | घड़ी और कैलेंडर पढ़ना | clock, calendar, hour | घड़ी, कैलेंडर, घंटा
Money: adding rupees | पैसे: रुपये जोड़ना | money, rupee, coin | रुपया, पैसा
Patterns and pictures of data | पैटर्न और आँकड़ों के चित्र | pattern, pictograph, tally | पैटर्न, आँकड़े
"""
SYL[2, "english"] = """
# Speaking and listening | बोलना और सुनना
Rhymes and poems | कविताएँ | rhyme, poem | कविता
Asking and answering simple questions | सरल प्रश्न पूछना और उत्तर देना | question | प्रश्न
# Words | शब्द
Naming words: one and many | नाम वाले शब्द: एक और अनेक | noun, plural | संज्ञा, बहुवचन
Action words | काम बताने वाले शब्द | verb | क्रिया
Describing words | विशेषता बताने वाले शब्द | adjective | विशेषण
Opposite words | उल्टे अर्थ वाले शब्द | antonym, opposite | विलोम
# Reading and writing | पढ़ना और लिखना
Short stories | छोटी कहानियाँ | story, fable | कहानी
Writing simple sentences | सरल वाक्य लिखना | sentence, full stop | वाक्य
"""
SYL[2, "hindi"] = """
# वर्ण और मात्राएँ | वर्ण और मात्राएँ
All vowel signs | सभी मात्राएँ | matra | मात्रा
Joined letters | संयुक्त अक्षर | conjunct | संयुक्त व्यंजन, संयुक्ताक्षर
# शब्द | शब्द
Naming words | नाम वाले शब्द (संज्ञा) | noun | संज्ञा
One and many | एक और अनेक | plural | वचन, बहुवचन
Opposite words | उल्टे अर्थ वाले शब्द | antonym | विलोम
# पढ़ना-लिखना | पढ़ना-लिखना
Poems | कविताएँ | poem | कविता
Stories | कहानियाँ | story | कहानी
Writing small sentences | छोटे वाक्य लिखना | sentence | वाक्य
"""

# =========================================================================================== Classes 3-5
SYL[3, "maths"] = """
# Numbers | संख्याएँ
Numbers up to 9999 and place value | 9999 तक की संख्याएँ और स्थानीय मान | place value, thousand | स्थानीय मान, हज़ार
Comparing and ordering numbers | संख्याओं की तुलना और क्रम | ascending, descending, ordering | आरोही, अवरोही
# Operations | संक्रियाएँ
Adding and subtracting three-digit numbers | तीन अंकों का जोड़ और घटाव | addition, subtraction | जोड़, घटाव
Times tables and multiplying | पहाड़े और गुणा | multiplication, times table | गुणा, पहाड़ा
Sharing equally: division | बराबर बाँटना: भाग | division, sharing | भाग, बाँटना
# Fractions | भिन्न
Half, quarter and three-quarters | आधा, चौथाई और पौना | fraction, half, quarter | भिन्न, आधा, चौथाई
# Shapes and measuring | आकृतियाँ और माप
Flat and solid shapes | समतल और ठोस आकृतियाँ | two-dimensional, cube, cylinder, cone, sphere | घन, बेलन, शंकु, गोला
Length in centimetres and metres | सेंटीमीटर और मीटर में लंबाई | centimetre, metre | सेंटीमीटर, मीटर
Weight and capacity | भार और धारिता | kilogram, gram, litre | किलोग्राम, ग्राम, लीटर
Time: hours and minutes | समय: घंटे और मिनट | clock, minute, hour | घड़ी, मिनट, घंटा
Money and bills | पैसे और बिल | money, bill, rupee | रुपया, बिल
Patterns | पैटर्न | pattern, sequence | पैटर्न
Pictographs | चित्र-आलेख | pictograph, tally mark | चित्रालेख, आँकड़े
"""
SYL[3, "evs"] = """
# Family and friends | परिवार और दोस्त
My family and relatives | मेरा परिवार और रिश्तेदार | family, relative, kinship | परिवार, रिश्तेदार
Work and play | काम और खेल | play, game, sport | खेल
# Plants and animals | पेड़-पौधे और जानवर
Plants around us: leaves | आसपास के पौधे: पत्तियाँ | leaf, plant | पत्ती, पौधा
Animals around us | हमारे आसपास के जानवर | animal, pet, domestic animal | जानवर, पशु, पालतू
Birds and their nests | पक्षी और उनके घोंसले | bird, nest, beak | पक्षी, घोंसला, चोंच
# Food, water and shelter | भोजन, पानी और घर
Food we eat | हमारा भोजन | food, diet, cooking | भोजन, खाना
Water in our lives | हमारे जीवन में पानी | water, drinking water | जल, पानी
Houses and shelters | घर और आश्रय | house, shelter, hut | घर, मकान, झोपड़ी
# Things we make and do | हम क्या बनाते और करते हैं
Travel and transport | यात्रा और परिवहन | transport, vehicle, travel | परिवहन, यात्रा, वाहन
Our body and the senses | हमारा शरीर और ज्ञानेंद्रियाँ | sense organ, sense, body | ज्ञानेंद्रिय, शरीर
Sun, moon and sky | सूरज, चाँद और आकाश | sun, moon, sky, star | सूर्य, चंद्रमा, आकाश, तारा
Directions and simple maps | दिशाएँ और आसान नक्शे | map, direction, compass | नक्शा, मानचित्र, दिशा
"""
SYL[3, "english"] = """
# Reading | पढ़ना
Stories and fables | कहानियाँ और नीति-कथाएँ | story, fable, folk tale | कहानी
Poems | कविताएँ | poem, rhyme | कविता
# Grammar | व्याकरण
Nouns: naming words | संज्ञा | noun, proper noun | संज्ञा
Pronouns: he, she, it, they | सर्वनाम | pronoun | सर्वनाम
Verbs: doing words | क्रिया | verb | क्रिया
Adjectives: describing words | विशेषण | adjective | विशेषण
Using a, an and the | a, an, the का प्रयोग | article (grammar), indefinite article | आर्टिकल
# Writing | लिखना
Capital letters and full stops | बड़े अक्षर और पूर्ण विराम | capital letter, full stop, punctuation | विराम चिह्न
Writing a few lines about a picture | चित्र देखकर कुछ पंक्तियाँ लिखना | composition, paragraph | अनुच्छेद
"""
SYL[3, "hindi"] = """
# पढ़ना | पढ़ना
Poems | कविताएँ | poem | कविता
Stories | कहानियाँ | story | कहानी
# व्याकरण | व्याकरण
Letters and vowel signs | वर्ण और मात्राएँ | vowel, consonant | वर्णमाला, मात्रा, स्वर, व्यंजन
Naming words | संज्ञा | noun | संज्ञा
Doing words | क्रिया | verb | क्रिया
Number: one and many | वचन | plural | वचन
Gender of words | लिंग | grammatical gender | लिंग, पुल्लिंग, स्त्रीलिंग
Opposites and same-meaning words | विलोम और पर्यायवाची | antonym, synonym | विलोम, पर्यायवाची
# लिखना | लिखना
Writing about a picture | चित्र-वर्णन | description | वर्णन
"""
SYL[4, "maths"] = """
# Numbers | संख्याएँ
Large numbers up to one lakh | एक लाख तक की बड़ी संख्याएँ | lakh, place value | लाख, स्थानीय मान
Rounding off | निकटतम मान तक | rounding | पूर्णांकन
# Operations | संक्रियाएँ
Multiplying bigger numbers | बड़ी संख्याओं का गुणा | multiplication | गुणा
Division with remainders | शेषफल वाला भाग | division, remainder, quotient | भाग, शेषफल, भागफल
Factors and multiples (first look) | गुणनखंड और गुणज (परिचय) | factor, multiple | गुणनखंड, गुणज
# Fractions and decimals | भिन्न और दशमलव
Equal fractions | तुल्य भिन्न | equivalent fraction, fraction | तुल्य भिन्न, भिन्न
Decimals with money | पैसे में दशमलव | decimal, paisa | दशमलव
# Shapes and space | आकृतियाँ और जगह
Lines and angles: first look | रेखाएँ और कोण: परिचय | angle, right angle, line segment | कोण, समकोण, रेखाखंड
Circles: centre, radius, diameter | वृत्त: केंद्र, त्रिज्या, व्यास | circle, radius, diameter | वृत्त, त्रिज्या, व्यास
Perimeter and area | परिमाप और क्षेत्रफल | perimeter, area | परिमाप, क्षेत्रफल
Symmetry and patterns | सममिति और पैटर्न | symmetry, pattern | सममिति, पैटर्न
# Measuring and data | माप और आँकड़े
Changing units of length, weight, capacity | लंबाई, भार, धारिता की इकाइयाँ बदलना | unit conversion, kilometre, millilitre | इकाई, किलोमीटर, मिलीलीटर
Time: 24-hour clock and calendar | समय: 24 घंटे की घड़ी और कैलेंडर | 24-hour clock, calendar | कैलेंडर, घड़ी
Bar graphs | दंड आलेख | bar chart, bar graph | दंड आलेख, आँकड़े
"""
SYL[4, "evs"] = """
# Family, work and play | परिवार, काम और खेल
Families change and grow | परिवार बदलते और बढ़ते हैं | family | परिवार
Occupations: people at work | पेशे: काम करते लोग | occupation, farmer, craft | पेशा, किसान, कारीगर
# Plants and animals | पेड़-पौधे और जानवर
Roots, stems and seeds | जड़, तना और बीज | root, stem, seed, germination | जड़, तना, बीज, अंकुरण
Animals: food, homes and senses | जानवर: भोजन, घर और इंद्रियाँ | animal, habitat, herbivore, carnivore | जानवर, आवास, शाकाहारी, मांसाहारी
Birds and their beaks and feet | पक्षी: चोंच और पंजे | bird, beak, migration | पक्षी, चोंच, प्रवास
# Food and water | भोजन और पानी
Crops and cooking | फ़सलें और खाना पकाना | crop, cooking, grain | फ़सल, अनाज
Where water comes from; saving water | पानी कहाँ से आता है; पानी बचाना | water, well, water conservation, rainwater harvesting | पानी, कुआँ, जल संरक्षण
# Shelter and travel | घर और यात्रा
Houses in different places | अलग-अलग जगह के घर | house, architecture, igloo | घर, मकान
Travel and transport | यात्रा और परिवहन | transport, railway | परिवहन, रेल
# Our body | हमारा शरीर
Teeth and digestion | दाँत और पाचन | tooth, teeth, digestion | दाँत, पाचन
Keeping clean and healthy | साफ़-सफ़ाई और स्वास्थ्य | hygiene, health | स्वच्छता, स्वास्थ्य
Maps and directions | नक्शे और दिशाएँ | map, direction | मानचित्र, नक्शा, दिशा
"""
SYL[4, "english"] = """
# Reading | पढ़ना
Stories and folk tales | कहानियाँ और लोककथाएँ | story, folk tale, fable | कहानी, लोककथा
Poems | कविताएँ | poem | कविता
# Grammar | व्याकरण
Nouns: common, proper, collective | संज्ञा: जातिवाचक, व्यक्तिवाचक, समूहवाचक | noun, collective noun, proper noun | संज्ञा
Pronouns | सर्वनाम | pronoun | सर्वनाम
Verbs and simple tenses | क्रिया और सरल काल | verb, tense, simple past | क्रिया, काल
Adjectives and degrees of comparison | विशेषण और तुलना | adjective, comparative, superlative | विशेषण
Prepositions | संबंधबोधक शब्द | preposition | पूर्वसर्ग
Joining words | जोड़ने वाले शब्द | conjunction | संयोजक
# Writing | लिखना
Punctuation | विराम चिह्न | punctuation, comma, question mark | विराम चिह्न
Writing a short paragraph | छोटा अनुच्छेद लिखना | paragraph | अनुच्छेद
"""
SYL[4, "hindi"] = """
# पढ़ना | पढ़ना
Poems | कविताएँ | poem | कविता
Stories and folk tales | कहानियाँ और लोककथाएँ | story, folk tale | कहानी, लोककथा
# व्याकरण | व्याकरण
Noun and pronoun | संज्ञा और सर्वनाम | noun, pronoun | संज्ञा, सर्वनाम
Adjective | विशेषण | adjective | विशेषण
Verb | क्रिया | verb | क्रिया
Gender and number | लिंग और वचन | grammatical gender, plural | लिंग, वचन
Synonyms and opposites | पर्यायवाची और विलोम | synonym, antonym | पर्यायवाची, विलोम
# लिखना | लिखना
Writing a letter to family | घर पर चिट्ठी लिखना | letter | पत्र, चिट्ठी
Short paragraph | छोटा अनुच्छेद | paragraph | अनुच्छेद
"""
SYL[5, "maths"] = """
# Numbers | संख्याएँ
Big numbers: lakhs and crores | बड़ी संख्याएँ: लाख और करोड़ | lakh, crore, indian numbering system | लाख, करोड़
Factors, multiples and tests of division | गुणनखंड, गुणज और विभाज्यता | factor, multiple, divisibility rule | गुणनखंड, गुणज, विभाज्यता
Common factors and common multiples | सार्व गुणनखंड और सार्व गुणज | greatest common divisor, least common multiple | महत्तम समापवर्तक, लघुत्तम समापवर्त्य
# Fractions, decimals, percent | भिन्न, दशमलव, प्रतिशत
Adding and subtracting fractions | भिन्नों का जोड़ और घटाव | fraction, denominator, numerator | भिन्न, अंश, हर
Decimals: tenths and hundredths | दशमलव: दसवाँ और सौवाँ भाग | decimal, tenth, hundredth | दशमलव
Percent: first look | प्रतिशत: परिचय | percentage | प्रतिशत
# Shapes and space | आकृतियाँ और जगह
Measuring angles | कोण नापना | angle, protractor, degree (angle) | कोण, चाँदा, अंश
Area and perimeter of rectangles | आयत का क्षेत्रफल और परिमाप | area, perimeter, rectangle | क्षेत्रफल, परिमाप, आयत
Volume with unit cubes | इकाई घनों से आयतन | volume, cube, cuboid | आयतन, घन, घनाभ
Nets of solid shapes | ठोस आकृतियों के जाल | net (polyhedron), polyhedron | जाल
Symmetry and patterns | सममिति और पैटर्न | symmetry, reflection symmetry | सममिति
# Measuring, money and data | माप, पैसे और आँकड़े
Time, speed and distance (first look) | समय, चाल और दूरी (परिचय) | speed, distance | चाल, दूरी
Bar graphs and tables | दंड आलेख और सारणी | bar chart, table, data | दंड आलेख, सारणी, आँकड़े
"""
SYL[5, "evs"] = """
# Animals and plants | जानवर और पौधे
Senses of animals | जानवरों की इंद्रियाँ | sense, smell, hearing | इंद्रिय, सूँघना
Seeds and how they spread | बीज और उनका फैलना | seed, seed dispersal | बीज, बीज प्रकीर्णन
Forests and the people who live there | जंगल और वहाँ रहने वाले लोग | forest, tribe, adivasi | वन, जंगल, आदिवासी
# Food | भोजन
Food spoiling and keeping food | भोजन का खराब होना और बचाकर रखना | food spoilage, food preservation | भोजन संरक्षण, अचार
Where food comes from: farming | भोजन कहाँ से आता है: खेती | agriculture, farming | कृषि, खेती
# Water and air | पानी और हवा
Water sources and water shortage | पानी के स्रोत और पानी की कमी | water scarcity, groundwater, stepwell | जल संकट, भूजल, बावड़ी
Floating, sinking, dissolving | तैरना, डूबना, घुलना | buoyancy, solubility | उत्प्लावकता, घुलना
Breathing | साँस लेना | breathing, lung | श्वसन, फेफड़ा
# Our body and health | हमारा शरीर और स्वास्थ्य
Bones and joints | हड्डियाँ और जोड़ | bone, skeleton, joint | हड्डी, कंकाल, जोड़
Mosquitoes, malaria and keeping well | मच्छर, मलेरिया और स्वस्थ रहना | mosquito, malaria, anaemia | मच्छर, मलेरिया
# Earth and space | पृथ्वी और अंतरिक्ष
Mountains, deserts and snowy places | पहाड़, रेगिस्तान और बर्फ़ीली जगहें | mountain, desert, glacier | पर्वत, मरुस्थल, रेगिस्तान
Fuels and saving energy | ईंधन और ऊर्जा की बचत | fuel, petrol, energy conservation | ईंधन, पेट्रोल
Earth, moon and space travel | पृथ्वी, चाँद और अंतरिक्ष यात्रा | moon, astronaut, earth | चंद्रमा, अंतरिक्ष यात्री, पृथ्वी
Maps: scale and directions | नक्शे: पैमाना और दिशाएँ | map, scale (map), direction | मानचित्र, पैमाना, दिशा
"""
SYL[5, "english"] = """
# Reading | पढ़ना
Stories | कहानियाँ | story, short story | कहानी
Poems | कविताएँ | poem, poetry | कविता
Reading for answers | पढ़कर उत्तर देना | reading comprehension | अपठित
# Grammar | व्याकरण
Nouns and pronouns | संज्ञा और सर्वनाम | noun, pronoun | संज्ञा, सर्वनाम
Verbs and tenses | क्रिया और काल | verb, tense, present continuous | क्रिया, काल
Adjectives and adverbs | विशेषण और क्रियाविशेषण | adjective, adverb | विशेषण, क्रियाविशेषण
Prepositions and conjunctions | पूर्वसर्ग और संयोजक | preposition, conjunction | पूर्वसर्ग
Kinds of sentences | वाक्य के प्रकार | sentence, interrogative, exclamatory | वाक्य
# Writing | लिखना
Writing a letter | पत्र लिखना | letter (message), informal letter | पत्र
Writing a story from hints | संकेतों से कहानी लिखना | story writing | कहानी लेखन
"""
SYL[5, "hindi"] = """
# पढ़ना | पढ़ना
Poems | कविताएँ | poem | कविता
Stories | कहानियाँ | story | कहानी
Reading a passage and answering | अपठित गद्यांश | reading comprehension | अपठित, गद्यांश
# व्याकरण | व्याकरण
Noun, pronoun, adjective | संज्ञा, सर्वनाम, विशेषण | noun, pronoun, adjective | संज्ञा, सर्वनाम, विशेषण
Verb and tense | क्रिया और काल | verb, tense | क्रिया, काल
Idioms | मुहावरे | idiom | मुहावरा
Punctuation marks | विराम चिह्न | punctuation | विराम चिह्न
# लिखना | लिखना
Letter writing | पत्र लेखन | letter | पत्र
Short essay | छोटा निबंध | essay | निबंध
"""

# =========================================================================================== Classes 6-8
SYL[6, "maths"] = """
# Patterns and numbers | पैटर्न और संख्याएँ
Number patterns and sequences | संख्या पैटर्न और अनुक्रम | sequence, triangular number, square number | अनुक्रम, पैटर्न
Large numbers and estimation | बड़ी संख्याएँ और अनुमान | large numbers, estimation, indian numbering system | बड़ी संख्याएँ, अनुमान
Number games and digit puzzles | संख्याओं के खेल और पहेलियाँ | digit, palindrome, number puzzle | अंक, पहेली
# Factors and primes | गुणनखंड और अभाज्य
Prime and composite numbers | अभाज्य और भाज्य संख्याएँ | prime number, composite number, sieve of eratosthenes | अभाज्य संख्या, भाज्य संख्या
Divisibility rules | विभाज्यता के नियम | divisibility rule, divisible | विभाज्यता
HCF and LCM | म.स. और ल.स. | greatest common divisor, least common multiple, hcf, lcm | महत्तम समापवर्तक, लघुत्तम समापवर्त्य
# Fractions and integers | भिन्न और पूर्णांक
Fractions on the number line | संख्या रेखा पर भिन्न | fraction, number line | भिन्न, संख्या रेखा
Equivalent fractions and comparing | तुल्य भिन्न और तुलना | equivalent fraction | तुल्य भिन्न
Negative numbers and integers | ऋणात्मक संख्याएँ और पूर्णांक | integer, negative number | पूर्णांक, ऋणात्मक संख्या
# Geometry | ज्यामिति
Points, lines, rays and segments | बिंदु, रेखा, किरण और रेखाखंड | line segment, ray (geometry), point (geometry) | बिंदु, रेखा, किरण, रेखाखंड
Angles and measuring them | कोण और उन्हें नापना | angle, protractor, acute angle, obtuse angle | कोण, न्यून कोण, अधिक कोण
Constructions with compass and ruler | परकार और पटरी से रचनाएँ | compass (drawing tool), straightedge and compass construction | परकार, रचना
Symmetry: lines and turns | सममिति: रेखा और घुमाव | reflection symmetry, rotational symmetry, line of symmetry | सममिति, सममित रेखा
# Measurement and data | माप और आँकड़े
Perimeter and area | परिमाप और क्षेत्रफल | perimeter, area | परिमाप, क्षेत्रफल
Collecting data, tally marks, pictographs, bar graphs | आँकड़े एकत्र करना, मिलान चिह्न, चित्रालेख, दंड आलेख | tally mark, pictograph, bar chart, data | आँकड़े, चित्रालेख, दंड आलेख
"""
SYL[6, "science"] = """
# Living world | सजीव संसार
Variety of plants and animals | पौधों और जंतुओं की विविधता | biodiversity, classification | जैव विविधता, वर्गीकरण
Living and non-living things | सजीव और निर्जीव | living organism, life | सजीव, निर्जीव
Parts of a plant | पौधे के भाग | root, stem, leaf, flower | जड़, तना, पत्ती, फूल
Habitats and adaptation | आवास और अनुकूलन | habitat, adaptation | आवास, अनुकूलन
# Food and health | भोजन और स्वास्थ्य
Nutrients in food | भोजन के पोषक तत्व | nutrient, carbohydrate, protein, vitamin | पोषक तत्व, कार्बोहाइड्रेट, प्रोटीन, विटामिन
Balanced diet and deficiency diseases | संतुलित आहार और कमी से होने वाले रोग | balanced diet, deficiency disease, scurvy | संतुलित आहार, कुपोषण
# Materials | पदार्थ
Materials and their properties | पदार्थ और उनके गुण | material, transparency, solubility | पदार्थ, पारदर्शी, विलेयता
Separating mixtures | मिश्रण अलग करना | filtration, sedimentation, evaporation, sieving | निस्पंदन, अवसादन, वाष्पीकरण
States of water: solid, liquid, gas | पानी की अवस्थाएँ: ठोस, द्रव, गैस | water cycle, evaporation, condensation | जल चक्र, वाष्पीकरण, संघनन
# Physical world | भौतिक संसार
Magnets | चुंबक | magnet, magnetic pole, compass | चुंबक, चुंबकीय ध्रुव
Measuring length and kinds of motion | लंबाई नापना और गति के प्रकार | measurement, unit of length, motion | माप, गति
Temperature and thermometers | ताप और तापमापी | temperature, thermometer, celsius | ताप, तापमापी, तापमान
Light, shadows and reflection | प्रकाश, छाया और परावर्तन | shadow, opaque, reflection | छाया, अपारदर्शी, परावर्तन
Electric circuits: simple | सरल विद्युत परिपथ | electric circuit, electric cell, conductor | परिपथ, विद्युत सेल, चालक
# Earth and beyond | पृथ्वी और उससे आगे
Natural resources: air, water, forests | प्राकृतिक संसाधन: वायु, जल, वन | natural resource, forest, air | प्राकृतिक संसाधन, वन
Sun, moon, stars and the solar system | सूर्य, चंद्रमा, तारे और सौरमंडल | solar system, planet, constellation | सौरमंडल, ग्रह, नक्षत्र
"""
SYL[6, "social"] = """
# The Earth | पृथ्वी
The Earth in the solar system | सौरमंडल में पृथ्वी | solar system, earth | सौरमंडल, पृथ्वी
Globe, latitudes and longitudes | ग्लोब, अक्षांश और देशांतर | latitude, longitude, equator, globe | अक्षांश, देशांतर, भूमध्य रेखा
Motions of the earth: day, night, seasons | पृथ्वी की गतियाँ: दिन, रात, ऋतुएँ | rotation, revolution, season | घूर्णन, परिक्रमण, ऋतु
Maps and their parts | मानचित्र और उसके घटक | map, scale (map), cardinal direction | मानचित्र, पैमाना, दिशा
Landforms: mountains, plateaus, plains | स्थलरूप: पर्वत, पठार, मैदान | landform, mountain, plateau, plain | स्थलरूप, पर्वत, पठार, मैदान
Oceans and continents | महासागर और महाद्वीप | continent, ocean | महाद्वीप, महासागर
# Early India | प्राचीन भारत
Sources of history | इतिहास के स्रोत | archaeology, inscription, manuscript | पुरातत्व, अभिलेख, पांडुलिपि
Early humans: hunting and gathering | आदिमानव: शिकार और संग्रह | hunter-gatherer, stone age, palaeolithic | आदिमानव, पाषाण युग
First farmers and villages | पहले किसान और गाँव | neolithic, agriculture | नवपाषाण, कृषि
The Harappan civilisation | हड़प्पा सभ्यता | indus valley civilisation, harappa, mohenjo-daro | हड़प्पा, सिंधु घाटी सभ्यता, मोहनजोदड़ो
Vedic times | वैदिक काल | vedic period, rigveda | वैदिक काल, ऋग्वेद
Kingdoms, republics and the Mauryas | राज्य, गणराज्य और मौर्य | mahajanapadas, maurya empire, ashoka | महाजनपद, मौर्य साम्राज्य, अशोक
# Society and government | समाज और शासन
Diversity and unity | विविधता और एकता | diversity, unity in diversity | विविधता, एकता
What is government | सरकार क्या है | government, democracy | सरकार, लोकतंत्र
Panchayati raj and local government | पंचायती राज और स्थानीय शासन | panchayati raj, gram panchayat, municipality | पंचायती राज, ग्राम पंचायत, नगरपालिका
Livelihoods in villages and cities | गाँव और शहर में आजीविका | livelihood | आजीविका
"""
SYL[6, "english"] = """
# Reading | पढ़ना
Stories | कहानियाँ | short story, story | कहानी
Poems | कविताएँ | poem, poetry | कविता
Reading an unseen passage | अपठित गद्यांश | reading comprehension | अपठित गद्यांश
# Grammar | व्याकरण
Nouns and pronouns | संज्ञा और सर्वनाम | noun, pronoun | संज्ञा, सर्वनाम
Verbs and tenses | क्रिया और काल | verb, tense | क्रिया, काल
Adjectives and adverbs | विशेषण और क्रियाविशेषण | adjective, adverb | विशेषण
Articles and determiners | आर्टिकल और निर्धारक | article (grammar), determiner | निर्धारक
Prepositions and conjunctions | पूर्वसर्ग और संयोजक | preposition, conjunction | पूर्वसर्ग
Subject and predicate | कर्ता और विधेय | subject (grammar), predicate | कर्ता, विधेय
# Writing | लिखना
Paragraph and notice writing | अनुच्छेद और सूचना लेखन | paragraph, notice | अनुच्छेद, सूचना
Informal letter | अनौपचारिक पत्र | informal letter, letter | पत्र
"""
SYL[6, "hindi"] = """
# पढ़ना | पढ़ना
Poems | कविताएँ | poem | कविता
Stories and essays | कहानियाँ और निबंध | story, essay | कहानी, निबंध
Unseen passage | अपठित गद्यांश | reading comprehension | अपठित
# व्याकरण | व्याकरण
Letters and sounds | वर्ण-विचार | phoneme | वर्ण, स्वर, व्यंजन
Noun and its kinds | संज्ञा और उसके भेद | noun | संज्ञा
Pronoun, adjective, verb | सर्वनाम, विशेषण, क्रिया | pronoun, adjective, verb | सर्वनाम, विशेषण, क्रिया
Gender, number and case | लिंग, वचन और कारक | grammatical case | लिंग, वचन, कारक
Synonyms, opposites, one word for many | पर्यायवाची, विलोम, अनेक शब्दों के लिए एक शब्द | synonym, antonym | पर्यायवाची, विलोम
# लिखना | लिखना
Letter and application | पत्र और प्रार्थना-पत्र | letter, application | पत्र, प्रार्थना पत्र
Essay and paragraph | निबंध और अनुच्छेद | essay, paragraph | निबंध, अनुच्छेद
"""
SYL[7, "maths"] = """
# Numbers | संख्याएँ
Integers: all four operations | पूर्णांक: चारों संक्रियाएँ | integer, negative number | पूर्णांक
Fractions and decimals: multiply and divide | भिन्न और दशमलव: गुणा और भाग | fraction, decimal, reciprocal | भिन्न, दशमलव, व्युत्क्रम
Rational numbers | परिमेय संख्याएँ | rational number | परिमेय संख्या
Exponents and powers | घातांक और घात | exponent, exponentiation, power | घातांक, घात
# Algebra | बीजगणित
Algebraic expressions | बीजीय व्यंजक | algebraic expression, like terms, monomial | बीजीय व्यंजक, पद
Simple equations | सरल समीकरण | linear equation, equation | समीकरण, रैखिक समीकरण
# Ratio and percent | अनुपात और प्रतिशत
Ratio and percentage | अनुपात और प्रतिशत | ratio, percentage | अनुपात, प्रतिशत
Profit, loss and simple interest | लाभ, हानि और साधारण ब्याज | profit, simple interest | लाभ, हानि, साधारण ब्याज
# Geometry | ज्यामिति
Lines and angles: pairs of angles | रेखाएँ और कोण: कोण-युग्म | complementary angles, supplementary angles, transversal | पूरक कोण, संपूरक कोण, तिर्यक रेखा
Triangles and their properties | त्रिभुज और उसके गुण | triangle, angle sum, pythagorean theorem | त्रिभुज, कोण योग, पाइथागोरस
Congruent triangles | सर्वांगसम त्रिभुज | congruence (geometry) | सर्वांगसम
Area of triangles, parallelograms and circles | त्रिभुज, समांतर चतुर्भुज और वृत्त का क्षेत्रफल | area, circumference, parallelogram | क्षेत्रफल, परिधि, समांतर चतुर्भुज
Symmetry and solid shapes | सममिति और ठोस आकृतियाँ | symmetry, polyhedron, net (polyhedron) | सममिति, ठोस
# Data | आँकड़े
Mean, median, mode | माध्य, माध्यक, बहुलक | mean, median, mode (statistics) | माध्य, माध्यिका, बहुलक
Chance and probability: first look | संयोग और प्रायिकता: परिचय | probability, chance | प्रायिकता
"""
SYL[7, "science"] = """
# Nutrition and life processes | पोषण और जीवन प्रक्रियाएँ
Nutrition in plants: photosynthesis | पौधों में पोषण: प्रकाश संश्लेषण | photosynthesis, chlorophyll, parasitic plant | प्रकाश संश्लेषण, पर्णहरित
Nutrition in animals: digestion | जंतुओं में पोषण: पाचन | digestion, digestive system, rumination | पाचन, पाचन तंत्र
Respiration in organisms | जीवों में श्वसन | respiration, aerobic respiration, anaerobic respiration | श्वसन, वायवीय, अवायवीय
Transport in plants and animals | पौधों और जंतुओं में परिवहन | blood, circulatory system, xylem, phloem | रक्त, परिसंचरण, जाइलम, फ्लोएम
Reproduction in plants | पौधों में जनन | pollination, vegetative propagation, fertilisation | परागण, कायिक प्रवर्धन, निषेचन
# Materials and changes | पदार्थ और परिवर्तन
Acids, bases and salts: first look | अम्ल, क्षार और लवण: परिचय | acid, base (chemistry), indicator, neutralisation | अम्ल, क्षार, सूचक, उदासीनीकरण
Physical and chemical changes | भौतिक और रासायनिक परिवर्तन | chemical change, physical change, rusting, crystallisation | रासायनिक परिवर्तन, भौतिक परिवर्तन, जंग
Heat and how it moves | ऊष्मा और उसका संचरण | heat, conduction, convection, thermal radiation | ऊष्मा, चालन, संवहन, विकिरण
# Physical world | भौतिक संसार
Motion and time: speed | गति और समय: चाल | speed, distance-time graph, pendulum | चाल, दूरी, लोलक
Electric current and its effects | विद्युत धारा और उसके प्रभाव | electric current, electromagnet, fuse | विद्युत धारा, विद्युत चुंबक, फ़्यूज़
Light: mirrors and lenses | प्रकाश: दर्पण और लेंस | mirror, lens, reflection, spectrum | दर्पण, लेंस, परावर्तन
# Environment | पर्यावरण
Weather, climate and adaptations | मौसम, जलवायु और अनुकूलन | weather, climate, adaptation | मौसम, जलवायु, अनुकूलन
Soil | मृदा | soil, humus, soil erosion | मृदा, मिट्टी, ह्यूमस
Forests: our lifeline | वन: हमारी जीवन-रेखा | forest, food chain, decomposer | वन, आहार श्रृंखला, अपघटक
Wastewater and sanitation | अपशिष्ट जल और स्वच्छता | wastewater, sewage, sanitation | अपशिष्ट जल, सीवेज, स्वच्छता
"""
SYL[7, "social"] = """
# Medieval India | मध्यकालीन भारत
New kings and kingdoms | नए राजा और राज्य | rajput, chola, pala empire | राजपूत, चोल, पाल वंश
The Delhi Sultans | दिल्ली के सुल्तान | delhi sultanate, alauddin khalji | दिल्ली सल्तनत, अलाउद्दीन खिलजी
The Mughal Empire | मुग़ल साम्राज्य | mughal empire, akbar, babur | मुग़ल, अकबर, बाबर
Rulers and buildings | शासक और इमारतें | qutb minar, taj mahal, temple architecture | कुतुब मीनार, ताजमहल, स्थापत्य
Towns, traders and craftspeople | नगर, व्यापारी और शिल्पकार | trade, merchant, hampi | व्यापार, व्यापारी, हम्पी
Tribes and nomads | जनजातियाँ और घुमंतू समुदाय | tribe, nomad, gond | जनजाति, घुमंतू, गोंड
Bhakti and Sufi movements | भक्ति और सूफ़ी आंदोलन | bhakti movement, sufism, kabir | भक्ति आंदोलन, सूफ़ी, कबीर
Eighteenth-century kingdoms | अठारहवीं सदी के राज्य | maratha empire, sikh empire | मराठा, सिख
# Our environment | हमारा पर्यावरण
Environment and its parts | पर्यावरण और उसके घटक | environment, ecosystem | पर्यावरण, पारितंत्र
Inside the earth: rocks and minerals | पृथ्वी के अंदर: चट्टानें और खनिज | igneous rock, sedimentary rock, mineral | आग्नेय चट्टान, अवसादी चट्टान, खनिज
Changing earth: earthquakes, rivers, wind | बदलती पृथ्वी: भूकंप, नदियाँ, पवन | earthquake, erosion, volcano | भूकंप, अपरदन, ज्वालामुखी
Air and the atmosphere | वायु और वायुमंडल | atmosphere, air pressure, wind | वायुमंडल, वायुदाब, पवन
Water: oceans, tides, currents | जल: महासागर, ज्वार, धाराएँ | tide, ocean current, wave | ज्वार भाटा, महासागरीय धारा
Natural vegetation and wildlife | प्राकृतिक वनस्पति और वन्यजीव | vegetation, tropical rainforest, grassland | वनस्पति, वन्यजीव, घास का मैदान
# Democracy and society | लोकतंत्र और समाज
Equality in democracy | लोकतंत्र में समानता | equality, universal suffrage | समानता, सार्वभौमिक मताधिकार
How a state government works | राज्य सरकार कैसे काम करती है | state government, legislative assembly, chief minister | राज्य सरकार, विधानसभा, मुख्यमंत्री
Media and advertising | मीडिया और विज्ञापन | mass media, advertising | मीडिया, विज्ञापन
Markets around us | हमारे आसपास के बाज़ार | market, wholesale | बाज़ार, थोक
Gender and work | जेंडर और काम | gender equality, gender role | लैंगिक समानता
"""
SYL[7, "english"] = SYL[6, "english"].replace("Informal letter | अनौपचारिक पत्र | informal letter, letter | पत्र",
    "Letters and diary entries | पत्र और डायरी लेखन | letter, diary | पत्र, डायरी\nReported speech: first look | अप्रत्यक्ष कथन: परिचय | reported speech, indirect speech | अप्रत्यक्ष कथन")
SYL[7, "hindi"] = SYL[6, "hindi"].replace("Letters and sounds | वर्ण-विचार | phoneme | वर्ण, स्वर, व्यंजन",
    "Prefixes and suffixes | उपसर्ग और प्रत्यय | prefix, suffix | उपसर्ग, प्रत्यय\nIdioms and proverbs | मुहावरे और लोकोक्तियाँ | idiom, proverb | मुहावरा, लोकोक्ति")
SYL[8, "maths"] = """
# Numbers | संख्याएँ
Rational numbers and their properties | परिमेय संख्याएँ और उनके गुण | rational number, additive inverse | परिमेय संख्या
Squares and square roots | वर्ग और वर्गमूल | square number, square root, perfect square | वर्ग, वर्गमूल
Cubes and cube roots | घन और घनमूल | cube (algebra), cube root | घन, घनमूल
Exponents with negative powers | ऋणात्मक घातांक | exponent, scientific notation | घातांक, मानक रूप
# Algebra | बीजगणित
Linear equations in one variable | एक चर वाले रैखिक समीकरण | linear equation | रैखिक समीकरण
Algebraic identities | बीजीय सर्वसमिकाएँ | identity (mathematics), binomial | सर्वसमिका
Factorisation | गुणनखंडन | factorization | गुणनखंडन
# Ratio and proportion | अनुपात और समानुपात
Compound interest, discount and tax | चक्रवृद्धि ब्याज, छूट और कर | compound interest, discount, sales tax | चक्रवृद्धि ब्याज, छूट, कर
Direct and inverse proportion | प्रत्यक्ष और प्रतिलोम समानुपात | proportionality (mathematics), inverse proportion | समानुपात, प्रतिलोम
# Geometry and mensuration | ज्यामिति और क्षेत्रमिति
Quadrilaterals and their kinds | चतुर्भुज और उनके प्रकार | quadrilateral, parallelogram, rhombus, trapezoid | चतुर्भुज, समांतर चतुर्भुज, समचतुर्भुज, समलंब
Solid shapes and views | ठोस आकृतियाँ और उनके दृश्य | polyhedron, euler's formula | बहुफलक, ऑयलर
Surface area and volume of cube, cuboid, cylinder | घन, घनाभ, बेलन का पृष्ठीय क्षेत्रफल और आयतन | surface area, volume, cylinder, cuboid | पृष्ठीय क्षेत्रफल, आयतन, बेलन
# Data and graphs | आँकड़े और ग्राफ़
Grouped data, histograms and pie charts | वर्गीकृत आँकड़े, आयतचित्र और पाई चार्ट | histogram, pie chart, frequency | आयतचित्र, पाई चार्ट, बारंबारता
Introduction to graphs | ग्राफ़ का परिचय | cartesian coordinate system, line graph | आलेख, ग्राफ़
"""
SYL[8, "science"] = """
# Living world | सजीव संसार
Crop production and management | फ़सल उत्पादन और प्रबंध | crop, irrigation, fertilizer, kharif | फ़सल, सिंचाई, उर्वरक, खरीफ़, रबी
Microorganisms: friend and foe | सूक्ष्मजीव: मित्र और शत्रु | microorganism, bacteria, fungus, vaccine | सूक्ष्मजीव, जीवाणु, कवक, टीका
Conservation of plants and animals | पौधों और जंतुओं का संरक्षण | deforestation, wildlife sanctuary, endangered species | वनोन्मूलन, अभयारण्य, संकटग्रस्त
Cell: structure and function | कोशिका: संरचना और कार्य | cell (biology), cell membrane, nucleus | कोशिका, कोशिका झिल्ली, केंद्रक
Reproduction in animals | जंतुओं में जनन | fertilisation, embryo, metamorphosis | निषेचन, भ्रूण, कायांतरण
Reaching adolescence | किशोरावस्था की ओर | adolescence, puberty, hormone | किशोरावस्था, यौवनारंभ, हार्मोन
# Materials | पदार्थ
Metals and non-metals: first look | धातु और अधातु: परिचय | metal, nonmetal, malleability | धातु, अधातु, आघातवर्धनीयता
Coal and petroleum | कोयला और पेट्रोलियम | coal, petroleum, fossil fuel | कोयला, पेट्रोलियम, जीवाश्म ईंधन
Combustion and flame | दहन और ज्वाला | combustion, flame, ignition temperature | दहन, ज्वाला, ज्वलन ताप
Synthetic fibres and plastics | संश्लिष्ट रेशे और प्लास्टिक | synthetic fiber, plastic, nylon | संश्लिष्ट रेशे, प्लास्टिक, नायलॉन
# Physical world | भौतिक संसार
Force and pressure | बल और दाब | force, pressure, atmospheric pressure | बल, दाब, वायुमंडलीय दाब
Friction | घर्षण | friction | घर्षण
Sound | ध्वनि | sound, vibration, frequency, amplitude | ध्वनि, कंपन, आवृत्ति, आयाम
Chemical effects of electric current | विद्युत धारा के रासायनिक प्रभाव | electroplating, electrolysis | विद्युत लेपन, विद्युत अपघटन
Lightning and earthquakes | तड़ित और भूकंप | lightning, earthquake, static electricity | तड़ित, बिजली, भूकंप
Light: reflection and the human eye | प्रकाश: परावर्तन और मानव नेत्र | reflection, human eye, braille | परावर्तन, नेत्र
Stars and the solar system | तारे और सौरमंडल | star, solar system, constellation, satellite | तारा, सौरमंडल, उपग्रह
"""
SYL[8, "social"] = """
# Modern India | आधुनिक भारत
How the East India Company came to rule | ईस्ट इंडिया कंपनी का शासन कैसे आया | east india company, battle of plassey, battle of buxar | ईस्ट इंडिया कंपनी, प्लासी, बक्सर
Ruling the countryside: land revenue and indigo | ग्रामीण इलाक़ों पर शासन: लगान और नील | permanent settlement, indigo, zamindar | स्थायी बंदोबस्त, नील, ज़मींदार
Tribal lives under colonial rule | औपनिवेशिक शासन में आदिवासी जीवन | birsa munda, tribal | बिरसा मुंडा, आदिवासी
The revolt of 1857 | 1857 का विद्रोह | indian rebellion of 1857, rani lakshmibai | 1857, रानी लक्ष्मीबाई, सिपाही विद्रोह
Crafts and industries under colonial rule | औपनिवेशिक शासन में शिल्प और उद्योग | handloom, textile industry | हथकरघा, कपड़ा उद्योग
Social reform: women, caste and education | समाज सुधार: महिलाएँ, जाति और शिक्षा | social reform, raja ram mohan roy, jyotirao phule | समाज सुधार, राजा राममोहन राय, ज्योतिबा फुले
The national movement 1870s-1947 | राष्ट्रीय आंदोलन 1870-1947 | indian national congress, non-cooperation movement, quit india movement | कांग्रेस, असहयोग आंदोलन, भारत छोड़ो
# Resources and development | संसाधन और विकास
Resources and their kinds | संसाधन और उनके प्रकार | natural resource, renewable resource | संसाधन, नवीकरणीय
Land, soil, water and wildlife | भूमि, मृदा, जल और वन्यजीव | land use, soil conservation, water conservation | भू-उपयोग, मृदा संरक्षण, जल संरक्षण
Agriculture | कृषि | agriculture, crop, plantation | कृषि, फ़सल, बागान
Industries | उद्योग | industry, cotton textile, iron and steel | उद्योग, सूती वस्त्र, लौह इस्पात
Human resources and population | मानव संसाधन और जनसंख्या | population, human resources | जनसंख्या, मानव संसाधन
# Constitution and justice | संविधान और न्याय
The Indian Constitution and secularism | भारतीय संविधान और धर्मनिरपेक्षता | constitution of india, secularism, fundamental rights | संविधान, धर्मनिरपेक्षता, मौलिक अधिकार
Parliament and making laws | संसद और कानून बनाना | parliament of india, lok sabha, rajya sabha | संसद, लोकसभा, राज्यसभा
The judiciary | न्यायपालिका | supreme court of india, judiciary, high court | सर्वोच्च न्यायालय, न्यायपालिका, उच्च न्यायालय
Marginalisation and social justice | हाशियाकरण और सामाजिक न्याय | marginalization, dalit, reservation | दलित, आरक्षण, सामाजिक न्याय
"""
SYL[8, "english"] = SYL[7, "english"].replace("Subject and predicate | कर्ता और विधेय | subject (grammar), predicate | कर्ता, विधेय",
    "Active and passive voice | कर्तृवाच्य और कर्मवाच्य | active voice, passive voice | वाच्य\nModals | मोडल क्रियाएँ | modal verb | मोडल")
SYL[8, "hindi"] = SYL[7, "hindi"].replace("Gender, number and case | लिंग, वचन और कारक | grammatical case | लिंग, वचन, कारक",
    "Gender, number and case | लिंग, वचन और कारक | grammatical case | लिंग, वचन, कारक\nSandhi and samas: first look | संधि और समास: परिचय | sandhi, compound (linguistics) | संधि, समास")

# =========================================================================================== Classes 9-10
SYL[9, "maths"] = """
# Number systems | संख्या पद्धति
Rational and irrational numbers | परिमेय और अपरिमेय संख्याएँ | irrational number, rational number, real number | अपरिमेय संख्या, परिमेय संख्या, वास्तविक संख्या
Decimal expansions | दशमलव प्रसार | repeating decimal, decimal expansion | दशमलव प्रसार
Laws of exponents for real numbers | वास्तविक संख्याओं के घातांक नियम | exponent, nth root, surd | घातांक, करणी
# Algebra | बीजगणित
Polynomials: degree, zeroes, remainder theorem | बहुपद: घात, शून्यक, शेषफल प्रमेय | polynomial, remainder theorem, factor theorem | बहुपद, शेषफल प्रमेय, गुणनखंड प्रमेय
Algebraic identities | बीजीय सर्वसमिकाएँ | identity (mathematics), factorization | सर्वसमिका
Linear equations in two variables | दो चरों वाले रैखिक समीकरण | linear equation, two variables | दो चर, रैखिक समीकरण
# Coordinate geometry | निर्देशांक ज्यामिति
Cartesian plane | कार्तीय तल | cartesian coordinate system, abscissa, ordinate, quadrant | कार्तीय, भुज, कोटि, चतुर्थांश
# Geometry | ज्यामिति
Euclid's geometry | यूक्लिड की ज्यामिति | euclid, axiom, postulate | यूक्लिड, अभिगृहीत, अभिधारणा
Lines and angles | रेखाएँ और कोण | transversal (geometry), vertically opposite angles, parallel (geometry) | तिर्यक रेखा, शीर्षाभिमुख कोण, समांतर रेखाएँ
Congruence of triangles | त्रिभुजों की सर्वांगसमता | congruence (geometry), isosceles triangle | सर्वांगसमता, समद्विबाहु
Quadrilaterals: parallelogram and midpoint theorem | चतुर्भुज: समांतर चतुर्भुज और मध्य-बिंदु प्रमेय | parallelogram, midpoint theorem | समांतर चतुर्भुज, मध्य बिंदु प्रमेय
Circles: chords and angles | वृत्त: जीवाएँ और कोण | chord (geometry), inscribed angle, cyclic quadrilateral | जीवा, चक्रीय चतुर्भुज
# Mensuration and statistics | क्षेत्रमिति और सांख्यिकी
Heron's formula | हीरोन का सूत्र | heron's formula | हीरोन
Surface areas and volumes: cone, sphere | पृष्ठीय क्षेत्रफल और आयतन: शंकु, गोला | cone, sphere, hemisphere, surface area | शंकु, गोला, अर्धगोला
Statistics: tables and graphs | सांख्यिकी: सारणी और ग्राफ़ | histogram, frequency polygon, statistics | आयतचित्र, बारंबारता बहुभुज, सांख्यिकी
"""
SYL[9, "science"] = """
# Matter | पदार्थ
States of matter and change of state | पदार्थ की अवस्थाएँ और अवस्था परिवर्तन | state of matter, evaporation, latent heat, sublimation | पदार्थ की अवस्था, वाष्पीकरण, गुप्त ऊष्मा, ऊर्ध्वपातन
Mixtures, solutions and separation | मिश्रण, विलयन और पृथक्करण | mixture, solution (chemistry), colloid, suspension | मिश्रण, विलयन, कोलॉइड, निलंबन
Atoms and molecules: mole concept | परमाणु और अणु: मोल संकल्पना | atom, molecule, mole (unit), atomic mass | परमाणु, अणु, मोल, परमाणु द्रव्यमान
Structure of the atom | परमाणु की संरचना | electron, proton, neutron, bohr model, valency, isotope | इलेक्ट्रॉन, प्रोटॉन, न्यूट्रॉन, संयोजकता, समस्थानिक
# Life | जीवन
The cell: basic unit of life | कोशिका: जीवन की मूल इकाई | cell (biology), organelle, mitochondrion, cell wall | कोशिका, कोशिकांग, माइटोकॉन्ड्रिया
Tissues in plants and animals | पौधों और जंतुओं के ऊतक | tissue (biology), meristem, epithelium | ऊतक, विभज्योतक, उपकला
Improving food resources | खाद्य संसाधनों में सुधार | crop yield, animal husbandry, fish farming | फ़सल उत्पादन, पशुपालन, मत्स्य पालन
# Motion, force and energy | गति, बल और ऊर्जा
Motion: distance, speed, acceleration | गति: दूरी, चाल, त्वरण | velocity, acceleration, displacement, equations of motion | वेग, त्वरण, विस्थापन
Newton's laws of motion | न्यूटन के गति के नियम | newton's laws of motion, inertia, momentum | न्यूटन, जड़त्व, संवेग
Gravitation and buoyancy | गुरुत्वाकर्षण और उत्प्लावकता | gravitation, gravitational acceleration, archimedes' principle, buoyancy | गुरुत्वाकर्षण, आर्किमिडीज़, उत्प्लावन
Work, energy and power | कार्य, ऊर्जा और शक्ति | work (physics), kinetic energy, potential energy, power (physics) | कार्य, गतिज ऊर्जा, स्थितिज ऊर्जा, शक्ति
Sound waves | ध्वनि तरंगें | sound, longitudinal wave, echo, ultrasound | ध्वनि, अनुदैर्ध्य तरंग, प्रतिध्वनि, पराश्रव्य
"""
SYL[9, "social"] = """
# History: India and the contemporary world 1 | इतिहास: भारत और समकालीन विश्व 1
The French Revolution | फ़्रांसीसी क्रांति | french revolution, bastille | फ़्रांसीसी क्रांति, बास्तील
Socialism and the Russian Revolution | समाजवाद और रूसी क्रांति | russian revolution, socialism, lenin | रूसी क्रांति, समाजवाद, लेनिन
Nazism and the rise of Hitler | नाज़ीवाद और हिटलर का उदय | nazism, adolf hitler, weimar republic | नाज़ीवाद, हिटलर
Forests and colonial rule | वन और औपनिवेशिक शासन | forest, colonialism, shifting cultivation | वन, उपनिवेशवाद, झूम खेती
Pastoralists | चरवाहे | pastoralism, nomad | चरवाहे, पशुचारण, घुमंतू
# Geography: contemporary India 1 | भूगोल: समकालीन भारत 1
India: size and location | भारत: आकार और स्थिति | tropic of cancer, standard meridian | कर्क रेखा, मानक याम्योत्तर
Physical features of India | भारत का भौतिक स्वरूप | himalayas, northern plains, peninsular plateau, western ghats | हिमालय, उत्तरी मैदान, प्रायद्वीपीय पठार, पश्चिमी घाट
Rivers and drainage | नदियाँ और अपवाह | drainage basin, ganges, river | अपवाह, गंगा, नदी
Climate of India: monsoon | भारत की जलवायु: मानसून | monsoon, climate of india | मानसून, जलवायु
Natural vegetation and wildlife | प्राकृतिक वनस्पति और वन्य जीवन | vegetation, biosphere reserve, mangrove | प्राकृतिक वनस्पति, जैवमंडल निचय
Population | जनसंख्या | population, census, population density | जनसंख्या, जनगणना, जनसंख्या घनत्व
# Political science: democratic politics 1 | राजनीति विज्ञान: लोकतांत्रिक राजनीति 1
What is democracy | लोकतंत्र क्या है | democracy | लोकतंत्र
How the Constitution was made | संविधान कैसे बना | constituent assembly, constitution of india, preamble | संविधान सभा, संविधान, प्रस्तावना
Elections | चुनाव | election commission of india, election, voting | निर्वाचन आयोग, चुनाव, मतदान
How institutions work | संस्थाएँ कैसे काम करती हैं | parliament of india, prime minister, president of india | संसद, प्रधानमंत्री, राष्ट्रपति
Democratic rights | लोकतांत्रिक अधिकार | fundamental rights, rights | मौलिक अधिकार, अधिकार
# Economics | अर्थशास्त्र
A village economy: factors of production | गाँव की अर्थव्यवस्था: उत्पादन के साधन | factors of production, capital, labour | उत्पादन के साधन, पूँजी, श्रम
People as a resource | संसाधन के रूप में लोग | human capital, unemployment | मानव पूँजी, बेरोज़गारी
Poverty | गरीबी | poverty, poverty line | गरीबी, निर्धनता, गरीबी रेखा
Food security | खाद्य सुरक्षा | food security, public distribution system, buffer stock | खाद्य सुरक्षा, सार्वजनिक वितरण प्रणाली
"""
SYL[9, "english"] = """
# Reading | पढ़ना
Unseen passages: factual and discursive | अपठित गद्यांश: तथ्यात्मक और विचारात्मक | reading comprehension | अपठित गद्यांश
Prose: stories and biographies | गद्य: कहानियाँ और जीवनियाँ | short story, biography | कहानी, जीवनी
Poetry: theme and poetic devices | कविता: भाव और काव्य युक्तियाँ | poetry, figure of speech, metaphor, simile | कविता, अलंकार, उपमा, रूपक
# Grammar | व्याकरण
Tenses | काल | tense, present perfect, past continuous | काल
Modals | मोडल क्रियाएँ | modal verb | मोडल
Subject-verb agreement | कर्ता-क्रिया सामंजस्य | subject-verb agreement, agreement (linguistics) | कर्ता क्रिया
Reported speech | अप्रत्यक्ष कथन | reported speech, indirect speech | अप्रत्यक्ष कथन
Determiners | निर्धारक | determiner | निर्धारक
# Writing | लिखना
Describing a person, place or event | व्यक्ति, स्थान या घटना का वर्णन | descriptive writing, description | वर्णन
Story writing | कहानी लेखन | story writing, narrative | कहानी लेखन
Diary entry and letter | डायरी और पत्र | diary, formal letter | डायरी, पत्र
"""
SYL[9, "hindi"] = """
# पढ़ना | पढ़ना
Unseen prose and poem | अपठित गद्यांश और पद्यांश | reading comprehension | अपठित गद्यांश, अपठित पद्यांश
Prose: stories, essays, memoirs | गद्य: कहानी, निबंध, संस्मरण | story, essay, memoir | कहानी, निबंध, संस्मरण, रेखाचित्र
Poetry: old and modern poets | कविता: प्राचीन और आधुनिक कवि | hindi poetry | कविता, दोहा, पद, भक्तिकाल
# व्याकरण | व्याकरण
Word formation: prefix, suffix, compound | शब्द निर्माण: उपसर्ग, प्रत्यय, समास | prefix, suffix, compound (linguistics) | उपसर्ग, प्रत्यय, समास
Sentence types by meaning | अर्थ के आधार पर वाक्य भेद | sentence | वाक्य भेद, विधानवाचक, प्रश्नवाचक
Figures of speech (alankar) | अलंकार | figure of speech, alliteration | अलंकार, अनुप्रास, यमक, श्लेष, उपमा
Sandhi | संधि | sandhi | संधि, स्वर संधि
# लेखन | लेखन
Letters: formal and informal | पत्र: औपचारिक और अनौपचारिक | letter | पत्र, औपचारिक पत्र
Paragraph, dialogue, notice, advertisement | अनुच्छेद, संवाद, सूचना, विज्ञापन | paragraph, advertisement | अनुच्छेद, संवाद, सूचना, विज्ञापन
"""
SYL[10, "maths"] = """
# Real numbers | वास्तविक संख्याएँ
Fundamental theorem of arithmetic: HCF and LCM by prime factors | अंकगणित की आधारभूत प्रमेय: अभाज्य गुणनखंड से म.स. और ल.स. | fundamental theorem of arithmetic, prime factorization, hcf, lcm | अंकगणित की आधारभूत प्रमेय, अभाज्य गुणनखंड, महत्तम समापवर्तक, लघुत्तम समापवर्त्य
Proving numbers irrational | संख्याओं को अपरिमेय सिद्ध करना | irrational number, square root of 2, proof by contradiction | अपरिमेय, विरोधाभास
# Algebra | बीजगणित
Zeroes of a polynomial and their link to coefficients | बहुपद के शून्यक और गुणांकों से संबंध | zero of a function, polynomial, quadratic polynomial | बहुपद, शून्यक, गुणांक
Pair of linear equations: graph, substitution, elimination | रैखिक समीकरण युग्म: ग्राफ़, प्रतिस्थापन, विलोपन | system of linear equations, substitution method, elimination | रैखिक समीकरण युग्म, प्रतिस्थापन, विलोपन
Quadratic equations: factorising and the formula | द्विघात समीकरण: गुणनखंड और सूत्र | quadratic equation, quadratic formula, discriminant | द्विघात समीकरण, द्विघाती सूत्र, विविक्तकर
Nature of roots | मूलों की प्रकृति | discriminant, real roots | मूलों की प्रकृति, विविक्तकर
Arithmetic progressions: nth term and sum | समांतर श्रेढ़ी: nवाँ पद और योग | arithmetic progression, common difference | समांतर श्रेढ़ी, सार्व अंतर
# Geometry | ज्यामिति
Similar triangles and the basic proportionality theorem | समरूप त्रिभुज और आधारभूत समानुपातिकता प्रमेय | similarity (geometry), intercept theorem, basic proportionality theorem | समरूप त्रिभुज, थेल्स, समानुपातिकता प्रमेय
Distance and section formulas | दूरी सूत्र और विभाजन सूत्र | distance formula, section formula, midpoint | दूरी सूत्र, विभाजन सूत्र, मध्य बिंदु
Tangents to a circle | वृत्त की स्पर्श रेखाएँ | tangent, tangent lines to circles | स्पर्श रेखा
# Trigonometry | त्रिकोणमिति
Trigonometric ratios and identities | त्रिकोणमितीय अनुपात और सर्वसमिकाएँ | trigonometric functions, sine, cosine, pythagorean trigonometric identity | त्रिकोणमिति, ज्या, कोज्या, त्रिकोणमितीय अनुपात
Heights and distances | ऊँचाई और दूरी | angle of elevation, angle of depression | उन्नयन कोण, अवनमन कोण
# Mensuration | क्षेत्रमिति
Areas of sectors and segments | त्रिज्यखंड और वृत्तखंड का क्षेत्रफल | circular sector, circular segment, arc length | त्रिज्यखंड, वृत्तखंड, चाप
Surface areas and volumes of combined solids | संयुक्त ठोसों का पृष्ठीय क्षेत्रफल और आयतन | surface area, volume, frustum, hemisphere | पृष्ठीय क्षेत्रफल, आयतन, छिन्नक, अर्धगोला
# Statistics and probability | सांख्यिकी और प्रायिकता
Mean, median and mode of grouped data | वर्गीकृत आँकड़ों का माध्य, माध्यक, बहुलक | mean, median, mode (statistics), grouped data | माध्य, माध्यक, बहुलक
Probability | प्रायिकता | probability, outcome (probability), event (probability theory) | प्रायिकता, घटना
"""
SYL[10, "science"] = """
# Chemical substances | रासायनिक पदार्थ
Chemical reactions and balancing equations | रासायनिक अभिक्रियाएँ और समीकरण संतुलन | chemical reaction, chemical equation, balanced equation | रासायनिक अभिक्रिया, रासायनिक समीकरण, संतुलित समीकरण
Types of reactions: combination, decomposition, displacement, redox | अभिक्रियाओं के प्रकार: संयोजन, वियोजन, विस्थापन, अपचयोपचय | redox, decomposition, displacement reaction, oxidation | संयोजन, वियोजन, विस्थापन, उपचयन, अपचयन
Acids, bases and the pH scale | अम्ल, क्षारक और pH स्केल | acid, base (chemistry), ph, indicator | अम्ल, क्षारक, क्षार, pH
Salts from acids and bases | अम्ल और क्षारक से लवण | salt (chemistry), baking soda, bleaching powder, plaster of paris | लवण, बेकिंग सोडा, विरंजक चूर्ण, प्लास्टर ऑफ़ पेरिस
Metals and non-metals: properties and reactivity | धातु और अधातु: गुण और अभिक्रियाशीलता | metal, nonmetal, reactivity series, ionic bond | धातु, अधातु, सक्रियता श्रेणी, आयनिक
Extracting metals and corrosion | धातुओं का निष्कर्षण और संक्षारण | metallurgy, ore, corrosion, alloy | धातुकर्म, अयस्क, संक्षारण, मिश्रधातु
Carbon compounds: covalent bonds and homologous series | कार्बन यौगिक: सहसंयोजी आबंध और समजातीय श्रेणी | covalent bond, hydrocarbon, homologous series, functional group | सहसंयोजी, हाइड्रोकार्बन, समजातीय श्रेणी, प्रकार्यात्मक समूह
Ethanol, ethanoic acid, soaps and detergents | एथेनॉल, एथेनॉइक अम्ल, साबुन और अपमार्जक | ethanol, acetic acid, soap, detergent, micelle | एथेनॉल, एथेनॉइक अम्ल, साबुन, अपमार्जक
# World of living | सजीव संसार
Life processes: nutrition and respiration | जैव प्रक्रम: पोषण और श्वसन | nutrition, photosynthesis, cellular respiration | पोषण, प्रकाश संश्लेषण, श्वसन
Life processes: transport and excretion | जैव प्रक्रम: परिवहन और उत्सर्जन | circulatory system, heart, nephron, excretion | परिवहन, हृदय, वृक्काणु, उत्सर्जन
Nervous system and the brain | तंत्रिका तंत्र और मस्तिष्क | nervous system, neuron, reflex arc, brain | तंत्रिका तंत्र, तंत्रिका कोशिका, प्रतिवर्ती क्रिया, मस्तिष्क
Hormones in animals and plants | जंतुओं और पौधों में हार्मोन | hormone, endocrine system, auxin, phototropism | हार्मोन, अंतःस्रावी, ऑक्सिन, प्रकाशानुवर्तन
Reproduction: asexual and sexual | जनन: अलैंगिक और लैंगिक | asexual reproduction, sexual reproduction, pollination, menstrual cycle | अलैंगिक जनन, लैंगिक जनन, परागण
Heredity and Mendel's experiments | आनुवंशिकता और मेंडल के प्रयोग | heredity, gregor mendel, dominance (genetics), sex determination | आनुवंशिकता, मेंडल, प्रभावी, लिंग निर्धारण
Our environment: food chains and ozone | हमारा पर्यावरण: आहार श्रृंखला और ओज़ोन | food chain, ecosystem, ozone layer, trophic level | आहार श्रृंखला, पारितंत्र, ओज़ोन, पोषी स्तर
# Natural phenomena | प्राकृतिक परिघटनाएँ
Reflection: spherical mirrors | परावर्तन: गोलीय दर्पण | spherical mirror, concave mirror, convex mirror, mirror formula | गोलीय दर्पण, अवतल दर्पण, उत्तल दर्पण
Refraction: lenses and refractive index | अपवर्तन: लेंस और अपवर्तनांक | refraction, refractive index, lens, snell's law | अपवर्तन, अपवर्तनांक, लेंस
The human eye and defects of vision | मानव नेत्र और दृष्टि दोष | human eye, myopia, hypermetropia, presbyopia | मानव नेत्र, निकट दृष्टि, दूर दृष्टि
Dispersion and scattering of light | प्रकाश का विक्षेपण और प्रकीर्णन | dispersion (optics), prism, rayleigh scattering, rainbow | विक्षेपण, प्रिज़्म, प्रकीर्णन, इंद्रधनुष
# Effects of current | विद्युत धारा के प्रभाव
Electric current, potential difference and Ohm's law | विद्युत धारा, विभवांतर और ओम का नियम | electric current, voltage, ohm's law, ammeter | विद्युत धारा, विभवांतर, ओम का नियम, अमीटर
Resistance, resistivity and resistors in series and parallel | प्रतिरोध, प्रतिरोधकता और श्रेणी-पार्श्व क्रम | electrical resistance, resistivity, series and parallel circuits | प्रतिरोध, प्रतिरोधकता, श्रेणीक्रम, पार्श्वक्रम
Heating effect and electric power | तापीय प्रभाव और विद्युत शक्ति | joule heating, electric power, kilowatt-hour | तापीय प्रभाव, विद्युत शक्ति, किलोवाट घंटा
Magnetic field of a current | धारा का चुंबकीय क्षेत्र | magnetic field, solenoid, right-hand rule | चुंबकीय क्षेत्र, परिनालिका, दक्षिण हस्त
Force on a current, motors and domestic circuits | धारा पर बल, मोटर और घरेलू परिपथ | electric motor, fleming's left-hand rule, earthing | विद्युत मोटर, फ्लेमिंग, भूसंपर्क
"""
SYL[10, "social"] = """
# History: India and the contemporary world 2 | इतिहास: भारत और समकालीन विश्व 2
Nationalism in Europe | यूरोप में राष्ट्रवाद | nationalism, unification of germany, unification of italy | राष्ट्रवाद, जर्मनी का एकीकरण, इटली का एकीकरण
Nationalism in India | भारत में राष्ट्रवाद | non-cooperation movement, civil disobedience movement, salt march, mahatma gandhi | असहयोग आंदोलन, सविनय अवज्ञा, नमक सत्याग्रह, गांधी
The making of a global world | वैश्विक दुनिया का बनना | globalization, silk road, great depression | वैश्वीकरण, रेशम मार्ग, महामंदी
The age of industrialisation | औद्योगीकरण का युग | industrial revolution, factory | औद्योगिक क्रांति, कारख़ाना
Print culture and the modern world | मुद्रण संस्कृति और आधुनिक दुनिया | printing press, gutenberg | छापाखाना, मुद्रण
# Geography: contemporary India 2 | भूगोल: समकालीन भारत 2
Resources and development: soils | संसाधन और विकास: मृदा | resource, soil, alluvial soil, soil erosion | संसाधन, मृदा, जलोढ़ मृदा, मृदा अपरदन
Forests and wildlife | वन और वन्य जीव संसाधन | forest conservation, project tiger, chipko movement | वन संरक्षण, प्रोजेक्ट टाइगर, चिपको
Water resources: dams and rainwater harvesting | जल संसाधन: बाँध और वर्षा जल संचयन | dam, rainwater harvesting, multipurpose project | बाँध, वर्षा जल संग्रहण, बहुउद्देशीय परियोजना
Agriculture: crops and cropping seasons | कृषि: फ़सलें और फ़सल ऋतुएँ | kharif crop, rabi crop, agriculture in india | खरीफ़, रबी, कृषि
Minerals and energy resources | खनिज और ऊर्जा संसाधन | mineral, coal, non-conventional energy | खनिज, कोयला, गैर-परंपरागत ऊर्जा
Manufacturing industries | विनिर्माण उद्योग | manufacturing, cotton textile, iron and steel industry | विनिर्माण उद्योग, सूती वस्त्र, लोहा इस्पात
Lifelines of the economy: transport and trade | अर्थव्यवस्था की जीवन रेखाएँ: परिवहन और व्यापार | transport, railway, national highway, international trade | परिवहन, रेलवे, राष्ट्रीय राजमार्ग, व्यापार
# Political science: democratic politics 2 | राजनीति विज्ञान: लोकतांत्रिक राजनीति 2
Power sharing | सत्ता की साझेदारी | power sharing, belgium, sri lanka | सत्ता की साझेदारी, बेल्जियम, श्रीलंका
Federalism | संघवाद | federalism, decentralization, union list | संघवाद, विकेंद्रीकरण, संघ सूची
Gender, religion and caste in politics | राजनीति में लिंग, धर्म और जाति | gender, communalism, caste | लैंगिक, सांप्रदायिकता, जाति
Political parties | राजनीतिक दल | political party, multi-party system | राजनीतिक दल, बहुदलीय
Outcomes of democracy | लोकतंत्र के परिणाम | democracy, accountability | लोकतंत्र, उत्तरदायित्व
# Economics: understanding economic development | अर्थशास्त्र: आर्थिक विकास की समझ
Development: income and other goals | विकास: आय और दूसरे लक्ष्य | economic development, per capita income, human development index | विकास, प्रति व्यक्ति आय, मानव विकास सूचकांक
Sectors of the economy | अर्थव्यवस्था के क्षेत्रक | primary sector, secondary sector, tertiary sector, gross domestic product | प्राथमिक क्षेत्रक, द्वितीयक क्षेत्रक, तृतीयक क्षेत्रक, सकल घरेलू उत्पाद
Money and credit | मुद्रा और साख | money, credit, self-help group, bank | मुद्रा, साख, स्वयं सहायता समूह, बैंक
Globalisation and the Indian economy | वैश्वीकरण और भारतीय अर्थव्यवस्था | globalization, multinational corporation, liberalisation | वैश्वीकरण, बहुराष्ट्रीय कंपनी, उदारीकरण
Consumer rights | उपभोक्ता अधिकार | consumer protection, consumer rights | उपभोक्ता अधिकार, उपभोक्ता संरक्षण
"""
SYL[10, "english"] = """
# Reading | पढ़ना
Unseen passages and case-based reading | अपठित गद्यांश और केस-आधारित पठन | reading comprehension | अपठित गद्यांश
Prose: stories, biographies, plays | गद्य: कहानियाँ, जीवनियाँ, नाटक | short story, biography, play (theatre) | कहानी, जीवनी, नाटक
Poetry: theme, tone and poetic devices | कविता: भाव, स्वर और काव्य युक्तियाँ | poetry, figure of speech, personification, imagery | कविता, अलंकार, मानवीकरण
# Grammar | व्याकरण
Tenses | काल | tense | काल
Modals | मोडल क्रियाएँ | modal verb | मोडल
Subject-verb agreement | कर्ता-क्रिया सामंजस्य | subject-verb agreement | कर्ता क्रिया
Reported speech: statements, questions, orders | अप्रत्यक्ष कथन: कथन, प्रश्न, आदेश | reported speech, indirect speech | अप्रत्यक्ष कथन
Determiners and error correction | निर्धारक और त्रुटि सुधार | determiner, error correction | निर्धारक, त्रुटि
# Writing | लिखना
Formal letters: complaint, enquiry, order | औपचारिक पत्र: शिकायत, पूछताछ, आदेश | formal letter, letter of complaint | औपचारिक पत्र, शिकायती पत्र
Analytical paragraph from a chart | चार्ट से विश्लेषणात्मक अनुच्छेद | analytical paragraph, data interpretation | विश्लेषणात्मक अनुच्छेद
"""
SYL[10, "hindi"] = """
# पढ़ना | पढ़ना
Unseen prose and poem | अपठित गद्यांश और पद्यांश | reading comprehension | अपठित गद्यांश, अपठित पद्यांश
Prose lessons | गद्य खंड | hindi prose, story | गद्य, कहानी, निबंध, संस्मरण
Poetry lessons | काव्य खंड | hindi poetry | कविता, काव्य, पद, सवैया
# व्याकरण | व्याकरण
Sentence types by structure: simple, compound, complex | रचना के आधार पर वाक्य भेद: सरल, संयुक्त, मिश्र | simple sentence, complex sentence, compound sentence | सरल वाक्य, संयुक्त वाक्य, मिश्र वाक्य
Voice (vachya) | वाच्य | grammatical voice, passive voice | वाच्य, कर्तृवाच्य, कर्मवाच्य, भाववाच्य
Parsing words (pad parichay) | पद परिचय | part of speech | पद परिचय, पद
Rasa | रस | rasa (aesthetics) | रस, श्रृंगार, करुण, वीर, हास्य
Idioms | मुहावरे | idiom | मुहावरा, मुहावरे
Figures of speech (alankar) | अलंकार | figure of speech | अलंकार, उत्प्रेक्षा, अतिशयोक्ति, मानवीकरण
# लेखन | लेखन
Letter and e-mail writing | पत्र और ई-मेल लेखन | letter, email | पत्र, ई-मेल
Paragraph, notice, advertisement, short story | अनुच्छेद, सूचना, विज्ञापन, लघुकथा | paragraph, advertisement, short story | अनुच्छेद, सूचना, विज्ञापन, लघुकथा
"""

# =========================================================================================== Classes 11-12
SYL[11, "physics"] = """
# Measurement and motion | माप और गति
Units, dimensions and errors | मात्रक, विमाएँ और त्रुटियाँ | si unit, dimensional analysis, significant figures, measurement uncertainty | मात्रक, विमीय विश्लेषण, सार्थक अंक, त्रुटि
Motion in a straight line | सरल रेखा में गति | kinematics, velocity, acceleration, equations of motion | शुद्धगतिकी, वेग, त्वरण, गति के समीकरण
Vectors and motion in a plane | सदिश और समतल में गति | euclidean vector, projectile motion, circular motion | सदिश, प्रक्षेप्य गति, वृत्तीय गति
Laws of motion and friction | गति के नियम और घर्षण | newton's laws of motion, friction, momentum, centripetal force | न्यूटन, घर्षण, संवेग, अभिकेंद्र बल
Work, energy and power | कार्य, ऊर्जा और शक्ति | work (physics), work-energy theorem, conservation of energy, elastic collision | कार्य, ऊर्जा संरक्षण, संघट्ट
Rotational motion and torque | घूर्णी गति और बल आघूर्ण | torque, moment of inertia, angular momentum, centre of mass | बल आघूर्ण, जड़त्व आघूर्ण, कोणीय संवेग, द्रव्यमान केंद्र
Gravitation | गुरुत्वाकर्षण | newton's law of universal gravitation, kepler's laws, escape velocity, satellite | गुरुत्वाकर्षण, केप्लर, पलायन वेग, उपग्रह
# Properties of matter | द्रव्य के गुण
Elasticity of solids | ठोसों की प्रत्यास्थता | elasticity (physics), young's modulus, hooke's law, stress (mechanics) | प्रत्यास्थता, यंग गुणांक, हुक, प्रतिबल
Fluids: pressure, viscosity, surface tension | तरल: दाब, श्यानता, पृष्ठ तनाव | pascal's law, bernoulli's principle, viscosity, surface tension | पास्कल, बर्नूली, श्यानता, पृष्ठ तनाव
Heat: expansion, calorimetry, heat transfer | ऊष्मा: प्रसार, कैलोरीमिति, ऊष्मा स्थानांतरण | thermal expansion, specific heat capacity, calorimetry, thermal conduction | तापीय प्रसार, विशिष्ट ऊष्मा, कैलोरीमिति, ऊष्मा चालन
Thermodynamics | ऊष्मागतिकी | thermodynamics, first law of thermodynamics, heat engine, entropy | ऊष्मागतिकी, ऊष्मा इंजन, एन्ट्रॉपी
Kinetic theory of gases | गैसों का अणुगति सिद्धांत | kinetic theory of gases, ideal gas law, mean free path | अणुगति सिद्धांत, आदर्श गैस
# Oscillations and waves | दोलन और तरंगें
Simple harmonic motion | सरल आवर्त गति | simple harmonic motion, pendulum, oscillation | सरल आवर्त गति, लोलक, दोलन
Waves: speed, superposition, standing waves, beats | तरंगें: चाल, अध्यारोपण, अप्रगामी तरंगें, विस्पंद | wave, superposition principle, standing wave, beat (acoustics), doppler effect | तरंग, अध्यारोपण, अप्रगामी, विस्पंद, डॉप्लर
"""
SYL[11, "chemistry"] = """
# Basic ideas | मूल संकल्पनाएँ
Mole concept and stoichiometry | मोल संकल्पना और रससमीकरणमिति | mole (unit), stoichiometry, molar mass, empirical formula | मोल, रससमीकरणमिति, मोलर द्रव्यमान, मूलानुपाती सूत्र
Structure of the atom: quantum numbers and orbitals | परमाणु संरचना: क्वांटम संख्याएँ और कक्षक | atomic orbital, quantum number, aufbau principle, electron configuration | कक्षक, क्वांटम संख्या, आफ़बाउ, इलेक्ट्रॉनिक विन्यास
Periodic table and periodic trends | आवर्त सारणी और आवर्तिता | periodic table, ionization energy, electronegativity, atomic radius | आवर्त सारणी, आयनन ऊर्जा, विद्युत ऋणात्मकता, परमाणु त्रिज्या
Chemical bonding: VSEPR, hybridisation, MO theory | रासायनिक आबंधन: VSEPR, संकरण, अणु कक्षक सिद्धांत | chemical bond, vsepr theory, orbital hybridisation, molecular orbital theory | रासायनिक आबंध, संकरण, अणु कक्षक
# Energy and equilibrium | ऊर्जा और साम्य
Chemical thermodynamics: enthalpy, entropy, Gibbs energy | रासायनिक ऊष्मागतिकी: एन्थैल्पी, एन्ट्रॉपी, गिब्स ऊर्जा | enthalpy, hess's law, gibbs free energy, entropy | एन्थैल्पी, हेस, गिब्स ऊर्जा, एन्ट्रॉपी
Chemical equilibrium and Le Chatelier | रासायनिक साम्य और ला-शातेलिए | chemical equilibrium, equilibrium constant, le chatelier's principle | रासायनिक साम्य, साम्य स्थिरांक, ला शातेलिए
Ionic equilibrium: pH, buffers, solubility product | आयनिक साम्य: pH, बफ़र, विलेयता गुणनफल | ph, buffer solution, solubility equilibrium, acid dissociation constant | pH, बफ़र, विलेयता गुणनफल
Redox reactions and oxidation numbers | अपचयोपचय अभिक्रियाएँ और ऑक्सीकरण संख्या | redox, oxidation state | अपचयोपचय, ऑक्सीकरण संख्या, ऑक्सीकरण अवस्था
# Organic chemistry | कार्बनिक रसायन
Naming organic compounds (IUPAC) and isomerism | कार्बनिक यौगिकों का नामकरण (IUPAC) और समावयवता | iupac nomenclature of organic chemistry, isomer | आईयूपीएसी, समावयवता
Electron effects and reaction mechanisms | इलेक्ट्रॉनिक प्रभाव और अभिक्रिया क्रियाविधि | inductive effect, resonance (chemistry), carbocation, nucleophile | प्रेरणिक प्रभाव, अनुनाद, कार्बधनायन, नाभिकस्नेही
Purifying and testing organic compounds | कार्बनिक यौगिकों का शोधन और परीक्षण | chromatography, distillation, lassaigne's test | वर्णलेखन, आसवन, लैसें
Hydrocarbons: alkanes, alkenes, alkynes, benzene | हाइड्रोकार्बन: ऐल्केन, ऐल्कीन, ऐल्काइन, बेंज़ीन | alkane, alkene, alkyne, benzene, aromaticity | ऐल्केन, ऐल्कीन, ऐल्काइन, बेंज़ीन, ऐरोमैटिक
"""
SYL[11, "biology"] = """
# Diversity of living organisms | जीव जगत में विविधता
Classification: five kingdoms, viruses | वर्गीकरण: पाँच जगत, वायरस | five-kingdom classification, monera, protista, virus, taxonomy | पाँच जगत, मोनेरा, प्रोटिस्टा, विषाणु, वर्गिकी
Plant kingdom | वनस्पति जगत | algae, bryophyte, pteridophyte, gymnosperm, angiosperm | शैवाल, ब्रायोफ़ाइटा, टेरिडोफ़ाइटा, अनावृतबीजी, आवृतबीजी
Animal kingdom | जंतु जगत | phylum, chordate, arthropod, coelom | संघ, कॉर्डेटा, आर्थ्रोपोडा, देहगुहा
# Structure of plants and animals | पौधों और जंतुओं की संरचना
Morphology of flowering plants | पुष्पी पादपों की आकारिकी | plant morphology, inflorescence, floral formula | आकारिकी, पुष्पक्रम, पुष्प सूत्र
Anatomy of flowering plants | पुष्पी पादपों का शारीर | plant anatomy, vascular bundle, secondary growth | शारीर, संवहन बंडल, द्वितीयक वृद्धि
Animal tissues and the frog or cockroach | जंतु ऊतक और मेंढक या तिलचट्टा | animal tissue, epithelium, connective tissue, cockroach | जंतु ऊतक, उपकला, संयोजी ऊतक, तिलचट्टा
# Cell | कोशिका
Cell: structure and organelles | कोशिका: संरचना और कोशिकांग | cell (biology), prokaryote, eukaryote, endoplasmic reticulum | कोशिका, प्रोकैरियोटिक, यूकैरियोटिक, अंतर्द्रव्यी जालिका
Biomolecules and enzymes | जैव अणु और एंजाइम | biomolecule, enzyme, protein, nucleic acid | जैव अणु, एंजाइम, प्रोटीन, न्यूक्लिक अम्ल
Cell cycle: mitosis and meiosis | कोशिका चक्र: समसूत्री और अर्धसूत्री विभाजन | cell cycle, mitosis, meiosis | कोशिका चक्र, समसूत्री, अर्धसूत्री
# Plant physiology | पादप कार्यिकी
Photosynthesis in higher plants | उच्च पादपों में प्रकाश संश्लेषण | photosynthesis, calvin cycle, c4 carbon fixation, light-dependent reactions | प्रकाश संश्लेषण, केल्विन चक्र, C4
Respiration in plants | पादपों में श्वसन | glycolysis, citric acid cycle, electron transport chain, fermentation | ग्लाइकोलाइसिस, क्रेब्स चक्र, किण्वन
Plant growth and plant hormones | पादप वृद्धि और पादप हार्मोन | plant hormone, auxin, gibberellin, cytokinin, photoperiodism | पादप हार्मोन, ऑक्सिन, जिबरेलिन, साइटोकाइनिन
# Human physiology | मानव शरीर क्रिया विज्ञान
Breathing and exchange of gases | श्वसन और गैसों का विनिमय | respiratory system, lung, alveolus, haemoglobin | श्वसन तंत्र, फेफड़ा, कूपिका, हीमोग्लोबिन
Body fluids and circulation | शरीर द्रव और परिसंचरण | blood, heart, cardiac cycle, blood group | रक्त, हृदय, हृद चक्र, रक्त समूह
Excretion | उत्सर्जन | kidney, nephron, urea, dialysis | वृक्क, वृक्काणु, यूरिया, अपोहन
Locomotion and movement | गमन और संचलन | skeletal muscle, muscle contraction, skeleton, joint | कंकाल पेशी, पेशी संकुचन, कंकाल, संधि
Neural control and coordination | तंत्रिकीय नियंत्रण और समन्वय | neuron, synapse, action potential, brain | तंत्रिका कोशिका, सिनैप्स, क्रिया विभव, मस्तिष्क
Chemical coordination: hormones | रासायनिक समन्वय: हार्मोन | endocrine gland, hormone, pituitary gland, thyroid | अंतःस्रावी ग्रंथि, हार्मोन, पीयूष ग्रंथि, थायरॉइड
"""
SYL[11, "maths"] = """
# Sets and functions | समुच्चय और फलन
Sets and Venn diagrams | समुच्चय और वेन आरेख | set (mathematics), venn diagram, subset | समुच्चय, वेन आरेख, उपसमुच्चय
Relations and functions | संबंध और फलन | relation (mathematics), function (mathematics), domain of a function | संबंध, फलन, प्रांत
Trigonometric functions | त्रिकोणमितीय फलन | trigonometric functions, radian, trigonometric identities | त्रिकोणमितीय फलन, रेडियन
# Algebra | बीजगणित
Complex numbers | सम्मिश्र संख्याएँ | complex number, imaginary unit, argand diagram | सम्मिश्र संख्या, काल्पनिक, आर्गण्ड
Linear inequalities | रैखिक असमिकाएँ | linear inequality, inequality (mathematics) | रैखिक असमिका, असमिका
Permutations and combinations | क्रमचय और संचय | permutation, combination, factorial | क्रमचय, संचय, क्रमगुणित
Binomial theorem | द्विपद प्रमेय | binomial theorem, pascal's triangle | द्विपद प्रमेय, पास्कल त्रिभुज
Sequences and series: AP, GP | अनुक्रम और श्रेणी: समांतर, गुणोत्तर | geometric progression, arithmetic progression, series (mathematics) | गुणोत्तर श्रेढ़ी, समांतर श्रेढ़ी, श्रेणी
# Coordinate geometry | निर्देशांक ज्यामिति
Straight lines | सरल रेखाएँ | slope, linear equation, line (geometry) | ढाल, सरल रेखा
Conic sections: circle, parabola, ellipse, hyperbola | शंकु परिच्छेद: वृत्त, परवलय, दीर्घवृत्त, अतिपरवलय | conic section, parabola, ellipse, hyperbola | शंकु परिच्छेद, परवलय, दीर्घवृत्त, अतिपरवलय
Three-dimensional geometry: first look | त्रिविमीय ज्यामिति: परिचय | three-dimensional space, coordinate system | त्रिविमीय, निर्देशांक
# Calculus | कलन
Limits and derivatives | सीमा और अवकलज | limit (mathematics), derivative | सीमा, अवकलज
# Statistics and probability | सांख्यिकी और प्रायिकता
Variance and standard deviation | प्रसरण और मानक विचलन | variance, standard deviation, mean absolute deviation | प्रसरण, मानक विचलन, माध्य विचलन
Probability: events and axioms | प्रायिकता: घटनाएँ और अभिगृहीत | probability, sample space, probability axioms | प्रायिकता, प्रतिदर्श समष्टि
"""
SYL[11, "english"] = """
# Reading | पढ़ना
Unseen passages | अपठित गद्यांश | reading comprehension | अपठित गद्यांश
Note-making and summarising | नोट्स बनाना और सारांश | note-taking, summary | सारांश, नोट्स
Prose and drama | गद्य और नाटक | short story, drama, play (theatre) | कहानी, नाटक
Poetry | कविता | poetry, figure of speech | कविता, अलंकार
# Writing | लिखना
Notice, poster and advertisement | सूचना, पोस्टर और विज्ञापन | notice, poster, advertisement | सूचना, पोस्टर, विज्ञापन
Speech and debate | भाषण और वाद-विवाद | speech, debate | भाषण, वाद-विवाद
# Grammar | व्याकरण
Tenses, clauses, modals and transformation | काल, उपवाक्य, मोडल और वाक्य परिवर्तन | tense, clause, modal verb | काल, उपवाक्य
"""
SYL[11, "hindi"] = """
# पढ़ना | पढ़ना
Unseen passage and poem | अपठित गद्यांश और पद्यांश | reading comprehension | अपठित
Prose lessons | गद्य खंड | hindi prose | गद्य, कहानी, निबंध
Poetry lessons | काव्य खंड | hindi poetry | कविता, काव्य
# लेखन और जनसंचार | लेखन और जनसंचार
Mass media and journalism | जनसंचार माध्यम और पत्रकारिता | mass media, journalism | जनसंचार, पत्रकारिता, समाचार
Writing for newspapers: news, feature, article | समाचार पत्र के लिए लेखन: समाचार, फ़ीचर, आलेख | news, feature story | समाचार, फ़ीचर, आलेख
Letters and applications | पत्र और आवेदन | formal letter | पत्र, आवेदन पत्र
Creative writing: poem, story, play | रचनात्मक लेखन: कविता, कहानी, नाटक | creative writing | रचनात्मक लेखन, कहानी लेखन
"""
SYL[12, "physics"] = """
# Electrostatics | स्थिरवैद्युतिकी
Electric charge, Coulomb's law and electric field | विद्युत आवेश, कूलॉम का नियम और विद्युत क्षेत्र | electric charge, coulomb's law, electric field, electric dipole | विद्युत आवेश, कूलॉम, विद्युत क्षेत्र, द्विध्रुव
Gauss's law | गॉस का नियम | gauss's law, electric flux | गॉस, विद्युत फ़्लक्स
Electric potential and capacitors | विद्युत विभव और संधारित्र | electric potential, capacitor, capacitance, dielectric | विद्युत विभव, संधारित्र, धारिता, परावैद्युत
# Current electricity | धारा विद्युत
Ohm's law, drift velocity and resistivity | ओम का नियम, अपवाह वेग और प्रतिरोधकता | ohm's law, drift velocity, resistivity, electrical resistance | ओम का नियम, अपवाह वेग, प्रतिरोधकता
Cells, EMF and Kirchhoff's rules | सेल, विद्युत वाहक बल और किरखोफ़ के नियम | electromotive force, internal resistance, kirchhoff's circuit laws, wheatstone bridge | विद्युत वाहक बल, आंतरिक प्रतिरोध, किरखोफ़, व्हीटस्टोन
# Magnetism | चुंबकत्व
Magnetic force on moving charges; Biot-Savart and Ampere | गतिमान आवेश पर चुंबकीय बल; बायो-सावर्ट और ऐम्पियर | lorentz force, biot–savart law, ampère's circuital law, cyclotron, galvanometer | लॉरेंज बल, बायो सावर्ट, ऐम्पियर, साइक्लोट्रॉन, गैल्वेनोमीटर
Magnetism and matter | चुंबकत्व और द्रव्य | magnetic dipole, diamagnetism, paramagnetism, ferromagnetism, earth's magnetic field | चुंबकीय द्विध्रुव, प्रतिचुंबकीय, अनुचुंबकीय, लौहचुंबकीय
Electromagnetic induction | वैद्युतचुंबकीय प्रेरण | electromagnetic induction, faraday's law of induction, lenz's law, inductance | वैद्युतचुंबकीय प्रेरण, फ़ैराडे, लेंज़, प्रेरकत्व
Alternating current, LCR circuits and transformers | प्रत्यावर्ती धारा, LCR परिपथ और ट्रांसफ़ॉर्मर | alternating current, rlc circuit, resonance, transformer, impedance | प्रत्यावर्ती धारा, अनुनाद, ट्रांसफ़ॉर्मर, प्रतिबाधा
Electromagnetic waves and the spectrum | वैद्युतचुंबकीय तरंगें और स्पेक्ट्रम | electromagnetic radiation, electromagnetic spectrum, displacement current | वैद्युतचुंबकीय तरंग, वैद्युतचुंबकीय स्पेक्ट्रम, विस्थापन धारा
# Optics | प्रकाशिकी
Ray optics: mirrors, lenses, prisms | किरण प्रकाशिकी: दर्पण, लेंस, प्रिज़्म | lens, total internal reflection, optical fiber, prism | लेंस, पूर्ण आंतरिक परावर्तन, प्रकाशिक तंतु, प्रिज़्म
Optical instruments: microscope and telescope | प्रकाशिक यंत्र: सूक्ष्मदर्शी और दूरदर्शी | microscope, telescope, magnification | सूक्ष्मदर्शी, दूरदर्शी, आवर्धन
Wave optics: interference, diffraction, polarisation | तरंग प्रकाशिकी: व्यतिकरण, विवर्तन, ध्रुवण | huygens–fresnel principle, young's interference experiment, diffraction, polarization (waves) | हाइगेंस, व्यतिकरण, विवर्तन, ध्रुवण
# Modern physics | आधुनिक भौतिकी
Photoelectric effect and matter waves | प्रकाश विद्युत प्रभाव और द्रव्य तरंगें | photoelectric effect, photon, de broglie wavelength, wave–particle duality | प्रकाश विद्युत प्रभाव, फ़ोटॉन, दे ब्रॉग्ली
Atoms: Rutherford and Bohr models, spectra | परमाणु: रदरफ़र्ड और बोर मॉडल, स्पेक्ट्रम | rutherford model, bohr model, hydrogen spectral series | रदरफ़र्ड, बोर मॉडल, हाइड्रोजन स्पेक्ट्रम
Nuclei: binding energy, fission, fusion | नाभिक: बंधन ऊर्जा, विखंडन, संलयन | nuclear binding energy, nuclear fission, nuclear fusion, radioactive decay | बंधन ऊर्जा, नाभिकीय विखंडन, नाभिकीय संलयन, रेडियोऐक्टिवता
Semiconductors: diodes and rectifiers | अर्धचालक: डायोड और दिष्टकारी | semiconductor, p–n junction, diode, rectifier | अर्धचालक, p-n संधि, डायोड, दिष्टकारी
"""
SYL[12, "chemistry"] = """
# Physical chemistry | भौतिक रसायन
Solutions: concentration and colligative properties | विलयन: सांद्रता और अणुसंख्य गुणधर्म | molality, raoult's law, colligative properties, osmotic pressure | मोललता, राउल्ट, अणुसंख्य गुणधर्म, परासरण दाब
Electrochemistry: cells, Nernst equation, conductance | वैद्युत रसायन: सेल, नेर्न्स्ट समीकरण, चालकता | electrochemistry, galvanic cell, nernst equation, electrolysis, molar conductivity | वैद्युत रसायन, गैल्वेनी सेल, नेर्न्स्ट, विद्युत अपघटन
Chemical kinetics: rate, order, activation energy | रासायनिक बलगतिकी: वेग, कोटि, सक्रियण ऊर्जा | reaction rate, rate equation, half-life, activation energy, arrhenius equation | अभिक्रिया वेग, कोटि, अर्धायु, सक्रियण ऊर्जा, आरेनियस
# Inorganic chemistry | अकार्बनिक रसायन
d- and f-block elements | d- और f-ब्लॉक तत्व | transition metal, lanthanide, actinide, potassium permanganate | संक्रमण तत्व, लैंथेनाइड, ऐक्टिनाइड, पोटैशियम परमैंगनेट
Coordination compounds | उपसहसंयोजन यौगिक | coordination complex, ligand, crystal field theory, werner | उपसहसंयोजन यौगिक, लिगैंड, क्रिस्टल क्षेत्र, वर्नर
# Organic chemistry | कार्बनिक रसायन
Haloalkanes and haloarenes: SN1, SN2 | हैलोऐल्केन और हैलोऐरीन: SN1, SN2 | haloalkane, nucleophilic substitution, sn1 reaction, sn2 reaction, chirality | हैलोऐल्केन, नाभिकस्नेही प्रतिस्थापन, किरैलता
Alcohols, phenols and ethers | ऐल्कोहॉल, फ़ीनॉल और ईथर | alcohol (chemistry), phenol, ether | ऐल्कोहॉल, फ़ीनॉल, ईथर
Aldehydes, ketones and carboxylic acids | ऐल्डिहाइड, कीटोन और कार्बोक्सिलिक अम्ल | aldehyde, ketone, carboxylic acid, aldol reaction | ऐल्डिहाइड, कीटोन, कार्बोक्सिलिक अम्ल, ऐल्डोल
Amines and diazonium salts | ऐमीन और डाइऐज़ोनियम लवण | amine, diazonium compound | ऐमीन, डाइऐज़ोनियम
Biomolecules: carbohydrates, proteins, nucleic acids, vitamins | जैव अणु: कार्बोहाइड्रेट, प्रोटीन, न्यूक्लिक अम्ल, विटामिन | carbohydrate, glucose, protein, amino acid, dna, vitamin | कार्बोहाइड्रेट, ग्लूकोस, प्रोटीन, ऐमीनो अम्ल, डीएनए, विटामिन
"""
SYL[12, "biology"] = """
# Reproduction | जनन
Sexual reproduction in flowering plants | पुष्पी पादपों में लैंगिक जनन | pollination, double fertilization, pollen, embryo sac | परागण, द्विनिषेचन, परागकण, भ्रूणकोश
Human reproduction | मानव जनन | spermatogenesis, oogenesis, menstrual cycle, placenta | शुक्राणुजनन, अंडजनन, आर्तव चक्र, अपरा
Reproductive health | जनन स्वास्थ्य | reproductive health, contraception, sexually transmitted infection, in vitro fertilisation | जनन स्वास्थ्य, गर्भनिरोधक, यौन संचारित रोग
# Genetics and evolution | आनुवंशिकी और विकास
Mendelian inheritance and its exceptions | मेंडल की वंशागति और उसके अपवाद | mendelian inheritance, incomplete dominance, codominance, linkage (genetics) | मेंडल, अपूर्ण प्रभाविता, सहप्रभाविता, सहलग्नता
Sex determination and genetic disorders | लिंग निर्धारण और आनुवंशिक विकार | sex-determination system, haemophilia, down syndrome, pedigree chart | लिंग निर्धारण, हीमोफ़ीलिया, डाउन सिंड्रोम, वंशावली
DNA, replication, transcription, translation | डीएनए, प्रतिकृतिकरण, अनुलेखन, स्थानांतरण | dna replication, transcription (biology), translation (biology), genetic code | डीएनए, प्रतिकृति, अनुलेखन, आनुवंशिक कूट
Gene regulation and the human genome | जीन नियमन और मानव जीनोम | lac operon, human genome project, dna fingerprinting | लैक ओपेरॉन, मानव जीनोम, डीएनए फ़िंगरप्रिंटिंग
Evolution | विकास | evolution, natural selection, charles darwin, hardy–weinberg principle, human evolution | विकास, प्राकृतिक वरण, डार्विन, हार्डी-वेनबर्ग
# Biology and human welfare | जीव विज्ञान और मानव कल्याण
Human health and disease | मानव स्वास्थ्य और रोग | immune system, antibody, malaria, cancer, drug abuse | प्रतिरक्षा, प्रतिरक्षी, मलेरिया, कैंसर
Microbes in human welfare | मानव कल्याण में सूक्ष्मजीव | microorganism, antibiotic, biogas, sewage treatment, biofertilizer | सूक्ष्मजीव, प्रतिजैविक, बायोगैस, जैव उर्वरक
# Biotechnology | जैव प्रौद्योगिकी
Biotechnology: tools and processes | जैव प्रौद्योगिकी: औज़ार और प्रक्रियाएँ | recombinant dna, restriction enzyme, plasmid, polymerase chain reaction, gel electrophoresis | पुनर्योगज डीएनए, प्रतिबंधन एंजाइम, प्लाज़्मिड, पीसीआर
Biotechnology in farming and medicine | खेती और चिकित्सा में जैव प्रौद्योगिकी | genetically modified crops, bt cotton, gene therapy, insulin | आनुवंशिक रूपांतरित, बीटी कपास, जीन चिकित्सा, इंसुलिन
# Ecology | पारिस्थितिकी
Organisms and populations | जीव और समष्टियाँ | population ecology, mutualism, predation, parasitism | समष्टि, सहोपकारिता, परभक्षण, परजीविता
Ecosystem: energy flow and pyramids | पारितंत्र: ऊर्जा प्रवाह और पिरामिड | ecosystem, energy flow (ecology), ecological pyramid, ecological succession | पारितंत्र, ऊर्जा प्रवाह, पारिस्थितिक पिरामिड, अनुक्रमण
Biodiversity and its conservation | जैव विविधता और उसका संरक्षण | biodiversity, biodiversity hotspot, in situ conservation, extinction | जैव विविधता, हॉटस्पॉट, स्वस्थाने संरक्षण, विलुप्ति
"""
SYL[12, "maths"] = """
# Relations, functions and algebra | संबंध, फलन और बीजगणित
Relations and functions: kinds, composition, inverse | संबंध और फलन: प्रकार, संयोजन, प्रतिलोम | equivalence relation, bijection, injective function, inverse function | तुल्यता संबंध, एकैकी, आच्छादक, प्रतिलोम फलन
Inverse trigonometric functions | प्रतिलोम त्रिकोणमितीय फलन | inverse trigonometric functions, arcsine | प्रतिलोम त्रिकोणमितीय फलन
Matrices | आव्यूह | matrix (mathematics), matrix multiplication, transpose | आव्यूह, आव्यूह गुणन, परिवर्त
Determinants and solving equations | सारणिक और समीकरण हल करना | determinant, invertible matrix, cramer's rule, adjugate matrix | सारणिक, व्युत्क्रमणीय आव्यूह, क्रेमर, सहखंडज
# Calculus | कलन
Continuity and differentiability | सांतत्य और अवकलनीयता | continuous function, differentiable function, chain rule, implicit differentiation | सांतत्य, अवकलनीयता, शृंखला नियम
Applications of derivatives: rates, increasing, maxima | अवकलज के अनुप्रयोग: परिवर्तन की दर, वर्धमान, उच्चिष्ठ | maxima and minima, monotonic function, rate of change | उच्चिष्ठ, निम्निष्ठ, वर्धमान, ह्रासमान
Integrals: methods of integration | समाकलन: समाकलन की विधियाँ | integral, integration by substitution, integration by parts, antiderivative | समाकलन, प्रतिस्थापन, खंडशः समाकलन, प्रतिअवकलज
Definite integrals and area under curves | निश्चित समाकलन और वक्रों के नीचे क्षेत्रफल | definite integral, fundamental theorem of calculus, area under the curve | निश्चित समाकलन, कलन की आधारभूत प्रमेय
Differential equations | अवकल समीकरण | differential equation, separation of variables, linear differential equation | अवकल समीकरण, चरों का पृथक्करण
# Vectors and 3D geometry | सदिश और त्रिविमीय ज्यामिति
Vector algebra: dot and cross product | सदिश बीजगणित: अदिश और सदिश गुणनफल | euclidean vector, dot product, cross product | सदिश, अदिश गुणनफल, सदिश गुणनफल
Lines in space: direction cosines, angle, shortest distance | अंतरिक्ष में रेखाएँ: दिक्-कोसाइन, कोण, न्यूनतम दूरी | direction cosine, skew lines, three-dimensional space | दिक् कोसाइन, विषमतलीय रेखाएँ
# Optimisation and probability | इष्टतमीकरण और प्रायिकता
Linear programming | रैखिक प्रोग्रामन | linear programming, feasible region, optimization | रैखिक प्रोग्रामन, सुसंगत क्षेत्र, इष्टतम
Conditional probability, Bayes' theorem, random variables | सप्रतिबंध प्रायिकता, बेज़ प्रमेय, यादृच्छिक चर | conditional probability, bayes' theorem, random variable, binomial distribution | सप्रतिबंध प्रायिकता, बेज़ प्रमेय, यादृच्छिक चर, द्विपद बंटन
"""
SYL[12, "english"] = """
# Reading | पढ़ना
Unseen passages and note-making | अपठित गद्यांश और नोट्स बनाना | reading comprehension, note-taking | अपठित गद्यांश, नोट्स
Prose and long reading | गद्य और विस्तृत पाठ | short story, novel, memoir | कहानी, उपन्यास, संस्मरण
Poetry | कविता | poetry, figure of speech | कविता, अलंकार
# Writing | लिखना
Notice and invitation | सूचना और निमंत्रण | notice, invitation | सूचना, निमंत्रण
Letters: job application, letter to the editor | पत्र: नौकरी का आवेदन, संपादक को पत्र | cover letter, letter to the editor | आवेदन पत्र, संपादक
Article and report writing | लेख और रिपोर्ट लेखन | article (publishing), report | लेख, रिपोर्ट
"""
SYL[12, "hindi"] = """
# पढ़ना | पढ़ना
Unseen passage and poem | अपठित गद्यांश और पद्यांश | reading comprehension | अपठित
Prose lessons | गद्य खंड | hindi prose | गद्य, कहानी, निबंध, संस्मरण
Poetry lessons | काव्य खंड | hindi poetry | कविता, काव्य, छायावाद
# लेखन और जनसंचार | लेखन और जनसंचार
Writing for media: news, feature, report, article | जनसंचार के लिए लेखन: समाचार, फ़ीचर, रिपोर्ट, आलेख | journalism, feature story | पत्रकारिता, फ़ीचर, रिपोर्ट, आलेख
Writing on an unknown topic | अप्रत्याशित विषयों पर लेखन | essay | निबंध, अप्रत्याशित
Letters | पत्र लेखन | formal letter | पत्र, कार्यालयी पत्र
Creative writing: poem, story, play | रचनात्मक लेखन: कविता, कहानी, नाटक | creative writing | रचनात्मक लेखन, नाटक लेखन
"""

CLASS_SUBJECTS = {c: [s for (cc, s) in SYL if cc == c] for c in range(1, 13)}

# ------------------------------------------------------------------------------------- notes, per board
CBSE_NOTES = {
    "all": "CBSE topic outline in our own words. Chapter grouping is ours, not a book's table of contents. "
           "Where the 2024-25 rationalised syllabus dropped a chapter we left it out (Class 9: probability, "
           "diversity in living organisms, natural resources, 'why do we fall ill'; Class 10: periodic classification, "
           "sources of energy, management of natural resources, constructions; Class 11-12: chapters listed in notes); "
           "verify against the current CBSE curriculum PDF before printing anything for a school.",
    1: "New NCERT books (2023-24 onward) for Classes 1-2 have no separate EVS book; English, Hindi and Maths only.",
    2: "As Class 1.",
    3: "Classes 3-5 got new NCERT books in 2024-25 (EVS became 'The World Around Us'); our EVS topics follow the long-standing EVS themes (family, plants, animals, food, water, shelter, travel, things we make); verify against the new books.",
    6: "Class 6 has new NCERT books from 2024-25; a finer topic list with ids for the Class 6 demo packs is edtech/syllabus/cbse_class6.json. This file's Class 6 topics are a coarser outline and may not follow the new books' chapter order.",
    7: "Class 7 books were renewed in 2025-26; topics follow the subject matter of the previous syllabus and may be regrouped in the new books. Verify.",
    8: "Class 8 books were being renewed for 2025-26; topics follow the previous syllabus (some, such as synthetic fibres or stars and the solar system, may have moved or gone). Verify.",
    11: "Science stream core only (Physics, Chemistry, Biology, Maths) plus English Core and Hindi Core. Commerce and arts subjects are left for later. Chapters CBSE dropped in 2023 are not listed (Chemistry: states of matter, hydrogen, s- and p-block, environmental chemistry; Maths: mathematical induction and reasoning; Biology: some chapters merged).",
    12: "Science stream core only, as Class 11. Chapters CBSE dropped in 2023 are not listed (Physics: communication systems; Chemistry: solid state, surface chemistry, p-block, polymers, isolation of elements, chemistry in everyday life; Biology: reproduction in organisms, strategies for food production, environmental issues).",
}
BSEB_NOTES = {
    "all": "Bihar School Examination Board (BSEB) runs the Class 10 (matric) and Class 12 (intermediate) exams. "
           "Topics are copied from the CBSE outline; each subject's 'bseb' field says how far that holds. "
           "BSEB exams have about half the marks as multiple-choice questions, so packs for bseb-* classes should "
           "have more MCQ practice. Second languages (Sanskrit, Urdu, Maithili, ...) are not listed yet.",
    "1-8": "Classes 1-8 in Bihar government schools use SCERT Bihar books, not CBSE/NCERT; there is no board exam. "
           "We have not checked the SCERT Bihar chapter lists, so these topics are the CBSE outline and are marked "
           "'unsure'. We also do not know whether SCERT Bihar Classes 1-2 have a separate EVS book.",
    9: "Maths and Science: BSEB uses Bihar editions of the NCERT books (same chapters, we believe). Social science, "
       "Hindi and English use Bihar Textbook books; the subject matter overlaps strongly with CBSE but chapters differ.",
    10: "Maths and Science: NCERT-based, same chapters as far as we know. BSEB may still examine topics CBSE dropped in "
        "2023 (for example periodic classification or sources of energy); unsure, check the latest BSEB model papers. "
        "Social science uses Bihar's own books (history, geography, political science, economics, plus a disaster "
        "management unit we have not listed). Hindi and English literature come from Bihar's own books; the grammar "
        "and writing topics below still apply.",
    11: "Intermediate science: BSEB follows the NCERT syllabus for Physics, Chemistry, Biology and Maths as far as we "
        "know; whether it applies every 2023 CBSE deletion is unsure. Hindi and English use Bihar's own books.",
    12: "As Class 11.",
}


def bseb_status(cls: int, subject: str) -> tuple[str, str]:
    if cls <= 8:
        return "unsure", "SCERT Bihar books; topic list is the CBSE outline, not checked against them."
    if subject in ("maths", "science", "physics", "chemistry", "biology"):
        return "same", "NCERT-based books in Bihar; same topics as far as we know."
    if subject == "social":
        return "close", "Bihar's own social science books: same subject matter, different chapters and order; verify."
    return "close", "Bihar's own language books: literature lessons differ; grammar and writing topics below apply."


# ------------------------------------------------------------------------------------- parse and build
def parse_block(text: str, cls: int, subject: str) -> list[dict]:
    code = SUBJECTS[subject][0]
    chapters: list[dict] = []
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            en, hi = [x.strip() for x in line[1:].split("|")]
            chapters.append({"no": len(chapters) + 1, "en": en, "hi": hi, "topics": []})
            continue
        parts = [x.strip() for x in line.split("|")]
        if len(parts) != 4:
            raise ValueError(f"class {cls} {subject}: bad line {line!r}")
        if not chapters:
            raise ValueError(f"class {cls} {subject}: topic before a chapter: {line!r}")
        en, hi, kwe, kwh = parts
        ch = chapters[-1]
        tid = f"{code}.{cls:02d}.{ch['no']:02d}.{len(ch['topics']) + 1:02d}"
        ch["topics"].append({
            "id": tid, "en": en, "hi": hi,
            "kw_en": [k.strip().lower() for k in kwe.split(",") if k.strip()] or [en.lower()],
            "kw_hi": [k.strip() for k in kwh.split(",") if k.strip()],
        })
    return chapters


def build() -> dict:
    classes = []
    for board in ("cbse", "bseb"):
        for cls in range(1, 13):
            subs = []
            for subject in CLASS_SUBJECTS[cls]:
                code, ten, thi = SUBJECTS[subject]
                chapters = parse_block(SYL[cls, subject], cls, subject)
                s = {"subject": subject, "code": code, "title": {"en": ten, "hi": thi},
                     "chunk_subjects": CHUNK_SUBJECTS[subject],
                     "n_topics": sum(len(c["topics"]) for c in chapters), "chapters": chapters}
                if board == "bseb":
                    st, why = bseb_status(cls, subject)
                    s["bseb"] = st
                    s["notes"] = why
                subs.append(s)
            notes = []
            if board == "cbse":
                if cls in CBSE_NOTES:
                    notes.append(CBSE_NOTES[cls])
                elif cls in (4, 5):
                    notes.append(CBSE_NOTES[3])
            else:
                notes.append(BSEB_NOTES["1-8"] if cls <= 8 else BSEB_NOTES[cls])
            classes.append({
                "class_id": f"{board}-{cls}", "board": board, "class": cls,
                "title": {"en": f"Class {cls}", "hi": f"कक्षा {cls}"},
                "stream": "science (core)" if cls >= 11 else None,
                "subjects": subs, "notes": notes,
            })
    return {
        "_about": "Classes 1-12 for CBSE and Bihar Board: subjects, chapters and topics in English and Hindi, in the "
                  "AnuLM team's own words (no textbook text). Built by experiments/tutor/build_syllabus.py; do not "
                  "edit by hand. Topic ids: <subject code>.<class>.<chapter>.<topic>; the same id in cbse-N and "
                  "bseb-N is the same topic. kw_en / kw_hi are the search words map_chunks_to_class.py looks for. "
                  "Class ids (cbse-10, bseb-10) are the ones in docs/CLASS_PACKS.md.",
        "version": VERSION,
        "boards": {
            "cbse": {"en": "CBSE", "hi": "सीबीएसई", "notes": CBSE_NOTES["all"]},
            "bseb": {"en": "Bihar Board (BSEB)", "hi": "बिहार बोर्ड", "notes": BSEB_NOTES["all"]},
        },
        "not_yet": ["Classes 11-12 commerce and arts streams", "second languages (Sanskrit, Urdu, Maithili, ...)",
                    "Class 9-10 IT / vocational subjects", "UP Board and other state boards"],
        "classes": classes,
    }


def dump(d: dict) -> str:
    """JSON with one topic per line, so diffs stay readable."""
    compact: dict[str, str] = {}

    def swap(o):
        if isinstance(o, dict):
            if "kw_en" in o:  # a topic: one line
                key = f"@@T{len(compact)}@@"
                compact[key] = json.dumps(o, ensure_ascii=False)
                return key
            return {k: swap(v) for k, v in o.items()}
        if isinstance(o, list):
            return [swap(v) for v in o]
        return o

    s = json.dumps(swap(d), ensure_ascii=False, indent=1)
    for key, val in compact.items():
        s = s.replace(f'"{key}"', val, 1)
    return s + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if classes.json is not what this script builds")
    a = ap.parse_args()
    d = build()
    text = dump(d)
    if a.check:
        ok = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("classes.json up to date" if ok else "classes.json differs from the builder: rerun it")
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    n = sum(s["n_topics"] for c in d["classes"] if c["board"] == "cbse" for s in c["subjects"])
    print(f"wrote {OUT.relative_to(ROOT)}: {len(d['classes'])} class entries, {n} CBSE topics "
          f"({OUT.stat().st_size // 1024} KB)")
    for c in d["classes"]:
        if c["board"] == "cbse":
            print(f"  class {c['class']:>2}: " + ", ".join(f"{s['subject']} {s['n_topics']}" for s in c["subjects"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
