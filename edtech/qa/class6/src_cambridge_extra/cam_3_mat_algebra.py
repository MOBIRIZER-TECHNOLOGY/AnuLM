# Cambridge Stage 7 maths, Algebra: expressions and substitution (a1), simple equations and formulae (a2),
# function machines, coordinates and straight-line graphs (a4). Our own words throughout.
T("cam7.mat.a1")
en("concept", 1, "Why do we use a letter like n in algebra?",
   "A letter stands for a number we do not know yet, or a number that can change. If a box holds n pencils, then 3 boxes hold 3n pencils, whatever n is. Once we find out that n is 12, we can work out 3n: <<3 × 12=36>> pencils.")
en("mcq", 1, "Which expression means '5 more than a number x'?",
   "x + 5. 'More than' means add, so 5 more than x is x + 5. 5x means 5 times x, which is a different thing.",
   opts=["5x", "x + 5", "x − 5"])
en("fill", 1, "Collect the like terms and fill in the blank: 4a + 3a = ____",
   "7a. 4a and 3a are like terms, because both count a's: 4 of them and 3 more make <<4 + 3=7>> of them. So 4a + 3a is 7a.")
en("numeric", 2, "Find the value of 3p + 2q when p = 4 and q = 5.",
   "Put the numbers in place of the letters. 3p means 3 × p and 2q means 2 × q. So 3p + 2q becomes <<3 × 4 + 2 × 5=22>>. The value is 22.")
en("worked", 2, "Simplify 5x + 3y − 2x + y.",
   "Collect like terms: the x-terms together and the y-terms together. For x: 5x − 2x is <<5 - 2=3>>x. For y: 3y + y is 3y + 1y, which is <<3 + 1=4>>y. So the expression simplifies to 3x + 4y. We cannot add 3x and 4y, because x and y may be different numbers.",
   steps=["x-terms: 5x − 2x is 3x", "y-terms: 3y + y is 4y", "Answer: 3x + 4y"])
en("misconception", 2, "Pari says that when a is 3, the value of 2a is 23. What is her mistake?",
   "2a means 2 × a; it does not mean the digit 2 written next to a. So when a is 3, 2a is <<2 × 3=6>>, not 23. The number 23 means 2 tens and 3 ones, which is something else.")
en("real_life", 2, "An auto-rickshaw charges ₹30 to start plus ₹12 for every km. Write an expression for the fare for k km, and find the fare for 8 km.",
   "For k km the distance part is 12 × k, written 12k, and the fixed ₹30 is added, so the fare is 12k + 30 rupees. For 8 km: <<12 × 8 + 30=126>>. The fare for 8 km is ₹126.")
en("hots", 3, "Is 2(n + 3) always equal to 2n + 3? Test it with n = 5 and explain.",
   "No. Test n = 5: 2(n + 3) gives <<2 × (5 + 3)=16>>, but 2n + 3 gives <<2 × 5 + 3=13>>. The bracket means the whole of n + 3 is doubled, so the 3 is doubled too. That is why 2(n + 3) is the same as 2n + 6. Check: <<2 × 5 + 6=16>>.")

hi("concept", 1, "बीजगणित में व्यंजक (expression) किसे कहते हैं? उदाहरण दीजिए।",
   "संख्याओं, अक्षरों और +, −, × जैसे चिह्नों से बने गणितीय वाक्यांश को व्यंजक कहते हैं, जैसे 2x + 5। इसमें बराबर का चिह्न नहीं होता। अक्षर का मान बदलने पर व्यंजक का मान भी बदलता है: x का मान 3 हो, तो 2x + 5 का मान <<2 × 3 + 5=11>> है।")
hi("mcq", 1, "'किसी संख्या y का तीन गुना' को बीजगणित में कैसे लिखेंगे?",
   "3y। 'तीन गुना' का अर्थ है 3 से गुणा, और 3 × y को छोटे रूप में 3y लिखते हैं। y + 3 का अर्थ है y से 3 ज़्यादा, तीन गुना नहीं।",
   opts=["y + 3", "3y", "y − 3"])
hi("fill", 1, "समान पदों को मिलाकर खाली जगह भरिए: 9m − 4m = ____",
   "5m। 9m और 4m समान पद हैं, इसलिए केवल संख्याएँ घटाइए: <<9 - 4=5>>। इसलिए उत्तर 5m है।")
hi("numeric", 2, "अगर a का मान 6 और b का मान 2 है, तो 5a − 3b का मान निकालिए।",
   "अक्षरों की जगह उनके मान रखिए: 5a का अर्थ 5 × a और 3b का अर्थ 3 × b है। इसलिए 5a − 3b का मान <<5 × 6 - 3 × 2=24>> है।")
hi("worked", 2, "सरल कीजिए: 7p + 4 − 2p + 6",
   "समान पदों को साथ रखिए: p वाले पद एक तरफ़ और अकेली संख्याएँ दूसरी तरफ़। p वाले पद: 7p − 2p, यानी <<7 - 2=5>>p। संख्याएँ: <<4 + 6=10>>। इसलिए सरल रूप 5p + 10 है।",
   steps=["p वाले पद: 7p − 2p, यानी 5p", "संख्याएँ: 4 + 6 = 10", "उत्तर: 5p + 10"])
hi("misconception", 2, "विकास ने 3x + 2y को सरल करके 5xy लिखा। उसकी गलती क्या है?",
   "3x और 2y असमान पद हैं, क्योंकि x और y अलग-अलग संख्याएँ हो सकती हैं, इसलिए इन्हें जोड़कर एक पद नहीं बनता। जाँचिए: x को 2 और y को 1 लें, तो 3x + 2y का मान <<3 × 2 + 2 × 1=8>> है, पर 5xy का मान <<5 × 2 × 1=10>> है। दोनों अलग हैं। इसलिए 3x + 2y को और सरल नहीं किया जा सकता।")
hi("real_life", 2, "एक पेन का दाम ₹p और एक कॉपी का दाम ₹c है। नेहा ने 3 पेन और 2 कॉपियाँ खरीदीं। कुल दाम का व्यंजक लिखिए। अगर p का मान 10 और c का मान 35 हो, तो कुल कितना हुआ?",
   "3 पेन का दाम 3p और 2 कॉपियों का दाम 2c है, इसलिए कुल दाम 3p + 2c रुपये है। मान रखने पर: <<3 × 10 + 2 × 35=100>>। इसलिए नेहा ने कुल ₹100 दिए।")
hi("hots", 3, "एक वर्ग की भुजा s सेमी है। उसके परिमाप का व्यंजक लिखिए। भुजा दुगुनी कर दें तो परिमाप कितने गुना होगा? s का मान 5 लेकर जाँचिए।",
   "वर्ग की चारों भुजाएँ बराबर हैं, इसलिए परिमाप 4s है। भुजा दुगुनी करने पर नई भुजा 2s होगी और परिमाप 4 × 2s, यानी 8s, जो पहले का दुगुना है। जाँच, s के 5 होने पर: पहले <<4 × 5=20>> सेमी, बाद में <<4 × 10=40>> सेमी, और <<40 ÷ 20=2>>। इसलिए परिमाप दुगुना होता है।")

T("cam7.mat.a2")
en("concept", 1, "What is an equation, and what does 'solving' it mean?",
   "An equation says that two things are equal, like x + 7 = 12. Solving it means finding the number that makes it true. Here x must be 5, because <<5 + 7=12>>. You can think of an equation as a balanced weighing scale: both sides must stay equal.")
en("mcq", 1, "Which value of y makes the equation 4y = 28 true?",
   "7. 4y means 4 × y, so we need the number that gives 28 when multiplied by 4: <<28 ÷ 4=7>>. 24 comes from subtracting 4, and 32 from adding 4, but neither undoes multiplying.",
   opts=["24", "7", "32"])
en("fill", 1, "Solve the equation and fill in the blank: if m − 9 = 15, then m = ____",
   "24. Undo the subtraction by adding 9 to both sides: <<15 + 9=24>>. Check: <<24 - 9=15>>.")
en("numeric", 2, "Solve the equation 3x + 5 = 26.",
   "Undo the operations in reverse order. Take 5 from both sides: <<26 - 5=21>>, so 3x = 21. Divide both sides by 3: <<21 ÷ 3=7>>. So x = 7. Check: <<3 × 7 + 5=26>>.")
en("worked", 2, "The perimeter of a rectangle is given by the formula P = 2(l + b). Find P when l = 9 cm and b = 6 cm. Then find b when P = 40 cm and l = 12 cm.",
   "First part: put the numbers into the formula: P = <<2 × (9 + 6)=30>> cm. Second part: 40 = 2(12 + b). Halve both sides: <<40 ÷ 2=20>>, so 12 + b must be 20. Then b is <<20 - 12=8>> cm. So P is 30 cm, and the breadth is 8 cm.",
   steps=["P = 2 × (9 + 6) = 30 cm", "40 = 2 × (12 + b)", "Halve both sides: 12 + b is 20", "b = 20 − 12 = 8 cm"])
en("misconception", 2, "To solve 2x = 10, Lata took 2 away from both sides and got x = 8. What went wrong?",
   "2x means 2 times x, so the operation to undo is multiplication, not addition. Divide both sides by 2: <<10 ÷ 2=5>>, so x = 5. Check: <<2 × 5=10>>. With Lata's answer, 2x would be 16, not 10.")
en("real_life", 2, "Ali had some money. On Eid his grandmother gave him ₹150, and now he has ₹420. Write an equation and find how much he had at first.",
   "Let the money he had at first be m rupees. Then m + 150 = 420. Take 150 from both sides: <<420 - 150=270>>. So Ali had ₹270 at first.")
en("hots", 3, "I think of a number, double it and subtract 7. The answer is 25. Write an equation and find my number. Then make up a similar puzzle of your own.",
   "Let the number be n. Doubling gives 2n, and subtracting 7 gives 2n − 7, so 2n − 7 = 25. Add 7 to both sides: <<25 + 7=32>>, so 2n = 32. Halve: <<32 ÷ 2=16>>. The number is 16. Check: <<2 × 16 - 7=25>>. A puzzle of your own could be: 'I multiply a number by 3 and add 4, and get 19.' That is 3n + 4 = 19, so n is <<(19 - 4) ÷ 3=5>>.")

hi("concept", 1, "समीकरण को संतुलित तराज़ू जैसा क्यों कहते हैं?",
   "समीकरण के दोनों पक्ष बराबर होते हैं, जैसे संतुलित तराज़ू के दोनों पलड़े। अगर एक पलड़े से कुछ हटाएँ, तो दूसरे से भी उतना ही हटाना पड़ता है, नहीं तो संतुलन बिगड़ जाता है। इसलिए x + 4 = 10 में दोनों ओर से 4 घटाते हैं: <<10 - 4=6>>, यानी x का मान 6 है।")
hi("mcq", 1, "समीकरण n ÷ 3 = 6 में n का मान क्या है?",
   "18। भाग को उलटने के लिए दोनों पक्षों को 3 से गुणा कीजिए: <<6 × 3=18>>। जाँच: <<18 ÷ 3=6>>। 2 तो 6 को 3 से भाग देने पर आता है, जो उलटी क्रिया नहीं है।",
   opts=["2", "9", "18"])
hi("fill", 1, "समीकरण हल करके खाली जगह भरिए: y + 13 = 30 हो, तो y = ____",
   "17। दोनों पक्षों से 13 घटाइए: <<30 - 13=17>>। जाँच: <<17 + 13=30>>।")
hi("numeric", 2, "समीकरण 5k − 4 = 31 हल कीजिए।",
   "पहले दोनों पक्षों में 4 जोड़िए: <<31 + 4=35>>, यानी 5k = 35। फिर दोनों पक्षों को 5 से भाग दीजिए: <<35 ÷ 5=7>>। इसलिए k का मान 7 है। जाँच: <<5 × 7 - 4=31>>।")
hi("worked", 2, "सूत्र है: दूरी = चाल × समय। एक बस 45 किमी प्रति घंटा की चाल से चलती है। 4 घंटे में वह कितनी दूर जाएगी? और 225 किमी जाने में कितना समय लगेगा?",
   "पहला भाग: दूरी = <<45 × 4=180>> किमी। दूसरा भाग: 225 = 45 × समय, इसलिए समय = <<225 ÷ 45=5>> घंटे। इसलिए बस 4 घंटे में 180 किमी जाएगी, और 225 किमी जाने में 5 घंटे लगेंगे।",
   steps=["दूरी = 45 × 4 = 180 किमी", "225 = 45 × समय", "समय = 225 ÷ 45 = 5 घंटे"])
hi("misconception", 2, "समीकरण x − 6 = 10 हल करते समय तनु ने दोनों पक्षों से 6 घटाया और x का मान 4 लिखा। सही तरीका क्या है?",
   "x में से 6 घटाया गया है, इसलिए उसे उलटने के लिए 6 जोड़ना होगा, घटाना नहीं। दोनों पक्षों में 6 जोड़िए: <<10 + 6=16>>, यानी x का मान 16 है। जाँच: <<16 - 6=10>>। तनु के उत्तर 4 में से 6 घटाने पर तो −2 आता, 10 नहीं।")
hi("real_life", 2, "मेले में झूले का एक टिकट ₹t का है। चार दोस्तों ने एक-एक टिकट लिया और कुल ₹120 दिए। समीकरण बनाकर एक टिकट का दाम निकालिए।",
   "चार टिकटों का दाम 4t है, इसलिए समीकरण है 4t = 120। दोनों पक्षों को 4 से भाग दीजिए: <<120 ÷ 4=30>>। इसलिए एक टिकट ₹30 का है।")
hi("hots", 3, "पिता की उम्र बेटे की उम्र के तीन गुने से 4 साल ज़्यादा है। पिता 40 साल के हैं। बेटे की उम्र निकालिए और सोचिए कि क्या उत्तर ठीक लगता है।",
   "बेटे की उम्र a साल मानिए। तब पिता की उम्र 3a + 4 है, इसलिए 3a + 4 = 40। दोनों पक्षों से 4 घटाइए: <<40 - 4=36>>, यानी 3a = 36। फिर <<36 ÷ 3=12>>, यानी बेटा 12 साल का है। जाँच: <<3 × 12 + 4=40>>। 12 साल का बेटा और 40 साल के पिता, यह उत्तर ठीक लगता है।")

T("cam7.mat.a4")
en("concept", 1, "What is a function machine?",
   "A function machine takes an input number, applies a fixed rule to it, and gives an output. For example, with the rule 'multiply by 3, then add 1', the input 4 gives <<4 × 3 + 1=13>>. The same input always gives the same output.")
en("mcq", 1, "A function machine has the rule 'add 6'. Which input gives the output 15?",
   "9. To go backwards, undo the rule by subtracting 6: <<15 - 6=9>>. 21 is what you get if you add 6 again instead of undoing it.",
   opts=["21", "9", "90"])
en("fill", 1, "In the coordinates (5, 2), the number 5 tells you how far to go ____ (across or up).",
   "across. In a coordinate pair the first number is the x-coordinate, the distance across from the origin, and the second is the y-coordinate, the distance up. So (5, 2) means 5 across and 2 up.")
en("numeric", 2, "The rule of a function is y = 2x − 1. Find y when x is 0, 1, 2 and 3.",
   "Put each x into the rule. For 0: <<2 × 0 - 1=-1>>. For 1: <<2 × 1 - 1=1>>. For 2: <<2 × 2 - 1=3>>. For 3: <<2 × 3 - 1=5>>. So the outputs are −1, 1, 3 and 5; each is 2 more than the one before.")
en("worked", 2, "Make a table for the rule y = x + 2 with x from 0 to 3, and say what its graph looks like.",
   "Work out y for each x: <<0 + 2=2>>, <<1 + 2=3>>, <<2 + 2=4>>, <<3 + 2=5>>. The points are (0, 2), (1, 3), (2, 4) and (3, 5). Plotted on a grid, they lie on a straight line that goes up 1 for every 1 across and crosses the y-axis at 2.",
   steps=["x = 0: y = 0 + 2 = 2", "x = 1: y = 1 + 2 = 3", "x = 2: y = 2 + 2 = 4", "x = 3: y = 3 + 2 = 5", "Points: (0, 2), (1, 3), (2, 4), (3, 5)"])
en("misconception", 2, "Arjun plotted the point (3, 1) by going 3 up and 1 across. Why is that wrong?",
   "The order in a coordinate pair matters: the first number is across (x) and the second is up (y). Arjun has really plotted (1, 3). One way to remember: walk along the corridor before you climb the stairs. For (3, 1), go 3 across and 1 up. That point is <<3 - 1=2>> units to the right of Arjun's point and 2 units lower.")
en("real_life", 2, "A tempo charges ₹20 per km, so the cost C in rupees for d km follows the rule C = 20d. Find the cost for 3 km and for 7 km. Would the points (d, C) lie on a straight line?",
   "Using the rule: 3 km cost <<20 × 3=60>> rupees and 7 km cost <<20 × 7=140>> rupees. Every extra km adds the same ₹20, so the points (0, 0), (3, 60) and (7, 140) lie on a straight line through the origin. So the costs are ₹60 and ₹140, and yes, the graph is a straight line.")
en("hots", 3, "A function machine turns 2 into 7, 3 into 9 and 5 into 13. Find a rule, and use it to find the output for 10.",
   "When the input goes up by 1 (2 to 3), the output goes up by 2 (7 to 9), so the rule begins with 'multiply by 2'. 2 times 2 is 4, and we need 7, so then add 3. Rule: multiply by 2, then add 3. Check with 5: <<5 × 2 + 3=13>>, which is right. For 10: <<10 × 2 + 3=23>>. The output is 23.")

hi("concept", 1, "निर्देशांक (coordinates) क्या होते हैं?",
   "निर्देशांक संख्याओं का एक जोड़ा है जो ग्राफ़ पर किसी बिंदु की जगह बताता है। पहली संख्या बताती है कि मूल बिंदु (0, 0) से कितना दाईं ओर जाना है, और दूसरी बताती है कि कितना ऊपर जाना है। जैसे (4, 3) का अर्थ है 4 दाईं ओर और 3 ऊपर।")
hi("mcq", 1, "एक फलन मशीन का नियम है '4 से गुणा करो'। निवेश (input) 7 हो तो निर्गम (output) क्या होगा?",
   "28। नियम के अनुसार 7 को 4 से गुणा कीजिए: <<7 × 4=28>>। 11 तो 4 जोड़ने पर आता, गुणा करने पर नहीं।",
   opts=["11", "28", "74"])
hi("fill", 1, "जिस बिंदु का पहला निर्देशांक 0 हो, जैसे (0, 6), वह ____-अक्ष पर होता है।",
   "y। पहला निर्देशांक 0 होने का अर्थ है दाईं या बाईं ओर बिल्कुल नहीं जाना, केवल ऊपर जाना। इसलिए (0, 6) ऊर्ध्वाधर अक्ष, यानी y-अक्ष, पर है।")
hi("numeric", 2, "नियम y = 3x + 2 से x के 4 और 10 होने पर y के मान निकालिए।",
   "x का मान नियम में रखिए। x के 4 होने पर: <<3 × 4 + 2=14>>। x के 10 होने पर: <<3 × 10 + 2=32>>। इसलिए y के मान 14 और 32 हैं।")
hi("worked", 2, "नियम y = 10 − x के लिए x के मान 1, 2, 3 और 4 लेकर तालिका बनाइए। इसका ग्राफ़ कैसा दिखेगा?",
   "हर x के लिए y निकालिए: <<10 - 1=9>>, <<10 - 2=8>>, <<10 - 3=7>>, <<10 - 4=6>>। बिंदु हैं (1, 9), (2, 8), (3, 7) और (4, 6)। x एक बढ़ने पर y एक घटता है, इसलिए ये बिंदु एक सीधी रेखा पर हैं जो दाईं ओर जाते हुए नीचे उतरती है।",
   steps=["x = 1 पर y = 10 − 1 = 9", "x = 2 पर y = 10 − 2 = 8", "x = 3 पर y = 10 − 3 = 7", "x = 4 पर y = 10 − 4 = 6"])
hi("misconception", 2, "प्रिया कहती है कि बिंदु (2, 5) और (5, 2) एक ही हैं, क्योंकि दोनों में 2 और 5 हैं। उसे समझाइए।",
   "निर्देशांकों में क्रम का अर्थ होता है: पहली संख्या दाईं ओर की दूरी और दूसरी ऊपर की दूरी बताती है। (2, 5) का अर्थ है 2 दाईं ओर और 5 ऊपर, जबकि (5, 2) का अर्थ है 5 दाईं ओर और 2 ऊपर। ये दो अलग जगहें हैं; दूसरा बिंदु पहले से <<5 - 2=3>> इकाई दाईं ओर और 3 इकाई नीचे है।")
hi("real_life", 2, "एक दूधवाला हर लीटर दूध के ₹56 लेता है। लीटर (L) से दाम (D) का नियम D = 56L है। 3 लीटर और 5 लीटर के दाम निकालिए।",
   "नियम में मान रखिए। 3 लीटर: <<56 × 3=168>> रुपये। 5 लीटर: <<56 × 5=280>> रुपये। हर लीटर पर दाम बराबर बढ़ता है, इसलिए इसका ग्राफ़ एक सीधी रेखा होगा। इसलिए दाम ₹168 और ₹280 हैं।")
hi("hots", 3, "एक फलन मशीन 1 को 5, 2 को 8 और 3 को 11 बनाती है। नियम खोजिए। कौन-सा निवेश डालने पर 50 निकलेगा?",
   "निवेश 1 बढ़ने पर निर्गम 3 बढ़ता है, इसलिए नियम में '3 से गुणा' है। 1 को 3 से गुणा करने पर 3 मिलता है, और 5 पाने के लिए 2 जोड़ना होगा। नियम: 3 से गुणा, फिर 2 जोड़ो। जाँच: <<3 × 3 + 2=11>>। 50 के लिए उलटा चलिए, पहले 2 घटाइए फिर 3 से भाग दीजिए: <<(50 - 2) ÷ 3=16>>। इसलिए निवेश 16 डालने पर 50 निकलेगा।")
