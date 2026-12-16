# Chapter 3: Number Play
T("mat.03.01")
en("concept", 1, "What is a supercell in a row of numbers?",
   "A supercell is a number that is bigger than each of its neighbours, the numbers right next to it. In the row 3, 8, 5, 9, 2 the supercells are 8 (bigger than 3 and 5) and 9 (bigger than 5 and 2). A number at the end has only one neighbour to beat.")
en("mcq", 1, "In the row 4, 7, 6, 10, 1, which number is NOT a supercell?",
   "6. Its neighbours are 7 and 10, and 6 is smaller than both. 7 is bigger than 4 and 6, and 10 is bigger than 6 and 1, so those two are supercells.", opts=["7", "6", "10"])
en("fill", 1, "Children stand in a line and each says how many of their neighbours are taller. A child at the end of the line can say at most ____.",
   "1. A child at the end has only one neighbour, so at most 1 neighbour can be taller. A child in the middle has two neighbours and can say 0, 1 or 2.")
en("numeric", 2, "How many supercells are there in the row 12, 5, 18, 3, 20, 7, 15?",
   "Check each number against its neighbours. 12 beats 5 (it is at the end). 18 beats 5 and 3. 20 beats 3 and 7. 15 beats 7 (at the end). The other 3 numbers, 5, 3 and 7, are smaller than a neighbour. So there are <<7 - 3=4>> supercells: 12, 18, 20 and 15.")
en("worked", 2, "Arrange 1, 2, 3, 4 and 5 in a row so that there are as many supercells as possible. How many can there be?",
   "Two neighbours can never both be supercells, because one of them is smaller. So a non-supercell must sit between any two supercells. In 5 places, the best is places 1, 3 and 5, with the two smallest numbers in places 2 and 4. That gives <<5 - 2=3>> supercells. Example: 3, 1, 5, 2, 4, where 3 beats 1, 5 beats 1 and 2, and 4 beats 2.",
   steps=["Supercells cannot be neighbours", "Use places 1, 3 and 5", "Put 1 and 2 in places 2 and 4", "Example: 3, 1, 5, 2, 4"])
en("misconception", 2, "Ishaan says only the biggest number in a row can be a supercell. Is he right?",
   "No. The biggest number is always a supercell, but others can be too, because a number only has to beat its own neighbours. In the row 6, 2, 9, 1, 4, the numbers 6 and 4 are supercells as well as 9.")
en("real_life", 2, "Rainfall in a week (mm): Mon 12, Tue 30, Wed 18, Thu 25, Fri 40, Sat 10, Sun 5. Leaving out Monday and Sunday, on which days was it wetter than both the day before and the day after?",
   "We are looking for the 'supercell' days. Tuesday: 30 is more than 12 and 18, yes. Wednesday: 18 is less than 30, no. Thursday: 25 is less than 40, no. Friday: 40 is more than 25 and 10, yes. Saturday: 10 is less than 40, no. So the answer is Tuesday and Friday.")
en("hots", 3, "In a row of 9 different numbers, what is the largest possible number of supercells? Explain.",
   "Two supercells can never be neighbours, so at least one number sits between any two of them. The best we can do is every other place: places 1, 3, 5, 7 and 9, which is <<(9 + 1) ÷ 2=5>> places. Example: 6, 1, 7, 2, 8, 3, 9, 4, 5 has supercells 6, 7, 8, 9 and 5. So the largest possible number is 5.")

hi("concept", 1, "संख्याओं की पंक्ति में 'सुपरसेल' किसे कहते हैं?",
   "जो संख्या अपने हर पड़ोसी (ठीक बगल वाली संख्या) से बड़ी हो, उसे सुपरसेल कहते हैं। पंक्ति 4, 9, 2, 6, 5 में 9 (4 और 2 से बड़ी) और 6 (2 और 5 से बड़ी) सुपरसेल हैं। किनारे वाली संख्या का एक ही पड़ोसी होता है।")
hi("mcq", 1, "पंक्ति 15, 8, 11, 20, 13 में कौन-सी संख्या सुपरसेल नहीं है?",
   "11। उसके पड़ोसी 8 और 20 हैं, और 11 बीस से छोटी है। 15 अपने अकेले पड़ोसी 8 से बड़ी है और 20 दोनों पड़ोसियों 11 और 13 से बड़ी है, इसलिए वे सुपरसेल हैं।", opts=["15", "11", "20"])
hi("fill", 1, "पंक्ति के बीच में खड़े बच्चे के ____ पड़ोसी होते हैं।",
   "2। बीच वाले बच्चे का एक पड़ोसी बाईं ओर और एक दाईं ओर होता है, जबकि किनारे वाले बच्चे का केवल एक पड़ोसी होता है।")
hi("numeric", 2, "पंक्ति 7, 14, 9, 3, 11, 6, 2 में कितने सुपरसेल हैं?",
   "हर संख्या की तुलना उसके पड़ोसियों से कीजिए। 14 (7 और 9 से बड़ी) और 11 (3 और 6 से बड़ी) सुपरसेल हैं। 7, 9, 3, 6 और 2 अपने किसी पड़ोसी से छोटी हैं। 7 संख्याओं में से 5 सुपरसेल नहीं हैं: <<7 - 5=2>>। इसलिए 2 सुपरसेल हैं।")
hi("worked", 2, "संख्याओं 10, 20, 30 और 40 को एक पंक्ति में ऐसे रखिए कि सुपरसेल सबसे ज़्यादा हों। कितने हो सकते हैं?",
   "दो पड़ोसी संख्याएँ एक साथ सुपरसेल नहीं हो सकतीं, क्योंकि उनमें से एक छोटी होगी। इसलिए 4 जगहों में ज़्यादा से ज़्यादा <<4 ÷ 2=2>> सुपरसेल हो सकते हैं, जैसे पहली और तीसरी जगह। उदाहरण: 30, 10, 40, 20। यहाँ 30 अपने पड़ोसी 10 से और 40 अपने पड़ोसियों 10 और 20 से बड़ी है। इसलिए अधिकतम 2 सुपरसेल।",
   steps=["पड़ोसी दोनों सुपरसेल नहीं हो सकते", "4 जगहें: अधिकतम 2", "उदाहरण: 30, 10, 40, 20"])
hi("misconception", 2, "पूजा कहती है कि सुपरसेल होने के लिए संख्या को पंक्ति की सभी संख्याओं से बड़ा होना चाहिए। क्या यह सही है?",
   "नहीं। सुपरसेल को केवल अपने पड़ोसियों से बड़ा होना है, सबसे नहीं। पंक्ति 8, 3, 12, 5, 7 में 8, 12 और 7 तीनों सुपरसेल हैं, जबकि सबसे बड़ी संख्या केवल 12 है।")
hi("real_life", 2, "एक दुकान की हफ़्ते भर की बिक्री (रुपये में): सोम 500, मंगल 800, बुध 600, गुरु 900, शुक्र 700, शनि 1200, रवि 1000। सोम और रवि छोड़कर, किन दिनों की बिक्री अपने पहले और बाद वाले दोनों दिनों से ज़्यादा थी?",
   "ये 'सुपरसेल' वाले दिन हैं। मंगल: 800, जो 500 और 600 से ज़्यादा है। गुरु: 900, जो 600 और 700 से ज़्यादा है। शनि: 1200, जो 700 और 1000 से ज़्यादा है। बुध और शुक्र अपने पड़ोसी दिनों से कम हैं। इसलिए उत्तर है मंगल, गुरु और शनि।")
hi("hots", 3, "अलग-अलग संख्याओं की किसी पंक्ति में क्या ऐसा हो सकता है कि एक भी सुपरसेल न हो?",
   "नहीं। पंक्ति की सबसे बड़ी संख्या अपने हर पड़ोसी से बड़ी होगी, इसलिए वह हमेशा सुपरसेल होगी। इसलिए अलग-अलग संख्याओं वाली हर पंक्ति में कम से कम एक सुपरसेल ज़रूर होता है।")

T("mat.03.02")
en("concept", 1, "What is the digit sum of a number?",
   "The digit sum is what you get by adding all the digits of a number. For 4073 the digit sum is <<4 + 0 + 7 + 3=14>>. Different numbers can have the same digit sum: 59 and 95 both have digit sum 14.")
en("mcq", 1, "Which number has a digit sum of 10?",
   "253. Its digits add up to <<2 + 5 + 3=10>>. The digits of 146 add up to 11 and those of 711 add up to 9.", opts=["253", "146", "711"])
en("fill", 1, "The digit sum of 999 is ____.",
   "27, because <<9 + 9 + 9=27>>. That is the biggest digit sum any 3-digit number can have.")
en("numeric", 2, "How many 2-digit numbers have a digit sum of 5?",
   "The tens digit can be 1, 2, 3, 4 or 5, and the ones digit is whatever makes the total 5: 14, 23, 32, 41, 50. Check one: <<4 + 1=5>>. So there are 5 such numbers.")
en("worked", 2, "What is the smallest 3-digit number with a digit sum of 20?",
   "To make the number small, keep the hundreds digit as small as possible. The tens and ones together can be at most <<9 + 9=18>>, so the hundreds digit must be at least <<20 - 18=2>>. With 2 in the hundreds place, the other two digits must be 9 and 9. So the smallest is 299. Check: <<2 + 9 + 9=20>>.",
   steps=["Tens + ones at most 9 + 9 = 18", "Hundreds at least 20 − 18 = 2", "Number: 299", "2 + 9 + 9 = 20"])
en("misconception", 2, "Aman says 46 and 64 must be equal because they have the same digit sum. What is wrong?",
   "The same digit sum does not mean the same number. Both have digit sum <<4 + 6=10>>, but 46 is 4 tens and 6 ones, while 64 is 6 tens and 4 ones. The place of a digit changes its value, so 64 is bigger.")
en("real_life", 2, "Divya calls a 3-digit bus ticket 'lucky' if its digits add up to 15. Is ticket 573 lucky? Is ticket 826?",
   "Add the digits of each ticket. 573: <<5 + 7 + 3=15>>, so it is lucky. 826: <<8 + 2 + 6=16>>, so it is not lucky.")
en("hots", 3, "Add the digit sums of the numbers 1 to 10. Then find the total of the digit sums of 11 to 20 without working out each one.",
   "From 1 to 9 the digit sums are just 1 to 9: <<1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9=45>>, and 10 adds 1, so the total is 46. From 11 to 19, each number has a tens digit 1 and a ones digit from 1 to 9: <<9 × 1 + 45=54>>. 20 adds 2, so 11 to 20 gives <<54 + 2=56>>.")

hi("concept", 1, "किसी संख्या का अंक-योग क्या होता है?",
   "किसी संख्या के सभी अंकों को जोड़ने पर अंक-योग मिलता है। जैसे 5208 का अंक-योग <<5 + 2 + 0 + 8=15>> है। अलग-अलग संख्याओं का अंक-योग एक जैसा हो सकता है, जैसे 78 और 87 दोनों का अंक-योग 15 है।")
hi("mcq", 1, "किस संख्या का अंक-योग 12 है?",
   "345। इसके अंक जोड़ने पर <<3 + 4 + 5=12>> मिलता है। 524 का अंक-योग 11 और 913 का 13 है।", opts=["345", "524", "913"])
hi("fill", 1, "1000 का अंक-योग ____ है।",
   "1, क्योंकि <<1 + 0 + 0 + 0=1>>। शून्य जोड़ने से योग नहीं बढ़ता।")
hi("numeric", 2, "दो अंकों की कितनी संख्याओं का अंक-योग 3 है?",
   "दहाई का अंक 1, 2 या 3 हो सकता है, और इकाई का अंक बाकी योग: 12, 21 और 30। जाँच: <<1 + 2=3>>, <<2 + 1=3>>, <<3 + 0=3>>। इसलिए ऐसी 3 संख्याएँ हैं।")
hi("worked", 2, "तीन अंकों की सबसे बड़ी संख्या बताइए जिसका अंक-योग 10 हो।",
   "संख्या बड़ी बनाने के लिए सैकड़े का अंक सबसे बड़ा रखिए: 9। बचा हुआ योग: <<10 - 9=1>>। अब दहाई का अंक जितना बड़ा हो सके: 1, और इकाई का 0। संख्या 910 बनी। जाँच: <<9 + 1 + 0=10>>।",
   steps=["सैकड़ा: 9", "बचा: 10 − 9 = 1", "दहाई 1, इकाई 0", "संख्या: 910"])
hi("misconception", 2, "तनु सोचती है कि 407 का अंक-योग निकालते समय शून्य छोड़ दिया तो उत्तर गलत हो जाएगा। क्या ऐसा है?",
   "नहीं, शून्य जोड़ने से योग नहीं बदलता: <<4 + 0 + 7=11>>, वही जो 4 और 7 का योग है। पर शून्य स्थानीय मान के लिए बहुत ज़रूरी है: 407 और 47 का अंक-योग एक है, फिर भी दोनों संख्याएँ बहुत अलग हैं।")
hi("real_life", 2, "मोहल्ले के घरों के नंबर 108 से 117 तक हैं। किस घर के नंबर का अंक-योग सबसे बड़ा है?",
   "हर नंबर के अंक जोड़िए। 108 का अंक-योग 9 और 109 का <<1 + 0 + 9=10>> है। 110 पर अंक-योग गिरकर <<1 + 1 + 0=2>> हो जाता है और फिर 117 तक बढ़कर केवल 9 तक पहुँचता है। इसलिए घर नंबर 109 का अंक-योग सबसे बड़ा है।")
hi("hots", 3, "किसी संख्या में 9 जोड़ने पर उसका अंक-योग कैसे बदलता है? 23, 45 और 58 पर जाँचिए।",
   "तीनों में अंक-योग वही रहता है: 23 और <<23 + 9=32>> दोनों का 5; 45 और <<45 + 9=54>> दोनों का 9; 58 और <<58 + 9=67>> दोनों का 13। कारण: 9 जोड़ना यानी दहाई में 1 जोड़ना और इकाई में से 1 घटाना। पर जब इकाई में 0 हो या हासिल आगे जाए, तो अंक-योग ठीक 9 बढ़ या घट जाता है, जैसे 30 और 39 (3 से 12)।")

T("mat.03.03")
en("concept", 1, "What is a palindromic number?",
   "A palindromic number reads the same from left to right and from right to left, like 121, 4334 or 7. If you reverse its digits, you get the same number back.")
en("mcq", 1, "Which of these numbers is a palindrome?",
   "5665. Read backwards it is still 5665. 1231 backwards is 1321, and 5656 backwards is 6565.", opts=["1231", "5665", "5656"])
en("fill", 1, "The smallest 3-digit palindrome is ____.",
   "101. A 3-digit palindrome has the same first and last digit, and the first digit cannot be 0. So the smallest has 1 at both ends and 0 in the middle.")
en("numeric", 2, "How many 3-digit palindromes are there?",
   "A 3-digit palindrome looks like ABA. A can be 1 to 9 (9 choices) and B can be 0 to 9 (10 choices). The last digit must be A again, so it gives no new choice. Total: <<9 × 10=90>> palindromes.")
en("worked", 2, "Start with 57. Reverse the digits and add, again and again, until you get a palindrome.",
   "Reverse 57 to get 75 and add: <<57 + 75=132>>. 132 is not a palindrome, so reverse and add again: <<132 + 231=363>>. 363 reads the same both ways, so we stop. It took 2 steps to reach 363.",
   steps=["57 + 75 = 132", "132 + 231 = 363", "363 is a palindrome"])
en("misconception", 2, "Zoya says 1210 is a palindrome because it contains 1, 2, 1. What is wrong?",
   "A palindrome must read the same in both directions using all of its digits. 1210 read backwards is 0121, which is not 1210; the last 0 spoils it. 121 is a palindrome, but 1210 is not.")
en("real_life", 2, "A car's meter shows 15951 km, which is a palindrome. What is the next palindromic reading, and how many more km is that?",
   "A 5-digit palindrome has the form ABCBA. With 1 and 5 at the ends, the middle digit is already 9 and cannot go higher, so the next palindrome raises the second and fourth digits: 16061. Distance to go: <<16061 - 15951=110>> km.")
en("hots", 3, "Is every 4-digit palindrome a multiple of 11? Try 2112, 3443 and 5005, then explain.",
   "Try them: <<2112 ÷ 11=192>>, <<3443 ÷ 11=313>>, <<5005 ÷ 11=455>>, all whole numbers. It is always true: a palindrome ABBA is A thousands + B hundreds + B tens + A ones, that is A × 1001 + B × 110, and both 1001 and 110 are multiples of 11: <<11 × 91=1001>> and <<11 × 10=110>>.")

hi("concept", 1, "पैलिंड्रोम संख्या किसे कहते हैं?",
   "जो संख्या बाएँ से दाएँ और दाएँ से बाएँ पढ़ने पर एक जैसी हो, उसे पैलिंड्रोम संख्या कहते हैं, जैसे 343, 2662 या 5। उसके अंकों का क्रम उलटने पर वही संख्या मिलती है।")
hi("mcq", 1, "इनमें से कौन-सी पैलिंड्रोम संख्या है?",
   "4224। उलटा पढ़ने पर भी यह 4224 ही है। 4242 उलटकर 2424 और 2244 उलटकर 4422 बनती है।", opts=["4224", "4242", "2244"])
hi("fill", 1, "दो अंकों की सबसे बड़ी पैलिंड्रोम संख्या ____ है।",
   "99। दो अंकों के पैलिंड्रोम में दोनों अंक एक जैसे होते हैं: 11, 22, ..., 99। इनमें सबसे बड़ी 99 है।")
hi("numeric", 2, "दो अंकों की कितनी पैलिंड्रोम संख्याएँ हैं?",
   "दो अंकों के पैलिंड्रोम में दोनों अंक बराबर होते हैं और पहला अंक 0 नहीं हो सकता: 11, 22, ..., 99। ये सब 11 के गुणज हैं, 11 × 1 से 11 × 9 तक, यानी <<99 ÷ 11=9>> संख्याएँ।")
hi("worked", 2, "संख्या 68 से शुरू करके 'उलटो और जोड़ो' खेल खेलिए, जब तक पैलिंड्रोम न मिले।",
   "68 को उलटकर 86 जोड़िए: <<68 + 86=154>>। 154 पैलिंड्रोम नहीं है, इसलिए फिर उलटकर जोड़िए: <<154 + 451=605>>। फिर: <<605 + 506=1111>>। 1111 पैलिंड्रोम है। इसलिए 3 चरणों में 1111 मिला।",
   steps=["68 + 86 = 154", "154 + 451 = 605", "605 + 506 = 1111"])
hi("misconception", 2, "विवेक कहता है कि हर संख्या को एक बार उलटकर जोड़ने से पैलिंड्रोम मिल जाता है। 39 पर जाँचिए।",
   "हमेशा नहीं। <<39 + 93=132>>, जो पैलिंड्रोम नहीं है। एक बार और करने पर <<132 + 231=363>>, तब पैलिंड्रोम मिलता है। कुछ संख्याओं को कई चरण लगते हैं।")
hi("real_life", 2, "डिजिटल घड़ी पर 1 बजे से 2 बजे के बीच कौन-कौन से समय पैलिंड्रोम होते हैं (जैसे 1:01 यानी 101)?",
   "1 बजे के बाद समय तीन अंकों में दिखता है, जैसे 1:01। उलटा पढ़ने पर वही रहे, इसके लिए आखिरी अंक 1 होना चाहिए, और बीच का अंक मिनट की दहाई है, जो 0 से 5 तक हो सकती है। इसलिए 1:01, 1:11, 1:21, 1:31, 1:41 और 1:51, कुल 6 समय।")
hi("hots", 3, "11 × 11 और 111 × 111 निकालिए। आपको कैसा पैटर्न दिखता है? 1111 × 1111 का अनुमान लगाइए।",
   "<<11 × 11=121>> और <<111 × 111=12321>>। दोनों पैलिंड्रोम हैं: अंक 1 से बढ़ते हैं और फिर घटते हैं। इसलिए अनुमान: 1111 × 1111 में अंक 1, 2, 3, 4, 3, 2, 1 होंगे। जाँच: <<1111 × 1111=1234321>>। अनुमान सही है।")

T("mat.03.04")
en("concept", 1, "What is Kaprekar's routine for 4-digit numbers?",
   "Take a 4-digit number whose digits are not all the same. Arrange its digits to make the biggest and the smallest possible numbers, and subtract the smaller from the bigger. Repeat with the answer. You always reach 6174 within 7 steps, and then it stays there. The Indian mathematician D. R. Kaprekar discovered this.")
en("mcq", 1, "In Kaprekar's routine, what is the largest number made from the digits of 3524?",
   "5432. To make the largest number, write the digits from biggest to smallest: 5, 4, 3, 2.", opts=["5432", "5423", "4532"])
en("fill", 1, "Kaprekar's routine on 4-digit numbers always ends at ____.",
   "6174. From 6174 the routine gives <<7641 - 1467=6174>> again, so after that the number never changes.")
en("numeric", 2, "Do one step of Kaprekar's routine on 2025.",
   "The digits are 2, 0, 2, 5. Largest: 5220. Smallest: 0225, which is 225. Subtract: <<5220 - 225=4995>>. So one step gives 4995.")
en("worked", 3, "Start with 3524 and do Kaprekar's routine until you reach 6174.",
   "Step 1: <<5432 - 2345=3087>>. Step 2: the digits 3, 0, 8, 7 give <<8730 - 378=8352>> (the smallest is 0378, that is 378). Step 3: <<8532 - 2358=6174>>. We reached 6174 in 3 steps.",
   steps=["5432 − 2345 = 3087", "8730 − 0378 = 8352", "8532 − 2358 = 6174"])
en("misconception", 2, "Raman tries Kaprekar's routine on 4444 and gets stuck at 0. What went wrong?",
   "His subtraction is right: <<4444 - 4444=0>>. But the routine only works when the digits are not all the same, so numbers like 4444 or 7777 must be left out.")
en("real_life", 2, "Sneha uses her house number 1906 to try Kaprekar's routine. What does the first step give?",
   "The digits are 1, 9, 0, 6. Largest: 9610. Smallest: 0169, which is 169. <<9610 - 169=9441>>. So the first step gives 9441.")
en("hots", 3, "Try Kaprekar's routine on the 3-digit number 352. Which number does it reach?",
   "<<532 - 235=297>>, then <<972 - 279=693>>, then <<963 - 369=594>>, then <<954 - 459=495>>. From 495 we get <<954 - 459=495>> again. So for 3-digit numbers the routine reaches 495.")

hi("concept", 1, "काप्रेकर की विधि क्या है?",
   "4 अंकों की कोई संख्या लीजिए जिसके सारे अंक एक जैसे न हों। उसके अंकों से सबसे बड़ी और सबसे छोटी संख्या बनाइए और बड़ी में से छोटी घटाइए। मिले उत्तर के साथ यही दोहराइए। 7 चरणों के अंदर हमेशा 6174 मिलता है और फिर वही बार-बार आता है। यह खोज भारतीय गणितज्ञ द. रा. काप्रेकर ने की थी।")
hi("mcq", 1, "अंक 7, 1, 4, 6 से बनने वाली सबसे छोटी 4 अंकों की संख्या कौन-सी है?",
   "1467। सबसे छोटी संख्या बनाने के लिए अंक छोटे से बड़े क्रम में लिखते हैं: 1, 4, 6, 7।", opts=["1467", "1476", "7641"])
hi("fill", 1, "6174 पर काप्रेकर की विधि लगाने से फिर ____ मिलता है।",
   "6174। सबसे बड़ी संख्या 7641 और सबसे छोटी 1467 बनती है, और <<7641 - 1467=6174>>। इसलिए यह संख्या कभी नहीं बदलती।")
hi("numeric", 2, "संख्या 4512 पर काप्रेकर की विधि का एक चरण कीजिए।",
   "अंक 4, 5, 1, 2 हैं। सबसे बड़ी: 5421, सबसे छोटी: 1245। <<5421 - 1245=4176>>। इसलिए पहला चरण 4176 देता है।")
hi("worked", 3, "संख्या 2111 से शुरू करके काप्रेकर की विधि से 6174 तक पहुँचिए।",
   "चरण 1: <<2111 - 1112=999>>; इसे 0999 मानिए। चरण 2: <<9990 - 999=8991>>। चरण 3: <<9981 - 1899=8082>>। चरण 4: अंक 8, 0, 8, 2 से <<8820 - 288=8532>>। चरण 5: <<8532 - 2358=6174>>। पाँच चरणों में 6174 मिला।",
   steps=["2111 − 1112 = 999, यानी 0999", "9990 − 0999 = 8991", "9981 − 1899 = 8082", "8820 − 0288 = 8532", "8532 − 2358 = 6174"])
hi("misconception", 2, "आरती ने 7021 के अंकों से सबसे छोटी संख्या 1027 ली। क्या यह सही है?",
   "नहीं। काप्रेकर की विधि में शून्य को भी आगे रखा जाता है, इसलिए सबसे छोटी संख्या 0127, यानी 127 है। सही चरण: <<7210 - 127=7083>>।")
hi("real_life", 2, "साल 2026 की संख्या पर काप्रेकर की विधि का पहला चरण कीजिए।",
   "अंक 2, 0, 2, 6 हैं। सबसे बड़ी: 6220, सबसे छोटी: 0226, यानी 226। <<6220 - 226=5994>>। इसलिए पहला चरण 5994 देता है।")
hi("hots", 3, "क्या काप्रेकर की विधि के हर चरण का उत्तर 9 से विभाज्य होता है? 4176 और 8352 पर जाँचिए।",
   "जाँचिए: <<4176 ÷ 9=464>> और <<8352 ÷ 9=928>>, दोनों पूरे भाग जाते हैं। यह हमेशा होता है: बड़ी और छोटी संख्या में अंक वही हैं, इसलिए दोनों का अंक-योग बराबर है, और ऐसी दो संख्याओं का अंतर हमेशा 9 से विभाज्य होता है। 6174 भी: <<6174 ÷ 9=686>>।")

T("mat.03.05")
en("concept", 1, "What does it mean to round a number to the nearest ten?",
   "Rounding to the nearest ten means replacing a number by the multiple of 10 closest to it. 47 is closer to 50 than to 40, so it rounds to 50; 43 rounds to 40. A number exactly halfway, like 45, is usually rounded up, to 50.")
en("mcq", 1, "Which is the best estimate of 398 + 205?",
   "600. Round 398 to 400 and 205 to 200: <<400 + 200=600>>. The exact answer is <<398 + 205=603>>, very close.", opts=["500", "600", "700"])
en("fill", 1, "To add 99 quickly, add 100 and then subtract ____.",
   "1. Adding 99 is the same as adding 100 and taking away 1, because <<100 - 1=99>>. For example, 256 + 99 is <<256 + 100 - 1=355>>.")
en("numeric", 2, "Find 45 + 38 + 55 + 62 in your head by pairing the numbers.",
   "Pair numbers that make round hundreds: <<45 + 55=100>> and <<38 + 62=100>>. Together: <<100 + 100=200>>.")
en("worked", 2, "Find 500 − 198 the smart way.",
   "198 is 2 less than 200. First subtract 200: <<500 - 200=300>>. We took away 2 too many, so add them back: <<300 + 2=302>>. So 500 − 198 = 302.",
   steps=["500 − 200 = 300", "300 + 2 = 302"])
en("misconception", 2, "Kunal rounds 349 to the nearest hundred by first rounding it to 350 and then to 400. Is that right?",
   "No. Round in one go, from the original number. 349 lies between 300 and 400 and is less than 350, the halfway point, so it rounds to 300. Rounding twice can push a number the wrong way.")
en("real_life", 2, "Asha buys rice for ₹189, dal for ₹112 and oil for ₹204. She has ₹500. Estimate first: is it enough? Then find the exact total.",
   "Rounding to tens: <<190 + 110 + 200=500>>, which is right at ₹500, too close to be sure. So add exactly: <<189 + 112 + 204=505>>. She needs ₹5 more, so ₹500 is not enough. When an estimate is very close to the limit, work out the exact answer.")
en("hots", 3, "Without adding exactly, decide which is bigger: 487 + 516 or 1000.",
   "Compare each number with 500. 487 is 13 less than 500 and 516 is 16 more than 500, so together they are 3 more than 1000: <<16 - 13=3>>. So 487 + 516 is bigger. Check: <<487 + 516=1003>>.")

hi("concept", 1, "किसी संख्या को निकटतम सौ तक पूर्णांकित करने का क्या अर्थ है?",
   "इसका अर्थ है संख्या को उसके सबसे पास वाले 100 के गुणज से बदल देना। 680, 700 के ज़्यादा पास है, इसलिए 700 हो जाती है; 620, 600 बन जाती है। ठीक बीच वाली संख्या, जैसे 650, आमतौर पर ऊपर, यानी 700, की ओर पूर्णांकित की जाती है।")
hi("mcq", 1, "61 × 4 का सबसे अच्छा अनुमान कौन-सा है?",
   "240। 61 को 60 मानिए: <<60 × 4=240>>। सही उत्तर <<61 × 4=244>> है, जो अनुमान के बहुत पास है।", opts=["200", "240", "300"])
hi("fill", 1, "199 जोड़ने के लिए 200 जोड़कर फिर ____ घटाते हैं।",
   "1, क्योंकि <<200 - 1=199>>। जैसे 345 में 199 जोड़ना: <<345 + 200 - 1=544>>।")
hi("numeric", 2, "मन में हल कीजिए: 25 × 4 × 17।",
   "पहले वे संख्याएँ गुणा कीजिए जो आसान गोल संख्या बनाती हैं: <<25 × 4=100>>। फिर <<100 × 17=1700>>। इसलिए उत्तर 1700 है।")
hi("worked", 2, "चतुराई से निकालिए: 1000 − 297।",
   "297, 300 से 3 कम है। पहले 300 घटाइए: <<1000 - 300=700>>। हमने 3 ज़्यादा घटा दिए, इसलिए उन्हें वापस जोड़िए: <<700 + 3=703>>। इसलिए 1000 − 297 = 703।",
   steps=["1000 − 300 = 700", "700 + 3 = 703"])
hi("misconception", 2, "सलमा ने 52 + 49 का अनुमान 50 + 40, यानी 90 लगाया। उसकी गलती क्या है?",
   "उसने 49 को 40 कर दिया, जबकि 49 तो 50 के बहुत पास है। निकटतम दहाई तक पूर्णांकन से 52 का 50 और 49 का भी 50 होता है। अनुमान: <<50 + 50=100>>, और सही उत्तर <<52 + 49=101>> है।")
hi("real_life", 2, "स्कूल की पिकनिक में 6 बसें हैं और हर बस में 48 बच्चे हैं। लगभग कितने बच्चे हैं? ठीक संख्या भी निकालिए।",
   "48 को 50 मानकर अनुमान: <<6 × 50=300>> बच्चे। ठीक संख्या: हर बस में 50 से 2 कम हैं, यानी कुल <<6 × 2=12>> कम: <<300 - 12=288>>। इसलिए लगभग 300 और ठीक-ठीक 288 बच्चे हैं।")
hi("hots", 3, "बिना एक-एक करके जोड़े बताइए कि 1 से 20 तक की सभी संख्याओं का जोड़ 200 से ज़्यादा है या कम।",
   "संख्याओं की जोड़ियाँ बनाइए: 1 और 20, 2 और 19, 3 और 18, ... हर जोड़ी का जोड़ 21 है और ऐसी 10 जोड़ियाँ हैं: <<10 × 21=210>>। इसलिए जोड़ 210 है, जो 200 से ज़्यादा है।")

T("mat.03.06")
en("concept", 1, "What is the Collatz rule?",
   "Start with any whole number. If it is even, halve it; if it is odd, multiply it by 3 and add 1. Keep going. Every number anyone has tried finally reaches 1, but nobody has proved that this always happens. For 6: 6, 3, 10, 5, 16, 8, 4, 2, 1.")
en("mcq", 1, "In the Collatz sequence, what comes after 7?",
   "22. 7 is odd, so multiply by 3 and add 1: <<7 × 3 + 1=22>>. Halving is only for even numbers.", opts=["14", "22", "3"])
en("fill", 1, "In the Collatz sequence, the number after 40 is ____.",
   "20. 40 is even, so we halve it: <<40 ÷ 2=20>>.")
en("numeric", 2, "How many steps does the Collatz sequence starting at 12 take to reach 1?",
   "Write it out: 12, 6, 3, 10, 5, 16, 8, 4, 2, 1. There are 10 numbers, so the number of steps between them is <<10 - 1=9>>. It takes 9 steps.")
en("worked", 2, "Write the Collatz sequence starting at 9 until it reaches 1.",
   "9 is odd: <<9 × 3 + 1=28>>. Halve twice: 14, 7. Then <<7 × 3 + 1=22>>, halve: 11. <<11 × 3 + 1=34>>, halve: 17. <<17 × 3 + 1=52>>, halve twice: 26, 13. <<13 × 3 + 1=40>>, then 20, 10, 5. <<5 × 3 + 1=16>>, then 8, 4, 2, 1. Sequence: 9, 28, 14, 7, 22, 11, 34, 17, 52, 26, 13, 40, 20, 10, 5, 16, 8, 4, 2, 1.",
   steps=["9 → 28 → 14 → 7", "7 → 22 → 11 → 34 → 17", "17 → 52 → 26 → 13 → 40", "40 → 20 → 10 → 5 → 16 → 8 → 4 → 2 → 1"])
en("misconception", 2, "Rahul says that starting from an odd number the Collatz sequence keeps growing, because 3 times a number plus 1 is bigger. What is wrong?",
   "3 times an odd number plus 1 is always even, so the very next step halves it. The numbers go up and down. For example 5 goes to <<5 × 3 + 1=16>> and then to 8, 4, 2, 1. Every number tested so far comes down to 1 in the end.")
en("real_life", 2, "A digital clock shows times like 10:01. Between 10:00 and 10:59, how many times does the display read the same backwards?",
   "The display shows 4 digits: 1, 0 and then the two minute digits. To read the same backwards, the minutes must be the mirror of '10', that is 0 then 1. So only 10:01 works, and it happens once in that hour.")
en("hots", 3, "Which starting numbers reach 1 in exactly 3 Collatz steps?",
   "Work backwards from 1. Only 2 can lead to 1 (by halving), and only 4 can lead to 2. The number before 4 could be 8 (by halving) or 1, since <<1 × 3 + 1=4>>, but starting at 1 means we are already at the end. So the only starting number is 8: 8, 4, 2, 1.")

hi("concept", 1, "कोलात्ज़ अनुक्रम कैसे बनता है?",
   "कोई भी पूर्ण संख्या लीजिए। सम हो तो आधा कीजिए; विषम हो तो 3 से गुणा करके 1 जोड़िए। यही दोहराते रहिए। अब तक जितनी संख्याएँ आज़माई गईं, सब आख़िर में 1 पर पहुँचीं, पर कोई सिद्ध नहीं कर पाया कि हमेशा ऐसा होगा। जैसे 10 से: 10, 5, 16, 8, 4, 2, 1।")
hi("mcq", 1, "कोलात्ज़ अनुक्रम में 13 के बाद कौन-सी संख्या आती है?",
   "40। 13 विषम है, इसलिए 3 से गुणा करके 1 जोड़ते हैं: <<13 × 3 + 1=40>>। आधा करना केवल सम संख्याओं के लिए है।", opts=["26", "40", "6"])
hi("fill", 1, "कोलात्ज़ अनुक्रम में 64 के बाद ____ आता है।",
   "32। 64 सम है, इसलिए उसे आधा करते हैं: <<64 ÷ 2=32>>। 64 से आगे 32, 16, 8, 4, 2, 1 आते हैं।")
hi("numeric", 2, "कोलात्ज़ अनुक्रम में 3 से 1 तक पहुँचने में कितने चरण लगते हैं?",
   "अनुक्रम: 3, 10, 5, 16, 8, 4, 2, 1। इसमें 8 संख्याएँ हैं, इसलिए चरण <<8 - 1=7>> हैं।")
hi("worked", 2, "15 से शुरू करके कोलात्ज़ अनुक्रम लिखिए, जब तक 1 न आ जाए।",
   "15 विषम है: <<15 × 3 + 1=46>>, आधा 23। <<23 × 3 + 1=70>>, आधा 35। <<35 × 3 + 1=106>>, आधा 53। <<53 × 3 + 1=160>>, फिर आधा करते जाइए: 80, 40, 20, 10, 5। <<5 × 3 + 1=16>>, फिर 8, 4, 2, 1। पूरा अनुक्रम: 15, 46, 23, 70, 35, 106, 53, 160, 80, 40, 20, 10, 5, 16, 8, 4, 2, 1।",
   steps=["15 → 46 → 23 → 70 → 35", "35 → 106 → 53 → 160", "160 → 80 → 40 → 20 → 10 → 5", "5 → 16 → 8 → 4 → 2 → 1"])
hi("misconception", 2, "अंजलि ने कोलात्ज़ अनुक्रम में 9 के बाद 9 का आधा लिखा। गलती क्या है?",
   "9 विषम है, और विषम संख्या को आधा नहीं करते (आधा करने पर पूर्ण संख्या नहीं मिलती)। विषम के लिए नियम है 3 से गुणा करके 1 जोड़ना: <<9 × 3 + 1=28>>। फिर 28 सम है, इसलिए उसे आधा करेंगे: 14।")
hi("real_life", 2, "22-02-2022 को पैलिंड्रोम तारीख़ कहा गया, क्योंकि 22022022 उलटा पढ़ने पर भी वही है। क्या 12-02-2021 भी पैलिंड्रोम तारीख़ है?",
   "अंकों को साथ लिखिए: 12022021। उलटा पढ़ने पर भी अंक 1, 2, 0, 2, 2, 0, 2, 1 ही मिलते हैं। इसलिए हाँ, 12 फ़रवरी 2021 भी पैलिंड्रोम तारीख़ थी।")
hi("hots", 3, "कौन-सी शुरुआती संख्याएँ कोलात्ज़ नियम से ठीक 4 चरणों में 1 तक पहुँचती हैं?",
   "पीछे की ओर चलिए। 1 से पहले केवल 2 आ सकता है, 2 से पहले केवल 4, और 4 से पहले 8 (1 को छोड़कर, क्योंकि वहाँ अनुक्रम पहले ही खत्म है)। 8 से पहले केवल 16 आ सकता है, क्योंकि 7 को 3 से भाग देने पर पूर्ण संख्या नहीं मिलती: <<7 ÷ 3=2.3333>>। इसलिए केवल 16: 16, 8, 4, 2, 1।")
