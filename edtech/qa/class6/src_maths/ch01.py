# Chapter 1: Patterns in Mathematics
T("mat.01.01")
en("concept", 1, "What is a number sequence? Give an example.",
   "A number sequence is a list of numbers written one after another by a rule. For example, 2, 4, 6, 8, 10 are the even numbers: each one is 2 more than the one before. Once you know the rule, you can continue the sequence as far as you like.")
en("mcq", 1, "Which number comes next in 1, 3, 5, 7, 9, ...?",
   "11. These are the odd numbers, and each is 2 more than the last: <<9 + 2=11>>. 10 and 12 are even numbers, so neither can come next.", opts=["10", "11", "12"])
en("fill", 1, "The sequence 5, 10, 15, 20, ____ goes up by 5 each time. Fill in the blank.",
   "The rule is 'add 5', so after 20 comes <<20 + 5=25>>. The missing number is 25.")
en("numeric", 2, "What is the 10th odd number?",
   "The odd numbers are 1, 3, 5, 7, ... and the nth odd number is 2 × n − 1, one less than double. So the 10th odd number is <<2 × 10 - 1=19>>. You can check by counting: 1, 3, 5, 7, 9, 11, 13, 15, 17, 19.")
en("worked", 2, "Find the next two numbers in 2, 5, 8, 11, ... and write the rule.",
   "First look at the gaps between neighbours: <<5 - 2=3>>, <<8 - 5=3>>, <<11 - 8=3>>. The gap is always 3, so the rule is 'add 3'. Next: <<11 + 3=14>>, then <<14 + 3=17>>. So the next two numbers are 14 and 17.",
   steps=["5 − 2 = 3, 8 − 5 = 3, 11 − 8 = 3", "Rule: add 3", "11 + 3 = 14", "14 + 3 = 17"])
en("misconception", 2, "Riya says the sequence 1, 2, 4, ... must continue with 8. Is she right?",
   "Not always. A few numbers can fit more than one rule. If the rule is 'double it', the next number is 8. If the rule is 'add 1, then add 2, then add 3', the next is <<4 + 3=7>>. So first say the rule, then continue the sequence.")
en("real_life", 2, "The overs in a 20-over cricket innings are numbered 1 to 20. How many of them have an even number?",
   "The even numbers from 2 to 20 are 2, 4, 6, ..., 20. Every second number is even, so there are half as many: <<20 ÷ 2=10>>. So 10 overs have an even number.")
en("hots", 3, "Is the sum of two odd numbers always even? Explain using dots.",
   "Yes. Draw an odd number as pairs of dots with one dot left over. When you put two odd numbers together, the two left-over dots make one more pair, so no dot is left alone and the sum is even. For example, <<7 + 9=16>> and <<13 + 21=34>> are both even.")

hi("concept", 1, "संख्या अनुक्रम किसे कहते हैं? एक उदाहरण दीजिए।",
   "किसी नियम से एक के बाद एक लिखी गई संख्याओं की सूची को संख्या अनुक्रम कहते हैं। जैसे 3, 6, 9, 12, 15 में हर संख्या पिछली संख्या से 3 अधिक है। नियम पता चल जाए तो अनुक्रम को कितना भी आगे बढ़ा सकते हैं।")
hi("mcq", 1, "अनुक्रम 2, 4, 6, 8, ... में अगली संख्या कौन-सी है?",
   "10। ये सम संख्याएँ हैं और हर बार 2 बढ़ता है: <<8 + 2=10>>। 9 विषम संख्या है, इसलिए वह इस अनुक्रम में नहीं आती।", opts=["9", "10", "12"])
hi("fill", 1, "विषम संख्याओं 1, 3, 5, 7, ____, 11 में खाली स्थान भरिए।",
   "हर विषम संख्या पिछली से 2 अधिक होती है: <<7 + 2=9>>। फिर 9 के बाद <<9 + 2=11>> आता है, जो दिया हुआ है। इसलिए खाली स्थान में 9 आएगा।")
hi("numeric", 2, "15वीं सम संख्या कौन-सी है?",
   "सम संख्याएँ 2, 4, 6, 8, ... हैं, यानी पहली सम संख्या 2 × 1, दूसरी 2 × 2, और इसी तरह आगे। इसलिए 15वीं सम संख्या <<2 × 15=30>> है।")
hi("worked", 2, "अनुक्रम 4, 9, 14, 19, ... का नियम लिखिए और अगली दो संख्याएँ बताइए।",
   "पहले पड़ोसी संख्याओं का अंतर देखिए: <<9 - 4=5>>, <<14 - 9=5>>, <<19 - 14=5>>। हर बार 5 जुड़ता है, इसलिए नियम है '5 जोड़ो'। अगली संख्याएँ: <<19 + 5=24>> और <<24 + 5=29>>। इसलिए अगली दो संख्याएँ 24 और 29 हैं।",
   steps=["9 − 4 = 5, 14 − 9 = 5, 19 − 14 = 5", "नियम: 5 जोड़ो", "19 + 5 = 24", "24 + 5 = 29"])
hi("misconception", 2, "सीमा कहती है कि तीन विषम संख्याओं का जोड़ भी सम होगा, क्योंकि दो विषम संख्याओं का जोड़ सम होता है। क्या वह सही है?",
   "नहीं। दो विषम संख्याओं का जोड़ सम होता है, पर तीसरी विषम संख्या जोड़ते ही फिर एक बिंदु अकेला बच जाता है। जैसे <<3 + 5 + 7=15>>, जो विषम है। इसलिए तीन विषम संख्याओं का जोड़ हमेशा विषम होता है।")
hi("real_life", 2, "एक बस स्टॉप पर हर 15 मिनट में बस आती है। पहली बस सुबह 7:00 बजे आती है। पाँचवीं बस कितने बजे आएगी?",
   "बसों का समय हर बार 15 मिनट बढ़ता है। पहली से पाँचवीं बस तक 4 अंतर हैं: <<4 × 15=60>> मिनट, यानी 1 घंटा। इसलिए पाँचवीं बस सुबह 8:00 बजे आएगी।")
hi("hots", 3, "क्या किसी सम संख्या और विषम संख्या का जोड़ कभी सम हो सकता है? कारण बताइए।",
   "नहीं। सम संख्या के सारे बिंदु जोड़ों में बँट जाते हैं, पर विषम संख्या में एक बिंदु अकेला बचता है। दोनों को मिलाने पर भी वह एक बिंदु अकेला रहता है, इसलिए जोड़ हमेशा विषम होता है। जैसे <<8 + 5=13>> और <<20 + 7=27>>।")

T("mat.01.02")
en("concept", 1, "What are triangular numbers?",
   "Triangular numbers are numbers of dots that can be arranged as a triangle: 1 dot, then a row of 2 under it (3 dots), then a row of 3 (6 dots), and so on. So they are 1, 3, 6, 10, 15, ... Each new one adds a row with one more dot than the last row.")
en("mcq", 1, "Which of these is a square number?",
   "25. It can be arranged as 5 rows of 5 dots: <<5 × 5=25>>. 18 and 30 cannot be arranged as a square of dots.", opts=["18", "25", "30"])
en("fill", 1, "The cube number that comes after 8 is ____.",
   "Cube numbers are 1 × 1 × 1, 2 × 2 × 2, 3 × 3 × 3, and so on. 8 is 2 × 2 × 2, so the next cube number is <<3 × 3 × 3=27>>. The answer is 27.")
en("numeric", 2, "Find the 8th triangular number.",
   "The nth triangular number is 1 + 2 + 3 + ... up to n, because each row has one more dot. So the 8th is <<1 + 2 + 3 + 4 + 5 + 6 + 7 + 8=36>>. The 8th triangular number is 36.")
en("worked", 2, "Find the 7th square number and the 4th cube number. Which is bigger?",
   "A square number is a number times itself: the 7th square number is <<7 × 7=49>>. A cube number is a number times itself three times: the 4th cube number is <<4 × 4 × 4=64>>. Compare them: <<64 > 49=yes>>. So the 4th cube number, 64, is bigger.",
   steps=["7 × 7 = 49", "4 × 4 × 4 = 64", "64 > 49"])
en("misconception", 2, "Arjun says 3 squared is 6, because 'square' means times 2. What is wrong?",
   "Squaring means multiplying a number by itself, not by 2. So 3 squared is <<3 × 3=9>>, not 6. Picture it: a square of dots 3 wide and 3 tall has 9 dots.")
en("real_life", 2, "At a Diwali mela, diyas are set in a triangle: 1 diya in the top row, 2 in the next row, and so on, with 10 rows. How many diyas are needed?",
   "This is the 10th triangular number, because each row has one more diya than the row above. <<1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10=55>>. So 55 diyas are needed.")
en("hots", 3, "Can a number bigger than 1 be both a square number and a triangular number? Find one.",
   "Yes. 36 is the 6th square number and also the 8th triangular number. Check: <<6 × 6=36>> and <<1 + 2 + 3 + 4 + 5 + 6 + 7 + 8=36>>. So 36 can be arranged both as a 6 by 6 square and as a triangle of 8 rows.")

hi("concept", 1, "वर्ग संख्याएँ किसे कहते हैं?",
   "जिन संख्याओं के बिंदुओं को बराबर पंक्तियों और स्तंभों में सजाकर पूरा वर्ग बनाया जा सके, वे वर्ग संख्याएँ हैं। जैसे 9 बिंदुओं को 3 पंक्तियों में 3-3 करके रखा जा सकता है। वर्ग संख्याएँ 1, 4, 9, 16, 25, ... हैं, यानी 1 × 1, 2 × 2, 3 × 3 आदि।")
hi("mcq", 1, "इनमें से कौन-सी त्रिकोणीय संख्या है?",
   "10। बिंदुओं की पंक्तियाँ 1, 2, 3 और 4 रखें तो <<1 + 2 + 3 + 4=10>> बिंदु होते हैं, जो त्रिभुज बनाते हैं। 8 और 12 बिंदुओं से ऐसा त्रिभुज नहीं बनता।", opts=["8", "10", "12"])
hi("fill", 1, "घन संख्याओं 1, 8, 27, ____, 125 में खाली स्थान भरिए।",
   "घन संख्या किसी संख्या को तीन बार आपस में गुणा करने से मिलती है। 27 = 3 × 3 × 3 के बाद <<4 × 4 × 4=64>> आता है। इसलिए खाली स्थान में 64 आएगा।")
hi("numeric", 2, "9वीं वर्ग संख्या कौन-सी है?",
   "कोई भी वर्ग संख्या उस संख्या को उसी से गुणा करने पर मिलती है, जैसे चौथी वर्ग संख्या 4 × 4 है। इसलिए 9वीं वर्ग संख्या <<9 × 9=81>> है।")
hi("worked", 2, "छठी त्रिकोणीय संख्या निकालिए और बताइए कि वह पाँचवीं त्रिकोणीय संख्या से कितनी अधिक है।",
   "त्रिकोणीय संख्या में हर नई पंक्ति में एक बिंदु ज़्यादा होता है। पाँचवीं: <<1 + 2 + 3 + 4 + 5=15>>। छठी में 6 बिंदुओं की नई पंक्ति जुड़ती है: <<15 + 6=21>>। अंतर: <<21 - 15=6>>। इसलिए छठी त्रिकोणीय संख्या 21 है, जो पाँचवीं से 6 अधिक है।",
   steps=["1 + 2 + 3 + 4 + 5 = 15", "15 + 6 = 21", "21 − 15 = 6"])
hi("misconception", 2, "प्रिया ने लिखा कि 2 का घन 2 × 3 यानी 6 है। उसकी गलती बताइए।",
   "घन का अर्थ है संख्या को तीन बार आपस में गुणा करना, 3 से गुणा करना नहीं। सही उत्तर: 2 का घन <<2 × 2 × 2=8>> है। सोचिए, 2 घन लंबा, 2 चौड़ा और 2 ऊँचा ढेर बनाने में 8 छोटे घन लगते हैं।")
hi("real_life", 2, "एक मिठाई की दुकान में लड्डू के डिब्बे एक बड़े घन के आकार में रखे हैं: लंबाई, चौड़ाई और ऊँचाई तीनों में 3-3 डिब्बे। कुल कितने डिब्बे हैं?",
   "लंबाई, चौड़ाई और ऊँचाई में 3-3 डिब्बे हों तो यह 3 की घन संख्या है। कुल डिब्बे: <<3 × 3 × 3=27>>। इसलिए दुकान में 27 डिब्बे हैं।")
hi("hots", 3, "क्या कोई वर्ग संख्या 2, 3, 7 या 8 अंक पर खत्म हो सकती है? पहली 10 वर्ग संख्याएँ देखकर बताइए।",
   "पहली 10 वर्ग संख्याएँ 1, 4, 9, 16, 25, 36, 49, 64, 81, 100 हैं। इनका इकाई अंक केवल 0, 1, 4, 5, 6 या 9 है। वर्ग का इकाई अंक केवल संख्या के इकाई अंक से तय होता है, और 0 से 9 तक किसी के वर्ग का इकाई अंक 2, 3, 7 या 8 नहीं है। जैसे <<12 × 12=144>> भी 4 पर खत्म होती है। इसलिए ऐसा कभी नहीं होता।")

T("mat.01.03")
en("concept", 1, "What are Virahanka numbers?",
   "Virahanka numbers start with 1 and 2, and after that each number is the sum of the two numbers before it: 1, 2, 3, 5, 8, 13, 21, ... The Indian scholar Virahanka found them while counting the rhythms of poems made of short and long beats.")
en("mcq", 1, "What comes next in 1, 2, 4, 8, 16, ...?",
   "32. Each number is double the one before (these are the powers of 2): <<16 × 2=32>>. 24 would mean adding 8, which does not follow the rule.", opts=["20", "24", "32"])
en("fill", 1, "In the powers of 3, 1, 3, 9, 27, ____, each number is 3 times the one before.",
   "Multiply the last number by 3: <<27 × 3=81>>. So the missing power of 3 is 81.")
en("numeric", 2, "Find the two Virahanka numbers that come after 13 and 21.",
   "Each Virahanka number is the sum of the two before it. Next: <<13 + 21=34>>, then <<21 + 34=55>>. So the next two are 34 and 55.")
en("worked", 2, "A sheet of paper is folded in half again and again. How many layers thick is it after 6 folds?",
   "Each fold doubles the number of layers: 1, 2, 4, 8, ... After 6 folds, 1 layer has been doubled 6 times: <<2 × 2 × 2 × 2 × 2 × 2=64>>. So the paper is 64 layers thick.",
   steps=["Start: 1 layer", "Each fold: double", "2 × 2 × 2 × 2 × 2 × 2 = 64"])
en("misconception", 2, "Kabir says the powers of 2 are 2, 4, 6, 8, 10. What is his mistake?",
   "He is adding 2 each time, which gives the even numbers. Powers of 2 come from multiplying by 2 each time: 1, 2, 4, 8, 16, 32. For example, after 8 comes <<8 × 2=16>>, not 10.")
en("real_life", 2, "News of a village fair spreads like this: on day 1 one person knows; every day, each person who learnt it the day before tells 3 new people. How many new people learn it on day 5?",
   "The new learners each day are the powers of 3: 1, 3, 9, 27, 81. Day 4: <<9 × 3=27>>. Day 5: <<27 × 3=81>>. So 81 new people learn the news on day 5. This is why news spreads so fast.")
en("hots", 3, "In how many ways can you climb 5 stairs if each move is either 1 stair or 2 stairs?",
   "Count the ways for small numbers of stairs: 1 stair has 1 way, 2 stairs have 2 ways (1 then 1, or 2). The last move is either 1 or 2 stairs, so each count is the sum of the two before it: Virahanka numbers. 3 stairs: <<1 + 2=3>>, 4 stairs: <<2 + 3=5>>, 5 stairs: <<3 + 5=8>>. So there are 8 ways.")

hi("concept", 1, "2 की घातें कौन-सी संख्याएँ हैं?",
   "1 से शुरू करके बार-बार 2 से गुणा करने पर 2 की घातें मिलती हैं: 1, 2, 4, 8, 16, 32, 64, ... यानी हर संख्या पिछली की दुगुनी होती है। जैसे 32 के बाद <<32 × 2=64>> आता है।")
hi("mcq", 1, "विरहांक संख्याओं 1, 2, 3, 5, 8, ... में अगली संख्या क्या है?",
   "13। हर विरहांक संख्या पिछली दो संख्याओं का जोड़ होती है: <<5 + 8=13>>। 16 तो 8 का दुगुना है, जो यहाँ का नियम नहीं है।", opts=["11", "13", "16"])
hi("fill", 1, "3 की घातें: 1, 3, 9, ____, 81। खाली स्थान भरिए।",
   "3 की घातों में हर संख्या पिछली की तिगुनी होती है: <<9 × 3=27>>, और फिर <<27 × 3=81>>। इसलिए खाली स्थान में 27 आएगा।")
hi("numeric", 2, "1 से शुरू करके 10 बार दुगुना करने पर कौन-सी संख्या मिलेगी?",
   "हर बार दुगुना करने पर 2, 4, 8, 16, 32, 64, 128, 256, 512 मिलते हैं; यह 9 बार हुआ। दसवीं बार: <<512 × 2=1024>>। इसलिए उत्तर 1024 है।")
hi("worked", 2, "1, 2 से शुरू करके आठवीं विरहांक संख्या निकालिए।",
   "नियम: हर संख्या पिछली दो संख्याओं का जोड़ है। तीसरी <<1 + 2=3>>, चौथी <<2 + 3=5>>, पाँचवीं <<3 + 5=8>>, छठी <<5 + 8=13>>, सातवीं <<8 + 13=21>>, आठवीं <<13 + 21=34>>। इसलिए आठवीं विरहांक संख्या 34 है।",
   steps=["1, 2", "1 + 2 = 3, 2 + 3 = 5, 3 + 5 = 8", "5 + 8 = 13, 8 + 13 = 21", "13 + 21 = 34"])
hi("misconception", 2, "सोनू कहता है कि 3 की घातें 3, 6, 9, 12 हैं। उसकी गलती क्या है?",
   "सोनू हर बार 3 जोड़ रहा है, जिससे 3 के गुणज (3 का पहाड़ा) बनते हैं। 3 की घातों में हर बार 3 से गुणा करते हैं: 1, 3, 9, 27, 81। जैसे 9 के बाद <<9 × 3=27>> आता है, 12 नहीं।")
hi("real_life", 2, "एक खेत में पहले दिन 1 पौधा बीमार है। कीड़े के कारण हर दिन बीमार पौधों की संख्या दुगुनी हो जाती है। सातवें दिन कितने पौधे बीमार होंगे?",
   "संख्या हर दिन दुगुनी होती है: 1, 2, 4, 8, 16, 32, 64। पहले दिन से सातवें दिन तक 6 बार दुगुना होता है: <<2 × 2 × 2 × 2 × 2 × 2=64>>। इसलिए सातवें दिन 64 पौधे बीमार होंगे। इसीलिए किसान बीमारी शुरू में ही रोकते हैं।")
hi("hots", 3, "2 की घातों को क्रम से जोड़ते जाइए: 1, फिर 1 + 2, फिर 1 + 2 + 4, और आगे। आपको क्या पैटर्न दिखता है?",
   "जोड़ते जाने पर 1, 3, 7, 15, 31 मिलते हैं। हर योग अगली 2 की घात से 1 कम है: <<1 + 2 + 4 + 8=15>>, और 16 − 1 = 15। अगला: <<1 + 2 + 4 + 8 + 16=31>>, जो 32 से 1 कम है। इसलिए 2 की घातों का योग हमेशा अगली घात से 1 कम होता है।")

T("mat.01.04")
en("concept", 1, "What do you get when you add odd numbers in order, starting from 1?",
   "You always get a square number: 1 + 3 = 4, 1 + 3 + 5 = 9, 1 + 3 + 5 + 7 = 16. With dots, each odd number is an L-shaped layer that turns a square into the next bigger square.")
en("mcq", 2, "What is 1 + 3 + 5 + 7 + 9 + 11?",
   "36. These are the first 6 odd numbers, so their sum is the 6th square number: <<6 × 6=36>>. Check by adding: <<1 + 3 + 5 + 7 + 9 + 11=36>>.", opts=["30", "36", "42"])
en("fill", 1, "The triangular numbers 10 and 15 add up to the square number ____.",
   "<<10 + 15=25>>, and 25 is 5 × 5. Two triangles of dots fit together to make a square, so the answer is 25.")
en("numeric", 2, "Find 1 + 2 + 3 + 4 + 5 + 6 + 7 + 6 + 5 + 4 + 3 + 2 + 1 without adding all the numbers.",
   "Counting up from 1 to a number and back down to 1 always gives that number's square. Here we go up to 7, so the sum is <<7 × 7=49>>.")
en("worked", 2, "Find the sum of the first 10 odd numbers in two ways.",
   "Way 1, the pattern: the sum of the first n odd numbers is n × n, so the sum is <<10 × 10=100>>. Way 2, adding them: <<1 + 3 + 5 + 7 + 9 + 11 + 13 + 15 + 17 + 19=100>>. Both ways give 100.",
   steps=["The first 10 odd numbers: 1, 3, 5, ..., 19", "Sum = 10 × 10", "= 100"])
en("misconception", 2, "Meena says 1 + 3 + 5 + 7 is 7 × 7 because 7 is the last number. What is wrong?",
   "The square depends on how many odd numbers you add, not on the last one. Here there are 4 odd numbers, so the sum is <<4 × 4=16>>. Check: <<1 + 3 + 5 + 7=16>>. To get 7 × 7 you would need the first 7 odd numbers.")
en("real_life", 2, "A gardener plants marigolds in a square bed: 1 plant first, then an L-shaped row of 3 around it, then rows of 5, 7 and 9. How many plants are in the bed now?",
   "Each L-shaped row is the next odd number, and odd numbers from 1 add up to a square. Five odd numbers were planted, so there are <<5 × 5=25>> plants, a 5 by 5 square. Check: <<1 + 3 + 5 + 7 + 9=25>>.")
en("hots", 3, "Why do two triangular numbers next to each other, like 6 and 10, always add up to a square number?",
   "Draw 10 as a staircase of rows 1, 2, 3, 4 and 6 as a staircase of rows 1, 2, 3. Turn the smaller staircase upside down and fit it against the bigger one: together they fill a 4 by 4 square, and <<4 × 4=16>>. The same fitting works for any two neighbouring triangles, so their sum is always a square.")

hi("concept", 1, "1 से शुरू करके क्रम से विषम संख्याएँ जोड़ने पर कैसी संख्याएँ मिलती हैं?",
   "हमेशा वर्ग संख्याएँ मिलती हैं: 1 + 3 = 4, 1 + 3 + 5 = 9, 1 + 3 + 5 + 7 = 16। बिंदुओं में हर विषम संख्या एक L आकार की परत है, जो वर्ग को अगले बड़े वर्ग में बदल देती है।")
hi("mcq", 2, "1 + 3 + 5 + 7 + 9 + 11 + 13 + 15 का मान क्या है?",
   "64। ये पहली 8 विषम संख्याएँ हैं, इसलिए योग आठवीं वर्ग संख्या है: <<8 × 8=64>>।", opts=["49", "64", "72"])
hi("fill", 1, "त्रिकोणीय संख्याएँ 15 और 21 जुड़कर वर्ग संख्या ____ बनाती हैं।",
   "<<15 + 21=36>>, और 36 = 6 × 6 है। दो पास-पास की त्रिकोणीय संख्याएँ हमेशा मिलकर वर्ग बनाती हैं। इसलिए उत्तर 36 है।")
hi("numeric", 2, "1 + 2 + 3 + ... + 9 + 10 + 9 + ... + 3 + 2 + 1 का मान बिना सब जोड़े बताइए।",
   "1 से किसी संख्या तक ऊपर गिनकर फिर 1 तक नीचे गिनें, तो योग उस संख्या का वर्ग होता है। यहाँ 10 तक गए हैं, इसलिए योग <<10 × 10=100>> है।")
hi("worked", 2, "पहली 12 विषम संख्याओं का योग निकालिए और उनमें सबसे बड़ी विषम संख्या भी बताइए।",
   "पहली n विषम संख्याओं का योग n × n होता है: <<12 × 12=144>>। n वीं विषम संख्या दुगुने से 1 कम होती है, इसलिए 12वीं विषम संख्या <<2 × 12 - 1=23>> है। यानी 1 से 23 तक की विषम संख्याओं का योग 144 है।",
   steps=["योग = 12 × 12 = 144", "सबसे बड़ी = 2 × 12 − 1 = 23"])
hi("misconception", 2, "रवि कहता है कि 1 + 3 + 5 + 7 + 9 का योग 9 × 9 यानी 81 है, क्योंकि आखिरी संख्या 9 है। उसकी गलती सुधारिए।",
   "वर्ग इस बात पर निर्भर करता है कि कितनी विषम संख्याएँ जोड़ीं, आखिरी संख्या पर नहीं। यहाँ 5 विषम संख्याएँ हैं, इसलिए योग <<5 × 5=25>> है। जाँच: <<1 + 3 + 5 + 7 + 9=25>>।")
hi("real_life", 2, "दीवाली पर अमन दीयों को वर्ग में सजाता है: पहले 1 दीया, फिर हर बार अगली विषम संख्या के दीये L आकार में: 3, 5, 7, ... 7 × 7 का वर्ग पूरा करने के लिए आखिरी L में कितने दीये होंगे?",
   "7 × 7 का वर्ग बनाने के लिए पहली 7 विषम संख्याएँ चाहिए। सातवीं विषम संख्या <<2 × 7 - 1=13>> है। इसलिए आखिरी L में 13 दीये होंगे, और कुल दीये <<7 × 7=49>> होंगे।")
hi("hots", 3, "क्या 1 से शुरू करके क्रम से विषम संख्याएँ जोड़ते हुए योग कभी ठीक 50 हो सकता है? कारण बताइए।",
   "नहीं। ऐसे जोड़ने पर हमेशा वर्ग संख्या मिलती है: 1, 4, 9, 16, 25, 36, 49, 64, ... 50 इनमें नहीं है, क्योंकि <<7 × 7=49>> और <<8 × 8=64>> के बीच कोई वर्ग संख्या नहीं है। इसलिए योग कभी 50 नहीं हो सकता।")

T("mat.01.05")
en("concept", 1, "What is a regular polygon? Name the first three.",
   "A regular polygon is a closed shape with straight sides, where all sides are equal and all angles are equal. The first three are the equilateral triangle (3 sides), the square (4 sides) and the regular pentagon (5 sides). Their numbers of sides go 3, 4, 5, 6, ...")
en("mcq", 1, "How many sides does a regular hexagon have?",
   "6. 'Hexa' means six. Regular polygons go triangle 3, square 4, pentagon 5, hexagon 6; an octagon has 8.", opts=["5", "6", "8"])
en("fill", 2, "In a complete graph every dot is joined to every other dot. With 4 dots there are ____ lines.",
   "Each of the 4 dots joins the 3 others, but that counts every line twice (once from each end): <<4 × 3 ÷ 2=6>>. So there are 6 lines. The counts 0, 1, 3, 6, 10, ... are the triangular numbers.")
en("numeric", 2, "How many lines does a complete graph with 6 dots have?",
   "Each dot joins the other 5 dots, and each line gets counted twice: <<6 × 5 ÷ 2=15>>. So there are 15 lines, which is the 5th triangular number.")
en("worked", 3, "Small squares are put together to make bigger squares: 1 by 1, then 2 by 2, then 3 by 3, and so on. How many small squares are in the 6th shape, and how many more than in the 5th?",
   "The nth shape is an n by n square, so it has n × n small squares. 6th shape: <<6 × 6=36>>. 5th shape: <<5 × 5=25>>. Difference: <<36 - 25=11>>, which is the 6th odd number. So the 6th shape has 36 squares, 11 more than the 5th.",
   steps=["6 × 6 = 36", "5 × 5 = 25", "36 − 25 = 11"])
en("misconception", 2, "Tara thinks any shape with 4 equal sides is a regular polygon. Is she right?",
   "No. A rhombus can have 4 equal sides while its angles are not all equal, so it is not regular. A regular polygon needs equal sides and equal angles; with 4 sides, only the square is regular.")
en("real_life", 2, "In a school cricket tournament, each of 5 teams plays every other team once. How many matches are played?",
   "Think of each team as a dot and each match as a line joining two dots: that is a complete graph. Each team plays 4 others, and each match is counted twice that way: <<5 × 4 ÷ 2=10>>. So 10 matches are played.")
en("hots", 3, "In the Koch snowflake, at every step each side is replaced by 4 smaller sides. Starting from a triangle with 3 sides, how many sides are there after 3 steps?",
   "Each step multiplies the number of sides by 4. Step 1: <<3 × 4=12>>, step 2: <<12 × 4=48>>, step 3: <<48 × 4=192>>. So after 3 steps the snowflake has 192 sides; the pattern is 3, 12, 48, 192.")

hi("concept", 1, "सम बहुभुज किसे कहते हैं?",
   "सीधी भुजाओं वाली वह बंद आकृति जिसकी सभी भुजाएँ बराबर हों और सभी कोण भी बराबर हों, सम बहुभुज कहलाती है। जैसे समबाहु त्रिभुज (3 भुजाएँ), वर्ग (4 भुजाएँ) और सम पंचभुज (5 भुजाएँ)। इनकी भुजाओं की संख्या 3, 4, 5, 6, ... के क्रम में बढ़ती है।")
hi("mcq", 1, "सम अष्टभुज में कितनी भुजाएँ होती हैं?",
   "8। 'अष्ट' का अर्थ आठ है। षट्भुज में 6 भुजाएँ होती हैं और अष्टभुज में 8।", opts=["6", "7", "8"])
hi("fill", 2, "5 बिंदुओं वाले पूर्ण आलेख (हर बिंदु हर दूसरे बिंदु से जुड़ा) में ____ रेखाएँ होती हैं।",
   "हर बिंदु बाकी 4 बिंदुओं से जुड़ता है, पर इस तरह हर रेखा दो बार गिनी जाती है: <<5 × 4 ÷ 2=10>>। इसलिए 10 रेखाएँ होती हैं। रेखाओं की संख्याएँ 0, 1, 3, 6, 10 त्रिकोणीय संख्याएँ हैं।")
hi("numeric", 2, "7 बिंदुओं वाले पूर्ण आलेख में कितनी रेखाएँ होंगी?",
   "हर बिंदु बाकी 6 बिंदुओं से जुड़ता है और हर रेखा दो बार गिनी जाती है: <<7 × 6 ÷ 2=21>>। इसलिए 21 रेखाएँ होंगी।")
hi("worked", 2, "माचिस की तीलियों से त्रिभुजों की कतार बनाई जाती है: 1 त्रिभुज में 3 तीलियाँ, 2 जुड़े त्रिभुजों में 5, 3 में 7। 10 त्रिभुजों के लिए कितनी तीलियाँ चाहिए?",
   "पहले त्रिभुज में 3 तीलियाँ लगती हैं, फिर हर नए त्रिभुज के लिए 2 तीलियाँ और, क्योंकि एक भुजा पहले से है। पहले के बाद 9 नए त्रिभुज हैं: <<3 + 9 × 2=21>>। इसलिए 21 तीलियाँ चाहिए।",
   steps=["पहला त्रिभुज: 3 तीलियाँ", "बाकी 9 त्रिभुज: 9 × 2 = 18", "कुल = 3 + 18 = 21"])
hi("misconception", 2, "अली सोचता है कि 6 बिंदुओं वाले पूर्ण आलेख में 6 × 5 यानी 30 रेखाएँ होंगी। गलती बताइए।",
   "अली ने हर रेखा को दो बार गिन लिया है: A से B वाली रेखा और B से A वाली रेखा एक ही है। इसलिए 30 को 2 से भाग देना होगा: <<6 × 5 ÷ 2=15>>। सही उत्तर 15 रेखाएँ है।")
hi("real_life", 2, "एक कबड्डी प्रतियोगिता में 8 टीमें हैं और हर टीम हर दूसरी टीम से एक बार खेलती है। कुल कितने मैच होंगे?",
   "हर टीम को एक बिंदु और हर मैच को दो बिंदुओं को जोड़ने वाली रेखा मानिए; यह पूर्ण आलेख है। हर टीम 7 मैच खेलती है, पर ऐसे गिनने पर हर मैच दो बार गिना जाता है: <<8 × 7 ÷ 2=28>>। इसलिए कुल 28 मैच होंगे।")
hi("hots", 3, "एक त्रिभुज की भुजाओं के मध्य बिंदु जोड़कर उसे 4 छोटे त्रिभुजों में बाँटा जाता है। फिर हर छोटे त्रिभुज को भी इसी तरह बाँटते हैं। तीसरी बार बाँटने के बाद सबसे छोटे त्रिभुज कितने होंगे?",
   "हर बार हर त्रिभुज 4 में बँटता है, इसलिए संख्या 4 गुनी हो जाती है। पहली बार <<1 × 4=4>>, दूसरी बार <<4 × 4=16>>, तीसरी बार <<16 × 4=64>>। इसलिए 64 सबसे छोटे त्रिभुज होंगे।")
