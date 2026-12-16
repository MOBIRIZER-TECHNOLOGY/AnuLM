# Cambridge Stage 7 maths, Number: multiplying and dividing integers (n2), order of operations (n6),
# decimals: the four operations (n7). Our own words throughout.
T("cam7.mat.n2")
en("concept", 1, "What are the sign rules for multiplying two integers?",
   "Multiply the numbers without their signs first, then decide the sign. If the two signs are the same, the answer is positive; if they are different, the answer is negative. For example, <<(-4) × (-3)=12>> and <<(-4) × 3=-12>>.")
en("mcq", 1, "Five jumps of −6 on a number line make (−6) × 5. Which number do you land on, starting from 0?",
   "−30. The signs are different, one negative and one positive, so the product is negative, and 6 × 5 is 30. −11 would come from subtracting 5, not from multiplying.",
   opts=["30", "−30", "−11"])
en("fill", 1, "Use the sign rule for division to fill in the blank: (−48) ÷ (−6) = ____",
   "8. Dividing a negative number by a negative number gives a positive answer, and <<48 ÷ 6=8>>. Check by multiplying back: <<8 × (-6)=-48>>.")
en("numeric", 2, "The temperature in a cold store falls by 3 °C every hour. What is the total change in temperature after 7 hours?",
   "A fall is a negative change, so each hour the change is −3 °C. Over 7 hours the change is <<7 × (-3)=-21>>. So the temperature changes by −21 °C, which means it falls by 21 degrees.")
en("worked", 2, "Work out (−2) × (−5) × (−3).",
   "Multiply two numbers at a time and watch the sign. First <<(-2) × (-5)=10>>, positive because both are negative. Then <<10 × (-3)=-30>>, negative because the signs are different. So the answer is −30. A quick check: three negative signs give a negative answer.",
   steps=["(−2) × (−5) = 10", "10 × (−3) = −30", "Answer: −30"])
en("misconception", 2, "Anu says (−3) × (−4) is −12, because a negative times a negative must be even more negative. What is the right answer and why?",
   "The product is positive 12. Look at a pattern: (−3) × 2 is −6, (−3) × 1 is −3, (−3) × 0 is 0. Each time the second number goes down by 1, the answer goes up by 3. Carry on and (−3) × (−1) is 3, and so <<(-3) × (-4)=12>>. Two negative signs give a positive product.")
en("real_life", 2, "In May, the water in a village pond goes down by 4 cm every day. Taking 'up' as positive, what is the change in the water level after 9 days without rain?",
   "Each day the change is −4 cm. After 9 days the change is <<9 × (-4)=-36>>. So the change is −36 cm, which means the water is 36 cm lower than before.")
en("hots", 3, "Without multiplying, decide whether (−1) × (−2) × (−3) × (−4) × (−5) is positive or negative. Then find its value.",
   "Every pair of negative signs makes a positive. Here there are 5 negative numbers: two pairs and one left over, so the product is negative. The size is <<1 × 2 × 3 × 4 × 5=120>>, so the product is −120. Check: <<(-1) × (-2) × (-3) × (-4) × (-5)=-120>>. In general, an odd number of negative signs gives a negative product.")

hi("concept", 1, "दो पूर्णांकों का भाग करते समय उत्तर का चिह्न कैसे तय करते हैं?",
   "पहले चिह्न छोड़कर संख्याओं का भाग कीजिए, फिर चिह्न तय कीजिए। दोनों के चिह्न एक जैसे हों तो उत्तर धनात्मक होता है, और अलग-अलग हों तो ऋणात्मक। जैसे <<(-20) ÷ (-4)=5>> और <<(-20) ÷ 4=-5>>। यह नियम गुणा के नियम जैसा ही है।")
hi("mcq", 1, "(−7) × (−8) का मान क्या है?",
   "56। दोनों संख्याएँ ऋणात्मक हैं, यानी चिह्न एक जैसे हैं, इसलिए गुणनफल धनात्मक होगा, और 7 × 8 = 56 है। −15 तो जोड़ने पर आता, गुणा करने पर नहीं।",
   opts=["−56", "56", "−15"])
hi("fill", 1, "गुणा के चिह्न-नियम से रिक्त स्थान भरिए: 9 × (−6) = ____",
   "−54। एक धनात्मक और एक ऋणात्मक संख्या का गुणनफल ऋणात्मक होता है, और <<9 × 6=54>>। इसलिए उत्तर −54 है।")
hi("numeric", 2, "एक पनडुब्बी समुद्र तल से हर मिनट 5 मीटर नीचे जाती है। 8 मिनट बाद उसकी स्थिति कौन-सा पूर्णांक दिखाएगा?",
   "नीचे जाना ऋणात्मक है, यानी हर मिनट −5 मीटर। 8 मिनट में: <<8 × (-5)=-40>>। इसलिए पनडुब्बी −40 मीटर पर होगी, यानी समुद्र तल से 40 मीटर नीचे।")
hi("worked", 2, "बाएँ से दाएँ भाग करते हुए (−72) ÷ 8 ÷ (−3) को सरल कीजिए।",
   "भाग बाएँ से दाएँ क्रम में करते हैं। पहले <<(-72) ÷ 8=-9>>, चिह्न अलग हैं इसलिए उत्तर ऋणात्मक। फिर <<(-9) ÷ (-3)=3>>, दोनों ऋणात्मक हैं इसलिए उत्तर धनात्मक। इसलिए उत्तर 3 है।",
   steps=["(−72) ÷ 8 = −9", "(−9) ÷ (−3) = 3", "उत्तर: 3"])
hi("misconception", 2, "सलमा सोचती है कि गुणा करने से संख्या हमेशा बड़ी होती है, इसलिए 4 × (−3) का उत्तर 4 से बड़ा होगा। क्या वह सही है?",
   "नहीं। ऋणात्मक संख्या से गुणा करने पर उत्तर ऋणात्मक हो जाता है। 4 × (−3) का अर्थ है −3 को 4 बार जोड़ना: −3, −6, −9, −12। इसलिए <<4 × (-3)=-12>>, जो 4 से बहुत छोटा है। 'गुणा से संख्या बढ़ती है' केवल 1 से बड़ी धनात्मक संख्याओं के लिए सच है।")
hi("real_life", 2, "एक दुकानदार घाटे को ऋणात्मक संख्या से लिखता है। एक हफ़्ते के 7 दिनों में उसे कुल ₹840 का घाटा हुआ, हर दिन बराबर। रोज़ का घाटा पूर्णांक में लिखिए।",
   "कुल घाटा −840 रुपये है। इसे 7 बराबर दिनों में बाँटिए: <<(-840) ÷ 7=-120>>। इसलिए हर दिन का घाटा −120 रुपये था, यानी रोज़ ₹120 का नुकसान।")
hi("hots", 3, "दो पूर्णांकों का गुणनफल −24 है और उनका योग 5 है। वे संख्याएँ कौन-सी हैं?",
   "गुणनफल ऋणात्मक है, इसलिए एक संख्या धनात्मक और दूसरी ऋणात्मक है। योग धनात्मक है, इसलिए धनात्मक संख्या बड़ी है। 24 के गुणनखंड-जोड़े आज़माइए: 24 और −1 का योग 23, 12 और −2 का 10, और 8 और −3 का योग <<8 + (-3)=5>> है। साथ ही <<8 × (-3)=-24>>। इसलिए संख्याएँ 8 और −3 हैं।")

T("cam7.mat.n6")
en("concept", 1, "What does 'order of operations' mean in a calculation?",
   "When a calculation has more than one operation, everyone must do them in the same order to get the same answer. First work out brackets, then multiplication and division from left to right, then addition and subtraction from left to right. For example, in 5 + 2 × 3 we multiply first: <<5 + 2 × 3=11>>.")
en("mcq", 1, "What is 20 − 4 × 3?",
   "8. Multiplication comes before subtraction, so first 4 × 3 is 12, and then <<20 - 12=8>>. 48 is what you get if you wrongly subtract first.",
   opts=["48", "8", "12"])
en("fill", 1, "Fill in the blank with the correct value: (6 + 4) × 5 = ____",
   "50. The bracket is worked out first: <<6 + 4=10>>. Then <<10 × 5=50>>.")
en("numeric", 2, "Work out 36 ÷ (9 − 3) + 2 × 7.",
   "Brackets first: <<9 - 3=6>>. Next the division and the multiplication: <<36 ÷ 6=6>> and <<2 × 7=14>>. Last, the addition: <<6 + 14=20>>. So the answer is 20.")
en("worked", 2, "Simplify 50 − (8 + 4) × 3 + 6.",
   "Brackets first: <<8 + 4=12>>. Then the multiplication: <<12 × 3=36>>. Now only subtraction and addition are left, and they are done from left to right: <<50 - 36=14>>, then <<14 + 6=20>>. So the answer is 20.",
   steps=["50 − (8 + 4) × 3 + 6", "= 50 − 12 × 3 + 6", "= 50 − 36 + 6", "= 14 + 6", "= 20"])
en("misconception", 2, "Kabir worked out 12 − 5 + 3 by adding first: 5 and 3 make 8, and 12 minus 8 is 4. What went wrong?",
   "Addition and subtraction have the same rank, so we work from left to right; addition does not come first. The right way is <<12 - 5=7>>, then <<7 + 3=10>>. So 12 − 5 + 3 is 10, not 4. Kabir's answer would be right only if the question had brackets, 12 − (5 + 3).")
en("real_life", 2, "Pooja buys 3 notebooks at ₹25 each and a pen for ₹10. She pays with a ₹100 note. Write one calculation with brackets for her change and work it out.",
   "The cost is 3 × 25 + 10, and the change is 100 minus all of that, so the cost goes in brackets: 100 − (3 × 25 + 10). Inside the bracket, <<3 × 25=75>> and <<75 + 10=85>>. Then the change is <<100 - 85=15>>. Pooja gets ₹15 back.")
en("hots", 3, "Put one pair of brackets into 2 + 3 × 4 + 5 to make the answer as large as possible. What is the largest answer?",
   "Try the places that change the order. With no brackets it is <<2 + 3 × 4 + 5=19>>. (2 + 3) × 4 + 5 gives <<(2 + 3) × 4 + 5=25>>. 2 + 3 × (4 + 5) gives <<2 + 3 × (4 + 5)=29>>. Any other place for the brackets, such as around 3 × 4 or around the whole sum, still gives 19. So the largest answer is 29, with brackets around 4 + 5.")

hi("concept", 1, "कोष्ठक (brackets) वाले प्रश्न में सबसे पहले क्या हल करते हैं, और क्यों?",
   "सबसे पहले कोष्ठक के अंदर का भाग हल करते हैं, क्योंकि कोष्ठक बताता है कि यह हिस्सा एक साथ गिना जाए। उसके बाद गुणा-भाग और फिर जोड़-घटाव, दोनों बाएँ से दाएँ। जैसे (3 + 5) × 2 में पहले <<3 + 5=8>>, फिर <<8 × 2=16>>।")
hi("mcq", 1, "18 ÷ 3 × 2 का मान क्या है?",
   "12। गुणा और भाग का दर्जा बराबर है, इसलिए बाएँ से दाएँ चलते हैं: पहले <<18 ÷ 3=6>>, फिर <<6 × 2=12>>। 3 तब आता है जब गलती से पहले 3 × 2 कर लें।",
   opts=["3", "12", "9"])
hi("fill", 1, "पहले गुणा, फिर जोड़: यह नियम याद रखकर खाली जगह भरिए: 7 + 3 × 6 = ____",
   "25। गुणा पहले होगा: <<3 × 6=18>>, फिर जोड़: <<7 + 18=25>>।")
hi("numeric", 2, "(15 − 7) × (2 + 4) ÷ 3 का मान निकालिए।",
   "दोनों कोष्ठक पहले: <<15 - 7=8>> और <<2 + 4=6>>। फिर बाएँ से दाएँ: <<8 × 6=48>>, फिर <<48 ÷ 3=16>>। इसलिए उत्तर 16 है।")
hi("worked", 2, "सरल कीजिए: 100 − 4 × (20 − 5) + 10 ÷ 2",
   "पहले कोष्ठक: <<20 - 5=15>>। फिर गुणा और भाग: <<4 × 15=60>> और <<10 ÷ 2=5>>। अब बाएँ से दाएँ घटाना और जोड़ना: <<100 - 60=40>>, फिर <<40 + 5=45>>। इसलिए उत्तर 45 है।",
   steps=["100 − 4 × (20 − 5) + 10 ÷ 2", "= 100 − 4 × 15 + 10 ÷ 2", "= 100 − 60 + 5", "= 40 + 5", "= 45"])
hi("misconception", 2, "रीना ने 24 ÷ 4 × 2 में पहले 4 × 2 किया और 24 ÷ 8 से उत्तर 3 लिखा, क्योंकि उसे लगा गुणा हमेशा भाग से पहले होता है। सही उत्तर क्या है?",
   "गुणा और भाग का दर्जा बराबर है; इनमें जो बाईं ओर पहले आए, वही पहले होता है। यहाँ भाग पहले है: <<24 ÷ 4=6>>, फिर <<6 × 2=12>>। इसलिए सही उत्तर 12 है, 3 नहीं।")
hi("real_life", 2, "माँ ने बाज़ार से 2 किलो आलू ₹30 प्रति किलो और 3 किलो प्याज़ ₹40 प्रति किलो खरीदे। कुल खर्च के लिए एक व्यंजक लिखकर हल कीजिए।",
   "आलू का खर्च 2 × 30 है और प्याज़ का 3 × 40, और दोनों को जोड़ना है: 2 × 30 + 3 × 40। गुणा पहले: <<2 × 30=60>> और <<3 × 40=120>>। फिर जोड़: <<60 + 120=180>>। इसलिए कुल खर्च ₹180 हुआ।")
hi("hots", 3, "चार बार 4 लिखकर, +, −, ×, ÷ और कोष्ठक की मदद से उत्तर 2 बनाइए। फिर उत्तर 0 भी बनाइए।",
   "एक तरीका है (4 × 4) ÷ (4 + 4)। कोष्ठक पहले: <<4 × 4=16>> और <<4 + 4=8>>, फिर <<16 ÷ 8=2>>। दूसरा तरीका: <<4 ÷ 4 + 4 ÷ 4=2>>, क्योंकि दोनों भाग 1-1 देते हैं। उत्तर 0 के लिए: <<4 + 4 - 4 - 4=0>>, या (4 − 4) × 4 × 4, जिसमें कोष्ठक ही 0 बन जाता है। आप अपने तरीके भी खोजिए।")

T("cam7.mat.n7")
en("concept", 1, "How do we line up decimals when we add or subtract them?",
   "Write the numbers so that the decimal points sit in one column. This puts tenths under tenths and hundredths under hundredths. Fill empty places with zeros if it helps. For example, 4.5 + 2.35 is set out as 4.50 + 2.35, which gives <<4.5 + 2.35=6.85>>.")
en("mcq", 1, "Choose the correct product of the decimals 0.6 and 0.3.",
   "0.18. Multiply 6 × 3 to get 18, then count decimal places: one in 0.6 and one in 0.3 make two, so <<0.6 × 0.3=0.18>>. 0.9 is the sum of the two numbers, not the product.",
   opts=["1.8", "0.18", "0.9"])
en("fill", 1, "Fill in the blank: 5.4 − 2.75 = ____",
   "2.65. Write 5.4 as 5.40 so that both numbers have two decimal places, then subtract: <<5.4 - 2.75=2.65>>.")
en("numeric", 2, "A ribbon 3.6 m long is cut into 4 equal pieces. How long is each piece?",
   "Equal pieces means we divide: <<3.6 ÷ 4=0.9>>. Each piece is 0.9 m long, which is 90 cm.")
en("worked", 2, "Work out 2.4 × 1.5 without a calculator, showing your method.",
   "Ignore the decimal points first and multiply the whole numbers: <<24 × 15=360>>. There is one decimal place in 2.4 and one in 1.5, so the answer has two: 3.60, which is 3.6. Check with an estimate: 2 × 1.5 is 3, so 3.6 makes sense. The full step is <<2.4 × 1.5=3.6>>.",
   steps=["24 × 15 = 360", "Decimal places: 1 + 1 = 2", "So 2.4 × 1.5 = 3.60", "= 3.6"])
en("misconception", 2, "Seema says 0.5 × 0.4 is 2.0, because 5 × 4 is 20. What mistake is she making?",
   "She put the decimal point in the wrong place. 0.5 and 0.4 each have one decimal place, so the product has two: 0.20, which is 0.2. A quick check: 0.5 is a half, and half of 0.4 is 0.2. So <<0.5 × 0.4=0.2>>. Multiplying by a number less than 1 makes the answer smaller, not bigger.")
en("real_life", 2, "At a kirana shop, rice costs ₹48.50 per kg. How much do 2.5 kg of rice cost?",
   "Cost = price of 1 kg × number of kg. So the cost is <<48.5 × 2.5=121.25>>. 2.5 kg of rice cost ₹121.25.")
en("hots", 3, "Is it always true that dividing makes a number smaller? Test it with 6 ÷ 0.5 and explain.",
   "No. Dividing by a number less than 1 makes the answer bigger. 6 ÷ 0.5 asks how many halves fit into 6. Each whole holds 2 halves, so <<6 ÷ 0.5=12>>. Dividing a positive number by a number bigger than 1 does make it smaller, for example <<6 ÷ 2=3>>. So the statement is only true for divisors bigger than 1.")

hi("concept", 1, "दशमलव संख्याओं का गुणा करते समय उत्तर में दशमलव बिंदु कहाँ लगाते हैं?",
   "पहले दशमलव बिंदु छोड़कर पूर्ण संख्याओं की तरह गुणा कीजिए। फिर दोनों संख्याओं में दशमलव के बाद कुल जितने अंक हैं, उत्तर में भी दशमलव के बाद उतने अंक रखिए। जैसे 1.2 × 0.3 में <<12 × 3=36>>, और कुल दो दशमलव स्थान हैं, इसलिए उत्तर 0.36 है।")
hi("mcq", 1, "3.5 + 1.75 का मान क्या है?",
   "5.25। दशमलव बिंदु एक के नीचे एक रखिए, 3.50 और 1.75, फिर जोड़िए: <<3.5 + 1.75=5.25>>। 2.10 तब आता है जब अंकों को बिंदु मिलाए बिना जोड़ दें।",
   opts=["5.25", "2.10", "4.80"])
hi("fill", 1, "दशमलव बिंदु एक सीध में रखकर घटाइए और उत्तर लिखिए: 8 − 2.6 = ____",
   "5.4। 8 को 8.0 लिखिए ताकि दोनों में एक-एक दशमलव स्थान हो, फिर घटाइए: <<8 - 2.6=5.4>>।")
hi("numeric", 2, "एक बोतल में 1.25 लीटर पानी आता है। ऐसी 6 बोतलों में कुल कितना पानी आएगा?",
   "हर बोतल में 1.25 लीटर है और बोतलें 6 हैं, इसलिए गुणा कीजिए: <<1.25 × 6=7.5>>। कुल 7.5 लीटर पानी आएगा।")
hi("worked", 2, "9.6 ÷ 0.4 का मान निकालिए और तरीका दिखाइए।",
   "भाजक 0.4 को पूर्ण संख्या बनाने के लिए भाज्य और भाजक दोनों को 10 से गुणा कीजिए; इससे भागफल नहीं बदलता। 9.6 बनता है <<9.6 × 10=96>> और 0.4 बनता है <<0.4 × 10=4>>। अब <<96 ÷ 4=24>>। इसलिए 9.6 ÷ 0.4 का मान 24 है।",
   steps=["9.6 ÷ 0.4 = 96 ÷ 4", "= 24", "उत्तर: 24"])
hi("misconception", 2, "अमन ने 1.2 ÷ 4 का उत्तर 3 लिखा। उसकी गलती क्या है?",
   "अमन ने दशमलव बिंदु पर ध्यान नहीं दिया और 12 ÷ 4 कर दिया। 1.2 तो 4 से छोटा है, इसलिए भागफल 1 से कम होना चाहिए। 1.2 में 12 दशांश हैं, और 12 दशांश को 4 से बाँटने पर 3 दशांश मिलते हैं। इसलिए <<1.2 ÷ 4=0.3>>, यानी सही उत्तर 0.3 है।")
hi("real_life", 2, "पटना से गया की बस का किराया ₹112.50 है। एक परिवार के 4 लोगों ने टिकट लिए और ₹500 दिए। उन्हें कितने रुपये वापस मिलेंगे?",
   "कुल किराया: <<112.5 × 4=450>> रुपये। वापसी: <<500 - 450=50>> रुपये। इसलिए परिवार को ₹50 वापस मिलेंगे।")
hi("hots", 3, "किसी संख्या को 0.1 से गुणा करना और 10 से भाग देना, क्या दोनों का उत्तर हमेशा एक होता है? 45 लेकर जाँचिए और कारण बताइए।",
   "हाँ। 0.1 का मतलब है एक दशांश, यानी दस में से एक भाग। किसी संख्या का दसवाँ भाग लेना वही है जो 10 से भाग देना। जाँच: <<45 × 0.1=4.5>> और <<45 ÷ 10=4.5>>, दोनों बराबर हैं। इसी तरह 0.01 से गुणा करना 100 से भाग देने जैसा है।")
