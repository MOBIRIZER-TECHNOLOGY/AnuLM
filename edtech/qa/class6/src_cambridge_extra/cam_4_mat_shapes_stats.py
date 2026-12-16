# Cambridge Stage 7 maths, Geometry and measure: 3D shapes, nets, surface area and volume of cuboids (g7,
# marked verify: kept to standard facts), transformations on a grid (g9); Statistics and probability:
# averages and range (s3), probability scale (s4). Our own words throughout.
T("cam7.mat.g7")
en("concept", 1, "What are the faces, edges and vertices of a cuboid?",
   "A cuboid, like a brick or a matchbox, is a 3D shape. Its flat surfaces are faces (it has 6), the lines where two faces meet are edges (12), and the corners are vertices (8). A cube is a special cuboid whose faces are all equal squares.")
en("mcq", 1, "A cuboid is 5 cm long, 4 cm wide and 3 cm high. What is its volume?",
   "60 cm³. Volume = length × width × height = <<5 × 4 × 3=60>> cm³. 12 is only the sum of the three lengths, and 94 is the surface area in cm², which measures the outside, not the space inside.",
   opts=["12 cm³", "60 cm³", "94 cm³"])
en("fill", 1, "A flat shape that can be folded up to make a 3D solid is called a ____ of the solid.",
   "net. For example, six equal squares joined in a cross shape fold up into a cube. Not every arrangement of six squares works, so we test a net by imagining the folding.")
en("numeric", 2, "Find the surface area of a cube whose edges are 4 cm long.",
   "A cube has 6 faces, and each is a square of area <<4 × 4=16>> cm². So the surface area is <<6 × 16=96>> cm².")
en("worked", 2, "Find the surface area of a cuboid 8 cm long, 5 cm wide and 3 cm high.",
   "A cuboid has three pairs of equal rectangular faces. Top and bottom: <<2 × 8 × 5=80>> cm². Front and back: <<2 × 8 × 3=48>> cm². The two ends: <<2 × 5 × 3=30>> cm². Total: <<80 + 48 + 30=158>> cm². So the surface area is 158 cm².",
   steps=["Top and bottom: 2 × 8 × 5 = 80", "Front and back: 2 × 8 × 3 = 48", "Two ends: 2 × 5 × 3 = 30", "Total: 80 + 48 + 30 = 158 cm²"])
en("misconception", 2, "Raju says a box 10 cm by 2 cm by 3 cm and a box 5 cm by 4 cm by 3 cm hold the same amount, so they must need the same amount of cardboard. Is he right?",
   "The volumes are equal: <<10 × 2 × 3=60>> and <<5 × 4 × 3=60>> cm³. But cardboard covers the outside, which is the surface area, and that can differ. First box: <<2 × (10 × 2 + 10 × 3 + 2 × 3)=112>> cm². Second box: <<2 × (5 × 4 + 5 × 3 + 4 × 3)=94>> cm². So the second box needs less cardboard. The same volume does not mean the same surface area.")
en("real_life", 2, "A water tank on a roof is a cuboid 2 m long, 1.5 m wide and 1 m high. How many litres can it hold, if 1 cubic metre holds 1000 litres?",
   "Volume = <<2 × 1.5 × 1=3>> cubic metres. Each cubic metre holds 1000 litres, so the tank holds <<3 × 1000=3000>> litres.")
en("hots", 3, "How many 1 cm cubes fit in a box 6 cm by 4 cm by 5 cm? If every edge of the box is doubled, how many times as many cubes fit?",
   "Cubes fit in layers. The bottom layer holds <<6 × 4=24>> cubes, and there are 5 layers, so <<24 × 5=120>> cubes fit. With every edge doubled, the box is 12 by 8 by 10 and holds <<12 × 8 × 10=960>> cubes. That is <<960 ÷ 120=8>> times as many, not 2 times, because each of the three lengths doubled: 2 × 2 × 2.")

hi("concept", 1, "घनाभ (cuboid) और घन (cube) में क्या अंतर है?",
   "दोनों के 6 फलक, 12 किनारे और 8 शीर्ष होते हैं। घनाभ के फलक आयत होते हैं, जैसे ईंट या माचिस की डिब्बी। घन के सभी फलक बराबर वर्ग होते हैं, जैसे लूडो का पासा। इसलिए हर घन एक खास घनाभ है, पर हर घनाभ घन नहीं होता।")
hi("mcq", 1, "एक घनाभ में कितने किनारे (edges) होते हैं?",
   "12। ऊपर वाले फलक के 4 किनारे, नीचे वाले फलक के 4 किनारे, और 4 खड़े किनारे जो इन्हें जोड़ते हैं: <<4 + 4 + 4=12>>। 6 फलकों की संख्या है और 8 शीर्षों की।",
   opts=["6", "8", "12"])
hi("fill", 1, "घनाभ का आयतन निकालने के लिए लंबाई, चौड़ाई और ____ का गुणा करते हैं।",
   "ऊँचाई। आयतन बताता है कि वस्तु कितनी जगह घेरती है, और घनाभ में यह तीनों मापों का गुणनफल है। जैसे 3 सेमी, 2 सेमी और 4 सेमी वाले घनाभ का आयतन <<3 × 2 × 4=24>> घन सेमी है।")
hi("numeric", 2, "7 सेमी भुजा वाले घन का आयतन कितना है?",
   "घन की लंबाई, चौड़ाई और ऊँचाई तीनों बराबर होती हैं, इसलिए आयतन = भुजा × भुजा × भुजा = <<7 × 7 × 7=343>> घन सेमी।")
hi("worked", 2, "एक छोटा डिब्बा 5 सेमी लंबा, 3 सेमी चौड़ा और 2 सेमी ऊँचा है। उसे पूरा ढकने के लिए कितना कागज़ चाहिए, यानी उसका पृष्ठीय क्षेत्रफल कितना है?",
   "घनाभ में बराबर फलकों के तीन जोड़े होते हैं। ऊपर-नीचे: <<2 × 5 × 3=30>> वर्ग सेमी। आगे-पीछे: <<2 × 5 × 2=20>> वर्ग सेमी। दोनों बगल: <<2 × 3 × 2=12>> वर्ग सेमी। कुल: <<30 + 20 + 12=62>> वर्ग सेमी। इसलिए 62 वर्ग सेमी कागज़ चाहिए।",
   steps=["ऊपर-नीचे: 2 × 5 × 3 = 30", "आगे-पीछे: 2 × 5 × 2 = 20", "दोनों बगल: 2 × 3 × 2 = 12", "कुल: 30 + 20 + 12 = 62 वर्ग सेमी"])
hi("misconception", 2, "रानी ने घन का जाल (net) बनाने के लिए 6 बराबर वर्ग एक सीधी पंक्ति में जोड़ दिए। क्या इसे मोड़कर घन बनेगा?",
   "नहीं। पंक्ति के पहले 4 वर्ग मोड़ने पर चारों ओर लिपटकर एक नली बना देते हैं, और बाकी 2 वर्ग उन्हीं के ऊपर आ जाते हैं, जबकि नली के दोनों सिरे खुले रह जाते हैं। सही जाल में 4 वर्ग एक पंक्ति में हों और एक-एक वर्ग उस पंक्ति के ऊपर और नीचे लगा हो, जैसे क्रॉस का आकार। तब <<4 + 1 + 1=6>> फलक ठीक जगह आते हैं।")
hi("real_life", 2, "एक मकान की नींव के लिए 4 मीटर लंबा, 3 मीटर चौड़ा और 0.5 मीटर गहरा गड्ढा खोदना है। कितने घन मीटर मिट्टी निकलेगी?",
   "गड्ढा घनाभ के आकार का है, इसलिए निकली मिट्टी का आयतन = लंबाई × चौड़ाई × गहराई = <<4 × 3 × 0.5=6>> घन मीटर। इसलिए 6 घन मीटर मिट्टी निकलेगी।")
hi("hots", 3, "1 सेमी भुजा वाले 24 छोटे घनों को जोड़कर कितने अलग-अलग ठोस घनाभ बन सकते हैं, जिनकी सभी भुजाएँ पूरे सेमी में हों? कुछ की जाँच कीजिए।",
   "हर घनाभ का आयतन 24 घन सेमी होगा, इसलिए लंबाई, चौड़ाई और ऊँचाई का गुणनफल 24 होना चाहिए। ऐसे सभी माप हैं: 1, 1, 24; 1, 2, 12; 1, 3, 8; 1, 4, 6; 2, 2, 6; 2, 3, 4। यानी 6 अलग घनाभ। तीन की जाँच: <<1 × 2 × 12=24>>, <<2 × 2 × 6=24>>, <<2 × 3 × 4=24>>। आयतन बराबर है पर आकार अलग; 2, 3, 4 वाला सबसे गठीला है, इसलिए उसे ढकने में सबसे कम कागज़ लगेगा।")

T("cam7.mat.g9")
en("concept", 1, "What is a translation of a shape?",
   "A translation slides a shape to a new place without turning or flipping it. Every point moves the same distance in the same direction. For example, sliding a triangle 3 squares right and 2 squares up moves its corner (1, 1) to (4, 3). The shape keeps its size and faces the same way.")
en("mcq", 1, "Which transformation flips a shape over a mirror line?",
   "reflection. A reflection makes a mirror image of the shape on the other side of a mirror line. A translation only slides a shape, and a rotation turns it about a point.",
   opts=["translation", "reflection", "rotation"])
en("fill", 1, "A rotation turns a shape about a fixed point called the centre of ____.",
   "rotation. Every point of the shape turns through the same angle, for example a quarter turn of 90°, about that centre, and the centre itself stays still.")
en("numeric", 2, "The point (2, 5) is translated 4 units right and 3 units down. What are its new coordinates?",
   "Moving right adds to the x-coordinate, and moving down takes away from the y-coordinate. New x: <<2 + 4=6>>. New y: <<5 - 3=2>>. So the new point is (6, 2).")
en("worked", 2, "Reflect the point (3, 2) in the y-axis. Separately, reflect it in the x-axis. Write both images.",
   "The y-axis is the up-down line, so reflecting in it swaps left and right: the x-coordinate changes sign and y stays the same, giving (−3, 2). The x-axis is the across line, so reflecting in it swaps up and down: y changes sign, giving (3, −2). Check the first one: the point and its image are <<3 - (-3)=6>> units apart, twice the point's distance of 3 from the mirror line.",
   steps=["In the y-axis: (3, 2) goes to (−3, 2)", "In the x-axis: (3, 2) goes to (3, −2)", "Point to image: 3 − (−3) = 6 units"])
en("misconception", 2, "Simran says that in a reflection the shape just slides across the mirror line and still faces the same way. What is wrong?",
   "A reflection flips the shape; it does not just slide it. The image is reversed, the way your right hand looks like a left hand in a mirror. Each point ends up the same distance from the mirror line on the other side. For a point 2 squares to the left of the line, the image is 2 squares to the right, so they are <<2 + 2=4>> squares apart. A slide without flipping would be a translation.")
en("real_life", 2, "A ceiling fan blade points straight up. The fan turns 90° clockwise and then another 180° clockwise. Which way does that blade point now?",
   "Add the turns: <<90 + 180=270>>°, which is three quarter turns clockwise. Straight up goes to right after 90°, to down after 180°, and to left after 270°. So the blade now points to the left.")
en("hots", 3, "A triangle has corners (1, 1), (3, 1) and (1, 4). It is translated 2 right and 1 up. Does its area change? Find the area before and after.",
   "A translation only slides a shape, so its size and shape stay the same. Before: the side from (1, 1) to (3, 1) has length <<3 - 1=2>>, and the side from (1, 1) to (1, 4) has length <<4 - 1=3>>; they meet at a right angle. Area = <<2 × 3 ÷ 2=3>> square units. After the move the corners are (3, 2), (5, 2) and (3, 5), and those two sides are still 2 and 3. So the area is still 3 square units.")

hi("concept", 1, "परावर्तन (reflection) किसे कहते हैं?",
   "परावर्तन में आकृति एक दर्पण रेखा के पार पलट जाती है, जैसे आईने में प्रतिबिंब। हर बिंदु दर्पण रेखा से जितनी दूर होता है, उसका प्रतिबिंब दूसरी ओर उतनी ही दूर होता है। आकृति का आकार और माप नहीं बदलते, केवल वह उलटी दिखती है।")
hi("mcq", 1, "किसी आकृति को बिना घुमाए और बिना पलटे केवल खिसकाने को क्या कहते हैं?",
   "स्थानांतरण। इसमें आकृति का हर बिंदु एक ही दिशा में बराबर दूरी तक खिसकता है। परावर्तन में आकृति पलटती है और घूर्णन में घूमती है।",
   opts=["स्थानांतरण", "परावर्तन", "घूर्णन"])
hi("fill", 1, "घूर्णन में आकृति जिस स्थिर बिंदु के चारों ओर घूमती है, उसे घूर्णन का ____ कहते हैं।",
   "केंद्र। घूर्णन का केंद्र अपनी जगह पर रहता है, और बाकी सब बिंदु उसके चारों ओर एक ही कोण से घूमते हैं।")
hi("numeric", 2, "बिंदु (7, 4) को 5 इकाई बाईं ओर और 2 इकाई ऊपर खिसकाया गया। नया बिंदु क्या होगा?",
   "बाईं ओर जाने पर x घटता है और ऊपर जाने पर y बढ़ता है। नया x: <<7 - 5=2>>। नया y: <<4 + 2=6>>। इसलिए नया बिंदु (2, 6) है।")
hi("worked", 2, "बिंदु A(4, 1) को मूल बिंदु (0, 0) के चारों ओर 180° घुमाइए। नया बिंदु क्या होगा?",
   "आधा चक्कर (180°) घुमाने पर बिंदु मूल बिंदु के ठीक दूसरी ओर, उतनी ही दूरी पर पहुँचता है। इसलिए दोनों निर्देशांकों का चिह्न बदल जाता है: x के लिए <<0 - 4=-4>> और y के लिए <<0 - 1=-1>>। इसलिए नया बिंदु (−4, −1) है।",
   steps=["180° घूर्णन में (x, y) का प्रतिबिंब (−x, −y) होता है", "A(4, 1) का प्रतिबिंब (−4, −1)"])
hi("misconception", 2, "मोहित कहता है कि घूर्णन के बाद आकृति छोटी या बड़ी हो सकती है। क्या यह सही है?",
   "नहीं। घूर्णन में आकृति केवल घूमती है; उसकी भुजाएँ, कोण और क्षेत्रफल वही रहते हैं। जैसे 3 सेमी भुजा का वर्ग घुमाने के बाद भी 3 सेमी भुजा का रहेगा, और उसका क्षेत्रफल <<3 × 3=9>> वर्ग सेमी ही रहेगा। परावर्तन और स्थानांतरण में भी माप नहीं बदलते।")
hi("real_life", 2, "एम्बुलेंस के आगे उसका अंग्रेज़ी नाम उलटे अक्षरों में क्यों लिखा होता है?",
   "आगे चल रही गाड़ी का ड्राइवर पीछे की गाड़ी को अपने दर्पण में देखता है, और दर्पण हर चीज़ का परावर्तन करता है, यानी बाएँ-दाएँ उलट देता है। अगर शब्द पहले से उलटा लिखा हो, तो दर्पण उसे दोबारा उलटकर सीधा कर देता है। इसलिए ड्राइवर तुरंत पढ़ लेता है कि पीछे एम्बुलेंस है और रास्ता दे देता है।")
hi("hots", 3, "बिंदु (2, 3) को पहले y-अक्ष में परावर्तित किया, फिर उस प्रतिबिंब को x-अक्ष में। अंत में बिंदु कहाँ पहुँचा? क्या यही परिणाम एक घूर्णन से भी मिल सकता है?",
   "y-अक्ष में परावर्तन से x का चिह्न बदलता है: (2, 3) से (−2, 3)। फिर x-अक्ष में परावर्तन से y का चिह्न बदलता है: (−2, 3) से (−2, −3)। मूल बिंदु के चारों ओर 180° घुमाने पर भी दोनों चिह्न एक साथ बदलते हैं, यानी (2, 3) सीधे (−2, −3) पहुँचता है। इसलिए ये दो परावर्तन मिलकर आधे चक्कर के घूर्णन जैसा काम करते हैं।")

T("cam7.mat.s3")
en("concept", 1, "What are the mode, the median and the mean of a set of numbers?",
   "They are three kinds of average. The mode is the value that appears most often. The median is the middle value when the numbers are put in order. The mean is the total divided by how many numbers there are. For 2, 3, 3, 4, 8: the mode is 3, the median is 3, and the mean is <<(2 + 3 + 3 + 4 + 8) ÷ 5=4>>.")
en("mcq", 1, "What is the range of the data 12, 7, 20, 15, 9?",
   "13. The range is the largest value minus the smallest: <<20 - 7=13>>. It tells us how spread out the data is. 20 is only the largest value, not the range.",
   opts=["13", "8", "20"])
en("fill", 1, "The ages of five cousins are 9, 11, 12, 14 and 15. Their median age is ____.",
   "12. The ages are already in order, and for 5 values the middle one is number <<(5 + 1) ÷ 2=3>>. The 3rd age is 12, so the median is 12.")
en("numeric", 2, "Rahul scored 45, 60, 52 and 63 runs in four cricket matches. What is his mean score?",
   "Mean = total ÷ number of matches. Total: <<45 + 60 + 52 + 63=220>>. Mean: <<220 ÷ 4=55>>. So his mean score is 55 runs.")
en("worked", 2, "Find the mode, median, mean and range of the data 6, 2, 9, 4, 6, 3, 5.",
   "First put the data in order: 2, 3, 4, 5, 6, 6, 9. Mode: 6 appears twice, more than any other value, so the mode is 6. Median: there are 7 values, so the middle one is the 4th, which is 5. Mean: <<2 + 3 + 4 + 5 + 6 + 6 + 9=35>>, and <<35 ÷ 7=5>>. Range: <<9 - 2=7>>.",
   steps=["In order: 2, 3, 4, 5, 6, 6, 9", "Mode: 6", "Median (4th value): 5", "Mean: 35 ÷ 7 = 5", "Range: 9 − 2 = 7"])
en("misconception", 2, "To find the median of 8, 3, 10, 1, 6, Nisha took the middle number as the numbers are written, which is 10. What did she forget?",
   "The median is the middle value only after the numbers are put in order. In order they are 1, 3, 6, 8, 10, and the middle one, the 3rd of 5, is 6. So the median is 6, not 10. Ordering first is always step one.")
en("real_life", 2, "In one week a tea stall in Bhagalpur sold 120, 135, 110, 150, 140, 125 and 200 cups of tea. Find the mean and the median. Which describes a usual day better?",
   "Mean: the total is <<120 + 135 + 110 + 150 + 140 + 125 + 200=980>> cups, and <<980 ÷ 7=140>> cups per day. Median: in order, 110, 120, 125, 135, 140, 150, 200, so the middle value is 135. The one busy day of 200 cups pulls the mean up, so the median, 135, describes a usual day a little better.")
en("hots", 3, "The mean of four numbers is 8. Three of the numbers are 5, 7 and 10. What is the fourth number?",
   "If the mean of four numbers is 8, their total must be <<4 × 8=32>>. The three known numbers add up to <<5 + 7 + 10=22>>. So the fourth number is <<32 - 22=10>>. Check: <<(5 + 7 + 10 + 10) ÷ 4=8>>.")

hi("concept", 1, "माध्य (mean) कैसे निकालते हैं? एक उदाहरण दीजिए।",
   "माध्य निकालने के लिए सभी मान जोड़िए और जोड़ को मानों की संख्या से भाग दीजिए। जैसे तीन दिन में 4, 6 और 8 घंटे बिजली आई, तो जोड़ <<4 + 6 + 8=18>> है और माध्य <<18 ÷ 3=6>> घंटे प्रतिदिन। माध्य बताता है कि अगर सब बराबर बँटा होता, तो हर दिन कितना होता।")
hi("mcq", 1, "आँकड़ों 3, 5, 5, 7, 5, 8 का बहुलक (mode) क्या है?",
   "5। बहुलक वह मान है जो सबसे ज़्यादा बार आए। यहाँ 5 तीन बार आया है, बाकी सब एक-एक बार। 5.5 इन आँकड़ों का माध्य है, <<(3 + 5 + 5 + 7 + 5 + 8) ÷ 6=5.5>>, बहुलक नहीं।",
   opts=["5", "5.5", "8"])
hi("fill", 1, "आँकड़ों का परिसर (range) निकालने के लिए सबसे बड़े मान में से ____ मान घटाते हैं।",
   "सबसे छोटा। परिसर बताता है कि आँकड़े कितने फैले हुए हैं। जैसे 4, 9 और 15 का परिसर <<15 - 4=11>> है।")
hi("numeric", 2, "पाँच दिनों में एक खेत से 12, 15, 9, 18 और 16 किलो टमाटर तोड़े गए। इन आँकड़ों की माध्यिका (median) क्या है?",
   "पहले मानों को क्रम में लगाइए: 9, 12, 15, 16, 18। 5 मानों में बीच वाला मान क्रम में <<(5 + 1) ÷ 2=3>> नंबर पर होता है। तीसरा मान 15 है, इसलिए माध्यिका 15 किलो है।")
hi("worked", 2, "छह बच्चों की लंबाई सेमी में है: 140, 152, 138, 145, 150, 143। माध्यिका निकालिए।",
   "पहले क्रम में लगाइए: 138, 140, 143, 145, 150, 152। मान 6 हैं, यानी सम संख्या, इसलिए बीच में दो मान हैं: तीसरा 143 और चौथा 145। माध्यिका इन दोनों का माध्य है: <<(143 + 145) ÷ 2=144>>। इसलिए माध्यिका 144 सेमी है।",
   steps=["क्रम: 138, 140, 143, 145, 150, 152", "बीच के दो मान: 143 और 145", "माध्यिका = (143 + 145) ÷ 2 = 144 सेमी"])
hi("misconception", 2, "सोनू ने 2, 4, 6 और 10 का माध्य निकालने के लिए उनके जोड़ को 2 से भाग दिया, क्योंकि उसे लगा कि 'औसत में आधा करते हैं'। सही तरीका क्या है?",
   "जोड़ को हमेशा मानों की संख्या से भाग देते हैं, 2 से नहीं। यहाँ 4 मान हैं। जोड़: <<2 + 4 + 6 + 10=22>>। माध्य: <<22 ÷ 4=5.5>>। सोनू का उत्तर 11 आता, जो सबसे बड़े मान 10 से भी बड़ा है; औसत कभी सबसे बड़े मान से बड़ा नहीं हो सकता।")
hi("real_life", 2, "एक दुकान ने एक हफ़्ते में इन नापों के जूते बेचे: 6, 7, 7, 8, 7, 9, 6, 7। दुकानदार अगली बार कौन-सा नाप सबसे ज़्यादा मँगवाए? किस औसत से पता चलेगा?",
   "यहाँ बहुलक काम आता है, यानी सबसे ज़्यादा बिकने वाला नाप। गिनिए: नाप 6 दो बार, 7 चार बार, 8 एक बार और 9 एक बार बिका, कुल <<2 + 4 + 1 + 1=8>> जोड़े। बहुलक 7 है, इसलिए नाप 7 सबसे ज़्यादा मँगवाना चाहिए। माध्य <<(6 + 7 + 7 + 8 + 7 + 9 + 6 + 7) ÷ 8=7.125>> आता है, पर ऐसा कोई नाप होता ही नहीं।")
hi("hots", 3, "पाँच संख्याओं का माध्य 10 है। उनमें से 30 वाली संख्या हटा दी जाए, तो बाकी चार संख्याओं का माध्य कितना होगा?",
   "पाँच संख्याओं का माध्य 10 है, इसलिए उनका जोड़ <<5 × 10=50>> है। 30 हटाने पर जोड़ <<50 - 30=20>> बचता है। चार संख्याओं का माध्य <<20 ÷ 4=5>> होगा। एक बड़ी संख्या हटते ही माध्य आधा रह गया; इससे दिखता है कि बहुत बड़े या बहुत छोटे मान माध्य को कितना बदल देते हैं।")

T("cam7.mat.s4")
en("concept", 1, "What do the probabilities 0, 1/2 and 1 mean?",
   "Probability measures how likely something is, on a scale from 0 to 1. 0 means impossible, like rolling a 7 on an ordinary die. 1 means certain, like rolling a number less than 7. 1/2 means an even chance, like a fair coin landing heads. Most events lie somewhere between 0 and 1.")
en("mcq", 1, "A bag has 3 red and 5 blue marbles. What is the probability of picking a red marble without looking?",
   "3/8. There are <<3 + 5=8>> marbles, all equally likely to be picked, and 3 of them are red, so the probability is 3 out of 8. 3/5 compares red with blue, not red with all the marbles.",
   opts=["3/5", "3/8", "5/8"])
en("fill", 1, "An event that is certain to happen has a probability of ____.",
   "1. The probability scale runs from 0 for impossible to 1 for certain. For example, picking a red ball from a bag that holds only red balls is certain, so its probability is 1.")
en("numeric", 2, "A fair die is rolled once. What is the probability of getting a number greater than 4?",
   "The outcomes 1 to 6 are equally likely. The numbers greater than 4 are 5 and 6, so 2 of the 6 outcomes. The probability is 2/6 = 1/3. As a decimal it is about 0.33, since <<2 ÷ 6=0.3333>>.")
en("worked", 2, "A spinner has 10 equal sections numbered 1 to 10. What is the probability of landing on (a) an even number, (b) a multiple of 3, (c) a number less than 11?",
   "(a) The even numbers are 2, 4, 6, 8 and 10, so 5 out of 10: the probability is 5/10 = 1/2, which is <<5 ÷ 10=0.5>>. (b) The multiples of 3 are 3, 6 and 9, so 3 out of 10: the probability is 3/10, which is <<3 ÷ 10=0.3>>. (c) Every number from 1 to 10 is less than 11, so this is certain: <<10 ÷ 10=1>>.",
   steps=["Even: 5 out of 10, so 5/10 = 1/2", "Multiples of 3: 3 out of 10, so 3/10", "Less than 11: 10 out of 10, so 1 (certain)"])
en("misconception", 2, "A coin has landed heads 5 times in a row. Vikram says it is now more likely to land tails. Is he right?",
   "No. A fair coin has no memory. Each toss is new, and heads and tails are still equally likely, so the probability of tails is still 1/2, that is <<1 ÷ 2=0.5>>. Five heads in a row is unusual, but it does not change the next toss.")
en("real_life", 2, "At a school mela lucky draw, the names of 18 girls and 12 boys are put in a box and one name is picked without looking. What is the probability that a girl's name is picked?",
   "There are <<18 + 12=30>> names, each equally likely. 18 of them are girls, so the probability is 18/30. Dividing the top and bottom by 6 gives 3/5, which is <<18 ÷ 30=0.6>>. So the probability is 3/5.")
en("hots", 3, "A bag has 4 green and 6 yellow balls. How many green balls must be added so that green and yellow are equally likely? What is the probability of green then?",
   "Equally likely means the same number of each colour. There are 6 yellow balls, so we need 6 green: add <<6 - 4=2>> green balls. Then there are <<6 + 6=12>> balls, 6 of them green, so the probability of green is 6/12 = 1/2.")

hi("concept", 1, "प्रायिकता (probability) का पैमाना 0 से 1 तक क्यों होता है?",
   "प्रायिकता बताती है कि कोई घटना कितनी संभावित है। जो घटना कभी नहीं हो सकती, उसकी प्रायिकता 0 है, जैसे पासे पर 8 आना। जो पक्की है, उसकी 1 है, जैसे पासे पर 7 से छोटी संख्या आना। बाकी सब घटनाएँ इन दोनों के बीच होती हैं, जैसे सिक्के पर चित आने की प्रायिकता 1/2 है।")
hi("mcq", 1, "एक पासा एक बार फेंकने पर 3 आने की प्रायिकता क्या है?",
   "1/6। पासे के 6 परिणाम बराबर संभावित हैं: 1, 2, 3, 4, 5 और 6, और इनमें 3 केवल एक बार है। इसलिए प्रायिकता 6 में से 1 है। 1/3 तब होती जब दो अनुकूल परिणाम होते, जैसे '3 या 4'।",
   opts=["1/3", "1/6", "3/6"])
hi("fill", 1, "जो घटना कभी नहीं हो सकती, उसकी प्रायिकता ____ होती है।",
   "0। जैसे एक साधारण पासे पर 0 या 7 आ ही नहीं सकते, इसलिए उनकी प्रायिकता 0 है। प्रायिकता 0 से कम कभी नहीं होती।")
hi("numeric", 2, "एक डिब्बे में 2 लाल, 3 हरी और 5 पीली चूड़ियाँ हैं। बिना देखे एक चूड़ी निकालने पर हरी चूड़ी आने की प्रायिकता क्या है?",
   "कुल चूड़ियाँ: <<2 + 3 + 5=10>>। इनमें 3 हरी हैं, इसलिए प्रायिकता 10 में से 3, यानी 3/10 है। दशमलव में यह <<3 ÷ 10=0.3>> है।")
hi("worked", 2, "1 से 20 तक की संख्याएँ पर्चियों पर लिखकर एक डिब्बे में डाली गईं। बिना देखे एक पर्ची निकालने पर अभाज्य संख्या आने की प्रायिकता क्या है?",
   "1 से 20 तक की अभाज्य संख्याएँ हैं: 2, 3, 5, 7, 11, 13, 17, 19, यानी 8। कुल पर्चियाँ 20 हैं। प्रायिकता 8/20 है; अंश और हर को 4 से भाग दें तो <<8 ÷ 4=2>>/<<20 ÷ 4=5>>, यानी 2/5। दशमलव में <<8 ÷ 20=0.4>>।",
   steps=["अभाज्य संख्याएँ: 2, 3, 5, 7, 11, 13, 17, 19 (कुल 8)", "प्रायिकता = 8/20", "= 2/5"])
hi("misconception", 2, "दीपा कहती है कि क्रिकेट मैच में भारत या तो जीतेगा या हारेगा, इसलिए भारत के जीतने की प्रायिकता 1/2 है। उसकी सोच में क्या गलती है?",
   "1/2 तभी होती है जब दोनों परिणाम बराबर संभावित हों, जैसे सिक्के में। मैच में दोनों टीमें बराबर नहीं होतीं; खिलाड़ी, मैदान और मौसम फ़र्क डालते हैं। मैच टाई भी हो सकता है या बारिश से रद्द भी। इसलिए केवल परिणाम गिनकर प्रायिकता नहीं निकाल सकते; परिणामों का बराबर संभावित होना ज़रूरी है।")
hi("real_life", 2, "मेले में एक घूमने वाला पहिया 8 बराबर भागों में बँटा है। 2 भागों पर 'इनाम' लिखा है और बाकी पर 'फिर कोशिश करें'। इनाम मिलने की प्रायिकता क्या है?",
   "8 बराबर भाग हैं, यानी 8 बराबर संभावित परिणाम। इनाम वाले भाग 2 हैं, इसलिए प्रायिकता 2/8 है, जो सरल करने पर 1/4 है। दशमलव में <<2 ÷ 8=0.25>>। यानी औसतन 4 बार में एक बार इनाम मिलेगा, और 'फिर कोशिश करें' की प्रायिकता <<6 ÷ 8=0.75>> है।")
hi("hots", 3, "एक थैले में 20 गेंदें हैं, कुछ लाल और बाकी नीली। लाल गेंद निकलने की प्रायिकता 0.35 है। थैले में कितनी नीली गेंदें हैं?",
   "लाल गेंदें: कुल का 0.35 भाग, यानी <<0.35 × 20=7>>। नीली गेंदें: <<20 - 7=13>>। जाँच: नीली गेंद निकलने की प्रायिकता <<13 ÷ 20=0.65>> है, और <<0.35 + 0.65=1>>, क्योंकि गेंद या तो लाल होगी या नीली। इसलिए थैले में 13 नीली गेंदें हैं।")
