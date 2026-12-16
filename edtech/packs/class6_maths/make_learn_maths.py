"""Writes edtech/packs/class6_maths/learn.jsonl (own writing). Arithmetic is asserted before writing."""
import json
import sys
from fractions import Fraction as F
from pathlib import Path

OUT = Path(sys.argv[1])

# ---- arithmetic behind every answer ----
assert 4 * 4 == 16 and 12 not in {n * n for n in range(1, 10)} and 18 not in {n * n for n in range(1, 10)}
assert 1 + 2 + 3 + 4 == 10 and 1 + 2 + 3 == 6 and 15 + 6 == 21 and sum(range(1, 7)) == 21
assert 1 + 3 + 5 + 7 + 9 + 11 == 36 == 6 * 6
assert 180 - 100 == 80 and 180 - 120 == 60 and 90 - 50 == 40 and 90 - 25 == 65 and 90 < 130 < 180
assert 5 + 5 + 1 == 11 and 5 + 5 + 5 + 2 == 17 and 3 * 10 == 30 and 6 * 5 == 30
assert 15 % 5 == 0 and 15 % 4 and 15 % 6 and 15 % 10 and 12 // 3 == 4
assert [d for d in range(1, 12) if 11 % d == 0] == [1, 11] and 15 == 3 * 5 and 21 == 3 * 7 and 9 % 3 == 0
assert [7 * k for k in range(1, 6)] == [7, 14, 21, 28, 35]
assert [d for d in range(1, 9) if 8 % d == 0] == [1, 2, 4, 8] and [d for d in range(1, 13) if 12 % d == 0] == [1, 2, 3, 4, 6, 12]
import math
assert math.gcd(8, 12) == 4 and math.lcm(3, 5) == 15 and math.lcm(4, 6) == 12
assert 3 + 4 + 5 == 12 and 4 * 3 == 12 and 4 * 6 == 24 and 2 * (7 + 3) == 20 and 4 * 3 == 12 and 8 * 5 == 40
assert F(2, 3) == F(4, 6) and F(1, 2) == F(2, 4) == F(3, 6) and F(3, 4) == F(6, 8) > F(5, 8)
assert F(1, 5) + F(2, 5) == F(3, 5) and F(2, 9) + F(5, 9) == F(7, 9)
assert F(1, 2) + F(1, 4) == F(3, 4) and F(1, 3) + F(1, 6) == F(1, 2) == F(3, 6) == 0.5
assert -3 > -7 and -1 > -4 and -4 + 6 == 2 and 3 - 5 == -2 and 1 - 4 == -3

CH = {
    "en": {1: "Patterns in Mathematics", 2: "Lines and Angles", 4: "Data Handling and Presentation", 5: "Prime Time",
           6: "Perimeter and Area", 7: "Fractions", 9: "Symmetry", 10: "The Other Side of Zero"},
    "hi": {1: "गणित में प्रतिरूप", 2: "रेखाएँ और कोण", 4: "आँकड़ों का प्रबंधन और प्रस्तुतीकरण", 5: "अभाज्य समय",
           6: "परिमाप और क्षेत्रफल", 7: "भिन्न", 9: "सममिति", 10: "शून्य का दूसरा पक्ष"},
}

# (chapter, chunk n, type, bit, q, options, answer, accept, hint, explain)
EN = [
    (1, 1, "mcq", "A square number is a number times itself. 3 × 3 = 9, so 9 dots fit in a square of 3 rows with 3 dots each.",
     "Which of these is a square number?", ["16", "12", "18"], "16", [["16"]],
     "Which one is some number multiplied by itself?", "16 = 4 × 4, so 16 dots make a square of 4 rows of 4."),
    (1, 1, "blank", "Triangular numbers grow by one more dot in each new row: 1, then 1 + 2 = 3, then 1 + 2 + 3 = 6.",
     "The 4th triangular number is 1 + 2 + 3 + 4 = ____.", None, "10", [["10"]],
     "Add the numbers one at a time: first 1 + 2, then keep going.", "1 + 2 + 3 + 4 = 10, so 10 dots make a triangle with 4 rows."),
    (1, 1, "short", "Each triangular number is the one before it plus the next counting number. After 10 comes 10 + 5 = 15, the 5th one.",
     "What is the 6th triangular number?", None, "21", [["21"]],
     "Start from the 5th triangular number and add the next counting number.", "The 5th triangular number is 15, and 15 + 6 = 21."),
    (1, 1, "mcq", "Add odd numbers starting from 1 and you always get a square number: 1 + 3 = 4 and 1 + 3 + 5 = 9.",
     "What is 1 + 3 + 5 + 7 + 9 + 11?", ["36", "30", "25", "42"], "36", [["36"]],
     "Count how many odd numbers are being added. The total is that count times itself.",
     "Six odd numbers starting from 1 add up to 6 × 6 = 36."),

    (2, 1, "mcq", "An angle is made where two rays start from the same point. We measure angles in degrees. The corner of a book is a right angle.",
     "How many degrees is a right angle?", ["90°", "180°", "45°", "60°"], "90°", [["90"]],
     "Think of the square corner of your book or copy.", "A right angle, like a book's corner, is exactly 90°."),
    (2, 1, "mcq", "An angle smaller than a right angle is acute. One between 90° and 180° is obtuse. Exactly 180° is a straight angle.",
     "What kind of angle is 130°?", ["Obtuse", "Acute", "Right", "Straight"], "Obtuse", [["obtuse"]],
     "Is 130 more or less than 90? Is it less than 180?", "130° is between 90° and 180°, so it is an obtuse angle."),
    (2, 1, "blank", "Two angles that together make a straight line add up to 180°. If one is 100°, the other is 180 - 100 = 80°.",
     "Two angles make a straight line. One is 120°, so the other is ____°.", None, "60", [["60"]],
     "Take the angle you know away from 180.", "180 - 120 = 60, so the other angle is 60°."),
    (2, 1, "short", "Two angles that together make a right angle add up to 90°. If one is 50°, the other is 90 - 50 = 40°.",
     "Two angles together make a right angle. One is 25°. What is the other one?", None, "65°", [["65"]],
     "This time the two angles share 90°, not 180°.", "90 - 25 = 65, so the other angle is 65°."),

    (4, 1, "mcq", "Tally marks help us count quickly. We draw one standing line for each thing, and after four lines the next one is drawn across them to close a bundle.",
     "How many things does one full tally bundle stand for?", ["5", "4", "10"], "5", [["5"]],
     "Count the four standing lines and also the one drawn across.", "Four standing lines and one across make 5, so a bundle means 5."),
    (4, 1, "blank", "To read tally marks, count the bundles in fives and then add the single lines. Two bundles and 1 line = 5 + 5 + 1 = 11.",
     "Three full bundles and 2 single lines make 5 + 5 + 5 + 2 = ____.", None, "17", [["17"]],
     "Count by fives first, then add the extra lines.", "5 + 5 + 5 = 15 and 15 + 2 = 17."),
    (4, 1, "mcq", "A bar graph shows each count as a bar. All bars have the same width, and a taller bar means a bigger count.",
     "In a bar graph of favourite fruits, the mango bar is the tallest. What does it tell us?",
     ["Mango is liked by the most children", "Mango is liked by the fewest children", "All fruits are liked equally"],
     "Mango is liked by the most children", [["most", "maximum", "highest"]],
     "A taller bar stands for a bigger count.", "The tallest bar shows the biggest count, so mango is liked by the most children."),
    (4, 1, "short", "For big numbers we choose a scale, such as 1 unit = 10 children. Then a bar 3 units tall shows 3 × 10 = 30 children.",
     "The scale is 1 unit = 5 books. A bar is 6 units tall. How many books does it show?", None, "30", [["30"]],
     "Multiply the height of the bar by what one unit stands for.", "6 × 5 = 30, so the bar shows 30 books."),

    (5, 1, "mcq", "A factor of a number divides it exactly, with nothing left over. 3 is a factor of 12 because 12 ÷ 3 = 4.",
     "Which of these is a factor of 15?", ["5", "4", "6", "10"], "5", [["5"]],
     "Which number goes into 15 with nothing left over?", "15 ÷ 5 = 3 with no remainder, so 5 is a factor of 15."),
    (5, 1, "mcq", "A prime number has exactly two factors: 1 and itself. 7 is prime. 9 is not prime, because 3 also divides it.",
     "Which of these is a prime number?", ["11", "15", "21", "1"], "11", [["11"]],
     "Try dividing each number by 3 and by 5. And remember, a prime needs exactly two factors.",
     "11 has only the factors 1 and 11; 15 = 3 × 5, 21 = 3 × 7, and 1 has just one factor."),
    (5, 1, "blank", "We get the multiples of a number by multiplying it by 1, 2, 3 and so on. Multiples of 4 are 4, 8, 12, 16 ...",
     "Multiples of 7: 7, 14, 21, ____, 35", None, "28", [["28"]],
     "Each multiple is 7 more than the one before it.", "21 + 7 = 28, which is 7 × 4."),
    (5, 2, "short", "Factors that two numbers share are common factors; the biggest is the HCF. Factors of 8: 1, 2, 4, 8. Factors of 12: 1, 2, 3, 4, 6, 12.",
     "What is the HCF of 8 and 12?", None, "4", [["4"]],
     "Find the numbers that are in both lists, then pick the biggest.", "1, 2 and 4 are common factors of 8 and 12, and the biggest is 4."),
    (5, 3, "short", "Multiples that two numbers share are common multiples; the smallest is the LCM. Bells ringing every 4 and 6 minutes ring together after 12 minutes.",
     "One bell rings every 3 minutes and another every 5 minutes. They ring together now. After how many minutes will they ring together again?",
     None, "15", [["15"]],
     "List the multiples of 3 and of 5 and look for the first number in both lists.",
     "Multiples of 3 are 3, 6, 9, 12, 15 and of 5 are 5, 10, 15, so the LCM is 15 minutes."),

    (6, 1, "mcq", "Perimeter is the length all the way around a shape, like a fence around a field. We get it by adding the lengths of all the sides.",
     "A triangle has sides 3 cm, 4 cm and 5 cm. What is its perimeter?", ["12 cm", "60 cm", "9 cm"], "12 cm", [["12"]],
     "Go around the shape and add every side.", "3 + 4 + 5 = 12, so the perimeter is 12 cm."),
    (6, 1, "blank", "A square has 4 equal sides, so its perimeter = 4 × side. A square with side 3 cm has perimeter 4 × 3 = 12 cm.",
     "A square has side 6 cm. Its perimeter is ____ cm.", None, "24", [["24"]],
     "All four sides of a square are the same length.", "4 × 6 = 24, so the perimeter is 24 cm."),
    (6, 1, "short", "For a rectangle, perimeter = 2 × (length + breadth): add the length and breadth first, then double it.",
     "A rectangle is 7 cm long and 3 cm wide. What is its perimeter?", None, "20 cm", [["20"]],
     "Add the length and the breadth, then double what you get.", "2 × (7 + 3) = 2 × 10 = 20, so the perimeter is 20 cm."),
    (6, 2, "mcq", "Area is how much surface a shape covers. We count it in unit squares, so area is written in square units, like square cm.",
     "Which of these is an area?", ["The floor a mat covers", "The length of a fence", "The height of a door"],
     "The floor a mat covers", [["floor", "mat"]],
     "Area is about covering a surface, not about one length.", "A mat covers a flat surface of the floor, so that is an area; the other two are lengths."),
    (6, 2, "short", "Area of a rectangle = length × breadth. A card 4 cm long and 3 cm wide covers 4 × 3 = 12 square cm.",
     "A garden bed is 8 m long and 5 m wide. What is its area in square metres?", None, "40", [["40"]],
     "Multiply the length by the breadth.", "8 × 5 = 40, so the area is 40 square metres (40 m²)."),

    (7, 1, "mcq", "A fraction shows equal parts of a whole. 3/4 means the whole is cut into 4 equal parts and we take 3 of them.",
     "A roti is cut into 8 equal pieces and you eat 3. What fraction of the roti did you eat?", ["3/8", "5/8", "3/5"], "3/8", [["3/8"]],
     "The bottom number tells how many equal pieces there are in all.", "You ate 3 pieces out of 8 equal pieces, which is 3/8."),
    (7, 1, "blank", "Multiply the top and the bottom of a fraction by the same number to get an equivalent fraction. 1/2 = 2/4 = 3/6: all the same amount.",
     "2/3 = ____/6", None, "4", [["4"]],
     "What was 3 multiplied by to make 6? Do the same to the top.", "3 × 2 = 6, so the top is 2 × 2 = 4, and 2/3 = 4/6."),
    (7, 1, "mcq", "To compare fractions, first make their bottoms the same. 1/2 = 3/6, so 1/2 is bigger than 2/6.",
     "Which is bigger, 3/4 or 5/8?", ["3/4", "5/8", "Both are equal"], "3/4", [["3/4"]],
     "Write both fractions with 8 at the bottom first.", "3/4 = 6/8, and 6/8 is more than 5/8, so 3/4 is bigger."),
    (7, 2, "blank", "When the bottoms are the same, add only the tops and keep the bottom: 1/5 + 2/5 = 3/5.",
     "2/9 + 5/9 = ____", None, "7/9", [["7/9"]],
     "Keep the bottom number and add the two tops.", "2 + 5 = 7 and the bottom stays 9, so the sum is 7/9."),
    (7, 2, "short", "If the bottoms are different, make them the same first. 1/2 + 1/4 = 2/4 + 1/4 = 3/4.",
     "What is 1/3 + 1/6?", None, "1/2", [["1/2", "3/6", "0.5"]],
     "Change 1/3 into sixths before adding.", "1/3 = 2/6, so 2/6 + 1/6 = 3/6, which is the same as 1/2."),

    (9, 1, "mcq", "A line of symmetry cuts a shape into two halves that fit exactly on each other when you fold along it, like a mirror image.",
     "Which of these has a line of symmetry?", ["A butterfly", "The letter F", "The letter J"], "A butterfly", [["butterfly"]],
     "Think of something whose left side and right side look the same.", "A butterfly's two wings match like a mirror image, so it has a line of symmetry."),
    (9, 1, "short", "Letters can be symmetrical too. The letter A has 1 line of symmetry, straight down its middle: fold it there and both sides match.",
     "How many lines of symmetry does the capital letter H have?", None, "2", [["2", "two"]],
     "Try folding H down the middle, and then across the middle.", "H matches when folded down the middle and also across the middle, so it has 2 lines of symmetry."),
    (9, 1, "blank", "A rectangle that is not a square has 2 lines of symmetry: one across the middle and one down the middle.",
     "A square has ____ lines of symmetry.", None, "4", [["4", "four"]],
     "Fold a square across, then down, and then from corner to corner.", "A square matches when folded across, down and along both diagonals, so it has 4 lines."),
    (9, 1, "mcq", "An equilateral triangle, with all three sides equal, has 3 lines of symmetry. A circle is special: any line through its centre works.",
     "How many lines of symmetry does a circle have?", ["Endless, too many to count", "1", "2", "4"], "Endless, too many to count",
     [["endless", "infinite", "countless", "unlimited", "many"]],
     "Imagine folding a round roti through its middle in different directions.", "Every line through the centre folds a circle into matching halves, so it has endless lines of symmetry."),

    (10, 1, "mcq", "Numbers less than zero are negative numbers: -1, -2, -3 and so on. On a number line they sit on one side of 0 and positive numbers on the other.",
     "On a number line, where is -6?", ["To the left of 0", "To the right of 0", "Exactly at 0"], "To the left of 0", [["left"]],
     "Positive numbers are on the right side. Where do the numbers smaller than 0 go?", "-6 is less than 0, so it is to the left of 0 on the number line."),
    (10, 1, "mcq", "On a number line, a number further to the right is always bigger. So -1 is bigger than -4, even though 4 is bigger than 1.",
     "Which is bigger: -3 or -7?", ["-3", "-7", "Both are equal"], "-3", [["-3"]],
     "Picture both numbers on a number line and see which one is further right.", "-3 is to the right of -7 on the number line, so -3 is bigger."),
    (10, 1, "blank", "Adding a positive number means moving right on the number line. Start at -2, move 5 steps right, and you reach 3.",
     "Start at -4 and add 6. You land on ____.", None, "2", [["2"]],
     "Move one step to the right at a time and count the steps.", "-4 + 6 = 2: four steps take you to 0 and two more take you to 2."),
    (10, 1, "short", "Subtracting means moving left. If it is 3 °C and it gets 5 degrees colder, the temperature becomes 3 - 5 = -2 °C.",
     "At night it was 1 °C. By morning it fell by 4 degrees. What is the temperature now?", None, "-3 °C", [["-3"]],
     "Start at 1 on the number line and move 4 steps to the left.", "1 - 4 = -3, so it is now -3 °C, three degrees below zero."),
]

HI = [
    (1, 1, "mcq", "किसी संख्या को उसी संख्या से गुणा करने पर वर्ग संख्या मिलती है। 3 × 3 = 9, इसलिए 9 बिंदु 3-3 की तीन पंक्तियों में वर्ग बनाते हैं।",
     "इनमें से वर्ग संख्या कौन-सी है?", ["16", "12", "18"], "16", [["16"]],
     "कौन-सी संख्या किसी संख्या को उसी से गुणा करके बनती है?", "16 = 4 × 4, इसलिए 16 बिंदु 4-4 की चार पंक्तियों में वर्ग बनाते हैं।"),
    (1, 1, "blank", "त्रिकोणीय संख्याओं में हर नई पंक्ति में एक बिंदु ज़्यादा होता है: 1, फिर 1 + 2 = 3, फिर 1 + 2 + 3 = 6।",
     "चौथी त्रिकोणीय संख्या 1 + 2 + 3 + 4 = ____ है।", None, "10", [["10"]],
     "संख्याओं को एक-एक करके जोड़ें: पहले 1 + 2, फिर आगे।", "1 + 2 + 3 + 4 = 10, यानी 10 बिंदु 4 पंक्तियों वाला त्रिभुज बनाते हैं।"),
    (1, 1, "short", "हर त्रिकोणीय संख्या पिछली त्रिकोणीय संख्या में अगली गिनती जोड़कर बनती है। 10 के बाद 10 + 5 = 15 आता है, जो पाँचवीं है।",
     "छठी त्रिकोणीय संख्या क्या है?", None, "21", [["21"]],
     "पाँचवीं त्रिकोणीय संख्या से शुरू करें और उसमें अगली गिनती जोड़ें।", "पाँचवीं त्रिकोणीय संख्या 15 है और 15 + 6 = 21।"),
    (1, 1, "mcq", "1 से शुरू करके विषम संख्याएँ जोड़ते जाएँ तो हमेशा वर्ग संख्या मिलती है: 1 + 3 = 4 और 1 + 3 + 5 = 9।",
     "1 + 3 + 5 + 7 + 9 + 11 कितना होगा?", ["36", "30", "25", "42"], "36", [["36"]],
     "गिनें कि कितनी विषम संख्याएँ जुड़ रही हैं। जोड़ उसी गिनती को उसी से गुणा करने पर मिलेगा।",
     "1 से शुरू होने वाली छह विषम संख्याओं का जोड़ 6 × 6 = 36 है।"),

    (2, 1, "mcq", "जब दो किरणें एक ही बिंदु से निकलती हैं तो कोण बनता है। कोण को डिग्री में मापते हैं। किताब का कोना समकोण होता है।",
     "समकोण कितनी डिग्री का होता है?", ["90°", "180°", "45°", "60°"], "90°", [["90"]],
     "अपनी किताब या कॉपी के कोने के बारे में सोचें।", "समकोण, जैसे किताब का कोना, ठीक 90° का होता है।"),
    (2, 1, "mcq", "समकोण से छोटा कोण न्यून कोण है। 90° और 180° के बीच का कोण अधिक कोण है। ठीक 180° का कोण ऋजु कोण है।",
     "130° का कोण किस प्रकार का है?", ["अधिक कोण", "न्यून कोण", "समकोण", "ऋजु कोण"], "अधिक कोण", [["अधिक"]],
     "130, 90 से ज़्यादा है या कम? और 180 से?", "130° का कोण 90° और 180° के बीच है, इसलिए यह अधिक कोण है।"),
    (2, 1, "blank", "सीधी रेखा बनाने वाले दो कोणों का जोड़ 180° होता है। एक कोण 100° हो तो दूसरा 180 - 100 = 80° होगा।",
     "दो कोण मिलकर सीधी रेखा बनाते हैं। एक कोण 120° है, तो दूसरा ____° है।", None, "60", [["60"]],
     "जो कोण पता है, उसे 180 में से घटाएँ।", "180 - 120 = 60, इसलिए दूसरा कोण 60° है।"),
    (2, 1, "short", "समकोण बनाने वाले दो कोणों का जोड़ 90° होता है। एक कोण 50° हो तो दूसरा 90 - 50 = 40° होगा।",
     "दो कोण मिलकर समकोण बनाते हैं। एक कोण 25° है। दूसरा कोण कितना है?", None, "65°", [["65"]],
     "इस बार दोनों कोण मिलकर 90° बनाते हैं, 180° नहीं।", "90 - 25 = 65, इसलिए दूसरा कोण 65° है।"),

    (4, 1, "mcq", "मिलान चिह्न (टैली) से जल्दी गिनती होती है। हर चीज़ के लिए एक खड़ी रेखा खींचते हैं, और चार रेखाओं के बाद अगली रेखा उन्हें काटती हुई गुच्छा बंद करती है।",
     "मिलान चिह्नों का एक पूरा गुच्छा कितनी चीज़ें दिखाता है?", ["5", "4", "10"], "5", [["5"]],
     "चार खड़ी रेखाएँ गिनें और काटने वाली रेखा भी जोड़ें।", "चार खड़ी रेखाएँ और एक काटती रेखा मिलकर 5 होती हैं, इसलिए एक गुच्छा = 5।"),
    (4, 1, "blank", "मिलान चिह्न पढ़ने के लिए गुच्छों को पाँच-पाँच करके गिनें, फिर अकेली रेखाएँ जोड़ें। दो गुच्छे और 1 रेखा = 5 + 5 + 1 = 11।",
     "तीन पूरे गुच्छे और 2 अकेली रेखाएँ = 5 + 5 + 5 + 2 = ____", None, "17", [["17"]],
     "पहले पाँच-पाँच करके गिनें, फिर बची रेखाएँ जोड़ें।", "5 + 5 + 5 = 15 और 15 + 2 = 17।"),
    (4, 1, "mcq", "दंड आलेख (बार ग्राफ़) में हर गिनती एक दंड से दिखाते हैं। सभी दंड बराबर चौड़े होते हैं; जो दंड जितना ऊँचा, उसकी गिनती उतनी ज़्यादा।",
     "पसंदीदा फलों के दंड आलेख में आम का दंड सबसे ऊँचा है। इसका क्या मतलब है?",
     ["आम सबसे ज़्यादा बच्चों को पसंद है", "आम सबसे कम बच्चों को पसंद है", "सभी फल बराबर पसंद हैं"],
     "आम सबसे ज़्यादा बच्चों को पसंद है", [["सबसे ज़्यादा", "सबसे अधिक", "most"]],
     "ऊँचा दंड बड़ी गिनती दिखाता है।", "सबसे ऊँचा दंड सबसे बड़ी गिनती दिखाता है, यानी आम सबसे ज़्यादा बच्चों को पसंद है।"),
    (4, 1, "short", "बड़ी संख्याओं के लिए पैमाना चुनते हैं, जैसे 1 इकाई = 10 बच्चे। तब 3 इकाई ऊँचा दंड 3 × 10 = 30 बच्चे दिखाता है।",
     "पैमाना 1 इकाई = 5 किताबें है। एक दंड 6 इकाई ऊँचा है। वह कितनी किताबें दिखाता है?", None, "30", [["30"]],
     "दंड की ऊँचाई को एक इकाई के मान से गुणा करें।", "6 × 5 = 30, इसलिए दंड 30 किताबें दिखाता है।"),

    (5, 1, "mcq", "किसी संख्या का गुणनखंड उसे पूरा-पूरा बाँटता है, कुछ शेष नहीं बचता। 3, 12 का गुणनखंड है, क्योंकि 12 ÷ 3 = 4।",
     "इनमें से 15 का गुणनखंड कौन-सा है?", ["5", "4", "6", "10"], "5", [["5"]],
     "कौन-सी संख्या 15 को बिना शेष बचाए बाँटती है?", "15 ÷ 5 = 3 और शेष कुछ नहीं, इसलिए 5, 15 का गुणनखंड है।"),
    (5, 1, "mcq", "अभाज्य संख्या के ठीक दो गुणनखंड होते हैं: 1 और वह खुद। 7 अभाज्य है। 9 अभाज्य नहीं है, क्योंकि 3 भी उसे बाँटता है।",
     "इनमें से अभाज्य संख्या कौन-सी है?", ["11", "15", "21", "1"], "11", [["11"]],
     "हर संख्या को 3 और 5 से भाग देकर देखें। याद रखें, अभाज्य के ठीक दो गुणनखंड होते हैं।",
     "11 के गुणनखंड केवल 1 और 11 हैं; 15 = 3 × 5, 21 = 3 × 7, और 1 का केवल एक गुणनखंड है।"),
    (5, 1, "blank", "किसी संख्या को 1, 2, 3 ... से गुणा करने पर उसके गुणज मिलते हैं। 4 के गुणज हैं: 4, 8, 12, 16 ...",
     "7 के गुणज: 7, 14, 21, ____, 35", None, "28", [["28"]],
     "हर अगला गुणज पिछले से 7 ज़्यादा होता है।", "21 + 7 = 28, जो 7 × 4 है।"),
    (5, 2, "short", "दो संख्याओं के साझा गुणनखंड सार्व गुणनखंड हैं; उनमें सबसे बड़ा म.स. है। 8 के गुणनखंड: 1, 2, 4, 8। 12 के: 1, 2, 3, 4, 6, 12।",
     "8 और 12 का म.स. क्या है?", None, "4", [["4"]],
     "जो संख्याएँ दोनों सूचियों में हैं, उन्हें ढूँढें और उनमें सबसे बड़ी चुनें।", "1, 2 और 4 दोनों के गुणनखंड हैं, और इनमें सबसे बड़ा 4 है।"),
    (5, 3, "short", "दो संख्याओं के साझा गुणज सार्व गुणज हैं; उनमें सबसे छोटा ल.स. है। हर 4 और 6 मिनट पर बजने वाली घंटियाँ 12 मिनट बाद साथ बजती हैं।",
     "एक घंटी हर 3 मिनट पर और दूसरी हर 5 मिनट पर बजती है। अभी दोनों साथ बजीं। कितने मिनट बाद वे फिर साथ बजेंगी?",
     None, "15", [["15"]],
     "3 और 5 के गुणज लिखें और वह पहली संख्या ढूँढें जो दोनों सूचियों में हो।",
     "3 के गुणज 3, 6, 9, 12, 15 और 5 के गुणज 5, 10, 15 हैं, इसलिए ल.स. 15 मिनट है।"),

    (6, 1, "mcq", "किसी आकृति के चारों ओर की पूरी लंबाई उसका परिमाप है, जैसे खेत के चारों ओर की बाड़। सभी भुजाओं की लंबाई जोड़ने से परिमाप मिलता है।",
     "एक त्रिभुज की भुजाएँ 3 cm, 4 cm और 5 cm हैं। उसका परिमाप कितना है?", ["12 cm", "60 cm", "9 cm"], "12 cm", [["12"]],
     "आकृति के चारों ओर घूमकर हर भुजा जोड़ें।", "3 + 4 + 5 = 12, इसलिए परिमाप 12 cm है।"),
    (6, 1, "blank", "वर्ग की चारों भुजाएँ बराबर होती हैं, इसलिए वर्ग का परिमाप = 4 × भुजा। 3 cm भुजा वाले वर्ग का परिमाप 4 × 3 = 12 cm है।",
     "6 cm भुजा वाले वर्ग का परिमाप ____ cm है।", None, "24", [["24"]],
     "वर्ग की चारों भुजाएँ एक जितनी लंबी होती हैं।", "4 × 6 = 24, इसलिए परिमाप 24 cm है।"),
    (6, 1, "short", "आयत का परिमाप = 2 × (लंबाई + चौड़ाई): पहले लंबाई और चौड़ाई जोड़ें, फिर उसका दुगुना करें।",
     "एक आयत 7 cm लंबा और 3 cm चौड़ा है। उसका परिमाप कितना है?", None, "20 cm", [["20"]],
     "लंबाई और चौड़ाई जोड़ें, फिर जो मिले उसे दुगुना करें।", "2 × (7 + 3) = 2 × 10 = 20, इसलिए परिमाप 20 cm है।"),
    (6, 2, "mcq", "कोई आकृति जितनी सतह घेरती है, वह उसका क्षेत्रफल है। इसे इकाई वर्गों में गिनते हैं, इसलिए यह वर्ग इकाइयों में लिखा जाता है, जैसे वर्ग सेमी।",
     "इनमें से कौन-सा क्षेत्रफल है?", ["चटाई से ढका फ़र्श", "बाड़ की लंबाई", "दरवाज़े की ऊँचाई"], "चटाई से ढका फ़र्श",
     [["चटाई", "फ़र्श", "फर्श"]],
     "क्षेत्रफल किसी सतह को ढकने की बात है, किसी एक लंबाई की नहीं।", "चटाई फ़र्श की एक सतह ढकती है, इसलिए यह क्षेत्रफल है; बाकी दोनों लंबाइयाँ हैं।"),
    (6, 2, "short", "आयत का क्षेत्रफल = लंबाई × चौड़ाई। 4 cm लंबा और 3 cm चौड़ा कार्ड 4 × 3 = 12 वर्ग सेमी जगह घेरता है।",
     "एक क्यारी 8 m लंबी और 5 m चौड़ी है। उसका क्षेत्रफल कितने वर्ग मीटर है?", None, "40", [["40"]],
     "लंबाई को चौड़ाई से गुणा करें।", "8 × 5 = 40, इसलिए क्षेत्रफल 40 वर्ग मीटर (40 m²) है।"),

    (7, 1, "mcq", "भिन्न किसी पूरी चीज़ के बराबर भाग दिखाती है। 3/4 का मतलब है: पूरी चीज़ के 4 बराबर भाग किए और उनमें से 3 भाग लिए।",
     "एक रोटी के 8 बराबर टुकड़े किए और आपने 3 टुकड़े खाए। आपने रोटी का कितना भाग खाया?", ["3/8", "5/8", "3/5"], "3/8", [["3/8"]],
     "नीचे वाली संख्या (हर) बताती है कि कुल कितने बराबर टुकड़े हैं।", "8 बराबर टुकड़ों में से 3 टुकड़े खाए, यानी 3/8।"),
    (7, 1, "blank", "भिन्न के अंश और हर को एक ही संख्या से गुणा करने पर तुल्य भिन्न मिलती है। 1/2 = 2/4 = 3/6: ये सब बराबर हैं।",
     "2/3 = ____/6", None, "4", [["4"]],
     "3 को किस संख्या से गुणा करने पर 6 बना? अंश के साथ भी वही करें।", "3 × 2 = 6, तो अंश 2 × 2 = 4 होगा, यानी 2/3 = 4/6।"),
    (7, 1, "mcq", "भिन्नों की तुलना के लिए पहले उनके हर बराबर करें। 1/2 = 3/6, इसलिए 1/2, 2/6 से बड़ी है।",
     "3/4 और 5/8 में कौन-सी भिन्न बड़ी है?", ["3/4", "5/8", "दोनों बराबर हैं"], "3/4", [["3/4"]],
     "पहले दोनों भिन्नों का हर 8 कर लें।", "3/4 = 6/8 है, और 6/8 भिन्न 5/8 से बड़ी है, इसलिए 3/4 बड़ी है।"),
    (7, 2, "blank", "हर बराबर हों तो केवल अंश जोड़ें और हर वही रखें: 1/5 + 2/5 = 3/5।",
     "2/9 + 5/9 = ____", None, "7/9", [["7/9"]],
     "हर वही रखें और दोनों अंश जोड़ें।", "2 + 5 = 7 और हर 9 ही रहता है, इसलिए जोड़ 7/9 है।"),
    (7, 2, "short", "हर अलग हों तो पहले उन्हें बराबर करें। 1/2 + 1/4 = 2/4 + 1/4 = 3/4।",
     "1/3 + 1/6 कितना होगा?", None, "1/2", [["1/2", "3/6", "0.5"]],
     "जोड़ने से पहले 1/3 को ऐसी भिन्न में बदलें जिसका हर 6 हो।", "1/3 = 2/6, तो 2/6 + 1/6 = 3/6, जो 1/2 के बराबर है।"),

    (9, 1, "mcq", "अगर किसी आकृति को एक रेखा पर मोड़ने से दोनों आधे भाग ठीक-ठीक एक-दूसरे पर बैठ जाएँ, तो वह सममित रेखा है, जैसे दर्पण में प्रतिबिंब।",
     "इनमें से किसमें सममित रेखा है?", ["तितली", "अंग्रेज़ी अक्षर F", "अंग्रेज़ी अक्षर J"], "तितली", [["तितली"]],
     "ऐसी चीज़ सोचें जिसका बायाँ और दायाँ हिस्सा एक जैसा दिखता हो।", "तितली के दोनों पंख दर्पण के प्रतिबिंब की तरह मिलते हैं, इसलिए उसमें सममित रेखा है।"),
    (9, 1, "short", "अक्षर भी सममित हो सकते हैं। अंग्रेज़ी अक्षर A में 1 सममित रेखा है, जो ठीक बीच से ऊपर से नीचे जाती है।",
     "अंग्रेज़ी के बड़े अक्षर H में कितनी सममित रेखाएँ होती हैं?", None, "2", [["2", "दो"]],
     "H को बीच से ऊपर-नीचे मोड़कर देखें, फिर आड़ा मोड़कर।", "H बीच से खड़ा मोड़ने पर भी और आड़ा मोड़ने पर भी मिल जाता है, इसलिए उसमें 2 सममित रेखाएँ हैं।"),
    (9, 1, "blank", "जो आयत वर्ग न हो, उसमें 2 सममित रेखाएँ होती हैं: एक बीच से आड़ी और एक बीच से खड़ी।",
     "वर्ग में ____ सममित रेखाएँ होती हैं।", None, "4", [["4", "चार"]],
     "वर्ग को आड़ा, खड़ा और कोने से कोने तक भी मोड़कर देखें।", "वर्ग आड़ा, खड़ा और दोनों विकर्णों पर मोड़ने से मिल जाता है, इसलिए उसमें 4 सममित रेखाएँ हैं।"),
    (9, 1, "mcq", "समबाहु त्रिभुज, जिसकी तीनों भुजाएँ बराबर हों, में 3 सममित रेखाएँ होती हैं। वृत्त ख़ास है: उसके केंद्र से जाने वाली हर रेखा सममित रेखा है।",
     "वृत्त में कितनी सममित रेखाएँ होती हैं?", ["अनगिनत", "1", "2", "4"], "अनगिनत",
     [["अनगिनत", "अनंत", "असंख्य", "बहुत"]],
     "सोचें कि गोल रोटी को बीच से अलग-अलग दिशाओं में मोड़ें तो क्या होगा।", "केंद्र से जाने वाली हर रेखा वृत्त को दो बराबर भागों में मोड़ती है, इसलिए उसमें अनगिनत सममित रेखाएँ हैं।"),

    (10, 1, "mcq", "शून्य से छोटी संख्याएँ ऋणात्मक संख्याएँ हैं: -1, -2, -3 आदि। संख्या रेखा पर ये 0 की एक ओर होती हैं और धनात्मक संख्याएँ दूसरी ओर।",
     "संख्या रेखा पर -6 कहाँ होगा?", ["0 के बाईं ओर", "0 के दाईं ओर", "ठीक 0 पर"], "0 के बाईं ओर", [["बाईं", "बाएँ", "बायीं", "left"]],
     "धनात्मक संख्याएँ दाईं ओर होती हैं। तो 0 से छोटी संख्याएँ कहाँ होंगी?", "-6, 0 से छोटा है, इसलिए वह संख्या रेखा पर 0 के बाईं ओर है।"),
    (10, 1, "mcq", "संख्या रेखा पर जो संख्या ज़्यादा दाईं ओर हो, वह बड़ी होती है। इसलिए -1, -4 से बड़ी है, भले ही 4, 1 से बड़ा है।",
     "-3 और -7 में कौन-सी संख्या बड़ी है?", ["-3", "-7", "दोनों बराबर हैं"], "-3", [["-3"]],
     "दोनों संख्याओं को संख्या रेखा पर सोचें और देखें कि कौन ज़्यादा दाईं ओर है।", "-3, -7 के दाईं ओर है, इसलिए -3 बड़ी है।"),
    (10, 1, "blank", "धनात्मक संख्या जोड़ने का मतलब है संख्या रेखा पर दाईं ओर चलना। -2 से शुरू करके 5 कदम दाईं ओर चलें तो 3 पर पहुँचते हैं।",
     "-4 से शुरू करके 6 जोड़ें, तो आप ____ पर पहुँचेंगे।", None, "2", [["2"]],
     "एक-एक कदम दाईं ओर चलें और कदम गिनते जाएँ।", "-4 + 6 = 2: चार कदम में 0 पर पहुँचते हैं और दो कदम और चलकर 2 पर।"),
    (10, 1, "short", "घटाने का मतलब है बाईं ओर चलना। तापमान 3 °C हो और 5 डिग्री गिर जाए, तो वह 3 - 5 = -2 °C हो जाता है।",
     "रात में तापमान 1 °C था। सुबह तक वह 4 डिग्री गिर गया। अब तापमान कितना है?", None, "-3 °C", [["-3"]],
     "संख्या रेखा पर 1 से शुरू करके 4 कदम बाईं ओर चलें।", "1 - 4 = -3, इसलिए अब तापमान -3 °C है, यानी शून्य से 3 डिग्री नीचे।"),
]

rows = []
for lang, data in (("hi", HI), ("en", EN)):
    step = {}
    for ch, n, t, bit, q, opts, ans, acc, hint, expl in data:
        step[ch] = step.get(ch, 0) + 1
        r = {"id": f"l6mat_{lang}_{ch:02d}_{step[ch]}", "chapter_no": ch, "chapter": CH[lang][ch], "lang": lang,
             "step": step[ch], "chunk": f"c6mat_{lang}_{ch:02d}_{n:02d}", "bit": bit, "type": t, "q": q}
        if opts is not None:
            r["options"] = opts
        r.update({"answer": ans, "accept": acc, "hint": hint, "explain": expl, "src": "anulm_written"})
        rows.append(r)
OUT.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
print(len(rows), "rows;", sum(r["lang"] == "hi" for r in rows), "hi,", sum(r["lang"] == "en" for r in rows), "en;",
      "max bit", max(len(r["bit"]) for r in rows))
