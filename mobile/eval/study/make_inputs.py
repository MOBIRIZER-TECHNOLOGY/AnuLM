from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random, sys
out = sys.argv[1]
nir = "C:/Windows/Fonts/Nirmala.ttc"; ink = "C:/Windows/Fonts/Inkfree.ttf"
# 1. a printed page (our own text)
W, H = 1240, 1650
img = Image.new("RGB", (W, H), (246, 243, 236)); d = ImageDraw.Draw(img)
f = ImageFont.truetype(nir, 40); fb = ImageFont.truetype(nir, 54)
lines = ["अध्याय 3: विद्युत धारा", "",
 "जब किसी तार में आवेश बहता है तो उसे विद्युत धारा", "कहते हैं। धारा को ऐम्पियर में मापा जाता है।",
 "ओम का नियम बताता है कि तार के सिरों के बीच का", "विभव अंतर उसमें बहने वाली धारा के समानुपाती", "होता है: V = I × R",
 "", "Electric current is the flow of charge through", "a wire. It is measured in ampere. Ohm's law",
 "says V = I × R, where R is the resistance of", "the wire, measured in ohm.", "",
 "उदाहरण: यदि V = 12 वोल्ट और R = 4 ओम है,", "तो धारा I = 12 ÷ 4 = 3 ऐम्पियर होगी।"]
y = 110
for i, t in enumerate(lines):
    d.text((110, y), t, font=fb if i == 0 else f, fill=(25, 25, 30)); y += 80 if i == 0 else 66
img = img.rotate(1.2, expand=False, fillcolor=(246, 243, 236)).filter(ImageFilter.GaussianBlur(0.6))
img.save(f"{out}/study_page.jpg", quality=88)
# 2. copy pages: right and wrong working for p02 "Solve: 5x + 4 = 2x + 19" (answer 5)
def copy(name, rows):
    random.seed(name)
    im = Image.new("RGB", (1080, 1300), (252, 252, 247)); dd = ImageDraw.Draw(im)
    for yy in range(140, 1300, 90): dd.line([(40, yy), (1040, yy)], fill=(170, 200, 230), width=2)
    fh = ImageFont.truetype(ink, 64)
    yy = 70
    for r in rows:
        dd.text((90 + random.randint(-8, 8), yy + random.randint(-4, 4)), r, font=fh, fill=(20, 40, 120)); yy += 90
    im.rotate(-0.8, fillcolor=(252, 252, 247)).filter(ImageFilter.GaussianBlur(0.7)).save(f"{out}/{name}", quality=88)
copy("study_copy_ok.jpg", ["5x + 4 = 2x + 19", "5x - 2x = 19 - 4", "3x = 15", "x = 5"])
copy("study_copy_bad.jpg", ["5x + 4 = 2x + 19", "5x - 2x = 19 + 4", "3x = 23", "x = 23/3"])
print("ok")
