"""AnuLM app icon and splash: three adaptive-icon options, written as Android VectorDrawables and
rendered to preview PNGs.

One source for both: each option is a list of shapes on the 108 x 108 adaptive-icon canvas (safe
zone: the circle of radius 33 around 54,54). The script writes

  res/drawable/ic_launcher_option_<x>_{background,foreground,monochrome}.xml
  res/drawable/ic_splash_option_<x>.xml     (Android 12+ splash icon: the round icon, no extra mask)
  res/drawable/ic_anu_mark_option_<x>.xml   (the round icon cropped tight, for the in-app AnuBadge)

and, with --render, docs/screens/branding/option_<x>.png and compare.png (SVG pages screenshot by
headless Chrome; no downloads). The "अ" outline comes from the Noto Sans Devanagari SemiBold font
the app already ships (SIL OFL, assets/licenses).

  python -X utf8 docs/screens/branding/make_branding.py [--render]
Which option the app uses is set in res/values/brand_icon.xml (see docs/BRANDING.md).
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "mobile/android/app/src/main/res"
OUT = Path(__file__).resolve().parent
FONT = RES / "font/noto_sans_devanagari_semibold.ttf"
CHROME = next((p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)

# ---------------------------------------------------------------- palette (also in Brand.kt)
INDIGO = "#26337A"       # brand: deep indigo (header gradient start, primary)
INDIGO_DEEP = "#1A2360"
SAFFRON = "#D9730D"      # brand: saffron (header gradient end)
MARIGOLD = "#FFB627"     # bright accent: sparks, stars
CREAM = "#FFF7EA"        # paper, light splash background
LEAF = "#1E9E6A"         # "checked" green
SKY = "#7CC6FF"          # small sky accent
CORAL = "#FF6F61"        # pencil
TEAL = "#13896F"
TEAL_DEEP = "#0C6453"
NIGHT = "#12141C"        # dark splash background
WHITE = "#FFFFFF"


# ---------------------------------------------------------------- path helpers
def glyph_path(ch: str, cx: float, cy: float, height: float) -> str:
    """The outline of one character from the app's font, scaled to [height] (the glyph's box) and centred."""
    from fontTools.ttLib import TTFont
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.boundsPen import BoundsPen
    f = TTFont(FONT)
    gs = f.getGlyphSet()
    name = f.getBestCmap()[ord(ch)]
    pen = SVGPathPen(gs); gs[name].draw(pen)
    bp = BoundsPen(gs); gs[name].draw(bp)
    x0, y0, x1, y1 = bp.bounds
    s = height / (y1 - y0)
    ox, oy = cx - s * (x0 + x1) / 2, cy + s * (y0 + y1) / 2     # font y is up; ours is down

    def tx(m: re.Match) -> str:
        cmd, nums = m.group(1), [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))]
        if cmd == "H":
            return "H" + " ".join(f"{ox + s * v:.2f}" for v in nums)
        if cmd == "V":
            return "V" + " ".join(f"{oy - s * v:.2f}" for v in nums)
        pts = [f"{ox + s * nums[i]:.2f},{oy - s * nums[i + 1]:.2f}" for i in range(0, len(nums), 2)]
        return cmd + " ".join(pts)
    return re.sub(r"([MLHVQCZ])([^MLHVQCZ]*)", lambda m: "Z" if m.group(1) == "Z" else tx(m), pen.getCommands())


def rrect(x0, y0, x1, y1, r) -> str:
    return (f"M{x0 + r},{y0}H{x1 - r}A{r},{r} 0 0 1 {x1},{y0 + r}V{y1 - r}A{r},{r} 0 0 1 {x1 - r},{y1}"
            f"H{x0 + r}A{r},{r} 0 0 1 {x0},{y1 - r}V{y0 + r}A{r},{r} 0 0 1 {x0 + r},{y0}Z")


def circle(cx, cy, r) -> str:
    return f"M{cx - r},{cy}A{r},{r} 0 1 1 {cx + r},{cy}A{r},{r} 0 1 1 {cx - r},{cy}Z"


def sparkle(cx, cy, r, k=0.18) -> str:
    """A four-point sparkle with curved sides."""
    a = r * k
    return (f"M{cx},{cy - r}Q{cx + a},{cy - a} {cx + r},{cy}Q{cx + a},{cy + a} {cx},{cy + r}"
            f"Q{cx - a},{cy + a} {cx - r},{cy}Q{cx - a},{cy - a} {cx},{cy - r}Z")


def star(cx, cy, ro, ri, rot=-90) -> str:
    pts = []
    for i in range(10):
        r = ro if i % 2 == 0 else ri
        a = math.radians(rot + i * 36)
        pts.append(f"{cx + r * math.cos(a):.2f},{cy + r * math.sin(a):.2f}")
    return "M" + "L".join(pts) + "Z"


def poly(pts) -> str:
    return "M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + "Z"


def along(p0, p1, t, off=0.0):
    """A point t of the way from p0 to p1, moved [off] to the left of the line."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy)
    return (p0[0] + dx * t - dy / n * off, p0[1] + dy * t + dx / n * off)


# ---------------------------------------------------------------- the three options
# A shape: dict(d=path, fill=colour | ("grad", x0, y0, x1, y1, [(offset, colour), ...]), stroke=, sw=, evenodd=)
def option_a():
    """Book and spark: an open book with a marigold spark of an idea above it."""
    bg = [dict(d="M0,0H108V108H0Z", fill=("grad", 0, 0, 108, 108, [(0, "#2E3D93"), (1, INDIGO_DEEP)]))]
    cover = "M54,60 Q42,54 29,55 L29,75 Q42,74 54,79 Q66,74 79,75 L79,55 Q66,54 54,60 Z"
    left = "M53,57 Q42,50 31,52 L31,72 Q42,71 53,76 Z"
    right = "M55,57 Q66,50 77,52 L77,72 Q66,71 55,76 Z"
    spark = sparkle(54, 35, 13, 0.16)
    fg = [dict(d=cover, fill=MARIGOLD), dict(d=left, fill=CREAM), dict(d=right, fill=CREAM),
          dict(d="M35,58 Q42,57 49,61", stroke=SKY, sw=2.2), dict(d="M35,64 Q42,63 49,67", stroke=SKY, sw=2.2),
          dict(d="M59,61 Q66,57 73,58", stroke=SKY, sw=2.2), dict(d="M59,67 Q66,63 73,64", stroke=SKY, sw=2.2),
          dict(d=spark, fill=MARIGOLD), dict(d=sparkle(71, 31, 4.5), fill=CREAM), dict(d=sparkle(37, 31, 3.5), fill=SKY)]
    mono = [dict(d=left), dict(d=right), dict(d=spark), dict(d=sparkle(71, 31, 4.5)), dict(d=sparkle(37, 31, 3.5))]
    return dict(key="a", name="Book and spark", note="an open book with a spark of an idea above it",
                palette=[("Indigo", "#2E3D93"), ("Deep indigo", INDIGO_DEEP), ("Marigold", MARIGOLD),
                         ("Cream", CREAM), ("Sky", SKY)], bg=bg, fg=fg, mono=mono, splash_bg=INDIGO)


def option_b():
    """Speaking अ: a white speech bubble with an indigo अ, on the app's indigo-to-saffron tile."""
    bg = [dict(d="M0,0H108V108H0Z", fill=("grad", 18, 18, 90, 90, [(0, INDIGO), (1, SAFFRON)]))]
    # One outline for the bubble and its tail, so the one-colour layer can cut the अ out of it.
    bubble = ("M43,31 H65 A12,12 0 0 1 77,43 V57 A12,12 0 0 1 65,69 H52 L37,79 L43,69 "
              "A12,12 0 0 1 31,57 V43 A12,12 0 0 1 43,31 Z")
    glyph = glyph_path("अ", 54, 50, 22)
    fg = [dict(d=bubble, fill=WHITE), dict(d=glyph, fill=INDIGO)]
    mono = [dict(d=bubble + " " + glyph, cut=True)]
    return dict(key="b", name="Speaking अ", note="a speech bubble with the Devanagari अ: ask and hear back, in Hindi or English",
                palette=[("Indigo", INDIGO), ("Saffron", SAFFRON), ("White", WHITE), ("Cream", CREAM),
                         ("Night", NIGHT)], bg=bg, fg=fg, mono=mono, splash_bg=INDIGO)


def option_c():
    """Star and pencil: a marigold star being drawn by a coral pencil, on teal."""
    bg = [dict(d="M0,0H108V108H0Z", fill=("grad", 0, 0, 108, 108, [(0, TEAL), (1, TEAL_DEEP)]))]
    st = star(49, 46, 20, 9)
    tip, back = (54, 76), (79, 51)      # the pencil, from its point to the end of the eraser
    w = 5.2
    pts = lambda t, o: along(tip, back, t, o)
    wood = poly([tip, pts(0.24, w), pts(0.24, -w)])
    lead = poly([tip, pts(0.09, w * 0.38), pts(0.09, -w * 0.38)])
    body = poly([pts(0.24, w), pts(0.80, w), pts(0.80, -w), pts(0.24, -w)])
    band = poly([pts(0.80, w), pts(0.86, w), pts(0.86, -w), pts(0.80, -w)])
    eraser = poly([pts(0.86, w), pts(1.0, w), pts(1.0, -w), pts(0.86, -w)])
    trail = "M50,77 Q42,82 34,76"
    fg = [dict(d=st, fill=MARIGOLD, stroke=MARIGOLD, sw=3.5),
          dict(d=body, fill=CORAL), dict(d=band, fill=CREAM), dict(d=eraser, fill="#FFB3A8"),
          dict(d=wood, fill="#FFE0B0"), dict(d=lead, fill=INDIGO), dict(d=trail, stroke=CREAM, sw=2.6)]
    mono = [dict(d=st, sw=3.5), dict(d=body), dict(d=eraser), dict(d=wood), dict(d=trail, sw=2.6, fill=False)]
    return dict(key="c", name="Star and pencil", note="a star being drawn by a pencil: practise and shine",
                palette=[("Teal", TEAL), ("Deep teal", TEAL_DEEP), ("Marigold", MARIGOLD), ("Coral", CORAL),
                         ("Cream", "#FFE0B0"), ("Indigo", INDIGO)], bg=bg, fg=fg, mono=mono, splash_bg=TEAL)


OPTIONS = [option_a, option_b, option_c]


# ---------------------------------------------------------------- VectorDrawable XML
def argb(c: str) -> str:
    return "#FF" + c.lstrip("#").upper()


def vd_path(s: dict) -> str:
    a = [f'android:pathData="{s["d"]}"']
    fill, stroke = s.get("fill"), s.get("stroke")
    if fill and not isinstance(fill, tuple):
        a.append(f'android:fillColor="{argb(fill)}"')
    if stroke:
        a += [f'android:strokeColor="{argb(stroke)}"', f'android:strokeWidth="{s["sw"]}"',
              'android:strokeLineCap="round"', 'android:strokeLineJoin="round"']
    if isinstance(fill, tuple):
        _, x0, y0, x1, y1, stops = fill
        items = "".join(f'\n                <item android:offset="{o}" android:color="{argb(c)}"/>' for o, c in stops)
        inner = (f'\n        <aapt:attr name="android:fillColor">\n            <gradient android:type="linear" '
                 f'android:startX="{x0}" android:startY="{y0}" android:endX="{x1}" android:endY="{y1}">{items}'
                 f'\n            </gradient>\n        </aapt:attr>\n    ')
        return f'    <path {" ".join(a)}>{inner}</path>'
    return f'    <path {" ".join(a)}/>'


def vd(paths: list[str], comment: str, size=108, viewport=108, group: str | None = None) -> str:
    body = "\n".join(paths)
    if group:
        body = f"    <group {group}>\n" + "\n".join("    " + p for p in body.split("\n")) + "\n    </group>"
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<!-- {comment}\n     Made by docs/screens/branding/make_branding.py: '
            f'edit that and run it again rather than this file. -->\n'
            f'<vector xmlns:android="http://schemas.android.com/apk/res/android"\n'
            f'    xmlns:aapt="http://schemas.android.com/aapt"\n'
            f'    android:width="{size}dp" android:height="{size}dp" android:viewportWidth="{viewport}" android:viewportHeight="{viewport}">\n'
            f'{body}\n</vector>\n')


def vd_mono_path(s: dict) -> str:
    """A one-colour shape: filled unless fill=False, stroked too when it has sw, holes by even-odd when cut."""
    a = [f'android:pathData="{s["d"]}"']
    if s.get("fill", True) is not False:
        a.append('android:fillColor="#FFFFFFFF"')
    if s.get("sw"):
        a += ['android:strokeColor="#FFFFFFFF"', f'android:strokeWidth="{s["sw"]}"',
              'android:strokeLineCap="round"', 'android:strokeLineJoin="round"']
    if s.get("cut"):
        a.append('android:fillType="evenOdd"')
    return f'    <path {" ".join(a)}/>'


def write_res(o: dict) -> None:
    k, d = o["key"], RES / "drawable"
    name = o["name"]
    (d / f"ic_launcher_option_{k}_background.xml").write_text(
        vd([vd_path(s) for s in o["bg"]], f'Launcher icon option {k.upper()} ({name}): background layer.'), encoding="utf-8", newline="\n")
    (d / f"ic_launcher_option_{k}_foreground.xml").write_text(
        vd([vd_path(s) for s in o["fg"]], f'Launcher icon option {k.upper()} ({name}): foreground layer (inside the 66 dp safe circle).'),
        encoding="utf-8", newline="\n")
    (d / f"ic_launcher_option_{k}_monochrome.xml").write_text(
        vd([vd_mono_path(s) for s in o["mono"]], f'Launcher icon option {k.upper()} ({name}): one-colour layer for Android 13+ themed icons.'),
        encoding="utf-8", newline="\n")
    clip = f'    <clip-path android:pathData="{circle(54, 54, 36)}"/>'
    every = [clip] + [vd_path(s) for s in o["bg"]] + [vd_path(s) for s in o["fg"]]
    (d / f"ic_splash_option_{k}.xml").write_text(
        vd(every, f'Splash icon option {k.upper()} ({name}): the round launcher icon. Android 12+ shows the middle '
                  f'two thirds of it, which is exactly this circle.'), encoding="utf-8", newline="\n")
    (d / f"ic_anu_mark_option_{k}.xml").write_text(
        vd(every, f'In-app mark option {k.upper()} ({name}): the round icon, cropped tight (AnuBadge).',
           size=24, viewport=72, group='android:translateX="-18" android:translateY="-18"'), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- SVG previews
def svg_shapes(shapes: list[dict], uid: str, mono_color: str | None = None) -> tuple[str, str]:
    defs, out = [], []
    for i, s in enumerate(shapes):
        fill, stroke = s.get("fill"), s.get("stroke")
        if mono_color:
            fill = None if s.get("fill", True) is False else mono_color
            stroke = mono_color if s.get("sw") else None
        if isinstance(fill, tuple):
            _, x0, y0, x1, y1, stops = fill
            gid = f"g{uid}{i}"
            st = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops)
            defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}">{st}</linearGradient>')
            fill = f"url(#{gid})"
        attrs = f'd="{s["d"]}" fill="{fill or "none"}"'
        if s.get("cut"):
            attrs += ' fill-rule="evenodd"'
        if stroke:
            attrs += f' stroke="{stroke}" stroke-width="{s["sw"]}" stroke-linecap="round" stroke-linejoin="round"'
        out.append(f"<path {attrs}/>")
    return "".join(defs), "".join(out)


def squircle(n=4.0, steps=96) -> str:
    pts = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        c, s = math.cos(t), math.sin(t)
        x = 54 + 36 * math.copysign(abs(c) ** (2 / n), c)
        y = 54 + 36 * math.copysign(abs(s) ** (2 / n), s)
        pts.append((x, y))
    return poly(pts)


MASKS = {"circle": circle(54, 54, 36), "squircle": squircle(), "rounded square": rrect(18, 18, 90, 90, 15)}
_uid = [0]


def icon_svg(o: dict, px: int, mask: str = "circle", themed: str | None = None) -> str:
    """The launcher icon as a launcher draws it: the middle 72 of 108, cut to [mask]. themed: 'light' / 'dark'."""
    _uid[0] += 1
    u = f"{o['key']}{_uid[0]}"
    if themed:
        bgc, fgc = ("#DCE3F7", "#253366") if themed == "light" else ("#253049", "#C9D4F5")
        d1, s1 = "", f'<path d="M0,0H108V108H0Z" fill="{bgc}"/>'
        d2, s2 = svg_shapes(o["mono"], u, mono_color=fgc)
    else:
        d1, s1 = svg_shapes(o["bg"], u + "b")
        d2, s2 = svg_shapes(o["fg"], u + "f")
    return (f'<svg width="{px}" height="{px}" viewBox="18 18 72 72" xmlns="http://www.w3.org/2000/svg"><defs>{d1}{d2}'
            f'<clipPath id="m{u}"><path d="{MASKS[mask]}"/></clipPath></defs><g clip-path="url(#m{u})">{s1}{s2}</g></svg>')


PLACEHOLDERS = ["#E5534B", "#3C8DDE", "#7B61C9", "#2BAA78"]
PH_GLYPH = ["M44,44h20v20h-20z", circle(54, 54, 11), "M54,42 L66,64 L42,64Z", rrect(42, 46, 66, 62, 4)]


def placeholder(i: int, px: int) -> str:
    """A plain stand-in app icon for the home-screen mock (no real brand)."""
    return (f'<svg width="{px}" height="{px}" viewBox="18 18 72 72" xmlns="http://www.w3.org/2000/svg">'
            f'<path d="{MASKS["squircle"]}" fill="{PLACEHOLDERS[i]}"/><path d="{PH_GLYPH[i]}" fill="#ffffffcc"/></svg>')


def home_row(o: dict, dark: bool) -> str:
    wall = ("linear-gradient(160deg,#9fc5e8,#f6d6a8)" if not dark else "linear-gradient(160deg,#141a33,#3b2440)")
    names = ["Camera", "Notes", "Music", "Files"]
    cells = []
    for i in range(5):
        if i == 2:
            ic, label = icon_svg(o, 58, "squircle"), "AnuLM"
        else:
            j = i if i < 2 else i - 1
            ic, label = placeholder(j, 58), names[j]
        cells.append(f'<div class="app">{ic}<span>{label}</span></div>')
    return f'<div class="home" style="background:{wall}">{"".join(cells)}</div>'


def splash(o: dict, dark: bool) -> str:
    bg = NIGHT if dark else CREAM
    ic = icon_svg(o, 128, "circle")
    return (f'<div class="phone" style="background:{bg}"><div class="notch"></div>{ic}'
            f'<div class="bar" style="background:{"#ffffff22" if dark else "#00000018"}"></div></div>')


CSS = """
body{margin:0;font-family:'Segoe UI','Nirmala UI',sans-serif;background:#fff;color:#1b1c20}
.sheet{padding:28px 32px;width:1180px;box-sizing:border-box}
h1{font-size:30px;margin:0 0 4px} .note{color:#555;margin:0 0 14px;font-size:17px}
.sw{display:flex;gap:10px;margin-bottom:18px}
.sw div{display:flex;align-items:center;gap:6px;font-size:14px}
.sw i{width:26px;height:26px;border-radius:7px;display:inline-block;border:1px solid #0002}
.panel{border-radius:16px;padding:16px 20px;margin-bottom:14px;display:flex;align-items:center;gap:22px;flex-wrap:wrap}
.panel.light{background:#eef0f4} .panel.dark{background:#1b1d24;color:#e4e1e8}
.cap{font-size:13px;text-align:center;margin-top:4px;opacity:.8}
.cell{display:flex;flex-direction:column;align-items:center}
.tag{font-size:13px;font-weight:600;width:70px;opacity:.8}
.row{display:flex;gap:18px;align-items:flex-end}
.home{border-radius:16px;padding:22px 18px 16px;display:flex;justify-content:space-around;width:470px}
.app{display:flex;flex-direction:column;align-items:center;gap:6px;width:80px}
.app span{color:#fff;font-size:13px;text-shadow:0 1px 3px #0009}
.phone{width:200px;height:400px;border-radius:28px;position:relative;display:flex;align-items:center;justify-content:center;
       border:6px solid #2a2a2e;box-sizing:border-box}
.notch{position:absolute;top:10px;width:14px;height:14px;border-radius:7px;background:#2a2a2e}
.bar{position:absolute;bottom:10px;width:70px;height:4px;border-radius:2px}
"""


def option_page(o: dict) -> str:
    sw = "".join(f'<div><i style="background:{c}"></i>{n} {c}</div>' for n, c in o["palette"])
    panels = []
    for mode in ("light", "dark"):
        big = "".join(f'<div class="cell">{icon_svg(o, 192, m)}<div class="cap">{m} 192</div></div>' for m in MASKS)
        small = "".join(f'<div class="cell">{icon_svg(o, 48, m)}<div class="cap">48</div></div>' for m in MASKS)
        themed = (f'<div class="cell">{icon_svg(o, 96, "circle", themed=mode)}<div class="cap">themed 96</div></div>'
                  f'<div class="cell">{icon_svg(o, 48, "circle", themed=mode)}<div class="cap">themed 48</div></div>')
        panels.append(f'<div class="panel {mode}"><div class="tag">{mode}</div><div class="row">{big}</div>'
                      f'<div class="row">{small}</div><div class="row">{themed}</div></div>')
    homes = f'<div class="panel light"><div class="tag">home</div>{home_row(o, False)}{home_row(o, True)}</div>'
    spl = f'<div class="panel light"><div class="tag">splash</div>{splash(o, False)}{splash(o, True)}</div>'
    return (f'<div class="sheet"><h1>Option {o["key"].upper()}: {o["name"]}</h1><p class="note">{o["note"]}</p>'
            f'<div class="sw">{sw}</div>{"".join(panels)}{homes}{spl}</div>')


def compare_page(opts: list[dict]) -> str:
    cols = []
    for o in opts:
        cols.append(
            f'<div style="display:flex;flex-direction:column;align-items:center;gap:12px;width:360px">'
            f'<h1 style="font-size:24px">{o["key"].upper()}: {o["name"]}</h1>'
            f'<div class="row">{icon_svg(o, 160, "squircle")}</div>'
            f'<div class="row">{"".join(icon_svg(o, 48, m) for m in MASKS)}</div>'
            f'<div class="panel dark" style="gap:12px">{icon_svg(o, 64, "rounded square")}{icon_svg(o, 48, "circle")}'
            f'{icon_svg(o, 48, "circle", themed="dark")}{icon_svg(o, 48, "circle", themed="light")}</div>'
            f'<div style="display:flex;gap:10px">{splash(o, False)}</div></div>')
    return f'<div class="sheet" style="display:flex;gap:24px">{"".join(cols)}</div>'


def shoot(body: str, png: Path, h: int, w: int = 1180) -> None:
    work = Path(__import__("tempfile").gettempdir()) / "anulm_branding"
    work.mkdir(exist_ok=True)
    f = work / (png.stem + ".html")
    f.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>',
                 encoding="utf-8")
    if png.exists():
        png.unlink()
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    f"--user-data-dir={work / 'chrome'}", "--no-first-run", "--no-default-browser-check",
                    f"--window-size={w},{h}", f"--screenshot={png}", f.as_uri()], capture_output=True, text=True, timeout=120)
    if not png.exists():
        raise SystemExit(f"Chrome made no screenshot for {png.name}")


def main() -> None:
    opts = [f() for f in OPTIONS]
    for o in opts:
        write_res(o)
    print("wrote", len(opts) * 5, "drawables to", RES / "drawable")
    if "--render" in sys.argv:
        if not CHROME:
            raise SystemExit("needs Chrome or Edge to render the previews")
        for o in opts:
            shoot(option_page(o), OUT / f"option_{o['key']}.png", 1760)
        shoot(compare_page(opts), OUT / "compare.png", 860)
        print("rendered previews to", OUT)


if __name__ == "__main__":
    main()
