# Animation scenes ("See it move")

The app draws short, step-by-step animations on its own, offline, from a small JSON scene. The engine is
`mobile/android/app/src/main/assets/anim/engine.html` (plain JS on a canvas, no libraries, no network).
Kotlin side: `Anim.kt` (picks a scene for a question or a chapter, validates scenes the model writes),
`AnimPlayer.kt` (the "See it move" screen), `Ui.kt` (`AnimCard`, the animation under a chat answer).

The model never does the maths in a scene: a template gets numbers and the engine works out the rest
(sin 30 = 0.5, 3/8 of a pizza, 6 + 4 + 6 + 4 = 20).

## Scene shape

Either a **template**:

```json
{"t": "fraction_pizza", "p": {"n": 3, "d": 8}, "lang": "hi"}
```

or a **free scene** made of primitives:

```json
{"t": "items", "lang": "en", "view": [-1, 7, -1, 5],
 "steps": [
   {"items": [{"t": "rect", "at": [0, 0], "w": 6, "h": 4, "c": "a", "fill": true}],
    "say": {"hi": "एक आयत।", "en": "A rectangle."}},
   {"items": [{"t": "text", "text": {"hi": "लंबाई 6", "en": "length 6"}, "at": [3, -0.6]}],
    "say": {"en": "Its length is 6."}}
 ]}
```

| Key | Meaning |
|---|---|
| `t` | a template name, or `"items"` |
| `p` | template parameters: numbers or lists of numbers only |
| `lang` | `"hi"` or `"en"`: which narration and labels to show |
| `view` | free scenes: `[x0, x1, y0, y1]` in maths units (y up); default fits a 10 x 6 box |
| `steps` | free scenes: 1-12 steps, each `{"items": [...], "say": text}` |
| `slow` | optional number that stretches every step (1 = normal) |

A **text** is a string or `{"hi": "...", "en": "..."}` (the engine falls back to the other language).

### Steps and timing

- Each step draws its items in, then shows its `say` line. Earlier steps stay drawn.
- A step lasts `clamp(1200 + 65 x letters of the line, 2600, 7500)` ms, times `slow`.
- Item flags: `"only": true` = shown in its own step only (gone once the next step starts);
  `"delay": 0..0.9` = start drawing that far into the step (to stagger slices, cuts, labels).
- Moving things (sea waves, vapour, rain, a spinning Earth, a drifting cloud) keep moving after their step,
  up to 45 s (battery), then stop; ⏸/▶ starts them again.
- The board is 480 x 300 px (it was 640 x 400: on a phone it is about 330 px wide, and 15 px labels came out at
  8 px). The page fills its WebView: the board on top, the line under it (scrolls if long), then the step dots
  and the buttons, which always stay in view. The WebView must be MATCH_PARENT in a fixed-height box.
- Controls under the canvas (SVG icons, not emoji): ↻ play again, ⏮ previous step, a big ⏸/▶, ⏭ next step;
  the step dots above them (done steps light, the current one long).
  The page also has `window.next()`, `prev()`, `toggle()`, `replay()`.
- Bridge (when the page runs in the app's WebView): `AnuAnim.onStep(i, n, text)` on every step, `AnuAnim.onDone()`
  at the end (the player speaks the line if sound is on and gives a star on done).

### Colours

`c`, `edge`, `lc` take a key or `#rrggbb`: `ink a b c d e f g grid soft sky sea land grass cloud white night`
(a violet, b red, c green, d yellow, e blue, f orange, g pink).

## Primitives

Points are `[x, y]` in maths units. Common fields: `c` colour, `w` line width, `label`/`text` texts.

| Primitive | Fields |
|---|---|
| `axes` | (uses the view) |
| `plot` | `f` (expression in `x`: digits, `+ - * / ^ ( )`, `sin cos tan sqrt abs`), `c` |
| `line` | `from`, `to`, `c`, `w`, `dash` |
| `arrow` | `from`, `to`, `c`, `w` |
| `poly` | `pts`, `fill` (true = light tint, number = opacity), `c` |
| `rect` | `at` (bottom-left), `w`, `h`, `c`, `fill`, `edge`, `lw`, `stroke`, `grow` |
| `circle` | `at`, `r`, `c`, `fill` |
| `sector` | `at`, `r`, `from`, `to` (degrees, counter-clockwise from the right), `c`, `fill` |
| `dot` | `at`, `c`, `label` |
| `arc` | `at`, `r`, `from`, `to`, `c`, `w` |
| `text` | `at`, `text`, `c`, `size` (px), `align` (left/center/right), `bold` |
| `emoji` | `at`, `text`, `size`, `bob` (floats up and down) |
| `bar` | `x`, `h`, `w`, `c`, `label` |
| `angle` | `at`, `from`, `to`, `len`, `c`: an arm turning, with its live size in degrees |
| `sun` | `at`, `r` (rays turn slowly) |
| `cloud` | `at`, `r`, `c` (grows in, drifts) |
| `sea` | `x0`, `x1`, `y` (water top), `y0` (bottom), `c` (moving waves) |
| `rise` | `area` ([x0, x1, y0, y1]), `n`: vapour wisps going up |
| `drops` | `area`, `n`, `c`: rain falling |
| `flow` | `pts`, `c`, `w`: a river whose dashes keep moving |
| `walker` | `pts`, `text` (emoji, default ant), `size`: walks along the points over the step |
| `magnet` | `at`, `len`, `flip` (N on the left), `move` (slide by), `shake` |
| `earth` | `at`, `r`, `spin` (turns per second), `start` |

## Templates

| Template | Params (defaults) | What it shows |
|---|---|---|
| `line_graph` | `m=2, c=1` | y = mx + c |
| `quadratic_graph` | `a=1, b=-5, c=6` | parabola and its zeros |
| `right_triangle` | `a=3, b=4` | Pythagoras, sin and cos |
| `unit_circle` | `deg=30` | sin and cos on the unit circle |
| `ap_bars` | `a=2, d=3, n=6` | an arithmetic progression as bars |
| `number_line` | `from=-5, to=5, mark=[2], jump` | marks and a jump on a number line |
| `ohm` | `V=12, R=4` | a circuit and I = V/R |
| `fraction` | `n=3, d=4` | n/d of a bar |
| `fraction_pizza` | `n=3, d=8` | a pizza cut into d slices, n taken |
| `fraction_equiv` | `n=1, d=2, times=[2,4]` | n/d = 2n/2d = 4n/4d on bars |
| `fraction_add` | `a=1, b=2, d=5` | a/d + b/d on one bar |
| `water_cycle` | - | evaporation, condensation, precipitation, collection |
| `angle_types` | - | acute, right, obtuse, straight |
| `perimeter_walk` | `l=6, b=4` | an ant walks round a rectangle, the total grows |
| `magnets` | - | unlike poles attract, like poles repel |
| `day_night` | - | the Earth spins; the side facing the Sun has day |
| `dot_patterns` | `k=4` | triangular numbers, square numbers as dots; two triangles make a square |
| `factor_rect` | `n=12, p=7` | n counters in every rectangle (its factors); p makes only one row (prime) |
| `tally_bars` | - | tally marks for fruit counts, then the same counts as a bar graph |
| `symmetry_fold` | - | half a butterfly, the fold line, the mirror half; a square's 4 lines |
| `thermometer` | `t=37, fever=39` | a clinical thermometer, normal body temperature, a fever |
| `timeline` | `a=300, b=100` | BCE counts back, CE counts on; a BCE − b BCE years |

All narration is in our own words, in Hindi and English.

## Which scene plays where

- **Chapter screen** (`Anim.CHAPTER_SCENES`, `Anim.forChapter(packId, no)`):
  `class6_maths` 1 dot patterns, 2 angle types, 4 tally to bar graph, 5 factors with counters, 6 perimeter
  walk, 7 pizza + equivalent + adding fractions, 9 fold and match, 10 number line;
  `class6_science` 4 magnets, 7 thermometer, 8 water cycle, 12 day and night; `class6_social` 4 timeline.
- **Chat answers** (`Anim.forQuestion`): keyword rules (water cycle, magnets/poles, day and night, types of
  angles, perimeter, `a/d + b/d`, equivalent fractions, pizza/roti, then the older class 10 rules).
- **Model-written scenes**: played only if `Anim.valid(json)` passes.

## Validation (`Anim.valid`)

- `lang` is `hi` or `en`; a template must be known and its `p` values numbers or number lists.
- Free scenes: 1-12 steps, at most 120 items in all, only the primitives above.
- Item fields: `f` matches the small expression grammar (40 chars); texts are at most 80 characters
  (240 for `say`) with no `<`; colours are a key (`[a-z]{1,8}`) or `#rrggbb`; `align` is left/center/right;
  every other field is a number, true/false, or a list of numbers / points (at most 200).
- The WebView blocks network loads; the engine has no `eval` apart from its own checked `plot` grammar.

## Tests

- `app/src/test/.../AnimSceneTest.kt`: the Kotlin template and primitive lists match the engine, every chapter
  scene is valid, the question rules pick the right scene, bad free scenes are refused.
- Engine smoke test (node, outside the repo): every template in both languages runs 60 s of frames without an error
  and draws no text off the board.
