# AnuLM branding: app icon, splash, colours, answer badge

AnuLM is a free, offline Hindi and English study tutor for children in class 6 to 10. The look is
friendly and clear without being babyish, and it reads well on cheap phones, at 48 px and in dark mode.

## The app icon (in use: option B, "Speaking अ")

A white speech bubble with an indigo **अ**, on the indigo-to-saffron tile the app already uses for its
header logo and the tutorial. Why this one:

- **Readable at 48 px**: one big white shape, one bold letter. Nothing thin to blur away.
- **Says what the app is**: a Hindi letter (Hindi first, English too) in a bubble (you ask, it answers),
  so it fits voice questions as well as typed ones.
- **Ours**: no owl, no book-and-cap, no borrowed style. The letter is from the Noto Sans Devanagari font the
  app already ships (SIL Open Font License), so there is nothing to licence.
- **One identity**: the home-screen icon, the launch splash and the header logo now match.
- **Themed icons**: the one-colour layer is the bubble with the अ cut out, which reads cleanly when
  Android 13+ tints it.

The other two options stay in the app's resources so they can be switched in:

| Option | Idea | Palette |
|---|---|---|
| A, Book and spark | an open book with a marigold spark of an idea above it | indigo, deep indigo, marigold, cream, sky |
| B, Speaking अ (in use) | a speech bubble with the Devanagari अ | indigo, saffron, white, cream, night |
| C, Star and pencil | a star being drawn by a coral pencil | teal, deep teal, marigold, coral, cream, indigo |

Previews (each mask at 192 and 48 px, light and dark, themed icons, a home-screen row and the splash):
`docs/screens/branding/option_a.png`, `option_b.png`, `option_c.png`, side by side in `compare.png`.
On the OPPO (16 Dec): the phone has a screen lock, so only the app shown over the lock screen could be
captured (`phone_tutorial_dark.png`, the tutorial in dark mode with the new colours). The home screen, app
drawer and the Android 12+ splash need the phone unlocked; check them by hand after the next install.

### Switching the icon

Open `mobile/android/app/src/main/res/values/brand_icon.xml` and change the letter `b` to `a` or `c` in all
five lines. That switches the launcher icon, the themed-icon layer, the splash icon and the in-app badge
together. Rebuild and reinstall; some launchers keep the old icon until the phone restarts.

### Changing a design

The icons are made by `docs/screens/branding/make_branding.py` (shapes on the 108 x 108 adaptive-icon
canvas; keep everything inside the circle of radius 33 around the centre). Edit it, then:

    python -X utf8 docs/screens/branding/make_branding.py --render

It rewrites `res/drawable/ic_launcher_option_*`, `ic_splash_option_*`, `ic_anu_mark_option_*` and the preview
PNGs (drawn by headless Chrome, nothing downloaded). Do not edit those XML files by hand.

### Files

| File | What |
|---|---|
| `res/mipmap-anydpi-v26/ic_launcher.xml`, `ic_launcher_round.xml` | the adaptive icon (background, foreground, monochrome) |
| `res/values/brand_icon.xml` | which option is in use (aliases `ic_launcher_*`, `ic_splash`, `ic_anu_mark`) |
| `res/drawable/ic_launcher_option_{a,b,c}_{background,foreground,monochrome}.xml` | the three options |
| `res/drawable/ic_splash_option_*.xml` | splash icon: the round icon |
| `res/drawable/ic_anu_mark_option_*.xml` | the round icon cropped tight, 24 dp, for the badge |
| `res/drawable/splash_window.xml` | Android 8-11 launch window: background plus the round icon |
| `res/values*/themes.xml` | window background; Android 12+ splash attributes in `values-v31`, `values-night-v31` |

## Splash screen

- **Android 12 and later**: the system splash, set by theme attributes only (no extra library):
  `windowSplashScreenBackground` is the app background (cream `#FFF9F1`, night `#12141C` in dark mode) and
  `windowSplashScreenAnimatedIcon` is `ic_splash`, the round icon. The system shows the middle two thirds of
  that drawable as a circle, which is exactly the icon's circle, so no icon background colour is needed.
- **Android 8 to 11**: the window background is `splash_window.xml` (the app background with the round icon
  in the middle) until Compose draws the first screen over it.

## Colours

The palette is in `Brand.kt` (`Brand.Indigo`, `Brand.Saffron`, ...) and `res/values/colors.xml` (`brand_*`);
`Theme.kt` builds the light and dark colour schemes from it.

| Name | Hex | Use |
|---|---|---|
| Indigo | `#26337A` | primary, icon tile start |
| Saffron | `#D9730D` | icon tile end, shapes only (white text on it is 3.3:1, too faint) |
| Saffron text | `#B35A00` | `secondary` in light mode: white text on it is 4.8:1 |
| Marigold | `#FFB627` | bright accent |
| Leaf | `#1E9E6A` | "checked" accent |
| Sky | `#7CC6FF` | small accent |
| Cream | `#FFF9F1` | light background and splash |
| Night | `#12141C` | dark background and splash |

Text contrast in the colour schemes (WCAG; 4.5:1 is the minimum for normal text, 7:1 is AAA):

| Pair | Light | Dark |
|---|---|---|
| on primary / primary | 11.4 | 9.0 |
| on primary container | 13.1 | 8.0 |
| on secondary / secondary | 4.8 | 8.0 |
| on secondary container | 11.2 | 7.9 |
| on tertiary / tertiary | 5.4 | 7.8 |
| on tertiary container | 12.4 | 8.7 |
| text on background | 16.3 | 14.2 |
| grey caption text on background | 8.9 | 10.8 |
| grey caption text on the highest container | 7.7 | 8.3 |
| caution label | 7.3 | 10.0 |
| primary-coloured text on background | 10.9 | 10.8 |

Compared with before, only the backgrounds (a warmer cream; a slightly bluer night), the warm surface
containers, light `secondary` (now dark enough for white text) and the marigold-tinted secondary container
changed. Layouts are unchanged. Hindi text sits on the same pairs, all above 7:1 except the coloured
primary/secondary/tertiary fills, which stay above 4.5:1.

Still hard-coded elsewhere: the header logo (`Ui.kt`, `Logo`) and the tutorial welcome picture
(`Tutorial.kt`) draw the tile with `Color(0xFF26337A)` and `Color(0xFFD9730D)`. These are the brand values;
they could use `Brand.Indigo` and `Brand.Saffron` (the owners of those files can change that).

## The AnuLM answer badge

`AnuBadge` in `mobile/android/app/src/main/java/ai/anulm/mobile/Brand.kt`: the round icon (20 dp) and the
"AnuLM" wordmark, or the icon alone with `small = true`. It follows the icon option in `brand_icon.xml`.
Put it above (or beside) an answer the model wrote, for example at the top of the answer column in `Ui.kt`:

```kotlin
AnuBadge(Modifier.padding(bottom = 6.dp))            // icon + "AnuLM"
AnuBadge(small = true)                               // icon only, e.g. in a row of trust badges
```
