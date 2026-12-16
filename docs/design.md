# Design notes (frontend)

## Subject, audience, job

* **Subject:** one night of polysomnography, reduced to the two pictures sleep
  scientists actually look at: the EEG trace and the hypnogram (the staircase
  of stages across the night).
* **Audience:** people reviewing an ML portfolio, and curious users with a
  research EEG file.
* **Job:** show what a night of sleep looks like from one channel, quickly, and
  be honest about how good the model is.

## Signature

The hypnogram is the memorable element; everything else stays quiet.

* Landing: a real 30 s Fpz-Cz epoch for each stage (exported from the held-out
  demo night) is drawn like a chart recorder, while a cursor walks along that
  night's expert hypnogram underneath. When the cursor enters a new stage the
  trace changes to that stage's real waveform. One orchestrated motion; no
  other non-user-triggered animation on the page.
* Dashboard: the predicted hypnogram draws itself left to right once, then
  becomes the navigation for everything else (selecting an epoch drives the
  EEG viewer and probabilities).

## Tokens

| Token | Dark ("night") | Light ("first light") | Use |
| --- | --- | --- | --- |
| `bg` | `#0A1030` midnight blue | `#EEF0FA` pale periwinkle | page |
| `glass` | `rgb(148 163 255 / 6%)` + 1px `rgb(170 180 255 / 14%)` | `rgb(255 255 255 / 70%)` + 1px `rgb(20 26 58 / 10%)` | panels, backdrop-blur 12px |
| `ink` | `#E8EAF8` moonlight | `#141A3A` | text |
| `ink-muted` | `#A3ACD0` (AA on bg) | `#4A5280` | secondary text |
| Wake | `#F5B544` amber | `#B07400` | stage |
| N1 | `#5EC8F2` sky | `#0A7FB0` | stage |
| N2 | `#8296FA` light indigo | `#4C6AE0` | stage |
| N3 | `#7C4DDB` violet | `#4B2A9A` deep violet | stage |
| REM | `#F06BB0` pink | `#C02C7A` | stage |

The brief's stage hues are kept. In dark mode N2 is lightened and pushed towards
blue, N3 kept a deeper violet, so the two differ in both hue and lightness in
the thin strips; every stage mark reaches 3:1 against its background (WCAG
non-text contrast). Light-mode stages are darkened for the same reason.

Background: a static field of small stars (CSS radial gradients, no motion),
fading out towards the content.

## Type

* **Display:** Fraunces, variable, with the `SOFT` axis at 100 and optical
  size on. Soft, rounded terminals suit the subject; it's used large and
  sparingly (page titles, the hero line, the one big number per stat card).
* **Text and data:** Inter with tabular figures for every number, so values
  line up in tables and don't jitter while counting up.
* Scale (major third, 16 px base): 12, 14, 16, 20, 25, 31, 39, 49; hero
  `clamp(2.5rem, 6vw, 4.5rem)`. Body line-height 1.6, measure at most 68ch.
* Sentence case everywhere. No uppercase eyebrows, no middle-dot meta strings,
  no monospace data labels, no arrows appended to buttons.

## Layout

8 pt grid (Tailwind 2 = 8 px). Content left-aligned in a 1200 px column.

```
Landing                                   Dashboard
+-------------------------------------+   +-------------------------------------+
| SomnusAI          Model  Theme      |   | night.edf  8 h 8 min   PNG  PDF     |
|                                     |   | +---------------------------------+ |
| Read a night of sleep               |   | | hypnogram (draws in, hover,     | |
| from one EEG channel.               |   | | click selects epoch)            | |
|                                     |   | | confidence strip                | |
| [Try the demo night] [drop .edf]    |   | | overview + brush                | |
|                                     |   | +---------------------------------+ |
| ~~~~~~~~ EEG trace (real) ~~~~~~~~~ |   | +-------------------+ +-----------+ |
| N2  Sleep spindles and K-complexes  |   | | EEG epoch viewer  | | stage     | |
| ___--__--_____---___ hypnogram  |   |   | | + probabilities   | | donut     | |
|                                     |   | +-------------------+ +-----------+ |
| How it works: 1 2 3 4 (a sequence)  |   | stat cards (TST, efficiency, ...)   |
| Real test metrics + link to Model   |   |                                     |
| Not a medical device                |   | Not a medical device                |
+-------------------------------------+   +-------------------------------------+
```

The numbered "how it works" list is a real sequence (upload, 30 s epochs,
model, hypnogram), as is the processing stepper.

## Quality floor

Keyboard: every chart has a focusable control (arrow keys move the selected
epoch; the brush has buttons for zoom presets). `prefers-reduced-motion`:
no draw-in, no hero animation (a static trace per stage instead), no
count-up. Works from 360 px. Loading uses skeletons shaped like the final
content; errors say what happened and what to do next.
