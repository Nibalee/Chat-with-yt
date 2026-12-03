# FOLD HERE · EP01: UI spec (Pleat 2 display, packaging, title)

**Production rule:** all text is composited, never generated (06 §3.8). Every plate shows a blank grey-white e-paper window, and the copy below is tracked onto it.
- Build in Figma at 2x: the display artboard is 1100 x 420 px, which maps to the window aspect 2.6:1.
- Animate in After Effects (or Resolve Fusion).
- Export ProRes 4444 with alpha.

---

## 1. Design tokens

| Token | Value | Use |
|---|---|---|
| `paper` | #E3DFD2 | E-paper background (window); never pure white |
| `ink` | #2B2A33 | All display text |
| `ink-ghost` | #2B2A33 at 6% | The previous message's ghost after a refresh (real e-paper does this; it is our "imperfection") |
| `led` | #F2A541 | The single LED; on = 100%, blink = 1 Hz, "thinking" = 2 Hz breathing |
| `wood` | #D9C7A3 | Device body (plate, not UI) |
| `kraft` | #B8946A | Box |
| `sticker` | #E0B43C ground, #2B2A33 text | "NEW" sticker |
| `title-ground` | #0F213B blueprint felt | Title card |
| `title-ink` | #DCE6F0 | Title text and the dashed fold line |

**Brand-safety check:** no colour pair, glyph, layout or wording here resembles a real AI product's interface (06 §7.4). There is no chat bubble, no sparkle icon, no gradient, no "assistant" wording and no avatar.

---

## 2. Type

| Role | Face (licence) | Size on the 1100 px artboard | Notes |
|---|---|---|---|
| Display text | **Recursive Mono, Casual axis = 1** (SIL OFL) | 96 px, line height 1.15, tracking 0 | Friendly, slightly hand-made; lowercase house style. Fallback: IBM Plex Mono Regular (OFL). |
| Feature names | Recursive Mono Casual, weight 800 | 96 px | ROOM only. The only capitals Pleat uses. |
| Box wordmark "pleat 2" | Recursive Sans Casual, weight 700 | — | Debossed (inner shadow) on kraft, not printed |
| Box small print | Recursive Mono, weight 400 | 2-pt equivalent (about 14 px at 2160 px frame width) | **Must be legible when paused on a phone at full resolution, and not legible at playback.** Test it. |
| Title card | **Fraunces** (SIL OFL), Soft 100, weight 600, small caps, tracking +120 | Cap height about 7% of frame height | See §6 |

**Copy rules (Pleat's voice):**
- At most 2 lines of at most 22 characters each.
- Lowercase, except feature names in caps (ROOM).
- Sign-off is "neat :)".
- No exclamation marks except "hi!", "done!" and "thank you!".
- Pleat never warns, refuses, apologises or asks about feelings. It says less than you want to know, and only true things.

---

## 3. Motion signature

- **E-paper refresh** (every message change): `frame 1` the full window inverts (ink ground, paper text of the *old* message) → `frame 2` the window goes solid `ink` → `frame 3` blank `paper` → new text appears on frame 4. That is 3 frames, 0.125 s. Leave a 6% `ink-ghost` of the old message for 12 frames.
- **Typing (S05 only):** 2 frames per character, with words landing on the VO syllables (see §4). The caret is a solid block `▌`, blinking at 0.5 s and solid while typing.
- **Counter (S06):** digits update in place without a refresh flash (fast partial refresh). The **jump** to 10:52 is a full refresh.
- **Ratchet numbers (S29, S33, S41):** each click is a partial refresh, with the number replaced in 2 frames and no flash.
- **LED:** keyed with the display. A blink is 4 frames on and 8 off.
- **Compositing stack** (06 §3.8, adapted for e-paper):
  - corner pin from a planar track
  - **no screen glow** (e-paper is reflective, not emissive)
  - match the plate's light: the venetian-slat shadow must cross the display text
  - a felt or paper grain multiply at 12%
  - defocus to match the plate
  - film grain last, matched
- **Grade:** displays are **N0 in every state** (05 rule 13); the plate around them is graded.

---

## 4. Copy for every screen (timed to the VO)

Times are in seconds; "VO" gives the word the event locks to.

| Shot | In → out | Screen copy (line 1 / line 2) | Animation and lock points |
|---|---|---|---|
| S02 lid | 0.62 → 1.35 | Lid: **pleat 2** (debossed). Sticker: **NEW**. Inner lid rim, small print: `*pleat folds toward its clip. do not clip to people.` | The lid rises from 0.62; the small print is visible 0.75–1.35. This is the pause-bait plant. |
| S02 boot | 1.35 → 2.40 | `hi! i'm pleat 2` / `v2.0 · folds anything` | Refresh at 1.35; line 2 appears 6 frames later, locked to "fold" (about 1.7) |
| S05 | 5.94 → 8.54 | `> all of it. even` / `the fitted sheet` | Line 1 types 6.6–7.3 ("All of it. Even"); line 2 types 7.4–8.2 ("the fitted sheet"); the caret blinks out |
| S06 | 8.54 → 10.59 | `thinking ♪` / `00:04` → `00:05` → `00:06` | Starts on "plays". At **10.29 a full refresh** jumps to `thinking ♪` / `10:52` (0.3 s ahead of "eleven") |
| S14 | 23.52 → 25.47 | `done! neat :)` → `done! neat :)` / `folded 36 of 37` | Line 2 arrives with a partial refresh at 24.2 ("know"). The 37th item is the sock in the VO; the screen never names it. |
| S18 | 31.40 → 32.93 | `tip :)` / `i fold toward my clip` | Full refresh at 31.40, in the VO gap; hold for 1.1 s of readable time before the suck-out. **This is the planted rule.** |
| S22 | 45.10 → 46.82 | `free folds: 0 of 3` / `unfolding...` | Refresh at 45.10; the dots of "unfolding..." appear one per 6 frames |
| S25 a | 50.12 → 50.92 | `pleat+ · no limits` / `£4.99 a month` | Refresh at 50.12, at the start of the 1.6 s pause. **"no limits" is the second plant:** it is why the hallway won't stop (fires at 79.6). |
| S25 b | 50.92 → 51.72 | `squeeze to buy` / `neat :)` | Refresh |
| S26 | 51.72 → 53.26 | (shown on the peg in frame) `thank you!` | Refresh on the squeeze click at 52.1 |
| S27 | 53.26 → 55.25 | `thank you!` / `ROOM unlocked`, then `ROOM` / `0` | The pin drops at 53.6; the refresh to `ROOM / 0` comes at 54.6 ("side") |
| S29 | 56.84 → 57.62 | `ROOM` / `+1` | Partial refresh on the click at 57.0 ("click") |
| S33 | 64.68 → 66.52 | `ROOM` / `+2` → `+3` → `+4` | Clicks at 65.2, 65.5 and 65.8 ("three more") |
| S41 | 79.60 → 81.46 | `ROOM` / `+5` → `+6` → `+7` | Clicks at 79.9, 80.4 and 81.1, slowing; no hand in shot |
| S55 | 112.20 → 115.00 | `ROOM` / `+12 neat :)` | Already on screen at the cut (+8 to +11 happened off screen; the number is a pause-bait detail). The LED blinks at 113.4. |

**Readability check:**
- Every screen is up for at least 0.8 s, and its second line for at least 0.6 s.
- The tip (S18) is the most important. It gets **1.53 s** with no VO over it.
- Test at 30% playback size on a phone.

---

## 5. Packaging (S01, S02)

- **Box:** kraft card #B8946A, embossed fold lines in a cross (the series' visual rhyme), and a round mustard sticker reading "NEW" (Recursive Sans, weight 800).
- **Lid:** debossed "pleat 2"; on the side panel, the Mendle mark and the tagline `less to do.` (not legible in EP01).
- **Inner rim small print:** `*pleat folds toward its clip. do not clip to people.` Build it as a texture on the plate. It is the only place the second sentence appears this season until EP05.
- **Mendle mark:** a small square with its top-right corner folded down. Use it on the box and pressed into the wood, at most 4% of frame width. It is not used in EP01's UI screens.

---

## 6. Title card (S56)

| Element | Spec |
|---|---|
| Ground | A blueprint-blue felt plate (#0F213B → #1B3A6B vignette) with real fibre texture. Generate one still, or photograph real felt. |
| Fold line | A **dashed line** in `title-ink` #DCE6F0, 3 px at 1080 width, dash 18 / gap 12, running diagonally from the top-left third to the bottom-right third, **with a small scissors-free crease shadow** (a 1-px darker line offset 2 px) so it reads as a real fold |
| Title | `FOLD HERE` in Fraunces small caps, centred on the fold line, rotated to match the fold's angle (about −18°), in #DCE6F0 at 92% |
| Episode | `EPISODE 01` in Recursive Mono, 40% of the title cap height, 90 px under the title, horizontal (not rotated) |
| Safe zone | All text between y = 300 and y = 1400 px, with the right 150 px clear (05 §4.5) |
| Animation | Fade up from black over 1.0 s; the dashed line *draws itself* along the fold in the first 0.6 s; hold 2.0 s; hard end |
| Sound | Series motif F–C–E–B♮ (`sound_and_voice.md` M8) |
