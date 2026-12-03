# FOLD HERE · EP01: UI spec (v3, script v08: Pleat 2 display, packaging, title)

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
| `title-ground` | #B8946A kraft (the box's inside flap) | Title card |
| `title-ink` | #2B2A33 print ink; stamp #A98538 | Title text, dashed fold line, episode stamp |

**Brand-safety check:** no colour pair, glyph, layout or wording here resembles a real AI product's interface (06 §7.4). There is no chat bubble, no sparkle icon, no gradient, no "assistant" wording and no avatar.

---

## 2. Type

| Role | Face (licence) | Size on the 1100 px artboard | Notes |
|---|---|---|---|
| Display text | **Recursive Mono, Casual axis = 1** (SIL OFL) | 96 px, line height 1.15, tracking 0 | Friendly, slightly hand-made; lowercase house style. Fallback: IBM Plex Mono Regular (OFL). |
| Units | Recursive Mono Casual | 96 px | `m²` is set as a real superscript glyph. There are no capitals anywhere in Pleat's copy. |
| Box wordmark "pleat 2" | Recursive Sans Casual, weight 700 | — | Debossed (inner shadow) on kraft, not printed |
| Box small print | Recursive Mono, weight 500 | **About 26 px cap-to-descender at 1080 delivery width** (52 px on the 2160 build). v1's 14 px at 2160 was 7 px delivered, which is illegible after IG compression. | Must be **legible when paused** on a phone after upload compression. At playback it reads only as "small print". The lid is held perfectly still for the whole of S31 (3.3 s), so pausing is easy. |
| Title (box flap) | **Recursive Sans Casual** weight 800, all caps, printed look | Cap height about 6% of frame height | See §6. The title is printed packaging, not a film title. |

**Copy rules (Pleat's voice):**
- At most 2 lines of at most 22 characters each.
- All lowercase.
- Sign-off is "neat :)".
- No exclamation marks except "done!" and "thank you!".
- Ration ":)" to **at most 7 per episode**, each on a refresh the plot needs (it is the menace device). The count is in §4.
- Pleat never warns, refuses, apologises or asks about feelings. It says less than you want to know, and only true things.

---

## 3. Motion signature

- **E-paper refresh** (every message change): `frame 1` the full window inverts (ink ground, paper text of the *old* message) → `frame 2` the window goes solid `ink` → `frame 3` blank `paper` → new text appears on frame 4. That is 3 frames, 0.125 s. Leave a 6% `ink-ghost` of the old message for 12 frames.
- **No typing and no timers.** Pleat is never typed to, and it never shows a "thinking" state or a clock. v1's typed request and its "thinking 10:52" counter were cut for tracing the reference (CRITIQUE B1).
- **Counter (S40, S44):** `room +11 m²` → `+12` → … The digits update in place with a 2-frame partial refresh and no flash.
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

## 4. Copy for every screen (timed to script v08)

Times are in seconds. Each lock point is the VO word the event lands on.

| Shot | In → out | Screen copy (line 1 / line 2) | Animation and lock points |
|---|---|---|---|
| S04 | 6.18 → 7.71 | `on it :)` / `oldest first` | Full refresh at 6.25, on "starts". The music-box song begins on the refresh. |
| S11 | 19.33 → 21.19 | `done! neat :)` / `free folds: 2 left` | Refresh at 19.40. Line 2 is the **meter plant**, so the S21 "0 of 3" is a payoff, not a rescue. |
| S15 | 27.80 → 29.23 | `tip :)` / `i fold toward my clip` | Refresh at 27.85, in the VO gap. **Rule plant 1.** It holds 1.0 s readable before the suck-out. |
| S21 a | 42.59 → 44.10 | `free folds: 0 of 3` | Refresh at 42.65 ("Free") |
| S21 b | 44.10 → 45.55 | `paused` / `squeeze for pleat+` | Refresh at 44.10. No ":)" here: the politeness is saved for "thank you". This is the only instruction Pleat gives for buying, and it matches the device (no buttons; squeezing the jaws is the only input). The VO paraphrases it as "Pleat suggests Plus. / You squeeze." |
| S24 | 49.23 → 51.08 | `thank you! neat :)` / `pleat+ · no limits` | Refresh on the S23 chime at 49.27. Line 2 arrives at 50.0 ("no limits"). |
| S29 | 57.54 → 59.04 | `tip :) if you unclip,` / `it all springs back` | Refresh at 57.59. **Rule plant 2**, comically after the fact. 21 and 19 characters. |
| S31 | 61.10 → 64.42 | Inner lid rim: `*pleat folds toward its clip. do not clip to people.` | Static, no refresh. The box is held still through the 1.6 s pause. |
| S40 | 85.19 → 87.21 | `room +11 m²` → `room +12 m²` | Partial refresh at 86.3 ("growing"). No ":)" (the script note now matches). |
| S44 | 94.87 → 97.29 | `room +14 m²` / `borrowed: next door :)` | Full refresh at 94.94. **The muted turn**, in Pleat's own literal, polite voice (22 characters). |
| S52 | 115.04 → 117.87 (off screen during the S52i insert, 116.44–117.04) | `tip :) if you unclip,` / `it all springs back` | Full refresh at 115.24, under your pulling fingers. It is readable for 1.2 s before the insert and is still up on the cut back. It repeats S29 word for word, and that repetition *is* the dilemma. |

**":)" count:** on it, done, tip (S15), thank you, tip (S29), borrowed, tip (S52) = 7. Over v1's 5, but each one is a refresh the plot needs. **Keep it to 7, and don't add more.**

**Readability check:**
- Every screen is up for at least 0.8 s, and its second line for at least 0.6 s.
- The two tips (S15 and S29) are the most important. Each is held at least 1.4 s, and S15 has no VO over it.
- Test at 30% playback size on a phone.

---

## 5. Packaging (S31; the box is not in the hook)

- **Box:** kraft card #B8946A with embossed fold lines in a cross. **There is no "NEW" sticker.** v1's 0.62 s cut on a NEW badge traced the reference (CRITIQUE B1.7). The box appears once, at 61.1 s, as the "put it back" image.
- **Lid:** debossed "pleat 2"; on the side panel, the Mendle mark and the tagline `less to do.` (not legible in EP01).
- **Inner rim small print:** `*pleat folds toward its clip. do not clip to people.` Build it as a texture on the plate at the size in §2. Its second sentence is the season's first "terms" joke, and EP05 pays it off.
- **Inside flap** (the title card): a dashed fold line printed across the kraft, the words `FOLD HERE` above it, and a rubber-stamped `episode 01` (§6).
- **Mendle mark:** a small square with its top-right corner folded down. Use it on the box and pressed into the wood, at most 4% of frame width. It is not used in EP01's UI screens.

---

## 6. Title card (S53): in-world, on the box flap

v1 used a dark ground with a diagonal line and "EPISODE 01", which mirrored the reference's title card (CRITIQUE B1.6). The v2 title is **a piece of the product's own packaging**, so it is ours and costs one still.

| Element | Spec |
|---|---|
| Plate | ECU of the Pleat box's inside flap: kraft card #B8946A, real fibre and a slight warp, lit by the warm bedside lamp. N0, not graded blue. Generate one still, or photograph real kraft card. |
| Fold line | A printed **dashed line** in ink #2B2A33, 4 px at 1080 width, dash 20 / gap 12, running **horizontally** across the flap at y ≈ 980. A faint real crease along it (a 1 px shadow) shows that someone has folded it before. |
| Title | `FOLD HERE` printed above the line in Recursive Sans Casual 800, ink #2B2A33 at 90% (slightly uneven ink, like flexo print), centred |
| Episode | A rubber stamp, `episode 01`, in Recursive Mono, mustard ink #A98538 at 85%, rotated −4°, below the line, with uneven stamp texture |
| Safe zone | All text between y = 300 and y = 1400 px, with the right 150 px clear |
| Animation | Hard cut in from black (no fade-in), so it reads as an object, not a film card. A 1% push over 3.0 s. **The flap folds itself along the dashed line in the last 12 frames** (AE 3D layer), then a hard end. |
| Sound | Series motif F–C–E–B♮ (`sound_and_voice.md` M10), plus a soft card crease on the fold |
