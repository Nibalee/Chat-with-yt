# FOLD HERE · EP01 "More Room": shot list (v3, follows script v08)

**What changed in v3 (final pass, after the re-review).** S01 cuts at 1.1 s (S01a/S01b). S20 cuts out to the room on "The word doesn't get out." (S20a/S20b). S52 is now the S26 grip-and-pull, not a press, with a 0.6 s Dot insert (S52i). Trims to S13, S17, S20 and S39, plus the shorter "So you pull Pleat off.", bring the runtime to 2:01.2. See `REVISION_NOTES.md`, "Final pass (post re-review)".

**What changed in v2.** Rewritten after `CRITIQUE.md`; the item-by-item map is in `REVISION_NOTES.md`.
- The structure no longer follows the reference's beat order. §5 is a beat-by-beat "distance from reference" table.
- Shot count, average shot length and UI share are **outcomes of this story**, not targets copied from the reference.

**Numbers**
- **Script:** `script.txt` v08: 287 words; VO runs 0:00.00–1:54.67.
- **Runtime:** 2:01.2, which is 2,908 frames at 24 fps, 1080x1920.
- **Shots:** 54 picture shots (S01 and S20 are each split in two; S52 is interrupted by a 0.6 s insert that reuses the S46 plate), 56 picture segments in all, one dip to black, and an in-world title.
- **Pace:** ASL 2.10 s over the 117.87 s of picture before the dip, set by the story. Act 1 is brisk (1.9 s ASL). The duvet act alternates inside and outside. Act 4 slows to let the warm/blue images sit.
- **Timecodes:** seconds from frame 0, taken from the scratch-VO timing in `sound_and_voice.md` §1. **Re-conform every in-point to the final VO waveform.**

## 0. How to use this list

**Tool codes**

| Code | Use for | Workflow |
|---|---|---|
| **K** | Character acting, faces, hands, slow camera moves | Kling 3.0 (Pro plan), image-to-video with start frame (and end frame where noted) plus Elements = the golden-set refs |
| **O** | Cloth and fold physics only | Gemini Omni 1.2 Flash (Gemini API), first frame plus reference images |
| **S** | Near-static shots | A still keyframe with a 2.5D push or parallax (Resolve Fusion / AE). Zero drift. |
| **C** | UI, the box, and comp-primary physics | Composited. S34 page turn, S43 ripple, S47 mesh pinch, S50 two-plate dolly zoom. UI per `ui_spec.md`. |

**Bake-off (go/no-go before any production spend; master playbook R1)**
- Test shots: S16 (body inside a folding duvet), S09 (fitted sheet), S02 (hands), S52 (fingers gripping and pulling the peg), on both K and O.
- **Pass/fail items for O:**
  1. **Native 9:16 output.** A 16:9 crop gives 608 px width, so it fails.
  2. First/last-frame conditioning works.
  3. S16 has no body-through-cloth intersection in at least 2 of 10 takes.
- If O fails any item, the **O shots move to K** with start/end frames, using the fallbacks listed per card.

**Prompt assembly**
- **Keyframe** = `[FH_STYLE_v2]` + `[FH_SLATS]` (wides and radio-wall shots only) + the locked descriptors of everyone in frame (`[YOU]`, `[DOT]`, `[PLEAT]`) + the shot specifics.
- **Motion** = the motion line + `[FH_MOTION_v1]`.
- **Negative** = `[FH_NEG_v1]` + extras.
- Blocks and descriptors are verbatim in `../SERIES_BIBLE.md` §4–5.6. FH_STYLE_v2 has **no grain**; grain is added once, in the grade.

**References** (golden-set masters only, never generated frames):

| Ref | What it is |
|---|---|
| `REF_YOU_sheet_v01` / `REF_YOU_face_v01` / `REF_YOU_hands_v01` | You: turnaround, head sheet, hand sheet |
| `REF_DOT_sheet_v01` | Dot turnaround |
| `REF_PLEAT_sheet_v02` | Pleat prop sheet (no thumb wheel) |
| `REF_BOX_v02` | The Pleat box |
| `SET_bedsit_plan_v02` | Top-down floor plan: 2.1 x 4 m, bed alcove at the back, radio wall left, radiator right |
| `SET_bedsit_wide_v02` | Master wide of the bedsit |
| `SET_radiowall_v01` | The shared wall |
| `SET_bed_v02` | The bed in its alcove |
| `SET_chair_v01` | The clothes chair and pile |
| `SET_hallway_v02` | The hallway, made of your flat |
| `SET_dotflat_v02` | Dot's flat, normal width, with her chair |
| `STYLE_frame_v02` | The approved style frame |

**Colour states** (bible §5.4)
- **N0:** normal.
- **B1:** first fold.
- **B2:** blueprint.
- **B3:** inside the fold.
- **W:** Dot's warm room.
- Generate in N0 and grade the state. UI is always N0.

**Flags:** ★ = hero · ⚠H = hands risk · ⚠P = physics risk. Every flagged shot has a **Fallback**.

**Types** (for the budget): WIDE, FACE, MACRO, HANDS, PHYS, UI.

---

## 1. Overview

| # | In | Dur | Size | Type | Subject / action | VO over it | On-screen UI | Colour | SFX / music | Tool | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S01a | 0:00.00 | 1.10 | WS | WIDE | **Frame 0 is the gag:** a laundry mountain on a bentwood chair, taller than you; you beside it holding a tiny wooden peg; one sock slides off and **lands at 1.1 s: cut on the landing** | "Pleat 2 is out today…" | — | N0 | VO frame 0; Dot's radio murmur through the left wall; sock flop | K | |
| S01b | 0:01.10 | 1.54 | ECU | MACRO | The tiny peg in your hand: a **crop of the S01a plate** (no new generation), so "fold anything" lands on the peg | "…and it can fold anything." | — | N0 | — | S (crop of S01a) | |
| S02 | 0:02.64 | 1.76 | MS | HANDS | On tiptoe, you clip Pleat to a sleeve at the summit | "You clip it to the chair." | — | N0 | Peg clack (house click) | K | ⚠H |
| S03 | 0:04.40 | 1.78 | CU | FACE | Push in on your deadpan face, the pile behind | "You know the chair." | — | N0 | Room tone | K | |
| S04 | 0:06.18 | 1.53 | ECU | UI | Pleat on the summit | "It starts at the bottom." | "on it :)" / "oldest first" | N0 | Refresh tick; **Pleat's music-box song starts** | C | |
| S05 | 0:07.71 | 2.79 | MS | PHYS | A felt Christmas jumper (snowflake yoke, one reindeer) wriggles out of the bottom of the pile and folds itself; you soft in the background, eating dry cereal from the box, one slow blink at 9.9 | "The bottom is from two Christmases ago." | — | N0 | Song; wool wriggle; crunch | O | ⚠P |
| S06 | 0:10.50 | 1.72 | WS | PHYS | The whole pile shifts and rises | "Then the whole pile moves." | — | N0 | Song stops mid-phrase; reed-organ bed enters | O | ⚠P |
| S07 | 0:12.22 | 0.92 | ECU | MACRO | Two jumper sleeves cross | "Sleeves cross." | — | N0 | Wool brush | O | |
| S08 | 0:13.14 | 1.22 | ECU | MACRO | Two socks roll into a pair and tuck | "Socks pair off." | — | N0 | Knit pat | O | |
| S09 | 0:14.36 | 2.72 | MS | PHYS | The fitted sheet: corners pull in one at a time with a snag on the elastic, then it folds to a square and lands on the stack with a soft slap | "The fitted sheet folds into a perfect square." | — | N0 | Elastic snag, two folds, slap; felt-piano B♮ | O | ★ ⚠P |
| S10 | 0:17.08 | 2.25 | CU | FACE | You, hand stopped inside the cereal box | "Nobody has ever done that." | — | N0 | 0.8 s beat | K | |
| S11 | 0:19.33 | 1.86 | ECU | UI | Pleat on top of the neat stack; a mustard-yellow sock soft in the foreground | "One sock is left over." | "done! neat :)" / "free folds: 2 left" | N0 | 4-note "done" jingle | C | |
| S12 | 0:21.19 | 1.72 | CU | FACE | You hold the yellow sock up by its toe; your eyes slide left, to the wall | "It isn't yours." | — | N0 | Radio a touch louder | K | |
| S13 | 0:22.91 | 3.40 | WS | WIDE | **The radio wall:** rose-sprig felt, the sampler (a house), the stacked chair against it, **a thin seam of warm lamplight at the skirting** (Dot's #E9B46A); slats; 2% push | "Through the wall, Dot's radio is on. / It has been since 1982." | — | N0 + warm seam | Radio, low-passed through the wall | S | |
| S14 | 0:26.31 | 1.49 | MS | HANDS | In bed in the alcove, duvet to your chin, you clip Pleat to the duvet corner | "You clip Pleat to the duvet, just to see." | — | N0 | Muffled clack | K | ⚠H |
| S15 | 0:27.80 | 1.43 | ECU | UI | Pleat on the duvet corner | — (VO gap) | **"tip :)" / "i fold toward my clip"** (plant 1) | N0 | Refresh; **suck-out** at 28.8 | C | ★ plant |
| S16 | 0:29.23 | 1.97 | WS | PHYS | The duvet folds over you lengthwise toward the clipped corner; only the top of your black bob shows at the open edge | "The duvet folds in half." | — | N0 | **Crease hit #1** | O | ★ ⚠P (bake-off) |
| S17 | 0:31.20 | 3.04 | WS (locked) | PHYS | It folds again into a fat quilted square; your slipper-sock pokes out and is pulled in | "With you inside. / Then in half again." | — | N0 → **B3** ramp 32.6–34.2 | Crease hit #2; "pressed" layer | O | ⚠P |
| S18 | 0:34.24 | 2.19 | ECU | MACRO | Inside: your felt palm flat against the quilting; Pleat's LED a pinprick through the weave | "It's dark. / It's warm." | — | **B3** | Pressed layer, breath | K | |
| S19 | 0:36.43 | 2.52 | WS | WIDE | **Hard cut out:** the warm bedsit; on the bed a pillow-sized quilted bundle, blueprint-blue light in its seams, Pleat on top | "It's the size of a pillow." | — | N0 + blue seams | Room tone returns, radio | S (+ comp glow) | ★ H5 hook frame |
| S20a | 0:38.95 | 1.32 | ECU | FACE | Inside: your fringe and one heavy lid, quilting pressed close | "You say stop." | — | **B3** | **VO muffle starts**; drone only | K | |
| S20b | 0:40.27 | 2.32 | WS | WIDE | **Hard cut out on "The word":** the whole bedsit from the door (front-right); the bundle small on the bed in the alcove, blue in its seams; the radio wall at left with its warm seam. The muffled line plays over a room that can't hear it. | "The word doesn't get out." | — | N0 + blue seams | **VO muffle completes**; room tone; Dot's radio murmur | S (+ comp glow) | |
| S21 | 0:42.59 | 2.96 | ECU | UI | Pleat on the bundle, plate in N0 | "Free folds: none left. / It doesn't open." | "free folds: 0 of 3" → "paused" / "squeeze for pleat+" | N0 | Two refresh ticks | C | |
| S22 | 0:45.55 | 2.52 | WS | WIDE | **Back to the S20b frame (same plate):** the bundle perfectly still; the LED blinks patiently | "It waits. / Pleat suggests Plus." | — | N0 + blue seams | Radio (Dot oblivious); LED tick | S (S20b plate + LED comp) | |
| S23 | 0:48.07 | 1.16 | ECU | MACRO | The peg's **jaws** are squeezed together from beneath the cloth (you squeeze from inside; Pleat has no button); the LED blinks twice | "You squeeze." | — | N0 | Spring creak; 2-note "paid" chime | K | |
| S24 | 0:49.23 | 1.85 | ECU | UI | Pleat | "Pleat Plus has no limits." | "thank you! neat :)" / "pleat+ · no limits" | N0 | Refresh | C | |
| S25 | 0:51.08 | 1.61 | WS | PHYS | The bundle folds again, down to the size of a loaf; the seams glow brighter | "It starts folding again." | — | N0 + bright seams | **Crease hit #3** | O | ⚠P |
| S26 | 0:52.69 | 1.95 | ECU | PHYS | A bulge of felt fingers under the cotton **closes round the peg and pulls**; it pops off and drops out of frame. **This grip-and-pull is the unclip gesture S52 repeats.** | "So you pull Pleat off." | — | N0 | Cloth strain; spring snap | K | ⚠P |
| S27 | 0:54.64 | 1.85 | WS | PHYS | **"FWAP":** the bundle bursts flat at once and flings you off the bed; the seams' blue vanishes in **one frame**; the duvet keeps crisp creases | "Everything springs back at once." | — | N0 | **Snap-back** sheet-crack | O | ★ ⚠P |
| S28 | 0:56.49 | 1.05 | MS | PHYS | You land on the floor in a heap, gown over your head; Pleat clatters beside you | "Including you." | — | N0 | Thump; wooden clatter; **Dot's radio murmur holds under the line** (her loop stays open) | K | ⚠P |
| S29 | 0:57.54 | 1.50 | ECU | UI | Pleat on the floorboards, display up | (gap, then the start of the next line) | **"tip :) if you unclip," / "it all springs back"** (plant 2) | N0 | Refresh | C | ★ plant |
| S30 | 0:59.04 | 2.06 | WS (top-down) | WIDE | You lie across the room's width, arms out; **left knuckles flat on the radio wall by the warm seam, right knuckles on the radiator** | "On the floor, your fingertips touch both walls." | — | N0 | Radio close to your ear | S | ★ wish |
| S31 | 1:01.10 | 3.32 | ECU | UI | The open Pleat box on the floor: the inner lid rim small print, legible when paused; held through the 1.6 s pause | "Put it back in the box." + 1.6 s | Lid small print (`ui_spec.md` §5) | N0 | Pad only | C (box plate) | |
| S32 | 1:04.42 | 2.25 | CU | FACE | On the floor, your eyes slide from the box to Pleat; a slow blink | "You've paid for a month." | — | N0 | Dry | K | |
| S33 | 1:06.67 | 2.58 | MS | HANDS | You pinch a fold of felt wallpaper beside the sampler on the radio wall and clip Pleat to it | "You clip it to the radio wall." | — | N0 | Clack, drier | K | ⚠H |
| S34 | 1:09.25 | 2.37 | WS | PHYS | **Silent:** the wallpaper panel peels back like a page, away from you; Pleat rides its edge | "The wall folds back like a page." | — | N0 → **B1** over 2 s | **No SFX** (withheld) | **C** (AE page turn) | ★ |
| S35 | 1:11.62 | 2.05 | MS | WIDE | Behind it, more of the same wallpaper; the folded flap, with Pleat, a little further off | "Behind it, there's more wall." | — | B1 | Dry | S | |
| S36 | 1:13.67 | 2.42 | WS | PHYS | The wall concertinas back again and again; a narrow hallway opens; Pleat's LED rides the far folded edge | "Then more. / Then a hallway." | — | B1 → **B2** | Three soft crease hits; "room growing" layer | O (fallback 2.5D + AE) | ★ ⚠P |
| S37 | 1:16.09 | 2.07 | MS | HANDS | At the hallway mouth you find a Bakelite light switch and flick it; a bare bulb lights | "You've never had a hallway." | — | B2 | Switch; bulb hum | K | ⚠H |
| S38 | 1:18.16 | 2.92 | WS | WIDE | The clothes chair with its neat stacks, alone in the hallway under the bulb. The hallway is made of your flat: the lino's scorch mark repeats every metre, the damp bloom repeats along the ceiling, the sprigs stretched like knitwear pulled wide. | "The chair gets a room of its own." | — | B2 | Bulb hum | S | |
| S39 | 1:21.08 | 4.11 | WS (top-down) | WIDE | Overhead, rhyming with S30: you lie down into frame and stretch out, touching nothing; gown belted and narrow; a tiny closed-mouth smile; the LED tiny at the top of frame | "You lie down. / You stretch out both arms. / You touch nothing." | — | B2 | **Wonder peak:** no room tone, pad and glass only | K | ★ |
| S40 | 1:25.19 | 2.02 | ECU | UI | Pleat on the far folded edge (long lens) | "The hallway is still growing." | "room +11 m²" → "+12" | N0 | Partial refreshes, far | C | |
| S41 | 1:27.21 | 3.02 | WS (long lens) | WIDE | POV from the floor: the far end recedes and the amber LED shrinks | "Pleat is a long way off now." | — | B2 | Reverb tail lengthening | S (2.5D, comp) | |
| S42 | 1:30.23 | 2.02 | CU | FACE | Your face side-on on the lino; your eyes slide toward the far end | "Then Dot's radio gets louder." | — | B2 | **Radio swells in the hallway's reverb** (kept small) | K | |
| S43 | 1:32.25 | 2.62 | WS | PHYS | The far wall ripples like a sheet on a line; **warm lamplight bleeds through its seams** | "It's coming from your hallway." | — | B2 + warm seams | Flutter; radio | **C** (displacement + light) | |
| S44 | 1:34.87 | 2.42 | ECU | UI | Pleat on the far wall (long lens) | "Every fold goes toward the clip." | "room +14 m²" / **"borrowed: next door :)"** | N0 | Refresh | C | ★ muted turn |
| S45 | 1:37.29 | 2.32 | WS (long lens) | WIDE | The far wall, felt stretched thin and backlit warm: the shadow of an armchair and a small figure in rollers, Pleat's LED right beside the shadow's head | "The far wall is thin now." | — | B2 + W backlight | Radio, close behind the felt | S + C (silhouette layer) | ★ |
| S46 | 1:39.61 | 3.18 | MS | FACE | **Dot's side (W):** Dot asleep in her armchair; the wall pressed against the chair back; Pleat's jaws a bulge in her wallpaper behind the headrest, the LED glowing through; **both feet in the lower third: one yellow sock (left), one brown slipper (right)**; radio on her lap | "Behind it, Dot is asleep in her chair." | — | **W** | Radio clear and dry, her clock ticks, soft snore | K | ★ |
| S47 | 1:42.79 | 3.09 | WS | PHYS | Dot's room (normal-width plate), AE mesh pinch: her walls draw in toward the chair; the china dogs shuffle; blue creeps along the creases into her warm room | "Her flat is the width of her armchair." | — | W + B2 creeping in | Wall creak, china rattle | **C** (mesh pinch) | ★ |
| S48 | 1:45.88 | 2.75 | CU | FACE | Dot asleep, mouth slightly open; a thin blue line of crease-light crosses her cheek | "She won't even say stop." | — | W + blue line | **Suck-out** at the end | K | |
| S49 | 1:48.63 | 0.96 | WS | WIDE | You scramble up and run away from camera toward the LED | "You run." | — | B2 | Slipper thumps | K | ⚠P |
| S50 | 1:49.59 | 3.12 | WS | PHYS | **Dolly zoom:** behind you as you run, the far end stretches away | "The hallway you wanted is in the way." | — | B2 deepening | Riser starts | **C** (AE two-plate) | ★ |
| S51 | 1:52.71 | 2.33 | MS | HANDS | You arrive, breathless, at the far wall; your hand lands on Pleat on the creased wallpaper | "You put your hand on Pleat." | — | B2 | Breath (no voice) | K | ⚠H |
| S52 | 1:55.04 | 1.40 | ECU | HANDS | Your felt fingers **close round the peg exactly as in S26 and start to pull**; the creased wallpaper stretches a few mm toward you; **the jaws hold**; the display refreshes at 1:55.24 | — (no VO) | **"tip :) if you unclip," / "it all springs back"** | B2 (UI N0) | Cloth strain; riser climbs | K + C | ⚠H |
| S52i | 1:56.44 | 0.60 | MS | FACE | **Insert, the S46 plate (W):** the bulge behind Dot's headrest **jerks toward the wall with your pull**, and her sleeping head **nods with it** | — | — | **W** | Her clock tick; a wallpaper creak | K (i2v from the S46 keyframe) | |
| S52 (back) | 1:57.04 | 0.83 | ECU | HANDS | Back on your hand, still pulling; the tip still up | — | (tip held) | B2 (UI N0) | Riser peaks; **fade 117.54–117.87** | (S52 take) | |
| — | 1:57.87 | 0.29 | — | — | Black | — | — | — | Silence | — | |
| S53 | 1:58.16 | 3.00 | ECU | title | In-world title: the kraft flap of the Pleat box, a dashed line printed "FOLD HERE", stamped "episode 01" | — | Title | N0 | Series motif F–C–E–B♮ | C | |

**Shot-type mix** (54 picture shots plus the S52i insert):

| Type | Count | Shots |
|---|---|---|
| WIDE | 12 | S01a, S13, S19, S20b, S22 (S20b plate), S30, S35, S38, S39, S41, S45, S49 |
| FACE | 9 | S03, S10, S12, S20a, S32, S42, S46, S48, S52i (insert from the S46 keyframe) |
| MACRO | 5 | S01b (crop of S01a), S07, S08, S18, S23 |
| HANDS | 6 | S02, S14, S33, S37, S51, S52 |
| PHYS | 14 | S05, S06, S09, S16, S17, S25, S26, S27, S28, S34 (C), S36, S43 (C), S47 (C), S50 (C) |
| UI | 9 | S04, S11, S15, S21, S24, S29, S31, S40, S44 |

- **UI beats carry the plot muted in every act:** Act 1 S11; Act 2 S15, S21, S24, S29; Act 3 none (picture carries it); Act 4 S40, S44, S52.
- **Hands shots fall from 9 to 6.** The squeeze and the unclip happen under the cloth (S23, S26), and the ROOM thumb wheel is gone from the device.

---

## 2. Prompt cards

**Card format**
- **KF:** keyframe specifics, appended after the style block and descriptors.
- **MO:** the motion prompt.
- **NEG:** extras.
- **REF:** references.
- **FB:** the fallback.

No text appears in any generated frame. Displays are a blank grey-white window, and all copy is composited.

### Act 1: The chair (0:00–0:26.3)

**S01a · WS · WIDE · K** (S01b is a crop of this take)
- KF: a bentwood chair buried under a mountain of laundry taller than `[YOU]`, who stands beside it, holding a small pale wooden clothes peg `[PLEAT]` in one hand, looking up at the pile, deadpan. The clothes are mustard, oatmeal, navy and dusty rose; a fitted sheet is visible; a sock hangs off a ledge. Night bedsit, a warm bedside lamp, the radio wall at frame left. 28 mm, eye level, the pile filling the top two thirds; her face between y = 900 and y = 1350 (safe zone).
- MO: the hanging sock slides off and lands on the floor at 1.1 s; she doesn't move.
- NEG: clothes morphing, pile changing shape.
- REF: `SET_chair_v01`, `REF_YOU_sheet_v01`, `REF_PLEAT_sheet_v02`.
- FB: a still, with the sock as a 2D cut-out drop.
- **Cut at 1.1 s, on the sock landing.** Render the keyframe at 2x (2160x3840) so the S01b crop holds detail.

**S01b · ECU · MACRO · S (crop of S01a)**
- A 4x crop of the S01a take on the peg in her hand (frames after 1.1 s), with a 2% push. No new generation. "Fold anything" lands on the peg.
- QC: the peg reads as wood and a two-line display window at phone size; if the crop is soft, generate a 1 s K insert from a cropped keyframe instead.

**S02 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` on tiptoe at the pile, holding `[PLEAT]` open between thumb and two fingers near a mustard sleeve at the summit.
- KF end: the peg clamped on the sleeve, her hand leaving.
- MO: she clips the peg onto the sleeve and lowers her heels; small deliberate puppet moves.
- NEG: extra fingers, the peg changing shape.
- REF: `REF_YOU_hands_v01`, `REF_PLEAT_sheet_v02`.
- FB: keep only the last 0.8 s (the clamp), with the clack on the cut; or the end frame plus her hand withdrawing.

**S03 · CU · FACE · K**
- KF: `[YOU]` close-up, three-quarter, heavy lids, flat mouth, looking up at the pile out of frame; laundry textures soft behind.
- MO: 3% push in; she does not blink.
- REF: `REF_YOU_face_v01`.

**S04 · ECU · UI · C**
- Plate P1: macro of `[PLEAT]` clipped to a sleeve at the top of a laundry pile, window square to camera, LED lit.
- Comp per `ui_spec.md` §4.

**S05 · MS · PHYS · O · ⚠P**
- KF: the base of the laundry pile on the chair seat: a felt Christmas jumper with a snowflake yoke and one embroidered reindeer half out from under the heap. `[YOU]` soft in the background, sitting on the bed eating dry cereal from a plain checked box.
- MO: the jumper wriggles free of the pile, lays itself flat, and folds its sleeves in, then folds in half. In the background she chews and blinks slowly once.
- NEG: jumper changing pattern, readable text.
- REF: `SET_chair_v01`, `REF_YOU_sheet_v01`.
- FB: K with an end frame of the folded jumper; or a two-still "pop" cut (under the pile, then folded) with a wool-flop sound.

**S06 · WS · PHYS · O · ⚠P**
- KF: as S01a framing, with `[YOU]` gone.
- MO: the whole laundry pile shifts at once and rises a few centimetres, as if something underneath took a breath; heavy, slow, real cloth; the chair stays still.
- FB: a 2D mesh-warp "breath" on the still.

**S07 / S08 · ECU · MACRO · O**
- S07: two knitted mustard sleeves lie side by side; MO: they rise and cross at the wrists, like folded arms, and settle.
- S08: two grey socks apart on a flannel shirt; MO: they roll together, one cuff turns over the other, and they tuck into a pair.
- NEG: count changes.
- FB (both): reverse an un-crossing or un-rolling take.

**S09 · MS · PHYS · O · ★ ⚠P**
- KF start: a white small-check fitted sheet lifting off the pile, its elastic corners hanging, neat stacks below.
- KF end: the sheet as a crisp square on top of a stack.
- MO: the sheet rises by itself; its four elastic corners pull in one at a time, the third one snagging on the elastic for a beat; it folds in half, then in half again, and lands on the stack with a soft slap. Real cotton weight, edges with visible elastic.
- NEG: weightless cloth, paper look, extra corners.
- REF: `SET_chair_v01`, `STYLE_frame_v02`.
- Takes: 15–20.
- FB 1: generate a square unfolding and dropping, and play it reversed (preferred).
- FB 2: a reaction-led edit (S10 extended); the VO carries it.

**S10 · CU · FACE · K**
- KF: `[YOU]` close-up, hand stopped inside the cereal box at chin height, lids raised 20%, looking off-screen at the stack.
- MO: absolutely still, then one slow blink at 1.4 s.
- REF: `REF_YOU_face_v01`.

**S11 · ECU · UI · C**
- Plate P2: `[PLEAT]` lying on top of a neat folded stack, window square to camera, a mustard-yellow wool sock out of focus in the foreground (about 40% of frame width).
- Comp: the display copy.
- *The sock is #E0B43C and must match Dot's.*

**S12 · CU · FACE · K**
- KF: `[YOU]` holding the yellow sock up by its toe between finger and thumb.
- MO: the sock sways once; at 0.9 s her eyes slide to frame left (the radio wall) and stay there.
- REF: `REF_YOU_face_v01`, `REF_YOU_hands_v01`.
- FB: a static hold.

**S13 · WS · WIDE · S**
- KF: `[FH_SLATS]`. The left wall of a narrow bedsit, square to camera: dusty-rose wool-felt wallpaper with small embroidered rose sprigs; a small framed embroidered sampler of a house; the bentwood chair, now holding neat folded stacks, against it; a damp bloom in the top corner. **At the skirting, the felt has lifted a few millimetres, and a thin seam of warm amber lamplight (#E9B46A) glows through from the other side.** 28 mm.
- MO: 2% push.
- NEG: readable sampler text.
- REF: `SET_radiowall_v01`, `SET_bedsit_plan_v02`.

### Act 2: The duvet (0:26.3–1:06.7)

**S14 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` lying in a single bed in a narrow alcove under a small-check duvet pulled to her chin, one hand out, holding `[PLEAT]`.
- KF end: the peg clipped to the duvet corner by her shoulder, her hand back under.
- MO: she clips it and slides her hand back under the cover.
- REF: `REF_YOU_face_v01`, `REF_YOU_hands_v01`, `SET_bed_v02`.
- FB: start with the peg already clipped and only the hand withdrawing.

**S15 · ECU · UI · C**
- Plate P3: `[PLEAT]` on the corner of a quilted small-check duvet, bedside-lamp warmth.

**S16 · WS · PHYS · O · ★ ⚠P (bake-off shot)**
- KF: three-quarter overhead of `[YOU]` in bed under the duvet, only her black bob showing, `[PLEAT]` on the far corner.
- MO: the duvet folds over her lengthwise toward the clipped corner in one smooth, heavy motion; only the top of her black bob stays visible at the open edge; it settles.
- NEG: body passing through cloth, a second person, limbs through the duvet.
- REF: `SET_bed_v02`, `REF_YOU_sheet_v01`.
- FB 1: reverse an unfold.
- FB 2: AE CC Page Turn on a still of the duvet with quilting texture, a bob cut-out at the edge, and the crease hit.

**S17 · WS (locked) · PHYS · O · ⚠P**
- KF: the folded duvet on the bed, a grey slipper-sock foot out of the open end.
- MO: it folds in half again into a fat quilted square; the foot is drawn inside; stillness.
- FB: two stills (half, quarter) with a cloth-flap comp; the ramp to B3 sells it.

**S18 · ECU · MACRO · K**
- KF: an extreme close-up of a felt palm pressed flat against the inside of quilted cotton, the weave very close, a tiny amber light glowing through the fabric beside the fingers. Generate neutral; graded B3.
- MO: the palm presses a few millimetres; the light glows steadily.
- FB: a still with a 2% push.

**S19 · WS · WIDE · S (+ comp) · ★**
- KF: the warm lamp-lit bedsit; on the bed, a small quilted bundle the size of a pillow, tightly folded, the small-check pattern visible, `[PLEAT]` clipped on top; the radio wall at left with its warm seam.
- MO: (still) 1% push.
- Comp: a soft blueprint-blue glow (#5E82AD at 40%) along the bundle's seams, the only blue in a warm frame. This is the **H5 hook frame** and the first view of folded space from outside.

**S20a · ECU · FACE · K**
- KF: an extreme close-up of `[YOU]`'s black fringe and one heavy-lidded bead eye, quilted cotton pressing in close on three sides. Generate neutral; graded B3.
- MO: a very slow 3% push; the quilting presses in a few millimetres.
- NEG: open mouth, extra eyes.
- REF: `REF_YOU_face_v01`.
- FB: a still plus a 2.5D push. At 1.3 s it needs no blink.

**S20b · WS · WIDE · S (+ comp) (S22 reuses this plate)**
- KF: `[FH_SLATS]`. The whole bedsit from the doorway, front-right, 24 mm: the bed in its alcove at the back with a small quilted bundle on it, `[PLEAT]` on top; the radio wall at frame left with its sampler and the warm seam at the skirting; the neat chair; the radiator at right. Nobody visible.
- MO: (still) locked off. No push: the room is indifferent.
- Comp: the bundle's blue seam glow (as S19, smaller). The muffled "The word doesn't get out." plays over this frame. Cutting out, instead of holding on your face, is the self-enacting idea made visible.

**S21 · ECU · UI · C**
- Plate P3b: `[PLEAT]` on the bundle, plate exposed normally.

**S22 · WS · WIDE · S (+ LED comp)**
- Plate: **the S20b plate**, unchanged. Returning to the identical frame after the UI insert is the joke: nothing in the room has moved.
- Comp: the LED blinking at 0.5 Hz plus the seam glow.

**S23 · ECU · MACRO · K**
- KF: macro of `[PLEAT]` clipped to the top of the quilted bundle.
- MO: the peg's jaws are squeezed together from underneath, so the cloth bulges up and the spring compresses as if squeezed from inside; the LED blinks twice. (Pleat has no button. Squeezing the jaws is its only input, and the VO says only "You squeeze.")
- FB: animate the spring compress in comp on the still (2 layers).

**S24 · ECU · UI · C** — plate P3b.

**S25 · WS · PHYS · O · ⚠P**
- KF: the pillow-sized bundle on the bed (as S19).
- MO: it folds in half once more, down to the size of a loaf of bread; heavy cloth; it settles.
- FB: a two-still cut on the crease hit; the seam glow brightens in comp.

**S26 · ECU · PHYS · K · ⚠P**
- KF start: macro of `[PLEAT]` on the small bundle.
- KF end: the bundle without the peg.
- MO: the shape of fingers pushes up under the cotton, closes round the peg, and pulls, twice; the peg pops off and drops out of the bottom of frame. **This grip-and-pull is the unclip gesture. S52 must match it.**
- FB: the peg pops off by itself (2D animation) with a cloth-strain SFX.

**S27 · WS · PHYS · O · ★ ⚠P**
- KF end: `[YOU]` mid-air beside the bed, the duvet flat open behind her with crisp cross-shaped crease lines.
- MO: the small quilted bundle bursts open flat all at once, and the figure inside is thrown off the bed toward the floor. (Use the end frame; the first 6 frames can blur.)
- FB: 4 frames of the bundle with a white flash-frame of cloth, then a hard cut to S28. The 1-frame grade exit plus the "fwap" sell it.

**S28 · MS · PHYS · K · ⚠P**
- KF end: `[YOU]` in a heap on the floorboards, the red gown over her head, `[PLEAT]` beside her.
- MO: she lands and settles, and the gown flops down; the peg skids to a stop.
- FB: the end frame with a gown-settle mesh warp plus a thump.

**S29 · ECU · UI · C**
- Plate P4: `[PLEAT]` lying on worn floorboards, display up, a fold of red gown at the frame edge.

**S30 · WS top-down · WIDE · S · ★**
- KF: directly overhead in a very narrow room: `[YOU]` lying on her back on the floorboards across the room's width, arms stretched out to both sides; her left knuckles pressed flat against the rose-sprig radio wall, where a thin seam of warm light glows at the skirting; her right knuckles against a painted radiator; the bed's corner at the top of frame; `[PLEAT]` by her right hand. Gown belted and narrow. 24 mm.
- MO: (still) 1% push.
- NEG: space around her hands.
- REF: `SET_bedsit_plan_v02`, `REF_YOU_sheet_v01`.

**S31 · ECU · UI · C**
- Plate P5: the open kraft box on the floor, lid propped open, grey tissue, the inner lid rim facing camera.
- Comp: the small print per `ui_spec.md` §5. Hold the lid perfectly still for the whole shot (pause-bait).

**S32 · CU · FACE · K**
- KF: `[YOU]` lying on the floor, head turned toward camera-right, looking at the box.
- MO: her eyes slide from the box to something near her hand (Pleat), then one slow blink.
- REF: `REF_YOU_face_v01`.

### Act 3: More room (1:06.7–1:25.2)

**S33 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` at the radio wall beside the sampler, pinching a fold of the felt wallpaper out from the wall, `[PLEAT]` in her other hand.
- KF end: the peg clamped on the pinched fold.
- MO: she clips the peg onto the pinched wallpaper and lets go; the wallpaper behaves like cloth.
- NEG: rigid plaster, cracks.
- REF: `SET_radiowall_v01`, `REF_YOU_hands_v01`.
- FB: the end frame with her hand leaving.

**S34 · WS · PHYS · C (primary) · ★**
- Plate: the radio wall square to camera with the peg on the wallpaper.
- Comp: AE CC Page Turn (or a Fusion page curl) peels the panel back away from camera. The back face is plain oatmeal felt; add a hand-painted shadow sweep; Pleat is tracked to the turning edge.
- Optional O take for texture only.
- *This is now comp-primary per M9. Budget 1 h.*

**S35 · MS · WIDE · S**
- KF: more of the same rose-sprig felt wallpaper where the wall was, the folded flap standing at the edge with `[PLEAT]` on it, a little further back; `[YOU]` leaning in from frame left. 50 mm.

**S36 · WS · PHYS · O · ★ ⚠P**
- KF end (`SET_hallway_v02`): a narrow hallway opening in the bedsit's left wall: rose-sprig felt walls, mustard-and-cream patterned lino running away, a bare bulb socket, concertina pleats of wall on both sides of the opening, and a small amber light on the far folded edge.
- MO: the wall folds back on itself again and again, like an accordion, revealing a hallway behind; heavy fabric; it settles.
- FB: a 2.5D push into the hallway still with 3 AE fold flaps on the edges.

**S37 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` at the hallway mouth, hand on a cream Bakelite switch.
- KF end: the bulb lit.
- MO: she flicks the switch down; the bare bulb comes on.
- FB: a switch insert (no hand) cut to a bulb insert, 1 s each.

**S38 · WS · WIDE · S**
- KF: the bentwood chair holding neat folded stacks, standing alone in the middle of a narrow hallway under a bare bulb. The hallway is visibly built from the bedsit: the same scorch mark on the mustard lino repeating every metre, the same damp bloom repeating along the ceiling line, and the rose sprigs on the felt walls slightly stretched, like knitwear pulled wide. 35 mm.
- NEG: doors, windows, empty liminal corridor, fluorescent light, yellow office carpet.

**S39 · WS top-down · WIDE · K · ★ (cover candidate B)**
- KF start: overhead, an empty strip of mustard lino between two far-apart rose-sprig walls.
- KF end: `[YOU]` lying on her back in the middle, arms and legs stretched out wide, the gown belted and narrow (not spread), a tiny closed-mouth smile, eyes open, the walls far from her fingertips; faint pale crease lines across the floor; a tiny amber light at the top of frame.
- MO: she lowers herself into frame on her back and stretches out her arms and legs; then stillness.
- NEG: walls near her hands, dark pooled fabric around her.
- REF: `SET_hallway_v02`, `REF_YOU_sheet_v01`.
- FB: the end-frame still with a 1% push.

### Act 4: The bill (1:25.2–2:01.2)

**S40 · ECU · UI · C**
- Plate P6: `[PLEAT]` clipped to a folded felt edge at the end of a hallway, the LED lit, shot on a long lens so the background is soft lino.

**S41 · WS long lens · WIDE · S (2.5D)**
- KF: a floor-level view down the long hallway (made-of-your-flat details as S38), the amber light small at the far end. 135 mm, compressed.
- Comp: a slow digital pull and scale of the far-end layer, so the LED shrinks over 3 s. It is exact, so the geography never drifts.

**S42 · CU · FACE · K**
- KF: `[YOU]`'s face side-on against the lino, cheek on the floor, fringe askew, eyes open.
- MO: her eyes slide toward the far end and hold.

**S43 · WS · PHYS · C (primary)**
- Plate: the far end wall of the hallway, rose-sprig felt.
- Comp: a displacement-map ripple, like a sheet on a line, plus a warm light pass (#E9B46A) leaking through the folds' seams as they open and close.

**S44 · ECU · UI · C** — plate P6.

**S45 · WS long lens · WIDE · S + C · ★**
- KF: the far end wall, its felt stretched thin and translucent, backlit by warm lamplight from behind.
- Comp: a shadow layer, the silhouette of a wingback armchair and a small seated figure with three rollers in her hair, made from the `SET_dotflat_v02` chair and `REF_DOT_sheet_v01` profile, plus the composited amber LED right beside the shadow's head.
- *Muted, this frame says it: there is a person right at the clip.*

**S46 · MS · FACE · K · ★**
- KF: `[DOT]` asleep in a crocheted armchair, head tilted, mouth slightly open, the cream transistor radio on her lap, reading glasses pushed up into her white perm with pink rollers. **Both feet visible in the lower third: one mustard-yellow sock on her left foot, one brown felt slipper on her right.** The wall behind her chair is pressed right up against its back; through the cream trellis wallpaper, the rounded shape of a clothes peg's jaws pushes out just behind her headrest, with a small amber glow. Warm standing-lamp light. 50 mm, eye level.
- MO: her chest rises once; the bulge in the wallpaper edges 1 cm closer.
- NEG: eyes open, glossy skin, walking stick.
- REF: `REF_DOT_sheet_v01`, `SET_dotflat_v02`.
- *QC: the sock must read at phone size.*

**S47 · WS · PHYS · C (primary) · ★**
- KF (also the `SET_dotflat_v02` master, normal width): Dot's sitting room. Crocheted arm covers on the armchair, a shelf of six china dogs, a framed photo of two women at a kitchen table, a fringed standard lamp, a side table with a ring where the radio usually stands, and cream trellis wallpaper. No person in this plate.
- Comp: an AE mesh pinch toward the chair-back point over 3 s. The china dogs shuffle along the shelf; a blue light-wrap (B2) creeps in along the new creases; Dot (cut out from S46) stays warm.
- NEG: blue tint in the plate, a generic "old lady" room, doilies everywhere.

**S48 · CU · FACE · K**
- KF: `[DOT]` asleep, close-up, mouth slightly open, roller and perm filling the top of frame.
- MO: a slow breath.
- Comp: a thin pale-blue line of light crossing her cheek, slowly brightening.

**S49 · WS · WIDE · K · ⚠P**
- KF: from behind, `[YOU]` scrambling up in the long hallway, a tiny amber light far ahead.
- MO: she gets up and runs away from camera, gown flapping, short strides.
- FB: a legs-and-hem crop plus slipper thumps.

**S50 · WS · PHYS · C (primary) · ★**
- Comp: a two-plate digital dolly zoom. Scale the hallway still from 100% to 140% while scaling the vanishing-point layer down; composite the running figure from S49.
- Optional O take for reference only.

**S51 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` arriving at the creased far wall, out of breath.
- KF end: her right hand on `[PLEAT]`, fingers around the jaws.
- MO: she stumbles to a stop and puts her hand on the peg.
- FB: the end frame plus a 6% push and a breath.

**S52 · ECU · HANDS · K + C · ⚠H**
- KF: macro of `[PLEAT]` clipped to creased rose-sprig felt, three stubby felt fingers and a thumb closed round the peg's body (not on the jaws' grip ends), the LED lit.
- MO: her felt fingers close round the peg and start to **pull**, exactly the S26 grip; the creased wallpaper stretches a few millimetres toward her; the jaws hold.
- Comp: the display tip, refreshing at 115.24.
- NEG: the peg coming free, jaws opening, fingers pressing the jaws together, extra fingers.
- FB: the still plus a 2-layer comp: the hand layer moves 4 px toward camera and a mesh warp tents the wallpaper toward it. **Never show the peg come free.**
- **Edit:** 1.40 s on the hand → **S52i** (0.60 s) → back to this take for 0.83 s, still pulling → fade 117.54–117.87.

**S52i · MS · FACE · K (insert; the S46 plate) · ★**
- KF: the S46 keyframe, unchanged (W grade).
- MO: the peg-bulge in the wallpaper behind Dot's headrest **jerks 2 cm toward the wall**, as if pulled from the other side, and her sleeping head **nods forward with it** and settles. She does not wake.
- NEG: eyes opening, the wall tearing, the peg coming through.
- FB: comp on the S46 still: mesh-warp the bulge back 2 cm over 4 frames, and puppet-pin a 6-frame head nod.
- **Why it's there:** muted, it says *pulling the peg yanks her*. With sound, it turns "Everything springs back at once. / Including you." from a pratfall into a threat to an 81-year-old pressed against the clip. Neither choice is safe.

**S53 · Title · C** — see `ui_spec.md` §6 and `edit_notes.md` §4.

---

## 3. Hero and risk register

| Shot | Why it's risky | Primary | Fallback | Takes |
|---|---|---|---|---|
| S09 fitted sheet | Self-tucking elastic | O | Reverse an unfold | 15–20 |
| S16/S17 body in the duvet | Body-through-cloth | O (bake-off item) | Page turn on a still + bob cut-out | 12–15 each |
| S27 spring-open fling | A body thrown | O | Flash-frame + hard cut to S28 | 10 |
| S34 wall page | Rigid wall acting like cloth | **C** | — | 0–3 O for texture |
| S36 concertina hallway | Geometry | O | 2.5D + AE flaps | 12 |
| S43 ripple, S47 pinch, S50 dolly zoom | Transformations | **C** | — | 0 |
| S45 silhouette through the wall | Must read muted | S + C | — | 4 keyframes |
| S46 Dot plus the sock plus the wall bulge | Second character's debut, legibility | K | Still + push | 8 |
| S39 / cover | Composition, corpse-read risk | K | Still | 8 keyframes |
| Hands: S02, S14, S33, S37, S51, S52 | Felt fingers | K start/end | Per card | 8–15 each |
| S52 pull + S52i insert | The ending must read muted as a *pull*, not the S23 squeeze; the insert must read as the same pull felt on Dot's side | K (S52 in the bake-off) + K i2v from S46 | Comp per card | 12 + 6 |

---

## 4. Self-check (honest; answers the linter's MANUAL list and the critique)

| Check | Answer | Evidence |
|---|---|---|
| Impossible premise within 7 s | **Yes, at about 2.3 s** | "…it can fold anything", over a laundry mountain at frame 0. The recognition joke lands at 4.4 s. |
| Adjectives ≤ 5 per 100 words | **Yes: 10 in 287 = 3.5 per 100; max 1 per sentence** | whole, perfect, dark, warm, free, long, far, thin, asleep, own |
| No stretch > 10 s without a loop opening or closing | **Yes; longest gap about 5 s** | Loops open or close at 0 (premise), 6.2 (the bottom), 19.3 (sock: "It isn't yours"), 22.9 (Dot), 26.3 (duvet), 42.6 (paywall), 49.2 (no limits), 52.7 (the pull), 54.6 (spring-back), 58.0 (the wish), 61.1 (box), 66.7 (wall), 69.3 (the page), 74.7 (a hallway), 78.2 (the chair's room closes the hook), 83.8 ("You touch nothing." closes the wish), 85.2 (it won't stop), 90.2 (radio), 94.9 (the rule), 99.6 (Dot), 112.7 (unresolved), 116.4 (the pull reaches her). |
| ≤ 2 lines duplicating on-screen text | **Yes, 2** | "Free folds: none left." over "free folds: 0 of 3", and "Pleat Plus has no limits." over "pleat+ · no limits". Both are deliberate: billing language spoken aloud. |
| A self-enacting line | **Yes** | "You say stop. / The word doesn't get out." with a progressive cloth-muffle. The subject is now explicit ("The word"), so captions read correctly too (M8). v3: the muffled line plays over a cut OUT to the room (S20b), not over your face, so the picture enacts it too. |
| Climax rule planted ≥ 30 s before it fires | **Yes, twice** | "i fold toward my clip" (27.8 s) fires at 94.9 s ("Every fold goes toward the clip") and 97.3–102.8 s (Dot at the clip): about 67 s. "if you unclip, it all springs back" (57.5 s), learned physically in S26–S27 with the same grip-and-pull, fires at 115.0 s: about 57 s. |
| An unnarrated humanising detail | **Yes** | Dot wears the other yellow sock (S46); the VO said only "It isn't yours." Also unnarrated: the hallway light switch (S37), the china dogs shuffling (S47), the radio's empty ring on her side table. |
| Ending returns to the device | **Yes** | Pleat is the first word, and the last image is Pleat under your fingers. |
| The premise turns on itself | **Yes** | "The hallway you wanted is in the way." |
| Ends on an action, not a lesson | **Yes** | Your fingers start to pull the peg (the S26 unclip grip); Dot's head nods with the pull (S52i); back to your hand, still pulling; cut. No CTA. |
| **The cliffhanger has no easy answer** | **Yes** | Leave Pleat on and the fold reaches Dot ("Every fold goes toward the clip", W2). Unclip it and everything springs back at once (shown in S27 on you, stated in S29 and again in S52), with her pressed against the clip. **S52i shows the cost of unclipping before it happens:** your pull already jerks the wall behind her headrest and nods her head. The only spring-back we saw threw *you* across a room. Both choices hurt her. |
| **Act 4 works muted** | **Yes, on paper; test on a phone** | S40 room counter → S43 warm light leaking into the blue hallway → S44 "borrowed: next door :)" → S45 a silhouette at the LED → S46 Dot with the yellow sock and the peg bulge behind her head → S47 her room pinching → S52 your hand pulling the peg (the S26 unclip gesture, not the S23 squeeze) under the unclip tip → S52i the bulge behind Dot's head jerks with your pull. |
| **Geography is unambiguous** | **Yes** | The radio wall is on the left (S13, warm seam). The clip goes on it (S33). Pleat rides the folded edge to the far end (S34–S36, S40–S41). The far wall is Dot's wall, with her chair against it (S45–S46). One route, stated in VO and shown. |
| **Shared devices with the reference (the honest version)** | **5 kept on purpose; the rest broken** | Kept: the newsjack opener, second-person present tense, one self-enacting line, "ignored advice → do it anyway" ("Put it back in the box." → "You've paid for a month."), and ending at the device. **v1's self-check claimed "Reference phrasings avoided: Yes". That was wrong: the skeleton traced the reference in order (CRITIQUE Test 7).** §5 shows what changed. |

---

## 5. Distance from the reference (beat by beat)

Reference beats come from 01 §1b and CRITIQUE Test 7. Status is one of:
- **Broken:** the beat no longer exists or works differently.
- **Kept:** one of the five allowed genre devices.
- **Function only:** the same story job, done by a different mechanism.

| # | Reference beat (order) | v1 EP01 | **EP01 (script v08)** | Status |
|---|---|---|---|---|
| 1 | First cut at 0.625 s on the "New" badge | First cut at 0.62 s on the NEW sticker | First shot is the chair mountain; the first cut comes at 1.1 s, on the sock landing, to the peg in her hand (S01b, a crop). There is no badge, sticker or box in the hook; the box appears once, at 61.1 s, as the "put it back" image. | Function only (an early cut onto the product, prompted by our own rule 10; no badge, no "new" framing) |
| 2 | "[Product] just came out." | "Pleat 2 is out today…" | Same | **Kept** (newsjack opener) |
| 3 | "So you decide to challenge it." | "So you clip it to the chair." | "You clip it to the chair." (no "So you") | Broken (phrasing and function: no challenge, a chore) |
| 4 | "You type: '…'", typed on screen | "You tell it: '…'", typed on screen | No request beat. Pleat just starts. | Broken |
| 5 | "It thinks for about 20 minutes" + a "Thinking 18:42" timer | Song plus a "thinking ♪ 10:52" timer | "It starts at the bottom. / The bottom is from two Christmases ago." The display reads "oldest first". There is no waiting and no timer. | Broken |
| 6 | Sips coffee while it thinks | Eats cereal while it thinks | Cereal only as background texture during the work; no waiting beat | Broken |
| 7 | It works: the impossible thing happens | Sleeves, socks, fitted sheet | Same | Function only (any wish story has a "it works" beat) |
| 8 | (none) | (none) | **New:** "One sock is left over. / It isn't yours." → Dot's radio "since 1982". The neighbour is introduced at 23 s and linked by a sock. | New |
| 9 | Mono-red eye ECU inside the effect, 40–45 s | Mono-blue eye ECU, 7.2 s | Palm against the quilting (inside, B3), **a pillow-sized bundle seen from outside in the warm room**, and a 1.3 s fringe ECU that **cuts out to the whole room** (S20b) for the self-enacting line | Broken (no eye hold; the self-enacting line plays over the outside, not the face) |
| 10 | Self-enacting line, voice dragged | Voice muffled | "The word doesn't get out", muffled, over a wide of the room that can't hear it | **Kept** (self-enacting line); the image class is new |
| 11 | "Out of credits": the effect stops and **you are released** | "Free folds: none left": the duvet springs open | "Free folds: none left. / It doesn't open. / It waits. / Pleat suggests Plus. / You squeeze." **The paywall holds you hostage.** Paying makes it worse ("no limits", it folds again); **you free yourself by pulling Pleat off, and the spring-back flings you across the room.** | Broken (inverted mechanism) |
| 12 | "You should stop here." + 1.58 s → asks for more | "Put it back in the box." + 1.6 s → buys more | "Put it back in the box." + 1.6 s (on the box's small print) → "You've paid for a month." → clip to the wall | **Kept** (ignored advice). The motive is new (sunk cost), and the purchase happened earlier. |
| 13 | A dial is unlocked ("Time control") | A thumb wheel is unlocked ("ROOM") | **No unlock and no control.** The device has no wheel. Pleat+ just has "no limits", and you already know what that means. | Broken |
| 14 | "Exclude user" (self-protection) | "This time, you stand back by the door" | Cut | Broken |
| 15 | "The light goes a shade redder." | Grade B1 named "a shade bluer" | B1 renamed "first fold". The VO never names the colour. | Broken |
| 16 | Drops a mug to test it | Drops a spoon; an echo | "The chair gets a room of its own." (a callback to the hook, not a test) | Broken |
| 17 | "So you turn the dial a bit more." | "So you give it three more." | No second push. The hallway keeps growing on its own, and the audience knows why. | Broken |
| 18 | "…It should have stopped by now." | "You only gave it four clicks." | "The hallway is still growing. / Pleat is a long way off now." Dramatic irony, not surprise. | Broken |
| 19 | (none) | Radio louder → from your hallway | Same (protected strength) | Ours |
| 20 | "To you, a little push. / To the room, a thousand km/h." | "Your flat has never been this big. / Hers has never been this small." | Cut. Replaced by the concrete, unmirrored "Her flat is the width of her armchair." | Broken |
| 21 | "Through the cracks you see the kitchen, and Megan." | "Through the crease, you see Dot." | "The far wall is thin now. / Behind it, Dot is asleep in her chair.", shown as a **shadow-play silhouette** through backlit felt with the LED by her head | Function only (the cost is revealed) |
| 22 | "She's standing right where it's going." | "Her chair is right behind the clip." | "Every fold goes toward the clip." (rule) + "She won't even say stop." (the duvet memory) | Broken |
| 23 | "You reach for the mouse." + about 3 s with no words; **the hand closes on the mouse** (01 §1b, B24) | "You reach for Pleat" + fingertips short | "You put your hand on Pleat." She **arrives**, grips the peg and **starts to pull** under the unclip tip; a 0.6 s insert shows the pull jerking the wall behind Dot's head. **The staging (a hand on the device, then no words) is close to the reference's: closer than v1's "fingertips short", which the v2 table wrongly described as matching it.** | **Kept** (end at the device, an allowed device). What is new is the on-screen dilemma: both choices hurt Dot, and the insert shows the cost of one of them. |
| 24 | Title: dark ground, a diagonal crack line, "EPISODE 1" | Dark felt ground, a diagonal dashed line, "EPISODE 01" | In-world: the kraft flap of the Pleat box printed with a dashed line and "FOLD HERE", stamped "episode 01" | Broken |
| — | Numbers: 56 shots, ASL 2.24, about 20% UI, 129 s | 55 / 2.09 / 22% / 118 s | 54 + 1 insert (56 segments) / 2.10 / 16% / 121 s. These come from this story, not from a target. The 56 segments equal the reference's 56 shots by coincidence (the re-review's S01, S20 and S52 fixes each added a cut). | Not targeted |

**Tally.** The critique listed 21 aligned beats (rows 1–6, 9–18 and 20–24 here). Of those:
- **15 are broken:** rows 3, 4, 5, 6, 9, 11, 13, 14, 15, 16, 17, 18, 20, 22, 24.
- **4 are the allowed genre devices, kept on purpose:** rows 2, 10, 12, 23. Row 23's staging is close to the reference's (corrected in v3).
- **2 are function only:** row 1, an early cut onto the product (added in v3 by the S01 trim; no badge), and row 21, the cost revealed through a new mechanism.

Row 7 is a generic "it works" beat the critique did not list. Rows 8, 11 and 19 hold story the reference does not have: the sock/Dot plant, the hostage paywall with its spring-back, and the radio turn.

---

## 6. Final linter run (pasted verbatim)

Command: `python3 tools/script_lint.py series/EP01/script.txt` (run from `reel-playbook/`, 2026-12-03, script v08, the final pass after the re-review). All automated checks PASS; the MANUAL items are answered in §4.

```
Script: series/EP01/script.txt
Sentences 58 | words 287 | est. narration 98s at 175 WPM
Hook (first 20 words): Pleat 2 is out today and it can fold anything You clip it to the chair You know the chair

[PASS] Mean sentence length                     4.95 words  (target <= 7)
[PASS] Longest sentence                         10 words  (target <= 14)
[PASS] Sentences under 5 words                  36.2%  (target >= 25%)
[PASS] -ly adverbs per 100 words                0.00 []  (target <= 2)
[PASS] Similes                                  1 (est. 98s)  (target <= 1 per 45s (2))
[PASS] Narrator-voiced emotion words            0 []  (target 0)
[PASS] Question marks in hook (first 20 words)  no  (target 0)
[PASS] Question marks total                     0  (target <= 1)
[PASS] Banned strings                           0 []  (target 0)

MANUAL checks (see 01_script_anatomy.md 8b/8c):
  [ ] Impossible premise stated within 7 s (~20 words)?
  [ ] Adjectives <= 5 per 100 words, max 1-2 plain adjectives per sentence?
  [ ] No stretch > 10 s without opening or closing a loop?
  [ ] <= 2 lines that duplicate on-screen text?
  [ ] A self-enacting line (delivery performs the content)?
  [ ] Climax rule planted >= 30 s before it fires?
  [ ] An unnarrated visual detail that humanises the stake?
  [ ] Ending returns to the device/object that started it?
  [ ] The premise turns on itself in one line?
  [ ] Ends on an action, not a lesson or a CTA?
```
