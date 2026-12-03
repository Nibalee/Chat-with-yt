# FOLD HERE · EP01 "More Room": shot list (v1, picture-lock target)

- **Script:** `script.txt` v06 (299 words, VO 0:00.00–1:51.98).
- **Runtime:** 1:58.3, which is 2,839 frames at 24 fps, 1080x1920.
- **Shot count:** 55 picture shots plus the dip-to-black and the title card (the reference has 56 + 1 + 1). Average shot length is 2.09 s, against the reference's 2.24 s.
- **Timecodes:** seconds from frame 0 (`m:ss.ss`). Cuts land on VO sentence onsets, taken from the scratch-VO timing table in `sound_and_voice.md` §1. **Re-conform every in-point to the final VO waveform.** The table is planning, not law.

## 0. How to use this list

**Tool codes**

| Code | Use for | Workflow |
|---|---|---|
| **K** | Character acting, faces, hands, slow camera moves | Kling 3.0 (Pro plan), image-to-video with start frame (and end frame where noted), plus Elements = the golden-set refs |
| **O** | Cloth and fold physics | Gemini Omni 1.2 Flash (Gemini API), first-frame plus reference images |
| **S** | Near-static shots | A still keyframe with a 2.5D push or parallax in Resolve Fusion or AE. Cheapest and zero drift. |
| **C** | UI and display inserts, and any shot needing comp | Composited UI (`ui_spec.md`) on a reused plate. 06 §3.8: never generated. |

Run the 3-shot bake-off (S03, S11, S21 on both K and O) **before** committing the tool column. See `../../00_MASTER_PLAYBOOK.md`, resolved conflict R1.

**Every prompt is assembled the same way:**
- **Keyframe** = `[FH_STYLE_v1]` + the locked descriptors of everyone in frame (`[YOU]`, `[DOT]`, `[PLEAT]`) + the shot specifics below.
- **Motion** = the motion line below + `[FH_MOTION_v1]`.
- **Negative** = `[FH_NEG_v1]` + the shot-specific extras below.
- The blocks and descriptors are verbatim in `../SERIES_BIBLE.md` §4–5.6. Paste them; never retype them.

**References.** Attach the golden-set masters only (bible §4, cast rules):

| Ref | What it is |
|---|---|
| `REF_YOU_sheet_v01` | Turnaround |
| `REF_YOU_face_v01` | Head sheet |
| `REF_YOU_hands_v01` | Hand sheet |
| `REF_DOT_sheet_v01` | Turnaround |
| `REF_PLEAT_sheet_v01` | Prop sheet |
| `REF_BOX_v01` | The Pleat box |
| `SET_bedsit_wide_v01` | Master wide of the bedsit |
| `SET_bedsit_plan_v01` | Top-down floor plan |
| `SET_sharedwall_v01` | The shared wall |
| `SET_bed_v01` | The bed |
| `SET_chair_v01` | The clothes chair and pile |
| `SET_hallway_v01` | The new hallway |
| `SET_dotflat_v01` | Dot's flat |
| `STYLE_frame_v01` | The approved style frame |

**Colour states** (bible §5.4):
- **N0** = normal.
- **B1** = a shade bluer.
- **B2** = blueprint.
- **B3** = inside the fold.
- **W** = Dot's warm, ungraded room.
- Always generate the shot in N0 and apply the state in the grade. UI inserts are always N0.

**Flags**
- **★ HERO** gets extra takes and a review at phone size.
- **⚠H** = hands risk.
- **⚠P** = physics risk.
- Every flagged shot has a **Fallback** line.

**Shot types (used for the budget):** WIDE, FACE, MACRO, HANDS, PHYS, UI, REUSE.

---

## 1. Overview

| # | In | Dur | Size | Type | Subject / action | VO over it (onset) | On-screen UI | Colour | SFX / music | Tool | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S01 | 0:00.00 | 0.62 | WS | WIDE | Bedsit, 1:40 a.m. You on the bed with the kraft box on your knees; the chair mountain looms in the foreground | "Pleat 2 is out—" | — | N0 | VO frame 0; radio murmur through the left wall; room tone | S | |
| S02 | 0:00.62 | 1.78 | ECU | UI | Lid lifts: "pleat 2", NEW sticker, 2-pt small print; peg in tissue, display boots | "—today, and it can fold anything." | Lid copy; boot "hi! i'm pleat 2 / v2.0 · folds anything" | N0 | Card slide; e-paper tick; 2-note boot chime | C | |
| S03 | 0:02.40 | 1.90 | MS | HANDS | You snap the peg twice, then clip it to a sleeve on the pile | "So you clip it to the chair." | — | N0 | Peg clack ×3 (house click) | K | ⚠H |
| S04 | 0:04.30 | 1.64 | WS | WIDE | The chair: a laundry mountain taller than you, peg on the summit. You beside it, deadpan. One sock slides off. | "You know the chair." | — | N0 | Tiny cloth flop on the sock | S | |
| S05 | 0:05.94 | 2.60 | ECU | UI | Display on the peg, on the pile | "You tell it: 'All of it. Even the fitted sheet.'" | Types "> all of it. even / the fitted sheet" in sync with the VO | N0 | Soft e-paper tick per word | C | |
| S06 | 0:08.54 | 2.05 | ECU | UI | Display thinking, LED blinks; last 0.3 s refreshes to 10:52 | "It plays a little song while it thinks." | "thinking ♪ / 00:04" counting, then a jump to "thinking ♪ / 10:52" | N0 | Pleat's music-box song starts | C | |
| S07 | 0:10.59 | 2.45 | MCU | FACE | You eat dry cereal from the box, slumped; the box is nearly empty; peg blinking soft in the foreground | "The song is eleven minutes long." | — (soft LED only) | N0 | Song loops, slightly detuned; crunch | K | |
| S08 | 0:13.04 | 1.88 | WS | PHYS | The whole pile stirs; a sleeve lifts | "Then the pile starts to move." | — | N0 | Song stops mid-phrase; reed-organ bed enters; cloth rustle | O | ⚠P |
| S09 | 0:14.92 | 0.84 | ECU | MACRO | Two jumper sleeves cross over each other | "Sleeves cross." | — | N0 | Wool brush | O | |
| S10 | 0:15.76 | 1.37 | ECU | MACRO | Two socks roll together into a ball and tuck | "Socks find each other." | — | N0 | Soft knit pat | O | |
| S11 | 0:17.13 | 2.50 | MS | PHYS | The fitted sheet rises, tucks its elastic corners into each other, folds into a perfect square and lands on a neat stack | "The fitted sheet folds into a perfect square." | — | N0 | Elastic snap, two soft folds, a felt-piano B♮ (wonder note) | O | ★ HERO ⚠P |
| S12 | 0:19.63 | 2.19 | CU | FACE | You, hand stopped inside the cereal box; lids up 20% | "Nobody has ever done that." | — | N0 | Near silence (0.9 s beat) | K | |
| S13 | 0:21.82 | 1.70 | ECU | MACRO | One mustard-yellow sock alone on the floor in a slat of light, beside the immaculate stack | "One sock is left over." | — | N0 | — | S | |
| S14 | 0:23.52 | 1.95 | ECU | UI | Display on the peg, now resting on the neat stack | "Pleat doesn't know where it goes." | "done! neat :)" (0.6 s), refresh, "done! neat :) / folded 36 of 37" | N0 | Refresh tick; 4-note "done" jingle | C | |
| S15 | 0:25.47 | 1.59 | CU | FACE | You hold the yellow sock up by its toe and look at it | "Neither do you." | — | N0 | — (0.8 s beat) | K | |
| S16 | 0:27.06 | 3.02 | WS | WIDE | The shared wall: rose-sprig felt wallpaper, the embroidered sampler (a house) in a thin frame, the bed against it, slatted light; 2% push | "Through the wall, Dot's radio is on. / It always is." | — | N0 | Radio up 3 dB, muffled dance band, low-passed through the wall | S | |
| S17 | 0:30.08 | 1.32 | MS | HANDS | You in bed, duvet to the chin; one hand comes out and clips Pleat to the duvet corner by your shoulder | "You clip it to the duvet, just to see." | — | N0 | Clack | K | ⚠H |
| S18 | 0:31.40 | 1.53 | ECU | UI | Display on the duvet corner, quilting texture around it | — (VO gap) | **"tip :) / i fold toward my clip"** (the plant) | N0 | Refresh tick; then a 0.4 s **suck-out** | C | ★ plant |
| S19 | 0:32.93 | 1.82 | WS | PHYS | The duvet folds in half lengthwise with you inside, toward the clipped corner | "The duvet folds in half." | — | N0 | **Crease hit** (Fold kit 2) | O | ★ HERO ⚠P |
| S20 | 0:34.75 | 3.14 | WS (locked) | PHYS | It folds in half again into a fat quilted square; your slipper-sock pokes out, then is pulled in | "With you inside. / Then in half again." | — | N0 → B3 ramp from 35.9 to 37.89 | 2nd crease hit on "again"; "pressed" layer starts | O | ⚠P |
| S21 | 0:37.89 | 7.21 | ECU | FACE | Inside the fold: your bead eye under a heavy lid, quilting pressed close, Pleat's LED a pinprick reflection; slow 4% push; one blink at about 40.5 | "It's dark. / It's warm. / It's getting smaller. / You say stop. / It doesn't get out." | — | **B3** | "Pressed" layer; **VO muffle** on the last two lines; upper voices pulled; drone only | K | ★ long hold |
| S22 | 0:45.10 | 1.72 | ECU | UI | The display in near-dark | "Free folds: none left." | "free folds: 0 of 3 / unfolding..." | N0 (UI rule) | Refresh tick; reversed sheet-shake rising | C | |
| S23 | 0:46.82 | 1.65 | WS | PHYS | **Hard cut, 1 frame back to N0:** the duvet springs open flat; you lie spread in the middle, hair fanned; the duvet now has crisp crease lines | "The duvet springs open." | — | **N0** (1-frame exit) | **"fwap"** snap-back; bed dry | O | ⚠P |
| S24 | 0:48.47 | 1.65 | CU | FACE | You on your back, staring at the ceiling, Pleat on your chest under your hand | "Put it back in the box." | — | N0 | Dry; the 1.6 s pause starts at 50.12 | K | |
| S25 | 0:50.12 | 1.60 | ECU | UI | Your thumb already on the peg | — (the 1.6 s pause) | "pleat+ · no limits / £4.99 a month", then "squeeze to buy / neat :)" | N0 | Pad only; two refresh ticks | C | |
| S26 | 0:51.72 | 1.54 | ECU | HANDS | Your felt fingers squeeze the jaws; the LED blinks twice | "You buy Pleat Plus." | — | N0 | Spring creak; 2-note "paid" chime | K | ⚠H |
| S27 | 0:53.26 | 1.99 | ECU | UI | Side of the peg: a tiny brass lock pin drops out of the thumb wheel; display in the top of frame | "It unlocks a wheel on its side." | "thank you! / ROOM unlocked", then "ROOM / 0" | N0 | Brass tink | K + C | |
| S28 | 0:55.25 | 1.59 | MS | HANDS | At the shared wall, you pinch the felt wallpaper beside the sampler and clip Pleat onto it | "You clip it to the wallpaper." | — | N0 | Clack (wall version, drier) | K | ⚠H (take reused in S46) |
| S29 | 0:56.84 | 0.78 | ECU | HANDS | Thumb rolls the wheel one notch | "One click." | "ROOM / +1" | N0 | One ratchet click | K + C | ⚠H |
| S30 | 0:57.62 | 2.65 | WS | WIDE | You back all the way to the front door, one hand on the frame; the peg is a dot on the far wall | "This time, you stand back by the door." | — | N0 | Room tone only (1.0 s beat) | K | |
| S31 | 1:00.27 | 2.21 | WS | PHYS | **Silent:** the wallpaper section peels back from the peg like a page | "The wall folds back like a page." | — | N0 → **B1** over 2 s, permanent | **No SFX.** Pad only (withheld sound) | O | ★ HERO ⚠P |
| S32 | 1:02.48 | 2.20 | MS | WIDE | Behind it: more wall, same pattern, and a cleaner rectangle where the sampler hung. You lean in. | "Behind it, there's more wall." | — | B1 | Dry; 0.9 s beat | S | |
| S33 | 1:04.68 | 1.84 | ECU | HANDS | Thumb rolls three notches, fast | "So you give it three more." | "+2", "+3", "+4" (a refresh on each) | B1 (UI N0) | Ratchet ×3 | K + C | ⚠H |
| S34 | 1:06.52 | 1.75 | WS | PHYS | The wall concertinas back in three folds; a small hallway opens: rose-sprig walls, mustard lino running away, a bare bulb | "A small hallway opens up." | — | B1 → **B2** over 2 s | Crease hit ×3 (soft, rising); "room growing" layer | O | ★ HERO ⚠P |
| S35 | 1:08.27 | 1.99 | MS | HANDS | At the hallway mouth you find a light switch and flick it; the bare bulb lights | "You've never had a hallway." | — | B2 | Bakelite switch click; bulb tink | K | ⚠H |
| S36 | 1:10.26 | 1.31 | ECU | MACRO | A teaspoon falls through a slat of light (no hand in frame) | "You drop a spoon." | — | B2 | Whoosh, tiny | K | |
| S37 | 1:11.57 | 1.05 | ECU | MACRO | The spoon lands on lino with a small bounce | "It lands." | — | B2 | Tink (dry) | K | ⚠P (bounce) |
| S38 | 1:12.62 | 2.43 | WS | WIDE | Down the hallway: impossibly long; you small at the near end | "Then it lands again, far away." | — | B2 | 2nd tink 0.9 s late, small, far, long reverb | S | ★ |
| S39 | 1:15.05 | 1.07 | MS | WIDE | You lie down on the hallway floor on your back | "You lie down." | — | B2 | Gown rustle | K | |
| S40 | 1:16.12 | 3.48 | WS (top-down) | WIDE | Overhead: a red star on mustard lino, arms and legs out, fingertips nowhere near either wall; blueprint crease lines on the floor; hallway runs out of frame top and bottom | "You stretch out both arms. / You touch nothing." | — | B2 | **Wonder peak:** no room tone, pad only, felt-piano B♮ | S (K for a 1 s finger flex) | ★ HERO · **cover frame** |
| S41 | 1:19.60 | 1.86 | ECU | MACRO | Far wall: Pleat's wheel turns **by itself**; LED blinking | "The hallway is still growing." | "ROOM / +5", "+6", "+7" | B2 (UI N0) | Ratchet clicks, slowing, far | K + C | |
| S42 | 1:21.46 | 2.59 | CU | FACE | Your face side-on on the lino; eyes slide toward the far end | "You only gave it four clicks." | — | B2 | 0.9 s beat; a radio phrase bleeds in | K | |
| S43 | 1:24.05 | 1.87 | WS | PHYS | At the far end the wall ripples like a sheet on a line | "Then Dot's radio gets louder." | — | B2 | Radio dance band +6 dB, now in the hallway reverb | O | ⚠P (light) |
| S44 | 1:25.92 | 2.42 | MCU | FACE | You sit up and turn; lids fully up, mouth a slit (the one dread beat) | "It's coming from your hallway." | — | B2 | 1.0 s beat; bed thins | K | |
| S45 | 1:28.34 | 2.24 | MS | PHYS | The rose sprigs on the hallway wall slide and bunch like gathered fabric, every row pinching toward one point (the clip) | "Every fold goes toward the clip." | — | B2 | Long slow cloth draw; paper crackle | C (AE warp) / O | ⚠P |
| S46 | 1:30.58 | 2.59 | MS | REUSE | The S28 take again (you clipping the wallpaper beside the sampler), now graded B2 | "You clipped it to her wall." | — | B2 | Clack, dry and close (flashback cue) | reuse | |
| S47 | 1:33.17 | 2.43 | WS | WIDE | From the far end looking back: your bedsit is a tiny lit box at the end of a vast blue hall | "Your flat has never been this big." | — | B2 | "Room growing" tail at maximum (2.5 s) | S | |
| S48 | 1:35.60 | 2.79 | WS | WIDE | Dot's flat, warm and **ungraded**, compressed into a narrow strip: china dogs, fringed lamp, photo and armchair all pressed together along creases that point to one spot | "Hers has never been this small." | — | **W** | Radio clear and close for the first time; no reverb | K | ★ HERO |
| S49 | 1:38.39 | 3.08 | CU | MACRO | A crease in your hallway wallpaper opens like a buttonhole; warm light through the slit; Dot visible through it from about 99.0 | "Through the crease, you see Dot." | — | B2 with a **W** slit | Fabric creak; radio through the slit | K + C | |
| S50 | 1:41.47 | 1.93 | MS | FACE | Dot asleep in her crocheted armchair, mouth slightly open, radio on her lap, glasses in her perm, **one yellow sock on her left foot**, brown slipper on her right; a crease line creeps across her rug toward the chair | "She's asleep in her chair." | — | **W** (blue line on the rug only) | Her soft snore under the radio | K | ★ HERO |
| S51 | 1:43.40 | 3.07 | WS | PHYS | Her side: the wallpaper behind her chair draws in toward one point just behind the headrest; blue light leaks through the creases into her warm room; the chair's back legs slide 2 cm toward the wall | "Her chair is right behind the clip." | — | W with B2 leaking in | Wall creak; **suck-out 0.4 s** at the end | O | ⚠P |
| S52 | 1:46.47 | 1.06 | WS | WIDE | You scramble up and run into depth, down the hallway, toward the far amber LED | "You run." | — | B2 | Slipper thumps; bed returns, low | K | ⚠P (run cycle) |
| S53 | 1:47.53 | 3.16 | WS | PHYS | **Dolly zoom:** behind you as you run, the far end and Pleat's LED stretch away; the walls slide past | "The hallway you wanted is in the way." | — | B2 deepening | Riser starts; room-growing reverb pulled out | O / C | ★ HERO ⚠P |
| S54 | 1:50.69 | 1.51 | MS | HANDS | You lunge, arm at full stretch, gown flying | "You reach for Pleat." | — | B2 | Breath (yours, no VO); riser | K | ⚠H |
| S55 | 1:52.20 | 2.80 | ECU | HANDS | Your stubby felt fingertips stretch toward the peg on the creased blue wallpaper and stop a centimetre short; the LED blinks | — (no VO) | "ROOM / +12 neat :)" | B2 (UI N0) | Riser peaks; **fade to black 114.67–115.00** | K + C | ⚠H |
| — | 1:55.00 | 0.29 | — | — | Black | — | — | — | Silence | — | |
| S56 | 1:55.29 | 3.00 | Title | — | FOLD HERE · EPISODE 01 on blueprint felt with a dashed fold line (1 s fade in, 2 s hold) | — | Title | B3 palette | Series motif F–C–E–B♮ | C | |

**Shot-type mix** (55 picture shots):

| Type | Shots | Count |
|---|---|---|
| UI | S02, S05, S06, S14, S18, S22, S25, S27 | 8 |
| HANDS | S03, S17, S26, S28, S29, S33, S35, S54, S55 (S29, S33 and S55 also carry UI) | 9 |
| FACE | S07, S12, S15, S21, S24, S42, S44, S50 | 8 |
| MACRO | S09, S10, S13, S36, S37, S41, S49 | 7 |
| PHYS | S08, S11, S19, S20, S23, S31, S34, S43, S45, S51, S53 | 11 |
| WIDE | S01, S04, S16, S30, S32, S38, S39, S40, S47, S48, S52 | 11 |
| REUSE | S46 | 1 |

- Shots showing display text: 12 (22%; the reference has about 20% UI).
- Six of the 8 pure UI plates sit before 0:51, so the UI is front-loaded (05 §3).
- Character-led shots (FACE + HANDS + S39/S40/S52): 20 (36%).

---

## 2. Prompt cards

**Card format.** Each card gives:
- **KF:** the keyframe specifics, appended after `[FH_STYLE_v1]` and the descriptors.
- **MO:** the motion prompt, followed by `[FH_MOTION_v1]`.
- **NEG:** extras after `[FH_NEG_v1]`.
- **REF:** the references to attach.
- **FB:** the fallback.

Text never appears in a generated frame. Every display shows a blank grey-white window in the plate; the copy is composited.

### Act 1: the chair (0:00–0:30)

**S01 · WS · WIDE · S**
- KF: `[YOU]` sits on the edge of a single bed at the back of a tiny bedsit, a plain kraft card box on her knees, looking down at it. Foreground left, out of focus and huge in frame: a bentwood chair buried under a towering pile of clothes. Venetian blinds on the right wall cast hard orange slats. Under-cabinet tube glowing on the counter at back right. 28 mm, eye level, deep focus.
- MO: (still) 1.5% push in.
- NEG: readable text on the box.
- REF: `SET_bedsit_wide_v01`, `SET_chair_v01`, `REF_YOU_sheet_v01`, `REF_BOX_v01`, `STYLE_frame_v01`.

**S02 · ECU · UI · C**
- KF (plate P1): top-down macro of an open kraft box with embossed fold lines and a round plain mustard sticker; a pale wooden smart clothes peg `[PLEAT]` nested in grey tissue. 100 mm macro, shallow depth of field, the slats crossing the box.
- MO: the lid slides up out of frame top over 0.6 s; tissue settles.
- NEG: any text, logos.
- REF: `REF_BOX_v01`, `REF_PLEAT_sheet_v01`.
- Comp: lid wordmark "pleat 2", sticker "NEW", inner-rim small print, boot flash and boot copy per `ui_spec.md` §4.

**S03 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` standing at the laundry mountain, holding `[PLEAT]` open between thumb and two fingers, a sleeve of a mustard jumper pinched in her other hand. 50 mm, waist-high.
- KF end: the peg clamped on the sleeve, her hands withdrawing.
- MO: she squeezes the peg open and shut twice, then clips it onto the sleeve; small, deliberate puppet moves.
- NEG: extra fingers, peg changing shape, fingers through the peg.
- REF: `REF_YOU_hands_v01`, `REF_PLEAT_sheet_v01`, `SET_chair_v01`.
- FB: keep only the last 0.9 s (the clamp) and lay the two "snap-snap" clacks over the end of S02. If the hands still fail, use a still of the clipped peg plus her hand leaving frame (end frame only).

**S04 · WS · WIDE · S**
- KF: the bentwood chair under a laundry mountain taller than `[YOU]`, who stands beside it, arms at her sides, looking at it, deadpan; `[PLEAT]` clipped at the summit. Clothes in mustard, oatmeal, navy and dusty rose, one fitted sheet visible, one sock hanging off a ledge. 35 mm, eye level, centred, symmetrical.
- MO: a single sock slides off the pile and flops to the floor at 1.0 s; nothing else moves.
- NEG: clothes morphing, pile changing shape.
- REF: `SET_chair_v01`, `REF_YOU_sheet_v01`, `REF_PLEAT_sheet_v01`.
- FB: a fully static still; add the sock as a 2D cut-out drop in comp.

**S05 · ECU · UI · C**
- KF (plate P2): macro of `[PLEAT]` clipped to the top of a laundry pile, e-paper window blank and square to camera, knit and flannel textures around it, slatted light. 100 mm.
- MO: 1% drift; the LED is off.
- NEG: text.
- REF: `REF_PLEAT_sheet_v01`, `SET_chair_v01`.
- Comp: typing synced to the VO, `ui_spec.md` §4. Reuse P2 for S06.

**S06 · ECU · UI · C**
- Plate P2 (reuse).
- Comp: "thinking ♪" with a counter, the LED blinking at 1 Hz, and the jump to 10:52 with a refresh at 10.29 s.

**S07 · MCU · FACE · K**
- KF: `[YOU]` sitting cross-legged on the floor beside the pile, slumped, eating dry cereal out of a plain checked cereal box with her fingers, gown cuff pulled over her knuckles; heavy lids; `[PLEAT]` soft in the foreground with an amber LED dot. 65 mm.
- MO: she chews slowly, one slow blink; the LED blinks.
- NEG: open mouth showing teeth, readable box print.
- REF: `REF_YOU_face_v01`, `REF_YOU_sheet_v01`, `REF_PLEAT_sheet_v01`.

**S08 · WS · PHYS · O · ⚠P**
- KF: as S04 framing, without `[YOU]` (she is out of frame left).
- MO: the whole laundry pile stirs as one, like something breathing underneath; then a sleeve lifts and reaches over the top. Heavy, slow real-cloth motion; the chair does not move.
- NEG: clothes multiplying, the chair warping.
- REF: `SET_chair_v01`.
- FB: K with an end frame of the pile slightly reshaped; or a 2D mesh-warp "breath" on the still plus one sleeve rotoscoped.

**S09 · ECU · MACRO · O**
- KF: macro of two knitted mustard jumper sleeves lying side by side on the pile. 100 mm, shallow depth of field.
- MO: the two sleeves rise and cross over each other at the wrists, like folded arms, and settle.
- NEG: extra sleeves, yarn melting.
- REF: `STYLE_frame_v01`.
- FB: reverse a take of the sleeves uncrossing.

**S10 · ECU · MACRO · O**
- KF: macro of two grey wool socks lying apart on a flannel shirt.
- MO: they roll toward each other, one turns its cuff over the other, and they tuck into a ball.
- NEG: sock count changing.
- FB: reverse an unrolling take.

**S11 · MS · PHYS · O · ★ HERO ⚠P**
- KF start: a white small-check fitted sheet lifting off the pile, its elastic corners hanging, the rest of the pile now in neat stacks below; 50 mm, eye level, oatmeal felt wall behind.
- KF end: the same sheet as a perfect square on top of a neat stack.
- MO: the fitted sheet rises by itself, tucks its four elastic corners into one another, folds in half, then in half again, into a perfect crisp square, and lands softly on the stack. Real cotton weight; elastic edges visible; slow and satisfying.
- NEG: sheet tearing, extra corners, morphing into paper.
- REF: `SET_chair_v01`, `STYLE_frame_v01`.
- Budget 15–20 takes.
- FB 1: generate the **opposite** (a perfect square unfolding and dropping) and play it reversed; this is the most reliable trick for "neat" folds.
- FB 2: 6 key poses as stills played on twos (12 fps) for 2.5 s, with cloth SFX.
- FB 3: a reaction-only edit (S12 extended); the VO carries it.

**S12 · CU · FACE · K**
- KF: `[YOU]` close-up, hand stopped inside the cereal box at chin height, lids raised 20%, looking off-screen right at the stack. 85 mm.
- MO: she holds absolutely still, then one slow blink at 1.4 s.
- NEG: smile, open mouth.
- REF: `REF_YOU_face_v01`.

**S13 · ECU · MACRO · S**
- KF: a single mustard-yellow wool sock lying alone on oatmeal felt flooring in a hard slat of orange light; the edge of an immaculate folded stack in the background. 100 mm.
- MO: 1% push.
- REF: `STYLE_frame_v01`.
- *(This sock's colour must match Dot's sock exactly: #E0B43C.)*

**S14 · ECU · UI · C**
- KF (plate P2b): `[PLEAT]` resting flat on top of a neat folded stack, window square to camera.
- Comp: `ui_spec.md` §4.

**S15 · CU · FACE · K**
- KF: `[YOU]` close-up holding the yellow sock up by its toe between finger and thumb, studying it; deadpan.
- MO: the sock sways once; her eyes slide from the sock to camera-left (the wall) at 1.0 s.
- NEG: extra fingers.
- REF: `REF_YOU_face_v01`, `REF_YOU_hands_v01`.
- FB: drop the eye move and use a static hold.

**S16 · WS · WIDE · S**
- KF: the shared left wall of the bedsit: dusty-rose wool-felt wallpaper with small embroidered rose sprigs, a small framed embroidered sampler of a house, the head of the single bed against it, a damp bloom in the top corner, orange venetian slats across it all, a bedside lamp with a pleated shade. 28 mm, square to the wall.
- MO: 2% push.
- NEG: readable sampler text.
- REF: `SET_sharedwall_v01`, `SET_bedsit_plan_v01`.

**S17 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` lying in bed under a small-check duvet pulled up to her chin, one hand emerging holding `[PLEAT]`.
- KF end: the peg clipped to the duvet corner by her shoulder, her hand back under the duvet.
- MO: her hand clips the peg to the duvet corner and slides back under the cover; eyes on the peg.
- REF: `REF_YOU_face_v01`, `REF_YOU_hands_v01`, `SET_bed_v01`, `REF_PLEAT_sheet_v01`.
- FB: start frame with the peg already clipped and the hand withdrawing only (an easy motion), with the clack on the cut.

**S18 · ECU · UI · C**
- KF (plate P3): `[PLEAT]` clipped to the corner of a quilted small-check duvet, window square to camera, bedside-lamp warmth.
- Comp: the tip, `ui_spec.md` §4.

### Act 2: the duvet (0:30–0:51)

**S19 · WS · PHYS · O · ★ HERO ⚠P**
- KF: overhead three-quarter view of `[YOU]` in a single bed under the duvet, only her black bob showing, `[PLEAT]` on the duvet's far corner. 35 mm.
- MO: the duvet folds in half lengthwise **toward the clipped corner**, wrapping her up inside it like a sandwich; heavy cloth, one smooth motion, then it settles.
- NEG: her body passing through the duvet, a second person.
- REF: `SET_bed_v01`, `REF_YOU_sheet_v01`, `REF_PLEAT_sheet_v01`.
- FB 1: reverse an "unfold" take.
- FB 2: the bed without her (she is under the cover, implied) and the AE CC Page Turn on a still of the duvet with quilting texture, plus the crease hit.

**S20 · WS (locked) · PHYS · O · ⚠P**
- KF: the folded duvet on the bed, a slipper-sock foot sticking out of the open end, the peg on the corner.
- MO: it folds in half again into a fat quilted square; the foot is drawn inside; stillness.
- FB: two stills (half fold, quarter fold) with a soft cloth flap in comp; the grade ramp sells the rest.

**S21 · ECU · FACE · K · ★ long hold (7.2 s)**
- KF: extreme close-up of `[YOU]`'s eye and fringe, pressed in by quilted cotton very close on all sides, a tiny amber light reflected in her glass bead eye; dim. Generate in neutral light; it is graded B3.
- MO: very slow push in; she blinks once at 2.6 s; the quilting presses in a few millimetres.
- NEG: open mouth, extra eyes, morphing face.
- REF: `REF_YOU_face_v01`.
- FB: the best still plus a 2.5D push, with one blink taken from a separate 1 s generation, frame-blended.
- *Drift over 7 s is the risk; the B3 grade hides most of it.*

**S22 · ECU · UI · C**
- Plate P3, darkened 1.5 stops in the plate (not in the UI).
- Comp: `ui_spec.md` §4.

**S23 · WS · PHYS · O · ⚠P**
- KF end: overhead, `[YOU]` lying spread-eagle on her back on the bed in the middle of a flat-open duvet, hair fanned out; the duvet has crisp cross-shaped crease lines.
- MO: the folded duvet springs open in one fast flap and lands flat. (Use the end frame; the first 6 frames can be motion-blurred.)
- FB: start on the end frame with a 4-frame cloth-settle and the "fwap"; the 1-frame grade exit sells the snap.

**S24 · CU · FACE · K**
- KF: `[YOU]` lying on her back, face up, hair fanned, `[PLEAT]` on her chest under one hand; deadpan stare at the ceiling. 85 mm, top-down.
- MO: almost still; her thumb shifts on the peg at 1.2 s.
- REF: `REF_YOU_face_v01`, `REF_PLEAT_sheet_v01`.

**S25 · ECU · UI · C**
- KF (plate P4): `[PLEAT]` held in a felt hand, the thumb resting on the edge of the window.
- Comp: the two Pleat+ screens.

**S26 · ECU · HANDS · K · ⚠H**
- KF start: plate P4 framing.
- KF end: the jaws squeezed open.
- MO: the thumb and fingers squeeze the peg; the spring compresses; the LED blinks twice.
- FB: hold P4 still with the display going "thank you!" and a spring-creak SFX (no hand motion).

**S27 · ECU · UI · K + C**
- KF (plate P5): side macro of `[PLEAT]` showing the ribbed brass thumb wheel with a tiny brass pin through it.
- MO: the pin drops out and away, and the wheel shudders a few degrees.
- FB: animate the pin as a 2D comp element.
- Comp: the display copy in the top of frame.

### Act 3: more room (0:55–1:20)

**S28 · MS · HANDS · K · ⚠H (also used in S46)**
- KF start: `[YOU]` at the shared wall beside the framed sampler, pinching a fold of the felt wallpaper out from the wall with one hand, `[PLEAT]` in the other.
- KF end: the peg clamped on the pinched wallpaper.
- MO: she clips the peg onto the pinched fold of wallpaper and lets go; the wallpaper is soft, like cloth.
- NEG: rigid wall, plaster cracking.
- REF: `SET_sharedwall_v01`, `REF_YOU_hands_v01`, `REF_PLEAT_sheet_v01`.
- FB: the end frame only, with her hand leaving frame.

**S29 · ECU · HANDS · K + C · ⚠H**
- KF: macro of `[PLEAT]` clipped to rose-sprig felt wallpaper, a felt thumb on the brass wheel.
- MO: the thumb rolls the wheel down one notch.
- FB: wheel only (no thumb); it rotates one notch with the thumb's shadow passing.

**S30 · WS · WIDE · K**
- KF: the bedsit from the bed end looking toward the front door at frame right, `[YOU]` standing with her back flat against the door, one hand on the frame, looking at the far wall where the peg is a small pale shape. 28 mm.
- MO: she shuffles her heels back the last centimetre against the door; nothing else.
- REF: `SET_bedsit_plan_v01`, `REF_YOU_sheet_v01`.

**S31 · WS · PHYS · O · ★ HERO ⚠P**
- KF: the shared wall square to camera, the peg on the wallpaper beside the sampler.
- MO: a rectangle of the felt wallpaper, with the sampler on it, peels back from the wall toward the peg and folds flat against itself, like turning the page of a fabric book; slow; a soft shadow sweeps across.
- NEG: plaster, bricks, debris, tearing.
- REF: `SET_sharedwall_v01`.
- FB: AE CC Page Turn or a Resolve Fusion page-curl on the still plate (a back-side texture of plain oatmeal felt), plus a hand-painted shadow pass. This is fully controllable and costs about 1 h.

**S32 · MS · WIDE · S**
- KF: the same wall after the fold: identical rose-sprig wallpaper continues, with a slightly cleaner, less faded rectangle where a frame once hung, a folded flap at the edge with the peg on it; `[YOU]` leaning in from frame left, looking. 50 mm.
- MO: (still) 1% push.

**S33 · ECU · HANDS · K + C · ⚠H**
- As S29 (same plate and setup).
- MO: three fast notches.
- FB: as S29.

**S34 · WS · PHYS · O · ★ HERO ⚠P**
- KF end: a narrow hallway opening in the bedsit's side wall: rose-sprig felt walls, mustard-and-cream patterned lino running away into depth, a bare bulb socket on the ceiling, folded concertina pleats of wall on both sides of the opening. 28 mm.
- MO: the wall concertinas back in three accordion folds toward the peg, revealing the hallway behind it; heavy fabric, settling.
- REF: `SET_hallway_v01`, `SET_sharedwall_v01`.
- FB: a 2.5D parallax push into the hallway still, with 3 animated fold flaps in AE on the edges.

**S35 · MS · HANDS · K · ⚠H**
- KF start: `[YOU]` at the mouth of the hallway, her hand on a cream Bakelite light switch on its wall.
- KF end: the bulb lit.
- MO: she flicks the switch down; the bare bulb overhead comes on.
- FB: two shots in one: a switch insert (no hand, click) and a bulb insert (it lights), at 1 s each.

**S36 · ECU · MACRO · K**
- KF: a steel teaspoon in mid-air against blue-dark lino, a slat of light.
- MO: the spoon falls through frame top to bottom, turning once.
- FB: a 2D fall of a cut-out spoon with motion blur.

**S37 · ECU · MACRO · K · ⚠P**
- KF end: the teaspoon at rest on mustard patterned lino.
- MO: the spoon lands, bounces once, and settles.
- FB: the end frame with a 3-frame squash in comp.

**S38 · WS · WIDE · S · ★**
- KF: a very long, narrow hallway of rose-sprig felt walls and mustard lino receding to a vanishing point, one bare bulb; `[YOU]` small at the near end, looking down it; a tiny glint far away on the floor. 85 mm (compressed).
- MO: a 1% push.
- NEG: doors, windows, other people.
- REF: `SET_hallway_v01`.

**S39 · MS · WIDE · K**
- KF start: `[YOU]` kneeling on the hallway lino.
- KF end: lying on her back.
- MO: she lies down on her back, slowly, gown spreading.
- FB: cut straight from kneeling to the lying still on a cloth rustle.

**S40 · WS top-down · WIDE · S (K insert) · ★ HERO · cover**
- KF: directly overhead, `[YOU]` lying on her back on mustard patterned lino, arms and legs stretched out wide in a star, red gown spread, black bob a dark halo; the hallway walls on both sides are far from her fingertips; the hallway runs out of frame top and bottom; faint pale crease lines across the floor. 24 mm, centred, symmetrical.
- MO (optional K, 1 s): her fingers spread wider.
- NEG: walls near her hands, a cramped frame.
- REF: `SET_hallway_v01`, `REF_YOU_sheet_v01`.
- *This is also the cover frame; make a clean 4:5 crop version too (`publish_kit.md`).*

**S41 · ECU · MACRO · K + C**
- KF: macro of `[PLEAT]` on felt wallpaper at the far end of the hallway, LED lit, no hand.
- MO: the brass wheel turns by itself, three notches, slowing.

**S42 · CU · FACE · K**
- KF: `[YOU]`'s face lying side-on against the lino, cheek on the floor, fringe askew, eyes open. 85 mm, at floor level.
- MO: her eyes slide toward the far end of the hallway; then still.

**S43 · WS · PHYS · O · ⚠P (light)**
- KF: the far end of the long hallway, the end wall of rose-sprig felt.
- MO: the end wall ripples gently, like a sheet on a washing line in a breeze, then settles.
- FB: a displacement-map ripple in comp on the still.

**S44 · MCU · FACE · K**
- KF: `[YOU]` sitting up on the hallway floor, half-turned toward the far end, lids fully up, mouth a flat slit, hair elastic visible on her right wrist.
- MO: she turns her head the last 20° toward the far end and freezes.
- REF: `REF_YOU_face_v01`.

**S45 · MS · PHYS · C (AE) primary / O · ⚠P**
- KF: the hallway wall flat-on: rows of embroidered rose sprigs on dusty-rose felt, an amber LED glow from frame right.
- Primary: an AE displacement or mesh warp toward a point at frame right over 2 s, with sprig rows bunching like gathered fabric (procedural, so it is exact).
- O alt MO: the wallpaper pattern slides and bunches toward one point at the right, gathering like fabric drawn on a thread.

**S46 · MS · REUSE** — the S28 take, frames 6–56, graded B2, plus a 3% digital push. No new generation.

**S47 · WS · WIDE · S**
- KF: from the far end of a very long hallway looking back toward the opening, the original bedsit a small lit box at the end, its neat laundry stacks tiny; vast wall surfaces in between. 85 mm.
- MO: 1% pull back.
- REF: `SET_hallway_v01`, `SET_bedsit_wide_v01`.

**S48 · WS · WIDE · K · ★ HERO**
- KF: a warm old lady's sitting room squeezed into a narrow vertical strip: a crocheted armchair, a shelf of china dogs, a framed photo, a standard lamp with a fringed shade, all pressed together, the walls drawn in like gathered curtains with creases converging to one spot on the left wall. Warm lamplight, about 2800 K. 35 mm.
- MO: the lamp fringe sways; a china dog edges 1 cm; nothing else.
- NEG: blue tint (it is ungraded), broken china.
- REF: `SET_dotflat_v01`.
- FB: a still with a 1% push and the fringe animated in comp.

### Act 4: the bill (1:38–1:58)

**S49 · CU · MACRO · K + C**
- KF: a crease in rose-sprig felt wallpaper opening like a buttonhole, warm amber light glowing through the slit.
- MO: the slit opens a few centimetres. Comp the S50 plate (W grade) into the slit, so Dot is visible from about 99.0.
- REF: `SET_sharedwall_v01`.

**S50 · MS · FACE · K · ★ HERO**
- KF: `[DOT]` asleep in a crocheted armchair, head tilted, mouth slightly open, the transistor radio on her lap, reading glasses pushed up into her white perm with pink rollers, **one mustard-yellow sock on her left foot and a brown felt slipper on her right**, standing lamp warm behind; a single pale crease line across the rug at her feet. 50 mm, eye level.
- MO: her chest rises once; the crease line on the rug creeps 3 cm toward the chair.
- NEG: eyes open, glossy skin, stick.
- REF: `REF_DOT_sheet_v01`, `SET_dotflat_v01`.
- *QC: the sock must read at phone size. If it doesn't, reframe to show both feet in the lower third.*

**S51 · WS · PHYS · O · ⚠P**
- KF: Dot's side of the shared wall behind her armchair, the wallpaper (cream with a faded trellis) puckered toward one point just behind the chair's headrest, Dot asleep in the chair from behind and above.
- MO: the wallpaper draws in toward the point; the chair's back legs slide 2 cm toward the wall; pale blue light leaks through the creases.
- FB: comp the blue leak (graded light wrap) on a still and slide the chair with a 2D move.

**S52 · WS · WIDE · K · ⚠P**
- KF: from behind, `[YOU]` scrambling to her feet in the long hallway, a tiny amber light far at the end.
- MO: she gets up and runs away from camera down the hallway, gown flapping, short puppet strides.
- FB: legs and gown hem only (a lower-third crop) plus slipper thumps. Felt "run cycles" are forgiving at 1 s.

**S53 · WS · PHYS · O / C · ★ HERO ⚠P**
- KF: behind `[YOU]` running down the long hallway toward the far amber dot.
- MO: dolly zoom: the camera follows behind her while the far end stretches away and the walls slide past; she does not get closer.
- FB (recommended; do it anyway as a safety): a digital dolly zoom in AE. Scale the hallway still from 100% to 140% while scaling a separate vanishing-point layer down (a two-plate "Vertigo"), and composite the S52 running figure. Zero drift.

**S54 · MS · HANDS · K · ⚠H**
- KF: `[YOU]` in mid-lunge in the hallway, right arm at full stretch toward camera-right, gown flying behind, eyes on the target.
- MO: she lunges forward, the arm extends, the fingers spread.
- FB: a still with a 6% push and gown motion via a mesh warp.

**S55 · ECU · HANDS · K + C · ⚠H**
- KF: macro of `[PLEAT]` clipped to creased rose-sprig wallpaper, LED lit; three stubby felt fingertips enter from frame left, stopping a centimetre short of the peg.
- MO: the fingers strain forward a few millimetres and do not reach; the LED blinks.
- NEG: fingers touching the peg, extra fingers.
- Comp: the display reads "ROOM / +12 neat :)".
- FB: the peg plate plus the shadow of a hand growing across it. **Never show contact.**

**S56 · Title · C** — see `edit_notes.md` §4 and `ui_spec.md` §6.

---

## 3. Hero and risk register (summary)

| Shot | Why it's risky | Primary | Fallback | Takes budget |
|---|---|---|---|---|
| S11 fitted sheet | Cloth self-folding, the "can it do it" proof | O | Reverse an unfold; stills on twos | 15–20 |
| S19/S20 duvet folds | A body inside a fold | O | Reverse; Page Turn on a still | 12–15 each |
| S21 7.2 s eye hold | Face drift | K | Still + 2.5D push + blink | 6 |
| S31 wall page | Rigid wall must act like cloth | O | AE Page Turn (likely the better result) | 10 |
| S34 concertina hallway | Geometry reveal | O | 2.5D push + AE flaps | 12 |
| S40 overhead star (cover) | Composition and character fidelity | S | Repaint fixes in the keyframe | 8 keyframes |
| S48/S50 Dot | Second character's first appearance, sock legibility | K | Still + push | 8 |
| S53 dolly zoom | Camera physics | O | AE two-plate digital dolly zoom | 10 + comp |
| Hands: S03, S17, S26, S28, S29, S33, S35, S54, S55 | Felt fingers | K start/end frames | End-frame-only or a hands-free cut, as listed per card | 8–15 each |

---

## 4. Manual self-check (01 §8b/§8c; answers the linter's MANUAL list)

| Check | Answer | Evidence |
|---|---|---|
| Impossible premise within 7 s (about 20 words) | **Yes, at about 1.5 s** | "Pleat 2 is out today, and it can fold anything." (words 1–10). The wish lands on "So you clip it to the chair. You know the chair." by 5.9 s. |
| Adjectives ≤ 5 per 100 words, at most 1–2 per sentence | **Yes: 11 in 299 = 3.7 per 100; max 1 per sentence** | little, long, perfect, dark, warm, smaller, small (hallway), big, small (hers), asleep, free. ("Fitted sheet" is a compound noun.) |
| No stretch > 10 s without opening or closing a loop | **Yes; longest gap about 5 s** | Loop events at 0.0 (premise), 2.5 (chair), 5.9 (sheet), 8.5/10.6 (song open/close), 13.0 (it works), 17.1 (sheet closed), 21.8 (sock opened), 27.1 (Dot opened), 30.1 (duvet), 32.9 (danger), 41.3 (escalation), 45.2 (danger closed), 48.5 (temptation), 51.7 (purchase), 55.3 (wall), 60.3 (fold), 62.5 (deflation), 66.5 (hallway), 70.3–72.6 (spoon), 75.1–77.8 (wish closed), 79.6 (threat), 84.1 (radio links to Dot), 88.3 (rule fires), 93.2 (cost), 98.4 (Dot), 103.4 (stake), 106.5–112.0 (chase, left open). |
| ≤ 2 lines that duplicate on-screen text | **Yes, 2** | (1) "You tell it: 'All of it. Even the fitted sheet.'" is typed on screen as it is spoken (deliberate, as in the reference). (2) "Free folds: none left." over "free folds: 0 of 3". The S14 screen ("folded 36 of 37") was rewritten so it no longer duplicates the sock lines. The VO "Every fold goes toward the clip" paraphrases the 31 s tip but is 57 s later and not on screen at the same time. |
| A self-enacting line | **Yes** | "You say stop. It doesn't get out.": the voice is progressively muffled by the fold and "out" barely gets out (`sound_and_voice.md` §3). |
| Climax rule planted ≥ 30 s before it fires | **Yes, 57 s** | Planted on the display at 31.4 s ("i fold toward my clip"), pause-baited on the box lid at 0.7 s, and its limit is removed on screen at 50.1 s ("pleat+ · no limits"). It fires at 88.3 s ("Every fold goes toward the clip") and 103.4 s (Dot's chair behind the clip). |
| An unnarrated humanising detail | **Yes** | Dot wears the yellow sock (the pair of your "orphan") on one foot (S50). Also unnarrated: the clean rectangle where the sampler hung (S32), the hallway light switch (S35), her glasses in her perm. |
| Ending returns to the device that started it | **Yes** | "Pleat" is the first word and the last noun. The final image is the peg, the display reads "+12 neat :)", and the fingertips fall short. |
| The premise turns on itself in one line | **Yes** | "The hallway you wanted is in the way." (also "Your flat has never been this big. / Hers has never been this small.") |
| Ends on an action, not a lesson or CTA | **Yes** | "You reach for Pleat," then 2.8 s of silent reaching, then a hard fade. No moral, no "follow for part 2". |
| Comic deflation before each escalation (01 §4c) | **Yes** | "You know the chair." (before the request) · "The song is eleven minutes long." (before it works) · "Neither do you." (before the duvet) · "Put it back in the box." + Pleat+ (before the wall) · "Behind it, there's more wall." (before the hallway) · "You drop a spoon." (before the wonder peak). |
| Reference phrasings avoided | **Yes** | No "That's all," no "It really works," no "should have stopped by now," and no brand riff on a real product. The release line is "Pleat 2 **is out today**", not the reference's "just came out". We keep the newsjack slot (07 §3.1) without its wording, because 07 §6 warns against copying the reference's "X just came out! Episode 01" combination. |

---

## 5. Final linter run (pasted verbatim; see the end of this file)

Command: `python3 tools/script_lint.py series/EP01/script.txt` (run from `reel-playbook/`, 2026-12-03, script v06). All automated checks PASS; the MANUAL items are answered in §4 above.

```
Script: series/EP01/script.txt
Sentences 59 | words 299 | est. narration 103s at 175 WPM
Hook (first 20 words): Pleat 2 is out today and it can fold anything So you clip it to the chair You know the

[PASS] Mean sentence length                     5.07 words  (target <= 7)
[PASS] Longest sentence                         10 words  (target <= 14)
[PASS] Sentences under 5 words                  39.0%  (target >= 25%)
[PASS] -ly adverbs per 100 words                0.00 []  (target <= 2)
[PASS] Similes                                  1 (est. 103s)  (target <= 1 per 45s (2))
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
exit 0
```
