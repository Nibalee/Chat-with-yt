# FOLD HERE · EP01: edit notes

- **Format:** 1080x1920, 24 fps, Rec.709 / Gamma 2.4. The project is set up per 05 §4.4: set the frame rate before you import anything.
- **Runtime:** 1:58.3 (2,839 frames).
- **Shots:** 55 picture shots, one dip to black, one title. See `shot_list.md` §1 for every in-point.

---

## 1. Timeline skeleton (adapted from 05 §4.1)

| Section | Time (s) | % | Shots | ASL | Must contain (and where it is) |
|---|---|---|---|---|---|
| **Cold open + ask** | 0–17.1 | 14% | S01–S10 (10) | 1.7 s | VO on frame 0. First cut at 0.62 s on "Pleat 2". The request typed on screen (S05). The waiting beat (S06–S07). The miracle chain (S08–S10). |
| **Miracle + the plant** | 17.1–32.9 | 13% | S11–S18 (8) | 2.0 s | Hero fold (S11), then the **reaction CU** (S12). The sock loop opens (S13–S15). Dot is established by sound and the shared wall (S16). **The tip (S18)**. |
| **First fold: state change** | 32.9–48.5 | 13% | S19–S23 (5) | 3.1 s | Suck-out → crease hit → **grade ramp inside the locked wide S20** → cut on black to the ECU → **7.2 s hold** (S21) → UI → **1-frame snap back** (S23). |
| **Complication** | 48.5–55.3 | 6% | S24–S27 (4) | 1.7 s | The ironic line contradicted by picture (S24 → S25 over the 1.6 s pause). The limit, then the new control (the wheel). |
| **Experiments** | 55.3–79.6 | 21% | S28–S40 (13) | 1.9 s | **Grade step B1 at 60.3 (permanent)**. The silent wall fold. The deflation. **Step B2 at 66.5**. The physical-comedy chain (switch, spoon, echo). **Wonder hold S40 (3.5 s)**. |
| **Escalation** | 79.6–106.5 | 23% | S41–S51 (11) | 2.4 s | The wheel turning by itself. The reaction chorus (S42, S44: the same face at the same angle, lids rising). The rule restated by picture (S45). The S28 reprise (S46). **Dot revealed before the VO (S49)**. Warm against blue (S48/S50). |
| **Chase + tag** | 106.5–118.3 | 10% | S52–S55 + title | 2.1 s | Run, dolly zoom, lunge. **2.8 s silent reach, no payoff.** Fade 8 frames, 7 frames of black, title (1 s fade, 2 s hold). |

**Against 05's targets:**
- Grade shift #1 lands at 30% of runtime (target about 28%).
- Snap back lands at 40% (about 35%).
- Permanent steps land at 51% and 56% (about 47% and 62%). B2 comes early because the hallway is the wonder.
- The two holds of 5 s or longer (S21) plus S40, the long wonder hold, are the only places the cutting stops.
- Fifteen pure-UI shots in the reference against 8 here; UI is front-loaded (6 of 8 before 0:51).

---

## 2. Cutting rules for this episode (05 §3, applied)

1. **Lay the final VO first.** Mark every sentence onset and key noun from a Whisper word-timestamp pass. Conform every in-point in `shot_list.md` to the real read: the table is scratch timing.
2. **Cut on sentence onsets.**
   - **Nouns land on the word:** S02 "Pleat 2", S13 "sock", S16 "wall", S36 "spoon".
   - **Actions follow the VO by 0.4–1.0 s:** S03 clip, S17 clip, S28 clip, S39 lie down.
   - **Spectacle comes 1–2 s before the VO:**
     - S11: start the sheet rising 0.5 s before "The fitted sheet".
     - S31: the wall starts peeling 0.6 s before "The wall folds".
     - S49: Dot is visible in the slit 0.8 s before "Dot".
3. **A reaction after every spectacle:** S11 → S12; S19/S20 → S21; S34 → S35 (hand on the switch is the reaction); S40 → S42; S48 → S49/S50.
4. **Trim every generated clip to its clean window.** Drop the first 0.3 s, and cut before faces, hands or felt fibres start to drift (05 §4.2). Felt drifts slowly, so the window is usually 3–4 s.
5. **Hard cuts only.** One dip to black at the end. No designed transitions. The "e-paper refresh" belongs to the UI, not the edit.
6. **Picture and VO split the work.**
   - Never show what the line says when you can show what it *doesn't* say: S07 (cereal), S12 (hand in box), S32 (clean rectangle), S35 (light switch), S50 (sock).
   - The two duplications are deliberate (S05 typed request, S22 free folds).
7. **No burned-in captions** (05 §4.6). Turn on platform auto-captions and correct them before posting: "Pleat", "duvet", "Dot".
8. **Stop cutting when the state changes:** S20 (3.1 s locked) and S21 (7.2 s). **Snap back fast:** S23 is cut on the "fwap" frame, and the grade is N0 on that frame.
9. **Speed:** no speed ramps and no optical-flow slow motion. Slowness is generated or comes from the puppet's acting.
10. **Step-frame "on twos" test:** after picture lock, test S07, S12 and S44 on twos (Resolve retime "nearest", 12 fps held to 24, a 0.3 px wobble). Adopt it series-wide only if three viewers prefer it blind. Default is **off**. See the master playbook, resolved conflict R9.

---

## 3. Grade states (03 §2.2 recipe; values from the bible §5.4)

**Node structure (Resolve):**
- **Base** (group pre-clip): the series look.
  - Lift blacks to 0.06–0.10.
  - Roll highlights so p95 ≤ 0.78 with a cream cap at #E4D5B8.
  - Saturation 0.45.
  - Slight warm/olive shift.
- **State** (an adjustment clip on V3, keyframed): the fold dial.
- **Grain** (last, over everything, UI included): 35 mm, 1.5%.

**UI composites** sit on V2, under the State adjustment clip only for their plate. Pre-comp each UI insert with its plate already graded to the shot's state, so the display stays N0 and the wood around it carries the state.

| Range (s) | State | How it moves |
|---|---|---|
| 0.00–35.90 | **N0** | Base only |
| 35.90–37.89 | N0 → **B3** | **Ramp inside the locked wide S20**, over 2.0 s with an ease-in. Exposure −2.5 stops, hue to Prussian, saturation down to monochrome. The last frames of S20 are near black. |
| 37.89–45.10 | **B3** | Held. Only the LED reflection is warm; key it out of the state so it stays amber. |
| 45.10–46.82 | (UI, N0 plate darkened) | — |
| 46.82 | **N0** | **1-frame exit** on the "fwap" cut |
| 60.27–62.27 | N0 → **B1** | Ramp 2.0 s, starting as the wall starts to peel. Pull red gain 12%, mids toward #4A6688, saturation ×1.2, blacks −0.03. **Permanent.** |
| 66.52–68.52 | B1 → **B2** | Ramp 2.0 s. Hue to Prussian, saturation ×1.8, blacks crushed, p95 0.60. Add the **crease-line glow** pass: #DCE6F0, 1–2 px, 20%, on folded seams only, tracked or painted. |
| 68.52–106.47 | **B2**, deepening | Exposure −0.2 stops per 10 s (about −0.8 stops by 106 s) |
| 95.60–98.39 (S48), 101.47–103.40 (S50) | **W** (Dot's room) | Base only, slightly warmer (+150 K). **Never apply the State clip to these shots.** In S50 only the crease line on the rug gets a B2 window. |
| 98.39–101.47 (S49) | B2 with a **W window** | Power window on the buttonhole slit, warm inside |
| 103.40–106.47 (S51) | W → W + blue leak | A blue light-wrap from the creases, rising from 0% to 35%. **This is the climax image: blue entering the warm room.** |
| 106.47–115.00 | **B2 max** | — |
| 115.29–118.29 | Title, B3 palette | — |

**QC per state** (03 §5): check at phone size.
- N0 must not clip anywhere above #E4D5B8.
- B2 must keep the red gown readable as red: protect it with a qualifier, desaturated about 30%. Her red against the blue is the series silhouette.

---

## 4. Title card and the tag

| Frames | Event |
|---|---|
| 112.20 (S55 in) | Silent reach begins; riser |
| 114.67–115.00 (8 frames) | Opacity of S55 down to 0 (dip to black); the riser cuts hard at 115.00 |
| 115.00–115.29 (7 frames) | Black, true silence |
| 115.29–116.29 (24 frames) | FOLD HERE title fades up; the dashed fold line draws along its diagonal in the first 14 frames; motif note 1 |
| 116.29–118.29 (48 frames) | Hold; motif notes 2–4 |
| 118.29 | Hard end. **No end card, no "follow for part 2", no CTA.** (07 §3.6: the CTA lives in the caption and pinned comment.) |

Title spec: `ui_spec.md` §6.

---

## 5. Safe zones (05 §4.5; estimate, recheck on a phone)

- Keep faces, the display text and the sock out of:
  - the **top 250 px**
  - the **bottom 480 px**
  - the **right 150 px**
- S40 (cover) is composed with your body centred between y = 420 and y = 1400.
- The 4:5 grid crop (1080x1350, centred) must contain the whole star shape.

---

## 6. Export and QC gate

- Deliver per 05 §4.4: MP4 H.264 High, 1080x1920, 24 fps, 16–20 Mbps VBR 2-pass, AAC 48 kHz 320 kbps.
- Loudness −14 LUFS, true peak ≤ −1 dBTP (`sound_and_voice.md` §6).
- Run the 05 §5 anti-slop editing checklist and the 06 §8.3 publish gate.
- **Also** watch once muted at phone size and confirm that these read from picture alone:
  - the timer jump (S06)
  - the clean rectangle (S32)
  - the distant spoon glint (S38)
  - the yellow sock on Dot's foot (S50)
