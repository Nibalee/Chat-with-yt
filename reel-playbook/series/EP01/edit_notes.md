# FOLD HERE · EP01: edit notes (v3, script v08)

**Format:** 1080x1920, 24 fps, Rec.709 / Gamma 2.4. Set the project frame rate before importing (05 §4.4).
- **Runtime:** 2:01.2 (2,908 frames).
- **Shots:** 54 picture shots plus a 0.6 s insert reusing the S46 plate (56 picture segments), one dip to black, and an in-world title.
- **Every in-point:** see `shot_list.md` §1.

**The pace comes from this story, not the reference.** v1 targeted the reference's shot count, ASL and UI share (CRITIQUE B1). v2 drops all three as targets: cut for what each act needs, and accept whatever numbers fall out.

---

## 1. Timeline skeleton (FOLD HERE's own shape)

| Act | Time (s) | % | Shots | ASL | What the act does | Cutting logic |
|---|---|---|---|---|---|---|
| **1. The chair** | 0–26.3 | 22% | S01a–S13 (14) | 1.9 s | Hook image at frame 0 → the miracle → the sock that "isn't yours" → Dot as a radio and a warm seam | Brisk, cut on nouns. One reaction after the sheet (S10). The first cut comes at 1.1 s, on the sock landing (S01a → S01b). The longest hold is the radio wall (3.4 s, trimmed to the VO tail), because it's the wall that matters later. |
| **2. The duvet** | 26.3–66.7 | 33% | S14–S32 (20) | 2.0 s | The first fold traps you → inside/outside alternation → the paywall holds you hostage → paying makes it worse → you unclip → spring-back flings you → the wish (both walls) → the box | **Inside/outside rhythm:** B3 inside (S18, S20a) against the N0 room outside (S19, S20b, S22). "The word doesn't get out." plays over the room from the door (S20b), and S22 returns to that identical frame: the comedy lives in the room's stillness (S22 is a 2.5 s hold on a motionless bundle). The snap-back is one frame. **Don't let "Including you." play as an ending:** Dot's radio murmur holds under it (S28). |
| **3. More room** | 66.7–85.2 | 15% | S33–S39 (7) | 2.6 s | Clip the radio wall → a silent page → more wall → a hallway → the chair gets a room → touch nothing | **Slower, wider, fewer cuts.** The space is the subject, so let it breathe. S39 is a 4.1 s overhead hold, the episode's longest. |
| **4. The bill** | 85.2–117.9 | 27% | S40–S52 + S52i (15 segments) | 2.2 s | The counter → Pleat recedes → the radio turn → "borrowed: next door :)" → the silhouette → Dot (warm) → her room pinching → the run → your hand on Pleat, pulling → the tip → the pull reaches Dot (S52i) | UI beats at 85.2, 94.9 and 115.0 carry it muted; S52i carries the cost. Warm and blue alternate (S45 → S46 → S47). The dolly zoom is the only designed camera effect. |
| Tag + title | 114.7–121.2 | 5% | S52 (part), S52i + S53 | — | The silent pull, the 0.6 s Dot insert, a dip to black, the box-flap title | 2.9 s without VO (including the insert); 8-frame fade; 7 frames of black; a hard cut into the title |

**Picture–sound shape:**
- Act 2 is the longest act on purpose. It teaches every rule the ending needs, and it teaches them physically:
  - fold toward the clip
  - inside a fold you can't call out
  - Pleat+ has no limits
  - unclipping springs everything back at once
- Act 4 spends none of its time on explanation.

---

## 2. Cutting rules for this episode (05 §3, applied)

1. **Lay the final VO first.** Mark every sentence onset and key noun from a Whisper word-timestamp pass, then conform `shot_list.md` to it.
2. **Cut on sentence onsets.**
   - **Nouns land on the word:** S01b "anything" (the cut is on the sock landing, just before), S04 "bottom", S12 "yours", S13 "wall", S20b "word", S31 "box".
   - **First cut at 1.1 s, not ≤ 0.7 s** (master playbook rule 10). A deliberate EP01 exception: frame 0 is a sight gag that needs about a second to read, and the sock landing gives the cut its motion. Do not trim it shorter than the landing.
   - **Actions follow the VO by 0.4–1.0 s:** S02, S14, S33 clips; S37 switch.
   - **Spectacle leads the VO:**
     - S09: the sheet starts lifting 0.5 s early.
     - S34: the page starts peeling 0.6 s early.
     - S45: the silhouette shows 0.6 s before "Dot".
3. **A reaction after each spectacle:**
   - S09 → S10
   - S16/S17 → S18 (inside)
   - S27 → S28 (the landing)
   - S36 → S37 (the switch)
   - S39 → S42
4. **Inside/outside rule (Act 2):** an inside shot (B3) always cuts to an outside shot (N0) on a hard cut, with no ramp. The ramp happens once, in S17.
5. **Hard cuts only.** One dip to black. No transitions. The e-paper refresh belongs to the UI.
6. **Picture and VO split the work.** Never illustrate what the line says when you can show what it doesn't:
   - S05 (the jumper)
   - S11 (the meter)
   - S22 (the radio still playing next door)
   - S37 (the switch)
   - S46 (the sock and the peg bulge)
7. **No burned-in captions** (05 §4.6). Use corrected platform captions: check "Pleat", "duvet", "Dot", "Pleat Plus", "1982".
8. **Holds where the state is the subject:** S22 (2.5 s), S31 (3.3 s, the box), S39 (4.1 s). S20 is no longer a hold: 1.3 s inside, then out to the room. **Snap back fast:** S27 is cut on the "fwap" frame, and the seam glow is gone on that frame.
9. **No speed ramps or optical-flow slow motion.**
10. **"On twos" test:** after picture lock, test it on S10, S32 and S42. It is **off** unless 3 of 3 blind viewers prefer it (master playbook R9).

---

## 3. Grade states (03 §2.2 recipe; values in the bible §5.4)

**Resolve node structure**
- **Base** (group pre-clip): lift blacks to 0.06–0.10; p95 ≤ 0.78 with a cream cap at #E4D5B8; saturation 0.45.
- **State** (an adjustment clip on V3): the fold dial.
- **Grain** last, over everything: 35 mm, 1.5%. This is **the only grain**: FH_STYLE_v2 prompts carry none (CRITIQUE Test 6).
- **UI plates:** pre-graded per shot; the display stays N0.

| Range (s) | State | How it moves |
|---|---|---|
| 0.00–32.60 | **N0** | Base only. S13 keeps the warm seam (#E9B46A) protected. |
| 32.60–34.24 | N0 → **B3** | A 1.6 s ramp inside the locked wide S17; it ends near black |
| 34.24–36.43 (S18) | **B3** | The LED pinprick is keyed out to stay amber |
| 36.43–38.95 (S19) | **N0** + seam glow | A hard cut out. A blueprint glow (#5E82AD, 40%) along the bundle's seams, a power window per seam. **This is the first time we see folded space from outside: blue inside a warm room.** |
| 38.95–40.27 (S20a) | **B3** | Hard cut in |
| 40.27–42.59 (S20b) | **N0** + seam glow | Hard cut out to the room from the door; the bundle's glow is smaller in frame. Same grade as S22 (it is the same plate). |
| 42.59–54.64 | N0 + seam glow | S22, S25: the glow brightens to 60% after the fold resumes |
| 54.64 | **N0** | The seam glow is gone in **1 frame** on the "fwap" |
| 69.25–71.25 | N0 → **B1** "first fold" | A 2.0 s ramp as the page starts. Red gain −12%, mids toward #4A6688, saturation ×1.2, blacks −0.03. Permanent. |
| 73.67–75.67 | B1 → **B2** "blueprint" | A 2.0 s ramp. Hue to Prussian, saturation ×1.8, blacks crushed, p95 0.60. Crease-glow pass on folded seams (#DCE6F0, 1–2 px, 20%). |
| 75.67–108.63 | **B2**, deepening | −0.2 stops per 10 s |
| 92.25–94.87 (S43) | B2 + **warm seams** | A warm light pass (#E9B46A) through the ripple seams: Dot's lamp inside your blue hallway |
| 97.29–99.61 (S45) | B2 + **W backlight** | The far wall glows warm from behind. The silhouette layer at 85% density. |
| 99.61–102.79 (S46), 105.88–108.63 (S48), 116.44–117.04 (S52i) | **W** | Base +150 K. **Never under the State clip.** Only the peg-bulge glow and S48's cheek line get blue. S52i uses the S46 grade exactly, so the insert reads instantly as "her room". |
| 102.79–105.88 (S47) | W → W + blue creep | A blue light-wrap along the mesh-pinch creases, 0% → 40%: **blue entering the warm room** |
| 108.63–116.44, 117.04–117.87 | **B2 max** | — |
| 118.16–121.16 (S53) | **N0** (the box flap) | Ungraded warm kraft. The episode ends back in the room's colour, on the product. |

**QC per state** (03 §5): check at phone size.
- N0 never clips above #E4D5B8.
- In B2, protect the red gown with a qualifier (desaturated about 30%) so it stays red against the blue.

---

## 4. Title and tag

| Time (s) | Event |
|---|---|
| 115.04 | S52 in: your fingers close round the peg (the S26 grip) and start to pull; the wallpaper tents toward you; the tip refreshes at 115.24 |
| 116.44–117.04 | **S52i insert** (the S46 plate, W): the bulge behind Dot's headrest jerks toward the wall with your pull; her sleeping head nods |
| 117.04 | Cut back to your hand, still pulling, the tip still up; the riser peaks at 117.44 |
| 117.54–117.87 (8 frames) | S52 fades to black; the riser cuts hard at 117.87 |
| 117.87–118.16 (7 frames) | Black, true silence |
| 118.16 | **Hard cut** into the box-flap title (`ui_spec.md` §6). Motif note 1. |
| 118.16–120.66 | Hold with a 1% push; motif notes 2–4 |
| 120.66–121.16 | The flap folds along its dashed line (12 frames); card crease SFX |
| 121.16 | Hard end. **No end card and no CTA.** The "next episode" line lives in the caption only when EP02 is finished (`publish_kit.md` §1). |

---

## 5. Safe zones (05 §4.5; estimate, recheck on a phone)

- Keep faces, display text, the sock and the silhouette out of the top 250 px, the bottom 480 px and the right 150 px.
- **S01a** (the hook frame and default cover): her face between y = 900 and 1350; the peg in her hand inside the 4:5 crop and sharp enough for the S01b 4x crop (render the keyframe at 2160x3840).

---

## 6. Export and QC gate

- **Export:** MP4 H.264 High, 1080x1920, 24 fps, 16–20 Mbps VBR 2-pass, AAC 48 kHz 320 kbps. −14 LUFS, true peak ≤ −1 dBTP.
- **Checklists:** run the 05 §5 and 03 §5 anti-slop checklists and the 06 §8.3 publish gate.
- **Muted test at phone size, 3 strangers, no captions.** After viewing, each one must be able to answer:
  1. What does the peg do?
  2. Why did the duvet open?
  3. Where is the hallway's space coming from?
  4. Who is behind the far wall?
  5. What happens if she unclips it?
  6. In the last shot, is she buying more or pulling Pleat off? (Added for the re-review's R1: S52 must read as the S26 pull, not the S23 squeeze.)

  If any answer fails for 2 of 3 viewers, fix the picture or UI for that beat before posting.
