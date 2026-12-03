# FOLD HERE · EP01: edit notes (v2, script v07)

**Format:** 1080x1920, 24 fps, Rec.709 / Gamma 2.4. Set the project frame rate before importing (05 §4.4).
- **Runtime:** 2:04.9 (2,998 frames).
- **Shots:** 52 picture shots, one dip to black, and an in-world title.
- **Every in-point:** see `shot_list.md` §1.

**The pace comes from this story, not the reference.** v1 targeted the reference's shot count, ASL and UI share (CRITIQUE B1). v2 drops all three as targets: cut for what each act needs, and accept whatever numbers fall out.

---

## 1. Timeline skeleton (FOLD HERE's own shape)

| Act | Time (s) | % | Shots | ASL | What the act does | Cutting logic |
|---|---|---|---|---|---|---|
| **1. The chair** | 0–26.8 | 21% | S01–S13 (13) | 2.1 s | Hook image at frame 0 → the miracle → the sock that "isn't yours" → Dot as a radio and a warm seam | Brisk, cut on nouns. One reaction after the sheet (S10). The longest hold is the radio wall (3.9 s), because it's the wall that matters later. |
| **2. The duvet** | 26.8–70.2 | 35% | S14–S32 (19) | 2.3 s | The first fold traps you → inside/outside alternation → the paywall holds you hostage → paying makes it worse → you unclip → spring-back flings you → the wish (both walls) → the box | **Inside/outside rhythm:** B3 inside (S18, S20) against the N0 room outside (S19, S22). The comedy lives in the outside shots' stillness (S22 is a 2.8 s hold on a motionless bundle). The snap-back is one frame. |
| **3. More room** | 70.2–89.6 | 16% | S33–S39 (7) | 2.8 s | Clip the radio wall → a silent page → more wall → a hallway → the chair gets a room → touch nothing | **Slower, wider, fewer cuts.** The space is the subject, so let it breathe. S39 is a 4.9 s overhead hold, the episode's longest. |
| **4. The bill** | 89.6–121.6 | 26% | S40–S52 (13) | 2.5 s | The counter → Pleat recedes → the radio turn → "borrowed: next door :)" → the silhouette → Dot (warm) → her room pinching → the run → your hand on Pleat → the tip | UI beats at 89.6, 99.2 and 119.4 carry it muted. Warm and blue alternate (S45 → S46 → S47). The dolly zoom is the only designed camera effect. |
| Tag + title | 119.0–124.9 | 5% | S52 (part) + S53 | — | The silent press, a dip to black, the box-flap title | 2.2 s without VO; 8-frame fade; 7 frames of black; a hard cut into the title |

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
   - **Nouns land on the word:** S04 "bottom", S12 "yours", S13 "wall", S31 "box".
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
8. **Holds where the state is the subject:** S20 (4.5 s), S22 (2.8 s), S31 (3.3 s, the box), S39 (4.9 s). **Snap back fast:** S27 is cut on the "fwap" frame, and the seam glow is gone on that frame.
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
| 0.00–33.30 | **N0** | Base only. S13 keeps the warm seam (#E9B46A) protected. |
| 33.30–35.14 | N0 → **B3** | A 1.8 s ramp inside the locked wide S17; it ends near black |
| 35.14–37.33 (S18) | **B3** | The LED pinprick is keyed out to stay amber |
| 37.33–39.85 (S19) | **N0** + seam glow | A hard cut out. A blueprint glow (#5E82AD, 40%) along the bundle's seams, a power window per seam. **This is the first time we see folded space from outside: blue inside a warm room.** |
| 39.85–44.39 (S20) | **B3** | Hard cut in |
| 44.39–58.20 | N0 + seam glow | S22, S25: the glow brightens to 60% after the fold resumes |
| 58.20 | **N0** | The seam glow is gone in **1 frame** on the "fwap" |
| 72.81–74.81 | N0 → **B1** "first fold" | A 2.0 s ramp as the page starts. Red gain −12%, mids toward #4A6688, saturation ×1.2, blacks −0.03. Permanent. |
| 77.23–79.23 | B1 → **B2** "blueprint" | A 2.0 s ramp. Hue to Prussian, saturation ×1.8, blacks crushed, p95 0.60. Crease-glow pass on folded seams (#DCE6F0, 1–2 px, 20%). |
| 79.23–112.99 | **B2**, deepening | −0.2 stops per 10 s |
| 96.61–99.23 (S43) | B2 + **warm seams** | A warm light pass (#E9B46A) through the ripple seams: Dot's lamp inside your blue hallway |
| 101.65–103.97 (S45) | B2 + **W backlight** | The far wall glows warm from behind. The silhouette layer at 85% density. |
| 103.97–107.15 (S46), 110.24–112.99 (S48) | **W** | Base +150 K. **Never under the State clip.** Only the peg-bulge glow and S48's cheek line get blue. |
| 107.15–110.24 (S47) | W → W + blue creep | A blue light-wrap along the mesh-pinch creases, 0% → 40%: **blue entering the warm room** |
| 112.99–121.63 | **B2 max** | — |
| 121.92–124.92 (S53) | **N0** (the box flap) | Ungraded warm kraft. The episode ends back in the room's colour, on the product. |

**QC per state** (03 §5): check at phone size.
- N0 never clips above #E4D5B8.
- In B2, protect the red gown with a qualifier (desaturated about 30%) so it stays red against the blue.

---

## 4. Title and tag

| Time (s) | Event |
|---|---|
| 119.40 | S52 in: your fingers on the jaws; the tip refreshes at 119.6 |
| 120.8 | The spring gives 1 mm (first creak) |
| 121.30–121.63 (8 frames) | S52 fades to black; the riser cuts hard at 121.63 |
| 121.63–121.92 (7 frames) | Black, true silence |
| 121.92 | **Hard cut** into the box-flap title (`ui_spec.md` §6). Motif note 1. |
| 121.92–124.42 | Hold with a 1% push; motif notes 2–4 |
| 124.42–124.92 | The flap folds along its dashed line (12 frames); card crease SFX |
| 124.92 | Hard end. **No end card and no CTA.** The "next episode" line lives in the caption only when EP02 is finished (`publish_kit.md` §1). |

---

## 5. Safe zones (05 §4.5; estimate, recheck on a phone)

- Keep faces, display text, the sock and the silhouette out of the top 250 px, the bottom 480 px and the right 150 px.
- **S01** (the hook frame and default cover): her face between y = 900 and 1350; the peg in her hand inside the 4:5 crop.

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

  If any answer fails for 2 of 3 viewers, fix the picture or UI for that beat before posting.
