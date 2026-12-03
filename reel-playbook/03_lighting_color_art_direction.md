# 03 · Lighting, colour and art direction

Role: Director of Photography / Art Director.
Subject: @eliotroom, "Fable 9 just came out! Episode 01" (IG reel, 1080x1920, 24 fps, 128.94 s, 53 detected shots).
Goal: reverse-engineer the look well enough to make an original series at the same craft level with AI image/video tools, without slop and without copying the creator or anyone's trade dress.

**Evidence convention.** **[O]** means OBSERVED: measured or directly visible in a cited frame. **[I]** means INFERRED: my professional read, a likely production method, or a recommendation. Timestamps are in seconds from the start of the reel.

### Evidence produced for this chapter

Durable copies in the repo, `reel-playbook/assets/03_look/`:
- `grade_curve.png` shows the mean frame colour as a barcode, plus luma (mean, p5 and p95), saturation, and warmth (R/B) over time.
- `palettes_kmeans.png` shows k-means palettes (k=7) for each look state.
- `per_second_grade.csv` gives luma mean/p5/p95, mean saturation and R/B for every second.
- `scripts/` holds `stats.py`, `palettes.py`, `chart.py`, `motion.py` and `cammove.py`. Their paths point at the scratch folder, so edit `R=` before you re-run them.

Scratch evidence, which a reboot may clear. Root: `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/look/`
- `frames/f_<sec>.png` are 42 full-resolution stills (for example `f_16.5.png`, `f_41.0.png`, `f_128.5.png`).
- `crops/`:
  - `red_transition.png` (36.0–46.0 s), `red_strip.png`
  - `amber_strip1.png` (80–90 s), `amber_strip2.png` (100–121 s)
  - `macro_strip.png` (22.5–73.5 s), `ui_strip.png` (1.2–78.5 s), `misc_strip.png`
  - `c0_keyboard_hands.png`, `c18_hand.png`, `c41_eye_linework.png`, `c60_ui_detail.png`, `c66_mug_hands.png`
  - `c73_face_grain.png`, `c85_fly.png`, `c90_floor_dapple.png`, `c105_wall_break.png`, `c110_megan.png`
- `frames4fps.npy` and `stats4fps.json` hold the raw 4 fps analysis data.

---

## 1. Findings

### 1.1 Colour and grade

**The grade curve** (`grade_curve.png`, `per_second_grade.csv`):

| Look state | Time (s) | Mean luma | p5 (blacks) | p95 (highs) | Mean sat* | R/B warmth |
|---|---|---|---|---|---|---|
| A. Normal warm room | 0–37 and 46–61 (non-UI) | 0.25–0.45 | **0.07–0.10 (lifted)** | 0.52–0.77 | 0.40–0.55 | 1.7–2.4 |
| B. UI screen inserts | 5–7, 10–15, 19–20, 29–30, 48–60, 77–79 | 0.55–0.69 | 0.09–0.11 | **0.77–0.78** | 0.34–0.45 | 1.4–1.6 |
| Transition: lights die | 37.9 → 39.9 | 0.20 → 0.02 | 0.00 | 0.50 → 0.09 | rises | 2.6 → 8.0 |
| C. Deep red time-stop | 40–45 | **0.07–0.10** | 0.00–0.04 | 0.13–0.16 | 0.85 | 6.3–6.6 |
| Snap back | 45.5–46 | 0.25 | 0.02 | 0.57 | 0.62 | 2.2 |
| D. "A shade redder" (dial at step 1) | 61–76 | 0.20–0.32 | 0.02–0.11 | 0.38–0.69 | 0.50–0.74 | 1.9–3.4 |
| E. Amber-red slow time (dial up) | 80–125 | 0.12–0.30 | **0.00–0.05 (crushed)** | 0.30–0.60 | **0.78–0.91** | 3–8, climbing |
| F. Title card | 126–129 | 0.02–0.04 | 0.00 | 0.07 | 0.96 | 11 |

\*HSV saturation is inflated in very dark frames, because near-black pixels with small RGB differences score high. Read C and F as "monochrome red", not as "vivid".

**Key grade facts:**
- **[O] Highlights never clip.** Across all 129 seconds, per-second p95 luma tops out at about 0.78, and the 99.9th percentile is about 0.84 even on the bright UI screens (`f_49.0`, `f_60.0`). Whites render as warm paper, not white. The brightest UI cream sits around **#E1C3A5**.
- **[O] In the normal state the blacks are lifted.** p5 holds at about 0.07–0.10, so the shadows are soft brown, never ink. **The red states crush the blacks** (p5 is about 0.00), and that change is part of the state signal.
- **[O] The normal state contains no cold tones.** The only cool notes are the blue-grey bedspread (lit **#5B5460**, shadow **#151E33**, `f_66.5`) and the foliage outside the window. Even the monitor reads cream (**#D3CBA9** in the wide at `f_35.0`), never blue LCD white.
- **[O] Warmth climbs inside state E.** R/B goes from about 5 (80–85 s) to about 8 (92–95 s and 102–103 s), so the grade escalates as the dial is turned further. State D (61–76) is a gentle preview: the voice-over says "the light goes a shade redder", and R/B rises from 1.5 to about 3.

**Palettes** (k-means, k=7, pixel share in brackets; see `palettes_kmeans.png`):

| State | Swatches, dark → light |
|---|---|
| A. Normal warm room | #1E130B (16%) · #402D1C (18%) · #613F27 (21%) · #7C5238 (16%) · #9A6D4E (13%) · #BC8F70 (7%) · #D8BC9D (9%) |
| B. UI screens | #26180F (16%, bezel/room) · #55361E · #6D4E35 · #9F6541 · #B68C6A · #C9A987 · **#DCBE9C (58%, screen cream)** |
| C. Deep red time-stop | #050000 (18%) · #280705 (20%) · #420C0A (22%) · **#56120E (31%)** · #6D1815 (7%) · #724A30 · #A4886C |
| D. Shade redder | #1C0D07 · #3A2218 · #62311B · #564D53 (bedspread) · #845031 · #A17358 · #C9A087 |
| E. Amber-red slow time | #110201 · #390F04 · #582009 · **#722F11** · **#893E1A** · #A15530 · #CE7C4F |
| F. Title card | #030000 · #100100 · #1E0300 · #310601 · centre glow **#3D0700** · type #FEEAD8 · rule #DB815E |

Sampled hero colours ([O]; "lit" is the 80th-percentile luma of the region, "shadow" is the 20th):

| Element | Hex | Source frame |
|---|---|---|
| Face, lit / shadow | #AD7C61 / #512F21 | 16.5 |
| Nose and cheek rouge | #A35A42 | 16.5 |
| Hair | #281B17 | 16.5 |
| Sweater, olive green | lit #514D3A / shadow #2C2618 (strongly desaturated) | 16.5 |
| Shirt collar | #AC998D | 16.5 |
| Red mug | lit #864F41 / shadow #621E15, mid #76251A | 8.5 |
| Desk wood | lit #93634A / shadow #391D0F | 0.3 |
| Plaster wall | lit #B39578 / shadow #5F3C20 | 0.3 |
| Window foliage | lit #BFB177 | 35.0 |
| UI cream | #E1C3A5 | 49.0 |
| UI coral accent | about #C0613A | 49.0, 60.0, 78.5 |
| UI body text | warm grey-brown #59422B to #6E6258 | 60.0 |
| Skin in state E | #873112 | 82.5 |
| Wall in state E | #7C2E0A | 90.5 |
| Skin in state C | #4D0F0E | 44.0 |

**Hue logic [O, computed from the palettes]:**
- Normal-state midtones sit at about 23–28° hue with low-to-medium saturation (tan, umber).
- State E keeps roughly the same hue (about 19–20°, red-orange) but pushes saturation and suppresses green and blue.
- State C rotates to about 3° (true crimson) and drops 2–3 stops of exposure.

So the "red" is built from **saturation plus a channel squeeze**, not from a new hue in E. Only C actually changes hue.

**How colour encodes story state [I, strongly supported]:**
1. **Warm tan, lifted blacks, soft highlights** means *normal reality*: safe, mundane, a late-afternoon room.
2. **Cream and coral flat screens** mean *the machine speaks*. These are the brightest, least saturated frames in the reel, so each UI insert works as a visual "breath" and a brightness spike (luma 0.55–0.69, against 0.25–0.45 for the room).
3. **Red equals time bending, and redness is a dial.** Step 1 (61–76 s) is "a shade redder". Step 2+ (80–125 s) is amber-red with crushed blacks and about 0.85 saturation. Full stop (40–45 s) is near-black crimson monochrome. Saturation and darkness track the magnitude of the rule-break, which is an elegant one-variable colour script.
4. **The title card** re-uses state C's black-red and the wall crack from 99–122 s, so the brand frame is the "rule broken" state.
5. **[O] The look returns to normal in one frame.** At 45.5→46 s ("everything comes back at once") the image jumps from crimson to normal in a single cut, while entry into red took about 2 s (37.9→39.9). Slow in, instant out.

### 1.2 Lighting, by recurring setup

| Setup | Key | Quality | Colour temp (look) | Fill / contrast | Practicals | Rim/back | Evidence |
|---|---|---|---|---|---|---|---|
| **Wide room** (desk, chair, window) | [O] Window sun from frame-right and behind the character | [O] Hard sun patches on the desk top and floor; soft wall bounce elsewhere | [I] Golden hour, ~3200–3800 K look; walls bounce amber | [O] Shadows open (p5 0.07–0.10). [I] Overall key:fill ~3:1 | [O] Window (foliage bokeh, yellow leaf highlights); monitor reads as a dim cream panel with no blue cast or visible face spill | [O] Window edge-lights the sweater shoulder and hair | f_0.3, f_35.0, f_46.5, f_80.5 |
| **Face close-ups** | [O] Large soft source about 30–45° off-axis and slightly high. The key side changes between shots (frame-left at 16.5, frame-right on the nose ridge at 73.5) | [O] Very soft: graded terminator, no hard nose shadow | [I] Warm ~3400 K key against a darker umber wall | [O] Face lit #AD7C61 vs shadow #512F21 is about 6:1 linear (2.7 stops), including form shadows. [I] Cheek-plane key:fill ~3:1 | [O] Background wall soft-focus umber #694932 | [O] Strong hair rim: flyaway fibres glow on the head top (16.5); sweater fuzz halo | f_16.5, f_33.0, f_61.5, f_73.5 |
| **Backlit profile** (drinking) | [O] Window directly behind; the face is lit by bounce | Soft | Warm, with green-gold foliage bokeh | [I] Low contrast, fill-heavy | Window as background with large round bokeh discs | [O] Edge glow on nose and lip | f_8.5 |
| **Macro inserts** (PCB, glass, mug, hand) | [O] Low raking warm light across the desk, which picks out wood grain and scratches | [O] Semi-hard: crisp speculars on glass edges and wire insulation; soft overall | Warm | [O] Dark falloff into the background (desk shadow #391D0F) | None in frame | [O] Glass rims and bubbles catch edge highlights | f_22.5, f_24.5, f_31.5, f_64.5, f_69.0 |
| **UI screens** | [O] Self-lit screen, even, with no hotspot | Flat | [O] Warm-cream white point #E1C3A5, never above ~0.84 luma | n/a | [O] The bezel is lit by room spill: black paint chipped to orange-brown underlayer (`c60_ui_detail.png`) | none | f_1.2, f_49.0, f_60.0, f_78.5 |
| **Deep red (C)** | [O] Room lights die over about 2 s. The monitor is the last source alive (38.6–39.2), then the eye ECU sits in a single red wash | [O] Soft, flat, monochrome | [O] Crimson, about 3° hue | [O] p95 0.15, crushed | [O] The **eye catchlight is a red rectangle**, i.e. a monitor reflection, which motivates the source | none | f_38.5, f_39.5, f_41.0, f_44.0, `red_transition.png` |
| **Amber-red (E)** | [O] **Same geometry as normal**: window sun still throws pane-shaped dapples on the floor and on the chair seat | Hard sun plus soft bounce | [O] Red-orange (R/B 5–8) | [O] Crushed blacks, higher saturation | Window | [O] The fly's wings are backlit and translucent | f_90.5, `c90_floor_dapple.png`, f_85.5 |

**The dapple** [O]. It has two components:
1. A **window-pane pattern**: rectangular sun patches split by the mullions on the floor and chair (`c90_floor_dapple.png`, f_96.0, f_121.5).
2. **Leaf breakup** on the desk top and wall at 0.3 and 34–37 s: soft-edged irregular blobs, which reads as a foliage cookie between the sun and the window.

Outside the window, the foliage is rendered as yellow-green bokeh points (f_35.0, f_46.5).

[I] Lighting the red states as a *grade over unchanged physical light*, rather than as relit scenes, is what keeps continuity believable: the sun patches stay where they were and only the colour response changes. For our pipeline, that means generating the scene once in the neutral state and doing the colour shift in post, rather than prompting "red light". See §2.2.

### 1.3 Lens and camera

**Focal feel** [I]:
- Wides behave like a ~28–35 mm full-frame equivalent at puppet scale. Window verticals stay straight and the desk shows mild perspective (f_0.3, f_35.0).
- Face CUs behave like ~75–100 mm: no nose distortion despite the long nose (f_16.5, f_73.5).
- Inserts read as macro at 1:2 to 1:1 (f_22.5, f_31.5, f_85.5).

**Depth of field.** These are the miniature cues:
- [O] Window bokeh discs are large and round (f_8.5, f_84.3). The fly shot (85.5) has a fully melted background.
- [O] In macro inserts the focus falls off within a few millimetres of prop depth. The back rim of the glass is already soft at 24.5.
- [O] Wides keep moderately deep focus (desk, chair and character all acceptably sharp at f_35.0), and only the window exterior goes soft.
- [I] The mix is "deep-ish wides, razor-thin inserts". That is exactly how real stop-motion is shot (stopped-down wides, macro inserts), and it is more convincing than the uniform tilt-shift blur that AI often fakes.

**Camera height** [O]:
- Wides sit around seated-character chest or eye height, looking slightly down onto the desk top.
- Inserts sit at desk-surface level.
- In state E the camera drops to the floor: shoes at 89 s, the chair at 96 s, and the floor-level wide at 90.5 s.
- An overhead-ish dollhouse wide shows the whole room with the ceiling (90.5, 117–122 s).

**9:16 framing** [O]:
- The character sits in the right third with the monitor cropped at frame-left (f_0.3, f_35.0), which builds the frame as a "him + machine" diptych.
- Head in the top third, hands on the desk in the lower third.
- Faces are frame-filling with the crown cropped (16.5).
- UI inserts keep the important text in the upper 60% of the frame, above the IG caption zone.
- The title sits at about 47% of frame height. The creator credit sits at about 90%, inside the zone IG overlays cover, so ours should not put essential text there.

**Movement** (measured in `cammove.py`, `motion.py`):
- [O] Most shots are either locked-off (shots 12–14, 22, 26, 34, 38, 39 and 46 show no scale or shift change) or a **slow push-in**:
  - UI shot 4: +3% scale over 3.2 s
  - UI shot 6: +3% over 7 s
  - Dial shot 24: about +15% over 6.3 s
  - Upside-down face shot 43: +7% over 3.8 s
  - Eye ECU 40.4→45.2: roughly 2–3x magnification by eye size
- [O] No handheld shake.
- Average shot length is about 2.4 s; the median is about 1.8 s (53 shots).
- [O] **Motion is fluid 24 fps, not stepped.** Frame differences show no on-twos "hold" pattern, which is near zero for wides and faces (`motion.py`). It is stop-motion in *materials*, not in *cadence*.
- [I] A few shots alternate high and low frame differences, which suggests frame interpolation from a lower generation rate: mug reach 67 s (2.5, 1.5, 2.6, 1.5…) and amber wide 80 s.

**How red sections change framing** [O]:
- State C is entirely an **extreme close-up of one eye** (40.4–45.2). It pushes in until the iris fills the frame, and the catchlight is the monitor reflection.
- State E fragments the room into unusual vantages: floor-level props, the fly in macro, an upside-down face (92–95, 115–116), the ceiling (117–120), and wall-crack macro (105–110).
- Normal state uses conventional eye-level coverage. **Stranger angles mean stranger physics.**

### 1.4 Materials and texture: why it reads as handmade

What sells the miniature [O]:
1. **Carved and painted wood faces.**
   - Vertical grain striations run through the forehead, cheeks and nose (`c73_face_grain.png`, f_16.5).
   - Cheek and nose rouge is painted on as a separate warmer layer (#A35A42), slightly blotchy.
   - The brows are separate sculpted blocks with carved hatch marks.
   - Stubble is short painted strokes, not hair.
2. **Carved hands with facets.** At 22.5 and 69.0 the hands show chisel planes and grain (`macro_strip.png`).
3. **Real fibre hair.** There are flyaway strands with rim glow (16.5).
4. **Hand-knit wool sweater** in olive green:
   - visible stitch columns, fuzz halo and pilling;
   - a contrasting **white running-stitch basting line** around the neck (f_16.5, `c18_hand.png`), a deliberate "made by hand" tell.
5. **Distressed wood everywhere.**
   - Desk: worn edges, scratches, cup-handle brass pulls with patina.
   - Floorboards: chunky planks with uneven gaps and a varnish sheen.
   - Ladder-back chair.
   - Window frame: chipped white paint over grey wood (f_0.3, `c90_floor_dapple.png`).
6. **Plaster walls.** Mottled, sponged texture with dark grime at the corners. When broken, the breaks show layered plaster over a crumbly core (`c105_wall_break.png`, f_100.0).
7. **Ceramic mug.** Hand-thrown, crackle red glaze with an unglazed foot ring, plus a **consistent chip on the rim** at 0.3, 35, 64.5 and 69.0. That repeated prop flaw is excellent continuity craft.
8. **Craft-model electronics.** The PCB is painted wood or card in green with copper-paint traces, chunky black IC blocks and solder blobs (f_22.5). The wires are white-sheathed with copper tips.
9. **Glass and water.** The tumbler has a thick base and slight refraction. The "boiling" is solid clear beads, like glass or resin pellets, a practical-effect vocabulary (f_31.5).
10. **The fly.** A metallic, sculpted-figurine fly with segmented legs and veined translucent wings (f_85.5).

**Why it does not look like CGI plastic** [I]:
- **Directional micro-texture on every surface** (grain, knit, sponge), so speculars break up instead of sliding across smooth gradients.
- **Matte-to-satin finishes.** Only glass, eyes and the varnished floor get real gloss.
- **Imperfection is designed** (chip, basting stitch, chipped paint) rather than random noise.
- **Desaturated hero colours.** The sweater is olive #514D3A, not "Christmas green", and the mug is brick #864F41, not "fire-engine red".
- **Soft highlights with no clipping, and lifted blacks.** That is the response of a film or print, not of an HDR render.
- **Low acutance.** Laplacian p99 on full-res frames is 4–17. Edges are gentle and there is no sharpening halo anywhere.

**Visible AI artifacts and inconsistencies [O]**, ranked by severity:
1. **Material drift on the hero.**
   - The hands are smooth flesh-silicone in some shots (0.3, 35, 66.5 and 124 s; `c66_mug_hands.png`) and faceted carved wood in others (22.5, 69 s).
   - The face is smooth clay in the wides (35 s) and grained wood in the CUs (16.5, 73.5 s).
   - Hair is fine dark-brown fibre in the CUs (#281B17, 16.5 s) and chunky burgundy felt or yarn in the wides (35 s, 38.5 s).
2. **Style drift between characters and shots.**
   - Megan (110.5 s, `c110_megan.png`) is smooth, glossy feature-animation CG, not a carved puppet.
   - The fly (85.5 s, `c85_fly.png`) is hyper-detailed and anatomically odd, with a cartoon mouth plate and an inconsistent leg count.
   - The eye ECU (41–44 s, `c41_eye_linework.png`) suddenly has **black cel-style outlines** on the brow and stray hairline strokes. [I] These may be meant as "cracks" foreshadowing the wall, but they read as a render-style break.
3. **Prop drift.** The mug changes shape: a squat chipped cylinder at 64.5 s, a taller glossy smooth mug with no chip in hand at 66.5 s.
4. **Keyboard geometry.** Key rows are irregular, with key sizes that do not follow any real layout (`c0_keyboard_hands.png`). At 0.3 s the left hand rests flat beside the keys rather than on them.
5. **Physics and geometry.** At 99–100 s the crack lines run *across the chair's spindles* as if painted onto the chair as well as the wall (f_100.0), a classic texture-projection error.
6. **Upscale smear in the wides.** In shot 1 (0–0.62 s, `c0_keyboard_hands.png`) and in the 34–37 s wide, the micro-detail is smudged into painterly, oil-paint-like patches, even though the edge-sharpness metric is normal (Laplacian p99 = 14). [I] That points to an AI upscaler or frame-interpolation pass, not to optical softness.
7. **Banding and posterisation** in the dark red gradients (40–45 s), a typical result of 8-bit compression on a heavily pushed grade.
8. **Text: the clean exception.** All UI text, including the C-like code at 15 and 19–20 s (fast-inverse-square-root and "claude.hold(gamma(1 - …" jokes), is crisp and correctly spelled. [I] The text was designed in a vector tool and composited or tracked onto the screen plates, not generated.

[I] **What this tells us about the quality bar.** At phone size the audience forgives material drift (62K likes), because grade, lighting logic and texture density are consistent. The things that would *not* be forgiven are garbled text, morphing faces mid-shot, and HDR or plastic sheen, and the creator avoided all three. Our bar should be **higher on hero continuity** (one locked material per character) while matching their texture density.

### 1.5 UI insert design language (the reference)

[O] Observed (description only; **do not reuse**):
- **Palette:** warm cream background #E1C3A5 as graded; coral accent about #C0613A for buttons, the send button and the active dial arc; warm grey-brown text; light tan inactive arc.
- **Type:** humanist or geometric rounded sans. Sentence case in the UI ("Ready when you are.", "Command stopped."). The dial label is tracked uppercase ("TIME").
- **Layout:** a single column of rounded cards with soft shadows and thin light edges, like layered card stock. A pill-shaped button. A bottom composer bar with "+" and a placeholder. A model-picker dropdown with a "New" pill.
- **Corner motif:** a coral starburst or asterisk logo at the top-left of each assistant turn.
- **Physical shooting:**
  - Most inserts are physical shots of the monitor: the bottom bezel is visible (black paint chipped to orange-brown), with slight keystone and perspective. Close inserts (52–54 s, 77–79 s) are tilted at about 3–5° with a shallow-DoF falloff across the screen.
  - The screen surface has paper grain. Text edges are slightly soft.
  - A cursor (classic white arrow) appears in several shots.
  - None of the inserts is a pure flat screen-capture. Even the closest ones (77–79 s) show perspective and blur.
- **Brightness role:** the UI frames are the brightest in the reel. See §1.1.

[I] The trick that makes UI work inside a stop-motion world is to treat **the UI as a printed, physical object**: warm white point, paper texture, rounded cut-card cards, soft shadows, a bezel in frame, and slight perspective. We keep that *method* and change everything about the *identity*. See §2.5.

**Hard rule for us:** no starburst or asterisk logos, no coral-on-cream palette, no "Reply to …" composer copy, no "Fable"-style model names. These are trade dress of a real AI product, and the reel's humour depends on them. Ours must stand alone.

### 1.6 Title card

[O] Observed (`f_128.5.png`):
- Cut to black at about 126.0 s; the type fades in over about 0.4–1.0 s and is fully up by 127.0 s.
- **Background:**
  - deep red radial glow, centre #3D0700 falling to #020001 at the corners;
  - plaster or concrete micro-texture;
  - one **diagonal crack** from top-left to right edge, echoing the wall break.
- **Type:**
  - "FABLE 9" in geometric sans capitals with very wide tracking, near-white warm #FEEAD8, set at about 47% of frame height;
  - a thin coral rule (#DB815E) centred under the title;
  - "EPISODE 1" smaller, tracked about +400, pinkish cream #FAD4C8;
  - the creator credit at about 90% height, small and tracked, with the "O" of "ROOM" styled as a keyhole-like glyph.

[I] What makes it work:
- It is the **story's broken state turned into a brand frame**: the red, the darkness and the crack.
- The type is cool and restrained, and that contrast makes the crack and glow feel tactile.
- Ours should keep "texture + one story scar + restrained type" and change everything else.

---

## 2. Look bible (for our series)

These are reusable rules distilled from the reference. Original palettes for our own directions are in §4.

### 2.1 Tonal rules (apply to every direction)

| Parameter | Normal state | UI inserts | Rule-change state (mild) | Rule-change state (full) |
|---|---|---|---|---|
| Mean luma | 0.25–0.45 | 0.55–0.70 | 0.20–0.32 | 0.08–0.25 |
| p5 (blacks) | **0.06–0.10 (lifted)** | 0.08–0.11 | 0.02–0.06 | 0.00–0.03 (crushed) |
| p95 (highs) | **≤ 0.78** | ≤ 0.80 | ≤ 0.65 | ≤ 0.55 |
| Max luma anywhere | ≤ 0.86 | ≤ 0.86 | ≤ 0.80 | ≤ 0.75 |
| Mean saturation (HSV) | 0.35–0.55 | 0.30–0.45 | 0.55–0.75 | 0.75–0.90 |
| Pure white (#FFFFFF) or pure grey neutrals | never | never | never | never |

### 2.2 Grade recipe (state as a single dial)

- **Build every shot in the neutral state first.** Apply the rule-change states in post, as an LUT or a node tree, so the light geometry stays identical. This is how the reference keeps the dapples in place under the red.
- **Step 1 ("a shade off"):** pull green and blue gain by about 10–15%; saturation ×1.3; lower blacks by 0.03.
- **Step 2 ("bent"):** keep hue, push saturation ×1.8–2; channel ratio toward the target accent hue; crush blacks to 0; roll highs down to p95 ≈ 0.55.
- **Step 3 ("stopped"):**
  - Go monochrome in the state hue.
  - Drop 2–3 stops, keeping one motivated practical alive as the last light.
  - Cut to an ECU.
  - **Enter over about 2 s; exit in 1 frame.**
- Finish with fine film grain (about 1–2% luma noise, 35 mm-ish structure), applied *after* the colour shift. It also hides banding: test the red or blue gradients at 8-bit before export.

### 2.3 Lighting recipes per shot type

1. **Wide room.**
   - One hard "sun" through a window at 3/4 back, 25–35° elevation.
   - Gobo the window with a foliage cookie plus the mullions, so you get pane-shaped patches on the floor and soft leaf breakup on the desk.
   - Warm bounce from the walls for fill (~3:1). The window exterior goes to bokeh.
   - Monitor practical at about 1/4 of the key intensity, warm white point, no blue.
2. **Face CU.**
   - Large soft key (a big diffused source) at 30–45° off-axis, slightly high, on the side *away* from the camera's line.
   - Fill ~3:1. Hair and fibre rim from the window side.
   - Catchlight: one soft window-shaped highlight, or the screen rectangle when the character is facing the monitor.
3. **Macro insert.**
   - Low raking key across the tabletop, 10–20° elevation, to rake the grain.
   - Edge highlights on glass and metal.
   - Background falls into umber within 2–3 cm.
4. **UI insert.**
   - Shoot the screen as an object: self-lit, even.
   - Room spill on the bezel. Slight keystone. Shallow DoF across the screen, with the near edge sharp.
   - Screen white point at least 0.1 luma *below* clipping.
5. **Rule-change state.**
   - Same physical lights; colour comes from the grade.
   - For "stopped", kill everything except one practical, then push into the eye.
   - The eye's catchlight is the practical, which motivates the light.

### 2.4 Lens and DoF rulebook

| Shot | FF-equiv focal | Aperture feel | Height | Movement |
|---|---|---|---|---|
| Establishing wide / dollhouse | 28–35 mm | deep-ish (f/8–11 feel); only the exterior defocused | character chest height or slight overhead | locked, or a slow 2–4% push over 3–5 s |
| Medium (desk + character) | 35–50 mm | moderate | character eye height | locked |
| Face CU | 75–100 mm | shallow: ears soft, wall fully soft | eye level or slightly below | slow push, 3–7% |
| Macro insert | 100 mm macro, 1:2–1:1 | razor: focus falloff within mm of prop depth | tabletop level | locked or a tiny slide |
| ECU eye (state change) | macro | razor | eye level | continuous push, 2–3x over 4–5 s |
| "Physics break" angles | 24–35 mm | moderate | floor level, ceiling, upside-down | locked or a slow drift |

Rules:
- Never use uniform tilt-shift blur on wides; blur must follow real depth.
- No handheld.
- Average shot length 1.5–3 s. One "held" shot of 5–8 s per minute for an emotional beat (the reference holds its first long hold at 9.4–16.4 s).
- Frame for 9:16 with the subject on a third and the "machine" cropped at the opposite edge. Keep essential text out of the bottom 20% and the right 12% (IG UI).

### 2.5 Materials list (master)

Characters:
- Carved basswood or limewood head with visible vertical grain.
- Painted rouge on the nose and cheeks.
- Separate sculpted brows with carved hatching.
- Painted stubble strokes.
- Glossy glass-bead eyes.
- Real-fibre or mohair hair.
- Hand-knit wool wardrobe with visible stitches and one contrast-thread detail.
- **Hands carved in the same wood as the face, in every shot**: lock this.

Set:
- Distressed hardwood (worn edges, scratches, varnish sheen on the floor only).
- Sponged plaster walls with corner grime.
- Chipped-paint window joinery.
- Brass hardware with patina.
- Flocked or felted textiles for bedding.

Props:
- Hand-thrown glazed ceramics with one permanent flaw.
- Craft-built electronics: painted board, chunky IC blocks, solder blobs.
- Thick-bottomed glass.
- Resin or glass-bead "liquid FX".

UI objects: printed-paper look, cut-card layers, soft shadows, a bezel with worn paint.

---

## 3. Prompt-ready style block

Generic vocabulary only. **Do not** put any creator handle, studio name, film title or product name in prompts. Swap the bracketed slots per direction (§4).

### 3.1 Core style (prepend to every image prompt)

```
handmade stop-motion miniature film still, 1:6 scale puppet set photographed with a real camera,
carved and painted wood puppet with visible wood grain on face and hands, painted rouge on nose and cheeks,
sculpted separate eyebrows with carved hatching, painted stubble strokes, glossy bead eyes, real fibre hair with flyaways,
hand-knit wool sweater with visible stitches and fuzz, contrasting hand-sewn basting stitch,
distressed hardwood furniture, sponged plaster walls with corner grime, chipped paint window frame,
warm late-afternoon sunlight through a window, dappled leaf and window-pane light patches, soft warm bounce fill,
matte and satin finishes, gentle highlights that never clip, slightly lifted brown shadows, low micro-contrast,
fine 35mm film grain, muted earthy palette [PALETTE WORDS], cinematic vertical 9:16 composition
```

### 3.2 Variant: normal state (wide or medium)

```
[CORE] + wide shot from seated chest height, 32mm lens, moderately deep focus, character on the right third at a desk,
[SCREEN DEVICE] cropped at frame left, window behind at three-quarter back, sunlight patches on the desk and floor,
quiet mundane afternoon, no motion blur
```

### 3.3 Variant: face close-up

```
[CORE] + close-up portrait of the puppet, 85mm lens, shallow depth of field, soft large key light 40 degrees off-axis,
rim light catching hair fibres, background plaster wall fully defocused, carved wood grain clearly visible on the forehead and nose,
single soft window catchlight in the eyes, crown slightly cropped, subtle expression
```

### 3.4 Variant: macro insert

```
[CORE] + macro product-style insert at tabletop level, 100mm macro lens 1:1, razor-thin focus, low raking warm light skimming the wood grain,
[PROP: e.g. hand-thrown glazed mug with one chip on the rim / craft-model circuit board with painted copper traces and solder blobs],
edge highlights on glass and metal, background falls into dark umber within centimetres, tactile handmade miniature
```

### 3.5 Variant: rule-change state

Preferred method: generate in the normal state, then grade. If you must prompt the state:

```
[CORE] + the same room and the same light positions, but the whole image graded into a monochrome [STATE HUE] wash,
deep crushed shadows, one practical light still glowing, eerie stillness, suspended dust particles frozen in air,
rich saturated [STATE HUE] tones, no other colours, film grain, no bloom
```
"Stopped" ECU:
```
[CORE] + extreme close-up of a single carved wood puppet eye filling the frame, wood grain around the eyelid,
glossy bead iris reflecting a small rectangular screen glow, monochrome [STATE HUE] lighting, very low key, slow push-in
```

### 3.6 Video-generator suffix (image-to-video)

Always start from an approved still (image-to-video), never from text-to-video, for hero shots.

```
locked-off camera [or: very slow push-in, 3% over the shot], subtle puppet movement, small deliberate gestures,
materials stay rigid (wood stays wood, knit stays knit), no morphing, no facial reshaping, consistent hands,
light patches stay fixed on the floor, 24 fps, gentle natural motion
```
[I] Optional "stop-motion cadence" pass: retime the hero character to on-twos (hold each pose for 2 frames) while the camera and particles stay on ones. The reference *doesn't* do this (§1.3). Doing it would add authenticity, but test it on a phone first, because it can read as lag.

### 3.7 Negative prompt (use everywhere; trim per tool)

```
plastic, glossy CGI, 3D render look, Pixar style, smooth subsurface skin, waxy skin, porcelain doll skin, airbrushed,
HDR, oversharpened, halo edges, bloom, lens flare, glow, neon, oversaturated, teal and orange, blue LCD glow,
pure white highlights, clipped highlights, crushed blacks (normal state only),
tilt-shift blur on wide shots, fake bokeh on foreground objects, mushy background, smeared texture,
extra fingers, fused fingers, missing fingers, melted hands, asymmetric eyes, warped furniture, bent straight lines,
garbled text, fake letters, random UI, watermark, logo, signature, caption,
anime, cel-shading, outline strokes, cartoon outlines, photoreal human skin, hyperreal insect
```

---

## 4. Original art direction proposals

Each direction keeps what makes the reference work: a tactile miniature world, a mundane room, impossible tech on a screen, and story state encoded by a single colour dial. Each has its own palette, material language, set and UI identity. **The rule-change colour is deliberately *not* red** in any of them, so the colour script is ours.

### Direction A: "Felt After Hours" (needle-felt, night, cold freeze)

- **Logline feel:** a night-shift worker in a tiny 1980s kitchenette with a chunky beige desktop computer. Impossible tech, at 2 a.m.
- **Materials:**
  - Needle-felted wool puppets: soft fibre halo, felt-ball noses, wire-armature fingers wrapped in felt.
  - Embroidered eyebrows and stubble.
  - Laminate (Formica) counters with chipped edges.
  - Linoleum floor with a printed pattern.
  - Enamel kettle; terry-cloth tea towel.
- **Light:**
  - Normal: a warm sodium streetlamp through venetian blinds (hard slats on the walls replace the leaf dapple), plus a warm under-cabinet tube as fill.
  - The screen is the cool contrast.
- **Normal palette:** linoleum mustard #B08A3E · felt oatmeal #CDBB9A · laminate mint #8FAE9B · enamel cream #E2D6BC · shadow aubergine-brown #2E2028 · skin felt #C8987C.
- **Rule-change dial: cold freeze.**
  - Step 1: teal tint (#3E6E72 mids).
  - Step 2: cyan-ultramarine (#1F4E79 to #6FA3B8) with frost-white highs kept at ≤0.8.
  - "Stopped": monochrome ultramarine #0E2238, with breath visibly frozen as cotton-wool puffs.
- **UI identity:**
  - A pale-mint screen (#DCE7DE) with a dark-teal ink (#1E3B3A).
  - Monospace display type; chunky 1-px-bevel buttons in mustard (#C69A3A).
  - Corner motif: a tiny embroidered moon stitched in thread.
  - The "assistant" is named something like **Lantern** or **Hearth** (check the name is free).
  - Physically: a curved CRT bezel in beige plastic with a yellowed tint.
- **Title card:** frosted window glass with condensation drips. White-mint geometric type. One frost fracture line as the scar.

### Direction B: "Cardboard Office" (paper and card, cyanotype)

- **Logline feel:** a junior clerk in a cramped cubicle or archive basement, surrounded by filing.
- **Materials:**
  - Puppets built from layered card and paper: visible cut edges, corrugated cross-sections, split-pin joints, pencil-drawn features, kraft-paper skin.
  - The set is corrugated cardboard, chipboard and masking tape.
  - Filing cabinets from folded card. Paper-mâché mug. Real string cables.
- **Light:**
  - Normal: cool-neutral overhead fluorescent from an off-frame top, plus one warm desk-lamp practical as the key, giving a pool of light.
  - The dapple is replaced by the lamp's perforated-shade pattern.
- **Normal palette:** kraft #B48A5C · chipboard grey #8C8478 · manila #DCC48E · pencil graphite #3B3A3C · lamp warm #F0C987 (≤0.85 luma) · masking-tape cream #E4D6B0.
- **Rule-change dial: cyanotype.**
  - The image turns into a blueprint or print: Prussian blue #1B3A6B to pale #A9C1D9.
  - Halftone or riso grain and slight misregistration on step 2.
  - "Stopped": full cyanotype monochrome with white paper highs.
- **UI identity:**
  - A screen that looks like a printed carbon-copy form: off-white #EAE4D3 with red-violet (#7A3B69) field labels.
  - Serif typewriter face for the assistant, handwritten pencil for the user.
  - Corner motif: a rubber-stamp circle with a date.
  - The bezel is a cardboard monitor with the tape visible.
- **Title card:** torn kraft paper over blue. Typewriter title. One tear as the scar.

### Direction C: "Glazed Greenhouse" (ceramic and plants, chartreuse)

- **Logline feel:** a retired gardener in a sunroom full of potted plants, with a tablet propped on a seed tray.
- **Materials:**
  - Matte bisque porcelain faces with glazed details: glossy celadon eyes, terracotta hands.
  - Visible kiln speckle and faint finger marks in the clay.
  - Linen clothing with a coarse weave. Rattan chair.
  - Terracotta pots with white efflorescence. Terrazzo floor.
  - Real moss and dried plants at scale.
- **Light:**
  - Normal: soft overcast skylight through glass panes. The mullion grid is the shadow pattern, a soft-edged lattice.
  - A low warm bounce from the terracotta.
- **Normal palette:** sage #8E9F86 · terracotta #B0674A · bisque #DCCDB6 · celadon #9DB8A6 · moss #5C6B3C · shadow olive-umber #2F2B22.
- **Rule-change dial: chartreuse phosphor.**
  - Step 1: yellow-green mids.
  - Step 2: acid chartreuse #A6B83A with deep bottle-green shadows #0F1F12.
  - "Stopped": green monochrome. Floating pollen motes are frozen as tiny glass beads.
- **UI identity:**
  - A screen that looks like a seed-packet or botanical label: sage paper #E3E6D6 with ink-green text #2D3B2A and terracotta accents.
  - Compact humanist serif.
  - Corner motif: a tiny pressed-leaf glyph.
  - The tablet case is a wooden frame with water stains.
- **Title card:** cracked glaze (crazing) over a green-black ground. One kiln crack as the scar.

[I] Recommendation: **A or C**. Both read instantly at thumbnail size (the cold-blue freeze and the acid-green freeze are strong, ownable state colours). Both use materials AI image models already render well (felt, ceramic). Both are far from the reference's red, wood and cream. B is the riskiest for AI, because paper edges and halftone tend to smear in video models.

---

## 5. Anti-slop visual checklist (QC)

Run this on every still before animating, and again on every generated clip. Assume a full-res frame review plus a 4 fps scrub. The numeric gates reuse `assets/03_look/scripts/stats.py`.

| # | AI tell to reject | How it shows up | How to catch it in QC |
|---|---|---|---|
| 1 | **Waxy or plastic skin** | Smooth gradients, subsurface glow, specular sliding across the cheek, no grain | Zoom to 200% on the cheek and nose. There must be directional micro-texture (wood grain, felt fibre, clay marks) that the highlight breaks across. Reject if the highlight is one smooth blob. |
| 2 | **Material drift on a hero** | Wood hand in one shot, silicone hand in the next; hair changes colour or texture (seen in the reference, §1.4) | Build a **material contact sheet** per character: one crop each of face, hands and hair from every shot, side by side. Any mismatch fails. Lock with a character reference image and the same seed or ref in every generation. |
| 3 | **Inconsistent hands** | Extra, fused or melting fingers; hand not touching the object it holds; morphing grip | Count fingers on every frame where hands are visible (step at 4 fps). Check the contact points: fingers must occlude the mug or mouse correctly. Re-generate rather than paint over if it moves. |
| 4 | **Text glitches** | Pseudo-letters, misspellings, letters that warp over time | **Never generate text.** Design the UI in a vector tool and composite it onto a clean screen plate with a track, perspective and a slight blur and grain match. QC by reading every word at 100%. |
| 5 | **HDR, bloom, glow** | Clipped highlights, halos around windows, neon edges | Gate: p95 luma ≤ 0.80, max ≤ 0.86 in the normal state. Waveform check: nothing touches 100 IRE. Look for bright rings at window edges. |
| 6 | **Over-saturation, teal-orange** | Candy greens and reds, cyan shadows | Gate: mean HSV saturation 0.35–0.55 in the normal state. Vectorscope: no cyan in the shadows. Hero colours must sit near the palette hex (ΔE < 10). |
| 7 | **Over-sharpening and fake detail** | Crunchy edges, haloed contours, "AI upscale" stipple | Compare Laplacian p99 with our baseline (the reference sits at 4–17 on full-res frames). Look for 1–2 px light halos on dark edges. Avoid upscalers with "detail" sliders above zero. |
| 8 | **Mushy backgrounds** | Smeared wood grain, melted furniture in the bokeh, texture swimming | Scrub the background only (mask the character). Grain and planks must stay locked between frames. Swimming texture means re-generate or use a static background plate plus composite. |
| 9 | **Warped geometry** | Bent table edges, doors that aren't rectangles, keyboard keys of random sizes, crack lines running across other objects | Overlay a straight-line grid on the frame. Check the keyboard and window mullions. Every crack or decal must belong to one surface (compare the chair at 100 s in the reference). |
| 10 | **Flicker and boiling** | Light patches jumping, exposure pumping, texture crawling frame to frame | Plot per-frame mean luma (as in `stats.py`). In a locked shot it should be flat within ±0.01. Difference-matte two consecutive frames: only the animated parts should show up. |
| 11 | **Morphing identity** | Face proportions shift mid-shot (nose length, brow shape) | Take the first, middle and last frames of every shot, align them, and flip between them. Nose length and brow position must hold. |
| 12 | **Style breaks** | One character in glossy CG (Megan in the reference), a hyperreal insect, a sudden cel outline | Every new asset must pass the material contact sheet and the negative-prompt list (§3.7) before it enters the edit. |
| 13 | **Fake miniature DoF** | Uniform tilt-shift blur that ignores depth; foreground and background equally blurred | Check that blur increases with distance from the focal plane. Objects at the same depth must be equally sharp. |
| 14 | **Lighting incoherence** | Key flips sides between cuts with no motivation; shadows disagree with the window | Mark the window or practical position on a floor plan for each set. Shadows in each shot must point away from it. Allow cheats only on CUs, and only up to 45°. |
| 15 | **Banding in pushed grades** | Stepped gradients in the red, blue or green states | Export a test at final bitrate and inspect dark gradients on a phone at full brightness. Add grain before encoding, and grade in 16-bit or float. |
| 16 | **Prop continuity** | The mug changes shape or loses its chip | Keep a prop "bible still" per hero prop with its signature flaw, and check every appearance. |
| 17 | **Upscale smear on hook shots** | Painterly, smudged micro-detail in the opening wide, where edges survive but texture turns to paint daubs (seen at 0–0.6 s in the reference) | The first shot gets the most QC, because it decides the scroll. Inspect a 200% crop of a flat textured area (wall, desk); grain must read as grain, not as brush daubs. Use upscalers without generative "detail", or upscale stills before image-to-video. |

**Sign-off gate:**
- No shot ships with a fail on #2, #3, #4, #9 or #11, which are the trust-breakers.
- #5–#8 and #10 can be fixed in grade or comp.
- #12–#17 are judgment calls for the director.

---

## Appendix: per-second luma / saturation (mean luma / mean HSV saturation)

Full data, including p5, p95 and R/B: `assets/03_look/per_second_grade.csv`.

| sec | +0 | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 | +9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.36/0.54 | 0.60/0.40 | 0.41/0.49 | 0.34/0.51 | 0.40/0.50 | 0.58/0.41 | 0.58/0.41 | 0.59/0.40 | 0.32/0.50 | 0.44/0.46 |
| 10 | 0.55/0.42 | 0.55/0.41 | 0.58/0.39 | 0.58/0.38 | 0.59/0.37 | 0.59/0.37 | 0.43/0.43 | 0.29/0.49 | 0.37/0.48 | 0.59/0.37 |
| 20 | 0.61/0.36 | 0.49/0.44 | 0.23/0.62 | 0.20/0.67 | 0.33/0.52 | 0.32/0.54 | 0.54/0.43 | 0.34/0.48 | 0.37/0.46 | 0.69/0.37 |
| 30 | 0.66/0.39 | 0.39/0.46 | 0.38/0.50 | 0.30/0.53 | 0.26/0.65 | 0.26/0.65 | 0.25/0.65 | 0.20/0.67 | 0.09/0.75 | 0.02/0.64 |
| 40 | 0.07/0.71 | 0.10/0.86 | 0.10/0.86 | 0.10/0.85 | 0.10/0.85 | 0.15/0.77 | 0.25/0.62 | 0.25/0.60 | 0.49/0.46 | 0.42/0.46 |
| 50 | 0.43/0.45 | 0.57/0.42 | 0.56/0.44 | 0.54/0.45 | 0.51/0.45 | 0.58/0.38 | 0.58/0.38 | 0.60/0.37 | 0.61/0.36 | 0.64/0.35 |
| 60 | 0.65/0.34 | 0.42/0.50 | 0.31/0.63 | 0.24/0.69 | 0.22/0.74 | 0.20/0.74 | 0.29/0.61 | 0.32/0.53 | 0.31/0.52 | 0.29/0.53 |
| 70 | 0.24/0.53 | 0.26/0.55 | 0.25/0.60 | 0.24/0.67 | 0.25/0.55 | 0.23/0.45 | 0.42/0.47 | 0.64/0.44 | 0.67/0.43 | 0.55/0.50 |
| 80 | 0.21/0.73 | 0.18/0.83 | 0.24/0.83 | 0.25/0.81 | 0.28/0.78 | 0.30/0.69 | 0.23/0.77 | 0.16/0.82 | 0.18/0.80 | 0.17/0.84 |
| 90 | 0.22/0.86 | 0.23/0.86 | 0.19/0.89 | 0.18/0.90 | 0.18/0.90 | 0.18/0.90 | 0.24/0.85 | 0.26/0.83 | 0.23/0.84 | 0.23/0.82 |
| 100 | 0.24/0.81 | 0.22/0.84 | 0.13/0.91 | 0.12/0.91 | 0.19/0.86 | 0.25/0.81 | 0.26/0.80 | 0.28/0.79 | 0.25/0.83 | 0.25/0.85 |
| 110 | 0.24/0.85 | 0.24/0.86 | 0.22/0.86 | 0.21/0.88 | 0.20/0.88 | 0.17/0.88 | 0.17/0.89 | 0.24/0.85 | 0.21/0.87 | 0.24/0.84 |
| 120 | 0.23/0.85 | 0.21/0.89 | 0.21/0.89 | 0.21/0.83 | 0.21/0.81 | 0.13/0.56 | 0.02/0.78 | 0.04/0.96 | 0.04/0.96 | |
