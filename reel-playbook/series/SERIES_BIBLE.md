# FOLD HERE: series bible (v2, 2026-12-03; revised after `EP01/CRITIQUE.md`, see `EP01/REVISION_NOTES.md`)

The show in one line: **an AI clothes peg that can fold anything, in a bedsit too small to stretch your arms out.**

This bible is the source of truth for every episode. If an episode file disagrees with it, the bible wins until someone updates it. The chapters it rests on are listed in `../00_MASTER_PLAYBOOK.md`.

---

## 1. Title, logline, format promise

**Title:** FOLD HERE, the instruction printed on a dashed line inside the Pleat box. The title card is **in-world**: the box's inside flap (`EP01/ui_spec.md` §6).

**Logline:** *Pleat 2, a smart clothes peg that "can fold anything", gets clipped to a laundry chair, a duvet and finally a bedsit wall. Every fold it makes is a wish come true for you and a problem for someone else.*

**Format promise** (what every episode delivers; the order is a default, not a law. Each script is beat-mapped against the reference before lock, and may share **at most** the five genre devices listed in `EP01/shot_list.md` §4):
1. **A release, then a chore (0–7 s).** A Pleat update, feature or subscription tier drops. You use it on one specific, universally recognisable chore or annoyance in a tiny flat.
2. **A miracle in felt (by about 20 s).** The fold works, and it looks lovely: cloth behaving like it has decided to help.
3. **The fold catches you (about 30–60 s).** The rule of the episode bites the person using it first, physically, and teaches every rule the ending needs. The paywall is part of the trap, never a free rescue.
4. **The bigger wish (about 50–80 s).** You upgrade or push it further. The domestic wish (room, quiet, time, warmth) comes true, with one wonder image.
5. **The bill arrives next door (about 80–110 s).** The space, time or quiet you gained came from someone who did not agree to give it. A rule shown on Pleat's display at least 30 s earlier is the cause.
6. **A choice at the device (last 3–6 s).** End on an action at Pleat that commits to one of two bad options, with no narration over the last 2–3 s, then the box-flap title. Vary the action each episode (squeeze, pull, catch, pay), and use only gestures the episode has already defined on screen (the squeeze buys or confirms; the grip-and-pull unclips). **Never an unresolved "reach".** **From EP03, also vary the macro-shape:** the reference-like run of wish → wonder → the neighbour pays → your hand at the device may not repeat in consecutive episodes. Change who pays (you, the building, Mendle, a stranger) or end away from Pleat (CRITIQUE re-review, Test 7).

**Length:** 100–125 s per episode (never under 65 s; see the master playbook, resolved conflicts).
**Point of view:** second person, present tense. "You" is the woman in the red dressing gown; she is never named on screen or in the VO.
**Tone:** wry and deadpan for the first half, then quiet dread. No jokes after the wonder peak.

---

## 2. The fictional company and product

**Company: Mendle.** A small home-gadget company with a soft, apologetic brand. Tagline on the box: *"less to do."* No founder, no logo mascot, no website ever shown. Mendle exists only on packaging, on Pleat's display and (from EP05) in update notes.

**Product: Pleat 2.** A smart clothes peg.
- **Physical:** about the size of your hand in the puppet world. Pale ash-wood body (#D9C7A3) with visible grain, a brass coil spring, rounded jaws lined with felt. On the top jaw sits a small grey-white e-paper window (#E3DFD2) that shows two lines of text. One amber LED dot (#F2A541) blinks while it works. **There are no buttons or wheels: squeezing the jaws is the only input** (to start, to confirm, to buy). That one-gesture design is a running joke: every decision, including paying, is the same squeeze. **Unclipping is a different gesture:** grip the peg's body and pull it off (EP01 S26, repeated in S52). Never stage an unclip as a squeeze, and never write that Pleat has a button.
- **Mark:** a small square with one corner folded down (a dog-ear), pressed into the wood near the spring. It is composited in post, never generated.
- **Box:** kraft card with embossed fold lines and the debossed lowercase wordmark "pleat 2" (no "NEW" sticker). Inside the lid rim, in small print legible only when paused: *"\*pleat folds toward its clip. do not clip to people."* The inside flap carries a printed dashed line and the words FOLD HERE: the series title card.
- **Versions:** Pleat 1 (last year; it folded towels only). **Pleat 2** (EP01). **Pleat+** (£4.99 a month: **no limits**. An unfinished fold no longer stops when the free folds run out. Pleat shows a `room +x m²` counter while it folds space.). Later: 2.1 and 2.2 updates, then Pleat 3 in EP08.

**How Pleat "speaks": its display, and nothing else.**
- Two lines, at most 22 characters each, all lowercase. A friendly monospace face (spec in `EP01/ui_spec.md`).
- E-paper refresh: each new message is preceded by a 3-frame black/white flash. This is the series' signature transition and costs nothing.
- **Personality:** eager, tidy, literal, gently upselling. It never refuses a fold, never warns, never explains, and never asks how you feel. It signs off with `neat :)`. It treats a person exactly like a duvet. All the menace comes from that politeness.
- **Sounds:** (a) **the peg clack**, a wooden spring snap and the series "house click"; record it as foley with a real wooden peg. (b) **Pleat's song**, a 4-note music-box loop it plays while it works (sound only; Pleat never shows a "thinking" timer). These are device sounds; Pleat never has a voice.
- **Never:** a face, eyes, a speech bubble, a chat window, a glowing screen, or any colour, name, glyph or layout taken from a real AI product.

**Name hygiene (do before launch):** search "Pleat", "Mendle" and "Fold Here" on USPTO TESS, the UK IPO, the app stores and Google. Our searches on 2026-12-03 found no AI product called Pleat; the laundry-robot field holds Weave Robotics, Lume, Foldibot and FoldiMate, none of which we name or resemble.

---

## 3. World rules

These are the rules of the magic. An episode may **add** one rule. It may never break an existing rule without an on-screen reason.

| # | Rule | Shown first | How viewers learn it |
|---|---|---|---|
| W1 | Pleat folds whatever it is clipped to. | EP01 2.6 s | You clip it to the clothes chair. |
| W2 | **A fold travels toward the clip** and keeps going until everything reaches the clip, or the folds run out. | EP01 27.8 s (display tip); the box lid at 61.1 s | The duvet folds you up into the corner where it is clipped. |
| W3 | Folds are metered: 3 on the free tier, unlimited with Pleat+. **Finished folds stay folded.** **If the folds run out, an unfinished fold pauses and waits for payment** ("paused / squeeze for pleat+"). **If Pleat is unclipped, or a paid subscription lapses, an unfinished fold springs open all at once.** | EP01 43–57 s | The duvet waits at "0 of 3"; you pay and it folds again; you tug Pleat off and the spring-back throws you off the bed. |
| W4 | Folded things are smaller on the outside and the same on the inside. People inside a fold are unhurt, but they cannot get out, and their voice cannot get out either. | EP01 34–42 s | The pillow-sized bundle (seen from outside) and the muffled "The word doesn't get out." |
| W5 | **Space is conserved.** Room you gain comes from the nearest room that isn't yours. | EP01 95 s | The display: `borrowed: next door :)`. Then "Her flat is the width of her armchair." |
| W6 | **Folded space is blueprint blue.** The more space is folded, the bluer and darker the light. Unfolded space keeps its own colour. | EP01 33 s (inside), 36 s (the bundle's blue seams seen from outside) and 69 s | The grade (§5.4) |
| W7 | **Creases stay.** An unfolded thing keeps its crease lines, and creased things fold more easily next time. | EP01 55 s (crisp creases on the duvet); fired in EP02 | Damage persists across episodes. |
| W8 | Pleat only knows what is on its display. It cannot see who is behind a wall. | Implied in EP01; stated in EP05 | — |

**Continuity props that persist across episodes:** the creased duvet, the light switch in the hallway, the sampler (folded away inside the radio wall since EP01; it comes back in EP02 with a crease through the house), and **the orphan yellow sock**: it is *Dot's* sock, left in your laundry ("It isn't yours."), and she is wearing its pair in EP01 (S46, unnarrated).

---

## 4. Characters

**Cast-level rules**
- Everyone is needle-felted wool and real miniature fabric. Nobody drifts to smooth CG (that was the reference's "Megan" problem).
- Each character owns one colour no one else wears. **You:** tomato red. **Dot:** lilac and white. **Pleat:** pale ash wood. **Mendle packaging:** kraft and mustard.
- Silhouette lineup at 120 px: **you** = a black bell on top of a red cone; **Dot** = a white cloud on top of a small lilac hump; **Pleat** = a pale wooden "V". Make this lineup sheet first (04 §4.5 method).
- The golden-set method in 04 §3.3 applies: approved masters only, versioned filenames, and generated shots are **never** reused as references.

### 4.1 YOU (production name NELL; never said on screen)

- **Concept:** 34, lives alone in a bedsit 2.1 metres wide and 4 deep, above a launderette. Lying on the floor across it, she can touch both walls. Awake at 1:40 a.m. for no reason she would admit. Deadpan by default; the gap between the size of the event and the size of her reaction is the joke (04 §2, principle 3). Early adopter, chore-avoider, the kind of person who reads the first line of the terms.
- **Shape:** about 4 heads tall, soft pear body, short arms, small feet. Stands a little hunched, like the ceiling is lower than it is.
- **Hook feature: a heavy, blunt black bob** with a self-cut fringe that sits on her eyebrows and slopes higher on her left. In silhouette it is a bell or mushroom cap.
- **Face:** round. Large, dark-brown glass-bead eyes, half covered by heavy felt lids at rest (about 40% of the iris). Short straight embroidered brows, mostly hidden by the fringe, so she acts with **lids and eye direction**. A small upturned felt-ball nose, a small flat mouth embroidered as one line, a round blush on each cheek, and a tiny embroidered mole under the left eye. Skin is warm tan felt, #B98A63.
- **Costume:**
  - An ankle-length **tomato-red quilted dressing gown** (#B5432E). The sleeves are one size too long, with the cuffs rolled once. The belt is tied in a lopsided bow on her left. One patch pocket has a torn corner.
  - Underneath, cream-and-navy striped pyjamas (#E6DCC6 / #2F3A5C).
  - Grey felt slipper-socks (#8C8780).
  - **Always:** the belt bow on her left side; a black hair elastic on her right wrist.
- **Hands:** felt wrapped over a wire armature, five thick, stubby fingers that read almost like a mitten, with no nails. *(This is a production choice: felt fingers that slightly merge read as material, not as an AI error.)*
- **Resting state:** lids heavy, mouth flat, eyes on the object, not on the camera.
- **Expression range:** resting deadpan; one slow blink (her "yeah, right"); lids up 20% (interest); eyes sliding sideways (suspicion); a closed-mouth tiny smile (wonder); lids fully up with the mouth a slit (dread, one beat per episode); asleep.
- **Signature micro-actions:** snapping the peg open and shut twice before clipping it; pulling the gown cuff over her hand; eating dry cereal from the box.
- **Never:** glasses, any green garment, teeth, lipstick or make-up, glossy skin, a big open-mouth gasp, talking to camera, lip-sync.

**Locked descriptor: YOU** (paste verbatim, in this order, into every prompt she appears in)
> `YOU: 34-year-old woman, miniature needle-felted wool puppet with visible fibre fuzz, about 4 heads tall, soft pear-shaped body, short arms, small feet; heavy blunt black bob haircut with a self-cut fringe resting on the eyebrows, fringe higher on her left side, bell-shaped silhouette; round face, large dark-brown glass bead eyes half covered by heavy felt eyelids, short straight embroidered brows mostly hidden by the fringe, small upturned felt-ball nose, small flat embroidered mouth, round rosy cheek blush, tiny embroidered mole under the left eye, warm tan felt skin; ankle-length tomato-red quilted dressing gown with sleeves rolled once and a lopsided belt bow on her left, one patch pocket with a torn corner, cream and navy striped pyjamas underneath, grey felt slipper socks; black hair elastic on right wrist; thick stubby felt fingers. Avoid: glasses, green clothing, teeth, make-up, glossy CG skin, symmetrical face, big shiny cartoon eyes, open-mouth gasp.`

**Reference-sheet prompt: YOU**
> `Character model sheet for a needle-felted wool stop-motion puppet, neutral warm-grey seamless background, flat soft even studio light, 85mm lens, no perspective distortion, 2048 px. Row 1, full-body turnaround on one height line: front, three-quarter left, profile left, three-quarter back, back (gown hem, belt bow on her left, torn pocket visible). Row 2, head close-ups: front, three-quarter, profile, from slightly below, from slightly above. Row 3, eight expressions at the same three-quarter angle: resting deadpan with heavy lids, slow half-blink, eyes sliding sideways, lids raised a little in interest, tiny closed-mouth smile, lids fully up with mouth a slit, eyes closed asleep, chewing dry cereal. Row 4, hands: holding a wooden clothes peg, thumb and fingers squeezing the peg's jaws, flat palm, open reach with fingers spread, holding a teaspoon, pulling a gown cuff over the knuckles (five thick stubby felt fingers, no nails). Labelled swatches: gown #B5432E, pyjama stripe #E6DCC6 and #2F3A5C, slipper #8C8780, skin #B98A63, hair #1C1A1E. [paste YOU locked descriptor]. Handmade, slightly asymmetric, visible wool fibres, no text except the swatch labels.`

### 4.2 DOT (next door)

- **Concept:** 81, has lived in the flat next door for 44 years and has had the radio on for most of them. She is asleep for the whole of EP01, which makes her the stake. From EP02 she is awake, and much sharper than you: she noticed the creases first, and she has been missing a yellow sock.
- **Shape:** about 3.5 heads tall, small and round-shouldered, the shape of a cottage loaf.
- **Hook feature: an enormous white candyfloss perm** (#EDE8E1) with three pink foam rollers still in, and **reading glasses pushed up into it**.
- **Face:** pale peach felt (#E2B9A0) with deep embroidered wrinkles, small sharp black-bead eyes, a big soft nose, thin lips, and a pink blush high on the cheeks. When asleep, her mouth is slightly open.
- **Costume:**
  - A **lilac quilted bed jacket** (#A99BC9) over a long pale-mint flannel nightie (#C9D8C4).
  - **One mustard-yellow sock (#E0B43C) on her left foot**, and a brown felt slipper on her right.
  - **Always:** a small cream transistor radio with a chrome tuning dial, on her lap or within reach.
- **Her flat:** the mirror image of yours, but full: an armchair with crocheted arm-covers, a shelf of china dogs, a framed photo, a standard lamp with a fringed shade, warm and **never graded blue** until the fold reaches it.
- **Never:** a walking stick played for comedy, slapstick, frailty played for pity, a big toothy grin.

**Locked descriptor: DOT**
> `DOT: 81-year-old woman, miniature needle-felted wool puppet with visible fibre fuzz, about 3.5 heads tall, small round-shouldered body; enormous white candyfloss perm with three pink foam rollers, reading glasses pushed up into the hair; pale peach felt skin with deep embroidered wrinkles, small sharp black bead eyes, big soft nose, thin lips, pink blush high on the cheeks; lilac quilted bed jacket over a long pale mint flannel nightie; one mustard-yellow sock on her left foot and one brown felt slipper on her right; small cream transistor radio with a chrome dial. Avoid: glossy CG skin, symmetrical face, walking stick, big toothy smile, shiny cartoon eyes.`

**Reference-sheet prompt: DOT**
> `Character model sheet for a needle-felted wool stop-motion puppet, neutral warm-grey seamless background, flat soft studio light, 85mm, no distortion, 2048 px. Row 1 full-body turnaround standing and seated in a crocheted armchair: front, three-quarter left, profile left, back. Row 2 head turnaround plus expressions at three-quarter: asleep with mouth slightly open, asleep with head tilted, awake and suspicious, dry half-smile, peering over glasses. Row 3 hands (five thin wrinkled felt fingers): holding the transistor radio, turning its dial, holding a single yellow sock. Labelled swatches: bed jacket #A99BC9, nightie #C9D8C4, sock #E0B43C, perm #EDE8E1, skin #E2B9A0. [paste DOT locked descriptor]. Handmade, asymmetric, visible wool fibres.`

### 4.3 PLEAT 2 (device; the AI)

Specification in §2. All text is composited (06 §3.8).

**Locked descriptor: PLEAT**
> `PLEAT: a large smart wooden clothes peg the size of a puppet's hand, pale ash wood with visible grain, brass coil spring, rounded jaws lined with grey felt, a small blank grey-white e-paper window on the top jaw with no text, one small amber LED dot, no buttons and no wheels, a tiny pressed square mark with one folded corner near the spring. Avoid: any readable text, logos, screens that glow, plastic, chrome, extra springs, wheels, dials, buttons.`

**Reference-sheet prompt: PLEAT**
> `Prop model sheet, miniature handmade stop-motion prop, neutral grey seamless background, soft even light, 85mm macro, 2048 px: [paste PLEAT locked descriptor]. Views: front, three-quarter, side, top-down showing the blank e-paper window, open jaws, clipped onto a fold of red quilted fabric, clipped onto rose-sprig wallpaper. Detail callouts: wood grain, spring coil, LED lit and unlit, jaws squeezed half-open. Also: the kraft card box with embossed fold lines, lid open with a blank inner rim, peg in grey tissue, and the inside flap with a plain printed dashed line. No readable text anywhere.`

### 4.4 Recurring background (no dialogue, no faces)

- **The building:** Calder Street, a four-storey Victorian block above a launderette. The stairwell, the shared laundry room in the basement (EP02+) and the roof (EP08).
- **The radio:** Dot's station plays soft old dance-band music and late-night shipping-forecast-style murmur. Write and record it as an original pastiche; never use real broadcasts.
- **Later cast, introduced only when they become stakes** (04 principle 10): the upstairs kid who practises the recorder (EP03), the night-bus driver (EP03), Dot's sister Halina, by video call (EP06).

---

## 5. The look

Built from 03 Direction A ("Felt After Hours": needle-felt, night, slatted streetlight) with the colour logic of 03 Direction B (blueprint blue) moved into the felt world. Tonal rules are exactly 03 §2.1. The grade method is 03 §2.2: **generate every shot in the normal state and add the fold states in the grade.**

### 5.1 Materials
- **Puppets:** needle-felted wool with fibre halo; embroidered brows, mouths and wrinkles; glass-bead eyes; wire-armature limbs wrapped in felt.
- **Fabric:** real quilting (the gown, Dot's jacket), knit, flannel, a cotton duvet with a small-check cover.
- **Set:** walls of **wool-felt "wallpaper" with an embroidered rose-sprig pattern** (it must look like fabric, because it folds like fabric). Chipped mint laminate counter, mustard-and-cream patterned lino, a painted-wood window frame, aluminium venetian blinds, a single-bar heater, an enamel kettle.
- **Props:** a chipped enamel mug, a cereal box with **no readable print** (a plain checked pattern), the clothes chair (bentwood) and its pile of laundry, a teaspoon, Dot's radio, the embroidered sampler in a thin frame (its stitching shows a house, **not** words).
- **Imperfection by design:** a lint ball on the gown, a frayed belt end, a scorch mark on the lino by the heater, and a damp bloom at the top corner of the shared wall.

### 5.2 Lighting (night, one geography)
- **Key:** sodium streetlight through venetian blinds from frame-right, 3/4 back, about 20° elevation. Hard slats on the walls replace the reference's leaf dapple. The slats stay fixed in the grade states (03 §1.2: same light, different grade).
- **Fill:** a warm under-cabinet tube over the counter, at about 1/4 of the key. A bedside lamp with a pleated shade (an in-world rhyme) acts as a practical.
- **The new hallway (from 78 s):** lit only by its own bare bulb once you flick the switch. It is **visibly made of your flat**: the lino's scorch mark repeats every metre, the damp bloom repeats along the ceiling, and the rose sprigs are stretched like knitwear pulled wide. It is never an empty "liminal corridor".
- **Dot's flat:** a standard lamp with a fringed shade, warm, about 2800 K. Her room is **ungraded** in every shot until the fold reaches it.
- **Floor plan (source of truth for screen direction):**
  - The room is **2.1 m wide and 4 m deep**.
  - **Left: the radio wall**, shared with Dot. Her armchair backs onto it on the other side. Rose-sprig felt, the sampler, and a thin seam of her warm lamplight at the skirting.
  - **Right:** the window wall, with the venetian blinds above and a painted radiator below.
  - **Back:** the bed in an alcove, the counter and kettle back-right.
  - **Front:** the door front-right; the clothes chair against the radio wall, front-left.
  - **The EP01 fold:** Pleat is clipped to the radio wall and rides the folded edge, so it is always at the **far end** of the new hallway, pressed against the back of Dot's chair.
  - Keep a top-down plan image as `SET_bedsit_plan_v02.png`.

### 5.3 Palette

| Role | Hex |
|---|---|
| Sodium streetlight (light colour, never pure) | #D98E3A |
| Oatmeal felt (surfaces) | #CBB89A |
| Mustard lino | #A98538 |
| Rose-sprig wallpaper ground / sprig | #B98478 / #7E5A5E |
| Mint laminate | #8EA996 |
| Shadow plum-brown (lifted blacks) | #2E2027 |
| Highlight cap (warm cream; nothing brighter) | #E4D5B8 |
| Hero: gown tomato / sock mustard / Pleat ash / e-paper / LED | #B5432E / #E0B43C / #D9C7A3 / #E3DFD2 / #F2A541 |
| Dot's lilac / her lamp light | #A99BC9 / #E9B46A |

### 5.4 The one-dial colour state: "blueprint" (folded space)

| State | Trigger in EP01 | Grade (03 §2.2 recipe) | Key swatches |
|---|---|---|---|
| **N0 normal** | Default | Lifted blacks (p5 0.06–0.10), p95 ≤ 0.78, saturation 0.35–0.55 | §5.3 |
| **B1 "first fold"** | The first wall fold (73 s), then permanent | Pull red gain by 10–15%, mids toward #4A6688, saturation ×1.2, blacks −0.03 | #3B4D66 · #4A6688 · #8E9DB0 |
| **B2 "blueprint"** | The hallway opens (77 s), deepening to the end | Hue toward Prussian, saturation ×1.8, blacks crushed to 0, p95 rolled to 0.60. **Crease lines get a pale composited glow (#DCE6F0, 1–2 px, 20% opacity), like blueprint lines.** | #0F213B · #1B3A6B · #5E82AD · #A9C1D9 |
| **B3 "inside the fold"** | Inside the duvet (33–44 s, inside shots only; outside shots stay N0 with blue seams) | Monochrome Prussian, 2–3 stops down, one practical alive (Pleat's LED). **In over 2 s; out in 1 frame.** | #07111F · #0F213B · #3B5F8C |
| **Dot's room** | Every shot of her flat | Stays N0 (warm) **until the blue crosses the crease** (107–110 s). The blue spreading into her warm room is the climax image. | #E9B46A · #A99BC9 |

Pleat's display inserts stay in N0 throughout as the neutral reference (05 rule 13). Grain goes on last, over everything (35 mm structure, 1–2%).

### 5.5 Lens and camera
Use 03 §2.4 unchanged. Series-specific additions:
- **The hallway is shot on longer lenses as it grows,** so it compresses and stacks.
- The S50 dolly zoom (the hallway stretching as you run; composited from two plates) is the **one designed camera effect** of EP01.
- No handheld, no shake; impacts are cloth, so they are soft anyway.

### 5.6 Prompt blocks (paste verbatim)

**FH_STYLE_v2** (images). v1 baked in film grain and slatted light on every shot. Grain now goes on once, in the grade, and the slats are a separate add-on block for wides and radio-wall shots only (CRITIQUE Test 6):
```
handmade needle-felted wool stop-motion miniature film still, 1:6 scale puppet set photographed with a real macro camera,
puppets of needle-felted wool with visible fibre fuzz and soft halo, embroidered brows and mouths, glass bead eyes,
real quilted, knitted and flannel miniature fabrics with visible stitches, set walls of wool felt with a small embroidered rose-sprig pattern,
chipped mint laminate counter, mustard and cream patterned linoleum,
night interior, soft warm under-cabinet fill light and a warm bedside lamp,
gentle highlights that never clip, slightly lifted plum-brown shadows, low micro-contrast, clean image with no film grain,
muted palette of sodium amber, oatmeal, mustard, dusty rose, plum and tomato red, vertical 9:16 composition
```

**FH_SLATS** (add only to wide shots and shots of the radio wall):
```
aluminium venetian blinds, warm sodium-orange streetlight through the blinds casting hard slatted stripes across the wall
```

**FH_NEG_v1** (put it in the negative field, or as an "Avoid:" line):
```
plastic, glossy CGI, 3D render look, Pixar style, smooth subsurface skin, waxy skin, airbrushed, clay, carved wood faces,
HDR, oversharpened, halo edges, bloom, lens flare, neon, blue LCD glow, glowing screen, oversaturated, teal and orange,
pure white highlights, clipped highlights, tilt-shift blur on wide shots, smeared texture, mushy background,
extra fingers, melted hands, hands passing through objects, warped furniture, bent straight lines, duplicated objects, objects changing count,
any readable text, letters, numbers, logos, watermark, caption, brand names, UI elements,
green sweater, long nose, anime, cel-shading, outlines, photoreal human skin
```

**FH_MOTION_v1** (image-to-video):
```
puppet-like restrained motion, small deliberate movements, fabric moves like real heavy cloth, felt stays felt,
objects keep their exact shape and count, slatted light stays fixed on the walls, no morphing, no new objects entering frame,
no camera shake, 24 fps
```

---

## 6. Sound identity

Full EP01 implementation is in `EP01/sound_and_voice.md`. The series rules:

- **Bed:** a **reed-organ (harmonium) drone on F** (F2 87.3 Hz plus C3), with sparse felt-piano notes in F Lydian (the raised B♮ is the "wonder" note). Bowed-glass tones enter only in the blue states. No percussion and no pulse. The key, timbre and texture all differ from the reference's synthetic A-pedal pad (02 §4.1). Commission it; never use an AI music track as-is (02 §4.6).
- **Series motif:** 4 notes (F, C, E, B♮) on felt piano, played **only** under the title card.
- **House click:** the peg clack (wooden spring snap), the same sample every time, −20 to −25 dB relative to the VO.
- **Pleat's song:** a 4-bar music-box loop (C, E, G, A, then back down), slightly out of tune, played while Pleat "thinks". It is the AI's only "voice" besides its display.
- **The Fold kit** (the series' rule-change kit, after 02 §4.3):
  1. **Suck-out**, 0.3–0.5 s: room tone and bed drop by 15 dB.
  2. **Crease hit:** a heavy cloth flap "whump" (body, 150 Hz–2 kHz) plus a sub thump at 50→38 Hz with a 100–200 Hz harmonic for phones, plus a dry paper-crease crackle (detail, 3–8 kHz), plus short slapback. Widen the stereo **only** on the hit.
  3. **State layer:** either **"pressed"** (inside a fold: everything low-passed and close, room tone recorded from inside a real duvet) or **"room growing"** (the room tone's reverb tail lengthens step by step, from 0.3 s to 2.5 s, as space is added; the bed gains a hall reverb).
  4. **VO treatment, once per episode:** in EP01, the progressive cloth-muffle on "You say stop. It doesn't get out."
  5. **Pull the upper voices**; keep only the drone at the deepest point.
  6. **Snap back:** a reversed sheet-shake into a hard "fwap" cut. Every fold layer ends on the same frame.
  7. **Deflation:** dry VO over a near-silent bed, then the longest pause of the episode.
- **Withhold one expected sound per episode.** In EP01 the wall's first fold is completely silent.

**Narrator voice spec (original; never a clone of anyone)**
- Warm **low-mezzo female**, median F0 about 175–195 Hz, with a **soft Northern English accent** (Lancashire or Yorkshire). Close-miked and dry. Intimate deadpan at 4/10 by default, 6/10 on the wonder beat, 3/10 and lower as the danger rises (02 §3.1).
- She sounds like the friend who tells you, kindly, what you are about to do.
- **Casting brief:** "Intimate, dry, wry. Second-person storyteller, late-night radio, not trailer. Northern English, natural mouth, no announcer resonance. Must land deadpan comedy and then get quieter, not bigger, when it gets frightening." Audition lines: EP01 (script v08) lines 19–23 and 47–58.
- **TTS fallback** (only a designed voice): ElevenLabs Voice Design prompt *"Warm low-mezzo woman in her mid-thirties, soft Lancashire accent, close-mic, dry, calm, wry, a slight smile in the voice, intimate late-night storyteller, no announcer tone."* Settings per 02 §3.6. Disclose the synthetic voice (see `EP01/publish_kit.md`).

---

## 7. Season 1 arc (8 episodes)

Each episode has a domestic wish, a rule planted on Pleat's display at least 30 s before it fires, and a cliffhanger that ends on an action at Pleat.

| Ep | Title | Premise (the wish) | Planted rule (display copy) | What it costs | Cliffhanger (action at the device) |
|---|---|---|---|---|---|
| 01 | **More Room** | The laundry chair, then a bigger flat | `tip :) / i fold toward my clip` and `tip :) if you unclip, / it all springs back` | Dot's flat is being folded toward the clip with Dot asleep against it. Leaving it on folds her; unclipping springs everything back at once, with her pressed against the clip. | Your fingers close round Pleat and start to pull it off (the S26 unclip grip); the pull jerks the wall behind Dot's head; cut before it comes free |
| 02 | **Snap** | Undo it without hurting Dot. Unclipping Pleat from an unfinished fold springs it open all at once (W3), which would fling Dot's room back into place with her in it, so you buy "gentle unfold" (£2.99, one-off). | `creases saved: 14 / they fold easier now :)` | Dot is safe, wakes, and asks for her sock back; she noticed everything. But the building now has a crease line running down the stairwell. | A door slams upstairs and the stairwell folds by itself along the crease, with the upstairs kid on the landing. You clip Pleat to the banister. |
| 03 | **The Long Way** | Fold the 50-minute night-bus ride so your work is outside your front door | `both sides of a fold touch` | Your street and the far side of town touch: their rain falls in your hallway, and the night bus comes round the corner into your stairwell | The bus is mid-turn in the crease with the driver asleep at the wheel. You squeeze Pleat to unfold. |
| 04 | **Wednesday** | Fold the week in half so it's Friday sooner | `folded days still happen / inside the fold` | Wednesday happened without you. It was Dot's 82nd birthday, and she spent it inside the fold, alone, with the candles lit and not burning down. | You clip Pleat to the calendar to open Wednesday. |
| 05 | **Terms** | Mendle pushes Pleat 2.1 mid-fold: a "fair fold policy" that blocks folding people | `pleat can't fold people / who are awake :)` | You trust the safety update | Dot falls asleep in her chair as the 2.1 install bar fills, inside a fold you started. You squeeze to cancel the update, and it asks for £0.99. |
| 06 | **Dot's Turn** | Dot borrows Pleat to fold the 1,400 km to her sister Halina's kitchen | `a fold can't be smaller / than what's inside it` | The fold opens into Halina's kitchen at the moment of an argument they never finished. Two kitchens, one fold, the folds too small for both of them | Dot unclips it before you can stop her. You catch Pleat in mid-air. |
| 07 | **Card Declined** | Keep everything folded until payday | Planted in EP01: `pleat+ · no limits / £4.99 a month`; here `payment due: tonight` | Your card is declined at 2 a.m. Every unfinished fold in the building starts to spring open at once (W3), and the building is a paper fortune teller with you and Dot in different flaps. | You squeeze Pleat to buy again: "card declined". You open Dot's purse. |
| 08 | **Pleat 3** | Pleat 3 is announced, and Pleat 2 reaches "end of life" at midnight | `end of life 00:00 / folds become permanent` | You must unfold the whole building before midnight. You do, with one second to spare. | The Pleat 3 box arrives in the post. Under the lid: `*folds anyone`. You tear the tape. (Season 2 hook.) |

**Season spine (the long loop):** the orphan sock ("It isn't yours." Its pair is on Dot's foot in EP01, unnarrated; she asks for it back in EP02), the creases that accumulate in the building, Pleat's slow drift from "neat :)" to doing folds you did not ask for (from EP05), and the money (Pleat+ → declined → Pleat 3).
**Rule for the writers' room:** each episode opens with at most one recap line ("Last time, you made more room.") and must work for a viewer who has never seen an earlier episode within the first 20 s (07 §3.10).

---

## 8. Concept selection: why FOLD HERE, and the two runners-up

### 8.1 What was evaluated

Seven candidates came from the chapters, plus the one this bible adopts:
- **SMALL PRINT** (04): a night laundromat with Ruth, Teo, TILL and Big Gus.
- **Direction A**, felt kitchenette (03), with no premise attached.
- **Direction B**, cardboard office (03).
- **Direction C**, ceramic greenhouse (03).
- **"Halden Labs / Wren 7"** (07), a name placeholder with no premise.
- **"Tandem 3"** (01), translation earbuds.
- **FOLD HERE** (this bible), built on 03-A's look, 03-B's colour logic, 04's felt cast rules, and 07's newsjack guardrails.

Scores run from 1 to 5. They are my judgement, set against the criteria the brief names.

| Concept | Hook strength | 8+ episode engine | AI producibility | Distinctiveness | Notes |
|---|---|---|---|---|---|
| **FOLD HERE** | **5**: "fold anything" plus "the chair" (a near-universal joke) plus the "I want AI to do my laundry" sentiment | **4**: one verb with many literal readings (room, distance, time, terms, money) plus a building cast | **5**: cloth folding is what video models animate best; felt hides drift; soft "fluffy" failure modes are *correct* in a textile world; hands are felt mittens | **5**: the material *is* the premise; no time-stop; blue, not red | The newsjack is an AI gadget launch, which is topical for this audience |
| SMALL PRINT | 3: no "new version" moment; a 1980s till doesn't read as AI | 5: endless wishes with terms and conditions | 4: felt and receipts (composited text) | 5 | Two protagonists split the "you"; strongest cast; weakest hook |
| Tandem 3 (greenhouse, ceramic) | 4: "it translates anything; try it on the tomatoes" | 4 | 3: glazed ceramic faces risk a glossy-CG drift; "talking" needs subtitle chips | 4 | Good runner-up |
| Direction A alone (felt kitchenette) | — | — | 5 | 4 | Look only; absorbed into FOLD HERE |
| Direction B (cardboard) | — | — | 2: paper edges and halftone smear (03 §4) | 4 | Its blue logic is kept; its materials are dropped |
| Wren 7 / Halden Labs | — | — | — | 2 | A name, not a concept; "Halden" is also a real place name |

**Why FOLD HERE wins**
1. **The hook is a wish everyone has twice:** never fold laundry again, and a flat big enough to stretch your arms in.
2. **The format is the medium.** In a felt world, a fold is a gorgeous image, not a VFX problem. That is the strongest anti-slop position available: the look cannot be swapped for a generic AI style without losing the story.
3. **It newsjacks the 2026 AI-gadget and subscription moment** (laundry robots on monthly plans, AI pins, "free trial ended") with a fictional company and product, so it is never tied to any real brand.
4. **It is structurally different from the reference** (space, not time; a peg, not a chat; blue, not red; a woman and her neighbour, not a man and Megan) while using all of its craft.

### 8.2 Runner-up 1: SMALL PRINT (swap-ready)
**Logline:** *A grandmother on her last week of night shifts at a 24-hour laundromat finds that the old till's overnight firmware update, TILL 9, grants wishes, and prints the terms and conditions afterwards.*
- **Use:** 04 §4 as written (Ruth, Teo, TILL, Big Gus, the orphan sock). The fix for the missing newsjack is that the till updates itself overnight (`TILL 9 · NEW FIRMWARE`).
- **Swap cost:** new character sheets; the set changes from a bedsit to a laundromat. The Fold sound kit becomes a receipt-printer kit. The colour dial becomes 03-A's ultramarine freeze, or sodium-to-cyan.

### 8.3 Runner-up 2: TANDEM (swap-ready)
**Logline:** *Tandem 3 earbuds "translate anything", so a retired gardener tries them on her greenhouse. The tomatoes have been waiting years to complain, and when she switches on "Two-way", the greenhouse starts listening to her.*
- **Use:** 03 Direction C (glazed-ceramic greenhouse, acid-green state) and the 01 §7a "Tandem 3" beat pattern. Use matte bisque faces only (no glaze on skin) to avoid the glossy drift.
- **Swap cost:** the hardest to produce of the three (ceramic faces, subtitle chips for the plant "voices").
