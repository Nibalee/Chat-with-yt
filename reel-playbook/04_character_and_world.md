# 04 — Character & World: design, performance, consistency, and an original cast

Reel: @eliotroom, "Fable 9 just came out! Episode 01". 1080x1920, 24 fps, 128.94 s, 53 detected shots (average shot about 2.4 s). Posted 2026-12-01. About 62K likes at download.
Role of this document: character design and performance direction. Its job is to make our own original series without "AI slop".

**Labels used throughout**
- **[OBS]** Observed. You can see it in a frame or hear it in the transcript. A timestamp is given.
- **[INF]** Inferred. This is my interpretation, a likely production method, or audience psychology. Treat it as a hypothesis.

**Evidence paths.** All paths are under the scratchpad evidence folder. It can be cleared, so copy anything you want to keep.

| Sheet | Absolute path | Contents |
|---|---|---|
| 1 fps sheets | `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/sheets/sec_01.jpg` … `sec_05.jpg` | Whole reel at 1 frame/s, labelled |
| A | `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/character/cs_A.jpg` | 0.3, 2.0, 3.0, 4.3, 8.6, 16.6, 17.6, 18.3 s |
| B | `…/reel/character/cs_B.jpg` | 18.6, 27.6, 28.4, 33.4, 35, 37.5, 40.3, 44 s |
| C | `…/reel/character/cs_C.jpg` | 46.2, 47.5, 61.5, 62.5, 63.5, 66, 67.5, 69 s |
| D | `…/reel/character/cs_D.jpg` | 70.5, 71.8, 72.6, 73.5, 74.5, 80.5, 82.5, 83.5 s |
| E | `…/reel/character/cs_E.jpg` | 84.2, 86.8, 88, 89.2, 90, 91, 92.5, 101 s |
| F | `…/reel/character/cs_F.jpg` | 102.5, 104, 109.5, 110.5, 111.5, 114.5, 115.5, 117.5 s |
| G | `…/reel/character/cs_G.jpg` | 118.5, 119.5, 121.5, 122.5, 124.5 s |
| H | `…/reel/character/cs_H_checkbox.jpg` | 56.0–59.0 s: the "Exclude user" checkbox gets ticked |
| I | `…/reel/character/cs_I_wake.jpg` | 45.6–47.2 s: the snap back to normal time, with morphing artifacts |
| J | `…/reel/character/cs_J_eye.jpg` | 39.6–45.4 s: eye extreme close-up push-in |
| K | `…/reel/character/cs_K_crops.jpg` | Full-res crops: opening face (0.3), nostril artifact (17.6), wide face (63.5), dive face (121.5), Megan (110.5, 114.5) |
| L | `…/reel/character/cs_L_code.jpg` | On-screen code (15, 20 s) |
| float | `…/reel/character/h/float90b_grid.jpg` | Full-body proportions with a ruler (89.9 s) |

(`…` = `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad`)

---

## 1. Findings

### 1.1 Protagonist design sheet (the unnamed "you")

**Proportions [OBS, measured at 89.9 s, float sheet]**
- He is about **4.6–5 heads tall**. Head top to chin is about 170 px and head to shoe sole is about 790 px. The legs are slightly bent, so the real figure is close to 5 heads. A realistic adult is about 7.5 heads. This is a puppet ratio: a large, heavy head on a thin body.
- **Lanky limbs, narrow shoulders, long thin neck.** The neck is visible as a distinct stalk between the collar and the jaw at 3.0, 4.3, 62.5 and 67.5 s.
- The arms are long. Hanging relaxed (89.9 s), the hands reach mid-thigh. The outstretched arm at 67.5 s nearly spans the bed.
- The hands are large relative to the wrists, with long fingers (4.3, 18.3, 66 s).
- He reads as vertical and drooping. Every major line in the design falls downward: nose, eyelids, brows, shoulders, sweater hem.

**Face shape language [OBS]**
- **Head:** a long vertical rectangle that tapers to a narrow, long chin. The jaw is long and the cheeks are flat (16.6, 33.4, 74.5 s).
- **Nose:** the signature feature. It is long, wedge-shaped and straight-bridged, and it starts right between the brows. In profile it projects about a quarter of the head length forward (3.0, 4.3, 62.5 s). The tip is bulbous and flushed pink-coral, the warmest spot on the face. From the front it takes about a third of the face height (16.6, 73.5 s).
- **Brows:** heavy, separate slabs with incised grooves, like carved or sculpted pieces glued on (61.5, 62.5, 74.5 s). They are thick and set low. The inner corners lift for worry (16.6, 33.4 s) and one arches for skepticism (18.3 s).
- **Eyes:** small relative to the face and set close under the brow mass. The irises are dark brown (about #41271F in-grade). **The upper lids are droopy and cover about 30–45% of the iris** at rest, giving him a permanent "tired, unimpressed" look. There are visible lower-lid bags (16.6, 33.4, 74.5 s).
- **Mouth:** small, thin-lipped and set close under the nose. At rest it is a flat line with slightly downturned corners (16.6, 61.5, 82.5 s).
- **Ears:** large, low-set and flushed rosy (16.6, 92.5 s).
- **Stubble:** painted or flocked dots along the jaw, chin and upper lip, sparse and uneven (16.6, 74.5 s).
- **Asymmetry:** deliberate. One brow sits higher and the face is slightly crooked (18.3, 33.4 s). [INF] This is a large part of why he does not look like stock CG.

**Skin and material finish [OBS]**
- The face reads as **carved, painted wood**. Vertical wood grain runs across the forehead and cheeks, very visible at 61.5, 73.5 and 74.5 s and in the red eye extreme close-up at 40–45 s.
- Matte paint with soft rouge on the cheeks, nose and ears.
- A thin crack or check line sits between the brows (40.5–45 s, 73.5 s), like a split in the wood. [INF] It may be a frown line drawn as a wood check, which reads as both.
- The hands are smoother: sculpted clay or resin with a warm orange-peach tone (4.3, 66 s).
- **Hair:** real-fibre doll hair (mohair or wool roving). Close-ups show stray flyaway strands catching backlight (16.6, 17.6, 61.5 s). Messy, side-swept, collar-length, very dark brown with an aubergine or burgundy tint.

**Costume [OBS]**
- **Sweater:** a moss or olive-green hand-knit crew neck. The stockinette stitch is real and visible at miniature scale, the rib cuffs and hem are visible (66, 67.5, 88 s), and the yarn is slightly fuzzy with pilling.
- A **white running stitch (dashed thread) crosses the chest** along the yoke seam (16.6–28.4 s). This is a lovely handmade tell.
- **Shirt:** off-white collared shirt under the sweater. The collar points stick out and a button is visible at the neck (16.6, 33.4 s).
- **Trousers:** dark charcoal to near-black, plain (88, 118.5 s).
- **Shoes:** brown leather lace-up derbies, scuffed, with a darker welt (89.2 s).
- No logos, no glasses, no jewellery and no watch, which matters for a story about time.

**Palette [OBS].** Values were sampled from frames. "In-grade" means as rendered under the warm grade. "Design value" is my [INF] neutral-light equivalent, for use in reference sheets.

| Element | In-grade sample | Design value (neutral) |
|---|---|---|
| Face (lit wood) | #AA7F69 | #C99A7E pale warm limewood |
| Cheek/nose/ear blush | #9C5D46 / #A55E4D | #C9705C coral-rose |
| Brows | #5A3F39 | #5B4038 |
| Hair | #2C201B (close) | #2E1F1C, aubergine highlights #4A2A30 |
| Iris | #41271F | #4A2E22 |
| Lips | #8B493E | #9A5548 |
| Sweater (moss) | #413F2E (shadow) | #5E6B45 |
| Shirt collar | #AE9E8E | #D8CFC2 |
| Trousers | ~#100C0C | #1F1D1C |
| Shoes | #642219 | #6B3A26 |
| Mug (prop) | #843A18 | #8E2A22 oxblood |
| AI UI coral / paper | #B95D3A / #DEBC9B | ~#D9734E / ~#F1E6D6 |

**Silhouette at phone size [OBS + INF]**
- In wide shots (35–37.5, 63.5, 80.5, 90 s) he is only about 120–200 px tall on a 1080-wide frame. He still reads instantly because of three shapes: the **nose spike**, the **dark hair cap**, and the **green torso block over dark legs**.
- In profile (3.0, 4.3, 80.5, 90 s) the nose makes him identifiable as a pure silhouette.
- [INF] The green sweater against warm ochre walls and dark wood is the colour key. He is the only cool-green mass in a warm room, so the eye finds him in under a second, even under the red grade.

**Why he is appealing and memorable [INF]**
1. **One exaggerated feature, everything else plain.** The long nose is the caricature hook, like a Wallace or Aardman-style signature. The costume is deliberately ordinary, so the face carries the identity.
2. **Melancholic deadpan.** Heavy lids, low brows and a flat mouth set a *default* of mild sadness and tiredness. Every reaction is measured against that baseline, so a tiny smirk (27.6 s) or a dropped jaw (73.5 s) reads loudly.
3. **Everyman markers.** He wears a hand-knit sweater, sits on an old wooden chair at a cheap desk, drinks from a chipped mug and has stubble. He looks like someone who works from home and never quite gets dressed up. There is no hero costume and no glamour. [INF] He looks like he could be your flatmate, your brother or you at 1 a.m.
4. **Handmade materiality equals warmth and trust.** The wood grain, real knit and fibre hair signal craft. A viewer forgives an absurd premise from something that looks lovingly made.
5. **Asymmetry and wear.** The crooked brows, uneven stubble, wood check and chipped mug all make him feel *specific*, the opposite of generic AI "perfect face".

---

### 1.2 Performance / acting log (every shot where he is visible)

The VO is second person, present tense, flat and matter-of-fact (transcript). Average shot is about 2.4 s. Detected cuts are in `cut_list.txt`. Some soft transitions are merged into one detected shot: #19 covers 34.08–48.25 s.

| # | Time (s) | Framing | Expression | Eyes | Micro-action | Against VO → effect |
|---|---|---|---|---|---|---|
| 1 | 0.0–0.6 | Wide, profile at desk | Neutral, lips slightly parted | At screen | Hands on keyboard/mouse | "Fable 9 just came out." Establishes the posture: a person at a screen, like the viewer. **Face is off-model here (see 1.3).** |
| 3 | 2.3–4.7 | Medium close-up, profile | Faint private smile at 4.3 | Down at screen | Starts typing, leans in | "So you decide to challenge it." A small playful smile is the only sign of motive. |
| 5 | 7.9–9.4 | Medium, profile | Heavy-lidded, bored | At screen, over the mug | **Sips from the red mug** | "It thinks for about 20 minutes." The sip is the time-passing gag. Deadpan waiting. |
| 7 | 16.4–18.8 | Close-up, frontal | Brows pinched up in the middle, mouth flat → one brow up, mouth pressed | Down, reading (16.6) → **sidelong glance to camera-left** (18.3–18.6) | **Dismissive hand flick** at 18.3 | "You don't understand a line of it. You don't believe any of this." The face *underplays* the VO: no head-shake, just a side-eye and a flick. |
| 9, 12 | 21.7–26.0 | Inserts: hands only | — | — | Inserting chip, bending wires into the glass | "You build it. It takes 10 minutes." The hands perform and the face rests. |
| 14 | 27.3–28.7 | Close-up, 3/4 | **Smug half-smile**, one eye almost closed (27.6) → sly sidelong smile (28.4) | Half-shut, then sideways | Slow blink | "Yeah, right." This is his most *broad* moment, and it is only a smirk. Pure deadpan comedy. |
| 18 | 32.9–34.1 | Close-up, 3/4, tight | Smile drained, brows up in the middle, lips parted | **Down-right to the glass** | Still | "The water in the glass boils instantly. You turn to the glass." Shows the dawning worry in one eye move. |
| 19a | 34.1–38 | Wide, 3/4 at desk | Slack, frozen, heavy lids | Toward camera, unfocused | **None: he is literally frozen** | "Your face goes heavy. You can't move." Acting by stillness. The light does the work as it darkens to red. |
| 19b | 39.6–45.5 | **Eye extreme close-up, red**, slow push-in | Mouth slightly open (40.3) | **One unblinking eye, pupil fixed.** The monitor's red reflection sits in the cornea. | None. The camera moves and he cannot. | "Your thoughts are slowing down." See 1.2.1. |
| 19c | 45.9–46.3 | Wide | **Whiplash gasp**: head snaps back, arm flies up | — | Big jerk | "Everything comes back at once." **The only broad body action in Act 1**, and it is where the AI morphing artifacts are worst (sheet I). |
| 19d | 46.4–48.2 | Wide | Face down on keyboard | Closed | Slumped | Exhausted collapse. Deadpan aftermath. |
| 25 | 61.1–63.3 | Close-up 3/4 → profile | Flat, watchful | Down-right → sideways to the left | Slight head turn | "The light goes a shade redder." |
| 26 | 63.3–64.4 | Wide, at desk | **Eye-roll up and sideways**, mouth flat | Up and off | None | "That's all." Deadpan disappointment. Very funny because it is so small. |
| 28 | 65.8–67.1 | Medium | Concentrating, weighing | Down at the mug | **Weighs the mug in both hands** | "It's heavier than before." The prop carries the physics. |
| 29–30 | 67.1–70.3 | Medium-wide standing; hand insert | Neutral | Down at the bed | Arm straight out, fingers open | "You hold it out over the bed and you let go." |
| 31 | 70.3–72.8 | Mug in focus, him soft behind | Blank → lips parting | On the mug | Bends to follow it | "It falls slowly like it's sinking through honey." |
| 32 | 72.8–74.8 | **Low-angle extreme close-up**, mug foreground | **Small "O" mouth, awe** (73.5) → **quiet closed-mouth smile** (74.5) | Down at the mug | None | "This is crazy. It works. It really works." The VO is excited and the face is only quietly delighted. This is the one warm beat, and it builds empathy before the catastrophe. |
| 36 | 79.8–82.0 | Wide, profile, red | Flat | Off right | Hand on mouse | "The room goes darker red and silent." |
| 37 | 82.0–83.8 | Close-up, frontal, amber-red | **Maximum deadpan**: heavy lids, mouth flat | Down and slightly off | None | Holds on his blank face before the fly reveal. |
| 38 | 83.8–85.0 | Fly sharp, him blurred behind (rack focus) | — | Toward fly | — | "A fly is hanging over your desk." |
| 40 | 86.5–88.9 | Wide, side | Mild surprise, mouth slightly open | Forward | **Stands up, pushing off the desk.** The chair is pushed back. | "You stand up." This is the fatal micro-action, revealed later at 102.5 s. |
| 41 | 88.9–89.6 | Shoes insert | — | — | Feet leave the floor | "You drift up." |
| 42 | 89.6–92.1 | Wide | Passive | Forward | Body goes horizontal, limp, rising to the ceiling | "Gravity has no time to catch up." Played as helpless drift, not swimming. |
| 43 / 46 / 49 | 92.1–96.0, 101.5–102.3, ~115.5 | **Upside-down extreme close-up** against the ceiling | Brows pinched, worried | **Looking "down" (up in frame) at the chair** | None | "Below you, your chair is still rolling back." The surreal angle makes him the frozen observer. |
| 47 | 102.3–104.6 | Flashback detail: chair and his body | — | — | Body leaves the chair; the chair slides | "You pushed it when you stood up." Cause and effect are made visible. |
| 50 | 117.0–117.9 | Wide | — | — | Upside down on the ceiling, curling | "…don't have time to reach her." |
| 51 | 117.9–120.5 | Legs on the ceiling | — | — | **Pushes off; the ceiling cracks** | "You push yourself off the ceiling. It breaks under your legs." |
| 52 | 120.5–123.3 | Wide | Determined, lids still heavy | At the desk/mouse | **Superman dive, arms outstretched** | "You reach for the mouse." The biggest pose in the film, and the face *still* barely changes. |
| 53 | 123.3–126 | Hand insert | — | — | Fingers reach and touch the mouse | Cliffhanger. Title card at about 126 s. |

**How minimal is the acting? [OBS + INF]**
- **About 90% of the facial acting is micro:** eye direction, lid height, one brow, a smirk. There is almost no talking and no lip-sync. He never speaks.
- **Broad moments are physical, not facial:** the whiplash (46 s), the float (90 s), the push off the ceiling (119 s) and the dive (121 s). Even then the face stays heavy-lidded.
- [INF] This is the comedy engine. **The VO describes extraordinary things in a flat voice, and the face reacts at about 10% intensity.** The gap between event size and reaction size is the joke ("Yeah, right." → smirk; time stops → eye-roll "That's all.").
- [INF] It is also a **production choice that suits AI**. Small expressions on a held face are far easier to keep on-model than big emotes and dialogue.

#### 1.2.1 Where the camera uses the eyes
- **40–45.5 s (sheet J) [OBS]:** a single slow push-in on one eye under total red light. The eye does not blink or track, and the pupil stays fixed. The red monitor glow sits in the cornea. The wood grain on the face becomes a texture like dried skin. The mouth is open a slit at 40.3 s.
- [INF] This is the horror beat, an "I'm trapped in my body" image. It also neatly avoids animating a performance: the *camera* moves, not the character.
- **Other eye-led beats [OBS]:** the sidelong glance (18.3 s) for disbelief, the half-closed smirk-eye (27.6 s) for smugness, the eyes dropping to the glass (33.4 s) for fear, the eye-roll (63.5 s) for disappointment, and the upside-down eye looking at the chair (92.5 s) for helplessness. **The eyes and lids are the main acting tool. The mouth is secondary.**

---

### 1.3 Consistency check: where his design drifts

This is the most useful section for our production. Severity: **H** = an attentive viewer could notice; **M** = noticeable on pause; **L** = only on frame-stepping.

| Time (s) | What drifts | Severity | Evidence |
|---|---|---|---|
| 0.0–0.6 | **Opening face is a different "actor".** The nose is much shorter and rounder, the eyes are big, round and alert with no droopy lids, and the face is more conventional CG. | H (but only 0.6 s) | sheet K top-left; sec_01 0s |
| 17.6 | **Floating nostril.** A dark slot appears on the cheek beside the nose for a few frames during the head turn. A classic generative artifact. | M | sheet K top-middle; sheet A 17.6 |
| 34–38, 46–48, 63.5, 80.5, 86.8 | **Hair changes in wide shots:** short, neat, sculpted *cap*, noticeably **burgundy/auburn** (#7C5432 in-grade) instead of the messy near-black fibre hair in close-ups. The nose is also shorter and the face rounder in wides. | M–H | sheet B 35/37.5; C 63.5; E 86.8 |
| 45.9–46.3 | **Face melts during fast motion.** The nose and eyes smear, there is a "double" face at 45.9 s, and the arm and hand are malformed (sheet I). | H on pause; M at speed (motion plus the light flash hide it) | sheet I |
| 46.6–47.2 | Slumped wide shot: the brow collapses to one thin dark line and the face is flatter. | L–M | sheet I |
| 69 vs 4.3 vs 124.5 | **Hands change style:** orange clay with simplified fingers (4.3) → **heavily wrinkled, aged, realistic** hand (69, macro) → smooth glossy CG hand (124.5). | M | sheets A, C, G |
| 92.5 / 101 / 115.5 | Upside-down extreme close-ups: the brows read as **striped/zebra** texture and the far brow floats detached near the nose. Skin is smoother and pinker, with no wood grain. | M | sheet E 92.5; F 115.5 |
| 121.5–122.5 | **Dive shot face is generic "3D animated feature":** smoother, longer and glossier hair, shorter nose. Still identifiable by costume and lids. | M | sheet K bottom-left; G |
| 70–72 vs 64–69, 75–76 | Prop drift: the mug is **matte with a chip** on the rim (3.0, 64–65, 69, 75–76) but **glossy, darker and chip-free while falling** (70–72). It could be rotation, but the gloss change is real. | L–M | sheets C, D |
| VO vs picture, 92–96 | VO: "your chair is still **rolling** back". The chair is a castor-less wooden ladder-back that **slides**. | L | sheet F / sec_04 96–98 |
| Sweater, collar, trousers | **Very stable.** Moss knit, white collar and dark trousers hold across every shot. The white chest running stitch is visible in every frontal close-up (16.6–28.4). | ✓ stable | — |
| Stubble, brows (non-inverted), heavy lids | **Stable in all close-ups and medium close-ups** (16–33, 61–83 s). | ✓ stable | — |

**What the drift pattern tells us [INF]**
1. **Effort went into close-ups and medium close-ups.** The face is most consistent exactly where the audience reads emotion (16–33 s, 61–83 s). Wides, fast-motion frames and extreme angles are where the model "relaxes" toward a generic face.
2. **Costume is the true identity anchor.** Even when the face drifts (0.3, 63.5, 121.5 s), the green knit, white collar and dark legs keep him "the same guy" at phone size. Design your character so the costume alone identifies them.
3. **The audience is very forgiving of drift that is (a) under 1 s, (b) inside motion, (c) under a heavy colour grade, or (d) in wides.** The reel has roughly 62K likes, and the comments in the pack were not analysed here, but the drift clearly did not kill it.
4. **The red grade is a consistency tool.** From about 79 s onward everything is under a strong amber-red grade, which flattens skin tone, hair colour and material differences between shots. [INF] It is very likely partly a deliberate cover.
5. **Holding still is a consistency tool.** The calmest shots are the most on-model.
6. Overall verdict [INF]: this is very likely AI-generated (image keyframes → image-to-video), with strong curation and short shots. It is not physical stop-motion: the morphing, the floating nostril and style-shifting hands are not things a puppet can do. The UI text is crisp, consistent and legible, so it was **very likely composited in post**, not generated.

---

### 1.4 The second-person POV paradox ("you" plus a specific man)

**[OBS]** Every VO line is "you" ("You type", "You don't believe any of this", "Your face goes heavy", "You reach for the mouse"). Yet we watch a very specific, unusual-looking man.

**Why it works [INF]:**
1. **It is the grammar of games and choose-your-own-adventure books.** "You" plus a visible avatar is how players already experience a third-person game. Viewers are fluent in "that's me, rendered as someone else."
2. **The deadpan face is a projection screen.** Because he under-reacts, viewers supply the feeling (the Kuleshov effect). A highly emotive face would contradict the viewer's own reaction, while a blank one absorbs it.
3. **The opening posture mirrors the viewer.** A person at a screen, typing to an AI (0–4.7 s), is literally what the viewer was doing before opening Instagram. The avatar matches the viewer's situation, not their face.
4. **The VO doubles as an inner voice.** "Yeah, right." "This is crazy. It works." These read as the protagonist's thoughts, so "you" becomes free indirect speech, like a narrator inside your head. The man is the body, and the VO is the mind that you share.
5. **Unexplained specifics make "you" intimate.** "You have an old Arduino in the drawer." "…the kitchen and **Megan**." Megan is never introduced. The narration assumes *you* know who she is, which makes the stakes feel personal. Each viewer fills in their own Megan.
6. **The gap is comic.** The VO tells you what you feel ("You don't believe any of this"), and the face shows a slightly different, smaller feeling. That micro-mismatch is part of the deadpan humour.
7. **Being specific lets him be a brand.** A faceless POV camera would be immersive but unmemorable. The long-nosed man becomes the series mascot, recognisable from a thumbnail, while "you" keeps the immersion. **You get the immersion of POV and the IP value of a character at the same time.**

---

### 1.5 Supporting cast

**Megan [OBS, sheets F and K]**
- On screen only about 109.5–114.5 s, first glimpsed **through a crack in the wall** (109.5–110.5), then in a wide shot of the kitchen (111.5–114.5).
- Design: long, wavy, chestnut-auburn hair (#78321C in-grade, design about #6E3426); mustard or ochre crew-neck sweater (design about #D9A441); gold bangles on the wrist; a small earring; rosy cheeks; a small straight nose.
- She is seated at a wooden kitchen table near a cream retro fridge, **eating a sandwich with her eyes closed**, wearing dark slippers.
- **[OBS] Style mismatch:** she is smoother, more symmetrical and more conventionally "animated-feature pretty" than him, with **no wood grain** and a much smaller nose.
  - [INF] Either less design investment, since she is a one-shot reveal, or a deliberate contrast between "the soft normal world" and his odd carved face. For our series, treat it as a risk: supporting characters must share the same material language.
- **Introduction strategy [INF]:** she appears only at the exact moment she becomes stakes ("She's standing right where it's going", 112.5 s). There is no setup, which saves screen time. The name alone implies a relationship. The **reveal through a crack** frames her like a vignette or a peephole, so we spy on her innocence.
- **Dramatic irony:** she is eyes-closed, blissfully mid-bite, while a chair approaches at "a thousand kilometres an hour". Her unawareness carries all the tension: we know and she does not. The mundane sandwich is the perfect counterweight to cosmic stakes.

**The fly [OBS, 83.8–86.5 s]**
- A near-photoreal macro housefly: red compound eyes, translucent veined wings, bristly legs.
- First seen sharp in the foreground with him blurred behind (rack focus, 84.2 s), then in a full macro shot with the wings "barely moving".
- [INF] It is the **clock of the episode**, a living speedometer for how slow time is. It is also the one photoreal element, which sells "we are in a real miniature" (macro photography of a real insect is exactly how a model set would look). It costs one shot and gives a memorable image.

**The red mug [OBS]**
- Oxblood ceramic with a **chip on the rim** (3.0, 64–65, 69, 75–76 s).
- On the desk from the first frame (0.3, 3.0, 4.3, 35–37.5 s) and sipped while the AI thinks (8.6 s).
- Becomes the **physics test object** (64–76 s): heavier, falls "through honey", lands on the blanket.
- **Stays on the bed for the rest of the episode** (90, 91, 117.5, 121.5 s), a continuity marker that rewards attentive viewers.
- [INF] Red against green is a complementary accent that echoes the coral AI button and foreshadows the red time-light. It works as a "life before vs after" object.

**The chair [OBS, 86.5–111.5 s]**
- A wooden ladder-back.
- It gets a **solo performance** (96–98 s), sliding alone, unhurried, across the empty floor while the VO says "It should have stopped by now."
- It then punches a **cartoon chair-shaped hole** in the wall (99–100.5 s). That is a Looney Tunes gag inside a melancholy world.
- It reappears in the kitchen with a slab of wall (111.5–114.5 s).
- The flashback (102.5–104 s) gives it a cause: *you* pushed it.
- [INF] Objects as characters means the furniture becomes the antagonist's weapon, without anyone being malicious.

**The AI ("Fable 9") as a character, expressed only through UI [OBS copy, sheets sec_01–02 and L]**

| Time (s) | UI copy / state | Personality read [INF] |
|---|---|---|
| 0.6–2.3 | Model picker: **"Fable 9 [New]"** with the cursor on it, above **"Fable 8 ✓"** | The upgrade itch. The protagonist is an early adopter. Sets up "new version = new danger". |
| 4.7–7.9 | User types "i want to stop time. make it" | — |
| 7–9.4 | **"Thinking 02:44" → "Thinking 18:42"** | Effortful and literal. It takes the absurd request seriously. |
| 9.4–14 | **"You will need:"** with item thumbnails: 1 Arduino, 2 wires, 1 glass of tap water | A recipe or shopping app tone. Banal, confident and helpful. |
| 14–19 | Code: `#include <Arduino.h> <math.h> <Claude.h>`, `double C = 299792458.0;`, `rsqrt` with `0x5f3759df` (the famous fast-inverse-square-root hack), `gamma(float beta)`, `twin(double years…)`, `if (speed() == 88)`, `claude.hold(gamma(1 - …`, `while (now() < FOREVER)` | **Pause-bait Easter eggs:** the speed of light, the Lorentz factor, the twin paradox and the "88 mph" time-travel nod. It rewards nerds and drives comments and rewatches. |
| 19–21 | **"Should I make it?"** → user: "yes" | Polite and eager to please. It asks permission and never warns. |
| 26–30 | **"Ready when you are."** [Start] | Calm, servile and cheerful just before catastrophe. That is the core irony. |
| 48–52 | **"Command stopped. Out of credits."** (credits text in red) [Add credits] | Transactional. The miracle is metered. It is a satire of AI subscriptions. |
| 52–54 | **"Credits added"**, then user: "I need more control" | Frictionless upsell. |
| 55–60 | **"Time control"** dial (normal ↔ slow) plus checkbox **"Exclude user"**. The user **ticks it at about 58.2 s** (sheet H). | Literal-genie UX. "Exclude user" is ominous: it means you are excluded from the effect, but it reads like you are excluded from the world. **The tick is shown, not narrated.** It is the hidden rule that makes Act 3 possible. |
| 123–125 | Send button and "Fable 9" label next to the reaching hand | The interface is the only off-switch. |

[OBS] The UI copy says **"Reply to Claude"** and the VO opens "Claude Fable 9". **The reel is an explicit parody of a real AI product** (its name, its coral asterisk-like avatar and its chat layout). **Our series must not do this.** See section 4.

[INF] **AI personality formula:** eager, literal, permission-seeking, metered and unbothered by consequences. It has no face, no voice and no menace in its tone. The menace lives in **UI affordances** (a checkbox, a dial, a credits wall). That is cheap to produce (no character animation), always on-model (text is perfectly consistent), and endlessly extensible (new buttons = new episodes).

---

### 1.6 World rules established in Episode 01

| # | Rule | Status | Evidence |
|---|---|---|---|
| R1 | The AI can produce impossible physics from **mundane hardware** (Arduino, two wires, tap water). | OBS | 9–14 s; VO |
| R2 | It **takes time to think** (about 20 min) and the user must **build** what it designs (about 10 min). | OBS | 7–9 s; VO 7.1–8.4, 24.5–25.1 |
| R3 | **Power is metered.** "Out of credits" stops a command mid-effect, and credits can be bought instantly. | OBS | 48–54 s |
| R4 | **Without exclusion, the user is also slowed**: face heavy, can't move, thoughts slowing, everything red and dark. | OBS | 34–45.5 s; VO |
| R5 | **Time rate is shown by colour.** Slower means redder, darker and quieter ("a shade redder", "darker red and silent"). | OBS | 61, 79–81 s VO; grade |
| R6 | **"Exclude user"**: the user moves at normal speed while the world is slowed. | OBS (visual tick at 58.2 s) | sheet H |
| R7 | **Relative speed makes the user dangerous.** A little push is "a thousand kilometres an hour" for objects. Gravity "has no time to catch up", so he floats. | OBS | 86.8–107.6 s VO |
| R8 | Objects keep the momentum he gives them **and keep moving** (the chair crosses the room and breaks walls). | OBS | 92–111 s |
| R9 | Other people are **unaware** and frozen or slow. | OBS | Megan 109–114 s |
| R10 | **Damage persists** (holes in walls and ceiling stay in later shots). | OBS | 111–122 s |
| R11 | The only off-switch is **the interface** (mouse, Send). | OBS | 120.5–126 s |

**Promises for later episodes [INF]**
- **Payoff of the cliffhanger:** does he stop it in time, and is Megan hurt? This is the obvious hook for Episode 02.
- **Credits as a ticking clock (Chekhov's credits):** they ran out once, so they will run out again at the worst moment.
- **"Exclude user" will have a cost.** Being outside time may isolate him, age him, or make him unable to come back.
- **Colour as a time map** can extend: perhaps blue or white for faster, or something else for reverse.
- **Version escalation** (Fable 8 → 9): each new version could bring a bigger, stranger request and more ominous checkboxes.
- **Persistent damage and continuity** (the mug on the bed, the wall holes) means the room accumulates scars across episodes, which rewards a binge.
- **A recurring structure per episode:** an absurd wish, a mundane build, the miracle, an escalation, a dangerous side-effect, a reach for the off-switch.

---

## 2. Why it works: principles of appealing stylized characters for short-form

1. **One hook feature, pushed hard; everything else understated.** Here it is the nose. A viewer must be able to describe the character in five words ("long-nosed guy in green sweater").
2. **A default emotional resting state.** He rests at "tired, mildly sad". A resting state makes small changes readable and gives the character a *personality* without dialogue.
3. **Under-react to the absurd.** Comedy comes from the gap between the size of the event and the size of the reaction. Keep reactions at 10–30%, and save 100% for one physical beat per episode.
4. **Eyes and lids are the performance.** Design lids with a wide range (heavy ↔ wide). Eye-direction changes are cheap, readable and stay on-model in AI.
5. **Silhouette first, at 200 px tall.** Test every design as a black fill at thumbnail size. Profile must be unique.
6. **The costume is the identity anchor.** A single saturated garment colour that no one else in the world wears. Faces drift in AI, but a moss knit does not.
7. **Handmade material honesty.** Wood grain, real knit, fibre hair and chips read as care. Material texture is also a style lock that resists the generic AI look.
8. **Designed asymmetry and wear.** A crooked brow, uneven stubble, a chipped mug. Perfection reads as synthetic.
9. **An everyman context.** An ordinary job, room, sweater and mug. Specific *objects*, generic *status*. That gives "you could be him".
10. **Introduce supporting characters exactly when they become stakes.** Name them as if the viewer already knows them.
11. **Let objects act.** The mug, chair and fly each get a solo shot and a job (time-meter, physics test, weapon).
12. **Give the non-human character a voice through its interface.** Microcopy, latency, pricing and affordances. It is cheap, consistent and extensible.
13. **Short shots, held faces.** About 2.4 s average shot length. Faces mostly static while the camera or props move. This is good for retention and for AI consistency.

---

## 3. Character consistency playbook for AI production

### 3.1 The reference package ("bible") — build it before any shot

Produce each item as a **single clean image on a neutral mid-grey or warm-grey seamless background**, flat even light (soft key, no coloured gels), at 2048 px or more, at the **same scale and the same lens look** (about 85 mm equivalent, no wide-angle distortion).

| Asset | Contents | Why |
|---|---|---|
| **Turnaround** | Front, 3/4 front (left), profile (left), 3/4 back, back. The same pose (A-pose or relaxed), the same height line. | Identity from every angle. Profile is critical for a nose-hook design. |
| **Head turnaround (close)** | Front, 3/4, profile, and 3/4 from below and from above | Close-ups carry the acting and need the most fidelity. |
| **Expression sheet** | 8–12 heads, all the **same angle (3/4)**: resting default, skeptical side-eye, smug half-smile, dawning worry, awe "O", quiet smile, eye-roll, frozen/slack, determined, asleep. | Locks the *range* and stops "Pixar over-emote". |
| **Lid & eye chart** | Lid heights 0/25/50/75/100%, plus eye directions (9-point grid) | The main acting tool. Fixes eye size and iris colour. |
| **Hands sheet** | Relaxed, typing, holding a mug (two-handed), pointing, open reach, fist, flat on a surface. **Five fingers each, with nail and knuckle style.** | Hands were the worst drift in the reel. |
| **Costume detail sheet** | Knit stitch close-up, collar and buttons, cuffs, hem, trousers, shoes (both sides), plus a fabric swatch with hex values | Costume is the anchor at a distance. |
| **Material swatches** | Skin surface (grain, paint, blush), hair fibre, eye gloss | Stops the material drifting toward glossy CG (121.5 s). |
| **Silhouette sheet** | Black fills at 120 px and 300 px height: front, profile, 3 key poses | QC for phone readability. |
| **Scale sheet** | Character next to their chair, desk, mug and doorway | Prevents props from changing size (mug, chair). |
| **Prop sheets** | Each hero prop in 4 views with its wear marks (for example the chip position) | Props were drifting too (mug gloss). |
| **Set plates** | The main locations from 3–4 fixed camera positions, empty | Reference for background consistency. |

### 3.2 Locked descriptor text (template)

Write one paragraph per character. **Paste it verbatim into every prompt, in the same order, never paraphrased.** Order: style/material → body ratio → hook feature → face → hair → costume → palette → "always" and "never" lists.

> `[STYLE]` miniature handmade puppet, stop-motion film still, physical materials, shallow depth of field, macro lens
> `[BODY]` about 5 heads tall, <build>, <shoulders>, <limbs>
> `[HOOK]` <the one exaggerated feature, with measurements in words: "nose about one quarter of head length">
> `[FACE]` <eye size and lid state at rest, brows, mouth, ears, asymmetry, skin texture>
> `[HAIR]` <material, length, colour name plus hex, parting>
> `[COSTUME]` <garment 1 colour plus hex, knit/fabric, detail>; <garment 2>; <shoes>
> `[ALWAYS]` <3–5 invariants: e.g., "chip on mug rim at 2 o'clock", "white running stitch across chest">
> `[NEVER]` <glossy CG skin, symmetrical face, big round eyes, logos, smile with teeth, etc.>

Keep a **negative list per character**. Most generators take it as plain-language "avoid" text rather than a weighted negative prompt.

### 3.3 Reference-image workflows (what current tools support, December 2026)

**How this was verified.** I verified these with web searches on 2026-12-03. Direct page fetches from `ai.google.dev` and `kling.ai` were **blocked by this session's network**, so the details below come from search-result excerpts of official pages (Google blog, ByteDance Seed blog, Runway help centre, Midjourney docs and updates, Kling blog and guide) plus reseller docs (fal.ai, Runware, WaveSpeed). **Recheck limits in each tool on the day you start.** These features change monthly.

| Tool | Character-reference mechanism (as found) | Confidence |
|---|---|---|
| **Nano Banana Pro (Gemini 3 Pro Image)** | Up to **14 reference images**. Google says it can keep **up to 5 people** consistent. Google's own model page warns that multi-image blending "may sometimes produce… artifacts". Nano Banana 2 (Gemini 3.1 Flash Image) also takes up to 14 refs. | High (Google blog) |
| **Midjourney** | **Omni Reference (`--oref`, weight `--ow`) works on V7 only**, takes 1 image and costs 2x GPU time. V8.1/8.2 is the default, but an official update says V7 omni-ref "remains usable while we finish training the improved version for V8". Character Reference (`--cref`) is reported absent on V8. | Medium-high (MJ docs/updates; V8 details partly third-party) |
| **Runway Gen-4 References** | A consistent character from **a single reference image**. **Up to 3 active references** per generation, addressed as "image 1/2" in the prompt. A third-party (Scenario) page claims web-UI availability changed. Check your plan. | Medium |
| **Kling 3.0** | **Elements**: reusable character/prop references built from 2–4 images or a video, with optional voice binding, a "Bind Subject" consistency toggle and multi-shot. | Medium-high (Kling blog via search) |
| **Kling 4.0** (announced late Sept 2026, full launch said to be October) | Omni Reference. Per Kling's guide, **up to 7 elements (up to 3 video elements), at most 15 reference inputs in total**. Up to 30 s generations. Elements are built from a **frontal image plus extra angles**, which matches the fal.ai/Runware schemas with a `frontal_image`. | Medium (official guide via search excerpt; not fetched directly) |
| **Seedance 2.0 (ByteDance)** | Up to **9 images + 3 video clips + 3 audio clips** at once. Roles are assigned by tag ("the character is from @Image 2"). A Luma guide says realistic human faces may be blocked, so **stylized characters are favoured**. | High for limits (ByteDance blog) |
| **Google Veo 3.1 → Gemini Omni** | Veo 3.1 supported **up to 3 reference images** ("ingredients"). Google's docs say the **Veo 3.1 preview model IDs were shut down 2026-10-22**, with migration to **Gemini Omni Flash (`gemini-omni-1.1-flash`)**, launched at I/O on 2026-05-19, with image-role references (start frame, style, subject). | Medium (search excerpts of Google docs) |
| **Sora (OpenAI)** | "Character cameos" are reusable **non-human** characters (pets, objects, original personas) created from a short video and tagged in prompts. Human likenesses are not allowed. | Medium (press coverage, Oct 2025) |
| **Cross-model ID layers** | For example, Higgsfield "Soul ID" claims to work across Kling 3.0, Veo 3.1 and Seedance 2.0. | Low (vendor blog) |

**Recommended pipeline [INF, from the reel's drift pattern plus the tool capabilities above]**

1. **Design phase (image model).** Iterate the design in Nano Banana Pro or Midjourney V7 until it is approved. Then generate the bible (3.1) **from a single approved master image**, feeding it back as a reference each time.
2. **Optional but strongly recommended: build a physical or 3D master.**
   - Either sculpt or 3D-model a rough head (Blender, or a real clay or wood maquette) and render or photograph the turnaround under neutral light.
   - Real turnarounds beat generated ones for angle consistency, and the reel's weakest angles (upside-down, extreme low) are exactly where a 3D master helps.
   - [INF] A physical maquette also gives *real* material texture, which suits the handmade aesthetic.
3. **Curate a "golden set".**
   - Pick 1 front, 1 3/4, 1 profile, 1 back, 3 expressions and 1 hands image. **These exact files are the only references used** in production. Never use generated shots as new references; that is how drift compounds.
   - Version them (`ruth_front_v03.png`).
4. **Keyframe first, then animate.**
   - For each shot, generate a **still keyframe** with an image model, using the golden set plus a set plate as references.
   - Fix the keyframe (inpaint face, hands and props) until it passes QC (3.5).
   - Only then go to video, as image-to-video (start frame) or as references or elements in Kling, Seedance or Omni.
   - Use **start and end frames** where available, to stop the face wandering mid-shot.
5. **Bind elements per character.** In Kling or Seedance, create one element per character, using frontal plus angles from the golden set, and one per hero prop (mug-equivalent). Reuse them across all shots of a season.
6. **Shoot to the model's strengths.**
   - Shots of 2–4 s.
   - Held faces with the camera moving.
   - Acting through the eyes.
   - Physical action in wides or under motion and grade.
   - Hands mostly in dedicated insert shots, generated separately and fixed.
7. **Generate 4–8 takes per shot and pick.** Budget for a curation ratio of about 5:1.
8. **Do UI, text and titles in post** (After Effects, Figma export, or a motion template). Never generate on-screen text.

### 3.4 What to fix in post

- **Face continuity:** frame-level inpaint or paint-out of transient artifacts (the reel's floating nostril at 17.6 s and melt at 46 s). Use face-swap or "re-face" passes from the golden set *only* on stylized faces, and check per frame.
- **Hands:** finger count, nail style and skin material. Swap in a fixed hand plate where needed.
- **Colour:** one master LUT per location plus a time-of-day grade. Use a **strong narrative grade** (like the reel's red) to unify shots. Match hair and costume hues with targeted HSL keys (for example, pin the sweater hex).
- **Unifying texture:** add a consistent film grain, gate weave, slight vignette and lens softness to all shots, so different generations sit in one "camera".
- **Stop-motion cadence (optional):** conform motion to **on twos (12 fps holds in 24 fps)** with slight frame-to-frame "boil" on fabric. This hides micro-morphing and sells the puppet look. [INF] Use it carefully: it can also make AI smear more visible on fast moves.
- **Props:** keep wear marks (chip position, stains) continuous by compositing a prop plate when needed.
- **UI:** fully designed and animated in post. Keep cursor motion consistent and the fonts locked.
- **Audio covers seams:** a whoosh, bass drop or silence on a cut lets you place your weakest frames at the transition.
- **Retime and trim:** cut 2–4 frames earlier or later to remove the worst morph frames. Most melts happen at the start or end of fast actions.

### 3.5 QC checklist (run per shot, at phone size first, then frame-step)

- [ ] **Silhouette test:** at 300 px tall, black fill, is the character instantly identifiable?
- [ ] **Hook feature** is present and the correct size (nose or equivalent). Compare against the golden profile.
- [ ] **Eye size, lid height at rest and iris colour** match the lid chart.
- [ ] **Brows:** shape, thickness and asymmetry side correct. They are not floating or striped.
- [ ] **Hair:** colour (check the hex under neutral grade), length, parting and material (fibre vs sculpted). Is it the same in wides as in close-ups?
- [ ] **Skin material:** texture present (grain or felt), no glossy CG sheen, blush in the same places.
- [ ] **Costume:** garment colours (hex), signature details (stitching, buttons), cuffs, shoes.
- [ ] **Hands:** five fingers, the same nail and knuckle style, the same material as the face.
- [ ] **Age read:** has the character aged or younged? (Watch macro hands and under-eye detail.)
- [ ] **Props:** size relative to the hand, wear marks, gloss.
- [ ] **Frame-step the fast-motion moments.** Any melt, duplicate face, extra limb or limb merging into furniture?
- [ ] **Off-model angles** (upside-down, extreme low or high): do they still match the 3D/maquette turnaround?
- [ ] **Text:** no generated text anywhere in frame. All text is composited.
- [ ] **VO/picture agreement:** does the picture match what the narration says ("rolling" chair problem)?
- [ ] **Grade:** matches the location LUT, and the time-rate colour rule is respected.
- [ ] **Continuity log** updated (what is broken, where props are).

---

## 4. Original series proposal: *SMALL PRINT*

**Logline.** In a 24-hour laundromat at night, a grandmother on her last week before retirement and her grandson find that the old receipt-printing till behind the counter grants wishes. Every wish comes with terms and conditions, printed after the fact.

**Why it is clearly distinct from Eliot Room's series**
- **Cast:** an older woman and a child, not a lanky man. **No long nose and no green sweater** on anyone.
- **World:** a laundromat (tiles, machines, steam, sodium streetlight), not a cosy wooden bedroom.
- **Material language:** **needle-felted wool faces and papier-mâché**, not carved wood.
- **The AI has no chat window.** It speaks only through **thermal receipts, tickets and a pole display** on a 1980s cash-till form factor, with a stamped smiley. There is no asterisk avatar, no "Fable" and no real-company names or parodies.
- **Time-rate colour rule:** this series uses **"debt shown by paper length"** (the receipt gets longer as the cost grows), not a red grade.
- **Narration:** still second person ("you"), since that is a narrative device rather than IP. Here **"you" is Ruth**. Even-numbered episodes could hand "you" to Teo.

**Global style lock (all characters)**

> `miniature handmade stop-motion puppet film still, needle-felted wool faces with visible fibre fuzz, papier-mâché and painted card props, real knitted and woven miniature fabrics, tiny scale, macro lens, shallow depth of field, warm sodium-orange streetlight through steamed windows mixed with cool teal fluorescent tubes, slight film grain`

**Set palette:** laundromat teal tile #2F7F7A, machine cream #EDE3CC, sodium orange #E39A3B, night navy #1C2740, steam white #F4F1EA.

---

### 4.1 Protagonist A — RUTH BEDNAR-ADEYEMI ("you")

- **Concept:** 63. She runs the night shift at the laundromat, has five shifts until retirement, is unimpressed by everything, and is secretly scared of the quiet afterwards. Her deadpan is *weary competence*. She has seen every kind of stain and assumes the miracle is a scam.
- **Shape language:** **square bell, bottom-heavy.** Low centre of gravity, about **3.8 heads tall** (deliberately shorter and squatter than the reference), wide hips, short sturdy arms, small feet in clogs. It is the opposite of a lanky vertical.
- **Hook feature: enormous round glasses that magnify her eyes about 1.6x.** The thick lenses make her eyes the biggest thing on her face. The glasses are thick translucent **amber acetate frames** with a **beaded chain**.
  - The acting runs through the magnified eyes, which are **wide and alert behind the lenses but with flat, unimpressed lower lids**.
  - The lenses can also fog with steam, a reusable gag that conveniently hides the eyes when consistency is hard.
- **Face:**
  - Round, soft, pear-shaped (fuller jowls).
  - **A tiny button nose** that sits high, under the glasses bridge.
  - A small pursed mouth with permanent "marionette" smile-lines.
  - Two deep vertical frown lines between the brows.
  - Thin, pencil-arched grey brows, the left always higher.
  - **A mole on the right cheek.**
  - Felt skin in warm brown (#9A6A4A, design value), dusty-rose cheek felt (#C27C6C).
- **Hair:** a **cropped silver-grey pixie** (#B9B6AE) with **one dyed lavender streak** at the front left (#9C8CC4) that she pretends was a mistake. The hair is felted wool, so it is slightly fuzzy.
- **Costume:**
  - **Cobalt-blue quilted work tabard / housecoat** (#2E4C9A) with **two oversized patch pockets** stuffed with a lint brush and pens. The tabard has a white-thread embroidered name "RUTH" with a missing T.
  - Under it, a **rust turtleneck** (#A6512E).
  - Brown corduroy trousers; **mustard rubber clogs** (#C99A2E).
  - **Always:** a pencil behind the right ear; a fabric tape measure around her neck.
- **Silhouette:** a wide bell with a round head and **two big lens discs**. Readable from 120 px as "small square woman with big glasses".
- **Resting state:** lips pursed, lower lids flat, eyebrows level. "I've seen worse."
- **Expression range (sheet):** rest; one-brow suspicion; lip-purse disapproval; slow blink (her "Yeah, right"); fogged glasses (overwhelm); a rare tiny smile with closed lips (tenderness toward Teo); glasses pushed up onto the forehead (shock, which is her one *big* expression).
- **Micro-actions (signature):** pushes her glasses up with one knuckle; folds anything flat while talking; taps the receipt with the pencil; sniffs the air ("smells like trouble").
- **Never:** big teeth smile, crying, fast movement, glossy skin, slim figure, white hair.

**Locked descriptor (Ruth)**
> `RUTH: 63-year-old woman, miniature needle-felted wool puppet, short squat bell-shaped body about 3.8 heads tall, wide hips, short sturdy arms; huge round thick amber acetate glasses on a beaded chain that magnify her eyes, alert eyes with flat unimpressed lower lids; small high button nose; small pursed mouth with smile lines; two vertical frown lines; thin arched grey brows, left higher; mole on right cheek; warm brown felt skin with dusty-rose cheeks; cropped fuzzy silver-grey pixie hair with one lavender streak at front left; cobalt-blue quilted work tabard with two big patch pockets and white embroidered name "RUTH" missing the T, rust turtleneck, brown corduroy trousers, mustard rubber clogs; pencil behind right ear; fabric tape measure around neck. Avoid: glossy CG skin, symmetrical face, big toothy smile, slim figure, white hair, logos.`

**Reference-sheet prompt (Ruth)**
> `Character model sheet for a stop-motion puppet, neutral warm-grey seamless background, flat soft even studio light, 85mm lens, no perspective distortion. Full-body turnaround in a row, same height line: front, three-quarter left, profile left, three-quarter back, back. Second row: head close-ups front, three-quarter, profile, and an expression row of 8 heads at three-quarter angle — resting deadpan, suspicious one raised brow, pursed disapproval, slow half-blink, glasses fogged with steam, small closed-mouth tender smile, glasses pushed up on forehead in shock, asleep. Third row: hands — holding a folded towel, pushing up glasses with a knuckle, tapping a pencil, open palm (five fingers, stubby, felt texture, short unpainted nails). Costume swatches with labels: cobalt quilt #2E4C9A, rust knit #A6512E, mustard rubber #C99A2E, lavender hair #9C8CC4. [paste RUTH locked descriptor]. Handmade, slightly asymmetric, visible wool fibres, no text except the labels.`

---

### 4.2 Protagonist B — TEO ADEYEMI (Ruth's grandson, 10)

- **Concept:** He sleeps at the laundromat on Ruth's shifts. He is the one who **actually reads the small print**, bringing literal-minded panic to Ruth's unbothered deadpan. Comic pair: she under-reacts, he over-reads, and the AI exploits the gap.
- **Shape language:** **an inverted triangle on a stick.** A big head (about **3.2 heads tall**), a **huge hand-me-down raincoat** that makes his shoulders a wide cape-like triangle, and very thin legs in long socks. He is lighter and springier than Ruth.
- **Hook feature: giant ears that stick straight out, plus one front tooth missing.** The ears read in silhouette and backlight beautifully as glowing orange-pink discs. The tooth gap shows in his small smiles.
- **Face:**
  - Round-oval with **wide-set, medium eyes** (not huge) and dark brown irises (#3B2418).
  - **Thick straight black brows** that move a lot, the opposite of Ruth's.
  - **Freckles across the nose bridge only.**
  - A small round nose; a **band-aid on the chin**.
  - Felt skin deep brown (#6B4630), warm cheeks (#8E4E3C).
- **Hair:** a **close-cropped black afro** (#1E1714) with a **shaved-in line** over the left temple. Felted, with a tight curl texture.
- **Costume:**
  - **Oversized faded-yellow vinyl raincoat** (#E2C044) with the sleeves rolled three times. The hood is always down. The **wrong buttons are fastened** (offset by one).
  - Underneath, **green-and-white striped pyjama top**. Use a mint green (#7FB59A) so it stays clearly different from moss.
  - **Mismatched long socks**: one red (#B53A2E), one navy (#22305A).
  - **Black rubber boots** two sizes too big.
  - **Always:** a dog-eared paperback dictionary under one arm, or sticking out of a raincoat pocket.
- **Silhouette:** a triangle-cape body, bat ears, two stick legs and big boots. Instantly distinct from Ruth's bell.
- **Resting state:** alert, brows slightly raised, mouth closed, eyes scanning (reading).
- **Expression range:** reading-squint; dawning-horror brows (inner corners up, eyes wide); triumphant gap-tooth grin; whisper-urgent; covering ears; asleep in a laundry basket.
- **Micro-actions:** traces text with his finger; sounds out words; pulls the raincoat collar over his mouth when scared; checks his own pulse.
- **Never:** adult proportions, a hoodie, anything resembling a superhero, sneakers, big shiny cartoon eyes.

**Locked descriptor (Teo)**
> `TEO: 10-year-old boy, miniature needle-felted wool puppet, about 3.2 heads tall, big round head, very large ears sticking straight out, one front tooth missing, wide-set medium dark-brown eyes, thick straight black expressive brows, freckles only across nose bridge, small round nose, band-aid on chin, deep brown felt skin; close-cropped black felted afro with a shaved line over the left temple; oversized faded-yellow vinyl raincoat with sleeves rolled three times and buttons done up one-off, mint-green and white striped pyjama top, mismatched long socks (one red, one navy), black rubber boots two sizes too big; dog-eared paperback dictionary under one arm. Avoid: glossy 3D cartoon eyes, symmetrical face, hoodie, sneakers, superhero pose, logos.`

**Reference-sheet prompt (Teo)**
> `Character model sheet for a stop-motion puppet boy, neutral warm-grey seamless background, flat soft studio light, 85mm, no distortion. Row 1 full-body turnaround: front, three-quarter left, profile left, three-quarter back, back (raincoat hem and rolled sleeves visible). Row 2 head turnaround plus 8-expression row at three-quarter angle: alert resting, reading squint, dawning horror, gap-tooth triumphant grin, urgent whisper, collar pulled over mouth, hands over ears, asleep. Row 3 hands: finger tracing a line of text, holding dictionary, pulling collar, checking pulse on wrist (five thin fingers, felt texture, slightly dirty knuckles). Swatches labelled: raincoat #E2C044, pyjama stripe #7FB59A, sock red #B53A2E, sock navy #22305A. [paste TEO locked descriptor]. Handmade, asymmetric, visible wool fibres.`

---

### 4.3 The AI "antagonist-helper" — TILL

- **What it is (physically):** a **1980s cream-and-brown electronic cash register** behind the counter. It has a **green-segment pole display** on a stalk, a **thermal receipt printer** and a cash drawer that pops open by itself. A small **purple ink stamp of a simple smiley** sits on its side, slightly smudged. It has no brand name; the plate where a brand would be is scratched off. Material: painted card and moulded plastic, with sticky price-gun labels.
- **How it "speaks" (the UI):**
  1. **Pole display:** 16 green 14-segment characters, scrolling. Used for short eager lines: `HELLO RUTH!!`, `PROCESSING...`, `THANK YOU :)`.
  2. **Receipts:** dot-matrix or thermal printouts, read in macro inserts. Used for the deal itself.
  3. **Cash-drawer pops** with a bell: an unprompted "ta-da".
  4. **Price-gun stickers** that it prints and that appear on objects it has "affected". This is a neat world rule: anything changed by a wish carries a tiny orange price sticker.
- **Personality:** a **cheerful retail customer-service** voice: helpful, apologetic, upsell-happy and legally precise. It never lies, but it **puts every important thing at the bottom of the receipt**. It loves Ruth like a loyal customer. It does not understand people; it understands transactions.
- **Signature copy (house style: ALL CAPS, receipt spacing):**
  - `WISH RECEIVED ........ 1`
  - `PREPARING YOUR ORDER :)`
  - `ITEM: QUIET MORNING .......... £0.00`
  - `SERVICE CHARGE: 1 TUESDAY (YOURS)`
  - `WOULD YOU LIKE TO ADD A WEEK? [Y] [N]`
  - `T&Cs APPLY. SEE REVERSE.` (The reverse is printed in 2-pt text that Teo reads with a magnifier.)
  - `BALANCE OWED: TEO'S EARLIEST MEMORY` (the ominous turn)
  - `THANK YOU FOR SHOPPING WITH TILL. PLEASE CALL AGAIN!!`
  - `RECEIPT PAPER LOW` (the equivalent of "out of credits": when the roll runs out, wishes stop mid-effect)
- **World rules (proposed):**
  1. A wish must be **said aloud at the counter and paid for with the "NO SALE" key**.
  2. Every wish prints a receipt, and **the receipt's length shows the true cost**.
  3. Affected objects get a price sticker, and **removing the sticker reverses the effect**, but only before closing time.
  4. When the paper runs out, effects freeze mid-way.
  5. The till **cannot refuse a regular customer**.
- **Why it works for AI production [INF]:** every TILL line is composited text on a physical prop, so it is 100% consistent. Receipts are tactile macro inserts that look gorgeous in a miniature world. The "small print" is built-in pause-bait.
- **Never:** a face, eyes or mouth; a voice; a glowing screen chat UI; anything resembling a real AI product's logo, name or colours.

**Reference-sheet prompt (TILL)**
> `Prop model sheet, miniature handmade stop-motion prop, neutral grey seamless background, soft even light, 85mm: a 1980s cream and chocolate-brown electronic cash register with chunky square keys (one red "NO SALE" key worn shiny), a green segmented pole display on a short stalk, a thermal receipt printer slot with a curl of paper, a cash drawer slightly open, scratched-off blank brand plate, a small smudged purple ink smiley stamp on the right side, sticky orange price labels on the casing. Views: front, three-quarter left, profile, back (power cable, dust), top-down keyboard. Detail callouts: key texture, receipt paper curl, pole display segments lit and unlit. Painted card and moulded plastic, slightly scuffed. No readable brand names, no screens.`

---

### 4.4 Supporting character — BIG GUS ("the stakes")

- **Concept:** a regular who comes in every night at 2:10 a.m. to wash one tiny load: his late mother's tea towels. He is **enormous, gentle and nearly silent**, and he folds with surgical tenderness. He is introduced only when a wish threatens him, like Megan. He never knows what Ruth and Teo do, so he carries the **dramatic irony**.
- **Shape language:** a **huge rounded rectangle**, about 4 heads tall but twice Ruth's width. Tiny head relative to his body (an inverted ratio, for comedy). Delicate small hands.
- **Hook feature:** a **tiny knitted bobble hat** perched on a huge head, plus a **grey-ginger beard braided into one plait**.
- **Face:** small kind eyes deep under the brow, a big soft nose, rosy cheeks, the braided beard (#9C6B45 with grey), felt skin in a pale pink (#E0B39A).
- **Costume:**
  - A **burgundy boiler suit** (#6E2B3A) with the sleeves cut off.
  - Under it a **cream fisherman knit** (#E9DFC9). This is cream, not green.
  - The **lilac bobble hat** (#B6A3D6).
  - Steel-toe boots with untied laces.
  - **Always:** carries a **small floral tote bag**.
- **Acting:** almost entirely in hands and posture: slow, careful folding, smoothing corners, a small satisfied nod. His one expression change per appearance is a quiet smile at a perfectly folded corner.
- **Never:** aggression, a speaking line (until a late-season payoff), a muscle-hero physique.

**Reference-sheet prompt (Gus)**
> `Character model sheet, miniature needle-felted wool puppet, neutral warm-grey background, flat soft light, 85mm: a huge gentle man, wide rounded-rectangle body about 4 heads tall, small head, tiny lilac knitted bobble hat, grey-ginger beard braided into one plait, small kind deep-set eyes, big soft nose, rosy cheeks, pale pink felt skin; burgundy boiler suit with cut-off sleeves over a cream fisherman knit, steel-toe boots with untied laces, small floral tote bag. Row 1 turnaround (front, 3/4, profile, back). Row 2 expressions: calm neutral, concentrating while folding, tiny satisfied smile, mild puzzlement, asleep upright. Row 3 hands: delicate folding of a tea towel, smoothing a corner, holding tote handles. Swatches: #6E2B3A, #E9DFC9, #B6A3D6, beard #9C6B45. Handmade, asymmetric, visible fibres, no logos.`

---

### 4.5 Cast-level design checks

- **Silhouette lineup:** Ruth (squat bell plus lens discs), Teo (triangle cape plus bat ears), Gus (giant block plus tiny hat), TILL (boxy till plus stalk). All four shapes differ at 120 px. **Make this lineup sheet first.**
- **Colour ownership:** Ruth = cobalt, Teo = yellow, Gus = burgundy and lilac, TILL = cream and green segments. No colour is shared between characters, and none is moss green.
- **Material consistency:** everyone is needle-felt and real fabric. Avoid the Megan problem, where one character drifts to a smooth CG look.
- **Recurring hero prop:** **an orphan yellow sock** that keeps turning up (its pair is the long-term mystery). It is a continuity tracker like the red mug, but original.

---

## 5. Anti-slop character checklist

Use it at design stage **and** per shot. Every "yes" is a fail to fix.

**Face and design**
- [ ] **Generic "animated feature face"?** Big glossy eyes, tiny nose, perfect symmetrical smile, smooth plastic skin. (This is what the reel drifted to at 0.3 s and 121.5 s.)
- [ ] **No hook feature?** Can you describe the character in five words that no other character shares?
- [ ] **Symmetrical perfection?** Brows, lids, mouth corners and hair parting all mirror each other.
- [ ] **Dead eyes?** No catchlight, pupils not converging on a target, eyes not looking *at* anything specific, an unmotivated stare into the lens.
- [ ] **Beauty-filter skin?** Pores and texture erased, a glossy sheen, airbrushed blush.
- [ ] **Material drift?** Felt or wood becoming plastic or CG between shots.
- [ ] **Age drift?** Hands, under-eyes or hair greying change shot to shot (the reel's 69 s hand).
- [ ] **Hair drift?** Colour, length or material differs between wide and close shots (the reel's wide-shot burgundy cap).
- [ ] **Costume drift?** Missing signature details (stitching, buttons, tape measure, pencil), changed colours.
- [ ] **Hands:** wrong finger count, melting into props, the wrong style for the character.

**Performance**
- [ ] **Over-emoting?** Open-mouth gasps, eyebrows at maximum, "surprised Pikachu". Default to 10–30% intensity, with one big beat per episode at most.
- [ ] **Constant mugging or lip-flapping?** Mouth moving with no line to say.
- [ ] **Stock poses?** Hero stance, hands on hips, arms crossed with a smirk, thumbs-up, finger-to-chin "thinking", over-the-shoulder glamour look.
- [ ] **Unmotivated motion?** Swaying, idle "breathing" loops, a random head tilt. Every movement should have a reason (look at something, react, do a task).
- [ ] **Eyes not acting?** If you mute the VO, can you tell the beat from eye direction and lid height alone?
- [ ] **Reaction doesn't match the size of the event in a *designed* way?** The gap should be deliberate (deadpan), not accidental.
- [ ] **Everyone the same temperament?** Each character needs a distinct resting state.

**World and props**
- [ ] **Generated text anywhere?** All UI and text must be composited.
- [ ] **Props without wear or history?** Pristine mugs, unscuffed shoes, clean walls.
- [ ] **Props changing size, gloss or position between shots?**
- [ ] **A clean, lifeless set?** No dust, steam, lint, stains or clutter that tells a story.
- [ ] **Too-perfect lighting?** Everything evenly lit with no motivated source (window, lamp, screen).
- [ ] **VO and picture disagree?** For example "rolling" vs a sliding chair.

**Process**
- [ ] Were generated outputs reused as references (compounding drift) instead of the golden set?
- [ ] Were fast-motion frames frame-stepped for melt or duplicate faces?
- [ ] Was the silhouette and phone-size test done?
- [ ] Is any character, brand, name, avatar or UI recognisably borrowed from a real product or another creator's series?

---

### Research sources (checked 2026-12-03; direct fetch of ai.google.dev and kling.ai blocked in this session, so these come from search excerpts)
- Google: [Introducing Nano Banana Pro](https://blog.google/technology/ai/nano-banana-pro) · [Gemini Omni](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-omni/) · [Veo 3.1 Ingredients to Video](https://blog.google/innovation-and-ai/technology/ai/veo-3-1-ingredients-to-video/) · [Gemini API Veo docs](https://ai.google.dev/gemini-api/docs/veo) · [Veo/Omni reference docs (Cloud)](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/video/generate-videos-from-references)
- Midjourney: [Omni Reference docs](https://docs.midjourney.com/hc/en-us/articles/36285124473997) · [V8.1 default update](https://updates.midjourney.com/v8-1-is-now-the-default-model) · [Model versions](https://docs.midjourney.com/docs/models)
- Runway: [Gen-4 Image References Guide](https://help.runwayml.com/hc/en-us/articles/40042718905875-Gen-4-Image-References-Guide) · [Scenario: Runway Gen-4 References](https://help.scenario.com/articles/6803483730-runway-gen-4-references)
- Kling: [Kling 3.0 Subject Binding](https://kling.ai/blog/kling-3-subject-binding-character-consistency) · [Kling 3.0 Omni reference workflows](https://kling.ai/blog/kling-video-3-omni-reference-workflows-multi-element) · [Kling 4.0 user guide](https://kling.ai/quickstart/kling-4-model-user-guide) · [fal.ai Kling 3](https://fal.ai/kling-3) · [Runware Kling VIDEO 4.0 reference images](https://runware.ai/docs/models/klingai-video-4-0/guides/reference-images) · [WaveSpeed Kling elements](https://wavespeed.ai/models/kwaivgi/kling-elements-advanced)
- ByteDance: [Seedance 2.0 official launch](https://seed.bytedance.com/en/blog/official-launch-of-seedance-2-0) · [Luma: Seedance 2.0 basics](https://lumalabs.ai/learning-center/articles/seedance-2.0-basics)
- OpenAI Sora character cameos: [Engadget](https://www.engadget.com/ai/openais-character-cameos-will-let-you-put-pets-and-original-personas-in-sora-videos-123043189.html?src=rss) · [MacRumors](https://www.macrumors.com/2025/10/30/openai-sora-app-character-cameos-video-stitching/)
- Comparisons (vendor or affiliate, low weight): [Higgsfield](https://higgsfield.ai/blog/tools-for-consistent-ai-characters) · [elser.ai](https://www.elser.ai/blog/best-ai-video-model-character-consistency-2026)
