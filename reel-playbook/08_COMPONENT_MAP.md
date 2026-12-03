# 08 · Component map: what a video is made of, section by section

**Purpose:** before anything is generated, define every component of an episode, every section of its timeline, how they intersect, what depends on what, and which tool makes each part. This is the engineering view of chapters 01–07 and the EP01 package. When a number here conflicts with another file, `series/EP01/shot_list.md` (timecodes) and `series/SERIES_BIBLE.md` (rules) win.

**Two axes.**
- **Components (layers, §1):** the vertical stack, i.e. what the video is *made of*. 15 layers.
- **Sections (time, §2):** the horizontal timeline, i.e. what the video *does*, in order. 11 sections.
- §3 crosses them; §4 is the asset inventory; §5 is the build order with gates; §6 maps each layer to a Higgsfield model (checked against the connector on 2026-12-03); §7 lists the decisions only you can make.

---

## 1. Components: the 15-layer stack

Each layer has one **source of truth** (the file that owns it) and one **gate** (when it is locked). Nothing downstream starts until its upstream layer is locked.

| # | Layer | What it is | What it carries in the story | Source of truth | Made by | Locked at |
|---|---|---|---|---|---|---|
| L0 | **Series rules** | World rules, format promise, character bible, look bible | What can happen, and what every episode promises | `series/SERIES_BIBLE.md` | You + writer | G0 |
| L1 | **Narration (VO text)** | The words: second person, present tense, about 290 words | The story's spine: premise, jokes, rules, turn | `EP01/script.txt` + `tools/script_lint.py` | Writer | G1 |
| L2 | **On-screen text** | Pleat's e-paper display, box small print, title card | Everything that must work **muted**: rules, prices, the tip | `EP01/ui_spec.md` | Designer (comp), not generated | G1 (copy) / G6 (render) |
| L3 | **Asset library** | Reference sheets: characters, sets, props, the device | Consistency: the same felt woman in all 50+ shots | `SERIES_BIBLE.md` §characters/§look + `assets/` | Image model + you approving | G2 |
| L4 | **Keyframes** | One still per shot (start frame, sometimes an end frame) | Composition, acting pose, lighting, color state | `EP01/shot_list.md` §2 prompt cards | Image model with L3 references | G3 |
| L5 | **Motion clips** | Image-to-video takes per shot | Action: folds, hands, faces, camera moves | `EP01/shot_list.md` (motion prompt per shot) | Video model | G5 |
| L6 | **Composites / VFX** | UI screens on the device, page turn, ripple, pinch, dolly zoom, glow seams | The moments AI can't do reliably, plus all text | `EP01/shot_list.md` tool code C + `ui_spec.md` | Editor (AE / Fusion) | G6 |
| L7 | **Color states** | N0 (warm night), B1–B3 (folded blue, three depths), W (Dot's warm room) | Story state: one dial, blue = folded space | `EP01/edit_notes.md` §3 + bible look values | Colorist (Resolve) | G7 |
| L8 | **Voice** | The recorded narrator | Tone: dry, close, unhurried; one self-enacting line | `EP01/sound_and_voice.md` §1 | Human narrator (default) | G4 (scratch) / G7 (final) |
| L9 | **Music** | Pleat's music-box song, the reed-organ bed, the series motif F–C–E–B♮ | Emotion under the words; tension growth | `EP01/sound_and_voice.md` | Composer / licensed / AI music | G7 |
| L10 | **SFX** | Peg clack, crease hits, suck-out, snap-back, radio, refresh ticks | The rule-change kit; physical weight | `EP01/sound_and_voice.md` cue sheet | Sound designer (library + foley) | G7 |
| L11 | **Edit** | Timeline, cut points, holds, inside/outside rhythm | Pace and comprehension | `EP01/edit_notes.md` §1–2 | Editor | G6 (picture lock) |
| L12 | **Mix / master** | Levels, carving, loudness | −14 LUFS integrated, −1 dBTP | `EP01/sound_and_voice.md` | Mixer | G7 |
| L13 | **Finishing** | Upscale, deflicker, export | 1080×1920, 24 fps, platform-ready file | `EP01/edit_notes.md` §6 | Editor + upscaler | G8 |
| L14 | **Packaging** | Caption, cover frame, first comment, platform cuts, AI disclosure | The click and the follow | `EP01/publish_kit.md` | You | G9 |

**Three structural facts that shape the whole build:**
1. **Text is never generated inside video.** L2 is always a composite (L6). That is how the reference kept its UI crisp, and how ours stays legible.
2. **Video models never make the sound.** Every Higgsfield video model defaults to native audio *on*; set it *off* for every generation. Sound is L8–L10, built separately and synced to the VO.
3. **The VO is the clock.** L1 → L8 (scratch) sets every timecode. Shots are conformed to the voice, never the other way round.

---

## 2. Sections: the 11-part timeline

A section is defined by **what the viewer must know or feel by its end** (exit condition). These are generic: every FOLD HERE episode, and any episode in this format, is built from them. The reference column shows where the same job sits in the @eliotroom reel. That is to show the anatomy, not a template to copy (see `CRITIQUE.md` B1).

| # | Section | Job | Exit condition (viewer knows / feels) | Reference reel | EP01 "More Room" | EP01 shots |
|---|---|---|---|---|---|---|
| S0 | **Hook** | Product + impossible promise + wish, in the first breath | "A thing that can do the impossible exists, and *I* have it" | 0.0–7.1 | 0.0–6.2 | S01a–S03 |
| S1 | **Proof** | The miracle works, small and specific | "It's real," plus a laugh | 7.1–34.3 | 6.2–19.3 | S04–S10 |
| S2 | **Plant** | The stake (another person) and the setting's rules appear, *unexplained* | "There's someone on the other side of the wall" (felt, not stated) | *none* (Megan arrives unplanted at 108 s) | 19.3–26.3 | S11–S13 |
| S3 | **Trap** | The power turns on the user; first rule taught physically | "This can hurt me" | 34.3–47.2 | 26.3–42.6 | S14–S20b |
| S4 | **Paywall** | The device's business model becomes the plot | "Paying makes it worse" (comic dread) | 47.2–52.8 | 42.6–52.7 | S21–S25 |
| S5 | **Escape + rule 2** | The user gets out; the escape teaches the rule the ending needs | "Unclipping springs everything back, hard" | 52.8–63.1 (dial + "Exclude user") | 52.7–66.7 | S26–S32 |
| S6 | **Wonder** | The wish is granted, big and quiet | Pleasure: "I want this" | 63.1–91.9 | 66.7–85.2 | S33–S39 |
| S7 | **Turn** | A sensory signal says something is wrong | "Wait. Where is this space coming from?" | 91.9–108.3 | 85.2–94.9 | S40–S43 |
| S8 | **Stakes** | Someone else is paying, and can't defend themselves | Dread: "she's in danger, and it's my fault" | 108.3–115.2 | 94.9–108.6 | S44–S48 |
| S9 | **Cliffhanger** | An action at the device, with both choices costly | "What will she do?", so they follow | 115.2–125.9 | 108.6–117.9 | S49–S52 (+S52i) |
| S10 | **Title** | Silence, dip, in-world title | Series identity | 125.9–128.9 | 117.9–121.2 | S53 |

**Proportions (EP01, 121.2 s):** Hook 5% · Proof 11% · Plant 6% · Trap 13% · Paywall 8% · Escape 12% · Wonder 15% · Turn 8% · Stakes 11% · Cliffhanger 8% · Title 3%.
**Rule of thumb for future episodes:** sections S0–S5 (setup and rules) take about 55% of runtime; S6–S9 (payoff) about 42%; never let the Hook pass 7 s or the Title pass 3.5 s.

**The four loops that hold attention across sections** (open → close):

| Loop | Opens | Closes |
|---|---|---|
| "Will it really fold anything?" | S0 0.0 | S1 14.4 (fitted sheet) |
| "Whose sock / who's next door?" | S2 19.3 | S8 99.6 (Dot wearing the pair) |
| "What does the tip mean?" (plant 1 and 2) | S3 27.8 / S5 57.5 | S8–S9 (fold toward clip; springs back) |
| "Will she unclip it?" | S9 115.0 | Episode 02 |

---

## 3. The matrix: what each layer does in each section

| Section | VO job | On-screen text (L2) | Color (L7) | Sound (L8–L10) | Shot mix | Pace |
|---|---|---|---|---|---|---|
| S0 Hook | Premise + wish, line 1 | — (pictures only) | N0 | VO at frame 0; sock flop; radio murmur | WIDE gag → MACRO → HANDS → FACE | Cut at 1.1 s, then ~1.7 s |
| S1 Proof | Specific, funny ("two Christmases ago") | "on it :)" / "oldest first" | N0 | Music-box song → reed-organ bed | PHYS-heavy, one FACE reaction | Brisk (~1.9 s ASL) |
| S2 Plant | Sock, wall, Dot's radio "since 1982" | "done! neat :)" / "free folds: 2 left" | N0 + warm seam | Radio louder through the wall | UI → FACE → WIDE hold 3.4 s | One long hold on the wall that matters |
| S3 Trap | Short, physical ("It's dark. It's warm.") | **Plant 1: "i fold toward my clip"** | N0 → B3 (first blue) | Crease hits; muffle; self-enacting line | Inside/outside alternation | Hard cuts between inside and outside |
| S4 Paywall | Deadpan transaction | "free folds: 0 of 3" → "squeeze for pleat+" → "pleat+ · no limits" | N0 + blue seams | Refresh ticks, "paid" chime, crease hit #3 | UI-dense (3 of 5 shots) | Holds on a still bundle (comedy of stillness) |
| S5 Escape | "Everything springs back… Including you." | **Plant 2: "if you unclip, it all springs back"** | Blue vanishes in 1 frame | Snap-back; thump; radio holds under | PHYS → UI → overhead WIDE (wish) → box | One-frame snap, then 1.6 s pause |
| S6 Wonder | Fewest words; "You touch nothing." | — (picture carries it) | B1 → B2 | **Page turn silent**; room tone drops out at peak | WIDE, overhead rhyme with S5 | Slowest (2.6 s ASL, 4.1 s peak hold) |
| S7 Turn | "Then Dot's radio gets louder." | "room +11 m²" → "+12" | B2 + warm seams | Radio swells in hallway reverb | Long lens, FACE, ripple | Back to ~2.2 s |
| S8 Stakes | "Her flat is the width of her armchair." | **"borrowed: next door :)"** | W (warm) invaded by blue | Wall creak, china rattle, suck-out | Silhouette → Dot → pinch → Dot CU | Warm/blue alternation |
| S9 Cliffhanger | Last line: "You put your hand on Pleat." Then 2.9 s no VO | **"tip :) if you unclip, / it all springs back"** | B2 (UI N0) | Riser; breath; no voice | RUN → dolly zoom → HANDS → Dot insert | Accelerates, then holds on the pull |
| S10 Title | — | "FOLD HERE / episode 01" on the box flap | N0 | Series motif F–C–E–B♮ | One ECU | 0.3 s black, 3 s card |

**Read the matrix down a column to check a layer's arc:**
- Color goes N0 → first blue → snap back → deeper blue → invaded warm.
- UI: three plants, then a counter, then the reveal, then the tip.
- Sound: song → bed → kit hits → silence at the peak → radio as the alarm → riser.

---

## 4. Asset inventory: build once vs build per episode

**Series-level assets (built once at G2, reused in every episode; this is where consistency is won):**

| Type | Asset | Sheets needed |
|---|---|---|
| Character | **You**: 34, felt, heavy black bob, tomato-red dressing gown, slipper-socks | Turnaround (front, ¾, profile, back), expression sheet (deadpan, slow blink, eye-slide, tiny smile), **hands sheet** (grip, pinch, squeeze, flat palm), costume details |
| Character | **Dot**: 81, white perm, foam rollers, yellow sock + brown slipper | Turnaround, sleeping face (3 angles), armchair pose |
| Device | **Pleat 2**: wooden peg, 2-line e-paper, one amber LED, no buttons | Product sheet (6 angles, jaws open/closed, LED on/off), **blank display plate** for UI comps |
| Prop | Pleat box (kraft, dashed "FOLD HERE" flap, lid small print) | Box open/closed/flap; the title plate |
| Set | **Your bedsit**: 2.1 m wide, rose-sprig felt wallpaper, alcove bed, radio wall with sampler, venetian blinds, streetlight | Master wide + reverse + overhead + radio-wall elevation; lighting reference in N0 |
| Set | **Dot's room**: china dogs, armchair, lamp, radio | Master wide + the chair-back wall (for the bulge) |
| Look | Style frame per color state: N0, B1, B2, B3, W | 5 approved frames = the grade targets |

**Episode-level assets (EP01):** the hallway set (built from bedsit pieces: repeating scorch mark, damp bloom, stretched sprigs); the laundry mountain; the felt Christmas jumper; the fitted sheet; the duvet; the yellow sock pair; the Bakelite switch and bulb.

**Shot-level count for EP01 (from `shot_list.md` §1):** 54 picture shots + 1 insert + title.

| Type | Count | Made by (tool code) |
|---|---|---|
| WIDE | 12 | Mostly still + 2.5D push (S) |
| FACE | 9 | Video model, character work (K) |
| MACRO | 5 | Video model / crops |
| HANDS | 6 | Video model; highest risk |
| PHYS (cloth, folds, physics) | 14 | Video model for 10; composite for 4 (page turn, ripple, pinch, dolly zoom) |
| UI | 9 | Composite only (C) |

**What this tells you:** only about 30 shots need a video model at all. 9 are pure composites, and roughly 10 are stills with a 2.5D move. The money and risk sit in 14 PHYS + 6 HANDS shots.

---

## 5. Build order and gates

```
G0 Series lock ─► G1 Script lock ─► G2 Asset library ─► G3 Keyframes ─► G4 Animatic + muted test
                                                                         │
          G9 Publish ◄─ G8 Finish ◄─ G7 Sound+grade ◄─ G6 Picture lock ◄─ G5 Motion (bake-off first)
```

| Gate | Locks | Pass criteria (all must be true) | Fails → go back to |
|---|---|---|---|
| **G0 Series** | Bible, names, look direction | Trademark search done on "Pleat", "Mendle", "FOLD HERE"; you sign off the concept | — |
| **G1 Script** | VO text + UI copy | `script_lint.py` all PASS; the 10 manual checks answered; reference-distance table reviewed | G0 if a rule breaks |
| **G2 Assets** | Character, device, set, style frames | Same character recognizable across 6 test angles; hands sheet has correct finger counts; 5 color-state frames approved | — |
| **G3 Keyframes** | One still per shot | Every keyframe uses the locked references; no text in generated images; color state matches the section | G2 if drift |
| **G4 Animatic** | Stills + scratch VO + UI comps, timed | **3-stranger muted test:** at least 2 of 3 answer "what happens if she unclips it?" and "who is behind the wall?" | G1 (script) |
| **G5 Motion** | Video takes | **Bake-off first** on S16, S09, S02, S52 (§6). Per shot: no morphing, correct hands, no material drift; best of N takes logged | G3 (re-key) or fallback |
| **G6 Picture lock** | Edit + composites | Cut rules in `edit_notes.md` §2; runtime 100–125 s; UI legible at phone size | G5 |
| **G7 Sound + grade** | Final VO, music, SFX, mix, color | −14 LUFS / −1 dBTP; grade states match the frames from G2 | G6 |
| **G8 Finish** | Upscaled, deflickered master | QC checklist in `edit_notes.md` §6; no flicker on felt textures | G7 |
| **G9 Publish** | Caption, cover, platform cuts, disclosure | `publish_kit.md` complete; Trial Reel hook test set up | — |

**Spend discipline:** nothing costs generation credits before G2. Animation credits are spent only after G4 passes, and the bake-off at G5 decides which video model gets the rest.

---

## 6. Layer → Higgsfield model (checked against the connector, 2026-12-03)

Account status read through the connector: **Plus plan, 882.88 credits.** The connector attached to this session is **read-only**: it lists models, credits and past generations, but it cannot generate. Generating needs the full Higgsfield connector: https://claude.ai/customize/connectors?modal=add-custom-connector&connectorName=Higgsfield&connectorUrl=https%3A%2F%2Fmcp.higgsfield.ai%2Fmcp

**Important change to the plan:** `shot_list.md` assigns cloth physics (tool code **O**) to Gemini Omni, which is **not on Higgsfield**. On Higgsfield, the candidates for O are Kling 4.0, Seedance 2.5 and Kling 3.0, decided by the G5 bake-off.

| Layer / job | Primary model on Higgsfield | Why (from the model's listed capabilities) | Backup |
|---|---|---|---|
| L3 Character reference sheets | **Seedream 5.5** | Listed purpose: character sheets, and edits that keep everything else unchanged | Nano Banana Pro |
| L3 Device, sets, style frames | **Nano Banana Pro** | Up to 14 reference images; strong on stylized, consistent illustration | GPT Image 2.6 |
| L4 Keyframes (all shots) | **Nano Banana Pro** with the locked L3 references | Up to 14 references: character + set + device + color-state frame in one call | Nano Banana 2.1 (seed control) |
| L5 FACE / HANDS (code K) | **Kling 3.0** (start + end frame, 9:16, 3–15 s) | First/last-frame control keeps the pose locked | **Kling 4.0** (keyframes + up to 7 "elements" for identity) |
| L5 Cloth / fold physics (old code O) | **Bake-off: Kling 4.0 vs Seedance 2.5** | Both take start/end frames + references, 9:16, long durations | Kling 3.0; composite fallback per `shot_list.md` §3 |
| L5 Near-static (code S) | No model: 2.5D push in Resolve/AE | Zero drift, zero credits | — |
| L6 UI / composites (code C) | No model: AE / Fusion | Text must be crisp and exact | GPT Image 2.6 only for the *blank* display plate |
| L8 Voice | **Human narrator (default)** | Avoids synthetic voice; Meta may require disclosure of realistic AI audio | ElevenLabs v4 TTS on Higgsfield as the emergency path only |
| L9 Music | Licensed library or composer | Clear commercial rights | ElevenLabs Music v2.5 (check its commercial terms first) |
| L10 SFX | Licensed SFX library + simple foley | The Mirelo SFX model is marked "game pipeline only" | — |
| L13 Upscale | **Bytedance Video Upscale** (preset "aigc") or **Topaz** | Generation is often 720p; delivery is 1080×1920 | Video Upscale |
| L13 Flicker on felt | **Video Deflicker** | Felt texture shimmer is a known AI tell (03 anti-slop list) | Manual frame blend |

**Settings that apply to every video generation:** aspect ratio 9:16; native audio off; generate at draft or standard quality for selects, then re-render only the chosen take at final quality.

**Credit cost per model is not exposed by the connector.** Measure it in the bake-off: log credits per second of output for each candidate. That becomes the real budget, replacing the estimates in `budget.md`.

---

## 7. Decisions only you can make (before G0)

1. **Concept:** confirm FOLD HERE, or swap to a runner-up in the bible (SMALL PRINT, TANDEM).
2. **Narrator:** who voices it? A human is the default; the voice spec is in `02_voice_and_sound.md` and `EP01/sound_and_voice.md`.
3. **Credit cap for the bake-off:** recommended ≤ 15% of the current balance (about 130 credits) for the 4 test shots on 2–3 models.
4. **The full Higgsfield connector:** add it when you want generation to start. Until then, everything up to G1 and the planning for G2 can proceed with no credits spent.
5. **Trademark searches** on the three names (G0).
