# 00 · Master playbook: original narrated AI-animated reels without slop

**What this is.** One page of decisions on top of seven chapters that reverse-engineer one reference reel (@eliotroom, "Fable 9 just came out! Episode 01", 128.94 s, 24 fps, 1080x1920).
- **The series we are making:** **FOLD HERE**. See `series/SERIES_BIBLE.md` and the production-ready first episode in `series/EP01/`.
- **Status:** written 2026-12-03 by the showrunner. Where chapters disagree, §3 gives the resolved number, and that number wins.

**Ground rules (hard):**
- **Original IP only.** No reference character, story, product name or narrator voice.
- **No real AI companies, brands or UIs.** The newsjack runs through a fictional company (Mendle) and product (Pleat 2).

---

## 1. Why the reference works (10 bullets)

1. **It newsjacks.** The first sentence names a "release" and an impossible wish within about 7 s, so it rides a feed full of AI launches ([01 §7a](01_script_anatomy.md#7a-the-episode-formula-fill-in-the-blanks)).
2. **Second person, present tense, makes the viewer the protagonist.** "You" do the wishing, so "you" own the consequences ([02 §3.1](02_voice_and_sound.md#31-narrator-persona-original)).
3. **Plain, short sentences** (351 words, 61 sentences, a mean of 5.75 words) leave room for the picture. The voice states facts; the images supply the adjectives ([01 §5a](01_script_anatomy.md#5a-numbers-obs)).
4. **Picture and VO split the work.** The line says what happened; the shot shows a detail the line doesn't mention. That gap is where the viewer's brain gets involved ([05 §3](05_editing_playbook.md#3-editing-rules-derived-from-the-reel)).
5. **The climax was fair.** The rule that causes it was shown early. The viewer gets a "wait, it told us" moment and a rewatch reason ([01 §4d](01_script_anatomy.md#4d-rules-of-the-magic-established-then-exploited)).
6. **A comic deflation sits before each escalation.** A laugh resets tension, so each new escalation lands harder, and the tone moves from funny to dread without a seam ([01 §4c](01_script_anatomy.md#4c-comic-deflations-where-and-why-obs-positions-inf-function)).
7. **One colour dial is the story state.** The grade changes when the rules change, so the viewer *sees* the magic without a single explaining line ([03 §2.2](03_lighting_color_art_direction.md#22-grade-recipe-state-as-a-single-dial)).
8. **Sound makes rule changes physical:** suck-out → hit → state layer → snap back. A muted image becomes a felt event with sound on ([02 §4.3](02_voice_and_sound.md#43-signalling-a-rule-change-the-time-stop-and-similar)).
9. **A handmade-looking miniature world hides AI drift and reads as craft.** Composited, legible UI looks designed, not generated ([03 §2.1](03_lighting_color_art_direction.md#21-tonal-rules-apply-to-every-direction), [06 §3.8](06_production_pipeline.md#38-ui-insert-production-composited-never-generated)).
10. **It ends mid-action back at the device**, with "Episode 01" promising more. (FOLD HERE keeps "end at the device" but ends on a choice, not a reach.) Viewers follow to see the next press, which is what follows per reach measures ([01 §6a](01_script_anatomy.md#6a-how-the-ending-is-built-obs-timings-inf-analysis), [07 §4.1](07_distribution_and_monetization.md#41-kpis)).

---

## 2. Non-negotiable rules (15)

| # | Area | Rule | Source |
|---|---|---|---|
| 1 | Script | The first sentence names the fictional product and states an impossible, domestic wish; the premise is clear within 7 s. | [01 §7a](01_script_anatomy.md#7a-the-episode-formula-fill-in-the-blanks) |
| 2 | Script | Plain short sentences: `tools/script_lint.py` must pass. Mean ≤ 7 words, longest ≤ 14, ≥ 25% under 5 words, 0 narrator emotion words, ≤ 1 simile per 45 s, no "?" in the hook. | [01 §8b](01_script_anatomy.md#8b-mechanical-lint-thresholds-calibrated-on-this-reel) |
| 3 | Script | Plant the climax rule on screen ≥ 30 s before it fires, and put a comic deflation before every escalation. | [01 §4d](01_script_anatomy.md#4d-rules-of-the-magic-established-then-exploited), [§4c](01_script_anatomy.md#4c-comic-deflations-where-and-why-obs-positions-inf-function) |
| 4 | Script | End on an action at the device that commits to one of two bad options (a real dilemma, no easy answer): no lesson, no CTA, ≥ 2 s without VO. | [01 §6a](01_script_anatomy.md#6a-how-the-ending-is-built-obs-timings-inf-analysis), [§8c](01_script_anatomy.md#8c-five-positive-checks-what-must-be-present) |
| 5 | Voice | One original narrator (never a clone) in second person, present tense, at about 145–170 WPM gross, set by the episode's silent picture beats. Danger gets slower and quieter. One self-enacting line per episode. | [02 §3.1](02_voice_and_sound.md#31-narrator-persona-original), [§3.2](02_voice_and_sound.md#32-pace) |
| 6 | Look | Generate every shot in the neutral state. The story state is **one dial** added in the grade (in over about 2 s, out in 1 frame). UI inserts stay outside the grade. | [03 §2.2](03_lighting_color_art_direction.md#22-grade-recipe-state-as-a-single-dial) |
| 7 | Look | Tonal floor: lifted blacks, p95 ≤ 0.78, no clipped highlights, handmade materials, the negative prompt on every generation, and the anti-slop QC at phone size. | [03 §2.1](03_lighting_color_art_direction.md#21-tonal-rules-apply-to-every-direction), [§3.7](03_lighting_color_art_direction.md#37-negative-prompt-use-everywhere-trim-per-tool), [§5](03_lighting_color_art_direction.md#5-anti-slop-visual-checklist-qc) |
| 8 | Character | Golden-set references plus locked descriptors pasted verbatim. Never use a generated frame as a reference. Each character owns one colour and one silhouette. | [04 §3.1](04_character_and_world.md#31-the-reference-package-bible--build-it-before-any-shot), [§3.2](04_character_and_world.md#32-locked-descriptor-text-template), [§2](04_character_and_world.md#2-why-it-works-principles-of-appealing-stylized-characters-for-short-form) |
| 9 | Character | The AI has no face and no voice. It speaks only in short text on its own device and through device sounds, with a consistent personality. | [06 §7.4](06_production_pipeline.md#74-why-not-to-use-real-ai-brands-claudeanthropic-openai-google-and-others-or-their-ui-trade-dress) |
| 10 | Edit | VO on frame 0, first cut ≤ 0.7 s on the key noun. Cut on sentence onsets. Spectacle 1–2 s before its line. A reaction shot after every spectacle. Stop cutting when the state changes. | [05 §3](05_editing_playbook.md#3-editing-rules-derived-from-the-reel) |
| 11 | Edit | Hard cuts only, plus one dip to black and a title of about 3 s. No burned-in captions. Faces and UI inside the safe zones. | [05 §4.6](05_editing_playbook.md#46-caption-decision), [§4.5](05_editing_playbook.md#45-safe-zones-for-ig-reels--tiktok-overlays-estimate-the-platforms-move-their-ui-re-check-on-a-phone-before-each-season) |
| 12 | Sound | One commissioned bed per series, carved rather than ducked. A reusable rule-change kit. Withhold one expected sound per episode. Mix to −14 LUFS and ≤ −1 dBTP. | [02 §4.1](02_voice_and_sound.md#41-music-bed), [§4.3](02_voice_and_sound.md#43-signalling-a-rule-change-the-time-stop-and-similar), [§4.5](02_voice_and_sound.md#45-mix-and-delivery-targets) |
| 13 | Pipeline | UI is composited, never generated. Hands use start and end frames. Every hero or risky shot has a planned fallback before it is rolled. | [06 §3.8](06_production_pipeline.md#38-ui-insert-production-composited-never-generated), [§8](06_production_pipeline.md#8-qc-gates) |
| 14 | IP / trust | No real companies, products, people or trade dress. **Beat-map every script against the reference before lock: share at most the five genre devices** (newsjack opener, second-person present, one self-enacting line, ignored advice → do it anyway, end at the device). Search fictional names first. Disclose AI use on every post. | [07 §3.1](07_distribution_and_monetization.md#31-concept-guardrails-so-the-newsjack-is-safe), [§6](07_distribution_and_monetization.md#6-risk-and-compliance-checklist), [06 §7.2](06_production_pipeline.md#72-ai-content-disclosure-labels-res) |
| 15 | Distribution | Every episode is ≥ 65 s (target 100–125 s). Test hooks with Trial Reels. Pin a binary-question comment. Judge on sends and follows per reach, not likes. | [07 §3.4](07_distribution_and_monetization.md#34-episode-length-per-platform), [§4.2](07_distribution_and_monetization.md#42-how-to-iterate), [§4.1](07_distribution_and_monetization.md#41-kpis) |

---

## 3. Resolved conflicts (the number that wins)

**Sources note:** tool facts were re-checked with web search on 2026-12-03, **from search-result summaries only; pages were not opened.** Re-verify prices and model availability on the day you spend money.

**R1. Video tools: Veo 3.1 (06) or Gemini Omni Flash (04 note).**
- **Kling 3.0 (Pro plan)** is the workhorse for character, face and hand shots, using start/end frames and Elements.
- **Gemini Omni 1.2 Flash (Gemini API)** handles hero cloth and fold physics. Budget at ≈ $0.15/s for 1080p.
- **Do not build on Veo 3.1.**

The evidence, all from search snippets:
- Google's deprecations page lists `veo-3.1-generate-preview` and `veo-3.1-fast-generate-preview` as shut down on 2026-10-22, replaced by `gemini-omni-1.1-flash`. Third-party migration notes agree.
- A GA Veo 3.1 (`veo-3.1-generate-001`) was reported on Vertex AI and Flow, but its December 2026 status is unconfirmed.
- Omni 1.2 Flash (reported 2026-11-05):
  - about $0.07/s at 720p, clips up to 15 s
  - 1.1 was about $0.15/s at 1080p
  - 9:16 output and first/last-frame support are **unconfirmed**
  - one FAQ reports frame-rate wobble and a coin-flip success rate on complex physics
- Kling 4.0 reportedly launched on 2026-10-15 (30 s clips, 10 keyframes). Its API and pricing are unclear, so it is **test-only**.
- **Decision gate:** run a 4-shot bake-off on Kling and Omni before EP01 production: a body inside a folding duvet, a fitted-sheet fold, a hands shot, and a hand gripping and pulling the device (EP01 S52, the ending that must read muted). **Native 9:16 output and first/last-frame support are pass/fail for Omni.** If Omni fails, its shots move to Kling with the listed fallbacks. Four physics shots are comp-primary regardless. See `series/EP01/shot_list.md` §0 and `budget.md`.

**R2. Series concept.**
- **FOLD HERE**, an AI clothes peg that folds anything. It combines 03 Direction A's look, 03 Direction B's blueprint-blue logic, 04's felt cast rules and 07's newsjack guardrails.
- Runners-up are **SMALL PRINT** (04, with a "TILL 9 firmware" newsjack fix) and **TANDEM** (03-C greenhouse).
- Scoring and loglines are in `series/SERIES_BIBLE.md` §8.

**R3. Shot count.**
- The reference has **56 picture shots + 1 FX transition + 1 title**. That is 05's frame-verified count; the detector said 52–54 and the other chapters quote those.
- **Not a target.** v1 matched the reference's count, and the critique rightly called it part of a trace. Cut as many shots as the story needs; most episodes will land between 40 and 60. EP01 (script v08) has 54, plus a 0.6 s insert and an in-world title: 56 picture segments. That equals the reference's 56 by coincidence (it came from the re-review's S01, S20 and S52 fixes); the beat map, not the count, is the test.

**R4. Average shot length.**
- The reference averages **2.24 s, median 2.08 s** (05). The 2.4 s figure in 03 and 04 came from detection.
- **Not a target.** Pace comes from each act's job (EP01 v08: Act 1 at 1.9 s, Act 3 at 2.6 s; overall 2.10 s). Reaction-after-spectacle and hold-when-the-state-changes (05 §3) still apply.

**R5. Pace and words.**
- The reference has **351 words** (01; 06's "about 300" is superseded) at **171 WPM gross, 256 articulation**.
- Plan at **about 145–170 WPM gross**. Episodes with more silent picture beats sit at the low end. The linter's 175 WPM estimate runs short; time scratch VO for real.
- EP01 (script v08) has 287 words, 115 s of VO, 150 WPM; runtime 2:01.2.

**R6. Music under VO.**
- **Carve and automate; never duck** (02 §4.1). This replaces 06 §3.9's "duck 8–12 dB".
- VO-to-bed in pauses goes 19 → 14 → 9 dB across the acts.

**R7. Loudness.**
- −14 LUFS integrated, **≤ −1.0 dBTP** true peak, LRA 4–7. The reference's +0.09 dBTP is a flaw; don't copy it.

**R8. Captions.**
- **No burned-in captions** (05 §4.6). Use corrected platform auto-captions.
- 06 §3.12's "SRT, burn-in optional" means: deliver the SRT, don't burn it in.

**R9. "On twos" step-frame.**
- **Off by default.** Test it on 3 character shots after picture lock and adopt it only on a blind preference (06 §3.10 says "test it"; 05 warns about judder).

**R10. Cadence.**
- **Bank 3 episodes before launch** (07 says 1–3, 06 says 2).
- Release weekly only if full-time. Part-time (2.5–3 weeks per episode), go fortnightly with 2 support posts a week. The arithmetic is in `series/EP01/publish_kit.md` §5.
- **Never print a release date for an episode that isn't finished.** A slipped promise costs more than a slower honest one.

**R11. Episode length.**
- Target **100–125 s**, hard floor **65 s** (TikTok Creator Rewards needs more than 1 min; keep a margin), ceiling 150 s.
- The reference's 129 s is the upper edge, not the target.

**R12. Title card.**
- About **3.6 s total**: 8-frame fade, 7 frames of black, then a **hard cut into an in-world title** (FOLD HERE printed on the Pleat box's inside flap) held about 3 s.
- v1's dark ground with a diagonal line mirrored the reference's card, so it was dropped.
- No end-card CTA (05 and 07 agree once 07 §3.5's "announce on the end card" moves to the caption).

**R13. Narrator.**
- **A human actor, or your own voice if it fits the spec**, is the default (06 §2.3 and 02 agree).
- Use ElevenLabs Voice Design (designed, not cloned) only as a fallback, with disclosure.

**R14. Colour engine.**
- 04's SMALL PRINT used receipt length as its state meter; the brief requires a **one-dial colour state**. FOLD HERE uses "blueprint" blue, a measure of how much space is folded.
- Story state is the grade. Props (the display's ROOM counter) are a secondary meter, never the main one.

**R15. Hands.**
- 03 and 04 discuss carved or clay hands. For FOLD HERE, hands are **felt over wire: thick, stubby fingers with no nails.** Slight merging reads as material, not as an AI error.
- Still use start and end frames, and keep a hands-free fallback for every hand shot.

**R16. Did "Fable" exist** (06 and 07 say yes; 01 says unverified)? This is irrelevant: we never use it.

---

## 4. One-page production checklist (idea → publish)

**A. Idea (1–2 h)**
- [ ] Pick the arc slot in the bible §7.
- [ ] Write a one-line wish plus cost: "You use Pleat to ___; it takes the ___ from ___."
- [ ] Name the planted rule, as display copy of ≤ 2 × 22 characters.
- [ ] Name the cliffhanger action at the device.
- [ ] Name the episode's withheld sound and its VO treatment.
- [ ] Check it against the bible world rules W1–W8; at most one new rule.

**B. Script (5 h)**
- [ ] Fill the 01 §7a formula.
- [ ] Draft, read aloud and time it (100–125 s at about 145–170 WPM gross ≈ 240–355 words).
- [ ] Run `python3 tools/script_lint.py series/EP##/script.txt` until every check passes.
- [ ] Answer the 10 manual checks in the shot list's self-check table.
- [ ] Write 5+ hook variants.
- [ ] Lock the script, then record a scratch VO.

**C. Plan (2–4 h)**
- [ ] Write the shot list from the scratch-VO onsets. Use as many shots as the story needs. Include at least one UI text beat per act that carries the plot muted, and hero and risk flags with fallbacks.
- [ ] Beat-map the script against the reference (`series/EP01/shot_list.md` §5 format). Fix any beat that matches beyond the five allowed devices.
- [ ] Write the UI copy per screen.
- [ ] Write the sound cue sheet.
- [ ] Budget the generations (06 §6.1).

**D. Make (20–35 h)**
- [ ] Generate keyframes with golden-set refs and verbatim descriptors.
- [ ] Pass the per-shot QC at phone size (04 §3.5, 06 §8.1).
- [ ] Image-to-video: K for acting, O for physics. Batch overnight and name every take in the genlog.
- [ ] Build the comp fallbacks in parallel; don't wait for a model to fail.
- [ ] Build the UI inserts from the template and pass the UI QC (06 §8.2).
- [ ] Record the final VO (full read ×3, then pickups) and the foley.

**E. Finish (15–20 h)**
- [ ] Cut to the final VO markers (05 §4.2–4.4).
- [ ] Grade the states (`series/EP01/edit_notes.md` §3) and add grain last.
- [ ] Mix to −14 LUFS and ≤ −1 dBTP, and check on a phone speaker.
- [ ] Watch once muted at phone size and confirm the story reads.
- [ ] Run the 05 §5 and 03 §5 anti-slop checklists and the 06 §8.3 publish gate.

**F. Publish (2–4 h)**
- [ ] Post 2–3 hook cuts as Trial Reels 48 h ahead.
- [ ] Prepare the caption, cover (not the title card), 3–5 hashtags and the AI-disclosure line.
- [ ] Set the AI labels.
- [ ] Post at the fixed slot and pin the comment within 1 minute.
- [ ] Reply for the first hour.
- [ ] Add a Linked Reel to the previous episode.
- [ ] Log the KPIs at 24 h and 7 days.
- [ ] Re-cut any beat where retention drops by more than 10 points in 5 s for the next episode's template.

---

## 5. Reading map

| If you are… | Read | For |
|---|---|---|
| Writing an episode | [01 Script anatomy](01_script_anatomy.md) §4, §7a, §8 → `tools/script_lint.py` → `series/EP01/script.txt` | Beat formula, deflations, planted rules, lint thresholds, worked example |
| Directing the voice or sound | [02 Voice and sound](02_voice_and_sound.md) §3–4 → `series/EP01/sound_and_voice.md` | Narrator spec, pause rules, Rule Change Kit, mix targets |
| Designing the look | [03 Lighting, colour and art direction](03_lighting_color_art_direction.md) §2, §3.7, §5, Direction A/B → bible §5 | Tonal rules, the one-dial grade, prompt and negative blocks, anti-slop QC |
| Building characters | [04 Character and world](04_character_and_world.md) §2–3 → bible §4 | Appeal principles, reference package, locked descriptors, per-shot QC |
| Cutting | [05 Editing playbook](05_editing_playbook.md) §3–5 → `series/EP01/edit_notes.md` | Cut rules, timeline skeleton, NLE steps, safe zones |
| Generating | [06 Production pipeline](06_production_pipeline.md) §2–6, §8 → `series/EP01/shot_list.md`, `budget.md` | Tools, the pipeline, prompt templates, generation, cost and hour budgets, QC gates |
| Posting and earning | [07 Distribution and monetization](07_distribution_and_monetization.md) §3–6 → `series/EP01/publish_kit.md` | Platform priority, captions, cover, comments, KPIs, monetisation thresholds, compliance |
| Components, sections, build order, Higgsfield models | [08 Component map](08_COMPONENT_MAP.md) | The 15 layers, the 11 sections, the layer × section matrix, asset inventory, gates G0–G9, model per layer |
| Starting from zero | This page → `series/SERIES_BIBLE.md` → `series/EP01/` in the order script → hook_variants → shot_list → ui_spec → sound_and_voice → edit_notes → publish_kit → budget | — |

**Assets:**
- `assets/02_sound/` holds spectrograms and analysis scripts.
- `assets/03_look/` holds the grade curve, k-means palettes and the per-second grade CSV.
- `assets/05_edit/` holds the frame-verified shot list CSV and the duration chart.
