# 01 — Script Anatomy: @eliotroom "Fable 9 just came out! Episode 01"

Reel facts: posted 2026-12-01, 128.94 s, 1080x1920, 24 fps, about 62.2K likes and 409 comments at download. Caption: `Fable 9 just came out!` / `Episode 01` (no hashtags).
Evidence folder: `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/` (my scratch work, stats script and audio notes are in its `script/` subfolder).

**How to read this file.** Every claim carries a timestamp (seconds, `mm:ss` only where noted). Labels:
- **[OBS]** means observed directly in the audio, the frames, the metadata, or computed from them.
- **[INF]** means my interpretation or inference. Treat it as a hypothesis.

**IP rule for everything downstream.** We copy craft, not content. Our originals do not use time-stopping, a man plus an AI chat plus an Arduino, "Megan", the dial with an "Exclude user" checkbox, or any real AI brand (Claude/Anthropic, its asterisk logo, its "Reply to …" input box, its terracotta-on-cream palette).

---

## 0. The five findings that matter most

1. **[OBS]** The core premise is fully stated by **6.56 s** ("I want to stop time. Make it."), and the first physical proof lands at **32.1 s** (the water boils). Hook, premise and promise fit in fewer than 30 words.
2. **[OBS]** The voice is extremely plain: 61 sentences, 351 words, a mean of **5.75 words per sentence**, a longest sentence of 13 words, and **33% of sentences under 5 words**. It uses 3.7 adjectives and 1.4 "-ly" adverbs per 100 words, and the narrator never names the protagonist's emotions.
3. **[OBS + audio analysis]** The line Whisper heard as "And this one might not **see**" (43.1–45.0 s) is most likely "**And this one might not finish**." The narrator's pitch drops from about 140 Hz to about 50 Hz across the sentence, so the voice itself slows down: the line about a thought not finishing literally runs down mid-word. This is the reel's most sophisticated device.
4. **[OBS]** The comic deflations ("Yeah, right." 27.4, "Out of credits." 48.3, "Thank God." 49.3, "That's all." 63.1) all fall in the first half. After 63 s there is no more comedy. The tone ramps from wry to wonder to dread.
5. **[OBS/INF]** The disaster is caused by a rule the audience was handed and enjoyed. "Exclude user" (57.9) creates the wonder (drifting at 87.9) and then the catastrophe ("To you, a little push. To the room, a thousand kilometers an hour." 103.3–107.6). Nothing new is introduced to cause the problem. Only Megan is new, and she is new on purpose.

---

## 1. Clean verbatim transcript (with a parallel on-screen text track)

### 1a. Method
- **[OBS]** Base: Whisper segment and word timestamps in `transcript.txt`. I cross-checked it with an independent faster-whisper (small) pass over the full audio plus isolated re-runs of every low-confidence phrase (`script/fw_small_full.txt`).
- **[OBS]** Words were checked against the frames: on-screen text at 1 s, 5–7 s, 9–15 s, 19–20 s, 26–30 s, 48–60 s, 77–79 s, 123–128 s. Full-resolution grabs are in `script/f_*.jpg`, `script/ui_grid.jpg` and `script/code_strip.jpg`.
- Punctuation is mine, set from the pause lengths. Word times are Whisper start times, accurate to about ±0.1 s.
- Uncertain words are flagged with `⚠`.

### 1b. Narration (V.O., second person, present tense)

| # | Start | Line | Notes |
|---|---|---|---|
| 1 | 0.00 | Claude Fable 9 just came out. | "Claude" confirmed by the UI ("Reply to Claude", 9 s). "Fable 9" confirmed by the model picker (1 s). |
| 2 | 2.20 | So you decide to challenge it. | |
| 3 | 4.02 | You type: "I want to stop time. | Read aloud while it is typed on screen (5–7 s). |
| 4 | 6.32 | Make it." | |
| 5 | 7.12 | It thinks for about 20 minutes. | UI says "Thinking 18:42" at 9 s. The narration rounds it to "about 20". |
| 6 | 9.20 | Then it gives you a shopping list. | |
| 7 | 11.22 | An Arduino, two wires, and a glass of tap water. | Matches the UI list (11–14 s). |
| 8 | 14.74 | It writes the code for you. | |
| 9 | 16.24 | You don't understand a line of it. | |
| 10 | 17.92 | You don't believe any of this. | |
| 11 | 19.50 | But it's so sure. | |
| 12 | 20.98 | And you have an old Arduino in the drawer, so you build it. | |
| 13 | 24.46 | It takes 10 minutes. | |
| 14 | 25.82 | Then a start button appears. | |
| 15 | 27.36 | Yeah, right. | Whisper confidence was low (p=0.10) in the full pass. An isolated re-run gives "Yeah, right." (p=0.82). Drawled about 0.8 s, sardonic. The frame at 27–28 s shows a smirk with closed eyes. |
| 16 | 29.00 | You click it. | |
| 17 | 29.84 | No hesitation. | |
| 18 | 31.18 | The water in the glass boils instantly. | Followed by a 1.62 s pause, the longest in the reel. |
| 19 | 34.26 | You turn to the glass. | |
| 20 | 35.54 | Your face goes heavy. | |
| 21 | 36.60 | You can't move. | |
| 22 | 37.68 | Everything turns red and very dark. | |
| 23 | 40.32 | Then you notice your thoughts are slowing down. | |
| 24 | 43.12 | And this one might not ⚠**finish**. | Whisper heard "see". See 1d. The voice pitch-drops and slows through this line. The word may be cut off ("fini—"). |
| 25 | 45.46 | Everything comes back at once. | |
| 26 | 47.24 | Command stopped. | Narrator reads the UI aloud. Measured pitch is higher (median about 190 Hz), a different register. |
| 27 | 48.32 | Out of credits. | |
| 28 | 49.34 | Thank God. | Whisper ran it together with the next line. An isolated re-run shows about a 1 s gap after "God". |
| 29 | 50.02 | You should stop here. | Followed by a 1.58 s pause, the setup for the comic cut. |
| 30 | 52.76 | You ask for more control. | UI shows the actual prompt, "I need more control" (54 s). The narration paraphrases it. |
| 31 | 54.82 | It gives you a dial and one checkbox: "Exclude user." | About a 0.6 s pause before "one" (55.66 to 56.26), which stresses the single checkbox. "Exclude user" matches the UI (55–58 s). |
| 32 | 58.80 | You turn the dial a little, slowly. | "slowly" belongs to this sentence: there is a 1.0 s gap after it. |
| 33 | 61.30 | The light goes a shade redder. | |
| 34 | 63.14 | That's all. | |
| 35 | 64.30 | You pick up your mug. | |
| 36 | 65.42 | It's heavier than before. | |
| 37 | 66.92 | You hold it out over the bed and you let go. | |
| 38 | 70.28 | It falls slowly, like it's sinking through honey. | |
| 39 | 73.20 | This is crazy. | |
| 40 | 74.88 | It works. | |
| 41 | 75.88 | It really works. | |
| 42 | 77.32 | So you turn the dial a bit more. | |
| 43 | 79.06 | The room goes darker red and silent. | |
| 44 | 82.88 | A fly is hanging over your desk. | |
| 45 | 85.10 | Its wings barely moving. | |
| 46 | 86.80 | You stand up. | |
| 47 | 87.94 | You drift up. | |
| 48 | 89.34 | Gravity has no time to catch up. | |
| 49 | 91.88 | Below you, your chair is still rolling back. | |
| 50 | 94.70 | It should have stopped by now. | |
| 51 | 96.36 | It rolls across the room into the wall. | "into" had p=0.40 but fits the frames (wall impact at 99 s). |
| 52 | 98.78 | And the wall starts to break like it was hit by a car. | |
| 53 | 101.96 | You pushed it when you stood up. | |
| 54 | 103.34 | To you, a little push. | |
| 55 | 105.42 | To the room, a thousand kilometers an hour. | |
| 56 | 108.28 | Through the cracks you see the kitchen, and Megan. | Spelling of the name is unknown ("Megan" or "Meghan"); it is never shown on screen. Followed by a 1.30 s pause. |
| 57 | 112.48 | She's standing right where it's going. | |
| 58 | 115.16 | You realize you don't have time to reach her. | |
| 59 | 118.00 | You push yourself off the ceiling. | |
| 60 | 119.90 | It breaks under your legs. | |
| 61 | 121.62 | You reach for the mouse. | Narration ends at about 122.9 s. |
| — | 122.9–126.0 | *(no words: the hand closes on the mouse; fade)* | |
| — | ~126.0–128.9 | *(title card, no V.O.)* | |

### 1c. Parallel text track (on-screen text that carries story) [OBS]

| Time | On-screen text | Story job |
|---|---|---|
| 0.62–2.29 | Model picker: **"Fable 9 `New`"** (cursor hovering) / "Fable 8 ✓"; footer "Fable 8 ⌄" | The upgrade moment. Release ritual everyone recognises. |
| 5–7 | Input box: `i want to st|` → `i want to stop time. ma|` → `i want to stop time. make it.` (lowercase) | Sound-off viewers get the premise. Lowercase means casual and offhand. |
| 7 / 9 | "Thinking 02:44" → "Thinking 18:42" | Time-lapse gag about long-thinking models. He drinks from the mug at 8 s while he waits. |
| 10–14 | "You will need:" · "1 Arduino" · "2 wires" · "1 glass of tap water" (with icons) | The list, revealed item by item. |
| ~15 | Code: `rsqrt(float x)` with `0x5f3759df`; `gamma(float beta) { return rsqrt(1 - beta * beta); }`; `twin(double years, float beta) { return years / gamma(beta); }`; `horizon(double mass) { return 2 * G * mass / (C * C); }`; `clockAt(double r, double mass) { return sqrt(1 - horizon(mass) / …` | Easter eggs for people who pause: the Quake fast inverse square root, the Lorentz factor, the twin paradox, the Schwarzschild radius, gravitational time dilation. Credible nonsense. |
| 18.9–20 | `void setup(){ pinMode(WIRE_A, OUTPUT); pinMode(WIRE_B, OUTPUT); if (speed() == 88) disc…}` / `void loop(){ for (double dt = 1; dt > …; dt /= 2) claude.hold(gamma(1 - …)); while (now() < FOREVER && …ude.hold()) {} }` · **"Should I make it?"** → user bubble **"yes"** | Back to the Future's 88 mph; Zeno-style halving of dt; "FOREVER". The AI asks for consent and he gives it. This yes is shown and never narrated. |
| 26–30 | **"Ready when you are."** [Start] → cursor clicks Start at 30 s | The threshold. |
| 48–52 | **"Command stopped." / "Out of credits."** (in red) [Add credits] → clicked at 52 s | Read aloud. The only UI text the narrator repeats after the hook. |
| 53–54 | [Credits added] (greyed) · typing `I|` → `I need more control|` | Shown only. The narration says "You ask for more control." |
| 55–60 | Panel **"Time control"**: dial labelled **TIME**, "normal" ↔ "slow"; checkbox **"Exclude user"**, unchecked at 55–57 and **checked at 58** | The rule is planted visually. The dial's end label is "slow", not "stop". |
| 77–79 | Dial dragged about three-quarters of the way toward "slow" (the arc fills orange) | Visual measure of the escalation. |
| 123–125 | Monitor footer "Fable 9 ⌄" with the send arrow; the hand covers the mouse | The interface is the last lever. |
| ~126–128.9 | **FABLE 9** / EPISODE 1 / ELIOT ROOM, cracked dark-red texture | Series branding. The crack echoes the wall (98–111 s) and ceiling (119–122 s). |

**Division of labour [OBS → INF].** Narration and screen overlap only in the hook (5–7 s) and on "Command stopped. Out of credits." (47–49 s). Everything else is either shown (the "yes" consent, "Credits added", the exact control prompt, Megan's sandwich at 110 s, the physics code) or said (sensations, rules, consequences). [INF] This keeps the V.O. at about 350 words and rewards re-watching and pausing. The code easter eggs and "Thinking 18:42" are re-watch bait.

### 1d. The "might not see" problem, resolved

**[OBS] Evidence** (details in `script/audio_notes_45s.txt`):
- At native speed, faster-whisper hears "see" with probability 0.53–0.74 across several beams and prompts. It is the only word in that region with less than near-certain confidence.
- **The voice is being slowed down.** Median narrator pitch (pyin) is 116–199 Hz elsewhere: 140 Hz on "thoughts are slowing down" (40.3–42.3), **114 Hz** on "And this" (43.1–43.7), **81 Hz** on "might not" (43.8–44.4), and **67 Hz falling to about 50 Hz** on the last word (44.4–45.05). This is a progressive tape-stop effect, about 2x slower by the end.
- The final word has a fricative (44.42–44.70) followed by a voiced tail with falling pitch (44.72–45.0), and no clear final fricative above the music bed.
- Speeding the clip up to undo the slowdown changes what Whisper hears: 1.4x gives "see", 1.7x "fall", **2.0x "finish"**, 2.3x "fit" or "work". The 2.0x factor matches the measured pitch ratio (about 135 Hz / 67 Hz).

**[INF] Reading.** "Then you notice your thoughts are slowing down. **And this one might not finish.**" "This one" refers back to "thoughts" (this thought), so the grammar works. A slowed /f/ heard against music is easily taken for /s/, and a slowed "fini-" with a weak or clipped "-sh" turns into "see". The sentence is about a thought that may never end, and its own audio winds down mid-word, so the line performs what it describes. Confidence: moderate. Plan our own version as "the line enacts the state" rather than depending on the exact word.

**Visual sync [OBS].** 34–39 s is a wide shot reddening to near-black. Around 39.6–40.2 there is a soft fade (the shot detector missed it: cut list shot 19 runs 34.08–48.25), then an extreme close-up of the red, unblinking eye until 45 s. At 46–47 s he is slumped face-down on the desk and then lifts his head.

---

## 2. Beat sheet and open-loop map

Act boundaries [INF from content; timings OBS]: **Act 1 Setup** 0–27.4 · **Act 2a First Test** 27.4–52.8 · **Act 2b Control and Wonder** 52.8–86.8 · **Act 3 Consequence** 86.8–125.9 · **Card** 126–128.9.

| Beat | Time | V.O. (abridged) | Picture [OBS] | Function | Opens (+) / Closes (−) |
|---|---|---|---|---|---|
| B1 | 0.00–1.54 | "Claude Fable 9 just came out." | Puppet man at desk (0–0.62); model picker "Fable 9 New" (0.62–2.29) | **Hook**: newsjack | + L0: what can the new thing do? |
| B2 | 2.20–3.40 | "So you decide to challenge it." | Profile, faint smile (2.3–4.7) | **Hook**: dare, viewer cast as "you" | + L0 sharpened: what challenge? |
| B3 | 4.02–6.56 | "You type: 'I want to stop time. Make it.'" | Prompt typed on screen (5–7) | **Hook / premise**: impossible imperative | − L0. **+ L1: will it actually work?** |
| B4 | 7.12–8.40 | "It thinks for about 20 minutes." | Thinking timer 02:44 → 18:42; he sips from the mug (8) | **Setup**: comic time-skip, insider joke | + small: what comes out? |
| B5 | 9.20–13.84 | "…a shopping list. An Arduino, two wires, and a glass of tap water." | List builds item by item (10–14) | **Setup / rule 0** (the cost of entry is absurdly low) | Closes its own question within 2 s with a twist. **+ L2: how could that possibly work?** |
| B6 | 14.74–20.16 | "It writes the code… You don't understand a line of it. You don't believe any of this. But it's so sure." | Physics-joke code; "Should I make it?" / "yes" (19–20) | **Setup**: skepticism versus machine confidence | Keeps L2 open and raises it. |
| B7 | 20.98–25.14 | "…old Arduino in the drawer, so you build it. It takes 10 minutes." | Hands with board and wires; wires dipped into the glass (22–25) | **Setup**: commitment; low cost makes it plausible | — |
| B8 | 25.82–28.18 | "Then a start button appears. Yeah, right." | "Ready when you are." [Start] (26); smirk (27–28) | **Threshold + deflation #1** | **+ L3: what happens on click?** |
| B9 | 29.00–32.64 | "You click it. No hesitation. The water in the glass boils instantly." | Cursor on Start (30); bubbles erupt (31–32); stare (33) | **Test → first payoff** | − L3. Partly closes L2 (something real happened). L1 still open: boiling is not stopped time. |
| B10 | 34.26–44.40 | "Your face goes heavy. You can't move. Everything turns red and very dark… thoughts are slowing down. And this one might not finish." | Wide shot reddens to black (34–39.6); ECU of red eye (40–45) | **Complication / stakes: the self at risk. Rule 1 revealed: the effect includes you.** | **+ L4: is he trapped or dying?** |
| B11 | 45.46–48.64 | "Everything comes back at once. Command stopped. Out of credits." | Slumped on the desk (46–47); UI in red (48) | **Payoff + deflation #2. Rule 2: it costs credits and stops when they run out.** | − L4. **Plants L7: credits can run out (never fired).** |
| B12 | 49.34–51.18 | "Thank God. You should stop here." | UI with [Add credits] (49–51) | **Deflation #3 / false resolution** | + L5: will he stop? (1.58 s pause) |
| B13 | 52.76–57.90 | "You ask for more control. It gives you a dial and one checkbox: 'Exclude user.'" | Add credits clicked (52); "I need more control" (54); Time control panel; box ticked (58) | **Escalation + Rule 3/4 revealed** (dial = degree; exclude = you are unaffected) | − L5 instantly (no, he won't stop). **+ L6: what does "Exclude user" really mean? (Chekhov's checkbox)** |
| B14 | 58.80–63.60 | "You turn the dial a little, slowly. The light goes a shade redder. That's all." | Cursor drags the dial (59–60); his face (61–62) | **Test 2 + deflation #4** | + small: is that it? |
| B15 | 64.30–72.60 | "You pick up your mug. It's heavier than before… let go. It falls slowly, like it's sinking through honey." | Mug from 0 s and 8 s reappears (64–66); dropped over the bed (67–72) | **Test → wonder payoff. Rule 5: objects resist; things fall slowly.** | Opens L6 partly (he moves normally while the world does not). |
| B16 | 73.20–76.46 | "This is crazy. It works. It really works." | Awed close-ups (73–74); mug lands (75–76) | **Payoff** | **− L1 (fully closed at 75.9)** |
| B17 | 77.32–86.00 | "So you turn the dial a bit more. The room goes darker red and silent. A fly is hanging over your desk. Its wings barely moving." | Dial at about 75% (77–79); fly in macro (84–86) | **Escalation: wonder peak** | — |
| B18 | 86.80–90.92 | "You stand up. You drift up. Gravity has no time to catch up." | Stands and pushes the chair back (87–88); shoes leave the floor (89); floats (90–91) | **Escalation + Rule 6 (stated in 7 words)** | Hint for L6: he is free and the world is not. |
| B19 | 91.88–95.66 | "Below you, your chair is still rolling back. It should have stopped by now." | Upside-down close-up from the ceiling (92–95) | **Complication: first wrong note** | **+ L8: why is it still moving?** |
| B20 | 96.36–101.28 | "It rolls across the room into the wall. And the wall starts to break like it was hit by a car." | Chair at the wall; the wall cracks and bursts (96–100) | **Consequence (physics)** | Deepens L8. |
| B21 | 101.96–107.64 | "You pushed it when you stood up. To you, a little push. To the room, a thousand kilometers an hour." | His face (101); chair (102–104); chair punches through the wall (105–107) | **Rule exploited / reveal.** The only true past-tense narrative sentence (101.96). | **− L8. − L6: "Exclude user" is retroactively a weapon.** |
| B22 | 108.28–114.14 | "Through the cracks you see the kitchen, and Megan. She's standing right where it's going." | Megan eating a sandwich through the crack (110); chair heading into the kitchen (111–114) | **Stakes: another person** | **+ L9: will she be hit?** (1.30 s pause after "Megan") + L10: who is she? |
| B23 | 115.16–120.80 | "You realize you don't have time to reach her. You push yourself off the ceiling. It breaks under your legs." | His face (115–116); kicks off; the ceiling cracks (117–120) | **Stakes squeeze / irony**: the man who stopped time has no time. His own body is now destructive. | L9 raised. Physical options run out. |
| B24 | 121.62–~125.9 | "You reach for the mouse." *(then about 3 s with no words)* | Dives toward the desk (121–122); hand onto the mouse (123–125.8) | **Cliffhanger: last lever** | **+ L11: what will he do with it?** L7 (credits) and L9 left hanging. |
| B25 | ~126.0–128.9 | — | "FABLE 9 / EPISODE 1 / ELIOT ROOM", crack texture | **Series stamp** | Promises episode 2. |

### Open-loop ledger

| Loop | Opened | Closed | Gap |
|---|---|---|---|
| L0 What will you ask the new model? | 0.00 | 6.56 | 6.6 s (hook loop: short) |
| L1 Will it really stop time? | 6.56 | 75.88 ("It really works.") | **69 s**: the spine loop, partly fed at 32.1 and 70.3 |
| L2 How could junk parts work? | 11.22–13.84 | 32.64 (boils) | 21 s, never explained, and that is the point |
| L3 What happens on click? | 25.82 | 32.64 | 7 s |
| L4 Trapped or dying? | 35.54 | 45.46–48.64 | 10–13 s |
| L5 Will he stop? | 50.02 | 52.76 | **2.7 s**: comic, closed by contradiction |
| L6 What does "Exclude user" mean? | 57.90 | 87.94 (drift, partly) → 103.34–107.64 (the real meaning) | 46 s: the planted rule |
| L7 Credits can run out | 48.32 | **open** | carried into episode 2 |
| L8 Why is the chair still moving? | 93.46 | 101.96–107.64 | 8–14 s |
| L9 Will Megan be hit? | 112.48 | **open** | cliffhanger |
| L10 Who is Megan? | 108.28 | **open** | cliffhanger |
| L11 What does the mouse do? | 121.62 | **open** | cliffhanger |

**Pattern [OBS → INF].** There is never a stretch longer than about 9 s without a question open or freshly answered. Short loops (2–13 s) nest inside one long spine loop (L1, 69 s). The moment the spine closes (75.9), a new long loop takes over: the planted L6 from 57.9 pays off at 103–107, and L9 opens at 112. By 112.5 there are three unanswered loops, and the reel ends.

---

## 3. Hook dissection (0–5 s, plus the caption)

### 3a. Exact words and images [OBS]

| t | Audio | Picture |
|---|---|---|
| 0.00–0.62 | "Claude…" | Wide shot: puppet man at a desk, red mug, CRT-style monitor, warm window light. Stop-motion texture: felt sweater, wood grain, visible material imperfections. |
| 0.62–2.29 | "…Fable 9 just came out." (ends 1.54) | Close-up on the UI: model picker, **"Fable 9 [New]"** with the cursor on it, "Fable 8 ✓" below. |
| 2.20–3.40 | "So you decide to challenge it." | Profile of his face (2.29–4.71). A small smile appears by 4 s and his hands go to the keys. |
| 4.02–4.12 | "You type," | (still on the face/hands) |
| 4.80–6.56 | "I want to stop time. Make it." | 4.71–7.88: input box, lowercase prompt typed live: `i want to stop time. make it.` |

Shot lengths: 0.62 / 1.67 / 2.42 / 3.17 s, so each shot is longer than the one before. [INF] The cutting slows as information density rises, so nothing important is cut away before it can be read.

### 3b. Why it stops the scroll [INF, anchored to OBS]

1. **Newsjack by sentence form, not by content (0.00–1.54).** "X just came out." is how real release news sounds on a feed. In late 2026 a model-launch post is something AI-curious viewers stop for by reflex. The picker with its **New** badge (0.62) is a ritual the target audience performs weekly, so recognition comes before comprehension. The reel borrows the urgency of news and then delivers fiction.
2. **The second person conscripts the viewer (2.20).** "So you decide to challenge it" describes something real users actually do with a new model: try to break it. The motive is familiar, so the viewer goes along without resistance. "So" makes it sound like the obvious next step.
3. **Impossible request, mundane register (4.80–6.56).** "I want to stop time" is a child's wish. "Make it." is a two-word command, lowercase, with no "please" and no "how would I". The comedy and the hook both come from the mismatch between a casual request and a cosmic ask. The imperative "Make it" (not "explain") promises a physical object, which promises something to watch.
4. **Speed to premise.** Product at 0.00, intent at 2.20, impossible ask complete at **6.56 s, after 17 spoken words**. There is no preamble, no "so this happened", no context-setting.
5. **A sound-off double track.** The prompt is legible on screen at 5–7 s, so viewers scrolling muted get the same hook.
6. **Craft signal in frame 1 (0.00).** The handmade-looking puppet world says this is made with care before a word lands. [INF] This matters for our fear of "AI slop": the look sets a quality expectation that the plain writing then meets. (Commenters ask "Which video model is this", 0 likes, observed in `reel.info.json`. So some viewers read it as AI-generated and still engage.)
7. **A question the viewer can't answer.** By 6.56 the viewer has a binary to resolve: does it work, or is it a joke? Both outcomes are worth staying for. That is L1, the 69-second spine.

### 3c. The caption hook [OBS → INF]
- `Fable 9 just came out!` repeats spoken line 1, with an exclamation mark: the tone of a hype post. [INF] In a feed preview it reads as real news, which is the click.
- `Episode 01`, zero-padded, implies a planned run of episodes (01, 02, …). [INF] It pre-sells the follow and frames the cliffhanger as a promise rather than an unfinished story.
- No hashtags and no call to action. [INF] Restraint keeps it looking like a creator's post, not an ad.

### 3d. The brand riff: what it does, and what we use instead
**[INF] Strategic functions of "Claude Fable 9":**
(a) Borrowed recognition: viewers instantly know "AI chat app" with no setup.
(b) Timeliness: rides the real release cycle.
(c) Insider rewards: "Thinking 18:42", "Out of credits", `claude.hold(...)` in the code, the "New" badge. These are jokes for heavy users, who are also the people who share this content.
(d) Plausibility: the audience already half-believes AI can "make anything".
(e) Comment bait from people asking whether it's real.

"Fable" appears to be a fictional line name in a real product's style; we could not verify any real model of that name.

**Our rule: no real company names, logos, UI layouts or palettes.** The risks are trademark and trade dress, platform takedowns, the brand objecting, viewer confusion with a real product, and fast dating.

**Original equivalents that keep functions (a)–(e):**
- Invent a product with a believable version number and its own name: e.g. "Halden 4", "Tandem 3", "Orra OS 12". Give it its own visual language (colour, icon, typeface) that is distinct from any real assistant.
- Newsjack the **category moment**, not the company: "the new update dropped", "v9 is out", "the beta invite came through".
- Keep the insider jokes generic to the category: progress bars, "free trial ended", token or battery counts, "This feature is in beta", terms-of-service checkboxes. Every user recognises them and no brand owns them.

---

## 4. Structure and escalation ladder

### 4a. Act structure [OBS timings; INF labels]

| Act | Span | Duration | Shots (avg length) | Words | WPM | Mean sentence | Job |
|---|---|---|---|---|---|---|---|
| 1 Setup | 0–27.4 | 27.4 s (21%) | 14 (1.95 s) | 89 | **195** | 6.4 | Premise, cost, skepticism, commitment |
| 2a First test | 27.4–52.8 | 25.4 s (20%) | 9 (2.82 s; includes the 14 s red-out) | 62 | **146** | **4.1** | Proof, then the price (the self), then the rescue by limit |
| 2b Control and wonder | 52.8–86.8 | 34.0 s (26%) | 17 (2.00 s) | 92 | 162 | 5.8 | New power, careful tests, delight |
| 3 Consequence | 86.8–125.9 (V.O. ends 122.9) | 39.1 s (30%); 36.1 s of V.O. | 12 (3.04 s) | 108 | 180 (over 36.1 s) | 6.8 | Physics bill comes due; a person at risk; last lever |
| Card | 126–128.9 | 3 s | 1 | 0 | — | — | Series stamp |

**[INF] Pacing law:** speech rate tracks the kind of content, not just tension. Information is fast (195 WPM in Act 1). Dread is slow, with the shortest sentences and the longest single shot (Act 2a: 146 WPM, mean 4.1 words). Action speeds back up (180 WPM in Act 3) while the shots get longer (3.0 s average). Longer shots let the viewer track the physical cause and effect.

### 4b. The escalation ladder

Each rung raises the stakes on one of four axes: **scale** (glass, then body, then room, then building), **target** (object, then self, then another person), **reversibility** (resets on its own, then needs a choice, then can't be undone), and **agency** (he controls it, then it controls him, then he has one lever left).

| Rung | Time | Event | Scale | At risk | Reversible? |
|---|---|---|---|---|---|
| 1 | 4.8 | Impossible request | idea | nothing | — |
| 2 | 11.2 | Absurdly cheap ingredients | desk | nothing | — |
| 3 | 32.1 | **Water boils** | glass | an object | yes |
| 4 | 35.5–44.4 | **Body, then mind, freezes** | self | **the self** | unknown |
| 5 | 48.3 | **Out of credits** stops it | — | (rescued) | yes, by an outside limit |
| 6 | 52.8–57.9 | **More control**: dial + Exclude user | interface | the safety limit is removed | — |
| 7 | 61.3–72.6 | Light redder; mug sinks like honey | room objects | nothing (wonder) | yes |
| 8 | 79.1–86.0 | Silence; frozen fly | room | nothing (wonder peak) | yes |
| 9 | 87.9–90.9 | He drifts; gravity lags | self | nothing yet (delight) | yes |
| 10 | 93.5–101.3 | Chair keeps going; **wall breaks** | building | property | **no** |
| 11 | 103.3–107.6 | "a thousand kilometers an hour" | building | (stakes quantified) | no |
| 12 | 108.3–114.1 | **Megan** in the path | next room | **another person** | no |
| 13 | 115.2–120.8 | Can't reach her; the **ceiling breaks** under him | building | person + self-made damage | no |
| 14 | 121.6 | Reaches for the mouse | interface | everything rides on one input | ? |

**[INF] The pivotal move is rung 4 before rung 6.** By showing early (35–45 s) that the effect can kill the user, the script makes "Exclude user" (57.9) feel like the safety fix. The audience reads it as protection. Act 3 reveals it as the cause. The safety feature is the weapon.

### 4c. Comic deflations: where and why [OBS positions; INF function]

| Time | Line | What it deflates | What it sets up |
|---|---|---|---|
| 7.12 | "It thinks for about 20 minutes." | The cosmic ask meets mundane machine latency | The plain tone of the whole piece |
| 27.36 | "Yeah, right." | Our own suspicion, voiced first (we can't scoff once he has) | Contrast with "No hesitation." (29.84): skeptical but curious. This trait drives every later bad decision. |
| 48.32 | "Out of credits." | A near-death experience ends because of a billing limit | Rule 2; a loaded gun for episode 2 |
| 49.34 | "Thank God." | Relief, spoken in his inner voice | — |
| 50.02 → 52.76 | "You should stop here." → "You ask for more control." | His own conscience, contradicted by the next line | The 1.58 s pause is the joke's timing; the cut is the punchline |
| 63.14 | "That's all." | The big new control has a tiny effect | A small dip before the wonder sequence (mug, 64 s) |

**[INF] Deflation density drops to zero after 63 s.** Comedy in the first half buys likeability and lowers the viewer's guard, so the second-half dread lands harder. Every deflation sits right before a larger escalation: deflation then escalation, like a spring being loaded.

### 4d. Rules of the magic: established, then exploited

| Rule | First shown/said | How it is stated | Exploited |
|---|---|---|---|
| R0 Cheap inputs, huge output | 11.2 | List of three items | It makes everything feel like it could happen to anyone |
| R1 The effect includes the user | 35.5–44.4 | Sensations, not explanation | It motivates the "Exclude user" fix |
| R2 It costs credits and stops at zero | 47.2–48.6 | UI read aloud | **Unfired: kept for episode 2** |
| R3 Dial = degree; the light reddens as a gauge | 54.8–63.1; 79.1 | "a shade redder", "darker red" | Colour becomes the audience's speedometer for every later shot (the whole of Act 3 is red-orange) |
| R4 Exclude user: you run at normal speed | 57.9 | One word of label, never explained | 87.9 (drift), then **101.96–107.64 (the chair)** |
| R5 The world resists you; things fall slowly | 65.4 ("heavier than before"), 70.3 | Physical sensation, one simile | [INF] A fair clue: if the world is heavier to you, you are much faster to it |
| R6 Gravity lags | 89.3 | "Gravity has no time to catch up." | Puts him on the ceiling, the wrong place to save anyone (115–120) |

**The exploit, line by line (101.96–107.64)** [OBS]:
1. Cause, in plain past tense: "You pushed it when you stood up." This is the only true narrative past tense in the reel; the tense change marks it as a reveal.
2. Antithesis with a scale jump: "To you, a little push. / To the room, a thousand kilometers an hour."

The push itself was shown at 87–88 s and never mentioned. [INF] Visual setup plus a verbal payoff makes the reveal feel earned, as if the viewer could have caught it.

**[INF] The central irony:** "You realize you don't have time to reach her." (115.16) The man who stopped time runs out of time. The premise turns on itself, and that is what makes the ending feel designed rather than merely loud.

---

## 5. Sentence-level voice analysis

Computed with `script/stats.py` (output in `script/voice_stats.txt`) on the cleaned 61-sentence transcript. The typed prompt counts as narration. The colon is not treated as a sentence break.

### 5a. Numbers [OBS]

| Metric | Value |
|---|---|
| Sentences / words | **61 / 351** |
| Overall rate (0–122.9 s) | **171 WPM** (Act 1: 195 · 2a: 146 · 2b: 162 · 3: 180) |
| Mean / median / max / min sentence length | **5.75 / 6 / 13 / 2** words |
| Distribution | 1–2 words: 7 · 3–4: 13 · 5–6: 19 · 7–8: 15 · 9–10: 4 · 11–13: 3 |
| Sentences under 5 words | **20 / 61 = 32.8%** (28 are 5 words or fewer, 46%) |
| Sentences over 10 words | 3 ("An Arduino…", "And you have an old Arduino…", "And the wall starts to break…") |
| Unique words / type-token ratio | 188 / 0.54 |
| Mean word length | **3.97 letters**. The longest words are "kilometers", "hesitation", "understand". |
| Second-person forms (you/your/yourself) | 38 (10.8% of all words). **"I" occurs once, inside the typed prompt.** |
| "It" forms (it/it's/its) | 24 |
| Sentence openers | **"You" 17 (28%)**, **"It" 10 (16%)**, Then 3, And 3, The 3, So 2, Everything 2, To 2, then singles |
| Openers that are conjunctions (Then/And/So/But) | 9 (15%): oral chaining |
| Adjectives | 13 tokens = **3.7 per 100 words**: old, sure, heavy, red×2, dark, redder, heavier, crazy, darker, silent, little×2. Zero stacked adjective pairs. |
| "-ly" adverbs | 5 = **1.4 per 100 words**: instantly, slowly×2, barely, really |
| Similes | 2: "like it's sinking through honey" (70.3), "like it was hit by a car" (98.8). Both domestic, both used to calibrate speed. |
| Emotion words describing the protagonist | **0** from the narrator. "crazy" and "Thank God" are his inner voice. "sure" describes the AI. |
| Numbers / measures | 9, 20 minutes, two wires, 10 minutes, one checkbox, a shade, a thousand kilometers an hour |
| "suddenly", "realized it was…", "felt" | "suddenly" 0, "felt" 0. "realize" once (115.2), about a fact, not a feeling. |

### 5b. Tense and person [OBS]
- **Simple present** carries the story: "You click it." Present progressive is kept for frozen, ongoing states: "your thoughts are slowing down", "A fly is hanging", "your chair is still rolling", "She's standing". [INF] In a story about suspended time, the -ing forms literally hold things mid-motion.
- Past forms appear in only 4 of 61 sentences: "just came out" (0.0, news register), "should have stopped" (94.7, expectation violated), "was hit" (98.8, inside a simile), and **"You pushed it when you stood up."** (101.96, the reveal).
- **Second person throughout.** The narrator slides into free indirect speech, so the protagonist's inner voice speaks unmarked: "Yeah, right." "Thank God. You should stop here." "This is crazy. It works. It really works." [INF] There is no "you think", "you feel" or "you wonder". The thought is simply on the track, which is faster and more intimate.
- **The You/It alternation.** In Act 1, "It" is the AI (it thinks, gives, writes, "it's so sure"), and "You" is passive and doubtful ("You don't understand… You don't believe…"). In Act 3, "It" becomes the objects (the chair "should have stopped… rolls…", the ceiling "breaks under your legs"). [INF] The grammatical agent moves from the machine to physics. The AI disappears from the sentences just when it matters most, which makes the final "mouse" (the AI's interface) pointed.

### 5c. Nouns: concrete versus abstract [OBS]
- **Concrete or physical nouns (31 distinct):** Arduino, wires, glass, water, drawer, button, face, dial, checkbox, light, mug, bed, honey, room, fly, desk, wings, chair, wall, car, cracks, kitchen, Megan, ceiling, legs, mouse, code, line, list, push, shade.
- **Abstract or system nouns (8):** time, control, credits, hesitation, thoughts, gravity, user, minutes/kilometers/hour (measures).
- About **4:1 concrete to abstract**. Every abstract noun is pinned to a physical test within seconds: "time" (5.5) becomes boiling water (32.6); "control" (53.9) becomes a dial (55.4); "gravity" (89.3) becomes "You drift up" (88.0).

### 5d. Named techniques, with the reel's lines

1. **Understatement / deadpan** (big event, small words): "It takes 10 minutes." (24.5) · "That's all." (63.1) · "It should have stopped by now." (94.7) · "You reach for the mouse." (121.6). The bigger the event, the flatter the line. The wall exploding gets 13 plain words and a car simile.
2. **Fragments** (verbless or subjectless units that land like cuts): "An Arduino, two wires, and a glass of tap water." (11.2) · "No hesitation." (29.8) · "Out of credits." (48.3) · "Its wings barely moving." (85.1) · "To you, a little push. To the room, a thousand kilometers an hour." (103.3–107.6).
3. **Short-short-long rhythm** (two jabs, then a payload):
   - "You click it. / No hesitation. / The water in the glass boils instantly." → 3 / 2 / 7 (29.0–32.6)
   - "Your face goes heavy. / You can't move. / Everything turns red and very dark. / Then you notice your thoughts are slowing down." → 4 / 3 / 6 / 8 (35.5–42.3), escalating
   - "You stand up. / You drift up. / Gravity has no time to catch up." → 3 / 3 / 7 (86.8–90.9), with parallel syntax ("stand up / drift up / catch up", the same particle three times)
   - Counter-pattern, incremental repetition: "This is crazy. / It works. / It really works." → 3 / 2 / 3 (73.2–76.5). Adding one word ("really") is the whole emotional peak.
4. **Anaphora with a turn:** "You don't understand a line of it. / You don't believe any of this. / But it's so sure." (16.2–20.2). Two parallel negatives, then a short "But" that flips the agency to the machine.
5. **Specificity as credibility:** "an **old** Arduino **in the drawer**" (21.0) gives a personal history in five words and explains why he can build it at all. "tap water" (13.6) is cheaper and funnier than "water". "about 20 minutes" (7.8). "a shade redder" (62.2). "over the bed" (68.2), which also tells you he's being careful, the only caution he shows. "a thousand kilometers an hour" (106.1).
6. **Physical-sensation writing** (state the body, never the emotion): "Your face goes heavy." (35.5) · "You can't move." (36.6) · "It's heavier than before." (65.4) · "like it's sinking through honey" (70.3) · "It breaks under your legs." (119.9). [INF] "Your face goes heavy" is odd in an exact way: a precise wrong sensation sounds lived rather than written.
7. **State-change verbs as a motif:** "goes heavy" (35.9), "goes a shade redder" (61.8), "goes darker red and silent" (79.9), "turns red" (38.0). The same plain verb each time, so the change in the adjective is all the viewer tracks.
8. **Self-enacting delivery:** "And this one might not fini—" (43.1–45.0) is slowed until it stalls (see 1d). The sentence does what it says.
9. **Antithesis to state the rule** (two perspectives, one event): "To you, a little push. To the room, a thousand kilometers an hour." This is the reel's thesis line, and it comes in Act 3, not Act 1.
10. **Consent beats that characterise:** "Yeah, right." then "You click it. No hesitation." (27.4–29.8). Later "You should stop here." then "You ask for more control." (50.0–52.8). The character is defined only by what he does next, never described.
11. **Rationed similes:** one for slowness (honey) and one for violence (a car). Both come from everyday life, both used where the viewer needs a scale reference, and nowhere else.
12. **The name as the whole character:** "Megan" (111.2) gets no description, followed by a 1.3 s pause. The sandwich (110 s) is visual only. [OBS] One of only 9 comments captured in `reel.info.json` is about her: "Poor woman she only had a sandwich 😂" (0 likes; the sample is too small to rank). [INF] The unnarrated mundane detail registered with viewers.

---

## 6. Cliffhanger mechanics and the episode 2 setup

### 6a. How the ending is built [OBS timings; INF analysis]
1. **An unresolved vector, not a mystery.** By 114.1 the viewer knows exactly what will happen if nothing changes: the chair hits Megan at about 1000 km/h. The suspense comes from certainty, not confusion. That is easy to understand and easy to argue about in the comments.
2. **Physical options run out on screen.** "You don't have time to reach her" (115.2) rules out running. Pushing off the ceiling breaks it (118.0–120.8), so his body is now a hazard too. Each failed option narrows the field to one remaining choice.
3. **The last lever is the cause.** "You reach for the mouse." (121.6) The story returns to the interface that started it. The question is a real dilemma the audience can work through:
   - Turning the dial back toward "normal" brings the world up to speed, and the chair arrives instantly.
   - Turning it further toward "slow" buys time but makes everything he touches deadlier.
   - Unticking "Exclude user" puts him at the world's speed, which could freeze him mid-air, as at 35–45 s.
   - **Out of credits (48.3)** could happen at any moment. This is the planted gun.
   [INF] Every option has a cost, so each viewer picks a side, which drives comments and anticipation for episode 2.
4. **The words stop before the picture does.** About 3 s with no narration (122.9 to about 125.9) holds on the hand closing over the mouse, then a fade to the card (about 126). [INF] Taking the voice away is itself a signal: the narrator, who has had a line for everything, has nothing to say.
5. **The cut lands before the click.** The reel cuts on the intention (the reach), not the action. A click would have been a resolution.
6. **The title card carries the motif.** The crack texture on "FABLE 9 / EPISODE 1" (126–128.9) repeats the wall and ceiling cracks, so the stamp reads as part of the story world.
7. **The stake is new but specific.** Megan is not established before 108.3. [INF] That is a risk (no prior attachment), offset by a real name, a mundane activity (the sandwich), and the fact that the protagonist caused it all, so the guilt carries it.

### 6b. What episode 2 owes the audience [INF]
- Open on the exact moment of the click; no recap longer than one line.
- Resolve L9 (Megan) early, but the resolution should create a new, larger problem. That is the series engine: each fix is a new feature with a hidden cost.
- Fire the credits gun (L7) at the worst moment, or subvert it explicitly.
- Pay off L10: who is Megan, in one line.
- Introduce the next interface option, the next "checkbox", and repeat the plant-and-exploit pattern.
- Keep the AI almost voiceless: its few UI lines ("Should I make it?", "Ready when you are.") are part of the menace.

---

## 7. Reusable templates

### 7a. The episode formula (fill in the blanks)

Use your own fictional product and premise. Word budgets assume about 170 WPM with roughly 3 s of silence before a 3–4 s card.

**The 18 beats.** The three columns give each beat's timing in the 60 s, 90 s and 130 s versions.

| # | Beat | Fill-in pattern | 60 s | 90 s | 130 s (reel ratios) |
|---|---|---|---|---|---|
| 1 | Newsjack | "[FICTIONAL PRODUCT + VERSION] just came out. So you [ordinary test verb] it." | 0–3 | 0–3 | 0–4 |
| 2 | Impossible imperative (on screen, lowercase) | "You type: '[I want + impossible verb]. [2-word command].'" | 3–5 | 3–6 | 4–7 |
| 3 | Mundane machine gag | "It [process verb] for [oddly precise duration]." | (cut) | 6–7 | 7–9 |
| 4 | Banal requirements | "[Three items; the last is the most domestic]." | 5–8 | 7–11 | 9–14 |
| 5 | Disbelief versus confidence | "You don't [understand X]. You don't [believe Y]. But it's so sure." | 8–10 (one sentence) | 11–14 | 14–20 |
| 6 | Personal commitment detail | "And you have [old object] in [specific place], so you [act]." | (merge into 5) | 14–17 | 20–25 |
| 7 | Threshold + deflation #1 | "Then [a button / prompt] appears. [2-word scoff]." | 10–12 | 17–19 | 25–28 |
| 8 | First proof (object, instant) | "You [act]. No [hesitation word]. [Object] [verb] instantly." | 12–15 | 19–23 | 29–33 |
| 9 | Rule 1 bites the user | 3–4 sensation sentences, then one line that performs the state | 15–21 | 23–31 | 34–45 |
| 10 | Mundane limiter + relief | "[System message]. [Limit message]. [Relief]. You should stop here." | 21–25 | 31–36 | 45–52 |
| 11 | The ignored warning + the upgrade | "You ask for more [power]. It gives you [one control] and one [option]: '[2-word label]'." | 25–29 | 36–41 | 52–58 |
| 12 | Small test → deflation → domestic wonder | "[Tiny effect]. That's all." / "[Familiar object] [does impossible thing], like [one domestic simile]." | 29–34 | 41–50 | 58–73 |
| 13 | It works + push further → wonder peak | "It works. It really works. So you [push] a bit more." + [one living thing caught in the effect] | 34–38 | 50–57 | 73–86 |
| 14 | Unforeseen consequence (an object from earlier keeps acting) | "[Earlier object] is still [doing X]. It should have [stopped] by now." | 38–43 | 57–66 | 86–101 |
| 15 | Reframe in antithesis | "You [did small act] when you [earlier action]. To you, [small]. To [the world], [huge number]." | 43–46 | 66–71 | 101–108 |
| 16 | A person at risk (named, unnarrated detail) | "Through [gap] you see [place], and [NAME]. [They're] right where it's going." | 46–49 | 71–76 | 108–115 |
| 17 | Agency fails / premise irony | "You realize you don't have [the very thing the power gives you]." + one failed attempt | 49–52 | 76–81 | 115–121 |
| 18 | Last lever = back to the device | "You reach for the [interface object]." **Cut on the reach.** About 3 s with no words. | 52–56 | 81–86 | 121–126 |
| — | Title card | [SERIES NAME] / EPISODE N | 56–60 | 86–90 | 126–129 |

Word budgets: **60 s ≈ 150 words / ~26 sentences · 90 s ≈ 240 words / ~42 sentences · 130 s ≈ 350 words / ~61 sentences.** Keep the reel's ratios: about 1 in 3 sentences under 5 words, a maximum of 13 words, at most 1 simile per 45 s, and 0 emotion labels.

**What to cut when going shorter.** For 90 s, cut beat 3 or merge 5 and 6, and keep 2 deflations. For 60 s, keep 1 deflation (beat 7 or 10), make beats 12 and 13 a single wonder image, and keep 15 as a single antithesis line. Never cut beats 9, 14, 15 or 18: the self-at-risk proof, the consequence, the reframe and the reach are the machine.

**Worked ORIGINAL example: "TANDEM 3", 60 s (about 150 words).** Fictional translation earbuds with their own branding. No time travel, no AI chat, no wires and water.

| t | V.O. | On screen |
|---|---|---|
| 0–3 | Tandem 3 just shipped. So you try it on the dog. | App: "Translate: ANYTHING ▸ English" |
| 3–5 | You type: "make it talk." | lowercase in the app's search bar |
| 5–8 | It wants one thing. The left bud, in the dog's ear. | Pairing screen: "Pair with: dog?" |
| 8–10 | You don't believe it. You do it anyway. | — |
| 10–12 | The dog yawns. Then: "You were late on Tuesday." | Subtitle chip under the dog |
| 12–15 | You were. Eleven minutes. | — |
| 15–21 | You try the kettle. It's afraid of you. You try the boiler. It's been waiting a long time to tell someone. | Subtitle chips |
| 21–25 | Battery: four percent. The voices stop. Good. Leave it there. | "4%", then off |
| 25–29 | You charge it. There's a new setting. One switch: "Two-way." | Toggle, off → on |
| 29–34 | You say, "Quiet." The fridge stops humming. Outside, a car rolls to the curb and switches off. | Street through the window |
| 34–38 | It works. It really works. So you say it louder. | — |
| 38–43 | The pipes stop. The clock stops. Upstairs, the floor is still creaking. It should have heard you. | — |
| 43–46 | It did. You said, "I wish this whole place would just go." You meant it as a sigh. The house took it as an instruction. | Hairline cracks open along the stairs |
| 46–49 | The stairs are folding toward the front door. Sami's room is at the top of them. | Sami asleep, headphones on (not narrated) |
| 49–52 | You open your mouth to say stop. Every wall in the house is listening. | — |
| 52–56 | You reach for your ear. | Hand rises to the earbud; cut |
| 56–60 | — | Card: TANDEM 3 / EPISODE 1 |

Note how the reel's devices carry over without its content. The limiter is now a battery. The planted option is "Two-way". The antithesis becomes "a sigh / an instruction". The unnarrated detail is Sami's headphones. The last lever is again the device that caused everything.

### 7b. Ten hook formulas (each derived from the reel, each with an original example)

| # | Formula | Reel source | ORIGINAL example (not this reel's premise) |
|---|---|---|---|
| 1 | **Fictional release newsjack:** "[Product vN] just came out. So you [test] it." | 0.00–3.40 | "Halden 4 just rolled out to everyone. So you ask it to fix your sleep." |
| 2 | **Impossible wish + 2-word command, typed lowercase on screen** | 4.80–6.56 | `make my landlord forget i exist. today.` |
| 3 | **Absurdly mundane recipe for a miracle:** "It needs [three banal items, ending on the most domestic]." | 9.20–13.84 | "It needs a spoon, your phone charger, and the last voicemail from your dad." |
| 4 | **Precise uncanny wait, then an anticlimax output** | 7.12–10.38 | "It loads for six hours and eleven minutes. Then it asks for your shoe size." |
| 5 | **Doubt versus certainty in three beats:** "You don't X. You don't Y. But it's so sure." | 16.24–20.16 | "You don't trust the map. You don't know this road. But the arrow doesn't blink." |
| 6 | **Effect first, cause withheld** (open on the proof, rewind later) | the boil at 32.1 as an opener | "Your coffee goes cold in your hand. The kettle hasn't finished clicking off." |
| 7 | **A billing limit as the punchline:** "[Miracle]. Then: '[trial/credit/battery message].'" | 47.24–48.64 | "The dead plant stands up, turns toward the window. Then: 'Free trial ended.'" |
| 8 | **The one option** (a planted setting viewers will fear later) | 54.82–57.90 | "The settings page has one toggle. It says 'Include others.' It's off." |
| 9 | **The ignored conscience line + hard cut** | 50.02–52.76 | "You should delete it now. You give it your bank login." |
| 10 | **Two-scale antithesis as the cold open** | 103.34–107.64 | "To you, a whisper. To the building, an earthquake order." |

Hook rules that hold across all ten [INF from OBS 0–6.56]: the product or premise is named within 2 s; the impossible thing is stated by about 7 s; there is at least one on-screen text echo for sound-off viewers; no question marks; no "imagine if".

---

## 8. Anti-slop script checklist

Each banned pattern is shown against the reel: what a slop version of the same beat would say, and what the reel actually says. **Use this as a lint pass before any script goes to voice.**

### 8a. Banned patterns with fixes

| # | Ban | Slop version of the reel's beat | What the reel does (the fix) |
|---|---|---|---|
| 1 | "In a world where…" / scene-setting openers | "In a world where AI can do anything, one man dared to ask the impossible." | "Claude Fable 9 just came out. So you decide to challenge it." (0.00). Event first, world implied. |
| 2 | Rhetorical questions | "What would YOU do if you could stop time?" | "You type: 'I want to stop time. Make it.'" (4.02). Act, don't ask. The reel has zero question marks in the V.O. |
| 3 | "Little did he know…" / ominous foreshadowing | "Little did he know, this tiny push would change everything." | The push is shown and never mentioned (87–88 s), then revealed: "You pushed it when you stood up." (101.96). |
| 4 | "And that's when everything changed." / "Suddenly…" | "He clicked the button, and suddenly, everything changed." | "You click it. No hesitation. The water in the glass boils instantly." (29.0–32.6). Name the specific change. "suddenly" appears 0 times. |
| 5 | Naming the emotion | "Terror washed over him as he felt himself freezing." | "Your face goes heavy. You can't move." (35.5–37.0). Body, not label. |
| 6 | Triple or stacked adjectives | "An eerie, crimson, otherworldly glow filled the silent, frozen room." | "The light goes a shade redder." (61.3) / "The room goes darker red and silent." (79.1). At most one or two plain adjectives per sentence. |
| 7 | Thesaurus words ("crimson", "ethereal", "cacophony", "tapestry", "symphony of…") | "A symphony of silence enveloped the room." | "silent" (81.7). Mean word length 3.97 letters; the longest word is "kilometers". |
| 8 | Simile chains / purple metaphor | "Time itself held its breath, like a dream within a dream, like the universe pausing to think." | One domestic simile: "like it's sinking through honey." (70.3). |
| 9 | Over-explaining the mechanism | "Using quantum entanglement and relativistic field theory, the device created a temporal bubble." | "It writes the code for you. You don't understand a line of it." (14.7–17.5). The nerd detail is on screen (15–20 s) for pausers; the V.O. refuses to explain. |
| 10 | Explaining the joke or rule twice | "He had pushed the chair while time was slowed, and since he was excluded, his push was magnified enormously, which meant…" | Said once, with a number: "To you, a little push. To the room, a thousand kilometers an hour." (103.3–107.6). |
| 11 | Echo-summaries of what just happened | "He had done it. He had actually managed to stop time itself." | "It works. It really works." (74.9–76.5). Five words; the increment is "really". |
| 12 | Hype words in the narrator's mouth ("insane", "mind-blowing", "unbelievable") | "What happened next was absolutely insane." | "This is crazy." (73.2), used once, in the character's inner voice, at the point it is earned. |
| 13 | Vague quantities and generic objects | "He grabbed some electronics and waited a while." | "An old Arduino in the drawer" (21.9), "about 20 minutes" (7.8), "10 minutes" (24.9), "tap water" (13.6). |
| 14 | Backstory dumps for stakes characters | "Megan, the love of his life, who he'd met in college and planned to marry, stood in the kitchen." | "…you see the kitchen, and Megan. She's standing right where it's going." (108.3–114.1). The sandwich is visual only. |
| 15 | Signposting ("Here's the thing:", "But here's the twist:", "Wait for it") | "But here's the catch: it ran on credits." | "Command stopped. Out of credits." (47.2–48.6). The twist just happens. |
| 16 | Adverb stacking | "He nervously, hesitantly clicked the button." | "You click it. No hesitation." (29.0–30.0). Behaviour, and a fragment that contradicts the expectation. |
| 17 | Uniform medium-long sentences | Every sentence 12–18 words, joined with commas and "as". | Mean 5.75 words, max 13, a third under 5 words, short-short-long rhythm (29.0–32.6, 86.8–90.9). |
| 18 | Telling the viewer how to feel about a choice | "In his greed for power, he ignored the warning signs." | "Thank God. You should stop here." then "You ask for more control." (49.3–52.8). The cut is the judgment. |
| 19 | Moralizing ending | "Maybe some things are not meant to be controlled. Be careful what you wish for." | "You reach for the mouse." (121.6), then 3 s of no words, then the card. End on an action, not a lesson. |
| 20 | Spoken call to action / "Part 2 coming soon!" | "Follow to find out if he saves her!" | No spoken CTA. The series promise lives in the caption ("Episode 01") and the title card (126 s). |
| 21 | Throat-clearing intros | "So, you guys won't believe what happened when I tried the new AI…" | The first word is the product name (0.00). |
| 22 | Narrating what's on screen | "The screen showed a message asking if it should make it, and he typed yes." | "Should I make it?" / "yes" (19–20 s) are on screen only, never spoken. |
| 23 | Hedging filler ("kind of", "sort of", "it seemed as if", "somehow") | "Somehow, it seemed as if the water was kind of boiling." | "The water in the glass boils instantly." (31.2). |
| 24 | Ending on the AI's explanation or a lecture by the machine | "The AI calmly explained: 'You have altered the fabric of causality.'" | The AI's total dialogue is UI text of 4 words or fewer per line ("Should I make it?", "Ready when you are.", "Out of credits."). |

### 8b. Mechanical lint thresholds (calibrated on this reel)

Run these on every draft (script: `script/stats.py`, adapt its sentence list):

| Check | Reel value | Pass threshold for our scripts |
|---|---|---|
| Mean sentence length | 5.75 words | ≤ 7 |
| Longest sentence | 13 | ≤ 14 |
| Share of sentences under 5 words | 32.8% | ≥ 25% |
| Adjectives per 100 words | 3.7 | ≤ 5 |
| "-ly" adverbs per 100 words | 1.4 | ≤ 2 |
| Similes | 2 in 123 s | ≤ 1 per 45 s |
| Narrator-voiced emotion words (scared, amazed, terrified, excited, felt…) | 0 | 0 |
| Question marks in V.O. | 0 | 0 in the hook; ≤ 1 total |
| Time to impossible premise stated | 6.6 s | ≤ 7 s |
| Longest stretch without an open or closing loop | ~9 s | ≤ 10 s |
| Banned-string regex | — | `in a world\|little did\|suddenly\|everything changed\|here's the (thing\|twist\|catch)\|imagine (if\|a world)\|wait for it\|be careful what you wish\|tapestry\|symphony\|ethereal\|crimson\|cacophony\|testament to\|kind of\|sort of\|somehow` → 0 hits |
| Lines that duplicate on-screen text | 2 (hook + credits) | ≤ 2, and only the hook and one plot-critical system message |

### 8c. Five positive checks (what must be present)
1. At least one **self-enacting line** whose delivery performs its content (reel: 43.1–45.0).
2. Every rule that causes the climax is **planted at least 30 s before** it fires (reel: "Exclude user" at 57.9, fired at 103–107, a 45 s gap).
3. At least one **unnarrated visual detail** that humanises the stake (reel: the sandwich, 110 s).
4. The ending **returns to the device or object that started it** (reel: the mouse, 121.6).
5. The **premise turns on itself** in one line (reel: "you don't have time", 115.2).

---

### Appendix: files produced
- `/home/user/Chat-with-yt/reel-playbook/01_script_anatomy.md`: this document.
- `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/script/audio_notes_45s.txt`: pitch, energy and re-transcription evidence for the 43–45 s line.
- `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/script/voice_stats.txt` and `stats.py`: sentence and word statistics; reusable as a lint tool.
- `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/script/fw_small_full.txt`: independent full re-transcription with low-confidence flags.
- `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/script/ui_grid.jpg`, `code_strip.jpg`, `z_strip.jpg`, `f_*.jpg`: full-resolution frames used to read UI text, the code and the transitions.
