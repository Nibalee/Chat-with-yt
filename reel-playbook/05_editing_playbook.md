# 05: Editing playbook (shot-by-shot)

Written 2026-12-03 by the editor. Reference: the @eliotroom reel "Fable 9 just came out! Episode 01" (1080x1920, VP9, 24 fps constant, 128.94 s, 3,094 frames). Evidence pack: `scratchpad/reel/`. My working files are in `scratchpad/reel/edit/`.

**How to read this document**
- **OBSERVED**: I saw it in extracted frames or measured it from the file (frame differences, colour means, phase correlation, audio RMS, Whisper word timestamps). Times are in seconds from the first frame. Cut times are accurate to one frame (0.042 s).
- **INFERRED**: my reading of why it was done or how it was made. Treat these as hypotheses to test, not facts.
- Whisper word onsets can be off by about ±0.1 s, so sync numbers under 0.1 s are noise.

**Files produced**
- Chart: `reel-playbook/assets/05_edit/shot_duration_chart.png` (shot durations over time, coloured by shot type, with the grade-warmth curve under it).
- Machine-readable shot list: `reel-playbook/assets/05_edit/verified_shot_list.csv`.
- Scripts and filmstrips: `scratchpad/reel/edit/` (`analyze.py`, `chart.py`, `shots.py`, `cuts_final.txt`, `q_*.jpg`, `s_*.jpg`, `v_*.jpg`).

---

## 0. Corrections to the auto-detected cut list (OBSERVED)

`cut_list.txt` had 53 shots. After checking every boundary frame by frame, the verified edit has **56 picture shots, plus 1 transition and 1 title card (58 rows)**.

| Auto list said | What is actually there |
|---|---|
| 0.08 s shot at 23.25–23.33 | Not a shot. It is a **2-frame morph/dissolve** between two Arduino clips; a ghosted chip shows at 23.29. I merged it into the clip that follows (#10). |
| Shot 19, 34.08–48.25 (14.2 s) | **Four events**: a static wide where the grade ramps to red and then to black (34.08–40.17); a **hard cut from black** to a red ECU of the eye (40.17–45.50); a 10-frame **crash zoom-out/morph** that snaps the grade back to normal (45.50–45.92); and a wide of him jolting and slumping onto the desk (45.92–48.25). The detector missed these because the frames are dark and the change is gradual. |
| Shot 49, 108.29–116.96 (8.7 s) | **Three shots**: a crack that opens to reveal Megan (108.29), a wide of the kitchen (110.88), and the upside-down face (114.92). |
| Last shot, 123.29–128.94 | The mouse insert, then a **dip to black at 125.4–125.7**, then a title card that fades in over 126.0–127.0. |
| 32.75–32.92 (0.17 s) | Real, but not a separate idea: 4 frames of CU, then an **axial punch-in** to a tighter CU (#16→#17). |
| Candidate cuts at 17.9, 24.2, 63.96, 103.5, 115.3, 116.2 | **False positives**: hand gestures and blinks. |

**Burned-in captions: NONE (OBSERVED).** I checked all 129 one-per-second frames and every boundary frame. The only text on screen is (a) the diegetic chat UI on the monitor and (b) the end title card ("FABLE 9 / EPISODE 1 / ELIOT ROOM"). There are no subtitles, no karaoke words, no on-screen hook text, no stickers and no emoji. See §4.6 for what this means for our captions.

---

## 1. Verified, annotated shot list

Key. **Size**: WS wide, MS medium, MCU medium close-up, CU close-up, ECU extreme close-up/macro, UI screen insert (the screen fills the frame and the monitor bezel shows), FX transition. **Type**: UI = screen insert, CHAR = the man's face or body, OBJ = object macro or insert, WIDE = room or establishing shot. **VO** = every word whose Whisper onset falls inside the shot (a sentence can straddle a cut). **Camera** comes from frame strips plus phase-correlation drift. "Static" means no measurable pan or tilt, and no visible zoom.

| # | In | Out | Dur | Size | Type | Subject / in-shot action | Camera | VO over the shot | Cut-in motivation |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.62 | 0.62 | WS | WIDE | Man at desk 3/4 from behind, typing; head enters frame as camera drifts | drift R | Claude Fable | cold open, VO starts on frame 0 |
| 2 | 0.62 | 2.29 | 1.67 | CU | UI | Model picker: 'Fable 9 New' over 'Fable 8 ✓'; cursor selects Fable 9 (~1.25s); menu closes | slow push | 9 just came out. So | on word: '9' (0.66s) |
| 3 | 2.29 | 4.71 | 2.42 | MCU | CHAR | Profile at monitor, faint smile, starts typing ~3.8s | static | you decide to challenge it. You type, | on sentence: 'So you decide' |
| 4 | 4.71 | 7.88 | 3.17 | CU | UI | Composer types 'i want to stop time. make it.' → sent → 'Thinking 06:43' | static | I want to stop time. Make it. It thinks for about | on quoted speech: 'I want…' (4.80) |
| 5 | 7.88 | 9.42 | 1.54 | MCU | CHAR | Sips from mug by window (waiting beat) | static | 20 minutes. Then | on phrase: 'about 20 minutes' |
| 6 | 9.42 | 16.42 | 7.00 | UI | UI | 'Thinking 18:48' → 'You will need:' list; items fade in at 11.25/12.25/13.25 on 'Arduino'/'wires'/'glass'; scroll/pan to code at 15.0 | pan/scroll | it gives you a shopping list. An Arduino, two wires, and a glass of tap water. It writes the code for you. You don't | on sentence: 'Then it gives you' |
| 7 | 16.42 | 18.79 | 2.38 | CU | CHAR | Front CU reading screen; rubs eye/waves hand; eyes close | static | understand a line of it. You don't believe any | reaction: 'You don't understand' |
| 8 | 18.79 | 21.71 | 2.92 | UI | UI | Code + 'Should I make it?' → types 'yes' → sends | pan R | of this. But it's so sure. And you have an | mid-sentence ('any ‖ of this'): the screen answers his disbelief |
| 9 | 21.71 | 23.33 | 1.62 | ECU | OBJ | Drawer handle → tilt up to Arduino; hand grabs board; 2-frame morph at 23.25 | tilt up | old Arduino in the drawer, so | on noun: 'Arduino' (21.90) |
| 10 | 23.33 | 23.88 | 0.54 | ECU | OBJ | Board lifted fast out of frame, empty desk | static | you build | on action (lift) / 'build it' |
| 11 | 23.88 | 26.00 | 2.12 | ECU | OBJ | Glass of water next to board; hand drops two wires in | static | it. It takes 10 minutes. Then | on action exit (empty frame) |
| 12 | 26.00 | 27.33 | 1.33 | UI | UI | 'Ready when you are.' fades in, Start button appears | static | a start button appears. | on phrase: 'a start button' |
| 13 | 27.33 | 28.67 | 1.33 | CU | CHAR | Eyes open, sceptical smirk / eye roll | static | Yeah, right. | on reaction word: 'Yeah, right' |
| 14 | 28.67 | 30.96 | 2.29 | CU | UI | Push-in on Start; cursor arrives 30.3, clicks 30.9 | push-in | You click it. No hesitation. | on sentence: 'You click it' |
| 15 | 30.96 | 32.75 | 1.79 | ECU | OBJ | Blue spark at wire tips → violent boil | static | The water in the glass boils instantly. | on action (click lands) before 'The water' |
| 16 | 32.75 | 32.92 | 0.17 | CU | CHAR | 4-frame CU, slight smile | static | (no VO) | on sentence end 'instantly.' (reaction) |
| 17 | 32.92 | 34.08 | 1.17 | CU | CHAR | Axial punch-in to tighter CU; smile drains, face goes 'heavy' | slow push | (no VO) | axial jump cut (emphasis in silence) |
| 18 | 34.08 | 40.17 | 6.08 | WS | WIDE | Frozen at desk; grade ramps to red 36.6s and to black 40.0s inside the shot | static (locked) | You turn to the glass. Your face goes heavy. You can't move. Everything turns red and very dark. | on pause before 'You turn to the glass' |
| 19 | 40.17 | 45.50 | 5.33 | ECU | CHAR | Red-graded eye, barely moving; very slow push | slow push | Then you notice your thoughts are slowing down. And this one might not see. Everything | from black on 'Then you notice' (40.32) |
| 20 | 45.50 | 45.92 | 0.42 | FX | FX | Crash zoom-out / morph: eye → face → wide; grade snaps red→normal (10 frames) | crash zoom-out | (no VO) | on phrase: 'Everything comes back' (45.46) |
| 21 | 45.92 | 48.25 | 2.33 | WS | WIDE | Body jolts (fast motion), slumps onto desk, lifts head | static | comes back at once. Command stopped. | end of transition |
| 22 | 48.25 | 49.50 | 1.25 | CU | UI | 'Command stopped. Out of credits.'; 'Add credits' pops in ~48.9 | static | Out of credits. Thank | on phrase: 'Out of credits' (48.32, +0.07s); 'Command stopped' was heard 1s earlier over #21 |
| 23 | 49.50 | 50.42 | 0.92 | CU | CHAR | Exhale of relief, eyes closed→open | static | God you | on phrase: 'Thank God' |
| 24 | 50.42 | 51.92 | 1.50 | CU | UI | Cursor drifts toward 'Add credits' while VO says 'you should stop here' | static | should stop here. | on contradiction (ironic) |
| 25 | 51.92 | 54.83 | 2.92 | CU | UI | Tighter: clicks Add credits → 'Credits added' → types 'I need more control' | push | You ask for more control. It | on action (click), before 'You ask' |
| 26 | 54.83 | 61.12 | 6.29 | UI | UI | 'Time control': TIME dial + 'Exclude user' checkbox; pans to checkbox, ticks it at 58.0; pans back; nudges dial | pan R then L | gives you a dial and one checkbox exclude user. You turn the dial a little slowly. | on sentence: 'It gives you a dial' |
| 27 | 61.12 | 63.33 | 2.21 | CU | CHAR | 3/4 CU, head turns up, eyes search the room (sensing light) | slight arc | The light goes a shade redder. That's | on sentence: 'The light goes…' |
| 28 | 63.33 | 64.38 | 1.04 | MS | WIDE | At desk by window, looks up and around | static | all. You pick | on 'That's all.' |
| 29 | 64.38 | 65.79 | 1.42 | ECU | OBJ | Mug on desk; hand grabs and lifts it out (65.0–65.5) | static | up your mug. It's heavier | on sentence: 'You pick up your mug' |
| 30 | 65.79 | 67.08 | 1.29 | MCU | CHAR | Holds mug in both hands, weighing it | static | than before. You | on word: 'heavier' |
| 31 | 67.08 | 68.67 | 1.58 | MS | CHAR | Profile, arm out holding mug over bed | static | hold it out over the bed and | on word: 'hold' |
| 32 | 68.67 | 70.25 | 1.58 | ECU | OBJ | Hand opens (69.6), mug drops | static | you let go. | on phrase: 'and you let go' |
| 33 | 70.25 | 72.79 | 2.54 | MCU | OBJ | Mug sinks slowly in front of torso (slow motion) | static/slight tilt | It falls slowly like it's sinking through honey. | on sentence: 'It falls slowly' |
| 34 | 72.79 | 74.75 | 1.96 | CU | CHAR | Low angle, mouth opens in awe, then smile; mug foreground | static | This is crazy. | on sentence: 'This is crazy' |
| 35 | 74.75 | 76.58 | 1.83 | ECU | OBJ | Mug lands softly on blanket, no bounce | static | It works. It really works. | on sentence: 'It works' |
| 36 | 76.58 | 77.38 | 0.79 | UI | UI | Time control panel, cursor on dial | static | So | on sentence end: 'It really works.' |
| 37 | 77.38 | 79.83 | 2.46 | CU | UI | Punch-in: dial turned toward 'slow', arc fills | static | you turn the dial a bit more. The room | axial punch-in on 'the dial a bit more' |
| 38 | 79.83 | 82.00 | 2.17 | WS | WIDE | At desk; room darkens and reddens in-shot | static | goes darker red and silent. | on phrase: 'The room goes darker red' |
| 39 | 82.00 | 83.83 | 1.83 | CU | CHAR | Red-orange face, bokeh window, eyes on something off-screen | static | A fly is hanging | on silence after 'silent.' |
| 40 | 83.83 | 84.96 | 1.12 | MS | OBJ | Fly frozen mid-air, his blurred face behind, Arduino foreground | static | over your desk. | on noun: 'fly' (0.8s late) |
| 41 | 84.96 | 86.50 | 1.54 | ECU | OBJ | Macro fly, wings barely moving | static | Its wings barely moving. | on sentence: 'Its wings' |
| 42 | 86.50 | 88.88 | 2.38 | WS | WIDE | Side: stands up, rises off the floor (feet leave ~88.7) | static | You stand up. You drift up. | on sentence: 'You stand up' |
| 43 | 88.88 | 89.62 | 0.75 | ECU | OBJ | Shoes floating up above the floorboards | static | Gravity has | on action (feet leave floor), 0.5s before 'Gravity' |
| 44 | 89.62 | 92.12 | 2.50 | WS | WIDE | Room: he floats up to the ceiling; chair rolls back below | static (locked) | no time to catch up. Below | mid-sentence ('Gravity has ‖ no time'), on action (rise) |
| 45 | 92.12 | 95.96 | 3.83 | ECU | CHAR | Upside-down face against ceiling, eye looks down | static | you, your chair is still rolling back. It should have stopped by now. | on phrase: 'your chair' |
| 46 | 95.96 | 98.71 | 2.75 | MS | OBJ | Chair rolls slowly to the wall | slight track | It rolls across the room into the wall. | on sentence: 'It rolls across' |
| 47 | 98.71 | 101.46 | 2.75 | MS | OBJ | Chair meets wall; wall cracks and bursts in slow motion | static | And the wall starts to break like it was hit by a car. | on sentence: 'And the wall…' (cracks lead VO by 1s) |
| 48 | 101.46 | 102.29 | 0.83 | ECU | CHAR | Upside-down face (reaction) | static | You pushed | on sentence: 'You pushed it' |
| 49 | 102.29 | 104.58 | 2.29 | MS | OBJ | Low: chair seat, his body rising behind (flashback of standing up) | slight track | it when you stood up. To you a little | on phrase: 'when you stood up' |
| 50 | 104.58 | 108.29 | 3.71 | WS | OBJ | Wall explodes, chair blasts through, debris shafts, slow motion | static | push. To the room a thousand kilometers an hour. Through | on word: 'push.' (104.74): the little push becomes an explosion |
| 51 | 108.29 | 110.88 | 2.58 | CU | OBJ | Wall crack opens; Megan revealed eating a sandwich (109.4) | slow push | the cracks you see the kitchen and | on sentence: 'Through the cracks' (+0.01s) |
| 52 | 110.88 | 114.92 | 4.04 | WS | WIDE | Kitchen: chair bursts through wall; truck right to Megan seated at table | truck R | Megan. She's standing right where it's going. | on word: 'Megan' (picture first) |
| 53 | 114.92 | 116.96 | 2.04 | ECU | CHAR | Upside-down face, realisation; blinks | static | You realize you don't have time to | on sentence: 'You realize' |
| 54 | 116.96 | 117.92 | 0.96 | WS | WIDE | On ceiling, curls up to push | static | reach her. | on word: 'her.' (end of sentence) |
| 55 | 117.92 | 120.54 | 2.62 | MS | CHAR | Low: legs push off ceiling, ceiling cracks and breaks | static | You push yourself off the ceiling. It breaks under | on sentence: 'You push yourself' |
| 56 | 120.54 | 123.29 | 2.75 | WS | WIDE | Dives toward the desk, arm outstretched, debris falling | static | your legs. You reach for the mouse. | on sentence end 'legs.' |
| 57 | 123.29 | 125.71 | 2.42 | ECU | OBJ | Hand reaches and grips mouse, 'Fable 9 ↑' send button behind; fades to black 125.4–125.7 | static | (no VO) | on silence after 'mouse.' (VO ends 122.5) |
| 58 | 125.71 | 128.94 | 3.23 | TITLE | TITLE | Black → 'FABLE 9 / EPISODE 1 / ELIOT ROOM' fades in 126.0–127.0 on dark red cracked texture; hold | static | (no VO) | dip to black |

---

## 2. Rhythm and sync findings

### 2.1 Overall numbers (OBSERVED)

- **56 picture shots in 125.7 s of picture. ASL 2.24 s, median 2.08 s.** Durations: 9 shots under 1 s, 19 at 1–2 s, 21 at 2–3 s, 9 at 3 s or more. The longest shot is 7.0 s and the shortest is 0.17 s.
- The pace is **steady, not frantic**. The first half has an ASL of 2.33 s and the second half 2.14 s. It never runs a burst of sub-0.5 s cuts. Every shot under 1 s is a functional beat: a reaction, an action exit, a lift-off, or "So" before a UI punch-in.
- **VO density** is 2.4–3.3 words/s in every act. The narrator never stops for long until 122.5 s. The pauses that do exist (1.2–1.6 s at 32.6–34.3, 51.2–52.8 and 81.7–82.9) are where reaction shots go.

![Shot durations](assets/05_edit/shot_duration_chart.png)

### 2.2 ASL per act (OBSERVED; act labels are mine)

| Act | Time | Shots | ASL | Median | Longest | What happens |
|---|---|---|---|---|---|---|
| A1 Ask | 0.0–26.0 | 11 | 2.36 s | 2.12 s | #6 UI 7.0 s | picks Fable 9, types "stop time", gets the shopping list and code, builds it |
| A2 Run + freeze | 26.0–48.3 | 10 | 2.23 s | **1.56 s** | #18 WS 6.1 s, #19 ECU 5.3 s | clicks Start, water boils, red freeze, snap back |
| A3 Credits | 48.3–61.1 | 5 | 2.58 s | 1.50 s | #26 UI 6.3 s | out of credits, adds credits, gets the dial and "exclude user" |
| A4 Experiments | 61.1–86.5 | 15 | **1.69 s** | 1.58 s | #33 2.5 s | the light reddens, the mug falls slowly, the fly hangs |
| A5 Escalation | 86.5–123.3 | 15 | 2.45 s | 2.58 s | #52 WS 4.0 s | floats, chair, wall, Megan, pushes off the ceiling, reaches for the mouse |
| Tag | 123.3–128.9 | 2 | 2.82 s | — | title 3.2 s | silent mouse grab, title card |

### 2.3 Where it holds long, and why (OBSERVED shape, INFERRED reason)

1. **UI explanation shots hold long, but the content changes inside them every 1–1.5 s.** In #6 (7.0 s): "Thinking 18:48" (9.4), "You will need:", then Arduino (11.25), 2 wires (12.25), glass (13.25), a scroll (13.5–14.5), and code (15.0). That is about one state change every 1.1 s. In #26 (6.3 s): a pan to the checkbox (56), the tick (58.0), a pan back (58.5), and the dial nudge (60.5). *Rule: a long hold is acceptable only if something new appears on screen at least every ~1.5 s.*
2. **The time-stop is the longest stretch of picture in the reel: #18 + #19 = 11.4 s in two shots.** Once time stops, the edit stops too. The wide is locked off, and the only motion is the grade ramp (36.6→40.0) and a near-still eye. Right after comes the **fastest moment in the reel**: a 10-frame crash zoom-out plus a fast-motion body jolt (#20–21). The long hold makes the snap-back hit. (INFERRED)
3. **A4 is the fastest act (1.69 s)** because it is a montage of experiments. Each shot carries one physical beat: grab, weigh, hold out, release, sink, land, react.
4. **A5 slows back to 2.45 s** because the spectacle runs in slow motion (chair roll, wall burst, kitchen reveal at 2.7–4.0 s). Each slow-motion beat is followed by the same **upside-down face reaction** shot, used three times (#45 at 92.1, #48 at 101.5, #53 at 114.9). That repeated shot works as a visual chorus and also saves generations. (INFERRED on the motive)

### 2.4 Cut-to-VO sync (OBSERVED, with honest baselines)

I compared the 55 cuts that fall during narration with the Whisper word onsets. For each metric I also measured a **random-cut baseline** (20,000 random times over the same span), because the VO is dense and almost any time is close to some word.

| Metric | Reel | Random baseline | Verdict |
|---|---|---|---|
| Cut within ±0.2 s of **any** word onset | 44/55 (80%) | 77% | Meaningless. With dense VO, every cut is near a word. |
| Cut within ±0.2 s of a **sentence start** | 21/55 (38%) | 19% | **2× chance.** It cuts on the first word of a sentence. |
| Signed offset, cut minus sentence start (cuts within ±0.35 s, n=29) | median **+0.01 s**, mean 0.00 s | — | When it cuts on a sentence, it cuts **on the onset**, not before or after. |
| Cut on a sentence start (±0.35 s) **or** inside a VO pause | 35/55 (64%) | 48% | Clear but moderate bias. The rest cut mid-sentence on an action or a noun. |

Cut motivations, from my hand annotation of all 58 rows: sentence onset 21, phrase onset 10, noun/keyword 7, physical action 7, pause or sentence end 5, reaction 3, axial emphasis 2, other 3 (cold open, an ironic contradiction, the dip to the title).

**The tightest sync is inside the UI shots, not at the cuts (OBSERVED):**

| VO word (onset) | Picture event | Offset (picture minus VO) |
|---|---|---|
| "Fable 9" (0.38/0.66) | cut to "Fable 9 New" picker | ≈0 |
| "Arduino" (11.30) | Arduino list item fades in (11.25) | −0.05 |
| "wires" (12.32) | wires item fades in (12.25) | −0.07 |
| "glass" (13.26) | glass item fades in (13.25) | −0.01 |
| "code" (15.24) | code appears (15.0) | −0.24 |
| "Everything comes back" (45.46) | crash zoom and grade snap (45.50) | +0.04 |
| "Out of credits" (48.32) | cut to the out-of-credits UI (48.25) | −0.07 |
| "exclude user" (57.08–57.90) | box ticked (58.0) | +0.1 after the phrase |

At that precision the UI must have been **animated in post to the VO track** (INFERRED: the UI text is crisp and stays identical across shots, which AI video rarely manages, so it is probably composited onto the monitor).

### 2.5 Literal illustration: before, on, or after the VO? (OBSERVED timings)

There are three distinct behaviours:

- **Nouns and UI items are on the word** (±0.1 s): "Fable 9", the shopping list, "dial", "heavier" (#30 cut at 65.79 vs 65.70), and "hold" (#31).
- **Physical actions trail the VO by 0.4–1.8 s.** The narrator announces and the picture pays off. "You type" 4.02 → text "stop tim" 5.82 (+0.6 vs "stop"); "click it" 29.12 → click 30.9 (+1.8); "pick up your mug" 64.36 → grab 65.3 (+0.9); "let go" 69.2 → fingers open 69.6 (+0.4); "drift up" 88.0 → feet leave the floor 88.7 (+0.7); "fly" 83.0 → fly on screen 83.83 (+0.8); "reach for the mouse" 121.84 → hand on the mouse 124.2 (+2.4).
- **Spectacle reveals come before the VO** so the image surprises first and the narrator explains: the spark and boil at 31.0 vs "boils" 32.12 (−1.1); the wall cracking at 98.8 vs "break" 99.94 (−1.1); Megan visible at 109.4 vs "Megan" 111.18 (−1.8).

### 2.6 Where picture and VO diverge on purpose (OBSERVED; intent INFERRED)

1. **50.4–51.9 (#24): VO "Thank God… you should stop here."** The cursor drifts to "Add credits" anyway. This is the reel's central irony: the picture shows what the character actually does.
2. **34.1–40.2 (#18): VO "You turn to the glass. Your face goes heavy."** The picture is a static wide in which he does *not* visibly turn. The stillness stands in for "you can't move", and the grade does the work ("Everything turns red and very dark" spans the 36.6–40.0 ramp).
3. **45.9–48.3 (#21): VO "Command stopped."** The picture stays on his slumped body, and the UI arrives a second later on "Out of credits". The human consequence comes before the information.
4. **122.5–125.7 (#57): the VO has ended**, and the picture keeps going for 3.2 s with no narration. Hand to mouse, no click, dip to black. The payoff is withheld.
5. **Not intentional (flag): 110.9–114.9 (#52), VO "She's standing right where it's going."** Megan is **seated** eating a sandwich in both #51 and #52. This is a script/generation mismatch. One exported comment ("she only had a sandwich") shows that viewers notice details like this.

### 2.7 Shot-type ratios and UI staging (OBSERVED)

| Type | Shots | % of shots | Screen time | % of time | ASL |
|---|---|---|---|---|---|
| UI insert | 12 | 21% | 33.6 s | 26% | 2.80 s |
| Character (face/body) | 17 | 29% | 33.5 s | 26% | 1.97 s |
| Object macro/insert | 17 | 29% | 33.4 s | 26% | 1.96 s |
| Wide/room | 10 | 17% | 24.9 s | 19% | 2.49 s |
| Transition + title | 2 | 3% | 3.6 s | 3% | — |

Sizes: 14 ECU, 16 CU, 4 MCU, 7 MS, 10 WS, 5 full-screen UI. **Close-ups dominate (30 of 56 picture shots are CU or ECU).** That suits miniatures, where texture sells the material.

**UI is front-loaded.** 10 of the 12 UI shots are in the first 61 s. After that the UI returns only once (#36–37, turning the dial further). Once the premise is set, the story moves into the physical world.

**How the UI inserts are staged:**
- The monitor **bezel is always visible** (a dark frame at the bottom or left, plus the desk). The UI is a physical object in the miniature room, never a clean screen recording. That is the main reason it does not read as a screen-capture ad.
- There is a **typing animation** with a blinking caret in #4 ("i want to stop time. make it."), #8 ("yes"), and #25 ("I need more control"). The text is lowercase and casual, like a real user.
- **The cursor is always in shot and moves with intent:** it selects the model, clicks Start, Add credits, the checkbox, and the dial. Every click has a visible hover approach of 0.3–0.6 s before the press.
- The camera moves on the screen as if filming a real monitor: a slow push (#2, #14), a scroll/pan to follow content (#6, #8), a pan right then left between two controls (#26), and an **axial punch-in** for emphasis (#36→#37, wide panel → tight dial).
- "Thinking 06:43" → "Thinking 18:48" acts as an on-screen timer that tells you time has passed (the VO says "about 20 minutes").
- There is no zoom-punch on text, no highlighting, and no arrows or callouts. The UI design itself (a warm cream palette with an orange accent) carries the hierarchy.

### 2.8 Transitions, grade, speed and shake (OBSERVED)

- **Hard cuts: 53 of 57 boundaries.** The other 4 are a 2-frame morph inside the Arduino lift (23.25–23.33), the in and out of one crash zoom/morph transition (45.50–45.92), and one dip to black before the title (125.4–126.0). There are **no cross-dissolves, whip-pan presets, zoom transitions, glitches, or light leaks.**
- **The grade is a story variable, measured as the red/green ratio of the frame mean** (bottom panel of the chart):
  - Act 1 baseline character shots: R/G ≈ 1.35–1.45. UI shots stay neutral (≈1.2) throughout and never get the red grade.
  - **First red: an in-shot ramp** inside the static wide #18, starting at 36.6 s (on "You can't move") and reaching full black at 40.0 s, followed by a hard cut to the red eye (R/G ≈ 4.9). **Snap back in 10 frames** at 45.5.
  - **Permanent stepwise warm-up** after each dial turn: about 1.45→1.6 after the first turn (61 s; "a shade redder"), then 1.8→2.6 after the second (from 79.8 s; "darker red and silent"). It stays at about 2.1–2.6 to the end. The title card is the deepest red (R/G ≈ 4.3).
- **Speed changes are diegetic, not decorative.** Slow motion only happens to the world under time-stop: the mug sinking (#33–35), the fly (#41), the chair roll (#46), the wall burst (#47, #50, #52) and the ceiling (#55). Fast motion happens only to the man as he moves "normally" relative to slowed time: the board yanked out (#10, ≈0.5 s), and the jolt after the snap-back (#21, 45.9–46.3).
- **No camera shake on impacts.** Per-frame phase-correlation jitter is 0.0 px on the wall-break (#47, #50) and ceiling-break (#55) shots. Impacts are sold by debris, dust shafts and slow motion. There is no handheld drift anywhere: about two thirds of the shots are locked off or on a slow push, and lateral moves are limited to the UI scrolls/pans and three tracking shots (#9 tilt, #49, #52 truck).
- **Frame rate:** 24 fps constant, with no frame-doubling pattern (even/odd frame differences are balanced). The "stop-motion" feel comes from the materials (plasticine skin, felt, wood grain), **not** from animating on twos.
- **Audio, for the sound designer** (OBSERVED from RMS): the VO is dry and upfront. The bed between phrases sits at −30 to −37 dBFS, so it is very quiet. After the VO ends, a tail at −20 to −25 dB plays under the mouse shot and fades to −37 dB across the title. Integrated loudness is −14.1 LUFS with an LRA of 5.3 LU (from the evidence README).

### 2.9 Opening 3 s and last 5 s, frame by frame (OBSERVED, 0.25 s steps)

**0.00–3.00**
| t | Frame |
|---|---|
| 0.00 | WS from behind, 3/4: man typing at the desk, red mug, window. **His head is cut by the right edge, and the camera drifts so it enters frame by 0.25.** The shot starts mid-move. VO "Claude" starts on frame 0, with no silent lead-in. |
| 0.25–0.50 | Same drift, typing. VO "Fable". |
| 0.625 | **Hard cut on "9"** to the model picker: "Fable 9 [New]" over "Fable 8 ✓"; the cursor sits on Fable 8. |
| 0.75–1.00 | The cursor travels up. VO "just came out". |
| 1.25–1.50 | Hover highlight on Fable 9, then the click. |
| 1.75–2.25 | The menu closes and the selector reads "Fable 9 ⌄"; slow push/tilt. |
| 2.29 | **Cut on "So"** to a profile MCU at the monitor. |
| 2.50–3.00 | Profile hold, faint smile. VO "you decide to challenge it". |

Three shots and one completed UI action (choosing the new model) happen in 2.3 s. The hook is the familiar UI plus the "New" badge, shown on the exact word, and it lands in **0.625 s**.

**123.94–128.94**
| t | Frame |
|---|---|
| 123.94–124.44 | ECU: his hand comes in flat from the right toward a black mouse; behind it the monitor shows the "Fable 9 ⌄ ↑" send button. No VO. |
| 124.69–125.19 | The fingers close on the mouse. **No click is shown.** |
| 125.44 | The image starts to darken. |
| 125.69–125.94 | Full black (≈8 frames of fade, then ≈7 frames of black). |
| 126.19–126.69 | "FABLE 9" fades in, then "EPISODE 1", over a dark-red texture with a diagonal **crack** (it echoes the wall and ceiling cracks). |
| 127.44 | "ELIOT ROOM" credit appears at the bottom (y ≈ 93%: inside the IG caption zone, so it is a signature, not information). |
| 127.69–128.94 | Full hold of ≈1.5–2 s. The audio fades out. |

**Loop/rewatch design.** It is **not a seamless loop** (the title card sits between the end and the restart). It is a **soft seam**: the reel ends with a hand on the mouse at the same desk and monitor where it restarts (0.00 shows the man at that desk with his hand at the keyboard and mouse), and the restart VO "Fable 9 just came out" follows naturally. The real rewatch and follow driver is the **unresolved cliffhanger**: does he stop it, and what happens to Megan? The title card says "Episode 1", which promises more. (INFERRED)

---

## 3. Editing rules (derived from the reel)

Each rule names the shots it comes from. Numbers are targets for our series, not laws.

1. **Start on frame 0 with VO and motion.** No logo, no black, no establishing hold. The first cut lands on the first key noun within 0.7 s (#1→#2 at 0.625 on "9").
2. **Show the premise in the UI in the first 2.5 s.** One recognisable interface action (choose, type, send) completes before the first character shot ends. Our UI must be our own invented product, not a real brand's.
3. **Cut on the first word of a sentence, exactly on its onset (±0.1 s).** Aim for 35–45% of cuts on sentence or phrase starts, and the rest on actions or nouns. Never land on the second syllable of a word.
4. **Cut on the noun when the noun is new information** (Arduino #9, fly #40, Megan #52, dial #26). The object should appear within ±0.1 s of its noun for UI and list items, and within 0.8 s for physical objects.
5. **For physical actions, let the VO lead and the picture follow by 0.4–1 s.** The narrator says "you let go", and the fingers open 0.4 s later. Never show the action *before* the narrator says it, unless it is a spectacle reveal (rule 6).
6. **Spectacle and danger reveals go 1–2 s before the VO names them** (boil, wall break, Megan). The viewer gasps first and the narrator confirms.
7. **Hold UI shots until the last on-screen change has been readable for 0.6–1.1 s, then cut.** Measured: #4 +1.1 s after the text completes, #12 +1.0, #22 +0.6, #26 +0.6. A UI shot longer than 3 s needs a new state every ≤1.5 s (an item, a scroll, a click, a pan).
8. **Animate the UI to the VO, not the other way round.** List items, button pops and checkbox ticks are keyframed to word onsets in the edit (#6, #22, #26).
9. **Every UI shot shows the physical monitor**: bezel, desk, some depth of field. Put a cursor in shot with a 0.3–0.6 s hover approach before every click. Lowercase, casual user typing with a caret.
10. **Put a reaction close-up after every machine output or spectacle beat** (#7 after the code, #13 after Start appears, #17 after the boil, #23 after "out of credits", #45/#48/#53 after each chair beat). Reactions are 0.9–2.4 s. Use the VO gaps of about 1 s for them.
11. **Go to ECU when the narrator describes an internal sensation or a perception** ("thoughts slowing down" → red eye ECU #19; "realize" → face ECU #53; "heavier" → hands on the mug). Go WIDE when the narrator describes a state of the whole world ("can't move" #18, "darker red and silent" #38, "drift up" #44).
12. **When time stops, stop cutting.** A big state change gets the longest holds in the episode (6 s and 5 s), with only the grade moving. Then release it with the fastest moment in the episode (a ≤0.5 s snap).
13. **The grade is a plot variable.** Change it only when the story says so ("turns red", "a shade redder", "darker red"). Do it inside a held shot as a 2–4 s ramp, or as a hard cut from black. Keep UI inserts out of the story grade, so the screen stays the neutral reference.
14. **Speed ramps must be motivated by story physics.** Use slow motion for the world when time is slowed and fast motion for the hero when he is out of sync. Never use a ramp as a style transition.
15. **No camera shake on impacts.** Sell impact with debris, dust and slow motion on a locked-off camera. The miniature look depends on stable, tripod-feeling cameras.
16. **Re-use one strong reaction shot as a chorus** (the upside-down face 3×) rather than generating a new, slightly different face each time. It reads as intentional, and it is consistent.
17. **Close-up-heavy coverage:** about 55% CU/ECU, 30% MS/MCU, 15–20% WS. Use WS for geography resets at act starts and for full-body physics.
18. **Pace by act, not by a global clock.** Setup ASL ~2.3 s; the experiment montage is the fastest act (~1.7 s); spectacle with slow motion slows back down (~2.5 s). Never go under 0.5 s unless it is an action exit or a punch-in.
19. **Hard cuts only.** Use one dip to black before the title and, at most, one designed transition per episode (the crash zoom-out), and give it a story reason ("everything comes back at once").
20. **Withhold the final action.** Stop the VO 2–3 s before the end, let the picture run silent into the decisive gesture, and cut to black before the result.
21. **Title card last, not first:** a 0.3 s dip to black, 0.3 s of black, a 1 s fade-in, then a 1.5–2 s legible hold (≈3.2 s total). Use the episode's visual motif (here, the crack).
22. **Let the picture contradict the VO once per episode for irony** ("you should stop here" over the cursor heading to "Add credits").

---

## 4. Episode edit template

### 4.1 Timeline skeleton (target 120–130 s, 24 fps)

| Section | Time (s) | % of runtime | Shots | Target ASL | Shot mix | Must contain |
|---|---|---|---|---|---|---|
| Cold open + ask | 0–26 | 20% | 10–12 | 2.3 s | ~45% UI, then CHAR/OBJ | VO on frame 0; first cut ≤0.7 s on the key noun; the request typed in the UI; one "waiting" beat; the machine's answer as a list keyed to VO words; one physical build insert |
| First run + state change | 26–48 | 17% | 9–11 | 2.2 s (median 1.6) | UI → OBJ → CHAR → WIDE | the click (cursor approach); a spectacle macro shown *before* the VO; a reaction CU; **grade shift #1: an in-shot 2–4 s ramp in a static wide, then a cut from black to an ECU**; long holds (5–6 s); a ≤0.5 s snap-back |
| Complication | 48–61 | 10% | 4–6 | 2.5 s | UI-heavy | the system's limit (credits/error); a relief reaction; the ironic VO/picture contradiction; the new control (one long UI shot with a change every ≤1.5 s) |
| Experiments | 61–86 | 20% | 14–16 | **1.7 s** | CHAR/OBJ alternating, 1 UI | **grade step #2** (permanent); a 6–8 shot physical-comedy chain, one action per shot; slow motion on the object; **grade step #3** |
| Escalation | 86–123 | 29% | 14–16 | 2.5 s | OBJ + WIDE spectacle, repeated reaction chorus | slow-motion destruction (static camera, no shake); 3× the same reaction ECU; the danger to another person revealed *before* the VO; VO ends at ~122 s |
| Tag | 123–129 | 4–5% | 2 | — | ECU + title | 2–3 s silent decisive gesture, no payoff; dip to black 0.3 s; title fade-in 1 s; hold 1.5–2 s |

**Totals to hit:** 52–60 shots. Insert ratio about **UI 20% / CHAR 30% / OBJ 30% / WIDE 17%** of shots. UI ≤25% of screen time and front-loaded (≥80% of UI shots in the first half). At most 1 designed transition and 1 dip to black. Grade shift #1 at **~28% of runtime**, snap back at **~35%**, then permanent steps at **~47% and ~62%**.

### 4.2 Pre-edit prep (all NLEs)

1. **Lock the VO first.** Record or generate it, cut the breaths, and leave the natural ~1 s pauses after spectacle lines (they are where the reaction shots go). Export a word-timestamped transcript (Whisper or the NLE's own) and drop **markers on every sentence start and every key noun**.
2. **Generate or shoot at 24 fps.** Conform every clip to 24 fps *before* editing. If a generator outputs 30/25/16 fps, re-time it (optical flow or frame blending) and check for judder, or regenerate. Never mix cadences in the timeline.
3. **Trim every AI clip to its clean window** before it touches the timeline: drop the first ~0.3 s (warm-up) and everything after the point where faces, hands or text start to drift (often after 3–4 s). Keep a "clean in/out" note per clip.
4. **Build the UI as motion graphics, not AI video.** Design the screens in Figma or After Effects, animate the typing, list items, clicks and pans in AE/Fusion/CapCut keyframes, then composite them onto a clean shot of the monitor (corner-pin or planar track; add a slight screen glow and bezel shadow).

### 4.3 CapCut (desktop) step by step

1. **New project → set the ratio to 9:16 and the resolution to 1080×1920 in Project settings, frame rate 24 fps.** Turn off "Auto-adjust" or "Match first clip" if offered, so a 30 fps clip cannot change the project rate.
2. Import the VO onto the main audio track. Use **Captions → Auto captions only to get the word timing**, then add **markers** at each sentence start and key noun. **Delete the caption layer afterwards** (see 4.6).
3. Lay the picture on the main video track in story order, cutting at the markers (rules 3–6). Use **Split (Ctrl+B)** at the playhead and snap to markers.
4. UI shots: put the screen-composite clip or animated PNG sequence on an overlay track. Keyframe list items to appear on their word markers (Opacity 0→100 over 4–6 frames, Position up 10–20 px). Cursor: a cursor PNG with position keyframes and an ease-in/out approach 0.3–0.6 s before each click.
5. **Grade.** Apply a base LUT/Adjust to all non-UI clips. For the time-stop: add an **Adjustment layer** over the static wide and keyframe Temperature/Tint toward red and Exposure down to −100% over 2–4 s. Then the cut from black to the red ECU with the same adjustment held. For permanent steps, put a separate adjustment layer from the dial turn to the end and raise its intensity at each step. **Leave the UI clips outside these adjustment layers.**
6. Slow motion: **Speed → Curve** for ramps is fine, but prefer generating the slow motion. If you slow down in CapCut, use **Smooth slow-mo (optical flow)** and check every frame for warping.
7. Ending: keyframe Opacity to 0 over 8 frames at the end of the last shot, leave 7 frames of black, then the title text (your series font) with Opacity 0→100 over 24 frames and a ≥36-frame hold.
8. **Safe zones:** turn on CapCut's TikTok/IG safe-zone guides if your version has them; otherwise import a 1080×1920 PNG overlay (see 4.5) on the top track and delete it before export.
9. **Export:** 1080×1920, 24 fps, H.264 (or HEVC if your IG/TikTok upload path accepts it without re-encoding artefacts), bitrate "Higher" / ~15–20 Mbps, AAC 48 kHz. Check that the exported file reads 24 fps in MediaInfo/ffprobe.

### 4.4 DaVinci Resolve / Premiere Pro step by step

**Project settings**
- Resolve: File → Project Settings → Master Settings: **Timeline resolution 1080×1920 (custom, vertical), Timeline frame rate 24** (set it *before* importing; it cannot change after media is added). Playback frame rate 24. "Mismatched resolution: scale entire image to fit". Color science DaVinci YRGB; timeline colour space Rec.709 Gamma 2.4.
- Premiere: New Sequence → Settings: **Editing Mode Custom, Timebase 24.00 fps, Frame size 1080 h × 1920 v, square pixels, Progressive.** Right-click any clip that is not 24 fps → Modify → Interpret Footage only if it is meant to be retimed; otherwise use Time Interpolation → Optical Flow and inspect the result.

**Edit**
1. VO on A1. Run **Resolve Studio: Timeline → Create Subtitles from Audio** or **Premiere: Text panel → Transcribe sequence** to get word timing. Add markers (M) at sentence starts and key nouns, then **disable or delete the subtitle track** (it is a timing tool here, not an output).
2. V1 = picture, V2 = UI composites, V3 = title. Cut with Blade (B / C) on markers. Use the shot-list rules for duration checks (ASL per act: put a marker at each act start and count clips).
3. UI animation: build it in Fusion (Resolve) or After Effects (Premiere, via Dynamic Link). Key each list item and click on the word markers. Corner-pin onto the monitor with a Planar Tracker (Resolve) or Mocha (AE).
4. **Grade (Resolve Color page / Premiere Lumetri):** a shared "Base" grade via a Group pre-clip (Resolve) or an adjustment layer (Premiere) on all non-UI clips. Time-stop: on the static wide, keyframe Gain/Offset toward red and Lift/Gain down to black over 2–4 s. The red ECU gets the same look held. **Stepwise warm-ups**: a second adjustment layer from the first dial turn to the end with a keyframed intensity step at each story beat. UI clips go on a track the adjustment layers do not cover.
5. Slow motion: Retime Controls (Resolve, Ctrl+R) or Speed/Duration with Optical Flow (Premiere), only if the generator could not produce it. Scrub every frame.
6. Ending: Dip to Black (8 frames in, 7 frames held), title with a 24-frame Opacity fade, hold ≥36 frames.
7. **Safe-zone guide:** import a 1080×1920 PNG (4.5) on the top track, set to 30–50% opacity, and disable it before rendering. In Premiere you can also use View → Safe Margins with custom guides via Guide Layouts.

**Export**
- Resolve Deliver: Custom, **MP4, H.264, 1080×1920, 24 fps**, Quality "Restrict to 20,000 Kb/s" (or 16,000–20,000), Encoding profile High, keyframes "Automatic", **Audio AAC 48 kHz, 320 kb/s**.
- Premiere Export: H.264, Match Source off, **1080×1920, 24 fps, VBR 2-pass, target 16 Mbps, max 20 Mbps**, Profile High, Level 4.2, AAC 48 kHz 320 kb/s.
- **Loudness:** the reference measures **−14.1 LUFS integrated, LRA 5.3 LU**. Master to −14 LUFS integrated, true peak ≤ −1 dBTP (Resolve Fairlight Loudness meter / Premiere Loudness Radar or Essential Sound).

### 4.5 Safe zones for IG Reels / TikTok overlays (ESTIMATE: the platforms move their UI; re-check on a phone before each season)

On a 1080×1920 frame, keep **story-critical content** (faces, UI text, the key object) inside a box of roughly:
- **Top:** keep clear the first ~220–250 px (status bar and header).
- **Bottom:** keep clear the last ~420–480 px (username, caption, audio ticker; TikTok's caption block is the taller one).
- **Right:** keep clear the last ~120–150 px (like/comment/share/remix column), from about y 700 to 1650.
- **Left:** ~60 px margin.

The reference respects this by design (OBSERVED). The chat UI's key text sits in the middle third. The model selector at the start sits slightly right of centre, around 40–60% height. "FABLE 9" on the title card is at ~47% height. Only the "ELIOT ROOM" signature is in the bottom zone (≈93%), where it can be covered without loss. **Make our own 1080×1920 guide PNG** with these bands at 30% opacity, and keep it in the project template.

### 4.6 Caption decision

**OBSERVED:** the reference has **zero burned-in captions** and still reached ~62K likes. Its sound-off fallback is diegetic: the premise reads from the UI alone ("Fable 9 New" → "i want to stop time. make it." → shopping list → "Command stopped. Out of credits." → "Time control / Exclude user"). The title card carries the series name.

**Recommendation (INFERRED, test it):**
1. **Default: no burned-in captions.** Big animated word-by-word captions are one of the clearest "AI content farm" signals in this format, and they would cover the miniature textures that make the piece look crafted.
2. **Turn on platform captions instead.** IG: enable auto-generated captions when uploading (viewers can toggle them). TikTok: auto captions on, or upload a corrected caption file. YouTube Shorts: upload an SRT. This keeps accessibility without burning text into the picture.
3. **Script the UI as a sound-off track.** Each act needs at least one UI text beat that carries the plot without audio. Check by watching the cut muted: if the story does not survive, add a UI beat, not a subtitle.
4. **If testing shows sound-off retention is weak**, A/B one episode with *quiet* subtitles: sentence case, one line, ~44–48 px (at 1080 wide), 70% white with a soft shadow, inside the safe box above the bottom 480 px, cut-synced with no pop animation. Never use karaoke highlighting, emoji or colour per word.

---

## 5. Anti-slop editing checklist

Run this on every rough cut. Each item says what slop looks like, how to detect it, and the fix.

| # | Slop symptom | How to detect | Fix |
|---|---|---|---|
| 1 | **Jump cuts every 0.5 s / metronomic pacing** | Count shots under 1 s: the reference has 9 of 56, each with a job. Plot durations like the chart in §2. | Pace by act (ASL 1.7–2.5 s). Each sub-1 s shot must be an action exit, punch-in or reaction. Give the big state change the longest holds. |
| 2 | **Random B-roll unrelated to the VO** | For each shot, write the VO noun or action it serves. If it serves none, it is filler. | Every shot illustrates the VO noun or action, a reaction to it, or a deliberate contradiction (rule 22). Cut or replace the rest. |
| 3 | **Zoom-punch spam / Ken Burns on everything** | More than 2 digital punch-ins per minute, or every still has a slow zoom. | The reference has 2 axial punch-ins in 129 s (#16→17, #36→37). Use them only for emphasis on a silent beat or a key control. Prefer real (generated) camera moves. |
| 4 | **Meme SFX, whooshes, risers on every cut** | More than one SFX per cut, or SFX not caused by anything on screen. | Dry VO plus a quiet bed (−30 to −37 dB between phrases). SFX only for on-screen causes (boil, wall, ceiling). Silence is a tool (the 3 s silent ending). |
| 5 | **Cutting mid AI-morph artefact** | Step frame by frame ±6 frames around each cut. Look for ghosted geometry (the reference has one: a ghosted chip at 23.29, hidden by fast motion). | Move the cut to before the morph, or bury it in fast motion of ≤2 frames. Never hold on a frame where objects blend. |
| 6 | **Inconsistent frame rates / judder** | Run ffprobe on every clip. Check even/odd frame differences, and watch pans at 100%. | Conform everything to 24 fps before the edit (§4.2). Regenerate rather than heavily retime. Export at a constant 24 fps. |
| 7 | **Holding a shot into the part of the AI clip where it degrades** (faces melt, hands gain fingers, text scrambles, physics drifts) | Watch each clip's tail at 25% speed. Mark where identity, hands or text drift. | Out-point before degradation. The reference keeps character shots at a median ~1.6 s and puts long holds only on very still frames (eye ECU, locked wide) or on composited UI. |
| 8 | **AI-generated UI text** (garbled letters, a layout that changes between shots) | Freeze-frame every UI shot and read every word. | Build the UI as motion graphics and composite it onto the monitor (§4.2). Keep the layout identical across the episode. |
| 9 | **Continuity drift between generations** (the prop changes design, the character's face or outfit shifts, the VO says "standing" but she is seated) | Check adjacent shots of the same prop and person side by side. The reference has two: the Arduino board design changes between #9 and #10, and Megan is seated against a VO that says "standing". | Lock reference images per character and prop. Re-use the best take (the reaction chorus). Rewrite the VO to match the picture when a regeneration is too expensive. |
| 10 | **Grade as decoration** (teal-orange preset, random colour shifts per clip) | Plot R/G per shot as in §2.8. Jumps without a story beat are slop. | One base grade. Change it only on story beats, in-shot or from black. Keep UI neutral. |
| 11 | **Shaky-cam or "impact shake" presets on miniatures** | Look for jitter on impacts. The reference has 0 px. | Lock off. Sell impacts with debris, dust and slow motion. |
| 12 | **Gratuitous speed ramps / velocity edits** | Any ramp that does not correspond to story physics. | Ramps only where the story changes time (rule 14). |
| 13 | **Preset transitions** (whip, glitch, zoom-through, light leak) | More than 1 non-cut transition per episode. | Hard cuts, plus one dip to black before the title and at most one designed transition with a story reason. |
| 14 | **Burned-in karaoke captions and emoji** | Any word-by-word animated text layer. | §4.6: platform captions plus diegetic UI text. |
| 15 | **Hook text overlay / "Wait for it…"** | Any non-diegetic text in the first 3 s. | The reference's hook is a recognisable UI action on the exact word at 0.625 s. Show the premise in-world. |
| 16 | **Every shot a different random angle of the same subject** | Count unique setups per location. | Fewer, repeated setups (the same desk wides recur in #18/#21 and #28/#38, and the same face ECU 3×). Repetition reads as direction. |
| 17 | **Picture always early or always late vs VO** | Spot-check 10 key nouns and actions against word timestamps. | Nouns on the word (±0.1 s), actions after the VO (+0.4–1 s), spectacle before it (−1 to −2 s). |
| 18 | **No ending, just a loop cut, or a long outro** | The ending lacks the 2–3 s withheld-gesture tag, or the title card runs over 4 s. | Silent decisive gesture, dip to black, ≈3.2 s title card with the series motif. |
| 19 | **Cloning the reference's brand UI** | Real product names, logos, or a real company's UI clone. | Invent our own interface and model name. Copy the *staging rules* (bezel, cursor, typing, VO-keyed items), not the brand. |

---

## 6. OBSERVED vs INFERRED summary

**OBSERVED (measured or seen in frames):** 56 picture shots plus 1 transition plus 1 title; ASL 2.24 s; per-act ASL 2.36 / 2.23 / 2.58 / 1.69 / 2.45; the 7.0 s, 6.3 s, 6.1 s and 5.3 s holds and their contents; 53/57 hard cuts; no captions; cut on sentence starts at 2× chance with a +0.01 s median offset; UI list items within 0.07 s of their nouns; actions trailing the VO by 0.4–1.8 s and reveals leading by 1.1–1.8 s; grade R/G values and step timings; slow motion and fast motion placement; 0 px shake on impacts; 24 fps with no on-twos cadence; the dip-to-black and title timings; the Megan "standing" vs seated mismatch; the Arduino design change; the 2-frame morph at 23.25; loudness −14.1 LUFS.

**INFERRED (hypotheses):** the UI is composited motion graphics, not AI video; the long holds are deliberate "time stops, so the edit stops" design; the reaction-shot re-use is partly a cost saving; the soft seam and the cliffhanger drive rewatching; burned-in captions would hurt the crafted feel; safe-zone pixel values (platform UI changes often).
