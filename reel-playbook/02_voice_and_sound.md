# 02: Voice and sound (VO and sound-design lead)

Reference reel: @eliotroom, "Fable 9 just came out! Episode 01" (posted 2026-12-01; 128.94 s; AAC stereo, 44.1 kHz, about 67 kb/s).
Written 2026-12-03. Goal: measure how the reel *sounds*, then write rules that let us make an **original** series at the same level without producing "AI slop".

## How to read this document

- **[OBS]** OBSERVED. Measured from the audio signal or seen in the frames. Numbers and timestamps are seconds into the reel.
- **[INF]** INFERRED. My interpretation, with a confidence level.
- **[RES]** RESEARCHED. Found by web search on 2026-12-03, with a source link. elevenlabs.io would not resolve from this session, so vendor details come from search summaries. **Check the vendor docs before relying on any setting.**

**Limits of the evidence** (they apply throughout):
1. The audio is a single 67 kb/s AAC mix. No stems exist. "Bed" and "VO" were separated with signal tricks: a 3-second temporal-median spectral split, the mid/side channels, and band filters. These are estimates, not clean stems.
2. The music bed holds steady tones at **110 Hz and 220 Hz**, which fall inside the narrator's pitch range. Pitch (F0) figures therefore use only frames where two independent trackers agree (subharmonic summation and pYIN, within 1 semitone). That leaves 2,128 frames, about 21 s of voiced speech.
3. Word timings come from Whisper and give word *starts* only. Pauses are measured two ways. **IOI** is the time from one word start to the next. **VAD silence** is time with no energy in the speech band, at a 10 ms grid. Whisper also mishears at least one line. "And this one might not see" (43.1 s) is almost certainly wrong because that line is deliberately slowed and pitched down (see 1.5).
4. I can't listen. Words like "drone", "whoosh" and "riser" describe a spectral shape, not something heard.

Figures are in `reel-playbook/assets/02_sound/`. Scripts are in `assets/02_sound/scripts/`. Working files are in `/tmp/claude-0/-home-user-Chat-with-yt/a2ad330f-2443-5b7d-8c87-1febc9b4d503/scratchpad/reel/audio/`.

![timeline](assets/02_sound/timeline_overview.png)

---

## 0. The ten facts that matter most

| # | Finding | Tag |
|---|---|---|
| 1 | **The narration starts at 0.00 s.** No intro, sting or logo. The first word is the product name. | OBS |
| 2 | **There is music under every second.** It is an ambient pad on an **A pedal (110 Hz drone)** with slow upper notes from B, C, D, E and F#, roughly A minor/Dorian. silencedetect finds no gap of 0.3 s or longer below −35 dBFS anywhere. | OBS |
| 3 | **The pad is never ducked under the voice.** The 110 Hz line measures −39.7 dB while the narrator speaks and −39.2 dB in pauses. Instead the pad **swells slowly over the whole piece**: the 110 Hz line rises from about −47 dB (0–24 s) to about −31/−35 dB (104–124 s). | OBS |
| 4 | **The time stop (31.1–46.0 s) is one wall of sound.** The sub-bass layer (<100 Hz) jumps by about 18 dB, from about −45 to about −27 dBFS, with warbling sub-bass glides between 40 and 100 Hz. In pauses the level equals the speech level (difference −0.1 dB, against +19 dB in act 1). The layer **cuts off hard at 46.0 s**. | OBS |
| 5 | **The narrator's own voice is slowed and pitched down** on "...your thoughts are slowing down" (42.2–45.2 s). F0 slides from about 130 Hz to about 60–75 Hz, the pad's upper notes drop out, and Whisper garbles the words. | OBS (effect), INF (deliberate tape-slow, high confidence) |
| 6 | **The deflation line is the most exposed moment.** "Command stopped." (−9.1 LUFS momentary, the 2nd-loudest moment) and "Out of credits." (short-term maximum −11.1 LUFS at 48.7 s) land just after the rumble cuts out. The longest real pause in the reel (1.58 s IOI, 51.2→52.8) follows soon after. | OBS |
| 7 | **The pace is fast and even.** 171 WPM overall, but **256 WPM articulation rate** (words per minute of actual speaking). There are 60 sentences, median 6 words. The pause after a sentence has a median of 0.38 s, and the longest stretch of real silence is 0.84 s. | OBS |
| 8 | **The voice is male, baritone, close-miked and dry.** Consensus F0 has a median of 139 Hz (IQR 122–165 Hz). The speech band drops about 23 dB within 100 ms of a phrase ending, so there is no audible reverb tail. No breaths were found in 79 pauses. | OBS |
| 9 | **The "red slow-time" act is *not* filtered.** The voice's high-frequency balance and reverb decay stay unchanged. "Slowness" comes from the growing bed, low-frequency set pieces (wall rumble, sub-bass drop, ceiling) and short **suck-outs** (the mix drops to about −30 dBFS for 0.2–0.4 s just before key action lines). | OBS |
| 10 | **The master is loud and has no headroom.** Integrated −14.1 LUFS, LRA 5.3 LU, sample peak 0.0 dBFS, **true peak +0.09 dBTP**. 63 samples are at −1 dBFS or above, all on voice plosives. That fails our −1 dBTP spec. | OBS |

---

## 1. Measured findings

### 1.1 Global loudness and peaks [OBS]

| Measure | Value | Tool |
|---|---|---|
| Integrated loudness | **−14.1 LUFS** | ffmpeg ebur128 |
| Loudness range (LRA) | 5.3 LU (low −17.5, high −12.2 LUFS) | ebur128 |
| True peak | **+0.09 dBTP** at 3.23 s ("challenge") | ebur128 plus 4× oversampled check |
| Sample peak | 0.00 dBFS (2 samples at or above −0.1 dBFS; 63 at or above −1 dBFS) | numpy |
| RMS (whole) | −17.2 dBFS; RMS trough −64 dB; noise floor −49.6 dB | astats |
| Momentary max | −8.3 LUFS at 76.2 s ("It **really** works") | ebur128 metadata |
| Short-term (3 s) max | −11.1 LUFS at 48.7 s ("Out of credits") | ebur128 metadata |
| Momentary median / p95 | −14.7 / −11.1 LUFS | |
| Stereo | L/R correlation 0.93. Near mono for 0–1 s (side −65 dB). Side level is −38 to −40 dB through 30 s, then **jumps about +10 dB at 31 s** and stays wide. | numpy mid/side |
| Silence | silencedetect at −50, −40 and −35 dB (d = 0.3 s): **none**. At −30 dB: only 128.13–128.94 (the closing fade). At −25 dB: 14 micro-gaps of 0.25–0.53 s. | ffmpeg |

**Seconds where true peak exceeds −1 dBTP:** 0, 3, 6, 7, 13, 18, 21, 22, 37, 38, 45–48, 56, 73, 75, 76, 87, 98. Every top peak falls on a voice consonant ("challenge", "of", "checkbox", "up", "Out", "It"). [INF, high] The voice is the hottest element and the master limiter is set at about 0 dBFS with no true-peak ceiling.

**Loudest momentary moments** (400 ms window) show which words got the most energy. [OBS] "**really**" (−8.3), "**Command stopped**" (−9.1), "Fable **9**" (−9.7), "**No hesitation**" (−9.8), "everything **comes** back" (−9.8), "you **have** an old Arduino" (−10.0), "You **don't believe**" (−10.1), "**two wires**" (−10.2), "to **challenge**" (−10.4), "turns **red**" (−10.9), "**Out of credits**" (−10.9).

**Momentary loudness by 3-second window** [OBS] (mean / max, LUFS): 0–30 s about −15 / −10. Time stop 30–45 s about −14 / −10. Credits 48–51 s about −16 to −19. Mug act 60–69 s about −16 to −19 (the quietest stretch of narration). 75 s −12.4 / **−8.3** (peak). 81–96 s about −17 / −11. Wall 99–107 s about −14. Megan 108–113 s **−19 / −15** (quieter, more intimate). 117–122 s −15. Title 126 s −26 and fading to about −37 dBFS at 128.9 s.

### 1.2 Narration timing [OBS]

351 words in 122.9 s of narration (0.00 → "mouse." at 122.48 s, plus about 0.45 s), followed by about 6 s of no narration (riser plus title card).

**Per act**

| Act (s) | Content | Words | Gross WPM | Articulation WPM (pauses ≥120 ms removed) | Share of time in pauses |
|---|---|---|---|---|---|
| A1 0–31.1 | Prompt → shopping list → build → click | 96 | **185** | **302** | 39% |
| A2 31.1–47.2 | Boil → can't move → red → slowing → snap back | 44 | 164 | 211 | 22%* |
| A3 47.2–52.7 | "Command stopped. Out of credits." | 11 | **120** | 232 | **48%** |
| A4 52.7–79.0 | Dial, checkbox, mug, "it works" | 74 | 169 | 258 | 34% |
| A5 79.0–108.2 | Darker red, fly, float, chair, wall | 86 | 177 | 265 | 33% |
| A6 108.2–126 | Megan, ceiling, mouse | 40 | **135** | **192** | 30% |
| **Whole VO** | | **351** | **171** | **256** | **33%** |

\* In A2 the rumble fills the gaps, so the speech-band detector undercounts pauses there. The IOIs show the pauses are really there.

[INF, high] The speed contour carries the story. Act 1 is a **fast, deadpan setup** at about 300 WPM articulation. The time stop slows to about 210. The deflation is the **sparsest** stretch at 120 WPM gross, with half the time silent. The climax is the **slowest** at 192 articulation. The narrator slows down as the stakes rise. He never speeds up for action.

**Segment WPM** (Whisper segments): 193, 201, 201, **221**, 190, **144** (Yeah right / click / boil), 159, 170, 154, 163, 174, 181, 159, **147** (darker red / fly), 162, 199, **263** (wall breaks like a car), 172, **140** (Megan), 185.

**Sentence shape:** 60 sentences. Mean 5.8 words, median 6, maximum 13. **18 of 60 sentences have 4 words or fewer** ("Make it." "Yeah, right." "No hesitation." "That's all." "It works." "You drift up."). Mean spoken length is 1.66 s per sentence.

**Pause distribution** (VAD silence between consecutive word starts)

| Boundary type | n | Mean | Median | p90 | Max | Share >0.15 s |
|---|---|---|---|---|---|---|
| After sentence end (. ? !) | 59 | 0.40 s | **0.38 s** | 0.66 s | 0.84 s | 93% |
| After comma | 6 | 0.21 s | 0.23 s | 0.28 s | 0.29 s | 83% |
| Within a sentence | 285 | 0.06 s | 0.00 s | 0.18 s | 0.53 s | 14% |

Sentence-boundary IOI: mean 0.78 s, SD 0.26, **CV 0.34**, minimum 0.22, maximum 1.62. Within a sentence the median IOI is 0.24 s.
All silent gaps of 150 ms or more (n = 102) bin as follows: 0.15–0.25 s: 34; 0.25–0.35 s: 16; 0.35–0.45 s: 22; 0.45–0.55 s: 15; 0.55–0.65 s: 4; 0.65–0.75 s: 7; 0.75–0.85 s: 2; above 0.85 s: 1 (1.58 s).

**Longest inter-word gaps (IOI) and what they land on**

| Gap | IOI | Before ‖ after | Dramatic beat? |
|---|---|---|---|
| 32.64→34.26 | **1.62 s** | "boils instantly." ‖ "You turn to" | **Yes.** The boil SFX plays alone (no silence; the SFX fills it). |
| 51.18→52.76 | **1.58 s** | "you should stop here." ‖ "You ask for" | **Yes.** It lets the deflation joke land. This is the longest *real* silence (VAD 1.58 s, pad only). |
| 111.18→112.48 | 1.30 s | "the kitchen and Megan." ‖ "She's standing" | **Yes.** The stakes reveal (a new character in danger). |
| 81.66→82.88 | 1.22 s | "darker red and silent." ‖ "A fly is" | **Yes.** Literal silence: the mix is pad only (2–10 kHz floor −47 dB relative to speech). |
| 29.98→31.18 | 1.20 s | "No hesitation." ‖ "The water in" | **Yes.** A suck-out before the first rule-change hit (mix down to −29 dBFS at 30.7–31.0). |
| 73.78→74.88 | 1.10 s | "This is crazy." ‖ "It works." | Yes. The wonder beat. |
| 44.40→45.46 | 1.06 s | (slowed line) ‖ "Everything comes back" | Yes. The deepest point of the time stop. |
| 60.26→61.30 | 1.04 s | "dial a little slowly." ‖ "The light goes" | Yes. The first dial turn. |
| 114.14→115.16 | 1.02 s | "right where it's going." ‖ "You realize" | Yes. The danger beat, with a suck-out to −30 dBFS at 115.0. |
| 88.38→89.34, 90.92→91.88 | 0.96 s | "You drift up." / "catch up." | Yes. The float. |
| 69.36→70.28 | 0.92 s | "and you let go." ‖ "It falls slowly" | Yes. The mug drop. |
| 13.84→14.74 | 0.90 s | "tap water." ‖ "It writes" | Partly. The comedic list button. |
| 39.42→40.32 | 0.90 s | "very dark." ‖ "Then you notice" | Yes. |

[OBS] **All 13 of the longest gaps fall on an action, reveal or punchline beat. None falls mid-thought.** [INF, high] The pause rules are simple. The default sentence gap is about 0.4 s. A beat gets about 0.9–1.3 s. The single post-punchline gap gets about 1.6 s. A long pause is often **filled by a sound design event rather than left empty** (the boil at 32.6–34.3, the snap-back whoosh at 45.5–46.0).

### 1.3 Energy envelope by layer [OBS]

Per-2-second mean levels in dBFS: mid (M), side (S), and band layers of the mid channel. Selected rows; the full table is in `audio/` (env250_*.npy).

| t (s) | Mid RMS | Side RMS | Sub <100 Hz | 100–300 Hz | 300 Hz–3.4 kHz | 5–16 kHz | Reading |
|---|---|---|---|---|---|---|---|
| 0–30 (avg) | −18.5 | −39.5 | **−46** | −23 | −25 | −34 | VO plus a quiet, narrow pad |
| 30–32 | −18.2 | −31.3 | −33.9 | −20.9 | −26.7 | −33.8 | Boil onset at 31.1 |
| 32–44 | −17 | −31 | **−27** | −20 | −26 | −34 | Time-stop sub wall |
| 44–46 | −16.8 | −29.5 | **−19.9** | −25.7 | −28 | −42 | Peak sub before the snap |
| 46–48 | −15.2 | −32.7 | **−40.0** | −18.6 | −20.4 | −28.8 | Snap back; the sub is gone |
| 50–52 | **−24.5** | −31.0 | −44.7 | −26.6 | −33.8 | −44.2 | Deflation pause |
| 52–96 (avg) | −20 | −34 | −46 | −23 | −29 | −40 | Dial, mug, fly: quiet and sparse |
| 98–100 | −16.1 | −37.5 | **−28.1** | −19.6 | −22.5 | −33.9 | Wall-break rumble |
| 104–108 | −16 | −31 | **−23** | −20 | −23 | −36 | Sub drop (chair through wall) |
| 110–118 | −22 | −30 | −34 | −24 | −33 | **−47** | Megan: darker, quieter, wide |
| 118–122 | −17.9 | −28.7 | −28 | −21 | −26 | −33 | Ceiling breaks |
| 122–126 | −23 | **−25.9** | −39 | −26.5 | −30.6 | −57 | Riser (widest stereo point) |
| 126–129 | −32.5 | −35 | −50 | −37 | −41 | **−97** | Title chord; no air above about 2.3 kHz |

**Voice versus bed** (median 50 ms mix RMS during speech compared with inside pauses):

| Section | Speech | Pauses | Difference |
|---|---|---|---|
| A1 setup | −15.2 | −34.2 | **19.0 dB** |
| A2 time stop | −17.0 | −16.9 | **−0.1 dB** |
| A3 credits | −17.7 | −31.9 | 14.1 dB |
| A4 dial/mug | −16.7 | −31.4 | 14.7 dB |
| A5a fly/float | −18.1 | −31.0 | 12.9 dB |
| A5b chair/wall | −16.3 | −27.6 | 11.3 dB |
| A6 climax | −19.2 | −27.5 | **8.2 dB** |
| All | −16.8 | −31.0 | **14.2 dB** |

A second method, the stationary-bed split, agrees: the foreground sits 13.6 dB above the bed in A1, 8.3 dB in A2, 12–13 dB in A4–A5a, and 5–6 dB in the wall and climax sections.

[INF, high] There is no ducking. The pad's level is constant across speech and pauses, so it was mixed as a **separate bed that rises with the story**: about 19 dB below the voice at the start and about 8 dB below at the climax. The only section where the bed matches the voice is the time stop.

### 1.4 Music bed [OBS unless marked]

- **Harmony:** a constant **A2 drone (110 Hz) plus A3 (220 Hz)** runs from 0.0 s to the final fade. The upper voices are **B3 246, D4 293, E4 330, A4 440, B4 494, C5 524**, with F#3/F#4 (186 and 370 Hz) and D5 589 entering from 47 s on. Chroma weights for the whole reel: A 0.95, B 0.56, A# 0.48, D 0.46, C 0.44, C# 0.42. [INF, medium] The A# and C# values are probably partials or noise. The material is a minimal ambient A minor/Dorian pad with slow note changes every 1–4 s. In the spectrogram the upper notes show as horizontal bars that start and stop, like a slow sustained keyboard or pad figure. There is **no percussion and no rhythmic pulse anywhere**: no regular low-frequency onsets, and no beat grid could be found.
- **Changes:** from 79 s on a low **D#2 (77 Hz)** appears; [INF, medium] that tritone against A adds unease in the "darker red" act. In the final chord (126–129 s) peaks appear at 110/164/221/330/440 Hz (A–E open fifths) plus 495/559/589 Hz. **C#5 (559 Hz) appears only here.** [INF, low–medium] That may be a brighter, major-coloured resolution under the title.
- **Level automation:** the 110 Hz line has a 4-second median of −47.9 dB at 0 s, −45 at 8–20 s, −39 at 28–36 s, −44 at 48–76 s, −40 at 80–90 s, −34 at 96–106 s, **−31.2 at 112 s**, and −32 at 120 s. This is a slow crescendo of about 15 dB with a dip after the deflation.
- **Dropouts:** during the slowed line (42–45 s) the pad's notes above about 250 Hz disappear. Only the sub rumble and the slowed voice remain (see `assets/02_sound/zoom_slow_line.png`).
- **Ending:** a **riser from about 122.5 to 125.9 s**. A pitched glide goes from about 145 to 178 Hz (+3.5 semitones) alongside about 80→90 Hz, plus broadband noise that grows up to about 10 kHz and reaches the widest stereo point of the reel (side −22 dB). It **cuts hard at 125.9 s** to a clean, dark A chord (nothing above about 2.3 kHz), which fades from about −20 to −37 dBFS by 128.9 s under the "FABLE 9 / EPISODE 1" card (`assets/02_sound/zf_110_129.png`, `zoom_118_129_low.png`).

### 1.5 How each "rule change" is treated in sound

| Moment | What the signal does | Tag |
|---|---|---|
| **Pre-hit suck-out**, 30.5–31.0 s ("No hesitation." → boil) | The mix drops from −12 to **−29 dBFS** and the low end goes quiet (110 Hz line missing in 30.2–31.0). | OBS |
| **Boil onset**, 31.1 s (cut to glass at 30.96) | A broadband noise burst up to 8 kHz and a dense sub layer start together. Side +10 dB. Sub +18 dB. | OBS |
| **Time-stop texture**, 31.1–46.0 s | Interleaved **descending and ascending sub-bass glides (about 40–100 Hz, each about 2–3 s long)** over a noise floor equal to the voice level. A downward sweep in the noise band (about 4 kHz → 2.3 kHz) across 33.3–34.3 s. | OBS (shape); INF: "warped, slowed-time drone" (medium) |
| **Voice slow-down**, 42.2–45.2 s | Narrator F0 falls about 130 → 100 → 85 → 75 → **about 60 Hz**. Vowels stretch and harmonics bunch together. Consensus F0 for the line is 73–88 Hz (p10–p50), against a 139 Hz median for the reel. The spectral-envelope test was inconclusive because the rumble masks it. | OBS (F0). INF, high: a tape-stop/time-stretch effect on the VO that sounds out the words "thoughts are slowing down". |
| **Snap back**, 45.5–46.0 s ("Everything comes back at once") | A broadband swell (1–3 kHz), momentary −9.8 LUFS, then the **sub layer cuts off hard at 46.0** (sub from −20 dBFS to −40 dBFS within about 0.5 s). | OBS |
| **Deflation**, 47.2–52.8 s | The voice stands nearly dry and alone over a quiet pad (mid −24.5 dBFS at 50–52 s). "Command stopped." is higher (196 Hz), flat (2.3-semitone span) and darker (4–8 kHz balance −9.6 dB against −2.3 dB for the reel). | OBS. INF, medium: read as a deadpan machine-message voice, or treated separately. |
| **"Shade redder" / mug**, 61–76 s | No filter change. VO high-frequency balance −1.1 dB (normal −2.3). Speech-band decay after a phrase is 26 dB in 100 ms (dry). The quietest narration of the reel (momentary −16 to −19). | OBS |
| **"Darker red and silent"**, 79–82.9 s | No low-pass. The pause at 81.7–82.9 is the cleanest of the reel: pad only, 2–10 kHz floor 47 dB below speech. The text says "silent" and the mix goes silent. | OBS |
| **Wall rumble**, about 96.5–101.8 s | Sub layer +36 dB above its floor, 30–100 Hz block. Impact around 98.7 ("And the wall..."). Then a **suck-out at 101.6–102.0 (−30 dBFS)** before "You pushed it when you stood up." | OBS |
| **Sub drop**, 104.5–108.2 s (chair breaches wall, 105–107 s frames) | A **descending sub tone about 55 → 45 Hz** plus rumble. Sub layer about −23 dBFS. | OBS |
| **Megan**, 108.3–115 s | Darker (5–16 kHz −47 dB), quieter VO (momentary −19), wide debris haze. Suck-out at 115.0 (−30 dBFS) before "You realize...". | OBS |
| **Ceiling**, 117.6–121 s | Suck-out 117.6–117.9 (−32 dBFS), then low-frequency debris with sub −27 dBFS. | OBS |
| **Exit**, 122.5–129 s | Riser → hard cut → dark title chord → fade. | OBS |

[INF, high] **The sound grammar:** each rule change is a **layer that switches on and off with a hard edge** (31.1 on, 46.0 off), set up by a **suck-out** a fraction of a second earlier. Within the slow-time acts there is no filtering or reverb trick. Tension comes from the **bed slowly getting louder** and from **sub-bass events** tied to on-screen destruction. Silence is never digital zero. The darkest moments are "pad only".

### 1.6 SFX detection, mapped to the picture

Methods: band envelopes (sub 25–90 Hz, 2–12 kHz), mid/side, a 2 ms impulse detector in 1–6 kHz (235 candidates, mostly voice consonants), and visual review of 0–12 kHz spectrograms against the contact sheets.

| Time (s) | Measured | On screen | Reading | Confidence |
|---|---|---|---|---|
| 4.44–6.24 | 5 short impulses (6–15 ms, centroid 1.0–3.1 kHz), about −21 to −24 dB in band, between words | Typing "i want to stop time. make" (5–6 s frames) | Soft keyboard foley, low in the mix | Low–medium |
| 22.0–23.0 | Sub bump +20 dB for about 1 s | Board pulled from drawer, hands on Arduino (22–23 s) | Handling thump, or a VO plosive | Low |
| 30.77 | 6 ms click, **centroid about 10 kHz**, −21 dB | Cursor clicks "Start" (30 s frame) | UI click | Medium |
| **31.1–34.3** | Broadband burst plus sustained noise to 8 kHz, side +10 dB, sub +18 dB | Water bubbling (31–32 s) | **Boil SFX**, which becomes the time-stop bed | High |
| **31.1–46.0** | Sub glides 40–100 Hz, noise wall | Red, dark, eye close-ups | **Time-stop drone/warp** | High |
| **45.5–46.0** | Broadband rising swell, then a hard cut | Man slumped at desk (46 s) | **Snap-back whoosh/impact** | High |
| 51.5–52.5 | Sub bump +15.6 dB | Cursor on "Add credits" (52 s) | Possible soft thump/click | Low |
| 53.03 | 6 ms click, **centroid about 9.6 kHz** | "Credits added" (53 s) | UI click (same signature as 30.77) | Medium |
| 61.12 | 6 ms click, centroid 5.7 kHz, at the cut | Dial at "normal" → cut | UI or edit click | Low |
| 66–67.5, 69–70.5 | Sub bumps about +15 dB | Holding the mug, letting go (69.4) | Low swoosh under the drop, or plosives | Low |
| 75.0–75.9 | No impact transient found | Mug resting on the bed (75–76 s) | **No landing sound.** The silence makes it feel slow. | Medium |
| 79.37 | 6 ms click, **centroid about 10 kHz** | Dial turned further (77–79 s) | UI click (same signature) | Medium |
| 81.7–82.9 | The cleanest pause in the reel | Darker red, "silent" | **Deliberate silence** | High |
| 83–86 | No sustained buzz partial found (no stable tone besides the pad) | Frozen fly | **No fly buzz.** Silence carries "frozen". | Medium |
| **96.5–101.8** | Sub +36 dB, 30–100 Hz | Chair hits the wall, cracks (98–100 s) | **Wall impact/rumble** | High |
| **104.5–108.2** | Descending sub tone 55→45 Hz | Chair bursts through the wall (105–107 s) | **Sub drop / boom** | High |
| 108–115 | Broadband low-level haze, wide | Cracks, kitchen, Megan | Debris/dust bed | Medium |
| **118–121** | Sub −27 dBFS plus broadband | Ceiling breaks under his legs | **Ceiling-break debris** | High |
| 122.5–125.9 | Pitched plus noise riser | Hand reaching for the mouse | **Riser** | High |
| 125.9 | Hard cut | Title card | **Cut to title** | High |

[INF, medium-high] The reel uses **few, large, designed sound events**. It does not use dense foley. Small events (keys, clicks) are faint or absent: no mug landing, no fly buzz, no chair-roll squeak was found. Comparing the frames with the audio shows the sound design follows the **story beats** (rule change, impact, reveal) rather than every visible action. With a 67 kb/s AAC encode, very quiet foley could still be hidden under the voice.

### 1.7 Voice character [OBS unless marked]

| Measure | Value |
|---|---|
| F0 consensus (n = 2,128 frames) | **median 139 Hz**, IQR 122–165, p5–p95 **102–233 Hz**, mean 149 |
| Spread | SD 4.3 semitones. p5–p95 range 14.3 semitones (inflated by excited lines and some octave confusion near 220 Hz). |
| Per-sentence pitch span (p10–p90) | mean **7.1 semitones** (range 0.9–15.8) |
| Sentence contour | **67% of sentences fall** (last third below first third); mean −2.1 semitones |
| Final-word F0 | median **125 Hz** (statements end low, near the floor) |
| Section medians | A1 **150 Hz** → time stop 130 → credits 173 (the "Command stopped" read) → dial/mug **156** → red/fly/float 131 → wall 137 → climax **120 Hz** (p10–p90 101–134) |
| Highest-energy and highest-pitch lines | "You ask for more control" (224 Hz median), "It falls slowly like it's sinking through honey" (196), "But it's so sure." (205), "You stand up." (+11 semitone rise) |
| Flattest lines | "It breaks under your legs." (0.9 semitone span), "Command stopped." (2.3), "You reach for the mouse." (2.2), "The room goes darker red and silent." (2.7) |
| Room/reverb | Speech band (1–4 kHz) drops a median of 16 dB at 30 ms, 23 dB at 100 ms and 28 dB at 200 ms after phrase offsets: **dry, close, no audible tail**. No section shows a longer decay. |
| Breaths | **0 breath-like noise bursts** in 79 pauses of 0.2 s or more; gaps look clean in 0–12 kHz spectrograms |
| Mouth noise / plosives | Plosives drive the true-peak overs (see 1.1) |
| Speaking rate | 256 WPM articulation (fast), with even sentence gaps (sentence-boundary IOI CV 0.34) |

**Interpretation** [INF]:
- **Gender and register:** an adult **male, light baritone** speaking mostly in the 110–170 Hz zone, high confidence. The delivery is "**intimate deadpan**": a low-energy chest voice with brief lifts on the ironic or excited beats.
- **Movement:** pitch is **not flat**. Within-sentence spans average about 7 semitones and statements fall. The key point is that **as the stakes rise the voice gets lower and narrower**: the climax median is 120 Hz with only about 3 semitones of p10–p90 spread. He underplays the danger, which is a mature narration choice.
- **Human or TTS: evidence on both sides.**

| Points toward TTS or heavy editing | Points toward a human |
|---|---|
| No breaths in 79 pauses | Large, meaning-driven pitch spans (up to 15 semitones) and a deliberate low-and-narrow climax |
| Very regular sentence gaps (median 0.38 s, 93% fall between 0.15 and 0.85 s; the only longer one is the 1.58 s punchline gap) | Pace changes by act (302 → 192 articulation WPM) in a way that follows the story |
| Very fast articulation (about 300 WPM in A1) with clean, even word timing | Comic timing on "Yeah, right." (124 WPM, low 116 Hz), "That's all.", "It **really** works" (loudest moment) |
| "Command stopped." is flat, higher and darker, as if from a different render or setting | The VO is an even, close-miked dry recording without room, which a good home booth can also give |
| Extreme slow-down 42–45 s is a processing effect, so the VO was clearly edited | |

**Verdict withheld**, as asked. My working guess (low–medium confidence) is **either a strong modern expressive TTS or a human read that was cleaned of breaths and tightened**. The structure the viewer hears (pacing, stress, pause placement) is reproducible either way. That structure is what we copy, never the timbre.

### 1.8 Mix summary [OBS]

- Voice: centered (mono) and dry, about 14 dB above the bed in pauses on average (19 dB in act 1, 8 dB in the climax). Momentary peaks −8 to −11 LUFS.
- Bed: a stereo pad, never ducked, rising about 15 dB over the reel. Sub-bass design events bring it level with the voice only in the time stop.
- Master: −14.1 LUFS integrated, LRA 5.3 LU, true peak **+0.09 dBTP** (too hot; it risks clipping after AAC decode).

---

## 2. Sound cue sheet for the whole reel

VO = narration. Bed = ambient A-drone pad. Levels are approximate, from the measurements above.

| Time (s) | VO | Music | SFX | Silence / dynamics | Dramatic function |
|---|---|---|---|---|---|
| 0.00–4.4 | "Claude Fable 9 just came out. So you decide to challenge it. You type," (fast, about 200 WPM) | Pad very low (110 Hz about −48 dB), near mono | Possible menu click | No intro; VO at frame 0 | **Hook with no warm-up.** Product name first, loud (−9.7 LUFS on "9"). |
| 4.4–10.8 | "I want to stop time. Make it. / It thinks for about 20 minutes. / Then it gives you a shopping list." | Pad | Faint typing impulses 4.4–6.2 | 0.57 s and 0.60 s sentence gaps | Absurd request, then deadpan comic timing |
| 11.2–20.2 | "An Arduino, two wires, and a glass of tap water. ... You don't believe any of this. But it's so sure." | Pad, gentle note changes | none | 0.84 s pause after "tap water." (longest in act 1) | List gag; doubt versus the AI's confidence |
| 21.0–27.4 | "And you have an old Arduino in the drawer, so you build it. It takes 10 minutes. Then a start button appears." | Pad | Possible handling thump around 22 s | Even gaps | Build montage (fast cuts; VO at about 300 WPM articulation) |
| 27.4–30.5 | "Yeah, right." (slow, low, 124 WPM) "You click it. No hesitation." | Pad | UI click about 30.77 | | Skeptic beat, then commitment |
| 30.5–31.0 | none | Pad drops out | none | **Suck-out to −29 dBFS** | Inhale before the rule changes |
| 31.1–34.3 | "The water in the glass boils instantly." | Pad under noise | **Boil burst** with wide stereo, sub +18 dB | 1.62 s IOI filled by SFX | **Rule change #1 lands** |
| 34.3–42.2 | "You turn to the glass. Your face goes heavy. You can't move. Everything turns red and very dark. Then you notice your thoughts are..." | Pad fading under | **Time-stop sub warp** (40–100 Hz glides) | Gaps filled (VO-to-gap 0 dB) | Paralysis and dread |
| 42.2–45.3 | "...slowing down. [garbled, slowed line]" | **Upper pad notes drop out** | Warp continues | none | **The voice itself slows** (F0 down to about 60 Hz) |
| 45.4–46.6 | "Everything comes back at once." | | **Rush/whoosh swell → hard cut at 46.0** | Sub falls 20 dB | **Snap back** |
| 46.6–47.2 | none | Pad | none | Dip to −23 dBFS (0.6 s) | Set-up pause before the punchline |
| 47.2–49.0 | "**Command stopped.** [0.55 s] **Out of credits.**" (flat, higher, darker) | Quiet pad | none | Nearly bare | **Deflation punchline.** Loudest short-term moment (−11.1 LUFS). |
| 49.3–51.2 | "Thank God. You should stop here." | Pad | none | | Relief and irony |
| 51.2–52.8 | none | Pad only | Possible click | **1.58 s, the longest true silence** | Let the laugh land and reset |
| 52.8–61.3 | "You ask for more control. It gives you a dial and one checkbox: exclude user. You turn the dial a little slowly." | Pad (F# and D colours enter) | UI click 53.03 | 0.74 s after "slowly." | New tool, new rule (the "exclude user" setup) |
| 61.3–64.3 | "The light goes a shade redder. That's all." | Pad | none | 0.67 s after "That's all." | Understatement beat |
| 64.3–73.2 | "You pick up your mug. It's heavier than before. You hold it out over the bed and you let go. It falls slowly like it's sinking through honey." | Pad (quietest VO section) | Low swoosh(es) possible; **no landing sound** | 0.92 s after "let go." | **Show the physics** with sparse audio |
| 73.2–77.3 | "This is crazy. It works. It **really** works." | Pad | none | 1.10 s after "crazy." | **Wonder peak** (loudest word in the reel) |
| 77.3–82.9 | "So you turn the dial a bit more. The room goes darker red and silent." | Pad (D#2 unease enters around 79 s) | UI click 79.37 | **1.22 s clean pause** | Escalation; literal silence |
| 82.9–91.9 | "A fly is hanging over your desk. Its wings barely moving. You stand up. You drift up. Gravity has no time to catch up." | Pad, slowly rising | **No fly buzz** | 0.73, 0.55, 0.96 s gaps | Frozen-world tableau |
| 91.9–98.8 | "Below you, your chair is still rolling back. It should have stopped by now. It rolls across the room into the wall." | Pad rising | Rumble starts around 96.5 | | Consequence building |
| 98.8–101.6 | "And the wall starts to break like it was hit by a car." (fast, 263 WPM segment) | Pad | **Wall impact and rumble** (sub +36 dB) | | **Rule change #2: the world is fragile** |
| 101.6–102.0 | none | Pad | none | **Suck-out −30 dBFS** | Breath before the reveal |
| 102.0–108.2 | "You pushed it when you stood up. To you a little push. To the room a thousand kilometers an hour." | Pad louder (110 Hz about −34 dB) | **Sub drop 55→45 Hz** as the chair breaks through | | Logic reveal (cause and effect) |
| 108.3–115.0 | "Through the cracks you see the kitchen and Megan. [1.30 s] She's standing right where it's going." | Pad at its loudest (about −31 dB) | Debris haze | Suck-out at 115.0 | **Stakes:** a loved one in the path; VO quieter and lower |
| 115.2–121.0 | "You realize you don't have time to reach her. You push yourself off the ceiling. It breaks under your legs." | Pad | Suck-out 117.6–117.9, then **ceiling-break debris** | | Desperate action |
| 121.6–122.9 | "You reach for the mouse." (flat, 2.2-semitone span) | Pad | none | Dip around 123.2–123.6 | The cliffhanger action: undo, the UI |
| 122.5–125.9 | none | **Riser** (pitch glide +3.5 semitones plus noise, widest stereo) | | Builds | Unresolved tension |
| 125.9 | none | **Hard cut** | | | Smash to title |
| 125.9–128.9 | none | Dark A chord (open fifths, possible C#), low-passed, fading out | | Fade to about −37 dBFS | Title card "FABLE 9 / EPISODE 1": series branding, "to be continued" |

---

## 3. Voice direction spec for our originals

**Rule zero:** do **not** clone, imitate or "sound-alike" this narrator. Do not feed this reel to any voice-cloning or voice-design tool as a reference. Our narrator is an original character. We copy *structure* (pace, pauses, stress logic), never *timbre*.

### 3.1 Narrator persona (original)
- **Who:** a calm, slightly wry inner voice, "the friend who tells you what you're about to do". Second person, present tense.
- **Register:** pick a timbre that is clearly different from the reference (a male light baritone around 139 Hz). Recommended: **a warm alto/low-mezzo female voice (median F0 about 170–200 Hz)** or **a dry tenor (about 150–170 Hz) with a non-US-generic accent** (for example soft Northern English, Irish or Scandinavian-English). Either sets our series apart at once. Avoid "movie-trailer bass" and "YouTube explainer brightness".
- **Emotional temperature:** **4/10 by default.** Deadpan and intimate, as if speaking to someone 50 cm away. It rises to 6/10 on wonder beats ("it works"). It **falls to 3/10 and gets lower** as danger rises. Underplay the stakes; let sound and picture carry the scale.

### 3.2 Pace

| Section type | Gross WPM | Articulation WPM | Reference measured |
|---|---|---|---|
| Cold open / setup (absurd premise, list gags) | **175–190** | 270–300 | 185 / 302 |
| Rule change / dread | 155–170 | 200–220 | 164 / 211 |
| Punchline / deflation | **110–130** | 220–240 (crisp words, long gaps) | 120 / 232 |
| Exploration / wonder | 160–175 | 240–260 | 169–177 / 258–265 |
| Climax / stakes | **130–145** | 180–200 | 135 / 192 |
| Whole episode | **165–175** | 240–260 | 171 / 256 |

- Sentence length: **median 6 words; at least 30% of sentences 4 words or fewer**; maximum about 13. Fragments are allowed ("No hesitation." "That's all.").
- First word at **0.0–0.3 s**. No "Hey guys", no music intro.

### 3.3 Pause rules (map them to the script with `/` marks)
1. **Default sentence gap 0.35–0.45 s.** Comma gap 0.2–0.25 s. No audible gaps inside sentences.
2. **Beat gap 0.9–1.3 s** after: an action that changes the world, a reveal, a punchline setup. Use at most 8–10 per 2-minute episode (the reference has 13 gaps of 0.9 s or more).
3. **Deflation sequence:** last line of the escalation → **0.5–0.7 s** → deflation fragment 1 ("Command stopped.") → **0.5 s** → fragment 2 ("Out of credits.") → reaction line → **1.4–1.8 s, the longest pause of the episode**, with the bed only.
4. **Suck-out pause:** the 0.3–0.5 s *before* a rule-change hit is silence plus pad dropout. Write it into the script as `[SUCK]`.
5. **Fill, don't freeze:** at most 2 pauses per episode longer than 1.2 s may be *empty*. Fill other long beats with a designed sound (boil, rumble, whoosh).
6. **Never** add pauses for drama in the middle of a sentence. The reference has none above 0.53 s.

### 3.4 Stress (words to hit)
From the reference's loudest moments: stress the **concrete noun or number** ("Fable **9**", "**two wires**", "**tap water**", "a **thousand** kilometers"), **negations and doubts** ("You **don't** believe"), **one-word verdicts** ("**No** hesitation", "It **really** works"), and **system messages** ("**Command stopped.** **Out of credits.**").
De-stress pronouns ("you", "it") and articles, even though every sentence starts with "You". The repetition is the rhythm; stressing "you" makes it sound like a lecture.
Statements **end low**: about 1–3 semitones below the sentence mean, landing near the speaker's floor. No upspeak except on deliberate disbelief ("Yeah, right?" can rise ironically).
UI/system text (error messages, model replies) is read **flatter, slightly higher and drier**, as a "quoted" voice inside the narration (the reference's "Command stopped" has a 2.3-semitone span and a darker high end).

### 3.5 With a human voice actor (preferred for "anti-slop")
- **Casting brief:** "Intimate, dry, wry. Second-person storyteller. Think late-night radio drama, not trailer. Natural mouth, no announcer resonance. Must do deadpan comedy timing." Audition with the deflation sequence and one climax paragraph.
- **Session:** a treated booth or a vocal booth/closet. Large-diaphragm condenser or SM7B-type dynamic at 15–20 cm, off-axis by 15°, pop filter. 48 kHz/24-bit. Record **3 takes per paragraph**: as written, 10% slower, 10% drier.
- **Direction notes to give:** "Smaller." "Tell it to one person." "Don't sell the danger." "Land the noun." "Let 'Out of credits' sit; don't wink."
- **Edit:** remove breaths only where they break the rhythm. Keeping some soft breaths before beats is fine and more human. Tighten gaps to the pause rules. De-click and de-plosive (iZotope RX or similar).
- **Contract:** commercial use plus a social/online buyout for the series; specify the term and territory. Add an explicit **AI clause**: no synthetic voice or clone made without separate written consent and payment. If later you *do* want a licensed synthetic version of *your own* actor for pick-ups, do it only with that consent (the SAG-AFTRA style of AI provisions; background, not re-verified).
- **Where to cast:** [background, not re-verified] Voice123, Voices.com, Backstage, Casting Call Club (budget), local drama schools. Rates vary widely; get quotes.

### 3.6 With TTS (if needed for speed or volume)
- **Use a designed or original voice, not a clone of anyone.** ElevenLabs "Voice Design" (a voice generated from a text description) or a stock voice from a vendor's *own* default set whose licence allows commercial use. Prompt example for Voice Design: *"Warm low-mezzo female, early 30s, close-mic, dry, calm, wry, slight smile in the voice, soft British-Northern accent, conversational storyteller, no announcer tone."*
- **ElevenLabs Eleven v3 (expressive model)** [RES] uses a **Stability** control with Creative / Natural / Robust modes. The docs say Creative is more expressive but prone to hallucinations, Natural is balanced, and Robust is the most stable but follows directions less ([ElevenLabs v3 prompting](https://elevenlabs.io/docs/best-practices/prompting/eleven-v3), [ElevenLabs controls](https://elevenlabs.io/docs/best-practices/prompting/controls)). v3 accepts **audio tags** in brackets such as `[whispers]`, `[sarcastic]` and `[excited]` ([Runware v3 tag guide](https://runware.ai/docs/models/elevenlabs-v3/guides/directing-with-audio-tags)). One search summary says **speed is not available on v3**; verify in your account.
  - **Starting settings for this style:** Stability **Natural** (move toward Robust if lines drift), Similarity about 75, **Style 0–10** (high values exaggerate), Speaker Boost on. The official guide's common starting point is about 50 stability, 75 similarity, style 0 (per search summary).
  - Use tags **sparingly**: at most 1 tag per 3–4 sentences. Prefer `[deadpan]`, `[quietly]` and `[sighs]` over `[excited]`. Never stack emotions.
  - **Render sentence by sentence** (or paragraph by paragraph) and **build the pauses in the editor** with the rules in 3.3. Don't rely on the model's own pauses; that is what makes TTS sound uniform.
  - Generate 3–5 takes of every key line (deflation, wonder, climax) and pick by ear. Re-render any line with odd stress.
- **Alternatives** [RES, check before committing]: OpenAI's steerable TTS (gpt-4o-mini-tts) takes natural-language delivery instructions. Hume Octave is strong on emotional inference. Cartesia Sonic is built for low latency, not narration ([comparison, May 2026](https://www.marktechpost.com/2026/05/30/best-text-to-speech-tts-models-in-2026-a-benchmark-based-comparison/), [voice-model showdown](https://www.web3aiblog.com/blog/ai-voice-model-showdown-elevenlabs-openai-cartesia-hume-sesame-may-2026)). One secondary source claims deprecation dates (Hume TTS API Nov 2026; some OpenAI TTS models Jan 2027). **Verify on vendor pages; this is a single unconfirmed source.**
- **Commercial rights:** check that your plan tier grants commercial use of generated audio, and keep a record of the voice ID and terms at time of generation. Plans and terms change.
- **Post on TTS output:** short room reverb (pre-delay 0, 0.3–0.4 s, very low wet) or none, to match the dry reference. Gentle de-ess. Add **subtle room tone** under the VO during pauses so cuts don't go to digital zero.

### 3.7 Script-markup template
```
YOU TYPE, / "I want to stop time. Make it."   /
It thinks for about *twenty* minutes.   //            <- beat 0.9 s
Then it gives you a shopping list.   /
[SUCK 0.4]
The water in the glass *boils*. [SFX boil fills 1.4 s]
...
Everything comes back at once. [HARD CUT rumble]  /0.6/
*Command stopped.* /0.5/ *Out of credits.* /0.6/ Thank God. You should stop here.  ///1.6///
```
`/` = 0.4 s, `//` = 1.0 s, `///` = 1.6 s, `*word*` = stress.

---

## 4. Music and sound-design playbook

### 4.1 Music bed
- **One signature bed per series.** A **pedal-tone ambient pad** (one bass note held throughout) with slow, sparse upper notes. No drums, no pulse. Commission a **series motif** of 3–5 notes that plays only at the title card. That is the "earworm" that brands the series.
- **Pick a key and texture different from the reference** (the reference uses an A pedal with A minor/Dorian colour on a synthetic pad). For example, a D or F pedal on felt piano plus bowed textures, a detuned cassette Rhodes, or a celesta over a cello drone.
- **Level plan (no ducking needed if the bed is carved):**
  - Setup: bed **18–20 dB** below VO (measured in pauses).
  - Exploration: 13–15 dB below.
  - Climax: 8–10 dB below.
  - Automate a **slow crescendo of 10–15 dB** across the episode, with a **dip after each punchline** (the reference dips about 5 dB after "Out of credits").
- **Carve, don't duck:** EQ the bed with −3 to −6 dB at 1–4 kHz (the VO intelligibility band) and high-pass it at 60–80 Hz except during designed sub-bass events. The reference pad's 110/220 Hz tones collide with the narrator's fundamental; we can do better.
- **Start the bed at 0.0 s**, quiet and almost mono. **Widen the stereo image at the first rule change** (the reference: side +10 dB at 31 s). Width is a cheap "the world changed" signal.

### 4.2 Silence: when and how
- Silence = **pad only**, never digital zero. Keep a very low room tone or the pad.
- Use full "pad-only" silence: (a) right after the punchline (1.4–1.8 s), (b) when the narration *says* silence ("the room goes silent"), (c) for a frozen-world tableau (the frozen fly: no buzz).
- **Suck-outs:** 0.3–0.5 s before a big hit, cut everything except the pad (or cut the pad too) by 12–18 dB. The reference does this 6 times (30.7, 101.8, 115.0, 117.7, 123.4 s, plus the 46.6–47.2 dip).
- **Withhold the obvious SFX** at least once per episode (the reference has no mug landing and no fly buzz). Absence signals that the rules changed.

### 4.3 Signalling a "rule change" (the time stop and similar)
Build a reusable **"Rule Change Kit"** for the series (all original):
1. **Suck-out** (0.3–0.5 s).
2. **Hit**: one physical event tied to the picture (the boil), with a broadband transient and wide stereo.
3. **State layer**: a sustained texture that *is* the new rule. Sub-bass glides at 40–100 Hz, a slowed or reversed version of the hit, a time-stretched room tone. Bring it up to **about the VO level** (the reference: 0 dB VO-to-gap).
4. **VO treatment, once per episode at most:** time-stretch or pitch-down the narrator's last words as they describe the effect (the reference: F0 130 → 60 Hz over 3 s). Keep it to **one line** so it stays a special effect.
5. **Pull the musical upper voices** out during the deepest point (keep only the drone).
6. **Snap back**: a 0.3–0.5 s reverse swell or whoosh into a **hard cut** of the state layer (no fade). The hard edge is the joke's set-up.
7. **Deflation**: dry VO over a quiet pad, then the longest pause.

For "slow-motion world" acts *without* a hard rule change, follow the reference: no filter, just **bed creep plus sub-bass design hits** on destruction. Optional and original: a gentle low-pass on *SFX only* (not VO) at 4–6 kHz during slow-time to suggest "thick air". Keep VO full-range for intelligibility.

### 4.4 SFX layering recipe (per designed hit)
| Layer | Example | Frequency range | Notes |
|---|---|---|---|
| Sub | sine or 808-style drop, 55→40 Hz, 1–3 s | 30–90 Hz | Only on 3–5 key events per episode. Check on phone speakers (add a 100–200 Hz harmonic layer so it is felt on phones). |
| Body | wood/plaster crack, water bubble, chair impact | 150 Hz–2 kHz | Must match the material on screen |
| Detail | debris tick, dust, glass ring | 3–10 kHz | Low level; place in the gaps between words |
| Air/space | short room or slapback, wide stereo | full | Widen only at the hit |
| Tail | reversed or time-stretched copy of the hit | | Gives a "slowed time" feel without generic whooshes |

Foley for UI (clicks, keys): **one consistent "house click" sound** (the reference reuses a 6 ms, about 10 kHz click at 30.8, 53.0 and 79.4 s), placed at −20 to −25 dB relative to VO. Keyboard typing: short bursts only, under the VO.

### 4.5 Mix and delivery targets
| Parameter | Target | Reference |
|---|---|---|
| Integrated loudness | **−14 LUFS (±0.5)** | −14.1 |
| True peak | **≤ −1.0 dBTP** (4× oversampled limiter, ceiling −1.0) | **+0.09 (fails)** |
| LRA | 4–7 LU | 5.3 |
| VO momentary peaks | −9 to −12 LUFS on stressed words | −8.3 to −11 |
| VO vs bed in pauses | 18 → 14 → 9 dB across acts | 19 → 14 → 8 |
| VO placement | mono, center, dry | same |
| Sample rate / format | 48 kHz/24-bit masters; export AAC 256–320 kb/s | 44.1 kHz/67 kb/s (IG transcode) |
| Phone check | Mix on headphones, check on a phone speaker and in a car or a Bluetooth speaker | |

[RES] The −14 LUFS / −1 dBTP pairing is the most common recommendation for Reels/TikTok in third-party guides, though some cite −16 LUFS. No official Meta spec was found ([LUFS guide](https://dev.to/arthurvalle1_a2586dd2b4bc/mastering-for-reels-tiktok-and-youtube-shorts-the-lufs-14-standard-2ck5), [Reels audio settings](https://dj-master-web.vercel.app/en/blog/instagram-reels-audio-en), [iZotope on streaming loudness](https://www.izotope.com/en/learn/mastering-for-streaming-platforms.html)). The reference sits at −14.1 and still reached 62K likes, so −14 is the safe target. Codec inter-sample peaks are why we keep −1 dBTP.

Suggested chain: VO (EQ → de-ess → light compression 2–3 dB → clip-gain rides) → VO bus. Bed (carve EQ → automation) → music bus. SFX bus. Master (gentle glue → true-peak limiter at −1.0 dBTP → loudness meter to −14 LUFS). Measure every export with `ffmpeg -i out.mp4 -af ebur128=peak=true -f null -`.

### 4.6 Sourcing for commercial use (licences checked per track, kept on file)
- **Music:** commissioning an original theme and bed stems from a composer (work-for-hire or exclusive licence) is the best anti-slop and IP position. Subscription libraries with social and commercial licences: Epidemic Sound, Artlist, Musicbed, Soundstripe [background; check plan terms, especially for **branded or paid** posts]. Meta's in-app **Sound Collection** is usable from business accounts, but sources disagree on cover for promoted or sponsored posts, so **don't rely on in-app music for sponsored episodes** ([Instagram help](https://help.instagram.com/ipad-app/402084904469945), [Soundstripe on IG ads](https://www.soundstripe.com/blogs/royalty-free-music-for-instagram-ads), [Epidemic Sound brand guide](https://www.epidemicsound.com/blog/brands-using-music-on-social-media/), [Third Chair on Meta Sound Collection](https://usethirdchair.com/blog/meta-sound-collection-explained-for-brands-and-rights-holders)).
- **AI music generators** (for example ElevenLabs Music, Suno, Udio): use only on a paid tier whose terms grant commercial rights, keep the terms snapshot, and **never use a generated track as-is**. Use it as a sketch for a composer, or edit, layer and mix it heavily. Generic AI beds are an "AI slop" tell.
- **SFX:** Soundly, Pro Sound Effects, BOOM Library, Epidemic SFX, the free **Sonniss GDC bundles** (royalty-free commercial), and Freesound **CC0 only** (avoid CC-BY-NC). [background, not re-verified] **Record our own foley** for signature props (mug, chair, keyboard). That is cheap, unique and fully owned.
- Keep a **cue licence log**: cue, source, licence ID, date, the episode used in.

---

## 5. Anti-slop audio list

| # | Slop pattern | Why it reads as slop | Fix |
|---|---|---|---|
| 1 | Generic epic trailer music (braams, taiko, choir "hits") | Instantly marks content as template-made; fights intimate VO | One original ambient pedal bed plus a signature motif; no percussion under narration |
| 2 | Wall-to-wall music at constant level | Flat, tiring, no dynamics | Planned 10–15 dB crescendo, dips after punchlines, pad-only silences, suck-outs |
| 3 | Stock "whoosh" on every cut | Cheap; cuts become noise | Sound only story beats. Reuse 1–2 signature transitions. Build whooshes from in-world sounds (a reversed boil). |
| 4 | Over-emotive TTS (breathy awe, fake sobs, constant excitement) | Uncanny; emotional mismatch | Temperature 4/10, stability Natural/Robust, at most 1 tag per 3–4 sentences, underplay danger |
| 5 | Robotic prosody: uniform pauses, every sentence the same contour | The most common TTS tell | Render per sentence. Hand-place pauses from section 3.3 (0.4 / 1.0 / 1.6 s grammar). Vary sentence length (30% at 4 words or fewer). Pick takes with real pitch movement (5–10 semitone spans). |
| 6 | Mispronunciations (product names, "Arduino", numbers, character names) | Breaks trust immediately | A pronunciation lexicon/alias file per series. Spell numbers as words ("twenty minutes"). Have a human listen-check every line. Re-render or punch in. |
| 7 | Stressing "you" in every second-person line | Sounds preachy or salesy | Stress nouns, numbers and verdict words; de-stress pronouns |
| 8 | Upspeak / "YouTube explainer" brightness | Generic | Statements end 1–3 semitones lower; casting brief bans announcer tone |
| 9 | Reverb-drenched "cinematic" VO | Distant and muddy on phones | Dry, close VO; reverb only as a one-off effect |
| 10 | Digital-zero silence and hard gaps in room tone | Sounds edited or broken | Pad or room tone always present under pauses |
| 11 | Sub-bass that disappears on phones | Big moments go missing for most viewers | Add 100–200 Hz harmonics to sub hits; check on a phone speaker |
| 12 | Clipped or over-limited master (true peak over 0) | Distortion after AAC transcode | True-peak limiter at −1 dBTP; −14 LUFS; measure every export. The reference itself sits at +0.09 dBTP. |
| 13 | SFX that don't match the material on screen (plastic sound for ceramic) | Breaks the "handmade puppet world" illusion | Record or choose by material; hand-sync to the frame (±1 frame) |
| 14 | Mickey-mousing every action (sound for every visible movement) | Busy and amateur | Score 3–6 designed events per episode; withhold at least one expected sound on purpose |
| 15 | Same TTS voice as thousands of other channels (default library voices) | The audience recognises it as "the AI voice" | Original designed voice or a human actor; never a popular default voice; never a clone |
| 16 | Music that changes key or mood every 10 s (stitched AI loops) | Incoherent; feels assembled | One bed per episode with slow evolution; compose transitions |
| 17 | Narration that describes exactly what is on screen with no subtext | Redundant, "AI recap" feel | The script gives inner feeling and rules ("Gravity has no time to catch up"); sound carries the literal action |
| 18 | Music or VO licence uncertainty | Takedowns or blocked monetization | Licence log; commissioned or owned assets for sponsored episodes |

---

## Appendix A: Files

- `assets/02_sound/timeline_overview.png`: momentary LUFS, sub-bass layer, side channel and VO F0 against time, with acts shaded.
- `assets/02_sound/spec_full_low500.png`: 0–500 Hz spectrogram of the full reel (pad tone lines, time-stop sub block, wall/sub-drop blocks, riser, title chord).
- `assets/02_sound/spec_full_side.png`: side-channel (L−R) spectrogram (stereo pad, boil burst, riser).
- `assets/02_sound/zoom_slow_line.png`: 39.5–47.5 s, the voice pitch-down and the pad dropout.
- `assets/02_sound/zoom_30_48_sub.png`: the time-stop sub-bass glides.
- `assets/02_sound/zoom_118_129_low.png`, `zf_110_129.png`: the riser, the hard cut and the title chord.
- `assets/02_sound/scripts/a1_env.py` … `a10_timeline.py`: envelopes, spectrograms, bed/foreground split, F0 (pYIN and subharmonic summation), timing/VAD, SFX scans, chroma, timeline.

## Appendix B: Method notes
- **Loudness:** `ffmpeg ebur128=peak=true` (integrated, LRA, true peak), `ebur128=metadata=1` (100 ms momentary and short-term series), `astats`, `silencedetect` at −50/−40/−35/−30/−25/−22 dB.
- **Bed/foreground split:** an STFT (8192/1024 at 44.1 kHz) magnitude median-filtered over 3 s along time gives the stationary bed. The foreground is the residual.
- **F0:** subharmonic summation (8 harmonics) on the bed-subtracted spectrum, kept only where pYIN agrees within 1 semitone. The pad tones at 110 and 220 Hz can still bias some frames.
- **Pauses:** a VAD on the foreground stem at 800 Hz–4.5 kHz, 10 ms frames, adaptive threshold (rolling 3 s max −24 dB). Gaps under 80 ms are merged. Pause per word boundary is the VAD-silent time between consecutive Whisper word starts.
- **Reverb proxy:** speech-band level drop at 30/60/100/150/200 ms after phrase offsets.

## Sources (web, 2026-12-03)
- [ElevenLabs: Prompting Eleven v3](https://elevenlabs.io/docs/best-practices/prompting/eleven-v3) (seen via search summary; the site would not resolve from this session)
- [ElevenLabs: Best practices, controls](https://elevenlabs.io/docs/best-practices/prompting/controls)
- [Runware: Directing ElevenLabs v3 with audio tags](https://runware.ai/docs/models/elevenlabs-v3/guides/directing-with-audio-tags)
- [Artlist: Introducing Eleven v3](https://artlist.io/blog/new-eleven-v3/)
- [MarkTechPost: Best TTS models in 2026](https://www.marktechpost.com/2026/05/30/best-text-to-speech-tts-models-in-2026-a-benchmark-based-comparison/)
- [AI voice model showdown, May 2026](https://www.web3aiblog.com/blog/ai-voice-model-showdown-elevenlabs-openai-cartesia-hume-sesame-may-2026)
- [Murf: Hume AI vs ElevenLabs](https://murf.ai/blog/hume-ai-vs-elevenlabs)
- [DEV: Mastering for Reels/TikTok/Shorts, −14 LUFS](https://dev.to/arthurvalle1_a2586dd2b4bc/mastering-for-reels-tiktok-and-youtube-shorts-the-lufs-14-standard-2ck5)
- [Instagram Reels audio optimization](https://dj-master-web.vercel.app/en/blog/instagram-reels-audio-en)
- [iZotope: Mastering for streaming platforms](https://www.izotope.com/en/learn/mastering-for-streaming-platforms.html)
- [Instagram Help: music for business accounts](https://help.instagram.com/ipad-app/402084904469945)
- [Soundstripe: Royalty-free music for Instagram ads](https://www.soundstripe.com/blogs/royalty-free-music-for-instagram-ads)
- [Epidemic Sound: Brands using music on social media](https://www.epidemicsound.com/blog/brands-using-music-on-social-media/)
- [Third Chair: Meta Sound Collection explained](https://usethirdchair.com/blog/meta-sound-collection-explained-for-brands-and-rights-holders)
