# FOLD HERE · EP01: budget (generations, money, hours)

**Method:** the planning numbers in 06 §6.1–6.3, applied shot by shot to `shot_list.md`.
- Prices are **estimates from search summaries** (06 §2.2; the master playbook, resolved conflict R1). Vendors re-price often.
- **Track real spend per shot in the genlog** (`EP01_S###_T##_<tool><ver>_<dur>_<aspect>`) and replace these figures after the first week.

---

## 1. Generations by shot type

**Clip lengths requested:** Kling (K) 5 s, with 10 s for S21 only. Omni (O) 6 s. Take counts use the middle of the 06 §6.1 ranges, raised for heroes.

| Type | Shots | Tool | Keyframe candidates | I2V takes per shot | Generated video |
|---|---|---|---|---|---|
| WIDE (moving) | S30, S39, S48, S52 | K | 5 each = 20 | 4 × 5 s | 80 s |
| WIDE (still + 2.5D) | S01, S04, S16, S32, S38, S40, S47 | S (+ K 1 s on S40) | 5 each = 35 | S40 only: 2 × 5 s | 10 s |
| FACE | S07, S12, S15, S24, S42, S44, S50 | K | 6 each = 42 | 6 × 5 s | 210 s |
| FACE long hold | S21 | K | 6 | 6 × 10 s | 60 s |
| MACRO | S36, S37, S41, S49 | K | 4 each = 16 | 3 × 5 s | 60 s |
| MACRO | S09, S10 | O | 4 each = 8 | 3 × 6 s | 36 s |
| MACRO (still) | S13 | S | 4 | — | 0 s |
| HANDS | S03, S17, S26, S28, S29, S33, S35, S54, S55 | K (start + end frames) | 8 × 1.5 (start and end) = 12 each = 108 | 11–12 × 5 s | 520 s |
| PHYS hero | S11, S19, S31, S34, S53 | O | 6 each = 30 | 15 × 6 s | 450 s |
| PHYS standard | S08, S20, S23, S43, S51 | O | 6 each = 30 | 10 × 6 s | 300 s |
| PHYS comp | S45 | C (AE warp) | 2 | — | 0 s |
| UI plates P1–P5 | S02, S05/06, S14, S18/22, S25/26, S27 | K | 2–3 each = 13 | 2 × 5 s | 50 s |
| REUSE | S46 | — | 0 | — | 0 s |
| **Bake-off** (before production) | S03, S11, S21 on both K and O | K + O | (shared) | 5 takes each, per tool | K 75 s + O 90 s |
| **Totals** | 55 shots | | **≈ 314 shot keyframes, plus ≈ 80 golden-set images ≈ 394** | | **K ≈ 1,065 s · O ≈ 876 s · total ≈ 1,940 s** |

**Sense check against 06 §6.1:**
- 06 plans 1,400–1,800 s of video and 250–400 keyframes per episode. EP01 runs about 8% over on video; images (394) sit at the top of the range.
- That is expected for episode 1: there is a bake-off, a new cast and five hero physics shots.
- From EP02, with the golden set built and the fallbacks known, aim for about 1,500 s and about 300 images.

---

## 2. Money

**Unit prices used (all ESTIMATES; verify on the day):**

| Item | Unit | Basis |
|---|---|---|
| Kling 3.0, Pro plan | **≈ $0.10 per generated second** (planning; range $0.07–0.14) | 06 §2.2: Pro is about $37/mo for 3,000 credits. Credits per second for 3.0 at 1080p are not verified, so treat the plan as a floor and expect top-ups. |
| Gemini Omni 1.2 Flash, 1080p | **≈ $0.15/s** (conservative: the 1.1 price) | Search summaries, 2026-11/12: 1.2 Flash is reported at about $0.07/s at 720p. 1080p pricing for 1.2 was not found, so the 1.1 figure of $0.15/s is used. |
| Gemini Omni 1.2 Flash, 720p (budget path) | ≈ $0.07/s plus upscale | Same sources |
| Keyframes (Nano Banana Pro/2 via subscription plus API overage) | $30–80 per episode | 06 §6.2 |

| Line | Recommended path | Budget path |
|---|---|---|
| Kling video: 1,065 s | $107 (range $75–150) | Standard plan plus top-ups: ≈ $75 |
| Omni video: 876 s | 1080p: **$131** | 720p plus a gentle upscale: **$61** |
| Keyframes (≈ 394) | $60 | $20 (app subscription only) |
| **Generation subtotal** | **≈ $298** | **≈ $156** |
| Re-roll reserve, 25% of generation (06 §6.2) | $75 | $39 |
| VO | Human actor, 1.5 h session plus usage for 8 episodes (ESTIMATE: $150–350 per session; get a quote) → **$250** | Your own voice ($0), or ElevenLabs Starter at $6/mo, which requires disclosure |
| Music | Commissioned bed stems plus motif for the season (ESTIMATE: $400–1,000 one-off), amortised over 8 → **$90** | Epidemic or Artlist personal, $10–15 |
| SFX | Own foley plus a library subscription → $15 | Own foley plus Sonniss GDC (free) → $0 |
| Software | Resolve Studio is $295 one-off (not counted per episode). After Effects, if used, is $23/mo. | Resolve free, Figma free, Fusion for comp: $0 |
| Fonts | Recursive, Fraunces, Plex (all OFL): $0 | $0 |
| **EP01 total** | **≈ $750** | **≈ $210** |
| **Steady state (EP04+)** | **≈ $450–550** (≈ 1,500 s; fewer hero shots; VO session per 2 episodes) | **≈ $130–180** |

**Compared with 06 §6.2:**
- 06 gives $300–550 recommended (+30–50% for episode 1, so $390–825) and $120–230 on the budget path. EP01 sits inside both.
- **The biggest swing is the narrator.** A human actor costs about a third of the episode, and it is also the strongest anti-slop signal (06 §2.3). It is worth it.

**What not to cut:**
- the S11 and S31 hero takes (the "can it do it" proof)
- the re-roll reserve
- the voice

**What to cut first if money is tight:**
- S53 in-camera dolly zoom: use the AE two-plate version, saving ≈ $15.
- S43 and S51 Omni generations: use comp ripples and a light wrap, saving ≈ $20.
- Omni at 720p.

---

## 3. Hours (solo creator; 06 §6.3, adjusted for this episode)

| Phase | 06 EP1 range | EP01 estimate | Why it differs |
|---|---|---|---|
| Series bible and golden set (one-off): YOU, DOT and PLEAT sheets, set masters, the floor plan, style frame | 15–25 h | **20 h** | Three character or prop sheets plus 4 set masters |
| Tool bake-off (3 shots × 2 tools) | — | **3 h** | New: the R1 decision |
| Script, scratch VO, lock | 5–7 h | **5 h** | Script is locked (v06), but the scratch read still needs recording |
| Beat board and shot list | 4–5 h | **2 h** | `shot_list.md` is done; only the beat-board thumbnails remain |
| Keyframes plus fixes | 10–14 h | **14 h** | 394 images, many with start/end pairs for hands |
| I2V generation and selects | 12–18 h | **16 h** | Batch K and O queues overnight |
| UI inserts (template build in EP1) | 12–20 h | **9 h** | E-paper is simpler than a chat UI: no cursor, no code scroll, no glow. Build the refresh template once. |
| Comp fallbacks (S31 page turn, S45 warp, S53 dolly zoom, S49 slit) | — | **6 h** | New: planned comp shots |
| VO, sound design, music, mix (including the foley session: peg, duvet room tone, sheet snaps, spoon) | 6–9 h | **10 h** | Foley recording plus the duvet IR |
| Edit, grade (states N0/B1/B2/B3/W), comp fixes | 10–14 h | **13 h** | Five grade states, a crease-glow pass, power windows |
| QC, export, captions, cover, posting, Trial Reels ×3 | 2–3 h | **4 h** | Three hook cuts |
| **Total** | **75–115 h** | **≈ 102 h** (≈ 82 h excluding the bible) | |

**Calendar:**
- Part-time (20 h/week): about **5 weeks** for EP01.
- Full-time (40 h/week): about **2.5 weeks** for EP01, then about 40–45 h per episode from EP04 (06: 35–55 h).
- **Bank EP01–EP03 before launch** (master playbook R10), then release weekly if full-time, or fortnightly with support posts if part-time.
