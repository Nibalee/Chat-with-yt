# FOLD HERE · EP01: budget (v3, script v08)

**Method:** the planning numbers in 06 §6.1–6.3, applied shot by shot to `shot_list.md` v3.
- **v3 (final pass):** S01b is a crop of S01a and S22 reuses the S20b plate, so neither costs a generation. S52i is a K image-to-video from the existing S46 keyframe: no new keyframes, +30 s of K. The bake-off swaps S20 (now a 1.3 s shot) for S52 (the pull that has to read muted).
- Prices are **estimates from search summaries** (06 §2.2; master playbook R1). Replace them with real spend from the genlog after week 1. Genlog naming: `EP01_S###_T##_<tool><ver>_<dur>_<aspect>`.

**What changed from v1:**
- Four physics shots are now comp-primary (S34 page turn, S43 ripple, S47 mesh pinch, S50 dolly zoom).
- There are 3 fewer hand shots (the thumb wheel is gone; the squeeze and unclip happen under cloth).
- The bake-off now includes the native-9:16 test.
- Together these remove about 250 s of Omni generation.

---

## 1. Generations by shot type

**Clip lengths:** Kling (K) 5 s; Omni (O) 6 s. Takes use the middle of 06 §6.1, raised for heroes.

| Type | Shots | Tool | Keyframes | Takes × length | Generated video |
|---|---|---|---|---|---|
| WIDE (moving) | S01a (S01b is a crop of it), S39, S49 | K | 5 each = 15 | 4 × 5 s | 60 s |
| WIDE (still / 2.5D) | S13, S19, S20b (S22 reuses it), S30, S35, S38, S41, S45 | S | 5 each = 40 | — | 0 s |
| FACE | S03, S10, S12, S20a, S32, S42, S46, S48 | K | 6 each = 48 | 6 × 5 s | 240 s |
| FACE insert | S52i (from the S46 keyframe) | K | 0 | 6 × 5 s | 30 s |
| MACRO | S07, S08 | O | 4 each = 8 | 3 × 6 s | 36 s |
| MACRO | S18, S23 | K | 4 each = 8 | 3 × 5 s | 30 s |
| HANDS | S02, S14, S33, S37, S51, S52 | K (start + end) | 12 each = 72 | 11–12 × 5 s | 345 s |
| PHYS hero | S09, S16, S27, S36 | O | 6 each = 24 | 15 × 6 s | 360 s |
| PHYS standard | S05, S06, S17, S25 | O | 6 each = 24 | 10 × 6 s | 240 s |
| PHYS (K) | S26, S28 | K | 6 each = 12 | 8 × 5 s | 80 s |
| PHYS (comp-primary) | S34, S43, S47, S50 | C (+ 3 O texture takes on S34) | 3 each = 12 | — | 18 s (O) |
| UI plates P1–P6 + box + flap | S04, S11, S15, S21, S24, S29, S31, S40, S44, S53 | K (plates) / still | 18 | 2 × 5 s on 7 plates | 70 s |
| **Bake-off** | S16, S09, S02, S52, on K and O | K + O | (shared) | 5 takes per shot per tool | K 100 s, O 120 s |
| **Totals** | 54 shots + 1 insert | | **≈ 281 shot keyframes + ≈ 80 golden-set ≈ 361** | | **K ≈ 955 s · O ≈ 774 s · ≈ 1,730 s** |

**Sense check:** 06 plans 1,400–1,800 s and 250–400 images per episode. v2 sits inside both ranges; v1 was over.

---

## 2. Money

**Unit prices (ESTIMATES):**

| Item | Unit |
|---|---|
| Kling 3.0 Pro | ≈ $0.10/s (range $0.07–0.14). The plan is about $37/mo for 3,000 credits; credits per second are unverified. |
| Gemini Omni 1.2 Flash, 1080p | ≈ $0.15/s (the 1.1 price; the 1.2 price at 1080p wasn't found) |
| Gemini Omni 1.2 Flash, 720p | ≈ $0.07/s |
| Keyframes | $30–80 per episode (06 §6.2) |

### 2.1 EP01 per-episode costs

| Line | Recommended | Emergency path* |
|---|---|---|
| Kling video, 955 s | $96 (range $67–134) | $67 |
| Omni video, 774 s | $116 at 1080p | $54 at 720p, then upscale |
| Keyframes (≈ 361) | $55 | $20 |
| **Generation subtotal** | **$267** | **$141** |
| Re-roll reserve: **40% on the hero O shots** (S09, S16, S27, S36: $54 → $22), **25% on the rest** ($213 → $53) | **$75** | $39 |
| VO: a human actor, one 1.5 h session (ESTIMATE $150–350; get a quote; may cover 2 episodes) | $250 | $0 (your own voice) |
| SFX: own foley plus a library subscription | $15 | $0 |
| After Effects (comp-primary shots), if used | $23 | $0 (Fusion) |
| **EP01 variable total** | **≈ $630** | **≈ $180** (+ $15 stock music) |

\***The emergency path is not a plan.** TTS plus stock music undercuts the anti-slop position the series rests on (CRITIQUE Test 8). Use it only to finish an episode that has lost its money.

### 2.2 One-off Season 1 costs (paid up front; not amortised over episodes that don't exist yet)

| Item | Cost | Notes |
|---|---|---|
| Commissioned music (bed stems + title motif + radio pastiche) | $400–1,000 (ESTIMATE) | Paid before EP01. If the season stops after EP01, EP01 carries all of it. |
| DaVinci Resolve Studio (optional) | $295 | Free Resolve is enough for EP01 |
| Name searches (USPTO TESS, UK IPO, app stores) | $0 | Do them before launch |

**EP01 cash out, including one-offs (recommended path):** ≈ **$1,030–1,630**.

### 2.3 Season 1 and break-even (07 §5 assumptions; all ESTIMATES)

**Season 1 cash:** EP01 $630 + EP02–EP08 at about $480 each (steady state: about 1,500 s of video, about 300 images, one VO session per 2 episodes) + music $700 ≈ **$4,700**. Time is about 100 + 7 × 45 ≈ **415 hours**.

**Income while Season 1 airs:**
- At 0 → 10K followers, platform payouts are **$0**. 07 §5.2 estimates $0–500 a month, mostly affiliate links and maybe 1–2 small paid spots.
- TikTok Creator Rewards needs 10K followers + 100K views in 30 days. After that it pays an estimated **$0.40–1.00 per 1K qualified views** (07 §5.1), so 1M qualified views ≈ $400–1,000.
- IG has no open Reels payout. YT Shorts pays about $0.03–0.10 per 1K. A long-form season compilation pays about $3–6 per 1K.

**What breaks even on Season 1's $4,700:**
- **About 2–4 tool or brand deals at $750–3,000** each (07 §5.2: deals are 60–80% of income at 10K–100K). This is the realistic route. The behind-the-scenes process clips are the sponsor bait.
- *or* about 5–12M TikTok qualified views across the season, after reaching eligibility.
- *or* a season compilation on YouTube long-form at about 1M views ($3–6K). That is unlikely in season 1.

**Honest framing:** EP01–EP03 are an investment in a portfolio, a cast and a pipeline, not a revenue line. Review spend against follows per reach after EP03 (07 §4.1). If it is below 0.1% on every platform, stop at EP04 rather than finishing the season on the same budget.

---

## 3. Hours (solo; 06 §6.3, adjusted)

| Phase | 06 EP1 range | EP01 v2 | Why |
|---|---|---|---|
| Series bible and golden set | 15–25 h | **20 h** | YOU, DOT and PLEAT (v02, no wheel) sheets; plan v02; 5 set masters including Dot's flat at normal width |
| Tool bake-off (4 shots × 2 tools + the 9:16 test) | — | **4 h** | The R1 go/no-go |
| Script, scratch VO, lock | 5–7 h | **5 h** | v08 is locked; scratch read |
| Beat board | 4–5 h | **2 h** | The shot list exists |
| Keyframes plus fixes | 10–14 h | **12 h** | 361 images |
| I2V generation and selects | 12–18 h | **14 h** | About 1,730 s, batched overnight |
| UI inserts (template build) | 12–20 h | **8 h** | E-paper with no typing and no timer; a refresh template plus 11 screens; the box and flap |
| Comp-primary shots (S34, S43, S45 silhouette, S47 pinch, S50 dolly zoom, S19/S20b/S22 seam glows, S41 recede, the S01b crop) | — | **10 h** | Planned comp, not fixes |
| VO, foley (peg, duvet IR, sheet crack, floor thump, china rattle), music spotting, mix | 6–9 h | **10 h** | |
| Edit, grade (N0/B1/B2/B3/W, inside/outside cuts, crease glow) | 10–14 h | **13 h** | |
| QC, muted 3-viewer test, export, 3 hook cuts, cover, posting | 2–3 h | **5 h** | |
| **Total** | **75–115 h** | **≈ 103 h** (≈ 83 h excluding the bible) | |

**Calendar:**
- Part-time at 20 h/week: about **5 weeks** for EP01.
- Full-time: about 2.5 weeks.
- Steady state: 40–55 h per episode.
- Release cadence follows `publish_kit.md` §5: bank 3, then fortnightly if part-time. **Never promise a date the bank can't keep.**
