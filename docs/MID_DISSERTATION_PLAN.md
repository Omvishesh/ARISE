# Mid-Dissertation Presentation Plan (2026-10-21 → 2026-11-15)

**Trigger:** M.Tech mid-dissertation presentation on 2026-11-15. 25 working days from today.
**Purpose:** convert the remaining `plan.md` §47 "P0 — Must do" repair-track items into a day-wise
schedule, with built-in checkpoints and fallback rules, so the presentation shows real, defensible
progress even if some stretch items slip.

---

## 0. Where we actually stand right now (audited 2026-10-21)

Against `plan.md` §47 P0 list:

| # | P0 item | Status |
|---|---|---|
| 1 | Reproduce ARISE | ✅ Done (pipeline s1–s13 runs end to end) |
| 2 | Fix numerical inconsistencies | ✅ Done — verified today, was already consistent, just unchecked |
| 3 | All-subject evaluation | ✅ Done (V2a `s10`, V2b `s10b`, 16 subjects each) |
| 4 | Semantic metrics (CLIP-sim/LPIPS/FID) | ❌ Open — see §2 below, real risk on LPIPS/FID |
| 5 | Strong baselines (DreamDiffusion / EEGImagedecode) | ❌ Open — stretch, high effort |
| 6 | ERN ablations | 🟡 Partial — 3/6 of `plan.md` §15's controls done (`s11`) |
| 7 | Controls | 🟡 Partial — same as #6, 2 controls missing, both cheap |
| 8 | Correct affective claims ("human baseline" terminology) | ❌ Open — `plan.md` §9 explicitly flags this as a required fix, not yet applied to docs |

Bonus (beyond P0, reviewer-relevant): significance testing (bootstrap CI, t-test/Wilcoxon, McNemar)
is **already done** (`s13`, Phase 13) — this is the single strongest piece of evidence we have that
the repair track is rigorous, not just re-measured.

**Key fact discovered today, drives the plan below:** we have CLIP *embeddings* for all 3,504 real
stimulus images (`checkpoints/clip_image_embeddings.pt`), but **no raw stimulus JPEGs on disk**
anywhere (checked `EEG-ImageNet/dataset/*.pth` — filenames + EEG + labels only, no pixels). This means:
- **CLIP-sim (generated ↔ stimulus) is doable right now, zero new downloads** — compare generated image's
  CLIP embedding against the cached real embedding directly.
- **LPIPS and FID need real pixels** (Inception/LPIPS backbones run on raw images) — blocked until we
  source the actual JPEGs (**corrected 2026-10-31:** 66/80 synsets, and 18 of the 20 used in generation, are in ILSVRC-1k, so only a small per-file download is needed; awaiting the decision on source and ImageNet terms). Time-boxed below.

---

## 1. What we are committing to achieve by Nov 15

**Minimum committed outcome (will happen barring disaster):**
1. All 8 P0 repair-track items from `plan.md` §47 closed — numeric consistency, all-subject eval,
   full 6/6 control suite, CLIP-sim semantic metric, corrected "human baseline" terminology everywhere,
   plus the significance testing already in hand.
2. One clean master experiment table (`plan.md` §30 format) that is the single source of truth for
   every number in the presentation.
3. A working, time-boxed **preliminary RQ1 seed result** (temporal emotion-change demo on a handful
   of subjects) — small and explicitly labeled "preliminary," but real, so the presentation can show
   the novel track has *started*, not just that the repair track is *finished*.
4. A presentation deck built from (1)–(3), rehearsed at least once.

**Stretch (attempted, each individually droppable without damaging the above):**
5. LPIPS/FID, if real stimulus images can be sourced within a 3-day time-box.
6. A comparison run (or at minimum a qualitative, clearly-labeled comparison) against the NeurIPS 2024
   EEGImagedecode baseline.

**Explicitly NOT attempted before Nov 15:** RQ2/RQ3/RQ4 (temporal transformer, cross-attention spatial
mapping), human affective study. These are the right scope for *after* this presentation — the whole
point of the P0 repair track is that it must be solid before RQ1–RQ4 work is credible. Per `plan.md` §39,
a complete minimum-viable dissertation only needs RQ1 "successfully demonstrated" at some point — not by
Nov 15 — so a *preliminary* RQ1 seed is intentionally the ceiling here, not the floor.

---

## 2. Day-by-day schedule

Each block ends in a checkpoint/buffer day. Rule for every checkpoint: **first use the buffer day to
finish anything behind schedule; if still not done, cut from the stretch list (§1, items 5–6) before
ever touching the consolidation/rehearsal days at the end (Nov 9–14), which are protected.**

### Block A — Close the cheap repair-track gaps (Days 1–5, Oct 21–25)

| Day | Date | Task |
|---|---|---|
| 1 | Oct 21 | Rename "human physiological baseline" → "stimulus-level automatic brain–image emotion agreement baseline" everywhere in `docs/` (per `plan.md` §9). Cheap, mechanical, but reviewer-flagged directly — do first so every later slide/table uses correct language from the start. — **Done (2026-10-22):** renamed across `README.md`, `CLAUDE.md`, all `docs/*.md`, and user-facing strings (prints, figure legends, comments) in `src/*.py`. Internal code identifiers (`HUMAN_BASELINE` constant, `human_baseline` JSON key) intentionally left unchanged — not a claim, just plumbing, and renaming the JSON key would require regenerating existing result files for no narrative benefit. Also used the `CLAUDE.md` success-criterion section to state the Phase 13 finding plainly: the 52.5% headline is not statistically significant and cross-subject performance is significantly below baseline — so future sessions don't re-introduce the old framing. |
| 2 | Oct 22 | Add the 2 missing ERN ablation controls from `plan.md` §15 to `s11`: Control 3 (random/perturbed CLIP embedding) and Control 5 (true-image CLIP embedding, upper bound). Reuses existing `s11` infra, Sub8 only, ~40 trials/condition like the existing 3. |
| 3 | Oct 23 | Run the 2 new controls, update `docs/CHECKLIST_V2.md` Phase 11 with the full 6-control table (plan.md §15 is now fully covered — controls 1/2/4 already done, 3/5/6 added here, 6 ≈ existing V2a-vs-V2b text-prompt comparison). — **Days 2–3 done together (2026-10-22).** Added 3 controls (shuffled_refined, random_gaussian, true_image on 28/40 trials — 12 stimulus embeddings missing), plus Cohen's κ, and a new `s13b` for κ on the s4 baseline and V2b cross-subject. **Finding that reshapes the presentation:** the emotion metric is at chance everywhere — baseline κ=0.0004, V2b κ≈0, true-image upper bound κ≈0, and pure noise scores the 52.5% headline. See Phase 13b and §4 below. |
| 3½ | Oct 23 | *(Inserted, used the day gained.)* Label-source diagnostic `s13c` — **Done (2026-10-23):** both brain (s2) and image (s3) emotion labels fail validation. See Phase 13c and §4. |
| 4 | Oct 24 | Write `s14_clip_similarity.py`: CLIP cosine similarity between each generated image and its cached real-stimulus embedding, across all 16 subjects × both V2a/V2b image sets (reuses the 640+640 images already on disk — no generation needed). — **Done (2026-10-23, a day early):** V2b only (V2a images aren't on disk). Added CLIP 2-way identification and Sub8 control references. V2b 2-way 58.6% (p=7e-8, all 16 subjects > chance); noise 51.9%, true-image 98.4%. See Phase 14. |
| 5 | Oct 25 | **Checkpoint.** Finish anything slipped from Days 1–4. Update `next_iteration_plan.md` checkboxes for items 3/6/7 (controls) and start item 4 (CLIP-sim done, LPIPS/FID still open). |

### Block B — Semantic metrics: source images, then LPIPS/FID (Days 6–11, Oct 26–31)

| Day | Date | Task |
|---|---|---|
| 6 | Oct 26 | Attempt to source raw JPEGs for the ~80 synsets referenced in the EEG-ImageNet trials (full-ImageNet mirrors/torrents, since filenames are outside the 1000-class ILSVRC set). |
| 7 | Oct 27 | Continue sourcing if needed. **Hard stop at end of today for a go/no-go call** — this is a 2-day time-box, not open-ended. |
| 8 | Oct 28 | **Decision point.** If images obtained: verify filename matching against `clip_image_embeddings.pt` keys, spot-check a few. If not obtained: write up the blocker in `docs/CHECKLIST_V2.md` (licensing/availability, not a methods failure) and move LPIPS/FID to "future work" in the deck — do not let this slip into Block C. | — **Resolved 2026-11-05:** images obtained via Kaggle (ILSVRC-2012 train). 66/80 synsets, and 18/20 generation classes, available; filename match verified by CLIP embedding (cos 0.9999). |
| 9 | Oct 29 | If unblocked: implement LPIPS (paired generated-vs-stimulus) across available subjects. If blocked: start Block C early (buffer gained). |
| 10 | Oct 30 | If unblocked: implement FID (distributional, Inception features) over the generated-image set vs. real-image set. If blocked: continue Block C. | — **Done 2026-11-05 (with Day 9):** `s17` LPIPS/PixCorr/FID, Phase 17. |
| 11 | Oct 31 | **Checkpoint/buffer.** Absorb slippage. Update `next_iteration_plan.md` item 4 fully (checked, or checked-with-documented-limitation). |

### Block C — RQ1 preliminary seed (Days 12–15, Nov 1–4)

This is the one new-model task in the whole 25 days — deliberately small in scope (per `plan.md` §39,
RQ1 only needs to be "demonstrated," and a *preliminary* version is the explicit target for this
presentation, not a finished one).

| Day | Date | Task |
|---|---|---|
| 12–14 | Oct 31 | **Done early, together (2026-10-31), to recover Oct 24–30, which were missed:** `s15_rq1_temporal_seed.py`, all 15 SEED-IV subjects instead of 2–4, plus a small causal Transformer. Transformer 61.4% vs. smoothed 57.8% vs. independent 52.0% vs. permuted floor 32.4% (window accuracy). ΔE(t) not validated. See Phase 15. Original rows kept below for reference. |
| 12 | Nov 1 | **Re-scoped 2026-10-23 (Phase 13c): use SEED-IV, not EEG-ImageNet** — the s2 labels on EEG-ImageNet aren't stimulus-driven, while SEED-IV has validated clip-level emotion labels and minutes-long continuous trials (a natural fit for temporal dynamics). Pick 2–4 SEED-IV subjects. Segment each trial into ~2s windows (`plan.md` §25 Step 1). Reuse the existing `s1`/`s2` emotion-classifier architecture on each window independently (no new model yet) — this alone gives a per-window emotion sequence. |
| 13 | Nov 2 | Compute ΔE(t) = ‖E(t) − E(t−1)‖ across windows per trial (`plan.md` §25 Step 5). Plot a handful of trajectories. |
| 14 | Nov 3 | Compare independent-window classification against a trivial temporal baseline (e.g. majority-vote smoothing) — this is the "key experiment" framing from `plan.md` §25 Step 6, done at minimal scope (not the full Transformer yet). |
| 15 | Nov 4 | **Checkpoint.** Assess whether the preliminary result is presentable (even a null/noisy result is fine and honest — the point is showing the pipeline exists and runs, mirroring exactly how the P0 repair track itself started). Write up 1 page for the deck. If this slipped, Day 15 is the hard stop — do not borrow from Block D. | — **Done (2026-11-05):** `docs/RQ1_PRELIMINARY_SUMMARY.md`. |

### Block D — Stretch: external baseline attempt (Days 16–19, Nov 5–8)

| Day | Date | Task |
|---|---|---|
| 16 | Nov 5 | Clone/set up `ncclab-sustech/EEGImagedecode` (NeurIPS 2024), check its data/dependency requirements against what we have. | — **Status (2026-11-05):** the repo moved to `ncclab-sustech/EEG_Image_decode` (cloned to `../external/`, MIT). Its generation pipeline needs ViT-H/14 embeddings of the stimulus pixels, so it's blocked on the same ImageNet decision as Block B. Its ATM-S encoder hardcodes 63 ch / 250 samples / 1024-d, so it needs small shape adaptations to run on EEG-ImageNet (62 ch, 512-d ViT-B/32). Running external code needs the user's go-ahead (the auto-mode classifier blocked it). Note: ARISE `s5` is itself a reimplementation of ATM. |
| 17 | Nov 6 | Attempt a run on a comparable subset (same subject/split logic where possible). | — **Done early (2026-11-05):** official ATM-S ran on our exact held-out split (Phase 16). Comparable to ARISE (held-out 2-way 64.0% vs 66.6%). **Side finding:** the s9 41% retrieval top-1 was train-set leakage (held-out 2.7%). The run succeeded, so the Day 18 'cite only' fallback isn't needed for the encoder; their generation stage stays future work. |
| 18 | Nov 7 | **Hard stop.** If a real run isn't working, fall back to a clearly-labeled qualitative table citing their reported numbers alongside ours, explicitly marked "not reproduced, cited from paper" — per `plan.md` §13's warning not to compare only headline numbers copied from papers, so this fallback must be framed as a limitation, not a result. | — **Not needed:** the real run succeeded (Phase 16). |
| 19 | Nov 8 | **Checkpoint.** Lock final scope for the presentation — everything not done by end of today is explicitly marked "future work," nothing more is attempted. | — **Done 2026-11-25 (presentation postponed):** scope locked. In: Phases 13b–18 (incl. the held-out refined re-test, Phase 18, and the FID reference). Future work: affect-validated stimuli + human ratings (A2), ΔE(t) validation, RQ2–RQ4, ATM-S generation stage (ViT-H). |

### Block E — Consolidation and presentation (Days 20–25, Nov 9–14) — protected, not compressible

| Day | Date | Task |
|---|---|---|
| 20 | Nov 9 | Build the master experiment matrix (`plan.md` §30 table format) from everything in `docs/CHECKLIST_V2.md` — this becomes the presentation's central table. | — **Done 2026-11-25:** `docs/MASTER_EXPERIMENT_TABLE.md`. |
| 21 | Nov 10 | Build supporting figures/plots (accuracy-vs-baseline with CIs, ERN ablation bar chart, RQ1 trajectory plot, control-suite table). | — **Done 2026-11-25:** `src/s19_make_figures.py` → `docs/figures/f1–f4` (κ emotion vs. RQ1; content controls CLIP/LPIPS; retrieval held-out vs. train; RQ1 accuracy + valence trajectories). |
| 22 | Nov 11 | Draft the deck: rejection → what reviewers flagged → what was fixed (P0, with evidence) → honest negative finding (cross-subject underperformance, statistically confirmed) → RQ1 preliminary seed → what's next (RQ2–RQ4, human study). | — **Done 2026-11-25:** 14-slide deck with speaker notes, now kept as Markdown in `docs/MID_DISSERTATION_DECK.md` (18 slides after the 2026-11-27 update; the web version was removed). Placeholders: guide name, date, timeline. |
| 23 | Nov 12 | Fill in speaker notes, tighten narrative, cut anything not load-bearing. | — **Notes drafted 2026-11-25** with the deck; tightening is left for the user's pass. |
| 24 | Nov 13 | Full run-through (timed), get feedback if advisor/peer available. |
| 25 | Nov 14 | Final polish from feedback. Buffer for anything unexpected. |
| — | Nov 15 | **Presentation.** *(Postponed as of 2026-11-25; new date TBD.)* |

---

## 3. Flexibility rules (if a day's outcome isn't as expected)

1. **Checkpoints absorb slippage first.** Every block above ends in a buffer/checkpoint day — use it
   before deciding anything is actually behind.
2. **Cut order under real time pressure** (most to least disposable): external baseline (Block D) →
   LPIPS/FID (Block B, Days 9–10) → RQ1 depth (keep *a* result even if small, per `plan.md` §39's
   "minimum viable" framing — never cut RQ1 to zero) → anything in Block A (should never slip, all cheap).
3. **Block E (Nov 9–14) is never compressed to make room for earlier slippage.** A finished, honest
   presentation on less material beats an unfinished one with more. If Block A–D work isn't done by
   Nov 8, it is marked "in progress / future work" in the deck, not rushed.
4. **A negative or null result is a valid outcome, not a failure to fix.** The whole repair-track
   narrative (Phase 10b, 11, 12, 13) is built on honestly-reported negative/weak results — the RQ1
   preliminary seed should be held to the same standard. Do not spend checkpoint time trying to make
   a weak RQ1 result "look better"; spend it making sure the finding is correctly characterized.
5. **If image-sourcing (Block B, Days 6–8) succeeds early**, the freed time rolls into Block C (RQ1)
   first, then Block D (external baseline) — in that order, since RQ1 is required-committed and the
   baseline is stretch.

---

## 4. Plan impact of the 2026-10-22 chance-level finding (decided 2026-10-23)

Phase 13b showed the emotion-agreement metric is at chance everywhere (baseline κ=0.0004, V2b
cross-subject κ≈0, true-image upper bound κ≈0). Implications for the remaining schedule:

- **Presentation narrative changes.** The strongest mid-dissertation story is no longer "results
  are lower than claimed" but "a systematic re-evaluation found the original affective metric
  cannot measure what it claims — here is the evidence, and here is the redesigned evaluation."
  This is a stronger, more defensible position than any accuracy number, and it directly motivates
  `plan.md` §10–12.
- **Diagnostics run (2026-10-23, `s13c`, Phase 13c) — both label sources fail.** (a) s2 brain
  labels have zero inter-subject reliability (split-half r=−0.02, Fleiss κ=−0.004): they track subject
  identity and subject-specific session drift, not the image. (b) s3 CLIP labels don't track human
  valence norms (ρ=−0.05 vs. Warriner; missile/revolver/shark ≈0% Negative). **Decision:** Block C
  is re-scoped to SEED-IV (row 12 updated); the deck presents "both affective instruments fail
  validation" as a finding, with the redesigned evaluation (`plan.md` §10–12) as the fix.
- *(Original proposal, now done:)* **Two cheap diagnostics worth adding before Block B** (≈1 day, no generation): localize *which*
  label source is broken — (a) do s2 brain labels vary with stimulus class / image at all (e.g.
  per-image label consistency across subjects); (b) do s3 CLIP labels agree with any external
  affective rating for overlapping images.
- **RQ1 (Block C) depends on the s1/s2 emotion classifier.** If diagnostic (a) shows the brain
  labels carry no stimulus-related signal on EEG-ImageNet, a per-window version of the same
  classifier inherits that problem — RQ1's preliminary seed should then be framed around SEED-IV
  (where the classifier is validated, 68% LOSO) rather than EEG-ImageNet.
- **Semantic metrics (Block B) are unaffected** — the class-side instrument works (Phase 11:
  true_image 67.9% class accuracy vs. noise 0%), so CLIP-sim/LPIPS/FID remain meaningful.
