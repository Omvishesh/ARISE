# Next Steps — Remaining Work

Updated after multi-subject evaluation (2026-04-11).

---

## Completed

- [x] **Embedding Refinement Network** — CosSim (Sub8, refinement-net, all trials) 0.179 → 0.695 (+289%)
- [x] **V2a Refined Prompt generation** — Emotion Acc 47.5%, CLIP Top-1 10.0%
- [x] **V2b IP-Adapter generation** — Emotion Acc 52.5% (best), CLIP Top-1 2.5%
- [x] **CLIP visual class accuracy eval** (s8c) — compared all approaches
- [x] **Side-by-side comparison grids** — original stimulus vs generated vs true-class

---

## Pending (in order)

### ~~1. Rerun s9 Retrieval Eval with Original Encoder~~ DONE
- **Result:** Top-1=41.0% ± 11.2%, Top-5=64.0% ± 11.7%, 2-way=92.7%, 10-way=75.3%
- Competitive with ATM paper (26.1% Top-1 on THINGS-EEG2, different dataset)

### ~~2. Train Refinement Net for All 16 Subjects~~ DONE
- **Result:** All 16 subjects trained. Mean CosSim (refinement-net, all trials) 0.1424 → 0.6734 (+373%)
- Every subject converges to ~0.64-0.70 regardless of baseline strength
- Checkpoints: `checkpoints/diffusion_prior_sub{0-15}.pt`

### ~~3. Run s9 with Refined Embeddings~~ DONE
- **Result:** Refined embeddings hurt retrieval (Top-1: 41.0% → 19.1%) despite higher cosine sim (refinement-net, all trials) (0.142 → 0.673)
- **Cause:** Mode collapse — refinement maps all embeddings to a narrow region, losing discriminative power
- **Conclusion:** Use original encoder for retrieval, refined for generation/emotion. This is a useful ablation for the paper.

### ~~4. Multi-Subject Generation + Evaluation~~ DONE
- **Script:** `s10_multi_subject_eval.py`
- **Result (16 subjects, V2a refined prompts, 20 classes × 2 trials each):**
  - Emotion Accuracy: **35.9% ± 7.3%** (range: 17.5% – 45.0%)
  - Emotion Macro F1: **0.264 ± 0.058**
  - Encoder Top-1: **7.8% ± 5.2%** (range: 0.0% – 17.5%)
  - CLIP Class Accuracy: **8.3% ± 4.8%** (range: 0.0% – 15.0%)
- **Best subjects:** Sub2 (45% emotion, 15% CLIP class), Sub10/11 (45% emotion)
- **Output:** `generated_images/multi_subject/sub{0-15}/`, `multi_subject_results.json`

---

## Optional Improvements (if time permits)

### 5. Add MSE Loss to Encoder Training (from IJCAI DWT paper)
- **Effort:** Low (5-line change)
- **What:** Add `MSE(predicted_embedding, target_CLIP_embedding)` to s5 training
- **Why:** Could improve the base encoder, which would then improve refinement too
- **Impact:** Unknown — refinement net already compensates for encoder weakness

### 6. Longer Encoder Training (200 epochs)
- **Effort:** Low (config change)
- **What:** Train encoder for 200 epochs instead of 40
- **Why:** NECOMIMI paper trains for 200 epochs

### 7. Fix IP-Adapter Class Accuracy
- **Effort:** Medium
- **What:** IP-Adapter generates realistic images but wrong classes (2.5% CLIP Top-1). Could try:
  - Hybrid: IP-Adapter for image style/emotion + text prompt for class content
  - Higher IP-Adapter scale or different IP-Adapter model
  - Use class prediction as text prompt alongside embedding conditioning
- **Why:** Would give best of both worlds (emotion + class accuracy)

### 8. DWT Preprocessing (from IJCAI paper)
- **Effort:** High
- **Impact:** Unknown

### 9. Text-Mediated Alignment (from Arxiv paper)
- **Effort:** High
- **Impact:** Unknown

### 10. NERV Dual-Pathway Conv (from NECOMIMI paper)
- **Effort:** High
- **Impact:** Low-Medium (marginal gain in paper)

---

## Decision Log

| Date | Decision | Result |
|---|---|---|
| 2026-04-06 | Tried 3 alt architectures (DE+MLP, Conformer, DE+Conformer) | All worse than ATM |
| 2026-04-06 | Tried cross-subject pretraining | Hurt performance (Sub8: 10.86% vs 16.00%) |
| 2026-04-06 | Added classification aux loss (v4) | +12% mean cT1, but hurt emotion alignment |
| 2026-04-06 | Tried aggressive augmentation + high lambda (v5) | Hurt performance (Sub8: 10.57%) |
| 2026-04-07 | Reviewed 3 papers (IJCAI DWT, Arxiv semantic, JMIR NECOMIMI) | Identified refinement + IP-Adapter as key improvements |
| 2026-04-08 | Full DDPM diffusion prior (from pure noise) | Failed catastrophically (-95% CosSim) |
| 2026-04-08 | Embedding Refinement Network (residual correction) | **+289% CosSim, Sub8 (refinement-net, all trials) (0.179→0.695)** |
| 2026-04-09 | V2a: Refined prompt generation | **Emotion 47.5%, CLIP Top-1 10.0%** |
| 2026-04-09 | V2b: IP-Adapter + refinement | **Emotion 52.5% (best), CLIP Top-1 2.5%** |
| 2026-04-09 | Decided to use original encoder (not v4) for V2 | v4 had worse emotion alignment despite better Top-5 |
| 2026-04-09 | Report both V2a and V2b in paper | V2a best for class, V2b best for emotion |
| 2026-04-11 | Trained refinement for all 16 subjects | Mean CosSim (refinement-net, all trials) 0.142→0.673 (+373%), consistent across all subjects |
| 2026-04-11 | Tested refined embeddings for retrieval | Hurts retrieval (41%→19% T1) — mode collapse. Use original for retrieval. |
| 2026-04-11 | Multi-subject generation + eval (all 16 subjects) | Emotion 35.9%±7.3%, Encoder T1 7.8%±5.2%, CLIP Class 8.3%±4.8% |
| 2026-10-05 | Tried replacing Phase 1 classifier with fine-tuned CBraMod (pretrained EEG foundation model) to address SEED-IV→EEG-ImageNet domain shift | **Negative.** Linear probe (frozen backbone) 48.4%±6.3% LOSO, full fine-tune (1 fold) 47.3% — both well below the 68.06%±7.03% baseline. Kept Phase 1 CNN. See `docs/s1b_cbramod_classifier_experiment.md` |
| 2026-10-05 | Ran V2b (IP-Adapter) emotion-alignment eval across all 16 subjects (previously only Sub8/40 trials) | **Negative — important.** 35.16%±9.58%, statistically indistinguishable from V2a's 35.94%±7.28% and below the 42.0% baseline. IP-Adapter's single-subject advantage (52.5%) does not generalize cross-subject. See `docs/CHECKLIST_V2.md` Phase 10b |
| 2026-10-06 | ERN ablation controls (random-class/centroid/nearest-real vs. refined embedding), Sub8 only | Mixed. REFINED (45.0%) beats pure class-identity controls (35.0%) — not simple class-prototype regression — but ties with nearest-real-image retrieval (40.0%) at much lower class accuracy. n=40, not yet significance-tested. See `docs/CHECKLIST_V2.md` Phase 11 |
| 2026-10-06 | Checked CLIP emotion classifier for per-class ImageNet bias (640 V2b images) | Per-class skew minimal, but found the classifier is near-uniformly Neutral-biased (64.4% Neutral, 2.5% Negative pooled) — matches the same bias already in s3's real-image classification (83.9% Neutral). Affects both sides of the central comparison; a real limitation, not a differential confound. See `docs/CHECKLIST_V2.md` Phase 12 |
| 2026-10-18 | Added significance testing (bootstrap CIs, t-test/Wilcoxon, McNemar) on all central accuracy comparisons | **Major, both directions.** Cross-subject: V2a and V2b are both *statistically significantly below* the 42.0% baseline (p<0.02). Subject 8: the headline 52.5% is NOT statistically significant vs. baseline (p=0.201) or vs. other approaches (all pairwise p>0.14) at n=40. See `docs/CHECKLIST_V2.md` Phase 13 |
| 2026-10-22 | Completed the `plan.md` §15 control suite (added shuffled_refined, random_gaussian, true_image to `s11`) and added chance-corrected agreement (Cohen's κ) — `s13b` for the s4 baseline and V2b cross-subject | **Critical — changes how every emotion result should be read.** Pure noise scores 52.5% at Sub8 (= the headline). The 42.0% baseline is exactly chance (κ=0.0004, n=55,925); V2b cross-subject is chance (κ=−0.004, CI [−0.049, 0.036]); even generating from the true stimulus embedding is chance (κ=−0.06). The emotion metric has no measurable signal anywhere, so the core question can't be answered with the current labels. Corrects the 2026-10-06 ERN reading and the 2026-10-18 "significantly below baseline" reading (both were label-distribution artifacts). See `docs/CHECKLIST_V2.md` Phases 11, 13, 13b |
| 2026-10-31 | RQ1 preliminary seed on SEED-IV (`s15`): 2 s windows, 15-fold LOSO, independent vs. causal smoothing vs. causal Transformer, label-permutation floor, ΔE(t), inter-subject correlation | **Positive, preliminary.** Window accuracy: permuted 32.4% (κ≈0), independent 52.0%, smoothed 57.8%, Transformer 61.4% (κ=0.395; vs. smoothed +3.6 pts, p=0.015; n.s. at clip level). Valence trajectories are reliable across subjects (ISC +0.155, null ≈0), unlike the EEG-ImageNet labels. ΔE(t) itself is not validated (ISC ≈0). See `docs/CHECKLIST_V2.md` Phase 15 |
| 2026-10-23 | CLIP similarity / CLIP 2-way identification (`s14`), generated vs. real stimulus, V2b all 16 subjects + Sub8 controls | **Positive, modest.** Valid instrument (true_image 98.4% 2-way, noise 51.9%). V2b = 58.6% ± 3.5% 2-way (all 16 subjects > 50%, p=7e-8), small image-specific component beyond class (55.7%, p≈0.02). Far from the ceiling: class-oracle controls reach 95%, so EEG content decoding is the bottleneck, not generation. See `docs/CHECKLIST_V2.md` Phase 14 |
| 2026-10-23 | Label-source diagnostic (`s13c`) — which leg of the κ≈0 result is broken? No generation; inter-subject reliability of s2 brain labels (all 16 subjects saw the same 4,000 images) + s3 CLIP labels vs. Warriner human valence norms | **Both are broken.** Brain labels have zero inter-subject reliability (split-half r=−0.02, Fleiss κ=−0.004); they track subject identity and subject-specific session drift, not the stimulus. CLIP labels don't track human valence (ρ=−0.05 vs. Warriner; missile/revolver/shark ≈0% Negative). Consequence: the emotion question needs a new brain-side *and* image-side measure, and RQ1's preliminary seed moves to SEED-IV. See `docs/CHECKLIST_V2.md` Phase 13c |
| 2026-10-22 | Renamed "human (physiological) baseline" → "stimulus-agreement baseline" everywhere in docs, README, CLAUDE.md, and user-facing src/ strings, per `plan.md` §9 (reviewers explicitly flagged the old name as a false human-study claim) | No experimental change — a documentation/terminology correction. Internal code identifiers left as-is (not reader-facing). See `docs/s4_calculate_baseline.md` for the full rationale note and `docs/MID_DISSERTATION_PLAN.md` Block A Day 1 |
