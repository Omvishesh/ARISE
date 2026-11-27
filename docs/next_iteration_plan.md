# ARISE — Model/Training Improvement Plan

**Source:** SIGGRAPH Asia 2026 reviews (4 reviewers: Reject, Reject, Borderline Reject, Reject)
**Goal:** Improve model performance and close evaluation gaps through code changes, new experiments, and retraining.

---

## Core problem to solve

Headline result (52.5% emotion accuracy) is from **Subject 8, 40 trials only**. Cross-subject mean with the current pipeline is **35.9%**, which is *below* the 42.0% baseline — and that number is only reported for the weaker text-prompt path, not the stronger IP-Adapter path. The main modeling goal is closing this gap: get IP-Adapter-based emotion accuracy up and consistent across all 16 subjects, not just the best one.

---

## 1. Run the strong pipeline (IP-Adapter) across all subjects

- [x] Currently only the text-prompt path has been evaluated cross-subject. Run the **IP-Adapter generation + emotion-alignment eval on all 16 subjects** (not just Subject 8), using the same refined embeddings pipeline.
  - **Done (2026-10-05):** `src/s10b_multi_subject_eval_ipadapter.py`. Result: 35.16%±9.58% — statistically indistinguishable from the text-prompt path's 35.94%±7.28%, and below the 42.0% baseline. The Sub8/52.5% headline result does not generalize. See `docs/CHECKLIST_V2.md` Phase 10b.
- [ ] Increase evaluation trial count per subject beyond 40 if compute allows — larger n will also make later significance testing meaningful.
- [x] Log per-subject accuracy, macro F1, and confusion matrices so we can see where the pipeline is failing (which subjects, which emotion classes).
  - Per-subject accuracy/F1 logged in `data/multi_subject_results_ipadapter.json`. Confusion matrices not yet added (only accuracy/F1 per subject currently) — still open.

## 2. Improve the model to raise cross-subject accuracy

- [ ] Investigate why cross-subject accuracy (35.9%) trails single-subject best case (52.5%) — check if this is an ATM encoder quality issue, an ERN generalization issue, or an emotion-classifier domain-shift issue.
- [ ] Try per-subject fine-tuning tweaks (learning rate, epochs, early stopping criteria) for subjects with weak ATM retrieval, since cross-subject variation is noted to correlate with encoder quality.
- [ ] Experiment with ERN architecture/training changes (loss weighting between MSE/cosine/InfoNCE, noise augmentation strength, residual block depth) to see if alignment improves without re-collapsing retrieval performance.
- [ ] Try validating/retraining the SEED-IV emotion classifier with better cross-dataset generalization to EEG-ImageNet (currently trained on film clips, applied to static images — likely domain shift hurting downstream accuracy).
  - **Tried (2026-10-05):** fine-tuned CBraMod (pretrained EEG foundation model) as a replacement — negative result, LOSO accuracy ~48% vs. the existing classifier's 68%. Domain-shift question itself remains open; only this one candidate fix was ruled out. See `docs/s1b_cbramod_classifier_experiment.md`.

## 3. Add ablations to diagnose what the ERN is actually doing

- [x] Add a control: replace ERN-refined embeddings with **random same-class CLIP embeddings** — if accuracy doesn't drop much, ERN may just be regressing to class prototypes rather than preserving subject-specific neural signal.
- [x] Add a control: **averaged class-centroid embeddings** vs. actual per-trial refined embeddings — same purpose.
- [x] Add a control: **nearest-training-image embeddings** as conditioning input, for comparison.
  - **Done (2026-10-06):** `src/s11_ern_ablation_controls.py`, Subject 8 only (40 trials/condition). Mixed result: REFINED (45.0% emo acc) beats random_class/class_centroid (both 35.0%) — evidence against pure class-prototype regression — but is statistically tied with nearest_real (40.0%) at far lower class accuracy (7.5% vs 55%). n=40/single-subject, not yet scaled to all 16 or significance-tested. See `docs/CHECKLIST_V2.md` Phase 11.
  - **Extended + corrected (2026-10-22):** added shuffled_refined, random_gaussian, and true_image (upper bound) controls, plus Cohen's κ and McNemar. Pure noise scores 52.5%; every condition including true_image is at chance (κ ≈ 0); no control differs from REFINED (p ≥ 0.42). The 2026-10-06 "beyond class identity" reading is withdrawn. See Phase 11 and Phase 13b.
- [x] Check whether the emotion classifier is biased toward specific ImageNet categories (run classifier on generated images grouped by class, check for skew).
  - **Done (2026-10-06):** `src/s12_classifier_bias_check.py`, all 640 V2b images. Per-class skew is minimal (1/20 classes >=80%) — but found a bigger issue instead: the classifier is near-uniformly Neutral-biased (64.4% Neutral, only 2.5% Negative pooled across all classes), matching the same bias already present in the real-image classification (s3) that produced the 42.0% baseline (83.9% Neutral there). Baked into both sides of the central comparison, not invalidating it, but a real limitation to state explicitly. See `docs/CHECKLIST_V2.md` Phase 12.

## 4. Add standard reconstruction metrics (code, not new training)

- [x] Compute **CLIP similarity** between generated and stimulus images across all subjects/trials (reuse existing generated images).
  - **Done (2026-10-23):** `src/s14_clip_similarity.py`, V2b all 16 subjects (V2a images no longer on disk). CLIP 2-way 58.6% ± 3.5% (chance 50%, p=7e-8; noise floor 51.9%, true-image ceiling 98.4%). See `docs/CHECKLIST_V2.md` Phase 14.
- [x] Compute **LPIPS** and/or **FID** alongside emotion metrics — currently only emotion accuracy is reported, no standard semantic reconstruction quality metric.
  - **Done (2026-11-05):** `src/s17_lpips_fid.py`, V2b all 16 subjects. LPIPS 2-way 54.0% (p=2e-4), PixCorr ≈ 0, FID 149.3 (real-vs-real reference 60.1). 18/20 generation classes (2 aren't in ILSVRC-1k). See `docs/CHECKLIST_V2.md` Phase 17.
- [x] Add confidence intervals / significance tests (e.g. bootstrap or permutation test) on accuracy comparisons — current n=40 comparisons (52.5% vs 47.5% vs 42.0%) aren't statistically validated.
  - **Done (2026-10-18):** `src/s13_significance_tests.py`. **Major finding, both directions:** (1) cross-subject, both V2a (35.94%) and V2b (35.16%) are *statistically significantly below* the 42.0% baseline (bootstrap 95% CI excludes baseline; t-test/Wilcoxon p<0.02 both). (2) At Subject 8 (n=40), none of the 5 approaches — including the headline 52.5% — differ significantly from baseline (all p>0.2) or from each other (pairwise McNemar p=0.14-0.80). The headline number is not statistically established; the cross-subject underperformance now is. See `docs/CHECKLIST_V2.md` Phase 13.
  - **Reinterpreted (2026-10-22):** `src/s13b_chance_corrected_agreement.py` — the baseline is exactly chance (κ=0.0004) and so is V2b cross-subject (κ=−0.004); the "below baseline" gap is a label-distribution artifact, not worse emotion preservation. See Phase 13b.

## 5. Fix the internal numerical inconsistency

- [x] Reconcile the two reported cosine similarity numbers (0.045 vs 0.142) — check which experimental stage/config each came from, correct wherever the wrong one was reported, and confirm all downstream tables/figures use the corrected number.
  - **Done (verified 2026-10-21):** these are two different metrics, not an error — 0.045/0.087 is the original `s5` encoder's held-out generalization cosine sim (mean/best-subject), 0.142→0.695 is the `s5e` refinement-net's all-trials cosine sim. Every table in `docs/CHECKLIST_V2.md`, `docs/PIPELINE_SUMMARY.md`, `docs/DOCUMENTATION.md`, `docs/s5_train_clip_alignment.md` already tags each number with "(held-out generalization)" or "(refinement-net, all trials)" consistently — confirmed via grep, no stray unlabeled values remain. Checkbox was just never ticked.

## 6. Stretch goal — external baseline comparison

- [x] If time allows, run the public code for the NeurIPS 2024 "Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion" baseline (repo: `ncclab-sustech/EEGImagedecode`) on the same data/metrics for a direct comparison — this is the closest concurrent work and reviewers want to see how ARISE stacks up against it directly.
  - **Done for the encoder (2026-11-05):** `src/s16_external_baseline_atms.py`. Official ATM-S vs. ARISE s5 on the same held-out split and same test: comparable (2-way 64.0% vs 66.6%). Also found the s9 41% top-1 was train-set leakage (held-out 2.7%). Their generation stage is not yet run (needs ViT-H/14 embeddings from pixels). See `docs/CHECKLIST_V2.md` Phase 16.

---

## Suggested execution order

1. Get full 16-subject IP-Adapter eval running end-to-end (item 1) — this exposes the real scope of the accuracy problem.
2. Run ablations (item 3) in parallel — cheap, and tells you *why* accuracy is what it is before you spend time tuning.
3. Us