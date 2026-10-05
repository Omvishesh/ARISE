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

- [ ] Add a control: replace ERN-refined embeddings with **random same-class CLIP embeddings** — if accuracy doesn't drop much, ERN may just be regressing to class prototypes rather than preserving subject-specific neural signal.
- [ ] Add a control: **averaged class-centroid embeddings** vs. actual per-trial refined embeddings — same purpose.
- [ ] Add a control: **nearest-training-image embeddings** as conditioning input, for comparison.
- [ ] Check whether the emotion classifier is biased toward specific ImageNet categories (run classifier on generated images grouped by class, check for skew).

## 4. Add standard reconstruction metrics (code, not new training)

- [ ] Compute **CLIP similarity** between generated and stimulus images across all subjects/trials (reuse existing generated images).
- [ ] Compute **LPIPS** and/or **FID** alongside emotion metrics — currently only emotion accuracy is reported, no standard semantic reconstruction quality metric.
- [ ] Add confidence intervals / significance tests (e.g. bootstrap or permutation test) on accuracy comparisons — current n=40 comparisons (52.5% vs 47.5% vs 42.0%) aren't statistically validated.

## 5. Fix the internal numerical inconsistency

- [ ] Reconcile the two reported cosine similarity numbers (0.045 vs 0.142) — check which experimental stage/config each came from, correct wherever the wrong one was reported, and confirm all downstream tables/figures use the corrected number.

## 6. Stretch goal — external baseline comparison

- [ ] If time allows, run the public code for the NeurIPS 2024 "Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion" baseline (repo: `ncclab-sustech/EEGImagedecode`) on the same data/metrics for a direct comparison — this is the closest concurrent work and reviewers want to see how ARISE stacks up against it directly.

---

## Suggested execution order

1. Get full 16-subject IP-Adapter eval running end-to-end (item 1) — this exposes the real scope of the accuracy problem.
2. Run ablations (item 3) in parallel — cheap, and tells you *why* accuracy is what it is before you spend time tuning.
3. Us