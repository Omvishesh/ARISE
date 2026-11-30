---
name: s4_calculate_baseline
description: Phase 4 — stimulus-level automatic brain–image emotion agreement baseline
type: reference
---

# s4_calculate_baseline.py — Stimulus-Level Automatic Agreement Baseline

> **Terminology note (corrected 2026-10-22, per SIGGRAPH Asia 2026 review feedback, `plan.md` §9):**
> this was previously called the "human physiological baseline" in this doc and elsewhere in the
> project. That name is misleading: nothing here comes from a human-subject study. Both sides of
> the comparison are automatic classifier outputs — the SEED-IV-trained EEG emotion classifier
> (Phase 2) and zero-shot CLIP labels on the stimulus image (Phase 3). The corrected name is the
> **stimulus-level automatic brain–image emotion agreement baseline**, or just "stimulus-agreement
> baseline" for short. It measures classifier-to-classifier agreement, not human affective response.

## Purpose
Computes how often the subject's brain emotion (from Phase 2) matches the stimulus image's emotion (from Phase 3). This establishes the **stimulus-agreement baseline** — the benchmark the generative AI must meet or exceed.

## Where it fits in the pipeline
- **Phase 4** — depends on Phase 2 (s2) and Phase 3 (s3)
- Output defines the **target metric** for Phase 7/8 evaluation
- Result: **42.0% accuracy, 0.273 macro F1**

## Input
- `eeg_imagenet_emotions.json` — 63,850 brain emotion labels (Phase 2)
- `image_stimulus_labels.json` — 3,504 image emotion labels (Phase 3)

## Output
- `baseline_alignment_results.json` — overall accuracy, macro F1, confusion matrix, per-subject breakdown
- Console report with detailed statistics

## How it works

**Matching:** For each of the 63,850 EEG trials, find the corresponding stimulus image's emotion label. Compare brain emotion vs image emotion.

**Metrics computed:**
1. Overall accuracy (brain emotion == image emotion)
2. Macro F1-score (balanced across 3 classes)
3. Weighted F1-score
4. Confusion matrix (rows = image emotion, cols = brain emotion)
5. Per-subject accuracy breakdown (16 subjects)
6. Per-emotion match rates
7. Distribution comparison (brain vs image emotion counts)

## Key Design Decisions

**Why compare brain vs image emotion?**
This answers a narrower, automatic-classifier question: does the SEED-IV-trained EEG emotion classifier's output agree with zero-shot CLIP's label on the stimulus image? The two agree only 42% of the time. This is **not** direct evidence that "brains are noisy" or that any individual trial's physiological response is known — both the 42% figure and any generated image's alignment score are being measured by the same kind of automatic classifier, so this is a same-instrument comparison, not a human-validated ground truth.

**Why is the baseline only 42%?**
Several plausible, non-exclusive factors: (1) the EEG emotion classifier itself is imperfect — ~68% accuracy on its own training distribution, and the SEED-IV→EEG-ImageNet domain shift (film clips vs static images) likely lowers this further here (see `docs/s1b_cbramod_classifier_experiment.md` for one investigation of this), (2) emotional response is genuinely subjective — a "neutral" image of a dog might evoke a positive response in a particular viewer, (3) the image emotion labels (Phase 3) reflect CLIP's zero-shot read of the image's visual framing, not any measured viewer response, (4) the CLIP emotion classifier itself is Neutral-biased (see `docs/CHECKLIST_V2.md` Phase 12), which affects both sides of this comparison similarly. No human affective rating has been collected to disentangle these factors — see `plan.md` §12 for the proposed human study that would.

## Code Structure
- Simple single-function `main()` — no classes, no model
- Loads two JSON files, matches by image name
- Uses sklearn for metrics computation
- Saves results JSON for downstream comparison
