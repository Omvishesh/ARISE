---
name: s4_calculate_baseline
description: Phase 4 — Human physiological baseline measuring brain-image emotion alignment
type: reference
---

# s4_calculate_baseline.py — Human Physiological Baseline

## Purpose
Computes how often the subject's brain emotion (from Phase 2) matches the stimulus image's emotion (from Phase 3). This establishes the **human physiological baseline** — the benchmark the generative AI must meet or exceed.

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
This answers a fundamental question: when you look at a "positive" image, does your brain actually respond positively? The answer is only 42% of the time — brains are noisy. Any generated image that achieves 42%+ alignment is doing as well as the real stimulus did.

**Why is the baseline only 42%?**
Three factors: (1) EEG is noisy — the emotion classifier has 68% accuracy at best, (2) emotional response is subjective — a "neutral" image of a dog might feel positive to a dog lover, (3) the image emotion labels (Phase 3) reflect the image's *framing*, not the viewer's response.

## Code Structure
- Simple single-function `main()` — no classes, no model
- Loads two JSON files, matches by image name
- Uses sklearn for metrics computation
- Saves results JSON for downstream comparison
