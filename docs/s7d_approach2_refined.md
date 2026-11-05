---
name: s7d_approach2_refined
description: V2a — Weighted prompts with refined embeddings (best overall approach for generation)
type: reference
---

# s7d_approach2_refined.py — V2a Refined Weighted Prompts

## Purpose
Combines the weighted prompt approach (s7b) with the embedding refinement network (s5e). The refinement net boosts cosine similarity (Sub8, refinement-net, all trials) from ~0.179 to ~0.695, producing much more accurate class predictions and therefore better prompts.

## Where it fits in the pipeline
- **Phase 7 approach V2a** — depends on Phase 5 (encoder) + Phase 5e (refinement)
- **Best approach for class accuracy** among all tested methods
- Evaluated in **Phase 8b** (emotion alignment V2)
- Used for **Phase 10** (multi-subject evaluation) across all 16 subjects

## Pipeline

```
EEG → original encoder → 512D (cos~0.179, refinement-net baseline, all trials)
  → refinement net → 512D (cos~0.695, refinement-net, all trials)
  → cosine sim with 80 centroids → top-5 classes + weights
  → weighted SD prompt → Compel → SD v1.5 → 512x512 image
```

## How it works

Same as s7b, but with refinement inserted between encoder and centroid matching:

1. Load original encoder (Subject 8 by default) + refinement net
2. For each trial: encode EEG → refine embedding → match to centroids
3. Track cosine similarity before/after refinement for logging
4. Build weighted prompt from refined similarity scores
5. Generate with Compel-weighted SD prompt

## Results (Subject 8, 40 trials)
- Top-1 accuracy: improved over V1 (better class predictions from higher cos sim)
- Emotion accuracy: 42.5% (exceeds stimulus-agreement baseline of 42%)
- This became the standard approach used for multi-subject evaluation

## Key Design Decisions

**Why refined embeddings + text prompts (not IP-Adapter)?**
Refined embeddings projected to centroids give crisp class labels → specific text prompts → SD generates recognizable objects. IP-Adapter with refined embeddings (s7e) produces softer, less class-specific images that score better on emotion but worse on class accuracy.

**Memory-efficient trial collection:**
Uses `.reverse()` + `.pop()` pattern to free each trial's memory immediately after processing, critical for running all 16 subjects without OOM.

## Code Structure
- Loads encoder from `eeg_clip_encoder_sub{N}.pt` + refinement from `diffusion_prior_sub{N}.pt`
- `refine_embedding()` imported from s5e — applies refinement with noise_idx=0 (clean input)
- Otherwise identical pipeline to s7b
