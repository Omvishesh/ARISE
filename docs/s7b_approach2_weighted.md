---
name: s7b_approach2_weighted
description: Approach 2 — Weighted multi-class SD prompts from top-K predicted classes
type: reference
---

# s7b_approach2_weighted.py — Weighted Multi-Class Prompts

## Purpose
Instead of picking the single nearest class, uses top-5 predicted classes weighted by similarity scores to create a blended SD prompt. This captures uncertainty in the encoder's prediction.

## Where it fits in the pipeline
- **Phase 7 approach 2** — depends on Phase 5 (encoder)
- Evaluated in **Phase 8** (emotion alignment)
- Best V1 approach for class accuracy

## Pipeline

```
EEG → encoder → 512D → cosine sim with 80 centroids → top-5 classes + weights
  → SD prompt: "a high quality photo of (shark:0.4) (stingray:0.3) (dolphin:0.2) ..."
  → Compel prompt weighting → SD v1.5 → 512x512 image
```

**Prompt weighting:** SD supports `(word:weight)` syntax via the Compel library. Weights are normalized to sum to ~1.5 (empirically good range for SD).

## How it works

1. Load encoder (supports both original s5 and v4 classifier variant)
2. For each EEG trial, compute similarity to all 80 centroids
3. Take top-5 classes, normalize weights, build weighted prompt string
4. Generate with Compel-weighted SD prompt (falls back to raw prompt if Compel unavailable)
5. Also generate true-class reference for comparison

## Key Design Decisions

**Why top-5 instead of top-1?**
The encoder's top-1 accuracy is only ~16% (Subject 8). But the correct class is in the top-5 ~35% of the time. By weighting multiple classes, the prompt captures this uncertainty — even if the top prediction is wrong, the correct class's weight may still influence the image.

**Weight normalization to 1.5:**
SD prompt weights above ~2.0 cause artifacts. Below ~0.5 they have no effect. Normalizing the top-5 to sum to 1.5 keeps all weights in the effective range.

**Dual encoder support:**
Automatically detects whether the checkpoint is from s5 (original) or s5d (with classifier). For the classifier variant, wraps `forward()` to return only the CLIP embedding.

## Code Structure
- `synset_to_label()` — converts synset to short label for prompt building
- `build_weighted_prompt()` — creates weighted prompt from similarity scores
- SD generation with optional Compel prompt weighting
