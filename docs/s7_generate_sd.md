---
name: s7_generate_sd
description: Phase 7 baseline — Stable Diffusion generation from single nearest class predicted by EEG encoder
type: reference
---

# s7_generate_sd.py — Baseline SD Generation

## Purpose
The baseline generation approach: EEG encoder predicts a CLIP embedding, the nearest of 80 class centroids is selected, and Stable Diffusion generates from a text prompt describing that class. Simple and interpretable, but limited by single-class discretization.

## Where it fits in the pipeline
- **Phase 7 baseline** — depends on Phase 5 (encoder)
- Output images evaluated by **Phase 8** (emotion alignment)
- Provides the `synset_to_prompt()` function used by all other generation approaches

## Input
- `checkpoints/eeg_clip_encoder.pt` — best encoder (Subject 8)
- `EEG-ImageNet/dataset/*.pth` — raw EEG trials

## Output
- `generated_images/sd_from_eeg/` — 40 trials × 3 variations + true-class references
- `generation_log.json` — class predictions and prompts per trial

## How it works

```
EEG → encoder → 512D embedding → cosine sim with 80 centroids → argmax → class label
  → "a high quality photo of {class_name}" → SD v1.5 → 512x512 image
```

1. **Collect trials:** 2 trials from each of 20 classes for the target subject (40 total)
2. **Predict class:** Encode EEG, find nearest centroid among 80 class centroids
3. **Generate:** Use SD v1.5 with class-specific text prompt
4. **Also generate** true-class reference images for comparison

## Key Design Decisions

**Why discretize to class labels?**
SD works with text prompts, not raw embeddings. The simplest approach is to find what class the brain signal represents, then describe that class in words.

**The `synset_to_prompt()` mapping:**
Manually curated map from 80 ImageNet synset IDs to natural language descriptions optimized for SD. E.g., `n02099601` → "a golden retriever", not "golden_retriever" (underscores confuse SD).

**Why generate true-class references?**
To distinguish *encoder accuracy* from *generation quality*. If the encoder predicts the wrong class, the generated image will be wrong regardless of SD quality. True-class references show what SD *would* produce with perfect class prediction.

## Code Structure
- `synset_to_prompt()` — 80-entry manual synset→prompt mapping (reused by all s7* scripts)
- `load_encoder()` — loads Phase 5 encoder + metadata
- `collect_diverse_trials()` — memory-efficient trial collection by class
- `predict_classes_from_eeg()` — batch class prediction via centroid matching
- SD pipeline with xformers/attention slicing for T4 GPU compatibility
