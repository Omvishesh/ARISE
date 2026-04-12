---
name: s8c_visual_comparison
description: Phase 8c — CLIP-based visual class accuracy and side-by-side comparison grids
type: reference
---

# s8c_visual_comparison.py — Visual Class Accuracy & Comparison

## Purpose
Uses CLIP to classify what each generated image actually looks like (independently of what the encoder predicted). Creates side-by-side comparison grids showing original stimulus, generated image, and true-class SD reference.

## Where it fits in the pipeline
- **Phase 8c** — depends on Phase 7 (generated images)
- Distinguishes *encoder prediction accuracy* from *visual class accuracy* (what does the image actually depict?)

## Input
- Generated images from V1 weighted, V2 refined, and V2 IP-Adapter approaches
- `generation_log.json` from each approach

## Output
- `visual_comparison/comparison_{approach}.png` — side-by-side grids
- `visual_comparison/visual_comparison_results.json` — CLIP class accuracy

## How it works

**CLIP class accuracy:** For each generated image, computes CLIP similarity against text prompts for all 80 classes ("a photo of a golden retriever", etc.). The top-1 predicted class is compared to the true class.

**Comparison grids:** 4-column layout per trial:
1. Original stimulus image (from EEG-ImageNet)
2. Generated image (from EEG)
3. True-class SD reference (what SD produces with perfect class info)
4. Text info: true class, CLIP classification, encoder match, CLIP match

## Key Design Decisions

**Why CLIP class accuracy separately from encoder accuracy?**
Encoder accuracy measures whether the encoder predicted the right class. CLIP visual accuracy measures whether the generated image *looks like* the right class. They can differ — the encoder might predict "dog" correctly, but SD might generate a poorly recognizable dog that CLIP classifies as "cat".

**Three metrics compared per approach:**
- Encoder Top-1: what the encoder predicted
- CLIP Visual Top-1: what the generated image looks like
- CLIP Visual Top-5: whether the correct class is in CLIP's top-5 for the image

## Code Structure
- `clip_classify_image()` — zero-shot CLIP classification against 80 class text embeddings
- `create_comparison_grid()` — PIL-based grid with 4 columns per trial
- `get_original_image()` — finds stimulus image from EEG-ImageNet by synset
