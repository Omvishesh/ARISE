---
name: s10_multi_subject_eval
description: Phase 10 — Full 16-subject generation and evaluation using V2a pipeline
type: reference
---

# s10_multi_subject_eval.py — Multi-Subject Generation + Evaluation

## Purpose
The final pipeline step. Generates images for all 16 subjects using the V2a pipeline (refined weighted prompts) and evaluates emotion alignment + class accuracy per subject. Reports mean ± std across subjects for paper-ready statistics.

## Where it fits in the pipeline
- **Phase 10** — depends on Phase 5 (16 encoders), Phase 5e (16 refinement nets), Phase 2 (brain emotions)
- Produces the cross-subject statistics cited in the paper
- Last required step before paper submission

## Input
- `checkpoints/eeg_clip_encoder_sub{0-15}.pt` — 16 per-subject encoders
- `checkpoints/diffusion_prior_sub{0-15}.pt` — 16 refinement nets
- `EEG-ImageNet/dataset/*.pth` — raw EEG trials
- `eeg_imagenet_emotions.json` — brain emotion labels

## Output
- `generated_images/multi_subject/sub{0-15}/` — generated images per subject
- `multi_subject_results.json` — aggregate and per-subject metrics
- Each subject: 20 classes × 2 trials = 40 images

## Pipeline per subject

```
EEG → encoder(sub_N) → 512D → refinement_net(sub_N) → 512D
  → top-5 centroids → weighted prompt → Compel → SD v1.5 → 512x512
```

Then evaluate each generated image:
- **Emotion accuracy:** CLIP zero-shot emotion → compare with brain emotion
- **CLIP class accuracy:** CLIP zero-shot class → compare with true class
- **Encoder Top-1:** centroid matching accuracy

## Results (16 subjects)
- Emotion accuracy: 35.9% ± 7.3% (chance: 33.3%)
- Encoder Top-1: 7.8% ± 5.2% (chance: 1.25%)
- CLIP Class accuracy: 8.3% ± 4.8%

## Key Design Decisions

**SD loaded once, shared across subjects:**
Loading SD v1.5 takes ~20s and ~4GB VRAM. Loading once and reusing for all 16 subjects saves significant time.

**Resume capability:**
Each subject's results are cached to `sub{N}/results.json`. If the script is interrupted and restarted, completed subjects are skipped.

**Two-phase architecture:**
1. **Generation phase:** SD on GPU, CLIP on CPU. For each subject: load encoder → encode → free encoder → generate with SD
2. **Evaluation phase:** Free SD, reload CLIP to GPU. Evaluate all generated images

This avoids simultaneous GPU memory pressure from SD + CLIP + encoder.

**CLIP moved between CPU/GPU:**
CLIP is loaded first (for text feature precomputation), moved to CPU during SD generation, then moved back to GPU for image evaluation. This is the key memory management trick.

## Code Structure
- `build_weighted_prompt()` — shared prompt builder (same as s7b/s7d)
- `classify_image_emotion()` — CLIP zero-shot emotion classification
- `classify_image_class()` — CLIP zero-shot 80-class classification
- Two main loops: generation loop (with SD) → evaluation loop (with CLIP)
- Results aggregated as mean ± std across subjects
