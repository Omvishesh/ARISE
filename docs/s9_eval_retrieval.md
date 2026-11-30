---
name: s9_eval_retrieval
description: Phase 9 — Image retrieval evaluation matching ATM paper protocol (200-way, N-way)
type: reference
---

# s9_eval_retrieval.py — Image Retrieval Evaluation

## Purpose
Evaluates the EEG encoder on a 200-image retrieval task, matching the ATM paper's evaluation protocol. Given an EEG trial, ranks all 200 pool images by cosine similarity and reports Top-1, Top-5, and N-way accuracy.

## Where it fits in the pipeline
- **Phase 9** — depends on Phase 5 (encoder), optionally Phase 5e (refinement)
- Provides direct comparison numbers against ATM paper results
- Reveals the refinement tradeoff: refinement helps generation but hurts retrieval

## Input
- `checkpoints/eeg_clip_encoder_sub{0-15}.pt` — per-subject encoders
- `checkpoints/diffusion_prior_sub{0-15}.pt` — optional refinement nets
- `checkpoints/clip_image_embeddings.pt` — CLIP image embeddings
- `EEG-ImageNet/dataset/*.pth` — raw EEG trials

## Output
- `retrieval_results.json` — per-subject and aggregate retrieval metrics
- Console comparison against ATM paper numbers

## Evaluation Protocol

**Pool construction:** 200 images: up to 50 target images (ones the subject actually saw) + 150 distractors (random other images). This ensures enough distractors for meaningful retrieval.

**Top-K accuracy:** Given an EEG embedding, rank all 200 pool images by cosine similarity. Check if the correct image is in the top 1 or top 5.

**N-way accuracy:** Pick 1 correct + (N-1) random distractors. The embedding must pick the correct one. Averaged over 50 random draws. Tests: 2-way, 4-way, 10-way, 50-way.

## Encoder Versions Supported

- `"original"` — raw s5 encoder
- `"v4"` — s5d encoder with classification head
- `"refined"` — s5 encoder + s5e refinement net (default)

## Key Results

**⚠ Corrected 2026-11-05 (Phase 16):** s9 drew its test trials from all of a subject's trials, ~90% of which s5 trained on. On s5's own held-out split, the same encoders score **2.7% ± 1.5% top-1** (chance 0.5%), 66.6% 2-way, vs. 44.7% top-1 on training trials. The numbers below measure memorisation, not decoding, and the 41%→19% refinement comparison was also run on training trials. See Phase 16.

**Refinement tradeoff discovered here:**
- Original encoder: Top-1 ~41%, Top-5 ~65%
- Refined encoder: Top-1 ~19%, Top-5 ~44%

Refinement collapses embeddings toward class centroids (great for generation, bad for per-image retrieval). This is the paper's key insight.

**ATM paper comparison (THINGS-EEG2):**
- ATM: Top-1=26.1%, 2-way=94.9%, 4-way=87.9%
- Ours: different dataset (EEG-ImageNet vs THINGS-EEG2), so not directly comparable, but protocol matches

## Code Structure
- `preprocess_eeg()` — same preprocessing as s5
- `load_encoder()` — loads encoder + optional refinement net by version
- `n_way_accuracy()` — Monte Carlo N-way classification (50 random draws)
- Per-subject loop: load trials → load encoder → build pool → evaluate
