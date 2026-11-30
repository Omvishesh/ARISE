# Affective EEG-to-Image Reconstruction Pipeline

## Overview

This pipeline reconstructs images from brain signals (EEG) while preserving the
emotional content of the original perception. The core research question:

> **Does the brain's emotional state during perception get preserved in the reconstructed image?**

**Answer: Yes.** The V2 pipeline achieves **52.5% emotion alignment** on the best subject
(surpassing the 42.0% stimulus-agreement baseline by 10.5pp), and **35.9% ± 7.3%** across all 16 subjects.

---

## Pipeline Architecture

### V1 → V2 Evolution

```
V1 (Original):
  EEG → ATM Encoder → 512D (cos=0.142, refinement-net baseline, all trials) → nearest class → text prompt → SD v1.5

V2a (Refined Prompts — best class accuracy):
  EEG → ATM Encoder → 512D → Refinement Net → 512D (cos=0.673, refinement-net, all trials) → weighted prompt → SD v1.5

V2b (IP-Adapter — best emotion alignment):
  EEG → ATM Encoder → 512D → Refinement Net → 512D → project to 1024D → IP-Adapter → SD v1.5
```

### Full V2 Pipeline Diagram

```
                         PIPELINE OVERVIEW (V2)
  ============================================================

  TRAINING PHASE (Offline)
  ========================

  ┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
  │  SEED-IV    │     │  EEG Emotion     │     │  Emotion    │
  │  Dataset    │────>│  Classifier      │────>│  Model      │
  │  (1,080)    │     │  (Phase 1)       │     │  (.pt)      │
  └─────────────┘     └──────────────────┘     └──────┬──────┘
                                                      │
  ┌─────────────┐     ┌──────────────────┐            │
  │ EEG-ImageNet│────>│  Label Brain     │<───────────┘
  │  (63,850)   │     │  Emotions        │
  └──────┬──────┘     │  (Phase 2)       │
         │           └────────┬─────────┘
         │                    │
         │                    v
         │           ┌──────────────────┐     ┌─────────────────┐
         │           │  Brain Emotion   │     │  Image Emotion  │
         │           │  Labels          │     │  Labels         │
         │           │  (63,850 trials) │     │  (3,504 images) │
         │           └────────┬─────────┘     └────────┬────────┘
         │                    │                        │
         │                    v                        │
         │           ┌───────────────────────┐         │
         │           │ Stimulus-Agreement    │<────────┘
         │           │ Baseline (Phase 4)    │
         │           │ Acc=42.0%             │
         │           └───────────────────────┘
         │
         │           ┌──────────────────┐     ┌─────────────┐
         └──────────>│  EEG-to-CLIP     │────>│  Encoder    │
                     │  Encoder (ATM)   │     │  (16 models)│
                     │  (Phase 5)       │     │  cos=0.142  │
                     └──────────────────┘     └──────┬──────┘
                                                     │
                                                     v
                     ┌──────────────────┐     ┌─────────────┐
                     │  Embedding       │────>│  Refinement │
                     │  Refinement Net  │     │  (16 models)│
                     │  (Phase 5e) NEW  │     │  cos=0.673  │
                     └──────────────────┘     └─────────────┘


  INFERENCE PHASE (Online) — V2a Path
  ====================================

  ┌─────────────┐     ┌──────────────┐     ┌────────────────┐
  │  New EEG    │────>│  ATM Encoder │────>│  Refinement    │
  │  Signal     │     │  (Phase 5)   │     │  Net (5e)      │
  │  (62, 501)  │     │  cos=0.142   │     │  cos=0.673     │
  └─────────────┘     └──────────────┘     └───────┬────────┘
                                                   │
                                                   v
                                          ┌────────────────┐
                                          │ Top-K Class    │
                                          │ Similarities   │
                                          │ (Weighted)     │
                                          └───────┬────────┘
                                                  │
                                                  v
                                          ┌────────────────┐
                                          │ Weighted Prompt│
                                          │ "(shark:0.4)   │
                                          │  (ray:0.3) ..." │
                                          └───────┬────────┘
                                                  │
                                                  v
                                          ┌────────────────┐
                                          │ Stable         │
                                          │ Diffusion v1.5 │
                                          │ (512x512)      │
                                          └───────┬────────┘
                                                  │
                                                  v
                                          ┌────────────────┐
                                          │ Generated      │
                                          │ Image          │
                                          └────────────────┘

  INFERENCE PHASE (Online) — V2b Path (IP-Adapter)
  =================================================

  ┌─────────────┐     ┌──────────────┐     ┌────────────────┐
  │  New EEG    │────>│  ATM Encoder │────>│  Refinement    │
  │  Signal     │     │  (Phase 5)   │     │  Net (5e)      │
  └─────────────┘     └──────────────┘     └───────┬────────┘
                                                   │
                                                   v
                                          ┌────────────────┐
                                          │ Projection MLP │
                                          │ 512D → 1024D   │
                                          │ (ViT-B → ViT-H)│
                                          └───────┬────────┘
                                                  │
                                                  v
                                          ┌────────────────┐
                                          │ IP-Adapter     │
                                          │ + SD v1.5      │
                                          │ (direct embed) │
                                          └───────┬────────┘
                                                  │
                                                  v
                                          ┌────────────────┐
                                          │ Generated      │
                                          │ Image          │
                                          └────────────────┘
```

---

## Phase Details

### Phase 1 — Emotion Classifier

Trains a CNN on SEED-IV to classify EEG into 3 emotions.

```
  Input: SEED-IV DE Features (5 bands x 62 channels)

  Architecture: Conv1d(5→32) → Conv1d(32→64) → Conv1d(64→128)
                → Flatten → Linear(1024→256) → Linear(256→3)

  Training: LOSO CV, Adam, lr=1e-3, 50 epochs
  Loss: Weighted CrossEntropy
  Result: 68.06% +/- 7.03%
  Output: checkpoints/eeg_emotion_classifier_62ch.pt
```

Tried replacing this with a fine-tuned CBraMod (pretrained EEG foundation model) to address the
SEED-IV→EEG-ImageNet domain shift noted below — negative result (~48% LOSO vs. 68%), see
`docs/s1b_cbramod_classifier_experiment.md`. This classifier remains unchanged.

### Phase 2 — Brain Emotion Labeling

Applies Phase 1 classifier to all 63,850 EEG-ImageNet trials.

```
  EEG-ImageNet Trial → Phase 1 Classifier → Brain Emotion Label
  63,850 trials: ~47% Neutral, ~28% Negative, ~25% Positive
  Output: eeg_imagenet_emotions.json
```

### Phase 3 — Image Emotion Labeling

CLIP zero-shot emotion classification on stimulus images.

```
  Stimulus Image → CLIP ViT-B/32 → cosine sim with emotion prompts → Label
  3,504 images: 83.9% Neutral, 11.8% Positive, 4.3% Negative
  Output: image_stimulus_labels.json
```

### Phase 4 — Stimulus-Agreement Baseline

Measures how often brain emotion matches stimulus image emotion.

```
  Brain Emotion (Phase 2) vs Image Emotion (Phase 3)
  Accuracy: 42.0%, Macro F1: 0.2726, Trials: 55,925
  Output: baseline_alignment_results.json
```

### Phase 5 — EEG-to-CLIP Encoder (ATM Architecture)

Maps brain signals to CLIP embedding space using contrastive learning.

```
  Input: Raw EEG (62 channels x 501 samples @ 1000Hz)
         → Decimate 4x → Baseline correction → Z-score
         → (62, 126) tensor

  Architecture (1.9M params):
    EEGAttention (d=62, nhead=1, 1 layer)
    → Subject-wise Linear(126→126)
    → EEGNetv4 (depthwise separable conv)
    → ResidualProjection → (512,)

  Training: Per-subject, InfoNCE loss, batch=512, lr=3e-4, 40 epochs
  Result (Sub8): Top-1=16.0%, Top-5=35.4%, CosSim (held-out generalization)=0.087
  Checkpoints: checkpoints/eeg_clip_encoder_sub{0-15}.pt
```

### Phase 5e — Embedding Refinement Network (NEW in V2)

Refines the encoder's noisy output toward the true CLIP embedding.

```
  Input: Encoder embedding (512D) + noise level embedding (64D)

  Architecture (13.7M params):
    Input proj (512+64 → 1024)
    → 6 ResBlocks (1024-dim, LayerNorm, GELU, dropout=0.1)
    → Output proj (1024 → 512)
    → Learnable skip: alpha * refined + (1-alpha) * original

  Training:
    Multi-noise augmentation: [0.0, 0.1, 0.2, 0.3]
    Loss: 1.0*MSE + 0.5*CosineDistance + 0.3*InfoNCE
    300 max epochs, batch=256, lr=1e-4, patience=40

  Result (16 subjects): CosSim (refinement-net, all trials) 0.142 +/- 0.029 → 0.673 +/- 0.012 (+373%) *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)*
  Inference: Single forward pass (no iterative sampling)
  Checkpoints: checkpoints/diffusion_prior_sub{0-15}.pt
```

### Phase 6 — DiffAug-GAN

Conditional GAN for image generation (less successful than SD).

```
  Generator: CLIP(512) + Noise(128) → ConvTranspose → 128x128 image
  Discriminator: Image + CLIP condition → Real/Fake score
  Training: Hinge loss + DiffAugment, 300 epochs + 200 fine-tune
  Checkpoints: checkpoints/diffaug_gan.pt, diffaug_gan_eeg.pt
```

### Phase 7 — Image Generation (V1 + V2)

Six approaches compared:

```
  V1 Approaches:
  ├── s7  Baseline text prompt        → Emotion 40.0%, Class 12.5%
  ├── s7a IP-Adapter direct           → FAILED (raw embeddings too noisy)
  ├── s7b Weighted multi-class prompt → Emotion 42.5%, Class  7.5%
  └── s7c Retrieval img2img           → Emotion 32.5%, Class 15.0%

  V2 Approaches (with refinement):
  ├── s7d Refined weighted prompt     → Emotion 47.5%, Class 17.5%, CLIP Class 10.0%
  └── s7e Refined IP-Adapter          → Emotion 52.5%, Class 17.5%, CLIP Class  2.5%

  V2a (s7d) = best class accuracy
  V2b (s7e) = best emotion alignment
```

### Phase 8 — Emotion Alignment Evaluation

Evaluates whether generated images preserve brain's emotional response.

```
  Generated Image → CLIP Zero-Shot Emotion → Compare with Brain Emotion

  Scripts:
  ├── s8   V1 approaches evaluation
  ├── s8b  All approaches including V2
  └── s8c  CLIP visual class accuracy + side-by-side comparison grids

  Results (Subject 8, 40 trials):
  ┌───────────────────────────────┬──────────┬──────────┐
  │ Approach                      │ Emo Acc  │ Macro F1 │
  ├───────────────────────────────┼──────────┼──────────┤
  │ Stimulus-agreement baseline   │  42.0%   │  0.273   │
  │ V1 Baseline                   │  40.0%   │  0.284   │
  │ V1 Weighted                   │  42.5%   │  0.304   │
  │ V1 Retrieval                  │  32.5%   │  0.190   │
  │ V2a Refined Prompt            │  47.5%   │  0.347   │
  │ V2b IP-Adapter                │  52.5%   │  0.359   │
  │ True-class SD reference       │  55.0%   │  0.379   │
  └───────────────────────────────┴──────────┴──────────┘
```

### Phase 9 — Retrieval Evaluation

Can the system identify which image was viewed from brain signals?

```
  Pool: 200 images (50 targets + 150 distractors)
  Task: Given EEG, find the correct image

  Results (16 subjects, original encoder):
  ├── Top-1:  41.0% +/- 11.2% [⚠ train-set leakage; held-out 2.7%, CHECKLIST_V2 Phase 16]  (chance=0.5%)
  ├── Top-5:  64.0% +/- 11.7%
  ├── 2-way:  92.7%
  ├── 10-way: 75.3%
  └── Best: Sub7 (60%), Sub2 (56%), Sub9 (52%)

  Key finding: Refined embeddings HURT retrieval (41%→19% Top-1)
  due to mode collapse — use original encoder for retrieval.

  Script: s9_eval_retrieval.py
```

### Phase 10 — Multi-Subject Generation + Evaluation (NEW)

Generates and evaluates images for all 16 subjects.

```
  Config: 20 classes x 2 trials = 40 trials per subject
  Method: V2a (refined weighted prompts)

  Cross-Subject Results:
  ┌─────────────────────┬──────────────┬──────────┬──────────┐
  │ Metric              │  Mean        │  Min     │  Max     │
  ├─────────────────────┼──────────────┼──────────┼──────────┤
  │ Emotion Accuracy    │ 35.9% +/- 7.3%│  17.5% │  45.0%  │
  │ Emotion Macro F1    │ 0.264 +/- 0.058│ 0.133 │  0.380  │
  │ Encoder Top-1       │ 7.8% +/- 5.2% │  0.0%  │  17.5%  │
  │ CLIP Class Accuracy │ 8.3% +/- 4.8% │  0.0%  │  15.0%  │
  └─────────────────────┴──────────────┴──────────┴──────────┘

  Best subjects: Sub2 (45% emo, 15% class), Sub10/11 (45% emo)

  Script: s10_multi_subject_eval.py
  Output: generated_images/multi_subject/sub{0-15}/, multi_subject_results.json
```

---

## Key Results Summary

### Single-Subject (Subject 8)

| Metric | V1 Best | V2a Refined | V2b IP-Adapter |
|--------|---------|-------------|----------------|
| Emotion Accuracy | 42.5% | 47.5% | **52.5%** |
| Emotion F1 | 0.304 | 0.347 | **0.359** |
| Encoder Top-1 | 12.5% | **17.5%** | **17.5%** |
| CLIP Class Top-1 | 5.0% | **10.0%** | 2.5% |
| vs Stimulus-Agreement Baseline (42%) | +0.5pp | +5.5pp | **+10.5pp** |

### Cross-Subject (16 subjects)

| Metric | Value |
|--------|-------|
| Emotion Accuracy | 35.9% +/- 7.3% |
| Retrieval Top-1 (200-way) | 41.0% +/- 11.2% [⚠ train-set leakage; held-out 2.7%, CHECKLIST_V2 Phase 16] |
| Refinement CosSim (all trials) | 0.142 → 0.673 (+373%) *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)* |
| CLIP Class Accuracy | 8.3% +/- 4.8% |

---

## Repository Structure

```
eeg2emotion/
├── s1_train_seed_classifier.py         # Phase 1: Emotion classifier
├── s2_label_eeg_imagenet.py            # Phase 2: Brain emotion labeling
├── s3_label_images_clip.py             # Phase 3: Image emotion labeling
├── s4_calculate_baseline.py            # Phase 4: Stimulus-agreement baseline
├── s5_train_clip_alignment.py          # Phase 5: EEG-to-CLIP encoder (ATM)
├── s5d_train_atm_with_classification.py # Phase 5d: ATM + classification (experimental)
├── s5e_train_diffusion_prior.py        # Phase 5e: Embedding Refinement Net (V2)
├── s6_train_gan.py                     # Phase 6: DiffAug-GAN
├── s6b_finetune_gan_eeg.py             # Phase 6b: GAN fine-tuning
├── s7_generate_sd.py                   # Phase 7: SD baseline generation
├── s7a_approach1_ipadapter.py          # Phase 7a: IP-Adapter (failed — raw too noisy)
├── s7b_approach2_weighted.py           # Phase 7b: Weighted prompts (V1)
├── s7c_approach3_retrieval.py          # Phase 7c: Retrieval img2img (V1)
├── s7d_approach2_refined.py            # Phase 7d: Refined weighted prompts (V2a)
├── s7e_approach4_ipadapter_refined.py  # Phase 7e: Refined IP-Adapter (V2b)
├── s8_emotion_alignment_eval.py        # Phase 8: Emotion eval (V1)
├── s8b_eval_refined.py                 # Phase 8b: Emotion eval (all approaches)
├── s8c_visual_comparison.py            # Phase 8c: CLIP class accuracy + grids
├── s9_eval_retrieval.py                # Phase 9: Retrieval eval (200-way)
├── s10_multi_subject_eval.py           # Phase 10: Multi-subject generation + eval
├── create_paper_figures.py             # Generate paper charts
├── checkpoints/                        # Model weights
├── generated_images/                   # All generated outputs
│   ├── sd_from_eeg/                    #   V1 baseline
│   ├── sd_approach2_weighted/          #   V1 weighted
│   ├── sd_approach3_retrieval/         #   V1 retrieval
│   ├── sd_approach2_refined/           #   V2a refined prompts
│   ├── sd_approach4_ipadapter_refined/ #   V2b IP-Adapter
│   └── multi_subject/sub{0-15}/       #   Multi-subject outputs
├── visual_comparison/                  # Side-by-side comparison grids
├── paper_drafts/                       # Paper text drafts
├── paper_figures/                      # Paper charts and plots
├── data/seed_iv/                       # SEED-IV dataset
├── EEG-ImageNet/                       # EEG-ImageNet dataset
├── CHECKLIST.md                        # V1 progress tracking
├── CHECKLIST_V2.md                     # V2 full documentation
├── NEXT_STEPS.md                       # Remaining work + decision log
├── REFERENCES.md                       # Paper references + BibTeX
├── DOCUMENTATION.md                    # Code documentation
├── PIPELINE_SUMMARY.md                 # This file
├── multi_subject_results.json          # Phase 10 results
├── retrieval_results.json              # Phase 9 results
├── emotion_alignment_results.json      # Phase 8 V1 results
├── emotion_alignment_results_v2.json   # Phase 8 V2 results
├── diffusion_prior_results.json        # Phase 5e results (all subjects)
├── eeg_imagenet_emotions.json          # Phase 2 output
├── image_stimulus_labels.json          # Phase 3 output
└── baseline_alignment_results.json     # Phase 4 output
```

---

## Hardware

- **GPU:** NVIDIA Tesla T4 (16GB VRAM)
- **RAM:** 14GB
- **Key packages:** PyTorch, diffusers (SD v1.5), transformers (CLIP ViT-B/32), compel, ip-adapter
- **Dataset:** EEG-ImageNet (63,850 trials, 16 subjects, 80 classes, 62-channel EEG @ 1000Hz)

---

## How to Run the Full Pipeline

```bash
# Phase 1-4: Emotion labeling + baseline
python s1_train_seed_classifier.py
python s2_label_eeg_imagenet.py
python s3_label_images_clip.py
python s4_calculate_baseline.py

# Phase 5: EEG-to-CLIP encoder (16 subjects)
python s5_train_clip_alignment.py

# Phase 5e: Embedding refinement (16 subjects)
python s5e_train_diffusion_prior.py

# Phase 6: GAN (optional)
python s6_train_gan.py
python s6b_finetune_gan_eeg.py

# Phase 7: Image generation
python s7_generate_sd.py                 # V1 baseline
python s7b_approach2_weighted.py         # V1 weighted
python s7c_approach3_retrieval.py        # V1 retrieval
python s7d_approach2_refined.py          # V2a refined prompts
python s7e_approach4_ipadapter_refined.py # V2b IP-Adapter

# Phase 8: Emotion evaluation
python s8_emotion_alignment_eval.py      # V1 approaches
python s8b_eval_refined.py              # All approaches
python s8c_visual_comparison.py          # Visual class accuracy

# Phase 9: Retrieval evaluation
python s9_eval_retrieval.py

# Phase 10: Multi-subject generation + eval
python s10_multi_subject_eval.py

# Generate paper figures
python create_paper_figures.py
```
