---
name: s5_train_clip_alignment
description: Phase 5 — ATM encoder training for EEG-to-CLIP embedding alignment via InfoNCE
type: reference
---

# s5_train_clip_alignment.py — EEG-to-CLIP Encoder (ATM)

## Purpose
Trains per-subject EEG encoders that map raw EEG signals into CLIP's 512D embedding space. This is the core model — it translates brain activity into a semantic representation that can drive image generation.

## Where it fits in the pipeline
- **Phase 5** — depends on EEG-ImageNet dataset + pre-computed CLIP image embeddings
- Output encoders are used by **Phase 5e** (refinement), **Phase 7** (generation), **Phase 9** (retrieval), and **Phase 10** (multi-subject eval)
- 16 per-subject models trained independently

## Input
- `EEG-ImageNet/dataset/*.pth` — raw EEG trials (62ch x 501 samples @ 1000Hz)
- `checkpoints/clip_image_embeddings.pt` — pre-computed CLIP ViT-B/32 embeddings for all stimulus images

## Output
- `checkpoints/eeg_clip_encoder_sub{0-15}.pt` — 16 per-subject encoder checkpoints
- `checkpoints/eeg_clip_encoder.pt` — copy of best subject's checkpoint
- Best subject (S8): cos (held-out generalization)=0.087, cT1=16.0%, cT5=35.4%
- Mean (16 subjects): cos (held-out generalization)=0.045, cT1=6.95%, cT5=19.3%

## Architecture — ATM (Aligned Thinking Model)

Faithful reproduction of ATM_E from NeurIPS 2024:

```
Raw EEG (62, 501) @ 1000Hz
  → decimate 4× → (62, 126) @ 250Hz
  → baseline correction (subtract first 50ms mean)
  → per-channel z-score normalization

Preprocessed EEG (62, 126)
  → EEGAttention: Transformer(d_model=62, nhead=1, 1 layer)
       operates across TIME (126 steps), each step has 62 channel features
  → subject_wise_linear: Linear(126 → 126) per time step
  → EEGNetv4: Conv2d pipeline
       temporal conv (1, F1=8, kernel=4) → BatchNorm
       depthwise spatial conv (F1, F1*D=160, kernel=(62,1)) → BatchNorm → ELU → AvgPool → Dropout
       separable conv (160 → 160 → F2=160) → BatchNorm → ELU → AvgPool → Dropout
       flatten → (2560,)
  → ResidualProjection: Linear(2560 → 512) + residual MLP + LayerNorm
  → (512,) CLIP-aligned embedding
```

## Loss Function

**Symmetric InfoNCE** with learnable temperature:
```
logits = exp(logit_scale) * (eeg_normalized @ clip_normalized.T)
loss = (CE(logits, labels) + CE(logits.T, labels)) / 2
```

Each EEG embedding is pushed toward its corresponding image's CLIP embedding and away from all other images in the batch. Large batch size (512) is critical — more negatives = stronger contrastive signal.

## Key Design Decisions

**Why per-subject models?**
EEG varies dramatically across individuals. A single model averaging over 16 subjects performs poorly. Per-subject training gives each model the freedom to learn that subject's unique neural patterns.

**Why ATM architecture specifically?**
ATM was the state-of-the-art (NeurIPS 2024) on EEG-to-image retrieval. The key insight is attention across TIME (not channels) — treating the 62 channels as the feature dimension and learning temporal dependencies.

**Why per-image targets (not class centroids)?**
Training against individual image embeddings preserves fine-grained visual information. Class centroids average out intra-class variation that's valuable for generation quality.

**EEG preprocessing pipeline:**
1. **Decimation 4×** (1000→250Hz): Anti-alias FIR filter prevents spectral leakage. Reduces temporal dimension without losing EEG-relevant frequencies (<125Hz).
2. **Baseline correction**: Subtract mean of first 50ms (12 samples at 250Hz). Removes DC offset from electrode-skin impedance.
3. **Per-channel z-score**: Normalizes each electrode to N(0,1). Handles inter-subject amplitude differences.

**Data augmentation:**
- Gaussian noise (std=0.1): Regularization against overfitting to specific trial noise
- Temporal shift (±12ms): Accounts for stimulus-response latency variation
- Channel dropout (10%): Prevents reliance on single electrodes

## Training Details
- **Per-subject split:** 90% train, 10% val (deterministic per seed)
- **Optimizer:** AdamW, lr=3e-4, weight_decay=1e-4
- **Scheduler:** 5-epoch warmup + cosine annealing
- **Early stopping:** Patience=12 eval cycles on class Top-1
- **Epochs:** 40 max
- **Memory-mapped cache:** EEG data preprocessed once, stored as memmap for fast random access

## Code Structure
- `preprocess_eeg()` — decimation + baseline correction + z-score
- `PositionalEncoding` — sinusoidal PE for transformer
- `EEGAttention` — 1-layer transformer across time steps
- `EEGNetv4` — CNN feature extractor (manual implementation of EEGNet)
- `ResidualProjection` — MLP with skip connection to CLIP space
- `EEGCLIPEncoder` — full pipeline combining all components
- `CLIPLoss` — symmetric InfoNCE with learnable temperature
- `EEGCLIPDataset` — memory-mapped dataset with on-the-fly augmentation
