# Literature References — Affective EEG-to-Image Reconstruction

Papers reviewed during development, organized by relevance to our pipeline.

---

## Core Architecture Papers

### 1. ATM — Attention-based Temporal Module for EEG-to-CLIP Alignment
- **Full Title:** *Learning Robust Deep Visual Representations from EEG Brain Recordings*
- **Key Contribution:** EEGAttention → EEGNetv4 → ResidualProjection → CLIP-space encoder, per-subject training with InfoNCE loss
- **Dataset:** THINGS-EEG2 (200 classes, 10 subjects)
- **Results:** Top-1=26.13%, Top-5=55.32%, 2-way=94.92%, 4-way=87.91% (200-image retrieval)
- **Our Usage:** Base encoder architecture (s5_train_clip_alignment.py). Our best per-subject result: Sub8 Top-1=16.86% on 80-class EEG-ImageNet.
- **Note:** Their dataset (THINGS-EEG2) has 200 diverse object classes; ours (EEG-ImageNet) has 80 ImageNet synsets — not directly comparable.

### 2. DreamDiffusion — EEG-guided Image Generation
- **Full Title:** *DreamDiffusion: Generating High-Quality Images from Brain EEG Signals*
- **Key Contribution:** Masked signal pre-training on large EEG corpus → fine-tune CLIP alignment → Stable Diffusion with IP-Adapter conditioning
- **Dataset:** EEG-ImageNet (same as ours)
- **Our Usage:** Inspired the overall pipeline structure (EEG → CLIP-space → diffusion generation). Our Phase 7 approaches build on their generation strategy.

### 3. EEG2Image — Conditional Image Generation from EEG
- **Full Title:** *EEG2Image: Image Reconstruction from EEG Brain Signals*
- **Key Contribution:** Early work on using EEG signals to condition image generation models
- **Our Usage:** Background reference for the EEG-to-image reconstruction problem formulation.

---

## Encoder Improvement Papers (Reviewed for Insights)

### 4. IJCAI 2025 — DWT-based EEG Visual Decoding
- **Full Title:** *DWT-Based Spatial-Frequency Feature Enhancement for EEG-Based Visual Decoding*
- **Source:** IJCAI 2025
- **Key Contributions:**
  - Discrete Wavelet Transform (DWT) preprocessing instead of raw EEG
  - Category-aware clustering loss (pulls same-class embeddings together, pushes different apart)
  - MSE loss as additional regression signal alongside InfoNCE
  - Combined loss: InfoNCE + MSE + category-aware clustering
- **Results:** Improves over ATM baseline on THINGS-EEG2
- **Applicable Insights:**
  - **MSE loss** — easy to add, directly pushes embeddings toward target CLIP vectors (not just contrastively)
  - **Category-aware clustering** — useful when class labels are available (we have 80 synsets)
  - DWT preprocessing may help but requires recomputing all caches

### 5. Arxiv — Semantic Prompt EEG Decoding
- **Full Title:** *Semantic-Prompted EEG-to-Image Generation via Brain-Visual Alignment*
- **Source:** arXiv preprint
- **Key Contributions:**
  - Uses semantic prompts (text descriptions) as auxiliary training signal
  - Bridges EEG-CLIP gap with text-mediated alignment
  - Multi-modal contrastive learning (EEG ↔ image ↔ text triplets)
- **Applicable Insights:**
  - Text-mediated training could help when direct EEG→image alignment is noisy
  - Our class labels could serve as weak text supervision

### 6. NECOMIMI/NERV — JMIR Dual-Pathway EEG Encoder
- **Full Title:** *NECOMIMI: Neural-Cognitive Multimodal EEG-Informed Image Generation*
- **Source:** JMIR (Journal of Medical Internet Research)
- **Key Contributions:**
  - **NERV encoder:** dual-pathway convolution (spatial→temporal + temporal→spatial concatenated), transformer with cross-attention and class token, MLP projector
  - **Diffusion prior network:** 6-layer U-Net that denoises EEG embeddings toward clean CLIP embeddings (2-stage approach)
  - **IP-Adapter conditioning:** feeds cleaned embeddings directly to SDXL Turbo instead of converting to text prompts
  - Training: 200 epochs, batch=1024, AdamW, lr=0.0002, InfoNCE
- **Results:** Top-1=27.9%, 2-way=94.8%, 4-way=86.8% (200-image retrieval, THINGS-EEG2)
- **Applicable Insights:**
  - **Diffusion prior (highest priority):** train a denoiser on encoder output → dramatically cleans embeddings before feeding to SD
  - **IP-Adapter generation:** avoids lossy class-prediction → text-prompt step entirely
  - **Longer training (200 epochs):** our 60-epoch runs may not have converged
  - **Larger effective batch (1024):** gradient accumulation can simulate this on T4
  - Dual-pathway conv is interesting but marginal gain over ATM (27.9% vs 26.1%)

---

## Summary Table

| # | Paper | Encoder | Loss | Generation | Top-1 (200-way) | Emotion Acc | Dataset |
|---|---|---|---|---|---|---|---|
| 1 | ATM | EEGAttention+EEGNetv4 | InfoNCE | — | 26.13% | — | THINGS-EEG2 |
| 4 | IJCAI DWT | DWT+spatial-freq | InfoNCE+MSE+clustering | — | ~28% | — | THINGS-EEG2 |
| 6 | NECOMIMI | NERV dual-pathway | InfoNCE | Diffusion prior+IP-Adapter+SDXL | 27.9% | — | THINGS-EEG2 |
| — | **Ours V2a** | ATM+RefinementNet | InfoNCE→MSE+Cos+InfoNCE | Refined weighted prompt→SD 1.5 | ~~41.0% ± 11.2%~~ 2.7% ± 1.5% held-out (Phase 16) | **47.5%** (Sub8) / **35.9%±7.3%** (16-sub) | EEG-ImageNet |
| — | **Ours V2b** | ATM+RefinementNet | InfoNCE→MSE+Cos+InfoNCE | Refined→IP-Adapter→SD 1.5 | ~~41.0% ± 11.2%~~ 2.7% ± 1.5% held-out (Phase 16) | **52.5%** (Sub8) | EEG-ImageNet |

---

## BibTeX (for paper drafting)

```
% ATM
@article{atm2024,
  title={Learning Robust Deep Visual Representations from EEG Brain Recordings},
  note={ATM encoder, THINGS-EEG2 benchmark}
}

% DreamDiffusion
@article{dreamdiffusion2023,
  title={DreamDiffusion: Generating High-Quality Images from Brain EEG Signals},
  note={Masked EEG pre-training + SD generation pipeline}
}

% IJCAI DWT
@inproceedings{ijcai2025dwt,
  title={DWT-Based Spatial-Frequency Feature Enhancement for EEG-Based Visual Decoding},
  booktitle={IJCAI 2025},
  note={DWT preprocessing, category-aware clustering loss, MSE loss}
}

% NECOMIMI/NERV
@article{necomimi2024,
  title={NECOMIMI: Neural-Cognitive Multimodal EEG-Informed Image Generation},
  journal={JMIR},
  note={NERV dual-pathway encoder, diffusion prior denoising, IP-Adapter generation}
}
```

*Note: Fill in complete BibTeX entries (authors, year, volume, pages, DOI) when drafting the final paper.*
