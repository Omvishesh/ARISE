---
name: s6_train_gan
description: Phase 6 — DiffAug-GAN training for CLIP-conditioned image generation at 128x128
type: reference
---

# s6_train_gan.py — DiffAug-GAN Generation

## Purpose
Trains a conditional GAN that generates 128x128 images from CLIP embeddings. Adapted from the EEG2Image paper (Prajwal Singh et al., 2023). This was the V1 generation approach — later superseded by Stable Diffusion (Phase 7) which produces higher-quality 512x512 images.

## Where it fits in the pipeline
- **Phase 6** — depends on CLIP image embeddings
- Output GAN is used by **Phase 6b** (fine-tuning on EEG predictions)
- Superseded by Stable Diffusion approaches (Phase 7) for final results

## Input
- `EEG-ImageNet/images/{synset}/*.JPEG` — 3,504 stimulus images
- `checkpoints/clip_image_embeddings.pt` — CLIP ViT-B/32 embeddings

## Output
- `checkpoints/diffaug_gan.pt` — trained generator + discriminator
- `generated_images/` — training visualizations + EEG-generated samples

## Architecture

**Generator** (DCGAN-style with spectral normalization):
```
Input: CLIP embedding (512) + noise z (128) → concatenate → (640)
  → Linear(640 → 64*16*4*4) → reshape to (1024, 4, 4)
  → 5 × ConvTranspose2d upsampling blocks:
     4→8→16→32→64→128
     each: SpectralNorm(ConvTranspose2d) → BatchNorm → LeakyReLU(0.2)
  → ConvTranspose2d(64 → 3) → Tanh
  → RGB image (3, 128, 128)
```

**Discriminator** (spatial conditioning):
```
Input: RGB image (3, 128, 128) + tiled CLIP condition (32, 128, 128) → (35, 128, 128)
  → 5 × Conv2d downsampling blocks:
     128→64→32→16→8→4
     each: Conv2d → BatchNorm → LeakyReLU(0.2)
  → Flatten → Linear(64*16*4*4 → 1) → real/fake score
```

## Loss Functions

1. **Hinge loss:** `D_loss = ReLU(1 - D_real) + ReLU(1 + D_fake)`, `G_loss = -D_fake`
2. **Mode-seeking regularization:** `1 / (|img1-img2| / |z1-z2|)` — penalizes the generator for producing similar images from different noise vectors

## DiffAugment

Color (brightness + saturation + contrast) and translation augmentations applied to both real and fake images before the discriminator. This stabilizes GAN training with limited data.

## Key Design Decisions

**Why replaced by Stable Diffusion?**
128x128 resolution is insufficient for meaningful visual evaluation. SD produces 512x512 images with far better quality. The GAN approach was the initial attempt, kept for comparison.

**Spatial conditioning:**
The CLIP embedding is projected to 32 channels and tiled across the full spatial resolution of the image. This gives the discriminator per-pixel access to the conditioning signal, rather than just a global vector.

## Code Structure
- `Generator` — DCGAN with spectral norm
- `Discriminator` — spatial conditioning discriminator
- `diff_augment()` — DiffAugment (color + translation)
- `hinge_d_loss()` / `hinge_g_loss()` / `mode_seeking_loss()` — loss functions
- `generate_from_eeg()` — generates sample images from actual EEG trials using the Phase 5 encoder
