---
name: s6b_finetune_gan_eeg
description: Phase 6b — Fine-tune GAN on encoder-predicted CLIP embeddings to bridge the real/predicted distribution gap
type: reference
---

# s6b_finetune_gan_eeg.py — GAN Fine-tuning on EEG Predictions

## Purpose
Fine-tunes the pretrained GAN (Phase 6) on a mix of real and encoder-predicted CLIP embeddings. The original GAN was trained on clean CLIP embeddings from images; at inference, it receives noisy predictions from the EEG encoder. This script bridges that distribution gap.

## Where it fits in the pipeline
- **Phase 6b** — depends on Phase 6 (pretrained GAN) and Phase 5 (EEG encoder)
- Experimental approach — superseded by Stable Diffusion for final results

## Input
- `checkpoints/diffaug_gan.pt` — pretrained GAN from Phase 6
- `checkpoints/eeg_clip_encoder.pt` — best EEG encoder (Subject 8)

## Output
- `checkpoints/diffaug_gan_eeg.pt` — fine-tuned GAN
- `generated_images/from_eeg_v2/` — comparison visualizations

## How it works

**Mixed training:** Each batch randomly selects whether to use the real CLIP embedding or the encoder-predicted one (50/50 mix via `EEG_MIX_RATIO = 0.5`). The discriminator sees real images paired with potentially noisy embeddings, teaching the generator to handle the encoder's output distribution.

**Dataset:** `ImageCLIPPairedDataset` stores triplets of (image, real_clip, predicted_clip). Predictions are pre-computed by running all EEG trials for the target subject through the encoder.

## Key Design Decisions

**Why not just train the GAN on predicted embeddings from the start?**
The predicted embeddings are noisy — training a GAN from scratch on them would learn to generate noisy/blurry images. Starting from a pretrained GAN that already knows how to generate from clean embeddings, then gradually introducing noise via mixing, is more stable.

**Lower learning rate (1e-4 vs 3e-4):**
Fine-tuning uses a lower LR to avoid catastrophic forgetting of the pretrained GAN's image quality.

## Code Structure
- `ImageCLIPPairedDataset` — returns (image, real_clip, predicted_clip) triplets
- `build_predicted_clips()` — runs encoder over all trials to pre-compute predictions
- Same training loop as s6, but with per-sample random selection between real and predicted CLIP embeddings
