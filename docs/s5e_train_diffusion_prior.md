---
name: s5e_train_diffusion_prior
description: Phase 5e — Embedding refinement network that corrects noisy EEG encoder outputs toward clean CLIP embeddings
type: reference
---

# s5e_train_diffusion_prior.py — Embedding Refinement Network

## Purpose
Trains a residual correction network that refines noisy EEG encoder embeddings toward clean CLIP image embeddings. This is the key innovation of the V2 pipeline — it boosts cosine similarity (refinement-net, all trials) from ~0.142 to ~0.673 (+373%), enabling much better downstream generation.

## Where it fits in the pipeline
- **Phase 5e** — depends on Phase 5 (frozen encoder checkpoints)
- Output is used by **Phase 7d** (refined generation), **Phase 7e** (IP-Adapter), **Phase 9** (retrieval), and **Phase 10** (multi-subject eval)
- Trained per-subject, one refinement net per encoder

## Input
- `checkpoints/eeg_clip_encoder_sub{0-15}.pt` — frozen original encoders (Phase 5)
- `EEG-ImageNet/dataset/*.pth` — raw EEG trials
- `checkpoints/clip_image_embeddings.pt` — CLIP image targets

## Output
- `checkpoints/diffusion_prior_sub{0-15}.pt` — 16 per-subject refinement networks
- `diffusion_prior_results.json` — baseline vs refined cosine similarity per subject
- Mean improvement (refinement-net, all trials): 0.142 → 0.673 cosine similarity (+373%) *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)*

## Architecture

Inspired by SDEdit's "start from noisy, refine to clean" approach:

```
EEG encoder embedding (512D, cos~0.14 with target)
  ↓
  Concatenate with noise-level embedding (64D)
  → Linear(576 → 1024)
  → 6 × ResBlock(1024): LayerNorm → GELU → Linear → LayerNorm → GELU → Dropout → Linear + skip
  → LayerNorm → GELU → Linear(1024 → 512)
  ↓
  Learnable skip connection:
    output = sigmoid(α) * normalize(refined) + (1-α) * normalize(input)
  → L2-normalize
  ↓
  Refined embedding (512D, cos~0.673 with target)
```

## Training Strategy

**Multi-noise robustness:** During training, the input embedding is corrupted with Gaussian noise at randomly selected levels [0.0, 0.1, 0.2, 0.3]. A noise-level embedding tells the network how much corruption was applied. This makes the model robust to varying levels of encoder error.

**Three loss components:**
```
Loss = 1.0 * MSE(refined, target)     — direct regression
     + 0.5 * (1 - cos_sim(refined, target))  — cosine alignment
     + 0.3 * InfoNCE(refined, target)  — contrastive (push apart different classes)
```

**Pre-computed embeddings:** Rather than running the frozen encoder on every epoch, all encoder outputs are computed once and cached. Training then operates on (embedding, target) pairs, making each epoch fast.

## Key Design Decisions

**Why not a full diffusion model (DDPM)?**
Full DDPM starts from pure noise and iteratively denoises. With weak EEG conditioning (cos=0.14), the model has almost no signal to guide denoising — it collapses to generating the dataset mean. Starting from the encoder's output (which already has *some* signal) and learning a residual correction is far more effective.

**Why the learnable skip connection?**
The parameter α controls how much the network modifies the input vs passing it through. Early in training, α stays near 0.5 (conservative blending). As training progresses, the network learns how much to trust its own refinement vs the raw encoder output.

**Why contrastive loss alongside MSE?**
MSE alone causes mode collapse — the network learns to output a single "average" embedding. The contrastive term pushes different classes apart, maintaining discriminability in the refined space.

**Mode collapse tradeoff:**
Refinement dramatically helps generation (cos sim ↑) but hurts retrieval (top-1 ↓ from 41% to 19%; **⚠ both measured on training trials, see CHECKLIST_V2 Phase 16; held-out top-1 for the original encoder is 2.7%**). The refined embeddings cluster near class centroids, losing the fine-grained per-image distinctions needed for retrieval. This is the paper's key finding.

## Training Details
- **Network:** 6 ResBlocks, hidden_dim=1024, ~4.7M params
- **Optimizer:** AdamW, lr=1e-4, weight_decay=0.01
- **Scheduler:** 10-epoch warmup + cosine annealing
- **Epochs:** 300 max, patience=40
- **Eval every:** 2 epochs

## Code Structure
- `ResBlock` — residual block with LayerNorm + GELU
- `EmbeddingRefinementNet` — main model with noise embedding, ResBlocks, skip connection
- `RefinementDataset` — simple (embedding, target, label) pairs
- `precompute_embeddings()` — runs frozen encoder over all trials for a subject
- `SoftContrastiveLoss` — InfoNCE-style contrastive loss
- `load_refinement_net()` / `refine_embedding()` — inference helpers used by s7d, s7e, s10
