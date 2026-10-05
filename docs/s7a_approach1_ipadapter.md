---
name: s7a_approach1_ipadapter
description: Approach 1 — Continuous CLIP embedding conditioning via IP-Adapter (bypasses text discretization)
type: reference
---

# s7a_approach1_ipadapter.py — IP-Adapter Approach (V1)

## Purpose
Bypasses the text-prompt bottleneck by feeding CLIP embeddings directly into Stable Diffusion via IP-Adapter. Instead of discretizing to class labels, the continuous 1024D embedding conditions SD directly.

## Where it fits in the pipeline
- **Phase 7 approach 1** — depends on Phase 5 (encoder) + IP-Adapter
- Evaluated in **Phase 8** (emotion alignment)
- Results: poor — raw encoder embeddings (cos=0.179, Sub8, refinement-net baseline, all trials) too noisy for IP-Adapter

## Pipeline

```
EEG → encoder → 512D (ViT-B/32 space)
  → Projection MLP → 1024D (ViT-H/14 space, required by IP-Adapter)
  → IP-Adapter → SD v1.5 → 512x512 image
```

**Why the projection MLP?**
IP-Adapter for SD v1.5 expects ViT-H/14 (1024D) embeddings, but our encoder produces ViT-B/32 (512D). A 3-layer MLP (512→1024→1024→1024) learns the mapping between CLIP model spaces.

## Projection MLP Training

1. Compute ViT-B/32 and ViT-H/14 embeddings for all 3,504 stimulus images
2. Train MLP to minimize cosine + MSE loss between projected B/32 and real H/14 embeddings
3. 200 epochs, cosine annealing, AdamW

## Key Design Decisions

**Why did this approach fail?**
IP-Adapter amplifies embedding quality. With raw encoder cosine similarity (Sub8, refinement-net baseline, all trials) of only 0.179, the projected embedding is dominated by noise. The generated images look like generic "abstract" scenes, not the intended class. This motivated the refinement network (s5e) and approach 4 (s7e).

**Cached paired embeddings:**
Computing ViT-H/14 embeddings for all images is expensive (~2GB model). Results are cached at `checkpoints/paired_clip_embeddings.pt` for reuse.

## Code Structure
- `compute_paired_embeddings()` — dual CLIP model inference + caching
- `ProjectionMLP` — 3-layer MLP for space projection (512→1024)
- `train_projection()` — trains the projection with cosine + MSE loss
- `generate_images()` — IP-Adapter generation pipeline
