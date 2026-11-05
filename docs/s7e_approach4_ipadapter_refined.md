---
name: s7e_approach4_ipadapter_refined
description: V2b — IP-Adapter with refined embeddings (best for emotion accuracy)
type: reference
---

# s7e_approach4_ipadapter_refined.py — V2b IP-Adapter Refined

## Purpose
Feeds refined CLIP embeddings directly into SD via IP-Adapter, bypassing text prompts entirely. With refinement boosting cosine similarity (Sub8, refinement-net, all trials) to 0.695, IP-Adapter finally receives a strong enough signal to produce meaningful images (unlike the failed V1 attempt in s7a).

## Where it fits in the pipeline
- **Phase 7 approach V2b** — depends on Phase 5 (encoder), Phase 5e (refinement), Phase 7a (projection MLP)
- **Best approach for emotion accuracy** (50.0% — exceeds stimulus-agreement baseline)
- Evaluated in **Phase 8b** (emotion alignment V2)

## Pipeline

```
EEG → original encoder → 512D (cos~0.179, refinement-net baseline, all trials)
  → refinement net → 512D (cos~0.695, refinement-net, all trials)
  → Projection MLP → 1024D (ViT-H/14 space)
  → IP-Adapter (scale=0.8) → SD v1.5 → 512x512 image
```

## How it works

1. Encode EEG → refine → project to 1024D (reuses cached projection from s7a)
2. IP-Adapter conditions SD on the projected embedding with scale=0.8
3. Minimal text prompt: "a high quality photo" (IP-Adapter does the semantic work)
4. True-class references generated separately via text prompt for comparison

## Results (Subject 8, 40 trials)
- Emotion accuracy: **50.0%** (highest of all approaches, beats stimulus-agreement baseline 42%)
- Class accuracy: lower than V2a (IP-Adapter images are more "atmospheric" than class-specific)

## Key Design Decisions

**Why did IP-Adapter succeed here but fail in s7a?**
Raw encoder embeddings (cos=0.179, refinement-net baseline, all trials) are barely above noise — IP-Adapter amplifies the noise into incoherent images. Refined embeddings (cos=0.695, refinement-net, all trials) carry strong semantic signal, giving IP-Adapter meaningful content to condition on.

**IP-Adapter scale=0.8:**
Controls how strongly the embedding conditions SD. 1.0 = full control (can look distorted), 0.0 = text-only. 0.8 gives strong embedding guidance while allowing SD to fill in natural details.

**V2a vs V2b tradeoff:**
- V2a (text prompts): better class accuracy — text forces SD to generate specific objects
- V2b (IP-Adapter): better emotion — continuous embedding preserves emotional nuances lost in discretization to class labels

This tradeoff between semantic precision and emotional preservation is a key finding.

## Code Structure
- `ProjectionMLP` — identical architecture to s7a (512→1024)
- Loads encoder + refinement + projection in sequence, frees each after use
- IP-Adapter loaded from HuggingFace Hub (h94/IP-Adapter)
