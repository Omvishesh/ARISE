---
name: s7c_approach3_retrieval
description: Approach 3 — Retrieval-augmented generation using nearest image with SD img2img
type: reference
---

# s7c_approach3_retrieval.py — Retrieval-Augmented Generation

## Purpose
Instead of matching to 80 class centroids, matches EEG embeddings against all 3,504 individual image CLIP embeddings. Retrieves the nearest real image and uses SD img2img to create variations, preserving visual details from the retrieved image.

## Where it fits in the pipeline
- **Phase 7 approach 3** — depends on Phase 5 (encoder) + image retrieval index
- Evaluated in **Phase 8** (emotion alignment)
- Better fine-grained matching than centroid-based approaches

## Pipeline

```
EEG → encoder → 512D → cosine sim with 3,504 image embeddings → top-1 nearest image
  → Load nearest image → SD img2img(image, strength=0.6) → variation of retrieved image
```

## How it works

**Image index:** Computes ViT-B/32 embeddings for all 3,504 stimulus images (same CLIP space as our encoder). Cached at `checkpoints/image_retrieval_index.pt`.

**Retrieval:** For each EEG trial, compute cosine similarity with all 3,504 image embeddings. The nearest image serves as the init image for img2img.

**img2img generation:** SD takes the retrieved image as a starting point and modifies it. `strength=0.6` means 60% of the denoising steps are new (substantial modification while keeping structure).

**Varying strength per variation:** Three variations use strength 0.5, 0.6, 0.7 — showing the tradeoff between faithfulness to retrieved image and SD's creative freedom.

## Key Design Decisions

**Why image-level retrieval instead of class centroids?**
Centroids average out intra-class variation. The nearest individual image may match the specific visual features the brain responded to — a "golden retriever puppy" vs "golden retriever adult" distinction that centroids lose.

**Why img2img instead of text prompt?**
The retrieved image contains visual information that's hard to express in text. img2img preserves spatial layout, color palette, and object details while SD improves resolution and adds variation.

## Code Structure
- `build_image_index()` — computes + caches ViT-B/32 embeddings for all images
- `retrieve_nearest()` — cosine similarity search over the full image index
- `StableDiffusionImg2ImgPipeline` — SD img2img for variation generation
