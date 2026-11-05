# Stable Diffusion Generation — Approach Comparison

## Baseline (Current)
- **Method:** EEG → encoder → nearest class centroid → text prompt → SD v1.5
- **Class accuracy:** 5/40 (12.5%)
- **Output:** `generated_images/sd_from_eeg/`
- **Grids:** `grid_predicted.png`, `grid_true_class.png`
- **Notes:** High image quality but wrong class 87.5% of the time. Discretizing continuous embedding to a single class label loses all nuance.

---

## Approach 1 — Continuous CLIP Embeddings via IP-Adapter
- **Method:** EEG → encoder → 512-dim → trained projection → 1024-dim → IP-Adapter → SD v1.5
- **Key idea:** Skip class discretization, use continuous semantic embedding to condition SD directly
- **Projection quality:** 0.85 cosine sim between B/32 and H/14 spaces (good mapping)
- **Output:** `generated_images/sd_approach1_ipadapter/`
- **Status:** Complete — FAILED
- **Class accuracy:** N/A (no class discretization)
- **Visual quality:** Random — faces, houses, owls, cars unrelated to stimuli
- **Semantic match to true class:** Very poor
- **Why it failed:** EEG encoder only achieves 0.087 cosine sim (held-out generalization) with real CLIP embeddings. Even with good 512→1024 projection, the EEG embeddings are too far from the real CLIP image embedding distribution that IP-Adapter was trained on. IP-Adapter needs embeddings that look like actual CLIP image features, not noisy approximations.

---

## Approach 2 — Weighted Multi-Class Prompts
- **Method:** EEG → encoder → top-K class similarities → Compel weighted text prompt → SD v1.5
- **Key idea:** Use top-5 predictions weighted by confidence instead of single hard class
- **Output:** `generated_images/sd_approach2_weighted/`
- **Status:** Complete — marginal improvement
- **Class accuracy (top-1):** 5/40 (12.5%) — same as baseline
- **Class accuracy (top-5 hit):** 13/40 (32.5%) — true class has some prompt weight in 1/3 of trials
- **Visual quality:** Excellent (same SD quality)
- **Semantic match to true class:** Similar to baseline — blending wrong classes doesn't help much
- **Notes:** The top-1 class still dominates the prompt weight. Blending 5 wrong classes produces images that look like a mix of unrelated objects rather than the correct stimulus. Core bottleneck is encoder accuracy, not the generation method.

---

## Approach 3 — Retrieval-Augmented Generation (img2img)
- **Method:** EEG → encoder → match against 3,504 image embeddings → retrieve nearest image → SD img2img
- **Key idea:** Finer-grained retrieval (3,504 images vs 80 centroids) + img2img from real photo
- **Output:** `generated_images/sd_approach3_retrieval/`
- **Status:** Complete — slight improvement in accuracy, more photorealistic
- **Image retrieval Top-1:** 6/40 (15.0%) — better than centroid 12.5%
- **Image retrieval Top-5:** 8/40 (20.0%)
- **Visual quality:** More photorealistic (based on real photos via img2img)
- **Semantic match to true class:** Slightly better than baseline due to finer retrieval
- **Notes:** Images look more natural since they start from real ImageNet photos. Retrieval against individual images gives +2.5% top-1 over centroid matching. But the fundamental encoder accuracy bottleneck remains.

---

## Summary Table — Class Accuracy

| Approach | Method | Class Match | Image Quality | Notes |
|----------|--------|-------------|---------------|-------|
| Baseline | Class text prompt | 12.5% top-1 | Excellent | Wrong object most of the time |
| 1 — IP-Adapter | Continuous embedding | Very poor | Random/hallucinated | EEG embeddings too far from real CLIP distribution |
| 2 — Weighted prompt | Top-K class blend | 12.5% top-1, 32.5% top-5 | Excellent | Blending wrong classes doesn't help |
| 3 — Retrieval img2img | Image retrieval + img2img | **15.0% top-1** | More photorealistic | Finer retrieval helps slightly |

## Emotion Alignment Results (Phase 8)

The core research question: does the generated image preserve the brain's emotional state?

| Approach | Emotion Acc | Macro F1 | vs Stimulus-Agreement Baseline |
|----------|------------|----------|-------------------|
| **Stimulus-agreement baseline (Phase 4)** | **42.0%** | **0.2726** | — |
| Baseline (text prompt) | 40.0% | 0.2844 | -2.0% acc |
| **2 — Weighted prompt** | **42.5%** | **0.3039** | **+0.5% acc, +0.03 F1** |
| 3 — Retrieval img2img | 32.5% | 0.1899 | -9.5% acc |
| True-class SD reference | 55.0% | 0.3788 | Upper bound |

**Key finding:** Approach 2 (weighted multi-class prompts) **matches and slightly exceeds the stimulus-agreement baseline** for emotion alignment. The generated images preserve the brain's emotional content at the same level as the original stimulus images.

**Recommendation:** Use **Approach 2** for emotion-focused evaluation (publication main result) and **Approach 3** for class-focused evaluation.
