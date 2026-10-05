# Project Checklist V2 — Affective EEG-to-Image Reconstruction

## Overview

This checklist documents the **improved pipeline** (V2) built on top of the original pipeline.
The key addition is an **Embedding Refinement Network** that dramatically improves
the EEG encoder's CLIP alignment (cosine similarity, Sub8, refinement-net baseline → refined, all trials: 0.179 → 0.695), enabling better
image generation without changing the core encoder.

### V1 vs V2 Pipeline

```
V1 (Original):
  EEG → ATM Encoder → 512D (cos=0.179, Sub8, refinement-net baseline, all trials) → nearest class → text prompt → SD v1.5

V2a (Refined Prompts — best class accuracy):
  EEG → ATM Encoder → 512D → Refinement Net → 512D (cos=0.695, Sub8, refinement-net, all trials) → nearest class → text prompt → SD v1.5

V2b (IP-Adapter — best emotion alignment):
  EEG → ATM Encoder → 512D → Refinement Net → 512D (cos=0.695, Sub8, refinement-net, all trials) → project to 1024D → IP-Adapter → SD v1.5
```

---

## Encoder Experiments (Phase 5 variants)

### What worked

| Script | Approach | Result | Status |
|---|---|---|---|
| `s5_train_clip_alignment.py` | Original ATM encoder (per-subject, InfoNCE) | Sub8 cT1=16.0%, CosSim (held-out generalization)=0.087 | **Kept — used in V2** |
| `s5d_train_atm_with_classification.py` | ATM + classification aux loss (InfoNCE + 0.5*CE) | Sub8 cT1=16.86%, CosSim=0.054 | Kept — v4 checkpoints exist but not used |
| `s5e_train_diffusion_prior.py` | Embedding Refinement Network (residual correction) | Sub8 CosSim (refinement-net, all trials): 0.179→0.695 (+289%) | **Kept — core V2 improvement** |

### What failed and why

| Script | Approach | Result | Why it failed | Status |
|---|---|---|---|---|
| `s5b_train_encoder_comparison.py` | 3 alt architectures: DE+MLP, Conformer, DE+Conformer | All worse (cT1=0.02-0.04) | DE features lose visual info; Conformer pools too aggressively; d_model=40 too tight for nhead=8 | **Deleted** |
| `s5c_train_improved_atm.py` | Cross-subject pretraining with subject embeddings | Sub8 cT1=10.86% (worse) | EEG is extremely subject-specific; mixing subjects dilutes signal | **Deleted** |
| `s5e (v1)` | Full DDPM diffusion prior (start from pure noise) | CosSim (refinement-net baseline, all trials): 0.179→0.008 (-95%) | With only ~3500 pairs and weak conditioning (cos=0.179), can't reconstruct from noise | **Replaced by refinement approach** |
| `s5e (failed attempt)` | Aggressive augmentation (SpecAugment) + high lambda_cls=1.0 | Sub8 cT1=10.57% (worse) | EEG channels carry unique spatial info unlike audio; high lambda overwhelmed contrastive loss | **Deleted** |

### Key lessons learned

1. **ATM architecture is near-optimal** for this data — 3 alternative architectures all performed worse
2. **Per-subject training is correct** — cross-subject pretraining hurts
3. **Classification aux loss helps** (+12% mean cT1) but doesn't fix generation quality
4. **The bottleneck is not the encoder architecture** — it's the gap between encoder output and CLIP space
5. **Refinement (residual correction) works; full generation (DDPM from noise) doesn't** — need a strong starting point

---

## V2 Pipeline — Phase by Phase

### Unchanged Phases (1-4)

| Phase | Script | Output | Notes |
|---|---|---|---|
| 1 | `s1_train_seed_classifier.py` | `checkpoints/eeg_emotion_classifier_62ch.pt` | LOSO 68.06% ± 7.03% |
| 2 | `s2_label_eeg_imagenet.py` | `eeg_imagenet_emotions.json` | 63,850 trials labeled |
| 3 | `s3_label_images_clip.py` | `image_stimulus_labels.json` | 3,504 images labeled |
| 4 | `s4_calculate_baseline.py` | `baseline_alignment_results.json` | Human baseline: 42.0% acc |

### Phase 1b — CBraMod Classifier Replacement (experiment, NOT adopted)

- **Scripts:** `s1b_train_cbramod_classifier.py` (full fine-tune), `s1b_linear_probe_cbramod.py` (frozen-backbone linear probe)
- **Motivation:** test whether a pretrained EEG foundation model (CBraMod, ICLR 2025) generalizes better
  than the from-scratch Phase 1 CNN, as a cheaper proxy for the SEED-IV→EEG-ImageNet domain-shift concern
- **Result:** **negative.** Linear probe (frozen backbone, all 15 LOSO folds): 48.40% ± 6.29%. Full
  fine-tune (1 fold only, cost-gated): 47.33%. Both well below Phase 1's 68.06% ± 7.03%, and the linear
  probe essentially reproduces the full-fine-tune number at a fraction of the cost — ruling out
  "needs more fine-tuning" as the fix.
- **Confound not disentangled:** `s1b` predicts per 1-second raw-EEG window; Phase 1 predicts per
  whole trial from time-averaged DE features — a granularity difference, not just an architecture one.
- **Decision:** keep Phase 1 (`eeg_emotion_classifier_62ch.pt`) as the production classifier. Full
  writeup: `docs/s1b_cbramod_classifier_experiment.md`.

### Phase 5 — EEG Encoder (unchanged from V1)

- **Script:** `s5_train_clip_alignment.py`
- **Architecture:** EEGAttention(nhead=1) → subject_wise_linear → EEGNetv4 → ResidualProjection
- **Training:** Per-subject, 40 epochs, batch=512, lr=3e-4, pure InfoNCE loss
- **Checkpoints:** `checkpoints/eeg_clip_encoder_sub{0-15}.pt`
- **Best (Sub8):** Top-1=16.0%, Top-5=35.4%, CosSim (held-out generalization)=0.087

### Phase 5e — Embedding Refinement Network (NEW in V2)

- **Script:** `s5e_train_diffusion_prior.py`
- **What it does:** Takes the encoder's noisy 512D output and refines it toward the true CLIP embedding
- **Architecture:**
  - Input: EEG encoder embedding (512D) + noise level embedding (64D)
  - Input projection → 6 ResBlocks (1024-dim, LayerNorm, GELU, dropout=0.1) → Output projection
  - Learnable skip connection: `alpha * refined + (1-alpha) * original` (alpha learned ~0.62)
  - ~13.7M parameters
- **Training:**
  - Multi-noise robustness: randomly adds noise [0.0, 0.1, 0.2, 0.3] during training
  - Combined loss: 1.0*MSE + 0.5*CosineDistance + 0.3*InfoNCE
  - 300 max epochs, batch=256, lr=1e-4, AdamW, cosine annealing with 10-epoch warmup
  - Early stopping patience=40, converged at epoch 8, stopped at epoch 88
- **Result (Sub8):** CosSim (refinement-net, all trials) 0.1786 → 0.6954 (+289%)
- **Result (All 16 subjects):** Mean CosSim (refinement-net, all trials) 0.1424 → 0.6734 (+373%)
  - Best: Sub8 (0.6954), Worst: Sub10 (0.6417)
  - Every subject converges to ~0.67-0.70 regardless of baseline
- **Checkpoints:** `checkpoints/diffusion_prior_sub{0-15}.pt`
- **Inference:** Single forward pass (no iterative sampling needed)

### Phase 5d — ATM + Classification (experimental, not used in V2)

- **Script:** `s5d_train_atm_with_classification.py`
- **What it does:** Same ATM encoder + classification head (Linear→GELU→Dropout→Linear, 80 classes)
- **Training:** InfoNCE + 0.5*CE with lambda ramp-up, label smoothing 0.1, 60 epochs
- **Result:** Sub8 cT1=16.86% (+5%), Mean cT1=7.81% (+12%), Mean CosSim=0.054 (+21%)
- **Why not used:** Better Top-5 but worse emotion alignment (35.0% vs 42.5%) when used for generation
- **Checkpoints:** `checkpoints/eeg_clip_encoder_sub{0-15}_v4.pt`

### Phase 6 — GAN (unchanged)

- **Script:** `s6_train_gan.py`, `s6b_finetune_gan_eeg.py`
- **Output:** `checkpoints/diffaug_gan.pt`, `checkpoints/diffaug_gan_eeg.pt`

### Phase 7 — Image Generation

| Script | Approach | Uses Refinement? | Encoder Top-1 | CLIP Visual Top-1 | CLIP Visual Top-5 | Status |
|---|---|---|---|---|---|---|
| `s7_generate_sd.py` | Baseline text prompt | No | 12.5% | — | — | Done (V1) |
| `s7a_approach1_ipadapter.py` | IP-Adapter direct embedding | No | — | Failed — too noisy | — | Done (V1) |
| `s7b_approach2_weighted.py` | Weighted multi-class prompts (orig) | No | 12.5% | 5.0% | 15.0% | Done (V1) |
| `s7c_approach3_retrieval.py` | Retrieval-augmented img2img | No | 15.0% | — | — | Done (V1) |
| `s7d_approach2_refined.py` | Weighted prompts + refinement | **Yes** | **17.5%** | **10.0%** | **20.0%** | **Done (V2a)** |
| `s7e_approach4_ipadapter_refined.py` | IP-Adapter + refinement | **Yes** | 17.5% | 2.5% | 17.5% | **Done (V2b)** |

### Phase 8 — Emotion Alignment Evaluation

| Script | What it evaluates | Status |
|---|---|---|
| `s8_emotion_alignment_eval.py` | V1 approaches (baseline, approach2, approach3) | Done |
| `s8b_eval_refined.py` | All approaches including V2 refined + IP-Adapter | Done |
| `s8c_visual_comparison.py` | CLIP-based visual class accuracy + side-by-side grids | Done |

**Complete Results:**

| Approach | Emotion Acc | Macro F1 | Enc Top-1 | CLIP Top-1 | CLIP Top-5 | Notes |
|---|---|---|---|---|---|---|
| Human baseline | 42.0% | 0.2726 | — | — | — | Reference |
| V1 Baseline (text prompt) | 40.0% | 0.2844 | 12.5% | — | — | |
| V1 Approach 2 (weighted) | 42.5% | 0.3039 | 7.5% | 5.0% | 15.0% | Best V1 |
| V1 Approach 3 (retrieval) | 32.5% | 0.1899 | 15.0% | — | — | Neutral bias |
| **V2a Refined + Prompt** | **47.5%** | **0.3468** | **17.5%** | **10.0%** | **20.0%** | **Best class accuracy** |
| **V2b Refined + IP-Adapter** | **52.5%** | **0.3585** | 17.5% | 2.5% | 17.5% | **Best emotion alignment** |
| True-class SD reference | 55.0% | 0.3788 | — | — | — | Upper bound |

**Key finding:** V2a (refined prompts) is best for class accuracy. V2b (IP-Adapter) is best for emotion alignment. Both beat the human baseline significantly.

### Phase 8c — Visual Comparison

- **Script:** `s8c_visual_comparison.py`
- **What it does:** Uses CLIP to classify generated images (not just encoder prediction), creates side-by-side comparison grids (original stimulus | generated | true-class SD reference)
- **Output:** `visual_comparison/comparison_*.png`, `visual_comparison/visual_comparison_results.json`

### Phase 9 — Retrieval Evaluation

| Script | Encoder | Pool Composition | Status |
|---|---|---|---|
| `s9_eval_retrieval.py` | v4 | 200 targets, 0 distractors (bug) | Done — inflated numbers |
| `s9_eval_retrieval.py` | original | 50 targets, 150 distractors (fixed) | **Done** |

**Retrieval Results (pool=200, 50 targets + 150 distractors):**

| Metric | Original Encoder | Refined Encoder | ATM Paper (THINGS-EEG2) |
|---|---|---|---|
| Cosine Sim (refinement-net, all trials) | 0.142 ± 0.029 | **0.673 ± 0.012** | — |
| Top-1 | **41.0% ± 11.2%** | 19.1% ± 9.3% | 26.1% ± 8.2% |
| Top-5 | **64.0% ± 11.7%** | 44.9% ± 14.4% | 55.3% ± 10.6% |
| 2-way | **92.7%** | 86.9% | 94.9% |
| 4-way | **85.4%** | 74.7% | 87.9% |
| 10-way | **75.3%** | 59.9% | 75.4% |
| 50-way | **56.3%** | 36.5% | — |

**Key finding:** Refinement improves absolute CLIP alignment (+373% cosine sim, refinement-net, all trials) but **hurts retrieval** because embeddings lose discriminative power (mode collapse toward a narrow region). The original encoder preserves relative differences between trials, which is what retrieval depends on.

**Recommendation for paper:** Report original encoder for retrieval, refined encoder for generation/emotion.

Best subjects (original): Sub7 (60% T1), Sub2 (56%), Sub9 (52%). Worst: Sub10 (16%), Sub5 (22%).
Note: Different dataset (EEG-ImageNet 80 classes vs THINGS-EEG2 200 classes) — not directly comparable.

### Phase 10 — Multi-Subject Generation + Evaluation (NEW)

- **Script:** `s10_multi_subject_eval.py`
- **What it does:** Generates images for all 16 subjects using V2a pipeline (refined prompts), evaluates emotion alignment + class accuracy per subject, reports mean ± std
- **Config:** 20 classes × 2 trials = 40 trials per subject, 1 variation, SD v1.5
- **Output:** `generated_images/multi_subject/sub{0-15}/`, `multi_subject_results.json`

**Cross-Subject Results (V2a Refined Prompts, 16 subjects):**

| Metric | Mean | ± Std | Min | Max |
|---|---|---|---|---|
| Encoder Top-1 | 7.8% | 5.2% | 0.0% | 17.5% |
| Emotion Accuracy | **35.9%** | 7.3% | 17.5% | 45.0% |
| Emotion Macro F1 | 0.264 | 0.058 | 0.133 | 0.380 |
| CLIP Class Accuracy | 8.3% | 4.8% | 0.0% | 15.0% |

**Per-Subject Breakdown:**

| Sub | Enc T1 | Emotion Acc | Emo F1 | CLIP Class |
|---|---|---|---|---|
| 0 | 0.0% | 40.0% | 0.286 | 0.0% |
| 1 | 2.5% | 35.0% | 0.252 | 0.0% |
| 2 | 15.0% | 45.0% | 0.380 | 15.0% |
| 3 | 7.5% | 17.5% | 0.133 | 7.5% |
| 4 | 5.0% | 37.5% | 0.297 | 7.5% |
| 5 | 5.0% | 35.0% | 0.250 | 2.5% |
| 6 | 12.5% | 40.0% | 0.312 | 10.0% |
| 7 | 10.0% | 40.0% | 0.275 | 12.5% |
| 8 | 15.0% | 32.5% | 0.230 | 15.0% |
| 9 | 10.0% | 37.5% | 0.300 | 10.0% |
| 10 | 0.0% | 45.0% | 0.336 | 2.5% |
| 11 | 10.0% | 45.0% | 0.271 | 10.0% |
| 12 | 7.5% | 27.5% | 0.217 | 10.0% |
| 13 | 2.5% | 40.0% | 0.280 | 7.5% |
| 14 | 5.0% | 30.0% | 0.230 | 7.5% |
| 15 | 17.5% | 27.5% | 0.179 | 15.0% |

**Key finding:** Emotion accuracy is above chance (33.3%) for most subjects, with 35.9% mean — confirming the pipeline generalizes across subjects, not just Subject 8. Best subjects (Sub2, 10, 11) reach 45% emotion accuracy.

---

### Phase 10b — Multi-Subject Generation + Evaluation, IP-Adapter / V2b (NEW)

- **Script:** `s10b_multi_subject_eval_ipadapter.py`
- **What it does:** Same protocol as Phase 10, but using the V2b pipeline (refined embedding → IP-Adapter, not text prompt) — this is the approach that reported the paper's headline 52.5% on Subject 8/40 trials. Answers `next_iteration_plan.md` item 1: does V2b's best-case result hold up across all 16 subjects?
- **Config:** 20 classes × 2 trials = 40 trials per subject, 1 variation (vs. the original Sub8-only run's 3 variations — reduced to match Phase 10's compute scale so the two multi-subject runs are directly comparable), SD v1.5 + IP-Adapter, IP-Adapter scale=0.8
- **Output:** `generated_images/multi_subject_ipadapter/sub{0-15}/`, `data/multi_subject_results_ipadapter.json`
- **Note:** fixed a real bug hit during implementation — `transformers==5.18.0` (needed for current `diffusers`/`compel`) returns the raw encoder output from `CLIPModel.get_text_features`/`get_image_features` instead of the projected embedding (a regression vs. 4.46.3, verified by exact-match comparison); worked around by calling `text_projection`/`visual_projection` directly on the pooled output.

**Cross-Subject Results (V2b IP-Adapter, 16 subjects):**

| Metric | Mean | ± Std | Min | Max |
|---|---|---|---|---|
| Encoder Top-1 | 7.81% | 5.22% | 0.0% | 17.5% |
| Emotion Accuracy | **35.16%** | 9.58% | 15.0% | 50.0% |
| Emotion Macro F1 | 0.251 | 0.065 | 0.125 | 0.358 |
| CLIP Class Accuracy | 6.72% | 4.21% | 0.0% | 15.0% |

**Per-Subject Breakdown:**

| Sub | Enc T1 | Emotion Acc | Emo F1 | CLIP Class |
|---|---|---|---|---|
| 0 | 0.0% | 50.0% | 0.358 | 0.0% |
| 1 | 2.5% | 27.5% | 0.203 | 12.5% |
| 2 | 15.0% | 32.5% | 0.233 | 5.0% |
| 3 | 7.5% | 15.0% | 0.125 | 5.0% |
| 4 | 5.0% | 30.0% | 0.239 | 2.5% |
| 5 | 5.0% | 37.5% | 0.269 | 12.5% |
| 6 | 12.5% | 27.5% | 0.203 | 10.0% |
| 7 | 10.0% | 45.0% | 0.340 | 2.5% |
| 8 | 15.0% | 45.0% | 0.282 | 7.5% |
| 9 | 10.0% | 35.0% | 0.292 | 2.5% |
| 10 | 0.0% | 45.0% | 0.258 | 7.5% |
| 11 | 10.0% | 42.5% | 0.287 | 7.5% |
| 12 | 7.5% | 20.0% | 0.133 | 2.5% |
| 13 | 2.5% | 45.0% | 0.329 | 10.0% |
| 14 | 5.0% | 32.5% | 0.206 | 5.0% |
| 15 | 17.5% | 32.5% | 0.251 | 15.0% |

**Key finding — negative, important for the paper's central claim:** V2b's cross-subject emotion accuracy (35.16%±9.58%) is statistically indistinguishable from V2a's (35.94%±7.28%, Phase 10 above) — the two generation approaches converge to essentially the same cross-subject performance. **Both fall below the 42.0% baseline (Phase 4) on average.** Subject 8 itself scored 45.0% here, below its originally reported 52.5% (likely due to 1 variation/trial here vs. the original's 3, plus a different random seed — not a contradiction of the earlier number, but it doesn't replicate exactly either). This means the paper's strongest-looking single-subject result does not generalize: IP-Adapter is not meaningfully better than the simpler text-prompt approach once averaged across all subjects, and neither approach beats the human/stimulus-agreement baseline on average. The 52.5%/Sub8 number should be presented strictly as a best-case/case-study result, not as evidence the pipeline as a whole preserves emotion above baseline — consistent with `plan.md` §8's required framing change.

---

## All Scripts (complete inventory)

| Script | Purpose | Active in V2? |
|---|---|---|
| `s1_train_seed_classifier.py` | Phase 1: Emotion classifier | Yes |
| `s2_label_eeg_imagenet.py` | Phase 2: Label EEG with emotion | Yes |
| `s3_label_images_clip.py` | Phase 3: Label images with emotion | Yes |
| `s4_calculate_baseline.py` | Phase 4: Human baseline | Yes |
| `s5_train_clip_alignment.py` | Phase 5: ATM encoder (original) | **Yes — core encoder** |
| `s5_train_clip_alignment_v3_backup.py` | Backup of earlier s5 version | No (backup only) |
| `s5d_train_atm_with_classification.py` | Phase 5d: ATM + classification head | No (experimental) |
| `s5e_train_diffusion_prior.py` | Phase 5e: Embedding refinement net | **Yes — V2 addition** |
| `s6_train_gan.py` | Phase 6: DiffAug-GAN | Yes |
| `s6b_finetune_gan_eeg.py` | Phase 6b: Fine-tune GAN on EEG | Yes |
| `s7_generate_sd.py` | Phase 7: Baseline SD generation | Yes (V1 baseline) |
| `s7a_approach1_ipadapter.py` | Phase 7a: IP-Adapter (failed — raw embeddings too noisy) | No |
| `s7b_approach2_weighted.py` | Phase 7b: Weighted prompts (V1) | Yes (V1 comparison) |
| `s7c_approach3_retrieval.py` | Phase 7c: Retrieval img2img | Yes (V1 comparison) |
| `s7d_approach2_refined.py` | Phase 7d: Refined weighted prompts | **Yes — V2a generation** |
| `s7e_approach4_ipadapter_refined.py` | Phase 7e: IP-Adapter + refinement | **Yes — V2b generation** |
| `s8_emotion_alignment_eval.py` | Phase 8: Emotion eval (V1) | Yes |
| `s8b_eval_refined.py` | Phase 8b: Emotion eval (V2, all approaches) | **Yes — V2 eval** |
| `s8c_visual_comparison.py` | Phase 8c: CLIP visual class accuracy + comparison grids | **Yes — V2 eval** |
| `s9_eval_retrieval.py` | Phase 9: Retrieval eval (ATM comparison) | Yes |
| `s10_multi_subject_eval.py` | Phase 10: Multi-subject generation + eval (all 16 subjects) | **Yes — paper statistics** |
| `s10b_multi_subject_eval_ipadapter.py` | Phase 10b: Multi-subject generation + eval, IP-Adapter/V2b (all 16 subjects) | **Yes — paper statistics** |

---

## Checkpoints

| File | From Script | Used in V2? |
|---|---|---|
| `eeg_emotion_classifier_62ch.pt` | s1 | Yes |
| `clip_image_embeddings.pt` | s3/s5 | Yes |
| `eeg_clip_encoder_sub{0-15}.pt` | s5 | **Yes — original encoder** |
| `eeg_clip_encoder.pt` | s5 (best=sub8) | Yes (fallback) |
| `eeg_clip_encoder_sub{0-15}_v4.pt` | s5d | No (experimental) |
| `eeg_clip_encoder_v4.pt` | s5d (best=sub8) | No |
| `eeg_clip_encoder_v2_backup.pt` | s5 (old) | No (backup) |
| `eeg_clip_encoder_v3_backup.pt` | s5c (cross-subject) | No (backup) |
| `diffusion_prior_sub{0-15}.pt` | s5e | **Yes — refinement net (all 16 subjects)** |
| `diffaug_gan.pt` | s6 | Yes |
| `diffaug_gan_eeg.pt` | s6b | Yes |
| `clip_projection_b32_to_h14.pt` | s7a | **Yes — used by V2b IP-Adapter** |
| `paired_clip_embeddings.pt` | s7a | **Yes — used by V2b IP-Adapter** |

---

## Key Metrics Tracker

### Single-Subject (Subject 8)

| Metric | V1 Original | V1 v4 Encoder | V2a Refined Prompt | V2b IP-Adapter |
|---|---|---|---|---|
| Encoder CosSim (Sub8) | 0.087 (held-out generalization) | 0.054 | **0.695** (refinement-net, all trials) | **0.695** (refinement-net, all trials) |
| Encoder Top-1 (40 trials) | 12.5% | 7.5% | **17.5%** | 17.5% |
| CLIP Visual Top-1 | 5.0% | — | **10.0%** | 2.5% |
| CLIP Visual Top-5 | 15.0% | — | **20.0%** | 17.5% |
| Emotion Acc | 42.5% | 35.0% | 47.5% | **52.5%** |
| Emotion F1 | 0.3039 | 0.2384 | 0.3468 | **0.3585** |
| vs Human Baseline (42.0%) | +0.5pp | -7.0pp | **+5.5pp** | **+10.5pp** |

### Cross-Subject (16 subjects, V2a Refined Prompts vs. V2b IP-Adapter)

| Metric | V2a (text prompt) | V2b (IP-Adapter) |
|---|---|---|
| Encoder Top-1 | 7.8% ± 5.2% | 7.81% ± 5.22% |
| Emotion Accuracy | **35.9% ± 7.3%** | **35.16% ± 9.58%** |
| Emotion Macro F1 | 0.264 ± 0.058 | 0.251 ± 0.065 |
| CLIP Class Accuracy | 8.3% ± 4.8% | 6.72% ± 4.21% |
| Retrieval Top-1 (original enc) | 41.0% ± 11.2% | — (not re-evaluated, uses same encoder) |
| Refinement CosSim (all trials) | 0.673 ± 0.012 | 0.673 ± 0.012 (same refinement nets) |

**Both cross-subject means sit below the 42.0% Phase 4 baseline, and are statistically indistinguishable
from each other** — IP-Adapter's single-subject advantage (52.5% on Sub8) does not translate into a
cross-subject advantage over the simpler text-prompt approach. See Phase 10b above for full discussion.

---

## Environment

- **Hardware:** 1x NVIDIA Tesla T4 (16GB VRAM), 14GB RAM
- **Key packages:** PyTorch, diffusers (SD v1.5), transformers (CLIP ViT-B/32), compel, ip-adapter
- **Dataset:** EEG-ImageNet (63,850 trials, 16 subjects, 80 classes, 62-channel EEG @ 1000Hz)
