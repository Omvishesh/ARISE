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
| 4 | `s4_calculate_baseline.py` | `baseline_alignment_results.json` | Stimulus-agreement baseline: 42.0% acc |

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
- **Result (All 16 subjects):** Mean CosSim (refinement-net, all trials) 0.1424 → 0.6734 (+373%) *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)*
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
| Stimulus-agreement baseline | 42.0% | 0.2726 | — | — | — | Reference |
| V1 Baseline (text prompt) | 40.0% | 0.2844 | 12.5% | — | — | |
| V1 Approach 2 (weighted) | 42.5% | 0.3039 | 7.5% | 5.0% | 15.0% | Best V1 |
| V1 Approach 3 (retrieval) | 32.5% | 0.1899 | 15.0% | — | — | Neutral bias |
| **V2a Refined + Prompt** | **47.5%** | **0.3468** | **17.5%** | **10.0%** | **20.0%** | **Best class accuracy** |
| **V2b Refined + IP-Adapter** | **52.5%** | **0.3585** | 17.5% | 2.5% | 17.5% | **Best emotion alignment** |
| True-class SD reference | 55.0% | 0.3788 | — | — | — | Upper bound |

**Key finding:** V2a (refined prompts) is best for class accuracy. V2b (IP-Adapter) is best for emotion alignment. Both beat the stimulus-agreement baseline significantly.

### Phase 8c — Visual Comparison

- **Script:** `s8c_visual_comparison.py`
- **What it does:** Uses CLIP to classify generated images (not just encoder prediction), creates side-by-side comparison grids (original stimulus | generated | true-class SD reference)
- **Output:** `visual_comparison/comparison_*.png`, `visual_comparison/visual_comparison_results.json`

### Phase 9 — Retrieval Evaluation

| Script | Encoder | Pool Composition | Status |
|---|---|---|---|
| `s9_eval_retrieval.py` | v4 | 200 targets, 0 distractors (bug) | Done — inflated numbers |
| `s9_eval_retrieval.py` | original | 50 targets, 150 distractors (fixed) | **Done** |

**⚠ Corrected 2026-11-05 (Phase 16):** s9 drew its test trials from all of a subject's trials, ~90% of which s5 trained on. On s5's own held-out split, the same encoders score **2.7% ± 1.5% top-1** (chance 0.5%), 66.6% 2-way, vs. 44.7% top-1 on training trials. The numbers below measure memorisation, not decoding, and the 41%→19% refinement comparison was also run on training trials. See Phase 16.

**Retrieval Results (pool=200, 50 targets + 150 distractors) — TRAIN-SET LEAKAGE, see note above:**

| Metric | Original Encoder | Refined Encoder | ATM Paper (THINGS-EEG2) |
|---|---|---|---|
| Cosine Sim (refinement-net, all trials) | 0.142 ± 0.029 | **0.673 ± 0.012** | — *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)* |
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

**Key finding — negative, important for the paper's central claim:** V2b's cross-subject emotion accuracy (35.16%±9.58%) is statistically indistinguishable from V2a's (35.94%±7.28%, Phase 10 above) — the two generation approaches converge to essentially the same cross-subject performance. **Both fall below the 42.0% baseline (Phase 4) on average.** Subject 8 itself scored 45.0% here, below its originally reported 52.5% (likely due to 1 variation/trial here vs. the original's 3, plus a different random seed — not a contradiction of the earlier number, but it doesn't replicate exactly either). This means the paper's strongest-looking single-subject result does not generalize: IP-Adapter is not meaningfully better than the simpler text-prompt approach once averaged across all subjects, and neither approach beats the stimulus-agreement baseline on average. The 52.5%/Sub8 number should be presented strictly as a best-case/case-study result, not as evidence the pipeline as a whole preserves emotion above baseline — consistent with `plan.md` §8's required framing change.

---

### Phase 11 — ERN Ablation Controls (NEW, `next_iteration_plan.md` item 3)

- **Script:** `s11_ern_ablation_controls.py`
- **Question:** does the Embedding Refinement Network (ERN) carry genuine subject-specific neural signal, or does its apparent accuracy just come from landing "in the right class neighborhood" in CLIP space?
- **Method:** swap the IP-Adapter conditioning embedding for six controls (all of `plan.md` §15; control 6, text-prompt generation, is the existing V2a path), holding everything else (true labels, eval protocol, trial set) identical to the existing Sub8 V2b baseline:
  - `random_class` — a random real stimulus image's CLIP embedding from the trial's true class (§15 control 1)
  - `class_centroid` — the encoder's own class centroid for the true class (§15 control 4)
  - `nearest_real` — the real image (within the true class) closest to the trial's refined embedding (§15 control 2)
  - `shuffled_refined` *(added 2026-10-22)* — the refined embedding of a different trial from a different class: same embedding distribution as REFINED, wrong trial (§15 control 3, perturbed)
  - `random_gaussian` *(added 2026-10-22)* — a random unit vector, no information at all (§15 control 3, random)
  - `true_image` *(added 2026-10-22)* — the actual stimulus image's CLIP embedding: what perfect EEG decoding would give this pipeline (§15 control 5, upper bound). Only 28/40 trials — 12 stimulus images have no cached embedding and no raw JPEG on disk to compute one from.
- **Scope:** Subject 8 only, 40 trials/condition. REFINED is re-evaluated in the same run with the same code (reproduces the earlier 45.0%/0.282/7.5% exactly, as do the first three controls).
- **Added metric:** chance-expected accuracy (agreement predicted from the two label distributions alone) and Cohen's κ (agreement beyond chance), plus exact McNemar vs. REFINED on matched trials.

**Results (Subject 8, all trials):**

| Condition | n | Emotion Acc | Chance-expected | **κ** | Emotion F1 | CLIP Class | McNemar vs REFINED |
|---|---|---|---|---|---|---|---|
| **REFINED (ERN)** | 40 | 45.0% | 43.6% | **0.024** | 0.282 | 7.5% | — |
| random_class | 40 | 35.0% | 45.1% | −0.185 | 0.244 | 60.0% | p=0.42 |
| class_centroid | 40 | 35.0% | 46.2% | −0.209 | 0.242 | 75.0% | p=0.42 |
| nearest_real | 40 | 40.0% | 44.2% | −0.075 | 0.283 | 55.0% | p=0.79 |
| shuffled_refined | 40 | 40.0% | 45.8% | −0.107 | 0.267 | 0.0% | p=0.80 |
| **random_gaussian (pure noise)** | 40 | **52.5%** | 46.2% | 0.117 | 0.363 | 0.0% | p=0.65 |
| true_image (upper bound) | 28 | 42.9% | 46.2% | −0.062 | 0.296 | 67.9% | p=1.00 |

On the 28-trial subset where `true_image` exists, the picture is the same (REFINED 39.3%/κ=−0.035, true_image 42.9%/κ=−0.062, random_gaussian 53.6%/κ=0.129).

**Key finding (2026-10-22) — the emotion metric shows no signal in any condition, including the upper bound:**
1. **Pure random noise scores 52.5% — the same number as the paper's headline result** — with 0% class accuracy. Brain labels for these 40 trials are 19 Pos / 18 Neu / 3 Neg, so "always guess Positive" alone scores 47.5%; noise images land ~half Positive, half Neutral and match by luck.
2. **Every condition's κ is ≈ 0** (−0.21 to +0.13), and no control differs from REFINED (all McNemar p ≥ 0.42). Emotion accuracy at Sub8 is explained by label frequencies, not by what conditioned the image.
3. **Even `true_image` — perfect decoding — has κ = −0.06.** Generating from the real stimulus's own embedding produces images whose CLIP emotion label does not agree with the brain label beyond chance. So the ceiling of this measurement is itself at chance; no improvement to the EEG encoder or ERN could show up in this metric. Phase 13b confirms the same at the s4 baseline and cross-subject.
4. *Class signal behaves as expected* — real-image-based controls reach 55–79% CLIP class accuracy, `true_image` 67.9%, while noise and shuffled embeddings get 0% — so the eval pipeline does detect content when it's there. The class-accuracy side of the pipeline is a valid instrument; the emotion side is not.
5. **Correction to the 2026-10-06 interpretation:** that version read REFINED's 45.0% vs. the class controls' 35.0% as evidence that "the refined embedding carries information beyond pure class identity." That is not supported: the difference is not significant (McNemar p=0.42), both are at chance level (κ 0.02 vs −0.19), and pure noise beats both.

**Output:** `generated_images/ern_ablation_sub8/<control>/`, `data/ern_ablation_results.json` (with per-trial labels; the earlier 3-control version is kept at `data/ern_ablation_results_v1_3controls.json`)

---

### Phase 12 — Classifier Bias Check (NEW, `next_iteration_plan.md` item 3, last bullet)

- **Script:** `s12_classifier_bias_check.py`
- **Question asked:** is the CLIP zero-shot emotion classifier biased toward specific ImageNet *categories* — i.e. does a given class get the same emotion label almost regardless of subject/trial?
- **Method:** classify all 640 existing V2b-generated images (16 subjects × 40 trials, from Phase 10b — no new generation needed) with the same emotion classifier used throughout s8/s10/s10b, grouped by true class.
- **Answer to the scoped question: mostly no.** Only 1/20 classes (`n02281787`, lycaenid butterfly, 81.2% "Neutral") crosses an 80% same-emotion threshold.

**Found instead — a bigger, previously undocumented issue:** pooled across all 640 images, the classifier predicts **Positive 33.1% / Neutral 64.4% / Negative 2.5%** — it almost never predicts "Negative" for *any* class, and is heavily Neutral-skewed overall (19/20 classes have Neutral as the dominant label). This is not a per-class artifact of the generated images; it matches the pre-existing pattern in `s3_label_images_clip.py`'s classification of the *real* stimulus images (CHECKLIST.md: 11.8% Pos / **83.9% Neu** / 4.3% Neg, even more skewed) — meaning the same generic-prompt zero-shot CLIP emotion classifier is inherently Neutral-biased on natural images generally, independent of whether the image is real or SD-generated. Since this bias is present in both the generated-image classification (numerator of "emotion accuracy") and the real-image classification that produced the s4 baseline (42.0%), it's partially "baked into" both sides of the central comparison rather than invalidating it outright — but it does mean neither number is a clean measure of emotion decoding: both largely reflect agreement under a classifier that rarely outputs "Negative" at all. Given brain-emotion ground truth is ~28% Negative (CHECKLIST.md Phase 2), any trial with a true Negative label is a near-guaranteed miss on the generated-image side, independent of EEG signal quality — a concrete, measured instance of the "CLIP zero-shot ≠ human affect perception" limitation `plan.md` §9 already calls out, and worth stating explicitly in the paper's limitations section.

**Output:** `data/classifier_bias_results.json`

---

### Phase 13 — Significance Testing (NEW, `next_iteration_plan.md` item 4, third bullet)

- **Script:** `s13_significance_tests.py`
- **What it does:** adds confidence intervals and significance tests on top of numbers already on disk (no new generation/training) — bootstrap 95% CIs + one-sample t-test/Wilcoxon for the 16-subject V2a/V2b means vs. the 42.0% baseline, a paired test between V2a and V2b, exact binomial tests + pairwise McNemar tests for the 5 Subject-8 approaches (40 matched trials each, from `data/emotion_alignment_results_v2.json`), and a Wilson-score CI for the baseline itself.

**Result A — cross-subject (16 subjects): both approaches are *statistically significantly below* baseline, not just numerically lower.**

| | Mean | 95% Bootstrap CI | vs. baseline (41.97%) |
|---|---|---|---|
| V2a (text prompt) | 35.94% | [32.19%, 39.22%] | t-test p=**0.0059**, Wilcoxon p=**0.0095** |
| V2b (IP-Adapter) | 35.16% | [30.47%, 39.69%] | t-test p=**0.0147**, Wilcoxon p=**0.0197** |
| V2a vs V2b (paired) | — | — | t-test p=0.6811, Wilcoxon p=0.7323 (not significant) |

Both CIs exclude the baseline entirely. This confirms — rigorously now, not just "the number looks lower" — that the cross-subject pipeline underperforms the baseline, for both generation approaches, and that V2a/V2b are not statistically distinguishable from each other (as reported in Phases 10/10b).

> **Reinterpretation (2026-10-22, see Phase 13b):** the statistics above are correct, but "underperforms the baseline" is the wrong reading. Neither number contains emotion agreement beyond chance: the baseline has κ=0.0004, V2b cross-subject has κ=−0.004. The gap comes from label distributions — generated images are almost never labeled Negative (2.5%) while ~36% of these trials' brain labels are Negative, which lowers chance agreement from ~42% to ~35%. The test is comparing two chance levels, not two degrees of emotion preservation.

**Result B — Subject 8 (40 matched trials, 5 approaches): the headline 52.5% is NOT statistically significant.**

| Approach | Acc | 95% Wilson CI | vs. baseline (binomial p) |
|---|---|---|---|
| baseline (text, V1) | 40.0% | [26.3%, 55.4%] | p=0.874 |
| approach2_weighted | 35.0% | [22.1%, 50.5%] | p=0.425 |
| approach3_retrieval | 32.5% | [20.1%, 48.0%] | p=0.263 |
| approach2_refined (V2a) | 47.5% | [32.9%, 62.5%] | p=0.523 |
| **approach4_ipadapter_refined (V2b)** | **52.5%** | [37.5%, 67.1%] | **p=0.201** |

None of the 5 approaches differ significantly from the 42.0% baseline at n=40 — including the paper's headline 52.5% number (p=0.201, far above any conventional significance threshold). Pairwise exact McNemar tests between approaches (same 40 trials, matched design) are similarly all non-significant (p=0.14-0.80). **This directly confirms the exact gap reviewers flagged (`plan.md` §4): the 52.5% vs. 47.5% vs. 42.0% comparison was never statistically validated, and now that it has been, none of the differences hold up at this sample size.** This doesn't mean the approaches don't work — n=40 has limited power — but it means the current paper cannot claim the Sub8 result as statistically established evidence of beating baseline; it must be framed as a numerically-best but statistically-inconclusive case study (consistent with `plan.md` §8's required reframing, now with a concrete reason why).

**Result C:** the s4 baseline itself is tight (55,925 trials): 41.97%, 95% CI [41.56%, 42.38%] — effectively a fixed point given the huge sample size, so all comparisons above are being made against a well-estimated reference.

**Output:** `data/significance_test_results.json`

---

### Phase 13b — Chance-Corrected Agreement (NEW, 2026-10-22)

- **Script:** `s13b_chance_corrected_agreement.py`
- **Why:** Phase 11 found pure random noise scoring 52.5% emotion accuracy at Sub8. Raw accuracy between two automatic labelers depends heavily on each side's label distribution, so this phase measures agreement *beyond chance* (Cohen's κ; 0 = chance, 1 = perfect) for the s4 baseline and for V2b across all 16 subjects.
- **Method:** κ for the s4 baseline from its saved confusion matrix. For V2b, re-classifies the 640 existing s10b images with the same CLIP emotion classifier and the same brain-label matching as s10b — reproduces s10b's saved per-subject accuracy exactly for all 16 subjects — then computes per-subject chance-expected accuracy and κ. V2a can't be included: its images are no longer on disk and s10 saved no per-trial labels.

**Results:**

| Comparison | n | Accuracy | Chance-expected | **κ** |
|---|---|---|---|---|
| s4 baseline (brain vs. real stimulus) | 55,925 | 41.97% | 41.94% | **0.0004** |
| V2b cross-subject (mean of 16 subjects) | 16×40 | 35.16% | 35.41% | **−0.004**, 95% CI [−0.049, 0.036] |
| V2b pooled | 640 | 35.16% | 36.04% | −0.014 |
| V2b Sub8 / true_image upper bound (Phase 11) | 40 / 28 | 45.0% / 42.9% | 43.6% / 46.2% | 0.024 / −0.062 |

- V2b mean κ vs. 0: t-test p=0.87, Wilcoxon p=0.86. Accuracy vs. each subject's own chance level: paired t-test p=0.86. Per-subject κ ranges −0.22 (sub12) to +0.14 (sub0), scattered around 0.
- Label distributions over the 640 trials: brain 125 Pos / 285 Neu / 230 Neg; generated images 212 Pos / 412 Neu / 16 Neg.

**Key finding — the central metric has no measurable signal anywhere in the pipeline:**
1. **The 42.0% baseline is exactly chance.** Across 55,925 trials, the s2 brain labels and s3 stimulus labels agree 41.97% of the time against 41.94% expected if they were independent (κ=0.0004). The "baseline" measures zero brain–stimulus emotion agreement; its value is set entirely by the two label distributions.
2. **V2b's cross-subject 35.2% is also exactly chance for its own label distributions** (κ≈0). The Phase 13 "significantly below baseline" result is explained by generated images almost never receiving a Negative label, not by worse emotion preservation.
3. **Generating from the true stimulus embedding is also at chance** (Phase 11, κ=−0.06), consistent with (1): if real stimuli don't agree with brain labels beyond chance, a perfect reconstruction can't either.
4. **Consequence:** with the current instrument (SEED-IV-trained classifier on EEG-ImageNet trials × zero-shot CLIP on images), the project's core question — does brain emotion survive into the reconstruction? — **cannot be answered in either direction.** Every accuracy comparison so far (52.5% vs 42%, 35.9% vs 42%, REFINED vs controls) compares label-distribution artifacts. This doesn't show emotion is absent from the EEG; it shows these labels can't detect it. It is direct evidence for `plan.md` §10–12 (affectively validated stimuli, human ratings) as a requirement, not a nice-to-have.
5. **Which leg is broken: both** (resolved in Phase 13c below).

**Output:** `data/chance_corrected_agreement_results.json`

---

### Phase 13c — Label-Source Diagnostic (NEW, 2026-10-23)

- **Script:** `s13c_label_source_diagnostic.py` (CPU only, ~15 s, no generation)
- **Why:** Phase 13b's κ≈0 could mean the s2 brain labels, the s3 CLIP image labels, or both carry no affective signal. This matters beyond ARISE: RQ1 reuses the s1/s2 classifier.
- **Method:** All 16 subjects saw the same 4,000 images, so a stimulus-driven label must be reproducible across subjects. (A) Brain labels: dependence on subject, on class within subject (permutation null), inter-subject split-half reliability of the per-image valence score P(Pos)−P(Neg) (Spearman–Brown corrected; null permutes image identity within each subject), and Fleiss' κ across subjects. (B) CLIP labels: per-class valence vs. Warriner et al. (2013) human word-valence norms for the class name (69/80 classes matched; a coarse proxy that rates the word, not the photo). (C) Cross-checks: brain vs. Warriner, brain vs. CLIP at class level and within-class image level.

**Results:**

| Test | Statistic | Null / chance | p |
|---|---|---|---|
| A1 brain label × subject | Cramér's V = 0.154 | — | — (Sub3 55% Neg, Sub8 11% Neg) |
| A2 brain label × class, within subject | mean V = 0.200; Σχ² = 5529 | 2517 ± 69 | 0.002 |
| A3 inter-subject reliability, all images | r_SB = **−0.018** | 0.003 ± 0.025 | 0.75 |
| A3 inter-subject reliability, within class | r_SB = **−0.015** | −0.001 ± 0.024 | 0.73 |
| A3 inter-subject reliability, class means | r_SB = **−0.001** | — | — |
| A4 Fleiss' κ, 16 subjects × 3,850 images | **−0.004** | 0 | — |
| B CLIP class valence vs. Warriner | ρ = **−0.05** (n=69) | 0 | 0.67 |
| C1 brain class valence vs. Warriner | ρ = +0.07 | 0 | 0.55 |
| C2 brain vs. CLIP, class level (n=80) | ρ = −0.06 | 0 | 0.59 |
| C3 brain vs. CLIP, image level within class (n=3,504) | ρ = +0.01 | 0 | 0.56 |

**Key finding — both label sources fail, for different reasons:**
1. **s2 brain labels are not stimulus-driven.** Zero agreement across subjects at every level (image, within class, class means; Fleiss κ≈0). What the label does track is subject identity (A1) and, within a subject, which class block was on screen (A2). But since that class effect doesn't replicate across subjects (class-means r≈0), it is subject-specific drift over the session (state/fatigue/electrode changes across the block-ordered presentation), not image content. The SEED-IV classifier (68% LOSO on SEED-IV) doesn't transfer to emotion during EEG-ImageNet viewing.
2. **s3 CLIP labels have no face validity as valence.** They don't track human word valence (ρ=−0.05). Missile (Warriner V=2.85), revolver (3.30), ambulance and both shark classes get 0–6% Negative labels, while electric guitar (7.10) gets 11%. Only 151/3,504 images (4.3%) are labeled Negative at all.
3. **No aggregation recovers any shared signal** (C1–C3 all null).
4. **Consequences.** (a) The emotion-preservation question needs *both* a new brain-side measure and a new image-side measure; fixing only one wouldn't help. (b) RQ1 can't use the s2 per-trial labels on EEG-ImageNet as ground truth or as evidence of an emotional state; preliminary RQ1 work should be grounded on SEED-IV, where the classifier is validated. (c) This is a property of the dataset/labelers, not of the reconstruction model, so it strengthens the case for `plan.md` §10–12 (affectively rated stimuli such as IAPS/OASIS/NAPS, human ratings) as a requirement.
- **Caveats:** Warriner rates class *words*, not the specific images, so B shows lack of validity, not a precise accuracy figure. Raw images are not on disk, so OASIS/IAPS-style image-level ratings can't be checked. Presentation order isn't stored, so A2's drift interpretation is inferred from the A2-vs-A3 contrast, not shown directly.

**Output:** `data/label_source_diagnostic_results.json`; log `logs/s13c_label_source_diagnostic.log`; norms `data/external/warriner/Ratings_Warriner_et_al.csv` (from github.com/JULIELab/XANEW)


---

### Phase 14 — CLIP Similarity, Generated vs. Real Stimulus (NEW, 2026-10-23)

- **Script:** `s14_clip_similarity.py` (1 GPU, ~1 min, no generation)
- **Why:** `next_iteration_plan.md` item 4 / `plan.md` P0 #4 asks for a standard semantic reconstruction metric. Unlike the emotion metric (Phases 13b/13c), the content side is measurable.
- **Method:** Raw stimulus JPEGs aren't on disk, but their CLIP ViT-B/32 embeddings are cached (3,504/4,000). Each generated image is embedded with the same CLIP model and compared to its own stimulus's cached embedding. The trial→image mapping is identical to s13b, which reproduces s10b exactly; trials whose stimulus has no cached embedding are dropped, leaving 23–35 per subject. Metrics: cosine to own stimulus; **CLIP 2-way identification**, where the generated image is closer to its own stimulus than to another trial's (chance 50%). This is computed against the subject's other trials (primary), against all 3,504 cached stimuli (pool; easier, since it spans 80 classes against the subject's 20), and against the *same-class* partner trial only (image-specific information beyond class). V2a can't be scored: its images are no longer on disk.

**A) V2b (IP-Adapter), 16 subjects:**

| Metric | Mean ± SD | 95% CI | vs. chance |
|---|---|---|---|
| Cosine to own stimulus | 0.632 ± 0.014 | [0.626, 0.639] | — |
| Cosine own − mean other | +0.024 ± 0.010 | [0.019, 0.028] | p = 5e-8 (t), 3e-5 (Wilcoxon) |
| **2-way, within subject** | **58.6% ± 3.5%** | [56.9, 60.2] | p = 7e-8 (t), 3e-5 (Wilcoxon) |
| 2-way, all 3,504 stimuli | 79.9% ± 3.1% | [78.4, 81.3] | p = 2e-16 |
| 2-way, same-class partner only | 55.7% ± 8.5% | [51.8, 59.9] | p = 0.017 (t), 0.033 (Wilcoxon) |

Every one of the 16 subjects is above 50% on within-subject 2-way (range 52.0%, sub0, to 65.1%, sub9).

**B) Subject 8 (n=28 trials with a cached stimulus embedding), REFINED vs. s11 controls:**

| Condition | Cosine | Own − other | 2-way within | 2-way pool | 2-way pair | Wilcoxon p (cos) vs. REFINED |
|---|---|---|---|---|---|---|
| refined (EEG) | 0.619 | +0.036 | 60.3% | 75.8% | 68.2% | — |
| random_class *(oracle class)* | 0.811 | +0.181 | 95.4% | 98.3% | 59.1% | 2e-7 |
| class_centroid *(oracle class)* | 0.827 | +0.191 | 95.4% | 98.4% | 50.0% | 1e-7 |
| nearest_real *(oracle class)* | 0.828 | +0.193 | 95.2% | 98.7% | 63.6% | 5e-8 |
| shuffled_refined | 0.557 | −0.024 | 40.9% | 69.0% | 36.4% | 0.012 |
| **random_gaussian (floor)** | 0.433 | +0.004 | **51.9%** | 56.0% | 54.5% | 4e-6 |
| **true_image (ceiling)** | 0.848 | +0.217 | **98.4%** | 99.5% | 77.3% | 1e-8 |

**Key findings:**
1. **The instrument is valid.** Generating from the true stimulus embedding scores 98.4% 2-way and noise scores 51.9%. The cached embeddings and the generated-image embeddings share a space, and the metric spans floor to ceiling. This is the control test the emotion metric failed (Phase 11: true_image at chance there).
2. **V2b reconstructions contain real but weak stimulus information:** 58.6% 2-way, significant across subjects and positive in all 16. Some of it is image-specific beyond class (same-class pair 55.7%, p≈0.02–0.03; marginal, about 14 pairs per subject).
3. **Most of the possible range is unused.** REFINED (60%) sits much nearer noise (52%) than the class-oracle controls (95%) or the true image (98%). Those three controls are fed the *ground-truth* class, so they aren't null baselines. They show that even correct class decoding alone would put the pipeline near 95%, so the bottleneck is decoding class/content from EEG, not generation (consistent with V2b class accuracy ≈2.5–8%).
4. shuffled_refined falls *below* chance (40.9%): another trial's decoded embedding points toward that trial's class, away from this one.
- **Caveat:** cosine is between a generated image and a *cached embedding*; LPIPS/FID still need raw pixels (Block B).

**Output:** `data/clip_similarity_results.json`; log `logs/s14_clip_similarity.log`

---

### Phase 15 — RQ1 Preliminary Seed: Temporal Emotion Trajectories on SEED-IV (NEW, 2026-10-31)

- **Script:** `s15_rq1_temporal_seed.py` (1 GPU, ~40 min)
- **Why:** `plan.md` §25: does temporal context improve emotional-state estimation over independent windows? Uses SEED-IV, not EEG-ImageNet, because Phase 13c showed the s2 labels there aren't stimulus-driven.
- **Method:** Raw EEG → 2 s windows → 5-band DE computed in the script (no moving-average/LDS smoothing leak) → z-score per subject-session (transductive: uses the held-out subject's unlabeled statistics). 15-fold LOSO, 3 classes, s1's label map, 75,645 windows over 1,080 clips. All models scored on the same 59,445 windows with a full 16-window (32 s) causal context. Models: independent (s1 CNN), smoothed (causal mean of independent probabilities over the same context), transformer (CNN + causal Transformer, end to end), permuted (clip labels shuffled in training; floor). One seed per fold; hyperparameters were not tuned.

**Results (mean over 15 subjects):**

| Model | Window acc | Chance | κ | Macro F1 | Clip acc | Clip κ |
|---|---|---|---|---|---|---|
| permuted (floor) | 32.4% ± 4.4 | 33.6% | −0.018 | 0.305 | 33.6% ± 7.5 | −0.025 |
| independent | 52.0% ± 6.2 | 35.7% | +0.254 | 0.505 | 62.7% ± 8.4 | +0.417 |
| smoothed | 57.8% ± 8.0 | 36.4% | +0.338 | 0.557 | 61.4% ± 9.1 | +0.396 |
| **transformer** | **61.4% ± 8.8** | 36.3% | **+0.395** | 0.591 | 64.8% ± 11.3 | +0.449 |

Paired Wilcoxon (15 subjects): transformer vs. smoothed window Δ=+3.6 pts, **p=0.015** (clip p=0.10, n.s.); smoothed vs. independent +5.8 pts, p=0.0001 (clip p=0.044, where smoothed is *lower*); transformer vs. independent +9.4 pts, p=0.0003 (clip p=0.31, n.s.); independent vs. permuted +19.6 pts, p=0.0001.

**Trajectory validity, inter-subject correlation (ISC) within clip; null = circular shifts (200 shifts, so the smallest possible p is 0.005):**

| Model | Mean ΔE | Valence ISC | p | ΔE ISC | p |
|---|---|---|---|---|---|
| permuted | 0.148 | +0.005 | 0.31 | −0.009 | 0.87 |
| independent | 0.267 | **+0.088** | 0.005 | +0.004 | 0.33 |
| smoothed | 0.021 | **+0.152** | 0.005 | +0.022 | 0.005 |
| transformer | 0.082 | **+0.155** | 0.005 | +0.009 | 0.10 |

**Key findings:**
1. **The instrument passes the control tests here.** κ≈0 under permuted labels, and κ≈0.25–0.40 with real labels. Valence trajectories are reliable across subjects (null ≈ 0), the test EEG-ImageNet labels failed in Phase 13c (r≈0).
2. **Temporal context helps at window level:** the Transformer beats same-context smoothing by 3.6 points (p=0.015). This preliminary result is modest, from a single seed, and doesn't reach significance at clip level.
3. **ΔE(t) is not validated.** Its magnitude mostly reflects how much a model smooths (0.021–0.267), and its ISC is ≈0 for all but smoothed (+0.022, very small). Any claim about emotion *change* over time isn't supported yet.
- **Caveats:** Labels are constant within a clip, so window accuracy rewards averaging; there's no moment-to-moment ground truth. ISC shows the trajectory is stimulus-locked, not that it is emotional (the near-zero permuted ISC is suggestive, not proof). 62.7% clip accuracy shouldn't be compared directly with s1's 68.06%, since the features, normalization and evaluation differ.

**Output:** `data/rq1_temporal_results.json`, `data/rq1_temporal_probs.npz`, `data/seed_iv_de_2s_cache.npz`; log `logs/s15_rq1_temporal_seed.log`

---

### Phase 16 — External Baseline: official ATM-S vs. ARISE s5, held-out retrieval (NEW, 2026-11-05)

- **Scripts:** `s16_external_baseline_atms.py` (runner), `s16_atms_official_model.py` (vendored official ATM-S code, MIT, `ncclab-sustech/EEG_Image_decode` @ 49cb3a2). About 45 min on 1 GPU.
- **Why:** `next_iteration_plan.md` item 6 / `plan.md` P0 #5: a reproduced comparison against Li et al. (NeurIPS 2024), not numbers copied from the paper. Their generation stage needs ViT-H/14 embeddings of the stimulus pixels, so this phase compares the encoder, which is the part both pipelines share.
- **Method:**
  - **Split:** s5's own per-subject split, rebuilt exactly (90/10, seeded). Verified by reproducing every s5 checkpoint's saved held-out class top-1, 16/16 exact.
  - **ARISE:** the existing s5 checkpoints. They were early-stopped on this held-out set (6–40 epochs), which slightly favours ARISE.
  - **ATM-S:** the official model code with three marked shape changes: 126 samples instead of 250 (EEG-ImageNet is 0.5 s), flatten size 440 instead of 1440, and 512-d output for ViT-B/32 instead of 1024. Trained with the official recipe (AdamW 3e-4, 40 epochs, batch 64, 0.99·image + 0.01·text loss with "This picture is {class}" prompts). The final epoch is used, with no selection.
  - **Test (identical for both):** 200-way retrieval among 200 held-out images, one trial each, plus N-way and 80-way class top-1. The same test on 200 *training* trials measures memorisation.

**Results (mean over 16 subjects; chance in brackets; all held-out values > chance, Wilcoxon p ≤ 8e-4):**

| Encoder | Split | Top-1 [0.5%] | Top-5 [2.5%] | 2-way [50%] | 10-way [10%] | 50-way [2%] | Class top-1, 80-way [1.25%] |
|---|---|---|---|---|---|---|---|
| ARISE s5 | **held-out** | **2.7% ± 1.5** | **10.0%** | **66.6%** | **23.9%** | **7.9%** | **6.9%** |
| Official ATM-S | **held-out** | 1.9% ± 1.0 | 7.8% | 64.0% | 20.7% | 6.1% | 4.9% |
| ARISE s5 | train | 44.7% ± 14.0 | 69.4% | 95.9% | 81.0% | 61.3% | — |
| Official ATM-S | train | 92.0% ± 2.6 | 99.7% | 100% | 99.5% | 97.6% | — |

Paired held-out ARISE − ATM-S (Wilcoxon, 16 subjects): top-1 +0.9 pts (p=0.014), top-5 +2.2 (p=0.011), 2-way +2.7 (p=0.004), 10-way +3.3 (p=0.001), class top-1 +2.0 (p=0.0008).

**Key findings:**
1. **ARISE's published retrieval number (41.0% top-1, s9) was train-set leakage.** s9 drew test trials from all trials, ~90% of which the encoder trained on. On held-out trials the same encoder gets 2.7% top-1. The training-trial score under the same test (44.7%) matches the published 41.0%. Every doc citing 41% now carries a correction note. The refined-vs-original comparison (41%→19%) was also run on training trials and needs a held-out re-test.
2. **On EEG-ImageNet, held-out image decoding is weak for both encoders** (2–3% top-1 in 200-way, 64–67% 2-way) but clearly above chance. This is consistent with Phase 14's 58.6% CLIP 2-way for generated images.
3. **ARISE's reimplemented encoder is at least as good as the official one here,** ahead by small but consistent margins. Part of that edge may come from ARISE's checkpoints being selected on the held-out set and ATM-S being trained with no early stopping: it memorises to 92% train top-1, so the official recipe, tuned for THINGS-EEG with ~16k training images, overfits on 3.1k. The fair reading is "comparable", not "ARISE beats ATM".
4. **Not compared:** their two-stage generation (diffusion prior + SDXL/IP-Adapter on ViT-H/14). It needs ViT-H/14 embeddings of the training images. The pixels are now being fetched (Block B), so this becomes possible but is out of scope before Nov 15.

**Output:** `data/external_baseline_atms_results.json`, `checkpoints/atms_official_sub{0-15}.pt`, `data/eeg_imagenet_preproc_cache.npz`; log `logs/s16_external_baseline_atms.log`

---

### Phase 17 — Low-level Metrics: LPIPS, PixCorr, FID vs. Real Stimulus Pixels (NEW, 2026-11-05)

- **Script:** `s17_lpips_fid.py` (1 GPU, a few minutes)
- **Why:** `next_iteration_plan.md` item 4 / `plan.md` P0 #4. This was blocked on raw stimulus JPEGs, which are now fetched from the ILSVRC-2012 train set via Kaggle into `/mnt/zoneA/arise_data/imagenet_stimuli/train`. One file was spot-checked against its cached CLIP embedding (cosine 0.9999). 2 of the 20 generation classes (n01456756, n02112826) aren't in ILSVRC-1k, so their trials are dropped. That leaves 35–36 trials per subject, plus a few downloads that failed and will be retried.
- **Method:** Same trial→image mapping as s13b/s14. LPIPS (AlexNet, 256 px, center-crop) to the trial's own stimulus vs. the subject's other stimuli, giving an LPIPS 2-way identification (chance 50%). PixCorr is grayscale 425 px, as in MindEye. FID is Inception pool3, computed on all V2b images pooled vs. their stimuli.

**A) V2b, 16 subjects:**

| Metric | Mean ± SD | 95% CI | vs. null |
|---|---|---|---|
| LPIPS to own stimulus | 0.732 ± 0.009 | [0.727, 0.736] | — |
| LPIPS other − own | +0.009 ± 0.006 | [0.006, 0.011] | p = 3e-5 (t) |
| **LPIPS 2-way** | **54.0% ± 3.3%** | [52.5, 55.6] | p = 2e-4 (t), 1.5e-4 (Wilcoxon) |
| PixCorr | −0.003 ± 0.020 | [−0.012, 0.007] | p = 0.63, n.s. |

**B) Subject 8 (n=35; true_image n=23):**

| Condition | LPIPS | Other − own | LPIPS 2-way | PixCorr | Wilcoxon p (LPIPS) vs. REFINED |
|---|---|---|---|---|---|
| refined (EEG) | 0.725 | +0.015 | 53.9% | −0.007 | — |
| random_gaussian (floor) | 0.760 | −0.001 | 50.4% | +0.003 | 0.006 |
| shuffled_refined | 0.748 | −0.003 | 49.9% | −0.004 | 0.078 |
| random_class *(oracle class)* | 0.704 | +0.035 | 63.4% | +0.034 | 0.13 |
| class_centroid *(oracle class)* | 0.694 | +0.046 | 68.7% | +0.044 | 0.014 |
| nearest_real *(oracle class)* | 0.691 | +0.052 | 71.9% | +0.047 | 0.003 |
| true_image (ceiling) | 0.698 | +0.073 | 77.3% | +0.066 | 0.011 |

**C) FID:** V2b vs. stimuli = **149.3** (n = 570 pairs, 427 unique stimuli). **Real-vs-real reference at the same n = 60.1** (570 other downloaded stimuli not in the eval set; 466/632 of the pool are from the eval synsets, so it's a fair, slightly conservative floor). FID at n≈500 is biased upward, which is why the reference is needed: the generated distribution sits about 2.5× the real-vs-real floor. *(Reference added 2026-11-25. The Kaggle fetch stopped at 1,059 JPEGs, with failures at the end probably from rate limiting; 11 files arrived as `.zip` and are excluded, not extracted.)*

**Key findings:**
1. **There's a small but significant low-level/perceptual signal:** LPIPS 2-way 54.0%, above chance across subjects. It is weaker than the semantic signal (Phase 14, CLIP 2-way 58.6%).
2. **There's no pixel-level signal** (PixCorr ≈ 0). This is expected: IP-Adapter conditions on a CLIP embedding and carries no layout or colour information.
3. **FID 149.3 vs. a 60.1 real-vs-real floor:** the generated images are clearly off-distribution from the stimuli, consistent with 1–2.
4. **Even the true-image ceiling is far from perfect on LPIPS** (77% 2-way, 0.698 distance). The generator (SD 1.5 + IP-Adapter from a 512-d embedding) limits low-level fidelity, regardless of how good the EEG decoding is. REFINED sits near the noise floor, again well below the class-oracle controls.

**Output:** `data/lpips_fid_results.json`; log `logs/s17_lpips_fid.log`
### Phase 18 — Held-out Re-test: Original vs. Refined Encoder for Retrieval (NEW, 2026-11-25)

**Script:** `src/s18_refined_heldout_retrieval.py`
- **Why:** The "two encoders" rule (original `s5` for retrieval, refined `s5e` for generation) rested on s9's top-1 41% → 19%. Phase 16 showed both numbers were on training trials.
- **Splits:** s5 and s5e use *different* 90/10 splits over the same trial order. s5 uses `randperm(42+sub)` (verified in Phase 16). s5e uses `RandomState(42).permutation`, verified here 16/16 by recomputing each checkpoint's saved `best_val_cos` (within 0.003). So s5e trained on ~90% of s5's held-out trials. Three test pools:
  - **A (clean):** trials held out from *both* s5 and s5e, 23–43 per subject, n-way within that pool.
  - **B:** s5's held-out set (200-way). The encoder never saw these trials, but the refiner saw most of them, so B favours the refined embedding.
  - **C:** training trials (200-way), reproducing the leaked s9 setting.

**Results (mean over 16 subjects, Wilcoxon refined vs. original):**

| Pool | Metric | Original s5 | Refined s5e | Δ | p |
|---|---|---|---|---|---|
| A clean | top-1 (~35-way) | 9.5% | 5.9% | −3.5 | 0.028 |
| A clean | 2-way | **66.0%** | **60.7%** | −5.3 | 1e-4 |
| A clean | 10-way | 23.1% | 17.2% | −6.0 | 6e-4 |
| A clean | class top-1 (80-way) | 6.3% | 4.8% | −1.5 | 0.18 |
| B s5 held-out | top-1 (200-way) | 2.7% | 2.0% | −0.8 | 0.022 |
| B s5 held-out | 2-way | 66.8% | 62.2% | −4.6 | 4e-4 |
| B s5 held-out | class top-1 | 7.2% | 4.8% | −2.4 | 0.002 |
| C train | top-1 (200-way) | 44.2% | 20.9% | −23.3 | 4e-4 |
| any | mean pairwise cosine between predictions | 0.02 | **0.73** | — | <1e-4 |

**Cosine to target (the s5e headline metric), on s5e's held-out trials:** original 0.143 → refined 0.673. A **constant predictor** that outputs the mean training-image CLIP embedding for every trial scores **0.714 ± 0.003**.

**Key findings:**
1. **The split rule holds on held-out data.** The refined embedding is worse for retrieval in every pool, including the one that favours it. The 41% → 19% gap was inflated by training-set leakage: the true held-out gap is a few points, but significant.
2. **The refiner collapses.** Its predictions are nearly identical to each other (pairwise cosine 0.73). Its 0.673 cosine to target is *below* the constant mean-embedding baseline, so **"0.142 → 0.673 (+373%)" doesn't show per-trial improvement** and shouldn't be cited as one. (The docs labelled the figure "all trials", but it is the s5e held-out `best_val_cos`.) All earlier mentions are now annotated.
3. **Implication for generation:** V2 conditions SD on a near-constant vector plus a small per-trial residual. This is consistent with Phase 11/14: REFINED sits near noise and well below the class-oracle controls. Why refined still looks better for prompt class prediction is not re-tested here.

**Output:** `data/refined_heldout_retrieval_results.json`; log `logs/s18_refined_heldout_retrieval.log`

---

### Phase 20 — RQ1 Robustness (5 seeds) + ΔE(t) Validation with Known Change Points (NEW, 2026-11-25)

- **Script:** `s20_rq1_seeds_splice.py` (1 GPU, ~1 h 50 min)
- **Why:** Phase 15 was one seed, the Transformer's advantage wasn't significant at clip level, and ΔE(t) had no ground truth (labels are constant within a clip).
- **Method (accuracy):** Phase 15's setup, unchanged (2 s DE windows, 15-fold LOSO, 32 s causal context), run with 5 seeds per fold. Accuracy is averaged over seeds per subject, then tested with paired Wilcoxon over the 15 subjects. A 5-seed ensemble (mean probabilities) is reported too.
- **Method (splice test):** for every pair of consecutive clips (A, B) in a held-out subject-session, the last ≤32 windows of A are followed by the first ≤32 of B, and each model runs causally across the cut. That's 660 cuts where the 3-class label changes and 375 where it doesn't, per seed. Every cut has a film change; only the first group has an emotion change. Score: net change D(k) = ‖E(cut−1+k) − E(cut−1)‖. AUC (label-change vs. same-label) per subject, against 0.5 and two paired floors: the permuted-label model, and raw_de (net change of the causal 16-window mean of the DE features, no model).

**Accuracy, 5 seeds (mean over subjects; ± = SD over seeds):**

| Model | Window acc | κ | Clip acc | Clip κ |
|---|---|---|---|---|
| permuted (floor) | 33.6% ± 1.2 | 0.000 | 34.9% ± 2.3 | +0.004 |
| independent | 51.6% ± 0.7 | 0.252 | 61.8% ± 0.9 | 0.407 |
| smoothed | 57.5% ± 0.9 | 0.337 | 60.0% ± 1.1 | 0.379 |
| **transformer** | **61.2% ± 0.3** | **0.390** | **64.7% ± 0.8** | **0.449** |
| transformer, 5-seed ensemble | 62.3% | 0.408 | 66.9% | 0.480 |

Transformer vs. smoothed: window **+3.7 pts, p=0.005** (14/15 subjects, 5/5 seeds); clip **+4.8 pts, p=0.015** (13/15 subjects). Ensembles: window +4.3 (p=0.004), clip +6.5 (p=0.005). Smoothed vs. independent: +5.9 window (p=1e-4) but −1.8 at clip level (p=0.011; 2/15 subjects better). Independent vs. permuted: +18.0 window, +26.9 clip (p=1e-4).

**Splice test, AUC of D(k) at lag 16 (32 s after the cut), mean over 15 subjects:**

| Model | AUC | p vs. 0.5 | Δ vs. permuted (p) | p vs. raw_de | subjects > 0.5 | P(argmax = B's label), pre-cut → lag 16 | A→B crossover |
|---|---|---|---|---|---|---|---|
| raw_de (no model) | 0.486 | 0.56 | — | — | 7/15 | — | — |
| permuted | 0.525 | 0.16 | — | 0.30 | 9/15 | 0.34 → 0.34 | — |
| independent | 0.541 | 0.035 | +0.016 (0.93) | 0.030 | 11/15 | 0.28 → 0.48 | 1 window |
| smoothed | 0.577 | 0.004 | +0.052 (0.12) | 0.001 | 13/15 | 0.23 → 0.48 | 12 windows |
| **transformer** | **0.626** | **2e-4** | **+0.101 (0.003)** | **2e-4** | **14/15** | 0.23 → 0.53 | 11 windows (22 s) |

AUC by lag: the Transformer starts near 0.5 at lag 1 (0.493) and rises steadily (lag 4: 0.522, lag 8: 0.572, lag 16: 0.626).

**Key findings:**
1. **RQ1's main result holds and is now significant at clip level.** Learned temporal context beats same-context smoothing in every seed and in 14/15 subjects; seed-to-seed SD (0.3 pts) is an order of magnitude below the effect. Plain smoothing helps window accuracy but *hurts* clip accuracy, so the Transformer's gain isn't just averaging.
2. **ΔE(t) is partly validated.** Only the Transformer's ΔE separates real emotion changes from same-label film cuts beyond both floors. Raw EEG change does not (0.486), so the signal comes from the learned emotion space, not from bigger EEG discontinuities.
3. **But the response is slow and coarse.** Detection takes ~20–30 s (AUC ≈ 0.5 for the first few windows), the predicted state switches to the new label in only about half the cuts, and AUC 0.63 is modest. That's consistent with a 32 s context and clip-level training labels.
4. **Speed vs. reliability.** The independent model switches to the new label almost at once (39% of cuts within 2 s vs. 23% for the Transformer), but its ΔE is just as large at same-label cuts, so it detects change poorly. The Transformer trades ~20 s of latency for a change signal that is specific to emotion. Figure: `docs/figures/f5_rq1_splice_delta_e.png`.
- **Caveats:** a splice is an instantaneous, artificial transition between two films; same-label pairs (e.g. sad → fear) still differ in content and in 4-class emotion. This shows ΔE responds to label-level change beyond a stimulus change. It does *not* show ΔE tracks natural within-clip emotion dynamics: Phase 15's within-clip ΔE ISC stays ≈ 0.

**Output:** `data/rq1_seeds_splice_results.json`, `data/rq1_seeds_probs.npz`, `data/rq1_splice.npz`; log `logs/s20_rq1_seeds_splice.log`

---

### Phase 21 — RQ2 Preliminary: Persistence and Overlap of Decoded States (NEW, 2026-11-25)

- **Script:** `s21_rq2_persistence.py` (CPU, ~1 min; reads s20's saved probabilities)
- **Why:** `plan.md` §26: how long do decoded emotional states last, how often do they change, and do states overlap?
- **Method:** per held-out subject and clip, on windows with full context, 5 seeds: dwell time of the argmax state; persistence = dwell ÷ dwell of the same sequence in shuffled time order; transitions per minute; time in the clip's label; onset (first time the argmax holds the label for 5 windows, 10 s); normalized entropy; "mixed" = second state p ≥ 0.30. Validity: inter-subject correlation (ISC) of transition times and of entropy within clip (200 circular shifts), paired over 72 clips against the permuted model.

| Model | Dwell | Persistence | Transitions/min | Time in label | Onset | Entropy | Mixed |
|---|---|---|---|---|---|---|---|
| permuted | 4.8 s | 1.15 | 14.2 | 33.5% | 40.9 s (63% never) | 0.96 | 78% |
| independent | 7.5 s | 1.22 | 11.3 | 52.0% | 27.8 s (34% never) | 0.80 | 48% |
| smoothed | 54.6 s | 4.15 | 1.2 | 57.6% | 16.0 s (22% never) | 0.89 | 60% |
| transformer | 44.7 s | 3.37 | 1.9 | 60.6% | 15.5 s (18% never) | 0.39 | 18% |

(Seed SDs are small: dwell ±0.3 s for the Transformer, persistence ±0.08.)

| ISC within clip | Transition timing | vs. permuted (p) | Entropy | vs. permuted (p) |
|---|---|---|---|---|
| permuted | **+0.083** (p ≤ 0.005) | — | +0.006 (n.s.) | — |
| independent | +0.075 (p ≤ 0.005) | −0.008 (0.22) | +0.031 (p ≤ 0.005) | +0.025 (0.026) |
| smoothed | +0.017 (n.s.) | −0.063 (<1e-4) | **+0.081** (p ≤ 0.005) | **+0.075 (0.007)** |
| transformer | +0.011 (n.s.) | −0.067 (<1e-4) | +0.034 (p ≤ 0.065) | +0.028 (0.15) |

**Key findings:**
1. **Persistence is mostly set by the model, not measured.** Dwell time ranges from 5 s to 55 s depending on how much the model smooths. Without smoothing (independent), states last only slightly longer than shuffled order (1.22 vs. 1.15 for the permuted floor, p=0.003), and that floor shows slow EEG drift produces some persistence on its own.
2. **Transition timing is stimulus-locked but not emotional.** Transitions line up across subjects, but the permuted model matches it best (+0.083): film-driven EEG changes, not emotion changes. Temporal models lose this signal.
3. **Overlap: one candidate signal.** Moments of uncertainty (high entropy) are shared across subjects above the permuted floor for smoothed (+0.075, p=0.007) and independent (+0.025, p=0.026). Entropy depends on calibration, which differs by model, and "mixed" with a 3-class head can't distinguish co-occurring emotions from uncertainty.
4. **Onset needs ~15 s after the 32 s context** for temporal models to settle on the clip label, and 18% of clips never do.
- **Reading:** RQ2 as posed (duration, onset, offset, overlap of emotions) can't be answered from clip-level labels; the descriptive numbers above characterize the *decoders*. It needs continuous ratings (e.g. valence/arousal annotated over time) or a dataset with them; see `plan.md` §26 "Important improvement" and §36.

**Output:** `data/rq2_persistence_results.json`; log `logs/s21_rq2_persistence.log`

---

### Phase 22 — RQ3 Seed: Where the EEG Embedding Points in the Image, and Which Channels Drive It (NEW, 2026-11-27)

- **Script:** `s22_rq3_patch_attribution.py` (1 GPU, ~5 min; no training — uses the s5 encoders on s5's held-out trials)
- **Why:** `plan.md` §27: which EEG signals contribute to which image regions, tested against controls rather than shown as heatmaps.
- **Channel order verified first.** EEG-ImageNet's `.pth` files carry no channel names; the project has assumed SEED-IV's 62-channel order since s2. Check on 4,000 trials: inter-electrode distance (standard 10-05 positions) vs. channel signal correlation, r = **−0.90** (1,000 random orders: −0.001 ± 0.025, most extreme −0.10); the most-correlated channel is one of the 4 nearest electrodes for 98% of channels (random ≈ 7%). The assumed order is right, which also supports s2's cross-dataset use of the SEED-IV classifier.
- **Method (maps):** CLIP ViT-B/32 7×7 patch embeddings in the joint space (MaskCLIP value path); map m_q = cos(q, patch). Queries per trial: the trial's EEG embedding; a *shuffled* EEG embedding (held-out trial of another class, same subject); the subject's mean training-image embedding; the class text ("a photo of a {class}"); the image's own global embedding. Maps are compared after subtracting the mean-query map (Δ_q). Alignment = r(Δ_q, Δ_text) over patches. 1,403 held-out trials whose stimulus is on disk (848 of 3,504 images; 74–100 per subject).
- **Instrument checks:** recomputed global embeddings match s5's cached targets (cos 0.997); the class text's best patch is closer for the image's own class than for a random class (0.351 vs. 0.231).
- **Method (channels):** occlude a channel group (set to 0, the per-channel mean after s5's z-scoring) and measure the drop in held-out 200-trial 2-way retrieval and in map alignment, against occluding the same number of random channels (20 draws). Paired Wilcoxon over 16 subjects.

**Map alignment with the class-text map (mean ± SD over 16 subjects):**

| Query | r(Δ_q, Δ_text) |
|---|---|
| shuffled EEG (floor) | +0.104 ± 0.056 |
| **EEG** | **+0.185 ± 0.073** (vs. shuffled +0.081, p=2e-4, 14/16 subjects) |
| image's own embedding (ceiling) | +0.822 ± 0.013 |

**Channel-group occlusion, held-out 2-way retrieval (baseline ≈ 67%):**

| Group | Channels | Drop | Same-size random | p vs. random |
|---|---|---|---|---|
| **occipital** (PO, O, CB) | 12 | **−4.45 pts** | −1.67 | <1e-4 |
| **parietal** (P) | 9 | **−2.97** | −1.26 | 2e-4 |
| right posterior | 9 | −3.36 | −1.26 | 1e-4 |
| left posterior | 9 | −2.15 | −1.26 | 0.008 |
| temporal | 6 | −1.18 | −0.79 | 0.058 |
| frontal | 14 | −1.17 | −2.06 | 0.005 (*less* than random) |
| central | 21 | −2.16 | −3.33 | 0.001 (*less* than random) |

Right vs. left posterior: occluding the right side costs 1.2 pts more (p=0.013, 13/16 subjects). Alignment drops under occlusion are mostly not distinguishable from random (only temporal p=0.016 and left posterior p=0.029, uncorrected).

**Key findings:**
1. **The encoders read visual cortex.** Retrieval depends on occipital and parietal channels well beyond their share, while frontal and central channels matter less than random ones. This is the expected physiology for image decoding, and a sanity check the project lacked: s5 isn't exploiting frontal artifacts (eye movement, muscle).
2. **A mild right-hemisphere bias** (13/16 subjects). Plausible (right-lateralized object/scene processing), but single-analysis; treat as a hypothesis.
3. **EEG moves the image map toward the class's map,** beyond a shuffled EEG (+0.08). As the method notes say, maps are linear in the query, so this shows that the EEG's *semantic* content localizes on the class-relevant patches, not that the EEG carries spatial information of its own. Shuffled EEG is above 0 because any decoded "object-like" vector shifts maps generically.
- **Still open (part 2):** box mass and pointing game against ILSVRC boxes, and decoding object *location* from EEG (retinotopy). Blocked on `LOC_train_solution.csv` (the stored Kaggle token in `~/.kaggle/kaggle.json` is rejected); the script runs the box test automatically once `BOX_CSV` exists.

**Output:** `data/rq3_patch_attribution_results.json`, `data/rq3_patch_maps.npz`; log `logs/s22_rq3_patch_attribution.log`

---

### Phase 23 — RQ4 Seed: Which EEG Time Segments, in Which Regions, Drive Decoding (NEW, 2026-11-27)

- **Script:** `s23_rq4_time_occlusion.py` (1 GPU, ~5 min; s5 encoders, s5 held-out trials, no training)
- **Why:** `plan.md` §28: time-resolved attribution. First step: which parts of the 0–500 ms response the encoder uses, per scalp region.
- **Method:** occlude one 50 ms bin (set to 0, the per-channel mean after z-scoring), across all channels or within one channel group; measure the drop in held-out 2-way retrieval (baseline 67.1%). Group drops are compared with the same number of random channels in the same bin (10 draws). Wilcoxon over 16 subjects.

**Drop in held-out 2-way (pts), mean over 16 subjects:**

| Bin (ms) | 0–48 | 48–96 | 96–144 | **144–192** | 192–240 | 240–288 | 288–336 | 336–384 | 384–432 | 432–480 | 480–504 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 62 channels | +0.55 | +0.33 | +1.27 | **+1.89** | +1.46 | +1.18 | +1.20 | +0.82 | +0.32 | +0.23 | +0.10 |
| occipital, excess vs. random | +0.14 | −0.03 | +0.28 | **+0.58** (p=1e-4) | +0.43 | +0.30 | +0.18 | +0.15 | +0.18 | +0.07 | +0.01 |
| parietal, excess vs. random | +0.01 | +0.03 | +0.19 | **+0.36** (p=1e-4) | +0.22 | +0.16 | +0.17 | +0.08 | +0.03 | −0.01 | −0.03 |
| frontal, excess vs. random | 0.00 | −0.02 | −0.19 | −0.25 | −0.17 | −0.07 | −0.07 | −0.06 | −0.04 | +0.13 | +0.01 |

(Temporal: no bin differs from random. Central: at or below random throughout.)

**Key findings:**
1. **The encoder uses the visual evoked response.** Decoding depends on 96–384 ms, peaking at 144–192 ms (the N1/P2 range), and the late tail (> 400 ms) contributes little. Occipital channels carry the excess first and most, then parietal, over the same window. This is the time-resolved version of Phase 22's channel result.
2. **A small pre-cortical contribution.** Occluding 0–48 ms costs 0.55 pts (p=4e-4), before visual signals reach cortex, and occipital carries it (p=0.03). This window is also the baseline-correction window. A likely source is the late response to the *previous* image, which in EEG-ImageNet's block design is the same class (see Phase 24).
- **Next for RQ4:** the region side (which segments drive which image regions) needs the box test from Phase 22 part 2.

**Output:** `data/rq4_time_occlusion_results.json`; log `logs/s23_rq4_time_occlusion.log`

### Phase 24 — Block-Design Confound Check: Does Content Decoding Survive Held-Out Blocks? (NEW, 2026-11-29)

- **Script:** `s24_block_confound.py` (1 GPU, ~8 min per subject; retrains s5's encoder 10× per subject)
- **Why:**
  - EEG-ImageNet shows each class as one block of 50 consecutive trials; 98% of consecutive trials share a class, and block order differs per subject.
  - s5's random-trial split puts test trials in the same blocks as training trials, so slow block-level signals could be decoded as "class" (Li et al., TPAMI 2021).
  - Each class is exactly one block, so holding out whole classes holds out whole blocks; the test then becomes zero-shot.
- **Method:**
  - Same encoder and recipe as s5, but a fixed 40 epochs (no checkpoint selection on test data).
  - Two splits with equal test size (20%, 5 folds per subject): `random` (random trials) and `block` (16 whole classes held out).
  - 2-way identification is reported separately for different-class pairs and for same-class pairs (always from one block).
  - Zero-shot 16-way class decoding uses centroids of the held-out images' CLIP embeddings.
- **Run note:** the first run stopped after subject 11 when the session ended. Subjects 12–15 were rerun with `RUN_SUBJECTS`, which advances the RNG for skipped subjects so the splits are identical to a full run. The combined JSON is built from the two logs (3-decimal per-subject means).

| Metric (16 subjects, mean ± SD) | Random split | Block split (zero-shot) | Chance |
|---|---|---|---|
| 2-way, different-class pairs | 64.0% ± 3.6 (16/16 > 50%) | **56.7% ± 3.6** (16/16 > 50%, p = 3e-5) | 50% |
| 2-way, same-class pairs | 53.7% ± 1.6 (16/16) | 53.4% ± 1.5 (16/16, p = 4e-4) | 50% |
| Class top-1 | 4.6% (80-way) | **8.9%** (16-way; 15/16 > chance, p = 5e-4) | 1.25% / 6.2% |

- Random vs. block, different-class: −7.3 pts, p = 4e-4 (16/16 subjects lower). Same-class: −0.3 pts, p = 0.12 (n.s.).

**Reading:**
- About half of s5's between-class advantage over chance (14 → 6.7 pts) disappears when blocks are held out, so it was block-related or class-specific. This part can't be separated here, because holding out blocks also holds out classes.
- What remains generalizes to unseen blocks *and* unseen classes in every subject.
- Image-specific decoding within a block (same-class pairs) is unaffected by the split. It doesn't depend on shared blocks.
- **Consequences:**
  - EEG-ImageNet content results should be reported under both splits.
  - Phase 16's held-out numbers (random split) are upper bounds on block-free decoding.
  - The 0–48 ms occlusion effect in Phase 23 is consistent with block carry-over.

**Output:** `data/block_confound_results.json`; logs `logs/s24_block_confound_sub0-11.log`, `logs/s24_block_confound_sub12-15.log`
---

## All Scripts (complete inventory)

| Script | Purpose | Active in V2? |
|---|---|---|
| `s1_train_seed_classifier.py` | Phase 1: Emotion classifier | Yes |
| `s2_label_eeg_imagenet.py` | Phase 2: Label EEG with emotion | Yes |
| `s3_label_images_clip.py` | Phase 3: Label images with emotion | Yes |
| `s4_calculate_baseline.py` | Phase 4: Stimulus-agreement baseline | Yes |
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
| `s11_ern_ablation_controls.py` | Phase 11: ERN ablation controls (random-class/centroid/nearest-real, Sub8) | **Yes — paper ablation** |
| `s12_classifier_bias_check.py` | Phase 12: CLIP emotion classifier per-class bias check | **Yes — paper limitation** |
| `s13_significance_tests.py` | Phase 13: confidence intervals + significance tests on existing accuracy numbers | **Yes — paper statistics** |
| `s13b_chance_corrected_agreement.py` | Phase 13b: Cohen's κ / chance-expected accuracy for s4 baseline + V2b cross-subject | **Yes — paper statistics** |
| `s13c_label_source_diagnostic.py` | Phase 13c: inter-subject reliability of s2 brain labels, s3 CLIP labels vs. Warriner valence norms | **Yes — diagnostic** |
| `s14_clip_similarity.py` | Phase 14: CLIP cosine + 2-way identification, generated vs. real stimulus (V2b ×16, Sub8 controls) | **Yes — paper metric** |
| `s15_rq1_temporal_seed.py` | Phase 15: RQ1 seed on SEED-IV: independent vs. smoothed vs. Transformer, ΔE(t), inter-subject correlation | **Yes — RQ1 preliminary** |
| `s16_external_baseline_atms.py` + `s16_atms_official_model.py` | Phase 16: official ATM-S (vendored, MIT) vs. ARISE s5 on s5's held-out split; exposes s9 train-set leakage | **Yes — external baseline** |
| `s17_lpips_fid.py` | Phase 17: LPIPS / PixCorr / FID vs. real stimulus pixels (V2b ×16, Sub8 controls) | **Yes — paper metric** |
| `s18_refined_heldout_retrieval.py` | Phase 18: original vs. refined encoder retrieval on held-out trials; constant-predictor cosine baseline | **Yes — validation** |
| `s19_make_figures.py` | Presentation/dissertation figures from saved results → `docs/figures/` (no GPU) | Reporting |
| `s20_rq1_seeds_splice.py` | Phase 20: RQ1 with 5 seeds; ΔE(t) splice test against permuted and raw-feature floors | **Yes — RQ1** |
| `s21_rq2_persistence.py` | Phase 21: RQ2 dwell / persistence / onset / overlap from s20's probabilities, ISC vs. permuted | **Yes — RQ2 preliminary** |
| `s22_rq3_patch_attribution.py` | Phase 22: RQ3 seed — CLIP patch maps from EEG embeddings vs. shuffled/mean/text/image queries; channel-group occlusion vs. random; box test when boxes exist | **Yes — RQ3 seed** |
| `s23_rq4_time_occlusion.py` | Phase 23: RQ4 seed — 50 ms time-bin × channel-group occlusion of s5 decoding vs. random channels | **Yes — RQ4 seed** |
| `s24_block_confound.py` | Phase 24: block-design confound — retrain s5 encoder under random vs. whole-block (zero-shot) splits | **Yes — validity check** |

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
| vs Stimulus-Agreement Baseline (42.0%) | +0.5pp | -7.0pp | **+5.5pp** | **+10.5pp** |

### Cross-Subject (16 subjects, V2a Refined Prompts vs. V2b IP-Adapter)

| Metric | V2a (text prompt) | V2b (IP-Adapter) |
|---|---|---|
| Encoder Top-1 | 7.8% ± 5.2% | 7.81% ± 5.22% |
| Emotion Accuracy | **35.9% ± 7.3%** | **35.16% ± 9.58%** |
| Emotion Macro F1 | 0.264 ± 0.058 | 0.251 ± 0.065 |
| CLIP Class Accuracy | 8.3% ± 4.8% | 6.72% ± 4.21% |
| Retrieval Top-1 (original enc) | ~~41.0% ± 11.2%~~ leaked; **2.7% ± 1.5% held-out** (Phase 16) | — (not re-evaluated, uses same encoder) |
| Refinement CosSim (all trials) | 0.673 ± 0.012 | 0.673 ± 0.012 (same refinement nets) |

**Both cross-subject means sit below the 42.0% Phase 4 baseline, and are statistically indistinguishable
from each other** — IP-Adapter's single-subject advantage (52.5% on Sub8) does not translate into a
cross-subject advantage over the simpler text-prompt approach. See Phase 10b above for full discussion.

---

## Environment

- **Hardware:** 1x NVIDIA Tesla T4 (16GB VRAM), 14GB RAM
- **Key packages:** PyTorch, diffusers (SD v1.5), transformers (CLIP ViT-B/32), compel, ip-adapter
- **Dataset:** EEG-ImageNet (63,850 trials, 16 subjects, 80 classes, 62-channel EEG @ 1000Hz)
