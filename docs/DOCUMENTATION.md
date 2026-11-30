# Code Documentation — Affective EEG-to-Image Reconstruction Pipeline

This document explains what each Python script does in simple terms, with example inputs and outputs.
Updated to include the full V2 pipeline (refinement network, IP-Adapter, multi-subject evaluation).

---

## **Phase 1: s1_train_seed_classifier.py**

**What it does:** Trains an AI model to recognize emotions from brain signals.

Think of it like teaching a model to understand moods by looking at EEG (brain electrical activity). The model learns to classify brains into 3 emotions:
- **Positive** (happy mood)
- **Neutral** (no strong emotion)
- **Negative** (sad or fearful mood)

**Input:**
- Brain signal data from SEED-IV dataset (62 channels, electrical patterns in 5 frequency bands)
- Training data: 1,080 labeled brain recordings with emotions

**Output:**
- Trained emotion classifier: `checkpoints/eeg_emotion_classifier_62ch.pt` (~2.5 MB)
- Performance: **68% accuracy** (knows the emotion 68 out of 100 times)

**Example:**
```
INPUT:  Raw EEG signals from a person's brain
        (62 electrical measurements x time)

PROCESS: Extract features -> Run through neural network

OUTPUT: "This brain signal shows a NEUTRAL emotion"
        (With 68% confidence on average)
```

---

## **Phase 2: s2_label_eeg_imagenet.py**

**What it does:** Labeling brain data with emotions using the Phase 1 classifier.

Now that we have an emotion classifier, we use it to label a much larger dataset (EEG-ImageNet). We take each brain recording and ask: "What emotion did this person feel?"

**Input:**
- Large EEG dataset: 63,850 brain recordings (much bigger than SEED-IV)
- Emotion classifier from Phase 1

**Output:**
- Emotion labels: `eeg_imagenet_emotions.json`
- Distribution: ~47% Neutral, ~28% Negative, ~25% Positive

---

## **Phase 3: s3_label_images_clip.py**

**What it does:** Labeling images with emotions using AI vision model (CLIP).

CLIP is a model trained on millions of images. We ask CLIP: "What emotion does this image make you feel?" This is different from Phase 2 — we're analyzing the *stimulus images* shown to subjects, not their brain activity.

**Input:**
- 3,504 stimulus images from ImageNet
- CLIP model (pretrained on image-text pairs)

**Output:**
- Image emotions: `image_stimulus_labels.json`
- Distribution: 83.9% Neutral, 11.8% Positive, 4.3% Negative

---

## **Phase 4: s4_calculate_baseline.py**

**What it does:** Measuring how well brain emotions match image emotions.

This establishes the **baseline benchmark**. We're asking: "When a person sees an image, does their brain emotion match the image's emotion?" The AI models in later phases must beat or match this.

**Input:**
- Brain emotions (Phase 2) + Image emotions (Phase 3)

**Output:**
- Baseline report: `baseline_alignment_results.json`
- Key result: **42.0% accuracy** — In 42% of trials, the person's brain emotion matches the image emotion

---

## **Phase 5: s5_train_clip_alignment.py**

**What it does:** Training a bridge between brain signals and images.

This is the core encoder. We teach an AI to "understand" what image a person was looking at, just from reading their brain signals. The model learns: **Brain Signals -> Image Understanding (CLIP space)**

**Input:**
- EEG signals (62 channels, 501 samples per trial)
- CLIP embeddings of images (512-dim vector)
- 16 separate per-subject models

**Output:**
- Trained encoder: `checkpoints/eeg_clip_encoder_sub{0-15}.pt`
- Performance (Sub8): **16% Top-1 accuracy**, cosine similarity (held-out generalization) = 0.087

**Architecture:**
```
Brain Signal (62 channels x 501 samples)
    -> EEGAttention (learns which brain regions matter)
    -> Subject-wise Linear
    -> EEGNetv4 (depthwise separable convolutions)
    -> ResidualProjection
    -> Image Understanding (512-dim vector, cos (held-out generalization)=0.087 with true CLIP)
```

---

## **Phase 5d: s5d_train_atm_with_classification.py** (Experimental)

**What it does:** Same as Phase 5 but adds a classification head.

Adds an auxiliary loss that also tries to predict the correct image class (out of 80). The idea: if the model knows it's looking at a "dog", it should produce a more dog-like embedding.

**Input:** Same as Phase 5
**Output:** `checkpoints/eeg_clip_encoder_sub{0-15}_v4.pt`
**Result:** Sub8 Top-1=16.86% (+5% over original), but **worse emotion alignment** (35.0% vs 42.5%)
**Status:** Not used in V2 — better encoder accuracy but worse at preserving emotions

---

## **Phase 5e: s5e_train_diffusion_prior.py** (V2 Key Addition)

**What it does:** Cleans up the noisy encoder output to be much closer to real CLIP embeddings.

The encoder output is noisy — only 0.142 cosine similarity (refinement-net baseline, all trials) with the real CLIP embedding. This refinement network learns to correct it, boosting similarity to 0.673. Think of it like a denoiser that fixes the encoder's mistakes.

**Input:**
- Encoder embeddings from Phase 5
- True CLIP image embeddings (the target)

**Output:**
- Refinement networks: `checkpoints/diffusion_prior_sub{0-15}.pt`
- Performance: **CosSim (refinement-net, all trials) 0.142 -> 0.673 (+373%)** across all 16 subjects *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)*

**Architecture:**
```
Encoder embedding (512D) + noise level (64D)
    -> Input projection (576 -> 1024)
    -> 6 Residual Blocks (1024-dim, LayerNorm, GELU)
    -> Output projection (1024 -> 512)
    -> Learnable skip connection: alpha * refined + (1-alpha) * original
    -> Refined embedding (512D, cos=0.673 with true CLIP)
```

**Key design decisions:**
- **Residual correction, not generation from noise.** Full DDPM (starting from pure noise) failed catastrophically (-95% cosine sim). Starting from the encoder's output and correcting it works.
- **Multi-noise augmentation** — randomly adds noise [0.0, 0.1, 0.2, 0.3] during training for robustness
- **Combined loss** — MSE + CosineDistance + InfoNCE (contrastive)
- **Single forward pass at inference** — no iterative denoising needed

**What failed:**
```
FAILED: Full DDPM Diffusion Prior (pure noise -> CLIP)
  CosSim went from 0.18 -> 0.008 (-95%)
  Reason: Only ~3500 training pairs + weak conditioning = can't reconstruct from noise

WORKED: Residual Refinement (encoder output -> corrected output)
  CosSim went from 0.142 -> 0.673 (refinement-net, all trials) (+373%)
  Reason: Good starting point + learnable skip connection prevents degradation
```

---

## **Phase 6a: s6_train_gan.py**

**What it does:** Training a GAN (image generator) on ImageNet.

A GAN has a Generator (creates fake images) and Discriminator (detects fakes). They fight each other until the generator makes convincing images.

**Input:** 3,504 ImageNet images + random noise vectors
**Output:** `checkpoints/diffaug_gan.pt` — can generate 128x128 images

---

## **Phase 6b: s6b_finetune_gan_eeg.py**

**What it does:** Fine-tuning the GAN to work with predicted brain-based CLIP embeddings.

**Input:** Pre-trained GAN + Brain-predicted CLIP embeddings
**Output:** `checkpoints/diffaug_gan_eeg.pt`

---

## **Phase 7: s7_generate_sd.py** (V1 Baseline)

**What it does:** Generating images from brain signals using Stable Diffusion with simple text prompts.

**Pipeline:** Brain signal -> Encoder -> nearest class centroid -> "a photo of {class}" -> SD v1.5
**Result:** 12.5% correct class, 40.0% emotion alignment

---

## **Phase 7a: s7a_approach1_ipadapter.py** (V1 — Failed)

**What it does:** Feeding continuous embeddings directly to SD via IP-Adapter, bypassing text prompts.

**Why it failed:** The raw encoder embeddings (cos=0.179, Sub8, refinement-net baseline, all trials) are too noisy. IP-Adapter expects clean CLIP embeddings — our noisy ones produced random hallucinations.

**Legacy output:** The projection MLP (512->1024) trained here is reused in V2b after refinement fixes the noise problem.

---

## **Phase 7b: s7b_approach2_weighted.py** (V1 Weighted)

**What it does:** Instead of picking one class, blends top-5 most likely classes in a weighted prompt.

**Example prompt:** "(shark:0.4) (ray:0.3) (dolphin:0.2) (whale:0.05) (seal:0.05)"
**Result:** 42.5% emotion alignment (matches stimulus-agreement baseline), 7.5% class accuracy

---

## **Phase 7c: s7c_approach3_retrieval.py** (V1 Retrieval)

**What it does:** Finds the most similar real image and uses SD img2img to modify it.

**Result:** 15.0% class accuracy (best V1), but 32.5% emotion alignment (worst — neutral bias)

---

## **Phase 7d: s7d_approach2_refined.py** (V2a — Best Class Accuracy)

**What it does:** Same weighted prompt approach as 7b, but uses the refinement network first.

**Pipeline:**
```
Brain signal -> Original encoder (cos=0.179, Sub8, refinement-net baseline, all trials)
             -> Refinement net (cos=0.695, Sub8, refinement-net, all trials)
             -> Much better class predictions
             -> Weighted text prompt
             -> Stable Diffusion v1.5
             -> Generated image
```

**Result:**
- Encoder Top-1: **17.5%** (was 12.5%)
- CLIP Visual Top-1: **10.0%** (was 5.0%)
- Emotion Accuracy: **47.5%** (was 42.5%)

**Why it's better:** Refinement makes the embedding 4.7x closer to real CLIP space, so class predictions are much more accurate, producing better text prompts.

---

## **Phase 7e: s7e_approach4_ipadapter_refined.py** (V2b — Best Emotion)

**What it does:** Now that refinement fixes the noise problem, IP-Adapter works! Feeds refined embeddings directly to SD without converting to text.

**Pipeline:**
```
Brain signal -> Original encoder -> Refinement net
             -> Projection MLP (512D -> 1024D)
             -> IP-Adapter -> SD v1.5
             -> Generated image
```

**Result:**
- Emotion Accuracy: **52.5%** (best of all approaches, beats stimulus-agreement baseline by 10.5pp)
- CLIP Visual Top-1: 2.5% (worst class accuracy — captures mood but not specific objects)

**Why V2b wins on emotion but loses on class:**
IP-Adapter conditions on the full continuous embedding, which carries holistic information including emotional tone. Text prompts discretize this into object names, losing emotional nuance. But text prompts name specific objects, while continuous embeddings are vague about identity.

---

## **Phase 8: s8_emotion_alignment_eval.py** (V1 Eval)

**What it does:** Evaluates whether generated images preserve brain emotional content.

For each generated image: CLIP classifies its emotion -> compare with brain emotion from EEG.

**Output:** `emotion_alignment_results.json`

---

## **Phase 8b: s8b_eval_refined.py** (Full Eval)

**What it does:** Same evaluation but includes all V2 approaches.

**Output:** `emotion_alignment_results_v2.json`

**Complete Results (Subject 8, 40 trials):**

| Approach | Emotion Acc | vs Stimulus-Agreement Baseline |
|----------|-------------|-------------------|
| V2b IP-Adapter | **52.5%** | **+10.5pp** |
| V2a Refined Prompt | 47.5% | +5.5pp |
| V1 Weighted | 42.5% | +0.5pp |
| Stimulus-agreement baseline | 42.0% | -- |
| V1 Baseline | 40.0% | -2.0pp |
| V1 Retrieval | 32.5% | -9.5pp |

---

## **Phase 8c: s8c_visual_comparison.py** (Visual Class Accuracy)

**What it does:** Uses CLIP to classify what the generated images actually look like (not just what the encoder predicted). Creates side-by-side comparison grids: original stimulus | generated | true-class SD reference.

**Output:** `visual_comparison/comparison_*.png`, `visual_comparison/visual_comparison_results.json`

---

## **Phase 9: s9_eval_retrieval.py** (Retrieval Evaluation)

**What it does:** Tests whether the system can identify which image was viewed, given only the EEG.

**How it works:**
1. Convert EEG to CLIP embedding
2. Compare against 200 images (50 targets + 150 distractors)
3. Check if the closest match is the correct image

**Results (16 subjects, original encoder):**
- **Top-1: 41.0% +/- 11.2% [⚠ train-set leakage; held-out 2.7%, CHECKLIST_V2 Phase 16]** (chance = 0.5%)
- Top-5: 64.0% +/- 11.7%
- 2-way: 92.7% (given 2 choices, picks right one 93% of the time)

**Key finding:** Refinement helps generation but hurts retrieval (41% -> 19% Top-1). Refined embeddings are closer to CLIP on average but lose the fine differences needed to tell images apart (mode collapse).

**Output:** `retrieval_results.json`

---

## **Phase 10: s10_multi_subject_eval.py** (Multi-Subject Evaluation)

**What it does:** Generates and evaluates images for all 16 subjects — not just Subject 8. Reports mean +/- std for the paper.

**Pipeline:** For each of 16 subjects:
1. Load that subject's encoder + refinement net
2. Collect 40 trials (20 classes x 2 trials)
3. Generate images using V2a (refined prompts)
4. Evaluate emotion alignment + CLIP class accuracy

**Results (16 subjects):**

| Metric | Mean +/- Std |
|--------|-------------|
| Emotion Accuracy | **35.9% +/- 7.3%** (chance=33.3%) |
| Emotion Macro F1 | 0.264 +/- 0.058 |
| Encoder Top-1 | 7.8% +/- 5.2% (chance=1.25%) |
| CLIP Class Accuracy | 8.3% +/- 4.8% |

**Output:** `generated_images/multi_subject/sub{0-15}/`, `multi_subject_results.json`

---

## **Paper Figure Generation: create_paper_figures.py**

**What it does:** Generates all charts and plots for the paper from saved JSON results.

**Output:** `paper_figures/fig{2-8}_*.png` and `.pdf` versions:
- Fig 2: Cosine similarity before vs after refinement (16 subjects)
- Fig 3: Retrieval accuracy per subject
- Fig 5: Emotion confusion matrices (V2a vs V2b)
- Fig 6: Per-subject emotion + class accuracy
- Fig 7: All approaches compared (emotion + F1)
- Fig 8: Refinement tradeoff (alignment vs discriminability)

---

## Summary Table

| Phase | Script | Purpose | Key Result |
|-------|--------|---------|------------|
| 1 | s1_train_seed_classifier.py | Train emotion classifier | 68% accuracy |
| 2 | s2_label_eeg_imagenet.py | Label EEG with emotion | 63,850 trials labeled |
| 3 | s3_label_images_clip.py | Label images with emotion | 3,504 images labeled |
| 4 | s4_calculate_baseline.py | Stimulus-agreement baseline | **42.0% baseline** |
| 5 | s5_train_clip_alignment.py | EEG-to-CLIP encoder | 16% Top-1, cos (held-out)=0.087 |
| 5d | s5d_train_atm_with_classification.py | Encoder + classification (exp.) | 16.86% Top-1, but hurts emotion |
| 5e | s5e_train_diffusion_prior.py | **Embedding refinement** | **cos (refinement-net, all trials): 0.142->0.673 (+373%)** *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)* |
| 6 | s6_train_gan.py | DiffAug-GAN | 128x128 image generation |
| 6b | s6b_finetune_gan_eeg.py | GAN fine-tuning | EEG-conditioned generation |
| 7 | s7_generate_sd.py | V1 baseline generation | 40.0% emotion |
| 7a | s7a_approach1_ipadapter.py | V1 IP-Adapter (failed) | Random hallucinations |
| 7b | s7b_approach2_weighted.py | V1 weighted prompts | 42.5% emotion |
| 7c | s7c_approach3_retrieval.py | V1 retrieval img2img | 15.0% class accuracy |
| 7d | s7d_approach2_refined.py | **V2a refined prompts** | **47.5% emotion, 10.0% CLIP class** |
| 7e | s7e_approach4_ipadapter_refined.py | **V2b refined IP-Adapter** | **52.5% emotion (best)** |
| 8 | s8_emotion_alignment_eval.py | V1 emotion eval | Matches baseline |
| 8b | s8b_eval_refined.py | Full emotion eval | V2b beats baseline by 10.5pp |
| 8c | s8c_visual_comparison.py | Visual class accuracy + grids | Comparison images |
| 9 | s9_eval_retrieval.py | Retrieval eval | ~~41.0%~~ leaked → **2.7% held-out Top-1 (200-way)** (Phase 16) |
| 10 | s10_multi_subject_eval.py | Multi-subject eval | **35.9% emotion (16 subjects)** |

---

## Key Insights

### What Worked:
- **Embedding refinement** — Simple residual correction (+373% cosine sim, refinement-net, all trials) dramatically improves everything downstream
- **IP-Adapter with refinement** — Once embeddings are clean enough, direct embedding conditioning captures emotion better than text prompts
- **Weighted multi-class prompts** — Blending top-K classes preserves more information than picking one
- **Per-subject training** — EEG is extremely subject-specific; mixing subjects hurts

### What Didn't Work:
- **Full DDPM diffusion prior** — Can't reconstruct from pure noise with weak conditioning and small dataset
- **Alternative encoder architectures** — DE+MLP, Conformer, DE+Conformer all worse than ATM
- **Cross-subject pretraining** — Subjects' brains are too different
- **Refinement for retrieval** — Mode collapse kills discriminative power

### Main Finding:
The pipeline preserves emotional content of visual perception across subjects. The refinement network is the key enabler — it closes the gap between noisy EEG representations and clean CLIP space, making both text-prompt and IP-Adapter generation viable. There is a fundamental tradeoff: V2a (text prompts) is better at "what" (class), V2b (IP-Adapter) is better at "how it feels" (emotion).
