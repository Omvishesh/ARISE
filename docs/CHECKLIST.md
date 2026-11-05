# Project Checklist — Affective EEG-to-Image Reconstruction

## Data

- [x] SEED-IV DE features — `data/seed_iv/processed_de/` (1,080 trials, 62ch × 5 bands)
- [x] EEG-ImageNet signals — `EEG-ImageNet/dataset/EEG-ImageNet_1.pth` (subjects 0–7, 31,950 trials)
- [x] EEG-ImageNet signals — `EEG-ImageNet/dataset/EEG-ImageNet_2.pth` (subjects 8–15, 31,900 trials)
- [x] EEG-ImageNet demographics — `EEG-ImageNet/dataset/demographic.md` (16 subjects)
- [x] ImageNet stimulus images — `EEG-ImageNet/images/` (80 synsets, 3,504/4,000 images — 496 missing from Winter 2021)

## Data Details

| Dataset | Location | Trials | EEG Shape | Labels |
|---|---|---|---|---|
| SEED-IV DE | `data/seed_iv/processed_de/` | 1,080 | (310, T) — 62ch × 5 bands × T timesteps | 0=neutral, 1=sad, 2=fear, 3=happy |
| EEG-ImageNet | `EEG-ImageNet/dataset/` | 63,850 | (62, 501) — 62ch × 501 samples @ 1000Hz | 80 ImageNet synset IDs |

## Pipeline

- [x] **Phase 1** — Train SEED-IV emotion classifier → `checkpoints/eeg_emotion_classifier_62ch.pt` (LOSO: 68.06% ± 7.03%)
- [x] **Phase 2** — Label EEG-ImageNet with brain emotion → `eeg_imagenet_emotions.json` (63,850 trials: ~47% Neutral, ~28% Negative, ~25% Positive)
- [x] **Phase 3** — Label stimulus images with CLIP emotion → `image_stimulus_labels.json` (3,504 images: 11.8% Pos, 83.9% Neu, 4.3% Neg)
- [x] **Phase 4** — Calculate stimulus-agreement baseline → `baseline_alignment_results.json` (Acc=42.0%, Macro F1=0.2726)
- [x] **Phase 5** — Train EEG-to-CLIP encoder (per-subject, faithful ATM architecture)
  - Architecture: EEGAttention(nhead=1) → subject_wise_linear → EEGNetv4 → ResidualProjection
  - Per-subject training (16 separate models, 40 epochs each, batch=512, lr=3e-4)
  - Best subject (#8): **Top-1=16.00%, Top-5=35.43%, CosSim (held-out)=0.087, iT1=4.57%, iT5=13.71%**
  - Mean across 16 subjects: Top-1=6.95%, Top-5=19.31%, CosSim (held-out)=0.045
  - Checkpoints: `checkpoints/eeg_clip_encoder_sub{0-15}.pt`, best → `eeg_clip_encoder.pt`
- [x] **Phase 6** — Train DiffAug-GAN → `checkpoints/diffaug_gan.pt`
  - 300 epochs on 3,504 images, D_loss ~1.49, G_loss ~1.63
  - Fine-tuned on predicted CLIP embeddings → `checkpoints/diffaug_gan_eeg.pt` (200 epochs)
  - Output: `generated_images/from_eeg_v2/`
- [x] **Phase 7** — High-quality image generation via Stable Diffusion
  - Pipeline: EEG → encoder → predict nearest class centroid → text prompt → SD v1.5
  - 40 trials (20 classes × 2 trials), 3 variations each + true-class reference = 160 images
  - Class prediction accuracy: 5/40 (12.5%) — 10× above chance (1.25% for 80 classes)
  - SD v1.5, fp16, 512×512, 50 steps, guidance_scale=7.5
  - Three approaches compared (see `SD_COMPARISON.md`):
    - Baseline: text prompt from predicted class
    - Approach 1: IP-Adapter with projected CLIP embeddings (failed — EEG too noisy)
    - Approach 2: Weighted multi-class prompts via Compel (best for emotion)
    - Approach 3: Retrieval-augmented img2img (best for class, 15.0%)
  - Output: `generated_images/sd_from_eeg/`, `sd_approach{1,2,3}_*/`
- [x] **Phase 8** — Emotion Alignment Evaluation
  - Evaluates whether generated images preserve brain emotional content
  - CLIP zero-shot emotion classification on generated images vs brain emotion labels
  - **Best result (Approach 2): Acc=42.5%, F1=0.3039 — matches stimulus-agreement baseline (42.0%, 0.2726)**
  - Baseline text-prompt: Acc=40.0%, F1=0.2844
  - Retrieval img2img: Acc=32.5%, F1=0.1899 (biased toward neutral)
  - True-class SD references: Acc=55.0%, F1=0.3788 (upper bound)
  - Output: `emotion_alignment_results.json`

## Scripts

| Phase | Script | Status |
|---|---|---|
| — | `EEG-ImageNet/download_images.py` | Done — 3,504/4,000 images |
| 1 | `s1_train_seed_classifier.py` | Done — LOSO 68.06% ± 7.03% |
| 2 | `s2_label_eeg_imagenet.py` | Done — 63,850 trials labeled |
| 3 | `s3_label_images_clip.py` | Done — 3,504 images labeled |
| 4 | `s4_calculate_baseline.py` | Done — 42.0% acc, 0.27 F1 |
| 5 | `s5_train_clip_alignment.py` | Done — Per-subject ATM, best Sub8: Top-1=16.00%, Top-5=35.43% |
| 6 | `s6_train_gan.py` | Done — 300 epochs + fine-tuned on EEG predictions (s6b) |
| 6b | `s6b_finetune_gan_eeg.py` | Done — 200 epochs fine-tune on predicted CLIP embeddings |
| 7 | `s7_generate_sd.py` | Done — SD 1.5 text-prompt generation, 160 images, 12.5% class accuracy |
| 7a | `s7a_approach1_ipadapter.py` | Done — IP-Adapter with projected embeddings (failed) |
| 7b | `s7b_approach2_weighted.py` | Done — Weighted multi-class prompts, best emotion alignment |
| 7c | `s7c_approach3_retrieval.py` | Done — Retrieval img2img, best class accuracy (15.0%) |
| 8 | `s8_emotion_alignment_eval.py` | Done — Emotion alignment: 42.5% acc, matches stimulus-agreement baseline |

## Environment

- **Hardware:** 1× NVIDIA Tesla T4 (16GB VRAM), 14GB RAM
- **Disk:** ~30GB used (15GB EEG data + ~13GB images downloading)
