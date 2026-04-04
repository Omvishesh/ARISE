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
- [x] **Phase 4** — Calculate human baseline → `baseline_alignment_results.json` (Acc=42.0%, Macro F1=0.2726)
- [x] **Phase 5** — Train EEG-to-CLIP encoder → `checkpoints/eeg_clip_encoder.pt` (ATM arch, Top-1=2.50%, Top-5=9.33%, CosSim=0.0045, ~2x above chance)
- [ ] **Phase 6** — Train DiffAug-GAN → `checkpoints/diffaug_gan.pt`, `generated_images/`
- [ ] **Phase 7** — Evaluate emotional alignment → final scores

## Scripts

| Phase | Script | Status |
|---|---|---|
| — | `EEG-ImageNet/download_images.py` | Done — 3,504/4,000 images |
| 1 | `s1_train_seed_classifier.py` | Done — LOSO 68.06% ± 7.03% |
| 2 | `s2_label_eeg_imagenet.py` | Done — 63,850 trials labeled |
| 3 | `s3_label_images_clip.py` | Done — 3,504 images labeled |
| 4 | `s4_calculate_baseline.py` | Done — 42.0% acc, 0.27 F1 |
| 5 | `s5_train_clip_alignment.py` | Done — Top-1=2.50%, Top-5=9.33%, CosSim=0.0045 |
| 6 | `s6_train_gan.py` | Running — 300 epochs, DiffAug-GAN on 3,504 images |
| 7 | `s7_evaluate_emotion_alignment.py` | Not started |

## Environment

- **Hardware:** 1× NVIDIA Tesla T4 (16GB VRAM), 14GB RAM
- **Disk:** ~30GB used (15GB EEG data + ~13GB images downloading)
