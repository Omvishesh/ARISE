# s1_train_seed_classifier.py — Emotion Classifier Training

## Purpose
Trains a 1D-CNN to classify 3-class emotion (Positive / Neutral / Negative) from EEG differential entropy (DE) features. This is the foundation of the pipeline — it provides the emotion labels for all downstream evaluation.

## Where it fits in the pipeline
- **Phase 1** (first step)
- Output is used by **Phase 2** (s2) to label EEG-ImageNet trials with brain emotions
- The emotion labels are ultimately compared against generated image emotions in **Phase 8**

## Input
- `data/seed_iv/processed_de/` — SEED-IV DE features (310 features x T timesteps per trial)
- `data/seed_iv/processed_de/meta.json` — trial metadata (subject, label, file path)

## Output
- `checkpoints/eeg_emotion_classifier_62ch.pt` — trained model + normalization stats
- LOSO accuracy: **68.06% +/- 7.03%**

## Architecture

```
Input: DE Features (5 freq bands, 62 channels) → reshaped to (5, 62)

Conv1d(5 → 32, kernel=5, pad=2) → BatchNorm → ReLU → Dropout(0.3)
Conv1d(32 → 64, kernel=5, pad=2) → BatchNorm → ReLU → AvgPool(16) → Dropout(0.3)
Conv1d(64 → 128, kernel=3, pad=1) → BatchNorm → ReLU → AvgPool(8) → Dropout(0.3)
Flatten (1024)
Linear(1024 → 256) → ReLU → Dropout(0.5)
Linear(256 → 3) → Softmax
```

## Key Design Decisions

**Why 1D-CNN over other architectures?**
DE features are spatial (62 channels) with 5 frequency bands as "channels". Conv1d treats the 62 electrode positions as a spatial sequence and learns spatial patterns across the scalp.

**Why SEED-IV instead of EEG-ImageNet for training?**
SEED-IV has ground-truth emotion labels (from video stimuli with known emotions). EEG-ImageNet has no emotion labels — that's exactly what we're trying to predict.

**Label mapping (4-class → 3-class):**
```
SEED-IV original:           Our mapping:
  0 (neutral) ────────────→ 1 (Neutral)
  1 (sad)     ────────────→ 2 (Negative)
  2 (fear)    ────────────→ 2 (Negative)
  3 (happy)   ────────────→ 0 (Positive)
```
Sad and fear are merged into "Negative" for a simpler 3-class problem that works better with limited data.

**Why Leave-One-Subject-Out (LOSO)?**
EEG is extremely subject-specific. LOSO gives the most honest cross-subject accuracy estimate — the model must generalize to a person it has never seen.

## Training Details
- **Validation:** LOSO cross-validation (15 subjects train, 1 test, rotate)
- **Optimizer:** Adam, lr=1e-3, weight_decay=1e-4
- **Scheduler:** Cosine annealing, 50 epochs
- **Loss:** Weighted CrossEntropy (handles class imbalance)
- **Final model:** Retrained on ALL subjects for deployment

## Code Structure
- `SeedIVDataset` — loads DE features, reshapes to (5, 62), maps labels
- `EEGEmotionCNN` — the 1D-CNN model
- `compute_class_weights()` — inverse frequency weights for imbalanced classes
- `main()` — LOSO loop → final training → save
