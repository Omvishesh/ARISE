# s2_label_eeg_imagenet.py — Brain Emotion Labeling

## Purpose
Applies the Phase 1 emotion classifier to all 63,850 EEG-ImageNet trials, assigning each trial a brain emotion label (Positive / Neutral / Negative) with confidence scores.

## Where it fits in the pipeline
- **Phase 2** — depends on Phase 1 (s1)
- Output is used by **Phase 4** (s4) to compute stimulus-agreement baseline
- Output is used by **Phase 8** (s8) to compare brain emotions against generated image emotions

## Input
- `EEG-ImageNet/dataset/*.pth` — raw EEG trials (62ch x 501 samples @ 1000Hz)
- `checkpoints/eeg_emotion_classifier_62ch.pt` — trained emotion classifier from s1

## Output
- `eeg_imagenet_emotions.json` — 63,850 entries mapping trial → emotion
  ```json
  {
    "s00_n02510455_4381.JPEG": {
      "subject": 0, "image": "n02510455_4381.JPEG", "synset": "n02510455",
      "brain_emotion": "Neutral", "brain_emotion_id": 1,
      "confidence": 0.9594,
      "probs": {"Positive": 0.0212, "Neutral": 0.9594, "Negative": 0.0194}
    }
  }
  ```

## How it works

**Problem:** The classifier was trained on SEED-IV DE features, but EEG-ImageNet has raw EEG. The feature distributions are different.

**Solution — Two-pass normalization:**
1. **First pass:** Sample every 10th trial, compute DE features, calculate global mean/std of EEG-ImageNet DE features
2. **Second pass:** For each trial:
   - Compute DE features from raw EEG (bandpass filter into 5 bands, log variance)
   - Z-score with EEG-ImageNet global stats → N(0,1)
   - Rescale to SEED-IV space (multiply by SEED std + SEED mean)
   - Run through classifier

**DE Feature Computation:**
```
Raw EEG (62, 501) @ 1000Hz
  → bandpass filter into 5 bands:
      delta (1-4Hz), theta (4-8Hz), alpha (8-12Hz), beta (12-30Hz), gamma (30-50Hz)
  → log(variance) per channel per band
  → DE = 0.5 * log(2*pi*e*variance)
  → flatten to (310,) — same format as SEED-IV
```

## Key Design Decisions

**Why z-score → rescale instead of direct inference?**
The classifier learned feature distributions from SEED-IV. EEG-ImageNet raw signals have completely different scales. Normalizing to a common space (z-score) then projecting to the classifier's expected space gives meaningful predictions.

**Memory efficiency:**
Processes in chunks of 2,000 trials, loads one .pth at a time, uses gc.collect() between files.

## Distribution Result
- ~47% Neutral, ~28% Negative, ~25% Positive
- Consistent across all 16 subjects
