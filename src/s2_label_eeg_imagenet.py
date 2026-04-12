"""
Phase 2 — Affective Labeling of Generative Data
Assign brain emotion labels to every EEG-ImageNet trial using the Phase 1 classifier.

Process:
  1. Load raw EEG-ImageNet signals (62ch × 501 samples @ 1000Hz)
  2. Compute Differential Entropy (DE) features in 5 frequency bands
  3. Run through Phase 1 emotion classifier (3-class)
  4. Save trial → emotion mapping

Input:  EEG-ImageNet/dataset/*.pth, checkpoints/eeg_emotion_classifier_62ch.pt
Output: eeg_imagenet_emotions.json
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_PATH = "checkpoints/eeg_emotion_classifier_62ch.pt"
OUTPUT_PATH = "eeg_imagenet_emotions.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SFREQ = 1000  # EEG-ImageNet sampling rate
# Standard EEG frequency bands (must match SEED-IV DE computation)
FREQ_BANDS = [
    (1, 4),    # delta
    (4, 8),    # theta
    (8, 14),   # alpha
    (14, 31),  # beta
    (31, 50),  # gamma
]

CLASS_NAMES = ["Positive", "Neutral", "Negative"]
BATCH_SIZE = 512


# ─── Model (must match Phase 1) ──────────────────────────────────────────────

class EEGEmotionCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(5, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Dropout(0.3),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ─── DE Feature Extraction ───────────────────────────────────────────────────

def bandpass_filter(data, low, high, fs, order=5):
    """Apply bandpass filter. data shape: (channels, samples)."""
    nyq = fs / 2.0
    # Clamp to valid range
    low_n = max(low / nyq, 0.001)
    high_n = min(high / nyq, 0.999)
    b, a = butter(order, [low_n, high_n], btype="band")
    return filtfilt(b, a, data, axis=1)


def compute_de_features(eeg, fs=SFREQ):
    """
    Compute Differential Entropy features from raw EEG.

    Args:
        eeg: numpy array (62, 501) — raw EEG signal
        fs: sampling frequency

    Returns:
        de: numpy array (310,) — 62 channels × 5 bands, time-averaged
    """
    n_channels = eeg.shape[0]
    de = np.zeros((n_channels, len(FREQ_BANDS)), dtype=np.float32)

    for b, (low, high) in enumerate(FREQ_BANDS):
        filtered = bandpass_filter(eeg, low, high, fs)
        # DE = 0.5 * log(2 * pi * e * variance)
        var = np.var(filtered, axis=1)
        # Clamp variance to avoid log(0)
        var = np.clip(var, 1e-10, None)
        de[:, b] = 0.5 * np.log(2 * np.pi * np.e * var)

    # Flatten to (310,) — same as SEED-IV processed DE format (channels × bands)
    # SEED-IV format: (62, T, 5) reshaped to (310, T) via (ch*band, T)
    # We need to match: for each timestep, features are [ch0_b0, ch0_b1, ..., ch0_b4, ch1_b0, ...]
    # That's (62, 5) flattened in C order = (310,)
    return de.flatten()  # (310,)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")

    # Load classifier + normalization stats
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model = EEGEmotionCNN(checkpoint["num_classes"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded classifier (LOSO acc: {checkpoint['loso_mean_acc']:.4f})")

    # SEED-IV feature stats for z-score normalization
    seed_mean = checkpoint["seed_feat_mean"]  # (310,)
    seed_std = checkpoint["seed_feat_std"]    # (310,)
    print(f"Loaded SEED-IV normalization stats (mean range: [{seed_mean.min():.3f}, {seed_mean.max():.3f}])")

    # Process both .pth files
    pth_files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if f.endswith(".pth")
    ])
    print(f"Found {len(pth_files)} dataset files: {pth_files}")

    # ── First pass: compute global DE stats across all EEG-ImageNet data ──
    print("\nFirst pass: computing global DE statistics...")
    running_sum = np.zeros(310, dtype=np.float64)
    running_sq_sum = np.zeros(310, dtype=np.float64)
    total_count = 0

    for pth_file in pth_files:
        filepath = os.path.join(DATASET_DIR, pth_file)
        print(f"  Scanning {pth_file}...")
        data = torch.load(filepath, map_location="cpu", weights_only=False)
        # Sample every 10th trial for speed (still ~6400 samples = statistically robust)
        for i in range(0, len(data["dataset"]), 10):
            eeg = data["dataset"][i]["eeg_data"].numpy().astype(np.float64)
            de = compute_de_features(eeg)
            running_sum += de
            running_sq_sum += de ** 2
            total_count += 1
        del data
        import gc
        gc.collect()

    eeg_global_mean = (running_sum / total_count).astype(np.float32)
    eeg_global_std = np.sqrt(running_sq_sum / total_count - eeg_global_mean ** 2).astype(np.float32)
    eeg_global_std[eeg_global_std < 1e-8] = 1.0
    print(f"  Global stats from {total_count} samples:")
    print(f"    EEG-ImageNet mean: [{eeg_global_mean.min():.3f}, {eeg_global_mean.max():.3f}]")
    print(f"    EEG-ImageNet std:  [{eeg_global_std.min():.3f}, {eeg_global_std.max():.3f}]")
    print(f"    SEED-IV mean:      [{seed_mean.min():.3f}, {seed_mean.max():.3f}]")
    print(f"    SEED-IV std:       [{seed_std.min():.3f}, {seed_std.max():.3f}]")

    # ── Second pass: classify ──
    print("\nSecond pass: classifying trials...")
    results = {}
    total_processed = 0

    for pth_file in pth_files:
        filepath = os.path.join(DATASET_DIR, pth_file)
        print(f"\nLoading {pth_file}...")
        data = torch.load(filepath, map_location="cpu", weights_only=False)
        dataset = data["dataset"]
        n_trials = len(dataset)
        print(f"  Trials: {n_trials}")

        # Process in chunks to keep memory low
        CHUNK_SIZE = 2000

        for chunk_start in range(0, n_trials, CHUNK_SIZE):
            chunk_end = min(chunk_start + CHUNK_SIZE, n_trials)
            chunk = dataset[chunk_start:chunk_end]

            # Compute DE features for this chunk
            de_features = []
            trial_keys = []

            for trial in chunk:
                eeg = trial["eeg_data"].numpy().astype(np.float64)  # (62, 501)
                de = compute_de_features(eeg)  # (310,)
                de_features.append(de)

                subject = int(trial["subject"])
                image = trial["image"]
                label = trial["label"]
                trial_key = f"s{subject:02d}_{image}"
                trial_keys.append((trial_key, subject, image, label))

            # Normalize: z-score with global EEG-ImageNet stats → rescale to SEED-IV space
            de_array = np.stack(de_features)  # (chunk, 310)
            de_array = (de_array - eeg_global_mean) / eeg_global_std  # → N(0,1)
            de_array = de_array * seed_std + seed_mean                # → SEED-IV space
            de_tensor = torch.from_numpy(de_array).float()

            with torch.no_grad():
                for start in range(0, len(de_tensor), BATCH_SIZE):
                    batch = de_tensor[start:start + BATCH_SIZE]
                    batch = batch.view(batch.size(0), 5, 62).to(DEVICE)
                    logits = model(batch)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    preds = logits.argmax(dim=1).cpu().numpy()

                    for j in range(len(preds)):
                        global_j = start + j
                        trial_key, subject, image, synset = trial_keys[global_j]
                        pred = int(preds[j])
                        results[trial_key] = {
                            "subject": subject,
                            "image": image,
                            "synset": synset,
                            "brain_emotion": CLASS_NAMES[pred],
                            "brain_emotion_id": pred,
                            "confidence": round(float(probs[j, pred]), 4),
                            "probs": {
                                CLASS_NAMES[c]: round(float(probs[j, c]), 4)
                                for c in range(len(CLASS_NAMES))
                            },
                        }

            if (chunk_end) % 10000 < CHUNK_SIZE or chunk_end == n_trials:
                print(f"  Processed {chunk_end}/{n_trials} trials")

        # Free the large dataset from memory before loading the next file
        del data, dataset
        import gc
        gc.collect()

        total_processed += n_trials
        print(f"  Done: {n_trials} trials labeled")

    # Save
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Total trials labeled: {total_processed}")
    print(f"Saved to: {OUTPUT_PATH}")

    # Distribution summary
    from collections import Counter
    emotion_dist = Counter(v["brain_emotion"] for v in results.values())
    print(f"\nBrain emotion distribution:")
    for emo, count in sorted(emotion_dist.items()):
        print(f"  {emo}: {count} ({count/total_processed*100:.1f}%)")

    # Per-subject distribution
    print(f"\nPer-subject breakdown:")
    subjects = sorted(set(v["subject"] for v in results.values()))
    for subj in subjects:
        subj_emotions = Counter(
            v["brain_emotion"] for v in results.values() if v["subject"] == subj
        )
        total_subj = sum(subj_emotions.values())
        parts = ", ".join(f"{e}: {c}" for e, c in sorted(subj_emotions.items()))
        print(f"  Subject {subj:2d} ({total_subj:5d} trials): {parts}")


if __name__ == "__main__":
    main()
