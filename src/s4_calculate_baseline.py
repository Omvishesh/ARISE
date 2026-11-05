"""
Phase 4 — Baseline Alignment Analysis
Calculate how often the subject's brain emotion matches the stimulus image's emotion.

This establishes the stimulus-level automatic brain-image emotion agreement baseline
(an automatic, CLIP-based agreement measure — not a human-subject study) — the benchmark
the generative AI must meet or exceed in Phase 7.

Input:  eeg_imagenet_emotions.json (Phase 2), image_stimulus_labels.json (Phase 3)
Output: Console report with confusion matrix, accuracy, per-class F1, per-subject breakdown
"""

import json
import numpy as np
from collections import Counter, defaultdict
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay,
)

# ─── Config ───────────────────────────────────────────────────────────────────

BRAIN_EMOTIONS_PATH = "eeg_imagenet_emotions.json"
IMAGE_EMOTIONS_PATH = "image_stimulus_labels.json"
OUTPUT_PATH = "baseline_alignment_results.json"

CLASS_NAMES = ["Positive", "Neutral", "Negative"]


def main():
    # Load Phase 2 results (brain emotions)
    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)
    print(f"Brain emotion labels: {len(brain_emotions)} trials")

    # Load Phase 3 results (image emotions)
    with open(IMAGE_EMOTIONS_PATH) as f:
        image_emotions = json.load(f)
    print(f"Image emotion labels: {len(image_emotions)} images")

    # Match: for each trial, get brain emotion and corresponding image emotion
    brain_labels = []
    image_labels = []
    matched_trials = []
    unmatched = 0

    for trial_key, trial_data in brain_emotions.items():
        image_name = trial_data["image"]
        if image_name not in image_emotions:
            unmatched += 1
            continue

        brain_labels.append(trial_data["brain_emotion_id"])
        image_labels.append(image_emotions[image_name]["image_emotion_id"])
        matched_trials.append({
            "trial_key": trial_key,
            "subject": trial_data["subject"],
            "image": image_name,
            "synset": trial_data["synset"],
            "brain_emotion": trial_data["brain_emotion"],
            "image_emotion": image_emotions[image_name]["image_emotion"],
        })

    brain_labels = np.array(brain_labels)
    image_labels = np.array(image_labels)

    print(f"Matched trials: {len(matched_trials)}")
    if unmatched > 0:
        print(f"Unmatched trials (image not classified): {unmatched}")

    if len(matched_trials) == 0:
        print("ERROR: No matched trials found. Ensure Phase 3 has been run.")
        return

    # ── Overall Alignment ──
    overall_acc = accuracy_score(image_labels, brain_labels)
    macro_f1 = f1_score(image_labels, brain_labels, average="macro")
    weighted_f1 = f1_score(image_labels, brain_labels, average="weighted")

    print(f"\n{'='*60}")
    print(f"STIMULUS-AGREEMENT BASELINE (automatic, not a human study)")
    print(f"{'='*60}")
    print(f"\nQuestion: How often does the brain's emotional response")
    print(f"          match the image's inherent emotional content?")
    print(f"\n  Overall Accuracy:  {overall_acc:.4f} ({overall_acc*100:.1f}%)")
    print(f"  Macro F1-Score:    {macro_f1:.4f}")
    print(f"  Weighted F1-Score: {weighted_f1:.4f}")

    # ── Classification Report ──
    print(f"\nClassification Report (brain vs image emotion):")
    print(classification_report(
        image_labels, brain_labels,
        target_names=CLASS_NAMES,
    ))

    # ── Confusion Matrix ──
    cm = confusion_matrix(image_labels, brain_labels)
    print(f"Confusion Matrix (rows=image emotion, cols=brain emotion):")
    print(f"{'':>12} {'Pos':>8} {'Neu':>8} {'Neg':>8}")
    for i, row_name in enumerate(CLASS_NAMES):
        row = "  ".join(f"{cm[i,j]:6d}" for j in range(len(CLASS_NAMES)))
        print(f"  {row_name:>10} {row}")

    # ── Per-Subject Breakdown ──
    print(f"\nPer-Subject Alignment:")
    subjects = sorted(set(t["subject"] for t in matched_trials))

    subject_results = {}
    for subj in subjects:
        subj_mask = np.array([t["subject"] == subj for t in matched_trials])
        subj_brain = brain_labels[subj_mask]
        subj_image = image_labels[subj_mask]
        subj_acc = accuracy_score(subj_image, subj_brain)
        subj_f1 = f1_score(subj_image, subj_brain, average="macro")
        n_trials = subj_mask.sum()
        print(f"  Subject {subj:2d}: Acc={subj_acc:.3f}, F1={subj_f1:.3f} ({n_trials} trials)")
        subject_results[str(subj)] = {
            "accuracy": round(float(subj_acc), 4),
            "macro_f1": round(float(subj_f1), 4),
            "n_trials": int(n_trials),
        }

    # ── Per-Emotion Alignment ──
    print(f"\nPer-Emotion Alignment (how well does the brain match each image emotion?):")
    for emo_id, emo_name in enumerate(CLASS_NAMES):
        mask = image_labels == emo_id
        if mask.sum() == 0:
            print(f"  {emo_name}: no images with this emotion")
            continue
        emo_brain = brain_labels[mask]
        match_rate = (emo_brain == emo_id).mean()
        dist = Counter(emo_brain.tolist())
        parts = ", ".join(
            f"{CLASS_NAMES[k]}: {v}" for k, v in sorted(dist.items())
        )
        print(f"  {emo_name} images ({mask.sum()}): brain match rate = {match_rate:.3f}  [{parts}]")

    # ── Distribution Comparison ──
    print(f"\nDistribution Comparison:")
    brain_dist = Counter(brain_labels.tolist())
    image_dist = Counter(image_labels.tolist())
    print(f"  {'Emotion':>10} {'Brain':>10} {'Image':>10}")
    for emo_id, emo_name in enumerate(CLASS_NAMES):
        b = brain_dist.get(emo_id, 0)
        i = image_dist.get(emo_id, 0)
        print(f"  {emo_name:>10} {b:>10} {i:>10}")

    # ── Save Results ──
    output = {
        "overall_accuracy": round(float(overall_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "n_matched_trials": len(matched_trials),
        "n_unmatched_trials": unmatched,
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_NAMES,
        "per_subject": subject_results,
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {OUTPUT_PATH}")
    print(f"\n{'='*60}")
    print(f"THIS BASELINE IS THE TARGET FOR PHASE 7")
    print(f"  The generative pipeline must achieve >= {overall_acc:.1%} accuracy")
    print(f"  and >= {macro_f1:.4f} macro F1 to be considered successful.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
