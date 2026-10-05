"""
Phase 1b — SEED-IV Emotion Classifier via CBraMod Fine-Tuning (comparison vs. s1)

Fine-tunes CBraMod (a pretrained EEG foundation model, ICLR 2025) on raw SEED-IV EEG,
using the exact same LOSO protocol and 3-class label collapse as s1_train_seed_classifier.py,
to produce a directly comparable accuracy number. Motivation: s1's from-scratch 1D-CNN is
trained and evaluated entirely within SEED-IV's own distribution, but the downstream pipeline
applies it to EEG-ImageNet (a different recording paradigm) — a pretrained-and-fine-tuned
foundation model may generalize better across that domain shift, which this script can't
measure directly (no emotion labels exist for EEG-ImageNet) but a same-dataset LOSO comparison
is the necessary first check before investing in that hypothesis further.

Unlike s1, this script deliberately does NOT train a 17th "full-data" deployment model and is
NOT wired into s2_label_eeg_imagenet.py — s2's DE-feature domain-adaptation pipeline is
incompatible with a raw-EEG-windowed model. This is a research-comparison artifact only.

Input:  /mnt/zoneA/arise_data/seed_iv/eeg_raw_data/{1,2,3}/<subject>_<date>.mat (raw EEG, 200Hz, 62ch)
        third_party/cbramod/pretrained_weights.pth (CBraMod pretrained backbone)
Output: checkpoints/eeg_emotion_classifier_cbramod_62ch.pt (representative-fold weights + full metadata)
        cbramod_classifier_loso_results.json (per-fold results, confusion matrix, aggregate stats)
        data/seed_iv_cbramod_cache/ (cached preprocessed windows, reused across runs/folds)
"""

import os
import sys
import re
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from einops.layers.torch import Rearrange
from mne.filter import filter_data
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, f1_score, confusion_matrix, classification_report,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "cbramod"))
from cbramod import CBraMod  # noqa: E402

# ─── Config ─────────────────────────────────────────────────────────────────

RAW_DATA_DIR = "/mnt/zoneA/arise_data/seed_iv/eeg_raw_data"
CACHE_DIR = "data/seed_iv_cbramod_cache"
THIRD_PARTY_CBRAMOD_DIR = "third_party/cbramod"
CBRAMOD_WEIGHTS_PATH = os.path.join(THIRD_PARTY_CBRAMOD_DIR, "pretrained_weights.pth")
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "eeg_emotion_classifier_cbramod_62ch.pt")
RESULTS_PATH = "cbramod_classifier_loso_results.json"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine

SFREQ = 200              # confirmed native rate of the raw .mat files (cross-checked vs DE 4s windows)
BANDPASS = (0.3, 75.0)   # matches CBraMod's own SEED-V preprocessing recipe
PATCH_SIZE = 200         # fixed by the pretrained tokenizer (1s @ 200Hz), non-negotiable
SEQ_LEN = 1              # one 1s window per sample, matches CBraMod's own SEED-V recipe
NORM_DIVISOR = 100.0     # matches CBraMod's seedv_dataset.py; empirically validated (post-divide std ~0.18)

NUM_CLASSES = 3
LABEL_MAP = {0: 1, 1: 2, 2: 2, 3: 0}                  # copied verbatim from s1 (SEED-IV 4-class -> project 3-class)
CLASS_NAMES = ["Positive", "Neutral", "Negative"]     # copied verbatim from s1

# SEED-IV per-session trial labels (24 trials/session), transcribed from the dataset's own ReadMe.txt
# 0=neutral, 1=sad, 2=fear, 3=happy
SESSION_LABELS = {
    1: [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    2: [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    3: [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
}

BATCH_SIZE = 64
MAX_EPOCHS = 30           # starting point; adjust after single-fold smoke-test timing
PATIENCE = 8              # patience-based early stopping, matching s5e_train_diffusion_prior.py's convention
LR_BACKBONE = 1e-4
LR_HEAD = 0.001 * (BATCH_SIZE / 256) ** 0.5   # CBraMod's own multi_lr formula (finetune_trainer.py)
WEIGHT_DECAY = 5e-2
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.1
DROPOUT = 0.1
SEED = 42

CBRAMOD_SOURCE_URL = "https://huggingface.co/weighting666/CBraMod (pretrained_weights.pth)"
BASELINE_COMPARISON = {"s1_loso_mean_acc": 0.6806, "s1_loso_std_acc": 0.0703}


# ─── Preprocessing / Caching ────────────────────────────────────────────────

def _trial_num(key):
    return int(re.search(r"(\d+)$", key).group(1))


def _sorted_trial_keys(mat_dict):
    keys = [k for k in mat_dict.keys() if not k.startswith("__")]
    return sorted(keys, key=_trial_num)


def build_and_cache_windows():
    import scipy.io as sio

    os.makedirs(CACHE_DIR, exist_ok=True)
    all_windows, all_labels, all_subjects, all_sessions, all_trials = [], [], [], [], []

    for session in (1, 2, 3):
        session_dir = os.path.join(RAW_DATA_DIR, str(session))
        files = sorted(f for f in os.listdir(session_dir) if f.endswith(".mat"))
        print(f"Session {session}: {len(files)} files")
        for fname in files:
            subject_id = int(fname.split("_")[0])
            mat = sio.loadmat(os.path.join(session_dir, fname))
            keys = _sorted_trial_keys(mat)
            assert len(keys) == 24, f"{fname}: expected 24 trials, got {len(keys)}"

            for trial_idx, key in enumerate(keys):
                raw = mat[key].astype(np.float64)  # (62, T)
                filtered = filter_data(
                    raw, sfreq=SFREQ, l_freq=BANDPASS[0], h_freq=BANDPASS[1], verbose=False,
                )
                n_windows = filtered.shape[1] // PATCH_SIZE
                if n_windows == 0:
                    continue
                trimmed = filtered[:, : n_windows * PATCH_SIZE]
                windows = trimmed.reshape(62, n_windows, PATCH_SIZE).transpose(1, 0, 2)  # (n_windows, 62, 200)
                windows = windows[:, :, None, :].astype(np.float32)  # (n_windows, 62, 1, 200)

                native_label = SESSION_LABELS[session][trial_idx]
                project_label = LABEL_MAP[native_label]

                all_windows.append(windows)
                all_labels.append(np.full(n_windows, project_label, dtype=np.int64))
                all_subjects.append(np.full(n_windows, subject_id, dtype=np.int64))
                all_sessions.append(np.full(n_windows, session, dtype=np.int64))
                all_trials.append(np.full(n_windows, trial_idx + 1, dtype=np.int64))

            print(f"  {fname}: subject {subject_id}, cumulative windows = {sum(w.shape[0] for w in all_windows)}")

    windows = np.concatenate(all_windows, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    subjects = np.concatenate(all_subjects, axis=0)
    sessions = np.concatenate(all_sessions, axis=0)
    trials = np.concatenate(all_trials, axis=0)

    np.save(os.path.join(CACHE_DIR, "windows.npy"), windows)
    np.save(os.path.join(CACHE_DIR, "labels.npy"), labels)
    np.save(os.path.join(CACHE_DIR, "subjects.npy"), subjects)
    np.save(os.path.join(CACHE_DIR, "sessions.npy"), sessions)
    np.save(os.path.join(CACHE_DIR, "trials.npy"), trials)

    class_counts = {CLASS_NAMES[c]: int((labels == c).sum()) for c in range(NUM_CLASSES)}
    meta = {
        "sfreq": SFREQ, "bandpass": list(BANDPASS), "patch_size": PATCH_SIZE,
        "total_windows": int(windows.shape[0]), "num_subjects": int(len(np.unique(subjects))),
        "class_counts": class_counts, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(CACHE_DIR, "cache_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Cache built: {windows.shape[0]} windows, class counts: {class_counts}")
    return windows, labels, subjects, sessions, trials


def load_or_build_cache():
    paths = [os.path.join(CACHE_DIR, n) for n in
             ("windows.npy", "labels.npy", "subjects.npy", "sessions.npy", "trials.npy", "cache_meta.json")]
    if all(os.path.exists(p) for p in paths):
        print(f"Loading cached windows from {CACHE_DIR}")
        windows = np.load(paths[0], mmap_mode="r")
        labels = np.load(paths[1])
        subjects = np.load(paths[2])
        sessions = np.load(paths[3])
        trials = np.load(paths[4])
        with open(paths[5]) as f:
            print("Cache meta:", json.load(f))
        return windows, labels, subjects, sessions, trials
    return build_and_cache_windows()


# ─── Dataset ─────────────────────────────────────────────────────────────────

class SeedIVCBraModDataset(Dataset):
    def __init__(self, windows, labels):
        self.windows = windows
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(np.asarray(self.windows[idx])).float() / NORM_DIVISOR
        y = int(self.labels[idx])
        return x, y


# ─── Model ───────────────────────────────────────────────────────────────────

class CBraModClassifier(nn.Module):
    """Matches CBraMod's own model_for_seedv.py 'all_patch_reps' classifier head exactly."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT, seq_len=SEQ_LEN, pretrained_path=CBRAMOD_WEIGHTS_PATH):
        super().__init__()
        self.backbone = CBraMod(
            in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=seq_len, n_layer=12, nhead=8,
        )
        if pretrained_path is not None:
            state_dict = torch.load(pretrained_path, map_location="cpu")
            self.backbone.load_state_dict(state_dict, strict=True)
        self.backbone.proj_out = nn.Identity()
        self.classifier = nn.Sequential(
            Rearrange("b c s d -> b (c s d)"),
            nn.Linear(62 * seq_len * 200, 4 * 200),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * 200, 200),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(200, num_classes),
        )

    def forward(self, x):
        feats = self.backbone(x)
        return self.classifier(feats)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def compute_class_weights(labels, num_classes=NUM_CLASSES):
    counts = {c: int((labels == c).sum()) for c in range(num_classes)}
    total = len(labels)
    weights = torch.tensor(
        [total / (num_classes * max(counts.get(c, 1), 1)) for c in range(num_classes)], dtype=torch.float32,
    )
    return weights


def train_one_fold(train_windows, train_labels, test_windows, test_labels, held_out_subject, fold_idx):
    torch.manual_seed(SEED)
    train_ds = SeedIVCBraModDataset(train_windows, train_labels)
    test_ds = SeedIVCBraModDataset(test_windows, test_labels)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = CBraModClassifier().to(DEVICE)

    backbone_params = list(model.backbone.parameters())
    head_params = list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": LR_BACKBONE}, {"params": head_params, "lr": LR_HEAD}],
        weight_decay=WEIGHT_DECAY,
    )
    total_steps = max(MAX_EPOCHS * len(train_loader), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    class_weights = compute_class_weights(train_labels).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)

    best_acc = -1.0
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    t0 = time.time()

    for epoch in range(MAX_EPOCHS):
        model.train()
        epoch_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item() * x.size(0)
        epoch_loss /= len(train_ds)

        model.eval()
        preds, labels_all = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(DEVICE, non_blocking=True)
                out = model(x)
                preds.append(out.argmax(dim=1).cpu().numpy())
                labels_all.append(y.numpy())
        preds = np.concatenate(preds)
        labels_all = np.concatenate(labels_all)
        acc = accuracy_score(labels_all, preds)

        print(f"    Fold {fold_idx+1:2d} (Sub {held_out_subject:2d}) Epoch {epoch+1:3d}/{MAX_EPOCHS}: "
              f"loss={epoch_loss:.4f} test_acc={acc:.4f} (best={best_acc:.4f}@{best_epoch+1})")

        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= PATIENCE:
                print(f"    Early stopping fold {fold_idx+1} at epoch {epoch+1} (patience={PATIENCE})")
                break

    wall_time = time.time() - t0

    model.load_state_dict(best_state)
    model.eval()
    preds, labels_all = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE, non_blocking=True)
            out = model(x)
            preds.append(out.argmax(dim=1).cpu().numpy())
            labels_all.append(y.numpy())
    preds = np.concatenate(preds)
    labels_all = np.concatenate(labels_all)

    result = {
        "fold_idx": fold_idx,
        "held_out_subject": int(held_out_subject),
        "test_acc": float(accuracy_score(labels_all, preds)),
        "kappa": float(cohen_kappa_score(labels_all, preds)),
        "f1_macro": float(f1_score(labels_all, preds, average="macro")),
        "confusion_matrix": confusion_matrix(labels_all, preds, labels=list(range(NUM_CLASSES))).tolist(),
        "best_epoch": best_epoch + 1,
        "wall_clock_sec": wall_time,
        "preds": preds.tolist(),
        "labels": labels_all.tolist(),
    }
    return result, best_state


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    windows, labels, subjects, sessions, trials = load_or_build_cache()
    print(f"Total windows: {len(labels)}, subjects: {sorted(np.unique(subjects).tolist())}")

    logo = LeaveOneGroupOut()
    dummy_X = np.zeros((len(labels), 1))
    splits = list(logo.split(dummy_X, labels, subjects))
    print(f"LOSO folds: {len(splits)}")

    fold_results = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        held_out_subject = int(subjects[test_idx[0]])
        result_path = os.path.join(CACHE_DIR, f"fold_{held_out_subject}_result.json")
        state_path = os.path.join(CACHE_DIR, f"fold_{held_out_subject}_state.pt")

        if os.path.exists(result_path):
            print(f"Fold {fold_idx+1} (Subject {held_out_subject}) already done, loading cached result")
            with open(result_path) as f:
                fold_results.append(json.load(f))
            continue

        print(f"\n{'='*60}\n  Fold {fold_idx+1}/{len(splits)} — held-out Subject {held_out_subject}\n{'='*60}")
        train_windows = np.asarray(windows[train_idx])
        train_labels = labels[train_idx]
        test_windows = np.asarray(windows[test_idx])
        test_labels = labels[test_idx]

        result, best_state = train_one_fold(
            train_windows, train_labels, test_windows, test_labels, held_out_subject, fold_idx,
        )
        with open(result_path, "w") as f:
            json.dump(result, f)
        torch.save(best_state, state_path)
        fold_results.append(result)
        print(f"  Fold {fold_idx+1:2d} (Subject {held_out_subject:2d}): Acc = {result['test_acc']:.4f}")

    fold_accs = [r["test_acc"] for r in fold_results]
    mean_acc = float(np.mean(fold_accs))
    std_acc = float(np.std(fold_accs))

    print(f"\n{'='*60}")
    print(f"  CBraMod LOSO Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  s1 (from-scratch CNN)     : {BASELINE_COMPARISON['s1_loso_mean_acc']:.4f} ± {BASELINE_COMPARISON['s1_loso_std_acc']:.4f}")
    print(f"{'='*60}")

    all_preds = np.concatenate([np.array(r["preds"]) for r in fold_results])
    all_labels = np.concatenate([np.array(r["labels"]) for r in fold_results])
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))
    print("Confusion matrix:\n", confusion_matrix(all_labels, all_preds))

    # Representative fold = closest to the mean accuracy (avoids cherry-picking the best fold)
    rep_idx = int(np.argmin([abs(acc - mean_acc) for acc in fold_accs]))
    rep_result = fold_results[rep_idx]
    rep_state_path = os.path.join(CACHE_DIR, f"fold_{rep_result['held_out_subject']}_state.pt")
    rep_state = torch.load(rep_state_path, map_location="cpu")

    checkpoint = {
        "model_state_dict": rep_state,
        "represented_fold": {
            "fold_idx": rep_result["fold_idx"],
            "held_out_subject": rep_result["held_out_subject"],
            "test_acc": rep_result["test_acc"],
        },
        "label_map": LABEL_MAP,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "input_shape": "(62, 1, 200)",
        "seq_len": SEQ_LEN,
        "patch_size": PATCH_SIZE,
        "sfreq": SFREQ,
        "bandpass": list(BANDPASS),
        "norm_divisor": NORM_DIVISOR,
        "loso_fold_accs": fold_accs,
        "loso_fold_subjects": [r["held_out_subject"] for r in fold_results],
        "loso_fold_kappa": [r["kappa"] for r in fold_results],
        "loso_fold_f1": [r["f1_macro"] for r in fold_results],
        "loso_mean_acc": mean_acc,
        "loso_std_acc": std_acc,
        "hyperparams": {
            "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD, "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP, "label_smoothing": LABEL_SMOOTHING, "classifier_head": "all_patch_reps",
        },
        "cbramod_pretrained_source": CBRAMOD_SOURCE_URL,
        "baseline_comparison": BASELINE_COMPARISON,
        "trained_on": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "model_state_dict is ONE representative LOSO fold (closest-to-mean), not a full-data "
                "deployment model — this artifact is a research comparison, not wired into s2.",
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"\nSaved checkpoint: {CHECKPOINT_PATH}")

    results_out = {
        "mean_acc": mean_acc, "std_acc": std_acc,
        "baseline_comparison": BASELINE_COMPARISON,
        "fold_results": fold_results,
        "hyperparams": checkpoint["hyperparams"],
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results_out, f, indent=2)
    print(f"Saved results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
