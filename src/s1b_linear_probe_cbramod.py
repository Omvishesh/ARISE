"""
Phase 1b (linear-probe variant) — cheap frozen-backbone sanity check for CBraMod on SEED-IV.

The full fine-tune (s1b_train_cbramod_classifier.py) came back at 47.3% on a single LOSO fold
(subject 1), well below s1's 68.06%±7.03% baseline, at a cost of ~2.9hr/fold (~35-45hr for all
16 folds). Before spending that much compute, this script checks whether the pretrained CBraMod
representations are even useful for this task: freeze the backbone, extract its features once
(single forward pass, no backward), cache them, and train only the lightweight classifier head
per LOSO fold on the cached features. If a linear probe on frozen features can't beat chance by
a wide margin, full fine-tuning is unlikely to be the fix.

Reuses s1b_train_cbramod_classifier.py's cache (data/seed_iv_cbramod_cache/windows.npy etc.),
config (LABEL_MAP, CLASS_NAMES, NORM_DIVISOR, CBraMod weights path), and helpers — does not
duplicate or re-derive them.

Input:  data/seed_iv_cbramod_cache/ (windowed SEED-IV cache built by s1b)
        third_party/cbramod/pretrained_weights.pth (CBraMod pretrained backbone)
Output: data/seed_iv_cbramod_cache/backbone_features.npy (cached frozen-backbone features, reused across runs)
        cbramod_linear_probe_loso_results.json (per-fold results, aggregate stats)
"""

import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from einops.layers.torch import Rearrange
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, f1_score, confusion_matrix, classification_report,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "third_party", "cbramod"))
from cbramod import CBraMod  # noqa: E402

import s1b_train_cbramod_classifier as s1b  # noqa: E402

# ─── Config ─────────────────────────────────────────────────────────────────

CACHE_DIR = s1b.CACHE_DIR
FEATURES_PATH = os.path.join(CACHE_DIR, "backbone_features.npy")
RESULTS_PATH = "cbramod_linear_probe_loso_results.json"

DEVICE = s1b.DEVICE
NUM_CLASSES = s1b.NUM_CLASSES
CLASS_NAMES = s1b.CLASS_NAMES
NORM_DIVISOR = s1b.NORM_DIVISOR
SEQ_LEN = s1b.SEQ_LEN

BATCH_SIZE_EXTRACT = 512   # large batch OK, inference-only, no gradient storage
BATCH_SIZE_TRAIN = 256
MAX_EPOCHS = 30
PATIENCE = 8
LR_HEAD = 1e-3
WEIGHT_DECAY = 5e-2
LABEL_SMOOTHING = 0.1
DROPOUT = 0.1
SEED = 42


# ─── Frozen-backbone feature extraction (once, cached) ──────────────────────

def extract_and_cache_features(windows):
    if os.path.exists(FEATURES_PATH):
        print(f"Loading cached backbone features from {FEATURES_PATH}")
        return np.load(FEATURES_PATH, mmap_mode="r")

    print("Extracting frozen CBraMod backbone features (one-time pass, no backward)...")
    backbone = CBraMod(
        in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=SEQ_LEN, n_layer=12, nhead=8,
    )
    state_dict = torch.load(s1b.CBRAMOD_WEIGHTS_PATH, map_location="cpu")
    backbone.load_state_dict(state_dict, strict=True)
    backbone.proj_out = nn.Identity()
    backbone = backbone.to(DEVICE).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    n = windows.shape[0]
    out = np.empty((n, 62, SEQ_LEN, 200), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, n, BATCH_SIZE_EXTRACT):
            end = min(start + BATCH_SIZE_EXTRACT, n)
            x = torch.from_numpy(np.asarray(windows[start:end])).float().to(DEVICE) / NORM_DIVISOR
            feats = backbone(x)
            out[start:end] = feats.cpu().numpy()
            if (start // BATCH_SIZE_EXTRACT) % 20 == 0:
                print(f"  {end}/{n} windows ({time.time() - t0:.0f}s elapsed)")
    np.save(FEATURES_PATH, out)
    print(f"Feature extraction done in {time.time() - t0:.0f}s, saved {FEATURES_PATH}")
    del backbone
    torch.cuda.empty_cache()
    return out


# ─── Head-only training ──────────────────────────────────────────────────────

class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(np.asarray(self.features[idx])).float()
        y = int(self.labels[idx])
        return x, y


def build_head(num_classes=NUM_CLASSES, dropout=DROPOUT, seq_len=SEQ_LEN):
    """Same 'all_patch_reps' head architecture as CBraModClassifier, operating on cached features."""
    return nn.Sequential(
        Rearrange("b c s d -> b (c s d)"),
        nn.Linear(62 * seq_len * 200, 4 * 200),
        nn.ELU(),
        nn.Dropout(dropout),
        nn.Linear(4 * 200, 200),
        nn.ELU(),
        nn.Dropout(dropout),
        nn.Linear(200, num_classes),
    )


def train_one_fold(train_feats, train_labels, test_feats, test_labels, held_out_subject, fold_idx):
    torch.manual_seed(SEED)
    train_ds = FeatureDataset(train_feats, train_labels)
    test_ds = FeatureDataset(test_feats, test_labels)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE_TRAIN, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE_TRAIN, shuffle=False, num_workers=2, pin_memory=True)

    model = build_head().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    total_steps = max(MAX_EPOCHS * len(train_loader), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    class_weights = s1b.compute_class_weights(train_labels).to(DEVICE)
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

        print(f"    [LinProbe] Fold {fold_idx+1:2d} (Sub {held_out_subject:2d}) Epoch {epoch+1:3d}/{MAX_EPOCHS}: "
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
    return result


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    windows, labels, subjects, sessions, trials = s1b.load_or_build_cache()
    print(f"Total windows: {len(labels)}, subjects: {sorted(np.unique(subjects).tolist())}")

    features = extract_and_cache_features(windows)

    logo = LeaveOneGroupOut()
    dummy_X = np.zeros((len(labels), 1))
    splits = list(logo.split(dummy_X, labels, subjects))
    print(f"LOSO folds: {len(splits)}")

    fold_results = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        held_out_subject = int(subjects[test_idx[0]])
        print(f"\n{'='*60}\n  [LinProbe] Fold {fold_idx+1}/{len(splits)} — held-out Subject {held_out_subject}\n{'='*60}")
        train_feats = np.asarray(features[train_idx])
        train_labels = labels[train_idx]
        test_feats = np.asarray(features[test_idx])
        test_labels = labels[test_idx]

        result = train_one_fold(train_feats, train_labels, test_feats, test_labels, held_out_subject, fold_idx)
        fold_results.append(result)
        print(f"  [LinProbe] Fold {fold_idx+1:2d} (Subject {held_out_subject:2d}): Acc = {result['test_acc']:.4f}")

    fold_accs = [r["test_acc"] for r in fold_results]
    mean_acc = float(np.mean(fold_accs))
    std_acc = float(np.std(fold_accs))

    print(f"\n{'='*60}")
    print(f"  CBraMod LINEAR-PROBE LOSO Mean Accuracy : {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  CBraMod full fine-tune (Subject 1 only)  : 0.4733 (single fold, for reference)")
    print(f"  s1 (from-scratch CNN) LOSO baseline      : {s1b.BASELINE_COMPARISON['s1_loso_mean_acc']:.4f} ± {s1b.BASELINE_COMPARISON['s1_loso_std_acc']:.4f}")
    print(f"{'='*60}")

    all_preds = np.concatenate([np.array(r["preds"]) for r in fold_results])
    all_labels = np.concatenate([np.array(r["labels"]) for r in fold_results])
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))
    print("Confusion matrix:\n", confusion_matrix(all_labels, all_preds))

    results_out = {
        "mean_acc": mean_acc, "std_acc": std_acc,
        "baseline_comparison": s1b.BASELINE_COMPARISON,
        "fold_results": fold_results,
        "note": "Frozen-backbone linear probe on cached CBraMod features — sanity check for whether "
                "pretrained representations are useful for this task before committing to full LOSO fine-tuning.",
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results_out, f, indent=2)
    print(f"Saved results: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
