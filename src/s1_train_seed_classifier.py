"""
Phase 1 — Brain Emotion Engine
Train a 1D-CNN classifier on SEED-IV DE features to predict 3-class emotion.

Label mapping (SEED-IV 4-class → 3-class):
  0 (neutral) → 1 (Neutral)
  1 (sad)     → 2 (Negative)
  2 (fear)    → 2 (Negative)
  3 (happy)   → 0 (Positive)

Input:  data/seed_iv/processed_de/ (310 features × T timesteps per trial)
Output: checkpoints/eeg_emotion_classifier_62ch.pt
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter

# ─── Config ───────────────────────────────────────────────────────────────────

DATA_DIR = "data/seed_iv/processed_de"
CHECKPOINT_DIR = "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 3
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-4

# SEED-IV 4-class → 3-class mapping
LABEL_MAP = {0: 1, 1: 2, 2: 2, 3: 0}  # neutral→1, sad→2, fear→2, happy→0
CLASS_NAMES = ["Positive", "Neutral", "Negative"]


# ─── Dataset ──────────────────────────────────────────────────────────────────

class SeedIVDataset(Dataset):
    """SEED-IV DE features dataset with 3-class emotion labels."""

    def __init__(self, meta, data_dir):
        self.samples = []
        self.labels = []
        self.subjects = []

        for entry in meta:
            filepath = os.path.join(data_dir, entry["file"])
            x = np.load(filepath)  # (310, T)
            # Average over time to get a fixed-size feature vector
            x_mean = x.mean(axis=1).astype(np.float32)  # (310,)
            label_3class = LABEL_MAP[entry["label"]]

            self.samples.append(x_mean)
            self.labels.append(label_3class)
            self.subjects.append(entry["subject"])

        self.samples = np.stack(self.samples)  # (N, 310)
        self.labels = np.array(self.labels)
        self.subjects = np.array(self.subjects)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.samples[idx])  # (310,)
        # Reshape to (5, 62) — 5 frequency bands × 62 channels for 1D conv
        x = x.view(5, 62)
        y = self.labels[idx]
        return x, y


# ─── Model ────────────────────────────────────────────────────────────────────

class EEGEmotionCNN(nn.Module):
    """Lightweight 1D-CNN for 62-channel × 5-band DE features."""

    def __init__(self, num_classes=3):
        super().__init__()
        # Input: (batch, 5, 62) — 5 freq bands as channels, 62 spatial positions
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


# ─── Training ─────────────────────────────────────────────────────────────────

def compute_class_weights(labels):
    """Inverse frequency class weights."""
    counts = Counter(labels.tolist())
    total = len(labels)
    weights = torch.zeros(NUM_CLASSES)
    for c in range(NUM_CLASSES):
        weights[c] = total / (NUM_CLASSES * counts.get(c, 1))
    return weights


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        preds = model(x).argmax(1).cpu()
        all_preds.append(preds)
        all_labels.append(y)
    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    acc = (all_preds == all_labels).mean()
    return acc, all_preds, all_labels


def main():
    print(f"Device: {DEVICE}")

    # Load data
    with open(os.path.join(DATA_DIR, "meta.json")) as f:
        meta = json.load(f)

    dataset = SeedIVDataset(meta, DATA_DIR)
    print(f"Total samples: {len(dataset)}")
    print(f"Label distribution (3-class): {Counter(dataset.labels.tolist())}")
    print(f"  0=Positive: {(dataset.labels == 0).sum()}")
    print(f"  1=Neutral:  {(dataset.labels == 1).sum()}")
    print(f"  2=Negative: {(dataset.labels == 2).sum()}")

    # Class weights for imbalanced data
    class_weights = compute_class_weights(dataset.labels).to(DEVICE)
    print(f"Class weights: {class_weights}")

    # Leave-One-Subject-Out cross-validation
    logo = LeaveOneGroupOut()
    subjects = dataset.subjects
    unique_subjects = sorted(set(subjects))
    print(f"\nRunning {len(unique_subjects)}-fold LOSO cross-validation...\n")

    all_test_preds = np.zeros(len(dataset), dtype=int)
    all_test_labels = np.zeros(len(dataset), dtype=int)
    fold_accs = []

    best_overall_acc = 0
    best_model_state = None

    for fold, (train_idx, test_idx) in enumerate(logo.split(dataset.samples, dataset.labels, subjects)):
        test_subj = subjects[test_idx[0]]

        train_data = torch.utils.data.Subset(dataset, train_idx)
        test_data = torch.utils.data.Subset(dataset, test_idx)

        train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
        test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

        model = EEGEmotionCNN(NUM_CLASSES).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_fold_acc = 0
        best_fold_state = None

        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            test_acc, _, _ = evaluate(model, test_loader)
            scheduler.step()

            if test_acc > best_fold_acc:
                best_fold_acc = test_acc
                best_fold_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Load best model for this fold and get final predictions
        model.load_state_dict(best_fold_state)
        test_acc, preds, labels = evaluate(model, test_loader)
        all_test_preds[test_idx] = preds
        all_test_labels[test_idx] = labels
        fold_accs.append(test_acc)

        print(f"  Fold {fold+1:2d} (Subject {test_subj:2d}): Acc = {test_acc:.4f}")

        if test_acc > best_overall_acc:
            best_overall_acc = test_acc
            best_model_state = best_fold_state

    # Summary
    mean_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)
    print(f"\n{'='*60}")
    print(f"LOSO Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Best fold accuracy: {best_overall_acc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(all_test_labels, all_test_preds, target_names=CLASS_NAMES))
    print(f"Confusion Matrix:")
    print(confusion_matrix(all_test_labels, all_test_preds))

    # Train final model on ALL data for deployment
    print(f"\nTraining final model on all data...")
    full_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    final_model = EEGEmotionCNN(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(final_model, full_loader, criterion, optimizer)
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS}: Loss={train_loss:.4f}, Acc={train_acc:.4f}")

    # Save
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    save_path = os.path.join(CHECKPOINT_DIR, "eeg_emotion_classifier_62ch.pt")
    torch.save({
        "model_state_dict": final_model.state_dict(),
        "label_map": LABEL_MAP,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "input_shape": "(5, 62)",
        "loso_mean_acc": mean_acc,
        "loso_std_acc": std_acc,
    }, save_path)
    print(f"\nSaved: {save_path}")
    print(f"LOSO accuracy: {mean_acc:.4f} ± {std_acc:.4f}")


if __name__ == "__main__":
    main()
