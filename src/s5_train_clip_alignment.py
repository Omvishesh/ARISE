"""
Phase 5 — EEG-to-CLIP Alignment (faithful ATM reproduction)

Architecture matches the original ATM paper (NeurIPS 2024):
  1. iTransformer: 1 layer, 4 heads, d_ff=256, dropout=0.25, subject token
  2. ShallowNet Conv2D: temporal conv → spatial conv → pool
  3. Residual MLP projection to CLIP space

Loss: Pure symmetric InfoNCE with learnable temperature
Targets: Per-image CLIP embeddings (not class centroids)

Input:  EEG-ImageNet/dataset/*.pth, checkpoints/clip_image_embeddings.pt
Output: checkpoints/eeg_clip_encoder.pt
"""

import os
import sys
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from collections import defaultdict
from scipy.signal import decimate as scipy_decimate

# Force unbuffered output for nohup monitoring
sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIP_DIM = 512
EEG_CHANNELS = 62
EEG_SAMPLES_RAW = 501       # raw samples in memmap cache
EEG_SAMPLES = 126           # after 4× decimation (501 samples → 126)
D_MODEL = 128               # projected dim, divisible by 4 heads
NUM_SUBJECTS = 16
NUM_CLASSES = 80

BATCH_SIZE = 512             # large batch critical for InfoNCE (more negatives)
EPOCHS = 40                  # ATM paper default
LR = 3e-4                   # ATM paper default
PATIENCE = 12               # early stopping patience (in eval cycles)

VAL_FRACTION = 0.1          # random 10% holdout
SEED = 42
SUBJECTS_TO_TRAIN = list(range(16))  # train per-subject models for all 16


# ─── EEG Preprocessing ──────────────────────────────────────────────────────

def preprocess_eeg(eeg_raw):
    """
    Preprocess raw EEG to match ATM paper pipeline.
    Input:  (62, 501) float32 — raw 1000Hz signal
    Output: (62, 125) float32 — decimated, baseline-corrected, z-scored
    """
    # 1. Decimate 1000Hz → 250Hz (includes anti-alias lowpass filter)
    eeg_ds = scipy_decimate(eeg_raw, 4, axis=1, ftype='fir').copy()  # (62, 125)
    eeg_ds = torch.from_numpy(eeg_ds).float()
    # 2. Baseline correction: subtract mean of first ~50ms (12 samples at 250Hz)
    baseline = eeg_ds[:, :12].mean(dim=1, keepdim=True)
    eeg_ds = eeg_ds - baseline
    # 3. Per-channel z-score normalization
    ch_mean = eeg_ds.mean(dim=1, keepdim=True)
    ch_std = eeg_ds.std(dim=1, keepdim=True).clamp(min=1e-8)
    eeg_ds = (eeg_ds - ch_mean) / ch_std
    return eeg_ds


# ─── ATM Model (faithful reproduction of ATM_E from NeurIPS 2024) ────────────
#
# Architecture: EEGAttention → subject_wise_linear → EEGNetv4 → ResidualProjection
# Key: attention is across TIME (d_model=n_channels, nhead=1), NOT across channels


class PositionalEncoding(nn.Module):
    """Sinusoidal PE matching ATM paper (operates on time dimension)."""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].size(1)])
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (time, batch, d_model)  — ATM paper convention
        pe = self.pe[:x.size(0), :].unsqueeze(1)  # (time, 1, d_model)
        return x + pe


class EEGAttention(nn.Module):
    """
    ATM paper: Transformer attention across TIME steps.
    d_model = num_channels (62), nhead = 1.
    Input/output: (batch, channels, time).
    """
    def __init__(self, num_channels, nhead=1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(num_channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=num_channels, nhead=nhead, batch_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x):
        # x: (batch, channels, time)
        x = x.permute(2, 0, 1)   # → (time, batch, channels)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        return x.permute(1, 2, 0)  # → (batch, channels, time)


class EEGNetv4(nn.Module):
    """
    Manual implementation of EEGNetv4 matching ATM paper's PatchEmbedding.
    Parameters from ATM: F1=8, D=20, F2=160, kernel_length=4,
                          third_kernel_size=(4,2), drop_prob=0.25.

    Architecture:
      1. Temporal conv: Conv2d(1, F1, (1, kernel_length))
      2. Depthwise spatial conv: Conv2d(F1, F1*D, (n_channels, 1), groups=F1)
      3. BatchNorm → ELU → AvgPool → Dropout
      4. Separable conv: depthwise temporal + pointwise
      5. BatchNorm → ELU → AvgPool → Dropout
      6. Flatten

    Input:  (batch, n_channels, 1, time) — note the extra dim
    Output: (batch, flat_size)
    """
    def __init__(self, n_channels=EEG_CHANNELS, n_samples=EEG_SAMPLES,
                 F1=8, D=20, F2=160, kernel_length=4,
                 third_kernel_size=(4, 2), drop_prob=0.25):
        super().__init__()

        # Block 1: Temporal + Depthwise Spatial
        self.conv_temporal = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv_spatial = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, third_kernel_size[0]),
                                   stride=(1, third_kernel_size[0]))
        self.drop1 = nn.Dropout(drop_prob)

        # Block 2: Separable Conv (depthwise temporal + pointwise)
        self.conv_sep_depth = nn.Conv2d(F1 * D, F1 * D, (1, kernel_length),
                                         padding=(0, kernel_length // 2),
                                         groups=F1 * D, bias=False)
        self.conv_sep_point = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, third_kernel_size[1]),
                                   stride=(1, third_kernel_size[1]))
        self.drop2 = nn.Dropout(drop_prob)

        # Compute flattened output size
        self.flat_size = self._get_flat_size(n_channels, n_samples)

    def _get_flat_size(self, n_channels, n_samples):
        x = torch.zeros(1, 1, n_channels, n_samples)
        x = self._forward_features(x)
        return x.numel()

    def _forward_features(self, x):
        # Block 1
        x = self.conv_temporal(x)
        x = self.bn1(x)
        x = self.conv_spatial(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)
        # Block 2
        x = self.conv_sep_depth(x)
        x = self.conv_sep_point(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x

    def forward(self, x):
        # x: (batch, n_channels, 1, time)
        x = self._forward_features(x)
        return x.view(x.size(0), -1)


class ResidualProjection(nn.Module):
    """Residual MLP projection to CLIP space (Proj_eeg in ATM paper)."""
    def __init__(self, in_dim, proj_dim, dropout=0.5):
        super().__init__()
        self.linear = nn.Linear(in_dim, proj_dim)
        self.residual = nn.Sequential(
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, x):
        x = self.linear(x)
        x = x + self.residual(x)
        x = self.norm(x)
        return x


class EEGCLIPEncoder(nn.Module):
    """
    Faithful ATM_E reproduction:
      EEGAttention(n_ch, nhead=1) → subject_wise_linear → EEGNetv4 → Proj_eeg
    """
    def __init__(self, n_channels=EEG_CHANNELS, n_samples=EEG_SAMPLES,
                 clip_dim=CLIP_DIM):
        super().__init__()

        # 1. Channel attention across time (d_model=n_channels, nhead=1)
        self.attention = EEGAttention(n_channels, nhead=1)

        # 2. Subject-wise temporal linear (per-subject model)
        self.subject_linear = nn.Linear(n_samples, n_samples)

        # 3. EEGNetv4 feature extractor (ATM paper params)
        self.eegnet = EEGNetv4(n_channels=n_channels, n_samples=n_samples)

        # 4. Residual projection to CLIP space
        self.projector = ResidualProjection(self.eegnet.flat_size, clip_dim, dropout=0.5)

    def forward(self, eeg, subject_ids=None):
        # eeg: (batch, 62, 126)

        # Attention across time steps (d_model = 62 channels)
        x = self.attention(eeg)          # (batch, 62, 126)

        # Subject-wise temporal transform
        x = self.subject_linear(x)       # (batch, 62, 126)

        # EEGNetv4: expects (batch, 1, channels, time)
        x = x.unsqueeze(1)               # (batch, 1, 62, 126)
        x = self.eegnet(x)               # (batch, flat_size)

        # Project to CLIP space
        out = self.projector(x)           # (batch, clip_dim)
        return out


# ─── CLIP Loss (learnable temperature, pure InfoNCE) ─────────────────────────

class CLIPLoss(nn.Module):
    """Symmetric InfoNCE with learnable temperature (logit scale)."""

    def __init__(self, init_temp=0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temp))

    def forward(self, eeg_features, image_features):
        # Normalize
        eeg_features = F.normalize(eeg_features, dim=-1)
        image_features = F.normalize(image_features, dim=-1)

        # Clamp logit_scale to prevent extreme values (ATM paper: no clamping, but we cap at 100)
        logit_scale = self.logit_scale.exp().clamp(max=100)

        logits_per_eeg = logit_scale * eeg_features @ image_features.T
        logits_per_img = logits_per_eeg.T

        labels = torch.arange(len(eeg_features), device=eeg_features.device)

        loss_eeg = F.cross_entropy(logits_per_eeg, labels)
        loss_img = F.cross_entropy(logits_per_img, labels)

        return (loss_eeg + loss_img) / 2


# ─── Dataset (per-image CLIP targets) ────────────────────────────────────────

class EEGCLIPDataset(Dataset):
    """Memory-mapped dataset pairing EEG with per-image CLIP embeddings."""

    def __init__(self, pth_files, clip_embeddings, synset_to_idx,
                 subjects_filter=None, exclude=False, cache_prefix="train",
                 augment=False):
        cache_dir = os.path.join(CHECKPOINT_DIR, "memmap_cache_v5")
        os.makedirs(cache_dir, exist_ok=True)
        # Cache stores PREPROCESSED EEG (decimated+baseline corrected+z-scored)
        eeg_cache = os.path.join(cache_dir, f"{cache_prefix}_eeg.npy")
        subj_cache = os.path.join(cache_dir, f"{cache_prefix}_subj.npy")
        label_cache = os.path.join(cache_dir, f"{cache_prefix}_labels.npy")
        clip_cache = os.path.join(cache_dir, f"{cache_prefix}_clip.npy")
        meta_cache = os.path.join(cache_dir, f"{cache_prefix}_meta.json")

        self.synset_to_idx = synset_to_idx
        self.augment = augment

        if os.path.exists(meta_cache):
            with open(meta_cache) as f:
                meta = json.load(f)
            self.n_samples = meta["n_samples"]
            self.eeg_mmap = np.memmap(eeg_cache, dtype=np.float32, mode='r',
                                       shape=(self.n_samples, EEG_CHANNELS, EEG_SAMPLES))
            self.subj_mmap = np.memmap(subj_cache, dtype=np.int64, mode='r',
                                        shape=(self.n_samples,))
            self.label_mmap = np.memmap(label_cache, dtype=np.int64, mode='r',
                                         shape=(self.n_samples,))
            self.clip_mmap = np.memmap(clip_cache, dtype=np.float32, mode='r',
                                        shape=(self.n_samples, CLIP_DIM))
            print(f"  Loaded cached dataset: {self.n_samples} trials (preprocessed)")
            return

        # Single-pass count + write per file to minimize peak RAM.
        import gc

        # ── Pass 1: count valid trials using only metadata ──
        print(f"  Counting valid trials (metadata only)...")
        n_valid = 0
        for pth_file in pth_files:
            print(f"    Scanning {os.path.basename(pth_file)}...")
            data = torch.load(pth_file, map_location="cpu", weights_only=False)
            trials = data["dataset"]
            for i in range(len(trials)):
                trial = trials[i]
                subject = int(trial["subject"])
                image_name = trial["image"]
                if image_name not in clip_embeddings:
                    continue
                if subjects_filter is not None:
                    if exclude and subject in subjects_filter:
                        continue
                    if not exclude and subject not in subjects_filter:
                        continue
                n_valid += 1
                trial["eeg_data"] = None
            del data, trials
            gc.collect()

        print(f"  {n_valid} valid trials. Writing preprocessed memmap...")
        self.n_samples = n_valid

        # Store PREPROCESSED EEG (62, 126) not raw (62, 501)
        eeg_mm = np.memmap(eeg_cache, dtype=np.float32, mode='w+',
                           shape=(n_valid, EEG_CHANNELS, EEG_SAMPLES))
        subj_mm = np.memmap(subj_cache, dtype=np.int64, mode='w+', shape=(n_valid,))
        label_mm = np.memmap(label_cache, dtype=np.int64, mode='w+', shape=(n_valid,))
        clip_mm = np.memmap(clip_cache, dtype=np.float32, mode='w+',
                            shape=(n_valid, CLIP_DIM))

        # ── Pass 2: preprocess + write, popping trials to free RAM ──
        idx = 0
        for pth_file in pth_files:
            print(f"  Processing {os.path.basename(pth_file)}...")
            data = torch.load(pth_file, map_location="cpu", weights_only=False)
            trials = data["dataset"]
            trials.reverse()
            while trials:
                trial = trials.pop()
                subject = int(trial["subject"])
                image_name = trial["image"]
                synset = trial["label"]
                eeg_tensor = trial["eeg_data"]
                del trial

                if image_name not in clip_embeddings:
                    del eeg_tensor
                    continue
                if subjects_filter is not None:
                    if exclude and subject in subjects_filter:
                        del eeg_tensor
                        continue
                    if not exclude and subject not in subjects_filter:
                        del eeg_tensor
                        continue

                # Preprocess: decimate + baseline correct + z-score
                raw = eeg_tensor.numpy().astype(np.float32)
                del eeg_tensor
                processed = preprocess_eeg(raw)  # (62, 126) tensor
                eeg_mm[idx] = processed.numpy()
                subj_mm[idx] = subject
                label_mm[idx] = synset_to_idx.get(synset, 0)
                clip_mm[idx] = clip_embeddings[image_name].numpy()
                idx += 1

                if idx % 10000 == 0:
                    eeg_mm.flush()
                    print(f"    {idx}/{n_valid}")

            del data, trials
            gc.collect()

        eeg_mm.flush(); subj_mm.flush(); label_mm.flush(); clip_mm.flush()
        with open(meta_cache, 'w') as f:
            json.dump({"n_samples": n_valid}, f)

        self.eeg_mmap = np.memmap(eeg_cache, dtype=np.float32, mode='r',
                                   shape=(n_valid, EEG_CHANNELS, EEG_SAMPLES))
        self.subj_mmap = np.memmap(subj_cache, dtype=np.int64, mode='r', shape=(n_valid,))
        self.label_mmap = np.memmap(label_cache, dtype=np.int64, mode='r', shape=(n_valid,))
        self.clip_mmap = np.memmap(clip_cache, dtype=np.float32, mode='r',
                                    shape=(n_valid, CLIP_DIM))
        print(f"  Dataset ready: {n_valid} trials (preprocessed)")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Cache already stores preprocessed EEG (62, 126): decimated+baseline+z-scored
        eeg = torch.from_numpy(self.eeg_mmap[idx].copy()).float()

        if self.augment:
            # Gaussian noise (std=0.1 after normalization)
            eeg = eeg + torch.randn_like(eeg) * 0.1
            # Temporal shift: roll by up to ±3 samples (±12ms at 250Hz)
            shift = torch.randint(-3, 4, (1,)).item()
            eeg = torch.roll(eeg, shifts=shift, dims=1)
            # Channel dropout: zero out ~10% of channels
            mask = torch.rand(eeg.size(0), 1) > 0.1
            eeg = eeg * mask

        subject = torch.tensor(self.subj_mmap[idx], dtype=torch.long)
        label = torch.tensor(self.label_mmap[idx], dtype=torch.long)
        clip_target = torch.from_numpy(self.clip_mmap[idx].copy())
        return eeg, subject, label, clip_target


# ─── Training ─────────────────────────────────────────────────────────────────

def train_one_epoch(model, loss_fn, loader, optimizer):
    model.train()
    total_loss = 0
    n_batches = 0

    for eeg, subject_ids, labels, clip_target in loader:
        eeg = eeg.to(DEVICE)
        subject_ids = subject_ids.to(DEVICE)
        clip_target = clip_target.to(DEVICE)

        optimizer.zero_grad()
        pred = model(eeg, subject_ids)
        loss = loss_fn(pred, clip_target)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(loss_fn.parameters()), 1.0
        )
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, class_centroids):
    """Evaluate with class-level retrieval metrics."""
    model.eval()
    centroids = F.normalize(class_centroids, dim=-1)

    total_cos_sim = 0
    correct_top1 = 0
    correct_top5 = 0
    n_samples = 0

    all_preds = []
    all_targets = []

    for eeg, subject_ids, labels, clip_target in loader:
        eeg = eeg.to(DEVICE)
        subject_ids = subject_ids.to(DEVICE)
        labels = labels.to(DEVICE)
        clip_target = clip_target.to(DEVICE)

        pred = model(eeg, subject_ids)
        pred_norm = F.normalize(pred, dim=-1)

        # Cosine similarity with per-image target
        cos_sim = F.cosine_similarity(pred_norm, F.normalize(clip_target, dim=-1), dim=-1)
        total_cos_sim += cos_sim.sum().item()

        # Class-level: similarity to 80 centroids
        logits = pred_norm @ centroids.T
        top5_preds = logits.topk(5, dim=-1).indices
        correct_top1 += (logits.argmax(dim=-1) == labels).sum().item()
        correct_top5 += sum(labels[i] in top5_preds[i] for i in range(len(labels)))

        all_preds.append(pred_norm.cpu())
        all_targets.append(clip_target.cpu())
        n_samples += eeg.size(0)

    # Image-level retrieval (on a subsample to avoid OOM)
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    # Subsample for retrieval eval
    n_eval = min(2000, len(all_preds))
    indices = torch.randperm(len(all_preds))[:n_eval]
    eval_preds = all_preds[indices]
    eval_targets = all_targets[indices]
    eval_targets_norm = F.normalize(eval_targets, dim=-1)

    sim_matrix = eval_preds @ eval_targets_norm.T
    img_top1 = 0
    img_top5 = 0
    for i in range(n_eval):
        ranked = sim_matrix[i].argsort(descending=True)
        rank = (ranked == i).nonzero(as_tuple=True)[0].item()
        if rank < 1: img_top1 += 1
        if rank < 5: img_top5 += 1

    return {
        "cos_sim": total_cos_sim / n_samples,
        "cls_top1": correct_top1 / n_samples,
        "cls_top5": correct_top5 / n_samples,
        "img_top1": img_top1 / n_eval,
        "img_top5": img_top5 / n_eval,
        "n_samples": n_samples,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load CLIP image embeddings
    print("Loading CLIP image embeddings...")
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    print(f"  {len(clip_embeddings)} image embeddings")

    # Compute class centroids (for evaluation only)
    synset_embeds = defaultdict(list)
    for fname, emb in clip_embeddings.items():
        synset = fname.split("_")[0]
        synset_embeds[synset].append(emb)

    synset_list = sorted(synset_embeds.keys())
    synset_to_idx = {s: i for i, s in enumerate(synset_list)}

    class_centroids = torch.zeros(len(synset_list), CLIP_DIM)
    for synset, idx in synset_to_idx.items():
        embs = torch.stack(synset_embeds[synset])
        class_centroids[idx] = F.normalize(embs.mean(dim=0), dim=-1)
    class_centroids = class_centroids.to(DEVICE)
    print(f"  {len(synset_list)} class centroids (for eval)")

    # Build datasets (per-image CLIP targets)
    pth_files = sorted([
        os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR)
        if f.endswith(".pth")
    ])

    # Build ONE dataset with ALL subjects (cache shared, filter per subject)
    print(f"\nBuilding full dataset cache...")
    all_dataset = EEGCLIPDataset(
        pth_files, clip_embeddings, synset_to_idx,
        subjects_filter=None, cache_prefix="all_v5",
        augment=False,
    )

    del clip_embeddings
    import gc; gc.collect()

    # Wrap train split with augmentation
    class AugmentWrapper(Dataset):
        def __init__(self, base_dataset, indices):
            self.base = base_dataset
            self.indices = list(indices)
        def __len__(self):
            return len(self.indices)
        def __getitem__(self, idx):
            self.base.augment = True
            return self.base[self.indices[idx]]

    class ValWrapper(Dataset):
        def __init__(self, base_dataset, indices):
            self.base = base_dataset
            self.indices = list(indices)
        def __len__(self):
            return len(self.indices)
        def __getitem__(self, idx):
            self.base.augment = False
            return self.base[self.indices[idx]]

    # ── Per-subject training loop ──────────────────────────────────────────
    all_results = {}

    for sub in SUBJECTS_TO_TRAIN:
        print(f"\n{'='*60}")
        print(f"  SUBJECT {sub}")
        print(f"{'='*60}")

        # Get indices for this subject from the shared cache
        subj_array = all_dataset.subj_mmap[:]
        subj_indices = np.where(subj_array == sub)[0].tolist()
        n_sub = len(subj_indices)
        n_val = int(VAL_FRACTION * n_sub)
        n_train = n_sub - n_val

        # Deterministic per-subject split
        rng = torch.Generator().manual_seed(SEED + sub)
        perm = torch.randperm(n_sub, generator=rng).tolist()
        train_indices = [subj_indices[i] for i in perm[n_val:]]
        val_indices = [subj_indices[i] for i in perm[:n_val]]
        print(f"  Trials: {n_sub} total, {n_train} train, {n_val} val")

        train_dataset = AugmentWrapper(all_dataset, train_indices)
        val_dataset = ValWrapper(all_dataset, val_indices)

        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=0, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=0, pin_memory=True,
        )

        # Fresh model + loss per subject
        model = EEGCLIPEncoder().to(DEVICE)
        loss_fn = CLIPLoss().to(DEVICE)

        if sub == SUBJECTS_TO_TRAIN[0]:
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  ATM Encoder: {param_count:,} params")
            print(f"  Random chance: Top-1={1/NUM_CLASSES:.4f}, Top-5={5/NUM_CLASSES:.4f}")

        all_params = list(model.parameters()) + list(loss_fn.parameters())
        optimizer = torch.optim.AdamW(all_params, lr=LR, weight_decay=1e-4)

        WARMUP_EPOCHS = 5
        def lr_lambda(epoch):
            if epoch < WARMUP_EPOCHS:
                return (epoch + 1) / WARMUP_EPOCHS
            progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
            return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # Train
        header = (f" Ep    Loss  Temp       LR |    Cos    cT1    cT5    iT1    iT5")
        print(header)
        print("-" * len(header))

        best_cls_top1 = 0
        best_state = None
        best_epoch = 0
        best_metrics = {}
        no_improve = 0

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, loss_fn, train_loader, optimizer)
            scheduler.step()
            temp = (1 / loss_fn.logit_scale.exp()).item()
            cur_lr = optimizer.param_groups[0]['lr']

            # Evaluate every 5 epochs (or first 10)
            if epoch <= 10 or epoch % 5 == 0 or epoch == EPOCHS:
                metrics = evaluate(model, val_loader, class_centroids)

                marker = ""
                if metrics["cls_top1"] > best_cls_top1:
                    best_cls_top1 = metrics["cls_top1"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_metrics = metrics.copy()
                    best_epoch = epoch
                    marker = " *"
                    no_improve = 0
                else:
                    no_improve += 1

                print(
                    f"{epoch:3d} {train_loss:7.3f} {temp:5.3f} {cur_lr:.1e} | "
                    f"{metrics['cos_sim']:6.4f} {metrics['cls_top1']:6.4f} {metrics['cls_top5']:6.4f} "
                    f"{metrics['img_top1']:6.4f} {metrics['img_top5']:6.4f}{marker}"
                )

                if no_improve >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch}")
                    break
            else:
                print(f"{epoch:3d} {train_loss:7.3f} {temp:5.3f} {cur_lr:.1e}")

        # Save per-subject checkpoint
        save_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub}.pt")
        torch.save({
            "model_state_dict": best_state,
            "encoder_class": "EEGCLIPEncoder",
            "clip_dim": CLIP_DIM,
            "eeg_channels": EEG_CHANNELS,
            "eeg_samples": EEG_SAMPLES,
            "num_classes": NUM_CLASSES,
            "subject_id": sub,
            "synset_to_idx": synset_to_idx,
            "synset_list": synset_list,
            "class_centroids": class_centroids.cpu(),
            "best_metrics": best_metrics,
            "d_model": D_MODEL,
            "eeg_samples_raw": EEG_SAMPLES_RAW,
            "epochs_trained": best_epoch,
        }, save_path)

        all_results[sub] = best_metrics
        print(f"\n  Subject {sub} best (epoch {best_epoch}):")
        print(f"    Cos={best_metrics.get('cos_sim',0):.4f}  "
              f"cT1={best_metrics.get('cls_top1',0):.4f}  "
              f"cT5={best_metrics.get('cls_top5',0):.4f}  "
              f"iT1={best_metrics.get('img_top1',0):.4f}  "
              f"iT5={best_metrics.get('img_top5',0):.4f}")

        # Free GPU memory
        del model, loss_fn, optimizer, scheduler
        torch.cuda.empty_cache()
        gc.collect()

    # ── Summary across all subjects ──
    print(f"\n{'='*60}")
    print(f"  PER-SUBJECT SUMMARY")
    print(f"{'='*60}")
    print(f"{'Sub':>4} {'Cos':>7} {'cT1':>7} {'cT5':>7} {'iT1':>7} {'iT5':>7}")
    print("-" * 46)
    cos_all, ct1_all, ct5_all, it1_all, it5_all = [], [], [], [], []
    for sub in sorted(all_results.keys()):
        m = all_results[sub]
        cos_all.append(m.get('cos_sim', 0))
        ct1_all.append(m.get('cls_top1', 0))
        ct5_all.append(m.get('cls_top5', 0))
        it1_all.append(m.get('img_top1', 0))
        it5_all.append(m.get('img_top5', 0))
        print(f"{sub:4d} {m.get('cos_sim',0):7.4f} {m.get('cls_top1',0):7.4f} "
              f"{m.get('cls_top5',0):7.4f} {m.get('img_top1',0):7.4f} {m.get('img_top5',0):7.4f}")
    print("-" * 46)
    print(f"{'Mean':>4} {np.mean(cos_all):7.4f} {np.mean(ct1_all):7.4f} "
          f"{np.mean(ct5_all):7.4f} {np.mean(it1_all):7.4f} {np.mean(it5_all):7.4f}")
    print(f"{'='*60}")

    # Also save the best overall subject's encoder as the default
    best_sub = max(all_results, key=lambda s: all_results[s].get('cls_top1', 0))
    best_sub_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{best_sub}.pt")
    default_path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
    import shutil
    shutil.copy2(best_sub_path, default_path)
    print(f"\nBest subject: {best_sub} — copied to {default_path}")


if __name__ == "__main__":
    main()
