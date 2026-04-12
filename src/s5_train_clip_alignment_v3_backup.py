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
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIP_DIM = 512
EEG_CHANNELS = 62
EEG_SAMPLES = 501
NUM_SUBJECTS = 16
NUM_CLASSES = 80

BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
PATIENCE = 20  # early stopping patience (in eval cycles)

VAL_SUBJECTS = {14, 15}


# ─── ATM Model (faithful to original) ────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        sin_term = torch.sin(position * div_term)
        cos_term = torch.cos(position * div_term)
        pe[:, 0::2] = sin_term[:, :pe[:, 0::2].size(1)]
        pe[:, 1::2] = cos_term[:, :pe[:, 1::2].size(1)]
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ShallowNet2D(nn.Module):
    """
    Conv2D temporal-spatial feature extractor (ShallowNet style).
    Input: (batch, channels, d_model) → treat as (batch, 1, channels, d_model)
    """
    def __init__(self, n_channels=EEG_CHANNELS, d_model=EEG_SAMPLES):
        super().__init__()
        # Temporal conv: across time dimension
        self.temporal_conv = nn.Conv2d(1, 40, kernel_size=(1, 25), bias=False)
        self.pool = nn.AvgPool2d(kernel_size=(1, 51), stride=(1, 5))
        self.bn1 = nn.BatchNorm2d(40)
        # Spatial conv: across all channels
        self.spatial_conv = nn.Conv2d(40, 40, kernel_size=(n_channels, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(40)
        self.dropout = nn.Dropout(0.5)
        self.pointwise = nn.Conv2d(40, 40, kernel_size=(1, 1), bias=False)

        # Calculate output size
        # After temporal_conv: d_model - 25 + 1 = d_model - 24
        # After pool: floor((d_model - 24 - 51) / 5) + 1
        time_after_conv = d_model - 24
        time_after_pool = (time_after_conv - 51) // 5 + 1
        self.flat_size = 40 * time_after_pool

    def forward(self, x):
        # x: (batch, channels, d_model) from Transformer
        x = x.unsqueeze(1)  # (batch, 1, channels, d_model)
        x = self.temporal_conv(x)  # (batch, 40, channels, time')
        x = self.pool(x)
        x = F.elu(self.bn1(x))
        x = self.spatial_conv(x)  # (batch, 40, 1, time'')
        x = F.elu(self.bn2(x))
        x = self.dropout(x)
        x = self.pointwise(x)
        x = x.view(x.size(0), -1)  # (batch, flat_size)
        return x


class ResidualProjection(nn.Module):
    """Residual MLP projection to CLIP space."""
    def __init__(self, in_dim, out_dim, dropout=0.5):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.residual = nn.Sequential(
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x = self.linear(x)
        x = x + self.residual(x)
        x = self.norm(x)
        return x


class EEGCLIPEncoder(nn.Module):
    """
    ATM encoder faithful to the original implementation.
    iTransformer → ShallowNet Conv2D → Residual Projection → CLIP space
    """

    def __init__(self, n_channels=EEG_CHANNELS, n_samples=EEG_SAMPLES,
                 clip_dim=CLIP_DIM, n_subjects=NUM_SUBJECTS):
        super().__init__()

        d_model = 512  # project raw samples to clean dim divisible by nhead

        self.n_samples = n_samples
        self.d_model = d_model

        # Linear projection from raw time samples to d_model
        self.input_proj = nn.Linear(n_samples, d_model)

        # Subject embedding (prepended as token)
        self.subject_embed = nn.Embedding(n_subjects, d_model)

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_len=n_channels + 1)

        # iTransformer: 1 layer, 4 heads (matching original)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,           # original: 4 heads (not 8)
            dim_feedforward=256,  # original: 256 (not 1024)
            dropout=0.25,      # original: 0.25 (not 0.1)
            activation="gelu",
            batch_first=True,
            norm_first=False,  # original uses post-norm
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # ShallowNet Conv2D (temporal → spatial)
        self.shallow_net = ShallowNet2D(n_channels=n_channels, d_model=d_model)

        # Residual projection to CLIP space
        self.projector = ResidualProjection(
            self.shallow_net.flat_size, clip_dim, dropout=0.5
        )

    def forward(self, eeg, subject_ids):
        # eeg: (batch, 62, 501) — each channel = one token
        batch_size = eeg.size(0)

        # Project each channel's time series to d_model
        eeg = self.input_proj(eeg)  # (batch, 62, 512)

        # Prepend subject token
        subj_token = self.subject_embed(subject_ids).unsqueeze(1)  # (batch, 1, 512)
        tokens = torch.cat([subj_token, eeg], dim=1)  # (batch, 63, 512)

        # Positional encoding
        tokens = self.pos_enc(tokens)

        # Transformer attention across channels
        tokens = self.transformer(tokens)  # (batch, 63, 501)

        # Strip subject token, keep channel tokens
        channel_tokens = tokens[:, 1:, :]  # (batch, 62, 501)

        # ShallowNet Conv2D feature extraction
        features = self.shallow_net(channel_tokens)  # (batch, flat_size)

        # Project to CLIP space
        out = self.projector(features)  # (batch, clip_dim)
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

        # Clamp: max=100 (temp floor ~0.01), min=ln(1/1.0)=0 (temp ceil ~1.0)
        logit_scale = self.logit_scale.exp().clamp(min=1.0, max=100)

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
        cache_dir = os.path.join(CHECKPOINT_DIR, "memmap_cache_v4")
        os.makedirs(cache_dir, exist_ok=True)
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
            print(f"  Loaded cached dataset: {self.n_samples} trials")
            return

        # Single-pass count + write per file to minimize peak RAM.
        # Each .pth is ~8 GB in RAM (float64 EEG), so we:
        #   1. Count valid trials with lightweight metadata scan (pop EEG data)
        #   2. Write memmap by re-loading and popping trials one by one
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
                # Drop the heavy EEG tensor to save RAM during counting
                trial["eeg_data"] = None
            del data, trials
            gc.collect()

        print(f"  {n_valid} valid trials. Writing memmap...")
        self.n_samples = n_valid

        eeg_mm = np.memmap(eeg_cache, dtype=np.float32, mode='w+',
                           shape=(n_valid, EEG_CHANNELS, EEG_SAMPLES))
        subj_mm = np.memmap(subj_cache, dtype=np.int64, mode='w+', shape=(n_valid,))
        label_mm = np.memmap(label_cache, dtype=np.int64, mode='w+', shape=(n_valid,))
        clip_mm = np.memmap(clip_cache, dtype=np.float32, mode='w+',
                            shape=(n_valid, CLIP_DIM))

        # ── Pass 2: write to memmap, popping trials to free RAM incrementally ──
        idx = 0
        for pth_file in pth_files:
            print(f"  Processing {os.path.basename(pth_file)}...")
            data = torch.load(pth_file, map_location="cpu", weights_only=False)
            trials = data["dataset"]
            # Pop from the end to avoid list reallocation overhead
            trials.reverse()
            while trials:
                trial = trials.pop()  # frees the dict from the list immediately
                subject = int(trial["subject"])
                image_name = trial["image"]
                synset = trial["label"]
                eeg_tensor = trial["eeg_data"]
                del trial  # free the dict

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

                eeg_mm[idx] = eeg_tensor.numpy().astype(np.float32)
                del eeg_tensor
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
        print(f"  Dataset ready: {n_valid} trials")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        eeg = torch.from_numpy(self.eeg_mmap[idx].copy())
        # Per-channel z-score normalization — raw EEG values are ~1e-5,
        # far too small for neural network weights to learn from
        ch_mean = eeg.mean(dim=1, keepdim=True)
        ch_std = eeg.std(dim=1, keepdim=True).clamp(min=1e-8)
        eeg = (eeg - ch_mean) / ch_std

        if self.augment:
            # Gaussian noise (std=0.1 after normalization)
            eeg = eeg + torch.randn_like(eeg) * 0.1
            # Temporal shift: roll by up to ±10 samples
            shift = torch.randint(-10, 11, (1,)).item()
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

    print(f"\nBuilding train dataset (excluding subjects {VAL_SUBJECTS})...")
    train_dataset = EEGCLIPDataset(
        pth_files, clip_embeddings, synset_to_idx,
        VAL_SUBJECTS, exclude=True, cache_prefix="train_v4",
        augment=True,
    )
    print(f"Building val dataset (subjects {VAL_SUBJECTS})...")
    val_dataset = EEGCLIPDataset(
        pth_files, clip_embeddings, synset_to_idx,
        VAL_SUBJECTS, exclude=False, cache_prefix="val_v4"
    )

    del clip_embeddings
    import gc; gc.collect()

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    # Model + loss
    model = EEGCLIPEncoder().to(DEVICE)
    loss_fn = CLIPLoss().to(DEVICE)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"\nATM Encoder: {param_count:,} params")
    print(f"Random chance: Top-1={1/NUM_CLASSES:.4f}, Top-5={5/NUM_CLASSES:.4f}")

    # Single optimizer for model + learnable temperature
    all_params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=LR, weight_decay=1e-4)

    # Warmup + cosine decay
    WARMUP_EPOCHS = 10
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Train
    print(f"\nTraining for {EPOCHS} epochs (lr={LR}, warmup={WARMUP_EPOCHS})...")
    header = (f"{'Ep':>3} {'Loss':>7} {'Temp':>5} {'LR':>8} | "
              f"{'Cos':>6} {'cT1':>6} {'cT5':>6} {'iT1':>6} {'iT5':>6}")
    print(header)
    print("-" * len(header))

    best_cls_top1 = 0
    best_state = None
    best_epoch = 0
    no_improve = 0  # early stopping counter

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, loss_fn, train_loader, optimizer)
        scheduler.step()
        temp = (1 / loss_fn.logit_scale.exp()).item()
        cur_lr = optimizer.param_groups[0]['lr']

        # Evaluate every 5 epochs (or first 10 epochs to monitor early training)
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
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {PATIENCE} eval cycles)")
                break
        else:
            print(f"{epoch:3d} {train_loss:7.3f} {temp:5.3f} {cur_lr:.1e}")

    # Save
    save_path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
    torch.save({
        "model_state_dict": best_state,
        "encoder_class": "EEGCLIPEncoder",
        "clip_dim": CLIP_DIM,
        "eeg_channels": EEG_CHANNELS,
        "eeg_samples": EEG_SAMPLES,
        "num_subjects": NUM_SUBJECTS,
        "num_classes": NUM_CLASSES,
        "synset_to_idx": synset_to_idx,
        "synset_list": synset_list,
        "class_centroids": class_centroids.cpu(),
        "best_metrics": best_metrics,
        "val_subjects": list(VAL_SUBJECTS),
        "epochs_trained": best_epoch,
    }, save_path)

    print(f"\n{'='*60}")
    print(f"Best model: epoch {best_epoch}")
    print(f"  Cosine Similarity:       {best_metrics['cos_sim']:.4f}")
    print(f"  Class Top-1:             {best_metrics['cls_top1']:.4f} (chance: {1/NUM_CLASSES:.4f})")
    print(f"  Class Top-5:             {best_metrics['cls_top5']:.4f} (chance: {5/NUM_CLASSES:.4f})")
    print(f"  Image Retrieval Top-1:   {best_metrics['img_top1']:.4f}")
    print(f"  Image Retrieval Top-5:   {best_metrics['img_top5']:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
