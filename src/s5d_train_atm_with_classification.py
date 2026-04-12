"""
Phase 5d — ATM Encoder with Classification Auxiliary Loss

Same ATM architecture and per-subject training as original s5, but with
an added classification head that directly optimizes for class discrimination.

Loss = InfoNCE (contrastive) + LAMBDA_CLS * CrossEntropy (80 classes)

This gives the encoder an explicit signal about which of the 80 ImageNet
classes each EEG trial belongs to, rather than relying solely on contrastive
learning to implicitly discover class structure.

Input:  EEG-ImageNet/dataset/*.pth, checkpoints/clip_image_embeddings.pt
Output: checkpoints/eeg_clip_encoder_sub{N}_v4.pt
"""

import os
import sys
import json
import math
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from scipy.signal import decimate as scipy_decimate

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIP_DIM = 512
EEG_CHANNELS = 62
EEG_SAMPLES_RAW = 501
EEG_SAMPLES = 126
NUM_SUBJECTS = 16
NUM_CLASSES = 80

BATCH_SIZE = 512
EPOCHS = 60                  # slightly more than original 40
LR = 3e-4
PATIENCE = 15
WARMUP_EPOCHS = 5

# Classification auxiliary loss weight
# Start at 0 and ramp up over RAMP_EPOCHS to avoid disrupting early contrastive learning
LAMBDA_CLS = 0.5            # weight of classification loss relative to InfoNCE
RAMP_EPOCHS = 10             # linearly ramp lambda from 0 to LAMBDA_CLS over first N epochs

VAL_FRACTION = 0.1
SEED = 42
SUBJECTS_TO_TRAIN = list(range(16))


# ─── EEG Preprocessing (identical to s5) ────────────────────────────────────

def preprocess_eeg(eeg_raw):
    eeg_ds = scipy_decimate(eeg_raw, 4, axis=1, ftype='fir').copy()
    eeg_ds = torch.from_numpy(eeg_ds).float()
    baseline = eeg_ds[:, :12].mean(dim=1, keepdim=True)
    eeg_ds = eeg_ds - baseline
    ch_mean = eeg_ds.mean(dim=1, keepdim=True)
    ch_std = eeg_ds.std(dim=1, keepdim=True).clamp(min=1e-8)
    eeg_ds = (eeg_ds - ch_mean) / ch_std
    return eeg_ds


# ─── ATM Model (identical to s5) + Classification Head ──────────────────────

class PositionalEncoding(nn.Module):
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
        pe = self.pe[:x.size(0), :].unsqueeze(1)
        return x + pe


class EEGAttention(nn.Module):
    def __init__(self, num_channels, nhead=1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(num_channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=num_channels, nhead=nhead, batch_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x):
        x = x.permute(2, 0, 1)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        return x.permute(1, 2, 0)


class EEGNetv4(nn.Module):
    def __init__(self, n_channels=EEG_CHANNELS, n_samples=EEG_SAMPLES,
                 F1=8, D=20, F2=160, kernel_length=4,
                 third_kernel_size=(4, 2), drop_prob=0.25):
        super().__init__()
        self.conv_temporal = nn.Conv2d(1, F1, (1, kernel_length),
                                        padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv_spatial = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, third_kernel_size[0]),
                                   stride=(1, third_kernel_size[0]))
        self.drop1 = nn.Dropout(drop_prob)
        self.conv_sep_depth = nn.Conv2d(F1 * D, F1 * D, (1, kernel_length),
                                         padding=(0, kernel_length // 2),
                                         groups=F1 * D, bias=False)
        self.conv_sep_point = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, third_kernel_size[1]),
                                   stride=(1, third_kernel_size[1]))
        self.drop2 = nn.Dropout(drop_prob)
        self.flat_size = self._get_flat_size(n_channels, n_samples)

    def _get_flat_size(self, n_channels, n_samples):
        x = torch.zeros(1, 1, n_channels, n_samples)
        x = self._forward_features(x)
        return x.numel()

    def _forward_features(self, x):
        x = self.conv_temporal(x)
        x = self.bn1(x)
        x = self.conv_spatial(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)
        x = self.conv_sep_depth(x)
        x = self.conv_sep_point(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x

    def forward(self, x):
        x = self._forward_features(x)
        return x.view(x.size(0), -1)


class ResidualProjection(nn.Module):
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


class EEGCLIPEncoderWithClassifier(nn.Module):
    """
    ATM_E architecture (identical to s5) + classification head.
    The classification head shares the same backbone — it branches off
    from the CLIP projection output.

    forward() returns both the CLIP embedding and class logits.
    """
    def __init__(self, n_channels=EEG_CHANNELS, n_samples=EEG_SAMPLES,
                 clip_dim=CLIP_DIM, num_classes=NUM_CLASSES):
        super().__init__()

        # ATM backbone (identical to s5)
        self.attention = EEGAttention(n_channels, nhead=1)
        self.subject_linear = nn.Linear(n_samples, n_samples)
        self.eegnet = EEGNetv4(n_channels=n_channels, n_samples=n_samples)
        self.projector = ResidualProjection(self.eegnet.flat_size, clip_dim, dropout=0.5)

        # Classification head (branches from CLIP embedding)
        self.classifier = nn.Sequential(
            nn.Linear(clip_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, eeg, subject_ids=None):
        x = self.attention(eeg)
        x = self.subject_linear(x)
        x = x.unsqueeze(1)
        x = self.eegnet(x)
        clip_embed = self.projector(x)       # (B, 512) — CLIP space
        class_logits = self.classifier(clip_embed)  # (B, 80) — class logits
        return clip_embed, class_logits

    def encode(self, eeg, subject_ids=None):
        """Inference mode: return only CLIP embedding (compatible with s7*.py)."""
        clip_embed, _ = self.forward(eeg, subject_ids)
        return clip_embed


# ─── Combined Loss ───────────────────────────────────────────────────────────

class CLIPLoss(nn.Module):
    """Symmetric InfoNCE with learnable temperature."""
    def __init__(self, init_temp=0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temp))

    def forward(self, eeg_features, image_features):
        eeg_features = F.normalize(eeg_features, dim=-1)
        image_features = F.normalize(image_features, dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=100)
        logits_per_eeg = logit_scale * eeg_features @ image_features.T
        logits_per_img = logits_per_eeg.T
        labels = torch.arange(len(eeg_features), device=eeg_features.device)
        loss_eeg = F.cross_entropy(logits_per_eeg, labels)
        loss_img = F.cross_entropy(logits_per_img, labels)
        return (loss_eeg + loss_img) / 2


class CombinedLoss(nn.Module):
    """
    InfoNCE + lambda * CrossEntropy (classification).
    Lambda ramps linearly from 0 to target over ramp_epochs.
    """
    def __init__(self, lambda_cls=0.5, ramp_epochs=10, init_temp=0.07):
        super().__init__()
        self.clip_loss = CLIPLoss(init_temp)
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.lambda_cls = lambda_cls
        self.ramp_epochs = ramp_epochs

    @property
    def logit_scale(self):
        return self.clip_loss.logit_scale

    def forward(self, clip_embed, class_logits, clip_target, class_labels, epoch=1):
        # InfoNCE (contrastive)
        l_contrastive = self.clip_loss(clip_embed, clip_target)

        # Classification (with ramp-up)
        ramp = min(1.0, epoch / self.ramp_epochs) if self.ramp_epochs > 0 else 1.0
        l_cls = self.cls_loss(class_logits, class_labels)
        lam = self.lambda_cls * ramp

        total = l_contrastive + lam * l_cls
        return total, l_contrastive.item(), l_cls.item(), lam


# ─── Dataset (reuses s5 memmap format) ──────────────────────────────────────

class EEGCLIPDataset(Dataset):
    def __init__(self, pth_files, clip_embeddings, synset_to_idx,
                 subjects_filter=None, exclude=False, cache_prefix="all_v5d",
                 augment=False):
        cache_dir = os.path.join(CHECKPOINT_DIR, "memmap_cache_v5d")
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

        print(f"  Counting valid trials...")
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

        eeg_mm = np.memmap(eeg_cache, dtype=np.float32, mode='w+',
                           shape=(n_valid, EEG_CHANNELS, EEG_SAMPLES))
        subj_mm = np.memmap(subj_cache, dtype=np.int64, mode='w+', shape=(n_valid,))
        label_mm = np.memmap(label_cache, dtype=np.int64, mode='w+', shape=(n_valid,))
        clip_mm = np.memmap(clip_cache, dtype=np.float32, mode='w+',
                            shape=(n_valid, CLIP_DIM))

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

                raw = eeg_tensor.numpy().astype(np.float32)
                del eeg_tensor
                processed = preprocess_eeg(raw)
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
        print(f"  Dataset ready: {n_valid} trials")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        eeg = torch.from_numpy(self.eeg_mmap[idx].copy()).float()

        if self.augment:
            eeg = eeg + torch.randn_like(eeg) * 0.1
            shift = torch.randint(-3, 4, (1,)).item()
            eeg = torch.roll(eeg, shifts=shift, dims=1)
            mask = torch.rand(eeg.size(0), 1) > 0.1
            eeg = eeg * mask

        subject = torch.tensor(self.subj_mmap[idx], dtype=torch.long)
        label = torch.tensor(self.label_mmap[idx], dtype=torch.long)
        clip_target = torch.from_numpy(self.clip_mmap[idx].copy())
        return eeg, subject, label, clip_target


# ─── Training ─────────────────────────────────────────────────────────────────

def train_one_epoch(model, loss_fn, loader, optimizer, epoch):
    model.train()
    total_loss = 0
    total_l_con = 0
    total_l_cls = 0
    n_batches = 0

    for eeg, subject_ids, labels, clip_target in loader:
        eeg = eeg.to(DEVICE)
        subject_ids = subject_ids.to(DEVICE)
        labels = labels.to(DEVICE)
        clip_target = clip_target.to(DEVICE)

        optimizer.zero_grad()
        clip_embed, class_logits = model(eeg, subject_ids)
        loss, l_con, l_cls, lam = loss_fn(clip_embed, class_logits,
                                           clip_target, labels, epoch)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(loss_fn.parameters()), 1.0
        )
        optimizer.step()

        total_loss += loss.item()
        total_l_con += l_con
        total_l_cls += l_cls
        n_batches += 1

    return (total_loss / n_batches, total_l_con / n_batches,
            total_l_cls / n_batches, lam)


@torch.no_grad()
def evaluate(model, loader, class_centroids):
    model.eval()
    centroids = F.normalize(class_centroids, dim=-1)
    total_cos_sim = 0
    correct_top1 = 0
    correct_top5 = 0
    correct_cls_top1 = 0  # from classification head directly
    n_samples = 0
    all_preds = []
    all_targets = []

    for eeg, subject_ids, labels, clip_target in loader:
        eeg = eeg.to(DEVICE)
        subject_ids = subject_ids.to(DEVICE)
        labels = labels.to(DEVICE)
        clip_target = clip_target.to(DEVICE)

        clip_embed, class_logits = model(eeg, subject_ids)
        pred_norm = F.normalize(clip_embed, dim=-1)

        cos_sim = F.cosine_similarity(pred_norm, F.normalize(clip_target, dim=-1), dim=-1)
        total_cos_sim += cos_sim.sum().item()

        # Class accuracy via centroid matching (same as s5)
        logits_centroid = pred_norm @ centroids.T
        top5_preds = logits_centroid.topk(5, dim=-1).indices
        correct_top1 += (logits_centroid.argmax(dim=-1) == labels).sum().item()
        correct_top5 += sum(labels[i] in top5_preds[i] for i in range(len(labels)))

        # Class accuracy via classification head directly
        correct_cls_top1 += (class_logits.argmax(dim=-1) == labels).sum().item()

        all_preds.append(pred_norm.cpu())
        all_targets.append(clip_target.cpu())
        n_samples += eeg.size(0)

    # Image-level retrieval
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    n_eval = min(2000, len(all_preds))
    indices = torch.randperm(len(all_preds))[:n_eval]
    eval_preds = all_preds[indices]
    eval_targets_norm = F.normalize(all_targets[indices], dim=-1)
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
        "cls_top1": correct_top1 / n_samples,      # centroid matching
        "cls_top5": correct_top5 / n_samples,
        "head_top1": correct_cls_top1 / n_samples,  # classification head
        "img_top1": img_top1 / n_eval,
        "img_top5": img_top5 / n_eval,
        "n_samples": n_samples,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"{'='*70}")
    print(f"  ATM + Classification Auxiliary Loss (v4)")
    print(f"  Loss = InfoNCE + {LAMBDA_CLS} * CE (ramped over {RAMP_EPOCHS} epochs)")
    print(f"  Device: {DEVICE}")
    print(f"{'='*70}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load CLIP embeddings + centroids
    print("Loading CLIP image embeddings...")
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    print(f"  {len(clip_embeddings)} image embeddings")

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
    print(f"  {len(synset_list)} class centroids")

    # Build dataset
    pth_files = sorted([
        os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR)
        if f.endswith(".pth")
    ])

    print(f"\nBuilding dataset cache...")
    all_dataset = EEGCLIPDataset(
        pth_files, clip_embeddings, synset_to_idx,
        subjects_filter=None, cache_prefix="all_v5d",
        augment=False,
    )
    del clip_embeddings
    gc.collect()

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

    # Per-subject training
    all_results = {}
    subj_array = all_dataset.subj_mmap[:]

    for sub in SUBJECTS_TO_TRAIN:
        print(f"\n{'='*70}")
        print(f"  SUBJECT {sub}")
        print(f"{'='*70}")

        subj_indices = np.where(subj_array == sub)[0].tolist()
        n_sub = len(subj_indices)
        n_val = int(VAL_FRACTION * n_sub)
        n_train = n_sub - n_val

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

        model = EEGCLIPEncoderWithClassifier().to(DEVICE)
        loss_fn = CombinedLoss(
            lambda_cls=LAMBDA_CLS, ramp_epochs=RAMP_EPOCHS
        ).to(DEVICE)

        if sub == SUBJECTS_TO_TRAIN[0]:
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  ATM + ClassHead: {param_count:,} params")
            print(f"  Random chance: Top-1={1/NUM_CLASSES:.4f}, Top-5={5/NUM_CLASSES:.4f}")

        all_params = list(model.parameters()) + list(loss_fn.parameters())
        optimizer = torch.optim.AdamW(all_params, lr=LR, weight_decay=1e-4)

        def lr_lambda(epoch):
            if epoch < WARMUP_EPOCHS:
                return (epoch + 1) / WARMUP_EPOCHS
            progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
            return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        header = (f" Ep   Loss  L_con L_cls  lam  Temp     LR |"
                  f"    Cos    cT1    cT5   hT1    iT1    iT5")
        print(header)
        print("-" * len(header))

        best_cls_top1 = 0
        best_state = None
        best_epoch = 0
        best_metrics = {}
        no_improve = 0

        for epoch in range(1, EPOCHS + 1):
            train_loss, l_con, l_cls, lam = train_one_epoch(
                model, loss_fn, train_loader, optimizer, epoch
            )
            scheduler.step()
            temp = (1 / loss_fn.logit_scale.exp()).item()
            cur_lr = optimizer.param_groups[0]['lr']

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
                    f"{epoch:3d} {train_loss:6.3f} {l_con:5.3f} {l_cls:5.3f} "
                    f"{lam:4.2f} {temp:5.3f} {cur_lr:.1e} | "
                    f"{metrics['cos_sim']:6.4f} {metrics['cls_top1']:6.4f} "
                    f"{metrics['cls_top5']:6.4f} {metrics['head_top1']:5.3f} "
                    f"{metrics['img_top1']:6.4f} {metrics['img_top5']:6.4f}{marker}"
                )

                if no_improve >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch}")
                    break
            else:
                print(
                    f"{epoch:3d} {train_loss:6.3f} {l_con:5.3f} {l_cls:5.3f} "
                    f"{lam:4.2f} {temp:5.3f} {cur_lr:.1e}"
                )

        # Save checkpoint (compatible with s7*.py via .encode() method)
        save_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub}_v4.pt")
        torch.save({
            "model_state_dict": best_state,
            "encoder_class": "EEGCLIPEncoderWithClassifier_v4",
            "clip_dim": CLIP_DIM,
            "eeg_channels": EEG_CHANNELS,
            "eeg_samples": EEG_SAMPLES,
            "eeg_samples_raw": EEG_SAMPLES_RAW,
            "num_classes": NUM_CLASSES,
            "subject_id": sub,
            "synset_to_idx": synset_to_idx,
            "synset_list": synset_list,
            "class_centroids": class_centroids.cpu(),
            "best_metrics": best_metrics,
            "epochs_trained": best_epoch,
            "lambda_cls": LAMBDA_CLS,
        }, save_path)

        all_results[sub] = best_metrics
        print(f"\n  Subject {sub} best (epoch {best_epoch}):")
        print(f"    Cos={best_metrics.get('cos_sim',0):.4f}  "
              f"cT1={best_metrics.get('cls_top1',0):.4f}  "
              f"cT5={best_metrics.get('cls_top5',0):.4f}  "
              f"hT1={best_metrics.get('head_top1',0):.3f}  "
              f"iT1={best_metrics.get('img_top1',0):.4f}  "
              f"iT5={best_metrics.get('img_top5',0):.4f}")

        del model, loss_fn, optimizer, scheduler
        torch.cuda.empty_cache()
        gc.collect()

    # Summary
    print(f"\n{'='*70}")
    print(f"  PER-SUBJECT SUMMARY (v4 — ATM + Classification Loss)")
    print(f"{'='*70}")
    print(f"{'Sub':>4} {'Cos':>7} {'cT1':>7} {'cT5':>7} {'hT1':>7} {'iT1':>7} {'iT5':>7}")
    print("-" * 54)
    cos_all, ct1_all, ct5_all, ht1_all, it1_all, it5_all = [], [], [], [], [], []
    for sub in sorted(all_results.keys()):
        m = all_results[sub]
        cos_all.append(m.get('cos_sim', 0))
        ct1_all.append(m.get('cls_top1', 0))
        ct5_all.append(m.get('cls_top5', 0))
        ht1_all.append(m.get('head_top1', 0))
        it1_all.append(m.get('img_top1', 0))
        it5_all.append(m.get('img_top5', 0))
        print(f"{sub:4d} {m.get('cos_sim',0):7.4f} {m.get('cls_top1',0):7.4f} "
              f"{m.get('cls_top5',0):7.4f} {m.get('head_top1',0):7.4f} "
              f"{m.get('img_top1',0):7.4f} {m.get('img_top5',0):7.4f}")
    print("-" * 54)
    print(f"{'Mean':>4} {np.mean(cos_all):7.4f} {np.mean(ct1_all):7.4f} "
          f"{np.mean(ct5_all):7.4f} {np.mean(ht1_all):7.4f} "
          f"{np.mean(it1_all):7.4f} {np.mean(it5_all):7.4f}")
    print(f"{'='*70}")

    # Save best subject as default
    best_sub = max(all_results, key=lambda s: all_results[s].get('cls_top1', 0))
    best_sub_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{best_sub}_v4.pt")
    default_path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder_v4.pt")
    import shutil
    shutil.copy2(best_sub_path, default_path)
    print(f"\nBest subject: {best_sub} — saved to {default_path}")

    print(f"\n{'='*70}")
    print(f"  COMPARISON — Original ATM (s5):")
    print(f"  Subject 8:  Cos=0.0869  cT1=0.1600  cT5=0.3543  iT1=0.0457  iT5=0.1371")
    print(f"  Mean (16):  Cos=0.0450  cT1=0.0695  cT5=0.1932  iT1=0.0156  iT5=0.0630")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
