"""
Phase 5e — Embedding Refinement Network for EEG-to-CLIP Denoising

Instead of full DDPM (start from pure noise → fails with weak conditioning),
this uses a refinement approach inspired by SDEdit:

  1. Start from the EEG encoder embedding (already ~0.142 cosine sim, refinement-net baseline, all trials)
  2. Add a small amount of noise (controlled by noise_level)
  3. Train the network to predict the CLEAN CLIP embedding directly (not noise)
  4. At inference: blend original EEG embedding with refined prediction

This is equivalent to learning a residual correction:
  refined = model(eeg_embed) ≈ clip_target

Pipeline:
  EEG → frozen encoder → 512D → Refinement Net → cleaner 512D

Input:  checkpoints/eeg_clip_encoder_sub{N}.pt (frozen original encoders)
        EEG-ImageNet/dataset/*.pth, checkpoints/clip_image_embeddings.pt
Output: checkpoints/diffusion_prior_sub{N}.pt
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

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIP_DIM = 512
EEG_CHANNELS = 62
EEG_SAMPLES = 126

# Network config
HIDDEN_DIM = 1024
NUM_LAYERS = 6
DROPOUT = 0.1

# Training config
BATCH_SIZE = 256
EPOCHS = 300
LR = 1e-4
WEIGHT_DECAY = 0.01
PATIENCE = 40
WARMUP_EPOCHS = 10
EVAL_EVERY = 2

# Refinement config
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]  # train with multiple noise levels for robustness
LAMBDA_MSE = 1.0          # MSE loss weight (direct regression)
LAMBDA_COS = 0.5          # Cosine similarity loss weight
LAMBDA_CONTRASTIVE = 0.3  # Contrastive loss weight (push apart different classes)

# Subject config
SUBJECTS_TO_TRAIN = list(range(16))

SEED = 42


# ─── Refinement Network ───────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """Residual block with layer norm."""
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        h = F.gelu(h)
        h = self.linear1(h)
        h = self.norm2(h)
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.linear2(h)
        return x + h


class EmbeddingRefinementNet(nn.Module):
    """
    Learns to refine noisy EEG encoder embeddings toward clean CLIP embeddings.

    Input: EEG encoder embedding (512D) — possibly with added noise
    Output: refined embedding (512D) — closer to true CLIP embedding

    Architecture: input projection → N residual blocks → output projection
    The residual structure naturally learns a correction: output ≈ input + delta
    """
    def __init__(self, embed_dim=512, hidden_dim=1024, num_layers=6, dropout=0.1):
        super().__init__()

        # Input: concat [eeg_embed, noise_level_embed] → hidden
        self.noise_embed = nn.Embedding(len(NOISE_LEVELS) + 1, 64)
        self.input_proj = nn.Linear(embed_dim + 64, hidden_dim)

        # Residual blocks
        self.blocks = nn.ModuleList([
            ResBlock(hidden_dim, dropout) for _ in range(num_layers)
        ])

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, embed_dim)

        # Skip connection weight (learnable blend between input and refined)
        self.skip_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, eeg_embed, noise_level_idx=None):
        """
        Args:
            eeg_embed: (batch, 512) — EEG encoder output (possibly noised)
            noise_level_idx: (batch,) — index into NOISE_LEVELS, or None for clean
        Returns:
            refined: (batch, 512) — refined embedding
        """
        if noise_level_idx is None:
            noise_level_idx = torch.zeros(eeg_embed.size(0), dtype=torch.long,
                                          device=eeg_embed.device)

        n_emb = self.noise_embed(noise_level_idx)  # (batch, 64)
        h = torch.cat([eeg_embed, n_emb], dim=-1)  # (batch, 512+64)
        h = self.input_proj(h)                       # (batch, hidden)

        for block in self.blocks:
            h = block(h)

        h = self.output_norm(h)
        h = F.gelu(h)
        refined = self.output_proj(h)                # (batch, 512)

        # Learnable skip connection: blend input with refined
        alpha = torch.sigmoid(self.skip_alpha)
        out = alpha * F.normalize(refined, dim=-1) + (1 - alpha) * F.normalize(eeg_embed, dim=-1)
        return F.normalize(out, dim=-1)


# ─── Dataset ──────────────────────────────────────────────────────────────────

class RefinementDataset(Dataset):
    """Pre-computed (EEG embedding, CLIP target) pairs."""
    def __init__(self, eeg_embeddings, clip_targets, labels=None):
        self.eeg_embeddings = eeg_embeddings
        self.clip_targets = clip_targets
        self.labels = labels

    def __len__(self):
        return len(self.eeg_embeddings)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.eeg_embeddings[idx], self.clip_targets[idx], self.labels[idx]
        return self.eeg_embeddings[idx], self.clip_targets[idx], -1


# ─── Pre-compute encoder embeddings ───────────────────────────────────────────

def precompute_embeddings(encoder, subject_id, clip_embeddings, synset_to_idx):
    """Run frozen encoder over all trials for a subject."""
    from s5_train_clip_alignment import preprocess_eeg

    pth_files = sorted([
        os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR)
        if f.endswith(".pth")
    ])

    all_eeg_embeds = []
    all_clip_targets = []
    all_labels = []

    encoder.eval()
    with torch.no_grad():
        for pth_file in pth_files:
            print(f"    Encoding {os.path.basename(pth_file)}...")
            data = torch.load(pth_file, map_location="cpu", weights_only=False)
            trials = data["dataset"]

            # Process in mini-batches for efficiency
            batch_raw = []
            batch_img = []
            batch_label = []

            for trial in trials:
                if int(trial["subject"]) != subject_id:
                    continue
                img_name = trial["image"]
                if img_name not in clip_embeddings:
                    continue

                raw = trial["eeg_data"].numpy().astype(np.float32)
                eeg = preprocess_eeg(raw)  # (62, 125)
                batch_raw.append(eeg)
                batch_img.append(img_name)
                batch_label.append(synset_to_idx.get(trial["label"], 0))

                if len(batch_raw) >= 128:
                    eeg_batch = torch.stack(batch_raw).to(DEVICE)
                    preds = encoder(eeg_batch)
                    preds = F.normalize(preds, dim=-1).cpu()
                    all_eeg_embeds.append(preds)

                    clips = torch.stack([clip_embeddings[img] for img in batch_img])
                    clips = F.normalize(clips, dim=-1)
                    all_clip_targets.append(clips)
                    all_labels.extend(batch_label)

                    batch_raw, batch_img, batch_label = [], [], []

            # Remaining
            if batch_raw:
                eeg_batch = torch.stack(batch_raw).to(DEVICE)
                preds = encoder(eeg_batch)
                preds = F.normalize(preds, dim=-1).cpu()
                all_eeg_embeds.append(preds)

                clips = torch.stack([clip_embeddings[img] for img in batch_img])
                clips = F.normalize(clips, dim=-1)
                all_clip_targets.append(clips)
                all_labels.extend(batch_label)

            del data, trials
            gc.collect()

    eeg_embeds = torch.cat(all_eeg_embeds, dim=0)
    clip_targets = torch.cat(all_clip_targets, dim=0)
    labels = torch.tensor(all_labels, dtype=torch.long)
    return eeg_embeds, clip_targets, labels


# ─── Contrastive Loss ─────────────────────────────────────────────────────────

class SoftContrastiveLoss(nn.Module):
    """InfoNCE-style loss on refined embeddings vs CLIP targets."""
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, refined, targets):
        # refined: (batch, 512), targets: (batch, 512) — both L2-normalized
        logits = torch.mm(refined, targets.t()) / self.temperature  # (batch, batch)
        labels = torch.arange(len(refined), device=refined.device)
        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.t(), labels)
        return (loss_i + loss_t) / 2


# ─── Training ─────────────────────────────────────────────────────────────────

def train_refinement(subject_id):
    """Train embedding refinement network for one subject."""
    print(f"\n{'='*70}")
    print(f"  EMBEDDING REFINEMENT — Subject {subject_id}")
    print(f"{'='*70}")

    # Load frozen EEG encoder
    print("\n  Loading frozen EEG encoder...")
    encoder_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{subject_id}.pt")
    if not os.path.exists(encoder_path):
        encoder_path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
    ckpt = torch.load(encoder_path, map_location="cpu", weights_only=False)

    from s5_train_clip_alignment import EEGCLIPEncoder
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    print(f"  Loaded: {os.path.basename(encoder_path)}")

    # Load CLIP embeddings
    print("  Loading CLIP image embeddings...")
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)

    # Build synset index
    synsets = set()
    pth_files = sorted([
        os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR)
        if f.endswith(".pth")
    ])
    tmp = torch.load(pth_files[0], map_location="cpu", weights_only=False)
    for t in tmp["dataset"][:1000]:
        synsets.add(t["label"])
    del tmp
    gc.collect()
    synset_to_idx = {s: i for i, s in enumerate(sorted(synsets))}

    # Pre-compute embeddings
    print(f"  Pre-computing encoder embeddings for subject {subject_id}...")
    eeg_embeds, clip_targets, labels = precompute_embeddings(
        encoder, subject_id, clip_embeddings, synset_to_idx)
    print(f"  Got {len(eeg_embeds)} embedding pairs")

    # Free encoder and CLIP data
    del encoder, ckpt, clip_embeddings
    torch.cuda.empty_cache()
    gc.collect()

    # Baseline metrics
    baseline_cos = F.cosine_similarity(eeg_embeds, clip_targets, dim=-1).mean().item()
    baseline_mse = F.mse_loss(eeg_embeds, clip_targets).item()
    print(f"  Baseline cosine similarity: {baseline_cos:.4f}")
    print(f"  Baseline MSE: {baseline_mse:.4f}")

    # Train/val split (90/10)
    n = len(eeg_embeds)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(n)
    n_val = max(1, n // 10)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_dataset = RefinementDataset(eeg_embeds[train_idx], clip_targets[train_idx], labels[train_idx])
    val_dataset = RefinementDataset(eeg_embeds[val_idx], clip_targets[val_idx], labels[val_idx])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=2, pin_memory=True)
    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Initialize model
    model = EmbeddingRefinementNet(
        embed_dim=CLIP_DIM, hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS, dropout=DROPOUT
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Refinement network: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    contrastive_loss_fn = SoftContrastiveLoss(temperature=0.07)

    # Cosine annealing with warmup
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return epoch / max(1, WARMUP_EPOCHS)
        progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    best_val_cos = baseline_cos
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        train_cos_sims = []

        for eeg_emb, clip_target, lbl in train_loader:
            eeg_emb = eeg_emb.to(DEVICE)
            clip_target = clip_target.to(DEVICE)

            # Randomly select a noise level for this batch
            noise_idx = torch.randint(0, len(NOISE_LEVELS), (eeg_emb.size(0),), device=DEVICE)
            noise_scales = torch.tensor(NOISE_LEVELS, device=DEVICE)[noise_idx].unsqueeze(-1)

            # Add noise to input embeddings
            noise = torch.randn_like(eeg_emb) * noise_scales
            noisy_input = F.normalize(eeg_emb + noise, dim=-1)

            # Forward
            refined = model(noisy_input, noise_idx)

            # Losses
            loss_mse = F.mse_loss(refined, clip_target)
            loss_cos = 1.0 - F.cosine_similarity(refined, clip_target, dim=-1).mean()
            loss_contrastive = contrastive_loss_fn(refined, clip_target)

            loss = (LAMBDA_MSE * loss_mse +
                    LAMBDA_COS * loss_cos +
                    LAMBDA_CONTRASTIVE * loss_contrastive)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append(loss.item())
            with torch.no_grad():
                cos = F.cosine_similarity(refined, clip_target, dim=-1).mean().item()
                train_cos_sims.append(cos)

        scheduler.step()
        mean_train_loss = np.mean(train_losses)
        mean_train_cos = np.mean(train_cos_sims)

        # Evaluation
        if epoch % EVAL_EVERY == 0 or epoch == 1:
            model.eval()
            val_cos_sims = []
            val_losses = []

            with torch.no_grad():
                for eeg_emb, clip_target, lbl in val_loader:
                    eeg_emb = eeg_emb.to(DEVICE)
                    clip_target = clip_target.to(DEVICE)

                    # Evaluate with no added noise (clean input)
                    noise_idx = torch.zeros(eeg_emb.size(0), dtype=torch.long, device=DEVICE)
                    refined = model(eeg_emb, noise_idx)

                    cos = F.cosine_similarity(refined, clip_target, dim=-1).mean().item()
                    val_cos_sims.append(cos)

                    loss_mse = F.mse_loss(refined, clip_target)
                    val_losses.append(loss_mse.item())

            mean_val_cos = np.mean(val_cos_sims)
            mean_val_loss = np.mean(val_losses)

            improved = ""
            if mean_val_cos > best_val_cos:
                best_val_cos = mean_val_cos
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                improved = " *BEST*"
            else:
                patience_counter += 1

            alpha = torch.sigmoid(model.skip_alpha).item()
            print(f"  Epoch {epoch:3d}/{EPOCHS} | "
                  f"loss={mean_train_loss:.4f} | "
                  f"train_cos={mean_train_cos:.4f} | "
                  f"val_cos={mean_val_cos:.4f} (baseline={baseline_cos:.4f}) | "
                  f"alpha={alpha:.3f} | "
                  f"lr={scheduler.get_last_lr()[0]:.6f}{improved}")

            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (patience={PATIENCE})")
                break
        else:
            print(f"  Epoch {epoch:3d}/{EPOCHS} | loss={mean_train_loss:.4f} | "
                  f"train_cos={mean_train_cos:.4f} | lr={scheduler.get_last_lr()[0]:.6f}")

    # Save checkpoint
    save_path = os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{subject_id}.pt")
    torch.save({
        "model_state_dict": best_state or model.state_dict(),
        "subject_id": subject_id,
        "baseline_cos": baseline_cos,
        "best_val_cos": best_val_cos,
        "config": {
            "clip_dim": CLIP_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "noise_levels": NOISE_LEVELS,
        },
    }, save_path)
    print(f"\n  Saved: {save_path}")
    print(f"  Baseline cosine sim: {baseline_cos:.4f}")
    print(f"  Best refined cosine sim: {best_val_cos:.4f}")
    if baseline_cos > 0:
        improvement = (best_val_cos - baseline_cos) / baseline_cos * 100
        print(f"  Improvement: {improvement:+.1f}%")

    return {
        "subject": subject_id,
        "baseline_cos": baseline_cos,
        "best_cos": best_val_cos,
    }


# ─── Inference Helper ──────────────────────────────────────────────────────────

def load_refinement_net(subject_id, device="cpu"):
    """Load trained refinement network for inference."""
    path = os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{subject_id}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = EmbeddingRefinementNet(
        embed_dim=cfg["clip_dim"], hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"], dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def refine_embedding(model, eeg_embedding):
    """
    Refine an EEG encoder embedding.

    Args:
        model: trained EmbeddingRefinementNet
        eeg_embedding: (batch, 512) or (512,) — raw encoder output
    Returns:
        refined embedding (batch, 512)
    """
    if eeg_embedding.dim() == 1:
        eeg_embedding = eeg_embedding.unsqueeze(0)
    eeg_embedding = F.normalize(eeg_embedding, dim=-1)
    noise_idx = torch.zeros(eeg_embedding.size(0), dtype=torch.long,
                            device=eeg_embedding.device)
    with torch.no_grad():
        return model(eeg_embedding, noise_idx)


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"{'='*70}")
    print(f"  EMBEDDING REFINEMENT TRAINING")
    print(f"  Refines EEG encoder embeddings → cleaner CLIP embeddings")
    print(f"  Approach: residual correction with multi-noise robustness")
    print(f"  Device: {DEVICE}")
    print(f"  Hidden dim: {HIDDEN_DIM}, Layers: {NUM_LAYERS}")
    print(f"  Noise levels: {NOISE_LEVELS}")
    print(f"  Loss: {LAMBDA_MSE}*MSE + {LAMBDA_COS}*Cosine + {LAMBDA_CONTRASTIVE}*Contrastive")
    print(f"  Training: {EPOCHS} epochs, batch={BATCH_SIZE}, lr={LR}")
    print(f"{'='*70}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    all_results = {}
    for sub in SUBJECTS_TO_TRAIN:
        result = train_refinement(sub)
        all_results[sub] = result
        torch.cuda.empty_cache()
        gc.collect()

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY — Embedding Refinement Results")
    print(f"{'='*70}")
    print(f"  {'Sub':>4} {'Baseline Cos':>14} {'Refined Cos':>14} {'Improvement':>12}")
    print(f"  {'-'*48}")
    for sub in sorted(all_results.keys()):
        r = all_results[sub]
        if r["baseline_cos"] > 0:
            imp = (r["best_cos"] - r["baseline_cos"]) / r["baseline_cos"] * 100
        else:
            imp = 0
        print(f"  {sub:4d} {r['baseline_cos']:14.4f} {r['best_cos']:14.4f} {imp:+11.1f}%")

    with open("diffusion_prior_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to diffusion_prior_results.json")


if __name__ == "__main__":
    main()
