"""
Phase 6b — Fine-tune GAN on encoder-predicted CLIP embeddings

The original GAN (Phase 6) was trained on real CLIP embeddings from images.
At inference, it receives noisy/predicted CLIP embeddings from the EEG encoder.
This script fine-tunes the GAN to handle predicted embeddings by training on
a mix of real and encoder-predicted CLIP vectors.

Strategy:
  - Load pretrained GAN from Phase 6
  - Load best EEG encoder (Subject 8) from Phase 5
  - For each batch: mix real CLIP embeddings with encoder-predicted ones
  - This teaches the GAN to generate from the encoder's output distribution

Input:  checkpoints/diffaug_gan.pt, checkpoints/eeg_clip_encoder.pt
Output: checkpoints/diffaug_gan_eeg.pt, generated_images/from_eeg_v2/
"""

import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

IMAGES_DIR = "EEG-ImageNet/images"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
OUTPUT_DIR = "generated_images/from_eeg_v2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 128
CLIP_DIM = 512
Z_DIM = 128
G_DIM = 64
D_DIM = 64

BATCH_SIZE = 64
EPOCHS = 200          # fine-tuning epochs
G_LR = 1e-4           # lower LR for fine-tuning
D_LR = 1e-4
BETA1 = 0.2
BETA2 = 0.5
MODE_SEEKING_ALPHA = 1.0
EEG_MIX_RATIO = 0.5   # fraction of batch that uses predicted CLIP embeddings

# Import GAN components from s6
from s6_train_gan import (
    Generator, Discriminator, diff_augment,
    hinge_d_loss, hinge_g_loss, mode_seeking_loss, save_grid,
)


# ─── Dataset with paired real + predicted CLIP ───────────────────────────────

class ImageCLIPPairedDataset(Dataset):
    """
    Returns (image, real_clip, predicted_clip) triplets.
    The predicted CLIP comes from running EEG trials through the encoder.
    For images without EEG predictions, predicted_clip = real_clip (fallback).
    """
    def __init__(self, images_dir, clip_embeddings, predicted_clips, image_size=IMAGE_SIZE):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        for fname, emb in clip_embeddings.items():
            synset = fname.split("_")[0]
            path = os.path.join(images_dir, synset, fname)
            if os.path.exists(path):
                pred = predicted_clips.get(fname, emb)  # fallback to real
                self.samples.append((path, emb, pred))

        print(f"  Dataset: {len(self.samples)} images")
        n_with_pred = sum(1 for s in self.samples if not torch.equal(s[1], s[2]))
        print(f"  With EEG predictions: {n_with_pred}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, real_clip, pred_clip = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
            img = self.transform(img)
        except Exception:
            img = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
        return img, real_clip, pred_clip


def build_predicted_clips(encoder, encoder_ckpt, clip_embeddings):
    """
    Run EEG trials through the encoder to get predicted CLIP embeddings.
    Returns dict: image_name → predicted_clip_embedding.
    """
    from s5_train_clip_alignment import preprocess_eeg

    target_subject = encoder_ckpt.get("subject_id", 0)
    print(f"  Building predicted CLIP embeddings for subject {target_subject}...")

    import glob as globmod
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))

    predicted = {}
    encoder.eval()

    for pth_file in pth_files:
        print(f"    Processing {os.path.basename(pth_file)}...")
        data = torch.load(pth_file, map_location="cpu", weights_only=False)

        # Process in small batches to avoid OOM
        batch_eeg = []
        batch_names = []

        for t in data["dataset"]:
            if int(t["subject"]) != target_subject:
                continue
            image_name = t["image"]
            if image_name not in clip_embeddings:
                continue

            eeg_raw = t["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw)  # (62, 126) tensor
            batch_eeg.append(eeg)
            batch_names.append(image_name)

            if len(batch_eeg) >= 64:
                with torch.no_grad():
                    eeg_batch = torch.stack(batch_eeg).to(DEVICE)
                    pred = encoder(eeg_batch)
                    pred = F.normalize(pred, dim=-1).cpu()
                    for name, p in zip(batch_names, pred):
                        predicted[name] = p
                batch_eeg = []
                batch_names = []

        # Process remaining
        if batch_eeg:
            with torch.no_grad():
                eeg_batch = torch.stack(batch_eeg).to(DEVICE)
                pred = encoder(eeg_batch)
                pred = F.normalize(pred, dim=-1).cpu()
                for name, p in zip(batch_names, pred):
                    predicted[name] = p

        del data
        import gc; gc.collect()

    print(f"  Got {len(predicted)} predicted embeddings")
    return predicted


def main():
    print(f"Device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load EEG encoder
    print("Loading EEG encoder...")
    from s5_train_clip_alignment import EEGCLIPEncoder
    enc_ckpt = torch.load(
        os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt"),
        map_location=DEVICE, weights_only=False,
    )
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(enc_ckpt["model_state_dict"])
    encoder.eval()
    print(f"  Subject: {enc_ckpt.get('subject_id', '?')}")

    # Load CLIP embeddings
    print("Loading CLIP embeddings...")
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    print(f"  {len(clip_embeddings)} embeddings")

    # Build predicted CLIP embeddings from EEG
    predicted_clips = build_predicted_clips(encoder, enc_ckpt, clip_embeddings)

    # Free encoder from GPU
    del encoder
    torch.cuda.empty_cache()

    # Dataset
    dataset = ImageCLIPPairedDataset(IMAGES_DIR, clip_embeddings, predicted_clips)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    del clip_embeddings, predicted_clips

    # Load pretrained GAN
    print("\nLoading pretrained GAN...")
    gan_ckpt = torch.load(
        os.path.join(CHECKPOINT_DIR, "diffaug_gan.pt"),
        map_location=DEVICE, weights_only=False,
    )
    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)
    G.load_state_dict(gan_ckpt["generator_state_dict"])
    D.load_state_dict(gan_ckpt["discriminator_state_dict"])
    del gan_ckpt
    print("  Loaded pretrained weights")

    g_params = sum(p.numel() for p in G.parameters())
    d_params = sum(p.numel() for p in D.parameters())
    print(f"  Generator:     {g_params:,} params")
    print(f"  Discriminator: {d_params:,} params")

    opt_G = torch.optim.Adam(G.parameters(), lr=G_LR, betas=(BETA1, BETA2))
    opt_D = torch.optim.Adam(D.parameters(), lr=D_LR, betas=(BETA1, BETA2))

    # Fixed visualization inputs (use predicted CLIP for some)
    vis_indices = random.sample(range(len(dataset)), min(8, len(dataset)))
    vis_clips_real = torch.stack([dataset.samples[i][1] for i in vis_indices]).to(DEVICE)
    vis_clips_pred = torch.stack([dataset.samples[i][2] for i in vis_indices]).to(DEVICE)
    vis_z = torch.empty(len(vis_indices), Z_DIM, device=DEVICE).uniform_(-1, 1)

    # Save reference images
    ref_dir = os.path.join(OUTPUT_DIR, "reference")
    os.makedirs(ref_dir, exist_ok=True)
    ref_imgs = []
    for i, idx in enumerate(vis_indices):
        path = dataset.samples[idx][0]
        img = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        img.save(os.path.join(ref_dir, f"ref_{i:02d}.png"))
        ref_imgs.append(transforms.ToTensor()(img) * 2 - 1)
    ref_grid = torch.stack(ref_imgs)
    save_grid(ref_grid, os.path.join(ref_dir, "reference_grid.png"), nrow=4)

    # Training
    print(f"\nFine-tuning for {EPOCHS} epochs (mix ratio: {EEG_MIX_RATIO:.0%} predicted)...")
    print(f"{'Ep':>4} {'D_loss':>8} {'G_loss':>8} {'Mode':>8} {'D_r':>7} {'D_f':>7}")
    print("-" * 48)

    for epoch in range(1, EPOCHS + 1):
        G.train()
        D.train()
        ep_d, ep_g, ep_mode, ep_dr, ep_df = 0, 0, 0, 0, 0
        n_batches = 0

        for real_imgs, real_clips, pred_clips in loader:
            real_imgs = real_imgs.to(DEVICE)
            real_clips = real_clips.to(DEVICE)
            pred_clips = pred_clips.to(DEVICE)
            bs = real_imgs.size(0)

            # Mix real and predicted CLIP embeddings
            # Random per-sample mask: each sample independently uses real or predicted
            use_pred = torch.rand(bs, 1, device=DEVICE) < EEG_MIX_RATIO
            clip_embs = torch.where(use_pred, pred_clips, real_clips)

            # ── Discriminator step ──
            opt_D.zero_grad()

            real_aug = diff_augment(real_imgs)
            d_real = D(real_aug, clip_embs)

            z1 = torch.empty(bs, Z_DIM, device=DEVICE).uniform_(-1, 1)
            with torch.no_grad():
                fake_imgs = G(clip_embs, z1)
            fake_aug = diff_augment(fake_imgs)
            d_fake = D(fake_aug, clip_embs)

            d_loss = hinge_d_loss(d_real, d_fake)
            d_loss.backward()
            opt_D.step()

            # ── Generator step ──
            opt_G.zero_grad()

            z1 = torch.empty(bs, Z_DIM, device=DEVICE).uniform_(-1, 1)
            z2 = torch.empty(bs, Z_DIM, device=DEVICE).uniform_(-1, 1)

            fake1 = G(clip_embs, z1)
            fake2 = G(clip_embs, z2)

            fake1_aug = diff_augment(fake1)
            fake2_aug = diff_augment(fake2)

            g_loss1 = hinge_g_loss(D(fake1_aug, clip_embs))
            g_loss2 = hinge_g_loss(D(fake2_aug, clip_embs))
            ms_loss = mode_seeking_loss(fake1, fake2, z1, z2)

            g_loss = g_loss1 + g_loss2 + MODE_SEEKING_ALPHA * ms_loss
            g_loss.backward()
            opt_G.step()

            ep_d += d_loss.item()
            ep_g += (g_loss1.item() + g_loss2.item())
            ep_mode += ms_loss.item()
            ep_dr += d_real.mean().item()
            ep_df += d_fake.mean().item()
            n_batches += 1

        # Log
        if epoch % 5 == 0 or epoch <= 10:
            print(
                f"{epoch:4d} {ep_d/n_batches:8.4f} {ep_g/n_batches:8.4f} "
                f"{ep_mode/n_batches:8.4f} {ep_dr/n_batches:7.3f} {ep_df/n_batches:7.3f}"
            )

        # Save visualizations every 10 epochs — both from real and predicted CLIP
        if epoch % 10 == 0:
            G.eval()
            with torch.no_grad():
                vis_real = G(vis_clips_real, vis_z)
                vis_pred = G(vis_clips_pred, vis_z)
            save_grid(vis_real, os.path.join(OUTPUT_DIR, f"epoch_{epoch:04d}_real.png"), nrow=4)
            save_grid(vis_pred, os.path.join(OUTPUT_DIR, f"epoch_{epoch:04d}_pred.png"), nrow=4)

    # Save final model
    save_path = os.path.join(CHECKPOINT_DIR, "diffaug_gan_eeg.pt")
    torch.save({
        "generator_state_dict": G.state_dict(),
        "discriminator_state_dict": D.state_dict(),
        "epoch": EPOCHS,
        "config": {
            "g_dim": G_DIM, "d_dim": D_DIM, "z_dim": Z_DIM,
            "clip_dim": CLIP_DIM, "image_size": IMAGE_SIZE,
        },
    }, save_path)
    print(f"\nFinal model saved: {save_path}")

    # ── Generate from EEG with the fine-tuned GAN ──
    print("\nGenerating images from EEG with fine-tuned GAN...")
    from s6_train_gan import generate_from_eeg as gen_eeg

    # Temporarily patch OUTPUT_DIR for generate_from_eeg
    import s6_train_gan
    old_output_dir = s6_train_gan.OUTPUT_DIR
    s6_train_gan.OUTPUT_DIR = OUTPUT_DIR
    gen_eeg(G)
    s6_train_gan.OUTPUT_DIR = old_output_dir

    print("Done!")


if __name__ == "__main__":
    main()
