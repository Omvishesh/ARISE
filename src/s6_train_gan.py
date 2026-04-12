"""
Phase 6 — DiffAug-GAN Generation (informed by EEG2Image paper)

Architecture adapted from Prajwal Singh et al. (2023):
  Generator: DCGAN-style with spectral norm, conditioned on CLIP embedding + noise
  Discriminator: Spatial conditioning (EEG tiled and concatenated with image)
  Augmentation: DiffAugment (color + translation)
  Loss: Hinge loss + mode seeking regularization

Input:  EEG-ImageNet/images/, checkpoints/clip_image_embeddings.pt
Output: checkpoints/diffaug_gan.pt, generated_images/
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ─── Config ───────────────────────────────────────────────────────────────────

IMAGES_DIR = "EEG-ImageNet/images"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
OUTPUT_DIR = "generated_images"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 128
CLIP_DIM = 512
Z_DIM = 128
G_DIM = 64
D_DIM = 64

BATCH_SIZE = 64   # balance between 32 (T4 memory) and 128 (paper)
EPOCHS = 300
G_LR = 3e-4
D_LR = 3e-4
BETA1 = 0.2       # from EEG2Image paper
BETA2 = 0.5       # from EEG2Image paper
MODE_SEEKING_ALPHA = 1.0


# ─── DiffAugment (color + translation only, per EEG2Image ablation) ──────────

def diff_augment(x, policy="color,translation"):
    for p in policy.split(","):
        x = AUGMENT_FNS[p.strip()](x)
    return x


def rand_brightness(x):
    return x + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5)


def rand_saturation(x):
    x_mean = x.mean(dim=1, keepdim=True)
    return (x - x_mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) * 2) + x_mean


def rand_contrast(x):
    x_mean = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - x_mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) + 0.5) + x_mean


def rand_translation(x, ratio=0.125):
    shift_x = int(x.size(2) * ratio + 0.5)
    shift_y = int(x.size(3) * ratio + 0.5)
    tx = torch.randint(-shift_x, shift_x + 1, size=[x.size(0), 1, 1], device=x.device)
    ty = torch.randint(-shift_y, shift_y + 1, size=[x.size(0), 1, 1], device=x.device)
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), device=x.device),
        torch.arange(x.size(2), device=x.device),
        torch.arange(x.size(3), device=x.device),
        indexing='ij',
    )
    grid_x = torch.clamp(grid_x + tx + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + ty + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    x = x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2).contiguous()
    return x


AUGMENT_FNS = {
    "color": lambda x: rand_contrast(rand_saturation(rand_brightness(x))),
    "translation": rand_translation,
}


# ─── Generator (spectral norm, DCGAN-style) ──────────────────────────────────

class Generator(nn.Module):
    """
    Conditional generator: CLIP embedding (512) + noise (128) → 128x128 RGB.
    Spectral normalization on generator (per EEG2Image paper).
    """

    def __init__(self, clip_dim=CLIP_DIM, z_dim=Z_DIM, g_dim=G_DIM):
        super().__init__()
        self.z_dim = z_dim
        input_dim = clip_dim + z_dim  # 640

        # Project to 4x4 spatial
        self.proj = nn.utils.spectral_norm(
            nn.Linear(input_dim, g_dim * 16 * 4 * 4, bias=False)
        )

        # 4→8→16→32→64→128
        self.main = nn.Sequential(
            # 4x4 → 8x8
            nn.utils.spectral_norm(nn.ConvTranspose2d(g_dim * 16, g_dim * 8, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(g_dim * 8),
            nn.LeakyReLU(0.2, True),

            # 8x8 → 16x16
            nn.utils.spectral_norm(nn.ConvTranspose2d(g_dim * 8, g_dim * 4, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(g_dim * 4),
            nn.LeakyReLU(0.2, True),

            # 16x16 → 32x32
            nn.utils.spectral_norm(nn.ConvTranspose2d(g_dim * 4, g_dim * 2, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(g_dim * 2),
            nn.LeakyReLU(0.2, True),

            # 32x32 → 64x64
            nn.utils.spectral_norm(nn.ConvTranspose2d(g_dim * 2, g_dim, 4, 2, 1, bias=False)),
            nn.BatchNorm2d(g_dim),
            nn.LeakyReLU(0.2, True),

            # 64x64 → 128x128
            nn.utils.spectral_norm(nn.ConvTranspose2d(g_dim, 3, 4, 2, 1, bias=False)),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def forward(self, clip_emb, z=None):
        batch_size = clip_emb.size(0)
        if z is None:
            z = torch.empty(batch_size, self.z_dim, device=clip_emb.device).uniform_(-1, 1)
        x = torch.cat([clip_emb, z], dim=1)
        x = self.proj(x)
        x = x.view(batch_size, -1, 4, 4)
        return self.main(x)


# ─── Discriminator (spatial conditioning, no spectral norm) ───────────────────

class Discriminator(nn.Module):
    """
    Discriminator with spatial conditioning: CLIP embedding is tiled
    and concatenated with the image at the input (per EEG2Image paper).
    """

    def __init__(self, clip_dim=CLIP_DIM, d_dim=D_DIM, image_size=IMAGE_SIZE):
        super().__init__()
        self.image_size = image_size

        # Project CLIP dim to manageable channel count for tiling
        self.cond_proj = nn.Linear(clip_dim, 32, bias=False)

        # Input channels: 3 (RGB) + 32 (condition) = 35
        self.main = nn.Sequential(
            # 128x128 → 64x64
            nn.Conv2d(3 + 32, d_dim, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_dim),
            nn.LeakyReLU(0.2, True),

            # 64x64 → 32x32
            nn.Conv2d(d_dim, d_dim * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_dim * 2),
            nn.LeakyReLU(0.2, True),

            # 32x32 → 16x16
            nn.Conv2d(d_dim * 2, d_dim * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_dim * 4),
            nn.LeakyReLU(0.2, True),

            # 16x16 → 8x8
            nn.Conv2d(d_dim * 4, d_dim * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_dim * 8),
            nn.LeakyReLU(0.2, True),

            # 8x8 → 4x4
            nn.Conv2d(d_dim * 8, d_dim * 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(d_dim * 16),
            nn.LeakyReLU(0.2, True),
        )

        self.fc = nn.Linear(d_dim * 16 * 4 * 4, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def forward(self, img, clip_emb):
        # Spatial conditioning: tile CLIP embedding across image
        cond = self.cond_proj(clip_emb)  # (batch, 32)
        cond = cond.view(cond.size(0), -1, 1, 1)  # (batch, 32, 1, 1)
        cond = cond.expand(-1, -1, self.image_size, self.image_size)  # (batch, 32, 128, 128)
        x = torch.cat([img, cond], dim=1)  # (batch, 35, 128, 128)

        x = self.main(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ─── Dataset ──────────────────────────────────────────────────────────────────

class ImageCLIPDataset(Dataset):
    def __init__(self, images_dir, clip_embeddings, image_size=IMAGE_SIZE):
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
                self.samples.append((path, emb))

        print(f"  GAN dataset: {len(self.samples)} image-embedding pairs")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, clip_emb = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
            img = self.transform(img)
        except Exception:
            img = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
        return img, clip_emb


# ─── Loss Functions ───────────────────────────────────────────────────────────

def hinge_d_loss(d_real, d_fake):
    return (F.relu(1 - d_real) + F.relu(1 + d_fake)).mean()


def hinge_g_loss(d_fake):
    return -d_fake.mean()


def mode_seeking_loss(img1, img2, z1, z2):
    """Penalize the generator for producing similar images from different noise."""
    img_dist = (img1 - img2).abs().mean()
    z_dist = (z1 - z2).abs().mean()
    return 1.0 / (img_dist / (z_dist + 1e-5) + 1e-5)


# ─── Training ─────────────────────────────────────────────────────────────────

def save_grid(images, path, nrow=4):
    """Save a grid of images."""
    from torchvision.utils import save_image
    save_image(images, path, nrow=nrow, normalize=True, value_range=(-1, 1))


def main():
    print(f"Device: {DEVICE}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load CLIP embeddings
    print("Loading CLIP embeddings...")
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    print(f"  {len(clip_embeddings)} embeddings")

    # Dataset
    dataset = ImageCLIPDataset(IMAGES_DIR, clip_embeddings)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    del clip_embeddings

    # Models
    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)

    g_params = sum(p.numel() for p in G.parameters())
    d_params = sum(p.numel() for p in D.parameters())
    print(f"  Generator:     {g_params:,} params")
    print(f"  Discriminator: {d_params:,} params")

    opt_G = torch.optim.Adam(G.parameters(), lr=G_LR, betas=(BETA1, BETA2))
    opt_D = torch.optim.Adam(D.parameters(), lr=D_LR, betas=(BETA1, BETA2))

    # Fixed visualization inputs
    vis_indices = random.sample(range(len(dataset)), min(8, len(dataset)))
    vis_clips = torch.stack([dataset.samples[i][1] for i in vis_indices]).to(DEVICE)
    vis_z = torch.empty(len(vis_indices), Z_DIM, device=DEVICE).uniform_(-1, 1)

    # Save reference images
    vis_dir = os.path.join(OUTPUT_DIR, "reference")
    os.makedirs(vis_dir, exist_ok=True)
    ref_imgs = []
    for i, idx in enumerate(vis_indices):
        path = dataset.samples[idx][0]
        img = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        img.save(os.path.join(vis_dir, f"ref_{i:02d}.png"))
        ref_imgs.append(transforms.ToTensor()(img) * 2 - 1)  # to [-1,1]
    ref_grid = torch.stack(ref_imgs)
    save_grid(ref_grid, os.path.join(vis_dir, "reference_grid.png"), nrow=4)

    # Training
    print(f"\nTraining for {EPOCHS} epochs ({len(loader)} batches/epoch)...")
    print(f"{'Ep':>4} {'D_loss':>8} {'G_loss':>8} {'Mode':>8} {'D_r':>7} {'D_f':>7}")
    print("-" * 48)

    for epoch in range(1, EPOCHS + 1):
        G.train()
        D.train()
        ep_d, ep_g, ep_mode, ep_dr, ep_df = 0, 0, 0, 0, 0
        n_batches = 0

        for real_imgs, clip_embs in loader:
            real_imgs = real_imgs.to(DEVICE)
            clip_embs = clip_embs.to(DEVICE)
            bs = real_imgs.size(0)

            # ── Discriminator step ──
            opt_D.zero_grad()

            # Real
            real_aug = diff_augment(real_imgs)
            d_real = D(real_aug, clip_embs)

            # Fake
            z1 = torch.empty(bs, Z_DIM, device=DEVICE).uniform_(-1, 1)
            with torch.no_grad():
                fake_imgs = G(clip_embs, z1)
            fake_aug = diff_augment(fake_imgs)
            d_fake = D(fake_aug, clip_embs)

            d_loss = hinge_d_loss(d_real, d_fake)
            d_loss.backward()
            opt_D.step()

            # ── Generator step (with mode seeking) ──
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

        # Save visualization every 10 epochs
        if epoch % 10 == 0:
            G.eval()
            with torch.no_grad():
                vis_imgs = G(vis_clips, vis_z)
            save_grid(vis_imgs, os.path.join(OUTPUT_DIR, f"epoch_{epoch:04d}.png"), nrow=4)

        # Save checkpoint every 50 epochs
        if epoch % 50 == 0:
            ckpt = {
                "generator_state_dict": G.state_dict(),
                "discriminator_state_dict": D.state_dict(),
                "epoch": epoch,
                "config": {
                    "g_dim": G_DIM, "d_dim": D_DIM, "z_dim": Z_DIM,
                    "clip_dim": CLIP_DIM, "image_size": IMAGE_SIZE,
                },
            }
            torch.save(ckpt, os.path.join(CHECKPOINT_DIR, f"diffaug_gan_ep{epoch}.pt"))
            print(f"  Checkpoint: epoch {epoch}")

    # Save final model
    save_path = os.path.join(CHECKPOINT_DIR, "diffaug_gan.pt")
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

    # ── Generate from EEG ──
    print("\nGenerating images from EEG encoder...")
    generate_from_eeg(G)


def generate_from_eeg(G):
    """Generate images from actual EEG trials using the Phase 5 encoder."""
    from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg

    # Load encoder
    ckpt = torch.load(
        os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt"),
        map_location=DEVICE, weights_only=False,
    )
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()
    G.eval()

    # Load sample EEG trials — match the subject the encoder was trained on
    target_subject = ckpt.get("subject_id", 0)
    print(f"  Loading EEG trials for subject {target_subject}...")
    import glob as globmod
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))
    sample_trials = []
    for pth_file in pth_files:
        if len(sample_trials) >= 20:
            break
        data = torch.load(pth_file, map_location="cpu", weights_only=False)
        for t in data["dataset"]:
            if int(t["subject"]) == target_subject:
                sample_trials.append({
                    "eeg_data": t["eeg_data"].clone(),
                    "subject": t["subject"],
                    "image": t["image"],
                    "label": t["label"],
                })
                if len(sample_trials) >= 20:
                    break
        del data
    import gc; gc.collect()
    print(f"  Got {len(sample_trials)} trials for subject {target_subject}")

    eeg_dir = os.path.join(OUTPUT_DIR, "from_eeg")
    os.makedirs(eeg_dir, exist_ok=True)

    with torch.no_grad():
        for i, trial in enumerate(sample_trials):
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)  # (62, 501)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)  # (1, 62, 126)
            subj = torch.tensor([int(trial["subject"])], device=DEVICE)
            image_name = trial["image"]
            synset = trial["label"]

            clip_emb = encoder(eeg, subj)
            clip_emb = F.normalize(clip_emb, dim=-1)

            # Generate 3 variations
            for j in range(3):
                z = torch.empty(1, Z_DIM, device=DEVICE).uniform_(-1, 1)
                img = G(clip_emb, z)
                img = (img.clamp(-1, 1) + 1) / 2
                img_pil = transforms.ToPILImage()(img[0].cpu())
                img_pil.save(os.path.join(eeg_dir, f"t{i:03d}_{synset}_v{j}.png"))

    del sample_trials
    print(f"  EEG-generated images saved to {eeg_dir}/")


if __name__ == "__main__":
    main()
