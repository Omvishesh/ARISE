"""
Approach 1 — Continuous CLIP Embeddings via IP-Adapter

Instead of discretizing EEG embeddings to class labels, we:
1. Compute ViT-H/14 (1024-dim) embeddings for ImageNet images
2. Train a projection MLP: ViT-B/32 512-dim → ViT-H/14 1024-dim
3. At inference: EEG → encoder → 512-dim → projection → 1024-dim → IP-Adapter → SD

Input:  checkpoints/eeg_clip_encoder.pt, EEG-ImageNet/images/
Output: generated_images/sd_approach1_ipadapter/
"""

import os
import sys
import gc
import json
import glob as globmod
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "generated_images/sd_approach1_ipadapter"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
NUM_VARIATIONS = 3
NUM_TRIALS_PER_CLASS = 2
IMAGE_SIZE = 512

PROJECTION_EPOCHS = 200
PROJECTION_LR = 1e-3
PROJECTION_BATCH = 256


# ─── Step 1: Compute paired CLIP embeddings ──────────────────────────────────

def compute_paired_embeddings():
    """Compute ViT-B/32 (512) and ViT-H/14 (1024) embeddings for all images."""
    cache_path = os.path.join(CHECKPOINT_DIR, "paired_clip_embeddings.pt")
    if os.path.exists(cache_path):
        print("  Loading cached paired embeddings...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    import open_clip
    from torchvision import transforms

    # Collect all image paths
    image_dir = "EEG-ImageNet/images"
    synsets = sorted([d for d in os.listdir(image_dir)
                      if os.path.isdir(os.path.join(image_dir, d))])
    image_paths = []
    for syn in synsets:
        imgs = sorted(globmod.glob(os.path.join(image_dir, syn, "*.JPEG")))
        image_paths.extend(imgs)
    print(f"  Found {len(image_paths)} images across {len(synsets)} synsets")

    # ViT-B/32 embeddings
    print("  Computing ViT-B/32 (512-dim) embeddings...")
    model_b, _, preprocess_b = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai")
    model_b = model_b.to(DEVICE).eval()

    emb_b32 = []
    with torch.no_grad():
        for i in range(0, len(image_paths), 64):
            batch_paths = image_paths[i:i+64]
            imgs = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    imgs.append(preprocess_b(img))
                except Exception:
                    imgs.append(torch.zeros(3, 224, 224))
            batch = torch.stack(imgs).to(DEVICE)
            feat = model_b.encode_image(batch)
            feat = F.normalize(feat, dim=-1)
            emb_b32.append(feat.cpu())
            if (i // 64) % 10 == 0:
                print(f"    B/32: {i}/{len(image_paths)}")
    emb_b32 = torch.cat(emb_b32, dim=0).float()
    print(f"  ViT-B/32: {emb_b32.shape}")

    del model_b
    torch.cuda.empty_cache()
    gc.collect()

    # ViT-H/14 embeddings
    print("  Computing ViT-H/14 (1024-dim) embeddings...")
    model_h, _, preprocess_h = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained="laion2b_s32b_b79k")
    model_h = model_h.to(DEVICE).eval()

    emb_h14 = []
    with torch.no_grad():
        for i in range(0, len(image_paths), 32):  # smaller batch for H/14
            batch_paths = image_paths[i:i+32]
            imgs = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    imgs.append(preprocess_h(img))
                except Exception:
                    imgs.append(torch.zeros(3, 224, 224))
            batch = torch.stack(imgs).to(DEVICE)
            feat = model_h.encode_image(batch)
            feat = F.normalize(feat, dim=-1)
            emb_h14.append(feat.cpu())
            if (i // 32) % 10 == 0:
                print(f"    H/14: {i}/{len(image_paths)}")
    emb_h14 = torch.cat(emb_h14, dim=0).float()
    print(f"  ViT-H/14: {emb_h14.shape}")

    del model_h
    torch.cuda.empty_cache()
    gc.collect()

    data = {"emb_b32": emb_b32, "emb_h14": emb_h14, "paths": image_paths}
    torch.save(data, cache_path)
    print(f"  Saved to {cache_path}")
    return data


# ─── Step 2: Train projection MLP ────────────────────────────────────────────

class ProjectionMLP(nn.Module):
    """Projects 512-dim ViT-B/32 space → 1024-dim ViT-H/14 space."""
    def __init__(self, in_dim=512, out_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_projection(emb_b32, emb_h14):
    """Train MLP to map ViT-B/32 → ViT-H/14 embeddings."""
    cache_path = os.path.join(CHECKPOINT_DIR, "clip_projection_b32_to_h14.pt")
    if os.path.exists(cache_path):
        print("  Loading cached projection model...")
        proj = ProjectionMLP().to(DEVICE)
        ckpt = torch.load(cache_path, map_location=DEVICE, weights_only=False)
        proj.load_state_dict(ckpt["model_state_dict"])
        proj.eval()
        print(f"  Loaded (val_loss={ckpt['val_loss']:.6f})")
        return proj

    print(f"  Training projection MLP (512 → 1024)...")
    n = emb_b32.shape[0]
    perm = torch.randperm(n)
    n_val = max(100, n // 10)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_x, train_y = emb_b32[train_idx].to(DEVICE), emb_h14[train_idx].to(DEVICE)
    val_x, val_y = emb_b32[val_idx].to(DEVICE), emb_h14[val_idx].to(DEVICE)

    proj = ProjectionMLP().to(DEVICE)
    optimizer = torch.optim.AdamW(proj.parameters(), lr=PROJECTION_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, PROJECTION_EPOCHS)

    best_val = float("inf")
    best_state = None

    for epoch in range(PROJECTION_EPOCHS):
        proj.train()
        perm_t = torch.randperm(train_x.shape[0])
        total_loss = 0
        count = 0
        for i in range(0, train_x.shape[0], PROJECTION_BATCH):
            idx = perm_t[i:i+PROJECTION_BATCH]
            x, y = train_x[idx], train_y[idx]
            pred = proj(x)
            # Cosine similarity loss + MSE
            cos_loss = 1 - F.cosine_similarity(pred, y, dim=-1).mean()
            mse_loss = F.mse_loss(pred, y)
            loss = cos_loss + mse_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            count += len(idx)
        scheduler.step()

        # Validation
        proj.eval()
        with torch.no_grad():
            val_pred = proj(val_x)
            val_cos = 1 - F.cosine_similarity(val_pred, val_y, dim=-1).mean()
            val_mse = F.mse_loss(val_pred, val_y)
            val_loss = (val_cos + val_mse).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in proj.state_dict().items()}

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1}/{PROJECTION_EPOCHS}  "
                  f"train={total_loss/count:.6f}  val={val_loss:.6f}  "
                  f"val_cos={val_cos.item():.4f}")

    proj.load_state_dict(best_state)
    proj.eval()

    # Final validation metrics
    with torch.no_grad():
        val_pred = F.normalize(proj(val_x), dim=-1)
        val_y_norm = F.normalize(val_y, dim=-1)
        cos_sim = F.cosine_similarity(val_pred, val_y_norm, dim=-1).mean().item()
    print(f"  Final val cosine similarity: {cos_sim:.4f}")

    torch.save({"model_state_dict": best_state, "val_loss": best_val},
               cache_path)
    return proj


# ─── Step 3: Collect EEG trials ──────────────────────────────────────────────

def collect_diverse_trials(subject_id, max_per_class=2, max_classes=20):
    """Collect EEG trials from diverse classes for the target subject."""
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))
    by_class = {}
    for pth_file in pth_files:
        print(f"    Scanning {os.path.basename(pth_file)}...")
        data = torch.load(pth_file, map_location="cpu", weights_only=False)
        for t in data["dataset"]:
            if int(t["subject"]) != subject_id:
                continue
            synset = t["label"]
            if synset not in by_class:
                by_class[synset] = []
            if len(by_class[synset]) < max_per_class:
                by_class[synset].append({
                    "eeg_data": t["eeg_data"].clone(),
                    "subject": t["subject"],
                    "image": t["image"],
                    "label": t["label"],
                })
        del data
        gc.collect()

    classes = sorted(by_class.keys())[:max_classes]
    trials = []
    for cls in classes:
        trials.extend(by_class[cls])
    print(f"    Collected {len(trials)} trials from {len(classes)} classes")
    return trials


# ─── Step 4: Generate with IP-Adapter ────────────────────────────────────────

def generate_images(proj, encoder, trials, class_centroids, synset_list):
    """Generate images using IP-Adapter conditioned on projected EEG embeddings."""
    from s5_train_clip_alignment import preprocess_eeg
    from s7_generate_sd import synset_to_prompt
    from diffusers import StableDiffusionPipeline
    from ip_adapter import IPAdapter

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Predict CLIP embeddings from EEG and project to H/14 space
    print("  Predicting and projecting EEG embeddings...")
    centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
    projected_embs = []
    predictions = []

    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)
            pred_512 = encoder(eeg)
            pred_512_norm = F.normalize(pred_512, dim=-1)

            # Class prediction (for logging)
            sims = (pred_512_norm @ centroids.T).squeeze(0)
            top_idx = sims.argmax().item()
            predicted_synset = synset_list[top_idx]

            # Project to 1024-dim
            pred_1024 = proj(pred_512)
            pred_1024 = F.normalize(pred_1024, dim=-1)
            projected_embs.append(pred_1024.squeeze(0).cpu())

            predictions.append({
                "predicted": predicted_synset,
                "true": trial["label"],
                "confidence": sims[top_idx].item(),
            })

    # Free encoder + projection
    del encoder, proj
    torch.cuda.empty_cache()
    gc.collect()

    # Load SD + IP-Adapter
    print("  Loading Stable Diffusion + IP-Adapter...")
    pipe = StableDiffusionPipeline.from_pretrained(
        SD_MODEL_ID, torch_dtype=torch.float16, safety_checker=None)
    pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("  xformers enabled")
    except Exception:
        print("  using attention slicing")

    # Load IP-Adapter with correct paths
    from huggingface_hub import snapshot_download, hf_hub_download
    repo_path = snapshot_download("h94/IP-Adapter", allow_patterns="models/image_encoder/*")
    image_encoder_path = os.path.join(repo_path, "models", "image_encoder")
    ip_ckpt_path = hf_hub_download("h94/IP-Adapter", "models/ip-adapter_sd15.bin")
    ip_adapter = IPAdapter(pipe, image_encoder_path, ip_ckpt_path, device=DEVICE)

    results_log = []

    print(f"  Generating {len(trials)} × {NUM_VARIATIONS} images...")
    for i, (trial, pred) in enumerate(zip(trials, predictions)):
        true_synset = trial["label"]
        pred_synset = pred["predicted"]
        emb = projected_embs[i].unsqueeze(0)  # (1, 1024)

        results_log.append({
            "trial": i,
            "true_class": true_synset,
            "pred_class": pred_synset,
            "correct": pred_synset == true_synset,
            "confidence": pred["confidence"],
            "method": "ip-adapter continuous embedding",
        })

        for j in range(NUM_VARIATIONS):
            seed = 42 + i * NUM_VARIATIONS + j

            # Generate with IP-Adapter using projected CLIP embedding
            images = ip_adapter.generate(
                clip_image_embeds=emb,
                prompt="a high quality photo",
                negative_prompt="blurry, low quality, distorted, ugly",
                num_samples=1,
                seed=seed,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                scale=1.0,
            )
            img = images[0]
            fname = f"t{i:03d}_pred_v{j}.png"
            img.save(os.path.join(OUTPUT_DIR, fname))

        # Also generate true-class text prompt for comparison (v0 only)
        true_prompt = synset_to_prompt(true_synset)
        result = pipe(
            prompt=f"high quality photo, {true_prompt}",
            negative_prompt="blurry, low quality, distorted, ugly",
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=torch.Generator(device=DEVICE).manual_seed(42 + i * NUM_VARIATIONS),
            height=IMAGE_SIZE, width=IMAGE_SIZE,
        )
        result.images[0].save(os.path.join(OUTPUT_DIR, f"t{i:03d}_true_{true_synset}_v0.png"))

        if (i + 1) % 5 == 0 or i == 0:
            match = "✓" if pred_synset == true_synset else "✗"
            print(f"   [{i+1}/{len(trials)}] {match} true={true_synset} pred={pred_synset}")

    # Save log
    with open(os.path.join(OUTPUT_DIR, "generation_log.json"), "w") as f:
        json.dump(results_log, f, indent=2)

    # Create grids
    print("  Creating comparison grids...")
    from torchvision import transforms
    from torchvision.utils import save_image

    pred_imgs = []
    for i in range(min(16, len(trials))):
        fpath = os.path.join(OUTPUT_DIR, f"t{i:03d}_pred_v0.png")
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            pred_imgs.append(transforms.ToTensor()(img) * 2 - 1)
    if pred_imgs:
        save_image(torch.stack(pred_imgs), os.path.join(OUTPUT_DIR, "grid_predicted.png"),
                   nrow=4, normalize=True, value_range=(-1, 1))

    true_imgs = []
    for i in range(min(16, len(trials))):
        true_synset = trials[i]["label"]
        fpath = os.path.join(OUTPUT_DIR, f"t{i:03d}_true_{true_synset}_v0.png")
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            true_imgs.append(transforms.ToTensor()(img) * 2 - 1)
    if true_imgs:
        save_image(torch.stack(true_imgs), os.path.join(OUTPUT_DIR, "grid_true_class.png"),
                   nrow=4, normalize=True, value_range=(-1, 1))

    correct = sum(1 for r in results_log if r["correct"])
    print(f"\n  Class prediction: {correct}/{len(results_log)} ({100*correct/len(results_log):.1f}%)")
    print(f"  Done! Images saved to {OUTPUT_DIR}/")


def main():
    print(f"Device: {DEVICE}")
    print(f"Approach 1: Continuous CLIP Embeddings via IP-Adapter\n")

    # Step 1: Compute paired embeddings
    print("1. Computing paired CLIP embeddings (ViT-B/32 + ViT-H/14)...")
    paired = compute_paired_embeddings()
    emb_b32 = paired["emb_b32"]
    emb_h14 = paired["emb_h14"]
    print(f"  B/32: {emb_b32.shape}, H/14: {emb_h14.shape}")

    # Step 2: Train projection
    print("\n2. Training projection MLP (512 → 1024)...")
    proj = train_projection(emb_b32, emb_h14)

    # Step 3: Load EEG encoder
    print("\n3. Loading EEG encoder...")
    from s5_train_clip_alignment import EEGCLIPEncoder
    ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt"),
                      map_location="cpu", weights_only=False)
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()
    subject_id = ckpt.get("subject_id", 0)
    class_centroids = ckpt.get("class_centroids")
    synset_list = ckpt.get("synset_list")
    print(f"  Encoder loaded (subject {subject_id})")

    # Step 4: Collect trials
    print(f"\n4. Collecting EEG trials for subject {subject_id}...")
    trials = collect_diverse_trials(subject_id, max_per_class=NUM_TRIALS_PER_CLASS, max_classes=20)

    # Step 5: Generate
    print(f"\n5. Generating images with IP-Adapter...")
    generate_images(proj, encoder, trials, class_centroids, synset_list)


if __name__ == "__main__":
    main()
