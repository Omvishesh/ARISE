"""
Approach 4 — IP-Adapter with Refined EEG Embeddings

Bypasses text prompts entirely by feeding refined CLIP embeddings
directly into SD via IP-Adapter.

Pipeline:
  EEG → original encoder → 512D → refinement net → 512D (cos=0.695, Sub8, refinement-net, all trials)
  → project to ViT-H/14 1024D → IP-Adapter → SD v1.5

The previous IP-Adapter attempt (s7a) failed because raw encoder
embeddings (cos=0.179, Sub8, refinement-net baseline, all trials) were too noisy. With refinement net boosting
cosine sim to 0.695, IP-Adapter should produce meaningful images.

Uses cached paired embeddings and projection MLP from s7a.

Input:  checkpoints/eeg_clip_encoder_sub8.pt (original encoder)
        checkpoints/diffusion_prior_sub8.pt (refinement net)
        checkpoints/clip_projection_b32_to_h14.pt (cached projection)
Output: generated_images/sd_approach4_ipadapter_refined/
"""

import os
import sys
import gc
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "generated_images/sd_approach4_ipadapter_refined"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
IP_ADAPTER_SCALE = 0.8   # how strongly IP-Adapter conditions on the embedding
NUM_VARIATIONS = 3
NUM_TRIALS_PER_CLASS = 2
IMAGE_SIZE = 512

SUBJECT_ID = 8


# ─── Projection MLP (same architecture as s7a) ───────────────────────────────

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


def main():
    print(f"Device: {DEVICE}")
    print(f"Approach 4: IP-Adapter with Refined EEG Embeddings\n")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Load original encoder
    print("1. Loading original EEG encoder...")
    encoder_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{SUBJECT_ID}.pt")
    if not os.path.exists(encoder_path):
        encoder_path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
    ckpt = torch.load(encoder_path, map_location="cpu", weights_only=False)

    from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()
    subject_id = ckpt.get("subject_id", SUBJECT_ID)
    class_centroids = ckpt.get("class_centroids")
    synset_list = ckpt.get("synset_list")
    print(f"  Loaded: {os.path.basename(encoder_path)} (subject {subject_id})")

    # Step 2: Load refinement net
    print("\n2. Loading refinement network...")
    from s5e_train_diffusion_prior import EmbeddingRefinementNet, refine_embedding
    refine_path = os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{subject_id}.pt")
    refine_ckpt = torch.load(refine_path, map_location="cpu", weights_only=False)
    cfg = refine_ckpt["config"]

    refine_net = EmbeddingRefinementNet(
        embed_dim=cfg["clip_dim"], hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"], dropout=0.0
    ).to(DEVICE)
    refine_net.load_state_dict(refine_ckpt["model_state_dict"])
    refine_net.eval()
    print(f"  Loaded: {os.path.basename(refine_path)}")
    print(f"  Baseline cos: {refine_ckpt['baseline_cos']:.4f} → "
          f"Refined cos: {refine_ckpt['best_val_cos']:.4f}")

    # Step 3: Load projection MLP (512 → 1024)
    print("\n3. Loading projection MLP (512 → 1024)...")
    proj_path = os.path.join(CHECKPOINT_DIR, "clip_projection_b32_to_h14.pt")
    proj = ProjectionMLP().to(DEVICE)
    proj_ckpt = torch.load(proj_path, map_location=DEVICE, weights_only=False)
    proj.load_state_dict(proj_ckpt["model_state_dict"])
    proj.eval()
    print(f"  Loaded (val_loss={proj_ckpt['val_loss']:.6f})")

    # Step 4: Collect trials (memory-efficient)
    print(f"\n4. Collecting EEG trials for subject {subject_id}...")
    import glob as globmod
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))
    by_class = {}
    for pth_file in pth_files:
        print(f"    Scanning {os.path.basename(pth_file)}...")
        data = torch.load(pth_file, map_location="cpu", weights_only=False)
        trials_list = data["dataset"]
        del data
        trials_list.reverse()
        while trials_list:
            t = trials_list.pop()
            if int(t["subject"]) != subject_id:
                del t
                continue
            synset = t["label"]
            if synset not in by_class:
                by_class[synset] = []
            if len(by_class[synset]) < NUM_TRIALS_PER_CLASS:
                by_class[synset].append({
                    "eeg_data": t["eeg_data"].clone(),
                    "subject": t["subject"],
                    "image": t["image"],
                    "label": t["label"],
                })
            del t
        del trials_list
        gc.collect()

    classes = sorted(by_class.keys())[:20]
    trials = []
    for cls in classes:
        trials.extend(by_class[cls])
    del by_class
    gc.collect()
    print(f"    Collected {len(trials)} trials from {len(classes)} classes")

    # Step 5: Encode + refine + project all trials
    print(f"\n5. Computing refined + projected embeddings...")
    centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
    projected_embs = []
    predictions = []

    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)

            # Original encoder
            pred_512 = encoder(eeg)
            pred_512_norm = F.normalize(pred_512, dim=-1)

            # Refine
            refined_512 = refine_embedding(refine_net, pred_512_norm)

            # Class prediction from refined embedding (for logging)
            sims = (refined_512 @ centroids.T).squeeze(0)
            top_idx = sims.argmax().item()
            predicted_synset = synset_list[top_idx]

            # Project to 1024-dim for IP-Adapter
            projected_1024 = proj(refined_512)
            projected_1024 = F.normalize(projected_1024, dim=-1)
            projected_embs.append(projected_1024.squeeze(0).cpu())

            predictions.append({
                "predicted": predicted_synset,
                "true": trial["label"],
                "correct": predicted_synset == trial["label"],
                "confidence": sims[top_idx].item(),
            })

    correct = sum(1 for p in predictions if p["correct"])
    print(f"    Class prediction: {correct}/{len(predictions)} "
          f"({100*correct/len(predictions):.1f}%)")

    # Free encoder, refinement, projection
    del encoder, refine_net, proj
    torch.cuda.empty_cache()
    gc.collect()

    # Step 6: Load SD + IP-Adapter
    print(f"\n6. Loading Stable Diffusion + IP-Adapter...")
    from diffusers import StableDiffusionPipeline
    from ip_adapter import IPAdapter
    from huggingface_hub import snapshot_download, hf_hub_download

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_MODEL_ID, torch_dtype=torch.float16, safety_checker=None)
    pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("  xformers enabled")
    except Exception:
        print("  using attention slicing")

    # Load IP-Adapter
    repo_path = snapshot_download("h94/IP-Adapter", allow_patterns="models/image_encoder/*")
    image_encoder_path = os.path.join(repo_path, "models", "image_encoder")
    ip_ckpt_path = hf_hub_download("h94/IP-Adapter", "models/ip-adapter_sd15.bin")
    ip_adapter = IPAdapter(pipe, image_encoder_path, ip_ckpt_path, device=DEVICE)
    print("  IP-Adapter loaded")

    # Step 7: Generate images
    print(f"\n7. Generating images ({len(trials)} trials x {NUM_VARIATIONS} variations)...")
    from s7_generate_sd import synset_to_prompt

    results_log = []

    for i, (trial, pred) in enumerate(zip(trials, predictions)):
        true_synset = trial["label"]
        emb = projected_embs[i].unsqueeze(0)  # (1, 1024)

        results_log.append({
            "trial": i,
            "true_class": true_synset,
            "pred_class": pred["predicted"],
            "correct": pred["correct"],
            "confidence": pred["confidence"],
            "method": "ip-adapter refined embedding",
        })

        for j in range(NUM_VARIATIONS):
            seed = 42 + i * NUM_VARIATIONS + j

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
                scale=IP_ADAPTER_SCALE,
            )
            img = images[0]
            fname = f"t{i:03d}_pred_v{j}.png"
            img.save(os.path.join(OUTPUT_DIR, fname))

        # True-class reference
        true_prompt = synset_to_prompt(true_synset)
        generator = torch.Generator(device=DEVICE).manual_seed(42 + i * NUM_VARIATIONS)
        result = pipe(
            prompt=f"high quality photo, {true_prompt}",
            negative_prompt="blurry, low quality, distorted, ugly",
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator,
            height=IMAGE_SIZE, width=IMAGE_SIZE,
        )
        result.images[0].save(os.path.join(OUTPUT_DIR, f"t{i:03d}_true_{true_synset}_v0.png"))

        if (i + 1) % 5 == 0 or i == 0:
            match = "Y" if pred["correct"] else "N"
            print(f"   [{i+1}/{len(trials)}] {match} true={true_synset} "
                  f"pred={pred['predicted']} conf={pred['confidence']:.3f}")

    # Save log
    with open(os.path.join(OUTPUT_DIR, "generation_log.json"), "w") as f:
        json.dump(results_log, f, indent=2)

    # Create grids
    print("\n8. Creating comparison grids...")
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
    print(f"\n   Class prediction (from refined embedding): "
          f"{correct}/{len(results_log)} ({100*correct/len(results_log):.1f}%)")
    print(f"\nDone! Images saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
