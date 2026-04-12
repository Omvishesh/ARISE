"""
Approach 3 — Retrieval-Augmented Generation

Instead of matching to 80 class centroids, match EEG embeddings against
all 3,504 individual image CLIP embeddings. Retrieve the top-K nearest
images and use SD img2img to create variations from the retrieved image.

This gives finer-grained retrieval — the nearest image may be in the
correct class even when the nearest centroid isn't.

Input:  checkpoints/eeg_clip_encoder.pt, EEG-ImageNet/images/
Output: generated_images/sd_approach3_retrieval/
"""

import os
import sys
import gc
import json
import glob as globmod
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "generated_images/sd_approach3_retrieval"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
NUM_VARIATIONS = 3
NUM_TRIALS_PER_CLASS = 2
IMAGE_SIZE = 512
TOP_K_RETRIEVE = 5    # Retrieve top-5 nearest images
IMG2IMG_STRENGTH = 0.6  # How much to modify the retrieved image (0=keep, 1=fully new)


# ─── Step 1: Build image embedding index ─────────────────────────────────────

def build_image_index():
    """Compute ViT-B/32 embeddings for all images and build a retrieval index."""
    cache_path = os.path.join(CHECKPOINT_DIR, "image_retrieval_index.pt")
    if os.path.exists(cache_path):
        print("  Loading cached image index...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    import open_clip

    image_dir = "EEG-ImageNet/images"
    synsets = sorted([d for d in os.listdir(image_dir)
                      if os.path.isdir(os.path.join(image_dir, d))])

    image_paths = []
    image_synsets = []
    for syn in synsets:
        imgs = sorted(globmod.glob(os.path.join(image_dir, syn, "*.JPEG")))
        image_paths.extend(imgs)
        image_synsets.extend([syn] * len(imgs))
    print(f"  Found {len(image_paths)} images across {len(synsets)} synsets")

    # Compute ViT-B/32 embeddings (same space as our encoder)
    print("  Computing ViT-B/32 embeddings for retrieval index...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai")
    model = model.to(DEVICE).eval()

    all_embs = []
    with torch.no_grad():
        for i in range(0, len(image_paths), 64):
            batch_paths = image_paths[i:i+64]
            imgs = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    imgs.append(preprocess(img))
                except Exception:
                    imgs.append(torch.zeros(3, 224, 224))
            batch = torch.stack(imgs).to(DEVICE)
            feat = model.encode_image(batch)
            feat = F.normalize(feat, dim=-1)
            all_embs.append(feat.cpu())
            if (i // 64) % 10 == 0:
                print(f"    {i}/{len(image_paths)}")

    all_embs = torch.cat(all_embs, dim=0).float()
    print(f"  Index: {all_embs.shape}")

    del model
    torch.cuda.empty_cache()
    gc.collect()

    data = {
        "embeddings": all_embs,
        "paths": image_paths,
        "synsets": image_synsets,
    }
    torch.save(data, cache_path)
    print(f"  Saved to {cache_path}")
    return data


# ─── Step 2: Retrieve nearest images ─────────────────────────────────────────

def retrieve_nearest(pred_emb, index_embs, index_paths, index_synsets, top_k=5):
    """Find top-K nearest images to the predicted embedding."""
    pred_norm = F.normalize(pred_emb, dim=-1)
    index_norm = F.normalize(index_embs, dim=-1)
    sims = (pred_norm @ index_norm.T).squeeze(0)

    topk = sims.topk(top_k)
    results = []
    for idx, sim in zip(topk.indices.tolist(), topk.values.tolist()):
        results.append({
            "path": index_paths[idx],
            "synset": index_synsets[idx],
            "similarity": sim,
        })
    return results


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print(f"Approach 3: Retrieval-Augmented Generation\n")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Build image index
    print("1. Building image retrieval index...")
    index = build_image_index()
    index_embs = index["embeddings"]
    index_paths = index["paths"]
    index_synsets = index["synsets"]

    # Step 2: Load encoder
    print("\n2. Loading EEG encoder...")
    from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg
    ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt"),
                      map_location="cpu", weights_only=False)
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()
    subject_id = ckpt.get("subject_id", 0)
    class_centroids = ckpt.get("class_centroids")
    synset_list = ckpt.get("synset_list")
    print(f"  Encoder loaded (subject {subject_id})")

    # Step 3: Collect trials
    print(f"\n3. Collecting EEG trials for subject {subject_id}...")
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
            if len(by_class[synset]) < NUM_TRIALS_PER_CLASS:
                by_class[synset].append({
                    "eeg_data": t["eeg_data"].clone(),
                    "subject": t["subject"],
                    "image": t["image"],
                    "label": t["label"],
                })
        del data
        gc.collect()

    classes = sorted(by_class.keys())[:20]
    trials = []
    for cls in classes:
        trials.extend(by_class[cls])
    print(f"    Collected {len(trials)} trials from {len(classes)} classes")

    # Step 4: Retrieve nearest images for each trial
    print(f"\n4. Retrieving nearest images from EEG predictions...")
    retrievals = []
    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)
            pred = encoder(eeg)
            nearest = retrieve_nearest(
                pred, index_embs.to(DEVICE), index_paths, index_synsets,
                top_k=TOP_K_RETRIEVE)
            retrievals.append(nearest)

    # Compute retrieval accuracy
    correct_t1 = sum(1 for i, trial in enumerate(trials)
                     if retrievals[i][0]["synset"] == trial["label"])
    correct_tk = sum(1 for i, trial in enumerate(trials)
                     if trial["label"] in [r["synset"] for r in retrievals[i]])
    print(f"    Image retrieval Top-1: {correct_t1}/{len(trials)} ({100*correct_t1/len(trials):.1f}%)")
    print(f"    Image retrieval Top-{TOP_K_RETRIEVE}: {correct_tk}/{len(trials)} ({100*correct_tk/len(trials):.1f}%)")

    # Also check centroid-based accuracy for comparison
    centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
    centroid_correct = 0
    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)
            pred = encoder(eeg)
            pred_norm = F.normalize(pred, dim=-1)
            sims = (pred_norm @ centroids.T).squeeze(0)
            if synset_list[sims.argmax().item()] == trial["label"]:
                centroid_correct += 1
    print(f"    Centroid-based Top-1: {centroid_correct}/{len(trials)} ({100*centroid_correct/len(trials):.1f}%)")

    # Free encoder
    del encoder
    torch.cuda.empty_cache()
    gc.collect()

    # Step 5: Load SD img2img pipeline
    print(f"\n5. Loading Stable Diffusion img2img...")
    from diffusers import StableDiffusionImg2ImgPipeline
    from s7_generate_sd import synset_to_prompt

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        SD_MODEL_ID, torch_dtype=torch.float16, safety_checker=None)
    pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("  xformers enabled")
    except Exception:
        print("  using attention slicing")

    # Step 6: Generate images
    print(f"\n6. Generating images ({len(trials)} trials × {NUM_VARIATIONS} variations)...")
    generator = torch.Generator(device=DEVICE)
    results_log = []

    for i, (trial, nearest) in enumerate(zip(trials, retrievals)):
        true_synset = trial["label"]
        retrieved_synset = nearest[0]["synset"]
        retrieved_path = nearest[0]["path"]
        retrieved_sim = nearest[0]["similarity"]

        # Build prompt from retrieved image's class
        retrieved_label = synset_to_prompt(retrieved_synset)

        results_log.append({
            "trial": i,
            "true_class": true_synset,
            "retrieved_class": retrieved_synset,
            "correct_top1": retrieved_synset == true_synset,
            "correct_topk": true_synset in [r["synset"] for r in nearest],
            "retrieved_path": retrieved_path,
            "retrieved_sim": retrieved_sim,
            "top_k_classes": [r["synset"] for r in nearest],
            "top_k_sims": [r["similarity"] for r in nearest],
            "method": "retrieval img2img",
        })

        # Load retrieved image as init
        try:
            init_image = Image.open(retrieved_path).convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        except Exception:
            init_image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (128, 128, 128))

        for j in range(NUM_VARIATIONS):
            seed = 42 + i * NUM_VARIATIONS + j
            generator.manual_seed(seed)

            # Vary strength slightly per variation
            strength = IMG2IMG_STRENGTH + (j - 1) * 0.1  # 0.5, 0.6, 0.7
            strength = max(0.3, min(0.9, strength))

            result = pipe(
                prompt=f"high quality photo, {retrieved_label}",
                negative_prompt="blurry, low quality, distorted, ugly",
                image=init_image,
                strength=strength,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
            )
            img = result.images[0]
            fname = f"t{i:03d}_pred_v{j}.png"
            img.save(os.path.join(OUTPUT_DIR, fname))

        # Save the retrieved reference image
        init_image.save(os.path.join(OUTPUT_DIR, f"t{i:03d}_retrieved.png"))

        # Copy true-class reference from baseline run if available
        baseline_true = f"generated_images/sd_from_eeg/t{i:03d}_true_{true_synset}_v0.png"
        target_true = os.path.join(OUTPUT_DIR, f"t{i:03d}_true_{true_synset}_v0.png")
        if os.path.exists(baseline_true) and not os.path.exists(target_true):
            import shutil
            shutil.copy2(baseline_true, target_true)

        if (i + 1) % 5 == 0 or i == 0:
            match = "✓" if retrieved_synset == true_synset else "✗"
            in_topk = "✓k" if true_synset in [r["synset"] for r in nearest] else "✗k"
            print(f"   [{i+1}/{len(trials)}] {match}{in_topk} true={true_synset} "
                  f"retrieved={retrieved_synset} sim={retrieved_sim:.3f}")

    # Save log
    with open(os.path.join(OUTPUT_DIR, "generation_log.json"), "w") as f:
        json.dump(results_log, f, indent=2)

    # Create grids
    print("\n7. Creating comparison grids...")
    from torchvision import transforms
    from torchvision.utils import save_image

    # Grid: predicted (img2img from retrieved)
    pred_imgs = []
    for i in range(min(16, len(trials))):
        fpath = os.path.join(OUTPUT_DIR, f"t{i:03d}_pred_v0.png")
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            pred_imgs.append(transforms.ToTensor()(img) * 2 - 1)
    if pred_imgs:
        save_image(torch.stack(pred_imgs), os.path.join(OUTPUT_DIR, "grid_predicted.png"),
                   nrow=4, normalize=True, value_range=(-1, 1))

    # Grid: retrieved reference images
    ret_imgs = []
    for i in range(min(16, len(trials))):
        fpath = os.path.join(OUTPUT_DIR, f"t{i:03d}_retrieved.png")
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            ret_imgs.append(transforms.ToTensor()(img) * 2 - 1)
    if ret_imgs:
        save_image(torch.stack(ret_imgs), os.path.join(OUTPUT_DIR, "grid_retrieved.png"),
                   nrow=4, normalize=True, value_range=(-1, 1))

    # Grid: true class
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

    correct_t1 = sum(1 for r in results_log if r["correct_top1"])
    correct_tk = sum(1 for r in results_log if r["correct_topk"])
    print(f"\n   Retrieval Top-1: {correct_t1}/{len(results_log)} ({100*correct_t1/len(results_log):.1f}%)")
    print(f"   Retrieval Top-{TOP_K_RETRIEVE}: {correct_tk}/{len(results_log)} ({100*correct_tk/len(results_log):.1f}%)")
    print(f"\nDone! Images saved to {OUTPUT_DIR}/")
    print(f"  - Predicted (img2img): t*_pred_v*.png")
    print(f"  - Retrieved reference: t*_retrieved.png")
    print(f"  - True class:          t*_true_*.png")
    print(f"  - Grids: grid_predicted.png, grid_retrieved.png, grid_true_class.png")


if __name__ == "__main__":
    main()
