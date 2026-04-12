"""
Approach 2 — Weighted Multi-Class Prompts

Instead of picking the single nearest class, use top-K predicted classes
weighted by their similarity scores to create a blended SD prompt.

SD supports prompt weighting via (word:weight) syntax.
E.g., "(shark:0.4) (stingray:0.3) (dolphin:0.2)"

Input:  checkpoints/eeg_clip_encoder.pt, EEG-ImageNet/dataset/*.pth
Output: generated_images/sd_approach2_weighted/
"""

import os
import sys
import gc
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "generated_images/sd_approach2_weighted"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
NUM_VARIATIONS = 3
NUM_TRIALS_PER_CLASS = 2
IMAGE_SIZE = 512
TOP_K = 5  # Use top-5 class predictions


def synset_to_label(synset):
    """Convert synset to a short label (no 'a photo of' prefix)."""
    from s7_generate_sd import synset_to_prompt
    prompt = synset_to_prompt(synset)
    # Remove "a high quality photo of " prefix
    label = prompt.replace("a high quality photo of ", "")
    return label


def build_weighted_prompt(synset_list, similarities, top_k=5):
    """
    Build a weighted prompt from top-K class predictions.
    Uses SD compel-style weighting: (label:weight)
    """
    top_indices = similarities.topk(top_k).indices.cpu().tolist()
    top_sims = similarities.topk(top_k).values.cpu().tolist()

    # Normalize weights to sum to ~1.5 (good range for SD)
    total = sum(top_sims)
    if total < 1e-6:
        total = 1.0

    parts = []
    for idx, sim in zip(top_indices, top_sims):
        label = synset_to_label(synset_list[idx])
        weight = round(sim / total * 1.5, 2)
        if weight > 0.05:  # skip negligible weights
            parts.append(f"({label}:{weight})")

    prompt = "a high quality photo of " + " ".join(parts)
    return prompt, synset_list[top_indices[0]], top_indices, top_sims


def main():
    print(f"Device: {DEVICE}")
    print(f"Approach 2: Weighted Multi-Class Prompts (top-{TOP_K})\n")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Load encoder (supports both original s5 and v4 with classifier)
    print("1. Loading EEG encoder...")
    ENCODER_PATH = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder_v4.pt")
    if not os.path.exists(ENCODER_PATH):
        ENCODER_PATH = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
    ckpt = torch.load(ENCODER_PATH, map_location="cpu", weights_only=False)
    encoder_class = ckpt.get("encoder_class", "EEGCLIPEncoder")
    if "Classifier" in encoder_class:
        from s5d_train_atm_with_classification import EEGCLIPEncoderWithClassifier, preprocess_eeg
        encoder = EEGCLIPEncoderWithClassifier().to(DEVICE)
        encoder.load_state_dict(ckpt["model_state_dict"])
        encoder.eval()
        _orig_forward = encoder.forward
        encoder.forward = lambda eeg, sid=None: _orig_forward(eeg, sid)[0]
    else:
        from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg
        encoder = EEGCLIPEncoder().to(DEVICE)
        encoder.load_state_dict(ckpt["model_state_dict"])
        encoder.eval()
    print(f"  Loaded: {os.path.basename(ENCODER_PATH)} ({encoder_class})")
    subject_id = ckpt.get("subject_id", 0)
    class_centroids = ckpt.get("class_centroids")
    synset_list = ckpt.get("synset_list")
    print(f"  Encoder loaded (subject {subject_id})")
    print(f"  {len(synset_list)} class centroids available")

    # Step 2: Collect trials
    print(f"\n2. Collecting EEG trials for subject {subject_id}...")
    import glob as globmod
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

    # Step 3: Predict weighted prompts
    print(f"\n3. Predicting weighted prompts from EEG...")
    centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
    predictions = []

    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)
            pred = encoder(eeg)
            pred_norm = F.normalize(pred, dim=-1)
            sims = (pred_norm @ centroids.T).squeeze(0)

            prompt, top1_synset, top_indices, top_sims = build_weighted_prompt(
                synset_list, sims, top_k=TOP_K)

            true_synset = trial["label"]
            # Check if true class is in top-K
            true_in_topk = true_synset in [synset_list[i] for i in top_indices]

            predictions.append({
                "prompt": prompt,
                "top1_synset": top1_synset,
                "true_synset": true_synset,
                "correct_top1": top1_synset == true_synset,
                "correct_topk": true_in_topk,
                "top_classes": [synset_list[i] for i in top_indices],
                "top_sims": top_sims,
            })

    correct_t1 = sum(1 for p in predictions if p["correct_top1"])
    correct_tk = sum(1 for p in predictions if p["correct_topk"])
    print(f"    Top-1 accuracy: {correct_t1}/{len(predictions)} ({100*correct_t1/len(predictions):.1f}%)")
    print(f"    Top-{TOP_K} accuracy: {correct_tk}/{len(predictions)} ({100*correct_tk/len(predictions):.1f}%)")

    # Free encoder
    del encoder
    torch.cuda.empty_cache()
    gc.collect()

    # Step 4: Load SD with compel for prompt weighting
    print(f"\n4. Loading Stable Diffusion...")
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_MODEL_ID, torch_dtype=torch.float16, safety_checker=None)
    pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("  xformers enabled")
    except Exception:
        print("  using attention slicing")

    # Try to use compel for proper prompt weighting
    try:
        from compel import Compel
        compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)
        use_compel = True
        print("  Compel prompt weighting enabled")
    except ImportError:
        use_compel = False
        print("  Compel not available, using raw prompts")

    # Step 5: Generate images
    print(f"\n5. Generating images ({len(trials)} trials × {NUM_VARIATIONS} variations)...")
    from s7_generate_sd import synset_to_prompt

    generator = torch.Generator(device=DEVICE)
    results_log = []

    for i, (trial, pred) in enumerate(zip(trials, predictions)):
        true_synset = trial["label"]
        weighted_prompt = pred["prompt"]

        results_log.append({
            "trial": i,
            "true_class": true_synset,
            "pred_top1": pred["top1_synset"],
            "correct_top1": pred["correct_top1"],
            "correct_topk": pred["correct_topk"],
            "top_classes": pred["top_classes"],
            "top_sims": pred["top_sims"],
            "weighted_prompt": weighted_prompt,
            "method": f"weighted top-{TOP_K} prompt",
        })

        for j in range(NUM_VARIATIONS):
            seed = 42 + i * NUM_VARIATIONS + j
            generator.manual_seed(seed)

            if use_compel:
                conditioning = compel.build_conditioning_tensor(weighted_prompt)
                neg_conditioning = compel.build_conditioning_tensor(
                    "blurry, low quality, distorted, ugly")
                result = pipe(
                    prompt_embeds=conditioning,
                    negative_prompt_embeds=neg_conditioning,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=generator,
                    height=IMAGE_SIZE, width=IMAGE_SIZE,
                )
            else:
                result = pipe(
                    prompt=weighted_prompt,
                    negative_prompt="blurry, low quality, distorted, ugly",
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=generator,
                    height=IMAGE_SIZE, width=IMAGE_SIZE,
                )
            img = result.images[0]
            fname = f"t{i:03d}_pred_v{j}.png"
            img.save(os.path.join(OUTPUT_DIR, fname))

        # True-class reference (v0 only)
        true_prompt = synset_to_prompt(true_synset)
        generator.manual_seed(42 + i * NUM_VARIATIONS)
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
            match_t1 = "✓" if pred["correct_top1"] else "✗"
            match_tk = "✓k" if pred["correct_topk"] else "✗k"
            print(f"   [{i+1}/{len(trials)}] {match_t1}{match_tk} true={true_synset} "
                  f"top1={pred['top1_synset']}")
            print(f"     prompt: {weighted_prompt[:100]}...")

    # Save log
    with open(os.path.join(OUTPUT_DIR, "generation_log.json"), "w") as f:
        json.dump(results_log, f, indent=2)

    # Create grids
    print("\n6. Creating comparison grids...")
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

    correct_t1 = sum(1 for r in results_log if r["correct_top1"])
    correct_tk = sum(1 for r in results_log if r["correct_topk"])
    print(f"\n   Top-1: {correct_t1}/{len(results_log)} ({100*correct_t1/len(results_log):.1f}%)")
    print(f"   Top-{TOP_K}: {correct_tk}/{len(results_log)} ({100*correct_tk/len(results_log):.1f}%)")
    print(f"\nDone! Images saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
