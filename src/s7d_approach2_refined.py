"""
Approach 2 + Refinement — Weighted Multi-Class Prompts with Refined Embeddings

Same as s7b_approach2_weighted.py but uses:
  Original encoder → Refinement net (s5e) → SD generation

The refinement net improves cosine similarity (Sub8, refinement-net, all trials)
from ~0.179 to ~0.695, which should produce much better class predictions and prompts.

Input:  checkpoints/eeg_clip_encoder_sub8.pt (original encoder)
        checkpoints/diffusion_prior_sub8.pt (refinement net)
Output: generated_images/sd_approach2_refined/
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
OUTPUT_DIR = "generated_images/sd_approach2_refined"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
NUM_VARIATIONS = 3
NUM_TRIALS_PER_CLASS = 2
IMAGE_SIZE = 512
TOP_K = 5

SUBJECT_ID = 8  # match previous experiments


def synset_to_label(synset):
    from s7_generate_sd import synset_to_prompt
    prompt = synset_to_prompt(synset)
    label = prompt.replace("a high quality photo of ", "")
    return label


def build_weighted_prompt(synset_list, similarities, top_k=5):
    top_indices = similarities.topk(top_k).indices.cpu().tolist()
    top_sims = similarities.topk(top_k).values.cpu().tolist()

    total = sum(top_sims)
    if total < 1e-6:
        total = 1.0

    parts = []
    for idx, sim in zip(top_indices, top_sims):
        label = synset_to_label(synset_list[idx])
        weight = round(sim / total * 1.5, 2)
        if weight > 0.05:
            parts.append(f"({label}:{weight})")

    prompt = "a high quality photo of " + " ".join(parts)
    return prompt, synset_list[top_indices[0]], top_indices, top_sims


def main():
    print(f"Device: {DEVICE}")
    print(f"Approach 2 + Refinement: Weighted Multi-Class Prompts with Refined Embeddings\n")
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
    print(f"  Loaded: {os.path.basename(encoder_path)}")

    subject_id = ckpt.get("subject_id", SUBJECT_ID)
    class_centroids = ckpt.get("class_centroids")
    synset_list = ckpt.get("synset_list")
    print(f"  Subject {subject_id}, {len(synset_list)} class centroids")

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

    # Step 3: Collect trials (memory-efficient: pop trials to free RAM)
    print(f"\n3. Collecting EEG trials for subject {subject_id}...")
    import glob as globmod
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))
    by_class = {}
    for pth_file in pth_files:
        print(f"    Scanning {os.path.basename(pth_file)}...")
        data = torch.load(pth_file, map_location="cpu", weights_only=False)
        trials_list = data["dataset"]
        del data  # free the dict, keep only the list
        # Pop from end to free memory as we go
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
        print(f"      Classes so far: {len(by_class)}")

    classes = sorted(by_class.keys())[:20]
    trials = []
    for cls in classes:
        trials.extend(by_class[cls])
    del by_class
    gc.collect()
    print(f"    Collected {len(trials)} trials from {len(classes)} classes")

    # Step 4: Predict with encoder → refinement → class matching
    print(f"\n4. Predicting refined weighted prompts from EEG...")
    centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
    predictions = []
    cos_before = []
    cos_after = []

    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)

            # Original encoder output
            pred_raw = encoder(eeg)
            pred_raw_norm = F.normalize(pred_raw, dim=-1)

            # Refine the embedding
            pred_refined = refine_embedding(refine_net, pred_raw_norm)

            # Compare cosine sim with centroids (before/after)
            sims_raw = (pred_raw_norm @ centroids.T).squeeze(0)
            sims_refined = (pred_refined @ centroids.T).squeeze(0)

            cos_before.append(sims_raw.max().item())
            cos_after.append(sims_refined.max().item())

            # Use refined embeddings for prompt building
            prompt, top1_synset, top_indices, top_sims = build_weighted_prompt(
                synset_list, sims_refined, top_k=TOP_K)

            true_synset = trial["label"]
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
    print(f"    Top-1 accuracy: {correct_t1}/{len(predictions)} "
          f"({100*correct_t1/len(predictions):.1f}%)")
    print(f"    Top-{TOP_K} accuracy: {correct_tk}/{len(predictions)} "
          f"({100*correct_tk/len(predictions):.1f}%)")
    print(f"    Max centroid cos (before refinement): {np.mean(cos_before):.4f}")
    print(f"    Max centroid cos (after refinement):  {np.mean(cos_after):.4f}")

    # Free encoder and refinement net
    del encoder, refine_net
    torch.cuda.empty_cache()
    gc.collect()

    # Step 5: Load SD
    print(f"\n5. Loading Stable Diffusion...")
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

    try:
        from compel import Compel
        compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)
        use_compel = True
        print("  Compel prompt weighting enabled")
    except ImportError:
        use_compel = False
        print("  Compel not available, using raw prompts")

    # Step 6: Generate images
    print(f"\n6. Generating images ({len(trials)} trials × {NUM_VARIATIONS} variations)...")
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
            "method": f"refined weighted top-{TOP_K} prompt",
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

        # True-class reference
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
            match_t1 = "Y" if pred["correct_top1"] else "N"
            match_tk = "Yk" if pred["correct_topk"] else "Nk"
            print(f"   [{i+1}/{len(trials)}] {match_t1}{match_tk} true={true_synset} "
                  f"top1={pred['top1_synset']}")
            print(f"     prompt: {weighted_prompt[:100]}...")

    # Save log
    with open(os.path.join(OUTPUT_DIR, "generation_log.json"), "w") as f:
        json.dump(results_log, f, indent=2)

    # Create grids
    print("\n7. Creating comparison grids...")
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
