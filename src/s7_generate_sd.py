"""
Phase 7 — High-Quality Image Generation via Stable Diffusion

Uses the EEG encoder (Phase 5) to predict CLIP embeddings from brain signals,
retrieves the nearest class from CLIP class centroids, then uses Stable Diffusion
with class-informed text prompts to generate publication-quality images.

The EEG encoder determines WHAT to generate (semantic content from brain signals),
and Stable Diffusion determines HOW to generate (high-quality image synthesis).

Input:  checkpoints/eeg_clip_encoder.pt, EEG-ImageNet/dataset/*.pth
Output: generated_images/sd_from_eeg/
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
OUTPUT_DIR = "generated_images/sd_from_eeg"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
NUM_VARIATIONS = 3
NUM_TRIALS_PER_CLASS = 2
IMAGE_SIZE = 512

# ImageNet synset → human-readable labels (for the 80 classes in EEG-ImageNet)
# We'll load these dynamically from the class centroids


def synset_to_prompt(synset):
    """Convert ImageNet synset ID to a descriptive prompt for SD."""
    SYNSET_PROMPTS = {
        "n01443537": "a goldfish",
        "n01456756": "a seahorse",
        "n01484850": "a great white shark",
        "n01494475": "a hammerhead shark",
        "n01496331": "an electric ray",
        "n02099601": "a golden retriever",
        "n02099712": "a Labrador retriever",
        "n02106166": "a Border collie",
        "n02106550": "a Rottweiler",
        "n02106662": "a German shepherd",
        "n02107142": "a Doberman",
        "n02110185": "a Siberian husky",
        "n02111889": "a Samoyed dog",
        "n02112826": "a corgi",
        "n02124075": "an Egyptian cat",
        "n02281787": "a lycaenid butterfly",
        "n02389026": "a sorrel horse",
        "n02492035": "a capuchin monkey",
        "n02504458": "an African elephant",
        "n02510455": "a giant panda",
        "n02607072": "a clownfish",
        "n02630281": "a sailfish",
        "n02643566": "a lionfish",
        "n02655020": "a pufferfish",
        "n02672831": "an accordion",
        "n02690373": "an airliner",
        "n02701002": "an ambulance",
        "n02901620": "a brigantine sailing ship",
        "n02906734": "a broom",
        "n02951358": "a canoe on water",
        "n02992211": "a cello",
        "n02992529": "a cell phone",
        "n03063599": "a coffee mug",
        "n03100240": "a convertible car",
        "n03180011": "a desktop computer",
        "n03197337": "a digital watch",
        "n03272010": "an electric guitar",
        "n03272562": "an electric locomotive",
        "n03297495": "an espresso maker",
        "n03372029": "a flute",
        "n03376595": "a folding chair",
        "n03384352": "a forklift",
        "n03445777": "a golf ball",
        "n03452741": "a grand piano",
        "n03495258": "a harp",
        "n03584829": "a clothes iron",
        "n03590841": "a jack-o'-lantern",
        "n03690473": "a lorry truck",
        "n03709823": "a mailbag",
        "n03773504": "a missile",
        "n03775071": "a mitten",
        "n03790512": "a motorcycle",
        "n03792782": "a mountain bike",
        "n03792972": "a mountain tent",
        "n03838899": "an oboe",
        "n03845190": "an oil tanker ship",
        "n03877472": "pajamas",
        "n03884397": "a pan flute",
        "n03888257": "a parachute",
        "n03982430": "a pool table",
        "n04044716": "a radio telescope",
        "n04069434": "a reflex camera",
        "n04086273": "a revolver",
        "n04120489": "a running shoe",
        "n04249415": "a snare drum",
        "n04389033": "a military tank",
        "n04465666": "a tractor",
        "n04487394": "a trombone",
        "n07740461": "a Red Delicious apple",
        "n07745940": "a strawberry",
        "n07749192": "a navel orange",
        "n07753275": "a pineapple",
        "n07753592": "a banana",
        "n07756951": "a watermelon",
        "n07758680": "grapes",
        "n07772935": "a coconut",
        "n07873807": "a pizza",
        "n11939491": "a daisy flower",
        "n12144580": "corn",
        "n13054560": "a bolete mushroom",
    }
    label = SYNSET_PROMPTS.get(synset, synset)
    return f"a high quality photo of {label}"


def load_encoder():
    """Load the Phase 5 EEG-to-CLIP encoder."""
    from s5_train_clip_alignment import EEGCLIPEncoder

    ckpt = torch.load(
        os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt"),
        map_location="cpu", weights_only=False,
    )
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()

    subject_id = ckpt.get("subject_id", 0)
    class_centroids = ckpt.get("class_centroids")
    synset_list = ckpt.get("synset_list")
    print(f"  Encoder loaded (subject {subject_id})")
    return encoder, subject_id, class_centroids, synset_list


def collect_diverse_trials(subject_id, max_per_class=2, max_classes=20):
    """Collect EEG trials from diverse classes for the target subject."""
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


def predict_classes_from_eeg(encoder, trials, class_centroids, synset_list):
    """
    Run EEG trials through encoder, predict nearest class from centroids.
    Returns list of (predicted_synset, true_synset, confidence) tuples.
    """
    from s5_train_clip_alignment import preprocess_eeg

    centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
    predictions = []

    with torch.no_grad():
        for trial in trials:
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)
            pred = encoder(eeg)
            pred_norm = F.normalize(pred, dim=-1)

            # Find nearest class centroid
            sims = (pred_norm @ centroids.T).squeeze(0)
            top_idx = sims.argmax().item()
            confidence = sims[top_idx].item()
            predicted_synset = synset_list[top_idx]
            true_synset = trial["label"]

            predictions.append({
                "predicted": predicted_synset,
                "true": true_synset,
                "confidence": confidence,
                "top5_idx": sims.topk(5).indices.cpu().tolist(),
            })

    correct = sum(1 for p in predictions if p["predicted"] == p["true"])
    print(f"    Class accuracy: {correct}/{len(predictions)} ({100*correct/len(predictions):.1f}%)")
    return predictions


def main():
    print(f"Device: {DEVICE}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1: Load encoder
    print("\n1. Loading EEG encoder...")
    encoder, subject_id, class_centroids, synset_list = load_encoder()

    # Step 2: Collect diverse trials
    print(f"\n2. Collecting diverse EEG trials for subject {subject_id}...")
    trials = collect_diverse_trials(subject_id, max_per_class=NUM_TRIALS_PER_CLASS, max_classes=20)

    # Step 3: Predict classes from EEG
    print(f"\n3. Predicting classes from EEG signals...")
    predictions = predict_classes_from_eeg(encoder, trials, class_centroids, synset_list)

    # Free encoder
    del encoder
    torch.cuda.empty_cache()
    gc.collect()

    # Step 4: Load Stable Diffusion
    print(f"\n4. Loading Stable Diffusion...")
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_MODEL_ID,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("  xformers enabled")
    except Exception:
        print("  using attention slicing")

    vram_used = (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 1e9
    print(f"  VRAM used: {vram_used:.1f}GB")

    # Step 5: Generate images
    print(f"\n5. Generating images ({len(trials)} trials × {NUM_VARIATIONS} variations)...")

    generator = torch.Generator(device=DEVICE)
    results_log = []

    for i, (trial, pred) in enumerate(zip(trials, predictions)):
        true_synset = trial["label"]
        pred_synset = pred["predicted"]
        confidence = pred["confidence"]

        # Use predicted class for the prompt (this is what the brain "saw")
        prompt = synset_to_prompt(pred_synset)

        # Also generate with true class for comparison
        true_prompt = synset_to_prompt(true_synset)

        results_log.append({
            "trial": i,
            "true_class": true_synset,
            "pred_class": pred_synset,
            "correct": pred_synset == true_synset,
            "confidence": confidence,
            "pred_prompt": prompt,
            "true_prompt": true_prompt,
        })

        for j in range(NUM_VARIATIONS):
            seed = 42 + i * NUM_VARIATIONS + j
            generator.manual_seed(seed)

            # Generate from EEG-predicted class
            result = pipe(
                prompt=f"high quality photo, {prompt}",
                negative_prompt="blurry, low quality, distorted, ugly",
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
            )
            img = result.images[0]
            fname = f"t{i:03d}_pred_{pred_synset}_v{j}.png"
            img.save(os.path.join(OUTPUT_DIR, fname))

            # Also generate from true class (for comparison, only v0)
            if j == 0:
                generator.manual_seed(seed)
                result = pipe(
                    prompt=f"high quality photo, {true_prompt}",
                    negative_prompt="blurry, low quality, distorted, ugly",
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=generator,
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                )
                img_true = result.images[0]
                fname_true = f"t{i:03d}_true_{true_synset}_v0.png"
                img_true.save(os.path.join(OUTPUT_DIR, fname_true))

        if (i + 1) % 5 == 0 or i == 0:
            match = "✓" if pred_synset == true_synset else "✗"
            print(f"   [{i+1}/{len(trials)}] {match} true={true_synset} pred={pred_synset} conf={confidence:.3f}")

    # Save results log
    with open(os.path.join(OUTPUT_DIR, "generation_log.json"), "w") as f:
        json.dump(results_log, f, indent=2)

    correct = sum(1 for r in results_log if r["correct"])
    print(f"\n   Class prediction accuracy: {correct}/{len(results_log)} ({100*correct/len(results_log):.1f}%)")

    # Step 6: Create comparison grids
    print("\n6. Creating comparison grids...")
    from torchvision import transforms
    from torchvision.utils import save_image

    # Grid: predicted images
    pred_imgs = []
    for i in range(min(16, len(trials))):
        pred_synset = predictions[i]["predicted"]
        fname = f"t{i:03d}_pred_{pred_synset}_v0.png"
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            pred_imgs.append(transforms.ToTensor()(img) * 2 - 1)

    if pred_imgs:
        grid = torch.stack(pred_imgs)
        save_image(grid, os.path.join(OUTPUT_DIR, "grid_predicted.png"),
                   nrow=4, normalize=True, value_range=(-1, 1))

    # Grid: true class images
    true_imgs = []
    for i in range(min(16, len(trials))):
        true_synset = trials[i]["label"]
        fname = f"t{i:03d}_true_{true_synset}_v0.png"
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            true_imgs.append(transforms.ToTensor()(img) * 2 - 1)

    if true_imgs:
        grid = torch.stack(true_imgs)
        save_image(grid, os.path.join(OUTPUT_DIR, "grid_true_class.png"),
                   nrow=4, normalize=True, value_range=(-1, 1))

    print(f"\nDone! Images saved to {OUTPUT_DIR}/")
    print(f"  - Predicted class images: t*_pred_*.png")
    print(f"  - True class images:      t*_true_*.png (for comparison)")
    print(f"  - Grids:                  grid_predicted.png, grid_true_class.png")
    print(f"  - Log:                    generation_log.json")


if __name__ == "__main__":
    main()
