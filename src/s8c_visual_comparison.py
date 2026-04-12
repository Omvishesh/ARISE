"""
Phase 8c — Visual Class Accuracy & Side-by-Side Comparison

For each generation approach, this script:
1. Uses CLIP to classify each generated image into the 80 classes
2. Reports CLIP-based class accuracy (what does the image actually look like?)
3. Creates side-by-side comparison grids: original stimulus | generated | true-class SD

This is different from encoder prediction accuracy — it measures whether
the GENERATED IMAGE looks like the right class, not whether the encoder
predicted the right class.

Input:  generated_images/sd_approach*/, EEG-ImageNet/images/
Output: visual_comparison/ (grids + report)
"""

import os
import sys
import gc
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from collections import defaultdict

sys.stdout.reconfigure(line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_DIR = "EEG-ImageNet/images"
OUTPUT_DIR = "visual_comparison"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"

# Approaches to evaluate
APPROACHES = {
    "approach2_weighted_v1": {
        "dir": "generated_images/sd_approach2_weighted",
        "log": "generated_images/sd_approach2_weighted/generation_log.json",
        "label": "V1 Weighted Prompt",
    },
    "approach2_refined": {
        "dir": "generated_images/sd_approach2_refined",
        "log": "generated_images/sd_approach2_refined/generation_log.json",
        "label": "V2 Refined Prompt",
    },
    "approach4_ipadapter": {
        "dir": "generated_images/sd_approach4_ipadapter_refined",
        "log": "generated_images/sd_approach4_ipadapter_refined/generation_log.json",
        "label": "V2 IP-Adapter",
    },
}

SYNSET_NAMES = {
    "n07758680": "apple", "n07749192": "lemon", "n12144580": "corn",
    "n07740461": "mango", "n07753275": "pineapple", "n07772935": "guacamole",
    "n07756951": "croissant", "n07745940": "strawberry", "n02701002": "ambulance",
    "n02901620": "bathrobe", "n04465666": "tricycle", "n03790512": "motorcycle",
    "n03845190": "notebook", "n03690473": "loafer", "n03384352": "forklift",
    "n04389033": "tank", "n02107142": "doberman", "n02099601": "golden retriever",
    "n02112826": "norwich terrier", "n02110185": "siberian husky",
    "n02106166": "border collie", "n02106550": "rottweiler",
    "n02099712": "labrador retriever", "n02111889": "samoyed",
    "n02992211": "cello", "n03838899": "oboe", "n03372029": "flute",
    "n04487394": "trombone", "n03884397": "panpipe", "n04249415": "snorkel",
    "n03495258": "harp", "n02672831": "accordion", "n02643566": "lionfish",
    "n01443537": "goldfish", "n01456756": "newt", "n01494475": "hammerhead shark",
    "n01496331": "electric ray", "n02655020": "pufferfish",
    "n01484850": "great white shark", "n02630281": "sea anemone",
    "n03590841": "jack-o-lantern", "n02124075": "cat", "n11939491": "daisy",
    "n04120489": "running shoe", "n03982430": "pool table",
    "n03877472": "pajamas", "n03445777": "golf ball", "n03792972": "mountain tent",
    "n02992529": "cellphone", "n03100240": "convertible",
    "n03272010": "electric guitar", "n03888257": "parachute",
    "n07753592": "banana", "n02281787": "butterfly", "n04044716": "radio telescope",
    "n02906734": "broom", "n03272562": "electric locomotive",
    "n02510455": "giant panda", "n13054560": "mushroom", "n07873807": "pizza",
    "n03773504": "missile", "n02607072": "clownfish", "n03063599": "coffee mug",
    "n04086273": "revolver", "n03180011": "desktop computer",
    "n03584829": "iron", "n03775071": "mitten", "n03709823": "mailbag",
    "n02389026": "horse", "n02951358": "canoe", "n02106662": "german shepherd",
    "n03452741": "grand piano", "n03376595": "folding chair",
    "n03792782": "mountain bike", "n02492035": "capuchin monkey",
    "n03197337": "digital watch", "n02504458": "african elephant",
    "n03297495": "espresso maker", "n02690373": "airliner",
    "n04069434": "reflex camera",
}


def get_synset_name(synset):
    return SYNSET_NAMES.get(synset, synset)


def get_original_image(synset):
    """Get the first available original stimulus image for a synset."""
    synset_dir = os.path.join(IMAGE_DIR, synset)
    if not os.path.isdir(synset_dir):
        return None
    imgs = sorted([f for f in os.listdir(synset_dir) if f.endswith(".JPEG")])
    if imgs:
        return os.path.join(synset_dir, imgs[0])
    return None


def clip_classify_image(img_path, model, processor, class_embeds, synset_list):
    """Classify a generated image using CLIP against all 80 class text embeddings."""
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception:
        return None, None, None

    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        img_feat = model.get_image_features(**inputs)
        img_feat = F.normalize(img_feat, dim=-1)

    sims = (img_feat @ class_embeds.T).squeeze(0)
    top5_idx = sims.topk(5).indices.cpu().tolist()
    top5_sims = sims.topk(5).values.cpu().tolist()

    return synset_list[top5_idx[0]], top5_idx, top5_sims


def create_comparison_grid(approach_name, approach_info, trial_log, clip_results, n_show=20):
    """Create a side-by-side grid: original | generated | true-class SD reference."""
    cell_size = 200
    padding = 5
    header_height = 30
    cols = 4  # original, generated, true-class ref, info text
    rows = min(n_show, len(trial_log))

    width = cols * cell_size + (cols + 1) * padding
    height = rows * (cell_size + header_height) + (rows + 1) * padding + 40  # title

    grid = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    # Title
    draw.text((10, 10), f"{approach_info['label']} — Class Comparison", fill=(0, 0, 0))

    # Column headers
    col_headers = ["Original Stimulus", "Generated (EEG)", "True-Class SD", "Class Info"]
    for c, header in enumerate(col_headers):
        x = padding + c * (cell_size + padding)
        draw.text((x + 5, 35), header, fill=(80, 80, 80))

    for r in range(rows):
        trial = trial_log[r]
        true_synset = trial["true_class"]
        true_name = get_synset_name(true_synset)
        clip_pred = clip_results[r]

        y = 40 + padding + r * (cell_size + header_height + padding)

        # Col 0: Original stimulus image
        orig_path = get_original_image(true_synset)
        if orig_path and os.path.exists(orig_path):
            orig = Image.open(orig_path).convert("RGB").resize((cell_size, cell_size))
            grid.paste(orig, (padding, y + header_height))

        # Col 1: Generated image
        gen_path = os.path.join(approach_info["dir"], f"t{r:03d}_pred_v0.png")
        if os.path.exists(gen_path):
            gen = Image.open(gen_path).convert("RGB").resize((cell_size, cell_size))
            grid.paste(gen, (padding + cell_size + padding, y + header_height))

        # Col 2: True-class SD reference
        import glob as globmod
        true_pattern = os.path.join(approach_info["dir"], f"t{r:03d}_true_*_v0.png")
        true_files = globmod.glob(true_pattern)
        if true_files:
            true_img = Image.open(true_files[0]).convert("RGB").resize((cell_size, cell_size))
            grid.paste(true_img, (padding + 2 * (cell_size + padding), y + header_height))

        # Col 3: Class info text
        x_text = padding + 3 * (cell_size + padding) + 5
        clip_name = get_synset_name(clip_pred["clip_top1"]) if clip_pred else "?"
        match_encoder = "Y" if trial.get("correct", trial.get("correct_top1", False)) else "N"
        match_clip = "Y" if clip_pred and clip_pred["clip_top1"] == true_synset else "N"

        info_lines = [
            f"True: {true_name}",
            f"CLIP sees: {clip_name}",
            f"Enc match: {match_encoder}",
            f"CLIP match: {match_clip}",
        ]
        for li, line in enumerate(info_lines):
            color = (0, 128, 0) if "Y" in line.split(": ")[-1] else (180, 0, 0) if "N" in line.split(": ")[-1] else (0, 0, 0)
            draw.text((x_text, y + header_height + 10 + li * 20), line, fill=color)

    out_path = os.path.join(OUTPUT_DIR, f"comparison_{approach_name}.png")
    grid.save(out_path)
    print(f"    Saved: {out_path}")
    return out_path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print("=" * 70)
    print("  Visual Class Accuracy & Comparison")
    print("=" * 70)

    # Load CLIP for classification
    print("\nLoading CLIP model...")
    from transformers import CLIPProcessor, CLIPModel
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    # Build class text embeddings for all 80 synsets
    synset_list = sorted(SYNSET_NAMES.keys())
    prompts = [f"a photo of a {SYNSET_NAMES[s]}" for s in synset_list]
    print(f"  Building text embeddings for {len(synset_list)} classes...")

    text_inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        class_embeds = model.get_text_features(**text_inputs)
        class_embeds = F.normalize(class_embeds, dim=-1)

    # Evaluate each approach
    summary = {}
    for approach_name, approach_info in APPROACHES.items():
        print(f"\n{'='*70}")
        print(f"  {approach_info['label']} ({approach_name})")
        print(f"{'='*70}")

        log_path = approach_info["log"]
        if not os.path.exists(log_path):
            print(f"  Log not found: {log_path}, skipping")
            continue

        with open(log_path) as f:
            trial_log = json.load(f)

        # CLIP-classify each generated image
        clip_results = []
        clip_top1_correct = 0
        clip_top5_correct = 0
        encoder_top1_correct = 0

        for i, trial in enumerate(trial_log):
            true_synset = trial["true_class"]
            gen_path = os.path.join(approach_info["dir"], f"t{i:03d}_pred_v0.png")

            if os.path.exists(gen_path):
                clip_top1, top5_idx, top5_sims = clip_classify_image(
                    gen_path, model, processor, class_embeds, synset_list)

                clip_correct_1 = clip_top1 == true_synset
                clip_correct_5 = true_synset in [synset_list[j] for j in top5_idx] if top5_idx else False

                if clip_correct_1:
                    clip_top1_correct += 1
                if clip_correct_5:
                    clip_top5_correct += 1

                clip_results.append({
                    "clip_top1": clip_top1,
                    "clip_top5": [synset_list[j] for j in top5_idx] if top5_idx else [],
                    "clip_correct_1": clip_correct_1,
                    "clip_correct_5": clip_correct_5,
                })
            else:
                clip_results.append(None)

            # Encoder prediction accuracy
            if trial.get("correct", trial.get("correct_top1", False)):
                encoder_top1_correct += 1

        n = len(trial_log)
        print(f"\n  Encoder prediction Top-1: {encoder_top1_correct}/{n} "
              f"({100*encoder_top1_correct/n:.1f}%)")
        print(f"  CLIP visual Top-1:        {clip_top1_correct}/{n} "
              f"({100*clip_top1_correct/n:.1f}%)")
        print(f"  CLIP visual Top-5:        {clip_top5_correct}/{n} "
              f"({100*clip_top5_correct/n:.1f}%)")

        # Per-trial detail
        print(f"\n  {'#':>3} {'True Class':>20} {'Enc Pred':>20} {'CLIP Sees':>20} {'Enc':>4} {'CLIP':>4}")
        print(f"  {'-'*75}")
        for i, trial in enumerate(trial_log):
            true_name = get_synset_name(trial["true_class"])
            enc_pred = trial.get("pred_top1", trial.get("pred_class", "?"))
            enc_name = get_synset_name(enc_pred)
            clip_name = get_synset_name(clip_results[i]["clip_top1"]) if clip_results[i] else "?"
            enc_match = "Y" if trial.get("correct", trial.get("correct_top1", False)) else ""
            clip_match = "Y" if clip_results[i] and clip_results[i]["clip_correct_1"] else ""
            print(f"  {i:3d} {true_name:>20} {enc_name:>20} {clip_name:>20} {enc_match:>4} {clip_match:>4}")

        summary[approach_name] = {
            "label": approach_info["label"],
            "encoder_top1": encoder_top1_correct,
            "clip_top1": clip_top1_correct,
            "clip_top5": clip_top5_correct,
            "total": n,
        }

        # Create comparison grid
        print(f"\n  Creating comparison grid...")
        create_comparison_grid(approach_name, approach_info, trial_log, clip_results)

    # Final summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY — Class Accuracy Comparison")
    print(f"{'='*70}")
    print(f"  {'Approach':<30} {'Enc Top-1':>10} {'CLIP Top-1':>11} {'CLIP Top-5':>11}")
    print(f"  {'-'*65}")
    for name, s in summary.items():
        n = s["total"]
        print(f"  {s['label']:<30} {s['encoder_top1']:>3}/{n} ({100*s['encoder_top1']/n:4.1f}%) "
              f"{s['clip_top1']:>3}/{n} ({100*s['clip_top1']/n:4.1f}%) "
              f"{s['clip_top5']:>3}/{n} ({100*s['clip_top5']/n:4.1f}%)")

    # Save
    with open(os.path.join(OUTPUT_DIR, "visual_comparison_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
