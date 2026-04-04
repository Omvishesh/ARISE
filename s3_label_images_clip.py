"""
Phase 3 — Stimulus Emotion Classification
Determine the emotional tone of each stimulus image via zero-shot CLIP classification.

Strategy: For each image, compute CLIP similarity against emotion-anchored prompts
that reference the actual object class. This captures the emotional reaction to
seeing the specific object, not just generic visual sentiment.

Input:  EEG-ImageNet/images/{synset_id}/{filename}.JPEG
Output: image_stimulus_labels.json
"""

import os
import json
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
from collections import Counter

# ─── Config ───────────────────────────────────────────────────────────────────

IMAGES_DIR = "EEG-ImageNet/images"
IMAGE_LIST = "EEG-ImageNet/image_filenames.txt"
SYNSET_LIST = "EEG-ImageNet/synset_ids.txt"
OUTPUT_PATH = "image_stimulus_labels.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP_MODEL = "openai/clip-vit-base-patch32"
BATCH_SIZE = 64

CLASS_NAMES = ["Positive", "Neutral", "Negative"]

# Synset ID → human-readable short name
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


def build_emotion_prompts(class_name):
    """Build emotion-anchored prompts using the object's class name."""
    return {
        "Positive": [
            f"A cute, beautiful, or heartwarming photo of a {class_name}",
            f"A {class_name} that makes people feel happy, warm, or delighted",
            f"An adorable, pleasant, or joyful image of a {class_name}",
            f"A {class_name} photographed in a bright, cheerful, appealing way",
        ],
        "Neutral": [
            f"A plain, ordinary photo of a {class_name}",
            f"A {class_name} shown in a factual, informational way",
            f"A standard, unremarkable image of a {class_name}",
            f"A {class_name} photographed in a typical, everyday setting",
        ],
        "Negative": [
            f"A scary, threatening, or disturbing photo of a {class_name}",
            f"A {class_name} that makes people feel afraid, sad, or uncomfortable",
            f"A dark, ominous, or unsettling image of a {class_name}",
            f"A {class_name} photographed in a gloomy, menacing, or dangerous way",
        ],
    }


def main():
    print(f"Device: {DEVICE}")

    # Load CLIP
    print(f"Loading CLIP model: {CLIP_MODEL}")
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model.eval()
    print("CLIP loaded.")

    # Load synset list
    with open(SYNSET_LIST) as f:
        synsets = [l.strip() for l in f if l.strip()]

    # Pre-compute text embeddings per synset
    print("Computing text embeddings per class...")
    synset_text_features = {}  # synset_id → (3, 512) tensor

    for synset_id in synsets:
        class_name = SYNSET_NAMES.get(synset_id, "object")
        prompts = build_emotion_prompts(class_name)

        class_embeddings = []
        for emo in CLASS_NAMES:
            inputs = processor(
                text=prompts[emo], return_tensors="pt", padding=True
            ).to(DEVICE)
            with torch.no_grad():
                text_emb = model.get_text_features(**inputs)
                if not isinstance(text_emb, torch.Tensor):
                    text_emb = text_emb.pooler_output
                text_emb = F.normalize(text_emb, dim=-1)
                # Average across prompts for this emotion
                avg_emb = F.normalize(text_emb.mean(dim=0), dim=-1)
                class_embeddings.append(avg_emb)

        synset_text_features[synset_id] = torch.stack(class_embeddings)  # (3, 512)

    print(f"  Text embeddings ready for {len(synset_text_features)} synsets")

    # Load image list
    with open(IMAGE_LIST) as f:
        image_filenames = [l.strip() for l in f if l.strip()]
    print(f"Total images to classify: {len(image_filenames)}")

    # Group images by synset for efficient batching
    synset_images = {}
    missing = []
    for fname in image_filenames:
        synset = fname.split("_")[0]
        path = os.path.join(IMAGES_DIR, synset, fname)
        if os.path.exists(path):
            if synset not in synset_images:
                synset_images[synset] = []
            synset_images[synset].append((fname, path))
        else:
            missing.append(fname)

    total_found = sum(len(v) for v in synset_images.values())
    print(f"Found: {total_found}, Missing: {len(missing)}")

    # Classify per synset
    results = {}

    for synset_id in tqdm(sorted(synset_images.keys()), desc="Classifying"):
        items = synset_images[synset_id]
        text_features = synset_text_features[synset_id]  # (3, 512)

        # Process in batches
        for batch_start in range(0, len(items), BATCH_SIZE):
            batch = items[batch_start:batch_start + BATCH_SIZE]
            fnames = [b[0] for b in batch]
            paths = [b[1] for b in batch]

            images = []
            valid_fnames = []
            for fname, path in zip(fnames, paths):
                try:
                    img = Image.open(path).convert("RGB")
                    images.append(img)
                    valid_fnames.append(fname)
                except Exception as e:
                    print(f"  Error loading {path}: {e}")

            if not images:
                continue

            inputs = processor(images=images, return_tensors="pt", padding=True).to(DEVICE)
            with torch.no_grad():
                image_emb = model.get_image_features(**inputs)
                if not isinstance(image_emb, torch.Tensor):
                    image_emb = image_emb.pooler_output
                image_emb = F.normalize(image_emb, dim=-1)  # (batch, 512)

                # Cosine similarity with synset-specific emotion embeddings
                similarities = image_emb @ text_features.T  # (batch, 3)
                # Use CLIP's logit scale (typically ~100) for proper calibration
                probs = F.softmax(similarities / 0.01, dim=-1)
                preds = probs.argmax(dim=-1)

            for j, fname in enumerate(valid_fnames):
                pred = int(preds[j])
                results[fname] = {
                    "synset": synset_id,
                    "class_name": SYNSET_NAMES.get(synset_id, "unknown"),
                    "image_emotion": CLASS_NAMES[pred],
                    "image_emotion_id": pred,
                    "confidence": round(float(probs[j, pred]), 4),
                    "probs": {
                        CLASS_NAMES[c]: round(float(probs[j, c]), 4)
                        for c in range(len(CLASS_NAMES))
                    },
                }

    # Save
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Classified: {len(results)} images")
    print(f"Missing (not downloaded): {len(missing)}")
    print(f"Saved to: {OUTPUT_PATH}")

    # Distribution
    emotion_dist = Counter(v["image_emotion"] for v in results.values())
    print(f"\nImage emotion distribution:")
    for emo in CLASS_NAMES:
        count = emotion_dist.get(emo, 0)
        pct = count / len(results) * 100 if results else 0
        print(f"  {emo}: {count} ({pct:.1f}%)")

    # Per-synset summary
    print(f"\nPer-synset breakdown:")
    synset_emotions = {}
    for v in results.values():
        syn = v["synset"]
        if syn not in synset_emotions:
            synset_emotions[syn] = []
        synset_emotions[syn].append(v["image_emotion"])

    for syn in sorted(synset_emotions.keys()):
        dist = Counter(synset_emotions[syn])
        total = sum(dist.values())
        dominant = dist.most_common(1)[0]
        name = SYNSET_NAMES.get(syn, "?")
        parts = ", ".join(f"{e}: {c}" for e, c in sorted(dist.items()))
        print(f"  {syn} ({name:20s}, {total:2d} imgs): {parts}  → {dominant[0]}")


if __name__ == "__main__":
    main()
