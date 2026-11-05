"""
Phase 8 — Emotion Alignment Evaluation

Evaluates whether generated images preserve the emotional content of the
original brain signals. This is the core research question:

    "Does the brain's emotional state during perception get preserved
     in the reconstructed image?"

For each generated image, we:
1. Classify its emotion via CLIP (same method as Phase 3)
2. Compare with the brain emotion from the EEG trial (Phase 2)
3. Measure alignment accuracy and compare to the stimulus-agreement baseline (Phase 4: 42%,
   an automatic CLIP-based agreement measure — not a human-subject study)

We evaluate all three generation approaches + the baseline.

Input:  generated_images/*, eeg_imagenet_emotions.json, image_stimulus_labels.json
Output: emotion_alignment_results.json, console report
"""

import os
import sys
import json
import glob as globmod
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from collections import Counter, defaultdict
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLASS_NAMES = ["Positive", "Neutral", "Negative"]

BRAIN_EMOTIONS_PATH = "eeg_imagenet_emotions.json"
IMAGE_EMOTIONS_PATH = "image_stimulus_labels.json"
BASELINE_PATH = "baseline_alignment_results.json"
OUTPUT_PATH = "emotion_alignment_results.json"

# All approaches to evaluate
APPROACHES = {
    "baseline": {
        "dir": "generated_images/sd_from_eeg",
        "pred_pattern": "t{:03d}_pred_*_v0.png",
        "true_pattern": "t{:03d}_true_*_v0.png",
        "log": "generated_images/sd_from_eeg/generation_log.json",
    },
    "approach2_weighted": {
        "dir": "generated_images/sd_approach2_weighted",
        "pred_pattern": "t{:03d}_pred_v0.png",
        "true_pattern": "t{:03d}_true_*_v0.png",
        "log": "generated_images/sd_approach2_weighted/generation_log.json",
    },
    "approach3_retrieval": {
        "dir": "generated_images/sd_approach3_retrieval",
        "pred_pattern": "t{:03d}_pred_v0.png",
        "true_pattern": "t{:03d}_true_*_v0.png",
        "log": "generated_images/sd_approach3_retrieval/generation_log.json",
    },
}

# Synset → class name mapping (same as Phase 3)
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


def build_generic_emotion_prompts():
    """Build generic (class-agnostic) emotion prompts for generated images."""
    return {
        "Positive": [
            "A photo that evokes happiness, warmth, or delight",
            "A pleasant, beautiful, or heartwarming image",
            "An image that makes people feel positive and cheerful",
            "A bright, joyful, appealing photograph",
        ],
        "Neutral": [
            "A plain, ordinary, factual photograph",
            "An unremarkable, standard image",
            "A photo that is neither happy nor sad, just informational",
            "A typical, everyday, mundane image",
        ],
        "Negative": [
            "A photo that evokes fear, sadness, or discomfort",
            "A dark, threatening, or disturbing image",
            "An image that makes people feel uneasy or afraid",
            "A gloomy, ominous, or menacing photograph",
        ],
    }


def classify_image_emotion(image_path, model, processor, text_features_generic,
                           text_features_by_synset=None, synset=None):
    """Classify a single image's emotion using CLIP zero-shot."""
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception:
        return None

    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        img_features = model.get_image_features(**inputs)
        img_features = F.normalize(img_features, dim=-1)

    # Use class-specific prompts if synset is known, else generic
    if synset and text_features_by_synset and synset in text_features_by_synset:
        text_features = text_features_by_synset[synset]
    else:
        text_features = text_features_generic

    sims = (img_features @ text_features.T).squeeze(0)
    probs = F.softmax(sims * 100, dim=-1)  # temperature scaling
    pred_id = probs.argmax().item()

    return {
        "emotion": CLASS_NAMES[pred_id],
        "emotion_id": pred_id,
        "confidence": probs[pred_id].item(),
        "probs": {CLASS_NAMES[j]: probs[j].item() for j in range(3)},
    }


def get_brain_emotion_for_trial(subject_id, synset, trial_index_in_class,
                                brain_emotions):
    """Find the brain emotion for a specific trial."""
    # Find trials matching this subject and synset
    matching = []
    for key, val in brain_emotions.items():
        if val["subject"] == subject_id and val["synset"] == synset:
            matching.append(val)

    if trial_index_in_class < len(matching):
        return matching[trial_index_in_class]
    elif matching:
        return matching[0]
    return None


def main():
    print(f"Device: {DEVICE}")
    print("=" * 70)
    print("Phase 8 — Emotion Alignment Evaluation")
    print("=" * 70)

    # Load brain emotions
    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)
    print(f"\nBrain emotion labels: {len(brain_emotions)} trials")

    # Load original image emotions
    with open(IMAGE_EMOTIONS_PATH) as f:
        image_emotions = json.load(f)
    print(f"Image emotion labels: {len(image_emotions)} images")

    # Load baseline
    with open(BASELINE_PATH) as f:
        baseline = json.load(f)
    print(f"Stimulus-agreement baseline: accuracy={baseline['overall_accuracy']:.1%}, "
          f"macro_F1={baseline['macro_f1']:.4f}")

    # Load CLIP
    print(f"\nLoading CLIP model: {CLIP_MODEL}")
    from transformers import CLIPProcessor, CLIPModel
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model.eval()

    # Pre-compute text features
    print("Computing text features...")

    # Generic prompts (for generated images where class may be wrong)
    generic_prompts = build_generic_emotion_prompts()
    generic_features = []
    for emo in CLASS_NAMES:
        inputs = processor(text=generic_prompts[emo], return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            emb = model.get_text_features(**inputs)
            emb = F.normalize(emb, dim=-1)
            generic_features.append(F.normalize(emb.mean(dim=0), dim=-1))
    text_features_generic = torch.stack(generic_features)  # (3, 512)

    # Class-specific prompts
    text_features_by_synset = {}
    for synset_id in SYNSET_NAMES:
        class_name = SYNSET_NAMES[synset_id]
        prompts = build_emotion_prompts(class_name)
        class_features = []
        for emo in CLASS_NAMES:
            inputs = processor(text=prompts[emo], return_tensors="pt", padding=True).to(DEVICE)
            with torch.no_grad():
                emb = model.get_text_features(**inputs)
                emb = F.normalize(emb, dim=-1)
                class_features.append(F.normalize(emb.mean(dim=0), dim=-1))
        text_features_by_synset[synset_id] = torch.stack(class_features)

    print(f"  Generic + {len(text_features_by_synset)} class-specific prompt sets ready")

    # Evaluate each approach
    all_results = {}

    for approach_name, approach_cfg in APPROACHES.items():
        print(f"\n{'='*70}")
        print(f"Evaluating: {approach_name}")
        print(f"{'='*70}")

        if not os.path.exists(approach_cfg["log"]):
            print(f"  Skipping — log not found: {approach_cfg['log']}")
            continue

        with open(approach_cfg["log"]) as f:
            gen_log = json.load(f)

        # Determine subject ID from encoder checkpoint
        subject_id = 8  # Our best encoder is subject 8

        pred_brain_labels = []  # brain emotion for each trial
        pred_gen_labels = []    # generated image emotion
        true_gen_labels = []    # true-class image emotion
        orig_image_labels = []  # original stimulus image emotion

        trial_details = []

        for entry in gen_log:
            trial_idx = entry["trial"]
            true_synset = entry["true_class"]

            # Find predicted image
            pred_pattern = approach_cfg["pred_pattern"].format(trial_idx)
            pred_files = globmod.glob(os.path.join(approach_cfg["dir"], pred_pattern))
            if not pred_files:
                continue

            # Find true-class image
            true_pattern = approach_cfg["true_pattern"].format(trial_idx)
            true_files = globmod.glob(os.path.join(approach_cfg["dir"], true_pattern))

            # Get brain emotion for this trial
            # Trial index within its class: trial_idx // 2 gives class index,
            # trial_idx % 2 gives which trial within that class
            trial_within_class = trial_idx % 2
            brain_emo = get_brain_emotion_for_trial(
                subject_id, true_synset, trial_within_class, brain_emotions)

            if brain_emo is None:
                continue

            # Classify predicted image emotion (use generic prompts since class may be wrong)
            pred_emo = classify_image_emotion(
                pred_files[0], model, processor, text_features_generic)

            # Also classify with class-specific prompts for the TRUE class
            pred_emo_classaware = classify_image_emotion(
                pred_files[0], model, processor, text_features_generic,
                text_features_by_synset, true_synset)

            # Classify true-class reference image
            true_emo = None
            if true_files:
                true_emo = classify_image_emotion(
                    true_files[0], model, processor, text_features_generic,
                    text_features_by_synset, true_synset)

            # Get original stimulus image emotion from Phase 3
            # Find image name pattern for this trial
            orig_emo = None
            for img_name, img_data in image_emotions.items():
                if img_data["synset"] == true_synset:
                    orig_emo = img_data
                    break

            if pred_emo is None:
                continue

            pred_brain_labels.append(brain_emo["brain_emotion_id"])
            pred_gen_labels.append(pred_emo["emotion_id"])
            if true_emo:
                true_gen_labels.append(true_emo["emotion_id"])
            if orig_emo:
                orig_image_labels.append(orig_emo["image_emotion_id"])

            detail = {
                "trial": trial_idx,
                "true_class": true_synset,
                "brain_emotion": brain_emo["brain_emotion"],
                "brain_emotion_id": brain_emo["brain_emotion_id"],
                "generated_emotion": pred_emo["emotion"],
                "generated_emotion_id": pred_emo["emotion_id"],
                "generated_probs": pred_emo["probs"],
                "gen_classaware_emotion": pred_emo_classaware["emotion"] if pred_emo_classaware else None,
            }
            if true_emo:
                detail["true_ref_emotion"] = true_emo["emotion"]
                detail["true_ref_emotion_id"] = true_emo["emotion_id"]
            trial_details.append(detail)

        if not pred_brain_labels:
            print("  No valid trials found")
            continue

        # Compute metrics
        n = len(pred_brain_labels)
        brain_arr = np.array(pred_brain_labels)
        gen_arr = np.array(pred_gen_labels)

        # 1. Generated vs Brain alignment
        gen_brain_acc = accuracy_score(brain_arr, gen_arr)
        gen_brain_f1 = f1_score(brain_arr, gen_arr, average="macro", zero_division=0)
        gen_brain_cm = confusion_matrix(brain_arr, gen_arr, labels=[0, 1, 2])

        print(f"\n  --- Generated Image vs Brain Emotion ({n} trials) ---")
        print(f"  Accuracy:  {gen_brain_acc:.1%}")
        print(f"  Macro F1:  {gen_brain_f1:.4f}")
        print(f"  Confusion matrix (rows=brain, cols=generated):")
        print(f"              {'Pos':>6} {'Neu':>6} {'Neg':>6}")
        for i, row_label in enumerate(CLASS_NAMES):
            row = gen_brain_cm[i]
            print(f"    {row_label:>8}: {row[0]:>6} {row[1]:>6} {row[2]:>6}")

        # 2. True-class reference vs Brain (should approximate the stimulus-agreement baseline)
        if true_gen_labels:
            true_arr = np.array(true_gen_labels[:n])
            true_brain_acc = accuracy_score(brain_arr[:len(true_arr)], true_arr)
            true_brain_f1 = f1_score(brain_arr[:len(true_arr)], true_arr,
                                     average="macro", zero_division=0)
            print(f"\n  --- True-Class Reference vs Brain ---")
            print(f"  Accuracy:  {true_brain_acc:.1%}")
            print(f"  Macro F1:  {true_brain_f1:.4f}")
        else:
            true_brain_acc = None
            true_brain_f1 = None

        # 3. Distribution analysis
        brain_dist = Counter(brain_arr.tolist())
        gen_dist = Counter(gen_arr.tolist())
        print(f"\n  --- Emotion Distribution ---")
        print(f"  Brain:     Pos={brain_dist.get(0,0)}, Neu={brain_dist.get(1,0)}, Neg={brain_dist.get(2,0)}")
        print(f"  Generated: Pos={gen_dist.get(0,0)}, Neu={gen_dist.get(1,0)}, Neg={gen_dist.get(2,0)}")

        # 4. Per-emotion accuracy
        print(f"\n  --- Per-Emotion Alignment ---")
        for emo_id, emo_name in enumerate(CLASS_NAMES):
            mask = brain_arr == emo_id
            if mask.sum() > 0:
                emo_acc = (gen_arr[mask] == emo_id).mean()
                print(f"    {emo_name}: {emo_acc:.1%} ({mask.sum()} trials)")

        # Store results
        all_results[approach_name] = {
            "n_trials": n,
            "gen_vs_brain_accuracy": gen_brain_acc,
            "gen_vs_brain_macro_f1": gen_brain_f1,
            "gen_vs_brain_confusion_matrix": gen_brain_cm.tolist(),
            "true_ref_vs_brain_accuracy": true_brain_acc,
            "true_ref_vs_brain_macro_f1": true_brain_f1,
            "brain_distribution": {CLASS_NAMES[k]: v for k, v in brain_dist.items()},
            "gen_distribution": {CLASS_NAMES[k]: v for k, v in gen_dist.items()},
            "trial_details": trial_details,
        }

    # ─── Summary ──────────────────────────────────────────────────────────────

    print(f"\n{'='*70}")
    print("SUMMARY — Emotion Alignment Comparison")
    print(f"{'='*70}")
    print(f"\n  Stimulus-agreement baseline (Phase 4):  Acc={baseline['overall_accuracy']:.1%}, "
          f"F1={baseline['macro_f1']:.4f}")

    print(f"\n  {'Approach':<25} {'Acc':>8} {'F1':>8} {'Trials':>8}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'Stimulus-agree. baseline':<25} {baseline['overall_accuracy']:>7.1%} "
          f"{baseline['macro_f1']:>8.4f} {baseline['n_matched_trials']:>8}")

    for name, res in all_results.items():
        print(f"  {name:<25} {res['gen_vs_brain_accuracy']:>7.1%} "
              f"{res['gen_vs_brain_macro_f1']:>8.4f} {res['n_trials']:>8}")

    # Save
    output = {
        "human_baseline": {
            "accuracy": baseline["overall_accuracy"],
            "macro_f1": baseline["macro_f1"],
            "n_trials": baseline["n_matched_trials"],
        },
        "approaches": {k: {kk: vv for kk, vv in v.items() if kk != "trial_details"}
                       for k, v in all_results.items()},
        "trial_details": {k: v["trial_details"] for k, v in all_results.items()},
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
