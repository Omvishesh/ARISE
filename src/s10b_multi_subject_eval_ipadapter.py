"""
Phase 10b — Multi-Subject Generation + Evaluation (IP-Adapter / V2b path)

Generates images for ALL 16 subjects using the V2b pipeline (refined embedding -> IP-Adapter,
s7e's approach) and evaluates emotion alignment + class accuracy per subject, exactly mirroring
s10_multi_subject_eval.py's (V2a, refined weighted prompt) structure so the two are directly
comparable. V2b is currently only validated on Subject 8 / 40 trials (52.5% emotion accuracy) —
this script answers next_iteration_plan.md item 1: does that hold up across all 16 subjects?

Unlike s7e (which generates NUM_VARIATIONS=3 IP-Adapter images + 1 true-class text-prompt
reference per trial, i.e. 4 SD calls/trial), this script generates 1 image/trial — matching
s10's compute scale exactly, so the two multi-subject runs are comparable in both protocol and
cost. The true-class reference grids s7e produces are a visualization aid, not needed for the
emotion/class accuracy numbers this script reports.

Pipeline per subject:
  EEG -> original encoder -> refinement net -> project to ViT-H/14 (1024D) -> IP-Adapter -> SD v1.5
  -> emotion eval (CLIP zero-shot) + class accuracy

Input:  checkpoints/eeg_clip_encoder_sub{0-15}.pt
        checkpoints/diffusion_prior_sub{0-15}.pt
        checkpoints/clip_projection_b32_to_h14.pt (shared, not per-subject)
        EEG-ImageNet/dataset/*.pth
Output: generated_images/multi_subject_ipadapter/sub{N}/
        multi_subject_results_ipadapter.json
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
OUTPUT_BASE = "generated_images/multi_subject_ipadapter"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
IP_ADAPTER_SCALE = 0.8
NUM_VARIATIONS = 1        # matches s10's scale (not s7e's 3) — keeps the two multi-subject runs comparable
NUM_TRIALS_PER_CLASS = 2
NUM_CLASSES = 20
IMAGE_SIZE = 512

SUBJECTS = list(range(16))

# s2's own code writes to repo root, but the actual file lives in data/ (per the project's
# "generated JSONs live in data/" convention, see .gitignore) — point at the real location.
BRAIN_EMOTIONS_PATH = "data/eeg_imagenet_emotions.json"
RESULTS_PATH = "data/multi_subject_results_ipadapter.json"

CLASS_NAMES = ["Positive", "Neutral", "Negative"]


# ─── Projection MLP (same architecture as s7a/s7e — shared, not per-subject) ────

class ProjectionMLP(nn.Module):
    """Projects 512-dim ViT-B/32 space -> 1024-dim ViT-H/14 space."""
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


# ─── Helpers (identical to s10_multi_subject_eval.py) ───────────────────────────

def clip_get_text_features(clip_model, **inputs):
    """transformers==5.18.0's CLIPModel.get_text_features returns the raw encoder
    output instead of the projected embedding (confirmed regression vs. 4.46.3, exact
    output verified identical via manual reconstruction) — bypass it directly."""
    pooled = clip_model.text_model(**inputs).pooler_output
    return clip_model.text_projection(pooled)


def clip_get_image_features(clip_model, **inputs):
    """Same regression as clip_get_text_features, for the vision tower."""
    pooled = clip_model.vision_model(**inputs).pooler_output
    return clip_model.visual_projection(pooled)



def build_generic_emotion_prompts():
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


def classify_image_emotion(image_path, clip_model, clip_processor, text_features):
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception:
        return None
    inputs = clip_processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        img_features = clip_get_image_features(clip_model, **inputs)
        img_features = F.normalize(img_features, dim=-1)
    sims = (img_features @ text_features.T).squeeze(0)
    probs = F.softmax(sims * 100, dim=-1)
    pred_id = probs.argmax().item()
    return {
        "emotion": CLASS_NAMES[pred_id],
        "emotion_id": pred_id,
        "confidence": probs[pred_id].item(),
    }


def classify_image_class(image_path, clip_model, clip_processor, class_text_features, synset_list):
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception:
        return None, -1
    inputs = clip_processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        img_features = clip_get_image_features(clip_model, **inputs)
        img_features = F.normalize(img_features, dim=-1)
    sims = (img_features @ class_text_features.T).squeeze(0)
    pred_idx = sims.argmax().item()
    return synset_list[pred_idx], pred_idx


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print("=" * 70)
    print("Phase 10b — Multi-Subject Generation + Evaluation (IP-Adapter / V2b)")
    print(f"Subjects: {SUBJECTS}")
    print(f"Classes per subject: {NUM_CLASSES}, Trials per class: {NUM_TRIALS_PER_CLASS}")
    print("=" * 70)
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    # ── Load brain emotions ──────────────────────────────────────────────────
    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)
    print(f"\nBrain emotion labels: {len(brain_emotions)} entries")

    # ── Load CLIP for emotion + class evaluation ─────────────────────────────
    print("\nLoading CLIP model for evaluation...")
    from transformers import CLIPProcessor, CLIPModel
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()

    generic_prompts = build_generic_emotion_prompts()
    emo_features = []
    for emo in CLASS_NAMES:
        inputs = clip_processor(text=generic_prompts[emo], return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            emb = clip_get_text_features(clip_model, **inputs)
            emb = F.normalize(emb, dim=-1)
            emo_features.append(F.normalize(emb.mean(dim=0), dim=-1))
    text_features_emo = torch.stack(emo_features)  # (3, 512)
    print("  Emotion text features ready")

    from s7_generate_sd import synset_to_prompt
    sample_ckpt = torch.load(
        os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder_sub0.pt"),
        map_location="cpu", weights_only=False)
    global_synset_list = sample_ckpt["synset_list"]
    del sample_ckpt

    class_prompts = [f"a photo of {synset_to_prompt(s).replace('a high quality photo of ', '')}"
                     for s in global_synset_list]
    inputs = clip_processor(text=class_prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        class_text_features = clip_get_text_features(clip_model, **inputs)
        class_text_features = F.normalize(class_text_features, dim=-1)  # (80, 512)
    print(f"  Class text features ready ({len(global_synset_list)} classes)")

    clip_model.cpu()
    torch.cuda.empty_cache()

    # ── Load shared projection MLP (512 -> 1024, NOT per-subject) ────────────
    print("\nLoading projection MLP (512 -> 1024)...")
    proj_path = os.path.join(CHECKPOINT_DIR, "clip_projection_b32_to_h14.pt")
    proj = ProjectionMLP().to(DEVICE)
    proj_ckpt = torch.load(proj_path, map_location=DEVICE, weights_only=False)
    proj.load_state_dict(proj_ckpt["model_state_dict"])
    proj.eval()
    print(f"  Loaded (val_loss={proj_ckpt['val_loss']:.6f})")

    # ── Load Stable Diffusion + IP-Adapter (once for all subjects) ──────────
    print("\nLoading Stable Diffusion + IP-Adapter...")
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

    repo_path = snapshot_download("h94/IP-Adapter", allow_patterns="models/image_encoder/*")
    image_encoder_path = os.path.join(repo_path, "models", "image_encoder")
    ip_ckpt_path = hf_hub_download("h94/IP-Adapter", "models/ip-adapter_sd15.bin")
    ip_adapter = IPAdapter(pipe, image_encoder_path, ip_ckpt_path, device=DEVICE)
    print("  IP-Adapter loaded")

    # ── Find .pth files ──────────────────────────────────────────────────────
    import glob as globmod
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))
    print(f"\nDataset files: {len(pth_files)}")

    # ── Process each subject ─────────────────────────────────────────────────
    all_subject_results = {}

    for sub_id in SUBJECTS:
        print(f"\n{'='*70}")
        print(f"SUBJECT {sub_id}")
        print(f"{'='*70}")

        sub_dir = os.path.join(OUTPUT_BASE, f"sub{sub_id}")
        os.makedirs(sub_dir, exist_ok=True)

        sub_results_file = os.path.join(sub_dir, "results.json")
        if os.path.exists(sub_results_file):
            print(f"  Already completed — loading cached results")
            with open(sub_results_file) as f:
                all_subject_results[sub_id] = json.load(f)
            continue

        # Step 1: Load encoder
        encoder_path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub_id}.pt")
        if not os.path.exists(encoder_path):
            print(f"  Skipping — no encoder checkpoint")
            continue
        ckpt = torch.load(encoder_path, map_location="cpu", weights_only=False)

        from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg
        encoder = EEGCLIPEncoder().to(DEVICE)
        encoder.load_state_dict(ckpt["model_state_dict"])
        encoder.eval()
        synset_list = ckpt["synset_list"]
        class_centroids = ckpt["class_centroids"]
        print(f"  Encoder loaded: {os.path.basename(encoder_path)}")

        # Step 2: Load refinement net
        refine_path = os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{sub_id}.pt")
        if not os.path.exists(refine_path):
            print(f"  Skipping — no refinement checkpoint")
            del encoder
            torch.cuda.empty_cache()
            continue
        from s5e_train_diffusion_prior import EmbeddingRefinementNet, refine_embedding
        refine_ckpt = torch.load(refine_path, map_location="cpu", weights_only=False)
        cfg = refine_ckpt["config"]
        refine_net = EmbeddingRefinementNet(
            embed_dim=cfg["clip_dim"], hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"], dropout=0.0
        ).to(DEVICE)
        refine_net.load_state_dict(refine_ckpt["model_state_dict"])
        refine_net.eval()
        baseline_cos = refine_ckpt["baseline_cos"]
        refined_cos = refine_ckpt["best_val_cos"]
        print(f"  Refinement loaded: cos {baseline_cos:.3f} → {refined_cos:.3f}")

        # Step 3: Collect trials (memory-efficient)
        print(f"  Collecting trials...")
        by_class = {}
        for pth_file in pth_files:
            data = torch.load(pth_file, map_location="cpu", weights_only=False)
            trials_list = data["dataset"]
            del data
            trials_list.reverse()
            while trials_list:
                t = trials_list.pop()
                if int(t["subject"]) != sub_id:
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

        classes = sorted(by_class.keys())[:NUM_CLASSES]
        trials = []
        for cls in classes:
            trials.extend(by_class[cls])
        del by_class
        gc.collect()
        print(f"  {len(trials)} trials from {len(classes)} classes")

        # Step 4: Encode + refine + project
        print(f"  Encoding + refining + projecting...")
        centroids = F.normalize(class_centroids, dim=-1).to(DEVICE)
        predictions = []
        projected_embs = []

        with torch.no_grad():
            for trial in trials:
                eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
                eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)

                pred_raw = encoder(eeg)
                pred_raw_norm = F.normalize(pred_raw, dim=-1)
                pred_refined = refine_embedding(refine_net, pred_raw_norm)

                sims = (pred_refined @ centroids.T).squeeze(0)
                top_idx = sims.argmax().item()
                top1_synset = synset_list[top_idx]

                projected_1024 = proj(pred_refined)
                projected_1024 = F.normalize(projected_1024, dim=-1)
                projected_embs.append(projected_1024.squeeze(0).cpu())

                true_synset = trial["label"]
                predictions.append({
                    "top1_synset": top1_synset,
                    "true_synset": true_synset,
                    "correct_top1": top1_synset == true_synset,
                })

        encoder_t1 = sum(1 for p in predictions if p["correct_top1"])
        print(f"  Encoder Top-1: {encoder_t1}/{len(predictions)} "
              f"({100*encoder_t1/len(predictions):.1f}%)")

        # Free encoder + refinement (projection + SD + IP-Adapter stay loaded, shared across subjects)
        del encoder, refine_net, centroids
        torch.cuda.empty_cache()
        gc.collect()

        # Step 5: Generate images via IP-Adapter
        print(f"  Generating {len(trials)} images (IP-Adapter)...")
        for i, (trial, pred, emb) in enumerate(zip(trials, predictions, projected_embs)):
            true_synset = trial["label"]
            emb_batch = emb.unsqueeze(0)  # (1, 1024)

            for j in range(NUM_VARIATIONS):
                seed = 42 + i * NUM_VARIATIONS + j
                images = ip_adapter.generate(
                    clip_image_embeds=emb_batch,
                    prompt="a high quality photo",
                    negative_prompt="blurry, low quality, distorted, ugly",
                    num_samples=1,
                    seed=seed,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    height=IMAGE_SIZE, width=IMAGE_SIZE,
                    scale=IP_ADAPTER_SCALE,
                )
                img = images[0]
                img.save(os.path.join(sub_dir, f"t{i:03d}_pred_v{j}.png"))

            if (i + 1) % 10 == 0 or i == 0:
                match = "Y" if pred["correct_top1"] else "N"
                print(f"    [{i+1}/{len(trials)}] {match} true={true_synset} pred={pred['top1_synset']}")

        print(f"  Generation complete for subject {sub_id}")

        sub_predictions_path = os.path.join(sub_dir, "predictions.json")
        pred_save = []
        for i, (trial, pred) in enumerate(zip(trials, predictions)):
            pred_save.append({
                "trial": i,
                "true_synset": pred["true_synset"],
                "top1_synset": pred["top1_synset"],
                "correct_top1": pred["correct_top1"],
            })
        with open(sub_predictions_path, "w") as f:
            json.dump(pred_save, f, indent=2)

        del trials, predictions, projected_embs
        gc.collect()

    # ── Free SD + IP-Adapter ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("Generation complete for all subjects. Starting evaluation...")
    print(f"{'='*70}")
    del pipe, ip_adapter, proj
    torch.cuda.empty_cache()
    gc.collect()

    # ── Reload CLIP for evaluation ───────────────────────────────────────────
    clip_model.to(DEVICE)

    # ── Evaluate each subject (identical logic to s10) ───────────────────────
    for sub_id in SUBJECTS:
        sub_dir = os.path.join(OUTPUT_BASE, f"sub{sub_id}")
        if sub_id in all_subject_results:
            continue

        pred_path = os.path.join(sub_dir, "predictions.json")
        if not os.path.exists(pred_path):
            print(f"\n  Subject {sub_id}: no predictions found, skipping")
            continue

        print(f"\n  Evaluating subject {sub_id}...")
        with open(pred_path) as f:
            predictions = json.load(f)

        n_trials = len(predictions)
        emotion_correct = 0
        emotion_total = 0
        class_correct_clip = 0
        brain_labels = []
        gen_labels = []

        for pred in predictions:
            trial_idx = pred["trial"]
            true_synset = pred["true_synset"]

            img_path = os.path.join(sub_dir, f"t{trial_idx:03d}_pred_v0.png")
            if not os.path.exists(img_path):
                continue

            trial_within_class = trial_idx % NUM_TRIALS_PER_CLASS
            brain_key = None
            for key, val in brain_emotions.items():
                if val["subject"] == sub_id and val["synset"] == true_synset:
                    if brain_key is None:
                        brain_key = key
                    if trial_within_class == 0:
                        brain_key = key
                        break
                    trial_within_class -= 1

            if brain_key:
                brain_emo = brain_emotions[brain_key]
                gen_emo = classify_image_emotion(img_path, clip_model, clip_processor, text_features_emo)
                if gen_emo:
                    brain_labels.append(brain_emo["brain_emotion_id"])
                    gen_labels.append(gen_emo["emotion_id"])
                    if brain_emo["brain_emotion_id"] == gen_emo["emotion_id"]:
                        emotion_correct += 1
                    emotion_total += 1

            pred_synset, _ = classify_image_class(
                img_path, clip_model, clip_processor, class_text_features, global_synset_list)
            if pred_synset == true_synset:
                class_correct_clip += 1

        emotion_acc = emotion_correct / emotion_total if emotion_total > 0 else 0
        class_acc = class_correct_clip / n_trials if n_trials > 0 else 0
        encoder_t1 = sum(1 for p in predictions if p["correct_top1"])
        encoder_acc = encoder_t1 / n_trials if n_trials > 0 else 0

        from sklearn.metrics import f1_score
        macro_f1 = 0
        if brain_labels and gen_labels:
            macro_f1 = f1_score(brain_labels, gen_labels, average="macro", zero_division=0)

        sub_result = {
            "subject": sub_id,
            "n_trials": n_trials,
            "encoder_top1_acc": encoder_acc,
            "emotion_accuracy": emotion_acc,
            "emotion_macro_f1": macro_f1,
            "clip_class_accuracy": class_acc,
            "emotion_correct": emotion_correct,
            "emotion_total": emotion_total,
            "class_correct_clip": class_correct_clip,
        }

        print(f"    Sub {sub_id}: Encoder T1={encoder_acc:.1%}, "
              f"Emotion={emotion_acc:.1%} (F1={macro_f1:.3f}), "
              f"CLIP Class={class_acc:.1%}")

        all_subject_results[sub_id] = sub_result

        with open(os.path.join(sub_dir, "results.json"), "w") as f:
            json.dump(sub_result, f, indent=2)

    # ── Aggregate results ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("MULTI-SUBJECT RESULTS SUMMARY (IP-Adapter / V2b)")
    print(f"{'='*70}")

    results_list = [all_subject_results[s] for s in SUBJECTS if s in all_subject_results]
    n_subjects = len(results_list)

    if n_subjects == 0:
        print("No subjects completed!")
        return

    encoder_accs = [r["encoder_top1_acc"] for r in results_list]
    emotion_accs = [r["emotion_accuracy"] for r in results_list]
    emotion_f1s = [r["emotion_macro_f1"] for r in results_list]
    clip_class_accs = [r["clip_class_accuracy"] for r in results_list]

    print(f"\n  Subjects evaluated: {n_subjects}")
    print(f"\n  {'Metric':<25} {'Mean':>8} {'± Std':>8} {'Min':>8} {'Max':>8}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'Encoder Top-1':<25} {np.mean(encoder_accs):>7.1%} {np.std(encoder_accs):>7.1%} "
          f"{np.min(encoder_accs):>7.1%} {np.max(encoder_accs):>7.1%}")
    print(f"  {'Emotion Accuracy':<25} {np.mean(emotion_accs):>7.1%} {np.std(emotion_accs):>7.1%} "
          f"{np.min(emotion_accs):>7.1%} {np.max(emotion_accs):>7.1%}")
    print(f"  {'Emotion Macro F1':<25} {np.mean(emotion_f1s):>7.3f} {np.std(emotion_f1s):>7.3f} "
          f"{np.min(emotion_f1s):>7.3f} {np.max(emotion_f1s):>7.3f}")
    print(f"  {'CLIP Class Accuracy':<25} {np.mean(clip_class_accs):>7.1%} {np.std(clip_class_accs):>7.1%} "
          f"{np.min(clip_class_accs):>7.1%} {np.max(clip_class_accs):>7.1%}")

    print(f"\n  {'Sub':>4} {'Enc T1':>8} {'Emo Acc':>8} {'Emo F1':>8} {'CLIP Cls':>8}")
    print(f"  {'-'*4} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for r in results_list:
        print(f"  {r['subject']:>4} {r['encoder_top1_acc']:>7.1%} "
              f"{r['emotion_accuracy']:>7.1%} {r['emotion_macro_f1']:>7.3f} "
              f"{r['clip_class_accuracy']:>7.1%}")

    aggregate = {
        "n_subjects": n_subjects,
        "subjects": SUBJECTS,
        "method": "V2b refined embedding + IP-Adapter",
        "config": {
            "num_classes": NUM_CLASSES,
            "num_trials_per_class": NUM_TRIALS_PER_CLASS,
            "num_variations": NUM_VARIATIONS,
            "ip_adapter_scale": IP_ADAPTER_SCALE,
        },
        "aggregate": {
            "encoder_top1": {"mean": float(np.mean(encoder_accs)), "std": float(np.std(encoder_accs))},
            "emotion_accuracy": {"mean": float(np.mean(emotion_accs)), "std": float(np.std(emotion_accs))},
            "emotion_macro_f1": {"mean": float(np.mean(emotion_f1s)), "std": float(np.std(emotion_f1s))},
            "clip_class_accuracy": {"mean": float(np.mean(clip_class_accs)), "std": float(np.std(clip_class_accs))},
        },
        "per_subject": {str(r["subject"]): r for r in results_list},
        "comparison": {
            "sub8_single_subject_reference": {"emotion_accuracy": 0.525, "note": "s7e/s8b original 40-trial result"},
            "v2a_text_prompt_cross_subject": {"emotion_accuracy_mean": 0.359375, "emotion_accuracy_std": 0.0728,
                                               "note": "s10_multi_subject_eval.py, data/multi_subject_results.json"},
        },
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(aggregate, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")
    print("Done!")


if __name__ == "__main__":
    main()
