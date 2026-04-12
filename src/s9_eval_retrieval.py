"""
Phase 9 — Image Retrieval Evaluation (ATM Paper Comparison)

Evaluates the EEG encoder on a 200-image retrieval task, matching
the ATM paper's evaluation protocol:
  - Given an EEG trial, rank all 200 test images by cosine similarity
  - Report Top-1, Top-5 accuracy
  - Report N-way accuracy (2-way, 4-way, 10-way, 50-way)

Also evaluates per-subject with each subject's own encoder.

Input:  checkpoints/eeg_clip_encoder_sub{N}_v4.pt (or eeg_clip_encoder.pt)
Output: Prints results table + saves to retrieval_results.json
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from scipy.signal import decimate as scipy_decimate

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIP_DIM = 512
EEG_CHANNELS = 62
EEG_SAMPLES = 126
NUM_CLASSES = 80

POOL_SIZE = 200          # number of images in retrieval pool (ATM paper uses 200)
N_WAYS = [2, 4, 10, 50]  # N-way classification accuracy
NUM_EVAL_TRIALS = 400    # max trials per subject for evaluation
SEED = 42

# Which subjects to evaluate (all 16, or subset)
SUBJECTS_TO_EVAL = list(range(16))

# Encoder version: "v4" uses s5d classifier encoder, "original" uses s5, "refined" uses original+refinement
ENCODER_VERSION = "refined"

# Pool composition: limit target images so there are enough distractors
MAX_TARGET_IMAGES = 50   # at most 50 targets in 200-pool → 150 distractors


# ─── Preprocessing ──────────────────────────────────────────────────────────

def preprocess_eeg(eeg_raw):
    eeg_ds = scipy_decimate(eeg_raw, 4, axis=1, ftype='fir').copy()
    eeg_ds = torch.from_numpy(eeg_ds).float()
    baseline = eeg_ds[:, :12].mean(dim=1, keepdim=True)
    eeg_ds = eeg_ds - baseline
    ch_mean = eeg_ds.mean(dim=1, keepdim=True)
    ch_std = eeg_ds.std(dim=1, keepdim=True).clamp(min=1e-8)
    eeg_ds = (eeg_ds - ch_mean) / ch_std
    return eeg_ds


# ─── Load Encoder ───────────────────────────────────────────────────────────

def load_encoder(subject_id, version="v4"):
    """Load per-subject encoder. Falls back to default if per-subject not found."""
    refine_net = None

    if version == "v4":
        path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{subject_id}_v4.pt")
        if not os.path.exists(path):
            path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder_v4.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        from s5d_train_atm_with_classification import EEGCLIPEncoderWithClassifier
        encoder = EEGCLIPEncoderWithClassifier().to(DEVICE)
        encoder.load_state_dict(ckpt["model_state_dict"])
        encoder.eval()
        # Wrap forward to return only CLIP embedding
        _orig = encoder.forward
        encoder.forward = lambda eeg, sid=None: _orig(eeg, sid)[0]
    elif version == "refined":
        # Load original encoder + refinement net
        path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{subject_id}.pt")
        if not os.path.exists(path):
            path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        from s5_train_clip_alignment import EEGCLIPEncoder
        encoder = EEGCLIPEncoder().to(DEVICE)
        encoder.load_state_dict(ckpt["model_state_dict"])
        encoder.eval()

        # Load refinement net
        refine_path = os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{subject_id}.pt")
        if os.path.exists(refine_path):
            from s5e_train_diffusion_prior import EmbeddingRefinementNet
            refine_ckpt = torch.load(refine_path, map_location="cpu", weights_only=False)
            cfg = refine_ckpt["config"]
            refine_net = EmbeddingRefinementNet(
                embed_dim=cfg["clip_dim"], hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"], dropout=0.0
            ).to(DEVICE)
            refine_net.load_state_dict(refine_ckpt["model_state_dict"])
            refine_net.eval()
            print(f"  Refinement net loaded: {os.path.basename(refine_path)}")
        else:
            print(f"  WARNING: No refinement net for subject {subject_id}")
    else:
        path = os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{subject_id}.pt")
        if not os.path.exists(path):
            path = os.path.join(CHECKPOINT_DIR, "eeg_clip_encoder.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        from s5_train_clip_alignment import EEGCLIPEncoder
        encoder = EEGCLIPEncoder().to(DEVICE)
        encoder.load_state_dict(ckpt["model_state_dict"])
        encoder.eval()

    return encoder, ckpt, os.path.basename(path), refine_net


# ─── N-way Accuracy ─────────────────────────────────────────────────────────

def n_way_accuracy(pred_embed, target_idx, all_embeds, n_way, n_trials=100):
    """
    N-way classification: given the predicted embedding, pick the correct
    image from N random candidates (1 correct + N-1 distractors).
    Averaged over n_trials random draws.
    """
    n_images = all_embeds.size(0)
    correct = 0

    for _ in range(n_trials):
        # Pick N-1 distractors (excluding the target)
        candidates = [target_idx]
        pool = list(range(n_images))
        pool.remove(target_idx)
        distractors = np.random.choice(pool, size=n_way - 1, replace=False).tolist()
        candidates.extend(distractors)
        np.random.shuffle(candidates)

        # Compute similarity to all candidates
        candidate_embeds = all_embeds[candidates]
        sims = F.cosine_similarity(pred_embed.unsqueeze(0), candidate_embeds, dim=-1)
        chosen = candidates[sims.argmax().item()]

        if chosen == target_idx:
            correct += 1

    return correct / n_trials


# ─── Main Evaluation ────────────────────────────────────────────────────────

def main():
    print(f"{'='*70}")
    print(f"  IMAGE RETRIEVAL EVALUATION (ATM Paper Comparison)")
    print(f"  Pool size: {POOL_SIZE} images")
    print(f"  N-way tests: {N_WAYS}")
    print(f"  Encoder: {ENCODER_VERSION}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*70}")

    # Load CLIP image embeddings
    print("\nLoading CLIP image embeddings...")
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    print(f"  {len(clip_embeddings)} image embeddings")

    # Build image list and embedding matrix
    image_names = sorted(clip_embeddings.keys())
    image_embeds = torch.stack([clip_embeddings[name] for name in image_names])
    image_embeds = F.normalize(image_embeds, dim=-1).to(DEVICE)

    # Map image name → index
    image_to_idx = {name: i for i, name in enumerate(image_names)}

    # Class info
    synset_embeds = defaultdict(list)
    for fname in image_names:
        synset = fname.split("_")[0]
        synset_embeds[synset].append(fname)
    synset_list = sorted(synset_embeds.keys())
    print(f"  {len(synset_list)} classes, {len(image_names)} images")

    # EEG data files
    pth_files = sorted([
        os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR)
        if f.endswith(".pth")
    ])

    # ── Per-subject evaluation (memory-efficient: load trials per subject) ──
    all_results = {}
    rng = np.random.RandomState(SEED)

    for sub in SUBJECTS_TO_EVAL:
        print(f"\n{'='*70}")
        print(f"  SUBJECT {sub}")
        print(f"{'='*70}")

        # Load only this subject's trials
        import gc
        sub_trials = []
        for pth_file in pth_files:
            print(f"  Scanning {os.path.basename(pth_file)} for subject {sub}...")
            data = torch.load(pth_file, map_location="cpu", weights_only=False)
            for trial in data["dataset"]:
                if int(trial["subject"]) == sub and trial["image"] in image_to_idx:
                    sub_trials.append({
                        "eeg": trial["eeg_data"].clone(),
                        "image": trial["image"],
                        "label": trial["label"],
                    })
            del data
            gc.collect()

        if not sub_trials:
            print(f"  No trials found, skipping")
            continue
        print(f"  Found {len(sub_trials)} trials")

        # Load this subject's encoder
        encoder, ckpt, ckpt_name, refine_net = load_encoder(sub, ENCODER_VERSION)
        print(f"  Encoder: {ckpt_name}")
        n_eval = min(NUM_EVAL_TRIALS, len(sub_trials))
        eval_indices = rng.choice(len(sub_trials), size=n_eval, replace=False)
        eval_trials = [sub_trials[i] for i in eval_indices]
        print(f"  Evaluating {n_eval} trials")

        # Build a 200-image retrieval pool:
        # Limit target images to MAX_TARGET_IMAGES, fill rest with distractors
        all_target_images = list(set(t["image"] for t in eval_trials))
        if len(all_target_images) > MAX_TARGET_IMAGES:
            target_images = rng.choice(all_target_images, size=MAX_TARGET_IMAGES, replace=False).tolist()
        else:
            target_images = all_target_images
        # Only keep eval trials whose target is in the pool
        eval_trials = [t for t in eval_trials if t["image"] in set(target_images)]

        pool_images = list(target_images)
        remaining = [img for img in image_names if img not in set(target_images)]
        n_fill = POOL_SIZE - len(pool_images)
        pool_images.extend(rng.choice(remaining, size=n_fill, replace=False).tolist())

        pool_indices = [image_to_idx[img] for img in pool_images]
        pool_embeds = image_embeds[pool_indices]  # (POOL_SIZE, 512)
        pool_img_to_local = {img: i for i, img in enumerate(pool_images)}

        print(f"  Eval trials: {len(eval_trials)} (filtered to pool targets)")
        print(f"  Retrieval pool: {len(pool_images)} images "
              f"({len(target_images)} targets + {len(pool_images) - len(target_images)} distractors)")

        # Evaluate
        top1_correct = 0
        top5_correct = 0
        nway_correct = {n: 0 for n in N_WAYS}
        nway_total = {n: 0 for n in N_WAYS}
        cos_sims = []
        n_valid = 0

        with torch.no_grad():
            for trial in eval_trials:
                img_name = trial["image"]
                if img_name not in pool_img_to_local:
                    continue

                # Preprocess EEG
                raw = trial["eeg"].numpy().astype(np.float32)
                eeg = preprocess_eeg(raw).unsqueeze(0).to(DEVICE)  # (1, 62, ~125)

                # Encode
                pred = encoder(eeg)
                pred_norm = F.normalize(pred, dim=-1)

                # Apply refinement if available
                if refine_net is not None:
                    noise_idx = torch.zeros(1, dtype=torch.long, device=DEVICE)
                    pred_norm = refine_net(pred_norm, noise_idx)

                pred_norm = pred_norm.squeeze(0)  # (512,)

                # Cosine similarity with target
                target_local_idx = pool_img_to_local[img_name]
                target_embed = pool_embeds[target_local_idx]
                cos_sim = F.cosine_similarity(pred_norm.unsqueeze(0),
                                               target_embed.unsqueeze(0)).item()
                cos_sims.append(cos_sim)

                # Retrieval: rank all pool images
                sims = pred_norm @ pool_embeds.T  # (POOL_SIZE,)
                ranked = sims.argsort(descending=True).cpu().tolist()
                rank = ranked.index(target_local_idx)

                if rank < 1:
                    top1_correct += 1
                if rank < 5:
                    top5_correct += 1

                # N-way accuracy
                target_global_idx = image_to_idx[img_name]
                for n in N_WAYS:
                    if n <= len(pool_images):
                        acc = n_way_accuracy(pred_norm, target_local_idx,
                                             pool_embeds, n, n_trials=50)
                        nway_correct[n] += acc
                        nway_total[n] += 1

                n_valid += 1

        # Results
        top1_acc = top1_correct / n_valid if n_valid > 0 else 0
        top5_acc = top5_correct / n_valid if n_valid > 0 else 0
        mean_cos = np.mean(cos_sims) if cos_sims else 0

        sub_results = {
            "subject": sub,
            "n_trials": n_valid,
            "pool_size": len(pool_images),
            "cos_sim": round(mean_cos, 4),
            "top1": round(top1_acc, 4),
            "top5": round(top5_acc, 4),
        }

        print(f"\n  Results (pool={len(pool_images)}):")
        print(f"    Cosine Similarity: {mean_cos:.4f}")
        print(f"    Top-1 Accuracy:    {top1_acc:.4f} ({top1_correct}/{n_valid})")
        print(f"    Top-5 Accuracy:    {top5_acc:.4f} ({top5_correct}/{n_valid})")

        for n in N_WAYS:
            if nway_total[n] > 0:
                nway_acc = nway_correct[n] / nway_total[n]
                sub_results[f"{n}way"] = round(nway_acc, 4)
                chance = 1.0 / n
                print(f"    {n:2d}-way Accuracy:   {nway_acc:.4f} (chance={chance:.4f})")

        all_results[sub] = sub_results

        del encoder, sub_trials, refine_net
        torch.cuda.empty_cache()
        gc.collect()

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"  SUMMARY — Image Retrieval (pool={POOL_SIZE})")
    print(f"{'='*70}")

    header = f"{'Sub':>4} {'Cos':>7} {'T1':>7} {'T5':>7}"
    for n in N_WAYS:
        header += f" {n:>3}w"
    print(header)
    print("-" * len(header))

    metrics_all = defaultdict(list)
    for sub in sorted(all_results.keys()):
        r = all_results[sub]
        metrics_all["cos"].append(r["cos_sim"])
        metrics_all["top1"].append(r["top1"])
        metrics_all["top5"].append(r["top5"])

        line = f"{sub:4d} {r['cos_sim']:7.4f} {r['top1']:7.4f} {r['top5']:7.4f}"
        for n in N_WAYS:
            key = f"{n}way"
            val = r.get(key, 0)
            metrics_all[key].append(val)
            line += f" {val:5.3f}"
        print(line)

    print("-" * len(header))
    line = f"{'Mean':>4} {np.mean(metrics_all['cos']):7.4f} " \
           f"{np.mean(metrics_all['top1']):7.4f} {np.mean(metrics_all['top5']):7.4f}"
    for n in N_WAYS:
        key = f"{n}way"
        line += f" {np.mean(metrics_all[key]):5.3f}"
    print(line)

    line = f"{'Std':>4} {np.std(metrics_all['cos']):7.4f} " \
           f"{np.std(metrics_all['top1']):7.4f} {np.std(metrics_all['top5']):7.4f}"
    for n in N_WAYS:
        key = f"{n}way"
        line += f" {np.std(metrics_all[key]):5.3f}"
    print(line)

    print(f"\n{'='*70}")
    print(f"  ATM PAPER COMPARISON (THINGS-EEG2, within-subject, pool=200):")
    print(f"  Top-1: 26.13 ± 8.15%   Top-5: 55.32 ± 10.57%")
    print(f"  2-way: 94.92%   4-way: 87.91%   10-way: 75.37%")
    print(f"  Chance: Top-1=0.50%  Top-5=2.50%  2-way=50%  4-way=25%  10-way=10%")
    print(f"{'='*70}")

    # Save results
    output_path = "retrieval_results.json"
    with open(output_path, "w") as f:
        json.dump({
            "encoder_version": ENCODER_VERSION,
            "pool_size": POOL_SIZE,
            "results_per_subject": all_results,
            "mean": {k: round(float(np.mean(v)), 4) for k, v in metrics_all.items()},
            "std": {k: round(float(np.std(v)), 4) for k, v in metrics_all.items()},
        }, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
