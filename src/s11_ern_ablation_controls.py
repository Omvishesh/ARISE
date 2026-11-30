"""
Phase 11 — ERN Ablation Controls (next_iteration_plan.md item 3)

Core question: does the refinement network (ERN) preserve subject-specific neural signal,
or does its apparent emotion/class accuracy just come from being "in the right class
neighborhood" in CLIP space? Tests this by swapping the IP-Adapter conditioning embedding
for three controls that contain progressively less subject-specific information, while
keeping everything else (encoder's predicted class, true labels, eval protocol) identical
to the existing refined-embedding baseline (generated_images/multi_subject_ipadapter/sub8/).

Conditions compared:
  REFINED        (baseline, already generated — see REFINED_DIR; re-evaluated here)
  RANDOM_CLASS   a random real stimulus image's CLIP embedding from the trial's TRUE class
  CLASS_CENTROID the encoder's own class centroid for the trial's TRUE class
  NEAREST_REAL   the real stimulus image (within the true class) whose CLIP embedding is
                 closest to the trial's refined embedding (quantization control)
  SHUFFLED_REFINED the refined embedding of a different trial from a different class
                 (same embedding distribution as REFINED, wrong trial — tests whether
                 trial-specific EEG matters at all)
  RANDOM_GAUSSIAN  a random unit vector in CLIP space (no information — floor)
  TRUE_IMAGE     the actual stimulus image's CLIP embedding for that trial (upper bound:
                 what perfect EEG decoding would give this generation pipeline)

If RANDOM_CLASS or CLASS_CENTROID score close to REFINED, the ERN is likely just regressing
to class prototypes rather than carrying subject-specific signal. If NEAREST_REAL scores much
higher than REFINED, the continuous refined embedding is worse than simply retrieving the
closest real image — a meaningful finding either way.

Scoped to Subject 8 only (cheap first pass, ~120 generations) before deciding whether to
scale to all 16 subjects.

Input:  checkpoints/eeg_clip_encoder_sub8.pt, checkpoints/diffusion_prior_sub8.pt,
        checkpoints/clip_projection_b32_to_h14.pt, checkpoints/clip_image_embeddings.pt
        EEG-ImageNet/dataset/*.pth
        generated_images/multi_subject_ipadapter/sub8/ (existing REFINED baseline)
Output: generated_images/ern_ablation_sub8/{<control>}/  (one dir per entry in CONTROLS)
        data/ern_ablation_results.json
"""

import os
import sys
import gc
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s10b_multi_subject_eval_ipadapter import (
    ProjectionMLP, build_generic_emotion_prompts,
    classify_image_emotion, classify_image_class,
    clip_get_text_features, clip_get_image_features,
    CLASS_NAMES,
)

# ─── Config ───────────────────────────────────────────────────────────────────

CHECKPOINT_DIR = "checkpoints"
OUTPUT_BASE = "generated_images/ern_ablation_sub8"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5
IP_ADAPTER_SCALE = 0.8
NUM_TRIALS_PER_CLASS = 2
NUM_CLASSES = 20
IMAGE_SIZE = 512

SUBJECT_ID = 8
SEED = 42

CONTROLS = ["random_class", "class_centroid", "nearest_real",
            "shuffled_refined", "random_gaussian", "true_image"]

BRAIN_EMOTIONS_PATH = "data/eeg_imagenet_emotions.json"
REFINED_DIR = "generated_images/multi_subject_ipadapter/sub8"
RESULTS_PATH = "data/ern_ablation_results.json"


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print("=" * 70)
    print(f"Phase 11 — ERN Ablation Controls (Subject {SUBJECT_ID})")
    print("=" * 70)
    random.seed(SEED)
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    for c in CONTROLS:
        os.makedirs(os.path.join(OUTPUT_BASE, c), exist_ok=True)

    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)

    # ── Load real stimulus-image CLIP embeddings (ViT-B/32, 512D, keyed by filename) ──
    print("\nLoading cached real-image CLIP embeddings...")
    real_image_embeds = torch.load(
        os.path.join(CHECKPOINT_DIR, "clip_image_embeddings.pt"), map_location="cpu", weights_only=False)
    print(f"  {len(real_image_embeds)} real image embeddings available")

    # ── Load encoder + refinement net + projection MLP ───────────────────────
    print("\nLoading encoder, refinement net, projection MLP...")
    ckpt = torch.load(os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{SUBJECT_ID}.pt"),
                       map_location="cpu", weights_only=False)
    from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg
    encoder = EEGCLIPEncoder().to(DEVICE)
    encoder.load_state_dict(ckpt["model_state_dict"])
    encoder.eval()
    synset_list = ckpt["synset_list"]
    class_centroids = F.normalize(ckpt["class_centroids"], dim=-1).to(DEVICE)  # (80, 512)

    from s5e_train_diffusion_prior import EmbeddingRefinementNet, refine_embedding
    refine_ckpt = torch.load(os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{SUBJECT_ID}.pt"),
                              map_location="cpu", weights_only=False)
    cfg = refine_ckpt["config"]
    refine_net = EmbeddingRefinementNet(
        embed_dim=cfg["clip_dim"], hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"], dropout=0.0).to(DEVICE)
    refine_net.load_state_dict(refine_ckpt["model_state_dict"])
    refine_net.eval()

    proj = ProjectionMLP().to(DEVICE)
    proj_ckpt = torch.load(os.path.join(CHECKPOINT_DIR, "clip_projection_b32_to_h14.pt"),
                            map_location=DEVICE, weights_only=False)
    proj.load_state_dict(proj_ckpt["model_state_dict"])
    proj.eval()
    print("  All loaded")

    # ── Collect the SAME 40 trials used for the REFINED baseline ─────────────
    print(f"\nCollecting trials for subject {SUBJECT_ID}...")
    import glob as globmod
    pth_files = sorted(globmod.glob("EEG-ImageNet/dataset/*.pth"))
    by_class = {}
    for pth_file in pth_files:
        data = torch.load(pth_file, map_location="cpu", weights_only=False)
        trials_list = data["dataset"]
        del data
        trials_list.reverse()
        while trials_list:
            t = trials_list.pop()
            if int(t["subject"]) != SUBJECT_ID:
                del t
                continue
            synset = t["label"]
            if synset not in by_class:
                by_class[synset] = []
            if len(by_class[synset]) < NUM_TRIALS_PER_CLASS:
                by_class[synset].append({
                    "eeg_data": t["eeg_data"].clone(),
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

    # ── Build per-class real-image embedding pools ───────────────────────────
    class_pools = {}
    for cls in classes:
        pool = [(k, v) for k, v in real_image_embeds.items() if k.startswith(cls + "_")]
        class_pools[cls] = pool
        assert len(pool) >= 2, f"class {cls} has too few real-image embeddings ({len(pool)})"
    print(f"  Real-image pool sizes: min={min(len(p) for p in class_pools.values())}, "
          f"max={max(len(p) for p in class_pools.values())}")

    # ── Compute refined embedding + 3 control embeddings per trial ───────────
    print("\nComputing refined + control embeddings...")
    conditioning = {c: [] for c in CONTROLS}
    refined_all = []
    gauss_gen = torch.Generator().manual_seed(SEED)

    with torch.no_grad():
        for trial in trials:
            true_synset = trial["label"]
            eeg_raw = trial["eeg_data"].numpy().astype(np.float32)
            eeg = preprocess_eeg(eeg_raw).unsqueeze(0).to(DEVICE)

            pred_raw = encoder(eeg)
            pred_raw_norm = F.normalize(pred_raw, dim=-1)
            refined_512 = refine_embedding(refine_net, pred_raw_norm)  # (1, 512)

            pool = class_pools[true_synset]
            pool_embeds = torch.stack([F.normalize(v, dim=-1) for _, v in pool]).to(DEVICE)  # (N, 512)

            # Control A: random real image from the true class
            _, rand_emb = random.choice(pool)
            rand_512 = F.normalize(rand_emb, dim=-1).unsqueeze(0).to(DEVICE)

            # Control B: encoder's own class centroid for the true class
            true_idx = synset_list.index(true_synset)
            centroid_512 = class_centroids[true_idx].unsqueeze(0)

            # Control C: nearest real image (true class) to the refined embedding
            sims = (refined_512 @ pool_embeds.T).squeeze(0)
            nearest_idx = sims.argmax().item()
            nearest_512 = pool_embeds[nearest_idx].unsqueeze(0)

            gauss_512 = F.normalize(torch.randn(1, 512, generator=gauss_gen), dim=-1).to(DEVICE)

            # ~30% of stimulus images have no cached embedding and no raw JPEG on disk to
            # compute one from, so TRUE_IMAGE only exists for a subset of trials.
            true_raw = real_image_embeds.get(trial["image"])
            true_512 = (F.normalize(true_raw, dim=-1).unsqueeze(0).to(DEVICE)
                        if true_raw is not None else None)

            refined_all.append(refined_512)
            for name, emb_512 in [("random_class", rand_512), ("class_centroid", centroid_512),
                                   ("nearest_real", nearest_512), ("random_gaussian", gauss_512),
                                   ("true_image", true_512)]:
                if emb_512 is None:
                    conditioning[name].append(None)
                    continue
                emb_1024 = F.normalize(proj(emb_512), dim=-1)
                conditioning[name].append(emb_1024.squeeze(0).cpu())

        true_available = [i for i, e in enumerate(conditioning["true_image"]) if e is not None]
        print(f"  TRUE_IMAGE available for {len(true_available)}/{len(trials)} trials")

        # Trials are ordered class-by-class, so shifting by half the list always lands on a
        # different class (20 classes x 2 trials -> offset 20 = 10 classes away).
        n = len(refined_all)
        for i in range(n):
            j = (i + n // 2) % n
            assert trials[j]["label"] != trials[i]["label"]
            emb_1024 = F.normalize(proj(refined_all[j]), dim=-1)
            conditioning["shuffled_refined"].append(emb_1024.squeeze(0).cpu())

    del encoder, refine_net, class_centroids
    torch.cuda.empty_cache()
    gc.collect()

    # ── Load SD + IP-Adapter ──────────────────────────────────────────────────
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

    # ── Generate images for each control condition ───────────────────────────
    for control in CONTROLS:
        out_dir = os.path.join(OUTPUT_BASE, control)
        n_expected = sum(e is not None for e in conditioning[control])
        existing = [f for f in os.listdir(out_dir) if f.endswith("_pred_v0.png")]
        if len(existing) == n_expected and os.path.exists(os.path.join(out_dir, "predictions.json")):
            print(f"\nSkipping generation for {control}: {len(existing)} images already exist")
            continue
        print(f"\nGenerating {n_expected} images for control: {control}...")
        for i, (trial, emb) in enumerate(zip(trials, conditioning[control])):
            if emb is None:
                continue
            emb_batch = emb.unsqueeze(0)
            seed = 42 + i
            images = ip_adapter.generate(
                clip_image_embeds=emb_batch,
                prompt="a high quality photo",
                negative_prompt="blurry, low quality, distorted, ugly",
                num_samples=1, seed=seed,
                num_inference_steps=NUM_INFERENCE_STEPS, guidance_scale=GUIDANCE_SCALE,
                height=IMAGE_SIZE, width=IMAGE_SIZE, scale=IP_ADAPTER_SCALE,
            )
            images[0].save(os.path.join(out_dir, f"t{i:03d}_pred_v0.png"))
            if (i + 1) % 10 == 0 or i == 0:
                print(f"    [{i+1}/{len(trials)}]")

        pred_save = [{"trial": i, "true_synset": t["label"]} for i, t in enumerate(trials)
                     if conditioning[control][i] is not None]
        with open(os.path.join(out_dir, "predictions.json"), "w") as f:
            json.dump(pred_save, f, indent=2)

    del pipe, ip_adapter
    torch.cuda.empty_cache()
    gc.collect()

    # ── Evaluate each control condition ───────────────────────────────────────
    print("\nLoading CLIP for evaluation...")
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
    text_features_emo = torch.stack(emo_features)

    from s7_generate_sd import synset_to_prompt
    class_prompts = [f"a photo of {synset_to_prompt(s).replace('a high quality photo of ', '')}"
                     for s in synset_list]
    inputs = clip_processor(text=class_prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        class_text_features = clip_get_text_features(clip_model, **inputs)
        class_text_features = F.normalize(class_text_features, dim=-1)

    from sklearn.metrics import f1_score, cohen_kappa_score
    from s13_significance_tests import mcnemar_exact

    # Brain-emotion lookup per trial index (same matching logic as s10b/the REFINED baseline).
    brain_by_trial = {}
    for i, trial in enumerate(trials):
        true_synset = trial["label"]
        trial_within_class = i % NUM_TRIALS_PER_CLASS
        brain_key = None
        for key, val in brain_emotions.items():
            if val["subject"] == SUBJECT_ID and val["synset"] == true_synset:
                if brain_key is None:
                    brain_key = key
                if trial_within_class == 0:
                    brain_key = key
                    break
                trial_within_class -= 1
        if brain_key:
            brain_by_trial[i] = brain_emotions[brain_key]["brain_emotion_id"]

    # REFINED is re-evaluated here with identical code so every condition is scored the same way.
    condition_dirs = {"refined": REFINED_DIR}
    condition_dirs.update({c: os.path.join(OUTPUT_BASE, c) for c in CONTROLS})

    per_trial = {}  # condition -> {trial_idx: {"emotion_correct", "class_correct", "brain", "gen"}}
    for cond, out_dir in condition_dirs.items():
        with open(os.path.join(out_dir, "predictions.json")) as f:
            predictions = json.load(f)
        per_trial[cond] = {}
        for pred in predictions:
            i = pred["trial"]
            img_path = os.path.join(out_dir, f"t{i:03d}_pred_v0.png")
            if not os.path.exists(img_path) or i not in brain_by_trial:
                continue
            gen_emo = classify_image_emotion(img_path, clip_model, clip_processor, text_features_emo)
            if not gen_emo:
                continue
            pred_synset, _ = classify_image_class(img_path, clip_model, clip_processor,
                                                   class_text_features, synset_list)
            per_trial[cond][i] = {
                "brain": brain_by_trial[i],
                "gen": gen_emo["emotion_id"],
                "emotion_correct": brain_by_trial[i] == gen_emo["emotion_id"],
                "class_correct": pred_synset == pred["true_synset"],
            }

    def summarize(cond, trial_ids):
        rows = [per_trial[cond][i] for i in trial_ids if i in per_trial[cond]]
        n = len(rows)
        if n == 0:
            return {"n": 0}
        brain = [r["brain"] for r in rows]
        gen = [r["gen"] for r in rows]
        # Agreement expected if gen labels were independent of brain labels, given each side's
        # marginal distribution — accuracy alone can't separate signal from label-frequency luck.
        chance = sum((brain.count(k) / n) * (gen.count(k) / n) for k in range(len(CLASS_NAMES)))
        return {
            "n": n,
            "emotion_accuracy": sum(r["emotion_correct"] for r in rows) / n,
            "chance_expected_accuracy": chance,
            "cohen_kappa": float(cohen_kappa_score(brain, gen)) if len(set(brain) | set(gen)) > 1 else 0.0,
            "emotion_macro_f1": float(f1_score([r["brain"] for r in rows], [r["gen"] for r in rows],
                                               average="macro", zero_division=0)),
            "clip_class_accuracy": sum(r["class_correct"] for r in rows) / n,
        }

    all_ids = list(range(len(trials)))
    subset_ids = [i for i in true_available if all(i in per_trial[c] for c in condition_dirs)]

    results = {"full": {}, "true_image_subset": {}, "mcnemar_vs_refined": {}}
    for cond in condition_dirs:
        results["full"][cond] = summarize(cond, all_ids)
        results["true_image_subset"][cond] = summarize(cond, subset_ids)
        if cond != "refined":
            common = [i for i in all_ids if i in per_trial[cond] and i in per_trial["refined"]]
            results["mcnemar_vs_refined"][cond] = {
                "n_common": len(common),
                **mcnemar_exact([per_trial[cond][i]["emotion_correct"] for i in common],
                                [per_trial["refined"][i]["emotion_correct"] for i in common]),
            }

    for label, key in [("ALL TRIALS (n=40; true_image has fewer)", "full"),
                       (f"TRUE_IMAGE-MATCHED SUBSET (n={len(subset_ids)})", "true_image_subset")]:
        print(f"\n{'='*78}")
        print(f"ERN ABLATION — Subject {SUBJECT_ID} — {label}")
        print(f"{'='*78}")
        print(f"  {'Condition':<18} {'n':>4} {'Emo Acc':>8} {'Chance':>7} {'Kappa':>7} "
              f"{'Emo F1':>7} {'CLIP Cls':>9}")
        for cond, r in results[key].items():
            if r["n"] == 0:
                continue
            print(f"  {cond:<18} {r['n']:>4} {r['emotion_accuracy']:>7.1%} "
                  f"{r['chance_expected_accuracy']:>6.1%} {r['cohen_kappa']:>7.3f} "
                  f"{r['emotion_macro_f1']:>7.3f} {r['clip_class_accuracy']:>8.1%}")

    print(f"\n  McNemar (emotion correctness) vs REFINED:")
    for cond, m in results["mcnemar_vs_refined"].items():
        print(f"    {cond:<18} n={m['n_common']:>3} discordant={m['n_discordant']:>3} "
              f"(ctrl-only={m['b']}, refined-only={m['c']}) p={m['p_value']:.4f}")

    out = {
        "subject": SUBJECT_ID,
        "true_image_available_trials": true_available,
        "results": results,
        "per_trial": {c: {str(i): v for i, v in d.items()} for c, d in per_trial.items()},
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

