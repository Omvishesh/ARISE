"""
Phase 14 — CLIP Similarity: Generated vs. Real Stimulus (semantic reconstruction metric)

Standard semantic reconstruction metric (`next_iteration_plan.md` item 4, first bullet). Unlike the
emotion metric (Phases 13b/13c: no signal), the class/content side of the pipeline is measurable, so
this reports how close each generated image is to the actual image the subject saw, in CLIP space.

The raw stimulus JPEGs aren't on disk, but their CLIP ViT-B/32 embeddings are cached
(checkpoints/clip_image_embeddings.pt, 3,504 of 4,000 images), so each generated image is embedded
with the same CLIP model and compared to its stimulus's cached embedding.

Per trial:
  cos         cosine(generated, its own stimulus)
  2way_all    fraction of the subject's other trials' stimuli that are LESS similar to the generated
              image than its own stimulus (CLIP 2-way identification; chance = 50%)
  2way_pool   same, against all 3,504 cached stimulus embeddings
  2way_pair   generated image vs. own stimulus vs. the other same-class trial's stimulus
              (image-specific information beyond class; chance = 50%)

A) V2b (s10b, IP-Adapter), all 16 subjects x 40 trials — trial->image mapping identical to s13b,
   which reproduces s10b's saved accuracies exactly. V2a images are no longer on disk.
B) Subject 8 reference conditions from s11 (same 40 trials): REFINED vs. the 6 controls, with
   random_gaussian as the floor and true_image (generated FROM the stimulus embedding) as the
   ceiling / sanity check that the cached embeddings live in the same space.

Input:  checkpoints/clip_image_embeddings.pt, data/eeg_imagenet_emotions.json,
        generated_images/multi_subject_ipadapter/sub{0-15}/, generated_images/ern_ablation_sub8/*/
Output: data/clip_similarity_results.json
"""

import os
import sys
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s10b_multi_subject_eval_ipadapter import clip_get_image_features, NUM_TRIALS_PER_CLASS
from s13_significance_tests import bootstrap_ci

# ─── Config ───────────────────────────────────────────────────────────────────
V2B_BASE = "generated_images/multi_subject_ipadapter"
ABLATION_BASE = "generated_images/ern_ablation_sub8"
ABLATION_CONDITIONS = ["random_class", "class_centroid", "nearest_real", "shuffled_refined",
                       "random_gaussian", "true_image"]
ABLATION_SUBJECT = 8
SUBJECTS = list(range(16))
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
BRAIN_EMOTIONS_PATH = "data/eeg_imagenet_emotions.json"
RESULTS_PATH = "data/clip_similarity_results.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def embed_images(paths, clip_model, clip_processor, batch_size=32):
    out = []
    for i in range(0, len(paths), batch_size):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        inputs = clip_processor(images=imgs, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out.append(F.normalize(clip_get_image_features(clip_model, **inputs), dim=-1).cpu())
    return torch.cat(out)


def trial_images(sub_id, predictions, keys_by_sub_syn, brain_emotions):
    """Same selection rule as s10b/s13b: n-th matching key for (subject, synset)."""
    mapping = {}
    for pred in predictions:
        i = pred["trial"]
        keys = keys_by_sub_syn.get((sub_id, pred["true_synset"]))
        if not keys:
            continue
        t = i % NUM_TRIALS_PER_CLASS
        key = keys[t] if t < len(keys) else keys[0]
        mapping[i] = (brain_emotions[key]["image"], pred["true_synset"])
    return mapping


def score_condition(img_dir, mapping, real, pool_names, pool_embs, clip_model, clip_processor):
    """Per-trial cos / 2-way metrics for one directory of t{i:03d}_pred_v0.png images."""
    trials = sorted(i for i, (im, _) in mapping.items()
                    if im in real and os.path.exists(os.path.join(img_dir, f"t{i:03d}_pred_v0.png")))
    if not trials:
        return None
    gen = embed_images([os.path.join(img_dir, f"t{i:03d}_pred_v0.png") for i in trials],
                       clip_model, clip_processor)
    stim = torch.stack([real[mapping[i][0]] for i in trials])
    sim = gen @ stim.T                       # [n_gen, n_stim] within-subject
    pool_sim = gen @ pool_embs.T             # [n_gen, 3504]
    pool_idx = {n: j for j, n in enumerate(pool_names)}
    per_trial = {}
    for a, i in enumerate(trials):
        own = sim[a, a].item()
        others = torch.cat([sim[a, :a], sim[a, a + 1:]])
        pool_row = pool_sim[a]
        own_pool = pool_row[pool_idx[mapping[i][0]]].item()
        pair = [b for b, j in enumerate(trials) if j != i and mapping[j][1] == mapping[i][1]]
        per_trial[i] = {
            "image": mapping[i][0], "cos": own,
            "cos_other_mean": others.mean().item(),
            "2way_all": (others < own).float().mean().item() if len(others) else None,
            "2way_pool": ((pool_row < own_pool).sum().item()) / (len(pool_row) - 1),
            "2way_pair": float(sim[a, pair[0]].item() < own) if pair else None,
        }
    return per_trial


def summarize(per_trial):
    def vals(k):
        return [v[k] for v in per_trial.values() if v[k] is not None]
    out = {"n": len(per_trial)}
    for k in ["cos", "cos_other_mean", "2way_all", "2way_pool", "2way_pair"]:
        x = vals(k)
        out[k] = float(np.mean(x)) if x else None
    out["cos_minus_other"] = out["cos"] - out["cos_other_mean"]
    return out


def main():
    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)
    keys_by_sub_syn = defaultdict(list)
    for key, val in brain_emotions.items():
        keys_by_sub_syn[(val["subject"], val["synset"])].append(key)

    real_raw = torch.load(CLIP_CACHE_PATH, map_location="cpu")
    real = {k: F.normalize(v.float(), dim=-1) for k, v in real_raw.items()}
    pool_names = sorted(real)
    pool_embs = torch.stack([real[n] for n in pool_names])
    print(f"Cached stimulus embeddings: {len(real)}")

    from transformers import CLIPProcessor, CLIPModel
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()

    results = {"v2b": {}, "sub8_conditions": {}}

    # ── A) V2b, all 16 subjects ───────────────────────────────────────────────
    print("=" * 84)
    print("A) V2b (IP-Adapter) — generated vs. own stimulus, all 16 subjects")
    print("=" * 84)
    print(f"{'Sub':>4} {'n':>3} {'cos':>7} {'cos_oth':>8} {'2way_all':>9} {'2way_pool':>10} {'2way_pair':>10}")
    per_subject = {}
    mappings = {}
    for sub_id in SUBJECTS:
        sub_dir = os.path.join(V2B_BASE, f"sub{sub_id}")
        with open(os.path.join(sub_dir, "predictions.json")) as f:
            predictions = json.load(f)
        mapping = trial_images(sub_id, predictions, keys_by_sub_syn, brain_emotions)
        mappings[sub_id] = mapping
        pt = score_condition(sub_dir, mapping, real, pool_names, pool_embs, clip_model, clip_processor)
        s = summarize(pt)
        per_subject[sub_id] = {"summary": s, "per_trial": pt}
        print(f"{sub_id:>4} {s['n']:>3} {s['cos']:>7.4f} {s['cos_other_mean']:>8.4f} "
              f"{s['2way_all']:>9.3f} {s['2way_pool']:>10.3f} {s['2way_pair']:>10.3f}")

    agg = {}
    for k in ["cos", "cos_minus_other", "2way_all", "2way_pool", "2way_pair"]:
        x = np.array([per_subject[s]["summary"][k] for s in SUBJECTS])
        lo, hi, _ = bootstrap_ci(x)
        null = 0.0 if k == "cos_minus_other" else (0.5 if k.startswith("2way") else None)
        entry = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "ci95": [float(lo), float(hi)]}
        if null is not None:
            entry["null"] = null
            entry["t_test_p"] = float(stats.ttest_1samp(x, null).pvalue)
            entry["wilcoxon_p"] = float(stats.wilcoxon(x - null).pvalue)
        agg[k] = entry
    print("-" * 84)
    for k, e in agg.items():
        extra = f"  vs {e['null']}: t p={e['t_test_p']:.2g}, Wilcoxon p={e['wilcoxon_p']:.2g}" if "null" in e else ""
        print(f"  {k:16s} {e['mean']:.4f} ± {e['std']:.4f}  CI [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}]{extra}")
    results["v2b"] = {"aggregate": agg,
                      "per_subject": {str(s): per_subject[s] for s in SUBJECTS}}

    # ── B) Subject 8 reference conditions ─────────────────────────────────────
    print("\n" + "=" * 84)
    print(f"B) Subject {ABLATION_SUBJECT} — REFINED vs. s11 controls (floor = random_gaussian, ceiling = true_image)")
    print("=" * 84)
    mapping = mappings[ABLATION_SUBJECT]
    conds = {"refined": per_subject[ABLATION_SUBJECT]["per_trial"]}
    for cond in ABLATION_CONDITIONS:
        cond_dir = os.path.join(ABLATION_BASE, cond)
        with open(os.path.join(cond_dir, "predictions.json")) as f:
            cond_preds = json.load(f)
        # s11 reuses s10b's Sub8 trial list — verify before trusting the shared mapping
        assert all(mapping[p["trial"]][1] == p["true_synset"] for p in cond_preds if p["trial"] in mapping)
        conds[cond] = score_condition(cond_dir, mapping, real, pool_names, pool_embs,
                                      clip_model, clip_processor)
    ti_trials = set(conds["true_image"])
    print(f"{'condition':18s} {'n':>3} {'cos':>7} {'cos-oth':>8} {'2way_all':>9} {'2way_pool':>10} {'2way_pair':>10}"
          f"   | matched n={len(ti_trials)}: {'cos':>6} {'2way_all':>8}  Wilcoxon p vs refined (cos)")
    for cond, pt in conds.items():
        s = summarize(pt)
        m = summarize({i: v for i, v in pt.items() if i in ti_trials})
        common = sorted(set(pt) & set(conds["refined"]))
        p = None
        if cond != "refined":
            p = float(stats.wilcoxon([pt[i]["cos"] for i in common],
                                     [conds["refined"][i]["cos"] for i in common]).pvalue)
        results["sub8_conditions"][cond] = {"summary": s, "summary_true_image_matched": m,
                                            "wilcoxon_p_cos_vs_refined": p, "per_trial": pt}
        print(f"{cond:18s} {s['n']:>3} {s['cos']:>7.4f} {s['cos_minus_other']:>8.4f} {s['2way_all']:>9.3f} "
              f"{s['2way_pool']:>10.3f} {s['2way_pair']:>10.3f}   | {m['cos']:>22.4f} {m['2way_all']:>8.3f}"
              f"  {'' if p is None else f'{p:.3g}'}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
