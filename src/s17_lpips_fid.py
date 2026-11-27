"""
Phase 17 — Low-level Reconstruction Metrics: LPIPS, PixCorr, FID (generated vs. real stimulus pixels)

`next_iteration_plan.md` item 4 / `plan.md` P0 #4. Needs the raw stimulus JPEGs, now fetched from the
ILSVRC-2012 train set (Kaggle) into STIMULUS_DIR; 2 of the 20 generation classes aren't in ILSVRC-1k,
so their trials are dropped. Same trial→image mapping as s13b/s14.

Per trial (lower LPIPS / higher PixCorr = closer):
  lpips        LPIPS(AlexNet) to its own stimulus
  lpips_other  mean LPIPS to the subject's other trials' stimuli
  2way_lpips   fraction of other stimuli farther (by LPIPS) than its own (chance 50%)
  pixcorr      pixel correlation to its own stimulus (grayscale, 425x425, as in MindEye)

A) V2b, all 16 subjects; B) Subject 8 REFINED vs. s11 controls (floor random_gaussian, ceiling
true_image); C) FID, all V2b images vs. their stimuli, with a real-vs-real reference FID at the same
sample size (FID is strongly biased at n of a few hundred, so only the comparison is meaningful).

Input:  generated_images/multi_subject_ipadapter/, generated_images/ern_ablation_sub8/,
        STIMULUS_DIR/*.JPEG, data/eeg_imagenet_emotions.json
Output: data/lpips_fid_results.json
"""

import os
import sys
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import linalg, stats

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s14_clip_similarity import trial_images, ABLATION_CONDITIONS, ABLATION_BASE, ABLATION_SUBJECT
from s13_significance_tests import bootstrap_ci

# ─── Config ───────────────────────────────────────────────────────────────────
STIMULUS_DIR = "/mnt/zoneA/arise_data/imagenet_stimuli/train"
V2B_BASE = "generated_images/multi_subject_ipadapter"
BRAIN_EMOTIONS_PATH = "data/eeg_imagenet_emotions.json"
RESULTS_PATH = "data/lpips_fid_results.json"
SUBJECTS = list(range(16))
LPIPS_SIZE = 256
PIXCORR_SIZE = 425
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine
SEED = 42


def load_square(path, size):
    """Center-crop to square, resize, return float tensor [3, size, size] in [0, 1]."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


def pixcorr(a, b):
    ga = (a * torch.tensor([0.299, 0.587, 0.114])[:, None, None]).sum(0).flatten()
    gb = (b * torch.tensor([0.299, 0.587, 0.114])[:, None, None]).sum(0).flatten()
    return float(np.corrcoef(ga.numpy(), gb.numpy())[0, 1])


@torch.no_grad()
def lpips_matrix(loss_fn, gen, stim):
    """gen, stim: [n, 3, H, W] in [0,1] -> [n_gen, n_stim] LPIPS distances."""
    g, s = (gen * 2 - 1).to(DEVICE), (stim * 2 - 1).to(DEVICE)
    out = torch.empty(len(g), len(s))
    for i in range(len(g)):
        for j in range(0, len(s), 64):
            out[i, j:j + 64] = loss_fn(g[i:i + 1].expand(len(s[j:j + 64]), -1, -1, -1), s[j:j + 64]).flatten().cpu()
    return out


def score_condition(img_dir, mapping, loss_fn):
    trials = sorted(i for i, (im, _) in mapping.items()
                    if os.path.exists(os.path.join(STIMULUS_DIR, im))
                    and os.path.exists(os.path.join(img_dir, f"t{i:03d}_pred_v0.png")))
    if not trials:
        return None
    gen_paths = [os.path.join(img_dir, f"t{i:03d}_pred_v0.png") for i in trials]
    stim_paths = [os.path.join(STIMULUS_DIR, mapping[i][0]) for i in trials]
    D = lpips_matrix(loss_fn, torch.stack([load_square(p, LPIPS_SIZE) for p in gen_paths]),
                     torch.stack([load_square(p, LPIPS_SIZE) for p in stim_paths]))
    per_trial = {}
    for a, i in enumerate(trials):
        others = torch.cat([D[a, :a], D[a, a + 1:]])
        per_trial[i] = {
            "image": mapping[i][0], "lpips": float(D[a, a]), "lpips_other": float(others.mean()),
            "2way_lpips": float((others > D[a, a]).float().mean()),
            "pixcorr": pixcorr(load_square(gen_paths[a], PIXCORR_SIZE), load_square(stim_paths[a], PIXCORR_SIZE)),
        }
    return per_trial


def summarize(pt):
    out = {"n": len(pt)}
    for k in ["lpips", "lpips_other", "2way_lpips", "pixcorr"]:
        out[k] = float(np.mean([v[k] for v in pt.values()]))
    out["lpips_other_minus_own"] = out["lpips_other"] - out["lpips"]
    return out


@torch.no_grad()
def inception_feats(paths, model):
    feats = []
    for i in range(0, len(paths), 50):
        x = torch.stack([load_square(p, 299) for p in paths[i:i + 50]]).to(DEVICE)
        feats.append(model(x)[0].squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(feats)


def fid(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * np.real(covmean)))


def main():
    import lpips
    from pytorch_fid.inception import InceptionV3

    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)
    keys_by_sub_syn = defaultdict(list)
    for key, val in brain_emotions.items():
        keys_by_sub_syn[(val["subject"], val["synset"])].append(key)
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
    results = {}

    # ── A) V2b, 16 subjects ───────────────────────────────────────────────────
    print("=" * 80)
    print("A) V2b — LPIPS / PixCorr vs. own stimulus (lower LPIPS = closer)")
    print("=" * 80)
    print(f"{'Sub':>4} {'n':>3} {'lpips':>7} {'lp_oth':>7} {'2way':>6} {'pixcorr':>8}")
    per_subject, mappings = {}, {}
    for sub in SUBJECTS:
        sub_dir = os.path.join(V2B_BASE, f"sub{sub}")
        with open(os.path.join(sub_dir, "predictions.json")) as f:
            mapping = trial_images(sub, json.load(f), keys_by_sub_syn, brain_emotions)
        mappings[sub] = mapping
        pt = score_condition(sub_dir, mapping, loss_fn)
        s = summarize(pt)
        per_subject[sub] = {"summary": s, "per_trial": pt}
        print(f"{sub:>4} {s['n']:>3} {s['lpips']:>7.4f} {s['lpips_other']:>7.4f} {s['2way_lpips']:>6.3f} {s['pixcorr']:>8.4f}")
    agg = {}
    for k, null in [("lpips", None), ("lpips_other_minus_own", 0.0), ("2way_lpips", 0.5), ("pixcorr", 0.0)]:
        x = np.array([per_subject[s]["summary"][k] for s in SUBJECTS])
        lo, hi, _ = bootstrap_ci(x)
        e = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "ci95": [lo, hi]}
        if null is not None:
            e.update(null=null, t_test_p=float(stats.ttest_1samp(x, null).pvalue),
                     wilcoxon_p=float(stats.wilcoxon(x - null).pvalue))
        agg[k] = e
        print(f"  {k:22s} {e['mean']:.4f} ± {e['std']:.4f}  CI [{lo:.4f}, {hi:.4f}]"
              + (f"  vs {null}: t p={e['t_test_p']:.2g}, Wilcoxon p={e['wilcoxon_p']:.2g}" if null is not None else ""))
    results["v2b"] = {"aggregate": agg, "per_subject": {str(s): per_subject[s] for s in SUBJECTS}}

    # ── B) Subject 8 controls ─────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"B) Subject {ABLATION_SUBJECT} — REFINED vs. s11 controls")
    print("=" * 80)
    conds = {"refined": per_subject[ABLATION_SUBJECT]["per_trial"]}
    for cond in ABLATION_CONDITIONS:
        conds[cond] = score_condition(os.path.join(ABLATION_BASE, cond), mappings[ABLATION_SUBJECT], loss_fn)
    results["sub8_conditions"] = {}
    print(f"{'condition':18s} {'n':>3} {'lpips':>7} {'oth-own':>8} {'2way':>6} {'pixcorr':>8}  Wilcoxon p (lpips) vs refined")
    for cond, pt in conds.items():
        s = summarize(pt)
        common = sorted(set(pt) & set(conds["refined"]))
        p = None if cond == "refined" else float(stats.wilcoxon(
            [pt[i]["lpips"] for i in common], [conds["refined"][i]["lpips"] for i in common]).pvalue)
        results["sub8_conditions"][cond] = {"summary": s, "wilcoxon_p_lpips_vs_refined": p, "per_trial": pt}
        print(f"{cond:18s} {s['n']:>3} {s['lpips']:>7.4f} {s['lpips_other_minus_own']:>8.4f} {s['2way_lpips']:>6.3f} "
              f"{s['pixcorr']:>8.4f}  {'' if p is None else f'{p:.3g}'}")

    # ── C) FID ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("C) FID (Inception pool3), V2b pooled vs. stimuli")
    print("=" * 80)
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(DEVICE).eval()
    gen_paths, stim_paths = [], []
    for sub in SUBJECTS:
        for i, v in per_subject[sub]["per_trial"].items():
            gen_paths.append(os.path.join(V2B_BASE, f"sub{sub}", f"t{i:03d}_pred_v0.png"))
            stim_paths.append(os.path.join(STIMULUS_DIR, v["image"]))
    n = len(gen_paths)
    f_gen = inception_feats(gen_paths, inception)
    f_stim = inception_feats(stim_paths, inception)
    fid_gen = fid(f_gen, f_stim)
    # reference: real vs. real at the same n, from stimuli NOT in the eval set
    rng = np.random.default_rng(SEED)
    eval_set = set(os.path.basename(p) for p in stim_paths)
    pool = sorted(p for p in os.listdir(STIMULUS_DIR) if p.endswith(".JPEG") and p not in eval_set)
    fid_ref = None
    if len(pool) >= n:
        ref = [os.path.join(STIMULUS_DIR, p) for p in rng.choice(pool, n, replace=False)]
        fid_ref = fid(inception_feats(ref, inception), f_stim)
    print(f"  n = {n} image pairs ({len(eval_set)} unique stimuli)")
    print(f"  FID(V2b generated, stimuli)           = {fid_gen:.1f}")
    print(f"  FID(other real stimuli, stimuli) ref  = {fid_ref if fid_ref is None else round(fid_ref, 1)}"
          + ("" if fid_ref is not None else f"  (needs {n} non-eval stimuli on disk, have {len(pool)})"))
    results["fid"] = {"n": n, "n_unique_stimuli": len(eval_set), "fid_v2b_vs_stimuli": fid_gen,
                      "fid_real_reference_same_n": fid_ref}

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
