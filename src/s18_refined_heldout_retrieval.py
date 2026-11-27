"""
Phase 18 — Held-out re-test: original s5 encoder vs. s5e refined embedding for retrieval

CLAUDE.md's "two encoders" rule (use the original s5 encoder for retrieval, refined s5e for
generation) rested on s9's Top-1 41% → 19%, but Phase 16 showed s9 was measured on training trials.
This re-runs that comparison on held-out data.

s5 and s5e use *different* 90/10 splits over the same per-subject trial order (valid trials in .pth
file order):
  - s5:  torch.randperm(seed=42+sub), first 10% held out  (rebuilt by s16.s5_split, verified 16/16)
  - s5e: np.random.RandomState(42).permutation(n), first n//10 held out (same seed for every subject)
s5e trains on ~90% of s5's held-out trials, so three test sets are used:
  A) "clean": trials held out from BOTH s5 and s5e (~1%, ~35/subject) → n-way retrieval within that pool
  B) s5-held-out pool (200): unseen by the encoder, mostly seen by the refiner → optimistic for refined
  C) training pool (200, in both training sets) → reproduces the leaked s9 setting
Split check for s5e: recompute the clean-input mean cosine on its held-out set vs. saved best_val_cos.
Also compares the refined cosine (the s5e headline metric) with a constant predictor that outputs the
mean training-image CLIP embedding for every trial. Also reports embedding collapse: mean pairwise cosine between predictions (higher = more collapsed).

Input:  data/eeg_imagenet_preproc_cache.npz (from s16), checkpoints/clip_image_embeddings.pt,
        checkpoints/eeg_clip_encoder_sub{N}.pt, checkpoints/diffusion_prior_sub{N}.pt
Output: data/refined_heldout_retrieval_results.json
"""

import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s5_train_clip_alignment import EEGCLIPEncoder
from s5e_train_diffusion_prior import EmbeddingRefinementNet
from s13_significance_tests import bootstrap_ci
from s16_external_baseline_atms import build_cache, s5_split, class_top1

# ─── Config ───────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
RESULTS_PATH = "data/refined_heldout_retrieval_results.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine
SUBJECTS = list(range(16))
S5E_SEED = 42
POOL_SIZE = 200
N_WAYS = [2, 4, 10]
N_WAY_DRAWS = 50
EVAL_SEED = 42


def s5e_split(n):
    perm = np.random.RandomState(S5E_SEED).permutation(n)
    n_val = max(1, n // 10)
    return perm[n_val:], perm[:n_val]           # positions within the subject's trial list


def retrieval(pred, targets, rng):
    sims = pred @ targets.T
    own = sims.diag()
    rank = (sims > own[:, None]).sum(1)
    n = len(own)
    out = {"n": n, "top1": float((rank < 1).float().mean()), "top5": float((rank < 5).float().mean())}
    for k in N_WAYS:
        acc = []
        for i in range(n):
            others = np.delete(np.arange(n), i)
            for _ in range(N_WAY_DRAWS):
                acc.append(float((sims[i, rng.choice(others, k - 1, replace=False)] < own[i]).all()))
        out[f"{k}way"] = float(np.mean(acc))
    off = pred @ pred.T
    out["mean_pairwise_cos_pred"] = float((off.sum() - off.diag().sum()) / (n * (n - 1)))
    return out


@torch.no_grad()
def predict(encoder, refiner, eeg):
    orig, ref = [], []
    for i in range(0, len(eeg), 256):
        e = F.normalize(encoder(torch.from_numpy(eeg[i:i + 256]).to(DEVICE)).float(), dim=-1)
        orig.append(e)
        ref.append(refiner(e, torch.zeros(len(e), dtype=torch.long, device=DEVICE)))
    return F.normalize(torch.cat(orig), dim=-1), F.normalize(torch.cat(ref), dim=-1)


def main():
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    cache = build_cache(clip_embeddings)
    image_emb = torch.stack([F.normalize(clip_embeddings[n].float(), dim=-1) for n in cache["images"]]).to(DEVICE)
    synsets = np.array([n.split("_")[0] for n in cache["images"]])

    results = {"per_subject": {}}
    for sub in SUBJECTS:
        rng = np.random.default_rng(EVAL_SEED + sub)
        idx = np.where(cache["subj"] == sub)[0]
        s5_tr, s5_va = s5_split(cache["subj"], sub)
        e_tr_pos, e_va_pos = s5e_split(len(idx))
        e_tr, e_va = set(idx[e_tr_pos]), set(idx[e_va_pos])
        clean = np.array(sorted(set(s5_va) & e_va))
        both_train = np.array(sorted(set(s5_tr) & e_tr))

        ck = torch.load(os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub}.pt"), map_location="cpu", weights_only=False)
        enc = EEGCLIPEncoder().to(DEVICE).eval()
        enc.load_state_dict(ck["model_state_dict"])
        cents = F.normalize(ck["class_centroids"].float(), dim=-1).to(DEVICE)
        syn_idx = {s: i for i, s in enumerate(ck["synset_list"])}
        labels = np.array([syn_idx[s] for s in synsets])
        rk = torch.load(os.path.join(CHECKPOINT_DIR, f"diffusion_prior_sub{sub}.pt"), map_location="cpu", weights_only=False)
        cfg = rk["config"]
        ref = EmbeddingRefinementNet(embed_dim=cfg["clip_dim"], hidden_dim=cfg["hidden_dim"],
                                     num_layers=cfg["num_layers"]).to(DEVICE).eval()
        ref.load_state_dict(rk["model_state_dict"])

        # s5e split check
        e_va_arr = idx[e_va_pos]
        _, r_va = predict(enc, ref, cache["eeg"][e_va_arr])
        val_cos = float((r_va * image_emb[e_va_arr]).sum(-1).mean())
        split_ok = abs(val_cos - float(rk["best_val_cos"])) < 0.01
        # constant predictor: mean CLIP embedding of s5e's training images, same for every trial
        mean_emb = F.normalize(image_emb[idx[e_tr_pos]].mean(0), dim=-1)
        const_cos = float((image_emb[e_va_arr] @ mean_emb).mean())
        o_va, _ = predict(enc, ref, cache["eeg"][e_va_arr])
        orig_cos = float((o_va * image_emb[e_va_arr]).sum(-1).mean())

        sub_res = {"n_clean": int(len(clean)), "s5e_val_cos_recomputed": val_cos,
                   "s5e_val_cos_saved": float(rk["best_val_cos"]), "s5e_split_check_ok": bool(split_ok),
                   "s5e_val_cos_original": orig_cos, "s5e_val_cos_constant_mean_predictor": const_cos}
        pools = {"A_clean": clean,
                 "B_s5_heldout": rng.choice(s5_va, POOL_SIZE, replace=False),
                 "C_train": rng.choice(both_train, POOL_SIZE, replace=False)}
        for pname, pool in pools.items():
            o, r = predict(enc, ref, cache["eeg"][pool])
            sub_res[pname] = {"original": retrieval(o, image_emb[pool], rng),
                              "refined": retrieval(r, image_emb[pool], rng)}
            sub_res[pname]["original"]["class_top1_80way"] = class_top1(o, labels[pool], cents)
            sub_res[pname]["refined"]["class_top1_80way"] = class_top1(r, labels[pool], cents)
        results["per_subject"][str(sub)] = sub_res
        a = sub_res["A_clean"]
        print(f"Sub {sub:2d}: clean n={len(clean):3d} | s5e val cos {val_cos:.4f} vs saved {rk['best_val_cos']:.4f} "
              f"{'OK' if split_ok else 'MISMATCH'} | clean 2way orig {a['original']['2way']:.3f} ref {a['refined']['2way']:.3f} | "
              f"train top1 orig {sub_res['C_train']['original']['top1']:.3f} ref {sub_res['C_train']['refined']['top1']:.3f}")
        del enc, ref
        torch.cuda.empty_cache()

    # ── Aggregate ─────────────────────────────────────────────────────────────
    agg = {}
    print("\n" + "=" * 100)
    print("Mean over 16 subjects. A = held out from both s5 and s5e (n-way within ~35); B = s5 held-out (200-way, "
          "refiner saw most); C = training (200-way)")
    print("=" * 100)
    metrics = ["top1", "top5", "2way", "4way", "10way", "class_top1_80way", "mean_pairwise_cos_pred"]
    for pname in ["A_clean", "B_s5_heldout", "C_train"]:
        agg[pname] = {}
        for m in metrics:
            o = np.array([results["per_subject"][str(s)][pname]["original"][m] for s in SUBJECTS])
            r = np.array([results["per_subject"][str(s)][pname]["refined"][m] for s in SUBJECTS])
            p = float(stats.wilcoxon(o, r).pvalue) if np.any(o != r) else 1.0
            agg[pname][m] = {"original": {"mean": float(o.mean()), "std": float(o.std(ddof=1)), "ci95": list(bootstrap_ci(o)[:2])},
                             "refined": {"mean": float(r.mean()), "std": float(r.std(ddof=1)), "ci95": list(bootstrap_ci(r)[:2])},
                             "refined_minus_original": float((r - o).mean()), "wilcoxon_p": p}
            print(f"{pname:13s} {m:24s} original {o.mean():.3f} ± {o.std(ddof=1):.3f}   refined {r.mean():.3f} ± "
                  f"{r.std(ddof=1):.3f}   Δ {(r - o).mean():+.3f}  Wilcoxon p={p:.4f}")
        print()
    n_ok = sum(results["per_subject"][str(s)]["s5e_split_check_ok"] for s in SUBJECTS)
    print(f"s5e split check passed for {n_ok}/16 subjects; clean n per subject = "
          f"{[results['per_subject'][str(s)]['n_clean'] for s in SUBJECTS]}")
    for k in ["s5e_val_cos_original", "s5e_val_cos_recomputed", "s5e_val_cos_constant_mean_predictor"]:
        x = np.array([results["per_subject"][str(s)][k] for s in SUBJECTS])
        agg[k] = {"mean": float(x.mean()), "std": float(x.std(ddof=1))}
        print(f"cosine to target on s5e held-out, {k:38s} {x.mean():.4f} ± {x.std(ddof=1):.4f}")
    results["aggregate"] = agg
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
