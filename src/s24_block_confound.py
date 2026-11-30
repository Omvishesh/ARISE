"""
Phase 24 — Block-design confound test for EEG-ImageNet content decoding

EEG-ImageNet presents each class as one block of 50 consecutive images (stored order: 98% of consecutive
trials share a class, runs of exactly 50, block order differs per subject). With a random-trial split
(s5, s9, s16, s18), training and test trials come from the same blocks, so an encoder can learn slow
block-level signals (drift, arousal, electrode state) that happen to map to a class, instead of the
image-evoked response (Li et al., TPAMI 2021, "The perils and pitfalls of block design for EEG
classification experiments"). Each class is exactly one block per subject, so holding out whole
classes holds out whole blocks: the test is then zero-shot, and block signals can't help.

Same encoder and recipe as s5 (ATM_E, InfoNCE with learnable temperature, AdamW 3e-4, wd 1e-4, 5-epoch
warmup + cosine, batch 512, grad clip 1.0), but a fixed number of epochs (no checkpoint selection on the
test set), under two splits with the same test size (20%, 5 folds per subject):
  random  random trials held out (test trials share blocks with training trials) — s5's design
  block   16 whole classes (= blocks) held out per fold — zero-shot
2-way identification is reported separately for different-class pairs and same-class pairs (the latter
are always from one block, so they can only be solved with image-specific information).
Zero-shot class decoding: 16-way among the held-out classes via the mean CLIP image embedding of each
class (centroids computed from the held-out images' CLIP embeddings — no EEG).

Reading: if different-class 2-way stays well above 50% under `block`, content decoding generalizes
to unseen blocks/classes (block confound not required). If it collapses toward 50%, the random-split
between-class numbers reflect block signals.

Input:  data/eeg_imagenet_preproc_cache.npz (s16), checkpoints/clip_image_embeddings.pt
Output: data/block_confound_results.json
"""

import os
import sys
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s5_train_clip_alignment import EEGCLIPEncoder, CLIPLoss
from s16_external_baseline_atms import build_cache

# ─── Config ───────────────────────────────────────────────────────────────────
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
RESULTS_PATH = "data/block_confound_results.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine
SUBJECTS = list(range(16))
RUN_SUBJECTS = SUBJECTS        # subjects to train; others only advance the RNG so splits match a full run
N_FOLDS = 5
EPOCHS = 40
WARMUP = 5
BATCH = 512
LR = 3e-4
SEED = 42


def train(X, Y, seed):
    torch.manual_seed(seed)
    model = EEGCLIPEncoder().to(DEVICE)
    loss_fn = CLIPLoss().to(DEVICE)
    params = list(model.parameters()) + list(loss_fn.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / WARMUP if e < WARMUP else
                                              max(0.01, 0.5 * (1 + math.cos(math.pi * (e - WARMUP) / max(1, EPOCHS - WARMUP)))))
    Xt, Yt = torch.from_numpy(X).to(DEVICE), Y.to(DEVICE)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(Xt[b]), Yt[b]).backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X):
    return torch.cat([F.normalize(model(torch.from_numpy(X[i:i + 512]).to(DEVICE)).float(), dim=-1).cpu()
                      for i in range(0, len(X), 512)])


def pair_metrics(pred, tgt, cls):
    S = (pred @ tgt.T).numpy()
    win = np.diag(S)[:, None] > S
    same = cls[:, None] == cls[None, :]
    off = ~np.eye(len(cls), dtype=bool)
    # zero-shot class decoding among the test classes, centroids from test images' CLIP embeddings
    uc = np.unique(cls)
    cent = F.normalize(torch.stack([tgt[torch.from_numpy(cls == c)].mean(0) for c in uc]), dim=-1)
    cpred = uc[(pred @ cent.T).argmax(1).numpy()]
    return {"two_way_all": float(win[off].mean()), "two_way_diff_class": float(win[~same].mean()),
            "two_way_same_class": float(win[same & off].mean()),
            "class_top1": float((cpred == cls).mean()), "class_chance": 1 / len(uc), "n_test": int(len(cls)),
            "n_test_classes": int(len(uc))}


def main():
    rng = np.random.default_rng(SEED)
    clip_emb = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    cache = build_cache(clip_emb)
    subj, images = cache["subj"], cache["images"]
    cls_all = np.array([n.split("_")[0] for n in images])
    Y_all = F.normalize(torch.stack([clip_emb[n].float() for n in images]), dim=-1)

    rows = []
    for sub in SUBJECTS:
        t0 = time.time()
        idx = np.where(subj == sub)[0]
        classes = np.unique(cls_all[idx])
        cperm = rng.permutation(classes)
        tperm = rng.permutation(idx)
        if sub not in RUN_SUBJECTS:
            continue
        res = {"subject": sub, "random": [], "block": []}
        for f in range(N_FOLDS):
            test_cls = set(cperm[f::N_FOLDS])
            splits = {"block": idx[np.isin(cls_all[idx], list(test_cls))],
                      "random": tperm[f::N_FOLDS]}
            for name, te in splits.items():
                tr = np.setdiff1d(idx, te)
                m = train(cache["eeg"][tr], Y_all[tr], SEED + 100 * sub + f)
                res[name].append(pair_metrics(predict(m, cache["eeg"][te]), Y_all[te], cls_all[te]))
                del m
                torch.cuda.empty_cache()
        for name in ("random", "block"):
            res[f"{name}_mean"] = {k: float(np.mean([r[k] for r in res[name]])) for k in res[name][0]}
        rows.append(res)
        r, b = res["random_mean"], res["block_mean"]
        print(f"sub {sub:2d} ({time.time() - t0:.0f}s) | random: diff {r['two_way_diff_class']:.3f} same {r['two_way_same_class']:.3f} "
              f"cls {r['class_top1']:.3f} | block (zero-shot): diff {b['two_way_diff_class']:.3f} same {b['two_way_same_class']:.3f} "
              f"cls {b['class_top1']:.3f} (chance {b['class_chance']:.3f})")

    out = {"config": {"n_folds": N_FOLDS, "epochs": EPOCHS, "batch": BATCH, "lr": LR}, "per_subject": rows, "summary": {}}
    print("\n" + "=" * 90)
    print("Held-out decoding, mean ± SD over 16 subjects (5 folds each)")
    print("=" * 90)
    for k in ["two_way_all", "two_way_diff_class", "two_way_same_class", "class_top1"]:
        r = np.array([x["random_mean"][k] for x in rows])
        b = np.array([x["block_mean"][k] for x in rows])
        ref = np.mean([x["block_mean"]["class_chance"] for x in rows]) if k == "class_top1" else 0.5
        out["summary"][k] = {"random": float(r.mean()), "random_sd": float(r.std(ddof=1)),
                             "block": float(b.mean()), "block_sd": float(b.std(ddof=1)), "chance": float(ref),
                             "p_block_vs_chance": float(stats.wilcoxon(b - ref).pvalue),
                             "p_random_vs_block": float(stats.wilcoxon(r, b).pvalue),
                             "subjects_block_above_chance": int((b > ref).sum())}
        s = out["summary"][k]
        print(f"  {k:20s} random {r.mean():.3f} ± {r.std(ddof=1):.3f} | block {b.mean():.3f} ± {b.std(ddof=1):.3f} "
              f"(chance {ref:.3f}; block vs chance p={s['p_block_vs_chance']:.4f}, {s['subjects_block_above_chance']}/16; "
              f"random vs block p={s['p_random_vs_block']:.4f})")
    with open(RESULTS_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
