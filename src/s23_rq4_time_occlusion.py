"""
Phase 23 — RQ4 seed: which EEG time segments, in which scalp regions, drive image decoding?
(`plan.md` §28, EEG-ImageNet, per-subject s5 encoders, s5's held-out trials, no training)

s5's input is 62 channels × 125 samples (250 Hz, 0–500 ms after image onset, baseline-corrected on the
first 48 ms, z-scored per channel). Each 50 ms bin (12–13 samples) is occluded (set to 0, the per-channel
mean after z-scoring), first across all channels and then within one channel group at a time, and the
drop in held-out 2-way retrieval is measured (16 subjects, Wilcoxon vs. 0 and vs. the mean bin).
Group × time drops are compared with occluding the same number of random channels in the same bin.

Expected if the encoder reads the visual evoked response: little dependence on the first ~50 ms (before
visual signals reach cortex), a peak around the P1/N1/P2 complex (~80–250 ms) over occipito-parietal
channels, and later contributions from parietal/temporal sites. These are hypotheses to test, not
results to assume. Caveat: the 48 ms baseline window is used by preprocessing, so the first bin is
partly flattened by construction.

Input:  data/eeg_imagenet_preproc_cache.npz (s16), checkpoints/eeg_clip_encoder_sub*.pt,
        checkpoints/clip_image_embeddings.pt
Output: data/rq4_time_occlusion_results.json
"""

import os
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s5_train_clip_alignment import EEGCLIPEncoder
from s16_external_baseline_atms import build_cache, s5_split
from s22_rq3_patch_attribution import channel_groups, two_way, encode

# ─── Config ───────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
RESULTS_PATH = "data/rq4_time_occlusion_results.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine
SUBJECTS = list(range(16))
SFREQ = 250
BIN_MS = 50
N_RANDOM = 10
SEED = 42
GROUPS = ["occipital", "parietal", "temporal", "central", "frontal"]


def main():
    rng = np.random.default_rng(SEED)
    clip_emb = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    cache = build_cache(clip_emb)
    subj, images = cache["subj"], cache["images"]
    T = cache["eeg"].shape[2]
    step = SFREQ * BIN_MS // 1000
    bins = [(a, min(a + step, T)) for a in range(0, T, step)]
    bins = [b for b in bins if b[1] - b[0] >= step // 2]
    labels = [f"{a * 1000 // SFREQ}-{b * 1000 // SFREQ}" for a, b in bins]
    groups = {k: v for k, v in channel_groups().items() if k in GROUPS}
    print(f"EEG {cache['eeg'].shape}, {len(bins)} bins of {BIN_MS} ms: {labels}")

    base = np.zeros(len(SUBJECTS))
    all_ch = np.zeros((len(SUBJECTS), len(bins)))
    grp = np.zeros((len(SUBJECTS), len(GROUPS), len(bins)))
    grp_rand = np.zeros_like(grp)
    for si, sub in enumerate(SUBJECTS):
        ck = torch.load(os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub}.pt"), map_location="cpu", weights_only=False)
        enc = EEGCLIPEncoder().to(DEVICE).eval()
        enc.load_state_dict(ck["model_state_dict"])
        _, va = s5_split(subj, sub)
        eeg = cache["eeg"][va]
        tgt = F.normalize(torch.stack([clip_emb[n].float() for n in images[va]]), dim=-1)
        base[si] = two_way(encode(enc, eeg), tgt)

        def occ(chs, a, b):
            x = eeg.copy()
            x[:, chs, a:b] = 0.0
            return two_way(encode(enc, x), tgt)
        for bi, (a, b) in enumerate(bins):
            all_ch[si, bi] = occ(np.arange(62), a, b)
            for gi, g in enumerate(GROUPS):
                grp[si, gi, bi] = occ(groups[g], a, b)
                grp_rand[si, gi, bi] = np.mean([occ(rng.choice(62, len(groups[g]), replace=False), a, b)
                                                for _ in range(N_RANDOM)])
        print(f"sub {sub:2d}: 2-way {base[si]:.3f} | all-channel drop by bin (pts): "
              + " ".join(f"{(base[si] - v) * 100:+.1f}" for v in all_ch[si]))
        del enc
        torch.cuda.empty_cache()

    drop = (base[:, None] - all_ch) * 100
    gdrop = (base[:, None, None] - grp) * 100
    rdrop = (base[:, None, None] - grp_rand) * 100
    res = {"config": {"bin_ms": BIN_MS, "bins": labels, "groups": {g: len(groups[g]) for g in GROUPS},
                      "n_random": N_RANDOM},
           "base_two_way": base.tolist(),
           "all_channels": {"drop_pts_mean": drop.mean(0).tolist(), "drop_pts_per_subject": drop.tolist(),
                            "p_vs_zero": [float(stats.wilcoxon(d).pvalue) for d in drop.T],
                            "p_vs_mean_bin": [float(stats.wilcoxon(d - drop.mean(1)).pvalue) for d in drop.T]},
           "groups": {}}
    print("\n" + "=" * 96)
    print("Drop in held-out 2-way retrieval (pts) when one 50 ms bin is occluded, mean over 16 subjects")
    print("=" * 96)
    print(f"{'':22s}" + "".join(f"{l:>9s}" for l in labels))
    print(f"{'all 62 channels':22s}" + "".join(f"{v:+9.2f}" for v in drop.mean(0)))
    print(f"{'  p vs 0':22s}" + "".join(f"{p:9.4f}" for p in res["all_channels"]["p_vs_zero"]))
    for gi, g in enumerate(GROUPS):
        excess = gdrop[:, gi] - rdrop[:, gi]
        p = [float(stats.wilcoxon(e).pvalue) if np.any(e != 0) else 1.0 for e in excess.T]
        res["groups"][g] = {"drop_pts_mean": gdrop[:, gi].mean(0).tolist(),
                            "random_drop_pts_mean": rdrop[:, gi].mean(0).tolist(),
                            "excess_pts_mean": excess.mean(0).tolist(), "p_excess": p}
        print(f"{g + f' ({len(groups[g])})':22s}" + "".join(f"{v:+9.2f}" for v in gdrop[:, gi].mean(0)))
        print(f"{'  excess vs random':22s}" + "".join(f"{v:+9.2f}" for v in excess.mean(0)))
        print(f"{'  p excess':22s}" + "".join(f"{v:9.4f}" for v in p))
    peak = int(np.argmax(drop.mean(0)))
    res["peak_bin"] = labels[peak]
    print(f"\nPeak all-channel bin: {labels[peak]} ms; mean base 2-way {base.mean():.3f}")
    with open(RESULTS_PATH, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
