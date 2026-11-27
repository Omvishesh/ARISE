"""
Phase 21 — RQ2 preliminary: persistence and overlap of decoded emotional states (SEED-IV, `plan.md` §26)

Uses the per-window probabilities saved by s20 (5 seeds × 15 LOSO folds; no training here, CPU only).
For every held-out subject and clip, on windows with a full 32 s causal context:

  dwell        mean run length of the argmax state (s)
  persistence  dwell / dwell of the same argmax sequence with its time order shuffled (1 = no
               persistence beyond the state frequencies)
  transitions  argmax changes per minute
  time_in_lbl  fraction of windows whose argmax is the clip's label
  onset        time until the argmax first equals the clip label for ONSET_RUN consecutive windows
  entropy      normalized entropy of E(t) (0 = one state, 1 = uniform)
  mixed        fraction of windows whose second-most-likely state has p >= MIXED_P ("overlap")

Why these need controls: argmax persistence is produced partly by the model (smoothing makes
states last by construction) and partly by slow EEG drift, which a model trained on shuffled
labels also sees. So each measure is compared with the permuted-label model, and validity is
tested with inter-subject correlation (ISC): if the timing of transitions or of mixed states is
driven by the film, it should replicate across subjects watching the same clip (null = circular
shifts). Labels are constant within a clip, so there is no ground truth for when a state starts
or ends; onset is relative to the clip label, and only for windows after the 32 s context.

Input:  data/rq1_seeds_probs.npz (s20), data/seed_iv_de_2s_cache.npz (labels/indices)
Output: data/rq2_persistence_results.json
"""

import os
import sys
import json

import numpy as np
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s15_rq1_temporal_seed import trial_slices, CACHE_PATH, WINDOW_SEC

# ─── Config ───────────────────────────────────────────────────────────────────
PROBS_PATH = "data/rq1_seeds_probs.npz"
RESULTS_PATH = "data/rq2_persistence_results.json"
MODELS = ["independent", "smoothed", "transformer", "permuted"]
MEASURES = ["dwell_s", "persistence", "transitions_per_min", "time_in_label", "onset_s",
            "entropy", "mixed"]
ONSET_RUN = 5            # consecutive windows (10 s)
MIXED_P = 0.30
N_SHUFFLE = 20
N_ISC_NULL = 200
SEED = 42


def runs(a):
    """Lengths of runs of equal values."""
    cuts = np.where(np.diff(a) != 0)[0] + 1
    return np.diff(np.concatenate([[0], cuts, [len(a)]]))


def onset(a, label):
    hit = (a == label).astype(int)
    if len(hit) < ONSET_RUN:
        return np.nan
    s = np.convolve(hit, np.ones(ONSET_RUN, int), "valid")
    i = np.where(s == ONSET_RUN)[0]
    return float(i[0] * WINDOW_SEC) if len(i) else np.nan


def clip_measures(p, label, rng):
    a = p.argmax(1)
    dwell = runs(a).mean()
    null = np.mean([runs(rng.permutation(a)).mean() for _ in range(N_SHUFFLE)])
    ps = np.sort(p, axis=1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(3)
    return {"dwell_s": dwell * WINDOW_SEC, "persistence": dwell / null,
            "transitions_per_min": (np.diff(a) != 0).sum() / (len(a) * WINDOW_SEC / 60),
            "time_in_label": float((a == label).mean()), "onset_s": onset(a, label),
            "entropy": float(ent.mean()), "mixed": float((ps[:, 1] >= MIXED_P).mean())}, ent, a


def isc_fast(series, rng):
    """series: list per clip of [subjects, T]. Leave-one-out r, averaged; null = circular shifts."""
    def one(s):
        S = s.shape[0]
        others = (s.sum(0, keepdims=True) - s) / (S - 1)
        x = s - s.mean(1, keepdims=True)
        y = others - others.mean(1, keepdims=True)
        den = np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
        ok = den > 0
        return float(((x * y).sum(1)[ok] / den[ok]).mean()) if ok.any() else np.nan
    per_clip = np.array([one(s) for s in series])
    obs = np.nanmean(per_clip)
    null = []
    for _ in range(N_ISC_NULL):
        vals = []
        for s in series:
            S, L = s.shape
            sh = rng.integers(1, L, size=S)
            idx = (np.arange(L)[None, :] - sh[:, None]) % L
            vals.append(one(s[np.arange(S)[:, None], idx]))
        null.append(np.nanmean(vals))
    null = np.array(null)
    return {"isc": float(obs), "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "p_perm": float((np.sum(null >= obs) + 1) / (N_ISC_NULL + 1)), "per_clip": per_clip.tolist()}


def main(probs_path=PROBS_PATH, results_path=RESULTS_PATH):
    rng = np.random.default_rng(SEED)
    with np.load(CACHE_PATH) as d:
        data = {k: d[k] for k in ("y", "subj", "sess", "trial")}
    with np.load(probs_path) as d:
        probs = {k: d[k] for k in d.files}
    n_seeds = len([k for k in probs if k.startswith("transformer_s")])
    subjects = sorted(np.unique(data["subj"]).tolist())
    valid = ~np.isnan(probs["transformer_s0"][:, 0])
    print(f"{n_seeds} seeds, {len(subjects)} subjects, {valid.sum()} windows with full context")

    results = {"config": {"onset_run_windows": ONSET_RUN, "mixed_p": MIXED_P,
                          "window_sec": WINDOW_SEC, "n_seeds": n_seeds}, "models": {}}
    per_subj = {}   # (model, measure) -> (seeds, subjects)
    isc_store = {}
    for m in MODELS:
        vals = {q: np.full((n_seeds, len(subjects)), np.nan) for q in MEASURES}
        never = np.zeros((n_seeds, len(subjects)))
        isc_rows = {"transition": [], "entropy": []}
        for k in range(n_seeds):
            P = probs[f"{m}_s{k}"]
            ent_series, tr_series = [], []
            per_clip = {}   # (ses, trial) -> list over subjects of (ent, transitions)
            for j, sub in enumerate(subjects):
                rows = []
                for a, b in trial_slices(data, data["subj"] == sub):
                    ok = valid[a:b]
                    p = P[a:b][ok]
                    r, ent, arg = clip_measures(p, int(data["y"][a]), rng)
                    rows.append(r)
                    per_clip.setdefault((int(data["sess"][a]), int(data["trial"][a])), []).append(
                        (ent, np.concatenate([[0.0], (np.diff(arg) != 0).astype(float)])))
                for q in MEASURES:
                    vals[q][k, j] = np.nanmean([r[q] for r in rows])
                never[k, j] = np.mean([np.isnan(r["onset_s"]) for r in rows])
            for key, lst in per_clip.items():
                L = min(len(e) for e, _ in lst)
                ent_series.append(np.stack([e[:L] for e, _ in lst]))
                tr_series.append(np.stack([t[:L] for _, t in lst]))
            isc_rows["entropy"].append(isc_fast(ent_series, rng))
            isc_rows["transition"].append(isc_fast(tr_series, rng))
        res = {}
        for q in MEASURES:
            per_subj[(m, q)] = vals[q]
            res[q] = {"mean": float(np.nanmean(vals[q])),
                      "seed_sd": float(np.nanmean(vals[q], 1).std(ddof=1)) if n_seeds > 1 else None,
                      "subject_sd": float(np.nanmean(vals[q], 0).std(ddof=1))}
        res["onset_never_frac"] = float(never.mean())
        for name, lst in isc_rows.items():
            res[f"{name}_isc"] = {"isc_mean": float(np.mean([x["isc"] for x in lst])),
                                  "null_mean": float(np.mean([x["null_mean"] for x in lst])),
                                  "null_sd": float(np.mean([x["null_sd"] for x in lst])),
                                  "p_max_over_seeds": float(max(x["p_perm"] for x in lst)),
                                  "per_seed": lst}
        results["models"][m] = res

    print("\n" + "=" * 100)
    print("Per-clip measures, mean over subjects and seeds (± SD over seeds)")
    print("=" * 100)
    print(f"{'model':12s}" + "".join(f"{q:>21s}" for q in MEASURES))
    for m in MODELS:
        r = results["models"][m]
        cells = [f"{r[q]['mean']:9.3f}±{(r[q]['seed_sd'] or 0):.3f}" for q in MEASURES]
        print(f"{m:12s}" + "".join(f"{c:>21s}" for c in cells))
    print("\nISC within clip (mean over seeds; p = worst seed, 200 circular shifts)")
    for m in MODELS:
        r = results["models"][m]
        for name in ("transition", "entropy"):
            x = r[f"{name}_isc"]
            print(f"  {m:12s} {name:10s} ISC {x['isc_mean']:+.4f} (null {x['null_mean']:+.4f}±{x['null_sd']:.4f}, "
                  f"p≤{x['p_max_over_seeds']:.3f})")
        print(f"  {m:12s} onset never reached in {r['onset_never_frac']:.1%} of clips")

    print("\nISC vs. permuted, paired over clips (per-clip ISC averaged over seeds; Wilcoxon)")
    results["isc_vs_permuted"] = {}
    for m in ["independent", "smoothed", "transformer"]:
        row = {}
        for name in ("transition", "entropy"):
            a = np.mean([x["per_clip"] for x in results["models"][m][f"{name}_isc"]["per_seed"]], 0)
            b = np.mean([x["per_clip"] for x in results["models"]["permuted"][f"{name}_isc"]["per_seed"]], 0)
            ok = ~(np.isnan(a) | np.isnan(b))
            row[name] = {"diff": float(np.mean(a[ok] - b[ok])), "p": float(stats.wilcoxon(a[ok], b[ok]).pvalue),
                         "n_clips": int(ok.sum())}
        results["isc_vs_permuted"][m] = row
        print(f"  {m:12s} transition ΔISC {row['transition']['diff']:+.4f} (p={row['transition']['p']:.4f}) | "
              f"entropy ΔISC {row['entropy']['diff']:+.4f} (p={row['entropy']['p']:.4f})")

    print("\nPaired Wilcoxon vs. permuted (15 subjects, seed-averaged). Entropy/mixed are not comparable:")
    print("the permuted model is near-uniform by construction, so only persistence/label measures are shown")
    results["vs_permuted"] = {}
    for m in ["independent", "smoothed", "transformer"]:
        row = {}
        for q in MEASURES:
            a, b = np.nanmean(per_subj[(m, q)], 0), np.nanmean(per_subj[("permuted", q)], 0)
            row[q] = {"diff": float(np.mean(a - b)), "p": float(stats.wilcoxon(a, b).pvalue)}
        results["vs_permuted"][m] = row
        print(f"  {m:12s} " + " ".join(f"{q} {row[q]['diff']:+.3f} (p={row[q]['p']:.3f})" for q in
                                       ["persistence", "time_in_label", "onset_s", "mixed"]))

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {results_path}")


if __name__ == "__main__":
    main()
