"""
Phase 20 — RQ1 robustness (multi-seed) + ΔE(t) validation with known change points (SEED-IV)

Two gaps left by Phase 15 (s15, one seed):
  1. Transformer vs. causal smoothing was +3.6 pts at window level (p=0.015) from a single seed,
     and not significant at clip level. Here: N_SEEDS independent seeds per LOSO fold, reported as
     seed-mean ± seed-SD, plus tests on per-subject seed-averaged accuracy and a seed ensemble.
  2. ΔE(t) had no ground truth: labels are constant within a clip. Here: a SPLICE test gives a known
     change point. For every pair of consecutive clips (A, B) in a held-out subject-session, the
     last SPLICE_LEN windows of A are followed by the first SPLICE_LEN windows of B, and each model
     is run causally across the cut. Every splice has a stimulus discontinuity; only splices whose
     3-class labels differ contain an emotion change. If ΔE measures emotion change, the net change
     D(k) = ||E(cut-1+k) - E(cut-1)|| must be larger for different-label than for same-label splices
     (AUC > 0.5). Two floors: the permuted-label model (a label-free projection of the same EEG; it
     can still see that EEG changes more at an emotion cut) and raw_de (net change of the causal
     16-window mean of the DE features, no model). ΔE is validated only if it beats both, paired. Tracking: for different-label
     splices, does the argmax switch to B's label, and how many windows after the cut?

Caveats: a splice is an instantaneous, artificial transition between two films, not a naturally
evolving emotion; same-label pairs (e.g. sad→fear, both "negative") still differ in content. So a
positive AUC shows ΔE responds to label-level emotion change beyond a stimulus change, not that it
tracks moment-to-moment feeling.

Input:  data/seed_iv_de_2s_cache.npz (built by s15)
Output: data/rq1_seeds_probs.npz, data/rq1_splice.npz, data/rq1_seeds_splice_results.json
"""

import os
import sys
import json
import time

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

import s15_rq1_temporal_seed as s15
from s15_rq1_temporal_seed import (load_data, trial_slices, train_cnn, train_transformer,
                                   predict_cnn, causal_mean, metrics, CONTEXT, DEVICE)

# ─── Config ───────────────────────────────────────────────────────────────────
N_SEEDS = 5
BASE_SEED = 42
SPLICE_LEN = 32          # max windows taken from each side of the cut (clips have >= 21)
MAX_LAG = CONTEXT        # windows after the cut to follow (32 s)
PROBS_PATH = "data/rq1_seeds_probs.npz"
SPLICE_PATH = "data/rq1_splice.npz"
RESULTS_PATH = "data/rq1_seeds_splice_results.json"
MODELS = ["independent", "smoothed", "transformer", "permuted"]
SPLICE_MODELS = MODELS + ["raw_de"]   # raw_de: causal 16-window mean of the DE features, no model


def causal_mean_any(x):
    x = x.reshape(len(x), -1).astype(np.float64)
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    out = np.full_like(x, np.nan)
    out[CONTEXT - 1:] = (c[CONTEXT:] - c[:-CONTEXT]) / CONTEXT
    return out


@torch.no_grad()
def predict_seq(model, X):
    """Transformer prob at each t of an arbitrary sequence X (T,5,62); NaN before full context."""
    T = len(X)
    probs = np.full((T, 3), np.nan, dtype=np.float32)
    Xt = torch.from_numpy(X).to(DEVICE)
    starts = torch.arange(0, T - CONTEXT + 1, device=DEVICE)
    idx = starts[:, None] + torch.arange(CONTEXT, device=DEVICE)
    probs[idx[:, -1].cpu().numpy()] = torch.softmax(model(Xt[idx])[:, -1], -1).cpu().numpy()
    return probs


def splice_pairs(data, sub):
    """(A slice, B slice, session, pair index) for consecutive clips of one subject."""
    out = []
    for ses in (1, 2, 3):
        sl = trial_slices(data, (data["subj"] == sub) & (data["sess"] == ses))
        for i in range(len(sl) - 1):
            out.append((sl[i], sl[i + 1], ses, i))
    return out


def splice_eval(data, models, sub):
    """Return per splice: labels, D[model] (MAX_LAG+1,), argmax[model] (MAX_LAG+1,)."""
    rows = []
    for (a0, a1), (b0, b1), ses, i in splice_pairs(data, sub):
        la, lb = min(a1 - a0, SPLICE_LEN), min(b1 - b0, SPLICE_LEN)
        X = np.concatenate([data["X"][a1 - la:a1], data["X"][b0:b0 + lb]])
        p_ind = predict_cnn(models["cnn"], X)
        E = {"independent": p_ind, "smoothed": causal_mean(p_ind),
             "transformer": predict_seq(models["seq"], X),
             "permuted": predict_cnn(models["perm"], X),
             "raw_de": causal_mean_any(X)}
        cut = la                                  # first window of B
        lags = np.arange(cut - 1, cut + MAX_LAG)  # pre-cut window, then lags 1..MAX_LAG
        rec = {"ya": int(data["y"][a0]), "yb": int(data["y"][b0]), "ses": ses, "pair": i,
               "D": {}, "arg": {}}
        for m in SPLICE_MODELS:
            e = E[m][lags]
            assert not np.isnan(e).any()
            rec["D"][m] = np.linalg.norm(e - e[0], axis=1)
            if m in MODELS:
                rec["arg"][m] = e.argmax(1)
        rows.append(rec)
    return rows


def main():
    data = load_data()
    N = len(data["y"])
    subjects = sorted(np.unique(data["subj"]).tolist())
    print(f"Windows {data['X'].shape}, {N_SEEDS} seeds × {len(subjects)} folds, device {DEVICE}")

    probs = {f"{m}_s{k}": np.full((N, 3), np.nan, dtype=np.float32)
             for m in MODELS for k in range(N_SEEDS)}
    splice = []   # list over seeds of list of records (all subjects)
    for k in range(N_SEEDS):
        rng = np.random.default_rng(BASE_SEED + 1000 * k)
        recs = []
        for fold, sub in enumerate(subjects):
            t0 = time.time()
            seed = BASE_SEED + 1000 * k + fold
            te = data["subj"] == sub
            tr = ~te
            cnn = train_cnn(data["X"][tr], data["y"][tr], seed)
            y_perm = data["y"].copy()
            for s in subjects:
                if s == sub:
                    continue
                for ses in (1, 2, 3):
                    sl = trial_slices(data, (data["subj"] == s) & (data["sess"] == ses))
                    labels = rng.permutation([data["y"][a] for a, _ in sl])
                    for (a, b), lab in zip(sl, labels):
                        y_perm[a:b] = lab
            perm = train_cnn(data["X"][tr], y_perm[tr], seed)
            seq = train_transformer(data, tr, seed)
            for a, b in trial_slices(data, te):
                p = predict_cnn(cnn, data["X"][a:b])
                probs[f"independent_s{k}"][a:b] = p
                probs[f"smoothed_s{k}"][a:b] = causal_mean(p)
                probs[f"permuted_s{k}"][a:b] = predict_cnn(perm, data["X"][a:b])
                probs[f"transformer_s{k}"][a:b] = predict_seq(seq, data["X"][a:b])
            for r in splice_eval(data, {"cnn": cnn, "perm": perm, "seq": seq}, sub):
                r["subj"] = sub
                recs.append(r)
            print(f"seed {k} fold {fold + 1}/15 sub {sub}: {time.time() - t0:.0f}s")
            del cnn, perm, seq
            torch.cuda.empty_cache()
        splice.append(recs)
        np.savez(PROBS_PATH, **probs)   # checkpoint after every seed

    # save splice arrays
    meta = splice[0]
    sp = {"subj": np.array([r["subj"] for r in meta]), "ya": np.array([r["ya"] for r in meta]),
          "yb": np.array([r["yb"] for r in meta]), "ses": np.array([r["ses"] for r in meta]),
          "pair": np.array([r["pair"] for r in meta])}
    for m in SPLICE_MODELS:
        sp[f"D_{m}"] = np.stack([np.stack([r["D"][m] for r in recs]) for recs in splice])
    for m in MODELS:
        sp[f"arg_{m}"] = np.stack([np.stack([r["arg"][m] for r in recs]) for recs in splice])
    np.savez(SPLICE_PATH, **sp)

    results = {"config": {"n_seeds": N_SEEDS, "context": CONTEXT, "splice_len": SPLICE_LEN,
                          "max_lag": MAX_LAG}}
    valid = ~np.isnan(probs["transformer_s0"][:, 0])

    # ── 1. multi-seed accuracy ────────────────────────────────────────────────
    def per_subject(p, level):
        acc = []
        for sub in subjects:
            if level == "window":
                kk = valid & (data["subj"] == sub)
                acc.append(metrics(data["y"][kk], p[kk].argmax(1)))
            else:
                ys, ps = [], []
                for a, b in trial_slices(data, data["subj"] == sub):
                    ok = valid[a:b]
                    ys.append(data["y"][a])
                    ps.append(p[a:b][ok].mean(0).argmax())
                acc.append(metrics(np.array(ys), np.array(ps)))
        return acc

    print("\n" + "=" * 90)
    print(f"Multi-seed LOSO ({N_SEEDS} seeds). acc = mean over subjects; ± = SD over seeds")
    print("=" * 90)
    acc = {}   # acc[(m, level)] -> array (seeds, subjects)
    results["models"] = {}
    for m in MODELS + ["transformer_ens", "smoothed_ens", "independent_ens"]:
        res = {}
        for level in ("window", "clip"):
            if m.endswith("_ens"):
                base = m[:-4]
                p = np.mean([probs[f"{base}_s{k}"] for k in range(N_SEEDS)], axis=0)
                rows = [per_subject(p, level)]
            else:
                rows = [per_subject(probs[f"{m}_s{k}"], level) for k in range(N_SEEDS)]
            a = np.array([[r["accuracy"] for r in rs] for rs in rows])
            kap = np.array([[r["kappa"] for r in rs] for rs in rows])
            acc[(m, level)] = a
            res[level] = {"acc_mean": float(a.mean()), "acc_seed_sd": float(a.mean(1).std(ddof=1)) if len(a) > 1 else None,
                          "acc_subject_sd": float(a.mean(0).std(ddof=1)), "kappa_mean": float(kap.mean()),
                          "acc_per_seed": a.mean(1).tolist(), "acc_per_subject": a.mean(0).tolist()}
        results["models"][m] = res
        w, c = res["window"], res["clip"]
        sd = lambda x: f"±{x:.3f}" if x is not None else "      "
        print(f"{m:16s} window {w['acc_mean']:.3f}{sd(w['acc_seed_sd'])} κ {w['kappa_mean']:+.3f} | "
              f"clip {c['acc_mean']:.3f}{sd(c['acc_seed_sd'])} κ {c['kappa_mean']:+.3f}")

    results["paired_tests"] = {}
    print("\nPaired Wilcoxon over 15 subjects on seed-averaged accuracy; seeds won = seeds where a > b")
    for a, b in [("transformer", "smoothed"), ("smoothed", "independent"),
                 ("transformer", "independent"), ("independent", "permuted"),
                 ("transformer_ens", "smoothed_ens")]:
        row = {}
        for level in ("window", "clip"):
            xa, xb = acc[(a, level)].mean(0), acc[(b, level)].mean(0)
            d = xa - xb
            won = int((acc[(a, level)].mean(1) > acc[(b, level)].mean(1)).sum()) if acc[(a, level)].shape[0] > 1 else None
            row[level] = {"diff": float(d.mean()), "p": float(stats.wilcoxon(xa, xb).pvalue),
                          "subjects_a_better": int((d > 0).sum()), "seeds_a_better": won}
        results["paired_tests"][f"{a}_vs_{b}"] = row
        w, c = row["window"], row["clip"]
        print(f"  {a:16s} vs {b:13s} window Δ {w['diff']:+.3f} p={w['p']:.4f} subj {w['subjects_a_better']}/15 "
              f"seeds {w['seeds_a_better']} | clip Δ {c['diff']:+.3f} p={c['p']:.4f} subj {c['subjects_a_better']}/15")

    # ── 2. splice test ────────────────────────────────────────────────────────
    diff = sp["ya"] != sp["yb"]
    print("\n" + "=" * 90)
    print(f"Splice test: {diff.sum()} different-label vs {(~diff).sum()} same-label cuts per seed")
    print("AUC(diff vs same) of net change D(k), per subject then averaged; Wilcoxon vs 0.5")
    print("=" * 90)
    results["splice"] = {"n_diff": int(diff.sum()), "n_same": int((~diff).sum()), "models": {}}
    auc_sub = {}   # model -> (lags, subjects)
    for m in SPLICE_MODELS:
        D = sp[f"D_{m}"].mean(0)            # seed-average (splices, lags)
        auc_sub[m] = np.array([[roc_auc_score(diff[sp["subj"] == s], D[sp["subj"] == s, lag])
                                for s in subjects] for lag in range(1, MAX_LAG + 1)])
    for m in SPLICE_MODELS:
        D = sp[f"D_{m}"].mean(0)
        res = {"auc_by_lag": auc_sub[m].mean(1).tolist(),
               "auc_p_vs_half_by_lag": [float(stats.wilcoxon(a - 0.5).pvalue) for a in auc_sub[m]],
               "auc_final_per_subject": auc_sub[m][-1].tolist(),
               "D_diff_mean_by_lag": D[diff].mean(0).tolist(),
               "D_same_mean_by_lag": D[~diff].mean(0).tolist()}
        for floor in ("permuted", "raw_de"):
            if m != floor:
                res[f"auc_minus_{floor}_by_lag"] = (auc_sub[m] - auc_sub[floor]).mean(1).tolist()
                res[f"auc_p_vs_{floor}_by_lag"] = [float(stats.wilcoxon(a, b).pvalue)
                                                   for a, b in zip(auc_sub[m], auc_sub[floor])]
        results["splice"]["models"][m] = res
        if m not in MODELS:
            print(f"{m:12s} AUC lag1 {res['auc_by_lag'][0]:.3f} lag4 {res['auc_by_lag'][3]:.3f} "
                  f"lag8 {res['auc_by_lag'][7]:.3f} lag16 {res['auc_by_lag'][-1]:.3f}")
            continue
        arg = sp[f"arg_{m}"]                # (seeds, splices, lags)
        # tracking: fraction of different-label cuts whose argmax equals B's label, by lag
        hitB = (arg[:, diff, :] == sp["yb"][diff][None, :, None]).mean((0, 1))
        hitA = (arg[:, diff, :] == sp["ya"][diff][None, :, None]).mean((0, 1))
        res["frac_pred_B_by_lag"] = hitB.tolist()
        res["frac_pred_A_by_lag"] = hitA.tolist()
        crossed = np.where(hitB[1:] > hitA[1:])[0]
        res["crossover_lag"] = int(crossed[0] + 1) if len(crossed) else None
        results["splice"]["models"][m] = res
        print(f"{m:12s} AUC lag1 {res['auc_by_lag'][0]:.3f} lag4 {res['auc_by_lag'][3]:.3f} "
              f"lag8 {res['auc_by_lag'][7]:.3f} lag16 {res['auc_by_lag'][-1]:.3f} "
              f"| vs permuted Δ{res.get('auc_minus_permuted_by_lag', [0])[-1]:+.3f} "
              f"p={res.get('auc_p_vs_permuted_by_lag', [1])[-1]:.4f} | pred=B at lag16 {hitB[-1]:.3f} "
              f"(pre-cut {hitB[0]:.3f}), crossover lag {res['crossover_lag']}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
