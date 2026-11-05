"""
Phase 13c — Label-Source Diagnostic (which emotion labeler is broken?)

Phase 13b showed brain-vs-image emotion agreement is at chance everywhere (kappa ~ 0), including
for the true-stimulus upper bound. That can mean the s2 brain labels carry no stimulus-related
signal, the s3 CLIP image labels carry no affective signal, or both. This script localizes it
without any generation, using only the saved per-trial/per-image probabilities:

A) Brain labels (s2): do they depend on the stimulus at all?
   A1  dependence on subject (Cramer's V label x subject)
   A2  dependence on class within subject (summed chi-square, within-subject permutation null)
   A3  inter-subject reliability: all 16 subjects saw the same 4,000 images, so if the label is
       stimulus-driven, per-image probabilities should correlate across independent halves of
       subjects (split-half r, Spearman-Brown corrected), vs a null that permutes image identity
       within each subject. Reported across all images and within class (class means removed).
   A4  Fleiss' kappa across subjects on per-image argmax labels.
B) Image labels (s3): external validity against human valence norms — per-class CLIP valence
   score vs Warriner et al. (2013) word valence of the class name (a coarse proxy: rates the
   word, not the specific photo).
C) Cross-checks at class/image level (aggregation boosts power): brain vs Warriner, brain vs CLIP.

Valence score = P(Positive) - P(Negative) throughout.

Caveat: EEG-ImageNet presents images in class blocks, so class (A2) and any order-locked drift
are confounded; A3 within-class is the cleaner stimulus test, but it still can't separate image
identity from a presentation order shared across subjects.

Input:  data/eeg_imagenet_emotions.json, data/image_stimulus_labels.json,
        data/external/warriner/Ratings_Warriner_et_al.csv
Output: data/label_source_diagnostic_results.json
"""

import csv
import sys
import json
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)

# ─── Config ───────────────────────────────────────────────────────────────────
BRAIN_EMOTIONS_PATH = "data/eeg_imagenet_emotions.json"
IMAGE_LABELS_PATH = "data/image_stimulus_labels.json"
WARRINER_PATH = "data/external/warriner/Ratings_Warriner_et_al.csv"
RESULTS_PATH = "data/label_source_diagnostic_results.json"
CLASS_NAMES = ["Positive", "Neutral", "Negative"]
N_SPLITS = 100        # random subject split-halves for the observed reliability
N_NULL_SPLITS = 10    # split-halves per null permutation
N_PERM = 500
SEED = 42


def cramers_v(table):
    table = np.asarray(table, dtype=float)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1)))


def chi2_stat(labels, groups, n_groups):
    table = np.zeros((n_groups, 3))
    np.add.at(table, (groups, labels), 1)
    table = table[table.sum(1) > 0]
    exp = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    mask = exp > 0
    return (((table - exp) ** 2)[mask] / exp[mask]).sum()


def split_half_r(X, rng, n_splits, class_idx=None):
    """X: [subjects, images] (NaN = not seen). Mean Spearman-Brown corrected split-half r."""
    n_sub = X.shape[0]
    rs = []
    for _ in range(n_splits):
        perm = rng.permutation(n_sub)
        a = np.nanmean(X[perm[: n_sub // 2]], 0)
        b = np.nanmean(X[perm[n_sub // 2:]], 0)
        if class_idx is not None:
            for c in np.unique(class_idx):
                m = class_idx == c
                a[m] -= a[m].mean()
                b[m] -= b[m].mean()
        r = np.corrcoef(a, b)[0, 1]
        rs.append(2 * r / (1 + r))
    return float(np.mean(rs))


def permute_within_subject(X, rng, class_idx=None):
    Xp = np.empty_like(X)
    for s in range(X.shape[0]):
        if class_idx is None:
            Xp[s] = X[s, rng.permutation(X.shape[1])]
        else:
            Xp[s] = X[s]
            for c in np.unique(class_idx):
                idx = np.where(class_idx == c)[0]
                Xp[s, idx] = X[s, rng.permutation(idx)]
    return Xp


def fleiss_kappa(counts):
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(1)[0]
    p_j = counts.sum(0) / counts.sum()
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    P_e = (p_j ** 2).sum()
    return (P_i.mean() - P_e) / (1 - P_e)


def spearman_perm(x, y, rng, n_perm=N_PERM * 4):
    x, y = np.asarray(x), np.asarray(y)
    rho = stats.spearmanr(x, y)[0]
    null = np.array([stats.spearmanr(x, rng.permutation(y))[0] for _ in range(n_perm)])
    return {"n": len(x), "spearman_rho": float(rho),
            "p_perm": float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1))}


def load_warriner():
    with open(WARRINER_PATH, newline="") as f:
        return {row["Word"].lower(): float(row["V.Mean.Sum"]) for row in csv.DictReader(f)}


def class_valence(name, norms):
    """Whole phrase, then last word (head noun), then any word."""
    words = name.lower().replace("-", " ").split()
    for cand in [name.lower(), words[-1], *words]:
        if cand in norms:
            return cand, norms[cand]
    return None, None


def main():
    rng = np.random.default_rng(SEED)
    with open(BRAIN_EMOTIONS_PATH) as f:
        brain = json.load(f)
    with open(IMAGE_LABELS_PATH) as f:
        img_labels = json.load(f)
    results = {}

    subjects = sorted({v["subject"] for v in brain.values()})
    images = sorted({v["image"] for v in brain.values()})
    synsets = sorted({v["synset"] for v in brain.values()})
    img_idx = {im: i for i, im in enumerate(images)}
    syn_idx = {s: i for i, s in enumerate(synsets)}
    img_class = np.array([syn_idx[im.split("_")[0]] for im in images])

    # [subjects, images] valence score and argmax label
    V = np.full((len(subjects), len(images)), np.nan)
    L = np.full((len(subjects), len(images)), -1)
    for v in brain.values():
        s, i = subjects.index(v["subject"]), img_idx[v["image"]]
        V[s, i] = v["probs"]["Positive"] - v["probs"]["Negative"]
        L[s, i] = v["brain_emotion_id"]

    # ── A1) subject dependence ────────────────────────────────────────────────
    print("=" * 72)
    print("A) BRAIN LABELS (s2) — do they depend on the stimulus?")
    print("=" * 72)
    sub_table = np.array([[np.sum(L[s] == c) for c in range(3)] for s in range(len(subjects))])
    v_sub = cramers_v(sub_table)
    per_sub = {int(subjects[s]): (sub_table[s] / sub_table[s].sum()).round(3).tolist()
               for s in range(len(subjects))}
    print(f"A1 label x subject   Cramer's V = {v_sub:.3f}")
    for s, d in per_sub.items():
        print(f"     sub{s:2d}  Pos/Neu/Neg = {d}")
    results["A1_subject_dependence"] = {"cramers_v": float(v_sub), "per_subject_dist": per_sub}

    # ── A2) class dependence within subject ───────────────────────────────────
    obs_chi2, vs = 0.0, []
    for s in range(len(subjects)):
        m = L[s] >= 0
        obs_chi2 += chi2_stat(L[s][m], img_class[m], len(synsets))
        t = np.zeros((len(synsets), 3))
        np.add.at(t, (img_class[m], L[s][m]), 1)
        t = t[:, t.sum(0) > 0]
        vs.append(cramers_v(t[t.sum(1) > 0]))
    null = []
    for _ in range(N_PERM):
        tot = 0.0
        for s in range(len(subjects)):
            m = L[s] >= 0
            tot += chi2_stat(rng.permutation(L[s][m]), img_class[m], len(synsets))
        null.append(tot)
    null = np.array(null)
    p_a2 = (np.sum(null >= obs_chi2) + 1) / (N_PERM + 1)
    print(f"A2 label x class (within subject)  mean Cramer's V = {np.mean(vs):.3f}  "
          f"summed chi2 = {obs_chi2:.0f} (null {null.mean():.0f}±{null.std():.0f})  p_perm = {p_a2:.4f}")
    results["A2_class_dependence_within_subject"] = {
        "mean_cramers_v": float(np.mean(vs)), "summed_chi2": float(obs_chi2),
        "null_mean": float(null.mean()), "null_sd": float(null.std()), "p_perm": float(p_a2)}

    # ── A3) inter-subject reliability ─────────────────────────────────────────
    a3 = {}
    for label, cidx in [("all_images", None), ("within_class", img_class)]:
        r_obs = split_half_r(V, rng, N_SPLITS, cidx)
        null = np.array([split_half_r(permute_within_subject(V, rng, cidx), rng, N_NULL_SPLITS, cidx)
                         for _ in range(N_PERM // 5)])
        p = (np.sum(null >= r_obs) + 1) / (len(null) + 1)
        print(f"A3 split-half reliability ({label:12s})  r_SB = {r_obs:.3f}  "
              f"null {null.mean():.3f}±{null.std():.3f}  p_perm = {p:.4f}")
        a3[label] = {"r_spearman_brown": r_obs, "null_mean": float(null.mean()),
                     "null_sd": float(null.std()), "p_perm": float(p)}
    # class-level reliability: per-class means across subject halves
    cls_rs = []
    for _ in range(N_SPLITS):
        perm = rng.permutation(len(subjects))
        a = np.nanmean(V[perm[:8]], 0)
        b = np.nanmean(V[perm[8:]], 0)
        ca = np.array([a[img_class == c].mean() for c in range(len(synsets))])
        cb = np.array([b[img_class == c].mean() for c in range(len(synsets))])
        r = np.corrcoef(ca, cb)[0, 1]
        cls_rs.append(2 * r / (1 + r))
    a3["class_means"] = {"r_spearman_brown": float(np.mean(cls_rs))}
    print(f"A3 split-half reliability (class means)  r_SB = {np.mean(cls_rs):.3f}  "
          f"(order-confounded: classes are presented in blocks)")
    results["A3_inter_subject_reliability"] = a3

    # ── A4) Fleiss kappa ──────────────────────────────────────────────────────
    full = np.all(L >= 0, axis=0)
    counts = np.stack([np.sum(L[:, full] == c, axis=0) for c in range(3)], axis=1)
    fk = fleiss_kappa(counts)
    print(f"A4 Fleiss' kappa across 16 subjects ({full.sum()} images)  = {fk:.4f}")
    results["A4_fleiss_kappa"] = {"n_images": int(full.sum()), "kappa": float(fk)}

    # ── B) CLIP image labels vs human valence norms ───────────────────────────
    print("\n" + "=" * 72)
    print("B) IMAGE LABELS (s3) — external validity vs Warriner word-valence norms")
    print("=" * 72)
    norms = load_warriner()
    clip_cls = defaultdict(list)
    clip_neg = defaultdict(list)
    cls_name = {}
    for im, v in img_labels.items():
        clip_cls[v["synset"]].append(v["probs"]["Positive"] - v["probs"]["Negative"])
        clip_neg[v["synset"]].append(v["image_emotion"] == "Negative")
        cls_name[v["synset"]] = v["class_name"]
    brain_cls = {syn: np.nanmean(V[:, img_class == syn_idx[syn]]) for syn in synsets}

    matched, unmatched = {}, []
    for syn in synsets:
        word, val = class_valence(cls_name[syn], norms)
        if val is None:
            unmatched.append(cls_name[syn])
        else:
            matched[syn] = (word, val)
    print(f"Matched {len(matched)}/{len(synsets)} class names; unmatched: {unmatched}")
    ms = sorted(matched)
    warr = [matched[s][1] for s in ms]
    b_clip = spearman_perm(warr, [np.mean(clip_cls[s]) for s in ms], rng)
    print(f"B  CLIP class valence vs Warriner      rho = {b_clip['spearman_rho']:+.3f}  "
          f"p_perm = {b_clip['p_perm']:.4f}  (n={b_clip['n']})")

    order = sorted(ms, key=lambda s: matched[s][1])
    print("   Lowest/highest-valence class words, with CLIP Negative rate and mean valence score:")
    for s in order[:6] + order[-6:]:
        print(f"     {cls_name[s]:20s} word={matched[s][0]:12s} V={matched[s][1]:.2f}  "
              f"CLIP neg={np.mean(clip_neg[s]):.2f}  CLIP val={np.mean(clip_cls[s]):+.3f}  "
              f"brain val={brain_cls[s]:+.3f}")
    results["B_clip_vs_warriner"] = {
        **b_clip, "unmatched_classes": unmatched,
        "per_class": {cls_name[s]: {"word": matched[s][0], "warriner_valence": matched[s][1],
                                    "clip_valence": float(np.mean(clip_cls[s])),
                                    "clip_negative_rate": float(np.mean(clip_neg[s])),
                                    "brain_valence": float(brain_cls[s])} for s in ms}}

    # ── C) cross-checks ───────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("C) CROSS-CHECKS (aggregated)")
    print("=" * 72)
    c_bw = spearman_perm(warr, [brain_cls[s] for s in ms], rng)
    print(f"C1 brain class valence vs Warriner     rho = {c_bw['spearman_rho']:+.3f}  p_perm = {c_bw['p_perm']:.4f}")
    c_bc = spearman_perm([brain_cls[s] for s in synsets], [np.mean(clip_cls[s]) for s in synsets], rng)
    print(f"C2 brain vs CLIP, class level (n=80)   rho = {c_bc['spearman_rho']:+.3f}  p_perm = {c_bc['p_perm']:.4f}")
    lab = [im for im in images if im in img_labels]
    bi = np.array([np.nanmean(V[:, img_idx[im]]) for im in lab])
    ci = np.array([img_labels[im]["probs"]["Positive"] - img_labels[im]["probs"]["Negative"] for im in lab])
    # remove class means so image-level agreement isn't just the class-level effect
    ci_c = np.array([syn_idx[im.split("_")[0]] for im in lab])
    bi_w, ci_w = bi.copy(), ci.copy()
    for c in np.unique(ci_c):
        m = ci_c == c
        bi_w[m] -= bi_w[m].mean()
        ci_w[m] -= ci_w[m].mean()
    c_img = spearman_perm(bi_w, ci_w, rng, n_perm=N_PERM)
    print(f"C3 brain vs CLIP, image level within class (n={len(lab)})  "
          f"rho = {c_img['spearman_rho']:+.3f}  p_perm = {c_img['p_perm']:.4f}")
    results["C_cross_checks"] = {"brain_vs_warriner_class": c_bw, "brain_vs_clip_class": c_bc,
                                 "brain_vs_clip_image_within_class": c_img}

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
