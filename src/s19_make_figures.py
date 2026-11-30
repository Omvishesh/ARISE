"""
Phase 19 — Presentation / dissertation figures from saved results (no training, no GPU)

F1  Emotion agreement (κ) on EEG-ImageNet vs. emotion decoding (κ) on SEED-IV RQ1, on one κ axis
F2  Content fidelity at Sub8: CLIP and LPIPS 2-way identification across s11 controls + V2b 16-subject mean
F3  Retrieval top-1 (200-way): held-out vs. training trials for ARISE s5, official ATM-S, refined s5e
F4  RQ1: per-subject window accuracy across models; mean valence trajectories by true clip label
F5  ΔE splice test (s20): AUC of net change vs. lag after a known cut, and switch to the new label

Input:  data/{chance_corrected_agreement,ern_ablation,clip_similarity,lpips_fid,external_baseline_atms,
        refined_heldout_retrieval,rq1_temporal,rq1_seeds_splice}_results.json, data/rq1_temporal_probs.npz,
        data/rq1_splice.npz, data/seed_iv_de_2s_cache.npz
Output: docs/figures/f{1-5}_*.png
"""

import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─── Config ───────────────────────────────────────────────────────────────────
OUT_DIR = "docs/figures"
DPI = 200
SURFACE, INK, INK2, GRID, FLOOR = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1–3, fixed order
SEED = 42
MAX_T = 34          # RQ1 trajectory windows (2 s) after the 16-window context: up to 100 s, where most clips still contribute

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
})


def load(name):
    with open(os.path.join("data", name)) as f:
        return json.load(f)


def boot_ci(x, n=10000):
    rng = np.random.default_rng(SEED)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def chance_line(ax, x, label, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(x, color=FLOOR, lw=1.2, ls="--", zorder=1)
    if label:
        if axis == "x":
            ax.text(x, 1.01, label, transform=ax.get_xaxis_transform(), color=INK2, fontsize=8, ha="center", va="bottom")
        else:
            ax.text(1.0, x, " " + label, transform=ax.get_yaxis_transform(), color=INK2, fontsize=8, va="center")


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT_DIR, name))


# ─── F1 ───────────────────────────────────────────────────────────────────────
def f1_kappa():
    cc = load("chance_corrected_agreement_results.json")
    ern = load("ern_ablation_results.json")
    rq1 = load("rq1_temporal_results.json")["models"]

    def ern_k(cond):
        return ern["results"]["full"][cond]["cohen_kappa"]

    v2b = cc["v2b_cross_subject"]
    v2b_k, v2b_ci = v2b["mean_kappa"], v2b["kappa_bootstrap_95ci"]
    rows = [  # label, kappa, ci, group
        ("s4 baseline: brain vs. real stimulus\n(55,925 trials)", cc["s4_baseline"]["cohen_kappa"], None, 0),
        ("V2b reconstructions, 16 subjects", v2b_k, v2b_ci, 0),
        ("Sub8 V2b, EEG-refined embedding", ern_k("refined"), None, 0),
        ("Sub8, pure-noise conditioning", ern_k("random_gaussian"), None, 0),
        ("Sub8, true stimulus embedding (ceiling)", ern_k("true_image"), None, 0),
    ]
    for m, lab in [("permuted", "permuted labels (floor)"), ("independent", "independent 2 s windows"),
                   ("smoothed", "causal smoothing, 32 s"), ("transformer", "causal Transformer, 32 s")]:
        k = np.array([s["kappa"] for s in rq1[m]["window_per_subject"]])
        rows.append((f"SEED-IV: {lab}", k.mean(), list(boot_ci(k)), 1))

    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = np.arange(len(rows))[::-1].astype(float)
    y[:5] += 0.6                                          # gap between the two groups
    for yi, (lab, k, ci, g) in zip(y, rows):
        c = ORANGE if g == 0 else BLUE
        if ci is not None:
            ax.plot(ci, [yi, yi], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([k], [yi], s=70, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(k + (0.025 if k >= 0 else -0.025), yi + 0.28, f"{k:+.3f}", color=INK2, fontsize=8,
                ha="left" if k >= 0 else "right")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(-0.3, 0.55)
    ax.set_xlabel("Cohen's κ (agreement beyond chance; 0 = chance)")
    chance_line(ax, 0, "chance")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=ORANGE, s=50, label="EEG-ImageNet emotion agreement (s2 vs. CLIP labels)")
    ax.scatter([], [], color=BLUE, s=50, label="SEED-IV emotion decoding, LOSO (mean, 95% CI over 15 subjects)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.12), fontsize=8.5, ncol=1)
    ax.set_title("The affect metric sits at chance on EEG-ImageNet; on SEED-IV the instrument works", pad=16)
    save(fig, "f1_kappa_emotion_vs_rq1.png")


# ─── F2 ───────────────────────────────────────────────────────────────────────
def f2_content():
    cs, lp = load("clip_similarity_results.json"), load("lpips_fid_results.json")
    order = [("random_gaussian", "pure noise (floor)"), ("shuffled_refined", "another trial's EEG"),
             ("refined", "EEG-refined (ARISE V2b)"), ("random_class", "random image, true class*"),
             ("class_centroid", "class centroid, true class*"), ("nearest_real", "nearest real, true class*"),
             ("true_image", "true stimulus (ceiling)")]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(order) + 1)[::-1].astype(float)
    y[0] += 0.6
    agg_c, agg_l = cs["v2b"]["aggregate"]["2way_all"], lp["v2b"]["aggregate"]["2way_lpips"]
    for off, (agg, c) in zip([0.14, -0.14], [(agg_c, BLUE), (agg_l, ORANGE)]):
        ax.plot(np.array(agg["ci95"]) * 100, [y[0] + off] * 2, color=c, lw=2, solid_capstyle="round")
        ax.scatter([agg["mean"] * 100], [y[0] + off], s=70, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
    for yi, (k, _) in zip(y[1:], order):
        vc = cs["sub8_conditions"][k]["summary"]["2way_all"] * 100
        vl = lp["sub8_conditions"][k]["summary"]["2way_lpips"] * 100
        ax.plot([vl, vc], [yi, yi], color=GRID, lw=2, zorder=1)
        ax.scatter([vc], [yi + 0.0], s=70, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.scatter([vl], [yi + 0.0], s=70, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3)
        if k in ("refined", "true_image"):
            ax.text(vc, yi - 0.38, f"{vc:.0f}%", color=INK2, fontsize=8, ha="center")
            ax.text(vl, yi - 0.38, f"{vl:.0f}%", color=INK2, fontsize=8, ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels(["V2b, all 16 subjects\n(mean, 95% CI)"] + [f"Sub8: {o[1]}" for o in order], fontsize=9)
    ax.set_xlim(35, 102)
    ax.set_xlabel("2-way identification: generated image closer to its own stimulus than to another (%)")
    chance_line(ax, 50, "chance")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=BLUE, s=50, label="CLIP ViT-B/32 (semantic)")
    ax.scatter([], [], color=ORANGE, s=50, label="LPIPS AlexNet (perceptual)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.text(0, -0.2, "* oracle controls: given the ground-truth class, so they are not null baselines",
            transform=ax.transAxes, fontsize=8, color=INK2)
    ax.set_title("Reconstructions carry a weak but real content signal, far from the ceiling", pad=16)
    save(fig, "f2_content_fidelity_controls.png")


# ─── F3 ───────────────────────────────────────────────────────────────────────
def f3_retrieval():
    ext = load("external_baseline_atms_results.json")["aggregate"]
    ref = load("refined_heldout_retrieval_results.json")["aggregate"]
    models = [("ARISE s5 encoder", ext["arise_s5"]["heldout"]["top1"]["mean"], ext["arise_s5"]["train"]["top1"]["mean"]),
              ("official ATM-S\n(Li et al. 2024)", ext["atms_official"]["heldout"]["top1"]["mean"], ext["atms_official"]["train"]["top1"]["mean"]),
              ("ARISE refined (s5e)", ref["B_s5_heldout"]["top1"]["refined"]["mean"], ref["C_train"]["top1"]["refined"]["mean"])]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(models))[::-1].astype(float)
    h = 0.36
    for yi, (lab, va, tr) in zip(y, models):
        ax.barh(yi + h / 2 + 0.01, tr * 100, height=h, color=ORANGE, zorder=2)
        ax.barh(yi - h / 2 - 0.01, va * 100, height=h, color=BLUE, zorder=2)
        ax.text(tr * 100 + 1, yi + h / 2, f"{tr * 100:.1f}%", va="center", fontsize=8.5, color=INK2)
        ax.text(va * 100 + 1, yi - h / 2, f"{va * 100:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in models], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("200-way image retrieval, top-1 (%), mean of 16 subjects; chance 0.5%")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="training trials (what s9's 41% measured)"),
                       Patch(color=BLUE, label="held-out trials")], loc="lower right", fontsize=8.5)
    ax.text(0, -0.3, "Refined held-out pool: unseen by the encoder, but mostly seen by the refiner (favours refined).",
            transform=ax.transAxes, fontsize=8, color=INK2)
    ax.set_title("Reported 41% retrieval was train-set leakage: held-out top-1 is 2–3%", pad=10)
    save(fig, "f3_retrieval_heldout_vs_train.png")


# ─── F4 ───────────────────────────────────────────────────────────────────────
def f4_rq1():
    rq1 = load("rq1_temporal_results.json")["models"]
    probs = np.load("data/rq1_temporal_probs.npz")
    meta = np.load("data/seed_iv_de_2s_cache.npz")
    models = [("permuted", "permuted\n(floor)"), ("independent", "independent"),
              ("smoothed", "smoothed"), ("transformer", "Transformer")]
    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], hspace=0.6, wspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    acc = np.array([[s["accuracy"] * 100 for s in rq1[m]["window_per_subject"]] for m, _ in models])
    x = np.arange(len(models))
    for s in range(acc.shape[1]):
        ax.plot(x, acc[:, s], color=GRID, lw=1, zorder=1)
    ax.plot(x, acc.mean(1), color=BLUE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    for xi, v in zip(x, acc.mean(1)):
        ax.text(xi, v + 2.5, f"{v:.1f}%", ha="center", fontsize=8.5, color=INK)
    chance = np.mean([s["chance_expected"] * 100 for s in rq1["transformer"]["window_per_subject"]])
    chance_line(ax, chance, "chance", axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in models], fontsize=9)
    ax.set_ylabel("window accuracy, 3-class (%)")
    ax.set_ylim(15, 85)
    ax.grid(axis="x", visible=False)
    ax.set_title("A. LOSO window accuracy\n(grey = one subject)")

    valid = ~np.isnan(probs["transformer"][:, 0])
    groups = [(0, "positive clips (happy)", BLUE), (1, "neutral clips", FLOOR), (2, "negative clips (sad, fear)", ORANGE)]
    for col, m in enumerate(["independent", "transformer"]):
        a = fig.add_subplot(gs[col, 1])
        for lab, name, c in groups:
            subj_means = []                           # per subject: mean over its clips with this label
            for s in np.unique(meta["subj"]):
                rows = []
                for ses in (1, 2, 3):
                    for t in range(24):
                        if meta["y"][(meta["subj"] == s) & (meta["sess"] == ses) & (meta["trial"] == t)][0] != lab:
                            continue
                        k = np.where((meta["subj"] == s) & (meta["sess"] == ses) & (meta["trial"] == t) & valid)[0]
                        v = probs[m][k, 0] - probs[m][k, 2]
                        r = np.full(MAX_T, np.nan)
                        r[:min(len(v), MAX_T)] = v[:MAX_T]
                        rows.append(r)
                subj_means.append(np.nanmean(rows, 0))
            sm = np.array(subj_means)
            mu, se = sm.mean(0), sm.std(0) / np.sqrt(len(sm))
            tt = (np.arange(MAX_T) + 16) * 2
            a.fill_between(tt, mu - se, mu + se, color=c, alpha=0.18, lw=0)
            a.plot(tt, mu, color=c, label=name)
        a.axhline(0, color=FLOOR, lw=1, ls="--")
        a.set_ylim(-0.8, 0.8)
        a.set_ylabel("P(pos) − P(neg)")
        a.set_title(f"{'B' if col == 0 else 'C'}. {'Independent windows' if col == 0 else 'Causal Transformer'}: "
                    "mean valence over time by true clip label (± SE, 15 subjects)", fontsize=9.5)
        if col == 1:
            a.set_xlabel("time in clip (s); first 32 s are context")
            a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), fontsize=8, ncol=3)
    fig.suptitle("RQ1 seed (SEED-IV): temporal context helps modestly; valence trajectories separate by clip label",
                 x=0.06, ha="left", fontweight="bold", fontsize=11, y=1.03)
    save(fig, "f4_rq1_temporal.png")


def f5_splice():
    from sklearn.metrics import roc_auc_score
    res = load("rq1_seeds_splice_results.json")["splice"]["models"]
    sp = np.load("data/rq1_splice.npz")
    diff = sp["ya"] != sp["yb"]
    subjects = np.unique(sp["subj"])
    lags = np.arange(1, 17)
    secs = lags * 2
    series = [("transformer", "Transformer", BLUE, "-"), ("smoothed", "smoothed", ORANGE, "-"),
              ("independent", "independent", AQUA, "-"), ("permuted", "permuted (floor)", FLOOR, "--"),
              ("raw_de", "raw EEG features (floor)", FLOOR, ":")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"wspace": 0.32})
    for m, name, c, ls in series:
        D = sp[f"D_{m}"].mean(0)
        auc = np.array([[roc_auc_score(diff[sp["subj"] == s], D[sp["subj"] == s, l]) for s in subjects] for l in lags])
        mu, se = auc.mean(1), auc.std(1, ddof=1) / np.sqrt(auc.shape[1])
        if m == "transformer":
            a.fill_between(secs, mu - se, mu + se, color=c, alpha=0.15, lw=0)
        a.plot(secs, mu, color=c, ls=ls, lw=2 if ls == "-" else 1.5, label=name)
    chance_line(a, 0.5, "chance", axis="y")
    a.annotate(f"{res['transformer']['auc_by_lag'][-1]:.3f}", (32, res["transformer"]["auc_by_lag"][-1]),
               xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    a.set_xlabel("seconds after the cut")
    a.set_ylabel("AUC: label-change vs. same-label cuts")
    a.set_xlim(2, 32)
    a.set_ylim(0.42, 0.68)
    a.set_title("A. Net ΔE separates emotion cuts\n(15 subjects; band ±1 SE, Transformer)")
    a.legend(loc="upper left", fontsize=8.5)

    x = np.arange(0, 17) * 2
    for m, name, c, ls in series[:4]:
        b.plot(x, np.array(res[m]["frac_pred_B_by_lag"]) * 100, color=c, ls=ls, lw=2 if ls == "-" else 1.5, label=name)
    b.set_xlabel("seconds after the cut (0 = last window before it)")
    b.set_ylabel("label-change cuts predicting the new label (%)")
    b.set_xlim(0, 32)
    b.set_ylim(15, 60)
    b.set_title("B. Switch to the new label\n(660 label-change cuts × 5 seeds)")
    b.legend(loc="upper left", fontsize=8.5)
    save(fig, "f5_rq1_splice_delta_e.png")


def main():
    f1_kappa()
    f2_content()
    f3_retrieval()
    f4_rq1()
    f5_splice()


if __name__ == "__main__":
    main()
