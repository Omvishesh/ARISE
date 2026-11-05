"""
Phase 13 — Significance Testing (next_iteration_plan.md item 4, third bullet)

The project's central comparisons (52.5% vs 47.5% vs 42.0%, and the cross-subject 35.9%/35.2%
vs 42.0%) have never been statistically validated — reviewers flagged this directly (plan.md
§4). This script adds confidence intervals and significance tests on top of numbers that
already exist on disk (no new generation, no new training, pure statistics):

A) Cross-subject (16 subjects): bootstrap 95% CIs for V2a/V2b mean accuracy, one-sample tests
   of each against the s4 baseline (41.97%), and a paired test of V2a vs V2b (same 16 subjects,
   same encoder/refinement net, different generation approach -> legitimately paired).
B) Single-subject (Subject 8, 40 matched trials): exact binomial tests of each of the 5
   generation approaches (same script that produced data/emotion_alignment_results_v2.json)
   against the baseline, plus pairwise McNemar tests between approaches on the SAME 40 trials.
C) The s4 baseline's own Wilson-score confidence interval (55,925 trials) for completeness.

Input:  data/multi_subject_results.json              (V2a, 16 subjects)
        data/multi_subject_results_ipadapter.json     (V2b, 16 subjects)
        data/emotion_alignment_results_v2.json        (Subject 8, 5 approaches, 40 matched trials)
        data/baseline_alignment_results.json          (s4 baseline, 55,925 trials)
Output: data/significance_test_results.json
"""

import json
import numpy as np
from scipy import stats

HUMAN_BASELINE = 0.4197  # s4, from data/baseline_alignment_results.json
N_BOOTSTRAP = 10000
SEED = 42

RESULTS_PATH = "data/significance_test_results.json"


def wilson_ci(k, n, confidence=0.95):
    """Wilson score interval for a binomial proportion — more accurate than normal approx at extremes."""
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return center - half, center + half


def bootstrap_ci(values, n_boot=N_BOOTSTRAP, confidence=0.95, seed=SEED):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    boot_means = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot_means, [100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2])
    return float(lo), float(hi), float(boot_means.mean())


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test (binomial on discordant pairs) for two paired binary outcome arrays."""
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(correct_a & ~correct_b))   # a correct, b wrong
    c = int(np.sum(~correct_a & correct_b))   # a wrong, b correct
    n_discordant = b + c
    if n_discordant == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0}
    p = stats.binomtest(min(b, c), n_discordant, 0.5, alternative="two-sided").pvalue
    return {"b": b, "c": c, "n_discordant": n_discordant, "p_value": float(p)}


def main():
    results = {}

    # ── A) Cross-subject: V2a vs V2b vs baseline ─────────────────────────────
    with open("data/multi_subject_results.json") as f:
        v2a = json.load(f)
    with open("data/multi_subject_results_ipadapter.json") as f:
        v2b = json.load(f)

    v2a_accs = np.array([v2a["per_subject"][str(s)]["emotion_accuracy"] for s in v2a["subjects"]])
    v2b_accs = np.array([v2b["per_subject"][str(s)]["emotion_accuracy"] for s in v2b["subjects"]])
    assert len(v2a_accs) == len(v2b_accs) == 16

    v2a_lo, v2a_hi, v2a_boot_mean = bootstrap_ci(v2a_accs)
    v2b_lo, v2b_hi, v2b_boot_mean = bootstrap_ci(v2b_accs)

    v2a_t = stats.ttest_1samp(v2a_accs, HUMAN_BASELINE)
    v2b_t = stats.ttest_1samp(v2b_accs, HUMAN_BASELINE)
    v2a_w = stats.wilcoxon(v2a_accs - HUMAN_BASELINE)
    v2b_w = stats.wilcoxon(v2b_accs - HUMAN_BASELINE)

    paired_t = stats.ttest_rel(v2a_accs, v2b_accs)
    paired_w = stats.wilcoxon(v2a_accs - v2b_accs)

    results["cross_subject"] = {
        "v2a": {
            "mean": float(v2a_accs.mean()), "std": float(v2a_accs.std()),
            "bootstrap_95ci": [v2a_lo, v2a_hi],
            "vs_baseline_ttest": {"t": float(v2a_t.statistic), "p": float(v2a_t.pvalue)},
            "vs_baseline_wilcoxon": {"stat": float(v2a_w.statistic), "p": float(v2a_w.pvalue)},
        },
        "v2b": {
            "mean": float(v2b_accs.mean()), "std": float(v2b_accs.std()),
            "bootstrap_95ci": [v2b_lo, v2b_hi],
            "vs_baseline_ttest": {"t": float(v2b_t.statistic), "p": float(v2b_t.pvalue)},
            "vs_baseline_wilcoxon": {"stat": float(v2b_w.statistic), "p": float(v2b_w.pvalue)},
        },
        "v2a_vs_v2b_paired": {
            "ttest": {"t": float(paired_t.statistic), "p": float(paired_t.pvalue)},
            "wilcoxon": {"stat": float(paired_w.statistic), "p": float(paired_w.pvalue)},
        },
        "baseline": HUMAN_BASELINE,
    }

    print("=" * 70)
    print("A) CROSS-SUBJECT (16 subjects, two-sided tests, alpha=0.05)")
    print("=" * 70)
    print(f"  V2a: mean={v2a_accs.mean():.4f}, bootstrap 95% CI=[{v2a_lo:.4f}, {v2a_hi:.4f}]")
    print(f"       vs baseline ({HUMAN_BASELINE}): t-test p={v2a_t.pvalue:.4f}, wilcoxon p={v2a_w.pvalue:.4f}")
    print(f"  V2b: mean={v2b_accs.mean():.4f}, bootstrap 95% CI=[{v2b_lo:.4f}, {v2b_hi:.4f}]")
    print(f"       vs baseline ({HUMAN_BASELINE}): t-test p={v2b_t.pvalue:.4f}, wilcoxon p={v2b_w.pvalue:.4f}")
    print(f"  V2a vs V2b (paired): t-test p={paired_t.pvalue:.4f}, wilcoxon p={paired_w.pvalue:.4f}")

    # ── B) Single-subject (Sub8, 40 matched trials, 5 approaches) ───────────
    with open("data/emotion_alignment_results_v2.json") as f:
        sub8 = json.load(f)

    per_trial_correct = {}
    for approach, data in sub8["approaches"].items():
        trials = sub8["trial_details"][approach]
        correct = [t["brain_emotion_id"] == t["generated_emotion_id"] for t in trials]
        per_trial_correct[approach] = correct

    n_trials = len(next(iter(per_trial_correct.values())))
    print(f"\n{'='*70}")
    print(f"B) SUBJECT 8 — 5 approaches, {n_trials} matched trials each")
    print(f"{'='*70}")

    sub8_vs_baseline = {}
    for approach, correct in per_trial_correct.items():
        k = sum(correct)
        acc = k / n_trials
        bt = stats.binomtest(k, n_trials, HUMAN_BASELINE, alternative="two-sided")
        sub8_vs_baseline[approach] = {
            "accuracy": acc, "k": k, "n": n_trials,
            "vs_baseline_binomtest_p": float(bt.pvalue),
            "wilson_95ci": list(wilson_ci(k, n_trials)),
        }
        print(f"  {approach:<28} acc={acc:.3f} (95% CI {wilson_ci(k, n_trials)[0]:.3f}-{wilson_ci(k, n_trials)[1]:.3f})"
              f"  vs baseline binomtest p={bt.pvalue:.4f}")

    print(f"\n  Pairwise McNemar (exact), key comparisons:")
    pairwise = {}
    key_pairs = [
        ("approach4_ipadapter_refined", "baseline"),
        ("approach4_ipadapter_refined", "approach2_refined"),
        ("approach2_refined", "baseline"),
        ("approach4_ipadapter_refined", "approach2_weighted"),
    ]
    for a, b in key_pairs:
        r = mcnemar_exact(per_trial_correct[a], per_trial_correct[b])
        pairwise[f"{a}_vs_{b}"] = r
        print(f"    {a} vs {b}: discordant={r['n_discordant']} (b={r['b']},c={r['c']}), p={r['p_value']:.4f}")

    results["subject8_matched_trials"] = {
        "n_trials": n_trials,
        "per_approach": sub8_vs_baseline,
        "pairwise_mcnemar": pairwise,
    }

    # ── C) s4 baseline's own CI ───────────────────────────────────────────────
    with open("data/baseline_alignment_results.json") as f:
        baseline_full = json.load(f)
    n_b = baseline_full["n_matched_trials"]
    acc_b = baseline_full["overall_accuracy"]
    k_b = round(acc_b * n_b)
    ci_b = wilson_ci(k_b, n_b)
    results["s4_baseline_ci"] = {"accuracy": acc_b, "n_trials": n_b, "wilson_95ci": list(ci_b)}
    print(f"\n{'='*70}")
    print(f"C) s4 BASELINE (n={n_b}): acc={acc_b:.4f}, 95% CI=[{ci_b[0]:.4f}, {ci_b[1]:.4f}]")
    print(f"{'='*70}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
