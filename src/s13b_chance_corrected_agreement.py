"""
Phase 13b — Chance-Corrected Agreement (Cohen's kappa)

Raw emotion accuracy compares two automatic labelers (s2 brain labels vs CLIP labels on an
image) whose agreement depends heavily on each side's label distribution. Phase 11 found pure
random-noise conditioning scoring 52.5% on Subject 8, so accuracy alone can't distinguish
signal from label-frequency luck. This script measures agreement *beyond chance*:

A) s4 baseline (brain vs real stimulus labels, 55,925 trials) — kappa from its saved
   confusion matrix.
B) V2b cross-subject (16 subjects x 40 trials, existing s10b images) — re-classifies the
   generated images with the same CLIP emotion classifier and the same brain-label matching
   logic as s10b, verifies it reproduces s10b's saved per-subject accuracies, then computes
   per-subject chance-expected accuracy and kappa, and tests mean kappa against 0.

V2a cross-subject can't be included: its images are no longer on disk and s10 didn't save
per-trial labels.

Input:  data/baseline_alignment_results.json, data/eeg_imagenet_emotions.json,
        data/multi_subject_results_ipadapter.json,
        generated_images/multi_subject_ipadapter/sub{0-15}/{predictions.json, t*_pred_v0.png}
Output: data/chance_corrected_agreement_results.json
"""

import os
import sys
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s10b_multi_subject_eval_ipadapter import (
    build_generic_emotion_prompts, classify_image_emotion, clip_get_text_features,
    CLASS_NAMES, NUM_TRIALS_PER_CLASS,
)
from s13_significance_tests import bootstrap_ci

GENERATED_BASE = "generated_images/multi_subject_ipadapter"
SUBJECTS = list(range(16))
BRAIN_EMOTIONS_PATH = "data/eeg_imagenet_emotions.json"
BASELINE_PATH = "data/baseline_alignment_results.json"
V2B_RESULTS_PATH = "data/multi_subject_results_ipadapter.json"
RESULTS_PATH = "data/chance_corrected_agreement_results.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kappa_from_cm(cm):
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n**2
    return po, pe, (po - pe) / (1 - pe)


def chance_accuracy(a, b, k=len(CLASS_NAMES)):
    n = len(a)
    return sum((a.count(c) / n) * (b.count(c) / n) for c in range(k))


def main():
    results = {}

    # ── A) s4 baseline ────────────────────────────────────────────────────────
    with open(BASELINE_PATH) as f:
        base = json.load(f)
    po, pe, kappa = kappa_from_cm(base["confusion_matrix"])
    results["s4_baseline"] = {"n": int(np.sum(base["confusion_matrix"])), "accuracy": po,
                              "chance_expected_accuracy": pe, "cohen_kappa": kappa}
    print("=" * 72)
    print("A) s4 STIMULUS-AGREEMENT BASELINE (brain labels vs real-stimulus labels)")
    print("=" * 72)
    print(f"  n={results['s4_baseline']['n']}  acc={po:.4f}  chance={pe:.4f}  kappa={kappa:.4f}")

    # ── B) V2b cross-subject ─────────────────────────────────────────────────
    with open(BRAIN_EMOTIONS_PATH) as f:
        brain_emotions = json.load(f)
    with open(V2B_RESULTS_PATH) as f:
        v2b_saved = json.load(f)

    # Same selection rule as s10b's linear scan: the n-th matching key for (subject, synset),
    # falling back to the first match when fewer than n+1 exist.
    keys_by_sub_syn = defaultdict(list)
    for key, val in brain_emotions.items():
        keys_by_sub_syn[(val["subject"], val["synset"])].append(key)

    from transformers import CLIPProcessor, CLIPModel
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    generic_prompts = build_generic_emotion_prompts()
    emo_features = []
    for emo in CLASS_NAMES:
        inputs = clip_processor(text=generic_prompts[emo], return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            emb = F.normalize(clip_get_text_features(clip_model, **inputs), dim=-1)
            emo_features.append(F.normalize(emb.mean(dim=0), dim=-1))
    text_features_emo = torch.stack(emo_features)

    print(f"\n{'='*72}")
    print("B) V2b (IP-Adapter) CROSS-SUBJECT — generated-image labels vs brain labels")
    print(f"{'='*72}")
    print(f"  {'Sub':>3} {'n':>3} {'Acc':>7} {'s10b':>7} {'Chance':>7} {'Kappa':>7}")

    per_subject = {}
    all_brain, all_gen = [], []
    for sub_id in SUBJECTS:
        sub_dir = os.path.join(GENERATED_BASE, f"sub{sub_id}")
        with open(os.path.join(sub_dir, "predictions.json")) as f:
            predictions = json.load(f)
        brain, gen = [], []
        for pred in predictions:
            i = pred["trial"]
            img_path = os.path.join(sub_dir, f"t{i:03d}_pred_v0.png")
            keys = keys_by_sub_syn.get((sub_id, pred["true_synset"]))
            if not os.path.exists(img_path) or not keys:
                continue
            t = i % NUM_TRIALS_PER_CLASS
            key = keys[t] if t < len(keys) else keys[0]
            g = classify_image_emotion(img_path, clip_model, clip_processor, text_features_emo)
            if not g:
                continue
            brain.append(brain_emotions[key]["brain_emotion_id"])
            gen.append(g["emotion_id"])

        n = len(brain)
        acc = sum(b == g for b, g in zip(brain, gen)) / n
        saved_acc = v2b_saved["per_subject"][str(sub_id)]["emotion_accuracy"]
        assert abs(acc - saved_acc) < 1e-9, f"sub{sub_id}: recomputed {acc} != s10b {saved_acc}"
        chance = chance_accuracy(brain, gen)
        kappa = float(cohen_kappa_score(brain, gen)) if len(set(brain) | set(gen)) > 1 else 0.0
        per_subject[sub_id] = {"n": n, "accuracy": acc, "chance_expected_accuracy": chance,
                               "cohen_kappa": kappa,
                               "brain_dist": [brain.count(c) for c in range(3)],
                               "gen_dist": [gen.count(c) for c in range(3)]}
        all_brain += brain
        all_gen += gen
        print(f"  {sub_id:>3} {n:>3} {acc:>6.1%} {saved_acc:>6.1%} {chance:>6.1%} {kappa:>7.3f}")

    kappas = np.array([r["cohen_kappa"] for r in per_subject.values()])
    accs = np.array([r["accuracy"] for r in per_subject.values()])
    chances = np.array([r["chance_expected_accuracy"] for r in per_subject.values()])
    k_lo, k_hi, _ = bootstrap_ci(kappas)
    k_t = stats.ttest_1samp(kappas, 0.0)
    k_w = stats.wilcoxon(kappas)
    gap_t = stats.ttest_rel(accs, chances)
    pooled_kappa = float(cohen_kappa_score(all_brain, all_gen))
    pooled_chance = chance_accuracy(all_brain, all_gen)

    results["v2b_cross_subject"] = {
        "per_subject": per_subject,
        "mean_kappa": float(kappas.mean()), "kappa_bootstrap_95ci": [k_lo, k_hi],
        "kappa_vs_0_ttest_p": float(k_t.pvalue), "kappa_vs_0_wilcoxon_p": float(k_w.pvalue),
        "mean_accuracy": float(accs.mean()), "mean_chance_expected_accuracy": float(chances.mean()),
        "accuracy_vs_own_chance_paired_ttest_p": float(gap_t.pvalue),
        "pooled": {"n": len(all_brain), "accuracy": sum(b == g for b, g in zip(all_brain, all_gen)) / len(all_brain),
                   "chance_expected_accuracy": pooled_chance, "cohen_kappa": pooled_kappa,
                   "brain_dist": [all_brain.count(c) for c in range(3)],
                   "gen_dist": [all_gen.count(c) for c in range(3)]},
    }

    print(f"\n  All 16 subjects reproduce s10b's saved accuracy exactly.")
    print(f"  Mean kappa = {kappas.mean():.4f}, bootstrap 95% CI [{k_lo:.4f}, {k_hi:.4f}]")
    print(f"    vs 0: t-test p={k_t.pvalue:.4f}, wilcoxon p={k_w.pvalue:.4f}")
    print(f"  Mean accuracy {accs.mean():.4f} vs mean chance-expected {chances.mean():.4f} "
          f"(paired t-test p={gap_t.pvalue:.4f})")
    p = results["v2b_cross_subject"]["pooled"]
    print(f"  Pooled (n={p['n']}): acc={p['accuracy']:.4f} chance={p['chance_expected_accuracy']:.4f} "
          f"kappa={p['cohen_kappa']:.4f}")
    print(f"    brain label dist (Pos/Neu/Neg): {p['brain_dist']}   generated: {p['gen_dist']}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
