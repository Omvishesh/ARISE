"""
Generate all paper figures from saved results.
Output: paper_figures/fig2_*.png through fig7_*.png
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

OUT_DIR = "paper_figures"

# ── Load data ────────────────────────────────────────────────────────────────

with open("diffusion_prior_results.json") as f:
    dp_results = json.load(f)

with open("multi_subject_results.json") as f:
    ms_results = json.load(f)

with open("retrieval_results.json") as f:
    ret_results = json.load(f)

with open("emotion_alignment_results_v2.json") as f:
    emo_results = json.load(f)

subjects = list(range(16))


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Cosine Similarity Before vs After Refinement (16 subjects)
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(10, 5))

baseline_cos = [dp_results[str(s)]["baseline_cos"] for s in subjects]
refined_cos = [dp_results[str(s)]["best_cos"] for s in subjects]

x = np.arange(len(subjects))
width = 0.35

bars1 = ax.bar(x - width/2, baseline_cos, width, label='Before Refinement',
               color='#D4726A', edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x + width/2, refined_cos, width, label='After Refinement',
               color='#5B9BD5', edgecolor='white', linewidth=0.5)

ax.set_xlabel('Subject')
ax.set_ylabel('Cosine Similarity')
ax.set_title('EEG-to-CLIP Cosine Similarity Before and After Refinement')
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in subjects])
ax.set_ylim(0, 0.85)
ax.legend(loc='upper left')
ax.axhline(y=np.mean(refined_cos), color='#5B9BD5', linestyle='--', alpha=0.5, linewidth=1)
ax.axhline(y=np.mean(baseline_cos), color='#D4726A', linestyle='--', alpha=0.5, linewidth=1)

# Add mean annotations
ax.text(15.5, np.mean(refined_cos) + 0.01, f'mean={np.mean(refined_cos):.3f}',
        color='#5B9BD5', fontsize=9, ha='right')
ax.text(15.5, np.mean(baseline_cos) + 0.01, f'mean={np.mean(baseline_cos):.3f}',
        color='#D4726A', fontsize=9, ha='right')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig2_cosine_similarity_refinement.png")
fig.savefig(f"{OUT_DIR}/fig2_cosine_similarity_refinement.pdf")
plt.close(fig)
print("Figure 2 saved")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Retrieval Top-1 Accuracy (16 subjects, refined encoder)
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(10, 5))

ret_top1 = [ret_results["results_per_subject"][str(s)]["top1"] * 100 for s in subjects]
ret_top5 = [ret_results["results_per_subject"][str(s)]["top5"] * 100 for s in subjects]

x = np.arange(len(subjects))
width = 0.35

bars1 = ax.bar(x - width/2, ret_top1, width, label='Top-1',
               color='#5B9BD5', edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x + width/2, ret_top5, width, label='Top-5',
               color='#A9CCE3', edgecolor='white', linewidth=0.5)

ax.set_xlabel('Subject')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Retrieval Accuracy per Subject (200-way, Refined Encoder)')
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in subjects])
ax.set_ylim(0, 85)
ax.legend(loc='upper right')

# Chance line
ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1, label='Chance (0.5%)')

# Mean lines
ax.axhline(y=np.mean(ret_top1), color='#5B9BD5', linestyle='--', alpha=0.5, linewidth=1)
ax.text(15.5, np.mean(ret_top1) + 1, f'mean={np.mean(ret_top1):.1f}%',
        color='#5B9BD5', fontsize=9, ha='right')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig3_retrieval_accuracy.png")
fig.savefig(f"{OUT_DIR}/fig3_retrieval_accuracy.pdf")
plt.close(fig)
print("Figure 3 saved")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Emotion Confusion Matrices (V2a and V2b side by side)
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

class_names = ["Positive", "Neutral", "Negative"]

for ax_idx, (approach_name, title) in enumerate([
    ("approach2_refined", "V2a: Refined Prompts"),
    ("approach4_ipadapter_refined", "V2b: IP-Adapter"),
]):
    ax = axes[ax_idx]
    cm = np.array(emo_results["approaches"][approach_name]["gen_vs_brain_confusion_matrix"])

    # Normalize by row (brain emotion)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)

    # Add text annotations
    for i in range(3):
        for j in range(3):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f'{cm[i,j]}\n({cm_norm[i,j]:.0%})',
                    ha='center', va='center', color=color, fontsize=11)

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Generated Image Emotion')
    ax.set_ylabel('Brain Emotion')

    acc = emo_results["approaches"][approach_name]["gen_vs_brain_accuracy"]
    f1 = emo_results["approaches"][approach_name]["gen_vs_brain_macro_f1"]
    ax.set_title(f'{title}\nAcc={acc:.1%}, F1={f1:.3f}')

fig.colorbar(im, ax=axes, shrink=0.8, label='Normalized Frequency')
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig5_emotion_confusion_matrix.png")
fig.savefig(f"{OUT_DIR}/fig5_emotion_confusion_matrix.pdf")
plt.close(fig)
print("Figure 5 saved")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6 — Per-Subject Emotion Accuracy (16 subjects)
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(10, 5))

emo_accs = [ms_results["per_subject"][str(s)]["emotion_accuracy"] * 100 for s in subjects]
clip_accs = [ms_results["per_subject"][str(s)]["clip_class_accuracy"] * 100 for s in subjects]

x = np.arange(len(subjects))
width = 0.35

bars1 = ax.bar(x - width/2, emo_accs, width, label='Emotion Accuracy',
               color='#E8965D', edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x + width/2, clip_accs, width, label='CLIP Class Accuracy',
               color='#7BC8A4', edgecolor='white', linewidth=0.5)

ax.set_xlabel('Subject')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Per-Subject Generation Quality (V2a Refined Prompts)')
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in subjects])
ax.set_ylim(0, 55)
ax.legend(loc='upper right')

# Chance lines
ax.axhline(y=33.3, color='#E8965D', linestyle=':', alpha=0.6, linewidth=1)
ax.text(-0.5, 34.5, 'chance (3-way)', color='#E8965D', fontsize=9)
ax.axhline(y=1.25, color='#7BC8A4', linestyle=':', alpha=0.6, linewidth=1)

# Mean line for emotion
ax.axhline(y=np.mean(emo_accs), color='#E8965D', linestyle='--', alpha=0.5, linewidth=1)
ax.text(15.5, np.mean(emo_accs) + 0.8, f'mean={np.mean(emo_accs):.1f}%',
        color='#E8965D', fontsize=9, ha='right')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig6_per_subject_generation.png")
fig.savefig(f"{OUT_DIR}/fig6_per_subject_generation.pdf")
plt.close(fig)
print("Figure 6 saved")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 7 — Approach Comparison Bar Chart (all methods)
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

approaches = ['baseline', 'approach2_weighted', 'approach3_retrieval',
              'approach2_refined', 'approach4_ipadapter_refined']
labels = ['V1\nBaseline', 'V1\nWeighted', 'V1\nRetrieval', 'V2a\nRefined', 'V2b\nIP-Adapter']
colors = ['#B0B0B0', '#B0B0B0', '#B0B0B0', '#5B9BD5', '#E8965D']

# Emotion accuracy
ax = axes[0]
emo_vals = [emo_results["approaches"][a]["gen_vs_brain_accuracy"] * 100 for a in approaches]
bars = ax.bar(range(len(approaches)), emo_vals, color=colors, edgecolor='white', linewidth=0.5)
ax.axhline(y=42.0, color='green', linestyle='--', alpha=0.7, linewidth=1.5, label='Stimulus-Agreement Baseline (42%)')
ax.axhline(y=33.3, color='gray', linestyle=':', alpha=0.5, linewidth=1, label='Chance (33.3%)')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Emotion Alignment')
ax.set_xticks(range(len(approaches)))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 60)
ax.legend(fontsize=9, loc='upper left')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add value labels
for bar, val in zip(bars, emo_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

# Macro F1
ax = axes[1]
f1_vals = [emo_results["approaches"][a]["gen_vs_brain_macro_f1"] for a in approaches]
bars = ax.bar(range(len(approaches)), f1_vals, color=colors, edgecolor='white', linewidth=0.5)
ax.axhline(y=0.273, color='green', linestyle='--', alpha=0.7, linewidth=1.5, label='Stimulus-Agreement Baseline (0.273)')
ax.set_ylabel('Macro F1')
ax.set_title('Emotion Macro F1')
ax.set_xticks(range(len(approaches)))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 0.45)
ax.legend(fontsize=9, loc='upper left')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for bar, val in zip(bars, f1_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9)

fig.suptitle('Generation Approach Comparison (Subject 8, 40 trials)', fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig7_approach_comparison.png")
fig.savefig(f"{OUT_DIR}/fig7_approach_comparison.pdf")
plt.close(fig)
print("Figure 7 saved")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 8 (bonus) — Refinement vs Retrieval Tradeoff
# ══════════════════════════════════════════════════════════════════════════════

fig, ax1 = plt.subplots(figsize=(8, 5))

# Two conditions: original encoder vs refined encoder
conditions = ['Original\nEncoder', 'Refined\nEncoder']
cos_sims = [np.mean([dp_results[str(s)]["baseline_cos"] for s in subjects]),
            np.mean([dp_results[str(s)]["best_cos"] for s in subjects])]
ret_top1s = [41.0, 19.1]  # From our results

x = np.arange(len(conditions))
width = 0.3

color1 = '#5B9BD5'
color2 = '#D4726A'

ax1.bar(x - width/2, cos_sims, width, color=color1, alpha=0.8,
        edgecolor='white', linewidth=0.5, label='Cosine Similarity')
ax1.set_ylabel('Cosine Similarity', color=color1)
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(0, 0.85)

ax2 = ax1.twinx()
ax2.bar(x + width/2, ret_top1s, width, color=color2, alpha=0.8,
        edgecolor='white', linewidth=0.5, label='Retrieval Top-1 (%)')
ax2.set_ylabel('Retrieval Top-1 (%)', color=color2)
ax2.tick_params(axis='y', labelcolor=color2)
ax2.set_ylim(0, 55)

ax1.set_xticks(x)
ax1.set_xticklabels(conditions)
ax1.set_title('Refinement Tradeoff: Alignment vs. Discriminability')

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center')

# Add value labels
ax1.text(x[0] - width/2, cos_sims[0] + 0.02, f'{cos_sims[0]:.3f}',
         ha='center', fontsize=10, color=color1)
ax1.text(x[1] - width/2, cos_sims[1] + 0.02, f'{cos_sims[1]:.3f}',
         ha='center', fontsize=10, color=color1)
ax2.text(x[0] + width/2, ret_top1s[0] + 1, f'{ret_top1s[0]:.1f}%',
         ha='center', fontsize=10, color=color2)
ax2.text(x[1] + width/2, ret_top1s[1] + 1, f'{ret_top1s[1]:.1f}%',
         ha='center', fontsize=10, color=color2)

# Arrow annotation
ax1.annotate('', xy=(1.15, 0.68), xytext=(0.85, 0.15),
             arrowprops=dict(arrowstyle='->', color=color1, lw=2, ls='--'))
ax2.annotate('', xy=(1.15, 19.1), xytext=(0.85, 41.0),
             arrowprops=dict(arrowstyle='->', color=color2, lw=2, ls='--'))

ax1.spines['top'].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig8_refinement_tradeoff.png")
fig.savefig(f"{OUT_DIR}/fig8_refinement_tradeoff.pdf")
plt.close(fig)
print("Figure 8 saved")


print("\nAll figures saved to paper_figures/")
