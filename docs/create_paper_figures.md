---
name: create_paper_figures
description: Generates all paper figures (bar charts, confusion matrices, tradeoff plots) from result JSONs
type: reference
---

# create_paper_figures.py — Paper Figure Generation

## Purpose
Generates all publication-ready figures from the saved JSON result files. Outputs both PNG (300 DPI) and PDF for LaTeX compatibility.

## Input
- `diffusion_prior_results.json` — refinement cosine similarity per subject
- `multi_subject_results.json` — 16-subject generation metrics
- `retrieval_results.json` — retrieval accuracy per subject
- `emotion_alignment_results_v2.json` — emotion accuracy for all 5 approaches

## Output (paper_figures/)

| Figure | Content |
|--------|---------|
| **Fig 2** | Cosine similarity before vs after refinement (16 subjects, grouped bar) |
| **Fig 3** | Retrieval Top-1/Top-5 per subject (bar chart, 200-way pool) |
| **Fig 5** | Emotion confusion matrices V2a vs V2b (side-by-side heatmaps) |
| **Fig 6** | Per-subject emotion + class accuracy (grouped bar with chance lines) |
| **Fig 7** | All 5 approaches compared (emotion accuracy + macro F1, with stimulus-agreement baseline) |
| **Fig 8** | Refinement tradeoff (dual-axis: cosine sim ↑ vs retrieval ↓) |

## Style Configuration
- Serif font family, 300 DPI
- Muted color palette: steel blue (#5B9BD5), coral (#D4726A), orange (#E8965D), teal (#7BC8A4)
- Minimal chart junk: hidden top/right spines, dashed mean/chance lines
- Value labels on bars for precise reading

## Key Design Decisions

**Separate script (not in-notebook):**
Figures are generated programmatically for reproducibility. Running `python create_paper_figures.py` regenerates all figures identically.

**Dual output (PNG + PDF):**
PNG for presentations/README, PDF for LaTeX `\includegraphics` (vector quality).

**Fig 8 (tradeoff) uses hard-coded retrieval numbers:**
The retrieval results for "original encoder" are from the s9 run. They're embedded directly rather than loaded from a separate file.
