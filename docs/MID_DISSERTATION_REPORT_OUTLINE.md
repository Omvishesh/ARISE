# Mid-Dissertation Report: Structure and Content Plan

**Title:** Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG.

**Basis:**
- The chapters follow the 12-slide pre-presentation (`docs/PRE_PRESENTATION_DECK.md`). Each chapter names the slides it expands, so the talk and the report tell the same story.
- Synopsis: `om_dissertation_synonpsis.pdf`.
- Results: `docs/MASTER_EXPERIMENT_TABLE.md`, `docs/CHECKLIST_V2.md` (full log), `docs/NEXT_STEPS.md` (decisions).

**Target length:** about 35–50 pages (main text ≈ 30–40). Check the department's format first: margins, font, citation style and page limit.

> **Rule throughout:** report every number with its chance level, a floor (noise / permuted model) and a ceiling (true image) wherever one exists, measured on held-out data. Mention the Project-II numbers (52.5%, 0.142 → 0.675, 41.1%) only as "reported earlier", followed by the re-tested value.

---

## Front matter (unnumbered / roman pages)

1. Title page: copy the synopsis cover (university, programme, name, registration number, batch, guide, month and year).
2. Certificate from the guide.
3. Candidate's declaration (originality).
4. Acknowledgements.
5. Abstract, about 250–300 words:
   - the problem;
   - ARISE and its re-validation;
   - the four RQs;
   - the main preliminary results (RQ1 gain, channel and latency findings);
   - remaining work.
6. Table of contents, list of figures, list of tables.
7. List of abbreviations: EEG, CLIP, InfoNCE, ATM, SD, IP-Adapter, LOSO, DE, ISC, AUC, κ, LPIPS, FID, RQ.

---

## Chapter 1 · Introduction (slides 1–2) — about 4 pages

- 1.1 Background:
  - EEG: temporal resolution, noise;
  - brain decoding: from classification to generation;
  - affective computing.
- 1.2 Motivation: content and emotion are decoded separately. Why time and image regions matter.
- 1.3 The prior work: ARISE (Engineering Project-II), briefly. Details go in Chapter 3.
- 1.4 Problem statement, in one paragraph.
- 1.5 Contributions so far, as a bulleted list:
  - re-validation framework;
  - RQ1 temporal result;
  - channel and latency attribution;
  - block-design check.
- 1.6 Organisation of the report.

## Chapter 2 · Literature Review (slide 2) — about 6–8 pages

Reuse `docs/literature_review/literature_review.tex` and `references.bib` (already written).

- 2.1 EEG-based visual decoding:
  - early classification work;
  - Spampinato et al. and the block-design critique (Li et al., TPAMI 2021).
- 2.2 EEG-to-image reconstruction: DreamDiffusion; ATM / Li et al. 2024; other embedding-alignment work.
- 2.3 Diffusion generation and conditioning: Stable Diffusion, IP-Adapter.
- 2.4 Affective EEG:
  - DEAP, SEED, SEED-IV;
  - differential-entropy features;
  - temporal models for emotion.
- 2.5 Attribution and interpretability: occlusion, cross-attention maps, MaskCLIP-style patch maps.
- 2.6 Evaluation practice: chance-corrected agreement (κ), 2-way identification, noise controls, leakage.
- 2.7 Summary table: method, dataset, task, temporal?, spatial?, affect?, controls?. The gap emerges from this table.

## Chapter 3 · The ARISE Framework and Its Re-validation (slides 3–4) — about 8–10 pages

This chapter covers Phase I of the work plan. It is the core of the "what we upgraded" story.

- 3.1 ARISE architecture:
  - figure: synopsis Fig. 1;
  - stages s1–s10;
  - the two encoders (s5 raw for retrieval, s5e refined for generation);
  - V2a and V2b generation.
- 3.2 Datasets: SEED-IV, EEG-ImageNet, preprocessing, splits.
- 3.3 Results as reported in Project-II.
- 3.4 Re-validation protocol: chance / κ, pure-noise conditioning, true-stimulus ceiling, held-out trials, Wilcoxon tests and CIs over 16 subjects.
- 3.5 Findings. One subsection each, with a table or figure:
  - (a) The emotion metric: κ ≈ 0, and noise matches 52.5%. Fig. `f1_kappa_emotion_vs_rq1.png`.
  - (b) Why: neither labeller is valid (inter-subject r = −0.02; CLIP vs. human valence ρ = −0.05).
  - (c) Content fidelity: CLIP 2-way 58.6% against a 98% ceiling; LPIPS 54%; PixCorr ≈ 0; FID. Fig. `f2_content_fidelity_controls.png`.
  - (d) Retrieval leakage: 41% → 2.7% held out. Fig. `f3_retrieval_heldout_vs_train.png`.
  - (e) Refinement collapse: below a constant predictor; lowers 2-way from 66.0% to 60.7%.
  - (f) External baseline: reproduced ATM-S is on par (table).
  - (g) Block-design check: whole-block hold-out (Phase 24, s24).
- 3.6 Summary: what holds, what doesn't (the verdict table from the long deck, slide 17). It ends with the implication: affect claims need validated ground truth.

## Chapter 4 · Problem Formulation (slides 5–8) — about 3–4 pages

- 4.1 Research gap: the synopsis gap, plus the evaluation gap from Chapter 3.
- 4.2 Research questions RQ1–RQ4, each with its formula:
  - ΔE(t);
  - P(Eᵢ, t) with overlap threshold θ;
  - EEG ↔ patch;
  - EEG(t, 62) → patch j.
- 4.3 Objectives O1–O7. O7 explicitly includes controls.
- 4.4 Hypotheses and what would falsify each. For example, "RQ1: the Transformer beats same-context smoothing under LOSO; ΔE separates change from no-change cuts beyond a permuted-label model".
- 4.5 Scope and assumptions:
  - an attribution map is a statistical association, not neural localisation;
  - the channel order was verified from the data.

## Chapter 5 · Proposed Methodology (slides 6, 9) — about 6–8 pages

- 5.1 Overall framework: synopsis Fig. 2, with a "what changes from ARISE" table (slide 6).
- 5.2 Temporal module (O1, O2):
  - 2 s windows and differential-entropy features;
  - causal Transformer with 32 s context;
  - compared against an independent CNN and causal smoothing;
  - ΔE(t) definition and the splice test for ground truth.
- 5.3 Affective module (O3): probabilistic output; definitions of dwell, persistence, onset, entropy and overlap (θ); ISC validity test.
- 5.4 Spatial module (O4):
  - CLIP ViT 7×7 patch embeddings;
  - EEG-query maps, plus a planned cross-attention head;
  - channel-group occlusion vs. random channels;
  - bounding-box location test.
- 5.5 Spatio-temporal module (O5): 50 ms bins × channel groups; attribution tensor A ∈ ℝ^(T×62×N).
- 5.6 Integration (O6): how time- and region-aware embeddings feed the refinement → IP-Adapter → SD backbone.
- 5.7 Implementation details: hardware, training recipe (AdamW, InfoNCE, epochs, seeds), software versions.

## Chapter 6 · Experimental Setup and Evaluation Strategy (slide 10) — about 3–4 pages

- 6.1 Datasets and splits:
  - LOSO on SEED-IV;
  - held-out trials on EEG-ImageNet, never used for checkpoint selection;
  - block-aware splits.
- 6.2 Metrics by level: temporal emotion, spatial attribution, reconstruction, affective alignment (the slide 10 table).
- 6.3 Controls and statistics: permuted-label models, raw-feature floors, random channel sets, noise conditioning, ceilings; Wilcoxon tests, seeds, effect sizes.
- 6.4 Reproducibility: script-to-result mapping (s15–s24), with a pointer to the experiment table in the appendix.

## Chapter 7 · Preliminary Results and Discussion (slide 11) — about 6–8 pages

- 7.1 RQ1, temporal context:
  - Transformer 61.2% vs. smoothing 57.5% (+3.7, p = 0.005, 5 seeds, 14/15 subjects);
  - clip level +4.8;
  - Fig. `f4_rq1_temporal.png`.
- 7.2 RQ1, ΔE(t) splice test:
  - AUC 0.626 vs. permuted 0.525 vs. raw 0.486;
  - crossover at about 11 windows;
  - Fig. `f5_rq1_splice_delta_e.png`.
- 7.3 RQ2, persistence and overlap:
  - dwell time and persistence depend on the decoder;
  - ISC result;
  - why clip-level labels are insufficient.
- 7.4 RQ3, channel attribution and patch maps:
  - occipital −4.5 vs. random −1.7; parietal −3.0 vs. −1.3;
  - right > left;
  - map alignment 0.185 vs. 0.104 (ceiling 0.82).
- 7.5 RQ4, time occlusion: 96–384 ms, peak at 144–192 ms, occipital excess.
- 7.6 Discussion: what the results do and don't show; threats to validity (block design, label validity, sample size).

## Chapter 8 · Work Plan and Future Work (slide 12) — about 2–3 pages

- 8.1 Status of Phases I–VI (table from slide 12). Optionally a Gantt chart up to the final submission.
- 8.2 Next steps:
  - validated affect ground truth (rated stimuli or a small rating study);
  - continuous-rating dataset for RQ1/RQ2;
  - bounding-box location test;
  - RQ4 time × region;
  - integration (O6);
  - full evaluation (O7).
- 8.3 Risks and mitigations. For each risk, its mitigation:
  - data access → alternative datasets;
  - a weak spatial signal → report it as a negative result with controls;
  - compute → a shared single GPU.

## Chapter 9 · Conclusion — about 1 page

Restate the problem, what Phase I established, the strongest preliminary result (RQ1), and what the second half of the dissertation will deliver.

## References

IEEE style (synopsis numbering). Start from `docs/literature_review/references.bib` and `docs/REFERENCES.md`.

## Appendices

- A. Master experiment table (`docs/MASTER_EXPERIMENT_TABLE.md`).
- B. Hyperparameters per script.
- C. Channel groups (62-channel list) and the channel-order verification.
- D. Additional figures: per-subject results; full occlusion tables.

---

## Figure and table checklist

| # | Item | Source | Chapter |
|---|---|---|---|
| F1 | ARISE pipeline | Synopsis Fig. 1 | 3 |
| F2 | Proposed framework | Synopsis Fig. 2 | 5 |
| F3 | κ: emotion agreement vs. SEED-IV | `docs/figures/f1_kappa_emotion_vs_rq1.png` | 3 |
| F4 | Content fidelity with controls | `docs/figures/f2_content_fidelity_controls.png` | 3 |
| F5 | Held-out vs. training retrieval | `docs/figures/f3_retrieval_heldout_vs_train.png` | 3 |
| F6 | RQ1 temporal results | `docs/figures/f4_rq1_temporal.png` | 7 |
| F7 | ΔE splice test | `docs/figures/f5_rq1_splice_delta_e.png` | 7 |
| F8 | Time × channel-group occlusion heat-map (to make, from `data/rq4_time_occlusion_results.json`) | s23 | 7 |
| F9 | Example reconstructions: true image / V2a / V2b / noise (to pick) | `generated_images/` | 3 |
| T1 | Literature comparison | Ch. 2 | 2 |
| T2 | Reported vs. re-tested claims | Slide 4 | 3 |
| T3 | ARISE vs. ATM-S | Long deck, slide 11 | 3 |
| T4 | ARISE vs. dissertation | Slide 6 | 5 |
| T5 | Metrics and controls | Slide 10 | 6 |
| T6 | Occlusion results | Long deck, slide 12 | 7 |
| T7 | Work-plan status | Slide 12 | 8 |
