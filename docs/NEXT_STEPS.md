# Next Steps — Remaining Work

Updated after multi-subject evaluation (2026-04-11).

---

## Completed

- [x] **Embedding Refinement Network** — CosSim (Sub8, refinement-net, all trials) 0.179 → 0.695 (+289%)
- [x] **V2a Refined Prompt generation** — Emotion Acc 47.5%, CLIP Top-1 10.0%
- [x] **V2b IP-Adapter generation** — Emotion Acc 52.5% (best), CLIP Top-1 2.5%
- [x] **CLIP visual class accuracy eval** (s8c) — compared all approaches
- [x] **Side-by-side comparison grids** — original stimulus vs generated vs true-class

---

## Pending (in order)

### ~~1. Rerun s9 Retrieval Eval with Original Encoder~~ DONE
- **Result:** Top-1=41.0% ± 11.2%, Top-5=64.0% ± 11.7%, 2-way=92.7%, 10-way=75.3%
- Competitive with ATM paper (26.1% Top-1 on THINGS-EEG2, different dataset)

### ~~2. Train Refinement Net for All 16 Subjects~~ DONE
- **Result:** All 16 subjects trained. Mean CosSim (refinement-net, all trials) 0.1424 → 0.6734 (+373%)
- Every subject converges to ~0.64-0.70 regardless of baseline strength
- Checkpoints: `checkpoints/diffusion_prior_sub{0-15}.pt`

### ~~3. Run s9 with Refined Embeddings~~ DONE
- **Result:** Refined embeddings hurt retrieval (Top-1: 41.0% → 19.1%) despite higher cosine sim (refinement-net, all trials) (0.142 → 0.673)
- **Cause:** Mode collapse — refinement maps all embeddings to a narrow region, losing discriminative power
- **Conclusion:** Use original encoder for retrieval, refined for generation/emotion. This is a useful ablation for the paper.

### ~~4. Multi-Subject Generation + Evaluation~~ DONE
- **Script:** `s10_multi_subject_eval.py`
- **Result (16 subjects, V2a refined prompts, 20 classes × 2 trials each):**
  - Emotion Accuracy: **35.9% ± 7.3%** (range: 17.5% – 45.0%)
  - Emotion Macro F1: **0.264 ± 0.058**
  - Encoder Top-1: **7.8% ± 5.2%** (range: 0.0% – 17.5%)
  - CLIP Class Accuracy: **8.3% ± 4.8%** (range: 0.0% – 15.0%)
- **Best subjects:** Sub2 (45% emotion, 15% CLIP class), Sub10/11 (45% emotion)
- **Output:** `generated_images/multi_subject/sub{0-15}/`, `multi_subject_results.json`

---

## Optional Improvements (if time permits)

### 5. Add MSE Loss to Encoder Training (from IJCAI DWT paper)
- **Effort:** Low (5-line change)
- **What:** Add `MSE(predicted_embedding, target_CLIP_embedding)` to s5 training
- **Why:** Could improve the base encoder, which would then improve refinement too
- **Impact:** Unknown — refinement net already compensates for encoder weakness

### 6. Longer Encoder Training (200 epochs)
- **Effort:** Low (config change)
- **What:** Train encoder for 200 epochs instead of 40
- **Why:** NECOMIMI paper trains for 200 epochs

### 7. Fix IP-Adapter Class Accuracy
- **Effort:** Medium
- **What:** IP-Adapter generates realistic images but wrong classes (2.5% CLIP Top-1). Could try:
  - Hybrid: IP-Adapter for image style/emotion + text prompt for class content
  - Higher IP-Adapter scale or different IP-Adapter model
  - Use class prediction as text prompt alongside embedding conditioning
- **Why:** Would give best of both worlds (emotion + class accuracy)

### 8. DWT Preprocessing (from IJCAI paper)
- **Effort:** High
- **Impact:** Unknown

### 9. Text-Mediated Alignment (from Arxiv paper)
- **Effort:** High
- **Impact:** Unknown

### 10. NERV Dual-Pathway Conv (from NECOMIMI paper)
- **Effort:** High
- **Impact:** Low-Medium (marginal gain in paper)

---

## Decision Log

| Date | Decision | Result |
|---|---|---|
| 2026-04-06 | Tried 3 alt architectures (DE+MLP, Conformer, DE+Conformer) | All worse than ATM |
| 2026-04-06 | Tried cross-subject pretraining | Hurt performance (Sub8: 10.86% vs 16.00%) |
| 2026-04-06 | Added classification aux loss (v4) | +12% mean cT1, but hurt emotion alignment |
| 2026-04-06 | Tried aggressive augmentation + high lambda (v5) | Hurt performance (Sub8: 10.57%) |
| 2026-04-07 | Reviewed 3 papers (IJCAI DWT, Arxiv semantic, JMIR NECOMIMI) | Identified refinement + IP-Adapter as key improvements |
| 2026-04-08 | Full DDPM diffusion prior (from pure noise) | Failed catastrophically (-95% CosSim) |
| 2026-04-08 | Embedding Refinement Network (residual correction) | **+289% CosSim, Sub8 (refinement-net, all trials) (0.179→0.695)** |
| 2026-04-09 | V2a: Refined prompt generation | **Emotion 47.5%, CLIP Top-1 10.0%** |
| 2026-04-09 | V2b: IP-Adapter + refinement | **Emotion 52.5% (best), CLIP Top-1 2.5%** |
| 2026-04-09 | Decided to use original encoder (not v4) for V2 | v4 had worse emotion alignment despite better Top-5 |
| 2026-04-09 | Report both V2a and V2b in paper | V2a best for class, V2b best for emotion |
| 2026-04-11 | Trained refinement for all 16 subjects | Mean CosSim (refinement-net, all trials) 0.142→0.673 (+373%), consistent across all subjects |
| 2026-04-11 | Tested refined embeddings for retrieval | Hurts retrieval (41%→19% T1) — mode collapse. Use original for retrieval. |
| 2026-04-11 | Multi-subject generation + eval (all 16 subjects) | Emotion 35.9%±7.3%, Encoder T1 7.8%±5.2%, CLIP Class 8.3%±4.8% |
| 2026-10-05 | Tried replacing Phase 1 classifier with fine-tuned CBraMod (pretrained EEG foundation model) to address SEED-IV→EEG-ImageNet domain shift | **Negative.** Linear probe (frozen backbone) 48.4%±6.3% LOSO, full fine-tune (1 fold) 47.3% — both well below the 68.06%±7.03% baseline. Kept Phase 1 CNN. See `docs/s1b_cbramod_classifier_experiment.md` |
| 2026-10-05 | Ran V2b (IP-Adapter) emotion-alignment eval across all 16 subjects (previously only Sub8/40 trials) | **Negative — important.** 35.16%±9.58%, statistically indistinguishable from V2a's 35.94%±7.28% and below the 42.0% baseline. IP-Adapter's single-subject advantage (52.5%) does not generalize cross-subject. See `docs/CHECKLIST_V2.md` Phase 10b |
