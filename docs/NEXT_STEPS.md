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
- **Result:** Top-1=41.0% ± 11.2%, Top-5=64.0% ± 11.7%, 2-way=92.7%, 10-way=75.3% — **⚠ train-set leakage (corrected 2026-11-05): held-out top-1 = 2.7% ± 1.5%, see CHECKLIST_V2 Phase 16**
- Competitive with ATM paper (26.1% Top-1 on THINGS-EEG2, different dataset)

### ~~2. Train Refinement Net for All 16 Subjects~~ DONE
- **Result:** All 16 subjects trained. Mean CosSim (refinement-net, all trials) 0.1424 → 0.6734 (+373%) *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)*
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
| 2026-04-11 | Trained refinement for all 16 subjects | Mean CosSim (refinement-net, all trials) 0.142→0.673 (+373%), consistent across all subjects *(⚠ 2026-11-25: below a constant mean-embedding predictor, 0.714 — the gain reflects collapse toward the mean, not per-trial accuracy; see CHECKLIST_V2 Phase 18)* |
| 2026-04-11 | Tested refined embeddings for retrieval | Hurts retrieval (41%→19% T1) — mode collapse. Use original for retrieval. |
| 2026-04-11 | Multi-subject generation + eval (all 16 subjects) | Emotion 35.9%±7.3%, Encoder T1 7.8%±5.2%, CLIP Class 8.3%±4.8% |
| 2026-10-05 | Tried replacing Phase 1 classifier with fine-tuned CBraMod (pretrained EEG foundation model) to address SEED-IV→EEG-ImageNet domain shift | **Negative.** Linear probe (frozen backbone) 48.4%±6.3% LOSO, full fine-tune (1 fold) 47.3% — both well below the 68.06%±7.03% baseline. Kept Phase 1 CNN. See `docs/s1b_cbramod_classifier_experiment.md` |
| 2026-10-05 | Ran V2b (IP-Adapter) emotion-alignment eval across all 16 subjects (previously only Sub8/40 trials) | **Negative — important.** 35.16%±9.58%, statistically indistinguishable from V2a's 35.94%±7.28% and below the 42.0% baseline. IP-Adapter's single-subject advantage (52.5%) does not generalize cross-subject. See `docs/CHECKLIST_V2.md` Phase 10b |
| 2026-10-06 | ERN ablation controls (random-class/centroid/nearest-real vs. refined embedding), Sub8 only | Mixed. REFINED (45.0%) beats pure class-identity controls (35.0%) — not simple class-prototype regression — but ties with nearest-real-image retrieval (40.0%) at much lower class accuracy. n=40, not yet significance-tested. See `docs/CHECKLIST_V2.md` Phase 11 |
| 2026-10-06 | Checked CLIP emotion classifier for per-class ImageNet bias (640 V2b images) | Per-class skew minimal, but found the classifier is near-uniformly Neutral-biased (64.4% Neutral, 2.5% Negative pooled) — matches the same bias already in s3's real-image classification (83.9% Neutral). Affects both sides of the central comparison; a real limitation, not a differential confound. See `docs/CHECKLIST_V2.md` Phase 12 |
| 2026-10-18 | Added significance testing (bootstrap CIs, t-test/Wilcoxon, McNemar) on all central accuracy comparisons | **Major, both directions.** Cross-subject: V2a and V2b are both *statistically significantly below* the 42.0% baseline (p<0.02). Subject 8: the headline 52.5% is NOT statistically significant vs. baseline (p=0.201) or vs. other approaches (all pairwise p>0.14) at n=40. See `docs/CHECKLIST_V2.md` Phase 13 |
| 2026-10-22 | Completed the `plan.md` §15 control suite (added shuffled_refined, random_gaussian, true_image to `s11`) and added chance-corrected agreement (Cohen's κ) — `s13b` for the s4 baseline and V2b cross-subject | **Critical — changes how every emotion result should be read.** Pure noise scores 52.5% at Sub8 (= the headline). The 42.0% baseline is exactly chance (κ=0.0004, n=55,925); V2b cross-subject is chance (κ=−0.004, CI [−0.049, 0.036]); even generating from the true stimulus embedding is chance (κ=−0.06). The emotion metric has no measurable signal anywhere, so the core question can't be answered with the current labels. Corrects the 2026-10-06 ERN reading and the 2026-10-18 "significantly below baseline" reading (both were label-distribution artifacts). See `docs/CHECKLIST_V2.md` Phases 11, 13, 13b |
| 2026-11-05 | LPIPS / PixCorr / FID (`s17`) against real stimulus pixels, now fetched from ILSVRC-2012 via Kaggle (user accepted the rules) | **Modest.** LPIPS 2-way 54.0% ± 3.3% (chance 50%, p=2e-4); PixCorr ≈ 0 (no pixel-level signal, expected for IP-Adapter). True-image ceiling only 77% LPIPS 2-way, so the generator limits low-level fidelity. FID 149.3 vs. real-vs-real 60.1 at the same n=570 (reference added 2026-11-25). See `docs/CHECKLIST_V2.md` Phase 17 |
| 2026-11-05 | External baseline (`s16`): official ATM-S encoder (Li et al. NeurIPS 2024, vendored MIT code, 3 shape changes, official recipe) vs. ARISE s5, both on s5's exact held-out split (verified 16/16) | **Critical correction + comparable baseline.** ARISE's 41.0% retrieval top-1 (s9) was train-set leakage: held-out = **2.7% ± 1.5%** (chance 0.5%), training trials 44.7%. Official ATM-S held-out 1.9% (train 92%: heavy overfit). ARISE ≥ ATM-S by small margins (2-way 66.6% vs 64.0%, p=0.004), partly because ARISE's checkpoints were selected on the held-out set. Their generation stage wasn't compared (needs ViT-H embeddings from pixels). See `docs/CHECKLIST_V2.md` Phase 16 |
| 2026-11-25 | Held-out re-test of original vs. refined encoder for retrieval (`s18`), using trials held out from both s5 and s5e (s5e split verified 16/16) | **Split rule confirmed; refinement cosine debunked.** Refined is worse for retrieval on clean held-out trials (2-way 66.0% → 60.7%, p=1e-4), so keep the original encoder for retrieval. Refined predictions are collapsed (pairwise cos 0.73), and their 0.673 cosine to target is below a constant mean-embedding predictor (0.714): stop citing 0.142→0.673 as an improvement. FID reference also added: 149.3 vs. real-vs-real 60.1. See CHECKLIST_V2 Phase 18 |
| 2026-11-25 | RQ1 robustness with 5 seeds + ΔE(t) splice test (`s20`): consecutive clips spliced at a known cut, label-change vs. same-label cuts, against permuted-label and raw-feature floors | **RQ1 holds; ΔE partly validated.** Transformer vs. smoothing +3.7 pts window (p=0.005, 5/5 seeds, 14/15 subjects) and now +4.8 clip (p=0.015). Only the Transformer's ΔE detects real emotion changes beyond both floors (AUC 0.626 at 32 s; vs. permuted +0.10, p=0.003; raw EEG 0.486), but slowly (~20–30 s) and modestly. Within-clip natural dynamics still not validated. See CHECKLIST_V2 Phase 20 |
| 2026-11-25 | RQ2 preliminary (`s21`): dwell, persistence, transitions, onset, entropy/overlap from s20 probabilities; ISC vs. permuted | **Mostly negative.** Persistence is set by the decoder's smoothing (dwell 5–55 s across models); transition timing is shared across subjects but matched by the permuted floor (film-driven, not emotional). One candidate: shared uncertainty moments (entropy ISC above floor, p=0.007 smoothed). RQ2 needs continuous affect ratings, not clip labels. See CHECKLIST_V2 Phase 21 |
| 2026-11-27 | RQ3 seed (`s22`): CLIP patch maps from s5 EEG embeddings with shuffled/mean/text/image controls; channel-group occlusion vs. size-matched random; EEG-ImageNet channel order verified | **Positive, with a stated limit.** Channel order = SEED-IV's (distance vs. correlation r=−0.90, null ±0.025). Retrieval depends on occipital (−4.5 pts vs. −1.7 random, p<1e-4) and parietal channels; frontal/central matter *less* than random — the encoder reads visual cortex, not artifacts. Mild right-posterior bias (p=0.013). EEG shifts patch maps toward the class map beyond shuffled EEG (r 0.185 vs. 0.104, p=2e-4), but that's semantic, not spatial. Box/location test blocked on ILSVRC box file (Kaggle token rejected). See CHECKLIST_V2 Phase 22 |
| 2026-11-27 | RQ4 seed (`s23`): 50 ms time-bin occlusion of s5 decoding, all channels and per channel group vs. size-matched random channels | **Positive.** Decoding depends on 96–384 ms, peak 144–192 ms (−1.9 pts), occipital then parietal excess over random (p=1e-4): the visual evoked response. Small 0–48 ms effect (p=4e-4), consistent with block carry-over (→ Phase 24). See CHECKLIST_V2 Phase 23 |
| 2026-11-29 | Block-design confound (`s24`): retrain s5's encoder under random-trial vs. whole-block (= whole-class, zero-shot) splits, fixed epochs, 16 subjects × 5 folds | **Partly confounded, still real.** Different-class 2-way 64.0% (random) → 56.7% (block), p=4e-4; still above chance in 16/16 (p=3e-5). Same-class (within-block) 2-way unchanged (53.7% vs. 53.4%, n.s.). Zero-shot 16-way class 8.9% vs. 6.2%. Decision: report EEG-ImageNet content results under both splits; treat random-split numbers as upper bounds. See CHECKLIST_V2 Phase 24 |
| 2026-10-31 | RQ1 preliminary seed on SEED-IV (`s15`): 2 s windows, 15-fold LOSO, independent vs. causal smoothing vs. causal Transformer, label-permutation floor, ΔE(t), inter-subject correlation | **Positive, preliminary.** Window accuracy: permuted 32.4% (κ≈0), independent 52.0%, smoothed 57.8%, Transformer 61.4% (κ=0.395; vs. smoothed +3.6 pts, p=0.015; n.s. at clip level). Valence trajectories are reliable across subjects (ISC +0.155, null ≈0), unlike the EEG-ImageNet labels. ΔE(t) itself is not validated (ISC ≈0). See `docs/CHECKLIST_V2.md` Phase 15 |
| 2026-10-23 | CLIP similarity / CLIP 2-way identification (`s14`), generated vs. real stimulus, V2b all 16 subjects + Sub8 controls | **Positive, modest.** Valid instrument (true_image 98.4% 2-way, noise 51.9%). V2b = 58.6% ± 3.5% 2-way (all 16 subjects > 50%, p=7e-8), small image-specific component beyond class (55.7%, p≈0.02). Far from the ceiling: class-oracle controls reach 95%, so EEG content decoding is the bottleneck, not generation. See `docs/CHECKLIST_V2.md` Phase 14 |
| 2026-10-23 | Label-source diagnostic (`s13c`) — which leg of the κ≈0 result is broken? No generation; inter-subject reliability of s2 brain labels (all 16 subjects saw the same 4,000 images) + s3 CLIP labels vs. Warriner human valence norms | **Both are broken.** Brain labels have zero inter-subject reliability (split-half r=−0.02, Fleiss κ=−0.004); they track subject identity and subject-specific session drift, not the stimulus. CLIP labels don't track human valence (ρ=−0.05 vs. Warriner; missile/revolver/shark ≈0% Negative). Consequence: the emotion question needs a new brain-side *and* image-side measure, and RQ1's preliminary seed moves to SEED-IV. See `docs/CHECKLIST_V2.md` Phase 13c |
| 2026-10-22 | Renamed "human (physiological) baseline" → "stimulus-agreement baseline" everywhere in docs, README, CLAUDE.md, and user-facing src/ strings, per `plan.md` §9 (reviewers explicitly flagged the old name as a false human-study claim) | No experimental change — a documentation/terminology correction. Internal code identifiers left as-is (not reader-facing). See `docs/s4_calculate_baseline.md` for the full rationale note and `docs/MID_DISSERTATION_PLAN.md` Block A Day 1 |
