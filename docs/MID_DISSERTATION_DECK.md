# ARISE Mid-Dissertation Review — Slide Deck (Markdown source)

Slide-by-slide content for the mid-dissertation presentation (postponed from 2026-11-15; date TBD).
Each slide has a title, the on-slide content, a source line, and **Notes** (speaker notes).
Figures are in `docs/figures/` (regenerate with `python src/s19_make_figures.py`).
Placeholders to fill: `[Guide name]`, `[Presentation date]`, `[Timeline]`.

Updated 2026-11-27 with Phases 20–22 (RQ1 with 5 seeds, ΔE splice test, RQ2, RQ3 seed).

---

## 1 · Cover

**M.TECH MID-DISSERTATION REVIEW**

# ARISE: re-validating affective EEG-to-image reconstruction

What survived a systematic re-evaluation, what didn't, and first steps on temporal emotion dynamics and EEG-to-image attribution (RQ1–RQ3)

Om Vishesh · [Guide name] · [Presentation date]

**Notes:** After the SIGGRAPH Asia 2026 rejection, I re-ran every headline number in ARISE against a chance level, a noise floor and a true-image ceiling. This talk reports what holds, what doesn't, and the first results on the novel research questions.

---

## 2 · Context — ARISE reconstructs a viewed image from EEG and asks if its emotion survives

| Stage | Role | What it does |
|---|---|---|
| s1–s2 | Brain emotion | SEED-IV classifier labels each EEG-ImageNet trial pos / neu / neg |
| s3–s4 | Image emotion | Zero-shot CLIP labels each stimulus; agreement = 42% "baseline" |
| s5 | EEG encoder | Per-subject ATM: 62-ch EEG → CLIP ViT-B/32 space (InfoNCE) |
| s5e | Refinement net | Residual correction of the encoder embedding |
| s7d / s7e | Generation | SD 1.5 via text prompt (V2a) or IP-Adapter (V2b) |
| s8–s10 | Evaluation | Emotion agreement, class accuracy, retrieval; 16 subjects |

Dataset: EEG-ImageNet, 16 subjects, 80 ImageNet classes, ~56k trials.

*Source: docs/PIPELINE_SUMMARY.md*

**Notes:** Two halves: a content half (encode EEG into CLIP space and generate) and an affect half (label the brain's emotion and the image's emotion and compare). The paper's claim rested on the affect half beating a 42% stimulus-agreement baseline.

---

## 3 · Context — The rejected paper rested on five numbers

| Claim in the submission | Number | Re-checked in |
|---|---|---|
| IP-Adapter reconstructions preserve emotion above baseline (Sub8) | 52.5% vs. 42.0% | Chance-corrected κ, noise control |
| Cross-subject emotion accuracy above chance | 35.9% vs. 33.3% | κ against each subject's own chance |
| EEG identifies the viewed image | 41% top-1, 200-way | Held-out re-test |
| Refinement net improves alignment | cosine 0.142 → 0.673 | Held-out re-test, constant predictor |
| Reconstruction quality | no standard metric | CLIP 2-way, LPIPS, PixCorr, FID |

Reviewers also asked for significance tests and a reproduced external baseline.

*Source: SIGGRAPH Asia 2026 reviews · plan.md §4*

**Notes:** Each of these is re-tested in the next section. The rule for every test: report the chance level, a pure-noise floor and a true-image ceiling next to the number.

---

## 4 · Re-validation — Every number now sits between a floor and a ceiling

Chance level from the label distributions (Cohen's κ) · pure-noise conditioning as the floor · the true stimulus as the ceiling · held-out trials only · 16 subjects with CIs and Wilcoxon tests

**Notes:** This is the method change that drives every result that follows. A number that noise can match is not evidence; a metric whose ceiling is at chance cannot measure anything.

---

## 5 · Finding 1 · Affect — The emotion metric has no signal, even with perfect decoding

![κ: emotion agreement on EEG-ImageNet vs. emotion decoding on SEED-IV](figures/f1_kappa_emotion_vs_rq1.png)

Pure-noise conditioning scores 52.5% at Sub8, exactly the paper's headline number.

*Source: Phases 11, 13b, 15 · s4 κ = 0.0004 over 55,925 trials*

**Notes:** The 42% baseline is precisely the agreement expected by chance from the two label distributions. V2b across subjects is chance for its own distributions; its being below 42% is a distribution artifact, since generated images are almost never labeled Negative. Generating from the real stimulus embedding is also at chance, so no encoder improvement could ever show up in this metric. The SEED-IV rows show the same kind of measurement working where labels are validated.

---

## 6 · Finding 1 · Why — Both emotion labelers fail validation

| Labeler | Test | Result |
|---|---|---|
| Brain labels (s2) | Agreement across 16 subjects viewing the same images | **r = −0.02** (split-half; Fleiss κ = −0.004). Labels track the subject and session drift, not the image. |
| Image labels (s3) | CLIP valence vs. human word-valence norms | **ρ = −0.05** (Warriner norms, 69 classes, p = 0.67). Missile, revolver and shark get 0–6% Negative. |

Fixing one side would not help: emotion preservation needs a new brain-side and a new image-side measure.

*Source: Phase 13c · s13c_label_source_diagnostic.py*

**Notes:** All 16 subjects saw the same images, so a stimulus-driven label must replicate across subjects. It doesn't, at the image, within-class or class-mean level. The SEED-IV classifier (68% LOSO on SEED-IV) does not transfer to EEG-ImageNet viewing. On the image side, the zero-shot CLIP prompts don't track human valence. This is a property of the dataset and labelers, not the reconstruction model.

---

## 7 · Finding 2 · Content — Reconstructions carry a weak but real content signal

![CLIP and LPIPS 2-way identification across controls](figures/f2_content_fidelity_controls.png)

CLIP 2-way 58.6% ± 3.5% (p = 7e-8, all 16 subjects above 50%); the ceiling is 98%.

*Source: Phases 14, 17 · chance 50%*

**Notes:** Unlike the affect metric, this instrument passes its controls: noise sits at chance, the true stimulus near 100%. ARISE sits much closer to noise than to the ceiling. Class-oracle controls, which are given the true class, already reach about 95%, so the bottleneck is decoding content from EEG, not the generator.

---

## 8 · Finding 2 · Low-level — Perceptual signal is smaller still; pixels carry none

| Metric | Result | Reference |
|---|---|---|
| LPIPS 2-way (chance 50%) | **54.0%** ± 3.3%, p = 2e-4 | True-image ceiling only 77%: the generator itself limits fidelity |
| Pixel correlation (chance 0) | **−0.003** (n.s.) | Expected: IP-Adapter conditions on a CLIP vector with no layout or colour |
| FID, 570 images (lower is closer) | **149.3** | Real-vs-real at the same n: 60.1. Reconstructions are clearly off-distribution |

Measured against real ILSVRC-2012 stimulus pixels for 18 of the 20 generation classes.

*Source: Phase 17 · s17_lpips_fid.py*

**Notes:** Low-level metrics needed the raw stimulus images, fetched from the ILSVRC-2012 train set. Two of the 20 generation classes aren't in ImageNet-1k, so each subject keeps 35–36 of 40 trials. FID at this sample size is biased upward, which is why it is reported next to a real-vs-real reference at the same n.

---

## 9 · Finding 3 · Retrieval — The 41% retrieval result was train-set leakage

![Held-out vs. training-trial retrieval](figures/f3_retrieval_heldout_vs_train.png)

Held out: top-1 2.7% (chance 0.5%), 2-way 66.6%; above chance (p ≤ 8e-4) but far from 41%.

*Source: Phase 16 · s9 drew its test trials from all trials, ~90% of which s5 trained on*

**Notes:** s9 sampled its 400 test trials from every trial, so about 90% were training trials. Rebuilding s5's exact split, verified for 16 of 16 subjects, the held-out top-1 is 2.7%. The encoder still decodes real information, just far less than reported. All earlier mentions of 41% in the docs are annotated.

---

## 10 · Finding 4 · Refinement net — The refinement net's cosine gain is collapse, not accuracy

| | Value | Meaning |
|---|---|---|
| Refined cosine to target (reported gain) | **0.673** | Up from 0.143 for the raw encoder, on s5e's held-out trials |
| Same mean vector output for every trial | **0.714** | A constant predictor beats the refiner: the gain is the dataset mean |
| Similarity between refined predictions | **0.73** | vs. 0.02 for the raw encoder: outputs are nearly identical |

On trials neither model trained on, refinement lowers retrieval 2-way from 66.0% to 60.7% (p = 1e-4).

*Source: Phase 18 · s18_refined_heldout_retrieval.py*

**Notes:** The re-test used trials held out from both the encoder and the refiner, about 35 per subject, after rebuilding s5e's split and verifying it against each checkpoint's saved validation cosine. The original design rule still holds: use the raw encoder for retrieval. But the cosine 0.142 → 0.673 figure should not be cited as an improvement.

---

## 11 · Finding 5 · External baseline — A reproduced external baseline performs on par with ARISE

| Held-out, mean of 16 subjects | ARISE s5 | Official ATM-S | Chance |
|---|---|---|---|
| 200-way top-1 | 2.7% | 1.9% | 0.5% |
| 200-way top-5 | 10.0% | 7.8% | 2.5% |
| 2-way | 66.6% | 64.0% | 50% |
| 80-way class top-1 | 6.9% | 4.9% | 1.25% |
| Training-trial top-1 | 44.7% | 92.0% | 0.5% |

ARISE's small lead (2-way p = 0.004) is partly because its checkpoints were selected on the held-out set.

*Source: Phase 16 · Li et al., NeurIPS 2024, official MIT code, same split, official recipe*

**Notes:** I vendored the official ATM-S model with three marked shape changes for EEG-ImageNet (62 channels, 126 samples, 512-d CLIP) and trained it with its official recipe on s5's exact training split. ATM-S overfits heavily (92% on training trials). Their generation stage was not compared: it needs ViT-H/14 embeddings and remains future work.

---

## 12 · Finding 6 · What the encoder reads — Retrieval depends on visual cortex, not artifacts

Channel-group occlusion, held-out 2-way retrieval (baseline ≈ 67%), vs. the same number of random channels:

| Channels occluded | Drop | Random, same count | p |
|---|---|---|---|
| Occipital (12) | **−4.5 pts** | −1.7 | < 1e-4 |
| Parietal (9) | **−3.0 pts** | −1.3 | 2e-4 |
| Frontal (14) | −1.2 pts | −2.1 | less than random |
| Central (21) | −2.2 pts | −3.3 | less than random |

Right posterior matters slightly more than left (13/16 subjects, p = 0.013).

*Source: Phase 22 · s22_rq3_patch_attribution.py · channel order verified (distance vs. correlation r = −0.90)*

**Notes:** EEG-ImageNet ships without channel names; I verified the assumed SEED-IV order from the data itself — physically close electrodes have the most correlated signals (r = −0.90 against ~0 for random orders). With that, occlusion shows the encoder relies on occipital and parietal channels, as expected for visual decoding, and not on frontal eye or muscle artifacts. The right-side bias is a single analysis, so I treat it as a hypothesis.

---

## 13 · RQ1 · SEED-IV — Temporal context helps emotion decoding, robustly

![LOSO window accuracy and valence trajectories](figures/f4_rq1_temporal.png)

5 seeds: Transformer 61.2% vs. causal smoothing 57.5% per window (+3.7, p = 0.005; every seed, 14/15 subjects) and +4.8 per clip (p = 0.015).

*Source: Phases 15, 20 · 15-fold leave-one-subject-out, 2 s windows, 32 s causal context*

**Notes:** RQ1 moved to SEED-IV because the EEG-ImageNet labels are not stimulus-driven. Here the controls pass: permuted labels give κ ≈ 0, real labels 0.25 to 0.40, and valence trajectories correlate across subjects. With five seeds the Transformer beats same-context smoothing in every seed, and the gain now holds at clip level too. Plain smoothing raises window accuracy but lowers clip accuracy, so the Transformer's gain is not just averaging.

---

## 14 · RQ1 · ΔE(t) — Emotion change is detectable at a known cut, slowly

![Splice test: AUC of net ΔE after the cut, and switch to the new label](figures/f5_rq1_splice_delta_e.png)

Consecutive clips spliced together: 660 cuts where the emotion label changes, 375 where it doesn't. Only the Transformer's ΔE separates them beyond both floors: AUC 0.626 at 32 s (14/15 subjects; vs. shuffled-label model +0.10, p = 0.003; raw EEG features 0.486).

*Source: Phase 20 · s20_rq1_seeds_splice.py*

**Notes:** ΔE had no ground truth because labels are constant within a clip, so I created known change points by joining the end of one clip to the start of the next. Every join has a film cut; only some have an emotion change. Raw EEG change does not separate them, so the signal comes from the learned emotion space. The limits: detection takes about 20–30 s, the predicted state switches in only about half the cuts, and this says nothing yet about natural changes within a clip.

---

## 15 · RQ2 · Persistence and overlap — Clip labels can't answer it

| Measure | Finding |
|---|---|
| How long a state lasts | 5 s to 55 s depending only on how much the decoder smooths |
| Timing of state changes | Shared across subjects, but a shuffled-label model shows it most strongly: film-driven EEG, not emotion |
| Shared uncertain moments | Above the floor for smoothed (p = 0.007): the one candidate signal |

RQ2 needs continuous valence/arousal ratings over time, not one label per clip.

*Source: Phase 21 · s21_rq2_persistence.py*

**Notes:** Every persistence measure reflects the decoder: smoothing makes states last by construction. Change timing does replicate across subjects, but the label-shuffled control replicates it best, so it reflects the film's effect on the EEG rather than emotion. This is a design result: RQ2 needs a dataset with continuous affect annotation.

---

## 16 · RQ3 seed — EEG moves image maps toward the right class, but not yet "where"

CLIP 7×7 patch maps scored against the EEG prediction: correlation with the class-name map 0.185 vs. 0.104 for EEG from a different class (p = 2e-4, 14/16 subjects); ceiling (the image's own embedding) 0.82.

This shows the EEG's *semantic* content lands on the class-relevant patches, not that the EEG carries spatial information. The location test (ILSVRC bounding boxes, object position from EEG) is next.

*Source: Phase 22 · 1,403 held-out trials with stimulus images*

**Notes:** Maps are linear in the query vector, so any query that decodes the class will move the map toward where that class is. The real spatial question — does the EEG know where the object is — needs human-drawn boxes, and is set up to run as soon as the box file is fetched.

---

## 17 · Summary — What holds and what doesn't

| Claim | Verdict | Evidence |
|---|---|---|
| Emotion preserved above baseline | **Not measurable** | κ ≈ 0 everywhere; noise matches 52.5% |
| EEG identifies the viewed image | Holds, weakly | held-out top-1 2.7% (not 41%) |
| Reconstructions reflect the stimulus | Holds, weakly | CLIP 2-way 58.6%, LPIPS 54% |
| Refinement improves alignment | **Does not hold** | below a constant predictor |
| Competitive with prior work | Holds | on par with reproduced ATM-S |
| Encoder reads visual cortex | Holds | occipital/parietal occlusion ≫ random |
| RQ1: temporal context helps | Holds | +3.7 window / +4.8 clip, 5 seeds |
| RQ1: ΔE detects emotion change | Partly | AUC 0.63 at known cuts, slow |
| RQ2: persistence / overlap | Not answerable yet | needs continuous ratings |

*Source: docs/MASTER_EXPERIMENT_TABLE.md*

**Notes:** The content side works but is weak and is now reported honestly. The affect side cannot be evaluated with the current instruments, which is itself the main finding and motivates the redesigned evaluation. The temporal track (RQ1) is the strongest new result.

---

## 18 · Next — Replace the affect instrument, then extend RQ1–RQ3

1. **Valid affect ground truth** — affectively rated stimuli (OASIS / NAPS / IAPS) and human ratings of reconstructions
2. **RQ1–RQ2 with continuous ratings** — a dataset with time-continuous valence/arousal, to validate ΔE within a clip and answer persistence/overlap
3. **RQ3–RQ4** — the bounding-box location test, then time-resolved attribution (which EEG time segments drive which regions)

Timeline: [Timeline]

**Notes:** The first item is a prerequisite for any affect claim: both labelers failed, so the dissertation needs stimuli with human affect ratings and a human evaluation of reconstructions. RQ1 continues on SEED-IV in parallel. The ATM-S generation stage comparison is also open.
