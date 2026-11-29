# Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG

**Mid-Dissertation Report (Dissertation I) — DRAFT**

Om Vishesh · Reg. No. 22190503038 · Integrated B.Tech–M.Tech CSE (ML & DS), Batch 2022–27
Guide: Dr. Kanojia Sindhuben Babulal, Assistant Professor
Department of Computer Science and Engineering, Central University of Jharkhand · [Month Year]

> **Notes on this draft**
> - Structure follows `docs/MID_DISSERTATION_REPORT_OUTLINE.md`; the chapters match the pre-presentation slides.
> - `[TO FILL]` marks items only you can supply.
> - `[PENDING]` marks numbers from runs still in progress.
> - Each chapter is written to be pasted into the university template (LaTeX or Word).
> - Figure files are in `docs/figures/`. Synopsis Figures 1 and 2 come from the synopsis PDF.

---

## Front matter (templates)

**Certificate.** This is to certify that the report entitled "Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG", submitted by Om Vishesh (Reg. No. 22190503038) as the mid-term report of Dissertation I in the Integrated B.Tech–M.Tech programme in Computer Science and Engineering (Machine Learning and Data Science), is a record of work carried out under my supervision. [Guide signature, date]

**Declaration.** I declare that this report is my own work, that sources are acknowledged, and that it has not been submitted elsewhere for any degree. [Signature, date]

**Acknowledgements.** [TO FILL: guide, department, IIT Gandhinagar (Engineering Project-II host), dataset providers (SEED-IV, BCMI Lab, SJTU; EEG-ImageNet authors), family and peers.]

**Abbreviations.**

| Abbreviation | Meaning |
|---|---|
| AUC | Area under the ROC curve |
| ATM | Adaptive Thinking Mapper (Li et al., 2024) |
| CLIP | Contrastive Language–Image Pre-training |
| DE | Differential entropy |
| EEG | Electroencephalography |
| FID | Fréchet Inception Distance |
| ISC | Inter-subject correlation |
| κ | Cohen's kappa |
| LOSO | Leave-one-subject-out |
| LPIPS | Learned Perceptual Image Patch Similarity |
| RQ | Research question |
| SD | Stable Diffusion |

---

## Abstract

Electroencephalography (EEG) records brain activity non-invasively and with millisecond resolution. Recent systems can therefore decode the semantic content of a viewed image from EEG and render it with a diffusion model. These systems treat each EEG recording as a single static vector. They also do not ask whether the viewer's emotional state is carried into the reconstruction.

ARISE, developed in Engineering Project-II, combined an EEG-to-CLIP encoder and IP-Adapter generation with an emotion-agreement evaluation. This dissertation extends ARISE in time and space. It asks four questions:
- when an emotional state changes (RQ1);
- how long emotional states persist and overlap (RQ2);
- which EEG signals relate to which image regions (RQ3);
- which EEG time segments relate to which regions (RQ4).

The first half of the work re-validated ARISE with chance-corrected metrics, noise floors, true-image ceilings and held-out evaluation.
- **Content decoding is real but weak:**
  - held-out 200-way retrieval is 2.7% top-1 (chance 0.5%) and 66.6% 2-way;
  - reconstructions reach 58.6% CLIP 2-way identification (ceiling 98%);
  - performance is on par with a reproduced external baseline (ATM-S).
- **Three earlier claims do not hold:**
  - the emotion-agreement metric is at chance (κ ≈ 0), and random noise reproduces the 52.5% headline;
  - the 41% retrieval figure came from training-trial leakage;
  - the refinement network's cosine gain reflects collapse toward the mean embedding.

On the new questions, the preliminary results are:
- **RQ1:** on SEED-IV, a causal temporal Transformer beats same-context smoothing (61.2% vs. 57.5% window accuracy, p = 0.005, five seeds). Its change signal ΔE(t) detects known emotion changes beyond control models (AUC 0.63), though only after 20–30 s.
- **RQ2:** cannot be answered from clip-level labels.
- **RQ3/RQ4:** occlusion shows the image encoder relies on occipital and parietal channels at 96–384 ms after onset, peaking at 144–192 ms, which matches the visual evoked response.

The remaining work adds validated affect ground truth, continuous-rating data, an object-location test, and integration with the reconstruction pipeline.

**Keywords:** EEG, brain decoding, image reconstruction, affective computing, temporal modelling, attribution, evaluation methodology.

---

## Chapter 1 · Introduction

### 1.1 Background

EEG measures the electrical activity of cortical populations through scalp electrodes.
- **Strengths:**
  - much cheaper and more portable than fMRI;
  - samples at hundreds to thousands of hertz, so it can follow perceptual processing as it unfolds.
- **Weaknesses:**
  - a low signal-to-noise ratio;
  - poor spatial resolution;
  - strong variation between subjects and sessions.

Decoding visual content from EEG is therefore hard, and it has also been prone to experimental confounds (Section 2.6).

Two developments have changed what EEG decoding can attempt:
- **Contrastive vision–language models** such as CLIP supply an image representation that a brain encoder can be aligned with. Decoding becomes embedding regression instead of fixed-class classification.
- **Diffusion models** such as Stable Diffusion, conditioned through adapters like IP-Adapter, turn such an embedding into an image.

DreamDiffusion [1] and the ATM framework of Li et al. [2] showed this route can work. Separately, affective-computing datasets such as DEAP [3], SEED [4] and SEED-IV [5] showed that EEG carries information about emotional state.

### 1.2 Motivation

Visual reconstruction and emotion recognition have developed separately. A reconstruction that gets the object right but loses the emotional tone of the experience is incomplete for applications such as affective brain–computer interfaces or memory and imagery research.

Existing reconstruction systems also compress each EEG observation into one vector, so they discard exactly what EEG is good at: time.
- Emotional responses rise, persist, overlap and fade.
- Visual processing proceeds through stages, each tens of milliseconds long.

A framework that resolves the EEG–image relationship in time and in image space would be more informative and more interpretable.

### 1.3 Prior work: ARISE

ARISE (Affective Reconstruction of Images from Scalp EEG), developed in Engineering Project-II [7], mapped 62-channel EEG into CLIP ViT-B/32 space and generated images with Stable Diffusion 1.5 through IP-Adapter. It also compared the brain's decoded emotion with the emotion of the generated image. ARISE reported:
- 52.5% emotion accuracy against a 42% baseline;
- an embedding-cosine improvement from 0.142 to 0.675;
- 41.1% best-subject retrieval top-1.

The work was submitted to SIGGRAPH Asia 2026 and was not accepted. The reviewers asked for significance tests, standard reconstruction metrics and a reproduced external baseline. Chapter 3 re-examines each reported number.

### 1.4 Problem statement

To develop and evaluate, with controls that a noise input cannot pass, a framework that relates EEG to images across **time, emotion, EEG channels and image regions**, extending ARISE beyond a single static EEG representation.

### 1.5 Contributions so far

1. **A re-validation protocol for ARISE.** Every number is reported next to chance (Cohen's κ), a pure-noise floor and a true-image ceiling, measured on held-out trials, with Wilcoxon tests over 16 subjects. It identified three invalid claims and confirmed a weak but real content signal (Chapter 3).
2. **A reproduced external baseline.** The official ATM-S encoder, trained on the same split; ARISE is on par with it.
3. **RQ1:**
   - a causal temporal Transformer that improves emotion decoding over same-context smoothing, robust across five seeds and 15 held-out subjects;
   - a splice test that gives ΔE(t) known ground truth.
4. **RQ2:** a negative design result. Persistence measures from clip-labelled data are set by the decoder, so continuous ratings are required.
5. **RQ3/RQ4 groundwork:**
   - verification of the EEG-ImageNet channel order from the data;
   - channel-group and time-bin occlusion, showing the encoder reads the visual evoked response;
   - a check of the block-design confound.

### 1.6 Organisation of the report

- Chapter 2 reviews related work.
- Chapter 3 describes ARISE and its re-validation.
- Chapter 4 formulates the research gap, questions and objectives.
- Chapter 5 presents the methodology.
- Chapter 6 gives the experimental setup and evaluation strategy.
- Chapter 7 reports preliminary results.
- Chapter 8 gives the work plan, and Chapter 9 concludes.

---

## Chapter 2 · Literature Review

> **Source:** the full literature review already exists as LaTeX in `docs/literature_review/literature_review.tex`, with `references.bib`: 15 core papers plus 16 supporting references, a summary table and a gap analysis.
>
> **Before you paste it in:**
> 1. Change `\section`/`\subsection` to `\chapter`/`\section`.
> 2. Rename its research questions. It uses the *paper's* questions (semantic / affective / methodological), so call them "evaluation questions" there. In this report, RQ1–RQ4 are the dissertation's questions.
> 3. Add Section 2.5 (attribution) below. That literature isn't in the current file.

The chapter is organised as follows.

**2.1 EEG-based visual decoding and reconstruction.**
- From early EEG classification to CLIP-aligned encoders:
  - DreamDiffusion [1]: masked-signal pre-training, CLIP supervision, SD generation.
  - ATM [2]: channel-wise Transformer + temporal-spatial convolution, InfoNCE alignment, two-stage guided diffusion.
- Later systems requested by the reviewers: BrainDecoder, Perceptogram, UMind, EmoMind.
- Common practice: report 2-way and 200-way retrieval and CLIP/LPIPS/FID-type metrics.

**2.2 EEG emotion recognition.**
- DEAP [3], SEED [4], SEED-IV [5]; differential-entropy (DE) features.
- Subject-independent (LOSO) evaluation.
- Temporal models for emotion (recurrent and Transformer models over windows).
- Weak transfer across datasets and paradigms. This is relevant because ARISE's emotion classifier was trained on film-watching EEG and applied to image-viewing EEG.

**2.3 Affect in images.**
- Affective image datasets with human ratings (e.g. IAPS, OASIS, NAPS).
- Zero-shot CLIP emotion classification and its limits.
- Human valence norms (Warriner et al.), used here as a validity check.

**2.4 Conditioning diffusion models.** Stable Diffusion; IP-Adapter [6] (decoupled cross-attention for image prompts); the effect of CLIP-vector conditioning on layout and colour.

**2.5 Attribution and spatial correspondence (to add).**
- Occlusion and perturbation analysis.
- Attention maps as attribution, and their caveats.
- MaskCLIP-style dense CLIP patch features.
- Pointing-game and box-overlap evaluation of saliency maps.
- EEG time-resolved decoding (temporal generalisation, the P1/N1/P2 latencies of the visual evoked response).

**2.6 Datasets, confounds and evaluation.**
- The block-design critique of Spampinato-style EEG datasets (Li et al., TPAMI 2021): when every class is shown in one block, slow signals specific to that block can be decoded as "class".
- Chance-corrected agreement (Cohen's κ).
- Train/test leakage in retrieval evaluation.

**2.7 Summary table and gap.**
- Columns: method, dataset, task, temporal?, spatial?, affective?, controls reported?. Already in the LaTeX file.
- No prior system models time × emotion × channels × image regions together, and few report noise floors or chance-corrected affect metrics.

---

## Chapter 3 · The ARISE Framework and Its Re-validation

This chapter documents Phase I of the work plan: reproducing the existing ARISE baseline. The reproduction became a systematic re-validation, and it changed what the dissertation can build on.

### 3.1 Architecture

ARISE is a sequence of stage scripts. Figure 3.1 is synopsis Figure 1.

| Stage | Role | Description |
|---|---|---|
| s1 | Emotion classifier | CNN on SEED-IV DE features; 4 classes mapped to 3 (happy → positive; neutral; sad, fear → negative) |
| s2 | Brain emotion | s1 applied to every EEG-ImageNet trial |
| s3 | Image emotion | Zero-shot CLIP labels each stimulus positive / neutral / negative |
| s4 | Baseline | Agreement of s2 and s3 labels, 42.0% |
| s5 | EEG encoder | Per-subject ATM-style encoder, described below |
| s5e | Refinement network | Residual MLP correcting the s5 embedding |
| s7d / s7e | Generation | SD 1.5 via weighted text prompt (V2a) or IP-Adapter (V2b) |
| s8–s10 | Evaluation | Emotion agreement, class accuracy, retrieval; all 16 subjects |

**The s5 encoder:**
- **Input:** 62 channels × 125 samples, i.e. 0–500 ms after image onset, decimated from 1000 Hz to 250 Hz, baseline-corrected on the first ~48 ms, z-scored per channel.
- **Architecture:** a one-layer Transformer across time, an EEGNet-style temporal–spatial convolution, and a projection to 512 dimensions.
- **Training:** symmetric InfoNCE with a learnable temperature against CLIP ViT-B/32 image embeddings; AdamW (learning rate 3 × 10⁻⁴), 40 epochs, 10% of each subject's trials held out.

By design, the raw s5 encoder is used for retrieval and the refined s5e embedding for generation.

**Figure 3.1:** synopsis Figure 1, "Existing ARISE EEG-to-image reconstruction framework".

### 3.2 Datasets

| Dataset | Subjects | Channels | Content | Labels | Use |
|---|---|---|---|---|---|
| SEED-IV [5] | 15 | 62 | 3 sessions × 24 film clips (1,080 trials) | Clip-level: happy / sad / fear / neutral | Emotion classifier (s1); RQ1–RQ2 |
| EEG-ImageNet | 16 | 62 | 63,850 trials; 3,504 images from 80 ImageNet classes; 1000 Hz | Image identity and class | Encoder, generation, RQ3–RQ4 |

EEG-ImageNet ships without channel names. We assumed the SEED-IV 62-channel order and verified it from the data (Section 5.4).

### 3.3 Results as reported in Project-II

| Claim | Reported value |
|---|---|
| Emotion preserved in reconstructions (Subject 8, IP-Adapter) | 52.5% vs. 42.0% baseline |
| Cross-subject emotion accuracy | 35.9% vs. 33.3% |
| EEG identifies the viewed image | 41.1% top-1 (200-way), 68.5% top-5 |
| Refinement improves alignment | Cosine 0.142 → 0.675 |
| Reconstruction quality | No standard metric reported |

### 3.4 Re-validation protocol

Every number is reported against three references:
1. **Chance**, computed from the actual label distributions (for agreement, Cohen's κ, where 0 = chance).
2. **A floor:** the same pipeline driven by pure Gaussian noise, or a model trained on permuted labels.
3. **A ceiling:** the same pipeline driven by the true stimulus (its CLIP embedding or the image itself).

In addition:
- Only trials the model never trained on are scored.
- Results are given per subject (16) with Wilcoxon signed-rank tests.
- Checkpoint selection on test data is flagged where it occurred.

A number that noise can match is not evidence. A metric whose ceiling is at chance cannot measure anything.

### 3.5 Findings

**(a) The emotion-agreement metric has no signal.** (Figure 3.2: `docs/figures/f1_kappa_emotion_vs_rq1.png`.)

| Measurement | Accuracy | Chance-expected | κ |
|---|---|---|---|
| s4 baseline, 55,925 trials | 41.97% | 41.94% | 0.0004 |
| V2b reconstructions, all 16 subjects | 35.2% | 35.4% | −0.004 |
| Subject 8 headline | 52.5% (p = 0.20 vs. 42%) | — | — |
| Subject 8, pure-noise conditioning | **52.5%** | — | — |
| Subject 8, true stimulus embedding (ceiling) | — | — | −0.06 |

- The 42% baseline is exactly what the two label distributions produce by chance.
- The headline 52.5% is reproduced by noise.
- Even perfect decoding (the true stimulus embedding) is at chance, so no improvement to the encoder could ever show up in this metric.

**(b) Why: neither emotion labeller is valid on EEG-ImageNet.**
- **Brain labels (s2):** all 16 subjects viewed the same images, so a stimulus-driven label should replicate across subjects. It does not: split-half r = −0.018, Fleiss κ = −0.004. The labels track subject and session drift. The SEED-IV classifier reaches 68% LOSO on SEED-IV itself but does not transfer from film-watching to image-viewing.
- **Image labels (s3):** zero-shot CLIP valence does not correlate with human valence norms (Warriner et al., 69 classes; ρ = −0.05, p = 0.67). For example, "missile", "revolver" and "shark" receive 0–6% Negative.

Fixing one side would not help. Emotion preservation needs a new brain-side measure and a new image-side measure (Chapter 8).

**(c) Content fidelity is weak but real.** (Figure 3.3: `docs/figures/f2_content_fidelity_controls.png`.)

| Metric (V2b reconstructions, 16 subjects × 40) | ARISE | Noise floor | True-image ceiling |
|---|---|---|---|
| CLIP 2-way identification | **58.6% ± 3.5%** (16/16 subjects > 50%, p = 7 × 10⁻⁸) | 51.9% | 98.4% |
| LPIPS 2-way identification | **54.0% ± 3.3%** (p = 2 × 10⁻⁴) | 50.4% | 77.3% |
| Pixel correlation | −0.003 (n.s.) | 0 | — |
| FID (570 images) | 149.3 | — | real-vs-real at the same n: 60.1 |

Conditioning on the true class already reaches about 95% CLIP 2-way. The bottleneck is therefore decoding content from EEG, not the generator. The pixel-level null is expected: IP-Adapter conditions on a global CLIP vector with no layout information.

**(d) The 41% retrieval figure was training-set leakage.** (Figure 3.4: `docs/figures/f3_retrieval_heldout_vs_train.png`.) The s9 evaluation drew its 400 test trials from all trials, about 90% of which the encoder had trained on. We rebuilt s5's exact split and verified it for 16/16 subjects.

| Held-out retrieval | Value | Chance |
|---|---|---|
| 200-way top-1 | 2.7% | 0.5% |
| 200-way top-5 | 10.0% | 2.5% |
| 2-way | 66.6% | 50% |

All are above chance (p ≤ 8 × 10⁻⁴). On training trials the same encoder scores 44.7% top-1.

**(e) The refinement network's gain is collapse.** On trials held out from both the encoder and the refiner:
- refined cosine to target is 0.673, but a constant predictor that outputs the mean embedding for every trial scores 0.714;
- refined predictions are nearly identical to each other (mean pairwise cosine 0.73, vs. 0.02 for the raw encoder);
- refinement lowers held-out 2-way retrieval from 66.0% to 60.7% (p = 10⁻⁴).

The design rule (raw encoder for retrieval) stands, but the cosine improvement should not be cited.

**(f) A reproduced external baseline.** We vendored the official ATM-S model [2], with three marked shape changes (62 channels, 126 samples, 512-d output), and trained it with its official recipe on s5's training split.

| Held-out, mean of 16 subjects | ARISE s5 | ATM-S | Chance |
|---|---|---|---|
| 200-way top-1 | 2.7% | 1.9% | 0.5% |
| 200-way top-5 | 10.0% | 7.8% | 2.5% |
| 2-way | 66.6% | 64.0% | 50% |
| 80-way class top-1 | 6.9% | 4.9% | 1.25% |
| Training-trial top-1 | 44.7% | 92.0% | 0.5% |

- ARISE is on par with ATM-S. Its small lead (2-way p = 0.004) is partly explained by checkpoint selection on the held-out set.
- ATM-S's generation stage was not compared, because it requires ViT-H/14 embeddings of the stimulus pixels.

**(g) Block-design check.** EEG-ImageNet shows each class as one block of 50 consecutive images; 98% of consecutive trials share a class. A random-trial split therefore places test trials in the same blocks as training trials, so a decoder could exploit slow block-specific signals (Li et al., TPAMI 2021).

We retrained the encoder under two splits of equal test size (5 folds per subject, a fixed 40 epochs, no checkpoint selection):
- **random:** random trials held out, as in s5;
- **block:** 16 whole classes held out, which makes the task zero-shot.

| 16 subjects × 5 folds | Random split | Block split (zero-shot) |
|---|---|---|
| 2-way, different-class pairs | 64.0% ± 3.6 | **56.7% ± 3.6** (16/16 > 50%, p = 3e-5) |
| 2-way, same-class pairs | 53.7% ± 1.6 | 53.4% ± 1.5 (16/16 > 50%, p = 4e-4) |
| Class top-1 | 4.6% (80-way; chance 1.25%) | 8.9% (16-way; chance 6.2%; 15/16, p = 5e-4) |

- Between-class 2-way falls by 7.3 points when blocks are held out (lower in 16/16 subjects, p = 4e-4). About half of the margin over chance (14 → 6.7 points) is block-related or class-specific; the two can't be separated, because holding out blocks also holds out classes.
- What remains generalises to unseen blocks and unseen classes in every subject.
- Image-specific decoding within a block (same-class pairs) is unchanged by the split (53.7% vs. 53.4%, p = 0.12), so it doesn't depend on shared blocks.
- The random-split numbers in this chapter are upper bounds on block-free decoding.

**Implication:** future EEG-ImageNet results will report both splits.

### 3.6 Summary: what holds and what doesn't

| Claim | Verdict | Evidence |
|---|---|---|
| Emotion preserved above baseline | **Not measurable** | κ ≈ 0 everywhere; noise matches 52.5% |
| EEG identifies the viewed image | Holds, weakly | Held-out top-1 2.7% (not 41%); 2-way 66.6% |
| Reconstructions reflect the stimulus | Holds, weakly | CLIP 2-way 58.6%, LPIPS 54% |
| Refinement improves alignment | **Does not hold** | Below a constant predictor; hurts retrieval |
| Competitive with prior work | Holds | On par with reproduced ATM-S |
| Content decoding survives held-out blocks | Holds, reduced | Block split 56.7% vs. random 64.0% (16/16 above chance) |

**Consequences for the dissertation:**
- **Affect questions need validated ground truth.** This is why RQ1–RQ2 are studied on SEED-IV, whose clip labels pass controls (Chapter 7).
- **Every new result carries a floor and a ceiling.**

---

## Chapter 4 · Problem Formulation

### 4.1 Research gap

Existing EEG-to-image systems judge only whether a reconstruction matches the stimulus semantically, and they treat each EEG observation as one static representation. They do not determine:
- when an emotional state changes;
- how long states persist or coexist;
- which EEG channels relate to which image regions;
- which time segments drive those relations.

Chapter 3 adds a second gap. Affective claims in this area have been made with instruments that a noise input can pass, so a framework is needed whose temporal, spatial and affective outputs are each tested against chance, a floor and a ceiling.

**Gap statement:** there is no unified, properly controlled framework relating EEG to images across time × emotion × EEG channels × image regions.

### 4.2 Research questions

**RQ1 — When does an emotional state change?** Continuous EEG is divided into short windows, and a temporal Transformer produces an emotion representation E(t) for each window. Candidate transitions are marked by

  ΔE(t) = ‖E(t) − E(t−1)‖.

**RQ2 — How long do emotional states persist and overlap?** With a probabilistic emotion output P(Eᵢ, t):
- the persistence of state i is the duration over which it dominates;
- states i and j overlap when P(Eᵢ, t) > θ and P(Eⱼ, t) > θ.

**RQ3 — Which EEG signals contribute to which image regions?** The stimulus is represented by patch embeddings {p₁ … p_N}. Cross-attention or attribution between EEG features and patches yields a map over image regions.

**RQ4 — Which EEG time segments contribute to which image regions?** Extends RQ3 in time: a time-resolved relation EEG(t, 62 ch) → ImagePatchⱼ, giving an attribution tensor A ∈ ℝ^(T × 62 × N).

### 4.3 Objectives

- **O1:** A temporal representation of continuous EEG using overlapping windows.
- **O2:** Transformer-based temporal modelling for detecting changes in affective neural representations.
- **O3:** Emotion persistence and overlap through probabilistic / multi-label prediction.
- **O4:** EEG–image spatial correspondence through cross-attention.
- **O5:** Time-resolved EEG-to-image-region attribution.
- **O6:** Integration of the temporal and spatial modules with the ARISE reconstruction pipeline.
- **O7:** Evaluation of temporal emotion modelling, spatial attribution, affective alignment and reconstruction, each against chance, a floor and a ceiling on held-out data.

### 4.4 Hypotheses and falsification criteria

| | Hypothesis | Falsified if |
|---|---|---|
| H1 (RQ1) | Learned temporal context improves emotion decoding beyond simple averaging over the same window | Transformer ≤ causal smoothing with identical context under LOSO |
| H1b (RQ1) | ΔE(t) responds to emotion changes rather than to any change in the input | ΔE does not separate emotion-change from same-emotion transitions, or does not beat a permuted-label model and raw-feature change |
| H2 (RQ2) | Decoded persistence and overlap reflect the stimulus rather than the decoder | Measures vary with the amount of decoder smoothing, or fail to replicate across subjects beyond a permuted-label model |
| H3 (RQ3) | EEG-derived image maps carry information about *where* the object is | Map mass inside the object box ≤ shuffled-EEG control; object location not decodable above chance |
| H4 (RQ4) | Attribution peaks at visual-response latencies over occipito-parietal channels, and differs by image region | Flat over time, or no difference beyond random channel sets |

### 4.5 Scope and assumptions

- RQ3/RQ4 maps describe learned statistical associations. They do not show that an electrode encodes a patch: EEG has low spatial resolution, and scalp signals mix many sources.
- Emotion questions are studied where labels pass validation (SEED-IV now; continuous-rating data next). Image questions are studied on EEG-ImageNet.
- Per-subject encoders are used for EEG-ImageNet. Emotion models are evaluated subject-independently (LOSO).

---

## Chapter 5 · Proposed Methodology

### 5.1 Overall framework

The framework keeps the ARISE embedding and generation backbone. On top of it, it adds temporal, affective and spatial modules, and an evaluation layer (Figure 5.1: synopsis Figure 2). Components are developed and tested independently first, then integrated.

| | ARISE | This dissertation |
|---|---|---|
| EEG representation | One vector per trial | Sequence of ~2 s windows |
| Temporal modelling | None | Causal Transformer over windows |
| Emotion output | One label per trial | P(Eᵢ, t): change, persistence, overlap |
| Spatial reasoning | Global embedding | EEG ↔ patch maps, cross-attention |
| Time × space | — | A ∈ ℝ^(T × 62 × N) |
| Evaluation | Raw accuracy | κ, noise floor, ceiling, held-out and block-aware splits |

### 5.2 Temporal module (O1, O2 → RQ1)

**Features:**
- Raw SEED-IV EEG is cut into non-overlapping 2 s windows.
- Differential entropy is computed in five frequency bands per channel (62 × 5).
- Features are computed directly from raw EEG, so the dataset's pre-smoothed features cannot leak temporal information.
- Features are z-scored per subject-session.

**Models.** All four see the same windows and are evaluated only where a full context is available:

| Model | Description |
|---|---|
| independent | CNN on each window |
| smoothed | Independent probabilities averaged causally over the last 16 windows (32 s) |
| transformer | Same CNN blocks followed by a causal Transformer over the last 16 window embeddings, trained end to end |
| permuted | Independent CNN trained with clip labels shuffled within subject-session (floor) |

**Why the smoothed model matters:** labels are constant within a clip, so window accuracy rewards averaging. Transformer vs. smoothed with the same context is the informative comparison.

**Change signal:** ΔE(t) on the emotion probabilities. Labels are constant within clips, so natural change points have no ground truth. We therefore built a **splice test**:
- the end of one clip is joined to the start of the next;
- this gives known cuts where the label changes and cuts where it stays the same (every cut also contains a film cut);
- the score is the net change D(k) = ‖E(c−1+k) − E(c−1)‖ for k windows after cut c;
- separation is measured by AUC per subject;
- the scores are compared against the permuted model and against change in the raw DE features (no model).

### 5.3 Affective module (O3 → RQ2)

From P(Eᵢ, t) for each clip we compute:
- **dwell time:** mean run length of the most probable state;
- **persistence:** dwell relative to the same sequence with its time order shuffled;
- **transitions per minute;**
- **onset:** time until the clip's label is held for 10 s;
- **normalised entropy;**
- **overlap:** fraction of windows where the second most probable state exceeds θ = 0.3.

**Validity test:** subjects watched the same clips. A stimulus-driven measure should therefore correlate across subjects over time (inter-subject correlation, ISC; leave-one-out; null from circular shifts). It is tested paired against the permuted-label model.

Multi-label and continuous-rating targets will replace clip labels once suitable data is available (Chapter 8).

### 5.4 Spatial module (O4 → RQ3)

**Channel order verification.**
- Inter-electrode distance on the standard 10–05 montage correlates with inter-channel signal correlation at r = −0.90 (random orders ≈ 0).
- A channel's most correlated neighbour is a physical neighbour in 98% of cases.

**Channel-group occlusion.**
- Channels are grouped (frontal 14, central 21, temporal 6, parietal 9, occipital 12, left/right posterior 9 each).
- Each group is set to its mean (0 after z-scoring), and the drop in held-out 2-way retrieval is measured.
- The drop is compared with occluding the same number of random channels (10 random sets).

**Patch maps.**
- Each stimulus is encoded into 7 × 7 CLIP ViT-B/32 patch embeddings, projected MaskCLIP-style (last block's value projection → output projection → post-layer-norm → visual projection) into the shared CLIP space.
- A query vector q gives a map m_q(j) = cos(q, p_j). Queries: the EEG prediction, EEG from a different trial (shuffled), the mean EEG prediction, the class-name text embedding, and the image's own embedding (ceiling).
- Maps are compared after subtracting the mean-query map.
- Alignment is r(Δ_q, Δ_text).

**Planned:**
- An object-location test with ILSVRC bounding boxes: map mass inside the box, the pointing game, and decoding object position from EEG.
- A learned EEG→patch cross-attention head.

### 5.5 Spatio-temporal module (O5 → RQ4)

The 0–500 ms input is divided into 50 ms bins (11 bins). Each bin is occluded across all channels, and then within each channel group. The resulting drops against random-channel controls give a time × channel-group attribution grid.

The planned extension adds the image-region axis: the map or location test is repeated per time bin, giving A ∈ ℝ^(T × 62 × N).

### 5.6 Integration (O6)

The time- and region-aware EEG embeddings are fed to the existing generation path: refinement → IP-Adapter → SD 1.5, and, if feasible, the ATM-S two-stage generator with ViT-H/14 embeddings. The reconstructions are evaluated with the Chapter 3 protocol.

The affect branch is replaced by validated measures:
- stimuli with human affect ratings;
- a human rating study of the reconstructions.

### 5.7 Implementation

| Item | Detail |
|---|---|
| Software | Python 3, PyTorch 2.x, HuggingFace Transformers (CLIP ViT-B/32), diffusers (SD 1.5 + IP-Adapter), MNE, SciPy |
| Hardware | A single shared GPU |
| Encoder training | AdamW, learning rate 3 × 10⁻⁴, weight decay 10⁻⁴, 5-epoch warmup then cosine schedule, batch 512, gradient clipping 1.0, 40 epochs |
| Seeds | Fixed seeds; RQ1 repeated with 5 seeds |

**Reproducibility:** each experiment is a numbered script (s15–s24) with its configuration at the top and its results saved as JSON.

---

## Chapter 6 · Experimental Setup and Evaluation Strategy

### 6.1 Splits

| Data | Split |
|---|---|
| SEED-IV | 15-fold leave-one-subject-out; models are never trained on the test subject |
| EEG-ImageNet | Per-subject; 10% of trials held out (s5's split, rebuilt and verified), never used for checkpoint selection in new experiments |
| EEG-ImageNet, block-aware | Whole classes (= blocks) held out, reported alongside random splits |

### 6.2 Metrics and controls

| Level | Metrics | Controls |
|---|---|---|
| Temporal emotion (RQ1) | LOSO window and clip accuracy, κ; ΔE splice AUC; crossover time | Permuted-label model; raw-feature ΔE; 5 seeds |
| Persistence and overlap (RQ2) | Dwell, persistence, transitions, onset, entropy, overlap; ISC | Permuted model; time-shuffled sequence; circular-shift ISC null |
| Spatial (RQ3) | Occlusion drop; map alignment; box mass, pointing game, location decoding | Same-size random channels; shuffled EEG; image-embedding ceiling |
| Spatio-temporal (RQ4) | Drop per time bin × channel group | Random channels in the same bin |
| Reconstruction | CLIP and LPIPS 2-way, held-out retrieval, PixCorr, FID | Noise conditioning; true-image ceiling; real-vs-real FID |
| Affective alignment | κ against validated affect ratings; human ratings | Chance from the label distributions; noise conditioning |

### 6.3 Statistics

- Wilcoxon signed-rank tests across subjects (16 for EEG-ImageNet, 15 for SEED-IV), paired against the relevant control.
- The number of subjects above chance or above control.
- Mean ± SD over seeds where training is stochastic.
- Permutation tests for ISC.

---

## Chapter 7 · Preliminary Results and Discussion

### 7.1 RQ1: temporal context improves emotion decoding

**Figure 7.1:** `docs/figures/f4_rq1_temporal.png`.

| Model (5 seeds, 15-fold LOSO) | Window accuracy | Clip accuracy |
|---|---|---|
| Permuted (floor) | 33.6% | 34.9% |
| Independent | 51.6% | 61.8% |
| Causal smoothing (32 s) | 57.5% | 60.0% |
| **Causal Transformer (32 s)** | **61.2% ± 0.3** | **64.7%** |
| Transformer, 5-seed ensemble | 62.3% | 66.9% |

**Transformer vs. smoothing:**
- window accuracy +3.7 points (p = 0.005; better in 14/15 subjects and in all 5 seeds);
- clip accuracy +4.8 points (p = 0.015, 13/15 subjects).

Plain smoothing raises window accuracy but lowers clip accuracy relative to the independent model (−1.8, p = 0.011). The Transformer's gain is therefore not just averaging.

**Controls pass:**
- the permuted model is at chance (κ ≈ 0);
- the decoded valence trajectories correlate across subjects watching the same clip (ISC +0.155 for the Transformer vs. +0.005 for the permuted model).

### 7.2 RQ1: ΔE(t) detects known emotion changes, slowly

**Figure 7.2:** `docs/figures/f5_rq1_splice_delta_e.png`.

The splice test produced 660 cuts where the emotion label changes and 375 where it doesn't.

| Model | AUC of net ΔE, 32 s after the cut |
|---|---|
| Raw DE features (no model) | 0.486 |
| Permuted | 0.525 |
| Independent | 0.541 |
| Smoothed | 0.577 (vs. permuted p = 0.12) |
| **Transformer** | **0.626** (14/15 subjects; vs. permuted +0.10, p = 0.003; vs. raw p = 2 × 10⁻⁴) |

- Raw-feature change does not separate the two kinds of cut, so the signal comes from the learned emotion space and not from the film cut itself.
- For the Transformer, the share of cuts where the predicted state matches the new label rises from 0.23 before the cut to 0.53 after 32 s.
- The crossover takes about 11 windows (~22 s).

**Reading:** H1b is partly supported. ΔE responds to emotion changes beyond both floors, but with a 20–30 s delay, the predicted state switches in only about half the cuts, and natural changes within a clip remain unvalidated.

### 7.3 RQ2: persistence and overlap cannot be answered from clip labels

| Model | Mean dwell | Persistence ratio |
|---|---|---|
| Permuted | 4.8 s | 1.15 |
| Independent | 7.5 s | 1.22 |
| Transformer | 44.7 s | 3.37 |
| Smoothed | 54.6 s | 4.15 |

- **Persistence:** dwell time ranges from 5 s to 55 s depending only on how much the decoder smooths. Persistence is a property of the model, not of the viewer.
- **Transitions:** the timing of state changes replicates across subjects, but most strongly for the permuted model (ISC +0.083). It reflects the film's effect on EEG, not emotion.
- **Overlap:** the one candidate signal is shared uncertainty. Entropy ISC for the smoothed model exceeds the permuted model (+0.081 vs. +0.006 floor; paired p = 0.007); not significant for the Transformer.
- **Onset:** the Transformer reaches the clip's label after 15.5 s on average, and never in 18% of clips.

**Reading:** H2 is falsified with the current data. This is a design result: RQ2 requires continuous valence/arousal annotation over time.

### 7.4 RQ3: the encoder reads visual cortex; EEG shifts image maps toward the class

**Channel-group occlusion** (held-out 2-way, baseline ≈ 67%):

| Channels occluded | Drop | Random channels, same count | p |
|---|---|---|---|
| Occipital (12) | **4.5 pts** | 1.7 | < 10⁻⁴ |
| Parietal (9) | **3.0 pts** | 1.3 | 2 × 10⁻⁴ |
| Frontal (14) | 1.2 pts | 2.1 | (less than random) |
| Central (21) | 2.2 pts | 3.3 | (less than random) |

- Right posterior channels cost 1.2 points more than left (13/16 subjects, p = 0.013). This is a single analysis, treated as a hypothesis.
- The encoder relies on visual cortex rather than on frontal eye or muscle artefacts.

**Patch maps:**
- 1,403 held-out trials with stimulus images on disk (848 of 3,504 images).
- Instrument checks pass:
  - patch-pooled global embeddings match the cached CLIP embeddings (cosine 0.997);
  - an image matches its own class-name text better than a random class name (0.351 vs. 0.231).
- Alignment of the EEG map with the class-name map: 0.185, vs. 0.104 for EEG from another trial (p = 2 × 10⁻⁴, 14/16 subjects); ceiling 0.822.

**Reading:** EEG moves the map toward the class-relevant patches. Because maps are linear in the query, any query that decodes the class does this. The result therefore shows semantic content landing on the right patches, not that EEG carries spatial information. The object-location test (H3) is next.

### 7.5 RQ4: decoding uses the visual evoked response

Occluding single 50 ms bins (all channels):
- The drop in held-out 2-way is significant from 96 ms to 384 ms.
- It peaks at **144–192 ms** (1.9 points), the latency range of the N1/P2 visual components.
- By channel group, occipital channels show the largest excess over random channels (+0.58 points, p = 10⁻⁴), followed by parietal (+0.36).
- A small effect in the 0–48 ms bin (+0.55, p = 4 × 10⁻⁴) is earlier than visual signals reach cortex. It is consistent with residual activity from the previous image in a block of same-class images (Section 3.5g). That bin is also the baseline window used in preprocessing.

**Reading:** H4's latency and channel predictions hold. The region axis is still to come.

### 7.6 Discussion and threats to validity

- **Content vs. emotion.** The content pathway is real but weak. The emotion pathway cannot yet be assessed on EEG-ImageNet, which is why emotion dynamics are developed on SEED-IV and the affect instrument is being replaced.
- **Label granularity.** SEED-IV labels are per clip. This limits RQ1's within-clip validation and makes RQ2 unanswerable without continuous ratings.
- **Block design.** Part of EEG-ImageNet decoding is block-related. Results are now reported under block-aware splits as well.
- **Sample size and stimuli.** 848 of 3,504 stimulus images are available locally; the remainder and the ILSVRC bounding boxes are needed for the location test.
- **Selection bias.** The original s5 checkpoints were selected on held-out data. New experiments use fixed epochs.

---

## Chapter 8 · Work Plan and Future Work

### 8.1 Status

| Phase | Planned work | Status |
|---|---|---|
| I | Literature review, dataset analysis, reproduction of ARISE | **Done:** re-validated with controls; external baseline reproduced |
| II | Temporal segmentation, window-level representations | **Done:** 2 s DE windows, 32 s causal context |
| III | Temporal emotion: transitions, persistence, overlap | **In progress:** RQ1 holds; RQ2 needs continuous-rating data |
| IV | EEG–image cross-attention, region attribution | **Started:** channel and time attribution, class-level patch maps |
| V | Integration with the reconstruction pipeline | Planned |
| VI | Evaluation, ablations, thesis writing | Planned |

`[TO FILL: timeline / Gantt chart to final submission]`

### 8.2 Next steps

1. **Validated affect ground truth:** an affectively rated image set (e.g. OASIS or NAPS) paired with EEG, or a small human rating study of stimuli and reconstructions.
2. **Continuous-rating data for RQ1/RQ2:** a dataset with time-resolved valence/arousal annotation, to validate ΔE within a clip and to measure persistence and overlap.
3. **RQ3 location test:** ILSVRC bounding boxes (box mass, pointing game, position decoding against a shuffled-EEG control). Also the full stimulus set.
4. **RQ4:** time × region attribution, giving the full A ∈ ℝ^(T × 62 × N).
5. **Integration (O6) and evaluation (O7):** temporal and spatial embeddings into generation; the ATM-S generation stage as an external comparison; the full Chapter 3 protocol.

### 8.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| No paired EEG + affect-rated image dataset | Use a continuous-rating affect dataset for RQ1/RQ2; run a small human rating study for reconstructions |
| Spatial signal in EEG too weak | Report it as a controlled negative result; fall back to class-level and time-level attribution |
| Block confound | Report block-aware splits for all EEG-ImageNet results |
| Compute (shared single GPU) | Fixed small recipes, cached features, CPU-only analyses where possible |

---

## Chapter 9 · Conclusion

This report set out to extend ARISE from a static EEG-to-image system toward one that reasons over time, emotion, EEG channels and image regions. The first half of the work established a sound starting point.
- **Re-validation:** ARISE's content decoding is real but weak, and on par with a reproduced external baseline. Its emotion metric, retrieval figure and refinement gain do not survive controls.
- **RQ1:** learned temporal context improves emotion decoding robustly. The ΔE(t) change signal detects known emotion changes beyond control models, though slowly.
- **RQ2:** cannot be answered from clip-level labels, which defines the data the next phase needs.
- **RQ3/RQ4:** the encoder reads occipito-parietal activity at visual-response latencies, the precondition for region-level attribution.

The second half will add validated affect ground truth, test whether EEG carries object location, build the time × region attribution, and integrate both into reconstruction. Every step will be evaluated against chance, a noise floor and a ceiling.

---

## References

(IEEE style. Merge with `docs/literature_review/references.bib`.)

[1] Y. Bai et al., "DreamDiffusion: Generating High-Quality Images from Brain EEG Signals," 2023.
[2] D. Li et al., "Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion," NeurIPS 2024 (arXiv:2403.07721).
[3] S. Koelstra et al., "DEAP: A Database for Emotion Analysis Using Physiological Signals," IEEE Trans. Affective Computing, vol. 3, no. 1, pp. 18–31, 2012.
[4] L.-C. Shi, Y.-Y. Jiao, B.-L. Lu, "SEED: A Multi-Modal Database for the Study of Affective States," 2013.
[5] W.-L. Zheng, W. Liu, Y. Lu, B.-L. Lu, A. Cichocki, "EmotionMeter: A Multimodal Framework for Recognizing Human Emotions" (SEED-IV), IEEE Trans. Cybernetics, 2019.
[6] H. Ye et al., "IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models," arXiv:2308.06721, 2023.
[7] O. Vishesh, "ARISE: Affective Reconstruction of Images from Scalp EEG," Engineering Project-II, Central University of Jharkhand / IIT Gandhinagar, 2026.
[8] R. Li et al., "The Perils and Pitfalls of Block Design for EEG Classification Experiments," IEEE TPAMI, 2021.
[9] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021.
[10] R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR 2022.
[11] C. Zhou, C. C. Loy, B. Dai, "Extract Free Dense Labels from CLIP" (MaskCLIP), ECCV 2022.
[12] A. B. Warriner, V. Kuperman, M. Brysbaert, "Norms of valence, arousal, and dominance for 13,915 English lemmas," Behavior Research Methods, 2013.
[13] J. Cohen, "A coefficient of agreement for nominal scales," Educational and Psychological Measurement, 1960.
[14] S. Zhu, Z. Ye, Q. Ai, Y. Liu, "EEG-ImageNet: An Electroencephalogram Dataset and Benchmarks with Image Visual Stimuli of Multi-Granularity Labels," arXiv, 2024.

> **Check before submitting:** the synopsis cites SEED-IV as "Exploring the Influence of Personalized Information…" (IEEE TAC). `references.bib` uses the standard SEED-IV paper, EmotionMeter (IEEE Trans. Cybernetics, 2019). Pick one and use it consistently.

---

## Appendices (to assemble)

- **A.** Master experiment table: paste `docs/MASTER_EXPERIMENT_TABLE.md`.
- **B.** Script → result map (s1–s24), with key hyperparameters (config blocks at the top of each script).
- **C.** The 62-channel list, the channel groups, and the channel-order verification (distance vs. correlation, r = −0.90).
- **D.** Per-subject tables: held-out retrieval, occlusion, RQ1 LOSO per subject, the full time × group occlusion grid (`data/rq4_time_occlusion_results.json`).
