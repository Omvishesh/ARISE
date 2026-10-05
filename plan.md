# M.Tech Dissertation Master Plan — ARISE + SIGGRAPH Review Revision

**Working title:**  
**Spatio-Temporal and Affective Reconstruction of Images from Scalp EEG**

**Base project:** ARISE — *Affective Reconstruction of Images from Scalp EEG*

**Purpose of this document:** consolidate the ARISE project, the four M.Tech research questions, the dissertation synopsis plan, the SIGGRAPH Asia review feedback, and a practical step-by-step research roadmap.

---

## 1. Executive Summary

The M.Tech dissertation should **not start as a completely new project**. The strongest route is:

> **ARISE becomes the baseline → repair/strengthen its experimental validity → build the temporal affective model → add EEG-to-image-region mapping → integrate time and region → evaluate the full spatio-temporal system.**

The SIGGRAPH reviews consistently identified the same central problem: the ARISE idea is interesting and the pipeline is understandable, but the current evidence is not strong enough to support the affective claims. The reviewers were particularly concerned about the small affective evaluation, the use of automatic/weak emotion labels, the lack of human evaluation, missing comparisons to strong EEG-to-image baselines, missing ablations/controls, insufficient reproducibility details, numerical inconsistencies, and limited technical novelty.

Therefore, the dissertation should have two tracks:

1. **ARISE Repair Track:** make the existing system experimentally defensible.
2. **M.Tech Novelty Track:** extend the repaired baseline into temporal, affective, spatial, and spatio-temporal reasoning.

Do **not** make the dissertation depend on all four research questions succeeding. Build the work incrementally so that each research question produces a valid result even if the final integrated system is not perfect.

---

# 2. What ARISE Already Does

The existing ARISE system has two main goals:

- reconstruct visual information from EEG;
- preserve the affective information associated with the viewed stimulus.

The current architecture is approximately:

```text
Viewed Image
     │
     ├──────────────► CLIP Image Encoder
     │                       │
EEG Signal ─► ATM EEG Encoder ─► InfoNCE Alignment
                                      │
                                      ▼
                              Refinement Network
                                      │
                                      ▼
                                  IP-Adapter
                                      │
                                      ▼
                             Stable Diffusion
                                      │
                                      ▼
                            Reconstructed Image
```

The existing project reports that the ATM encoder maps EEG to a 512-dimensional embedding, CLIP is used for image representation, InfoNCE aligns EEG and image embeddings, and a refinement network improves the reported cosine similarity from **0.142 to 0.675**. The refined EEG representation is used with IP-Adapter and Stable Diffusion, without supplying the original image to the generator at test time.

The existing results include:

- Best-subject Top-1 retrieval: **41.1%**
- Best-subject Top-5 retrieval: **68.5%**
- Reported emotion accuracy: **52.5%**
- Existing emotion-labelled EEG: **1,080 trials, 15 subjects, 62 channels**
- Reconstruction EEG: **63,850 trials, 16 subjects, 62 channels**
- Images: **3,504 images, 80 synsets**

These are the starting points, not the final dissertation claims.

---

# 3. What We Previously Decided for the M.Tech Dissertation

## Core Research Direction

The main conceptual change is to stop treating EEG as one static vector and instead model:

```text
EEG over TIME
      │
      ▼
Temporal neural representation
      │
      ├──► Emotion dynamics
      │       ├── change
      │       ├── persistence
      │       └── overlap
      │
      ▼
Spatial EEG–image correspondence
      │
      ▼
Which EEG segment contributes to which image region?
```

The dissertation therefore moves from:

> **EEG → one embedding → image**

toward:

> **EEG segments × EEG channels → temporal affective representation → image-region correspondence → reconstruction**

---

# 4. Final Four Research Questions

## RQ1 — When does emotion change?

EEG is a time series. A complete trial may contain changes in the subject's emotional state while the image is being viewed.

Proposed approach:

```text
Continuous EEG
      │
      ▼
Overlapping temporal windows
(~2 s initially)
      │
      ▼
EEG encoder
      │
      ▼
Sequence of EEG representations
      │
      ▼
Temporal Transformer
      │
      ▼
Emotion trajectory E(t)
      │
      ▼
Change-point detection
```

A candidate change measure is:

\[
\Delta E(t)=\|E(t)-E(t-1)\|
\]

Important methodological point:

**Do not assume that a trial-level emotion label is the ground-truth emotion of every 2-second EEG window.**

If only trial-level labels exist, RQ1 should initially be framed as temporal representation/change detection rather than claiming exact per-window supervised emotion labels. Stronger supervision would come from continuous or time-localized human affect ratings.

---

# 5. RQ2 — How long do emotional states persist and overlap?

The second question investigates persistence and simultaneous/co-active affective states.

Instead of forcing each window to have exactly one emotion, use probabilities or multi-label outputs:

\[
P(E_i,t)
\]

An overlap condition can be defined as:

\[
P(E_i,t)>\theta
\quad\land\quad
P(E_j,t)>\theta
\]

From this, estimate:

- onset;
- offset;
- duration;
- persistence;
- overlap duration;
- transition frequency.

A stronger version of this analysis should also consider **continuous valence/arousal**, because temporal emotional responses are better represented by continuous trajectories than by forcing every moment into one discrete class.

---

# 6. RQ3 — Which EEG signals contribute to which image regions?

This is the spatial question.

Instead of asking only:

> Does EEG correspond to the whole image?

ask:

> Which neural representation is associated with which image region?

Proposed setup:

```text
62-channel EEG
      │
      ▼
EEG representations
      │
      │
      ├────────────── Cross-Attention ──────────────┐
      │                                             │
      ▼                                             ▼
EEG tokens                                  Image patches
                                                    │
                                                    ▼
                                         EEG–Image attention map
```

For the image:

```text
┌────┬────┬────┐
│ P1 │ P2 │ P3 │
├────┼────┼────┤
│ P4 │ P5 │ P6 │
├────┼────┼────┤
│ P7 │ P8 │ P9 │
└────┴────┴────┘
```

The result should be an **association/attribution map**, not a claim that a specific electrode literally "sees" a specific visual patch.

This distinction is important for scientific correctness.

---

# 7. RQ4 — Which EEG segments contribute to which image regions?

RQ4 combines time and spatial information.

Each temporal segment still contains all EEG channels:

\[
EEG_t \in \mathbb{R}^{62\times F}
\]

The target relationship becomes:

\[
EEG_{t,62} \rightarrow ImagePatch_j
\]

Conceptually:

```text
S1 ──────► Patch 2
S2 ──────► Patch 5
S3 ──────► Patch 2
S4 ──────► Patch 8
...
```

This allows the thesis to ask:

> As perception evolves over time, does the neural representation associated with an object's different visual regions also change?

This is the strongest dissertation-level extension because it combines the temporal and spatial questions.

---

# 8. What the SIGGRAPH Reviews Say — Consolidated

The submitted ARISE paper received two **Reject (-3)** scores and two **Borderline Reject (-1)** scores.

Across the four reviews, the key issues were remarkably consistent.

## A. Affective validation is too weak

The most serious issue.

The headline **52.5%** result comes from a very small evaluation:

- one selected subject;
- only **40 trials**.

The reviewers explicitly noted that this is too small to support a general conclusion.

The reported cross-subject mean emotion accuracy was around **35.9%**, which is below the claimed 42.0% "human physiological baseline."

### Required change

Do not present:

> 52.5% emotion accuracy proves ARISE preserves emotion.

Instead report:

- subject-wise results;
- mean ± standard deviation;
- confidence intervals where possible;
- number of trials per subject;
- cross-subject performance;
- statistical testing where appropriate.

The 52.5% result should become a **case study/best-subject result**, not the central claim.

---

# 9. Replace the "Human Physiological Baseline" Claim

This was one of the clearest review criticisms.

The current "42.0% human physiological baseline" was not a human-subject study. Reviewers interpreted it as an automatic CLIP-based agreement measure.

### Required change

Rename it to something neutral such as:

> **Stimulus-level automatic brain–image emotion agreement baseline**

or:

> **Automatic stimulus-label agreement baseline**

Do **not** call it a human baseline unless an actual human experiment is conducted.

### Better validation

The preferred affective evaluation is:

```text
Stimulus image ──► human valence/arousal judgement
Generated image ─► human valence/arousal judgement

Compare:
    generated ↔ stimulus
```

A pairwise preference study can also be used:

> Which generated image better matches the affective impression of the stimulus?

This should become one of the strongest additions to the revised ARISE evaluation.

---

# 10. Fix the Core Problem with the ImageNet Stimuli

Reviewer 1 highlighted a fundamental motivation issue:

> ordinary ImageNet images do not necessarily evoke strong or meaningful emotions.

This weakens the whole premise of affective image reconstruction.

### Required change

The dissertation should separate **visual semantic reconstruction** from **affective stimulus design**.

Preferred options, in descending order:

### Option A — Best

Use images with validated human affective ratings, especially continuous:

- valence;
- arousal.

### Option B

Collect participant ratings for the stimulus images used in the EEG experiment.

### Option C

Use the current ImageNet/EEG-ImageNet setup only as the **semantic reconstruction baseline**, and use a more affectively meaningful stimulus subset for the affective experiments.

This gives the thesis a clean experimental structure:

```text
Semantic reconstruction benchmark
        +
Affective reconstruction benchmark
        +
Temporal/spatial analysis benchmark
```

---

# 11. Stop Relying on One Out-of-Domain Emotion Classifier

The current protocol applies an emotion classifier trained on SEED-IV to EEG-ImageNet trials.

Reviewers flagged domain shift and insufficient details.

### Required change

Clearly document:

- classifier architecture;
- training dataset;
- preprocessing;
- frequency bands/features;
- training protocol;
- number of classes;
- class mapping;
- subject split;
- cross-dataset evaluation;
- exact inference procedure.

Then add at least one stronger validation route:

```text
SEED-IV classifier
        │
        ├──► cross-dataset test
        │
        └──► compare with additional affective labels
```

For the dissertation, continuous human valence/arousal ratings are a much stronger long-term direction.

---

# 12. Add Real Human Affective Evaluation

This should become a major experiment.

For a subset of stimulus/generated image pairs:

### Study design

Ask human raters to provide:

- valence;
- arousal;

and/or:

- affective similarity rating;
- pairwise preference.

A simple setup:

```text
Stimulus Image
      │
      ├──────────────┐
      │              │
      ▼              ▼
Generated A      Generated B
      │              │
      └──────┬───────┘
             ▼
    Human affective judgement
```

This directly addresses the reviewers' criticism that CLIP zero-shot labels are not sufficient evidence for affective preservation.

---

# 13. Add Strong Semantic Baselines

The reviewers repeatedly asked for comparisons with stronger EEG-to-image reconstruction work.

At minimum, compare against:

1. **DreamDiffusion**
2. **NeurIPS 2024 guided-diffusion / ATM-based visual reconstruction**
3. **ARISE without ERN**
4. **ARISE with ERN**

The comparison must use the **same dataset split and same evaluation protocol** where possible.

Do not compare only headline numbers copied from papers.

---

# 14. Add the Missing ERN Ablations

The current ERN increases EEG–CLIP cosine similarity substantially but appears to hurt retrieval/discriminability.

The reviewers specifically noticed the retrieval drop.

This creates an important scientific question:

> Is ERN improving alignment at the expense of preserving stimulus identity?

### Required experiment

Report:

| Model | Cosine Similarity | Top-1 | Top-5 |
|---|---:|---:|---:|
| ATM EEG embedding | ... | ... | ... |
| ATM + ERN | ... | ... | ... |

Then investigate an alignment–discriminability tradeoff.

Potential experiments:

- ERN with different loss weights;
- contrastive preservation loss;
- retrieval-preserving regularisation;
- early stopping;
- dimensionality constraints;
- ablation of ERN components.

Do not assume one solution will work. Treat the tradeoff itself as an experimental result.

---

# 15. Add the Controls the Reviewers Requested

This is extremely important.

The affective result must be tested against cheap shortcuts.

At minimum include:

### Control 1 — Class-label-only control

Can emotion classification be reproduced using only the image's class/category?

### Control 2 — Nearest-training-image control

Does a generated image obtain similar emotion scores simply because it resembles a training image?

### Control 3 — Random CLIP embedding control

Generate from random/perturbed embeddings and check whether affective scores remain similar.

### Control 4 — Class-average CLIP embedding

Generate using the average embedding of the stimulus class.

### Control 5 — True-image CLIP embedding

Compare with the upper-bound case using the true image embedding.

### Control 6 — Text-prompt control

Compare against the existing weighted-text-prompt generation setup.

These controls help answer:

> Is the method actually decoding affective information from EEG, or is it exploiting semantic/image-class shortcuts?

---

# 16. Fix the Numerical Inconsistencies

The reviewers noticed conflicting cosine similarity numbers such as **0.045 vs 0.142**.

This must be fixed before any further publication attempt.

Create one experiment table that is the **single source of truth**.

Example:

| Experiment | Before ERN | After ERN | Dataset | Split |
|---|---:|---:|---|---|
| Cosine similarity | X | Y | ... | ... |
| Top-1 retrieval | X | Y | ... | ... |
| Top-5 retrieval | X | Y | ... | ... |

Every figure, abstract sentence, and conclusion must use these exact values.

---

# 17. Improve Reproducibility Before Doing Novel Experiments

Create a permanent experiment configuration containing:

```text
Dataset version
Subject split
Random seed
Sampling rate
Preprocessing
Channel selection
Window size
Window overlap
EEG encoder
CLIP model/version
ERN architecture
Loss functions
Learning rates
Batch size
Epochs/steps
Diffusion checkpoint
IP-Adapter checkpoint
Prompt template
Classifier checkpoint
Evaluation code version
```

Also record:

- train/test subject IDs;
- trial selection;
- failed runs;
- random seeds.

This will prevent the same reproducibility criticism from appearing in the dissertation.

---

# 18. Clarify Training-Time vs Test-Time Information

This needs to be made extremely explicit.

### Training / analysis

You have:

```text
EEG + paired stimulus image
```

The image can therefore be used to:

- compute CLIP embeddings;
- train EEG-to-image alignment;
- train/analyse EEG-image cross-attention;
- construct spatial attribution targets.

### Test-time reconstruction

You should have:

```text
EEG only
   ↓
EEG encoder
   ↓
Refinement
   ↓
IP-Adapter
   ↓
Diffusion
   ↓
Generated image
```

The original image should **not** be supplied to the generator.

For the dissertation architecture figure, label the image branch as:

> **Paired stimulus image — training/analysis only**

This will remove ambiguity.

---

# 19. The New M.Tech Architecture

The proposed architecture should be understood as five stages.

```text
1. INPUT
   Continuous EEG + paired stimulus image
                │
                ▼
2. TEMPORAL PROCESSING
   Sliding EEG windows
                │
                ▼
   ATM-based EEG encoder
                │
                ▼
   Temporal Transformer
                │
        ┌───────┴────────┐
        ▼                ▼
3. EMOTION DYNAMICS   EEG REPRESENTATIONS
        │                │
        ▼                ▼
   Change /           4. SPATIAL
   Persistence /         EEG–IMAGE
   Overlap               Cross-Attention
                           │
                           ▼
                     Image regions
                           │
                           ▼
                 5. SPATIO-TEMPORAL
                    ATTRIBUTION
                           │
                           ▼
                   Reconstruction
                           │
                           ▼
                   Affective image
```

The exact implementation can evolve, but this is the conceptual spine of the dissertation.

---

# 20. Important Change to the Proposed Architecture

The current figure mixes analysis information and reconstruction information.

Fix this in the final thesis figure.

Use two visually distinct paths:

### Analysis / training path

```text
EEG + stimulus image
        │
        ├── temporal analysis
        ├── emotion modelling
        └── EEG–image region mapping
```

### Reconstruction path

```text
EEG only
   ↓
EEG embedding
   ↓
Refinement
   ↓
IP-Adapter
   ↓
Diffusion
   ↓
Image
```

This makes it impossible for a reader to think the original image is secretly provided to the reconstruction model.

---

# 21. Step-by-Step Experimental Plan

## Phase 0 — Freeze the Scope

Before coding, write one page defining:

### Dissertation contribution

> A temporal and spatial extension of affective EEG-to-image reconstruction that models emotion dynamics and learns time-resolved associations between EEG representations and image regions.

### What is NOT claimed

- An electrode corresponds anatomically to a specific image patch.
- Every 2-second EEG window has an independent ground-truth emotion.
- CLIP zero-shot classification is equivalent to human affect perception.
- 52.5% on one subject proves universal affective reconstruction.
- ARISE is the first system ever combining EEG and affect.

---

# 22. Phase 1 — Reproduce and Clean ARISE

**Goal:** create a trustworthy baseline.

Tasks:

1. Re-run the existing preprocessing.
2. Reproduce ATM EEG embeddings.
3. Reproduce CLIP embeddings.
4. Reproduce InfoNCE training.
5. Reproduce ERN.
6. Reproduce retrieval.
7. Reproduce IP-Adapter generation.
8. Reproduce current emotion evaluation.
9. Verify every reported number.
10. Save all configuration files.

### Deliverable

A reproducible ARISE baseline with a complete experiment table.

Do not begin RQ3/RQ4 until this baseline is stable.

---

# 23. Phase 2 — Repair ARISE Evaluation

**Goal:** address the strongest SIGGRAPH criticisms.

Tasks:

1. Evaluate all subjects, not only Subject 8.
2. Report mean ± std.
3. Report per-subject results.
4. Add confidence intervals if appropriate.
5. Fix the "human baseline" terminology.
6. Add semantic reconstruction metrics.
7. Add DreamDiffusion comparison.
8. Add NeurIPS 2024 guided-diffusion comparison.
9. Add ERN ablation.
10. Add retrieval-before/after-ERN analysis.
11. Add the requested control experiments.
12. Document classifier details and domain shift.

### Deliverable

A strong revised ARISE baseline section.

---

# 24. Phase 3 — Redesign the Affective Evaluation

This should be treated as a separate experimental track.

### Primary evaluation

Prefer:

```text
Human valence/arousal
       +
Generated-image valence/arousal
       ↓
Affective similarity
```

### Secondary evaluation

Use automatic classifier/CLIP-based labels only as supporting experiments.

### Result format

Instead of:

> Emotion accuracy = 52.5%

use a broader evaluation:

```text
Subject-wise emotion agreement
+
Valence correlation
+
Arousal correlation
+
Affective similarity
+
Human pairwise preference
```

This is much harder to dismiss.

---

# 25. Phase 4 — RQ1: Temporal Emotion Change

Start with a simple version.

### Step 1

Segment EEG:

```text
Trial
│
├── W1
├── W2
├── W3
├── ...
└── WT
```

Start with approximately 2-second windows.

### Step 2

Encode every window.

### Step 3

Train/evaluate the temporal Transformer.

### Step 4

Generate emotion trajectories.

### Step 5

Calculate changes:

\[
\Delta E(t)
\]

### Step 6

Compare:

- no temporal model;
- independent window classification;
- temporal Transformer.

### Key experiment

Does modelling temporal context improve emotional state estimation compared with treating every window independently?

---

# 26. Phase 5 — RQ2: Persistence and Overlap

Build on RQ1.

For each subject/trial:

```text
time →
Happy   ███████
Sad             ████
Fear       ███████
Neutral               █████
```

Measure:

- duration;
- onset;
- offset;
- overlap;
- transition frequency.

### Important improvement

Where possible, report both:

- discrete emotion probabilities;
- continuous valence/arousal.

This makes the temporal analysis much more defensible.

---

# 27. Phase 6 — RQ3: EEG-to-Image Region Mapping

Start with controlled images.

Prefer images where:

- one dominant object exists;
- the object occupies a meaningful portion of the frame;
- background clutter is limited.

Divide the image into patches.

Then test:

```text
EEG representation
       ×
image patch representations
       ↓
cross-attention
       ↓
attention / attribution matrix
```

### Evaluation

Do not only show heatmaps.

Test whether the mapping is meaningful using controls:

- shuffled EEG;
- shuffled temporal order;
- shuffled image patches;
- random EEG embeddings;
- unrelated images.

A useful spatial result should disappear or degrade when the neural information is destroyed.

---

# 28. Phase 7 — RQ4: Time-Resolved Region Mapping

This is the core novel dissertation experiment.

Build:

\[
A \in \mathbb{R}^{T\times 62\times N}
\]

where:

- \(T\) = temporal segments;
- 62 = EEG channels/tokens;
- \(N\) = image patches/regions.

Then visualise:

```text
Time
 │
 │   ┌──────────────────────────┐
 │   │ patch contribution       │
 │   │ changes over time        │
 ▼   └──────────────────────────┘
```

Example interpretation:

```text
Early segment  → object boundary
Middle segment → central object
Late segment   → background/context
```

These are examples of the type of result to test, **not conclusions to assume beforehand**.

---

# 29. Phase 8 — Integrate Everything

Only after RQ1–RQ4 work independently.

Integration:

```text
Continuous EEG
      │
      ▼
Temporal windows
      │
      ▼
EEG encoder
      │
      ▼
Temporal Transformer
      │
      ├────────────► Emotion trajectory
      │
      ▼
Temporal EEG representations
      │
      ▼
EEG–image cross-attention
      │
      ▼
Time × Channel × Image-region map
      │
      ▼
ARISE reconstruction backbone
      │
      ▼
Affectively aligned image
```

The final system should answer both:

> **What was reconstructed?**

and:

> **When and which EEG representation contributed to which part of it?**

---

# 30. Experimental Matrix You Should Maintain

Create one master experiment sheet.

| ID | Question | Model | Dataset | Split | Main Metric | Result |
|---|---|---|---|---|---|---|
| B0 | Baseline | ATM | EEG-ImageNet | subject-independent | Top-1/Top-5 | |
| B1 | ERN | ATM + ERN | same | same | cosine/retrieval | |
| B2 | Generation | ARISE | same | same | CLIP/LPIPS/FID | |
| A1 | Affect | ARISE | affective set | cross-subject | valence/arousal | |
| A2 | Human study | ARISE | subset | human raters | affective similarity | |
| T1 | RQ1 | Independent windows | EEG | cross-subject | emotion/change | |
| T2 | RQ1 | Temporal Transformer | EEG | cross-subject | emotion/change | |
| T3 | RQ2 | Multi-label temporal model | EEG | cross-subject | persistence/overlap | |
| S1 | RQ3 | Cross-attention | paired data | cross-subject | attribution | |
| S2 | RQ3 | shuffled control | paired data | cross-subject | attribution | |
| ST1 | RQ4 | Temporal + spatial | paired data | cross-subject | region/time | |
| ST2 | Final | Full ARISE extension | paired data | cross-subject | all metrics | |

---

# 31. What Must Be in the Dissertation Synopsis

Keep the synopsis compact and paragraph-based.

Recommended structure:

## 1. Introduction

Explain:

- EEG;
- visual decoding;
- EEG-to-image generation;
- affective reconstruction;
- ARISE;
- motivation for temporal/spatial extension.

## 2. Literature Review

Cover:

- DreamDiffusion;
- ATM / guided diffusion;
- affective EEG datasets;
- EEG emotion recognition;
- recent EEG visual reconstruction;
- recent spatial/fine-grained reconstruction.

## 3. Research Gap

Do NOT write:

> No work has studied temporal/spatial EEG reconstruction.

Instead write:

> Existing work demonstrates visual reconstruction, temporal analysis, or affective decoding separately, while the proposed work investigates their integration within an affective EEG-to-image reconstruction framework, with explicit time-resolved emotion modelling and EEG-to-image-region attribution.

## 4. Research Questions

RQ1–RQ4.

## 5. Objectives

One compact paragraph.

## 6. Proposed Methodology

One architecture figure + concise explanation.

## 7. Dataset and Experimental Setup

Keep the existing dataset description but explain planned improvements in affective evaluation.

## 8. Evaluation

Include:

- semantic metrics;
- retrieval;
- affective metrics;
- human evaluation;
- attribution controls;
- cross-subject evaluation.

## 9. Expected Outcomes

Temporal emotion dynamics + persistence/overlap + spatial mapping + spatio-temporal attribution + improved/validated reconstruction.

## 10. Work Plan

One small table.

## 11. References

Keep only the most relevant references in the synopsis.

---

# 32. What the Final Dissertation Chapters Should Look Like

## Chapter 1 — Introduction

Problem, motivation, ARISE background, objectives, research questions.

## Chapter 2 — Literature Review

EEG decoding, EEG-to-image reconstruction, diffusion, affective EEG, temporal modelling, spatial attribution.

## Chapter 3 — ARISE Baseline and Experimental Re-evaluation

This chapter is important.

Document:

- original architecture;
- reproduced baseline;
- corrected metrics;
- new evaluation;
- ablations;
- limitations.

This turns the SIGGRAPH rejection into a useful scientific foundation.

## Chapter 4 — Temporal Affective Modelling

RQ1 + RQ2.

## Chapter 5 — EEG-to-Image Spatial Mapping

RQ3.

## Chapter 6 — Spatio-Temporal Attribution and Reconstruction

RQ4 + integration.

## Chapter 7 — Comprehensive Evaluation

Cross-subject results, ablations, human evaluation, controls, comparisons.

## Chapter 8 — Conclusion and Future Work

---

# 33. Publication Strategy

The revised work should not try to publish the exact original ARISE paper again without major changes.

A stronger paper should have a clearer contribution:

> **Temporal and spatial affective EEG-to-image reconstruction with cross-subject evaluation and human affective validation.**

The paper's novelty should come from the **new research and rigorous validation**, not merely from combining ATM + CLIP + ERN + IP-Adapter.

Avoid claims such as:

- "first to combine emotion recognition and image reconstruction";
- "reliably preserves affective cues";
- "human physiological baseline";
- "the first EEG-to-image spatial mapping."

Every novelty claim should be checked against recent work before submission.

---

# 34. What to Change in the Current ARISE Paper

## Must fix

- Remove all template placeholders.
- Fix old dates and formatting artifacts.
- Correct grammar and wording.
- Resolve 0.045 vs 0.142 discrepancy.
- Clearly define every dataset/split.
- Clearly describe the emotion classifier.
- Clarify CLIP prompt templates.
- Clarify all test-time inputs.
- Report all 16 subjects where claimed.
- Replace/rename the false "human baseline".
- Reduce the importance of the 52.5% Subject-8/40-trial result.
- Add semantic metrics.
- Add strong baselines.
- Add ERN ablations.
- Add affective controls.
- Add limitations.

## Strongly recommended

- human affective evaluation;
- cross-subject IP-Adapter emotion results;
- validated affective stimulus set;
- comparison with recent EEG visual reconstruction;
- temporal/spatial ablations.

---

# 35. Important Technical Issue: ERN Collapse / Discriminability

One of the most useful reviewer observations is that refinement improves alignment but appears to damage retrieval.

This should not simply be treated as a problem to hide.

Turn it into a research question:

> Can EEG embeddings be moved closer to the CLIP space without destroying stimulus-specific information?

Possible investigation:

\[
L = L_{\text{alignment}} + \lambda L_{\text{discriminative}}
\]

where the second term is designed to preserve retrieval/discriminability.

Possible comparisons:

```text
Alignment only
        vs
Alignment + discriminability
        vs
Alignment + stronger contrastive loss
```

If this works, it can become a meaningful technical contribution.

---

# 36. Important Technical Issue: Temporal Labels

This is one of the biggest methodological risks in the M.Tech work.

If the dataset only says:

```text
Trial = Happy
```

you cannot automatically claim:

```text
0–2s = Happy
2–4s = Happy
4–6s = Happy
...
```

Therefore choose one of the following:

### Strong option

Obtain continuous/time-localized affect ratings.

### Moderate option

Use trial labels as weak supervision and explicitly model label uncertainty.

### Exploratory option

Learn temporal embeddings/change points without treating the labels as exact per-window ground truth.

The dissertation should explicitly acknowledge this limitation.

---

# 37. Important Technical Issue: Spatial Interpretation

Do not write:

> Channel Fz corresponds to the dog's face.

Instead write:

> The model learns a statistical association between EEG representations and visual regions.

Then test the association with:

- permutation;
- channel ablation;
- temporal shuffling;
- unrelated-image controls.

This is much more defensible.

---

# 38. Recommended Evaluation Stack

Your final evaluation should have four layers.

## Layer 1 — Neural representation

- EEG–CLIP cosine similarity;
- retrieval Top-1;
- retrieval Top-5.

## Layer 2 — Semantic reconstruction

- CLIP similarity;
- LPIPS;
- FID or another appropriate distributional metric.

## Layer 3 — Affective reconstruction

- valence correlation;
- arousal correlation;
- affective similarity;
- automated emotion agreement as secondary evidence.

## Layer 4 — Human validation

- human valence/arousal;
- pairwise preference;
- affective similarity judgement.

This is much stronger than relying on a single 52.5% number.

---

# 39. Minimum Viable Thesis vs Strong Thesis

## Minimum viable thesis

You should still have a complete dissertation if:

1. ARISE is reproduced.
2. Its evaluation is repaired.
3. RQ1 is successfully demonstrated.
4. RQ2 produces a useful analysis.
5. RQ3 produces interpretable mapping.
6. RQ4 is demonstrated on a smaller controlled subset.

## Strong thesis

A very strong result would add:

- human affective study;
- improved cross-subject performance;
- validated affective stimuli;
- strong baselines;
- robust ERN modification;
- temporal + spatial integration;
- convincing controls.

Do not make the stronger case a prerequisite for graduating.

---

# 40. Suggested Research Timeline

A practical sequence is:

### Month 1 — Baseline Recovery

- code cleanup;
- data pipeline;
- ARISE reproduction;
- metric verification;
- experiment tracking.

### Month 2 — ARISE Re-evaluation

- all-subject evaluation;
- semantic metrics;
- baseline comparisons;
- ERN ablations;
- controls.

### Month 3 — Affective Evaluation

- validated stimuli;
- human annotation design;
- automated affect evaluation;
- cross-subject analysis.

### Month 4 — RQ1

- EEG windowing;
- temporal Transformer;
- change detection;
- temporal ablations.

### Month 5 — RQ2

- multi-label modelling;
- persistence;
- overlap;
- valence/arousal trajectories.

### Month 6 — RQ3

- image patch representation;
- cross-attention;
- EEG-image attribution;
- spatial controls.

### Month 7 — RQ4

- time × channel × patch mapping;
- temporal-spatial visualisation;
- permutation controls.

### Month 8 — Integration

- full proposed architecture;
- final reconstruction;
- ablation study;
- cross-subject evaluation.

### Month 9 — Dissertation

- write Chapters 1–3;
- write Chapters 4–6;
- write evaluation;
- create final diagrams.

### Month 10 — Finalisation

- proofreading;
- thesis defence preparation;
- paper preparation;
- supplementary material.

Adjust these months to your actual university deadline.

---

# 41. Weekly Working Rule

For every week, maintain three outputs:

```text
1. Research output
   Something experimentally tested.

2. Evidence output
   Table / plot / figure / observation.

3. Writing output
   One section of thesis/documentation updated.
```

This avoids the common problem of doing months of coding and then trying to reconstruct the research story at the end.

---

# 42. Folder Structure for the Project

Use something close to:

```text
ARISE_MTech/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── configs/
│
├── models/
│   ├── atm/
│   ├── ern/
│   ├── temporal_transformer/
│   └── cross_attention/
│
├── experiments/
│   ├── baseline/
│   ├── affective/
│   ├── rq1/
│   ├── rq2/
│   ├── rq3/
│   └── rq4/
│
├── evaluations/
│   ├── retrieval/
│   ├── semantic/
│   ├── affective/
│   └── human/
│
├── figures/
│
├── tables/
│
├── thesis/
│
├── paper/
│
└── README.md
```

---

# 43. What You Should Do First

Do **not** start by coding the Temporal Transformer.

Your first sequence should be:

```text
STEP 1
Read the four SIGGRAPH reviews carefully
        ↓
STEP 2
Freeze the corrected ARISE problem statement
        ↓
STEP 3
Reproduce the current ARISE baseline
        ↓
STEP 4
Fix all numerical inconsistencies
        ↓
STEP 5
Run all-subject evaluation
        ↓
STEP 6
Add semantic metrics
        ↓
STEP 7
Add baseline comparisons
        ↓
STEP 8
Add ERN ablations and controls
        ↓
STEP 9
Strengthen affective evaluation
        ↓
STEP 10
Start RQ1
        ↓
STEP 11
RQ2
        ↓
STEP 12
RQ3
        ↓
STEP 13
RQ4
        ↓
STEP 14
Integrate
        ↓
STEP 15
Write final dissertation + new paper
```

---

# 44. Final Research Story

The cleanest story for the M.Tech dissertation is:

> **ARISE demonstrated that EEG can be used to reconstruct visual information while attempting to preserve affective information. However, the original evaluation was limited by small-scale affective validation, weak automatic labels, limited baselines, and insufficient controls. The dissertation first establishes a rigorous and reproducible ARISE baseline. It then studies how affect evolves over time, how affective states persist and overlap, how EEG representations correspond to image regions, and finally how these relationships vary across time. The resulting framework provides a spatio-temporal view of affective EEG-to-image reconstruction.**

That is the research narrative the dissertation should consistently follow.

---

# 45. One-Sentence Version for Your Supervisor

> **I will first strengthen and rigorously re-evaluate ARISE based on the SIGGRAPH feedback, then extend it from a static EEG-to-image pipeline into a spatio-temporal framework that models emotion dynamics and learns which EEG segments contribute to which image regions.**

---

# 46. One-Sentence Novelty Statement

> **The proposed work investigates time-resolved affective dynamics and EEG-to-image-region attribution within an EEG-based image reconstruction framework, and evaluates whether these representations improve the interpretability and affective validity of reconstruction.**

---

# 47. Final Priority Order

If time becomes limited, follow this order:

**P0 — Must do**
1. Reproduce ARISE.
2. Fix numerical inconsistencies.
3. All-subject evaluation.
4. Semantic metrics.
5. Strong baselines.
6. ERN ablations.
7. Controls.
8. Correct affective claims.

**P1 — Main dissertation**
9. RQ1.
10. RQ2.
11. RQ3.
12. RQ4.

**P2 — High-value additions**
13. Human affective study.
14. Validated affective stimulus set.
15. Stronger cross-subject results.
16. Improved ERN objective.

The central principle is:

> **Do not build a larger model before building a stronger experiment.**

A rigorous baseline + well-defined RQs + strong controls will make the dissertation much stronger than simply adding more architecture.

---

## Source Notes

### ARISE project material

The original ARISE project describes the ATM-based EEG encoder, CLIP alignment, refinement network, IP-Adapter/Stable Diffusion reconstruction, emotion evaluation, datasets, and reported retrieval/emotion results.

### SIGGRAPH Asia 2026 review material

The uploaded review PDF contains seven pages of reviewer feedback. The four reviews consistently identify weaknesses in affective validation, evaluation scale, human validation, baseline comparisons, ablations/controls, reproducibility, novelty positioning, numerical consistency, and presentation quality.

The detailed page-by-page review points used in this plan are derived from that uploaded review document.

