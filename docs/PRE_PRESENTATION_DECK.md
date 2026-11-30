# Pre-Presentation: Complete Slide Script and Reference

**Dissertation:** Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG
**Presenter:** Om Vishesh · Reg. No. 22190503038 · Integrated B.Tech–M.Tech CSE (ML & DS), 2022–27
**Guide:** Dr. Kanojia Sindhuben Babulal, Asst. Professor · Department of CSE, Central University of Jharkhand

This file is self-contained. Everything you need for the talk and the questions afterwards is here:
- slide content;
- what to say;
- backup numbers;
- likely questions with answers;
- a glossary;
- a numbers cheat sheet;
- references.

Only the figures live elsewhere.

**How each slide is laid out:**
- **On slide:** what goes on the slide.
- **Figure:** which image to insert.
- **Say:** a speaker script you can read almost word for word.
- **If asked:** extra facts for that slide, kept off the slide.

**Timing:** about 12–14 minutes. Spend about 1 minute per slide, with 2 minutes each on slides 4 and 11.

---

## Figures to insert (the only external material)

| Figure | Use on slide |
|---|---|
| Synopsis Figure 1: existing ARISE framework (`docs/report/figures/arise_framework.png`) | 3 |
| Synopsis Figure 2: proposed extension (`docs/report/figures/proposed_framework.png`) | 6, 9 |
| `docs/figures/f2_content_fidelity_controls.png`: CLIP/LPIPS 2-way between noise floor and ceiling | 4 (or backup B3) |
| `docs/figures/f3_retrieval_heldout_vs_train.png`: held-out vs. training-trial retrieval | 4 |
| `docs/figures/f1_kappa_emotion_vs_rq1.png`: κ on EEG-ImageNet vs. SEED-IV | backup B1 |
| `docs/figures/f4_rq1_temporal.png`: RQ1 LOSO accuracy and valence trajectories | 11 |
| `docs/figures/f5_rq1_splice_delta_e.png`: ΔE splice test | 11 (or backup B6) |
| CUJ logo (`docs/report/figures/cuj_logo.png`) | 1 |

---

## ⚠ Read before presenting

The synopsis abstract quotes three numbers from Engineering Project-II:
- 52.5% emotion accuracy;
- cosine 0.142 → 0.675;
- 41.1% retrieval top-1.

Phase I re-tested all three, and none holds as stated (slide 4).
- **Always** say "reported in Project-II", never present them as current results.
- If the panel has read the synopsis, they will ask about them. Showing that you found the problems yourself is a strength, not a weakness.

---

## 1 · Title

**On slide:**
- **Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG**
- Dissertation I: pre-presentation
- Om Vishesh · Reg. No. 22190503038 · Integrated B.Tech–M.Tech CSE (ML & DS), 2022–27
- Guide: Dr. Kanojia Sindhuben Babulal, Asst. Professor
- Department of CSE, Central University of Jharkhand

**Figure:** CUJ logo.

**Say:**
> "Good morning. My dissertation is titled *Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG*.
> It extends my Engineering Project-II, ARISE. ARISE reconstructs the image a person is looking at from their EEG and asks whether the emotion survives.
> The dissertation takes it from a static system, one EEG vector per image, to one that reasons about *when* emotions change, and *which* parts of the EEG relate to *which* parts of the image."

---

## 2 · Background: decoding images and emotions from EEG

**On slide:**
- **EEG:**
  - non-invasive, cheap and portable;
  - millisecond time resolution;
  - but noisy, with poor spatial resolution and large differences between subjects.
- **Visual decoding has moved from classification to reconstruction:**
  - CLIP gives a shared image–text embedding space, so a brain encoder can be aligned to it.
  - Diffusion models (Stable Diffusion + IP-Adapter) turn an embedding into an image.
  - DreamDiffusion (Bai et al., ECCV 2024): EEG pre-training + CLIP supervision + diffusion.
  - ATM (Li et al., NeurIPS 2024): EEG encoder aligned to CLIP image embeddings, then guided diffusion.
- **Affective EEG:** DEAP, SEED and SEED-IV show that EEG carries emotional state.
- **Gap:** visual reconstruction and emotion recognition have been studied **separately**.

**Figure:** two columns, "visual decoding" and "affective EEG", with ARISE as the bridge between them. You can draw this as simple boxes.

**Say:**
> "EEG is cheap and very fast, which suits it to following perception as it unfolds, but it is noisy.
> Two things made image reconstruction from EEG possible. CLIP gives us an image embedding space to align EEG with. Diffusion models turn that embedding back into an image. DreamDiffusion and ATM, at NeurIPS 2024, showed this works.
> Separately, affective-computing datasets like SEED-IV show EEG carries emotional state.
> But these two lines of work have never been joined. The field can decode *what* was seen, and separately *how the person felt*. ARISE asked whether we can do both at once."

**If asked:**
- **fMRI vs. EEG:**
  - fMRI reconstruction (MindEye, NeurIPS 2023) is much stronger: 93.6% 300-way retrieval.
  - But fMRI is expensive and slow, sampling about every 1–2 s.
  - EEG gives up spatial resolution in exchange for timing.
- **State of the art on THINGS-EEG:**
  - ATM: 28.6% 200-way top-1;
  - UMind (2025): about 33.9%;
  - NICE (ICLR 2024): 15.6%.
- **Emotion recognition:**
  - SEED-IV within-dataset: up to 85% (4-class).
  - Across datasets, accuracy drops to chance (Lan et al., IEEE TCDS 2019). This matters on slide 4.

---

## 3 · ARISE (Engineering Project-II): the starting point

**On slide:**

**Pipeline:**
1. 62-channel EEG (0–500 ms after image onset) → ATM-style encoder → 512-d embedding.
   - It is aligned to CLIP ViT-B/32 image embeddings with a contrastive (InfoNCE) loss.
2. A refinement network corrects the embedding.
3. Stable Diffusion 1.5 + IP-Adapter generates the image. The generator never sees the original image.
4. **Affect branch:**
   - a SEED-IV emotion classifier labels the *brain's* emotion (positive / neutral / negative);
   - zero-shot CLIP labels the *image's* emotion;
   - the two labels are compared.

**Data:**
- SEED-IV: 15 subjects, 62 channels, 4 emotions (film clips);
- EEG-ImageNet: 16 subjects, 63,850 trials, 3,504 images, 80 ImageNet classes.

**As reported in Project-II:**
- emotion accuracy 52.5% vs. a 42% baseline;
- cosine 0.142 → 0.675;
- retrieval top-1 41.1%.

**Figure:** synopsis Figure 1.

**Say:**
> "ARISE has two halves.
> The *content* half encodes EEG into CLIP space and generates an image with Stable Diffusion through IP-Adapter.
> The *affect* half labels the brain's emotion with a classifier trained on SEED-IV, and the image's emotion with CLIP, then compares them.
> Project-II reported 52.5% emotion agreement against a 42% baseline, a big cosine improvement from the refinement network, and 41% retrieval.
> The paper was submitted to SIGGRAPH Asia 2026 and not accepted. Reviewers asked for significance tests, standard metrics and an external baseline. Since the dissertation builds on ARISE, the first thing I did was check it carefully."

**If asked (architecture details):**

| Stage | Role | Detail |
|---|---|---|
| s1 | Emotion classifier | CNN on SEED-IV differential-entropy features. 4 classes mapped to 3: happy → positive; neutral; sad and fear → negative. 68% LOSO on SEED-IV |
| s2 | Brain emotion | s1 applied to every EEG-ImageNet trial |
| s3 | Image emotion | Zero-shot CLIP: positive / neutral / negative |
| s4 | Baseline | Agreement of s2 and s3 labels: 42.0% |
| s5 | EEG encoder | Per-subject ATM-style encoder (details below) |
| s5e | Refinement | Residual MLP on the s5 output |
| s7d / s7e | Generation | SD 1.5 via weighted text prompt (V2a, best class accuracy) or IP-Adapter (V2b, best emotion) |
| s8–s10 | Evaluation | Emotion agreement, class accuracy, retrieval; all 16 subjects |

**The s5 encoder:**
- **Input:** 62 channels × 125 samples (0–500 ms).
  - Decimated from 1000 Hz to 250 Hz.
  - Baseline-corrected on the first ~48 ms.
  - z-scored per channel.
- **Architecture:** a 1-layer Transformer over time, then an EEGNet-style temporal–spatial convolution, then a projection to 512-d.
- **Training:**
  - symmetric InfoNCE with a learnable temperature;
  - AdamW, learning rate 3e-4, weight decay 1e-4, 5-epoch warm-up then cosine, batch 512, 40 epochs;
  - 10% of trials held out.
- **Design rule:**
  - the raw s5 encoder is used for retrieval;
  - the refined s5e embedding is used for generation.

**Other Project-II numbers:**
- cross-subject emotion 35.9% vs. 33.3%;
- 68.5% top-5 retrieval.

---

## 4 · Phase I: re-validating ARISE (what we upgraded)

**On slide:**

**Rule:** every number is reported next to:
- **chance** (Cohen's κ);
- a **pure-noise floor**;
- a **true-image ceiling**.

All measured on **held-out trials**, for 16 subjects, with Wilcoxon tests.

| Reported claim | Re-tested result | Verdict |
|---|---|---|
| Emotion accuracy 52.5% > 42% | κ ≈ 0 everywhere; random noise also scores 52.5% | Metric has no signal |
| Retrieval top-1 41% | Test trials were ~90% training trials. Held out: top-1 2.7% (chance 0.5%), 2-way 66.6% | Real but weak |
| Refinement cosine 0.142 → 0.675 | A constant "mean" vector scores 0.714; refinement lowers retrieval | Collapse, not gain |
| Reconstructions match the stimulus | CLIP 2-way 58.6% (16/16 subjects, p = 7e-8); ceiling 98% | Holds, weakly |
| Competitive with prior work | On par with the reproduced official ATM-S | Holds |

**Root cause (affect):** neither labeller is valid on EEG-ImageNet.
- Brain labels don't agree across subjects who saw the same image (r = −0.02).
- CLIP image labels don't track human valence ratings (ρ = −0.05).

**Figure:** `f3_retrieval_heldout_vs_train.png` (or `f2_content_fidelity_controls.png`).

**Say:**
> "Phase I of my work plan was to reproduce the baseline. It turned into a full re-validation, and this is also the main upgrade to ARISE.
> The rule is simple. Every number sits between a floor and a ceiling. The floor is what you get by feeding pure noise into the same pipeline. The ceiling is what you get from the true image. Agreement is chance-corrected with Cohen's kappa, and only trials the model never trained on are scored.
> Under that rule, three claims fall.
> The emotion metric has kappa zero, and pure noise scores exactly the 52.5% headline.
> The 41% retrieval came from leakage: about 90% of the test trials were training trials. Held out, it is 2.7% against 0.5% chance. That is real but weak.
> The refinement gain is collapse: a constant vector scores higher.
> What survives is a weak but real content signal, 58.6% on CLIP two-way in all 16 subjects. And ARISE is on par with the official ATM-S code, which I reproduced on the same split.
> The root cause on the affect side is that neither labeller is valid on this dataset. That directly shapes how the dissertation measures emotion."

**If asked:** see backups B1–B5 below.

**Why κ:**
- The two label distributions are imbalanced, so raw agreement is high by chance alone.
- The 42% baseline is exactly the chance-expected 41.94%.

**Why noise scores 52.5%:**
- Generated images are almost never labelled Negative.
- So accuracy depends on the label mix, not on the EEG.

---

## 5 · Research gap

**On slide:**
- Existing EEG-to-image systems judge only whether the output **matches the stimulus semantically**. They treat each EEG recording as **one static vector**.
- EEG is fundamentally **temporal**, yet nobody asks:
  - **when** an emotional state changes during viewing;
  - **how long** states last, and whether they **overlap**;
  - **which EEG channels** relate to **which image regions**;
  - **which time segments** drive those regions.
- **The evaluation gap (from Phase I):** affect claims need **validated** emotion ground truth and chance-corrected metrics.

**Gap statement:** no unified, *properly controlled* framework covers **time × emotion × EEG channels × image regions**.

**Say:**
> "Current systems compress a whole EEG trial into one vector and ask only whether the output looks like the right object. That throws away what EEG is best at, which is time.
> Emotions rise, persist, overlap and fade, and visual processing goes through stages tens of milliseconds long.
> Nobody asks when emotion changes, how long it lasts, or which channels and time segments relate to which parts of the image.
> Phase I adds one more gap: affect claims in this area have been made with metrics that noise can pass. So the framework also needs evaluation that a noise input cannot pass."

**If asked:**
- No EEG study evaluates affect in reconstructed images. Affective brain decoding exists only for fMRI:
  - Kragel et al., Science Advances 2019: valence r = 0.88;
  - EmoMind, 2026.
- EEG reconstruction papers (ATM, UMind) measure only semantic fidelity.
- There is no agreed affective-fidelity metric. EmoGen (CVPR 2024) uses an automatic emotion classifier plus FID.
- Negative results are under-reported, for example in the block-design debate (Li et al., TPAMI 2021).

---

## 6 · From ARISE to the dissertation: what changes

**On slide:**

| | ARISE (Project-II) | Dissertation |
|---|---|---|
| EEG representation | One vector per trial | Sequence of ~2 s windows |
| Temporal modelling | None | Causal temporal Transformer over windows |
| Emotion output | One label per trial | Probabilities P(Eᵢ, t) over time: change, persistence, overlap |
| Spatial reasoning | Global embedding only | EEG ↔ image-patch cross-attention / attribution maps |
| Time × space | — | Time-resolved attribution: EEG(t, 62 ch) → image patch j |
| Evaluation | Raw accuracy | Chance, κ, noise floor, ceiling; held-out, leave-one-subject-out and block-aware splits |
| Baselines | Internal only | Reproduced external baseline (ATM-S) |

**Figure:** synopsis Figure 2, with the new modules highlighted.

**Say:**
> "The reconstruction backbone stays: encoder, refinement, IP-Adapter, Stable Diffusion.
> On top of it I add three modules. A temporal module turns EEG into a sequence of windows modelled by a causal Transformer. An affective module outputs emotion probabilities over time instead of one label. A spatial module relates EEG to image patches.
> Underneath everything is a new evaluation layer with controls, held-out data and an external baseline."

---

## 7 · Research questions

**On slide:**

| RQ | Question | Core quantity |
|---|---|---|
| RQ1 | **When** does an emotional state change? | ΔE(t) = ‖E(t) − E(t−1)‖ from a temporal Transformer |
| RQ2 | **How long** do emotional states persist and overlap? | P(Eᵢ, t); overlap when P(Eᵢ, t) > θ and P(Eⱼ, t) > θ |
| RQ3 | **Which EEG signals** contribute to **which image regions**? | EEG ↔ patch cross-attention / attribution |
| RQ4 | **Which EEG time segments** contribute to **which image regions**? | EEG(t, 62) → ImagePatchⱼ; tensor A ∈ ℝ^(T×62×N) |

**Caveat:** RQ3/RQ4 maps describe a learned statistical association. They are not proof that an electrode "encodes" a patch.

**Say:**
> "Four research questions. RQ1 and RQ2 are temporal and affective. RQ3 and RQ4 are spatial and spatio-temporal.
> RQ1 asks *when* emotion changes. E(t) is the emotion representation of each window, and a jump in E marks a candidate transition.
> RQ2 asks how long a state dominates, and whether two states are both above a threshold at the same time.
> RQ3 asks which EEG features relate to which image patches.
> RQ4 adds time, which gives a tensor over time bins, 62 channels and N image patches.
> One caveat: EEG has low spatial resolution, so these maps are statistical associations, not proof that an electrode encodes a patch."

**If asked (hypotheses and falsification criteria):**

| | Hypothesis | Falsified if |
|---|---|---|
| H1 (RQ1) | Learned temporal context beats simple averaging over the same window | Transformer ≤ causal smoothing with identical context under LOSO |
| H1b (RQ1) | ΔE(t) responds to emotion changes, not to any change in the input | ΔE doesn't separate emotion-change from same-emotion transitions, or doesn't beat the permuted model and raw-feature change |
| H2 (RQ2) | Persistence/overlap reflect the stimulus, not the decoder | Measures vary with decoder smoothing, or don't replicate across subjects beyond the permuted model |
| H3 (RQ3) | EEG-derived maps carry *where* the object is | Map mass in the object box ≤ shuffled-EEG control; location not decodable |
| H4 (RQ4) | Attribution peaks at visual-response latencies over occipito-parietal channels, and differs by region | Flat over time, or no difference from random channel sets |

---

## 8 · Objectives

**On slide:**
- **O1:** Temporal representation of continuous EEG using overlapping windows.
- **O2:** Transformer-based temporal modelling to detect changes in affective representations.
- **O3:** Emotion persistence and overlap via multi-label / probabilistic prediction.
- **O4:** EEG–image spatial correspondence via cross-attention.
- **O5:** Time-resolved EEG-to-image-region attribution.
- **O6:** Integration of the temporal and spatial modules with the ARISE reconstruction pipeline.
- **O7:** Evaluation of temporal emotion modelling, spatial attribution, affective alignment and reconstruction, **each against chance, a floor and a ceiling** on held-out data.

**Mapping:**
- O1, O2 → RQ1;
- O3 → RQ2;
- O4 → RQ3;
- O5 → RQ4;
- O6, O7 cover the whole system.

**Say:**
> "Seven objectives, mapped to the research questions. O1 and O2 build the temporal model for RQ1. O3 is persistence and overlap for RQ2. O4 and O5 are the spatial and spatio-temporal attribution for RQ3 and RQ4. O6 integrates everything into reconstruction.
> O7, evaluation, now explicitly includes the controls, because of what Phase I found."

---

## 9 · Proposed methodology: how we solve it

**On slide:**

| Module | Method | Data |
|---|---|---|
| Temporal (O1, O2 → RQ1) | 2 s windows of differential-entropy (DE) features → causal Transformer with 32 s context → E(t); ΔE(t) marks transitions | SEED-IV (validated emotion labels) |
| Affective (O3 → RQ2) | Softmax / multi-label P(Eᵢ, t) → dwell time, transitions, onset, overlap above θ | SEED-IV now; continuous-rating dataset next |
| Spatial (O4 → RQ3) | CLIP ViT patch tokens (7×7) vs. EEG embedding: attribution maps, cross-attention, channel-group occlusion | EEG-ImageNet + stimulus images + bounding boxes |
| Spatio-temporal (O5 → RQ4) | 50 ms time-bin × channel-group occlusion → attribution tensor A ∈ ℝ^(T×62×N) | EEG-ImageNet |
| Integration (O6) | Time- and region-aware embeddings into the existing refinement → IP-Adapter → SD backbone | EEG-ImageNet |

**Design rules:**
- every module is tested on its own first, then integrated;
- every result is compared with a shuffled-label or permuted model, chance and a ceiling.

**Figure:** synopsis Figure 2.

**Say:**
> "Here is how each question is solved.
> For RQ1, I cut raw SEED-IV EEG into 2-second windows and compute differential entropy in five frequency bands per channel. A causal Transformer looks at the last 16 windows, which is 32 seconds, and outputs E(t). ΔE is the change in E.
> For RQ2, the emotion probabilities give dwell time, transitions, onset and overlap.
> For RQ3, I take CLIP's 7-by-7 patch tokens of the stimulus image and score them against the EEG embedding. I also occlude groups of channels to see which ones the encoder needs.
> For RQ4, I do the same occlusion in 50-millisecond time bins.
> The key design choice is that each question uses the dataset where its ground truth is valid. Emotion timing uses SEED-IV, where labels pass controls. Image regions use EEG-ImageNet."

**If asked (method details):**

**RQ1 models.** All four models see the same windows and are scored only where the full context exists.

| Model | What it is |
|---|---|
| Independent | CNN on each window separately |
| Smoothed | Independent probabilities averaged causally over the last 16 windows (32 s) |
| Transformer | Same CNN blocks, then a causal Transformer over the last 16 window embeddings, trained end to end |
| Permuted (floor) | Independent CNN trained with clip labels shuffled within subject-session |

**Why Transformer vs. smoothed is the fair test:**
- Labels are constant within a clip, so plain averaging already raises window accuracy.
- The question is whether *learned* context beats averaging over the *same* context.

**DE features are computed from raw EEG:**
- SEED-IV's pre-smoothed features could leak temporal information, so they are not used.
- Features are z-scored per subject-session.

**ΔE splice test:**
- Labels are constant within a clip, so natural change points have no ground truth.
- So I join the end of one clip to the start of the next. This gives known cuts where the emotion changes and cuts where it doesn't.
  - Every cut also has a film cut, so a mere change in the input isn't enough to pass.
- **Score:** net change D(k) = ‖E(c−1+k) − E(c−1)‖, k windows after cut c.
- **Measure:** AUC per subject.

**RQ2 measures:**
- dwell time (mean run length of the top state);
- persistence (dwell ÷ dwell of the same sequence time-shuffled);
- transitions per minute;
- onset (time until the clip label is held for 10 s);
- normalised entropy;
- overlap (fraction of windows where the 2nd state > θ = 0.3).

Validity is tested with inter-subject correlation (ISC: leave-one-out, circular-shift null).

**Channel-group occlusion:**
- **Groups:** frontal 14, central 21, temporal 6, parietal 9, occipital 12, left/right posterior 9 each.
- Each group is set to 0 (its mean after z-scoring).
- Compared with occluding the same number of random channels (10 random sets).

**Patch maps (MaskCLIP-style):**
- **Projection:** the last block's value projection → output projection → post-LayerNorm → visual projection, which puts each of the 7×7 patches into CLIP space.
- **Map:** m_q(j) = cos(q, p_j).
- **Queries:**
  - the EEG prediction;
  - shuffled EEG (another trial);
  - the mean EEG prediction;
  - the class-name text;
  - the image's own embedding (ceiling).
- **Alignment:** r(Δ_q, Δ_text) after subtracting the mean-query map.

**Planned for RQ3:**
- an object-location test with ILSVRC bounding boxes: map mass inside the box, the pointing game, and decoding object position from EEG;
- a learned EEG → patch cross-attention head.

**Integration (O6):**
- the existing path: refinement → IP-Adapter → SD 1.5;
- if feasible, also the ATM-S two-stage generator with ViT-H/14 embeddings.

---

## 10 · Datasets and evaluation strategy

**On slide:**

**Datasets:**
- SEED-IV: 15 subjects, 62 channels, 3 sessions × 24 film clips, 4 emotions, clip-level labels;
- EEG-ImageNet: 16 subjects, 62 channels, 63,850 trials, 80 classes, 1000 Hz;
- ILSVRC images and bounding boxes, for the spatial tests.

| Level | Metrics | Controls |
|---|---|---|
| Temporal emotion (RQ1/RQ2) | LOSO accuracy, κ, ΔE AUC at known change points, persistence, inter-subject correlation | Permuted-label model; raw-feature floor; 5 seeds |
| Spatial attribution (RQ3/RQ4) | Occlusion drop, map alignment, object-box overlap | Random channels/patches; shuffled EEG; image ceiling |
| Reconstruction | CLIP / LPIPS 2-way, held-out retrieval, FID | Noise conditioning; true-image ceiling |
| Affective alignment | κ against **validated** affect ratings (not zero-shot CLIP) | Chance from the label distributions; noise |

**Splits:**
- held-out trials, never used for checkpoint selection;
- leave-one-subject-out (LOSO) for emotion;
- block-aware splits for EEG-ImageNet.

**Say:**
> "Two datasets. SEED-IV for emotion, because its labels are validated. EEG-ImageNet for images.
> For every level there is a metric and a control. Temporal emotion is measured under leave-one-subject-out against a model trained on shuffled labels. Spatial maps are compared against random channels and shuffled EEG. Reconstruction sits between noise conditioning and the true image. Affective alignment will be measured against human affect ratings, not CLIP.
> One more thing about EEG-ImageNet: each class is shown as one block of 50 consecutive images. A random split can leak block information, so I also report block-aware splits.
> The evaluation matters as much as the model. The 41% retrieval came from leakage, and the 52.5% emotion number was matched by noise."

**If asked:**
- **Statistics:**
  - Wilcoxon signed-rank tests across subjects (16 for EEG-ImageNet, 15 for SEED-IV), paired against the relevant control;
  - the number of subjects above chance or the control;
  - mean ± SD over seeds;
  - permutation tests for ISC.
- **2-way identification:** is the reconstruction closer to its own stimulus than to another one? Chance is 50%.
- **FID at small n is biased upward,** so it is reported next to real-vs-real FID at the same n.
- **EEG-ImageNet has no channel names.** I verified the SEED-IV channel order from the data:
  - physical distance vs. signal correlation: r = −0.90 (random orders ≈ 0);
  - nearest-neighbour test: 98%.

---

## 11 · Progress so far (preliminary results)

**On slide:**

| RQ | Result | Status |
|---|---|---|
| RQ1, temporal context | Transformer 61.2% vs. causal smoothing 57.5% per window (+3.7 points, p = 0.005, 5/5 seeds, 14/15 subjects); +4.8 points per clip | Holds |
| RQ1, ΔE(t) | At known emotion changes (spliced clips), ΔE separates change from no change: AUC 0.63 (vs. 0.53 for the permuted model, 0.49 for raw EEG), but only after ~20–30 s | Partly |
| RQ2, persistence and overlap | Measures mostly reflect the decoder's smoothing; one clip label is too coarse | Needs continuous ratings |
| RQ3, channels | Occluding occipital channels costs 4.5 points vs. 1.7 for random ones; parietal 3.0 vs. 1.3; frontal and central less than random | Holds |
| RQ3, image regions | EEG shifts patch maps toward the right class (0.185 vs. 0.104, p = 2e-4); object-location test pending | Seed |
| RQ4, time | Decoding depends on 96–384 ms after onset, peaking at 144–192 ms over occipital channels: the visual evoked response | Seed |
| Block-design check | Holding out whole blocks (zero-shot): 2-way between classes drops from 64.0% to 56.7% (p = 4e-4) but stays above chance in 16/16 subjects; within-block decoding unchanged | Holds, reduced |

**Figure:** `f4_rq1_temporal.png` (RQ1) and `f5_rq1_splice_delta_e.png` (ΔE).

**Say:**
> "Here is where things stand.
> The strongest new result is RQ1. With five random seeds and fifteen held-out subjects, the causal Transformer beats smoothing with the same 32-second context by 3.7 points per window and 4.8 per clip. Plain smoothing actually lowers clip accuracy, so the gain is not just averaging.
> For ΔE, I built known change points by splicing clips. Only the Transformer's ΔE separates emotion changes from same-emotion cuts beyond both controls, with AUC 0.63. But it takes 20 to 30 seconds.
> RQ2 is a negative design result. With one label per clip, how long a state lasts depends only on how much the model smooths. So RQ2 needs continuous ratings.
> On the spatial side, occluding occipital and parietal channels hurts much more than random channels. In time, decoding depends on 96 to 384 milliseconds after onset, peaking at 144 to 192, which is the visual evoked response. So the encoder reads visual cortex at visual latencies, and that is the precondition for RQ3 and RQ4.
> Finally, holding out whole blocks halves the margin over chance, but decoding stays above chance in every subject."

**If asked:** see backups B6–B9.

**On the RQ4 0–48 ms effect:**
- There is a small effect before visual signals can reach cortex: +0.55 points, p = 4e-4.
- This likely reflects leftover activity from the previous image in a same-class block. That bin is also the baseline window.
- Treat it as a block-design side effect, not visual signal.

**On the right-hemisphere bias:**
- Right posterior channels cost 1.2 points more than left (13/16 subjects, p = 0.013).
- This is a single analysis, so treat it as a hypothesis.

**On the patch maps:**
- Maps are linear in the query, so *any* query that decodes the class moves the map toward the class.
- This shows semantic content landing on the right patches. It does not yet show that EEG knows *where* the object is. The bounding-box test does that.

---

## 12 · Work plan, next steps and conclusion

**On slide:**

| Phase | Work | Status |
|---|---|---|
| I | Literature review, datasets, reproduction of ARISE | **Done** (re-validated, with controls; external baseline reproduced) |
| II | Temporal segmentation, window representations | **Done** (2 s windows, 32 s context) |
| III | Temporal emotion: transitions, persistence, overlap | **In progress** (RQ1 holds; RQ2 needs data) |
| IV | EEG–image cross-attention, region attribution | **Started** (channels, time, class maps) |
| V | Integration with the reconstruction pipeline | Planned |
| VI | Evaluation, ablations, thesis writing | Planned |

**Next steps:**
1. Valid affect ground truth: stimuli with human affect ratings (OASIS / IAPS), or a small rating study of stimuli and reconstructions.
2. A dataset with continuous valence/arousal ratings, for RQ1/RQ2 within a clip.
3. Object-location test with ILSVRC bounding boxes (RQ3), then time × region (RQ4).
4. Integrate temporal and spatial embeddings into generation (O6) and evaluate (O7). Compare with the ATM-S generation stage.

**Conclusion:**
- ARISE is now a properly controlled baseline.
- The temporal extension already shows a robust gain.
- The spatial track has its preconditions verified.
- **Contribution:** *time-, emotion- and region-aware EEG-to-image reconstruction, with evaluation that a noise input cannot pass.*

**Say:**
> "Phases I and II are done. Phase III is in progress: RQ1 holds and RQ2 needs better data. Phase IV has started.
> Next, there are two data needs that set the pace. The first is valid affect ground truth, meaning images with human affect ratings like OASIS, or a small human rating study. The second is a dataset with continuous emotion ratings over time. In parallel, I run the bounding-box location test for RQ3, then time-by-region for RQ4, and finally integrate everything into reconstruction.
> To conclude: ARISE is now a properly controlled baseline, temporal modelling already gives a robust gain, and the spatial track has its preconditions verified. Thank you. I'm happy to take questions."

**If asked (risks and mitigations):**

| Risk | Mitigation |
|---|---|
| No paired EEG + affect-rated image dataset | Continuous-rating affect dataset for RQ1/RQ2; small human rating study for reconstructions |
| Spatial signal in EEG too weak | Report it as a controlled negative result; fall back to class-level and time-level attribution |
| Block confound | Report block-aware splits for all EEG-ImageNet results |
| Compute (shared single GPU) | Fixed small recipes, cached features, CPU-only analyses where possible |

---

# Backup slides (show only if asked)

## B1 · The emotion metric has no signal

| Measurement | Accuracy | Chance-expected | κ |
|---|---|---|---|
| s4 baseline, 55,925 trials | 41.97% | 41.94% | 0.0004 |
| V2b reconstructions, all 16 subjects | 35.2% | 35.4% | −0.004 |
| Subject 8 headline | 52.5% (p = 0.20 vs. 42%) | — | — |
| Subject 8, pure-noise conditioning | **52.5%** | — | — |
| Subject 8, true stimulus embedding (ceiling) | — | — | −0.06 |

**Figure:** `f1_kappa_emotion_vs_rq1.png`.

**Say:**
> "The 42% baseline is exactly what the two label mixes give by chance. Noise reproduces the 52.5% headline.
> Even the true stimulus embedding, which is perfect decoding, is at chance, so no encoder improvement could ever show up in this metric.
> On SEED-IV, where labels are validated, kappa is clearly above zero, so the measurement approach itself works."

**More:**
- On SEED-IV, kappa is 0.25–0.40 for real labels and ≈ 0 for permuted labels.
- Cross-subject 35.2% being "below 42%" is a label-distribution artefact: generated images are almost never labelled Negative.

## B2 · Why both emotion labellers fail

| Labeller | Test | Result |
|---|---|---|
| Brain labels (s2) | Agreement across 16 subjects viewing the same images | Split-half r = −0.018; Fleiss κ = −0.004. Labels track subject/session drift, not the image |
| Image labels (s3) | CLIP valence vs. human word-valence norms (Warriner et al.) | ρ = −0.05 over 69 classes, p = 0.67. "Missile", "revolver", "shark" get 0–6% Negative |

**Say:**
> "Everyone saw the same images, so a real stimulus-driven label must replicate across subjects. It doesn't.
> The SEED-IV classifier gets 68% leave-one-subject-out on SEED-IV but doesn't transfer from film watching to image viewing, which matches Lan et al. 2019.
> CLIP's emotion labels don't follow human ratings either. Fixing only one side wouldn't help."

## B3 · Content fidelity and low-level metrics

| Metric | ARISE (V2b, 16 subjects × 40 trials) | Noise floor | True-image ceiling |
|---|---|---|---|
| CLIP 2-way | **58.6% ± 3.5%** (16/16 > 50%, p = 7e-8) | 51.9% | 98.4% |
| LPIPS 2-way | **54.0% ± 3.3%** (p = 2e-4) | 50.4% | 77.3% |
| Pixel correlation | −0.003 (n.s.) | 0 | — |
| FID (570 images) | 149.3 | — | real vs. real, same n: 60.1 |

**Figure:** `f2_content_fidelity_controls.png`.

**Say:**
> "Unlike the emotion metric, this one passes its controls: noise is at chance, the true image near 100%.
> ARISE is much closer to the floor than the ceiling. Conditioning on the *true class* already gives about 95%, so the bottleneck is decoding from EEG, not the generator.
> Pixel correlation is zero, which is expected: IP-Adapter conditions on a global CLIP vector with no layout."

**More:**
- Low-level metrics used real ILSVRC-2012 pixels for 18 of the 20 generation classes. Two classes aren't in ImageNet-1k.
- Each subject keeps 35–36 of 40 trials.

## B4 · Retrieval leakage and the refinement collapse

| Held-out retrieval (mean of 16 subjects) | Value | Chance |
|---|---|---|
| 200-way top-1 | 2.7% | 0.5% |
| 200-way top-5 | 10.0% | 2.5% |
| 2-way | 66.6% | 50% |
| Same encoder on *training* trials, top-1 | 44.7% | 0.5% |

All held-out results are above chance (p ≤ 8e-4).

| Refinement net, on trials held out from both models | Value |
|---|---|
| Refined cosine to target | 0.673 (raw encoder 0.143) |
| Constant mean-vector predictor | **0.714** |
| Mean pairwise cosine between predictions | 0.73 refined vs. 0.02 raw (collapse) |
| Held-out 2-way retrieval | 66.0% raw → 60.7% refined (p = 1e-4) |

**Figure:** `f3_retrieval_heldout_vs_train.png`.

**Say:**
> "The s9 evaluation sampled its 400 test trials from all trials, so about 90% were training trials. I rebuilt the exact split, verified for all 16 subjects, and re-tested.
> For refinement, a constant vector scores higher than the refiner, and refined outputs are nearly identical to each other. That's collapse to the dataset mean.
> The design rule, raw encoder for retrieval, still holds, but the cosine gain should not be cited."

## B5 · Reproduced external baseline (ATM-S)

| Held-out, mean of 16 subjects | ARISE s5 | Official ATM-S | Chance |
|---|---|---|---|
| 200-way top-1 | 2.7% | 1.9% | 0.5% |
| 200-way top-5 | 10.0% | 7.8% | 2.5% |
| 2-way | 66.6% | 64.0% | 50% |
| 80-way class top-1 | 6.9% | 4.9% | 1.25% |
| Training-trial top-1 | 44.7% | 92.0% | 0.5% |

**Say:**
> "I vendored the official MIT-licensed ATM-S code with three marked shape changes (62 channels, 126 samples, 512-d output) and trained it with its official recipe on the same split.
> ARISE is on par. Its small lead (2-way p = 0.004) is partly because its checkpoints were selected on the held-out set.
> ATM-S overfits heavily, at 92% on training trials. Its generation stage needs ViT-H/14 embeddings and is future work."

## B6 · RQ1 full results

**SEED-IV, 3 classes, 15-fold LOSO, 5 seeds:**

| Model | Window accuracy | Clip accuracy |
|---|---|---|
| Permuted (floor) | 33.6% | 34.9% |
| Independent | 51.6% | 61.8% |
| Causal smoothing (32 s) | 57.5% | 60.0% |
| **Causal Transformer (32 s)** | **61.2% ± 0.3** | **64.7%** |
| Transformer, 5-seed ensemble | 62.3% | 66.9% |

**Transformer vs. smoothing:**
- window: +3.7 points (p = 0.005; 14/15 subjects; every seed);
- clip: +4.8 points (p = 0.015; 13/15 subjects).

**Other checks:**
- Smoothing vs. independent at clip level: −1.8 points (p = 0.011).
- Valence-trajectory ISC: +0.155 for the Transformer vs. +0.005 for the permuted model.

**ΔE splice test** (660 emotion-change cuts, 375 same-emotion cuts). AUC 32 s after the cut:

| Model | AUC |
|---|---|
| Raw DE features (no model) | 0.486 |
| Permuted | 0.525 |
| Independent | 0.541 |
| Smoothed | 0.577 (vs. permuted p = 0.12) |
| **Transformer** | **0.626** (14/15 subjects; vs. permuted +0.10, p = 0.003; vs. raw p = 2e-4) |

**Switch to the new label:**
- The share of cuts where the predicted state matches the new label rises from 0.23 before the cut to 0.53 after 32 s.
- The crossover is at about 11 windows (~22 s).

**Figure:** `f5_rq1_splice_delta_e.png`.

**Say:**
> "Raw EEG change does not separate the two kinds of cut, even though every cut has a film cut. So the signal comes from the learned emotion space, not from the cut itself.
> The limits: it is slow, the state switches in only about half the cuts, and natural changes within a clip are not validated yet."

## B7 · RQ2 persistence table

| Model | Mean dwell | Persistence ratio |
|---|---|---|
| Permuted | 4.8 s | 1.15 |
| Independent | 7.5 s | 1.22 |
| Transformer | 44.7 s | 3.37 |
| Smoothed | 54.6 s | 4.15 |

- **Persistence:** set by the decoder's smoothing, not by the viewer.
- **Transitions:** timing replicates across subjects, but most strongly for the *permuted* model (ISC +0.083). This is the film's effect on EEG, not emotion.
- **Overlap:** the one candidate signal is shared uncertainty. Entropy ISC for smoothed beats permuted (p = 0.007); it is not significant for the Transformer.
- **Onset:** the Transformer reaches the clip label after 15.5 s on average, and never in 18% of clips.
- **Verdict:** H2 is falsified with clip labels. This is a design result, not a dead end.

## B8 · RQ3 channel occlusion and patch maps

**Channel occlusion.** Drop in held-out 2-way retrieval; baseline ≈ 67%.

| Channels occluded | Drop | Random, same count | p |
|---|---|---|---|
| Occipital (12) | **4.5 pts** | 1.7 | < 1e-4 |
| Parietal (9) | **3.0 pts** | 1.3 | 2e-4 |
| Frontal (14) | 1.2 pts | 2.1 | less than random |
| Central (21) | 2.2 pts | 3.3 | less than random |

**Patch maps:** 1,403 held-out trials with stimulus images on disk (848 of 3,504 images).

**Instrument checks pass:**
- patch-pooled vs. cached CLIP embedding: cosine 0.997;
- image vs. own class name 0.351, vs. random class name 0.231.

| Query | Alignment with class-name map |
|---|---|
| EEG prediction | **0.185** (14/16 subjects, p = 2e-4) |
| EEG from another trial | 0.104 |
| Image's own embedding (ceiling) | 0.822 |

**Say:**
> "The encoder relies on visual cortex, not on frontal eye or muscle artefacts. EEG moves the patch map toward the right class. But because maps are linear in the query, this shows *what*, not yet *where*. The bounding-box test answers *where*."

## B9 · Block-design check

EEG-ImageNet shows each class as one block of 50 consecutive images, and 98% of consecutive trials share a class.
- A random split therefore puts test trials in the same blocks as training trials (the Li et al., TPAMI 2021 concern).
- So I retrained under two splits of equal test size: 5 folds per subject, a fixed 40 epochs, no checkpoint selection.

| 16 subjects × 5 folds | Random split | Block split (16 whole classes held out = zero-shot) |
|---|---|---|
| 2-way, different-class pairs | 64.0% ± 3.6 | **56.7% ± 3.6** (16/16 > 50%, p = 3e-5) |
| 2-way, same-class pairs | 53.7% ± 1.6 | 53.4% ± 1.5 (16/16 > 50%, p = 4e-4) |
| Class top-1 | 4.6% (80-way; chance 1.25%) | 8.9% (16-way; chance 6.2%; 15/16, p = 5e-4) |

**Between-class 2-way:**
- drops 7.3 points (lower in 16/16 subjects, p = 4e-4);
- about half the margin over chance (14 → 6.7 points) is block-related *or* class-specific.

The two causes can't be separated here, because holding out blocks also holds out classes.

What remains generalises to unseen blocks *and* unseen classes in every subject.

**Same-class (within-block) decoding is unchanged** (p = 0.12), so it doesn't rely on shared blocks.

Random-split numbers are therefore upper bounds.

## B10 · Implementation

| Item | Detail |
|---|---|
| Software | Python 3, PyTorch 2.x, HuggingFace Transformers (CLIP ViT-B/32), diffusers (SD 1.5 + IP-Adapter), MNE, SciPy |
| Hardware | A single shared GPU |
| Encoder training | AdamW, lr 3e-4, weight decay 1e-4, 5-epoch warm-up + cosine, batch 512, gradient clipping 1.0, 40 epochs |
| Seeds | Fixed seeds; RQ1 repeated with 5 seeds |
| Reproducibility | Each experiment is a numbered script with its configuration at the top and results saved as JSON |

**Experiment scripts:**

| Script | Purpose |
|---|---|
| s13b, s13c | Chance-corrected agreement; label-source diagnostics |
| s14, s17 | CLIP fidelity with controls; LPIPS, PixCorr, FID |
| s15, s20 | RQ1 temporal models; 5 seeds and ΔE splice test |
| s16 | Held-out retrieval and reproduced ATM-S |
| s18 | Refinement net on held-out trials |
| s21 | RQ2 persistence and overlap |
| s22 | RQ3 channel occlusion and patch maps |
| s23 | RQ4 time-bin occlusion |
| s24 | Block-design check |

---

# Likely questions and answers

**Q1. Your synopsis says 52.5% emotion accuracy. Now you say it's invalid. Which is it?**
- The 52.5% is what Project-II reported.
- When I re-tested it with chance correction, κ was ≈ 0, and feeding pure noise into the same pipeline also gives 52.5%.
- So the number is real, but it is not evidence of emotion preservation.
- That finding is why the dissertation measures emotion only where labels are validated (SEED-IV now, human-rated images next).

**Q2. If the emotion side of ARISE doesn't work, what is left of "affective" reconstruction?**
- What failed is the *instrument*, the two labellers, not necessarily the idea.
- Even perfect decoding scores at chance with these labels, so they could never show preservation either way.
- The dissertation replaces them:
  - temporal emotion modelling on SEED-IV, which already works (RQ1);
  - human-rated affective images (OASIS / IAPS) or a human rating study for the reconstructions.

**Q3. Why SEED-IV for RQ1/RQ2 but EEG-ImageNet for RQ3/RQ4? Aren't these two separate projects?**
- Each question needs valid ground truth. Emotion labels are valid on SEED-IV but not on EEG-ImageNet. Image regions only exist on EEG-ImageNet.
- The modules are developed separately and then integrated (O6). Both use 62-channel EEG in the same channel order.
- The planned link is a dataset or study with both affect ratings and images.

**Q4. SEED-IV has 4 emotions; why do your tables say 3 classes?**
- ARISE maps them to 3: happy → positive, neutral, and sad + fear → negative.
- This matches the positive / neutral / negative scheme of the image side.
- Chance for 3 classes is ~33%, and the permuted model sits at 33.6%.

**Q5. 61% accuracy is low compared with the 85% reported for SEED-IV.**
- The 85% figures are typically subject-dependent or use the dataset's pre-smoothed features.
- I use leave-one-subject-out, meaning the test person is never seen in training, which is much harder.
- I also compute features from raw EEG so that no temporal smoothing leaks in.
- Under those conditions, cross-subject numbers in the 50–70% range are typical.
- The point of RQ1 is the *gain* from learned context under a fair comparison, not the absolute number.

**Q6. Isn't the Transformer just smoothing more?**
- No, and that is exactly the comparison made.
- The smoothing baseline uses the *same* 32 s context. The Transformer beats it by 3.7 points per window and 4.8 per clip.
- Plain smoothing actually *lowers* clip accuracy relative to the independent model (−1.8 points).

**Q7. How do you know ΔE detects emotion change and not just a change in the video?**
- In the splice test, every cut contains a film cut, but only some have an emotion change.
- Raw EEG feature change does not separate them (AUC 0.49).
- The permuted-label model barely does (0.53).
- Only the Transformer's ΔE does (0.63, p = 0.003 vs. permuted).
- So the signal is in the learned emotion space.

**Q8. Why does ΔE take 20–30 seconds?**
- The labels are per clip, so the model learns slow, clip-level states.
- Its 32 s causal context also needs time to fill with post-cut windows.
- Faster, within-clip detection needs continuous ratings, which is next step 2.

**Q9. Can EEG really say anything about image *regions*, given its poor spatial resolution?**
- That is an open question, and hypothesis H3 is designed to be falsifiable.
- Map mass inside the object's bounding box must beat a shuffled-EEG control, and object position must be decodable above chance.
- If it fails, that is a controlled negative result, and attribution falls back to class level and time level.
- The maps are statistical associations, not claims that an electrode encodes a patch.

**Q10. What evidence is there that the encoder isn't using eye movements or muscle artefacts?**
- Occluding frontal channels (eye) and central channels hurts *less* than occluding the same number of random channels.
- Occipital (−4.5 points) and parietal (−3.0) hurt far more than random.
- In time, the critical window is 96–384 ms, peaking at 144–192 ms: the N1/P2 visual components.

**Q11. EEG-ImageNet has no channel names. How do you know which channel is occipital?**
- I assumed the SEED-IV 62-channel order and verified it from the data.
- Physically close electrodes have the most correlated signals: r = −0.90 between distance and correlation, vs. ≈ 0 for random orders.
- Each channel's most correlated partner is a physical neighbour in 98% of cases.

**Q12. What is the block-design problem and does it invalidate your results?**
- Each class is shown as one block of 50 consecutive images, so a random split can let a decoder use slow block-specific signals.
- This is the problem that undermined the Spampinato dataset (Li et al., TPAMI 2021).
- When I hold out whole blocks:
  - between-class 2-way drops from 64.0% to 56.7%, so about half the margin is block-related or class-specific;
  - but it stays above chance in all 16 subjects;
  - within-block decoding is unchanged.
- So decoding is real but smaller. Random-split numbers are upper bounds, and all future EEG-ImageNet results report both splits.

**Q13. Why is retrieval so much lower than ATM's 28.6% on THINGS-EEG?**
- The datasets differ.
- THINGS-EEG has many repetitions per test image, which are averaged. EEG-ImageNet test trials are single trials.
- The official ATM-S code on *our* split gets 1.9% top-1, vs. ARISE 2.7%, so ARISE is on par under identical conditions.

**Q14. Why not just use a better emotion classifier on EEG-ImageNet?**
- The brain labels don't replicate across subjects who saw the same image (r = −0.02). There is no stable stimulus-driven emotion signal for a classifier to learn there.
- ImageNet images are mostly emotionally neutral. Literature suggests affect-rich stimuli are needed (Kragel 2019; Hajcak 2010).

**Q15. What datasets will you use for the next steps?**
- **Affect ground truth:** OASIS (900 openly licensed images with valence/arousal norms from 822 raters), or IAPS, ideally with EEG; or a small human rating study of stimuli and reconstructions.
- **Continuous ratings:** a dataset with time-resolved valence/arousal annotation.
- **Spatial:** ILSVRC bounding boxes for the EEG-ImageNet classes.

**Q16. What is your main contribution so far?**
1. A re-validation protocol (chance, floor, ceiling, held-out data, significance) that exposed three invalid claims and confirmed a real content signal.
2. A reproduced external baseline.
3. A temporal Transformer that robustly improves cross-subject emotion decoding, plus a splice test that gives ΔE known ground truth.
4. Groundwork for spatial attribution: channel-order verification, channel and time occlusion, and the block-design check.

**Q17. How will you know O6 (integration) worked?**
- Reconstructions with the time- and region-aware embeddings must beat the current ones on CLIP/LPIPS 2-way and held-out retrieval.
- They are measured between the noise floor and the true-image ceiling, under both random and block-aware splits.
- Affect is measured against human ratings, not CLIP.

**Q18. What is a "noise floor" exactly?**
- The same pipeline run with pure Gaussian noise in place of the EEG embedding, or a model trained on shuffled labels.
- Any result that noise can match is not evidence.

**Q19. What if the panel asks about the SIGGRAPH rejection?**
- The reviewers asked for:
  - significance tests;
  - standard reconstruction metrics (CLIP, LPIPS, FID);
  - a reproduced external baseline.
- All three were done in Phase I. Doing them is what exposed the invalid claims, so the rejection improved the work.

---

# Glossary

| Term | Meaning |
|---|---|
| EEG | Electroencephalography: scalp electrodes measuring cortical electrical activity |
| CLIP | Contrastive Language–Image Pre-training. Maps images and text to a shared embedding space. ViT-B/32 gives 512-d vectors and a 7×7 patch grid |
| InfoNCE | Contrastive loss: pulls each EEG embedding toward its own image embedding and away from the others in the batch |
| ATM / ATM-S | Adaptive Thinking Mapper (Li et al., NeurIPS 2024): EEG encoder aligned to CLIP; the S variant is the encoder used here |
| IP-Adapter | Adapter that conditions Stable Diffusion on an image embedding instead of (or alongside) text |
| SD 1.5 | Stable Diffusion v1.5, a latent diffusion image generator |
| DE | Differential entropy: log-variance of the band-passed signal. Standard SEED features, 5 bands × 62 channels |
| LOSO | Leave-one-subject-out: train on 14 subjects, test on the 15th, repeated 15 times |
| Cohen's κ | Agreement corrected for chance: 0 = chance, 1 = perfect |
| Fleiss κ | κ generalised to many raters (here, subjects) |
| 2-way identification | Is the output closer to its own target than to a random other one? Chance 50% |
| Top-k retrieval (200-way) | Is the true image among the k closest of 200 candidates? Chance = k/200 |
| LPIPS | Learned perceptual image patch similarity (lower = more similar) |
| FID | Fréchet Inception Distance between image sets (lower = closer to real) |
| PixCorr | Pixel-level correlation between reconstruction and stimulus |
| Noise floor | The pipeline run on pure noise; the minimum any real result must beat |
| Ceiling | The pipeline run on the true stimulus; the best possible score |
| Permuted model | Trained on shuffled labels; shows what structure exists without real labels |
| ISC | Inter-subject correlation: does a time course replicate across people watching the same stimulus? |
| ΔE(t) | Change in the emotion representation between consecutive windows |
| Splice test | Joining two clips to create known change points for testing ΔE |
| Dwell / persistence | How long the top emotion state lasts; persistence = dwell ÷ dwell after time-shuffling |
| Occlusion | Zeroing a group of channels or a time bin and measuring the drop in performance |
| MaskCLIP | A way to read CLIP's patch tokens in the shared image–text space, giving dense maps |
| Block design | Showing all images of one class consecutively in one block, which can confound decoding |
| Zero-shot split | Test classes never seen in training |
| N1 / P2 | Visual evoked EEG components at roughly 150–250 ms after image onset |
| Wilcoxon signed-rank | Non-parametric paired test across subjects |
| Refinement collapse | Outputs converge to the dataset mean: high average cosine, low discriminability |

---

# Numbers cheat sheet (memorise these)

| Topic | Number |
|---|---|
| Subjects | SEED-IV 15 · EEG-ImageNet 16 |
| EEG-ImageNet | 63,850 trials · 3,504 images · 80 classes · 62 channels · 1000 Hz → 250 Hz · 0–500 ms |
| Emotion baseline | 42.0% = chance 41.94%, κ = 0.0004 (55,925 trials) |
| Noise at Sub 8 | 52.5% (same as the headline) |
| Labeller validity | brain r = −0.02 across subjects · CLIP ρ = −0.05 vs. human valence |
| Retrieval held out | top-1 2.7% (chance 0.5%) · top-5 10.0% · 2-way 66.6% · train trials 44.7% |
| Refinement | 0.673 vs. constant 0.714 · pairwise 0.73 vs. 0.02 · retrieval 66.0 → 60.7% |
| CLIP 2-way | 58.6% (16/16, p = 7e-8) · noise 51.9% · ceiling 98.4% |
| LPIPS 2-way | 54.0% · ceiling 77.3% |
| FID | 149.3 vs. real-real 60.1 |
| ATM-S | top-1 1.9% · 2-way 64.0% · train 92% |
| RQ1 | Transformer 61.2% vs. smoothing 57.5% (+3.7, p = 0.005) · clip +4.8 (p = 0.015) · floor 33.6% |
| ΔE | AUC 0.626 vs. permuted 0.525 vs. raw 0.486 · ~20–30 s delay · 660 / 375 cuts |
| RQ2 | dwell 4.8 s (permuted) → 54.6 s (smoothed): set by the decoder |
| RQ3 channels | occipital −4.5 vs. random −1.7 · parietal −3.0 vs. −1.3 |
| RQ3 maps | 0.185 vs. 0.104 (p = 2e-4) · ceiling 0.822 |
| RQ4 time | 96–384 ms significant · peak 144–192 ms |
| Channel order check | r = −0.90 · neighbour test 98% |
| Block check | 64.0% → 56.7% (p = 4e-4) · 16/16 above chance · within-block 53.7% vs. 53.4% |

---

# Key references (for slide footers or questions)

**Visual decoding and reconstruction:**
- **ATM:** Li et al., "Visual decoding and reconstruction via EEG embeddings with guided diffusion," NeurIPS 2024.
- **DreamDiffusion:** Bai et al., ECCV 2024.
- **NICE:** Song et al., ICLR 2024.
- **UMind:** Xu et al., arXiv 2025.
- **MindEye:** Scotti et al., NeurIPS 2023.
- **CLIP:** Radford et al., ICML 2021.
- **Latent diffusion / Stable Diffusion:** Rombach et al., CVPR 2022.
- **IP-Adapter:** Ye et al., arXiv 2023.
- **MaskCLIP:** Zhou et al., ECCV 2022.

**Datasets:**
- **EEG-ImageNet:** Zhu et al., arXiv 2024.
- **SEED-IV:** Zheng et al., "EmotionMeter," IEEE Trans. Cybernetics 2019.
- **SEED:** Zheng and Lu, IEEE TAMD 2015.
- **DEAP:** Koelstra et al., IEEE TAC 2012.
- **OASIS:** Kurdi et al., Behavior Research Methods 2017.
- **IAPS:** Lang et al., 2008.

**Emotion EEG and affect:**
- **DE features:** Duan et al., IEEE NER 2013.
- **Cross-dataset emotion transfer:** Lan et al., IEEE TCDS 2019.
- **Affective ERPs:** Hajcak et al., Developmental Neuropsychology 2010.
- **Emotion schemas in visual cortex:** Kragel et al., Science Advances 2019.
- **Valence norms:** Warriner et al., Behavior Research Methods 2013.

**Evaluation and confounds:**
- **Block-design confound:** Li et al., "The perils and pitfalls of block design for EEG classification experiments," IEEE TPAMI 2021.
- **Cohen's κ:** Cohen, Educational and Psychological Measurement 1960.
- **LPIPS:** Zhang et al., CVPR 2018.
- **FID:** Heusel et al., NeurIPS 2017.
