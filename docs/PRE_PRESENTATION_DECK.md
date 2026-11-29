# Pre-Presentation — Slide Outline (12 slides, Markdown source)

**Dissertation title:** Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG.
**Built from:**
- `om_dissertation_synonpsis.pdf` (September 2026), for the story: ARISE → gap → RQs → objectives → method → plan;
- the re-validation and RQ results in `docs/MID_DISSERTATION_DECK.md` and `docs/MASTER_EXPERIMENT_TABLE.md`.

**Slide format:** each slide has on-slide content, a figure suggestion and **Say** (speaker notes).

**Figures you can reuse:**
- synopsis Figure 1 (existing ARISE framework);
- synopsis Figure 2 (proposed extension);
- `docs/figures/f2_content_fidelity_controls.png`, `f3_retrieval_heldout_vs_train.png`, `f4_rq1_temporal.png`, `f5_rq1_splice_delta_e.png`.

> **Watch out:** the synopsis abstract cites three numbers: 52.5% emotion accuracy, cosine 0.142 → 0.675, and 41.1% top-1. These are the numbers Phase I re-tested, and none of them holds as stated (slide 4). Present them only as "reported in Engineering Project-II", never as current results. A panel will respect you more for finding this yourself.

---

## 1 · Title

**Affective and Spatio-Temporal Reconstruction of Images from Scalp EEG**

Dissertation I: pre-presentation.

- Om Vishesh · Reg. No. 22190503038 · Integrated B.Tech–M.Tech CSE (ML & DS), 2022–27
- Guide: Dr. Kanojia Sindhuben Babulal, Asst. Professor
- Department of CSE, Central University of Jharkhand

**Say:** "My dissertation extends my Engineering Project-II, ARISE, from a static EEG-to-image system to one that reasons about *when* emotions change and *which* parts of the EEG relate to *which* parts of the image."

---

## 2 · Background: decoding images and emotions from EEG

- **EEG:**
  - non-invasive and cheap;
  - millisecond time resolution;
  - but noisy, and only indirectly related to what is seen.
- **Visual decoding has moved from classification to reconstruction:**
  - DreamDiffusion (Bai et al., NeurIPS 2023): EEG pre-training + CLIP supervision + diffusion.
  - ATM (Li et al., NeurIPS 2024): EEG encoder aligned to CLIP image embeddings, then guided diffusion.
- **Affective EEG:** DEAP and SEED / SEED-IV show that EEG carries emotional state.
- **The gap between them:** visual reconstruction and emotion recognition have been studied **separately**.

**Figure:** two columns, "visual decoding" and "affective EEG", with ARISE as the bridge.

**Say:** The field can decode *what* was seen. Separately, it can decode *how the person felt*. ARISE asked whether both can be done together.

---

## 3 · ARISE (Engineering Project-II): the starting point

**Pipeline (synopsis Figure 1):**
1. 62-channel EEG → ATM-based encoder → 512-d embedding, aligned with CLIP ViT-B/32 image embeddings (InfoNCE).
2. A refinement network corrects the embedding.
3. Stable Diffusion + IP-Adapter generates the image; the generator never sees the original image.
4. The affect branch has two labellers:
   - a SEED-IV emotion classifier labels the brain's emotion;
   - zero-shot CLIP labels the image's emotion.

   The two labels are compared.

**Data:**
- SEED-IV: 15 subjects, 62 channels, 4 emotions;
- EEG-ImageNet: 16 subjects, 63,850 trials, 3,504 images, 80 classes.

**As reported in Project-II:**
- emotion accuracy 52.5% vs. a 42% baseline;
- cosine 0.142 → 0.675;
- retrieval top-1 41.1%.

**Figure:** synopsis Figure 1.

**Say:** ARISE has a content half (EEG → CLIP → image) and an affect half (brain emotion vs. image emotion). The dissertation builds on this, so the first thing I did was check it carefully.

---

## 4 · Phase I: re-validating ARISE (what we upgraded)

The rule now: every number is reported next to **chance**, a **pure-noise floor** and a **true-image ceiling**, measured on **held-out trials** for 16 subjects with significance tests.

| Reported claim | Re-tested result | Verdict |
|---|---|---|
| Emotion accuracy 52.5% > 42% | Cohen's κ ≈ 0 everywhere; random noise also scores 52.5% | Metric has no signal |
| Retrieval top-1 41% | Test trials were ~90% training trials; held-out top-1 2.7% (chance 0.5%), 2-way 66.6% | Real but weak |
| Refinement cosine 0.142 → 0.675 | A constant "mean" vector scores 0.714; refinement lowers retrieval | Collapse, not gain |
| Reconstructions match the stimulus | CLIP 2-way 58.6% (16/16 subjects, p = 7e-8); ceiling 98% | Holds, weakly |
| Competitive with prior work | On par with the reproduced official ATM-S baseline | Holds |

**Root cause on the affect side:** neither labeller is valid on EEG-ImageNet.
- Brain labels don't agree across subjects who saw the same image (r = −0.02).
- CLIP image labels don't track human valence ratings (ρ = −0.05).

**Figure:** `f3_retrieval_heldout_vs_train.png` or `f2_content_fidelity_controls.png`.

**Say:**
- This is the "reproduction of the existing baseline" in Phase I of my work plan. It is also the upgrade: the pipeline now has proper controls, held-out evaluation and an external baseline.
- The content side is real. The emotion numbers can't support a claim, and this directly shapes how the dissertation is evaluated.

---

## 5 · Research gap

- Existing EEG-to-image systems judge only whether the output **matches the stimulus semantically**. They treat each EEG recording as **one static vector**.
- EEG is fundamentally **temporal**, yet nobody asks:
  - **when** an emotional state changes during viewing;
  - **how long** states last, and whether they **overlap**;
  - **which EEG channels** relate to **which image regions**;
  - **which time segments** drive those regions.
- **The evaluation gap (from Phase I):** affect claims need **validated** emotion ground truth and chance-corrected metrics.

**Gap statement:** no unified, *properly controlled* framework covers **time × emotion × EEG channels × image regions**.

**Say:** The synopsis gap stays the same. I add one line learned from Phase I: the framework also needs evaluation that a noise input can't pass.

---

## 6 · From ARISE to the dissertation: what changes

| | ARISE (Project-II) | Dissertation |
|---|---|---|
| EEG representation | One vector per trial | Sequence of ~2 s overlapping windows |
| Temporal modelling | None | Causal temporal Transformer over windows |
| Emotion output | One label per trial | Probabilities P(Eᵢ, t) over time: change, persistence, overlap |
| Spatial reasoning | Global embedding only | EEG ↔ image-patch cross-attention / attribution maps |
| Time × space | — | Time-resolved attribution: EEG(t, 62 ch) → image patch j |
| Evaluation | Raw accuracy | Chance, κ, noise floor, ceiling; held-out and subject-independent (LOSO) splits |
| Baselines | Internal only | Reproduced external baseline (ATM-S) |

**Figure:** synopsis Figure 2, with the new modules highlighted.

**Say:** The reconstruction backbone stays. The dissertation adds temporal, affective and spatial modules on top, plus an evaluation layer.

---

## 7 · Research questions

| RQ | Question | Core quantity |
|---|---|---|
| RQ1 | **When** does an emotional state change? | ΔE(t) = ‖E(t) − E(t−1)‖ from a temporal Transformer |
| RQ2 | **How long** do emotional states persist and overlap? | P(Eᵢ, t); overlap when P(Eᵢ, t) > θ and P(Eⱼ, t) > θ |
| RQ3 | **Which EEG signals** contribute to **which image regions**? | EEG ↔ patch cross-attention / attribution |
| RQ4 | **Which EEG time segments** contribute to **which image regions**? | EEG(t, 62) → ImagePatchⱼ |

Caveat from the synopsis: RQ3/RQ4 maps describe a learned statistical association. They are not proof that an electrode "encodes" a patch.

**Say:** RQ1 and RQ2 are temporal and affective. RQ3 and RQ4 are spatial and spatio-temporal.

---

## 8 · Objectives

- **O1:** Temporal representation of continuous EEG using overlapping windows.
- **O2:** Transformer-based temporal modelling to detect changes in affective representations.
- **O3:** Emotion persistence and overlap via multi-label / probabilistic prediction.
- **O4:** EEG–image spatial correspondence via cross-attention.
- **O5:** Time-resolved EEG-to-image-region attribution.
- **O6:** Integration of the temporal and spatial modules with the ARISE reconstruction pipeline.
- **O7:** Evaluation of temporal emotion modelling, spatial attribution, affective alignment and reconstruction, **each against chance, a floor and a ceiling**.

**Say:** O7 now explicitly includes controls, because of what Phase I found.

---

## 9 · Proposed methodology: how we solve it

**Figure:** synopsis Figure 2.

| Module | Method | Data |
|---|---|---|
| Temporal (O1, O2 → RQ1) | 2 s windows of differential-entropy features → causal Transformer with 32 s context → E(t); ΔE(t) marks transitions | SEED-IV (validated emotion labels) |
| Affective (O3 → RQ2) | Softmax / multi-label P(Eᵢ, t) → dwell time, transitions, onset, overlap above θ | SEED-IV now; continuous-rating dataset next |
| Spatial (O4 → RQ3) | CLIP ViT patch tokens (7×7) vs. EEG embedding: cross-attention maps, plus channel-group occlusion | EEG-ImageNet + stimulus images + bounding boxes |
| Spatio-temporal (O5 → RQ4) | 50 ms time-bin × channel-group occlusion → attribution tensor A ∈ ℝ^(T×62×N) | EEG-ImageNet |
| Integration (O6) | Feed time- and region-aware embeddings into the existing refinement → IP-Adapter → SD backbone | EEG-ImageNet |

**Design rules:**
- every module is tested on its own first, then integrated;
- every result is compared with a shuffled-label or permuted model, chance, and a ceiling.

**Say:** Each RQ uses the dataset where its ground truth is valid. That is why emotion timing (RQ1/RQ2) is studied on SEED-IV, and image regions (RQ3/RQ4) on EEG-ImageNet.

---

## 10 · Datasets and evaluation strategy

**Datasets:**
- SEED-IV: 15 subjects, 62 channels, 4 emotions, clip-level labels;
- EEG-ImageNet: 16 subjects, 63,850 trials, 80 classes;
- ILSVRC images and bounding boxes, for the spatial tests.

| Level | Metrics | Controls |
|---|---|---|
| Temporal emotion (RQ1/RQ2) | LOSO accuracy, κ, ΔE AUC at known change points, persistence, inter-subject correlation (ISC) | Permuted-label model; raw-feature floor; seeds |
| Spatial attribution (RQ3/RQ4) | Map alignment, occlusion drop, object-box overlap | Random channels/patches; shuffled EEG; image ceiling |
| Reconstruction | CLIP / LPIPS 2-way, held-out retrieval, FID | Noise conditioning; true-image ceiling |
| Affective alignment | κ against **validated** affect ratings (not zero-shot CLIP) | Chance from the label distributions; noise |

**Splits:**
- held-out trials, never used for checkpoint selection;
- leave-one-subject-out for emotion;
- block-aware splits for EEG-ImageNet (each class is shown in one block, which can leak between train and test).

**Say:** The evaluation matters as much as the model. Two specific lessons: the 41% retrieval came from leakage, and the 52.5% emotion accuracy was matched by noise.

---

## 11 · Progress so far (preliminary results)

| RQ | Result | Status |
|---|---|---|
| RQ1, temporal context | Transformer 61.2% vs. causal smoothing 57.5% per window (+3.7 points, p = 0.005, 5/5 seeds, 14/15 subjects); +4.8 points per clip | Holds |
| RQ1, ΔE(t) | At known emotion changes (spliced clips), ΔE separates change from no-change: AUC 0.63 (vs. 0.53 for the permuted model, 0.49 for raw EEG), but only after ~20–30 s | Partly |
| RQ2, persistence and overlap | Measures mostly reflect the decoder's smoothing. One clip label is too coarse | Needs continuous ratings |
| RQ3, channels | Occluding occipital channels costs 4.5 points vs. 1.7 for random ones; parietal 3.0 vs. 1.3; frontal and central less than random | Holds |
| RQ3, image regions | EEG shifts patch maps toward the right class (0.185 vs. 0.104, p = 2e-4); object-location test pending | Seed |
| RQ4, time | Decoding depends on 96–384 ms after onset, peaking at 144–192 ms over occipital channels: the visual evoked response | Seed |
| Block-design check | Holding out whole blocks (zero-shot): 2-way between classes drops from 64.0% to 56.7% (p = 4e-4), but stays above chance in 16/16 subjects; within-block image decoding unchanged | Holds, reduced |

**Figure:** `f4_rq1_temporal.png` (RQ1) and `f5_rq1_splice_delta_e.png` (ΔE).

**Say:**
- The strongest new result is RQ1: temporal context genuinely helps, and emotion change is detectable, though slowly.
- On the spatial side, the encoder reads visual cortex at visual-response latencies, which is the necessary precondition for RQ3/RQ4.

---

## 12 · Work plan, next steps and conclusion

| Phase | Work | Status |
|---|---|---|
| I | Literature review, datasets, reproduction of ARISE | **Done** (re-validated, with controls) |
| II | Temporal segmentation, window representations | **Done** (2 s windows, 32 s context) |
| III | Temporal emotion: transitions, persistence, overlap | **In progress** (RQ1 holds; RQ2 needs data) |
| IV | EEG–image cross-attention, region attribution | **Started** (channels, time, class maps) |
| V | Integration with the reconstruction pipeline | Planned |
| VI | Evaluation, ablations, thesis writing | Planned |

**Next steps:**
1. Valid affect ground truth: stimuli with human affect ratings, or a small rating study.
2. A dataset with continuous valence/arousal ratings for RQ1/RQ2 within a clip.
3. Object-location test with ILSVRC bounding boxes (RQ3), then time × region (RQ4).
4. Integrate the temporal and spatial embeddings into generation (O6) and evaluate (O7).

**Conclusion:**
- ARISE is now a properly controlled baseline.
- The temporal extension already shows a robust gain.
- The spatial track has its preconditions verified.
- The dissertation's contribution: *time-, emotion- and region-aware EEG-to-image reconstruction, with evaluation that a noise input cannot pass.*

**Say:** End on the plan: what's done, what's next, and the two data needs (affect ground truth, continuous ratings) that set the pace.

---

### Optional backup slides (if asked)

Ready-made in `docs/MID_DISSERTATION_DECK.md`:

| Topic | Slide |
|---|---|
| κ figure | 5 |
| Why both emotion labellers fail | 6 |
| Low-level metrics | 8 |
| Refinement collapse | 10 |
| ATM-S comparison table | 11 |
| ΔE splice details | 14 |
| RQ2 table | 15 |
