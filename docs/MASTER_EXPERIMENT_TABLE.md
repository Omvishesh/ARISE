# Master Experiment Table (plan.md §30)

Built 2026-11-25 from `docs/CHECKLIST_V2.md` (phase numbers in the last column). Every row reports its
chance/floor alongside the result. "Held-out" means trials the model in question never trained on.

**Status key:** ✅ valid result · ⚠ result exists but the instrument or the setup is compromised · ❌ instrument fails · ⏳ future work

## B — Baseline encoder, refinement, generation (EEG-ImageNet, per-subject, 16 subjects)

| ID | Question | Model | Split | Main metric | Result | Chance / floor | Status | Phase |
|---|---|---|---|---|---|---|---|---|
| B0 | Can EEG identify the viewed image? | ARISE s5 (ATM reimpl.) | s5 held-out (10%) | 200-way top-1 / top-5 / 2-way | **2.7% / 10.0% / 66.6%** | 0.5% / 2.5% / 50% | ✅ (p ≤ 8e-4) | 16 |
| B0-leak | (same, as previously reported) | ARISE s5 | training trials (s9) | 200-way top-1 | 41.0% → re-measured 44.7% | 0.5% | ⚠ train-set leakage | 9, 16 |
| B0-ext | Reproduced external baseline | official ATM-S (Li et al. 2024) | same s5 held-out split | 200-way top-1 / 2-way | 1.9% / 64.0% (train top-1 92%) | 0.5% / 50% | ✅ ARISE ≥ ATM-S (2-way p = 0.004) | 16 |
| B0-cls | Class decoding | ARISE s5 | s5 held-out | 80-way class top-1 | 6.9% (ATM-S 4.9%) | 1.25% | ✅ | 16 |
| B0-block | Does decoding survive held-out blocks (block-design confound)? | s5 recipe retrained, fixed 40 epochs | random-trial vs. whole-block (zero-shot) 5-fold | different-class / same-class 2-way | random 64.0% / 53.7% → block **56.7%** / 53.4% (diff. p = 4e-4; block > 50% in 16/16, p = 3e-5); zero-shot 16-way class 8.9% | 50% / 50% / 6.2% | ✅ partly block-related, rest generalizes | 24 |
| B1 | Does the refinement net (ERN) help retrieval? | s5 + s5e | held out from both s5 and s5e | ~35-way 2-way | original 66.0% → refined **60.7%** (p = 1e-4) | 50% | ✅ refinement hurts retrieval | 18 |
| B1-cos | Does ERN improve cosine to target? | s5 + s5e | s5e held-out | cosine to target | 0.143 → 0.673 | **constant mean-embedding predictor 0.714** | ⚠ gain is collapse, not accuracy | 18 |
| B2-clip | Semantic fidelity of reconstructions | V2b (ERN → IP-Adapter → SD 1.5) | s10b trials (40/subject) | CLIP 2-way vs. own stimulus | **58.6% ± 3.5%** (16/16 subjects > 50%) | noise 51.9%, true image 98.4% | ✅ weak but real | 14 |
| B2-lpips | Perceptual fidelity | V2b | same | LPIPS 2-way | **54.0% ± 3.3%** (p = 2e-4) | noise 50.4%, true image 77.3% | ✅ weak | 17 |
| B2-pix | Pixel fidelity | V2b | same | PixCorr | −0.003 (n.s.) | 0 | ✅ no signal (expected for IP-Adapter) | 17 |
| B2-fid | Distributional fidelity | V2b | 570 pairs | FID | **149.3** | real-vs-real at same n: **60.1** | ✅ off-distribution | 17 |
| B2-class | Class of generated image | V2a / V2b | s10 / s10b trials | CLIP class accuracy (20-way) | 8.3% / 6.7% | 5%; class-oracle controls 55–75%, true image 68% | ✅ instrument valid, decoding weak | 10, 10b, 11 |

## A — Affect (emotion preservation)

| ID | Question | Model | Split | Main metric | Result | Chance / floor | Status | Phase |
|---|---|---|---|---|---|---|---|---|
| A0 | Stimulus-agreement baseline | s2 brain labels vs. s3 CLIP labels | 55,925 trials | accuracy / Cohen's κ | 41.97% / **κ = 0.0004** | chance-expected 41.94% | ❌ exactly chance | 4, 13b |
| A1 | Is brain emotion preserved in reconstructions? | V2b | 16 × 40 trials | accuracy / κ | 35.2% / **κ = −0.004** | chance-expected 35.4% | ❌ chance | 10b, 13b |
| A1-sub8 | Paper headline (Sub8) | V2b | 40 trials | accuracy | 52.5% (p = 0.20 vs. 42%) | **pure noise conditioning: 52.5%** | ❌ noise matches it | 11, 13 |
| A1-ub | Upper bound with perfect decoding | true stimulus embedding | Sub8, 28 trials | κ | −0.06 | 0 | ❌ ceiling at chance | 11 |
| A-diag-brain | Are s2 brain labels stimulus-driven? | SEED-IV classifier on EEG-ImageNet | 16 subjects × same images | inter-subject split-half r / Fleiss κ | r = −0.018 / κ = −0.004 | 0 | ❌ track subject drift, not image | 13c |
| A-diag-clip | Are s3 CLIP labels valid valence? | zero-shot CLIP | 69 classes | ρ vs. Warriner norms | −0.05 (p = 0.67) | 0 | ❌ no validity | 13c |
| A2 | Human-rated affective similarity | — | — | human ratings | — | — | ⏳ requires affectively rated stimuli + raters (plan.md §10–12) | — |

## T — RQ1: temporal emotion dynamics (SEED-IV, 15-fold LOSO)

| ID | Question | Model | Split | Main metric | Result | Chance / floor | Status | Phase |
|---|---|---|---|---|---|---|---|---|
| T0 | Floor | CNN, labels permuted in training | LOSO | window acc / κ | 32.4% / −0.018 | 33.6% | ✅ control passes | 15 |
| T1 | Independent windows | s1 CNN per 2 s window | LOSO | window acc / κ | 52.0% / 0.254 | 35.7% | ✅ | 15 |
| T1-s | Trivial temporal baseline | causal mean over 16 windows | LOSO | window acc / κ | 57.8% / 0.338 | 36.4% | ✅ | 15 |
| T2 | Does learned temporal context help? | CNN + causal Transformer (32 s) | LOSO | window acc / κ | **61.2% / 0.390** (5 seeds; vs. smoothed +3.7, p = 0.005, 5/5 seeds; clip +4.8, p = 0.015) | 36.3% | ✅ robust across seeds (Phase 15: one seed, 61.4%) | 15, 20 |
| T2-isc | Are trajectories stimulus-locked? | same | LOSO | valence ISC | +0.155 (Transformer), +0.088 (independent) | permuted +0.005 | ✅ | 15 |
| T2-ΔE | Is emotion *change* ΔE(t) meaningful? | same | LOSO | ΔE ISC | ≈ 0 (largest +0.022) | 0 | ❌ not validated within clip | 15 |
| T2-splice | Does ΔE detect a known emotion change? | same, 5 seeds | spliced consecutive clips (660 change / 375 same-label cuts) | AUC of net ΔE at 32 s | **0.626** (14/15 subjects; vs. permuted +0.10, p = 0.003) | permuted 0.525, raw EEG 0.486 | ✅ partly: Transformer only, slow (~20–30 s) | 20 |
| T3 | RQ2: persistence / transitions | all decoders, 5 seeds | LOSO | dwell, persistence ratio, ISC of transitions | dwell 5–55 s depending on smoothing; transition ISC permuted +0.083 ≥ models | permuted floor, shuffled time order | ❌ set by the decoder / film-driven, not emotional | 21 |
| T3-overlap | RQ2: overlap / mixed states | same | LOSO | ISC of entropy | smoothed +0.081 (vs. permuted +0.075, p = 0.007); Transformer n.s. | permuted +0.006 | ⚠ one candidate; needs continuous ratings | 21 |

## S / ST — RQ3, RQ4 (spatial attribution, spatio-temporal)

| ID | Question | Model | Dataset | Main metric | Result | Status |
|---|---|---|---|---|---|---|
| S0 | Which EEG channels drive content decoding? | s5 encoders, channel-group occlusion | EEG-ImageNet s5 held-out | 2-way drop vs. same-size random | occipital −4.5 pts (random −1.7, p < 1e-4), parietal −3.0 (−1.3, p = 2e-4); frontal/central < random (floor: random-channel occlusion) | ✅ reads visual cortex (Phase 22) |
| S1-seed | Does EEG move image patch maps toward the class? | s5 + CLIP patch maps (MaskCLIP) | 1,403 held-out trials with stimulus | r(Δ_eeg, Δ_text) | 0.185 vs. shuffled 0.104 (p = 2e-4, 14/16); ceiling 0.822 (floor: shuffled EEG) | ✅ semantic, not spatial (Phase 22) |
| S1 | RQ3: cross-attention attribution | — | paired EEG + affect-rated images | attribution | — | ⏳ affective version blocked on a paired affective dataset |
| S2 | RQ3: shuffled control | — | same | attribution | — | ⏳ |
| S2-box | Does the EEG map land on the object? / is object location decodable? | same + ILSVRC boxes | same | box mass, pointing game, location decoding | — | ⏳ blocked on ILSVRC box file (Kaggle credentials) |
| ST0 | Which time segments drive decoding, where? | s5 encoders, 50 ms × group occlusion | EEG-ImageNet s5 held-out | 2-way drop | peak 144–192 ms (−1.9 pts), occipital then parietal excess over random (p = 1e-4); small 0–48 ms effect | ✅ visual evoked response (Phase 23) |
| ST1 | RQ4: temporal + spatial | — | same | region/time | — | ⏳ |
| ST2 | Final: full ARISE extension | — | same | all metrics | — | ⏳ |

## One-paragraph reading

The **content** side of ARISE works but is weak, and it passes its controls: held-out retrieval is above chance
(2.7% top-1, 66.6% 2-way), on par with the reproduced official ATM-S. About half of the between-class signal is lost when whole blocks are held out (64.0% → 56.7% 2-way), but the rest generalizes to unseen blocks and classes in every subject. The reconstructions carry a small
semantic signal (CLIP 2-way 58.6%), a smaller perceptual one (LPIPS 2-way 54%), and no pixel signal. The
bottleneck is EEG decoding, not the generator: class-oracle conditioning reaches about 95% CLIP 2-way. Two
earlier claims don't survive: 41% retrieval was train-set leakage, and the refinement net's cosine gain is
collapse toward the mean embedding. The **affect** side can't be measured with the current instrument: both
labelers fail validation, and pure noise matches the headline. **RQ1** has a working, control-passing seed on
SEED-IV: learned temporal context helps (robust over 5 seeds, significant at clip level), and its ΔE(t)
detects known emotion changes beyond label-free floors, though slowly. **RQ2** can't be answered from clip-level
labels: decoded persistence is set by the decoder's smoothing, and transition timing is film-driven.
