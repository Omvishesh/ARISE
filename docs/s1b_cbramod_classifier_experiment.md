# s1b — CBraMod Fine-Tuned Classifier (experiment, not adopted)

**Status: negative result. The production emotion classifier remains `s1_train_seed_classifier.py`
(`checkpoints/eeg_emotion_classifier_62ch.pt`, LOSO 68.06% ± 7.03%). Nothing downstream (`s2` onward)
was changed.**

## Motivation

`next_iteration_plan.md` item 2 and `plan.md` §11 flag a likely domain-shift problem: the emotion
classifier is trained on SEED-IV (EEG recorded while watching film clips) but applied downstream, in
`s2_label_eeg_imagenet.py`, to EEG-ImageNet (EEG recorded while viewing static images) — a different
elicitation modality. Before accepting that gap, we tested whether swapping the from-scratch classifier
for a pretrained EEG foundation model (CBraMod, ICLR 2025) would at minimum match the existing SEED-IV
accuracy with a plausibly more generalizable representation.

## What was compared

| | `s1` (production) | `s1b` (this experiment) |
|---|---|---|
| Script | `src/s1_train_seed_classifier.py` | `src/s1b_train_cbramod_classifier.py`, `src/s1b_linear_probe_cbramod.py` |
| Input | SEED-IV differential-entropy (DE) features, **310-dim per trial** (5 bands × 62 channels), time-averaged over the whole trial | SEED-IV **raw EEG**, bandpass-filtered 0.3–75 Hz, chopped into non-overlapping **1-second / 200-sample windows per channel** (62 × 1 × 200) |
| Prediction granularity | One prediction per **trial** | One prediction per **1-second window** (~6–8 windows per trial) |
| Backbone | `EEGEmotionCNN`: 3-block 1D-CNN (Conv1d 5→32→64→128, BatchNorm, ReLU, dropout) + linear head, trained from scratch | `CBraMod`: pretrained 12-layer criss-cross transformer (ICLR 2025, [github.com/wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod), weights from `huggingface.co/weighting666/CBraMod`), full fine-tune (s1b) or frozen backbone + head-only (linear probe) |
| Classes / mapping | 3-class, `LABEL_MAP = {0:1, 1:2, 2:2, 3:0}`, `["Positive","Neutral","Negative"]` | **identical** — copied verbatim |
| Protocol | LOSO (`LeaveOneGroupOut` by subject), 15 subjects, fresh model per fold, best-epoch-by-test-accuracy | **identical** LOSO protocol, same 15 subjects |
| Dataset split | SEED-IV only (no cross-dataset eval; same limitation as before) | SEED-IV only — **this experiment does not test cross-dataset generalization to EEG-ImageNet either**, since EEG-ImageNet has no emotion ground truth to evaluate against. It only tests whether the pretrained representation helps on a same-dataset LOSO comparison, as a cheaper proxy before investing in the cross-dataset question directly. |

## Results

| Run | Protocol | LOSO mean acc | std | Notes |
|---|---|---|---|---|
| **Baseline (`s1`)** | 15-fold LOSO, trial-level | **68.06%** | ±7.03% | Existing production classifier |
| CBraMod full fine-tune | 1 fold only (Subject 1), 30 epochs, no early stop | 47.33% | — | kappa=0.106, f1_macro=0.363; ~2.9 GPU-hr for this one fold |
| CBraMod linear probe (frozen backbone) | **15-fold LOSO**, window-level | **48.40%** | ±6.29% | kappa range 0.07–0.31 across folds; ~10 min total (feature extraction 83s + 15 cheap head-only trainings) |

Full per-fold linear-probe results: `cbramod_linear_probe_loso_results.json`. Full fine-tune single-fold
result: `data/seed_iv_cbramod_cache/fold_1_result.json`.

The linear probe — training only a lightweight head on **frozen** CBraMod features — essentially
reproduced the costly full-fine-tune result (48.4% vs. 47.3%) at a small fraction of the compute. This
rules out "insufficient fine-tuning capacity/LR" as the explanation: the pretrained representation
itself does not separate these three emotion classes well on raw SEED-IV windows, independent of how
much of the backbone is updated.

Aggregate confusion matrix (linear probe, all 15 folds, 151,845 windows):

```
                pred: Positive  Neutral  Negative
true Positive:    11297          7213     13695
true Neutral:      6444         16017     18639
true Negative:     12671        19686     46183
```

Recall is heavily skewed toward Negative (59%, the majority class — 78,540/151,845 windows) vs.
Positive/Neutral (~35–39%), despite inverse-frequency class weighting in the loss — the same
majority-class bias was also visible in the single full-fine-tune fold.

## Why CBraMod underperforms here — contributing factors (not disentangled)

Two confounds are mixed into the ~20-point gap and were **not** separated by this experiment:

1. **Representation quality**: the pretrained CBraMod backbone, trained for general EEG
   reconstruction/discrimination, may simply not encode the slow, DE-band-like features that carry most
   of the discrete 3-class emotion signal in SEED-IV.
2. **Prediction granularity**: `s1` predicts once per whole trial using features averaged over the
   entire trial duration, a much easier and less noisy target than predicting independently from a
   single 1-second raw window (`s1b`'s unit of prediction). A single second of raw EEG is a weak,
   noisy sample of a slow-changing affective state; the per-window accuracy ceiling may be meaningfully
   lower than the per-trial ceiling even for a strong model.

Because these are conflated, this result should **not** be read as "pretrained EEG foundation models
cannot do emotion recognition" — only as "this particular adaptation (per-window CBraMod fine-tune/probe
on raw SEED-IV) does not beat the existing per-trial DE-feature CNN, at a cost not justified by the
signal observed so far."

## Decision

Per user direction, the CBraMod line of work is paused here rather than continuing to the full 15-fold
fine-tune (estimated ~35–45 GPU-hours, extrapolated from the single-fold ~2.9hr/fold timing) or to a
trial-level-aggregation retry that would remove the granularity confound. `checkpoints/eeg_emotion_classifier_62ch.pt`
remains the production classifier; `s2_label_eeg_imagenet.py` is untouched. The domain-shift question
this was meant to address (`plan.md` §11) remains open — see `docs/next_iteration_plan.md` item 2 and
`docs/NEXT_STEPS.md` for status.

## Artifacts

- `src/s1b_train_cbramod_classifier.py` — full fine-tune script (LOSO, resumable per-fold)
- `src/s1b_linear_probe_cbramod.py` — frozen-backbone linear-probe script (reuses `s1b`'s cache/config)
- `third_party/cbramod/` — vendored CBraMod model code (MIT) + pretrained weights
- `data/seed_iv_cbramod_cache/` — cached windowed SEED-IV EEG + cached frozen backbone features
- `cbramod_linear_probe_loso_results.json` — full 15-fold linear-probe results
- `data/seed_iv_cbramod_cache/fold_1_result.json`, `fold_1_state.pt` — single full-fine-tune fold
