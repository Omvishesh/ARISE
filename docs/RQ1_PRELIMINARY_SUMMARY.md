# RQ1 Preliminary Result — Temporal Emotion Trajectories (one page, for the mid-dissertation deck)

**Question (`plan.md` §25):** Does modelling temporal context improve EEG emotional-state estimation
compared with classifying each window independently?

**Why SEED-IV, not EEG-ImageNet:** Phase 13c showed the emotion labels on EEG-ImageNet are not
stimulus-driven: zero agreement across 16 subjects viewing the same images (split-half r = −0.02,
Fleiss κ = −0.004). SEED-IV has validated clip-level emotion labels and minutes-long trials.

**Setup:** 15 subjects × 3 sessions × 24 film clips, 2 s windows, 5-band differential entropy,
leave-one-subject-out, 3 classes (positive / neutral / negative). All models are scored on the same
59,445 windows with a 32 s causal context. Script: `src/s15_rq1_temporal_seed.py`.

| Model | Window accuracy | κ (chance-corrected) |
|---|---|---|
| Labels shuffled in training (floor) | 32.4% | −0.02 |
| Independent windows | 52.0% | 0.25 |
| Causal averaging over 32 s | 57.8% | 0.34 |
| **Causal temporal Transformer, 32 s** | **61.4%** | **0.40** |

**Findings:**
1. **Temporal context helps.** The Transformer beats averaging over the *same* 32 s by +3.6 points
   (paired Wilcoxon over 15 subjects, p = 0.015). That is learned temporal structure, not just averaging.
2. **The emotion signal passes controls that the EEG-ImageNet labels failed:** shuffled labels fall to
   chance, and emotion trajectories correlate across subjects watching the same clip (ISC +0.155,
   null ≈ 0, p ≤ 0.005).
3. **Not yet established:** the gain is not significant at whole-clip level (p = 0.10); this is one seed
   with no tuning; and ΔE(t), moment-to-moment emotion change, is not validated (ISC ≈ 0). The
   trajectory is stimulus-locked, which is necessary for it to reflect emotion but doesn't prove it does.

**Next for RQ1:** multiple seeds, a context-length sweep, and a ΔE(t) validation target (e.g. continuous
self-report or annotated emotional events in the clips).

Full detail: `docs/CHECKLIST_V2.md` Phase 15.
