---
name: s5d_train_atm_with_classification
description: Phase 5d — ATM encoder with auxiliary classification loss for explicit class discrimination
type: reference
---

# s5d_train_atm_with_classification.py — ATM + Classification Head

## Purpose
Extends the base ATM encoder (s5) with an auxiliary 80-class classification head. The combined loss `InfoNCE + λ * CrossEntropy` gives the encoder an explicit signal about class identity, rather than relying solely on contrastive learning to implicitly discover class structure.

## Where it fits in the pipeline
- **Phase 5d** — variant of Phase 5, uses same data
- Output checkpoints (`*_v4.pt`) are used by s7b (weighted prompts) and s9 (retrieval) as an alternative encoder
- Experimental: tested whether explicit classification improves downstream generation

## Input
- Same as s5: `EEG-ImageNet/dataset/*.pth` + `checkpoints/clip_image_embeddings.pt`

## Output
- `checkpoints/eeg_clip_encoder_sub{0-15}_v4.pt` — 16 per-subject checkpoints
- `checkpoints/eeg_clip_encoder_v4.pt` — copy of best subject

## Architecture

Identical ATM backbone as s5 with an added classification branch:

```
EEG (62, 126)
  → EEGAttention → subject_linear → EEGNetv4 → ResidualProjection
  → 512D CLIP embedding (same as s5)
  ↓
  Classification head:
    Linear(512 → 256) → GELU → Dropout(0.3) → Linear(256 → 80)
  → 80-class logits
```

The classifier branches from the CLIP projection output, so both losses backpropagate through the same backbone.

## Loss Function

```
Loss = InfoNCE(eeg_embed, clip_target) + λ(epoch) * CE(class_logits, class_label)
```

**Lambda ramping:** λ starts at 0 and linearly ramps to 0.5 over the first 10 epochs. This prevents the classification loss from disrupting early contrastive learning, where the temperature is still calibrating.

**Label smoothing:** CrossEntropy uses 0.1 label smoothing to prevent overconfident class predictions.

## Key Design Decisions

**Why add classification?**
Pure contrastive learning doesn't explicitly optimize for class discrimination — it optimizes for per-image similarity. Adding classification gives a direct signal about which of the 80 ImageNet classes each trial belongs to.

**Why ramp the classification loss?**
In early training, the learnable temperature in InfoNCE is still adjusting. Adding a strong auxiliary loss immediately can destabilize this calibration. Ramping gives the contrastive loss time to establish a good embedding space before introducing class pressure.

**Why branch from CLIP embedding (not backbone)?**
Branching from the 512D output ensures the classification loss shapes the CLIP-space embedding directly. If it branched from the backbone, the projection head could learn to "filter out" the class signal.

## Code Structure
- `EEGCLIPEncoderWithClassifier` — ATM backbone + classification head, `forward()` returns `(clip_embed, class_logits)`
- `.encode()` method — inference-only, returns just the CLIP embedding (compatible with s7*.py)
- `CombinedLoss` — wraps CLIPLoss + CrossEntropyLoss with lambda ramping
- `evaluate()` — reports both centroid-matching accuracy and classification-head accuracy
