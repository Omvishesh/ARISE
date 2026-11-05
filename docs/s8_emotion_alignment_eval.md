---
name: s8_emotion_alignment_eval
description: Phase 8 — Emotion alignment evaluation comparing generated image emotions to brain emotions
type: reference
---

# s8_emotion_alignment_eval.py — Emotion Alignment Evaluation

## Purpose
The core evaluation script. For each generated image, classifies its emotion via CLIP and compares with the brain emotion from the EEG trial. Answers the research question: *"Does the brain's emotional state during perception get preserved in the reconstructed image?"*

## Where it fits in the pipeline
- **Phase 8** — depends on Phase 7 (generated images) + Phase 2 (brain emotions) + Phase 3 (image emotions) + Phase 4 (baseline)
- Evaluates V1 approaches (baseline, weighted, retrieval)
- Extended by **Phase 8b** (adds V2 approaches)

## Input
- `generated_images/sd_from_eeg/` — baseline generation
- `generated_images/sd_approach2_weighted/` — weighted prompts
- `generated_images/sd_approach3_retrieval/` — retrieval approach
- `eeg_imagenet_emotions.json` — brain emotions (Phase 2)
- `image_stimulus_labels.json` — original image emotions (Phase 3)
- `baseline_alignment_results.json` — stimulus-agreement baseline (Phase 4)

## Output
- `emotion_alignment_results.json` — accuracy, F1, confusion matrices, per-trial details

## How it works

**CLIP emotion classification** (same method as Phase 3):
- Build generic emotion prompts (4 per class: Positive, Neutral, Negative)
- Also build class-specific emotion prompts for known synsets
- Encode image → compute similarity to 3 emotion text embeddings → softmax(sim * 100) → predicted emotion

**Evaluation per approach:**
1. For each generated image, classify its emotion
2. Look up the brain emotion for that trial (from Phase 2)
3. Compute accuracy (brain emotion == generated image emotion)
4. Compute macro F1, confusion matrix, per-emotion accuracy
5. Compare against stimulus-agreement baseline (42.0%)

## Key Design Decisions

**Why generic + class-specific prompts?**
For true-class reference images, the synset is known — class-specific prompts like "a scary photo of a golden retriever" are more discriminative. For EEG-predicted images where the class may be wrong, generic prompts like "a scary photo" avoid class mismatch errors.

**Temperature = 100:**
CLIP similarities between emotion prompts are very close (typically 0.25-0.35 range). Multiplying by 100 before softmax amplifies small differences into decisive classifications.

**Trial-to-brain-emotion matching:**
Uses subject ID + synset + trial-within-class index to find the corresponding brain emotion from the 63,850-entry database.

## Code Structure
- `build_emotion_prompts()` — class-specific emotion prompts (4 per emotion × 80 classes)
- `build_generic_emotion_prompts()` — class-agnostic emotion prompts
- `classify_image_emotion()` — CLIP zero-shot emotion classification
- `get_brain_emotion_for_trial()` — looks up brain emotion from Phase 2 data
- Evaluates all approaches in sequence, produces summary comparison table
