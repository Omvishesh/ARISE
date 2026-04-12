---
name: s8b_eval_refined
description: Phase 8b — Extended evaluation including V2 refined approaches
type: reference
---

# s8b_eval_refined.py — V2 Emotion Alignment Evaluation

## Purpose
Extends s8's evaluation to include the V2 approaches (refined prompts and IP-Adapter refined). Reuses all evaluation code from s8 without duplication — simply adds new approach entries and reruns.

## Where it fits in the pipeline
- **Phase 8b** — extends Phase 8
- Evaluates V2a (s7d refined prompts) and V2b (s7e IP-Adapter refined) alongside V1 approaches

## Output
- `emotion_alignment_results_v2.json` — all 5 approaches compared side-by-side

## How it works

Monkey-patches the `APPROACHES` dictionary in s8 to add:
- `approach2_refined` → `generated_images/sd_approach2_refined/`
- `approach4_ipadapter_refined` → `generated_images/sd_approach4_ipadapter_refined/`

Changes `OUTPUT_PATH` to avoid overwriting V1 results, then calls `s8.main()`.

## Key Design Decisions

**Why monkey-patching instead of duplicating code?**
The evaluation logic is 200+ lines with CLIP model loading, emotion classification, and metric computation. Duplicating it risks divergence. By importing s8 and extending its config, any fix to the evaluation method automatically applies to both V1 and V2 results.

## Code Structure
- Imports `s8_emotion_alignment_eval as s8`
- Adds two entries to `s8.APPROACHES`
- Sets `s8.OUTPUT_PATH = "emotion_alignment_results_v2.json"`
- Calls `s8.main()`
