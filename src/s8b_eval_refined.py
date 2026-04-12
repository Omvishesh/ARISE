"""
Phase 8b — Emotion Alignment Evaluation (including refined approach)

Runs the same evaluation as s8_emotion_alignment_eval.py but adds the
refined-embedding generation approach (s7d) for comparison.

Evaluates all approaches side by side:
  - baseline (original text prompt)
  - approach2_weighted (original encoder, weighted prompt)
  - approach2_refined (original encoder + refinement net, weighted prompt)

Input:  generated_images/sd_approach2_refined/, eeg_imagenet_emotions.json
Output: emotion_alignment_results_v2.json
"""

import os
import sys

sys.stdout.reconfigure(line_buffering=True)

# Monkey-patch the approaches and output path, then run the original eval
# This avoids duplicating 200+ lines of eval code

# Import the original module
import s8_emotion_alignment_eval as s8

# Add the refined approaches
s8.APPROACHES["approach2_refined"] = {
    "dir": "generated_images/sd_approach2_refined",
    "pred_pattern": "t{:03d}_pred_v0.png",
    "true_pattern": "t{:03d}_true_*_v0.png",
    "log": "generated_images/sd_approach2_refined/generation_log.json",
}

s8.APPROACHES["approach4_ipadapter_refined"] = {
    "dir": "generated_images/sd_approach4_ipadapter_refined",
    "pred_pattern": "t{:03d}_pred_v0.png",
    "true_pattern": "t{:03d}_true_*_v0.png",
    "log": "generated_images/sd_approach4_ipadapter_refined/generation_log.json",
}

# Change output path so we don't overwrite original results
s8.OUTPUT_PATH = "emotion_alignment_results_v2.json"

if __name__ == "__main__":
    s8.main()
