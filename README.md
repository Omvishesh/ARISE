# 🧠 ARISE: Affective Reconstruction of Images from Scalp EEG

> A closed-loop affective Brain-Computer Interface (aBCI) that decodes 62-channel EEG signals to reconstruct the visual stimulus a subject was viewing — while mathematically preserving emotional semantic alignment across brain signal, original stimulus, and AI-generated image.

---

## 📌 Project Objective

Build a pipeline that:
1. Reads raw EEG brain signals (62 channels)
2. Decodes the emotional state of the subject
3. Reconstructs the visual image stimulus the subject was viewing
4. Proves that the generated image retains the **emotional weight** of the original brain signal

---

## 🏗️ Core Architecture (Idea 2)

Designed to run efficiently on a **single NVIDIA Tesla T4 (16GB VRAM)** without OOM errors — bypassing heavy Latent Diffusion Models in favor of a lightweight, memory-efficient pipeline.

```
Raw EEG → ATM/1D Conv Encoder → CLIP Alignment (Cosine Similarity) → DiffAug-GAN → Final Image
```

| Component | Choice | Reason |
|---|---|---|
| Feature Extraction | ATM / 1D Conv Encoder | Replaces heavy LSTMs |
| Alignment | Cosine Similarity Loss | Replaces Triplet Loss |
| Alignment Space | CLIP (frozen ViT-B/32) | Minimal VRAM footprint |
| Generation | DiffAug-GAN | Memory-efficient; prevents discriminator memorization |

---

## 📂 Datasets

| Dataset | Role |
|---|---|
| **SEED-IV** | Training the ground-truth multi-class emotion classifier (all 62 channels) |
| **EEG-ImageNet** | Primary generative dataset — 62-channel EEG at 1000Hz, responses to ImageNet stimuli |
| **ImageNet (Subset)** | Ground-truth images shown to subjects during EEG-ImageNet experiments |

---

## 🔁 Implementation Workflow

### Phase 1 — Brain Emotion Engine (`src/s1_train_seed_classifier.py`)

Train a classifier to read 62-channel EEG and output an emotional state.

- Harmonize SEED-IV labels: **4 classes → 3 classes** (Positive, Neutral, Negative)
- Train a **1D-CNN or MLP** on SEED-IV Differential Entropy (DE) features
- **Input:** `seed_iv/processed_de/`
- **Output:** `checkpoints/eeg_emotion_classifier_62ch.pt`

---

### Phase 2 — Affective Labeling of Generative Data (`src/s2_label_eeg_imagenet.py`)

Assign a "Brain Emotion" label to every trial in the generative dataset.

- Process EEG-ImageNet `.pth` files → compute DE features → run through Phase 1 classifier
- **Input:** `EEG-ImageNet/dataset/`, `eeg_emotion_classifier_62ch.pt`
- **Output:** `data/eeg_imagenet_emotions.json` *(trial ID → Emotion Class)*

---

### Phase 3 — Stimulus Emotion Classification (`src/s3_label_images_clip.py`)

Determine the inherent emotional tone of the physical stimulus images via **zero-shot CLIP**.

- Use `clip-vit-base-patch32` with text prompts (e.g., *"A photo representing a negative/sad concept"*)
- **Input:** `EEG-ImageNet/images/`
- **Output:** `data/image_stimulus_labels.json`

---

### Phase 4 — Baseline Alignment Analysis (`src/s4_calculate_baseline.py`)

Calculate how often the subject's brain emotion matches the image's inherent emotion.

- Compare `data/eeg_imagenet_emotions.json` vs `data/image_stimulus_labels.json`
- Generate a **confusion matrix** and an **overall accuracy score**
- 🎯 **Goal:** Establish the stimulus-level automatic brain–image emotion agreement baseline (an automatic, CLIP-based agreement measure between brain-derived and stimulus-derived emotion labels — **not** a human-rater study) — the benchmark the generative AI must meet or exceed

---

### Phase 5 — EEG-to-CLIP Alignment (`src/s5_train_clip_alignment.py`)

Teach the EEG encoder to speak the semantic language of images.

- Build an **ATM or 1D-Conv Encoder**
- Pass raw EEG-ImageNet signals through the encoder
- Pass target ImageNet images through a **frozen CLIP-ViT-B/32**
- Train encoder with **Cosine Similarity Loss** to match CLIP image embeddings
- 💡 CLIP stays frozen → minimal VRAM usage on T4
- **Output:** `checkpoints/eeg_clip_encoder.pt`

---

### Phase 6 — DiffAug-GAN Generation (`src/s6_train_gan.py`)

Reconstruct the image from the aligned brainwave embedding.

- Freeze trained EEG encoder from Phase 5
- Pass raw EEG → encoder → CLIP-aligned embedding
- Feed embedding into a **DiffAug-GAN** generator
- Train discriminator against real ImageNet images
- 💡 DiffAugmentation prevents discriminator memorization on small datasets
- **Output:** `checkpoints/diffaug_gan.pt`, `generated_images/`

---

### Phase 7 — Final Affective Evaluation (`src/s7_generate_sd.py`)

Mathematically prove the generated image retains the emotional weight of the original brain signal.

1. Pass generated images through the Phase 3 zero-shot CLIP classifier → extract **Generated Image Emotion**
2. Compare against **Brain Emotion** from Phase 2
3. Calculate **Accuracy / F1-Score** of emotional alignment

> ✅ **Success Criterion:** If the alignment score meets or exceeds the Phase 4 stimulus-agreement baseline, the architecture is a proven success. (As of the SIGGRAPH Asia 2026 review cycle, this has **not** held up cross-subject with statistical confidence — see `docs/CHECKLIST_V2.md` Phase 13.)

---

## 🗂️ Project Structure

```
.
├── README.md
├── .gitignore
├── src/                          # Pipeline scripts (run from project root)
│   ├── s1_train_seed_classifier.py
│   ├── s2_label_eeg_imagenet.py
│   ├── s3_label_images_clip.py
│   ├── s4_calculate_baseline.py
│   ├── s5_train_clip_alignment.py
│   ├── s6_train_gan.py
│   ├── s7_generate_sd.py         # + s7a–s7e variants
│   ├── s8_emotion_alignment_eval.py
│   ├── s9_eval_retrieval.py
│   └── s10_multi_subject_eval.py
├── docs/                         # Documentation and stage notes
│   ├── CHECKLIST.md
│   ├── DOCUMENTATION.md
│   └── ...
├── data/                         # Generated JSON result files (gitignored)
│   ├── eeg_imagenet_emotions.json
│   ├── image_stimulus_labels.json
│   └── ...
├── references/                   # Research papers (gitignored)
├── checkpoints/                  # Model weights (gitignored)
├── logs/                         # Training logs (gitignored)
├── outputs/                      # Generated images & figures (gitignored)
├── paper_drafts/                 # Draft paper text
└── paper_figures/                # Publication-ready figures
```

**Run scripts from the project root:**
```bash
python src/s1_train_seed_classifier.py
python src/s2_label_eeg_imagenet.py
# ... etc.
```

---

## ⚙️ Environment & Dependencies

**Hardware:** 1× NVIDIA Tesla T4 (16GB VRAM)

```bash
pip install torch torchvision transformers scipy mne numpy tqdm Pillow scikit-learn
```

| Category | Libraries |
|---|---|
| Deep Learning | `torch`, `torchvision` |
| Vision & Alignment | `transformers` (Hugging Face CLIP) |
| Signal Processing | `scipy`, `mne` |
| Utilities | `numpy`, `tqdm`, `Pillow`, `scikit-learn` |

---

## 📊 Evaluation Summary

| Metric | Source | Description |
|---|---|---|
| Brain Emotion Accuracy | Phase 2 vs Phase 4 | Stimulus-agreement baseline alignment (automatic, CLIP-based — not a human study) |
| Generated Image Emotion F1 | Phase 7 | AI emotional alignment score |
| **Pass Condition** | Phase 7 ≥ Phase 4 | AI matches or exceeds the stimulus-agreement baseline |

---

## 🔬 Research Significance

This project is novel in its explicit, **mathematical evaluation of emotional semantic alignment** across three domains:

1. The raw EEG brain signal
2. The original visual image stimulus
3. The final AI-reconstructed image

Most prior work reconstructs images without verifying whether the *emotional content* of the brain state survives the generation process. This pipeline closes that loop.
