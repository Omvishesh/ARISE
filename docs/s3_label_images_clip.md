# s3_label_images_clip.py — Image Emotion Labeling

## Purpose
Classifies the emotional tone of each stimulus image using CLIP zero-shot classification. This tells us what emotion the image *should* evoke, independent of any brain response.

## Where it fits in the pipeline
- **Phase 3** — independent of Phases 1-2
- Output is used by **Phase 4** (s4) to compute stimulus-agreement baseline (brain emotion vs image emotion)
- Output is used by **Phase 8** (s8) for emotion evaluation context

## Input
- `EEG-ImageNet/images/{synset_id}/{filename}.JPEG` — 3,504 stimulus images
- CLIP ViT-B/32 model (downloaded from HuggingFace)

## Output
- `image_stimulus_labels.json` — 3,504 entries
- Distribution: 83.9% Neutral, 11.8% Positive, 4.3% Negative

## How it works

**Class-aware emotion prompts:** Rather than generic "happy/sad" prompts, we use the object class to build specific prompts:

```
For synset "golden_retriever":
  Positive: "A cute, beautiful, or heartwarming photo of a golden retriever"
  Neutral:  "A plain, ordinary photo of a golden retriever"  
  Negative: "A scary, threatening, or disturbing photo of a golden retriever"
```

Each emotion gets 4 prompts. CLIP encodes all prompts, averages per emotion → 3 text embeddings per class.

**Classification:**
```
Image → CLIP image encoder → 512D embedding
Text prompts → CLIP text encoder → 3 x 512D embeddings (one per emotion)
Cosine similarity → softmax(similarity / 0.01) → predicted emotion
```

## Key Design Decisions

**Why class-specific prompts?**
A generic "happy image" prompt doesn't capture that a "golden retriever" is inherently more positive than an "iron". Class-aware prompts measure the emotional *framing* of the specific object.

**Why the strong temperature (0.01)?**
CLIP similarities tend to be close. Dividing by a low temperature (0.01) amplifies small differences for sharper classification.

**Why so many Neutral images (83.9%)?**
Most ImageNet images are factual product/nature photos without strong emotional framing. This imbalance is expected and matches reality.

## Code Structure
- `SYNSET_NAMES` — maps 80 synset IDs to human-readable names
- `build_emotion_prompts(class_name)` — generates 12 prompts (4 per emotion) for a class
- Processes in batches of 64 per synset for efficiency
