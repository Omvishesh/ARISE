# Pre-Presentation Companion: Everything Explained Simply

This document runs **parallel to `PRE_PRESENTATION_DECK.md`**. The deck says *what* to show and say. This
document explains *what it all means*, *why each choice was made*, and *what each test actually does*, in
plain language, with an analogy for every idea.

Read it once from top to bottom. After that, use the section number that matches the slide you are on.

**How each section is laid out:**
- **In simple terms:** the idea without jargon.
- **Analogy:** an everyday comparison to make it stick.
- **Why we did it this way:** the reasoning behind the choice.
- **What could confuse you:** traps and subtle points.

---

## 0 · The whole project in one page

**What ARISE does.**
1. A person looks at a picture while wearing an EEG cap.
2. ARISE takes the recorded brain signal and tries to draw the picture back.
3. It also asks: *did the emotion the person felt survive into the drawing?*

**What the dissertation adds.** The original ARISE squashes the whole brain response to one picture into a
single summary. The dissertation asks four new questions:
- **When** does the emotion change? (RQ1)
- **How long** does an emotion last, and can two be felt at once? (RQ2)
- **Which brain areas** relate to **which parts of the picture**? (RQ3)
- **Which moments** of the brain signal relate to **which parts of the picture**? (RQ4)

**What happened first (Phase I).** Before building anything new, I re-checked every result ARISE had
claimed. Some held up and some did not. That checking process is now the foundation for everything else.

> **Analogy for the whole project.** ARISE is like a sketch artist working from a witness's description.
> The original version listened to the whole description at once and drew one picture. The dissertation
> wants the artist to notice *when* the witness's mood shifts, *how long* each mood lasts, and *which words*
> describe *which part* of the scene. Phase I was like checking whether the artist's past drawings were
> really based on the witness, or were just good guesses.

---

## 1 · Title slide: what the words in the title mean

| Word | Meaning | Analogy |
|---|---|---|
| **Affective** | To do with emotion (affect = emotion in psychology) | The *mood* of a photo, not just what is in it |
| **Spatio-** | Space: *where* in the image, *where* on the head | A map |
| **-Temporal** | Time: *when* during the recording | A clock |
| **Reconstruction** | Producing an image from the brain signal | A sketch artist drawing from a description |
| **Scalp EEG** | Electrodes on the scalp, no surgery | A microphone outside a stadium |

**What could confuse you.** "Reconstruction" does not mean pixel-perfect copying. The system produces an
image that should have the same *meaning* (a dog, a car) as the one seen. Getting the exact colours and
layout is not expected with EEG.

---

## 2 · Background: EEG, CLIP, diffusion and emotion

### 2.1 What EEG is

**In simple terms.**
- Neurons fire tiny electrical signals. When millions fire together, a little of that electricity reaches
  the scalp.
- EEG electrodes pick it up.
- It is very fast: it can see changes within a few milliseconds.
- But it is very blurry about *where* the signal came from, and it is full of noise from blinking, muscles
  and the environment.

**Analogy.** EEG is like standing outside a football stadium with a microphone. You can hear *exactly when*
the crowd cheers (good timing), but you can't tell *which seats* cheered (poor location). Passing traffic
also adds noise.

**Why EEG and not fMRI?**
- fMRI shows *where* very well, but it costs crores of rupees, needs a huge machine, and only takes a
  snapshot about every 1–2 seconds.
- EEG is cheap and portable, and its timing is perfect for questions about *when* (RQ1, RQ4).

### 2.2 What CLIP is

**In simple terms.**
- CLIP is a model from OpenAI, trained on hundreds of millions of image–caption pairs.
- It turns any image (or any sentence) into a list of 512 numbers, called an **embedding**.
- Similar things get similar lists. A photo of a dog and the words "a dog" land close together.

**Analogy.** CLIP is like a giant library where every image and every sentence has a shelf address. Pictures
of dogs all sit on nearby shelves, next to books titled "dog". If you know the shelf address, you know
roughly what the thing is.

**Why it matters for us.**
- Instead of training an EEG model to draw images directly, which is very hard, we train it to predict the
  *shelf address* (the CLIP embedding) of the image the person saw.
- Then a separate image generator draws something that belongs at that address.

**Why ViT-B/32 specifically?**
- It is the standard, well-tested CLIP version, and it is small enough for a single shared GPU.
- It gives 512-number embeddings, and its 7×7 grid of patches (small square regions of the image) is useful
  for RQ3.
- Bigger CLIP versions (like ViT-H/14, used by ATM's own generator) need much more compute.

### 2.3 What a diffusion model (Stable Diffusion) is

**In simple terms.**
- A diffusion model learns to turn random noise into a realistic image, step by step, removing a little
  noise each time.
- You can *steer* it with a text prompt or an image embedding.

**Analogy.** A sculptor starts with a rough block of stone (noise) and chips away a bit at a time until a
statue appears. The steering signal is the instruction "make it a horse".

**Why Stable Diffusion 1.5?** It is open, free, well supported, runs on one GPU, and has many add-ons such as
IP-Adapter.

### 2.4 What IP-Adapter is

**In simple terms.** Normally you steer Stable Diffusion with *words*. IP-Adapter is an add-on that lets you
steer it with an *image embedding* (a CLIP shelf address) instead.

**Analogy.** Normally you tell the sculptor "make a horse" in words. IP-Adapter lets you hand them a
*reference card* instead: "make something like whatever is on shelf #4721".

**Why it matters.** Our EEG model outputs a CLIP image embedding, not words. IP-Adapter is the natural
bridge from that embedding to a picture.

### 2.5 DreamDiffusion and ATM: the papers we build on

**DreamDiffusion (ECCV 2024).**
- First pre-trains an EEG model on lots of EEG data, then connects it to CLIP and Stable Diffusion.
- *Caveat:* it used a dataset later shown to be flawed (the block-design problem, Section 10.4).

**ATM (Li et al., NeurIPS 2024).**
- An EEG encoder trained to match CLIP image embeddings, then a guided diffusion generator.
- This is the closest prior work to ARISE. ARISE's encoder is modelled on it.

**Analogy.** These are two earlier sketch artists. ARISE learned its technique from ATM.

### 2.6 Emotion from EEG: DEAP, SEED, SEED-IV

**In simple terms.**
- These datasets record EEG while people watch emotional film clips or music videos.
- Each clip is labelled with the emotion it is meant to cause (happy, sad, fear, neutral).
- Studies show EEG patterns differ between these emotions.

**Analogy.** Like recording heart rate during comedy vs. horror films. The patterns differ, so you can
roughly guess which film someone is watching.

**The gap.** Image reconstruction papers ignore emotion, and emotion papers ignore images. ARISE tries to do
both.

---

## 3 · ARISE (Project-II), stage by stage

ARISE is a chain of numbered scripts (s1, s2, …). Each one passes its output to the next.

### 3.1 The datasets

**SEED-IV.**
- 15 people, each watching 24 short film clips in each of 3 sessions.
- Each clip is meant to make them happy, sad, scared or neutral.
- 62 electrodes.
- **Important limitation:** there is only **one label per clip** (a clip lasts about 2–4 minutes). We don't
  know how the person felt *second by second*.

**EEG-ImageNet.**
- 16 people looking at photos from ImageNet (dogs, cars, guitars…): 80 categories and 3,504 different
  images.
- 63,850 viewings ("trials") in total, 62 electrodes, recorded 1000 times per second.
- **Important limitation:** all images of one category are shown back to back, in one block of 50. More on
  this in Section 10.4.

**Analogy.**
- SEED-IV is a film-reaction diary with one mood written per film.
- EEG-ImageNet is a slideshow where all the dog photos come first, then all the car photos, and so on.

### 3.2 s1–s2: the brain-emotion labeller

**What it does.**
- A small neural network (a CNN) is trained on SEED-IV to recognise positive, neutral or negative emotion
  from EEG.
- The 4 SEED-IV emotions are merged into 3: happy → positive; neutral → neutral; sad and fear → negative.
- That trained network is then run on every EEG-ImageNet trial to guess the person's emotion while viewing
  each photo.

**Why merge to 3?** The image side (CLIP) also labels positive / neutral / negative, so both sides need the
same three options to be compared.

**Analogy.** You train a mood detector on people watching films, then point it at people looking at
photos.

**What went wrong (found in Phase I).** The detector was trained on *films* but used on *photos*. These are
very different situations, and the detector didn't transfer. It's like training a dog to recognise its
owner's voice, then expecting it to recognise the owner's handwriting.

### 3.3 s3: the image-emotion labeller

**What it does.** CLIP is asked "is this image positive, neutral or negative?" with no special training.
This is called **zero-shot**: no examples are given, just the question.

**Analogy.** Asking a well-read stranger to judge a photo's mood just from general knowledge, without
showing them any labelled examples first.

**What went wrong.** CLIP's mood judgements don't match human ratings. It labelled photos of missiles,
revolvers and sharks as almost never negative.

### 3.4 s4: the 42% baseline

**What it does.** It compares the brain's emotion label (s2) with the image's emotion label (s3) for every
trial. They matched 42% of the time. This 42% became the benchmark the system had to beat.

**What went wrong.** See Section 4.2: 42% is exactly what pure luck produces.

### 3.5 s5: the EEG encoder (the heart of the content side)

**What it does.** For each person separately, a network learns to turn their EEG (62 electrodes × 0.5
seconds) into a 512-number CLIP embedding.

**Input preparation, step by step:**
- Take 0–500 ms after the photo appears, because that is when the brain processes what it sees.
- **Decimate** from 1000 to 250 samples per second: keep 1 in 4 readings, which is still more than enough
  detail.
- **Baseline-correct:** subtract the average of the first ~48 ms, so every trial starts from a common zero.
- **Z-score** each electrode: rescale it so each has average 0 and spread 1, so no electrode dominates just
  because it is louder.

**Architecture, in plain words:**
1. A small **Transformer** layer looks across time and lets each moment "look at" the other moments.
2. An **EEGNet-style convolution** scans across time, then across electrodes, picking up common patterns.
3. A final layer outputs 512 numbers.

**Why a separate model per person?** Brains, head shapes and electrode placement differ a lot between people.
The project tried a shared, cross-subject pretrained model, and it was worse. That attempt was discarded.

**Why this architecture and not something fancier?** The project also tried DE + Conformer encoders, and
they were worse. Those scripts were deleted. The ATM-style design was the best of what was tried, and it
matches published work.

### 3.6 InfoNCE: how the encoder learns

**In simple terms.**
- In each training batch there are many (EEG, image) pairs.
- The model is rewarded when each EEG embedding is closest to *its own* image's embedding, and penalised
  when it is close to *other* images' embeddings.
- **"Symmetric"** means this is done in both directions: EEG→image and image→EEG.
- **"Learnable temperature"** is a knob the model tunes itself, controlling how strict the matching is.

**Analogy.** A matching game at a party. Each person (EEG) must find their partner (image) among everyone in
the room. You get points for standing next to your partner and lose points for standing next to strangers.

**Training settings, and what each means:**
- **AdamW:** the standard optimiser, the rule for adjusting the model's weights.
- **Learning rate 3e-4:** how big each adjustment step is.
- **Weight decay:** gently discourages over-complicated solutions.
- **Warm-up + cosine:** start with small steps, speed up, then slow down smoothly near the end. It is like
  easing into a run and cooling down after.
- **Batch 512:** pairs per round.
- **40 epochs:** passes through all the training data.
- **Gradient clipping:** prevents sudden huge updates.
- **10% of trials held out:** never shown during training, kept for testing.

### 3.7 s5e: the refinement network

**What it does.** A small extra network takes the encoder's output and tries to "clean it up" so it sits
closer to the true CLIP embedding.

**Analogy.** A proofreader who edits the sketch artist's notes before they go to the painter.

**What went wrong.** The proofreader learned a lazy trick: rewrite *every* note to say roughly the same
average thing. Average notes score well on "closeness", but you can no longer tell one note from another
(Section 4.4).

**Why it is still used for generation.** Raw encoder output is very noisy, and Stable Diffusion produces
garbage from it. The refined (averaged) version gives cleaner pictures, even though it is less specific.
So the rule is:
- use the **raw encoder for retrieval** (telling images apart);
- use the **refined output for generation** (drawing).

### 3.8 s7d / s7e: generation

- **V2a (s7d):** guess the class from the refined embedding, then write a weighted text prompt ("a photo of
  a dog"). This is best for getting the class right.
- **V2b (s7e):** feed the refined embedding straight into IP-Adapter. This was best for the emotion metric,
  though Phase I showed that metric is meaningless (Section 4.2).
- **Tried and dropped:** a GAN generator (DiffAug-GAN) was less successful. IP-Adapter on the raw embedding
  was too noisy.

### 3.9 s8–s10: evaluation

- Emotion agreement, class accuracy, and **retrieval**: can the EEG pick out which of 200 images was seen?
- s10 runs everything for all 16 people.

---

## 4 · Phase I re-validation: what changed and why

This is the most important section to understand, because the panel will ask about it.

### 4.1 The three reference points: chance, floor and ceiling

**In simple terms.** A number on its own means nothing. "58%" is great if luck gives 1%, and useless if
luck gives 58%. So every result is placed between three reference points:
1. **Chance:** what pure luck gives.
2. **Floor:** what the *same system* gives when you feed it **pure random noise** instead of a brain
   signal.
3. **Ceiling:** what the system gives when you feed it the **true answer** (the real image's embedding),
   i.e. the best it could possibly do.

**Analogy.** You're testing a student's exam score.
- **Chance:** a monkey guessing on a multiple-choice test.
- **Floor:** the student answering with their eyes closed.
- **Ceiling:** the student given the answer sheet.

If the eyes-closed score equals the real score, the exam isn't measuring knowledge. If even the answer
sheet doesn't help, the exam is broken.

**Why this changed everything.**
- ARISE originally reported numbers without these references.
- Adding them showed which numbers were real and which were artefacts.

**Held-out trials.**
- Only score on data the model **never saw in training**.
- **Analogy:** don't test a student on the exact questions they practised.

**Wilcoxon signed-rank test.**
- A statistical test that asks: across the 16 people, is A consistently better than B, or could the
  difference be luck?
- It works on ranks, so one extreme person can't fool it.
- **p-value:** the probability of seeing a difference this large if there were really no difference. Below
  0.05 is the usual "convincing" threshold. Smaller is stronger.

### 4.2 Finding: the emotion metric has no signal

**Cohen's κ (kappa).**
- It measures agreement *after removing what luck would give*.
- κ = 0 means no better than luck, and κ = 1 means perfect agreement.

**Why raw agreement fooled us.**
- Suppose both labellers say "neutral" most of the time.
- They will then "agree" often even if they are completely unrelated.
- From the actual label mixes, luck alone predicts 41.94% agreement. We got 41.97%, so κ = 0.0004.

**Analogy.** Two weather forecasters who both say "sunny" 70% of the time will agree on most days even if
neither looks at the sky. Kappa asks: "do they agree *more* than that?"

**The 52.5% headline.**
- For subject 8, feeding **random noise** into the generator *also* gives 52.5%.
- Even feeding the **true image's embedding** (perfect decoding) gives κ = −0.06, which is chance.

**Analogy.** A thermometer that reads 37°C whether it's in boiling water, ice or your mouth. It isn't
measuring temperature.

**Why both labellers fail.**
- **Brain labels:** all 16 people saw the same photos, so if the labels reflected the photo, people would
  agree. They don't (r = −0.02, i.e. zero). The labels follow *the person and the session* (tiredness, cap
  fit), not the image.
  - **Analogy:** a "mood detector" that really just detects which room you're in.
- **Image labels:** CLIP's mood ratings don't match human ratings of the same words (ρ = −0.05).
  - **Analogy:** a food critic whose star ratings have nothing to do with what diners think.

**What this means.** It is not that "emotion isn't preserved". It is that **we cannot measure it with these
tools**, either way. So the dissertation must use validated emotion measures.

### 4.3 Finding: the 41% retrieval was leakage

**What retrieval is.**
- Given the EEG, pick which of 200 candidate images was seen.
- **Top-1:** your first pick is right. Chance is 1/200 = 0.5%.
- **Top-5:** the right one is in your top 5. Chance is 2.5%.
- **2-way:** is the right image ranked above one random other image? Chance is 50%.

**What went wrong.** The test drew 400 trials from *all* data, and about 90% of those were training trials.
The model had already seen them.

**Analogy.** Grading a student on exam questions they had already memorised from the practice paper.

**Corrected result.** On truly unseen trials:
- top-1 is 2.7% (vs. 0.5% chance);
- 2-way is 66.6%.

That is real, about 5 times chance, but far from 41%. On training trials the same model gets 44.7%, which
confirms the leak.

### 4.4 Finding: the refinement gain was collapse

**What was claimed.** Cosine similarity (how closely two embeddings point in the same direction: 1 = same,
0 = unrelated) rose from 0.14 to 0.67.

**The test.**
- What if you just output the **average embedding** every time, ignoring the EEG?
- That scores **0.714**, better than the refiner.
- The refiner's outputs are almost identical to each other (0.73 similarity between different trials, vs.
  0.02 for the raw encoder).
- And refinement **lowers** retrieval (66.0% → 60.7%).

**Analogy.** A weather forecaster who says "22°C, partly cloudy" every single day. Their *average error* is
small, because that's the city's typical weather, but they're useless for planning a picnic. That's
**collapse**: outputs collapse to the average.

### 4.5 Finding: content is weak but real

**CLIP 2-way.** Show the generated image's CLIP embedding next to (a) the true stimulus and (b) a random
other stimulus, and ask whether it is closer to the true one.
- ARISE: 58.6%, with all 16 people above 50%.
- Noise: 51.9%. True image: 98.4%.

**Analogy.** A police line-up with two suspects. The sketch picks the right one 58.6% of the time, which is
better than a coin flip but far from reliable.

**LPIPS 2-way.**
- The same game, but judged on *perceptual* similarity (textures and shapes), not meaning.
- Result: 54%. The ceiling is only 77%, because Stable Diffusion itself doesn't reproduce layout.

**Pixel correlation.** ≈ 0. This is expected: IP-Adapter is given only a global "what" summary, with no
information about where things are or what colour they are.

**FID (Fréchet Inception Distance).**
- It compares the overall "style statistics" of a *set* of generated images with a set of real ones. Lower
  is more similar.
- We got 149, while two sets of *real* images at the same size score 60. So the generated images look
  noticeably different from real photos.
- We report the real-vs-real number because FID with few images is inflated.

**Key insight.**
- Giving the generator the *true class name* already reaches about 95%.
- So the bottleneck is **reading the brain**, not drawing the picture.

**Analogy.** The painter is skilled. The problem is that the witness's description is very vague.

### 4.6 Finding: on par with an external baseline (ATM-S)

**What I did.**
- Downloaded ATM's official code (MIT licence).
- Made three marked size changes to fit EEG-ImageNet: 62 channels, 126 time samples, 512-number output.
- Trained it with *their* recipe on *our* exact data split.

**Result.**

| | ARISE | ATM-S |
|---|---|---|
| Top-1 | 2.7% | 1.9% |
| 2-way | 66.6% | 64.0% |

ATM-S memorises its training data (92% on training trials) but doesn't generalise better.

**Why this matters.**
- Reviewers asked "how does this compare with prior work?"
- Re-running someone else's official method on *the same data* is the fairest answer.

**Analogy.** Instead of comparing your time with a runner on a different track, you invite them to run on
yours.

**Honest caveat.** ARISE's small lead is partly because its saved models were chosen using the test data
(selection bias). New experiments avoid this by training for a fixed number of epochs.

---

## 5 · Research gap

**In simple terms.**
- Existing systems check only "did you draw the right object?"
- They compress the whole brain response into one summary.
- Nobody tracks *when* emotions shift, *how long* they last, or *which brain areas and moments* map to
  *which parts of the image*.
- And, from Phase I, emotion claims in this area have been made with tools that noise can pass.

**Analogy.** Current systems are like summarising a whole film as one still frame. You might get the main
character right, but you lose the plot, the mood changes and who was standing where.

---

## 6 · ARISE → dissertation: what changes and why

| Change | In simple terms | Analogy |
|---|---|---|
| One vector → sequence of 2 s windows | Instead of one summary, slice the recording into short chunks and describe each | One still photo → a flip-book |
| Causal temporal Transformer | A model that reads the chunks in order and uses past chunks to understand the present one | Reading a story page by page, remembering earlier pages |
| One label → P(Eᵢ, t) | Instead of "happy", output percentages over time: 70% happy, 20% neutral, 10% sad | A weather forecast's "70% chance of rain" each hour |
| Global → patch-level maps | Relate EEG to each of 49 squares of the image | Heat map on a photo showing where you looked |
| Time × space | Which moment of EEG relates to which square | A replay showing when your eyes moved where |
| Raw accuracy → controlled evaluation | Every number between floor and ceiling | Grading with an answer key and a monkey baseline |
| Internal → external baseline | Compare with ATM-S on the same data | Racing on the same track |

**Why "causal"?**
- The model may only look at the *past and present*, never the future.
- That makes it usable in real time, and it means a "change" isn't detected by peeking ahead.
- **Analogy:** a live sports commentator vs. someone editing a highlights reel afterwards.

**Why a Transformer?**
- Its "attention" lets each moment weigh which earlier moments matter most.
- That is better than treating all past moments equally, which is what averaging does.
- **Analogy:** a good listener who remembers the *important* things you said earlier, not just the last few
  words.

---

## 7 · Research questions in plain words

### RQ1: When does emotion change?

**E(t)** is the model's emotion description at time t.

**ΔE(t) = ‖E(t) − E(t−1)‖** is how much that description jumped since the last window. A big jump means a
possible emotion change.

**Analogy.** A car's speedometer reading. A sudden jump in speed tells you something happened, such as
accelerating or braking.

### RQ2: How long do emotions last, and do they overlap?

**P(Eᵢ, t)** is the probability of emotion i at time t.
- **Persistence:** how long one emotion stays on top.
- **Overlap:** two emotions are both above a threshold θ (we use 0.3) at the same time.

**Analogy.** Watching a sad but hopeful film scene, you can feel both at once. Overlap measures whether the
model sees "mixed feelings".

### RQ3: Which brain signals relate to which image regions?

The image is cut into N patches (7×7 = 49 squares). For each patch, how strongly does the EEG relate to it?

**Analogy.** A heat map over the photo, showing which parts the brain signal "talks about".

### RQ4: Which moments relate to which regions?

Add time to RQ3. The result is a 3-D table A: **time bins × 62 electrodes × 49 patches**.

**Analogy.** RQ3 is a single heat-map photo. RQ4 is a heat-map *video*.

### The caveat: association, not encoding

- EEG mixes signals from many brain areas at each electrode.
- So a map that says "electrode O1 relates to the top-left patch" means they are *statistically linked*,
  not that O1 *contains* the top-left patch.
- **Analogy:** ice-cream sales and sunburns rise together. That doesn't mean ice cream causes sunburn; both
  follow the summer.

### Hypotheses and falsification

- A **hypothesis** is a prediction.
- A **falsification criterion** is the result that would prove it wrong, written down *before* running the
  test.
- This stops us from moving the goalposts after seeing the data.

**Analogy.** A cricket captain declaring "we'll chase 250 in 40 overs" *before* the innings, not after.

---

## 8 · Objectives (O1–O7) in plain words

| Objective | In simple terms |
|---|---|
| O1 | Slice continuous EEG into short overlapping windows |
| O2 | Build a Transformer that spots emotion changes across windows |
| O3 | Output emotion probabilities to measure how long states last and whether they mix |
| O4 | Link EEG to image patches (cross-attention: the EEG "asks" each patch how relevant it is) |
| O5 | Add time to O4 |
| O6 | Plug the new modules into the ARISE drawing pipeline |
| O7 | Test everything against chance, floor and ceiling on unseen data |

**Cross-attention, simply.** One set of things (EEG features) "queries" another set (image patches) and gets
a relevance score for each. **Analogy:** a teacher scanning the class and asking each student how much they
know about a topic, then listening most to the ones who know most.

---

## 9 · Methodology: how each piece works

### 9.1 Differential entropy (DE) features (RQ1)

**In simple terms.**
1. Filter the EEG into 5 frequency bands:
   - delta (slow, sleep-like);
   - theta;
   - alpha (relaxed);
   - beta (alert);
   - gamma (fast).
2. For each band and electrode, compute one number for how "energetic" or variable the signal is in that
   2 s window.

That gives 62 × 5 = 310 numbers per window.

**Analogy.** A music equaliser display. Instead of the raw sound wave, you see how loud the bass, mids and
treble are at each moment.

**Why DE?** It is the standard, proven feature for SEED datasets. It beat raw band energy (84% vs. 77% in the
original paper).

**Why compute it ourselves from raw EEG?**
- SEED-IV provides ready-made features that are *already smoothed over time*.
- Using them would sneak time information in before the model even starts, and make our temporal comparison
  unfair.
- **Analogy:** testing whether a student can summarise a book, but handing them someone else's summary
  first.

### 9.2 The four RQ1 models, and why each exists

| Model | What it does | Why it's there | Analogy |
|---|---|---|---|
| **Independent** | Looks at one 2 s window alone | The simplest baseline | Judging a film's mood from one frame |
| **Smoothed** | Averages the independent guesses over the last 32 s | Tests whether "just averaging" is enough | Averaging the last 16 frames' judgements |
| **Transformer** | Learns how to combine the last 32 s | Our proposed model | A viewer who *understands* the last 32 s of the scene |
| **Permuted** | Trained on *shuffled* labels | The floor: what you get with no real emotion info | A student who studied with the answer key scrambled |

**Why compare against Smoothed and not just Independent?**
- Labels are the same for the whole clip, so *any* averaging boosts window accuracy for free.
- The fair question is whether *learned* context beats *simple averaging over the same time span*.
- **Analogy:** if you claim your new running shoes make you faster, you should compare them with other
  running shoes, not with bare feet.

### 9.3 LOSO: leave-one-subject-out

**In simple terms.** Train on 14 people, test on the 15th, then repeat 15 times so everyone is the test
person once.

**Analogy.** Teaching a dog to recognise "happy" in 14 people's faces, then checking whether it can read a
stranger.

**Why?** If the system is ever used, it will meet new people. LOSO is much harder than testing on the same
people, which explains why our 61% is lower than the 85% in some papers.

### 9.4 Seeds

**In simple terms.** Training involves randomness (starting weights, data order). A **seed** fixes that
randomness. Running with 5 different seeds shows whether a result is stable or just a lucky draw.

**Analogy.** Tossing a coin 5 separate times to check it isn't a fluke.

### 9.5 The splice test (testing ΔE)

**The problem.** SEED-IV has one label per clip, so we never know *when* emotion changes inside a clip.
There is no answer key for ΔE.

**The trick.**
- Glue the end of one clip to the start of the next. Now we *know* exactly when the label changes, or
  doesn't (if both clips have the same emotion).
- Every join is also a film cut, so the EEG changes visually either way. This makes it a fair test: ΔE must
  react to the *emotion* change, not just to *something* changing.

**Analogy.** To test a smoke detector, you light a match under it at a known moment. To make sure it detects
smoke and not just heat, you also hold a warm cup under it, which should not trigger it.

**AUC (area under the curve).**
- If you pick one "emotion changed" cut and one "emotion same" cut at random, AUC is the probability that ΔE
  is bigger for the changed one.
- 0.5 is a coin flip, and 1.0 is perfect.

### 9.6 RQ2 measures

| Measure | Meaning | Analogy |
|---|---|---|
| Dwell time | How long the top emotion stays on top | How long a song stays at #1 |
| Persistence ratio | Dwell vs. the same sequence shuffled in time | Is the #1 streak longer than random chance would give? |
| Transitions/min | How often the top emotion switches | Channel-surfing rate |
| Onset | Time until the model settles on the clip's label for 10 s | How long until you "get" the film's mood |
| Entropy | How uncertain the model is (high = unsure) | A forecast of 33/33/33 vs. 90/5/5 |
| Overlap | Second emotion above 0.3 | Mixed feelings |

**Inter-subject correlation (ISC).**
- If 15 people watch the same film, real emotional reactions should rise and fall *together* across people.
- ISC measures that.
- **Analogy:** an audience laughing at the same moments means the joke caused it, not each person's private
  thoughts.

**Circular-shift null.**
- Slide one person's timeline by a random amount and re-measure. This shows what ISC looks like by
  coincidence.
- **Analogy:** checking whether two clocks "agree" by setting one to a random time and seeing how often
  they still match.

### 9.7 Channel-group occlusion (RQ3)

**In simple terms.**
- Switch off a group of electrodes (set them to zero) and see how much worse retrieval gets.
- Compare with switching off the *same number* of random electrodes.

**Analogy.** To find which players matter most in a team, bench the whole defence and see how much worse the
team does. Then bench the same number of random players and compare.

**The groups:**
- frontal (forehead): 14;
- central (top): 21;
- temporal (sides): 6;
- parietal (upper back): 9;
- occipital (back of head, where vision is processed): 12.

**Why random controls matter.** Removing any 12 electrodes hurts a bit, simply because there's less data. Only
a drop *bigger than random* means that area is special.

### 9.8 Channel order verification

**The problem.** EEG-ImageNet doesn't say which column is which electrode. If the order is wrong, "occipital"
might actually be the forehead.

**The check.** Electrodes that are physically close pick up similar signals. We:
- assumed the SEED-IV order;
- computed physical distance between each pair of electrodes and signal similarity between each pair;
- found a strong link (r = −0.90: closer means more similar);
- found that each electrode's most-similar partner is a physical neighbour 98% of the time.

Random orders give r ≈ 0.

**Analogy.** You have a seating chart with no names. You notice that people who whisper to each other most
are always sitting next to each other on your assumed chart, so the chart must be right.

### 9.9 Patch maps (MaskCLIP)

**In simple terms.**
- CLIP normally gives one embedding for the whole image. Inside, it also has 49 patch-level pieces, but
  they aren't in the same "language" as the final embedding.
- **MaskCLIP** is a trick that passes each patch through CLIP's final layers so that each patch gets its
  own embedding in the shared space.
- Then we measure how similar each patch is to the EEG prediction, which gives a heat map.

**Analogy.** CLIP normally gives one review for a whole restaurant. MaskCLIP lets us get a mini-review for
each dish.

**The queries we compare:**

| Query | Role |
|---|---|
| EEG prediction | The real test |
| EEG from a different trial | Control: any EEG would do this? |
| Average EEG prediction | Subtracted from all maps, removing what every query shares |
| Class-name text ("a dog") | What a correct map should look like |
| Image's own embedding | Ceiling |

**Why the result is "seed", not proof of location.**
- The maps are just similarity scores, so *any* query that knows "dog" will light up dog patches.
- That shows the EEG knows *what*, not *where*.
- **Analogy:** if you shout "dog!" in a park, people will look at the dog. That doesn't mean *you* knew
  where the dog was.
- The bounding-box test will check *where*.

### 9.10 Time-bin occlusion (RQ4)

**In simple terms.** Split the 0–500 ms into 50 ms slices (11 bins). Blank out one slice at a time, for all
electrodes or one group, and see how much worse decoding gets.

**Analogy.** Muting one second of a song at a time to find which part makes it recognisable, such as the
chorus.

### 9.11 Integration (O6)

The new time- and region-aware embeddings will replace the old single embedding at the start of the drawing
pipeline: refinement → IP-Adapter → SD 1.5. We may also try ATM-S's own generator, which needs the larger
ViT-H/14 CLIP.

---

## 10 · Datasets and evaluation strategy

### 10.1 Why two datasets?

Each question goes where its answer key is trustworthy:
- **emotion timing → SEED-IV**, whose labels pass our controls;
- **image regions → EEG-ImageNet**, which has images.

**Analogy.** You test a thermometer in a lab with a calibrated reference, and a camera in a photo studio.
You wouldn't test the thermometer with the camera's reference.

### 10.2 Evaluation table, in plain words

| Level | We measure… | …and compare with |
|---|---|---|
| Temporal emotion | Accuracy for unseen people; kappa; ΔE AUC | A model trained on scrambled labels; raw EEG change; 5 seeds |
| Spatial | How much switching off electrodes hurts; whether maps match the object | Random electrodes; another trial's EEG; the true image |
| Reconstruction | 2-way identification, retrieval, FID | Noise input; true image |
| Affective alignment | Kappa against **human** emotion ratings | Chance; noise input |

### 10.3 Splits

- **Held-out:** never touched in training or model selection.
- **LOSO:** new people at test time.
- **Block-aware:** see below.

### 10.4 The block-design problem

**In simple terms.**
- EEG-ImageNet shows all 50 images of a class back to back.
- Over a few minutes, the brain drifts: tiredness, electrode gel drying, attention.
- So all "dog" trials share a similar *drift state*, and all "car" trials share another.
- A model could learn to recognise the *drift* instead of the *dog*.
- A random train/test split puts neighbouring trials from the same block in both sets, which makes this
  cheating easy.

**Analogy.** A teacher marks all the history essays on Monday morning, when fresh, and all the science
essays on Friday evening, when tired. If you try to predict the subject from the *marking style*, you'll
succeed, but you've learned the teacher's mood, not the subject.

**This is a known problem.** Li et al. (TPAMI 2021) showed that a famous EEG dataset's results collapsed when
tested properly. DreamDiffusion used that dataset.

**Our test (s24).**
- **Random split:** random trials are held out, as in the original ARISE.
- **Block split:** 16 entire classes (whole blocks) are held out. The model never sees those blocks or
  classes, so this is **zero-shot**.
- For both: 5 repeats per person, a fixed 40 epochs, no picking the best model on test data.

**Result.**
- Between-class 2-way drops from 64.0% to 56.7%, so about half the margin over chance is block- or
  class-related.
- But it is **still above chance in all 16 people**, so real decoding exists.
- Telling apart two images *of the same class* (same block) stays the same in both splits (53.7% vs. 53.4%).
  That part doesn't depend on block sharing.

**Why we can't fully separate the causes.** Holding out blocks also holds out classes, so some of the drop
may just be "unseen classes are harder", which is normal.

**Conclusion.** The random-split numbers are **upper bounds**. Future EEG-ImageNet results report both
splits.

---

## 11 · Progress: what each result means

### RQ1, temporal context: **holds**

- The Transformer gets 61.2% per window vs. 57.5% for smoothing with the same 32 s: +3.7 points.
  - p = 0.005, better in 14 of 15 people and in all 5 seeds.
- Per clip: +4.8 points.
- Smoothing alone actually makes clip accuracy *worse*, so the Transformer isn't just averaging.
- The floor (scrambled labels) sits at 33.6%, i.e. chance for 3 classes, so the test setup is clean.

**Analogy.** Two viewers watched the same 32 seconds of film. One just averaged their moment-to-moment
impressions. The other actually followed the story. The one who followed the story guessed the mood
better, consistently, across 14 of 15 films.

### RQ1, ΔE: **partly holds**

- Only the Transformer's ΔE separates real emotion changes from mere film cuts: AUC 0.63.
- Scrambled labels give 0.53, and raw EEG gives 0.49 (coin flip).
- But it takes ~20–30 s, and the model switches to the new emotion in only about half the cuts.

**Analogy.** The smoke detector does go off for real smoke and not for the warm cup, but only after 25
seconds, and only half the time.

**Why so slow?** The model was trained with one label per 2–4 minute clip, so it learned slow moods, not
quick shifts. Continuous ratings will fix this.

### RQ2: **needs better data**

- How long an emotion "lasts" ranges from 5 s to 55 s depending *only* on how much the model smooths.
- So persistence measures the model, not the person.
- Change timing does match across people, but the *scrambled-label* model shows it most strongly. So it is
  the film's visual changes driving the EEG, not emotion.

**Analogy.** Measuring how long a song "stays popular" using a chart that only updates once a month: every
song lasts at least a month, because of the chart, not the song.

**Why this is still a result.** It tells us exactly what data the next phase needs: second-by-second
emotion ratings.

### RQ3, channels: **holds**

- Switching off occipital electrodes costs 4.5 points vs. 1.7 for random ones. Parietal costs 3.0 vs. 1.3.
- Frontal and central cost *less* than random.
- So the encoder reads **visual brain areas**, not eye blinks (frontal) or jaw muscles.

**Analogy.** When you bench the strikers the team stops scoring, but benching the goalkeeper doesn't affect
scoring at all. So the strikers are doing the scoring.

### RQ3, image regions: **seed**

The EEG moves the heat map toward the right class (0.185 vs. 0.104 for wrong-trial EEG). As explained in
9.9, that is *what*, not yet *where*.

### RQ4, time: **seed**

- Blanking 96–384 ms hurts decoding, most at 144–192 ms.
- That is exactly when the brain's known visual responses happen: the **N1 and P2** components, bumps in the
  EEG ~150–250 ms after an image appears.
- So the model uses genuine visual processing.

**Analogy.** Muting the song at the chorus makes it unrecognisable; muting the silence before it doesn't.

**The odd 0–48 ms effect.**
- There is a small effect before the image could even reach the visual cortex.
- It is probably leftover activity from the *previous* image, which is the same class in a block.
- Also, that window was used for baseline correction.
- It is a side effect of the block design, not real vision.

### Block-design check: **holds, reduced**

See 10.4.

---

## 12 · Work plan and what comes next

| Step | In simple terms | Why |
|---|---|---|
| Valid affect ground truth | Use images with human mood ratings (OASIS: 900 images rated by 822 people), or run a small rating study | Both current emotion labellers failed; we need a trustworthy answer key |
| Continuous ratings | A dataset where people rate their emotion second by second | So RQ1 can be tested within a clip and RQ2 can be answered |
| Bounding-box test | ILSVRC provides human-drawn boxes around the object in each photo. Check whether EEG maps put more weight inside the box than shuffled EEG does | Moves RQ3 from *what* to *where* |
| Time × region (RQ4) | Repeat the map tests for each time slice | Completes the time × channel × patch table |
| Integration (O6) + evaluation (O7) | Plug everything into image generation and test with the full protocol | The final system |

**The pointing game.**
- For each map, is the single hottest patch inside the object box?
- **Analogy:** "point to the dog". Did you point inside the dog's outline?

**Risks, simply:**
- **No dataset has both EEG and mood-rated images.** Use separate datasets for each part, plus a small human
  study.
- **EEG may not know *where* at all.** Then report it honestly as a well-controlled negative result.
- **Block confound.** Always report block-aware splits.
- **Shared single GPU.** Small fixed recipes, saved features and CPU-only analysis where possible.

---

## 13 · Why negative results are fine (if the panel pushes)

- Finding that a metric is broken *before* building on it saves the entire dissertation from resting on
  sand.
- Every serious field has gone through this. The block-design paper (Li et al., 2021) is now one of the
  most cited in EEG decoding precisely because it showed earlier results were flawed.

**Analogy.** A building inspector who finds cracks in the foundation before the next floor is built isn't
failing the project; they're saving it.

---

## 14 · One-paragraph summary to remember

> ARISE turns EEG into images through CLIP and Stable Diffusion. When I re-checked it with proper
> controls (luck, noise and perfect-answer baselines, on unseen data), the image content signal turned out
> to be real but weak, and on par with the official ATM-S method. The emotion score turned out to be pure
> chance, because neither emotion labeller works on this dataset. The retrieval number had leaked from
> training data, and the refinement gain was the model collapsing to the average. The dissertation
> therefore studies emotion timing on SEED-IV, where labels are trustworthy: a causal Transformer already
> beats simple averaging, and its change signal detects real emotion changes, though slowly. On the image
> side, the encoder reads visual cortex at visual-response times, which is the starting point for mapping
> brain signals to image regions. Next come trustworthy emotion ratings, continuous ratings, the
> object-location test, and integration into reconstruction.
