"""
Phase 16 — External Baseline: official ATM-S encoder vs. ARISE s5, same split and same test

Reviewers asked for a reproduced comparison against Li et al. (NeurIPS 2024). Their generation
pipeline needs CLIP ViT-H/14 embeddings of the stimulus pixels, so this phase compares the part that
runs on our cached ViT-B/32 embeddings: the EEG→CLIP encoder, scored by image retrieval.

- Split: s5's own per-subject split, rebuilt exactly (valid trials in .pth file order,
  randperm(seed=42+sub), first 10% = held-out). Verified by reproducing each s5 checkpoint's saved
  held-out class top-1.
- ARISE: the existing s5 checkpoints (original encoder, the one CLAUDE.md says to use for retrieval).
  Note: s5 picked its best epoch on this held-out set, so its held-out numbers are slightly optimistic.
- ATM-S: official model code (s16_atms_official_model.py, shape-adapted) trained with the official
  recipe (AdamW 3e-4, 40 epochs, batch 64, loss 0.99*image + 0.01*text with "This picture is
  {class}" prompts) on s5's training trials; final epoch is used, with no selection on held-out data.
- Test (identical for both): 200-way image retrieval among 200 held-out images (one trial each),
  top-1/top-5, plus 2/4/10/50-way; 80-way class top-1 against class centroids. The same test on 200
  training trials quantifies train/held-out leakage (s9 drew its 400 test trials from all trials).

Input:  EEG-ImageNet/dataset/*.pth, checkpoints/clip_image_embeddings.pt,
        checkpoints/eeg_clip_encoder_sub{0-15}.pt, data/image_stimulus_labels.json
Output: data/eeg_imagenet_preproc_cache.npz, checkpoints/atms_official_sub{0-15}.pt,
        data/external_baseline_atms_results.json
"""

import os
import sys
import json
import time
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s5_train_clip_alignment import EEGCLIPEncoder, preprocess_eeg
from s10b_multi_subject_eval_ipadapter import clip_get_text_features
from s13_significance_tests import bootstrap_ci
from s16_atms_official_model import ATMS

# ─── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR = "EEG-ImageNet/dataset"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
IMAGE_LABELS_PATH = "data/image_stimulus_labels.json"
PREPROC_CACHE = "data/eeg_imagenet_preproc_cache.npz"
RESULTS_PATH = "data/external_baseline_atms_results.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine

SUBJECTS = list(range(16))
SPLIT_SEED = 42           # s5's SEED
VAL_FRACTION = 0.1        # s5's VAL_FRACTION
ATMS_LR = 3e-4            # official defaults
ATMS_EPOCHS = 40
ATMS_BATCH = 64
ATMS_ALPHA = 0.99
POOL_SIZE = 200
N_WAYS = [2, 4, 10, 50]
N_WAY_DRAWS = 50
EVAL_SEED = 42


def build_cache(clip_embeddings):
    """Preprocessed EEG for every valid trial, in s5's cache order."""
    if os.path.exists(PREPROC_CACHE):
        with np.load(PREPROC_CACHE, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
    import gc
    eeg, subj, images = [], [], []
    pth_files = sorted(os.path.join(DATASET_DIR, f) for f in os.listdir(DATASET_DIR) if f.endswith(".pth"))
    for pth in pth_files:
        print(f"  Preprocessing {os.path.basename(pth)}...")
        data = torch.load(pth, map_location="cpu", weights_only=False)
        for trial in data["dataset"]:
            if trial["image"] not in clip_embeddings:
                continue
            eeg.append(preprocess_eeg(trial["eeg_data"].numpy().astype(np.float32)).numpy())
            subj.append(int(trial["subject"]))
            images.append(trial["image"])
        del data
        gc.collect()
    cache = {"eeg": np.stack(eeg).astype(np.float32), "subj": np.array(subj), "images": np.array(images)}
    np.savez(PREPROC_CACHE, **cache)
    return cache


def s5_split(subj, sub):
    idx = np.where(subj == sub)[0]
    n_val = int(VAL_FRACTION * len(idx))
    perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(SPLIT_SEED + sub)).numpy()
    return idx[perm[n_val:]], idx[perm[:n_val]]


@torch.no_grad()
def embed(model, eeg, kind):
    model.eval()
    out = []
    for i in range(0, len(eeg), 256):
        x = torch.from_numpy(eeg[i:i + 256]).to(DEVICE)
        if kind == "atms":
            out.append(model(x, torch.zeros(len(x), dtype=torch.long, device=DEVICE)))
        else:
            out.append(model(x))
    return F.normalize(torch.cat(out).float(), dim=-1)


def retrieval(pred, targets, rng):
    """pred, targets: [n, d] normalized, row i is trial i's own image (one trial per image)."""
    sims = pred @ targets.T
    own = sims.diag()
    rank = (sims > own[:, None]).sum(1)
    out = {"top1": float((rank < 1).float().mean()), "top5": float((rank < 5).float().mean())}
    n = len(own)
    for k in N_WAYS:
        acc = []
        for i in range(n):
            others = np.delete(np.arange(n), i)
            for _ in range(N_WAY_DRAWS):
                d = rng.choice(others, k - 1, replace=False)
                acc.append(float((sims[i, d] < own[i]).all()))
        out[f"{k}way"] = float(np.mean(acc))
    return out


def class_top1(pred, labels, centroids):
    return float(((pred @ centroids.T).argmax(1).cpu().numpy() == labels).mean())


def train_atms(eeg, img_feats, txt_feats, seed):
    torch.manual_seed(seed)
    model = ATMS().to(DEVICE)
    optimizer = AdamW(itertools.chain(model.parameters()), lr=ATMS_LR)
    X = torch.from_numpy(eeg).to(DEVICE)
    for epoch in range(ATMS_EPOCHS):
        model.train()
        perm = torch.randperm(len(X), device=DEVICE)
        total = 0.0
        for b in range(len(perm) // ATMS_BATCH):  # drop_last=True, as in the official loader
            idx = perm[b * ATMS_BATCH:(b + 1) * ATMS_BATCH]
            optimizer.zero_grad()
            feats = model(X[idx], torch.zeros(len(idx), dtype=torch.long, device=DEVICE)).float()
            img_loss = model.loss_func(feats, img_feats[idx], model.logit_scale)
            text_loss = model.loss_func(feats, txt_feats[idx], model.logit_scale)
            loss = ATMS_ALPHA * img_loss + (1 - ATMS_ALPHA) * text_loss
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch in (0, ATMS_EPOCHS - 1) or (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch + 1:2d}  loss {total / (len(perm) // ATMS_BATCH):.4f}")
    model.eval()
    return model


def main():
    clip_embeddings = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    cache = build_cache(clip_embeddings)
    print(f"Trials: {len(cache['subj'])}, EEG shape {cache['eeg'].shape[1:]}, device {DEVICE}")
    image_emb = torch.stack([F.normalize(clip_embeddings[n].float(), dim=-1) for n in cache["images"]]).to(DEVICE)
    synsets = np.array([n.split("_")[0] for n in cache["images"]])

    # class text features, official prompt template
    with open(IMAGE_LABELS_PATH) as f:
        class_name = {v["synset"]: v["class_name"] for v in json.load(f).values()}
    from transformers import CLIPProcessor, CLIPModel
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    syn_list = sorted(class_name)
    with torch.no_grad():
        inputs = clip_processor(text=[f"This picture is {class_name[s]}" for s in syn_list],
                                return_tensors="pt", padding=True).to(DEVICE)
        text_by_syn = dict(zip(syn_list, F.normalize(clip_get_text_features(clip_model, **inputs), dim=-1)))
    del clip_model
    text_emb = torch.stack([text_by_syn[s] for s in synsets])

    results = {"per_subject": {}}
    for sub in SUBJECTS:
        t0 = time.time()
        rng = np.random.default_rng(EVAL_SEED + sub)
        tr, va = s5_split(cache["subj"], sub)
        ckpt = torch.load(os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub}.pt"),
                          map_location="cpu", weights_only=False)
        arise = EEGCLIPEncoder().to(DEVICE)
        arise.load_state_dict(ckpt["model_state_dict"])
        cents = F.normalize(ckpt["class_centroids"].float(), dim=-1).to(DEVICE)
        syn_idx = {s: i for i, s in enumerate(ckpt["synset_list"])}
        labels = np.array([syn_idx[s] for s in synsets])

        # split check: reproduce s5's saved held-out class top-1
        arise_va = embed(arise, cache["eeg"][va], "arise")
        ct1 = class_top1(arise_va, labels[va], cents)
        saved = ckpt["best_metrics"]["cls_top1"]
        split_ok = abs(ct1 - saved) < 1e-6 and len(va) == ckpt["best_metrics"]["n_samples"]
        print(f"\nSubject {sub}: {len(tr)} train / {len(va)} held-out | s5 held-out class top-1 "
              f"recomputed {ct1:.4f} vs saved {saved:.4f} -> {'OK' if split_ok else 'MISMATCH'}")

        ckpt_path = os.path.join(CHECKPOINT_DIR, f"atms_official_sub{sub}.pt")
        if os.path.exists(ckpt_path):
            atms = ATMS().to(DEVICE)
            atms.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
        else:
            atms = train_atms(cache["eeg"][tr], image_emb[tr], text_emb[tr], EVAL_SEED + sub)
            torch.save({"model_state_dict": atms.state_dict(), "subject_id": sub}, ckpt_path)

        pool_va = rng.choice(va, POOL_SIZE, replace=False)
        pool_tr = rng.choice(tr, POOL_SIZE, replace=False)
        sub_res = {"n_train": int(len(tr)), "n_heldout": int(len(va)), "split_check_ok": bool(split_ok)}
        for name, model, kind in [("arise_s5", arise, "arise"), ("atms_official", atms, "atms")]:
            r = {}
            for split_name, pool in [("heldout", pool_va), ("train", pool_tr)]:
                p = embed(model, cache["eeg"][pool], kind)
                r[split_name] = retrieval(p, image_emb[pool], rng)
            r["heldout"]["class_top1_80way"] = class_top1(embed(model, cache["eeg"][va], kind), labels[va], cents)
            sub_res[name] = r
            print(f"  {name:14s} held-out top1 {r['heldout']['top1']:.3f} top5 {r['heldout']['top5']:.3f} "
                  f"2way {r['heldout']['2way']:.3f} cls80 {r['heldout']['class_top1_80way']:.3f} | "
                  f"TRAIN top1 {r['train']['top1']:.3f} top5 {r['train']['top5']:.3f}")
        results["per_subject"][str(sub)] = sub_res
        print(f"  ({time.time() - t0:.0f}s)")
        del arise, atms
        torch.cuda.empty_cache()

    # ── Aggregate ─────────────────────────────────────────────────────────────
    chance = {"top1": 1 / POOL_SIZE, "top5": 5 / POOL_SIZE, "class_top1_80way": 1 / 80,
              **{f"{k}way": 1 / k for k in N_WAYS}}
    agg = {}
    print("\n" + "=" * 92)
    print(f"Mean over {len(SUBJECTS)} subjects (200-way pool; chance top1 0.005, top5 0.025, 2-way 0.5, cls80 0.0125)")
    print("=" * 92)
    for name in ["arise_s5", "atms_official"]:
        agg[name] = {}
        for split_name in ["heldout", "train"]:
            agg[name][split_name] = {}
            for m in results["per_subject"]["0"][name][split_name]:
                x = np.array([results["per_subject"][str(s)][name][split_name][m] for s in SUBJECTS])
                lo, hi, _ = bootstrap_ci(x)
                e = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "ci95": [lo, hi], "chance": chance[m]}
                if split_name == "heldout":
                    e["wilcoxon_p_vs_chance"] = float(stats.wilcoxon(x - chance[m]).pvalue)
                agg[name][split_name][m] = e
            h = agg[name][split_name]
            print(f"{name:14s} {split_name:8s} top1 {h['top1']['mean']:.3f}±{h['top1']['std']:.3f}  "
                  f"top5 {h['top5']['mean']:.3f}  2way {h['2way']['mean']:.3f}  10way {h['10way']['mean']:.3f}  "
                  f"50way {h['50way']['mean']:.3f}"
                  + (f"  cls80 {h['class_top1_80way']['mean']:.3f}" if "class_top1_80way" in h else ""))
    agg["paired_heldout_arise_vs_atms"] = {}
    for m in ["top1", "top5", "2way", "10way", "class_top1_80way"]:
        a = np.array([results["per_subject"][str(s)]["arise_s5"]["heldout"][m] for s in SUBJECTS])
        b = np.array([results["per_subject"][str(s)]["atms_official"]["heldout"][m] for s in SUBJECTS])
        p = float(stats.wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
        agg["paired_heldout_arise_vs_atms"][m] = {"diff_mean": float((a - b).mean()), "wilcoxon_p": p}
        print(f"  held-out {m:16s} ARISE − ATM-S = {(a - b).mean():+.4f}  Wilcoxon p = {p:.4f}")
    print(f"Split check passed for {sum(results['per_subject'][str(s)]['split_check_ok'] for s in SUBJECTS)}/16 subjects")
    results["aggregate"] = agg

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
