"""
Phase 22 — RQ3 seed: where in the image does the EEG embedding point, and which EEG channels drive it?
(`plan.md` §27, EEG-ImageNet, per-subject s5 encoders, s5 held-out trials only, no training)

Spatial maps. Each stimulus is encoded by CLIP ViT-B/32 into 7×7 patch embeddings in CLIP's joint
space, MaskCLIP-style (last block's value path, then post-LN and projection; Zhou et al. 2022). A query
vector q gives a map m_q = cos(q, patch). Queries, all for the same image:
  eeg      s5 encoder output for the trial                                  (the thing tested)
  shuffled s5 output for a held-out trial of a *different class*, same subject (EEG floor)
  mean     mean CLIP embedding of the subject's training images            (image-only prior)
  text     "a photo of a {class}"                                           (class ceiling)
  image    the stimulus's own global CLIP embedding                         (image ceiling)
Every map is dominated by the image itself (all queries see the same patches), so maps are compared
after subtracting the mean-query map: Δ_q = m_q − m_mean. Alignment = Pearson r(Δ_q, Δ_text) over the
49 patches: does the EEG move the map the way the true class name does?
Caveat: maps are linear in q, so EEG that decodes *what* (class semantics) will also move the map
toward where that class is. A positive alignment therefore shows semantic decoding localizes on the
object, not that EEG carries spatial information of its own. That needs the box/location test (part 2).

Box test (part 2, runs only if BOX_CSV exists): ILSVRC training boxes (LOC_train_solution.csv).
Box mass = share of the positive part of Δ_q inside the union of boxes; pointing game = argmax patch
of Δ_q inside a box; chance = box area fraction.

Channel attribution ("which EEG signals"). Groups of channels (SEED-IV 62-channel order, verified on
EEG-ImageNet in Phase 22's notes: electrode distance vs. signal correlation r = −0.90) are occluded
(set to 0 = the per-channel mean after s5's z-scoring), and the drop in held-out 2-way retrieval and in
map alignment is compared with occluding the same number of random channels.

Input:  data/eeg_imagenet_preproc_cache.npz (s16), checkpoints/eeg_clip_encoder_sub*.pt,
        checkpoints/clip_image_embeddings.pt, data/image_stimulus_labels.json, STIMULUS_DIR
Output: data/rq3_patch_attribution_results.json, data/rq3_patch_maps.npz
"""

import os
import sys
import json
import csv

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from transformers import CLIPModel, CLIPProcessor

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s5_train_clip_alignment import EEGCLIPEncoder
from s16_external_baseline_atms import build_cache, s5_split

# ─── Config ───────────────────────────────────────────────────────────────────
STIMULUS_DIR = "/mnt/zoneA/arise_data/imagenet_stimuli/train"
BOX_CSV = "/mnt/zoneA/arise_data/imagenet_boxes/LOC_train_solution.csv"
CHECKPOINT_DIR = "checkpoints"
CLIP_CACHE_PATH = "checkpoints/clip_image_embeddings.pt"
IMAGE_LABELS_PATH = "data/image_stimulus_labels.json"
CLIP_MODEL = "openai/clip-vit-base-patch32"
RESULTS_PATH = "data/rq3_patch_attribution_results.json"
MAPS_PATH = "data/rq3_patch_maps.npz"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine
SUBJECTS = list(range(16))
GRID = 7
N_RANDOM_OCCLUSION = 20
SEED = 42

SEED_CH = ['FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7',
           'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4',
           'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1',
           'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ',
           'O2', 'CB2']


def channel_groups():
    g = {"frontal": [], "central": [], "temporal": [], "parietal": [], "occipital": []}
    for i, c in enumerate(SEED_CH):
        if c.startswith(("FT", "T")):
            g["temporal"].append(i)
        elif c.startswith(("FP", "AF")) or (c.startswith("F") and not c.startswith("FC")):
            g["frontal"].append(i)
        elif c.startswith(("FC", "C")) and not c.startswith("CB"):
            g["central"].append(i)
        elif c.startswith("P") and not c.startswith("PO"):
            g["parietal"].append(i)
        else:
            g["occipital"].append(i)          # PO*, O*, CB*
    g["left_posterior"] = [i for i, c in enumerate(SEED_CH) if c.startswith(("P", "O", "CB"))
                           and c[-1].isdigit() and int(c[-1]) % 2 == 1]
    g["right_posterior"] = [i for i, c in enumerate(SEED_CH) if c.startswith(("P", "O", "CB"))
                            and c[-1].isdigit() and int(c[-1]) % 2 == 0]
    return g


# ─── CLIP patch embeddings ───────────────────────────────────────────────────

@torch.no_grad()
def clip_features(names, model, processor):
    """Global embedding (as get_image_features) and MaskCLIP patch embeddings, both L2-normalized."""
    vm = model.vision_model
    last = vm.encoder.layers[-1]
    glob, patch = [], []
    for i in range(0, len(names), 64):
        ims = [Image.open(os.path.join(STIMULUS_DIR, n)).convert("RGB") for n in names[i:i + 64]]
        px = processor(images=ims, return_tensors="pt")["pixel_values"].to(DEVICE)
        out = vm(pixel_values=px, output_hidden_states=True)
        g = model.visual_projection(out.pooler_output)
        h = out.hidden_states[-2]                                   # input to the last block
        v = last.self_attn.out_proj(last.self_attn.v_proj(last.layer_norm1(h)))
        p = model.visual_projection(vm.post_layernorm(v[:, 1:]))   # (B, 49, 512)
        glob.append(F.normalize(g, dim=-1).cpu())
        patch.append(F.normalize(p, dim=-1).cpu())
    return torch.cat(glob), torch.cat(patch)


@torch.no_grad()
def text_features(classes, model, processor):
    tok = processor(text=[f"a photo of a {c}" for c in classes], return_tensors="pt", padding=True).to(DEVICE)
    out = model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
    return F.normalize(model.text_projection(out.pooler_output), dim=-1).cpu()


def load_boxes(names):
    if not os.path.exists(BOX_CSV):
        return None
    want = {n[:-5] for n in names}
    boxes = {}
    with open(BOX_CSV) as f:
        for row in csv.DictReader(f):
            if row["ImageId"] in want:
                v = row["PredictionString"].split()
                boxes[row["ImageId"] + ".JPEG"] = [tuple(int(x) for x in v[i + 1:i + 5]) for i in range(0, len(v), 5)]
    return boxes


def box_mask(name, boxes, processor):
    """Union of boxes on the 7×7 patch grid after CLIP's resize + center crop."""
    w, h = Image.open(os.path.join(STIMULUS_DIR, name)).size
    s = 224 / min(w, h)
    ox, oy = (w * s - 224) / 2, (h * s - 224) / 2
    m = np.zeros((224, 224), bool)
    for x0, y0, x1, y1 in boxes[name]:
        a, b = int(max(0, x0 * s - ox)), int(min(224, x1 * s - ox))
        c, d = int(max(0, y0 * s - oy)), int(min(224, y1 * s - oy))
        if b > a and d > c:
            m[c:d, a:b] = True
    return m.reshape(GRID, 32, GRID, 32).mean((1, 3)).reshape(-1)   # fraction of each patch inside


# ─── Metrics ─────────────────────────────────────────────────────────────────

def two_way(pred, targets):
    sims = pred @ targets.T
    own = sims.diag()[:, None]
    off = ~torch.eye(len(own), dtype=torch.bool)
    return float((own > sims)[off].float().mean())


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1) + 1e-12)


@torch.no_grad()
def encode(enc, eeg):
    return torch.cat([F.normalize(enc(torch.from_numpy(eeg[i:i + 256]).to(DEVICE)).float(), dim=-1).cpu()
                      for i in range(0, len(eeg), 256)])


def main():
    rng = np.random.default_rng(SEED)
    clip_emb = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    labels = json.load(open(IMAGE_LABELS_PATH))
    cache = build_cache(clip_emb)
    subj, images = cache["subj"], cache["images"]
    on_disk = set(f for f in os.listdir(STIMULUS_DIR) if f.endswith(".JPEG"))

    model = CLIPModel.from_pretrained(CLIP_MODEL).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    stim = sorted(on_disk & set(images.tolist()))
    g_emb, p_emb = clip_features(stim, model, processor)
    idx_of = {n: i for i, n in enumerate(stim)}
    cached = F.normalize(torch.stack([clip_emb[n].float() for n in stim]), dim=-1)
    agree = (g_emb * cached).sum(1)
    print(f"{len(stim)} stimuli on disk; recomputed vs cached global CLIP cos: mean {agree.mean():.4f}, min {agree.min():.4f}")
    classes = sorted({labels[n]["class_name"] for n in images.tolist()})
    t_emb = text_features(classes, model, processor)
    t_of = {c: t_emb[i] for i, c in enumerate(classes)}

    # instrument check: does the class-text map peak on its own image's patches more than other classes'?
    own_t = torch.stack([t_of[labels[n]["class_name"]] for n in stim])
    m_text = torch.einsum("npd,nd->np", p_emb, own_t).numpy()
    m_other = torch.einsum("npd,nd->np", p_emb, own_t[rng.permutation(len(stim))]).numpy()
    print(f"instrument: max patch cos to own-class text {m_text.max(1).mean():.4f} vs random class {m_other.max(1).mean():.4f}")

    boxes = load_boxes(stim)
    masks = None
    if boxes:
        masks = {n: box_mask(n, boxes, processor) for n in stim if n in boxes}
        print(f"boxes: {len(masks)}/{len(stim)} stimuli have ILSVRC boxes")
    else:
        print("boxes: not available (BOX_CSV missing) — box test skipped")

    groups = channel_groups()
    print("channel groups:", {k: len(v) for k, v in groups.items()})
    QUERIES = ["eeg", "shuffled", "mean", "text", "image"]
    per_sub, occl = [], []
    saved = {q: [] for q in QUERIES}
    saved_meta = {"subj": [], "image": []}
    for sub in SUBJECTS:
        ck = torch.load(os.path.join(CHECKPOINT_DIR, f"eeg_clip_encoder_sub{sub}.pt"), map_location="cpu", weights_only=False)
        enc = EEGCLIPEncoder().to(DEVICE).eval()
        enc.load_state_dict(ck["model_state_dict"])
        tr, va = s5_split(subj, sub)
        mean_q = F.normalize(torch.stack([clip_emb[n].float() for n in images[tr]]).mean(0), dim=0)
        eeg_va = cache["eeg"][va]
        tgt_va = F.normalize(torch.stack([clip_emb[n].float() for n in images[va]]), dim=-1)
        pred_va = encode(enc, eeg_va)
        base_2way = two_way(pred_va, tgt_va)

        # map trials: held-out with image on disk; shuffled = a held-out trial of another class
        k = np.array([n in idx_of for n in images[va]])
        names = images[va][k]
        cls = np.array([labels[n]["class_name"] for n in names])
        pred = pred_va[torch.from_numpy(k)]
        shuf_src = np.empty(len(names), int)
        for i in range(len(names)):
            cand = np.where(cls != cls[i])[0]
            shuf_src[i] = rng.choice(cand)
        P = p_emb[[idx_of[n] for n in names]]
        q = {"eeg": pred, "shuffled": pred[shuf_src], "mean": mean_q.expand(len(names), -1),
             "text": torch.stack([t_of[c] for c in cls]), "image": g_emb[[idx_of[n] for n in names]]}
        maps = {kq: torch.einsum("npd,nd->np", P, v).numpy() for kq, v in q.items()}
        delta = {kq: maps[kq] - maps["mean"] for kq in QUERIES if kq != "mean"}
        row = {"subject": sub, "n_heldout": int(len(va)), "n_maps": int(len(names)), "two_way": base_2way}
        for kq in ["eeg", "shuffled", "image"]:
            row[f"align_{kq}"] = float(np.mean(rowcorr(delta[kq], delta["text"])))
        for kq in QUERIES:
            saved[kq].append(maps[kq].astype(np.float32))
        saved_meta["subj"].append(np.full(len(names), sub))
        saved_meta["image"].append(names)

        if masks:
            hb = np.array([n in masks for n in names])
            M = np.stack([masks[n] for n in names[hb]])
            inside = M >= 0.5
            row["n_box"] = int(hb.sum())
            row["box_area"] = float(M.mean())
            for kq in ["eeg", "shuffled", "text", "image"]:
                d = np.clip(delta[kq][hb], 0, None)
                row[f"boxmass_{kq}"] = float(np.mean((d * M).sum(1) / (d.sum(1) + 1e-12)))
                row[f"pointing_{kq}"] = float(np.mean(inside[np.arange(len(d)), delta[kq][hb].argmax(1)]))

        # channel-group occlusion
        orow = {"subject": sub}
        def occluded(chs):
            x = eeg_va.copy()
            x[:, chs] = 0.0
            p = encode(enc, x)
            dl = torch.einsum("npd,nd->np", P, p[torch.from_numpy(k)]).numpy() - maps["mean"]
            return two_way(p, tgt_va), float(np.mean(rowcorr(dl, delta["text"])))
        for gname, chs in groups.items():
            tw, al = occluded(chs)
            rnd = [occluded(rng.choice(62, len(chs), replace=False)) for _ in range(N_RANDOM_OCCLUSION)]
            orow[gname] = {"n_ch": len(chs), "two_way": tw, "align": al,
                           "random_two_way": float(np.mean([r[0] for r in rnd])),
                           "random_align": float(np.mean([r[1] for r in rnd]))}
        occl.append(orow)
        per_sub.append(row)
        print(f"sub {sub:2d}: 2-way {base_2way:.3f} | maps n={len(names)} align eeg {row['align_eeg']:+.3f} "
              f"shuf {row['align_shuffled']:+.3f} img {row['align_image']:+.3f}"
              + (f" | boxmass eeg {row['boxmass_eeg']:.3f} shuf {row['boxmass_shuffled']:.3f} text {row['boxmass_text']:.3f} area {row['box_area']:.3f}" if masks else "")
              + f" | occ 2-way occipital {orow['occipital']['two_way']:.3f} (random {orow['occipital']['random_two_way']:.3f})")
        del enc
        torch.cuda.empty_cache()

    np.savez(MAPS_PATH, **{k: np.concatenate(v) for k, v in saved.items()},
             subj=np.concatenate(saved_meta["subj"]), image_name=np.concatenate(saved_meta["image"]))

    def col(key):
        return np.array([r[key] for r in per_sub])
    res = {"config": {"clip_model": CLIP_MODEL, "grid": GRID, "n_random_occlusion": N_RANDOM_OCCLUSION},
           "instrument": {"global_cos_vs_cache_mean": float(agree.mean()),
                          "text_own_max_cos": float(m_text.max(1).mean()),
                          "text_random_max_cos": float(m_other.max(1).mean())},
           "per_subject": per_sub, "occlusion": occl, "summary": {}}
    print("\n" + "=" * 90)
    print("Map alignment with the class-text map, r(Δ_q, Δ_text), mean over 16 subjects")
    print("=" * 90)
    s = res["summary"]
    for kq in ["eeg", "shuffled", "image"]:
        v = col(f"align_{kq}")
        s[f"align_{kq}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
        print(f"  {kq:9s} {v.mean():+.4f} ± {v.std(ddof=1):.4f}")
    a, b = col("align_eeg"), col("align_shuffled")
    s["align_eeg_vs_shuffled"] = {"diff": float((a - b).mean()), "p": float(stats.wilcoxon(a, b).pvalue),
                                  "subjects_eeg_better": int((a > b).sum())}
    print(f"  eeg vs shuffled: Δ {(a - b).mean():+.4f}, p={s['align_eeg_vs_shuffled']['p']:.4f}, {(a > b).sum()}/16 subjects")

    if masks:
        print("\nBox test (chance = box area fraction)")
        area = col("box_area")
        for kq in ["eeg", "shuffled", "text", "image"]:
            bm, pt = col(f"boxmass_{kq}"), col(f"pointing_{kq}")
            s[f"box_{kq}"] = {"boxmass": float(bm.mean()), "pointing": float(pt.mean())}
            print(f"  {kq:9s} box mass {bm.mean():.3f}  pointing {pt.mean():.3f}  (area {area.mean():.3f})")
        for metric in ("boxmass", "pointing"):
            a, b = col(f"{metric}_eeg"), col(f"{metric}_shuffled")
            s[f"{metric}_eeg_vs_shuffled"] = {"diff": float((a - b).mean()), "p": float(stats.wilcoxon(a, b).pvalue)}
            print(f"  {metric} eeg vs shuffled: Δ {(a - b).mean():+.4f}, p={s[f'{metric}_eeg_vs_shuffled']['p']:.4f}")

    print("\nChannel-group occlusion (16 subjects): drop vs. intact, and vs. same number of random channels")
    base = col("two_way")
    base_al = col("align_eeg")
    s["occlusion"] = {}
    for gname in groups:
        tw = np.array([o[gname]["two_way"] for o in occl])
        rt = np.array([o[gname]["random_two_way"] for o in occl])
        al = np.array([o[gname]["align"] for o in occl])
        ra = np.array([o[gname]["random_align"] for o in occl])
        s["occlusion"][gname] = {
            "n_ch": len(groups[gname]),
            "two_way_drop": float((base - tw).mean()), "two_way_drop_random": float((base - rt).mean()),
            "p_vs_random_two_way": float(stats.wilcoxon(tw, rt).pvalue),
            "align_drop": float((base_al - al).mean()), "align_drop_random": float((base_al - ra).mean()),
            "p_vs_random_align": float(stats.wilcoxon(al, ra).pvalue)}
        o = s["occlusion"][gname]
        print(f"  {gname:16s} ({len(groups[gname]):2d} ch) 2-way drop {o['two_way_drop']*100:+.2f} pts "
              f"(random {o['two_way_drop_random']*100:+.2f}, p={o['p_vs_random_two_way']:.4f}) | "
              f"align drop {o['align_drop']:+.4f} (random {o['align_drop_random']:+.4f}, p={o['p_vs_random_align']:.4f})")

    with open(RESULTS_PATH, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
