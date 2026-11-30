"""
Phase 15 — RQ1 Preliminary Seed: Temporal Emotion Trajectories on SEED-IV (`plan.md` §25)

Does temporal context improve emotional-state estimation over treating each EEG window
independently? Uses SEED-IV, not EEG-ImageNet: Phase 13c showed the s2 labels on EEG-ImageNet
aren't stimulus-driven, while SEED-IV has clip-level emotion labels and minutes-long trials.

Pipeline: raw EEG -> 2s non-overlapping windows -> 5-band DE (computed here, so there's no temporal
smoothing leak from the dataset's moving-average/LDS features) -> z-score per subject-session.
15-fold leave-one-subject-out, 3 classes (same mapping as s1). All models are evaluated on the
same windows (t >= CONTEXT-1, so every model has its full causal context available):

  independent   s1's EEGEmotionCNN on each window
  smoothed      independent probabilities averaged over the past CONTEXT windows (causal)
  transformer   same CNN blocks + causal Transformer over the past CONTEXT windows, end to end
  permuted      independent CNN trained with clip labels shuffled within subject-session (floor)

Caveat: labels are constant within a clip, so window accuracy rewards averaging. Transformer vs.
smoothed (same context) is the informative comparison, not either vs. independent. It says nothing
about moment-to-moment emotion change, for which no ground truth exists. So trajectory validity is
tested separately: subjects in a session watched the same clips, so a stimulus-locked trajectory
should correlate across subjects over time (inter-subject correlation, ISC; each held-out subject
vs. the mean of the others, within clip, null = random circular shifts). ΔE(t) = ||E(t) - E(t-1)||.

z-scoring uses the held-out subject's own unlabeled session statistics (transductive).

Input:  /mnt/zoneA/arise_data/seed_iv/eeg_raw_data/{1,2,3}/<subject>_<date>.mat
Output: data/seed_iv_de_2s_cache.npz, data/rq1_temporal_probs.npz, data/rq1_temporal_results.json
"""

import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
import scipy.io as sio
from scipy import stats
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import cohen_kappa_score, f1_score

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(__file__))

from s1_train_seed_classifier import EEGEmotionCNN, LABEL_MAP, CLASS_NAMES
from s1b_train_cbramod_classifier import SESSION_LABELS, _sorted_trial_keys

# ─── Config ───────────────────────────────────────────────────────────────────
RAW_DATA_DIR = "/mnt/zoneA/arise_data/seed_iv/eeg_raw_data"
CACHE_PATH = "data/seed_iv_de_2s_cache.npz"
PROBS_PATH = "data/rq1_temporal_probs.npz"
RESULTS_PATH = "data/rq1_temporal_results.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # single GPU only — shared machine

SFREQ = 200
WINDOW_SEC = 2
FREQ_BANDS = [(1, 4), (4, 8), (8, 14), (14, 31), (31, 50)]
CONTEXT = 16            # windows (32 s)
TRAIN_STRIDE = 4
BATCH_CNN = 256
BATCH_SEQ = 64
EPOCHS_CNN = 30
EPOCHS_SEQ = 20
LR = 1e-3
WEIGHT_DECAY = 1e-4
N_ISC_NULL = 200
SEED = 42


# ─── Features ─────────────────────────────────────────────────────────────────

def build_cache():
    win = WINDOW_SEC * SFREQ
    sos = [butter(4, band, btype="band", fs=SFREQ, output="sos") for band in FREQ_BANDS]
    X, y, subj, sess, trial = [], [], [], [], []
    for session in (1, 2, 3):
        session_dir = os.path.join(RAW_DATA_DIR, str(session))
        for fname in sorted(f for f in os.listdir(session_dir) if f.endswith(".mat")):
            subject_id = int(fname.split("_")[0])
            mat = sio.loadmat(os.path.join(session_dir, fname))
            start = len(X)
            for t, key in enumerate(_sorted_trial_keys(mat)):
                raw = mat[key].astype(np.float64)
                n = raw.shape[1] // win
                de = np.empty((n, 5, 62), dtype=np.float32)
                for b, s in enumerate(sos):
                    f = sosfiltfilt(s, raw, axis=1)[:, : n * win].reshape(62, n, win)
                    de[:, b] = (0.5 * np.log(2 * np.pi * np.e * (f.var(axis=2) + 1e-12))).T
                X.append(de)
                y.append(np.full(n, LABEL_MAP[SESSION_LABELS[session][t]]))
                subj.append(np.full(n, subject_id))
                sess.append(np.full(n, session))
                trial.append(np.full(n, t))
            # z-score per subject-session
            block = np.concatenate(X[start:])
            mu, sd = block.mean(0, keepdims=True), block.std(0, keepdims=True) + 1e-6
            for i in range(start, len(X)):
                X[i] = (X[i] - mu) / sd
            print(f"  session {session} {fname}: {block.shape[0]} windows")
    data = dict(X=np.concatenate(X), y=np.concatenate(y), subj=np.concatenate(subj),
                sess=np.concatenate(sess), trial=np.concatenate(trial))
    np.savez(CACHE_PATH, **data)
    return data


def load_data():
    if os.path.exists(CACHE_PATH):
        with np.load(CACHE_PATH) as d:
            return {k: d[k] for k in d.files}
    return build_cache()


def trial_slices(data, mask):
    """Contiguous (start, end) index ranges, one per subject/session/clip, within mask."""
    idx = np.where(mask)[0]
    key = data["subj"][idx] * 10000 + data["sess"][idx] * 100 + data["trial"][idx]
    cuts = np.where(np.diff(key) != 0)[0] + 1
    return [(g[0], g[-1] + 1) for g in np.split(idx, cuts)]


# ─── Models ───────────────────────────────────────────────────────────────────

class TemporalEmotionNet(nn.Module):
    """s1's CNN blocks per window, then a causal Transformer across windows."""

    def __init__(self, num_classes=3, d_model=128, context=CONTEXT):
        super().__init__()
        self.conv_block = EEGEmotionCNN().conv_block
        self.proj = nn.Sequential(nn.Linear(128 * 8, d_model), nn.ReLU(), nn.Dropout(0.5))
        self.pos = nn.Parameter(torch.zeros(1, context, d_model))
        layer = nn.TransformerEncoderLayer(d_model, 4, 256, dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, num_classes)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(context))

    def forward(self, x):  # (B, T, 5, 62) -> (B, T, classes)
        B, T = x.shape[:2]
        h = self.proj(self.conv_block(x.flatten(0, 1)).flatten(1)).view(B, T, -1)
        h = self.transformer(h + self.pos[:, :T], mask=self.mask[:T, :T])
        return self.head(h)


def class_weights(y):
    counts = np.bincount(y, minlength=3).astype(np.float64)
    w = counts.sum() / (3 * counts)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def train_cnn(X, y, seed):
    torch.manual_seed(seed)
    model = EEGEmotionCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss(weight=class_weights(y))
    Xt, yt = torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).long().to(DEVICE)
    for _ in range(EPOCHS_CNN):
        model.train()
        perm = torch.randperm(len(yt), device=DEVICE)
        for i in range(0, len(perm) - 1, BATCH_CNN):
            b = perm[i:i + BATCH_CNN]
            if len(b) < 2:
                continue
            opt.zero_grad()
            crit(model(Xt[b]), yt[b]).backward()
            opt.step()
    model.eval()
    return model


def train_transformer(data, train_mask, seed):
    torch.manual_seed(seed)
    model = TemporalEmotionNet().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss(weight=class_weights(data["y"][train_mask]))
    starts = np.concatenate([np.arange(a, b - CONTEXT + 1, TRAIN_STRIDE)
                             for a, b in trial_slices(data, train_mask)])
    Xt = torch.from_numpy(data["X"]).to(DEVICE)
    yt = torch.from_numpy(data["y"]).long().to(DEVICE)
    offs = torch.arange(CONTEXT, device=DEVICE)
    starts_t = torch.from_numpy(starts).to(DEVICE)
    for _ in range(EPOCHS_SEQ):
        model.train()
        perm = torch.randperm(len(starts_t), device=DEVICE)
        for i in range(0, len(perm), BATCH_SEQ):
            b = perm[i:i + BATCH_SEQ]
            if len(b) < 2:
                continue
            idx = starts_t[b][:, None] + offs
            opt.zero_grad()
            crit(model(Xt[idx]).flatten(0, 1), yt[idx].flatten()).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_cnn(model, X):
    out = [torch.softmax(model(torch.from_numpy(X[i:i + 2048]).to(DEVICE)), -1).cpu()
           for i in range(0, len(X), 2048)]
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_transformer(model, X, a, b):
    """Prob at each t in [a, b) from its causal context; NaN before the context is full."""
    probs = np.full((b - a, 3), np.nan, dtype=np.float32)
    Xt = torch.from_numpy(X[a:b]).to(DEVICE)
    starts = torch.arange(0, b - a - CONTEXT + 1, device=DEVICE)
    for i in range(0, len(starts), 256):
        idx = starts[i:i + 256][:, None] + torch.arange(CONTEXT, device=DEVICE)
        probs[(idx[:, -1]).cpu().numpy()] = torch.softmax(model(Xt[idx])[:, -1], -1).cpu().numpy()
    return probs


def causal_mean(p):
    c = np.cumsum(np.vstack([np.zeros((1, 3)), p]), axis=0)
    out = np.full_like(p, np.nan)
    out[CONTEXT - 1:] = (c[CONTEXT:] - c[:-CONTEXT]) / CONTEXT
    return out


# ─── Evaluation ───────────────────────────────────────────────────────────────

def metrics(y, pred):
    po = float(np.mean(y == pred))
    pe = float(sum(np.mean(y == c) * np.mean(pred == c) for c in range(3)))
    return {"n": int(len(y)), "accuracy": po, "chance_expected": pe,
            "kappa": float(cohen_kappa_score(y, pred, labels=[0, 1, 2])),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0))}


def isc(series, rng):
    """series: list per clip of [subjects, T]. Leave-one-subject-out r within clip, plus null."""
    def one(s):
        rs = []
        for i in range(s.shape[0]):
            others = np.delete(s, i, axis=0).mean(0)
            if s[i].std() > 0 and others.std() > 0:
                rs.append(np.corrcoef(s[i], others)[0, 1])
        return np.mean(rs)
    obs = np.mean([one(s) for s in series])
    null = []
    for _ in range(N_ISC_NULL):
        vals = []
        for s in series:
            shifted = np.stack([np.roll(row, rng.integers(1, s.shape[1])) for row in s])
            vals.append(one(shifted))
        null.append(np.mean(vals))
    null = np.array(null)
    return {"isc": float(obs), "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "p_perm": float((np.sum(null >= obs) + 1) / (N_ISC_NULL + 1)), "n_clips": len(series)}


def main():
    rng = np.random.default_rng(SEED)
    data = load_data()
    print(f"Windows: {data['X'].shape}, subjects: {len(np.unique(data['subj']))}, device: {DEVICE}")
    lens = [b - a for a, b in trial_slices(data, np.ones(len(data["y"]), bool))]
    print(f"Clips: {len(lens)}, windows per clip min/median/max: {min(lens)}/{int(np.median(lens))}/{max(lens)}")
    assert min(lens) >= CONTEXT

    N = len(data["y"])
    MODELS = ["independent", "smoothed", "transformer", "permuted"]
    probs = {m: np.full((N, 3), np.nan, dtype=np.float32) for m in MODELS}
    subjects = sorted(np.unique(data["subj"]).tolist())

    for fold, sub in enumerate(subjects):
        t0 = time.time()
        te = data["subj"] == sub
        tr = ~te
        cnn = train_cnn(data["X"][tr], data["y"][tr], SEED + fold)
        # label-permutation floor: shuffle clip labels within each training subject-session
        y_perm = data["y"].copy()
        for s in subjects:
            if s == sub:
                continue
            for ses in (1, 2, 3):
                slices = trial_slices(data, (data["subj"] == s) & (data["sess"] == ses))
                labels = rng.permutation([data["y"][a] for a, _ in slices])
                for (a, b), lab in zip(slices, labels):
                    y_perm[a:b] = lab
        perm_cnn = train_cnn(data["X"][tr], y_perm[tr], SEED + fold)
        seq = train_transformer(data, tr, SEED + fold)
        for a, b in trial_slices(data, te):
            p = predict_cnn(cnn, data["X"][a:b])
            probs["independent"][a:b] = p
            probs["smoothed"][a:b] = causal_mean(p)
            probs["permuted"][a:b] = predict_cnn(perm_cnn, data["X"][a:b])
            probs["transformer"][a:b] = predict_transformer(seq, data["X"], a, b)
        print(f"Fold {fold + 1}/15 sub {sub}: {time.time() - t0:.0f}s")
        del cnn, perm_cnn, seq
        torch.cuda.empty_cache()

    np.savez(PROBS_PATH, **probs)

    # Same windows for every model: those with a full causal context
    valid = ~np.isnan(probs["transformer"][:, 0])
    results = {"config": {"window_sec": WINDOW_SEC, "context_windows": CONTEXT}, "models": {}}
    print("\n" + "=" * 84)
    print(f"LOSO, 3-class, {valid.sum()} windows with full context. Mean ± SD over 15 subjects")
    print("=" * 84)
    window_acc, clip_acc = {}, {}
    for m in MODELS:
        win_rows, clip_rows = [], []
        for sub in subjects:
            k = valid & (data["subj"] == sub)
            win_rows.append(metrics(data["y"][k], probs[m][k].argmax(1)))
            ys, ps = [], []
            for a, b in trial_slices(data, data["subj"] == sub):
                ok = valid[a:b]
                ys.append(data["y"][a])
                ps.append(probs[m][a:b][ok].mean(0).argmax())
            clip_rows.append(metrics(np.array(ys), np.array(ps)))
        window_acc[m] = np.array([r["accuracy"] for r in win_rows])
        clip_acc[m] = np.array([r["accuracy"] for r in clip_rows])
        results["models"][m] = {
            "window_per_subject": win_rows, "clip_per_subject": clip_rows,
            "window_mean": {k: float(np.mean([r[k] for r in win_rows])) for k in
                            ["accuracy", "chance_expected", "kappa", "macro_f1"]},
            "window_sd_accuracy": float(window_acc[m].std(ddof=1)),
            "clip_mean": {k: float(np.mean([r[k] for r in clip_rows])) for k in
                          ["accuracy", "chance_expected", "kappa", "macro_f1"]},
            "clip_sd_accuracy": float(clip_acc[m].std(ddof=1)),
        }
        w, c = results["models"][m]["window_mean"], results["models"][m]["clip_mean"]
        print(f"{m:12s} window acc {w['accuracy']:.3f}±{window_acc[m].std(ddof=1):.3f} "
              f"chance {w['chance_expected']:.3f} κ {w['kappa']:+.3f} F1 {w['macro_f1']:.3f} | "
              f"clip acc {c['accuracy']:.3f}±{clip_acc[m].std(ddof=1):.3f} κ {c['kappa']:+.3f}")

    results["paired_tests"] = {}
    print("\nPaired Wilcoxon over 15 subjects (window accuracy / clip accuracy):")
    for a, b in [("transformer", "smoothed"), ("smoothed", "independent"),
                 ("transformer", "independent"), ("independent", "permuted")]:
        pw = float(stats.wilcoxon(window_acc[a], window_acc[b]).pvalue)
        pc = float(stats.wilcoxon(clip_acc[a], clip_acc[b]).pvalue)
        d = float((window_acc[a] - window_acc[b]).mean())
        results["paired_tests"][f"{a}_vs_{b}"] = {"window_diff": d, "window_p": pw, "clip_p": pc}
        print(f"  {a:12s} vs {b:12s}  Δwindow {d:+.3f}  p={pw:.4f} | clip p={pc:.4f}")

    # ── Trajectories: E(t), ΔE(t), and inter-subject correlation ──────────────
    print("\n" + "=" * 84)
    print("Trajectory validity: inter-subject correlation within clip (null = circular shifts)")
    print("=" * 84)
    results["trajectories"] = {}
    for m in ["independent", "smoothed", "transformer", "permuted"]:
        val_series, de_series, de_means = [], [], []
        for ses in (1, 2, 3):
            for t in range(24):
                rows_v, rows_d = [], []
                for s in subjects:
                    k = np.where((data["subj"] == s) & (data["sess"] == ses) & (data["trial"] == t) & valid)[0]
                    p = probs[m][k]
                    rows_v.append(p[:, 0] - p[:, 2])
                    rows_d.append(np.linalg.norm(np.diff(p, axis=0), axis=1))
                L = min(len(r) for r in rows_v)
                val_series.append(np.stack([r[:L] for r in rows_v]))
                de_series.append(np.stack([r[:L - 1] for r in rows_d]))
                de_means.append(float(np.mean([r.mean() for r in rows_d])))
        results["trajectories"][m] = {"mean_delta_E": float(np.mean(de_means)),
                                      "valence_isc": isc(val_series, rng),
                                      "delta_E_isc": isc(de_series, rng)}
        v, d = results["trajectories"][m]["valence_isc"], results["trajectories"][m]["delta_E_isc"]
        print(f"{m:12s} mean ΔE {np.mean(de_means):.3f} | valence ISC {v['isc']:+.3f} "
              f"(null {v['null_mean']:+.3f}±{v['null_sd']:.3f}, p={v['p_perm']:.3f}) | "
              f"ΔE ISC {d['isc']:+.3f} (null {d['null_mean']:+.3f}±{d['null_sd']:.3f}, p={d['p_perm']:.3f})")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
