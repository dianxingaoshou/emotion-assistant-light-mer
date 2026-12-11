"""Merge qwen-hidden-train.npz + qwen-hidden-train-extra.npz, re-fit hidden-state head -> qwen-hidden-head-v2.json.

Grid-searches C over [0.001, 0.01, 0.1, 1.0, 10.0] using qwen-hidden-dev.npz;
outputs same schema as qwen-hidden-head.json (version, scaler_mean/scale, coef, intercept).

Run from project root:
    .runtime/chsims-teacher/venv/Scripts/python.exe -I scripts/_fit_hidden_head_v2.py
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT  = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
HH    = STUDY / "qwen-hidden-head-study"
OUT   = HH / "qwen-hidden-head-v2.json"

LABELS   = ("negative", "neutral", "positive")
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]


def load_npz(path):
    npz = np.load(path, allow_pickle=True)
    return list(npz["ids"].tolist()), npz["hidden"].astype(np.float32), list(npz["labels"].tolist())


# --- merge train ---
ids_a, hidden_a, labels_a = load_npz(HH / "qwen-hidden-train.npz")
ids_b, hidden_b, labels_b = load_npz(HH / "qwen-hidden-train-extra.npz")

seen = set(ids_a)
new_idx = [i for i, uid in enumerate(ids_b) if uid not in seen]
ids_m    = ids_a    + [ids_b[i]    for i in new_idx]
hidden_m = np.concatenate([hidden_a, hidden_b[new_idx]], axis=0).astype(np.float64)
labels_m = labels_a + [labels_b[i] for i in new_idx]

print(f"Train: {len(ids_a)} (orig) + {len(new_idx)} (extra) = {len(ids_m)} unique clips")
print(f"Label dist: {dict(zip(*np.unique(labels_m, return_counts=True)))}")

# --- dev ---
ids_d, hidden_d, labels_d = load_npz(HH / "qwen-hidden-dev.npz")
X_dev = hidden_d.astype(np.float64)
y_dev = np.array(labels_d)
print(f"Dev: {len(ids_d)} clips")

# --- fit scaler on train ---
scaler = StandardScaler()
X_train = scaler.fit_transform(hidden_m)
y_train = np.array(labels_m)

label_order = list(LABELS)

best_C, best_mf1, best_clf = None, -1.0, None
with threadpool_limits(limits=2):
    for C in C_VALUES:
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000, tol=1e-5)
        clf.fit(X_train, y_train, sample_weight=None)
        if list(clf.classes_) != list(range(3)):
            raise ValueError(f"Unexpected class order: {clf.classes_}")
        X_dev_s = scaler.transform(X_dev)
        preds   = clf.predict(X_dev_s)
        from collections import Counter
        tot  = Counter(y_dev.tolist())
        prop = Counter(preds.tolist())
        corr = Counter(int(t) for t, p in zip(y_dev, preds) if t == p)
        fs   = [2*corr[i]/(tot[i]+prop[i]) if tot[i]+prop[i] else 0 for i in range(3)]
        mf1  = sum(fs) / 3
        print(f"  C={C:6.3f}  dev Macro-F1={mf1:.4f}")
        if mf1 > best_mf1:
            best_mf1, best_C, best_clf = mf1, C, clf

print(f"\nBest C={best_C}  dev Macro-F1={best_mf1:.4f}")

# --- write head ---
head = {
    "version":     "qwen-hidden-linear-head-v2",
    "n_train":     len(ids_m),
    "n_dev":       len(ids_d),
    "labels":      label_order,
    "C":           best_C,
    "hidden_dim":  int(hidden_m.shape[1]),
    "dev_macro_f1": round(best_mf1, 6),
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "coef":        best_clf.coef_.tolist(),
    "intercept":   best_clf.intercept_.tolist(),
}
OUT.write_text(json.dumps(head, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
               encoding="utf-8")
print(f"Written: {OUT}")
