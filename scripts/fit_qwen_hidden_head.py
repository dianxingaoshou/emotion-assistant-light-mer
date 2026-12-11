"""
提取 Qwen2.5-Omni-3B 最后层隐状态并训练 Linear(2048→3) 分类头。

步骤：
  1. 读 train.jsonl（含媒体路径），用 OmniTeacher(capture=True) 提取 context 隐状态
  2. 缓存到 qwen-hidden-train.npz（可断点续跑）
  3. 在缓存上训 LogisticRegression(2048→3)，dev 集选 C
  4. 在 dev/test 上评估：新头单独 + 新头替换旧 Qwen 参与 E3 融合

需要 CUDA 环境（RTX 5070 Ti），用：
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/fit_qwen_hidden_head.py
"""
import argparse, json, sys, os
from pathlib import Path
from collections import Counter, defaultdict
from math import comb as _comb
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 路径注入顺序：先加 CUDA venv site-packages（含 transformers），再加发布包
_CUDA_VENV_SP = ROOT / ".runtime" / "chsims-teacher" / "venv" / "Lib" / "site-packages"
_RELEASE      = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
_TEACHER_DIR  = ROOT / ".runtime" / "chsims-teacher"
for p in (_CUDA_VENV_SP, _RELEASE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ["EMOTION_ASSISTANT_STATE_ROOT"] = str(ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

FROZEN_STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
MODEL_DIR    = _TEACHER_DIR / "omni-3b"

LABELS      = ("negative", "neutral", "positive")
LBL_TO_IDX  = {lb: i for i, lb in enumerate(LABELS)}
CONDITIONS  = ("complete", "no_visual", "no_audio", "no_text")
WITHHELD    = {"complete": None, "no_visual": "visual",
               "no_audio": "audio", "no_text": "text"}
ALPHA_E3    = 3.0
NPS_E3      = 0.3
C_VALUES    = [0.001, 0.01, 0.1, 1.0, 10.0]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Step 1: Extract Qwen hidden states via OmniTeacher(capture=True)
# ---------------------------------------------------------------------------

def build_evidence(row, media_path, transcript):
    """Build evidence dict for OmniTeacher matching the condition."""
    cond    = row["condition"]
    withheld = WITHHELD[cond]
    item = {}
    if withheld != "audio":
        # read waveform
        try:
            import av, io
            container = av.open(str(media_path))
            stream = next(s for s in container.streams if s.type == "audio")
            frames = [f.to_ndarray() for f in container.decode(stream)]
            if frames:
                import numpy as _np
                wav = _np.concatenate(frames, axis=-1).astype(_np.float32)
                if wav.ndim > 1:
                    wav = wav.mean(0)
                # resample to 16kHz if needed
                sr = stream.rate
                if sr != 16000:
                    from torchaudio.functional import resample
                    import torch as _t
                    wav = resample(_t.from_numpy(wav), sr, 16000).numpy()
                item["audio"] = wav
            container.close()
        except Exception:
            pass
    if withheld != "visual":
        try:
            import av
            import numpy as _np
            frames = []
            container = av.open(str(media_path))
            vstream = next(s for s in container.streams if s.type == "video")
            n_frames = vstream.frames or 8
            indices  = {i * n_frames // 8 for i in range(8)}
            for idx, frame in enumerate(container.decode(vstream)):
                if idx in indices:
                    frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) >= 8:
                    break
            container.close()
            if frames:
                item["video"] = _np.stack(frames)   # (N,H,W,3)
        except Exception:
            pass
    if withheld != "text" and transcript.strip():
        item["text"] = transcript.strip()
    return item


def _find_evidence_dir(jsonl_path: Path) -> Path | None:
    """Return the sibling evidence directory for a given jsonl file, if it exists.

    dev-features.jsonl  -> dev-evidence/
    test-features.jsonl -> test-evidence/
    train.jsonl         -> train-evidence/  (may not exist)
    """
    stem = jsonl_path.stem                 # e.g. "dev-features"
    prefix = stem.split("-")[0]            # e.g. "dev"
    candidate = jsonl_path.parent / f"{prefix}-evidence"
    return candidate if candidate.is_dir() else None


def _load_evidence_item(ev_dir: Path, evidence_name: str) -> dict | None:
    """Load pre-processed evidence from .npz blob.

    Returns dict with keys subset of {'audio', 'video', 'text'}, or None on failure.
    """
    if not evidence_name:
        return None
    blob = ev_dir / evidence_name
    if not blob.exists():
        return None
    try:
        npz = np.load(blob, allow_pickle=True)
        item = {}
        if "audio" in npz:
            item["audio"] = npz["audio"].astype(np.float32)
        if "frames" in npz:
            item["video"] = npz["frames"]                    # (N,H,W,3) uint8
        if "transcript" in npz:
            t = npz["transcript"]
            text = str(t.item()) if t.ndim == 0 else str(t[0])
            if text.strip():
                item["text"] = text.strip()
        return item if item else None
    except Exception:
        return None


def _load_video_item(media: Path, transcript: str) -> dict | None:
    """Decode audio + frames from a video file."""
    item = {}
    try:
        import av as _av
        container = _av.open(str(media))
        for s in container.streams:
            if s.type == "audio":
                frames = [f.to_ndarray() for f in container.decode(s)]
                if frames:
                    wav = np.concatenate(frames, axis=-1).astype(np.float32)
                    if wav.ndim > 1:
                        wav = wav.mean(0)
                    sr = s.rate
                    if sr != 16000:
                        import torch as _t
                        from torchaudio.functional import resample as _r
                        wav = _r(_t.from_numpy(wav), sr, 16000).numpy()
                    item["audio"] = wav
                break
        container.close()
    except Exception:
        pass
    try:
        import av as _av
        vid_frames = []
        container = _av.open(str(media))
        vstream = next(s for s in container.streams if s.type == "video")
        n_total = vstream.frames or 32
        indices = {i * n_total // 8 for i in range(8)}
        for idx, frame in enumerate(container.decode(vstream)):
            if idx in indices:
                vid_frames.append(frame.to_ndarray(format="rgb24"))
            if len(vid_frames) >= 8:
                break
        container.close()
        if vid_frames:
            item["video"] = np.stack(vid_frames)
    except Exception:
        pass
    if transcript and transcript.strip():
        item["text"] = transcript.strip()
    return item if item else None


def extract_hidden_states(jsonl_path, media_base, out_path, limit=None):
    """Extract last-token context hidden states from OmniTeacher for all clips.

    Loads evidence from pre-processed .npz blobs when available (dev/test),
    falls back to video decode from media paths (train).
    """
    jsonl_path = Path(jsonl_path)
    out_path   = Path(out_path)

    # Resume from checkpoint
    cache: dict = {}
    if out_path.exists():
        npz = np.load(out_path, allow_pickle=True)
        for k, v in npz.items():
            cache[k] = v
        already = set(cache.get("ids", np.array([])).tolist())
        print(f"  断点续跑：已有 {len(already)} 条隐状态缓存")
    else:
        already = set()

    rows = load_jsonl(jsonl_path)
    # one row per unique clip (complete condition preferred)
    clip_rows: dict = {}
    for row in rows:
        cid = (row["dataset"], row["id"])
        if cid not in clip_rows or row.get("condition") == "complete":
            clip_rows[cid] = row

    ev_dir = _find_evidence_dir(jsonl_path)

    from scripts.chsims_omni_teacher import OmniTeacher
    teacher = OmniTeacher(MODEL_DIR)
    print(f"  OmniTeacher 加载完成，开始提取 {len(clip_rows)} 条隐状态"
          f"{'（使用 evidence .npz）' if ev_dir else '（视频解码）'}...")

    new_ids, new_hidden, new_labels = [], [], []
    done = 0

    for (dataset, clip_id), row in clip_rows.items():
        uid = f"{dataset}|{clip_id}"
        if uid in already:
            done += 1
            continue

        # Build input item from evidence .npz if available, else decode video
        item = None
        ev_name = row.get("evidence_name") or ""
        if ev_dir and ev_name:
            item = _load_evidence_item(ev_dir, ev_name)

        if item is None:
            media_str = row.get("media", "")
            media = Path(media_str) if media_str else Path("__nonexistent__")
            if not media.is_file() and media_base is not None:
                source = row.get("source", "")
                if source and "/" in clip_id:
                    suffix = clip_id.split("/", 1)[1]
                    media = Path(media_base) / source / f"{suffix}.mp4"
            transcript = row.get("transcript") or row.get("text") or ""
            if media.is_file():
                item = _load_video_item(media, transcript)

        if not item:
            continue

        # Ensure text key always present so teacher.score doesn't fail on missing modality
        if "text" not in item:
            item["text"] = ""

        # Choose view based on available modalities
        has_a = "audio" in item
        has_v = "video" in item
        has_t = bool(item.get("text", "").strip())
        if has_a and has_v and has_t:
            view = "full"
        elif has_a and has_v:
            view = "full"   # audio+video, empty text — still pass as full
        elif has_a and has_t:
            view = "audio"
        elif has_v and has_t:
            view = "visual"
        elif has_t:
            view = "text"
        else:
            view = "full"

        try:
            _, pooled = teacher.score(view, [item], capture=True)
            if pooled and "context" in pooled[0]:
                h = pooled[0]["context"]
                new_ids.append(uid)
                new_hidden.append(h.astype(np.float32))
                new_labels.append(LBL_TO_IDX[row["truth"]])
                done += 1
                if done % 20 == 0 or done == len(clip_rows):
                    print(f"  {done}/{len(clip_rows)} 完成")
        except Exception as e:
            print(f"  跳过 {uid}: {e}")

        if limit and done >= limit:
            break

    if new_ids:
        all_ids    = list(cache.get("ids",    np.array([])).tolist()) + new_ids
        all_hidden = (list(cache["hidden"])   if "hidden" in cache else []) + new_hidden
        all_labels = list(cache.get("labels", np.array([])).tolist()) + new_labels
        np.savez(out_path,
                 ids=np.array(all_ids),
                 hidden=np.stack(all_hidden),
                 labels=np.array(all_labels))
        print(f"  隐状态缓存已保存 -> {out_path}（共 {len(all_ids)} 条）")
    else:
        print("  没有新的隐状态可提取")
    return out_path


# ---------------------------------------------------------------------------
# Step 2: Train LogisticRegression head
# ---------------------------------------------------------------------------

def train_linear_head(npz_path, dev_rows, out_dir):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    npz = np.load(npz_path)
    X   = npz["hidden"].astype(np.float64)
    y   = npz["labels"].astype(int)
    id_map = {uid: i for i, uid in enumerate(npz["ids"].tolist())}
    print(f"  训练隐状态矩阵: {X.shape}, 标签: {Counter(y.tolist())}")

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    # Build dev arrays for model selection
    dev_X, dev_y = [], []
    for row in dev_rows:
        uid = f"{row['dataset']}|{row['id']}"
        if uid in id_map:
            dev_X.append(X_sc[id_map[uid]])
            dev_y.append(LBL_TO_IDX[row["truth"]])

    best_C, best_mf1, best_clf = None, -1, None
    for C in C_VALUES:
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced",
                                 solver="lbfgs")
        clf.fit(X_sc, y)
        if dev_X:
            dev_pred = clf.predict(np.array(dev_X))
            pairs = list(zip([LABELS[i] for i in dev_y], [LABELS[i] for i in dev_pred]))
            mf1 = metrics(pairs)["macro_f1"]
        else:
            mf1 = metrics(list(zip([LABELS[i] for i in y],
                                    [LABELS[i] for i in clf.predict(X_sc)])))["macro_f1"]
        print(f"  C={C:7.3f} dev Macro-F1 = {mf1:.4f}")
        if mf1 > best_mf1:
            best_mf1 = mf1
            best_C   = C
            best_clf = clf

    print(f"  最优 C={best_C}, dev Macro-F1={best_mf1:.4f}")
    head = {
        "version": "qwen-hidden-linear-head-v1",
        "C": best_C,
        "hidden_dim": int(X.shape[1]),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": best_clf.coef_.tolist(),       # (3, hidden_dim)
        "intercept": best_clf.intercept_.tolist(),
        "labels": list(LABELS),
        "dev_macro_f1": best_mf1,
    }
    write_json(out_dir / "qwen-hidden-head.json", head)
    print(f"  头已保存 -> {out_dir / 'qwen-hidden-head.json'}")
    return head, scaler, best_clf, id_map, X_sc


# ---------------------------------------------------------------------------
# Step 3: Evaluate
# ---------------------------------------------------------------------------

def predict_hidden_head(hidden_vec, head):
    h = np.asarray(hidden_vec, dtype=np.float64)
    mean  = np.asarray(head["scaler_mean"])
    scale = np.asarray(head["scaler_scale"])
    h_sc  = (h - mean) / scale
    coef  = np.asarray(head["coef"])       # (3, dim)
    bias  = np.asarray(head["intercept"])  # (3,)
    logits = coef @ h_sc + bias
    logits -= logits.max()
    exp_v  = np.exp(logits)
    probs  = exp_v / exp_v.sum()
    scores = {lb: float(probs[i]) for i, lb in enumerate(LABELS)}
    return max(scores, key=scores.__getitem__), scores


def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1   = [2 * corr[lb] / (tot[lb] + prop[lb])
            if tot[lb] + prop[lb] else 0.0 for lb in LABELS]
    return {
        "n":          len(pairs),
        "accuracy":   round(sum(corr.values()) / len(pairs), 4),
        "macro_f1":   round(sum(f1) / 3, 4),
        "neg_recall": round(corr["negative"] / tot["negative"], 4) if tot["negative"] else None,
        "neu_recall": round(corr["neutral"]  / tot["neutral"],  4) if tot["neutral"]  else None,
        "pos_recall": round(corr["positive"] / tot["positive"], 4) if tot["positive"] else None,
    }


def fuse_e3(h_sc, q_sc, alpha=ALPHA_E3, nps=NPS_E3):
    p1 = np.array([h_sc[lb] for lb in LABELS])
    p2 = np.array([q_sc[lb] for lb in LABELS])
    p1 = np.clip(p1, 1e-12, 1); p1 /= p1.sum()
    p2 = np.clip(p2, 1e-12, 1); p2 /= p2.sum()
    import math
    u1 = float(-np.dot(p1, np.log(p1)) / math.log(3))
    u2 = float(-np.dot(p2, np.log(p2)) / math.log(3))
    w1 = (1 - u1) ** alpha; w2 = (1 - u2) ** alpha
    tot = w1 + w2
    if tot < 1e-12: combined = (p1 + p2) / 2
    else:            combined = (w1 * p1 + w2 * p2) / tot
    fused = {lb: float(combined[i]) for i, lb in enumerate(LABELS)}
    # neutral protection
    lh = max(h_sc, key=h_sc.__getitem__); lq = max(q_sc, key=q_sc.__getitem__)
    if "neutral" in (lh, lq):
        fused["neutral"] = min(1.0, fused["neutral"] + nps * (1 - fused["neutral"]))
        t2 = sum(fused.values()); fused = {lb: v/t2 for lb,v in fused.items()}
    return fused


def evaluate_rows(rows, head, hidden_cache_path):
    """Evaluate rows using the new Qwen hidden head."""
    npz = np.load(hidden_cache_path)
    id_map = {uid: i for i, uid in enumerate(npz["ids"].tolist())}
    H = npz["hidden"].astype(np.float64)

    grp_head   = defaultdict(list)
    grp_fused  = defaultdict(list)
    grp_e3base = defaultdict(list)

    for row in rows:
        uid  = f"{row['dataset']}|{row['id']}"
        cell = f"{row['dataset']}/{row['condition']}"
        truth = row["truth"]

        # get Qwen hidden head prediction (using complete-condition hidden state)
        if uid not in id_map:
            continue
        hidden_vec = H[id_map[uid]]
        h_pred, h_scores = predict_hidden_head(hidden_vec, head)
        grp_head[cell].append((truth, h_pred))

        # get old Qwen scores (from baseline.scores)
        bl = row.get("baseline", {})
        q_raw = bl.get("scores")
        if q_raw:
            total = sum(q_raw.get(lb, 0) for lb in LABELS)
            if total > 1e-12:
                q_sc = {lb: float(q_raw.get(lb, 0)) / total for lb in LABELS}
                # E3 baseline
                p_lm_res = None
                lm_sc_field = bl.get("head_features")
                if lm_sc_field is not None:
                    # use proto head if available
                    pass
                # simple E3 with hidden head replacing proto head
                fused = fuse_e3(h_scores, q_sc)
                grp_fused[cell].append((truth, max(fused, key=fused.__getitem__)))
                # E3 baseline with original head (re-use head scores from baseline label)
                lm_pred = bl.get("label")
                if lm_pred and lm_pred in LABELS:
                    # approximate: use head's label as one-hot
                    lm_scores_approx = {lb: 0.9 if lb == lm_pred else 0.05 for lb in LABELS}
                    fused_base = fuse_e3(lm_scores_approx, q_sc)
                    grp_e3base[cell].append((truth, max(fused_base, key=fused_base.__getitem__)))

    return grp_head, grp_fused, grp_e3base


def print_comparison(label, grp_ref, grp_new):
    print(f"\n{'='*58}")
    print(f"系统：{label}")
    all_ref, all_new = [], []
    print(f"  {'条件':<26} {'指标':<12} {'参照':>8} {'新系统':>8} {'Δ':>7}")
    print("  " + "-"*58)
    for cell in sorted(set(grp_ref) | set(grp_new)):
        rp = grp_ref.get(cell, [])
        np_ = grp_new.get(cell, [])
        if not rp or not np_:
            continue
        mr = metrics(rp); mn = metrics(np_)
        all_ref.extend(rp); all_new.extend(np_)
        for key, lbl in [("accuracy","准确率"),("macro_f1","Macro-F1"),
                          ("neg_recall","负向召回"),("neu_recall","中性召回"),
                          ("pos_recall","正向召回")]:
            rv = mr.get(key); nv = mn.get(key)
            if rv is None or nv is None: continue
            d = round(nv - rv, 4); s = "+" if d > 0 else ""
            print(f"  {cell:<26} {lbl:<12} {rv:>8.4f} {nv:>8.4f} {s}{d:>6.4f}")
        print()
    mf1_r = cell_mean_mf1(grp_ref); mf1_n = cell_mean_mf1(grp_new)
    d = round(mf1_n - mf1_r, 4); s = "+" if d >= 0 else ""
    print(f"  {'单元格均值 Macro-F1':<40} {mf1_r:>8.4f} {mf1_n:>8.4f} {s}{d:>6.4f}")
    if all_ref and all_new and len(all_ref) == len(all_new):
        p = mcnemar_p(all_ref, all_new)
        print(f"  McNemar p = {p}")


def cell_mean_mf1(groups):
    vals = [metrics(p)["macro_f1"] for p in groups.values() if p]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def mcnemar_p(ref, new):
    if len(ref) != len(new): return 1.0
    b = sum(1 for (t,r),(_,n) in zip(ref,new) if r==t and n!=t)
    c = sum(1 for (t,r),(_,n) in zip(ref,new) if r!=t and n==t)
    tot = b + c
    if tot == 0: return 1.0
    p1 = sum(_comb(tot, k) * 0.5**tot for k in range(min(b,c)+1))
    return round(float(min(1.0, 2*p1)), 4)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",      type=Path,
                        default=FROZEN_STUDY / "train.jsonl")
    parser.add_argument("--dev",        type=Path,
                        default=FROZEN_STUDY / "dev-features.jsonl")
    parser.add_argument("--test",       type=Path,
                        default=FROZEN_STUDY / "test-features.jsonl")
    parser.add_argument("--output-dir", type=Path,
                        default=FROZEN_STUDY / "qwen-hidden-head-study")
    parser.add_argument("--limit",      type=int, default=None,
                        help="限制提取条数（用于调试）")
    parser.add_argument("--skip-extract", action="store_true",
                        help="跳过千问推理，直接用已有缓存训练")
    parser.add_argument("--eval-test",  action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_train = out_dir / "qwen-hidden-train.npz"
    cache_dev   = out_dir / "qwen-hidden-dev.npz"
    cache_test  = out_dir / "qwen-hidden-test.npz"

    if not args.skip_extract:
        # derive Raw base from train.jsonl's first media path (Chinese path,
        # safest to reconstruct rather than hard-code)
        raw_base = None
        with args.train.open(encoding="utf-8-sig") as fh:
            for line in fh:
                if not line.strip():
                    continue
                m = json.loads(line).get("media", "")
                if m:
                    parts = Path(m).parts
                    if "Raw" in parts:
                        raw_base = Path(*parts[:parts.index("Raw") + 1])
                    break
        print(f"Raw 基目录: {raw_base}")
        print("步骤 1a：提取训练集千问隐状态...")
        extract_hidden_states(args.train, raw_base, cache_train, limit=args.limit)
        print("\n步骤 1b：提取 dev 集千问隐状态...")
        extract_hidden_states(args.dev, raw_base, cache_dev, limit=args.limit)
        if args.eval_test and args.test.exists():
            print("\n步骤 1c：提取 test 集千问隐状态...")
            extract_hidden_states(args.test, raw_base, cache_test, limit=args.limit)
    else:
        if not cache_train.exists():
            print(f"ERROR: 缓存不存在: {cache_train}，请先运行提取步骤")
            return

    if not cache_train.exists():
        print("未生成任何隐状态缓存，退出")
        return

    print("\n步骤 2：在 dev 集上训练线性分类头...")
    dev_rows  = load_jsonl(args.dev)
    head, scaler, clf, id_map, X_sc = train_linear_head(cache_train, dev_rows, out_dir)

    print("\n步骤 3：评估 dev 集...")
    if cache_dev.exists():
        grp_head, grp_fused, grp_e3base = evaluate_rows(dev_rows, head, cache_dev)
        print(f"  新 Qwen 线性头单独     均值 Macro-F1 = {cell_mean_mf1(grp_head):.4f}")
        print(f"  新 Qwen 头 + E3 融合   均值 Macro-F1 = {cell_mean_mf1(grp_fused):.4f}")
        print_comparison("新 Qwen 线性头替换旧 Qwen 参与 E3 融合（dev 集）",
                         grp_e3base, grp_fused)
        write_json(out_dir / "qwen-hidden-head-dev.json", {
            "mf1_head_only": cell_mean_mf1(grp_head),
            "mf1_fused":     cell_mean_mf1(grp_fused),
        })
    else:
        print("  dev 隐状态缓存不存在，跳过评估")

    if args.eval_test and args.test.exists() and cache_test.exists():
        print("\n步骤 4：评估 test 集...")
        test_rows = load_jsonl(args.test)
        g_head_t, g_fused_t, g_base_t = evaluate_rows(test_rows, head, cache_test)
        print(f"  新 Qwen 线性头单独     测试集均值 Macro-F1 = {cell_mean_mf1(g_head_t):.4f}")
        print(f"  新 Qwen 头 + E3 融合   测试集均值 Macro-F1 = {cell_mean_mf1(g_fused_t):.4f}")
        print_comparison("新 Qwen 线性头替换旧 Qwen 参与 E3 融合（test 集）",
                         g_base_t, g_fused_t)
        write_json(out_dir / "qwen-hidden-head-test.json", {
            "mf1_head_only":   cell_mean_mf1(g_head_t),
            "mf1_fused":       cell_mean_mf1(g_fused_t),
            "delta_vs_e3base": round(cell_mean_mf1(g_fused_t) - cell_mean_mf1(g_base_t), 4),
        })

    print(f"\n完成。结果 -> {out_dir}")


if __name__ == "__main__":
    main()
