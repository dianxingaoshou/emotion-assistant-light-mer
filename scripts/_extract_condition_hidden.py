"""Extract Qwen hidden states under a specified input condition, for pool or test.

Why this exists: train-expanded.jsonl carries no transcripts (0/312) while
test-expanded.jsonl carries them for 40/100 clips, so hidden states extracted with
"whatever text is available" are inconsistent between train and test. This script
builds representations with an explicit, stated set of modalities instead.

Conditions (what the teacher actually receives):
    complete  audio + video + text (text only where a transcript exists)
    no_text   audio + video            <- the weak cell; also matches the train pool
    no_audio  video + text
    no_visual audio + text

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_extract_condition_hidden.py \
        --condition no_text --split test
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
HH = STUDY / "qwen-hidden-head-study"

_CUDA_VENV_SP = ROOT / ".runtime" / "chsims-teacher" / "venv" / "Lib" / "site-packages"
_RELEASE = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
for p in (_CUDA_VENV_SP, _RELEASE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.fit_qwen_hidden_head import MODEL_DIR, _load_video_item, LBL_TO_IDX

SAVE_EVERY = 10
DROP = {"complete": (), "no_text": ("text",), "no_audio": ("audio",), "no_visual": ("video",)}


def load_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, ids, hidden, labels):
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, ids=np.array(ids), hidden=np.stack(hidden), labels=np.array(labels))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=sorted(DROP))
    ap.add_argument("--split", required=True, choices=("pool", "test"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    # media + transcript lookups
    media_map = {}
    for name in ("train-expanded.jsonl", "test-expanded.jsonl"):
        for row in load_jsonl(STUDY / name):
            media_map.setdefault(f"{row['dataset']}|{row['id']}",
                                 (Path(row["media"]), row.get("transcript", "") or ""))

    pool_src = load_jsonl(STUDY / "test-expanded-features-full.jsonl")
    test_srcs = {(r["dataset"], r["source"]) for r in pool_src}
    dev_srcs = {(r["dataset"], r["source"]) for r in load_jsonl(STUDY / "dev-features.jsonl")}

    if args.split == "pool":
        rows = load_jsonl(STUDY / "train-features.jsonl")
        rows = [r for r in rows
                if (r["dataset"], r["source"]) not in test_srcs
                and (r["dataset"], r["source"]) not in dev_srcs]
    else:
        rows = load_jsonl(STUDY / "test-expanded-features-full.jsonl")

    clip_rows = {}
    for row in rows:
        cid = (row["dataset"], row["id"])
        if cid not in clip_rows or row.get("condition") == "complete":
            clip_rows[cid] = row

    out = args.out or (HH / f"qwen-hidden-{args.split}-{args.condition}.npz")
    ids, hidden, labels = [], [], []
    if out.exists():
        z = np.load(out, allow_pickle=True)
        ids = list(z["ids"].tolist())
        hidden = [h for h in z["hidden"]]
        labels = list(z["labels"].tolist())
    already = set(ids)
    todo = [(k, v) for k, v in clip_rows.items() if f"{k[0]}|{k[1]}" not in already]
    print(f"[{args.condition}/{args.split}] clips={len(clip_rows)} cached={len(already)} "
          f"todo={len(todo)}", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return

    from scripts.chsims_omni_teacher import OmniTeacher
    teacher = OmniTeacher(MODEL_DIR)

    drop = set(DROP[args.condition])
    for n, ((dataset, clip_id), row) in enumerate(todo, 1):
        uid = f"{dataset}|{clip_id}"
        media, transcript = media_map.get(uid, (None, ""))
        if media is None or not media.is_file():
            print(f"  skip (no media): {uid}", flush=True)
            continue
        # do not even decode a modality we intend to withhold
        item = _load_video_item(media, "" if "text" in drop else transcript)
        if not item:
            print(f"  skip (decode): {uid}", flush=True)
            continue
        for key in drop:
            item.pop(key, None)
        if not item:
            print(f"  skip (empty): {uid}", flush=True)
            continue
        view = "full" if ({"audio", "video"} <= set(item)) else "text" if "audio" not in item else "audio"
        try:
            _, pooled = teacher.score(view, [item], capture=True)
        except Exception as exc:
            print(f"  skip (teacher): {uid}: {exc}", flush=True)
            continue
        if pooled and "context" in pooled[0]:
            ids.append(uid)
            hidden.append(np.asarray(pooled[0]["context"], dtype=np.float32))
            labels.append(LBL_TO_IDX[row["truth"]])
            print(f"  [{len(ids)}/{len(clip_rows)}] {uid}", flush=True)
        else:
            print(f"  skip (no context): {uid}", flush=True)
        if n % SAVE_EVERY == 0:
            save(out, ids, hidden, labels)

    save(out, ids, hidden, labels)
    print(f"done: {out} ({len(ids)} clips)", flush=True)


if __name__ == "__main__":
    main()
