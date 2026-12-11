"""Extract Qwen2.5-Omni-3B context hidden states for the training pool, resumably.

Fills the gap left by qwen-hidden-train(-extra).npz so the hidden-state head can be
evaluated out-of-fold on the same 280-clip pool the LM head uses.

Saves every SAVE_EVERY clips, so an interrupted run keeps its progress.

Run (needs CUDA):
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_extract_train_hidden_oof.py
"""
import json, sys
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
from scripts.extract_expanded_hidden import _teacher_view

RESUME = HH / "qwen-hidden-train-combined.npz"
OUT = HH / "qwen-hidden-train-full.npz"
SAVE_EVERY = 10


def load_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(ids, hidden, labels):
    # np.savez appends ".npz" when the name lacks it, so the temp path must already
    # end in .npz for replace() to see the file numpy actually wrote.
    tmp = OUT.with_name(OUT.stem + ".part.npz")
    np.savez(tmp, ids=np.array(ids), hidden=np.stack(hidden), labels=np.array(labels))
    tmp.replace(OUT)


def main():
    media_map = {}
    for row in load_jsonl(STUDY / "train-expanded.jsonl"):
        media_map.setdefault(f"{row['dataset']}|{row['id']}",
                             (Path(row["media"]), row.get("transcript", "") or ""))
    print(f"media index: {len(media_map)}", flush=True)

    clip_rows = {}
    for row in load_jsonl(STUDY / "train-features.jsonl"):
        cid = (row["dataset"], row["id"])
        if cid not in clip_rows or row.get("condition") == "complete":
            clip_rows[cid] = row
    print(f"target clips: {len(clip_rows)}", flush=True)

    ids, hidden, labels = [], [], []
    if RESUME.exists():
        z = np.load(RESUME, allow_pickle=True)
        ids = list(z["ids"].tolist())
        hidden = [h for h in z["hidden"]]
        labels = list(z["labels"].tolist())
    already = set(ids)
    todo = [(k, v) for k, v in clip_rows.items() if f"{k[0]}|{k[1]}" not in already]
    print(f"cached {len(already)}; to extract {len(todo)}", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return

    from scripts.chsims_omni_teacher import OmniTeacher
    teacher = OmniTeacher(MODEL_DIR)

    for n, ((dataset, clip_id), row) in enumerate(todo, 1):
        uid = f"{dataset}|{clip_id}"
        media, transcript = media_map.get(uid, (None, ""))
        if media is None or not media.is_file():
            print(f"  skip (no media): {uid}", flush=True)
            continue
        item = _load_video_item(media, transcript)
        if not item:
            print(f"  skip (decode): {uid}", flush=True)
            continue
        item.setdefault("text", "")
        try:
            _, pooled = teacher.score(_teacher_view(item), [item], capture=True)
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
            save(ids, hidden, labels)
            print(f"  -- saved {len(ids)}", flush=True)

    save(ids, hidden, labels)
    print(f"done: {OUT} ({len(ids)} clips)", flush=True)


if __name__ == "__main__":
    main()
