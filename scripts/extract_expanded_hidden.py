"""提取扩展测试集（test-expanded.jsonl，100 片）的 Qwen2.5-Omni-3B 隐状态。

断点续跑：复用已有 qwen-hidden-test.npz 的 24 条 chsims 片。
媒体路径来自 test-expanded.jsonl 的 media 字段。
每片只提取一次（优先 complete 条件），uid = dataset|clip_id。
输出 qwen-hidden-test-expanded.npz。

运行方式（CUDA 环境）：
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/extract_expanded_hidden.py
"""

import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
OUT_DIR = STUDY / "qwen-hidden-head-study"

_CUDA_VENV_SP = ROOT / ".runtime" / "chsims-teacher" / "venv" / "Lib" / "site-packages"
_RELEASE      = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
for p in (_CUDA_VENV_SP, _RELEASE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.fit_qwen_hidden_head import (
    MODEL_DIR, _load_video_item, load_jsonl, LBL_TO_IDX,
)


def _teacher_view(item: dict) -> str:
    """Reproduce the inline view-selection logic from extract_hidden_states."""
    has_a = "audio" in item
    has_v = "video" in item
    has_t = bool(item.get("text", "").strip())
    if has_a and has_v:
        return "full"          # audio+video (with or without text)
    elif has_a and has_t:
        return "audio"
    elif has_v and has_t:
        return "visual"
    elif has_t:
        return "text"
    return "full"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",   type=Path,
                        default=STUDY / "test-expanded-features-full.jsonl")
    parser.add_argument("--media-jsonl", type=Path,
                        default=STUDY / "test-expanded.jsonl")
    parser.add_argument("--resume-from", type=Path,
                        default=OUT_DIR / "qwen-hidden-test.npz")
    parser.add_argument("--out",         type=Path,
                        default=OUT_DIR / "qwen-hidden-test-expanded.npz")
    args = parser.parse_args()

    # media + transcript lookup keyed by uid (one entry per unique clip)
    media_map: dict = {}
    for row in load_jsonl(args.media_jsonl):
        uid = f"{row['dataset']}|{row['id']}"
        if uid not in media_map:
            media_map[uid] = (Path(row["media"]), row.get("transcript", "") or "")
    print(f"媒体路径索引: {len(media_map)} 条唯一片段")

    # unique clips from features file (complete condition preferred for truth label)
    clip_rows: dict = {}
    for row in load_jsonl(args.features):
        cid = (row["dataset"], row["id"])
        if cid not in clip_rows or row.get("condition") == "complete":
            clip_rows[cid] = row
    print(f"目标片段数: {len(clip_rows)}")

    # load resume cache
    cache_ids:    list = []
    cache_hidden: list = []
    cache_labels: list = []
    if args.resume_from.exists():
        npz = np.load(args.resume_from, allow_pickle=True)
        cache_ids    = list(npz["ids"].tolist())
        cache_hidden = [h for h in npz["hidden"]]
        cache_labels = list(npz["labels"].tolist())
    already = set(cache_ids)
    print(f"断点缓存: {len(already)} 条；需新提取: {len(clip_rows) - len(already)}", flush=True)

    from scripts.chsims_omni_teacher import OmniTeacher
    teacher = OmniTeacher(MODEL_DIR)

    new_ids:    list = []
    new_hidden: list = []
    new_labels: list = []

    for (dataset, clip_id), row in clip_rows.items():
        uid = f"{dataset}|{clip_id}"
        if uid in already:
            continue
        if uid not in media_map:
            print(f"  无媒体路径，跳过 {uid}", flush=True)
            continue
        media, transcript = media_map[uid]
        if not media.is_file():
            print(f"  媒体缺失，跳过 {uid}: {media}", flush=True)
            continue
        item = _load_video_item(media, transcript)
        if not item:
            print(f"  解码失败，跳过 {uid}", flush=True)
            continue
        if "text" not in item:
            item["text"] = ""
        view = _teacher_view(item)
        try:
            _, pooled = teacher.score(view, [item], capture=True)
        except Exception as e:
            print(f"  teacher 失败 {uid}: {e}", flush=True)
            continue
        if pooled and "context" in pooled[0]:
            new_ids.append(uid)
            new_hidden.append(np.asarray(pooled[0]["context"], dtype=np.float32))
            new_labels.append(LBL_TO_IDX[row["truth"]])
            total_so_far = len(already) + len(new_ids)
            print(f"  [{total_so_far}/{len(clip_rows)}] {uid}", flush=True)
        else:
            print(f"  无 context，跳过 {uid}", flush=True)

    all_ids    = cache_ids    + new_ids
    all_hidden = cache_hidden + new_hidden
    all_labels = cache_labels + new_labels
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out,
             ids=np.array(all_ids),
             hidden=np.stack(all_hidden),
             labels=np.array(all_labels))
    print(f"\n完成: {args.out}  (共 {len(all_ids)} 条，新增 {len(new_ids)} 条)", flush=True)


if __name__ == "__main__":
    main()
