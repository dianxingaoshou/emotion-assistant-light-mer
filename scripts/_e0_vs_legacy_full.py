"""Full 400-row head-to-head: E0 vs the deployed legacy fusion (0.5*head + 0.5*legacy).

The earlier comparison (`_compare_e0_vs_legacy_same_clips.py`) covered only the
60 clips that had legacy-teacher scores.  This script covers all 100 clips of
the expanded test by using the supplement produced by
`_complete_legacy_head_to_head.py`.

Field provenance:
    light-test.jsonl             light/head scores for 60 clips (original run)
    test-expanded-features-full  baseline.scores (light) + head_features for 100 clips
    head.json                    frozen Light-MER head
    teacher-{test,supplement}    legacy scores for 100 clips

For the 40 new clips the Light-MER fields are reconstructed from the expanded
features; on the 60 shared clips they agree with the original run on 168/240
rows (max |delta| .01, label agreement 237/240 head, 239/240 light).

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_e0_vs_legacy_full.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
RELEASE = RUNTIME / "publish/qwen-review-guard-release"
STUDY = RUNTIME / "light-mer-stage2/frozen-head-study"
FUSION = STUDY / "legacy-fusion"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_head import LABELS, predict_head
from emotion_assistant.light_mer_legacy_fusion import protect_neutral

LAB = list(LABELS)
IDX = {label: i for i, label in enumerate(LAB)}
CONDS = ("complete", "no_audio", "no_text", "no_visual")


def read_jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8-sig") if line.strip()]


def load_index(path):
    return {(row["dataset"], row["id"], row["condition"]): row
            for row in read_jsonl(path)}


def vec(value):
    scores = value["scores"] if "scores" in value else value
    values = np.asarray([float(scores[label]) for label in LAB])
    return values / values.sum() if values.sum() > 0 else np.full(3, 1 / 3)


def metrics(truth, pred):
    truth = np.asarray(truth)
    pred = np.asarray(pred)
    f1 = []
    for label in range(3):
        tp = int(((truth == label) & (pred == label)).sum())
        fp = int(((truth != label) & (pred == label)).sum())
        fn = int(((truth == label) & (pred != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"n": len(truth), "acc": float((truth == pred).mean()),
            "macro_f1": float(np.mean(f1)),
            "recall": [f"{int((pred[truth == l] == l).sum())}/{int((truth == l).sum())}"
                       for l in range(3)]}


def mcnemar(truth, a, b):
    truth = np.asarray(truth)
    a = np.asarray(a)
    b = np.asarray(b)
    only_a = int(((a == truth) & (b != truth)).sum())
    only_b = int(((a != truth) & (b == truth)).sum())
    n = only_a + only_b
    if n == 0:
        return {"p": 1.0, "a_only": 0, "b_only": 0}
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"p": float(p), "a_only": only_a, "b_only": only_b}


def main():
    head = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
    light_rows = load_index(FUSION / "light-test.jsonl")
    legacy = load_index(FUSION / "teacher-test.jsonl")
    legacy.update(load_index(FUSION / "teacher-expanded-supplement.jsonl"))
    expanded = [row for row in read_jsonl(STUDY / "test-expanded-features-full.jsonl")
                if row["condition"] in CONDS]

    rows = []
    for row in expanded:
        key = (row["dataset"], row["id"], row["condition"])
        if key not in legacy:
            continue
        features = {name: np.asarray(values, dtype=np.float64)
                    for name, values in (row["baseline"].get("head_features") or {}).items()}
        p_head = vec(predict_head(features, head)["scores"])
        p_light = vec(row["baseline"]["scores"])
        if key in light_rows:
            p_light = vec(light_rows[key]["light"])
            p_head = vec(light_rows[key]["head"])
        p_legacy = vec(legacy[key]["legacy"])
        fused = 0.5 * p_head + 0.5 * p_legacy
        fused = fused / fused.sum()
        guarded = vec(protect_neutral(
            {"status": "ok", "label": LAB[int(np.argmax(fused))],
             "scores": {label: float(fused[i]) for i, label in enumerate(LAB)}},
            light_rows[key]["light"] if key in light_rows else
            {"status": "ok", "label": LAB[int(np.argmax(p_light))],
             "scores": {label: float(p_light[i]) for i, label in enumerate(LAB)}},
            light_rows[key]["head"] if key in light_rows else
            {"status": "ok", "label": LAB[int(np.argmax(p_head))],
             "scores": {label: float(p_head[i]) for i, label in enumerate(LAB)}},
            0.5))
        rows.append({"key": key, "dataset": row["dataset"], "source": row["source"],
                     "condition": row["condition"], "truth": IDX[row["truth"]],
                     "e0": 0.5 * p_head + 0.5 * p_light, "fused": fused, "guarded": guarded,
                     "legacy": p_legacy, "head": p_head})

    truth = np.asarray([r["truth"] for r in rows])
    systems = {
        "E0": np.asarray([int(np.argmax(r["e0"])) for r in rows]),
        "legacy_fusion": np.asarray([int(np.argmax(r["fused"])) for r in rows]),
        "legacy_fusion_guarded": np.asarray([int(np.argmax(r["guarded"])) for r in rows]),
        "legacy_teacher": np.asarray([int(np.argmax(r["legacy"])) for r in rows]),
        "light_mer_head": np.asarray([int(np.argmax(r["head"])) for r in rows]),
    }

    train_sources = set()
    for name in ("train-features.jsonl", "train-extra-features.jsonl", "dev-features.jsonl"):
        for row in read_jsonl(STUDY / name):
            train_sources.add((row["dataset"], row["source"]))
    clean = np.asarray([(r["dataset"], r["source"]) not in train_sources for r in rows])

    result = {"n_rows": len(rows), "n_clips": len({(r["dataset"], r["key"][1]) for r in rows}),
              "clean_rows": int(clean.sum()), "overall": {}, "mcnemar": {}, "cells": {}}

    print(f"rows {len(rows)} clips {result['n_clips']} clean {int(clean.sum())}")
    for name, pred in systems.items():
        m = metrics(truth, pred)
        result["overall"][name] = m
        print(f"  {name:<22} acc {m['acc']:.4f} mf1 {m['macro_f1']:.4f} "
              f"recall {', '.join(m['recall'])}")
    for other in ("legacy_fusion", "legacy_fusion_guarded"):
        result["mcnemar"][f"E0_vs_{other}"] = {
            "all": mcnemar(truth, systems["E0"], systems[other]),
            "clean": mcnemar(truth[clean], systems["E0"][clean], systems[other][clean]),
        }

    for tag, idx in (("all", np.arange(len(rows))),
                     ("clean", np.where(clean)[0]),
                     *[(f"{ds}/{cond}", np.where([r["dataset"] == ds and r["condition"] == cond
                                                  for r in rows])[0])
                       for ds in ("chsims", "cmma") for cond in CONDS],
                     *[(f"{ds}/all", np.where([r["dataset"] == ds for r in rows])[0])
                       for ds in ("chsims", "cmma")]):
        if len(idx) == 0:
            continue
        cell = {}
        for name, pred in systems.items():
            cell[name] = metrics(truth[idx], pred[idx])
        cell["mcnemar_E0_vs_legacy_fusion"] = mcnemar(truth[idx], systems["E0"][idx],
                                                      systems["legacy_fusion"][idx])
        result["cells"][tag] = cell

    output = ROOT / "docs/results/e0-vs-legacy-full-400.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
