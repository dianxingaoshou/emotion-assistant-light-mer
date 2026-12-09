"""Paired raw-media WEMM benchmark against the archived guarded Light-MER stack."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

from emotion_assistant import light_mer_legacy_fusion as fusion


LABELS = fusion.LABELS
CONDITIONS = fusion.CONDITIONS
ABSTAIN = "abstain"
SCORED_LABELS = (*LABELS, ABSTAIN)
EXPECTED_MODALITIES = {
    "complete": {"audio", "text", "visual"},
    "no_visual": {"audio", "text"},
    "no_audio": {"text", "visual"},
    "no_text": {"audio", "visual"},
}
BASELINE_ARMS = {"guarded_baseline": "guarded", "light_mer": "light", "light_mer_head": "head"}
ARMS = (*BASELINE_ARMS, "wemm_standalone", "wemm_unguarded", "wemm_guarded")
GUARD_STRENGTH = 0.5
FUSION_PROFILE = {"input": "head", "pooled_weight": 0.5, "condition_weights": dict.fromkeys(CONDITIONS, 0.5)}
IDENTITY_FIELDS = ("dataset", "split", "id", "condition")
ALIGNMENT_FIELDS = (*IDENTITY_FIELDS, "source", "truth", "sha256")


def hash_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def json_hash(value):
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def file_rows(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def row_key(row):
    return tuple(row[field] for field in IDENTITY_FIELDS)


def indexed(rows, context):
    result = {}
    for row in rows:
        key = row_key(row)
        if key in result:
            raise ValueError(f"Duplicate {context} row {key}")
        result[key] = row
    return result


def aligned(expected, actual):
    return all(actual.get(field) == expected[field] for field in ALIGNMENT_FIELDS)


def validate_roster(row, archived):
    if not aligned(row, archived) or row["truth"] not in LABELS or row["condition"] not in CONDITIONS:
        raise ValueError(f"Archived result differs from the locked roster: {row_key(row)}")
    condition = row["condition"]
    transcript = row.get("transcript")
    if not isinstance(transcript, str) or bool(transcript.strip()) != (condition == "no_audio"):
        raise ValueError(f"Frozen transcript violates the mask protocol: {row_key(row)}")
    if not isinstance(row.get("media"), str) or not row["media"]:
        raise ValueError(f"Missing raw path in roster: {row_key(row)}")
    for name in (*BASELINE_ARMS.values(), "legacy"):
        result = archived.get(name)
        if name == "legacy" and result is None:
            continue
        if not isinstance(result, dict) or not set(result.get("used_modalities", ())) <= EXPECTED_MODALITIES[condition]:
            raise ValueError(f"Invalid archived modality evidence: {name} {row_key(row)}")
    if archived.get("legacy") is not None:
        expected = fusion.protect_neutral(
            fusion.combine(archived["head"], archived["legacy"], condition, FUSION_PROFILE),
            archived["light"], archived["head"], GUARD_STRENGTH,
        )
        recorded = archived["guarded"]
        if expected["label"] != recorded["label"] or expected["scores"] != recorded["scores"]:
            raise ValueError(f"Cannot reconstruct the prior guard: {row_key(row)}")


def load_cohorts(specifications):
    records = {}
    files = {}
    for name, roster, archive in specifications:
        if not name or name in files:
            raise ValueError(f"Duplicate or empty cohort name: {name}")
        roster, archive = Path(roster).resolve(), Path(archive).resolve()
        rows = indexed(file_rows(roster), name)
        predictions = indexed(file_rows(archive), f"archived {name}")
        if not rows or rows.keys() != predictions.keys():
            raise ValueError(f"Roster and archive keys differ for {name}")
        for key, row in rows.items():
            old = predictions[key]
            validate_roster(row, old)
            records[(name, *key)] = row, old
        files[name] = {str(path): hash_file(path) for path in (roster, archive)}
    return records, files


def checked_media(row, inspected):
    media = Path(row["media"])
    if media not in inspected:
        inspected[media] = hash_file(media)
    if inspected[media] != row["sha256"]:
        raise ValueError(f"Raw media SHA-256 differs from the locked roster: {media}")
    return media


def model_files(model):
    if model.is_file():
        return {str(model): hash_file(model)}
    if not model.is_dir():
        raise FileNotFoundError(model)
    ignored = {".git", ".cache", "__pycache__"}
    paths = [path for path in model.rglob("*") if path.is_file() and not ignored.intersection(path.relative_to(model).parts)]
    if not paths:
        raise ValueError(f"No model files under {model}")
    return {str(path.relative_to(model)): hash_file(path) for path in sorted(paths)}


def fingerprint(args, files):
    model = args.model.resolve()
    root = Path(__file__).resolve().parents[1]
    modules = ("scripts/wemm_reviewer.py", "scripts/chsims_teacher_data.py", "scripts/light_mer_omni_worker.py",
               "emotion_assistant/clip_inputs.py", "emotion_assistant/file_tracks.py", "emotion_assistant/models.py",
               "emotion_assistant/paths.py")
    sources = [Path(__file__), Path(fusion.__file__), *(root / name for name in modules), *args.identity_file]
    libraries = {}
    for name in ("torch", "transformers", "accelerate", "av", "numpy", "funasr", "rapidocr-onnxruntime", "onnxruntime"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    protocol = {
        "cohorts": files,
        "model": str(model),
        "model_files": model_files(model),
        "sources_and_receipts": {str(path.resolve()): hash_file(path) for path in sources},
        "device": args.device,
        "libraries": libraries,
        "state_root": str(Path(os.environ.get("EMOTION_ASSISTANT_STATE_ROOT", root)).resolve()),
        "guard_strength": GUARD_STRENGTH,
        "fusion_profile": FUSION_PROFILE,
        "transcript_protocol": "official_reference_for_no_audio; adapter_asr_for_complete_and_no_visual; no_text_empty",
        "standalone_abstention": "highest_of_four_scores; counts_in_metric_denominator",
        "fusion_abstention": "frozen_combine_uses_head_fallback_then_frozen_neutral_guard",
    }
    return {"id": json_hash(protocol), "protocol": protocol}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def cache_lock(path):
    """Hold an OS-backed exclusive lock released automatically on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lck").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Benchmark cache is already in use: {path}") from exc
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Benchmark cache is already in use: {path}") from exc
        yield


def load_checkpoint(path, lock, records):
    identity_path = path.with_suffix(path.suffix + ".identity.json")
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != lock:
            raise ValueError(f"Prediction checkpoint protocol changed: {identity_path}")
    elif path.exists():
        raise ValueError(f"Prediction checkpoint identity missing: {path}")
    else:
        atomic_json(identity_path, lock)
    if not path.exists():
        return {}

    result = {}
    with path.open("r+b") as file:
        while line := file.readline():
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    raise
                file.seek(-len(line), os.SEEK_CUR)
                file.truncate()
                break
            key = (row["cohort"], *row_key(row))
            if (key in result or key not in records or row.get("run_id") != lock["id"]
                    or not aligned(records[key][0], row)):
                raise ValueError(f"Prediction checkpoint disagrees with frozen identity: {key}")
            result[key] = row
            if not line.endswith(b"\n"):
                file.write(b"\n")
                file.flush()
                os.fsync(file.fileno())
    return result


def normalized_result(probabilities, condition, transcript, details):
    if not isinstance(probabilities, Mapping) or set(probabilities) != set(SCORED_LABELS):
        raise ValueError("WEMM must return three class probabilities and an abstention probability")
    scores = {name: float(probabilities[name]) for name in SCORED_LABELS}
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("WEMM produced invalid probabilities")
    total = math.fsum(scores.values())
    if not math.isclose(total, 1.0, abs_tol=1e-5):
        raise ValueError("WEMM probabilities do not sum to one")
    scores = {name: value / total for name, value in scores.items()}
    label = max(SCORED_LABELS, key=scores.__getitem__)
    expected = EXPECTED_MODALITIES[condition]
    seen = {"visual" if name == "video" else name for name in details.get("seen", ())}
    if "seen" in details and (not seen <= expected or (transcript and "text" not in seen)):
        raise ValueError("WEMM reviewer used a different modality mask from the frozen protocol")
    options_mass = details.get("options_mass")
    if options_mass is not None and (not math.isfinite(options_mass) or not 0 <= options_mass <= 1 + 1e-6):
        raise ValueError("WEMM returned an invalid four-option probability mass")
    return {"status": "abstain" if label == ABSTAIN else "ok", "label": label, "scores": scores,
            "used_modalities": sorted(seen), "permitted_modalities": sorted(expected), "options_mass": options_mass}


def run_prediction(reviewer, key, row, archived, verify, run_id):
    media = checked_media(row, verify)
    condition = row["condition"]
    transcript = row["transcript"] if condition == "no_audio" else ""
    start = perf_counter()
    scores = reviewer.predict(media, condition, transcript)
    reviewer_s = perf_counter() - start
    started = perf_counter()
    standalone = normalized_result(scores, condition, transcript, getattr(reviewer, "last_details", {}))
    unguarded = fusion.combine(archived["head"], standalone, condition, FUSION_PROFILE)
    guarded = fusion.protect_neutral(unguarded, archived["light"], archived["head"], GUARD_STRENGTH)
    return {**{field: row[field] for field in ALIGNMENT_FIELDS}, "cohort": key[0], "run_id": run_id,
            "wemm_standalone": standalone, "wemm_unguarded": unguarded, "wemm_guarded": guarded,
            "timing": {"reviewer_s": reviewer_s, "fusion_s": perf_counter() - started}}


def append_record(path, record):
    with path.open("a", encoding="utf-8", newline="\n") as file:
        json.dump(record, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def metrics(pairs):
    confusion = {gold: dict.fromkeys(SCORED_LABELS, 0) for gold in LABELS}
    for truth, prediction in pairs:
        confusion[truth][prediction if prediction in LABELS else ABSTAIN] += 1
    counts = {name: sum(confusion[name].values()) for name in LABELS}
    predicted = {name: sum(row[name] for row in confusion.values()) for name in LABELS}
    correct = {name: confusion[name][name] for name in LABELS}
    n = sum(counts.values())

    def ratio(value, total):
        return value / total if total else None

    return {"n": n, "accuracy": ratio(sum(correct.values()), n),
            "macro_f1": (sum(ratio(2 * correct[name], counts[name] + predicted[name]) or 0
                             for name in LABELS) / len(LABELS)) if n else None,
            "neutral_recall": ratio(correct["neutral"], counts["neutral"]),
            "positive_recall": ratio(correct["positive"], counts["positive"]),
            "positive_precision": ratio(correct["positive"], predicted["positive"]),
            "coverage": ratio(sum(predicted.values()), n), "confusion": confusion}


def summarize_times(values):
    count = len(values)
    if not count:
        return {"n": 0, "total_s": None, "mean_s": None, "median_s": None}
    return {"n": count, "total_s": math.fsum(values), "mean_s": math.fsum(values) / count,
            "median_s": median(values)}


def group_report(keys, records, predictions):
    paired = [(records[key][1], predictions[key]) for key in keys if key in predictions]
    pairs = defaultdict(list)
    timings = defaultdict(list)
    paired_changes = {arm: {"corrected": 0, "broken": 0} for arm in ARMS if arm != "guarded_baseline"}
    by_source = {arm: Counter() for arm in paired_changes}
    wemm_modalities = Counter()
    wemm_fusion = Counter()
    for old, new in paired:
        truth = old["truth"]
        baseline_label = old["guarded"]["label"]
        results = {**{arm: old[field] for arm, field in BASELINE_ARMS.items()},
                   **{arm: new[arm] for arm in ARMS if arm not in BASELINE_ARMS}}
        for arm, result in results.items():
            label = result["label"]
            pairs[arm].append((truth, label))
            if arm != "guarded_baseline":
                paired_changes[arm]["corrected"] += baseline_label != truth and label == truth
                paired_changes[arm]["broken"] += baseline_label == truth and label != truth
                by_source[arm][(old["dataset"], old["source"])] += (label == truth) - (baseline_label == truth)
        wemm_modalities["+".join(new["wemm_standalone"]["used_modalities"]) or "none"] += 1
        wemm_fusion[new["wemm_guarded"]["fusion_status"]] += 1
        timing = old.get("timing", {})
        elapsed = new["timing"]
        timings["wemm_reviewer_wall"].append(elapsed["reviewer_s"])
        timings["wemm_fusion_wall"].append(elapsed["fusion_s"])
        light = timing.get("light_path")
        if isinstance(light, (int, float)):
            timings["archived_light_path"].append(light)
            timings["wemm_guarded_sum_of_separately_measured_stages"].append(
                light + elapsed["reviewer_s"] + elapsed["fusion_s"])
        if isinstance(timing.get("guarded"), (int, float)):
            timings["archived_guarded_path"].append(timing["guarded"])
    arm_metrics = {arm: metrics(pairs[arm]) for arm in ARMS}
    for arm, comparison in paired_changes.items():
        source_gains = by_source[arm].values()
        comparison["sources_improved"] = sum(value > 0 for value in source_gains)
        comparison["sources_harmed"] = sum(value < 0 for value in source_gains)
        comparison["sources_tied"] = sum(value == 0 for value in source_gains)
        for measure in ("accuracy", "macro_f1", "neutral_recall", "positive_recall"):
            baseline = arm_metrics["guarded_baseline"][measure]
            candidate = arm_metrics[arm][measure]
            comparison[f"{measure}_delta"] = None if baseline is None or candidate is None else candidate - baseline
    return {"expected": len(keys), "paired_n": len(paired), "arms": arm_metrics,
            "paired_changes_vs_guarded": paired_changes, "wemm_modalities": dict(wemm_modalities),
            "wemm_fusion_status": dict(wemm_fusion),
            "timing": {key: summarize_times(values) for key, values in timings.items()}}


def build_report(selected, records, predictions, lock, *, model_load_s=None):
    groups = defaultdict(list)
    for key in selected:
        cohort, dataset, _, _, condition = key
        for group in ("all", f"cohort/{cohort}", f"dataset/{dataset}/{condition}",
                      f"cohort/{cohort}/{dataset}/{condition}"):
            groups[group].append(key)
    return {"run_id": lock["id"], "checkpoint_n": len(predictions), "selected_n": len(selected),
            "cohort_fingerprints": lock["protocol"]["cohorts"],
            "model_load_s_this_invocation": model_load_s, "complete": all(key in predictions for key in selected),
            "timing_method": "WEMM wall time includes adapter media preparation, ASR when applicable, and inference. "
                             "Archived paths and sums of separately timed stages are labeled; "
                             "the latter are not newly measured end-to-end system latency.",
            "groups": {group: group_report(keys, records, predictions) for group, keys in groups.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs=3, action="append", required=True, metavar=("NAME", "ROSTER", "ARCHIVE"))
    parser.add_argument("--only-cohort", action="append")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--identity-file", type=Path, action="append", default=[], help="Fingerprint an extra model/config receipt")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--report", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.validate_only and not all((args.model, args.predictions, args.report)):
        parser.error("--model, --predictions and --report are required for inference or reporting")
    if args.predictions and args.report and args.predictions.resolve() == args.report.resolve():
        parser.error("--predictions and --report must use different files")

    records, files = load_cohorts(args.cohort)
    selected = [key for key in records if (not args.only_cohort or key[0] in args.only_cohort)
                and (not args.dataset or key[1] in args.dataset) and (not args.condition or key[-1] in args.condition)]
    selected = selected[:args.limit]
    if not selected:
        parser.error("The filters select no frozen media rows")
    verified = {}
    if args.validate_only:
        for key in selected:
            checked_media(records[key][0], verified)
        print(json.dumps({"selected_rows": len(selected), "verified_original_media": len(verified), "cohorts": files},
                         ensure_ascii=False), flush=True)
        return

    lock = fingerprint(args, files)
    with cache_lock(args.predictions):
        predictions = load_checkpoint(args.predictions, lock, records)
        todo = [key for key in selected if key not in predictions]
        print(f"{lock['id']} paired rows {len(selected) - len(todo)}/{len(selected)}", flush=True)
        load_s = None
        if todo and not args.report_only:
            from scripts.wemm_reviewer import WemmReviewer

            start = perf_counter()
            reviewer = WemmReviewer(args.model.resolve(), device=args.device)
            load_s = perf_counter() - start
            print(f"WEMM loaded in {load_s:.2f} s", flush=True)
            for done, key in enumerate(todo, start=len(selected) - len(todo) + 1):
                row, archived = records[key]
                record = run_prediction(reviewer, key, row, archived, verified, lock["id"])
                append_record(args.predictions, record)
                predictions[key] = record
                print(f"{done}/{len(selected)} {key[0]} {key[1]} {key[3]} {key[-1]} "
                      f"{record['timing']['reviewer_s']:.2f} s", flush=True)
        report = build_report(selected, records, predictions, lock, model_load_s=load_s)
        atomic_json(args.report, report)


if __name__ == "__main__":
    main()
