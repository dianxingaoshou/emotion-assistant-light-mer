"""Fit frozen-feature sentiment heads using source-held-out evidence-removal targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from emotion_assistant.light_mer_modal_contribution import (
    AXES, BLOCKS, FEATURE_CLIP, LABELS, MODALITIES, UTILITY_CLIP, VERSION,
    ModalContributionHead, make_network,
)


SEED = 20261205
SCALE_FLOOR = 1e-4
NATIVE_MASKS = {
    "complete": frozenset(MODALITIES),
    **{f"no_{name}": frozenset(MODALITIES) - {name} for name in ("visual", "audio", "text")},
}
CONTROLLED_MASKS = {**NATIVE_MASKS, **{f"{name}_only": frozenset({name}) for name in MODALITIES}}
SHA256 = re.compile(r"[0-9a-f]{64}")
EMPTY_TEXT = hashlib.sha256(b"").hexdigest()


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_keys(rows):
    return {(row["dataset"], row["source"]) for row in rows}


def validate_disjoint(*collections):
    sources, media = set(), set()
    for rows in collections:
        current_sources = source_keys(rows)
        current_media = {row["sha256"] for row in rows}
        if sources & current_sources or media & current_media:
            raise ValueError("Partitions share a source or raw-media SHA-256")
        sources.update(current_sources)
        media.update(current_media)


def _split_name(value):
    return "valid" if value in {"dev", "validation"} else value


def _features(row, folder):
    path = (folder / row["feature_file"]).resolve(strict=True)
    if not path.is_relative_to(folder) or digest(path) != row["feature_sha256"]:
        raise ValueError(f"Feature archive is outside its index folder or its hash changed: {path}")
    requested = CONTROLLED_MASKS if row["mode"] == "controlled" else NATIVE_MASKS
    if set(row["views"]) != set(requested):
        raise ValueError(f"Capture views differ from the registered protocol: {row['id']}")

    expected_keys, text_hashes = set(), set()
    with np.load(path, allow_pickle=False) as archive:
        for view, detail in row["views"].items():
            observed = detail["observed_modalities"]
            present = frozenset(observed)
            declared = detail["requested_modalities"]
            if (len(present) != len(observed) or len(set(declared)) != len(declared)
                    or set(declared) != requested[view] or not present <= requested[view]):
                raise ValueError(f"Invalid evidence mask in {row['id']}/{view}")
            expected_status = "ok" if present else "insufficient_evidence"
            if detail["status"] != expected_status:
                raise ValueError(f"Unusable feature observation in {row['id']}/{view}")
            transcript_hash = detail["transcript_sha256"]
            if not SHA256.fullmatch(transcript_hash) or ("text" not in requested[view] and transcript_hash != EMPTY_TEXT):
                raise ValueError(f"Withheld transcript survives in {row['id']}/{view}")
            if row["mode"] == "controlled" and "text" in requested[view]:
                if "text" not in present or transcript_hash == EMPTY_TEXT:
                    raise ValueError(f"Missing controlled reference text in {row['id']}/{view}")
                text_hashes.add(transcript_hash)

            blocks = (*sorted(present), "fused") if present else ()
            features = {}
            for block in blocks:
                key = f"{view}__{block}"
                if key not in archive:
                    raise ValueError(f"Absent archived feature block in {row['id']}: {key}")
                vector = np.asarray(archive[key], dtype=np.float32)
                if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid archived feature vector in {row['id']}: {key}")
                features[block] = vector
                expected_keys.add(key)
            detail["features"] = features
        if set(archive.files) != expected_keys:
            raise ValueError(f"Unused or withheld feature blocks are present in {row['id']}")
    if row["mode"] == "controlled" and len(text_hashes) != 1:
        raise ValueError(f"The controlled text changed across views of {row['id']}")


def load_index(path, *, mode=None, split=None):
    """Verify a capture index and attach its per-view ``features`` vectors."""
    path = Path(path)
    if path.is_dir():
        path = path / "index.jsonl"
    path = path.resolve(strict=True)
    rows, identities, media = [], set(), set()
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            dataset, source, clip, raw_hash = (row[k] for k in ("dataset", "source", "id", "sha256"))
            identity = (dataset, clip)
            if (not dataset or not source or not clip or not SHA256.fullmatch(raw_hash)
                    or not SHA256.fullmatch(row["feature_sha256"]) or row["truth"] not in LABELS
                    or ("/" in clip and clip.split("/", 1)[0] != source)
                    or _split_name(row["split"]) not in {"train", "valid", "test"}
                    or row["mode"] not in {"native", "controlled"}
                    or (mode is not None and row["mode"] != mode)
                    or (split is not None and _split_name(row["split"]) != _split_name(split))
                    or identity in identities or raw_hash in media):
                raise ValueError(f"Invalid, duplicate, or out-of-partition capture identity: {identity}")
            _features(row, path.parent)
            rows.append(row)
            identities.add(identity)
            media.add(raw_hash)
    if not rows:
        raise ValueError(f"Empty feature index: {path}")
    return sorted(rows, key=lambda row: (row["dataset"], row["source"], row["id"]))


def _samples(rows):
    output = []
    for row in rows:
        observed = {}
        for view, detail in sorted(row["views"].items()):
            present = frozenset(detail["observed_modalities"])
            features = detail["features"]
            if not present:
                continue
            previous = observed.get(present)
            if previous and any(not np.array_equal(vector, previous[3][name]) for name, vector in features.items()):
                raise ValueError(f"Controlled views with the same evidence disagree: {row['id']}")
            if previous is None or present == CONTROLLED_MASKS[view]:
                observed[present] = (row, present, view, features)
        output.extend(observed.values())
    return output


def _development_samples(rows):
    """Keep each requested deployment mask, even when observed evidence is identical."""
    samples = []
    for row in rows:
        for name in NATIVE_MASKS:
            detail = row["views"][name]
            samples.append((row, frozenset(detail["observed_modalities"]), name, detail["features"]))
    return samples


def _normalization(samples):
    result = {}
    for name in BLOCKS:
        vectors = [features[name] for _, _, _, features in samples if name in features]
        if not vectors:
            raise ValueError(f"No available {name} features in the fitting partition")
        block = np.stack(vectors)
        result[name] = (block.mean(axis=0, dtype=np.float64).astype(np.float32),
                        block.std(axis=0, dtype=np.float64).clip(min=SCALE_FLOOR).astype(np.float32))
    return result


def _matrix(samples, normalization):
    observed = np.asarray([[name in present for name in MODALITIES] for _, present, _, _ in samples])
    features = {}
    for name, (mean, scale) in normalization.items():
        values = np.zeros((len(samples), len(mean)), dtype=np.float32)
        for index, (_, _, _, blocks) in enumerate(samples):
            if name in blocks:
                if blocks[name].shape != mean.shape:
                    raise ValueError(f"Feature width changed in {name}")
                values[index] = np.clip((blocks[name] - mean) / scale, -FEATURE_CLIP, FEATURE_CLIP)
        features[name] = values
    truth = np.asarray([LABELS.index(row["truth"]) for row, _, _, _ in samples])
    axes = np.stack((truth == 1, truth == 2), axis=1).astype(np.float32)
    axis_valid = np.stack((np.ones(len(truth), dtype=bool), truth != 1), axis=1)
    return features, observed, truth, axes, axis_valid


def _paired_targets(samples, folds, proxy_c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from threadpoolctl import threadpool_limits

    groups = [(row["dataset"], row["source"]) for row, _, _, _ in samples]
    source_number = {group: index for index, group in enumerate(sorted(set(groups)))}
    group_index = [source_number[group] for group in groups]
    if not 2 <= folds <= len(source_number):
        raise ValueError("OOF folds exceed the available video/dialogue sources")
    logits = np.full((len(samples), len(AXES)), np.nan, dtype=np.float64)
    fold_records = []
    with threadpool_limits(limits=2):
        for fitting, withheld in GroupKFold(n_splits=folds).split(samples, groups=group_index):
            train, held = [samples[i] for i in fitting], [samples[i] for i in withheld]
            if {groups[i] for i in fitting} & {groups[i] for i in withheld}:
                raise ValueError("OOF reference model shares a source with its withheld fold")
            stats = _normalization(train)
            fit_x, mask, _, fit_y, valid = _matrix(train, stats)
            held_x, held_mask, _, _, _ = _matrix(held, stats)
            fit_design = np.column_stack([*fit_x.values(), mask])
            held_design = np.column_stack([*held_x.values(), held_mask])
            for axis in range(len(AXES)):
                keep = valid[:, axis]
                response = fit_y[keep, axis].astype(int)
                if len(np.unique(response)) != 2:
                    raise ValueError(f"Missing a class in an OOF fit for axis {AXES[axis]}")
                model = LogisticRegression(solver="liblinear", dual=True, C=proxy_c,
                                           random_state=SEED, max_iter=400)
                model.fit(fit_design[keep], response)
                logits[withheld, axis] = model.decision_function(held_design)
            fold_records.append({"withheld_sources": [list(group) for group in sorted({groups[i] for i in withheld})],
                                 "fit_views": len(fitting), "withheld_views": len(withheld)})
    if not np.isfinite(logits).all():
        raise ValueError("OOF reference scores do not cover every training view")

    truth = np.asarray([LABELS.index(row["truth"]) for row, _, _, _ in samples])
    axes = np.stack((truth == 1, truth == 2), axis=1)
    loss = np.logaddexp(0.0, logits) - axes * logits
    lookup = {(row["dataset"], row["id"], present): index
              for index, (row, present, _, _) in enumerate(samples)}
    utility = np.zeros((len(samples), len(MODALITIES), len(AXES)), dtype=np.float32)
    valid = np.zeros_like(utility, dtype=bool)
    for index, (row, present, _, _) in enumerate(samples):
        for modality, name in enumerate(MODALITIES):
            if len(present) < 2 or name not in present:
                continue
            other = lookup.get((row["dataset"], row["id"], present - {name}))
            if other is None:
                continue
            delta = np.clip(loss[other] - loss[index], -UTILITY_CLIP, UTILITY_CLIP)
            valid[index, modality] = (True, truth[index] != 1)
            utility[index, modality] = np.where(valid[index, modality], delta, 0.0)
    if not valid[:, :, 0].any() or not valid[:, :, 1].any():
        raise ValueError("No same-clip modality-removal pairs support one or both task axes")
    counts = {}
    for m, name in enumerate(MODALITIES):
        counts[name] = {}
        for a, axis in enumerate(AXES):
            values = utility[:, m, a][valid[:, m, a]]
            counts[name][axis] = {"pairs": len(values), "positive": int((values > 0).sum()),
                                  "negative": int((values < 0).sum()), "mean": float(values.mean()) if len(values) else None}
    return utility, valid, {"source_folds": fold_records, "target_statistics": counts}


def _metrics(labels, truth):
    width = len(LABELS) + 1
    conf = np.bincount(width * truth + labels, minlength=len(LABELS) * width).reshape(len(LABELS), width)
    support, predicted, correct = conf.sum(axis=1), conf[:, :-1].sum(axis=0), np.diag(conf[:, :-1])
    denominators = support + predicted
    f1 = np.divide(2 * correct, denominators, out=np.zeros(3), where=denominators != 0)
    recall = np.divide(correct, support, out=np.zeros(3), where=support != 0)
    return {"n": len(truth), "no_observable_evidence": int(conf[:, -1].sum()),
            "accuracy": float(correct.sum() / len(truth)), "macro_f1": float(f1.mean()),
            "recall": dict(zip(LABELS, recall.tolist(), strict=True))}


def _tensors(matrix, torch):
    features, mask, truth, axes, valid = matrix
    return ({name: torch.from_numpy(block) for name, block in features.items()}, torch.from_numpy(mask),
            truth, torch.from_numpy(axes), torch.from_numpy(valid))


def _fit_one(train, dev, utilities, train_valid, initial, args, dimensions, estimate):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(SEED)
    batch_order = torch.Generator().manual_seed(SEED)
    network = make_network(dimensions, args.hidden, estimate)
    network.load_state_dict(initial, strict=not estimate)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_x, train_mask, _, train_truth, train_axis = train
    dev_x, dev_mask, dev_truth, _, _ = dev
    dev_observed = dev_mask.any(dim=1)
    if not dev_observed.any():
        raise ValueError("No observable evidence in any requested development view")
    effective_dev_x = {name: block[dev_observed] for name, block in dev_x.items()}
    effective_dev_mask = dev_mask[dev_observed]
    dev_observed_indices = dev_observed.numpy()
    utility = torch.from_numpy(utilities)
    utility_valid = torch.from_numpy(train_valid)
    history, best = [], None

    for epoch in range(1, args.epochs + 1):
        network.train()
        losses = []
        for batch in torch.randperm(len(train_mask), generator=batch_order).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits, predicted_utility = network({name: block[batch] for name, block in train_x.items()},
                                                train_mask[batch])
            keep = train_axis[batch]
            bce = F.binary_cross_entropy_with_logits(logits, train_truth[batch], reduction="none")
            loss = ((bce * keep).sum(dim=0) / keep.sum(dim=0).clamp(min=1)).sum()
            if estimate:
                pair_mask = utility_valid[batch]
                penalty = F.smooth_l1_loss(predicted_utility, utility[batch], reduction="none")
                loss = loss + args.utility_weight * (penalty * pair_mask).sum() / pair_mask.sum().clamp(min=1)
            if not torch.isfinite(loss):
                raise ValueError("Training loss became nonfinite")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        network.eval()
        with torch.no_grad():
            logits, _ = network(effective_dev_x, effective_dev_mask)
            neutral, polarity = logits.sigmoid().T
            prediction = torch.stack(((1 - neutral) * (1 - polarity), neutral, (1 - neutral) * polarity), dim=1)
            labels = np.full(len(dev_truth), len(LABELS), dtype=np.int64)
            labels[dev_observed_indices] = prediction.argmax(dim=1).numpy()
            stats = _metrics(labels, dev_truth)
        history.append({"epoch": epoch, "mean_train_batch_loss": float(np.mean(losses)), "development": stats})
        rank = (stats["macro_f1"], stats["accuracy"], stats["recall"]["neutral"])
        if best is None or rank > best[0]:
            best = (rank, epoch, stats, {key: value.detach().clone() for key, value in network.state_dict().items()})
        if epoch - best[1] >= args.patience:
            break
    return best, history


def _write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _index_path(path):
    return (path / "index.jsonl" if path.is_dir() else path).resolve(strict=True)


def _capture(path, split):
    path = _index_path(path)
    receipt = path.with_name("identity.json")
    record = {"index": str(path), "index_sha256": digest(path), "identity_sha256": None, "capture_id": None}
    if receipt.exists():
        data = receipt.read_bytes()
        identity = json.loads(data)
        record.update(identity_sha256=hashlib.sha256(data).hexdigest(), capture_id=identity["id"])
        protocol = identity["protocol"]
        fingerprint = {key: protocol[key] for key in ("mode", "stage_sha256", "artifact_schema", "features",
                                                      "feature_width", "text", "masks")}
    else:
        fingerprint = None
    rows = load_index(path, mode="controlled", split=split)
    if record["capture_id"] is not None and any(row.get("run_id") != record["capture_id"] for row in rows):
        raise ValueError(f"Capture index rows disagree with their identity receipt: {path}")
    record["clips"] = len(rows)
    return rows, record, fingerprint


def _check_unchanged(records):
    for record in records:
        index = Path(record["index"])
        receipt = index.with_name("identity.json")
        identity = digest(receipt) if receipt.exists() else None
        if digest(index) != record["index_sha256"] or identity != record["identity_sha256"]:
            raise ValueError(f"Capture index or identity changed during fitting: {index}")


def fit(args):
    import torch

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    extras = getattr(args, "train_extra", None) or ()
    paths = (args.train, *extras)
    captures = [_capture(path, "train") for path in paths]
    dev_rows, dev_receipt, dev_protocol = _capture(args.dev, "valid")
    validate_disjoint(*(rows for rows, _, _ in captures), dev_rows)
    protocols = [protocol for _, _, protocol in captures if protocol is not None]
    if dev_protocol is not None:
        protocols.append(dev_protocol)
    if protocols and any(protocol != protocols[0] for protocol in protocols[1:]):
        raise ValueError("Training and development captures use different registered feature protocols")
    train_rows = sorted((row for rows, _, _ in captures for row in rows),
                        key=lambda row: (row["dataset"], row["source"], row["id"]))
    train_receipts = [receipt for _, receipt, _ in captures]
    input_receipts = [*train_receipts, dev_receipt]
    if {row["truth"] for row in dev_rows} != set(LABELS):
        raise ValueError("Development lacks one or more required sentiment classes")
    train_samples, dev_samples = _samples(train_rows), _development_samples(dev_rows)
    dev_view_counts = {view: {"requested": len(dev_rows), "no_observable_evidence": 0} for view in NATIVE_MASKS}
    for _, mask, view, _ in dev_samples:
        dev_view_counts[view]["no_observable_evidence"] += int(not mask)
    normalization = _normalization(train_samples)
    dimensions = {name: len(mean) for name, (mean, _) in normalization.items()}
    train = _tensors(_matrix(train_samples, normalization), torch)
    dev = _tensors(_matrix(dev_samples, normalization), torch)
    utility, valid, diagnostics = _paired_targets(train_samples, args.folds, args.proxy_c)
    _check_unchanged(input_receipts)

    torch.manual_seed(SEED)
    initial = make_network(dimensions, args.hidden, False).state_dict()
    train_axes, valid_axes = train[3], train[4]
    positive_rate = (train_axes * valid_axes).sum(dim=0) / valid_axes.sum(dim=0)
    initial["decision.bias"].copy_(positive_rate.clamp(0.01, 0.99).logit())
    provenance = {"train_index_sha256": train_receipts[0]["index_sha256"],
                  "dev_index_sha256": dev_receipt["index_sha256"],
                  "training_captures": train_receipts, "development_capture": dev_receipt,
                  "train_dev_sources": [list(group) for group in sorted(source_keys(train_rows + dev_rows))],
                  "train_dev_sha256": sorted(row["sha256"] for row in train_rows + dev_rows),
                  "seed": SEED, "fit_clips": len(train_rows), "development_clips": len(dev_rows),
                  "source_folds": args.folds, "trainer_sha256": digest(__file__),
                  "architecture_sha256": digest(Path(__file__).resolve().parent.parent
                                                / "emotion_assistant/light_mer_modal_contribution.py")}
    settings = {"utility_weight": args.utility_weight, "proxy_c": args.proxy_c, "lr": args.lr,
                "weight_decay": args.weight_decay, "batch_size": args.batch_size, "epochs": args.epochs,
                "patience": args.patience, "logit_bias_initialization": initial["decision.bias"].tolist(),
                "development_masks": list(NATIVE_MASKS),
                "development_weighting": "One row per clip and requested mask, including abstention for no evidence.",
                "validation_selection": "Macro-F1, accuracy, neutral recall, earlier epoch"}
    profiles, results = {}, {}
    for name, estimate in (("dual-head", False), ("contribution-head", True)):
        (_, epoch, metrics, state), history = _fit_one(train, dev, utility, valid, initial, args, dimensions, estimate)
        profile = {"version": VERSION, "input_dims": dimensions, "hidden": args.hidden, "estimate_utility": estimate,
                   "normalization": {block: {"mean": mean.tolist(), "scale": scale.tolist()}
                                     for block, (mean, scale) in normalization.items()},
                   "state_dict": {key: value.numpy().tolist() for key, value in state.items()}, "provenance": provenance,
                   "selection": {"epoch": epoch, "development_metrics": metrics, **settings}}
        portable = ModalContributionHead(profile)
        _, observed, _, example = next(item for item in dev_samples if item[1])
        if portable.predict(example, observed)["label"] not in LABELS:
            raise ValueError(f"Portable inference smoke test failed for {name}")
        profiles[name] = profile
        results[name] = {"selected_epoch": epoch, "selected_development": metrics, "history": history}

    _check_unchanged(input_receipts)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, profile in profiles.items():
        _write_json(args.output / f"{name}.json", profile)
    _write_json(args.output / "training.json", {
        "provenance": provenance, "settings": settings, "out_of_fold": diagnostics, "arms": results,
        "unique_observed_views": {"train": len(train_samples)}, "development_requested_views": dev_view_counts,
        "utility_target": "Clipped same-clip log-loss without a modality minus log-loss with it; one source-held-out logistic reference per axis and fold. Neutral axis uses all clips; polarity axis uses only genuinely nonneutral clips.",
    })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-extra", type=Path, action="append", default=[],
                        help="Additional source-disjoint controlled training capture, repeatable")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--utility-weight", type=float, default=0.5)
    parser.add_argument("--proxy-c", type=float, default=0.03)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.hidden, args.threads) < 1 or args.folds < 2:
        parser.error("Training counts must be positive, and folds must be at least two")
    rates = (args.lr, args.weight_decay, args.utility_weight, args.proxy_c)
    if not all(np.isfinite(rates)) or args.lr <= 0 or args.proxy_c <= 0 or min(rates) < 0:
        parser.error("Training rates must be finite and nonnegative; lr and proxy-c must be positive")
    results = fit(args)
    print(json.dumps({name: arm["selected_development"] for name, arm in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
