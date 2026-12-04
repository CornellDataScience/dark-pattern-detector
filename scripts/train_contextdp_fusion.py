"""Train ContextDP fusion models or modality ablations, or predict a split with frozen weights."""

import argparse
from copy import deepcopy
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from fusion_model import CachedFusionClassifier
from parse_ui import PARSER_RECIPE
from scripts.cache_contextdp import (
    Screenshot, atomic_output, decode_image, encoder_recipe, feature_metadata, read_features, read_parse,
)
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import PARTITIONS, SPLITS
from scripts.train_contextdp_baselines import choose_threshold, cue_f1, scoreable
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


ARCHITECTURES = ("pooled_mlp", "transformer")  # Protocol order breaks an architecture tie.
TRAINING = {"seed": 42, "epochs": 16, "batch_size": 16, "optimizer": "AdamW",
            "learning_rate": 0.0005, "weight_decay": 0.01, "cpu_threads": 4}
PUBLISHED = MANIFEST.parent / "fusion"
ABLATIONS = ("image", "text", "geometry")


@dataclass
class Sample:
    id: str
    labels: torch.Tensor
    inputs: tuple[torch.Tensor, torch.Tensor] | None  # CLIP image and ordered UI rows
    reason: str | None


def preprocessing(omit=None):
    recipe = {"encoders": encoder_recipe(), "parser": PARSER_RECIPE,
              "element_columns": ["minilm", "x1", "y1", "x2", "y2"],
              "geometry": "normalized_xyxy", "element_limit": None}
    if omit:
        recipe["omitted_modality"] = omit
    return recipe


def load_inputs(row, data_dir, omit=None):
    shot = Screenshot(row["id"], data_dir / row["image_path"], (row["width"], row["height"]))
    digest = row["image_sha256"]
    cache = data_dir / "contextdp-cache"
    if omit != "image":
        try:
            raw = shot.path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                return None, "missing_or_invalid_image"
            decode_image(raw, shot).close()
        except (OSError, ValueError):
            return None, "missing_or_invalid_image"

    try:
        record, parse_sha = read_parse(shot, cache, digest)
    except OSError:
        record = None
    if record is None:
        return None, "missing_or_stale_parse"
    if record["status"] == "failed":
        return None, "parser_failed"
    elements = record["elements"]
    if omit == "image" and not elements:
        return None, "no_regions"
    metadata = feature_metadata(shot, digest, parse_sha, encoder_recipe())
    arrays = read_features(shot.artifact(cache, "features", ".npz"), metadata, len(elements), omit=omit)
    if arrays is None:
        return None, "missing_or_invalid_features"
    clip, minilm = map(torch.from_numpy, arrays)
    if omit == "geometry":
        boxes = torch.zeros((len(elements), 4), dtype=torch.float32)
    else:
        boxes = torch.tensor([element["bbox"] for element in elements], dtype=torch.float32).reshape(-1, 4)
    return (clip, torch.cat((minilm, boxes), dim=1)), None


def load_split(rows, ids, cues, data_dir, omit=None):
    samples = []
    for key in ids:
        row = rows[key]
        labels = [row["cue_labels"][cue] for cue in cues]
        targets = torch.tensor([float("nan") if label is None else label for label in labels],
                               dtype=torch.float32)
        inputs, reason = load_inputs(row, data_dir, omit)
        samples.append(Sample(key, targets, inputs, reason))
    return samples


def batch_inputs(samples):
    images, elements = zip(*(s.inputs for s in samples))
    padded = pad_sequence(elements, batch_first=True)
    counts = torch.tensor([len(ui) for ui in elements])
    mask = torch.arange(padded.shape[1]) >= counts[:, None]
    return padded, torch.stack(images), mask


def masked_loss(logits, targets, positive_weights):
    losses = F.binary_cross_entropy_with_logits(
        logits, targets.nan_to_num(), pos_weight=positive_weights, reduction="none")
    return losses[targets.isfinite()].mean()


@torch.inference_mode()
def predict_scores(model, samples, cue_count):
    model.eval()
    scores = np.full((len(samples), cue_count), np.nan)
    for index, sample in enumerate(samples):
        if sample.inputs is None:
            continue
        try:
            logits = model(*batch_inputs([sample]))[0]
        except (RuntimeError, ArithmeticError):
            continue
        scores[index] = logits.sigmoid().masked_fill(~logits.isfinite(), torch.nan).numpy()
    return scores


def platform_labels(samples, platform):
    indices = [i for i, s in enumerate(samples) if s.id.split(":")[0] == platform]
    return indices, torch.stack([samples[i].labels for i in indices]).numpy()


def calibrate(training, validation, scores, cues):
    thresholds, metrics = {}, {}
    for platform in ("web", "mobile"):
        _, train = platform_labels(training, platform)
        indices, valid = platform_labels(validation, platform)
        supported = np.isfinite(valid[0])
        values = scores[indices]
        thresholds[platform] = {}
        eligible_f1 = []
        for j in np.flatnonzero(supported):
            threshold = choose_threshold(train[:, j], valid[:, j], values[:, j])
            thresholds[platform][cues[j]] = threshold
            if scoreable(train[:, j], valid[:, j]):
                eligible_f1.append(cue_f1(valid[:, j], values[:, j], threshold))
        metrics[platform] = {"macro_f1": float(np.mean(eligible_f1)),
                             "scored": int(np.isfinite(values[:, supported]).sum()),
                             "pairs": int(values[:, supported].size)}
    return thresholds, metrics


def selection_rank(metrics):
    mean_f1 = np.mean([m["macro_f1"] for m in metrics.values()])
    mean_coverage = np.mean([m["scored"] / m["pairs"] for m in metrics.values()])
    return float(mean_f1), float(mean_coverage)


def fit(architecture, training, validation, cues, omit=None):
    torch.manual_seed(TRAINING["seed"])
    shuffle = torch.Generator().manual_seed(TRAINING["seed"])
    usable = [s for s in training if s.inputs is not None]
    if not usable:
        raise ValueError("No usable fusion training inputs. Check the screenshot and feature cache.")
    labels = torch.stack([s.labels for s in usable])
    positives, negatives = (labels == 1).sum(0), (labels == 0).sum(0)
    weights = torch.where((positives > 0) & (negatives > 0), negatives / positives.clamp_min(1), 1.)
    model = CachedFusionClassifier(architecture, len(cues))
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["learning_rate"],
                                  weight_decay=TRAINING["weight_decay"])
    best_rank = (-1., -1.)
    history = []
    for epoch in range(1, TRAINING["epochs"] + 1):
        model.train()
        order = torch.randperm(len(usable), generator=shuffle)
        for indices in order.split(TRAINING["batch_size"]):
            batch = [usable[i] for i in indices.tolist()]
            optimizer.zero_grad()
            logits = model(*batch_inputs(batch))
            loss = masked_loss(logits, labels[indices], weights)
            loss.backward()
            optimizer.step()

        scores = predict_scores(model, validation, len(cues))
        thresholds, metrics = calibrate(training, validation, scores, cues)
        rank = selection_rank(metrics)
        history.append({"epoch": epoch, "mean_macro_f1": rank[0], "mean_coverage": rank[1]})
        print(f"{architecture} epoch {epoch:2}: mean validation macro-F1 {rank[0]:.4f}", flush=True)
        if rank > best_rank:
            best_rank, best_scores = rank, scores
            best = {"architecture": architecture, "cues": cues, "preprocessing": preprocessing(omit),
                    "training": TRAINING, "training_images_used": len(usable),
                    "positive_weights": weights.tolist(), "epoch": epoch,
                    "thresholds": thresholds, "validation": metrics,
                    "state_dict": deepcopy(model.state_dict())}
    return best, best_scores, history


def load_checkpoint(path, architecture, cues, omit=None):
    frozen = torch.load(path, map_location="cpu", weights_only=True)
    if (frozen["architecture"] != architecture or frozen["cues"] != cues
            or frozen["preprocessing"] != preprocessing(omit)):
        raise ValueError(f"{path}: architecture, cue order or preprocessing differs from the benchmark")
    model = CachedFusionClassifier(architecture, len(cues))
    model.load_state_dict(frozen["state_dict"])
    return model.eval(), frozen["thresholds"]


def write_predictions(path, samples, scores, cues, thresholds, expected):
    lines = []
    for sample, values in zip(samples, scores, strict=True):
        platform = sample.id.split(":")[0]
        for cue, score, label in zip(cues, values, sample.labels.tolist(), strict=True):
            if np.isnan(label):
                continue
            row = {"id": sample.id, "cue": cue}
            if np.isfinite(score):
                decision = "detected" if score >= thresholds[platform][cue] else "not_detected"
                row.update(score=float(score), decision=decision)
            else:
                row.update(score=None, decision="insufficient_evidence", reason=sample.reason or "inference_failed")
            lines.append(json.dumps(row, allow_nan=False))
    validate_predictions(lines, expected)
    with atomic_output(path) as dest:
        dest.write(("\n".join(lines) + "\n").encode())
    print(f"{path}: validated {len(lines)} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to dataset/contextdp-{fusion,ablations}")
    parser.add_argument("--omit", choices=ABLATIONS,
                        help="Remove this modality from the architecture selected in the fusion benchmark")
    parser.add_argument("--predict-split", choices=PARTITIONS, help="Run inference with frozen checkpoints")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Checkpoints to use with --predict-split (default: published weights)")
    args = parser.parse_args()
    family = "ablations" if args.omit else "fusion"
    output = args.output_dir or Path("dataset") / f"contextdp-{family}"
    checkpoints = args.checkpoint_dir or MANIFEST.parent / family / "checkpoints"
    if args.omit:
        selection = json.loads((PUBLISHED / "selection.json").read_text())
        candidates = {f"without_{args.omit}": selection["selected_for_ablations"]}
    else:
        candidates = {name: name for name in ARCHITECTURES}
    torch.set_num_threads(TRAINING["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    rows = {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    with (SPLITS / "counts.csv").open() as file:
        columns = next(csv.reader(file))
        cues = columns[columns.index("negative") + 1:]
    partition = args.predict_split or "validation"
    ids = (SPLITS / f"{partition}.txt").read_text().splitlines()
    samples = load_split(rows, ids, cues, args.data_dir, args.omit)
    expected = expected_pairs(rows.values(), set(ids))
    if args.predict_split:
        for name, architecture in candidates.items():
            model, thresholds = load_checkpoint(checkpoints / f"{name}.pt", architecture, cues, args.omit)
            scores = predict_scores(model, samples, len(cues))
            write_predictions(output / partition / f"{name}.jsonl", samples, scores,
                              cues, thresholds, expected)
        return

    train_ids = (SPLITS / "train.txt").read_text().splitlines()
    training = load_split(rows, train_ids, cues, args.data_dir, args.omit)
    split_hashes = {p: hashlib.sha256((SPLITS / f"{p}.txt").read_bytes()).hexdigest()
                    for p in ("train", "validation")}
    models = {}
    for name, architecture in candidates.items():
        frozen, scores, history = fit(architecture, training, samples, cues, args.omit)
        checkpoint = Path("checkpoints") / f"{name}.pt"
        with atomic_output(output / checkpoint) as dest:
            torch.save(frozen, dest)
        write_predictions(output / partition / f"{name}.jsonl", samples, scores,
                          cues, frozen["thresholds"], expected)
        models[name] = {key: frozen[key] for key in ("epoch", "training_images_used", "thresholds", "validation")}
        models[name].update(checkpoint=str(checkpoint), epochs=history)
    summary = {"split_sha256": split_hashes, "training": TRAINING, "cues": cues,
               "preprocessing": preprocessing(args.omit), "models": models}
    if args.omit:
        summary["architecture"] = selection["selected_for_ablations"]
        record = f"without_{args.omit}.json"
    else:
        selected = max(ARCHITECTURES, key=lambda name: selection_rank(models[name]["validation"]))
        summary["selected_for_ablations"] = selected
        record = "selection.json"
        print(f"Selected {selected} for ablations")
    with atomic_output(output / record) as dest:
        dest.write((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
