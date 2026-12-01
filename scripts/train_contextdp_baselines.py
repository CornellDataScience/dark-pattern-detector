"""Fit the ContextDP single-input baselines and controls, or score a frozen split."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
from zipfile import BadZipFile

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from baseline import text_pipeline
from scripts.cache_contextdp import Screenshot, atomic_output, decode_image, encoder_recipe, read_parse
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import PARTITIONS, SPLITS
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


METHODS = ("ocr", "clip", "geometry", "majority", "dimensions")


@dataclass
class Sample:
    id: str
    labels: dict
    inputs: dict
    missing: dict


def geometry(elements):
    boxes = np.array([element["bbox"] for element in elements])
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    regions = np.column_stack((centers, width, height, width * height))
    return np.r_[len(boxes), regions.mean(axis=0), regions.std(axis=0)]


def read_clip(screenshot, cache, digest):
    # CLIP depends on the image and encoder, even if the parser failed.
    try:
        with np.load(screenshot.artifact(cache, "features", ".npz"), allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            clip = data["clip"]
            recipe = encoder_recipe()
            if (metadata["sample_id"] == screenshot.id and metadata["image_sha256"] == digest
                    and all(metadata["encoders"][key] == recipe[key] for key in ("version", "clip"))
                    and clip.shape == (512,) and clip.dtype == np.float32 and np.isfinite(clip).all()):
                return clip
    except (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile):
        pass
    return None


def load_sample(row, data_dir):
    screenshot = Screenshot(row["id"], data_dir / row["image_path"], (row["width"], row["height"]))
    digest = row["image_sha256"]
    cache = data_dir / "contextdp-cache"
    inputs = {"majority": [0]}
    missing = {}
    try:
        raw = screenshot.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Image checksum differs from the manifest")
        with decode_image(raw, screenshot) as image:
            inputs["dimensions"] = image.size
    except (OSError, ValueError):
        missing["dimensions"] = missing["clip"] = "missing_or_invalid_image"
    else:
        clip = read_clip(screenshot, cache, digest)
        if clip is None:
            missing["clip"] = "missing_or_invalid_clip"
        else:
            inputs["clip"] = clip

    try:
        record, _ = read_parse(screenshot, cache, digest)
    except OSError:
        record = None
    if record is None or record["status"] == "failed":
        reason = "missing_or_stale_parse" if record is None else "parser_failed"
        missing["ocr"] = missing["geometry"] = reason
    else:
        text = " ".join(region["text"].strip() for region in record["ocr"]).strip()
        if text:
            inputs["ocr"] = text
        else:
            missing["ocr"] = "empty_ocr"
        if record["elements"]:
            inputs["geometry"] = geometry(record["elements"])
        else:
            missing["geometry"] = "no_regions"
    return Sample(row["id"], row["cue_labels"], inputs, missing)


def load_split(rows, ids, data_dir):
    samples = defaultdict(list)
    for key in ids:
        row = rows[key]
        samples[row["platform"]].append(load_sample(row, data_dir))
    return samples


def make_model(method):
    if method == "majority":
        return OneVsRestClassifier(DummyClassifier(strategy="most_frequent"))
    if method == "dimensions":
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
        return OneVsRestClassifier(tree)
    classifier = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=42))
    if method == "ocr":
        return text_pipeline(classifier)
    return make_pipeline(StandardScaler(), classifier)


def predict_scores(model, method, samples, cue_count):
    scores = np.full((len(samples), cue_count), np.nan)
    for i, sample in enumerate(samples):
        if method in sample.inputs:
            try:
                probabilities = model.predict_proba([sample.inputs[method]])[0]
            except (ValueError, ArithmeticError):
                continue
            scores[i] = probabilities
    scores[(scores < 0) | (scores > 1)] = np.nan
    return scores


def cue_f1(labels, scores, threshold):
    detected = scores >= threshold
    tp = np.count_nonzero(detected & (labels == 1))
    fp = np.count_nonzero((detected | np.isnan(scores)) & (labels == 0))
    fn = np.count_nonzero(labels == 1) - tp
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def scoreable(train_labels, validation_labels):
    return all(np.count_nonzero(y == value) >= 2
               for y in (train_labels, validation_labels) for value in (0, 1))


def choose_threshold(train_labels, validation_labels, scores):
    if not scoreable(train_labels, validation_labels) or np.isnan(scores).all():
        return 0.50

    def rank(step):
        return cue_f1(validation_labels, scores, step / 20), -abs(step - 10), step

    return max(range(1, 20), key=rank) / 20


def fit_models(training, validation):
    frozen = {}
    for method in METHODS:
        frozen[method] = {}
        for platform, train in training.items():
            valid = validation[platform]
            cues = [cue for cue, label in train[0].labels.items() if label is not None]
            train_y = np.array([[s.labels[cue] for cue in cues] for s in train])
            valid_y = np.array([[s.labels[cue] for cue in cues] for s in valid])
            usable = [i for i, sample in enumerate(train) if method in sample.inputs]
            if not usable:
                raise ValueError(f"{method}/{platform} has no usable training inputs. Check the data and cache.")
            model = make_model(method)
            model.fit([train[i].inputs[method] for i in usable], train_y[usable])
            scores = predict_scores(model, method, valid, len(cues))
            thresholds = {}
            eligible_f1 = []
            for j, cue in enumerate(cues):
                threshold = choose_threshold(train_y[:, j], valid_y[:, j], scores[:, j])
                thresholds[cue] = threshold
                if scoreable(train_y[:, j], valid_y[:, j]):
                    eligible_f1.append(cue_f1(valid_y[:, j], scores[:, j], threshold))
            macro = f"{np.mean(eligible_f1):.4f}" if eligible_f1 else "n/a"
            print(f"{method}/{platform}: {len(usable)} training images, validation macro-F1 {macro}")
            frozen[method][platform] = (model, thresholds)
    return frozen


def write_predictions(frozen, samples, expected, output_dir):
    for method, platforms in frozen.items():
        lines = []
        scored = 0
        for platform, group in samples.items():
            model, thresholds = platforms[platform]
            scores = predict_scores(model, method, group, len(thresholds))
            for sample, values in zip(group, scores, strict=True):
                for (cue, threshold), score in zip(thresholds.items(), values, strict=True):
                    row = {"id": sample.id, "cue": cue}
                    if np.isfinite(score):
                        row.update(score=float(score), decision="detected" if score >= threshold else "not_detected")
                        scored += 1
                    else:
                        row.update(score=None, decision="insufficient_evidence",
                                   reason=sample.missing.get(method, "inference_failed"))
                    lines.append(json.dumps(row, allow_nan=False))
        validate_predictions(lines, expected)
        with atomic_output(output_dir / f"{method}.jsonl") as dest:
            dest.write(("\n".join(lines) + "\n").encode())
        print(f"{output_dir.name}/{method}: validated {len(lines)} pairs, scored {scored}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/contextdp-baselines"))
    parser.add_argument("--predict-split", choices=PARTITIONS,
                        help="Score this split with the checkpoint previously fitted in the output directory")
    args = parser.parse_args()
    rows = {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    partition = args.predict_split or "validation"
    ids = (SPLITS / f"{partition}.txt").read_text().splitlines()
    samples = load_split(rows, ids, args.data_dir)
    checkpoint = args.output_dir / "models.pkl"
    if args.predict_split:
        with checkpoint.open("rb") as file:
            frozen = pickle.load(file)
    else:
        train_ids = (SPLITS / "train.txt").read_text().splitlines()
        frozen = fit_models(load_split(rows, train_ids, args.data_dir), samples)

    write_predictions(frozen, samples, expected_pairs(rows.values(), set(ids)), args.output_dir / partition)
    if not args.predict_split:
        thresholds = {method: {platform: values for platform, (_, values) in platforms.items()}
                      for method, platforms in frozen.items()}
        with atomic_output(args.output_dir / "thresholds.json") as dest:
            dest.write((json.dumps(thresholds, indent=2) + "\n").encode())
        with atomic_output(checkpoint) as dest:
            pickle.dump(frozen, dest, protocol=5)


if __name__ == "__main__":
    main()
