"""Score frozen ContextDP validation predictions and write platform and per-cue CSV tables."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.cache_contextdp import atomic_output
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import SPLITS, UNVERIFIED, read_csv
from scripts.train_contextdp_baselines import scoreable
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


PUBLISHED_MODELS = {
    "baselines": ("ocr", "clip", "geometry", "majority", "dimensions"),
    "fusion": ("pooled_mlp", "transformer"),
    "vlm": ("qwen3_vl_2b",),
    "ablations": ("without_image", "without_text", "without_geometry"),
}


def cue_metrics(labels, predictions):
    """Count both kinds of abstention as errors and rank only numeric scores for AUROC."""
    positive = labels == 1
    scores = np.array([p["score"] for p in predictions], dtype=float)
    scored = np.isfinite(scores)
    detected = np.array([p["decision"] == "detected" for p in predictions])
    tp = int((positive & detected).sum())
    tn = int((~positive & scored & ~detected).sum())
    positives = int(positive.sum())
    negatives = len(labels) - positives
    fp, fn = negatives - tn, positives - tp
    scored_positive = int((positive & scored).sum())
    scored_negative = int((~positive & scored).sum())
    auroc = (float(roc_auc_score(labels[scored], scores[scored]))
             if scored_positive and scored_negative else None)
    return {"positive": positives, "negative": negatives, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / positives if positives else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "auroc": auroc, "scored_positive": scored_positive, "scored_negative": scored_negative,
            "scored": int(scored.sum()), "pairs": len(labels), "abstentions": int((~scored).sum()),
            "coverage": float(scored.mean())}


def score_model(name, predictions, training, validation, *, test=None):
    platforms, per_cue = [], []
    for platform in ("mobile", "web"):
        train = [r for r in training if r["platform"] == platform]
        valid = [r for r in validation if r["platform"] == platform]
        evaluated = valid if test is None else [r for r in test if r["platform"] == platform]
        results = []
        for cue, label in valid[0]["cue_labels"].items():
            if label is None:
                continue
            train_labels = np.array([r["cue_labels"][cue] for r in train])
            valid_labels = np.array([r["cue_labels"][cue] for r in valid])
            labels = np.array([r["cue_labels"][cue] for r in evaluated])
            eligible = scoreable(train_labels, valid_labels, labels)
            metrics = cue_metrics(labels, [predictions[r["id"], cue] for r in evaluated])
            results.append({"model": name, "platform": platform, "cue": cue,
                            "status": "eligible" if eligible else "sparse", **metrics})
        f1s = [r["f1"] for r in results if r["status"] == "eligible"]
        scored, pairs = (sum(r[key] for r in results) for key in ("scored", "pairs"))
        platforms.append({"model": name, "platform": platform, "screenshots": len(evaluated),
                          "eligible_cues": len(f1s), "macro_f1": float(np.mean(f1s)) if f1s else None,
                          "scored": scored, "pairs": pairs, "abstentions": pairs - scored,
                          "coverage": scored / pairs})
        per_cue.extend(results)
    return platforms, per_cue


def write_csv(path, rows):
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with atomic_output(path) as dest:
        dest.write(text.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="*", type=Path,
                        help="Validation JSONL files (default: all published models)")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/contextdp-classification/validation"))
    args = parser.parse_args()
    paths = args.predictions or [MANIFEST.parent / family / "validation" / f"{name}.jsonl"
                                 for family, names in PUBLISHED_MODELS.items() for name in names]
    if len({p.stem for p in paths}) != len(paths):
        parser.error("Each prediction file needs a distinct model name (filename stem)")
    rows = {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    sources = {r["id"]: r["basis"] for r in read_csv(SPLITS / "sources.csv")}
    train_ids = (SPLITS / "train.txt").read_text().splitlines()
    valid_ids = (SPLITS / "validation.txt").read_text().splitlines()
    expected = expected_pairs(rows.values(), set(valid_ids))
    training = [rows[k] for k in train_ids if sources[k] not in UNVERIFIED]
    validation = [rows[k] for k in valid_ids if sources[k] not in UNVERIFIED]
    platforms, per_cue = [], []
    for path in paths:
        lines = path.read_text().splitlines()
        validate_predictions(lines, expected)
        predictions = {(r["id"], r["cue"]): r for r in map(json.loads, lines)}
        summary, details = score_model(path.stem, predictions, training, validation)
        platforms.extend(summary)
        per_cue.extend(details)
    write_csv(args.output_dir / "platforms.csv", platforms)
    write_csv(args.output_dir / "per_cue.csv", per_cue)
    print(f"{args.output_dir}: scored {len(paths)} models across {len(expected)} validation pairs each")


if __name__ == "__main__":
    main()
