"""Freeze the ContextDP release detector and region ranker, or localize a named split."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from parse_ui import PARSER_RECIPE
from scripts.cache_contextdp import Screenshot, atomic_output, read_parse
from scripts.contextdp_proposals import PROPOSAL_RECIPE
from scripts.contextdp_regions import (
    attach_regions, fit_ranker, parser_regions, reference_boxes, score_localization,
)
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import PARTITIONS, SPLITS, UNVERIFIED, read_csv
from scripts.run_contextdp_vlm import FrozenVLM, collect_scores, prediction_rows
from scripts.train_contextdp_baselines import cue_f1, scoreable
from scripts.train_contextdp_fusion import selection_rank
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


PUBLISHED = MANIFEST.parent / "localization"
# Order breaks a tie in both unrounded selection metrics under the frozen protocol.
CANDIDATES = (("baselines", "ocr"), ("baselines", "clip"), ("baselines", "geometry"),
              ("fusion", "pooled_mlp"), ("fusion", "transformer"), ("vlm", "qwen3_vl_2b"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with atomic_output(path) as out:
        out.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def published_predictions(owner, name, expected):
    path = MANIFEST.parent / owner / "validation" / (name + ".jsonl")
    lines = path.read_text().splitlines()
    validate_predictions(lines, expected)
    return list(map(json.loads, lines))


def select_detector(training, validation):
    expected = expected_pairs(validation, {r["id"] for r in validation})
    candidates = {}
    for owner, name in CANDIDATES:
        predictions = published_predictions(owner, name, expected)
        codes = {"detected": 1., "not_detected": 0., "insufficient_evidence": np.nan}
        decisions = {(p["id"], p["cue"]): codes[p["decision"]] for p in predictions}
        metrics = {}
        for platform in ("web", "mobile"):
            train = [r for r in training if r["platform"] == platform]
            valid = [r for r in validation if r["platform"] == platform]
            f1s, scored, pairs = [], 0, 0
            for cue, label in valid[0]["cue_labels"].items():
                if label is None:
                    continue
                values = np.array([decisions[r["id"], cue] for r in valid])
                train_y = np.array([r["cue_labels"][cue] for r in train])
                valid_y = np.array([r["cue_labels"][cue] for r in valid])
                if scoreable(train_y, valid_y):
                    f1s.append(cue_f1(valid_y, values, 0.5))
                scored += int(np.isfinite(values).sum())
                pairs += len(values)
            metrics[platform] = {"macro_f1": float(np.mean(f1s)), "scored": scored, "pairs": pairs}
        candidates[name] = metrics
    winner = max(candidates, key=lambda name: selection_rank(candidates[name]))
    return winner, candidates


def load_regions(rows, data_dir, require_cache=False):
    candidates = {}
    for row in rows:
        shot = Screenshot(row["id"], data_dir / row["image_path"], (row["width"], row["height"]))
        try:
            record, _ = read_parse(shot, data_dir / "contextdp-cache", row["image_sha256"])
        except OSError:
            record = None
        if require_cache and record is None:
            raise ValueError(f"{shot.id}: missing or stale training/validation parse")
        candidates[shot.id] = parser_regions(record, platform=row["platform"], size=shot.size)
    return candidates


def evaluate(rows, candidates, predictions, weights, min_score, unverified):
    by_image = defaultdict(list)
    for p in predictions:
        by_image[p["id"]].append(p)
    ranked = []
    for r in rows:
        key = r["id"]
        ranked.extend(attach_regions(by_image[key], r["platform"], candidates[key],
                                     (r["width"], r["height"]), weights, min_score))
    by_pair = {(r["id"], r["cue"]): r for r in ranked}
    details, summary = score_localization(rows, candidates, by_pair, unverified)
    return ranked, details, summary


def freeze(training, validation, candidates, data_dir, output):
    winner, metrics = select_detector(training, validation)
    if winner != "qwen3_vl_2b":
        raise ValueError(f"Validation selected {winner}. The release inference recipe requires Qwen.")
    expected = expected_pairs(validation, {r["id"] for r in validation})
    predictions = published_predictions("vlm", winner, expected)
    train_regions = load_regions(training, data_dir, require_cache=True)
    trials, best = {}, (-1., 0.)
    min_score = 0.50
    for match_iou in (0.25, 0.50):
        weights = fit_ranker(training, train_regions, match_iou)
        result = evaluate(validation, candidates, predictions, weights, min_score, set())
        summary = result[2]["verified"]
        recall = sum(platform["top1_recall"] for platform in summary.values()) / len(summary)
        trials[str(match_iou)] = summary
        if (recall, match_iou) > best:
            best, best_weights, best_result = (recall, match_iou), weights, result
    vlm = MANIFEST.parent / "vlm"
    recipe = json.loads((vlm / "recipe.json").read_text())
    thresholds = json.loads((vlm / "thresholds.json").read_text())
    hashes = {name: sha256(SPLITS / f"{name}.txt") for name in ("train", "validation")}
    if thresholds["split_sha256"] != hashes or thresholds["recipe_sha256"] != sha256(vlm / "recipe.json"):
        raise ValueError("Detector thresholds do not match the recipe and development splits")
    with atomic_output(output / "ranker.npz") as file:
        np.savez_compressed(file, **best_weights)
    write_json(output / "release.json", {
        "detector": winner, "checkpoint": recipe["model"], "revision": recipe["revision"],
        "cue_order": list(recipe["descriptions"]), "parser": PARSER_RECIPE,
        "region_proposals": PROPOSAL_RECIPE,
        "recipe": "vlm/recipe.json", "recipe_sha256": sha256(vlm / "recipe.json"),
        "thresholds": "vlm/thresholds.json", "thresholds_sha256": sha256(vlm / "thresholds.json"),
        "split_sha256": hashes, "validation_candidates": metrics,
        "ranker": "ranker.npz", "ranker_sha256": sha256(output / "ranker.npz"),
        "training_match_iou": best[1], "min_region_score": min_score, "validation_matching_rules": trials,
    })
    return best_result


def load_release(directory=PUBLISHED):
    release = json.loads((directory / "release.json").read_text())
    recipe_path = MANIFEST.parent / release["recipe"]
    thresholds_path = MANIFEST.parent / release["thresholds"]
    weights_path = directory / release["ranker"]
    for field, path in (("recipe", recipe_path), ("thresholds", thresholds_path), ("ranker", weights_path)):
        if sha256(path) != release[field + "_sha256"]:
            raise ValueError(f"Frozen {field} checksum mismatch")
    recipe = json.loads(recipe_path.read_text())
    calibration = json.loads(thresholds_path.read_text())
    split_hashes = {name: sha256(SPLITS / f"{name}.txt") for name in ("train", "validation")}
    if (release["split_sha256"] != split_hashes or calibration["split_sha256"] != split_hashes
            or calibration["recipe_sha256"] != release["recipe_sha256"]):
        raise ValueError("Frozen calibration does not match the recipe and development splits")
    thresholds = calibration["thresholds"]
    if release.get("region_proposals") != PROPOSAL_RECIPE:
        raise ValueError("Frozen ranker uses a different region proposal recipe")
    if (release["checkpoint"] != recipe["model"] or release["revision"] != recipe["revision"]
            or release["cue_order"] != list(recipe["descriptions"]) or release["parser"] != PARSER_RECIPE):
        raise ValueError("Frozen checkpoint, cue order or preprocessing mismatch")
    with np.load(weights_path, allow_pickle=False) as archive:
        weights = dict(archive)
    return recipe, thresholds, weights, release["min_region_score"]


def save_results(directory, ranked, details, summary):
    for name, rows in (("regions", ranked), ("localization", details)):
        with atomic_output(directory / (name + ".jsonl")) as out:
            for row in rows:
                out.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
    write_json(directory / "metrics.json", summary)


def render_examples(directory, data_dir, manifest):
    with (PUBLISHED / "validation/regions.jsonl").open() as file:
        by_pair = {(r["id"], r["cue"]): r for r in map(json.loads, file)}
    with (PUBLISHED / "validation/localization.jsonl").open() as file:
        details = list(map(json.loads, file))
    for platform in ("web", "mobile"):
        hit = next(r for r in details if r["hit"] and manifest[r["id"]]["platform"] == platform)
        row, cue = manifest[hit["id"]], hit["cue"]
        top = by_pair[row["id"], cue]["regions"][0]
        with Image.open(data_dir / row["image_path"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        stroke = max(2, round(min(image.size) / 250))
        for ref in reference_boxes(row)[cue]:
            draw.rectangle(ref, outline="#ec3281", width=stroke)
        draw.rectangle(top["bbox_xyxy"], outline="#007aeb", width=stroke)
        with atomic_output(directory / f"{platform}.png") as file:
            image.save(file, format="PNG")
        print(f"{platform}.png: {row['id']} / {cue}, top region {top['parser_id']}, IoU {hit['top_iou']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", action="store_true", help="Select the detector and fit the ranker on development data")
    mode.add_argument("--predict-split", choices=PARTITIONS, help="Run the frozen detector and ranker")
    mode.add_argument("--render-examples", action="store_true", help="Draw published validation hits on the originals")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/contextdp-localization"))
    args = parser.parse_args()
    manifest = {row["id"]: row for row in map(json.loads, MANIFEST.read_text().splitlines())}
    if args.render_examples:
        render_examples(args.output_dir / "examples", args.data_dir, manifest)
        return
    split = args.predict_split or "validation"
    ids = (SPLITS / f"{split}.txt").read_text().splitlines()
    rows = [manifest[key] for key in ids]
    candidates = load_regions(rows, args.data_dir, require_cache=args.fit)
    if args.fit:
        training = [manifest[key] for key in (SPLITS / "train.txt").read_text().splitlines()]
        result = freeze(training, rows, candidates, args.data_dir, args.output_dir)
    else:
        recipe, thresholds, weights, min_score = load_release()
        torch.set_num_threads(4)
        scores = collect_scores(FrozenVLM(recipe, args.device), manifest, ids, args.data_dir, thresholds)
        predictions = list(prediction_rows(manifest, scores, thresholds))
        validate_predictions((json.dumps(r) for r in predictions), expected_pairs(rows, set(ids)))
        unverified = {r["id"] for r in read_csv(SPLITS / "sources.csv") if r["basis"] in UNVERIFIED}
        result = evaluate(rows, candidates, predictions, weights, min_score, unverified)
    save_results(args.output_dir / split, *result)
    print(json.dumps(result[2], indent=2))


if __name__ == "__main__":
    main()
