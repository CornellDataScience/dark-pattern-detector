"""Rebuild the held-out ContextDP tables and per-image evidence from frozen inference."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.cache_contextdp import atomic_output
from scripts.contextdp_regions import reference_boxes, score_localization
from scripts.localize_contextdp import load_regions
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import SPLITS, UNVERIFIED, read_csv
from scripts.score_contextdp_classification import PUBLISHED_MODELS, cue_metrics, score_model, write_csv
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


STUDY = MANIFEST.parent / "study"


def candidate_boxes(rows, data_dir, output):
    """The parser ceiling requires all proposal coordinates, including on missed cues."""
    archive = "candidate_boxes.jsonl.gz"
    if data_dir is not None:
        candidates = load_regions(rows, data_dir, require_cache=True)
        lines = [json.dumps({"id": k, "boxes": [r["box"] for r in regions]}) for k, regions in candidates.items()]
        with atomic_output(output / archive) as file:
            file.write(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
        return candidates
    candidates = {}
    with gzip.open(STUDY / archive, "rt") as file:
        for row, record in zip(rows, map(json.loads, file), strict=True):
            if record["id"] != row["id"]:
                raise ValueError(f"Expected proposal boxes for {row['id']}, got {record['id']}")
            candidates[row["id"]] = [{"box": box} for box in record["boxes"]]
    return candidates


def web_widths(name, rows, predictions, eligible):
    result = []
    for width in ("2400", "other"):
        group = [r for r in rows if r["platform"] == "web" and (r["width"] == 2400) == (width == "2400")]
        labels = np.array([r["cue_labels"][cue] for r in group for cue in eligible])
        values = [predictions[r["id"], cue] for r in group for cue in eligible]
        pooled = cue_metrics(labels, values)
        result.append({"model": name, "width_px": width, "screenshots": len(group),
                       "positive_screenshots": sum(r["label"] for r in group), "cues": len(eligible),
                       **{k: pooled[k] for k in ("positive", "negative", "tp", "fp", "fn", "tn",
                                                "scored", "pairs", "abstentions", "coverage")},
                       "micro_f1": pooled["f1"]})
    return result


def screenshot_decision(decisions):
    if "detected" in decisions:
        return "detected"
    if "insufficient_evidence" in decisions:
        return "insufficient_evidence"
    return "no_detected_cue"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/contextdp-study/test"))
    parser.add_argument("--data-dir", type=Path,
                        help="Score fresh model and localization runs and rebuild proposal boxes from the parser cache")
    args = parser.parse_args()
    output = args.output_dir
    manifest = {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}
    sources = {r["id"]: r for r in read_csv(SPLITS / "sources.csv")}
    train, validation, test = ([manifest[k] for k in (SPLITS / f"{split}.txt").read_text().splitlines()]
                               for split in ("train", "validation", "test"))
    unresolved = {k for k, r in sources.items() if r["basis"] in UNVERIFIED}
    groups = {"verified": [r for r in test if r["id"] not in unresolved],
              "unverified": [r for r in test if r["id"] in unresolved]}
    expected = expected_pairs(test, {r["id"] for r in test})
    models, platforms, per_cue, widths = {}, [], [], []
    for family, names in PUBLISHED_MODELS.items():
        directory = args.data_dir / f"contextdp-{family}" if args.data_dir else MANIFEST.parent / family
        for name in names:
            lines = (directory / "test" / f"{name}.jsonl").read_text().splitlines()
            validate_predictions(lines, expected)
            predictions = {(p["id"], p["cue"]): p for p in map(json.loads, lines)}
            models[name] = predictions
            for scope, group in groups.items():
                totals, details = score_model(name, predictions, train, validation, test=group)
                platforms.extend(dict(source_status=scope, **r) for r in totals)
                per_cue.extend(dict(source_status=scope, **r) for r in details)
                if scope == "verified":
                    eligible = [r["cue"] for r in details if r["platform"] == "web" and r["status"] == "eligible"]
                    widths.extend(web_widths(name, group, predictions, eligible))

    release = json.loads((MANIFEST.parent / "localization/release.json").read_text())["detector"]
    directory = args.data_dir / "contextdp-localization" if args.data_dir else MANIFEST.parent / "localization"
    lines = (directory / "test/regions.jsonl").read_text().splitlines()
    validate_predictions(lines, expected)
    ranked = list(map(json.loads, lines))
    for r in ranked:
        decision = models[release][r["id"], r["cue"]]
        if decision != {k: v for k, v in r.items() if k not in ("regions", "region_reason")}:
            raise ValueError(f"Ranked regions disagree with the release prediction for {r['id']}/{r['cue']}")
    candidates = candidate_boxes(test, args.data_dir, output)
    details, summary = score_localization(test, candidates, {(r["id"], r["cue"]): r for r in ranked}, unresolved)
    localization = {(r["id"], r["cue"]): r for r in details}
    with atomic_output(output / "joined.jsonl") as file:
        for prediction in ranked:
            key, cue = prediction["id"], prediction["cue"]
            row = manifest[key]
            evidence = localization.get((key, cue), {})
            joined = {"id": key, "cue": cue, "source": sources[key]["source"], "source_basis": sources[key]["basis"],
                      "label": row["cue_labels"][cue], "reference_xyxy": reference_boxes(row).get(cue, []),
                      "models": {name: {k: v for k, v in preds[key, cue].items() if k not in ("id", "cue")}
                                 for name, preds in models.items()},
                      "regions": prediction["regions"], "region_reason": prediction.get("region_reason"),
                      "best_parser_iou": evidence.get("best_parser_iou"), "top_iou": evidence.get("top_iou"),
                      "hit": evidence.get("hit")}
            file.write((json.dumps(joined, ensure_ascii=False, allow_nan=False) + "\n").encode())

    write_csv(output / "platforms.csv", platforms)
    write_csv(output / "per_cue.csv", per_cue)
    write_csv(output / "web_width.csv", widths)
    screenshots = []
    for r in test:
        key = r["id"]
        cues = [cue for cue, label in r["cue_labels"].items() if label is not None]
        decisions = {name: screenshot_decision({preds[key, cue]["decision"] for cue in cues})
                     for name, preds in models.items()}
        screenshots.append({"id": key, "platform": r["platform"], "source_basis": sources[key]["basis"],
                            "width": r["width"], "height": r["height"], "label": r["label"], **decisions})
    write_csv(output / "screenshots.csv", screenshots)
    write_csv(output / "localization.csv", [
        {"source_status": scope, "platform": platform, **counts}
        for scope, buckets in summary.items() for platform, counts in buckets.items()])
    print(f"{output}: {len(models)} models, {len(test)} screenshots, {len(ranked)} joined pairs")


if __name__ == "__main__":
    main()
