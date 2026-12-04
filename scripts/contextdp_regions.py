"""Train and apply cue-specific rankers to parser regions and layout proposals."""

from collections import defaultdict
import math
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression

from scripts.contextdp_proposals import layout_proposals
from scripts.prepare_contextdp_manifest import NO_DP


HASHER = FeatureHasher(n_features=4096, alternate_sign=False)
EVALUATION_IOU = 0.50


def parser_regions(record, *, platform=None, size=None):
    """Keep native regions first. Use original image dimensions to propose layout boxes."""
    if not record or record.get("status") == "failed":
        return []
    regions, seen = [], set()
    for section in ("elements", "ocr"):
        for index, element in enumerate(record[section]):
            source = "generated_caption" if element.get("source") == "box_yolo_content_yolo" else "ocr"
            key = tuple(element["bbox"]), element["text"], source
            if key in seen:
                continue
            seen.add(key)
            regions.append({"parser_id": f"{section}:{index}", "box": element["bbox"],
                            "text": element["text"], "text_source": source})
    size = size or record.get("size")
    if size and regions:
        platform = platform or record.get("sample_id", "").partition(":")[0]
        regions.extend(layout_proposals(regions, size, platform))
    return regions


def pixel_box(region, size):
    width, height = size
    x1, y1, x2, y2 = region["box"]
    return [x1 * width, y1 * height, x2 * width, y2 * height]


def reference_boxes(row):
    by_cue = defaultdict(list)
    for ref in row["reference_boxes"]:
        if ref["cue"] != NO_DP:
            x, y, w, h = ref["bbox_xywh"]
            by_cue[ref["cue"]].append([x, y, x + w, y + h])
    return by_cue


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def region_features(region):
    x1, y1, x2, y2 = region["box"]
    w, h = x2 - x1, y2 - y1
    words = re.findall(r"\w+|[%$:]", re.sub(r"\d+", "0", region["text"].casefold()))
    features = {"center_x": (x1 + x2) / 2, "center_y": (y1 + y2) / 2, "width": w, "height": h,
                f"width_bin={math.floor(math.log2(w))}": 1, f"height_bin={math.floor(math.log2(h))}": 1,
                "source=" + region["text_source"]: 1}
    features.update({"word=" + word: 1 for word in words})
    features.update({f"phrase={a} {b}": 1 for a, b in zip(words, words[1:])})
    if "member_ids" in region:
        features["proposal=" + region["parser_id"].partition(":")[0]] = 1
        features[f"parts_bin={math.floor(math.log2(len(region['member_ids'])))}"] = 1
        if region["icon_captions"]:
            features["with_icon"] = 1
            features.update({"icon=" + word: 1 for word in re.findall(r"\w+", region["icon_captions"].casefold())})
    return features


def fit_ranker(rows, candidates, match_iou):
    """Fit one box classifier for each platform and cue with trainable matches."""
    weights = {}
    for platform in ("web", "mobile"):
        features, overlaps = [], defaultdict(list)
        for row in rows:
            if row["platform"] != platform:
                continue
            regions = candidates[row["id"]]
            boxes = [pixel_box(r, (row["width"], row["height"])) for r in regions]
            features.extend(region_features(r) for r in regions)
            targets = reference_boxes(row)
            for cue, label in row["cue_labels"].items():
                if label is not None:
                    overlaps[cue].extend(max((iou(box, ref) for ref in targets[cue]), default=0)
                                         for box in boxes)
        if not features:
            continue
        matrix = HASHER.transform(features)
        for cue, values in overlaps.items():
            labels = np.asarray(values) >= match_iou
            if labels.any() and not labels.all():
                model = LogisticRegression(class_weight="balanced", solver="liblinear", random_state=42)
                model.fit(matrix, labels)
                weights[f"{platform}/{cue}"] = np.r_[model.coef_[0], model.intercept_]
    return weights


def attach_regions(predictions, platform, regions, size, weights, min_score):
    """Attach evidence to one screenshot's decisions without access to annotations."""
    matrix = HASHER.transform(region_features(r) for r in regions) if regions else None
    results = []
    for prediction in predictions:
        evidence = []
        row = dict(prediction, regions=evidence)
        if row["decision"] == "detected":
            coef = weights.get(f"{platform}/{row['cue']}")
            if matrix is not None and coef is not None:
                scores = 1 / (1 + np.exp(-(matrix @ coef[:-1] + coef[-1])))
                for i in np.argsort(-scores, kind="stable"):
                    if scores[i] < min_score:
                        break
                    r = regions[i]
                    item = {"parser_id": r["parser_id"], "score": float(scores[i]),
                            "bbox_xyxy": pixel_box(r, size), "text": r["text"],
                            "text_source": r["text_source"]}
                    if "member_ids" in r:
                        item["member_ids"] = r["member_ids"]
                    evidence.append(item)
            if not evidence:
                row["region_reason"] = "no_supporting_region" if regions else "no_parser_regions"
        results.append(row)
    return results


def score_localization(rows, candidates, predictions, unverified):
    """Score the top returned region once per annotated positive screenshot–cue pair."""
    details, groups = [], {}
    for row in rows:
        key, platform = row["id"], row["platform"]
        scope = "unverified" if key in unverified else "verified"
        buckets = groups.setdefault(scope, {})
        tally = buckets.setdefault(platform, {"positives": 0, "detected": 0, "with_region": 0,
                                              "top1_hits": 0, "parser_reachable": 0})
        boxes = [pixel_box(r, (row["width"], row["height"])) for r in candidates.get(key, [])]
        for cue, refs in reference_boxes(row).items():
            prediction = predictions.get((key, cue), {})
            decision = prediction.get("decision", "missing_prediction")
            ranked = prediction.get("regions", []) if decision == "detected" else []
            top_iou = max(iou(ranked[0]["bbox_xyxy"], ref) for ref in refs) if ranked else None
            best_iou = max((iou(box, ref) for box in boxes for ref in refs), default=0.0)
            hit = top_iou is not None and top_iou >= EVALUATION_IOU
            details.append({"id": key, "cue": cue, "source_status": scope, "decision": decision,
                            "top_iou": top_iou, "hit": hit, "best_parser_iou": best_iou})
            tally["positives"] += 1
            tally["detected"] += decision == "detected"
            tally["with_region"] += bool(ranked)
            tally["top1_hits"] += hit
            tally["parser_reachable"] += best_iou >= EVALUATION_IOU
    for buckets in groups.values():
        for tally in buckets.values():
            n = tally["positives"]
            tally["top1_recall"] = tally["top1_hits"] / n if n else None
            tally["parser_ceiling"] = tally["parser_reachable"] / n if n else None
    return details, groups
