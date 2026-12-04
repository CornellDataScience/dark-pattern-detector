"""Score a ContextDP split with the frozen vision-language model, or calibrate its thresholds."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from huggingface_hub import snapshot_download
import numpy as np
import torch

from scripts.cache_contextdp import Screenshot, atomic_output, decode_image, ocr_text, read_parse
from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import PARTITIONS, SPLITS
from scripts.train_contextdp_baselines import choose_threshold
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


PUBLISHED = MANIFEST.parent / "vlm"


def load_inputs(row, data_dir):
    shot = Screenshot(row["id"], data_dir / row["image_path"], (row["width"], row["height"]))
    digest = row["image_sha256"]
    try:
        record, _ = read_parse(shot, data_dir / "contextdp-cache", digest)
    except OSError:
        record = None
    if record is None:
        return None, "missing_or_stale_parse"
    if record["status"] == "failed":
        return None, "parser_failed"
    try:
        raw = shot.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            return None, "missing_or_invalid_image"
        return (decode_image(raw, shot), ocr_text(record)), None
    except (OSError, ValueError):
        return None, "missing_or_invalid_image"


def answer_score(logits):
    """Score Yes against No, unless Unknown wins (including a tie) or inference failed."""
    logits = logits.float().cpu()
    if not logits.isfinite().all():
        return None, "nonfinite_logits"
    if logits[2] >= logits[:2].max():
        return None, "model_unknown"
    return logits[:2].softmax(dim=0)[0].item(), None


class FrozenVLM:
    def __init__(self, recipe, device):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.recipe = recipe
        snapshot = snapshot_download(recipe["model"], revision=recipe["revision"],
                                     allow_patterns=["*.safetensors", "*.json", "*.txt"])
        self.processor = AutoProcessor.from_pretrained(snapshot, backend="torchvision")
        tokens = [self.processor.tokenizer.encode(word, add_special_tokens=False)
                  for word in ("Yes", "No", "Unknown")]
        if any(len(ids) != 1 for ids in tokens):
            raise ValueError("Each answer must encode to a single token with the pinned tokenizer")
        self.answer_ids = [ids[0] for ids in tokens]
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(device).eval()

    @torch.inference_mode()
    def score(self, image, ocr, cues, cue):
        prompt = self.recipe["prompt"].format(cues=", ".join(cues), ocr=ocr, cue=cue,
                                              description=self.recipe["descriptions"][cue])
        content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": self.recipe["image_size"]}},
        ).to(self.model.device)
        output = self.model(**inputs, logits_to_keep=1, use_cache=False)
        return answer_score(output.logits[0, -1, self.answer_ids])


def score_cues(model, image, ocr, cues, sample_id):
    for cue in cues:
        try:
            yield cue, model.score(image, ocr, cues, cue)
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            print(f"{sample_id}/{cue}: {exc}", file=sys.stderr, flush=True)
            yield cue, (None, "inference_failed")


def collect_scores(model, rows, ids, data_dir, platform_cues=None):
    scores = {}
    for i, key in enumerate(ids, 1):
        row = rows[key]
        cues = (list(platform_cues[row["platform"]]) if platform_cues is not None else
                [cue for cue, label in row["cue_labels"].items() if label is not None])
        inputs, reason = load_inputs(row, data_dir)
        if inputs is None:
            scores.update({(key, cue): (None, reason) for cue in cues})
        else:
            image, ocr = inputs
            with image:
                for cue, outcome in score_cues(model, image, ocr, cues, key):
                    scores[key, cue] = outcome
        if i % 10 == 0 or i == len(ids):
            print(f"Processed {i}/{len(ids)} screenshots", flush=True)
    return scores


def fit_thresholds(rows, train_ids, validation_ids, scores):
    thresholds = {}
    for platform in ("web", "mobile"):
        train = [rows[key]["cue_labels"] for key in train_ids if rows[key]["platform"] == platform]
        valid = [key for key in validation_ids if rows[key]["platform"] == platform]
        thresholds[platform] = {}
        for cue, label in train[0].items():
            if label is None:
                continue
            train_y = np.array([labels[cue] for labels in train])
            valid_y = np.array([rows[key]["cue_labels"][cue] for key in valid])
            values = np.array([scores[key, cue][0] for key in valid], dtype=float)
            thresholds[platform][cue] = choose_threshold(train_y, valid_y, values)
    return thresholds


def cue_prediction(cue, score, reason, threshold):
    prediction = {"cue": cue, "score": score}
    if score is None:
        return dict(prediction, decision="insufficient_evidence", reason=reason)
    return dict(prediction, decision="detected" if score >= threshold else "not_detected")


def prediction_rows(rows, scores, thresholds):
    for (key, cue), (score, reason) in scores.items():
        threshold = thresholds[rows[key]["platform"]][cue]
        yield {"id": key, **cue_prediction(cue, score, reason, threshold)}


def write_predictions(path, rows, ids, scores, thresholds):
    lines = [json.dumps(r, allow_nan=False) for r in prediction_rows(rows, scores, thresholds)]
    validate_predictions(lines, expected_pairs(rows.values(), set(ids)))
    with atomic_output(path) as dest:
        dest.write(("\n".join(lines) + "\n").encode())
    scored = sum(score is not None for score, _ in scores.values())
    print(f"{path}: validated {len(lines)} pairs, scored {scored}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true", help="Fit thresholds on the validation scores")
    mode.add_argument("--predict-split", choices=PARTITIONS, help="Apply the published thresholds")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/contextdp-vlm"))
    args = parser.parse_args()

    recipe = (PUBLISHED / "recipe.json").read_bytes()
    split_hashes = {name: hashlib.sha256((SPLITS / f"{name}.txt").read_bytes()).hexdigest()
                    for name in ("train", "validation")}
    provenance = {"recipe_sha256": hashlib.sha256(recipe).hexdigest(), "split_sha256": split_hashes}
    if args.predict_split:
        frozen = json.loads((PUBLISHED / "thresholds.json").read_text())
        if any(frozen[key] != value for key, value in provenance.items()):
            raise ValueError("The frozen thresholds belong to a different recipe or calibration split")
        thresholds = frozen["thresholds"]

    split = args.predict_split or "validation"
    ids = (SPLITS / f"{split}.txt").read_text().splitlines()
    rows = {row["id"]: row for row in map(json.loads, MANIFEST.read_text().splitlines())}
    torch.set_num_threads(4)
    model = FrozenVLM(json.loads(recipe), args.device)
    scores = collect_scores(model, rows, ids, args.data_dir)
    if args.calibrate:
        train_ids = (SPLITS / "train.txt").read_text().splitlines()
        thresholds = fit_thresholds(rows, train_ids, ids, scores)
    write_predictions(args.output_dir / split / "qwen3_vl_2b.jsonl", rows, ids, scores, thresholds)
    if args.calibrate:
        with atomic_output(args.output_dir / "thresholds.json") as dest:
            dest.write((json.dumps({**provenance, "thresholds": thresholds}, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
