"""Score one web or mobile screenshot and draw its top supporting region for each cue."""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
import torch

from scripts.cache_contextdp import atomic_output, ocr_text
from scripts.contextdp_regions import attach_regions, parser_regions
from scripts.localize_contextdp import PUBLISHED, load_release, sha256, write_json
from scripts.run_contextdp_vlm import FrozenVLM, cue_prediction, score_cues
from scripts.score_contextdp_study import screenshot_decision


def parse_screenshot(raw, device):
    with TemporaryDirectory() as tmp:
        record = Path(tmp) / "parse.json"
        subprocess.run(["dataset/.venv-omniparser/bin/python", "-m", "scripts.parse_screenshot",
                        str(record), "--device", device], input=raw, stdout=sys.stderr, check=True)
        return json.loads(record.read_text(encoding="utf-8"))


def draw_overlay(image, predictions):
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    labels = defaultdict(list)
    for prediction in predictions:
        if prediction["regions"]:
            box = prediction["regions"][0]["bbox_xyxy"]
            # Pillow rectangles include both ends. Keep right/bottom edges on the canvas.
            box = tuple(min(round(value), limit - 1) for value, limit in zip(box, image.size * 2))
            labels[box].append(prediction["cue"])
    for box in labels:
        draw.rectangle(box, outline="#007aeb", width=max(2, round(min(image.size) / 250)))
    font = ImageFont.load_default(size=max(12, round(min(image.size) / 50)))
    for box, cues in labels.items():
        label = " / ".join(cues)
        _, _, width, height = draw.textbbox((0, 0), label, font=font)
        x = max(0, min(box[0], image.width - width - 4))
        above = box[1] - height - 4
        y = above if above >= 0 else max(0, min(box[3] + 1, image.height - height - 4))
        draw.rectangle((x, y, x + width + 3, y + height + 3), fill="#124574")
        draw.text((x + 2, y + 1), label, fill="white", font=font)
    return overlay


def infer(raw, image, cues, recipe, device, sample_id):
    try:
        record = parse_screenshot(raw, device)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"OmniParser failed: {exc}", file=sys.stderr)
        return None, {}, "parser_failed"
    try:
        model = FrozenVLM(recipe, device)
    except Exception as exc:
        # Model downloads and initialization can fail before a cue can be scored.
        print(f"Cannot load {recipe['model']}: {exc}", file=sys.stderr)
        return record, {}, "model_load_failed"
    scores = dict(score_cues(model, image, ocr_text(record), cues, sample_id))
    return record, scores, None


def predict(path, platform, device, output):
    recipe, thresholds, weights, min_score = load_release()
    thresholds = thresholds[platform]
    cues = list(thresholds)
    image = record = digest = None
    scores = {}
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        with Image.open(BytesIO(raw)) as source:
            image = source.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        print(f"Cannot read {path}: {exc}", file=sys.stderr)
        failure = "missing_or_invalid_image"
    else:
        record, scores, failure = infer(raw, image, cues, recipe, device, path.name)

    predictions = []
    for cue, threshold in thresholds.items():
        score, reason = scores.get(cue, (None, failure))
        predictions.append(dict(cue_prediction(cue, score, reason, threshold), threshold=threshold))
    size = image.size if image is not None else None
    candidates = parser_regions(record, platform=platform, size=size)
    predictions = attach_regions(predictions, platform, candidates, size, weights, min_score)
    overlay = None
    if image is not None:
        buffer = BytesIO()
        draw_overlay(image, predictions).save(buffer, format="PNG")
        png = buffer.getvalue()
        # Publishing the JSON last keeps retries and concurrent runs paired with their own overlay.
        overlay = f"overlay-{hashlib.sha256(png).hexdigest()[:16]}.png"
        if (output / overlay).resolve() == path.resolve() and png != raw:
            raise ValueError("Choose an output directory that preserves the input screenshot")
        with atomic_output(output / overlay) as dest:
            dest.write(png)
    result = {
        "image": path.name, "sha256": digest, "size": size, "platform": platform,
        "model": {"checkpoint": recipe["model"], "revision": recipe["revision"],
                  "release_sha256": sha256(PUBLISHED / "release.json")},
        "decision": screenshot_decision({p["decision"] for p in predictions}),
        "predictions": predictions, "overlay": overlay,
    }
    write_json(output / "prediction.json", result)
    print(f"{result['decision']} — {output / 'prediction.json'}")
    return 1 if failure or any(p.get("reason") == "inference_failed" for p in predictions) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--platform", choices=("web", "mobile"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.image.resolve() == (args.output_dir / "prediction.json").resolve():
        parser.error("Choose an output directory that preserves the input screenshot")
    torch.set_num_threads(4)
    return predict(args.image, args.platform, args.device, args.output_dir)


if __name__ == "__main__":
    sys.exit(main())
