"""Extract, encode, or audit the pinned ContextDP screenshot inputs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from parse_ui import BenchmarkParser, PARSER_RECIPE, validate_elements
from scripts.prepare_contextdp_manifest import ANNOTATION_SHA256, IMAGE_SET_SHA256, read_pinned_source


@dataclass(frozen=True)
class Screenshot:
    id: str
    path: Path
    size: tuple[int, int]

    def artifact(self, cache, stage, suffix):
        platform, image_id = self.id.split(":")
        return cache / stage / platform / (image_id + suffix)


def screenshots(data_dir):
    rows = []
    for platform in ANNOTATION_SHA256:
        images = read_pinned_source(data_dir, platform)["images"]
        for image in sorted(images, key=lambda entry: entry["id"]):
            rows.append(Screenshot(f"{platform}:{image['id']}",
                                   data_dir / platform / image["file_name"],
                                   (image["width"], image["height"])))
    return rows


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            yield output
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_parse(row, cache, digest):
    """A parse is reusable only for the current image, parser recipe and schema."""
    path = row.artifact(cache, "parses", ".json")
    try:
        raw = path.read_bytes()
        record = json.loads(raw)
        expected = {"sample_id": row.id, "image_sha256": digest, "size": list(row.size),
                    "parser": PARSER_RECIPE}
        if any(record[key] != value for key, value in expected.items()):
            return None, None
        validate_elements(record["ocr"])
        validate_elements(record["elements"])
        sources = {"box_ocr_content_ocr", "box_yolo_content_ocr", "box_yolo_content_yolo"}
        if record["device"] not in ("cpu", "cuda", "mps") or any(
                el["source"] not in sources for el in record["elements"]):
            return None, None
        status, reason = record["status"], record["reason"]
        if record["elements"]:
            valid = status == "ok" and reason is None
        elif status == "failed":
            valid = not record["ocr"] and isinstance(reason, str) and bool(reason.strip())
        else:
            valid = status == "empty" and reason == "no_regions"
        if valid:
            return record, hashlib.sha256(raw).hexdigest()
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        pass
    return None, None


def decode_image(raw, row):
    with Image.open(BytesIO(raw)) as image:
        if image.size != row.size:
            raise ValueError(f"decoded size {image.size} differs from {row.size}")
        return image.convert("RGB")


def ocr_text(record):
    return " ".join(region["text"].strip() for region in record["ocr"]).strip()


def parse_all(rows, cache, root, device, load_parser=BenchmarkParser):
    model = None
    reused = 0
    for i, row in enumerate(rows, 1):
        digest = None
        previous = None
        try:
            raw = row.path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            previous, _ = read_parse(row, cache, digest)
            if previous and previous["device"] == device and previous["status"] != "failed":
                reused += 1
                continue
            image = decode_image(raw, row)
        except (OSError, ValueError) as error:
            problem = f"{type(error).__name__}: {error}"
        else:
            # A setup failure is a batch error. Only per-image failures enter the ledger.
            if model is None:
                model = load_parser(root, device)
            try:
                parsed = model(row.id, image)
                problem = None
            except Exception as error:
                problem = f"{type(error).__name__}: {error}"
            finally:
                image.close()
        if problem:
            parsed = {"ocr": [], "elements": []}
        status = "failed" if problem else ("ok" if parsed["elements"] else "empty")
        record = {"sample_id": row.id, "image_sha256": digest, "size": row.size,
                  "parser": PARSER_RECIPE, "device": device, "status": status,
                  "reason": problem or ("no_regions" if status == "empty" else None), **parsed}
        if previous and previous["status"] == "failed":
            record["previous_failure"] = previous["reason"]
        with atomic_output(row.artifact(cache, "parses", ".json")) as output:
            output.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
        print(f"{i}/{len(rows)} {row.id} {status} {problem or len(parsed['elements'])}", flush=True)
    print(f"Reused {reused}/{len(rows)} parses")


def encoder_recipe():
    from fusion_model import CLIP_CHECKPOINT, CLIP_REVISION
    from ui_encoder import MINILM_CHECKPOINT, MINILM_REVISION

    return {"version": 1, "clip": [CLIP_CHECKPOINT, CLIP_REVISION],
            "minilm": [MINILM_CHECKPOINT, MINILM_REVISION], "device": "cpu"}


def feature_metadata(row, image_sha, parse_sha, recipe):
    return {"sample_id": row.id, "image_sha256": image_sha, "parse_sha256": parse_sha,
            "encoders": recipe}


def valid_arrays(clip, minilm, elements):
    return (clip.shape == (512,) and minilm.shape == (elements, 384)
            and clip.dtype == np.float32 and minilm.dtype == np.float32
            and np.isfinite(clip).all() and np.isfinite(minilm).all())


def read_features(source, metadata, elements, *, omit=None):
    """Read frozen arrays only when they match this screenshot and its ordered parse."""
    try:
        with np.load(source, allow_pickle=False) as data:
            if json.loads(data["metadata"].item()) == metadata:
                clip = np.zeros(512, dtype=np.float32) if omit == "image" else data["clip"]
                minilm = (np.zeros((elements, 384), dtype=np.float32) if omit == "text"
                          else data["minilm"])
                if valid_arrays(clip, minilm, elements):
                    return clip, minilm
    except (OSError, EOFError, TypeError, ValueError, KeyError, BadZipFile):
        pass
    return None


def matching_feature_sha(path, metadata, elements):
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if read_features(BytesIO(raw), metadata, elements) is not None:
        return hashlib.sha256(raw).hexdigest()
    return None


def encode_all(rows, cache):
    from fusion_model import encode_images, load_clip_encoder
    from ui_encoder import load_ui_adapter

    recipe = encoder_recipe()
    models = None
    reused = 0
    pending = []
    for start in range(0, len(rows), 8):
        batch = []
        for row in rows[start:start + 8]:
            try:
                raw = row.path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                record, parse_sha = read_parse(row, cache, digest)
                if record is None:
                    pending.append(f"{row.id}: missing or stale parse")
                    continue
                metadata = feature_metadata(row, digest, parse_sha, recipe)
                path = row.artifact(cache, "features", ".npz")
                if matching_feature_sha(path, metadata, len(record["elements"])):
                    reused += 1
                    continue
                image = decode_image(raw, row)
            except (OSError, ValueError) as error:
                pending.append(f"{row.id}: {error}")
                continue
            batch.append((image, record["elements"], path, metadata))
        if not batch:
            continue
        if models is None:
            models = (*load_clip_encoder(), load_ui_adapter())
        processor, clip_encoder, adapter = models
        clip = encode_images([item[0] for item in batch], processor, clip_encoder).cpu().numpy()
        texts = [element["text"] for _, elements, _, _ in batch for element in elements]
        minilm = adapter.encode_texts(texts).cpu().numpy()
        offset = 0
        for i, (image, elements, path, metadata) in enumerate(batch):
            image.close()
            count = len(elements)
            vectors = minilm[offset:offset + count]
            if not valid_arrays(clip[i], vectors, count):
                raise ValueError(f"Invalid frozen features for {metadata['sample_id']}")
            with atomic_output(path) as output:
                np.savez_compressed(output, metadata=json.dumps(metadata), clip=clip[i], minilm=vectors)
            offset += count
    print(f"Encoded {len(rows) - reused - len(pending)} screenshots; reused {reused}/{len(rows)}")
    if pending:
        raise SystemExit("\n".join(pending))


def review_overlay(row, cache, record):
    from PIL import ImageDraw

    with Image.open(row.path) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    for i, element in enumerate(record["elements"]):
        x1, y1, x2, y2 = element["bbox"]
        box = (round(x1 * image.width), round(y1 * image.height),
               round(x2 * image.width), round(y2 * image.height))
        color = "#ff9500" if element["source"] == "box_yolo_content_yolo" else "#06d9ef"
        draw.rectangle(box, outline=color, width=2)
        draw.text(box[:2], str(i), fill=color, stroke_width=1, stroke_fill="black")
    with atomic_output(row.artifact(cache, "review", ".png")) as output:
        image.save(output, format="PNG")


def audit(rows, cache, output):
    recipe = encoder_recipe()
    coverage = []
    problems = []
    digests = {platform: hashlib.sha256() for platform in ANNOTATION_SHA256}
    for row in rows:
        platform = row.id.split(":")[0]
        digest = None
        try:
            with row.path.open("rb") as image:
                digest = hashlib.file_digest(image, "sha256").hexdigest()
            digests[platform].update(bytes.fromhex(digest))
        except OSError as error:
            problems.append(f"{row.id}: {error}")
        record, parse_sha = read_parse(row, cache, digest)
        if record is None:
            problems.append(f"{row.id}: missing or stale parse")
            status, reason, elements, ocr = "missing", "missing_or_stale", [], []
        else:
            status, reason = record["status"], record["reason"]
            elements, ocr = record["elements"], record["ocr"]
        metadata = feature_metadata(row, digest, parse_sha, recipe)
        feature_sha = (matching_feature_sha(row.artifact(cache, "features", ".npz"),
                                            metadata, len(elements)) if record else None)
        has_features = feature_sha is not None
        if not has_features:
            problems.append(f"{row.id}: missing or stale features")
        if record and status == "ok" and row.id in ("web:6", "mobile:0"):
            review_overlay(row, cache, record)
        captions = sum(element["source"] == "box_yolo_content_yolo" for element in elements)
        coverage.append({"id": row.id, "image_sha256": digest, "parse_sha256": parse_sha,
                         "features_sha256": feature_sha, "parse_status": status, "reason": reason,
                         "previous_failure": record.get("previous_failure") if record else None,
                         "ocr_regions": len(ocr), "ocr_elements": len(elements) - captions,
                         "caption_elements": captions, "clip_rows": int(has_features),
                         "minilm_rows": len(elements) if has_features and status in ("ok", "empty") else None})
    for platform, digest in digests.items():
        if digest.hexdigest() != IMAGE_SET_SHA256[platform]:
            problems.append(f"{platform}: screenshot bytes differ from pinned dataset")
        subset = [entry for entry in coverage if entry["id"].startswith(platform + ":")]
        counts = Counter(entry["parse_status"] for entry in subset)
        clip_rows = sum(entry["clip_rows"] for entry in subset)
        text_rows = sum(entry["minilm_rows"] or 0 for entry in subset)
        print(f"{platform} images={len(subset)} ok={counts['ok']} empty={counts['empty']} "
              f"failed={counts['failed']} missing={counts['missing']} "
              f"clip_rows={clip_rows} minilm_rows={text_rows}")
    for stage, suffix in (("parses", ".json"), ("features", ".npz")):
        expected = {row.artifact(cache, stage, suffix) for row in rows}
        extras = set((cache / stage).glob(f"*/*{suffix}")) - expected
        problems.extend(f"Unexpected ID: {path}" for path in sorted(extras))
    if problems:
        raise SystemExit("\n".join(problems))
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(coverage[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(coverage)
    with atomic_output(output) as dest:
        dest.write(buffer.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["parse", "encode", "audit"])
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--cache-dir", type=Path, default=Path("dataset/contextdp-cache"))
    parser.add_argument("--omniparser-dir", type=Path, default=Path("dataset/OmniParser"))
    parser.add_argument("--output", type=Path, help="Audit CSV (default: CACHE/coverage.csv)")
    args = parser.parse_args()
    rows = screenshots(args.data_dir)
    if args.stage == "parse":
        import torch
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
        parse_all(rows, args.cache_dir, args.omniparser_dir, device)
    elif args.stage == "encode":
        encode_all(rows, args.cache_dir)
    else:
        audit(rows, args.cache_dir, args.output or args.cache_dir / "coverage.csv")


if __name__ == "__main__":
    main()
