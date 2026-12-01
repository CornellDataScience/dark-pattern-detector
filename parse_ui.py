"""Task 3: run upstream OmniParser and export normalized UI text/box records.

Use the separate environment and pinned setup in reports/omniparser_progress.md:
dataset/.venv-omniparser/bin/python parse_ui.py \
    --image dataset/web/images/knockaround.com.png --sample-id web:6
Outputs under dataset/parsed/: elements.json, native.json, and annotated.png.
Native element sources distinguish OCR text from generated icon descriptions.
For the web and mobile benchmark, run this environment's Python with
`-m scripts.cache_contextdp parse`.
"""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


OMNIPARSER_REVISION = "354021201345a96178360b28733573e27269f2de"
PARSER_RECIPE = {
    "version": 1, "omniparser": OMNIPARSER_REVISION,
    "detector": "d10c4687d4af8245d67780ae59900f09660aad3a",
    "caption": "f55d0750e5b94db2125ef0b45b0fa4a85ddc59b4",
    "processor": "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac",
    "florence_code": "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e",
    "easyocr": "1.7.2", "ocr_batch": 16, "icon_crop": 64,
}
WEIGHT_SHA256 = {
    "icon_detect_v3/model.pt": "11c6cbb77f22569fab22d86c76407a83ec81ab89dbfe28279854822d6e3fb00c",
    "icon_caption_florence/model.safetensors": "01b934b0fe2d07b181e2d07752f16ae27c9d0ea88ddffe13a9a003aa9680f233",
    "icon_caption_florence/config.json": "1c3c63bb16910b8fa7f3b74fb7ae4c8ffefbe7b008847e2e0b21be6aa807593b",
    "icon_caption_florence/generation_config.json": "a2ef03e814a7ecbf6fcfe7479afd3e7385c6800202fcede1dc1bc01849375464",
    "easyocr/model/craft_mlt_25k.pth": "4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17",
    "easyocr/model/english_g2.pth": "e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8",
}


def validate_elements(elements):
    if not isinstance(elements, list):
        raise ValueError("Expected a list of UI elements")
    for index, element in enumerate(elements):
        if not isinstance(element, dict) or not isinstance(element.get("text"), str):
            raise ValueError(f"Element {index} has no text/content")
        bbox = element.get("bbox")
        if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(
                type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                for value in bbox)):
            raise ValueError(f"Element {index} needs four finite normalized coordinates")
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError(f"Element {index} has an empty or reversed xyxy box")


def export_elements(sample_id: str, native_elements: list[dict]) -> dict:
    """Preserve upstream order and normalized xyxy boxes (not overlay xywh boxes)."""
    elements = [{"text": item["content"], "bbox": list(item["bbox"])} for item in native_elements]
    validate_elements(elements)
    return {"sample_id": sample_id, "elements": elements}


class BenchmarkParser:
    """Load the pinned OmniParser components once for a stream of RGB screenshots."""

    def __init__(self, root: Path, device: str):
        import torch
        from importlib.metadata import version
        from transformers import AutoModelForCausalLM, AutoProcessor

        root = root.resolve()
        revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True)
        if revision.strip() != OMNIPARSER_REVISION or version("easyocr") != PARSER_RECIPE["easyocr"]:
            raise ValueError("Install the pinned OmniParser checkout and EasyOCR environment")
        subprocess.run(["git", "-C", root, "diff", "--quiet", "HEAD", "--", "util"], check=True)
        weights = root / "weights"
        os.environ["EASYOCR_MODULE_PATH"] = str(weights / "easyocr")
        os.environ.setdefault("PADDLE_OCR_BASE_DIR", str(weights / "paddleocr"))
        sys.path.insert(0, str(root))
        from util import utils

        # Importing utils initializes EasyOCR and fetches any missing OCR weights.
        for name, expected in WEIGHT_SHA256.items():
            with (weights / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"{name} differs from the pinned parser weights")
        self.utils = utils
        self.detector = utils.get_yolo_model(str(weights / "icon_detect_v3/model.pt"),
                                             device="cuda" if device == "cuda" else "cpu")
        processor = AutoProcessor.from_pretrained(
            "microsoft/Florence-2-base", revision=PARSER_RECIPE["processor"],
            code_revision=PARSER_RECIPE["processor"], trust_remote_code=True)
        # Use OmniParser's CUDA preprocessing (64px icon crops) on every backend.
        processor.image_processor.do_resize = False
        model = AutoModelForCausalLM.from_pretrained(
            str(weights / "icon_caption_florence"), code_revision=PARSER_RECIPE["florence_code"],
            trust_remote_code=True, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        self.captioner = {"model": model.eval().to(device), "processor": processor}

    def __call__(self, sample_id, image):
        import numpy as np
        import torch

        utils = self.utils
        w, h = image.size
        (texts, pixels), _ = utils.check_ocr_box(
            image, display_img=False, output_bb_format="xyxy",
            easyocr_args={"text_threshold": 0.8, "batch_size": PARSER_RECIPE["ocr_batch"]})
        boxes, _, _ = utils.predict_yolo(self.detector, image, box_threshold=0.05,
                                         imgsz=(h, w), scale_img=False, iou_threshold=0.1)
        scale = torch.tensor([w, h, w, h])
        ocr = []
        for text, pixel in zip(texts, pixels, strict=True):
            box = (torch.tensor(pixel) / scale).clamp(0, 1).tolist()
            if utils.int_box_area(box, w, h) > 0 and box[0] < box[2] and box[1] < box[3]:
                ocr.append({"bbox": box, "content": text, "source": "box_ocr_content_ocr"})
        icons = [{"bbox": box, "content": None, "source": "box_yolo_content_yolo"}
                 for box in (boxes.cpu() / scale).tolist() if utils.int_box_area(box, w, h) > 0]
        merged = utils.remove_overlap_new(icons, iou_threshold=0.7, ocr_bbox=ocr)
        # Upstream returns bare detector boxes when no OCR regions are present.
        if not ocr:
            merged = [{"bbox": box, "content": None, "source": "box_yolo_content_yolo"}
                      for box in merged]
        merged.sort(key=lambda item: item["content"] is None)
        caption_boxes = [item for item in merged if item["content"] is None]
        if caption_boxes:
            captions = utils.get_parsed_content_icon(
                torch.tensor([item["bbox"] for item in caption_boxes]), 0, np.asarray(image),
                self.captioner, prompt="<CAPTION>", batch_size=32)
            for item, caption in zip(caption_boxes, captions, strict=True):
                item["content"] = caption
        elements = export_elements(sample_id, merged)["elements"]
        for element, original in zip(elements, merged, strict=True):
            element["source"] = original["source"]
        return {"ocr": export_elements(sample_id, ocr)["elements"], "elements": elements}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Original screenshot")
    parser.add_argument("--sample-id", required=True, help="Original dataset ID, e.g. web:6")
    parser.add_argument("--omniparser-dir", type=Path, default=Path("dataset/OmniParser"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/parsed"))
    args = parser.parse_args()
    root = args.omniparser_dir.resolve()
    detector = root / "weights/icon_detect_v3/model.pt"
    caption = root / "weights/icon_caption_florence"
    for path in (args.image, root / "util/omniparser.py", detector, caption / "model.safetensors"):
        if not path.is_file():
            parser.error(f"Missing {path}; see reports/omniparser_progress.md for setup")
    if not args.sample_id.strip():
        parser.error("--sample-id must be nonempty")
    output = args.output_dir
    if args.image.resolve() in {(output / name).resolve() for name in
                                 ("elements.json", "native.json", "annotated.png")}:
        parser.error("Choose an output directory that will not overwrite the screenshot")
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()

    # Keep the baseline/CLIP environment independent of upstream dependencies.
    os.environ.setdefault("EASYOCR_MODULE_PATH", str(root / "weights/easyocr"))
    os.environ.setdefault("PADDLE_OCR_BASE_DIR", str(root / "weights/paddleocr"))
    sys.path.insert(0, str(root))
    from util.omniparser import Omniparser

    model = Omniparser({
        "som_model_path": str(detector),
        "caption_model_name": "florence2",
        "caption_model_path": str(caption),
        "BOX_TRESHOLD": 0.05,
    })
    annotated, native_elements = model.parse(
        base64.b64encode(args.image.read_bytes()).decode("ascii")
    )
    record = export_elements(args.sample_id, native_elements)
    output.mkdir(parents=True, exist_ok=True)
    (output / "elements.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "native.json").write_text(json.dumps({
        "sample_id": args.sample_id,
        "image": str(args.image),
        "omniparser_revision": revision,
        "elements": native_elements,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "annotated.png").write_bytes(base64.b64decode(annotated))
    print(json.dumps({
        "sample_id": args.sample_id,
        "element_count": len(record["elements"]),
        "output_dir": str(output),
        "text_provenance": "native.json elements[*].source; same order as elements.json",
        "omniparser_revision": revision,
    }, indent=2))


if __name__ == "__main__":
    main()
