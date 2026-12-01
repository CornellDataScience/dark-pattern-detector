"""Build the screenshot manifest from the pinned ContextDP images and annotations."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

from PIL import Image


REVISION = "bb97865abf6321ff2564f064da8b48ac0a82f284"
ANNOTATION_SHA256 = {
    "web": "94e0e1f2a45f88a5ddc31f254af642bf13b45c9ad18c6823a3853f3d2aa8618d",
    "mobile": "079a5a8c97659d5f1868b1aa230fc66e8f3c86e5ec16beda991162ff4f01212d",
}
# SHA-256 of the concatenated binary image digests in ascending source image ID order.
IMAGE_SET_SHA256 = {
    "web": "f9f0bc8b8ae6e0636c1584c55a9a2cf8162c3e9ef1fec944f542d02e90962d55",
    "mobile": "6f910bfdb8e834ba1848c65e915d0a3fc63fdf08f6b14477be81f50f405f5dbf",
}
NO_DP = "NO DP"
MANIFEST = Path("benchmark/contextdp/manifest.jsonl")


def download_dataset(data_dir):
    url = f"https://codeload.github.com/SageSELab/AidUI/tar.gz/{REVISION}"
    prefix = f"AidUI-{REVISION}/evaluation/evaluation_dataset"
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "AidUI.tar.gz"
        subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", archive, url], check=True)
        subprocess.run(["tar", "-xzf", archive, "-C", data_dir, "--strip-components", "3",
                        f"{prefix}/web", f"{prefix}/mobile"], check=True)


def annotated_images(platform, source, cues):
    categories = {cat["id"]: cat["name"] for cat in source["categories"]}
    supported = set(categories.values())
    boxes_by_image = {image["id"]: [] for image in source["images"]}
    for ann in source["annotations"]:
        boxes_by_image[ann["image_id"]].append({
            "annotation_id": ann["id"],
            "category_id": ann["category_id"],
            "cue": categories[ann["category_id"]],
            "bbox_xywh": ann["bbox"],
        })

    for image in sorted(source["images"], key=lambda item: item["id"]):
        sample_id = f"{platform}:{image['id']}"
        boxes = boxes_by_image[image["id"]]
        names = {box["cue"] for box in boxes}
        if not names or (NO_DP in names and len(names) > 1):
            raise ValueError(f"{sample_id} has missing or conflicting annotations")
        yield sample_id, image, {
            "label": int(NO_DP not in names),
            "cue_labels": {cue: int(cue in names) if cue in supported else None for cue in cues},
            "reference_boxes": boxes,
        }


def platform_rows(data_dir, platform, source, cues):
    for sample_id, image, labels in annotated_images(platform, source, cues):
        path = Path(platform) / image["file_name"]
        contents = (data_dir / path).read_bytes()
        with Image.open(BytesIO(contents)) as screenshot:
            if screenshot.size != (image["width"], image["height"]):
                raise ValueError(f"{sample_id} dimensions differ from {path}")
            screenshot.load()

        yield {
            "id": sample_id,
            "platform": platform,
            "image_id": image["id"],
            "image_path": path.as_posix(),
            "image_sha256": hashlib.sha256(contents).hexdigest(),
            "width": image["width"],
            "height": image["height"],
            **labels,
        }


def read_pinned_source(data_dir, platform):
    path = data_dir / platform / "result.json"
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != ANNOTATION_SHA256[platform]:
        raise ValueError(f"{path} differs from AidUI {REVISION}. Rebuild with --download.")
    return json.loads(contents)


def read_annotations(data_dir):
    sources = {platform: read_pinned_source(data_dir, platform) for platform in ANNOTATION_SHA256}
    cues = sorted({cat["name"] for src in sources.values() for cat in src["categories"]} - {NO_DP})
    return sources, cues


def build_manifest(data_dir):
    sources, cues = read_annotations(data_dir)
    manifest = []
    for platform, source in sources.items():
        rows = list(platform_rows(data_dir, platform, source, cues))
        digests = b"".join(bytes.fromhex(row["image_sha256"]) for row in rows)
        if hashlib.sha256(digests).hexdigest() != IMAGE_SET_SHA256[platform]:
            raise ValueError(f"{platform} images differ from AidUI {REVISION}. Rebuild with --download.")
        manifest.extend(rows)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the pinned dataset first")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if args.download:
        download_dataset(args.data_dir)
    rows = build_manifest(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / "manifest.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        path.replace(args.output)
    boxes = sum(len(row["reference_boxes"]) for row in rows)
    print(f"Wrote {len(rows)} screenshots and {boxes} reference boxes to {args.output}")


if __name__ == "__main__":
    main()
