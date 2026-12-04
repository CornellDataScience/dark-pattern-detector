"""Run the pinned parser in its Python 3.12 environment on one image from stdin."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

from parse_ui import BenchmarkParser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True, choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    model = BenchmarkParser(Path("dataset/OmniParser"), args.device)
    with Image.open(sys.stdin.buffer) as source:
        record = model("screenshot", source.convert("RGB"))
    args.output.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
