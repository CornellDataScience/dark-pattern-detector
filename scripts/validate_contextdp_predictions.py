"""Check prediction JSONL against the supported screenshot–cue pairs for a frozen split."""

import argparse
import json
from pathlib import Path

from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import PARTITIONS, SPLITS


def expected_pairs(rows, ids):
    return {(r["id"], cue) for r in rows if r["id"] in ids
            for cue, label in r["cue_labels"].items() if label is not None}


def validate_predictions(lines, expected):
    seen = set()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"line {number}: invalid JSON") from exc
        if not isinstance(row, dict) or not {"id", "cue", "score", "decision"} <= row.keys():
            raise ValueError(f"line {number}: expected id, cue, score and decision")
        key = row["id"], row["cue"]
        if not all(isinstance(value, str) for value in key) or key not in expected:
            raise ValueError(f"line {number}: unexpected screenshot or cue {key}")
        if key in seen:
            raise ValueError(f"line {number}: duplicate {key}")
        seen.add(key)
        score = row["score"]
        if row["decision"] == "insufficient_evidence":
            reason = row.get("reason")
            if score is not None or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"line {number}: abstention needs a null score and a reason")
        elif row["decision"] in ("detected", "not_detected"):
            if type(score) not in (float, int) or not 0 <= score <= 1:
                raise ValueError(f"line {number}: expected a finite numeric score in [0, 1]")
        else:
            raise ValueError(f"line {number}: unknown decision {row['decision']!r}")
    missing = expected - seen
    if missing:
        raise ValueError(f"missing {len(missing)} of {len(expected)} expected pairs, including {min(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", choices=PARTITIONS, default="validation")
    args = parser.parse_args()
    ids = set((SPLITS / f"{args.split}.txt").read_text().splitlines())
    rows = (json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines())
    expected = expected_pairs(rows, ids)
    try:
        with args.predictions.open(encoding="utf-8") as file:
            validate_predictions(file, expected)
    except ValueError as exc:
        parser.exit(1, f"{args.predictions}: {exc}\n")
    print(f"Validated {len(expected)} screenshot–cue pairs for {len(ids)} {args.split} screenshots")


if __name__ == "__main__":
    main()
