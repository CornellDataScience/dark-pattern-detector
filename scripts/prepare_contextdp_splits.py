"""Freeze grouped train, validation and test IDs from the pinned ContextDP annotations."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path
import random
import tempfile

import numpy as np

from scripts.prepare_contextdp_manifest import annotated_images, read_annotations


SPLITS = Path("benchmark/contextdp/splits")
PARTITIONS = ("train", "validation", "test")
DEVELOPMENT = {"web:3", "web:4", "web:6", "web:7", "web:11", "web:12",
               "web:13", "web:14", "mobile:0"}
UNVERIFIED = {"unknown", "conflicting_recording"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def connected_groups(rows, sources, reviews):
    parent = {r["id"]: r["id"] for r in rows}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    first = {}
    for row in rows:
        key = row["id"]
        source = sources[key]["source"]
        if source:
            parent[root(key)] = root(first.setdefault(source, key))
    for review in reviews:
        a, b = root(review["first"]), root(review["second"])
        if review["decision"] in {"exact", "near"}:
            parent[a] = b
        elif review["decision"] != "distinct":
            raise ValueError(f"Unknown duplicate review decision: {review}")

    groups = defaultdict(list)
    for key in parent:
        groups[root(key)].append(key)
    return list(groups.values())


def assign_partitions(groups, rows, sources):
    # Balance the two screenshot classes and each positive cue within each platform.
    counts = []
    fixed = {}
    for index, group in enumerate(groups):
        tally = Counter()
        unverified = False
        for key in group:
            if sources[key]["basis"] in UNVERIFIED:
                unverified = True
                continue
            row = rows[key]
            platform = row["platform"]
            tally[platform, "positive" if row["label"] else "negative"] += 1
            for cue, label in row["cue_labels"].items():
                if label == 1:
                    tally[platform, cue] += 1
        counts.append(tally)
        if DEVELOPMENT.intersection(group):
            if unverified:
                raise ValueError("A reserved development group has an unresolved source")
            fixed[index] = 0
        elif unverified:
            fixed[index] = 2

    strata = sorted(set().union(*counts))
    vectors = np.array([[tally[s] for s in strata] for tally in counts], dtype=np.int64)
    # Represent the 3:1:1 targets in fifths of a screenshot. Integer loss
    # makes equal-cost assignments tie the same way on different machines.
    targets = np.outer([3, 1, 1], vectors.sum(axis=0))
    scale_squared = np.maximum(targets, 5) ** 2

    def loss(totals):
        return (((5 * totals - targets) ** 2 * 1_000_000) // scale_squared).sum(axis=1)

    free = [i for i in range(len(groups)) if i not in fixed]
    rng = random.Random(42)
    best_error = float("inf")
    for _ in range(128):
        rng.shuffle(free)
        totals = np.zeros_like(targets)
        assignment = fixed.copy()
        for i, partition in fixed.items():
            totals[partition] += vectors[i]
        for i in free:
            partition = int(np.argmin(loss(totals + vectors[i]) - loss(totals)))
            assignment[i] = partition
            totals[partition] += vectors[i]
        error = loss(totals).sum()
        if error < best_error:
            best_error = error
            best = assignment

    return {key: PARTITIONS[best[i]] for i, group in enumerate(groups) for key in group}


def split_counts(rows, assignment, sources):
    cues = sorted(rows[0]["cue_labels"])
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["platform", "split", "source_status", "images", "positive", "negative", *cues])
    for platform in ("web", "mobile"):
        for split in PARTITIONS:
            for scope in ("verified", "unverified"):
                subset = [r for r in rows if r["platform"] == platform and assignment[r["id"]] == split
                          and (sources[r["id"]]["basis"] in UNVERIFIED) == (scope == "unverified")]
                if not subset:
                    continue
                positives = sum(r["label"] for r in subset)
                cue_counts = [sum(r["cue_labels"][cue] == 1 for r in subset)
                              if subset[0]["cue_labels"][cue] is not None else "" for cue in cues]
                writer.writerow([platform, split, scope, len(subset), positives, len(subset) - positives, *cue_counts])
    return buffer.getvalue()


def build_splits(data_dir):
    annotations, cues = read_annotations(data_dir)
    rows = [{"id": key, "platform": platform, **labels}
            for platform, source in annotations.items()
            for key, _, labels in annotated_images(platform, source, cues)]
    return partition_files(rows)


def partition_files(rows):
    entries = read_csv(SPLITS / "sources.csv")
    sources = {r["id"]: r for r in entries}
    by_id = {r["id"]: r for r in rows}
    if len(sources) != len(entries) or sources.keys() != by_id.keys() or len(by_id) != len(rows):
        raise ValueError("Source audit must cover each upstream screenshot ID exactly once")
    groups = connected_groups(rows, sources, read_csv(SPLITS / "duplicate_review.csv"))
    assignment = assign_partitions(groups, by_id, sources)
    files = {f"{split}.txt": "".join(f"{key}\n" for key in by_id if assignment[key] == split)
             for split in PARTITIONS}
    checksums = "".join(f"{hashlib.sha256(value.encode()).hexdigest()}  {name}\n"
                        for name, value in files.items())
    files["counts.csv"] = split_counts(rows, assignment, sources)
    files["SHA256SUMS"] = checksums
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=SPLITS)
    args = parser.parse_args()
    files = build_splits(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
        for name, value in files.items():
            path = Path(temp) / name
            path.write_bytes(value.encode())
            path.replace(args.output_dir / name)
    print(files["counts.csv"], end="")


if __name__ == "__main__":
    main()
