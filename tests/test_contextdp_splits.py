import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from collections import defaultdict
from itertools import combinations

from scripts.prepare_contextdp_manifest import MANIFEST
from scripts.prepare_contextdp_splits import (
    DEVELOPMENT, PARTITIONS, SPLITS, UNVERIFIED, build_splits, partition_files, read_csv,
)
from scripts.validate_contextdp_predictions import expected_pairs, validate_predictions


class ContextDPSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
        cls.ids = {p: (SPLITS / f"{p}.txt").read_text().splitlines() for p in PARTITIONS}
        cls.split_of = {key: part for part, ids in cls.ids.items() for key in ids}

    def test_published_files_rebuild_and_match_checksums(self):
        for name, value in partition_files(self.rows).items():
            self.assertEqual((SPLITS / name).read_bytes(), value.encode(), name)
        sums = [line.split() for line in (SPLITS / "SHA256SUMS").read_text().splitlines()]
        self.assertCountEqual([name for _, name in sums], [f"{p}.txt" for p in PARTITIONS])
        for digest, name in sums:
            self.assertEqual(hashlib.sha256((SPLITS / name).read_bytes()).hexdigest(), digest)

    def test_annotation_only_rebuild(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for platform in ("web", "mobile"):
                source = Path("dataset") / platform / "result.json"
                if not source.exists():
                    self.skipTest("Fetch the pinned annotations for the upstream split audit")
                (root / platform).mkdir()
                (root / platform / "result.json").write_bytes(source.read_bytes())
            for name, content in build_splits(root).items():
                self.assertEqual((SPLITS / name).read_bytes(), content.encode(), name)

    def test_every_id_source_and_duplicate_stays_in_one_partition(self):
        ids = [key for split in self.ids.values() for key in split]
        self.assertCountEqual(ids, [f"web:{i}" for i in range(162)] + [f"mobile:{i}" for i in range(339)])
        sources = read_csv(SPLITS / "sources.csv")
        self.assertCountEqual([r["id"] for r in sources], ids)
        grouped = defaultdict(set)
        for row in sources:
            part = self.split_of[row["id"]]
            if row["source"]:
                grouped["source", row["source"]].add(part)
            if row["basis"] in UNVERIFIED:
                self.assertEqual(part, "test", row["id"])
        for row in self.rows:
            grouped["image", row["image_sha256"]].add(self.split_of[row["id"]])
        for group, parts in grouped.items():
            self.assertEqual(len(parts), 1, group)

        digests = {r["id"]: r["image_sha256"] for r in self.rows}
        review = read_csv(SPLITS / "duplicate_review.csv")
        self.assertCountEqual(
            [frozenset((a, b)) for a, b in combinations(digests, 2) if digests[a] == digests[b]],
            [frozenset((p["first"], p["second"])) for p in review if p["decision"] == "exact"],
        )
        for pair in review:
            a, b = pair["first"], pair["second"]
            self.assertEqual(digests[a] == digests[b], pair["decision"] == "exact", (a, b))
            if pair["decision"] in {"exact", "near"}:
                self.assertEqual(self.split_of[a], self.split_of[b], (a, b))
        self.assertTrue(DEVELOPMENT <= set(self.ids["train"]))
        self.assertTrue({"web:119", "web:141", "web:148", "web:155", "web:157",
                         "mobile:1", "mobile:185"} <= set(self.ids["train"]))
        self.assertTrue({"mobile:234", "mobile:256", "mobile:272"} <= set(self.ids["test"]))
        self.assertEqual(self.split_of["mobile:201"], self.split_of["mobile:241"])

    def test_counts_include_masked_multilabel_and_unverified_rows(self):
        sources = {r["id"]: r for r in read_csv(SPLITS / "sources.csv")}
        counts = read_csv(SPLITS / "counts.csv")
        self.assertEqual(sum(int(r["images"]) for r in counts), 501)
        for entry in counts:
            subset = [r for r in self.rows if r["platform"] == entry["platform"]
                      and self.split_of[r["id"]] == entry["split"]
                      and (sources[r["id"]]["basis"] in UNVERIFIED) == (entry["source_status"] == "unverified")]
            self.assertEqual(len(subset), int(entry["images"]))
            self.assertEqual(sum(r["label"] == 1 for r in subset), int(entry["positive"]))
            self.assertEqual(sum(r["label"] == 0 for r in subset), int(entry["negative"]))
            for cue in subset[0]["cue_labels"]:
                labels = [r["cue_labels"][cue] for r in subset]
                self.assertEqual(entry[cue], "" if all(v is None for v in labels) else str(labels.count(1)))


class PredictionFormatTests(unittest.TestCase):
    def setUp(self):
        rows = [
            {"id": "web:6", "cue_labels": {"COUNTDOWN TIMER": 0, "NAGGING": None, "LOW STOCK MESSAGE": 1}},
            {"id": "mobile:0", "cue_labels": {"COUNTDOWN TIMER": None, "NAGGING": 0, "LOW STOCK MESSAGE": None}},
        ]
        self.expected = expected_pairs(rows, {"web:6"})
        self.positive = {"id": "web:6", "cue": "LOW STOCK MESSAGE", "score": 0.8, "decision": "detected"}
        self.negative = {"id": "web:6", "cue": "COUNTDOWN TIMER", "score": 0, "decision": "not_detected"}

    def test_complete_predictions_and_explicit_abstention(self):
        validate_predictions(map(json.dumps, [self.negative, self.positive]), self.expected)
        abstained = dict(self.negative, score=None, decision="insufficient_evidence", reason="empty_ocr")
        validate_predictions(map(json.dumps, [self.positive, abstained]), self.expected)

    def test_rejects_missing_repeated_masked_and_wrong_split_keys(self):
        for rows, message in [
            ([self.positive], "missing"),
            ([self.positive, self.positive], "duplicate"),
            ([dict(self.positive, cue="NAGGING")], "unexpected"),
            ([dict(self.negative, id="mobile:0")], "unexpected"),
        ]:
            with self.subTest(message=message, rows=rows), self.assertRaisesRegex(ValueError, message):
                validate_predictions(map(json.dumps, rows), self.expected)

    def test_rejects_invalid_score_decision_and_abstention(self):
        for changes in [{"score": v} for v in (None, -1, 1.1, True, float("nan"), float("inf"), "0.4")] + [
            {"decision": "unknown"},
            {"decision": "insufficient_evidence", "score": None},
            {"decision": "insufficient_evidence", "score": None, "reason": " "},
            {"decision": "insufficient_evidence", "reason": "parser_failed"},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_predictions(map(json.dumps, [dict(self.positive, **changes), self.negative]), self.expected)


if __name__ == "__main__":
    unittest.main()
