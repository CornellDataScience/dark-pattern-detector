import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts.prepare_contextdp_manifest import MANIFEST, platform_rows


ROOT = Path(__file__).resolve().parents[1]


class ContextDPManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lines = (ROOT / MANIFEST).read_text(encoding="utf-8").splitlines()
        cls.published = [json.loads(line) for line in lines]

    def test_builder_uses_local_categories_and_keeps_each_box(self):
        cues = ["ACTIVITY MESSAGE", "DEFAULT CHOICE", "NAGGING"]
        records = {}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for platform, names, category_ids in (
                ("web", ["ACTIVITY MESSAGE", "DEFAULT CHOICE", "NO DP"], [0, 0, 1]),
                ("mobile", ["NO DP", "DEFAULT CHOICE", "NAGGING"], [0]),
            ):
                path = root / platform / "images/example.png"
                path.parent.mkdir(parents=True)
                Image.new("RGB", (12, 8)).save(path)
                source = {
                    "images": [{"id": 17, "file_name": "images/example.png", "width": 12, "height": 8}],
                    "categories": [{"id": i, "name": name} for i, name in enumerate(names)],
                    "annotations": [{"id": i, "image_id": 17, "category_id": cat, "bbox": [i, 1, 3, 2]}
                                    for i, cat in enumerate(category_ids)],
                }
                row, = platform_rows(root, platform, source, cues)
                self.assertEqual(row["id"], f"{platform}:17")
                self.assertEqual(row["image_path"], f"{platform}/images/example.png")
                self.assertEqual(row["image_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                records[platform] = row

        web, mobile = records["web"], records["mobile"]
        self.assertEqual(web["label"], 1)
        self.assertEqual(web["cue_labels"], {"ACTIVITY MESSAGE": 1, "DEFAULT CHOICE": 1, "NAGGING": None})
        self.assertEqual([(a["annotation_id"], a["cue"], a["bbox_xywh"]) for a in web["reference_boxes"]],
                         [(0, "ACTIVITY MESSAGE", [0, 1, 3, 2]), (1, "ACTIVITY MESSAGE", [1, 1, 3, 2]),
                          (2, "DEFAULT CHOICE", [2, 1, 3, 2])])
        self.assertEqual(mobile["label"], 0)
        self.assertEqual(mobile["cue_labels"], {"ACTIVITY MESSAGE": None, "DEFAULT CHOICE": 0, "NAGGING": 0})
        self.assertEqual(mobile["reference_boxes"], [
            {"annotation_id": 0, "category_id": 0, "cue": "NO DP", "bbox_xywh": [0, 1, 3, 2]},
        ])

    def test_published_manifest_accounts_for_every_pinned_id(self):
        self.assertEqual(len(self.published), 501)
        for platform, images, annotations, positive_images, positive_boxes, positive_pairs in (
            ("web", 162, 185, 83, 106, 104),
            ("mobile", 339, 361, 175, 197, 197),
        ):
            subset = [r for r in self.published if r["platform"] == platform]
            self.assertCountEqual([r["id"] for r in subset], [f"{platform}:{i}" for i in range(images)])
            boxes = [box for r in subset for box in r["reference_boxes"]]
            self.assertCountEqual([box["annotation_id"] for box in boxes], range(annotations))
            self.assertEqual(sum(r["label"] for r in subset), positive_images)
            self.assertEqual(sum(box["cue"] != "NO DP" for box in boxes), positive_boxes)
            self.assertEqual(sum(v == 1 for r in subset for v in r["cue_labels"].values()), positive_pairs)
            for row in subset:
                self.assertEqual(row["id"], f"{platform}:{row['image_id']}")
                for box in row["reference_boxes"]:
                    x, y, w, h = box["bbox_xywh"]
                    self.assertTrue(0 <= x < x + w <= row["width"], row["id"])
                    self.assertTrue(0 <= y < y + h <= row["height"], row["id"])

    def test_published_manifest_joins_every_downloaded_image_and_annotation(self):
        for platform in ("web", "mobile"):
            path = ROOT / "dataset" / platform / "result.json"
            if not path.is_file():
                self.skipTest("Fetch the pinned result.json files with --download for the full source audit")
            source = json.loads(path.read_bytes())
            categories = {c["id"]: c["name"] for c in source["categories"]}
            rows = [r for r in self.published if r["platform"] == platform]
            self.assertCountEqual(
                [(r["image_id"], r["image_path"], r["width"], r["height"]) for r in rows],
                [(i["id"], f"{platform}/{i['file_name']}", i["width"], i["height"]) for i in source["images"]],
            )
            self.assertCountEqual(
                [(r["image_id"], b["annotation_id"], b["category_id"], b["cue"], tuple(b["bbox_xywh"]))
                 for r in rows for b in r["reference_boxes"]],
                [(a["image_id"], a["id"], a["category_id"], categories[a["category_id"]], tuple(a["bbox"]))
                 for a in source["annotations"]],
            )
            supported = set(categories.values()) - {"NO DP"}
            for row in rows:
                labels = row["cue_labels"]
                positives = {b["cue"] for b in row["reference_boxes"]} - {"NO DP"}
                self.assertEqual({cue for cue, value in labels.items() if value is not None}, supported)
                self.assertEqual({cue for cue, value in labels.items() if value == 1}, positives)
                self.assertEqual(row["label"], int(bool(positives)))


if __name__ == "__main__":
    unittest.main()
