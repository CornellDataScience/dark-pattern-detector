# ContextDP screenshot manifest

The manifest has one JSON object per screenshot, keyed by `web:<image_id>` or `mobile:<image_id>`. It covers both `result.json` files at AidUI commit `bb97865abf6321ff2564f064da8b48ac0a82f284`. [Manifest](manifest.jsonl) · [Web annotations](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/web/result.json) · [Mobile annotations](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/mobile/result.json)

The train, validation, and test lists use these screenshot IDs. Their source audit and scoring protocol define which images and cues enter each comparison. [Frozen splits and scoring rules](splits/README.md)

Join the parser records and frozen image and text features to this manifest by screenshot ID for training or scoring. [Screenshot input cache](cache/README.md)

## Reproduce

From the repository root, fetch the pinned files, rebuild the manifest, and compare it with the published copy.

```sh
uv run --locked python scripts/prepare_contextdp_manifest.py --download
uv run --locked python -m unittest discover -s tests -p test_contextdp_manifest.py
git diff --exit-code -- benchmark/contextdp/manifest.jsonl
```

The download uses `curl` and `tar`. For an offline rebuild with the files in `dataset/`, omit `--download`. The command verifies both annotation file hashes, decodes every screenshot, checks its dimensions, and verifies the image hashes for each platform before writing. The published manifest's SHA-256 is `7f88be1188c33a5b2443f8e8f44e364e62082502191eb1d1d9a2c0dea6e10120`.

## Row format

| Field | Meaning |
| --- | --- |
| `id`, `platform`, `image_id` | Shared screenshot key, platform, and original integer ID from that platform's `images` table. |
| `image_path`, `image_sha256` | Platform plus the source `file_name`, relative to `dataset/`, and SHA-256 of the original file bytes. |
| `width`, `height` | Original screenshot dimensions in pixels. |
| `label` | `1` for a screenshot with a positive cue, `0` for an exclusively `NO DP` screenshot. |
| `cue_labels` | A map of all ten positive cue names. `1` means present, `0` means absent on a platform that annotates the cue, and `null` masks a cue outside that platform's category table. Skip masked entries in training and scoring. |
| `reference_boxes` | One entry per source annotation, including `NO DP` regions. Each carries its platform-local `annotation_id`, `category_id`, resolved `cue`, and original `bbox_xywh`. Only positive cues provide localization targets. |

Each box is `[x, y, width, height]` in original-image pixels. The origin is the top-left corner, with x increasing to the right and y down. The opposite corner is `(x + width, y + height)`.

### Development examples

| Screenshot | Dimensions | Annotation ID | Category ID | Cue | Box in pixels |
| --- | --- | ---: | ---: | --- | --- |
| `web:6` | 1700 × 919 | 9 | 0 | ACTIVITY MESSAGE | `[1017, 596, 251, 27]` |
| `web:6` | 1700 × 919 | 10 | 3 | LOW STOCK MESSAGE | `[913, 596, 95, 29]` |
| `mobile:0` | 1080 × 1920 | 0 | 0 | NO DP | `[419, 1349, 156, 146]` |

`web:6` has two positive cues and a masked NAGGING label. On `mobile:0`, all five supported cues are negative and ACTIVITY MESSAGE is masked.

## Coverage

| Platform | Screenshots | Positive screenshots | Negative screenshots | Positive boxes | NO DP boxes | All annotations | Positive screenshot–cue pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Web | 162 | 83 | 79 | 106 | 79 | 185 | 104 |
| Mobile | 339 | 175 | 164 | 197 | 164 | 361 | 197 |
| **Total** | **501** | **258** | **243** | **303** | **243** | **546** | **301** |

All 501 source image IDs and 546 annotation IDs are represented once within their respective platforms. Exclusions total zero. Every screenshot has either positive annotations or exclusively `NO DP` annotations. All boxes fall within the recorded dimensions.

| Source category | Web ID | Web boxes | Mobile ID | Mobile boxes |
| --- | ---: | ---: | ---: | ---: |
| ACTIVITY MESSAGE | 0 | 11 | — | — |
| ATTENTION DISTRACTION | 7 | 4 | 5 | 9 |
| COUNTDOWN TIMER | 1 | 28 | — | — |
| DEFAULT CHOICE | 6 | 12 | 1 | 99 |
| DISGUISED ADS | — | — | 3 | 21 |
| GAMIFICATION | — | — | 4 | 11 |
| HIGH DEMAND MESSAGE | 5 | 6 | — | — |
| LIMITED TIME MESSAGE | 2 | 26 | — | — |
| LOW STOCK MESSAGE | 3 | 19 | — | — |
| NAGGING | — | — | 2 | 57 |
| NO DP | 4 | 79 | 0 | 164 |

### Why AidUI reports 301 positives

Two web screenshots each contain two distinct boxes for the same cue. On `web:90`, annotations 98 and 99 both mark ACTIVITY MESSAGE. On `web:91`, annotations 102 and 104 both mark HIGH DEMAND MESSAGE. These four boxes yield two positive screenshot–cue pairs. Every other positive box contributes one pair. [Web annotations](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/web/result.json)

AidUI's classification code sets one binary entry per cue per screenshot and sums those entries across screenshots. Applying that rule gives the 104 web and 197 mobile positives in Table III of the paper. Counting the original boxes gives 106 web and 197 mobile positives. The 243 `NO DP` boxes each belong to a different screenshot. [AidUI label binarization](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation.py#L60-L70) · [AidUI instance counts](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation.py#L156-L165) · [AidUI paper, Table III](https://arxiv.org/pdf/2303.06782#page=9)
