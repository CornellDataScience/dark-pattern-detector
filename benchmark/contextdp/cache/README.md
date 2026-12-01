# ContextDP screenshot input cache

Each screenshot has a parser JSON record and a NumPy feature file. Their keys come from the `images` tables in the pinned web and mobile `result.json` files. The extractor opens each table's `file_name` and passes RGB pixels to OmniParser and CLIP. MiniLM receives the text of each merged parser element. Labels and reference boxes live in the separate [supervision manifest](../README.md).

## Coverage

| Platform | Upstream IDs | Successful | Empty | Failed | Raw OCR regions | OCR-derived elements | Generated captions | CLIP vectors | MiniLM vectors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Web | 162 | 162 | 0 | 0 | 7,013 | 6,091 | 2,020 | 162 | 8,111 |
| Mobile | 339 | 339 | 0 | 0 | 6,265 | 5,595 | 4,471 | 339 | 10,066 |
| **Total** | **501** | **501** | **0** | **0** | **13,278** | **11,686** | **6,491** | **501** | **18,177** |

Every screenshot yielded some nonblank OCR text. We interrupted the full parser after 406 completed screenshots. Restarting reused all 406 byte for byte and processed the remaining 95. A subsequent full run reused all 501 parses and feature files and reproduced the coverage ledger byte for byte. The audit verified both platforms' pinned image digests. The ledger records the input, parse, and feature SHA-256 for each screenshot. [Per-screenshot coverage](coverage.csv)

## Rebuild

Run from the repository root. Use the isolated Python 3.12 environment and both OmniParser weight directories for parsing. Data retrieval, encoding, and audit use the locked Python 3.11 project environment. [Parser installation and weight downloads](../../../reports/omniparser_progress.md#reproduce-from-the-repository-root)

```sh
uv sync --locked
uv run --locked python scripts/prepare_contextdp_manifest.py --download
dataset/.venv-omniparser/bin/python -m scripts.cache_contextdp parse
uv run --locked python -m scripts.cache_contextdp encode
uv run --locked python -m scripts.cache_contextdp audit
```

The first run fetches the pinned Florence processor and model code, EasyOCR weights, and CLIP and MiniLM checkpoints as needed. The parser checks the upstream source revision and the SHA-256 of the detector, caption model, caption configuration, and OCR weights. This run used an Apple M5 Pro with 48 GiB of memory. EasyOCR and Florence used MPS, and YOLO, CLIP, and MiniLM ran on CPU. [Parser pins and weight hashes](../../../parse_ui.py) · [CLIP revision](../../../fusion_model.py) · [MiniLM revision](../../../ui_encoder.py)

Rerun the same commands after an interruption. Each stage installs one complete file per ID with an atomic rename. Parsing reuses successful and empty records for the same image bytes, dimensions, parser recipe, and backend. It retries failures and retains the previous failure reason. Encoding checks each file against the image hash, the exact parser JSON hash, both encoder revisions, and the expected finite float32 arrays. A change to a parser record invalidates its dependent features.

The audit writes `dataset/contextdp-cache/coverage.csv` after checking the pinned image digests, the exact set of upstream IDs, cache metadata, element geometry and provenance, and feature shapes. It exits with an error for missing, stale, or unexpected outputs. Different compute backends can change OCR, captions, and floating-point values.

## Inputs for model training

| Local file under `dataset/contextdp-cache/` | Contents |
| --- | --- |
| `parses/<platform>/<image_id>.json` | Original ID, image SHA-256, `size` as width and height, parser recipe and device, parse status and reason, raw `ocr` regions, and ordered merged `elements`. |
| `features/<platform>/<image_id>.npz` | `clip` has shape `(512,)`. `minilm` has shape `(N, 384)`, with one row for each merged element in order. Both arrays contain frozen float32 features before trainable projections. `metadata` is a JSON string recording the ID, input digests, and encoder revisions. Load with `numpy.load(path, allow_pickle=False)`. |

Use `ocr[*].text` for the OCR-only baseline. The raw list keeps EasyOCR regions with positive area after clipping to the screenshot. Their original wording and individual boxes remain available when OmniParser combines several words in a detector box. In `elements`, `box_ocr_content_ocr` is OCR text in an OCR box, `box_yolo_content_ocr` is OCR text assigned to a detector box, and `box_yolo_content_yolo` is a Florence caption. All boxes use normalized top-left and bottom-right corners. Multiply by `[width, height, width, height]` to recover original-image coordinates.

EasyOCR uses a text threshold of 0.8 and recognition batches of 16. OmniParser uses detector confidence 0.05, detector NMS IoU 0.1, and overlap filtering at 0.7. Florence captions groups of up to 32 icons with the upstream GPU preprocessing on all backends, using 64 × 64 crops and greedy decoding up to 20 new tokens. CLIP batches up to eight screenshots with its checkpoint's 224 × 224 center crop. MiniLM batches up to 128 element texts with a 256-wordpiece limit, attention-masked mean pooling, and L2 normalization.

An `ok` parse has at least one merged region. An `empty` parse records `no_regions` and has a valid `(0, 384)` text array. A `failed` parse records its exception and can still supply CLIP for a decodable image. Its MiniLM row count is blank in the ledger. Downstream models use the status and raw OCR availability to apply the [missing-input rules](../splits/README.md#prediction-file).

## Development image checks

The audit draws zero-based element indices on the original images at `review/web/6.png` and `review/mobile/0.png`. Cyan marks OCR-derived text and orange marks generated captions. The following boxes were checked against the original pixels. Coordinates are rounded only for display.

| Screenshot | Element | Original-pixel box (x1, y1, x2, y2) | What the box covers |
| --- | ---: | --- | --- |
| `web:6`, 1700 × 919 | 5 | `[921, 605, 1003, 619]` | The “Limited stock!” wording. EasyOCR reads `Limited stockl`. |
| `web:6` | 12 | `[1119, 435, 1370, 504]` | The blue “ADD TO CART” button. Its detector box carries OCR text `ADD T CART`. |
| `web:6` | 40 | `[348, 650, 398, 700]` | A sunglasses thumbnail. Florence describes it as “sunglasses or goggles.” |
| `mobile:0`, 1080 × 1920 | 2 | `[349, 99, 735, 161]` | The “Available Filters” heading. OCR matches the displayed text. |
| `mobile:0` | 13 | `[633, 1647, 1028, 1743]` | The red results button. OCR captures “SHOW” and misses the clipped second line. |
| `mobile:0` | 26 | `[215, 1832, 258, 1882]` | The Android back triangle. The box is aligned, but Florence calls it “Play or Start”. |

A fresh extraction of just these two screenshots produced byte-identical parser JSON and identical CLIP vectors. Compared with the benchmark batches, the largest absolute differences in MiniLM values were `2.17e-7` on web and `1.38e-7` on mobile (rounded up). Both checks met an absolute tolerance of `1e-5`.
