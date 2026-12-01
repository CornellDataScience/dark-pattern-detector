# Frozen vision-language baseline

On the 99 ContextDP validation screenshots, the frozen Qwen model reached 0.6909 web macro-F1 and 0.4141 mobile macro-F1. It scored all 217 web and 340 mobile screenshot–cue pairs. The published file contains 129 detections, 428 negative decisions, and zero abstentions. [Per-cue scores and decisions](validation/qwen3_vl_2b.jsonl)

| Model | Web macro-F1 | Mobile macro-F1 | Equal-platform mean |
| --- | ---: | ---: | ---: |
| Frozen Qwen3-VL-2B-Instruct | **0.6909** | 0.4141 | **0.5525** |
| Fusion transformer | 0.4680 | 0.4342 | 0.4511 |
| Pooled fusion MLP | 0.5089 | 0.3526 | 0.4308 |
| OCR logistic regression | 0.3986 | 0.4255 | 0.4120 |
| Parser geometry | 0.3167 | **0.4525** | 0.3846 |

On web, Qwen detected all six reference countdowns with three false alarms. On mobile, it detected three of four disguised ads and also flagged 17 negative screenshots for that cue. Each model used this validation split to select its decision thresholds. [Single-input baselines and controls](../baselines/README.md) · [Fusion results](../fusion/README.md)

## Validation by cue

Support gives the number of positive and negative screenshots. Every cue had 100% decision coverage, so these are also the scored counts for AUROC. Each platform's macro-F1 averages five eligible cues. The two web cues marked sparse each have one positive and use the fallback threshold of 0.50.

| Platform | Cue | Positive / negative | TP / FP / FN | Precision | Recall | F1 | AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Web | ACTIVITY MESSAGE | 2 / 29 | 2 / 0 / 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| Web | ATTENTION DISTRACTION (sparse) | 1 / 30 | 0 / 6 / 1 | 0.000 | 0.000 | 0.000 | 0.500 |
| Web | COUNTDOWN TIMER | 6 / 25 | 6 / 3 / 0 | 0.667 | 1.000 | 0.800 | 0.977 |
| Web | DEFAULT CHOICE | 2 / 29 | 1 / 0 / 1 | 1.000 | 0.500 | 0.667 | 0.948 |
| Web | HIGH DEMAND MESSAGE (sparse) | 1 / 30 | 1 / 12 / 0 | 0.077 | 1.000 | 0.143 | 1.000 |
| Web | LIMITED TIME MESSAGE | 5 / 26 | 5 / 12 / 0 | 0.294 | 1.000 | 0.455 | 0.958 |
| Web | LOW STOCK MESSAGE | 4 / 27 | 4 / 7 / 0 | 0.364 | 1.000 | 0.533 | 0.880 |
| Mobile | ATTENTION DISTRACTION | 2 / 66 | 2 / 11 / 0 | 0.154 | 1.000 | 0.267 | 0.871 |
| Mobile | DEFAULT CHOICE | 20 / 48 | 12 / 7 / 8 | 0.632 | 0.600 | 0.615 | 0.796 |
| Mobile | DISGUISED ADS | 4 / 64 | 3 / 17 / 1 | 0.150 | 0.750 | 0.250 | 0.734 |
| Mobile | GAMIFICATION | 2 / 66 | 1 / 2 / 1 | 0.333 | 0.500 | 0.400 | 0.977 |
| Mobile | NAGGING | 11 / 57 | 7 / 8 / 4 | 0.467 | 0.636 | 0.538 | 0.843 |

## Model inputs and scoring

Qwen3-VL-2B-Instruct receives the full RGB screenshot and the raw EasyOCR text used by OCR logistic regression. The loader checks the image digest and dimensions and uses the parser record for that image. It joins the OCR regions in extraction order, strips surrounding whitespace, and retains the entire string. A successful parse with empty OCR still supplies the image. A missing or stale parse, failed parse, or invalid image yields an abstention for every supported cue. [Input cache](../cache/README.md#inputs-for-model-training)

Each supported cue gets an independent question. The model sees the image, the platform's cue names, the OCR, and the definition of the cue being queried. The definitions describe visible interface features. The pinned chat template ends at the start of the assistant's answer. The processor resizes the uncropped screenshot with bicubic interpolation on a 32-pixel grid and a pixel budget of 65,536 to 524,288. It rescales RGB values to [0, 1] and normalizes each channel with mean and standard deviation 0.5. [Exact prompt, cue definitions and model revision](recipe.json) · [Checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) · [AidUI cue taxonomy](https://arxiv.org/pdf/2303.06782)

One forward pass gives the next-token logits for `Yes` (9454), `No` (2753), and `Unknown` (13790). If `Unknown` has the highest logit, including a tie, the model records `insufficient_evidence` with a null score and reason `model_unknown`. Otherwise the score is the float32 softmax probability of `Yes` over the two logits for `Yes` and `No`. A failed forward pass or nonfinite answer logit also yields a reasoned abstention for that cue. Inference uses bfloat16 weights, scaled dot-product attention, and one question at a time. [Inference and scoring code](../../../scripts/run_contextdp_vlm.py)

The checkpoint and prompt were fixed before the validation run. Only decision thresholds were fitted. Each eligible platform–cue pair uses the validation F1 maximum on the shared 0.05 grid, including abstentions in the error counts. Sparse cues use 0.50. Named-split inference applies the published thresholds and checks their recipe and calibration split hashes. [Thresholds](thresholds.json) · [Scoring protocol](../splits/README.md#thresholds-and-model-selection)

## Reproduce

From the repository root, prepare the ContextDP images and the parser cache. The VLM reads the `parses/` records. The first inference run downloads the pinned weights and processor files into the Hugging Face cache, totaling 4.27 GB. The `vlm` extra installs torchvision for the processor. [Dataset and parser setup](../cache/README.md#rebuild)

The run used an Apple M5 Pro with a 16-core GPU and 48 GB of unified memory, macOS 27.2.1, Python 3.11.15, PyTorch 2.15.0, torchvision 0.29.2, Transformers 5.23.0, and four CPU threads. All 99 image and parse hashes matched the published cache ledger. With the model cached, validation and threshold selection took 161 seconds. A fresh offline process took 173 seconds to score validation with the frozen thresholds, peaked at 5.29 GiB of process memory as reported by macOS, and reproduced the prediction file byte for byte. [Per-image input hashes](../cache/coverage.csv)

To reproduce the published decisions on the recorded MPS backend, run

```sh
uv run --locked --extra vlm python -m scripts.run_contextdp_vlm --predict-split validation --device mps
uv run --locked python -m scripts.validate_contextdp_predictions dataset/contextdp-vlm/validation/qwen3_vl_2b.jsonl --split validation
diff -u benchmark/contextdp/vlm/validation/qwen3_vl_2b.jsonl dataset/contextdp-vlm/validation/qwen3_vl_2b.jsonl
```

`--predict-split` accepts `train`, `validation`, and `test`. The runner also accepts `--device cpu` and `--device cuda`. Once the checkpoint is cached, set `HF_HUB_OFFLINE=1` to run offline. To repeat threshold selection using the validation split, run

```sh
uv run --locked --extra vlm python -m scripts.run_contextdp_vlm --calibrate --device mps
diff -u benchmark/contextdp/vlm/thresholds.json dataset/contextdp-vlm/thresholds.json
```
