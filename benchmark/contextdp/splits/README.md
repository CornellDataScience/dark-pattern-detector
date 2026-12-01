# ContextDP splits and scoring protocol

Use these partitions for all screenshot experiments. Each line is an original `web:<image_id>` or `mobile:<image_id>`. The split covers all 501 entries in the two pinned AidUI image tables, with zero exclusions. [Train IDs](train.txt) · [Validation IDs](validation.txt) · [Test IDs](test.txt) · [SHA-256 checksums](SHA256SUMS)

| Platform | Partition | Source identity | Images | Positive | Negative |
| --- | --- | --- | ---: | ---: | ---: |
| Web | Train | Verified | 96 | 49 | 47 |
| Web | Validation | Verified | 31 | 15 | 16 |
| Web | Test | Verified | 33 | 17 | 16 |
| Web | Test | Unverified | 2 | 2 | 0 |
| Mobile | Train | Verified | 203 | 106 | 97 |
| Mobile | Validation | Verified | 68 | 34 | 34 |
| Mobile | Test | Verified | 66 | 33 | 33 |
| Mobile | Test | Unverified | 2 | 2 | 0 |

The per-cue table uses the same rows as above. Each cell counts positive screenshots for one cue. Zero means the platform annotates that cue and the subset has no positives. A blank masks a cue outside the platform's category table. A screenshot can contribute to several columns. [Class and cue counts](counts.csv) · [Annotation mappings](../README.md#coverage)

## Source and duplicate audit

The source ledger records the grouping key and the evidence for every screenshot. On web, 155 filenames identify a host. Store and country subdomains use the same site key as their parent. For five more screenshots we identified the site from the pictured storefront or a published copy of the image. For example, Core dna attributes the train case on `web:92` to BeautyEncounter and the corduroy shorts on `web:99` to American Apparel. The two unbranded crops, `web:160` and `web:161`, have unknown merchants. The other 160 web images cover 142 identified sites. [Source ledger](sources.csv) · [Core dna screenshot examples](https://www.coredna.com/blogs/how-to-create-urgency-in-ecommerce)

For mobile, all 232 numeric filenames, including names with an export suffix, matched the original Rico JPEG **byte for byte**. The ledger's `rico_ui` reference gives the UI number in Rico's package table. To audit an entry, fetch `combined/<UI number>.jpg` from the same versioned bucket as the table and compare its SHA-256 with the manifest. For example, `mobile:0` matches Rico UI 1944 from `com.kmart.android`. The SHA-256 of `ui_details.csv` was `0b80662bf5e06a480dcf382f64510a93107e5018ec56453ccff082ae4e4f4bc6`. [Rico metadata](https://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1/ui_details.csv) · [Rico UI 1944](https://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1/combined/1944.jpg)

The remaining 107 mobile filenames identify a recording by category and app number. We matched those pairs to the app titles in Di Geronimo et al.'s classification workbook. For these recordings, verified identity refers to a study app. Generic app titles limit package-level matching across collections. Simple Radio appears in both collections and shares the package key `android:com.streema.simpleradio`. Two recordings credit the same JPEG to different apps (`mobile:256` and `mobile:272`). Their ledger entries preserve both credits, and both recording groups stay together. In total, 337 mobile images have verified identities across 144 apps. The two disputed frames retain the `conflicting_recording` designation. [Study workbook and recording metadata](https://zenodo.org/records/3601501) · [AidUI collection methods, §IV-A](https://arxiv.org/pdf/2303.06782#page=7)

We compared every pair of screenshots, including cross-platform pairs. Candidates had a 64-bit perceptual hash distance of at most 8 **or** a mean absolute RGB difference of at most 6 on a 0–255 scale. For the hash, resize grayscale to 32 × 32 with Lanczos, take the top-left 8 × 8 coefficients of an unnormalized type-II 2D DCT, and compare each coefficient with their median using strict greater-than. For the RGB comparison, resize to 32 × 32 with box resampling. Visual review of 67 candidates found two byte-identical pairs and 44 near matches. Near matches include repeated pages, dialogs, or full-screen system or advertising forms with small changes to the selection, text, or branding. The ledger records all decisions, including the 21 similar-looking pairs judged distinct. This screen can miss heavily cropped or restyled copies. [Duplicate review](duplicate_review.csv)

The split builder joins shared sources and accepted exact or near-duplicate pairs transitively. The tests check every image digest against the exact-pair ledger. We reserved `web:3`, `web:4`, `web:6`, `web:7`, `web:11`, `web:12`, `web:13`, `web:14`, and `mobile:0` and their entire components for training. This includes all six Shapermint screenshots and all three Kmart screenshots. The parser development examples are `web:6` and `mobile:0`. Components with unknown or conflicting identities go to test. The builder assigns the other components to target 60/20/20 across verified positives, negatives, and individual cues on each platform. It tries 128 group orders with seed 42 and retains the smallest summed squared relative deviation from those targets, measured in integer millionths. [Split builder](../../../scripts/prepare_contextdp_splits.py)

## Prediction file

Write one JSON Lines file per model, checkpoint and partition. Include exactly one row per ID and platform-supported cue, including sparse cues and failed inputs. Validation requires 557 rows across 99 screenshots. For a vector output, use the ten cue columns in the order of the counts file and mask unsupported entries. The `score` is a finite number from 0 to 1, increasing with evidence for the cue. The following rows illustrate the format with example scores.

```jsonl
{"id":"web:0","cue":"ACTIVITY MESSAGE","score":0.83,"decision":"detected"}
{"id":"web:0","cue":"COUNTDOWN TIMER","score":0.12,"decision":"not_detected"}
{"id":"mobile:15","cue":"NAGGING","score":null,"decision":"insufficient_evidence","reason":"empty_ocr"}
```

Run the coverage and format check from the repository root.

```sh
uv run --locked python -m scripts.validate_contextdp_predictions predictions.jsonl --split validation
```

**Missing inputs.** Majority requires the platform. Dimensions and image-only methods require a decoded image. A failed parse makes a parser-dependent model abstain. After a successful parse, an OCR-only method abstains on empty OCR and a geometry-only method abstains on zero boxes. Fusion and the vision-language model can use the image with an empty element list or empty OCR. An ablation needs at least one usable retained modality. For a missing required input, failed inference, or explicit model abstention, write `insufficient_evidence` with a null score and a nonempty reason for each affected cue. Source names, filenames, labels, and reference boxes stay out of model inputs.

**Screenshot decision.** Report `detected` if any supported cue reaches its threshold, retaining any abstentions for other cues. If none reaches threshold and any supported cue abstained, report `insufficient_evidence`. If every supported cue scored below threshold, report `no_detected_cue`. A detected countdown describes a visible timer. Establishing that it resets or misrepresents a deadline requires observations over time.

## Thresholds and model selection

1. **Eligibility.** Score web and mobile separately on identified sources. A supported cue needs at least two positive and two negative verified screenshots in each of training, validation, and the partition being scored to enter that platform's macro-F1. The rule uses reference support alone. Publish support and raw outcomes for every supported cue. Flag below-cutoff categories as sparse. Their per-cue scores are descriptive when both reference classes occur. Web ATTENTION DISTRACTION and HIGH DEMAND MESSAGE fall below the cutoff. The other five web cues and all five mobile cues qualify on validation and test.
2. **Abstentions and coverage.** Use every eligible screenshot–cue pair when computing F1. An abstained positive counts as a false negative and an abstained negative as a false positive. Report precision, recall and F1 from those counts, using zero for an undefined precision or recall denominator. For AUROC, use the available numeric scores when both classes are present and report the scored positive and negative counts. Report decision coverage as scored pairs divided by all supported pairs, by platform and cue. Report test IDs with source basis `unknown` or `conflicting_recording` as a separate duplicate-grouped diagnostic on each platform, with their own support and coverage.
3. **Thresholds.** Fit model parameters on train. For each model and eligible platform–cue pair, choose the threshold with maximum validation F1 among 0.05, 0.10, …, 0.95. A score equal to the threshold is positive. Break ties by distance to 0.50, then by choosing the higher threshold. Use 0.50 for sparse validation cues or a cue with no numeric validation scores. Freeze all thresholds and checkpoints before scoring test.
4. **Selection.** The primary metric for each platform is the unweighted mean of its scoreable cue F1s. Give the two validation platform means equal weight when selecting a checkpoint, the fusion architecture for ablations, and the release detector. Compare unrounded results. Break ties by higher mean platform decision coverage, then take the first tied model in this order — OCR logistic regression, linear CLIP, geometry classifier, pooled fusion MLP, fusion transformer, frozen vision-language model. Within a training run, take the earliest tied checkpoint. Majority and dimensions-only are diagnostic controls. Ablations measure the effect of removing each modality from the selected fusion model.

## Rebuild and verify

From the repository root, fetch the two pinned annotation files. If the manifest dataset is already present, start at the `uv run` command. The builder verifies both annotation hashes and resolves the category table for each platform. The committed review ledgers supply the grouping evidence.

```sh
revision=bb97865abf6321ff2564f064da8b48ac0a82f284
for platform in web mobile; do
  mkdir -p "dataset/$platform"
  curl -fsSL --retry 2 -o "dataset/$platform/result.json" \
    "https://raw.githubusercontent.com/SageSELab/AidUI/$revision/evaluation/evaluation_dataset/$platform/result.json"
done
uv run --locked python -m scripts.prepare_contextdp_splits
(cd benchmark/contextdp/splits && shasum -a 256 -c SHA256SUMS)
uv run --locked python -m unittest discover -s tests -p 'test_contextdp*.py'
git diff --exit-code -- benchmark/contextdp
```
