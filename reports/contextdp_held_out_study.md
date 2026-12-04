# Detecting and localizing dark-pattern cues in ContextDP screenshots

On held-out websites, the frozen Qwen3-VL detector scored **0.5268 macro-F1**, the highest of eleven methods. On held-out mobile apps, OCR logistic regression led at **0.4209** and Qwen scored **0.2035**. Adding a CLIP screenshot vector to the fusion transformer reduced macro-F1 on both platforms. Locating the evidence was harder than recognizing the cue. Qwen detected 16 of 20 annotated web cues, yet its highest-ranked region met the overlap criterion for **0 of 20**. On mobile the corresponding counts were **18 of 39** detected and **5 of 39** localized. [Classification results](../benchmark/contextdp/study/test/platforms.csv) · [Localization results](../benchmark/contextdp/study/test/localization.csv)

## Study design

The benchmark pairs each screenshot with a binary label for every cue its platform annotates and a reference box for each positive annotation. Known sites, apps, and reviewed duplicates stayed together across splits. The 299 training and 99 validation screenshots supplied model fitting, checkpoint selection, decision thresholds, and localization development. All eleven methods then ran on the same 103 test IDs. The primary comparison uses **33 web screenshots from 31 identified sites** and **66 mobile screenshots from 32 identified apps**. Four other test IDs have unresolved sources. [Manifest](../benchmark/contextdp/README.md) · [Split and source audit](../benchmark/contextdp/splits/README.md)

The single-input models use raw OCR text, a frozen CLIP screenshot vector, or parser geometry. The two fusion heads combine CLIP with a sequence of UI elements, each represented by MiniLM text and normalized box coordinates. Each ablation retrains the validation-selected transformer with one input removed. Qwen reads the uncropped screenshot and its OCR. Validation selected Qwen for release by equal-platform mean macro-F1 (0.5525). Its cue-specific ranker uses parser elements and layout proposals. The models, thresholds, proposal recipe and ranker weights were fixed before test inference. [Baselines](../benchmark/contextdp/baselines/README.md) · [Fusion](../benchmark/contextdp/fusion/README.md) · [Ablations](../benchmark/contextdp/classification/README.md) · [Qwen](../benchmark/contextdp/vlm/README.md) · [Release ranker](../benchmark/contextdp/localization/README.md)

## Classification on identified sources

Macro-F1 gives each eligible cue equal weight. Eligibility requires at least two positives and two negatives in **each** of train, validation and the evaluated partition. Five cues qualified on each platform. All methods returned decisions for **231/231 web** and **330/330 mobile** supported pairs, including sparse cues. The scorer counts an abstained positive as a false negative and an abstained negative as a false positive. AUROC uses numeric scores when both scored classes occur. [All per-cue precision, recall, F1, AUROC, support, confusion counts and coverage](../benchmark/contextdp/study/test/per_cue.csv)

| Method | Web macro-F1 (33 images) | Mobile macro-F1 (66 images) | Equal-platform mean |
| --- | ---: | ---: | ---: |
| OCR logistic regression | 0.3644 | **0.4209** | **0.3927** |
| Linear CLIP | 0.4022 | 0.2868 | 0.3445 |
| Parser geometry | 0.1908 | 0.2469 | 0.2189 |
| Majority control | 0.0000 | 0.0000 | 0.0000 |
| Dimensions control | 0.3326 | 0.1473 | 0.2400 |
| Pooled fusion MLP | 0.3587 | 0.3828 | 0.3707 |
| Full fusion transformer | 0.2938 | 0.3502 | 0.3220 |
| Transformer without image | 0.3334 | 0.4034 | 0.3684 |
| Transformer without text | 0.3721 | 0.3432 | 0.3577 |
| Transformer without geometry | 0.2938 | 0.3586 | 0.3262 |
| Frozen Qwen3-VL-2B | **0.5268** | 0.2035 | 0.3651 |

On the 33 web images, the pooled MLP and full transformer trailed Qwen by **0.1681** and **0.2329** macro-F1 respectively. Both also trailed CLIP, the strongest web single-input model, by 0.0435 and 0.1084. On the 66 mobile images, the MLP and transformer trailed OCR by **0.0381** and **0.0707**. OCR also had the highest equal-platform test mean. [Platform scores](../benchmark/contextdp/study/test/platforms.csv)

### Which inputs helped the transformer?

Differences below are the ablated model minus the full transformer, computed before rounding. The comparisons use the same 33 web and 66 mobile screenshots. Each fit used the same training budget and selected its own epoch and thresholds on validation. The differences describe these fitted systems. [Frozen ablation settings](../benchmark/contextdp/classification/README.md#frozen-ablations)

| Input removed | Web Δ macro-F1 | Mobile Δ macro-F1 | Largest changes worth tracing |
| --- | ---: | ---: | --- |
| CLIP screenshot vector | +0.0396 | +0.0533 | Web countdown F1 rose from 0.1333 to 0.4545 (6 positives), while default choice fell from 0.8000 to 0.5000 (2). Mobile default choice rose from 0.7179 to 0.8718 (20). |
| MiniLM text, including captions | +0.0783 | −0.0070 | Web countdown rose from 0.1333 to 0.4000 (6). Mobile nagging fell from 0.4615 to 0.4211 (11). |
| Box coordinates | −0.00001 | +0.0084 | The web average barely moved. Limited-time messages fell from 0.2857 to 0.1818 (5), while low stock rose from 0.2500 to 0.3333 (4). |

### Release detector by cue

Qwen found five of six web countdowns and all four low-stock messages. On mobile it flagged 29 screenshots for disguised ads, of which three matched the reference. It missed 13 of 20 default choices. These errors explain why strong web recognition did not carry over to mobile. [Per-cue results for all eleven methods](../benchmark/contextdp/study/test/per_cue.csv)

| Platform | Cue | Positive / negative | TP / FP / FN | Precision | Recall | F1 | AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Web | Activity message | 2 / 31 | 2 / 2 / 0 | 0.500 | 1.000 | 0.667 | 1.000 |
| Web | Attention distraction (sparse) | 1 / 32 | 1 / 6 / 0 | 0.143 | 1.000 | 0.250 | 0.922 |
| Web | Countdown timer | 6 / 27 | 5 / 2 / 1 | 0.714 | 0.833 | 0.769 | 0.969 |
| Web | Default choice | 2 / 31 | 0 / 4 / 2 | 0.000 | 0.000 | 0.000 | 0.774 |
| Web | High demand message (sparse) | 0 / 33 | 0 / 4 / 0 | 0.000 | 0.000 | 0.000 | — |
| Web | Limited time message | 5 / 28 | 4 / 8 / 1 | 0.333 | 0.800 | 0.471 | 0.893 |
| Web | Low stock message | 4 / 29 | 4 / 3 / 0 | 0.571 | 1.000 | 0.727 | 0.957 |
| Mobile | Attention distraction | 2 / 64 | 0 / 10 / 2 | 0.000 | 0.000 | 0.000 | 0.262 |
| Mobile | Default choice | 20 / 46 | 7 / 10 / 13 | 0.412 | 0.350 | 0.378 | 0.646 |
| Mobile | Disguised ads | 4 / 62 | 3 / 26 / 1 | 0.103 | 0.750 | 0.182 | 0.665 |
| Mobile | Gamification | 2 / 64 | 0 / 2 / 2 | 0.000 | 0.000 | 0.000 | 0.930 |
| Mobile | Nagging | 11 / 55 | 8 / 16 / 3 | 0.333 | 0.727 | 0.457 | 0.796 |

Support equals scored support for every row. Both sparse web cues had one validation positive. Their descriptive outcomes use the frozen 0.50 threshold and are excluded from macro-F1. High demand had zero primary test positives, so AUROC is undefined and the count-based scorer returns zero recall and F1. [Eligibility and threshold rules](../benchmark/contextdp/splits/README.md#thresholds-and-model-selection)

## Web screenshot width

Every verified 2,400-pixel-wide screenshot contained a positive cue in training (32/32), validation (7/7), and test (10/10). At other test widths, 7 of 23 were positive. Width alone therefore identified ten positive screens without inspecting their content. To compare the two groups despite small or absent cue counts, the table pools decisions over the same five eligible web cues and reports micro-F1. Each entry gives TP / FP / FN followed by micro-F1. [Width results for all models, with support and coverage](../benchmark/contextdp/study/test/web_width.csv)

| Method | 2,400 px · 10 images · 12 positive / 38 negative pairs | Other widths · 23 images · 7 positive / 108 negative pairs |
| --- | ---: | ---: |
| Dimensions only | 6 / 13 / 6 · 0.387 | 5 / 12 / 2 · 0.417 |
| OCR | 11 / 22 / 1 · 0.489 | 7 / 71 / 0 · 0.165 |
| CLIP | 3 / 3 / 9 · 0.333 | 3 / 6 / 4 · 0.375 |
| Pooled MLP | 6 / 10 / 6 · 0.429 | 4 / 21 / 3 · 0.250 |
| Full transformer | 6 / 14 / 6 · 0.375 | 4 / 36 / 3 · 0.170 |
| Qwen | 8 / 7 / 4 · 0.593 | 7 / 12 / 0 · 0.538 |

The dimensions-only tree exceeded the full transformer's overall web macro-F1 by 0.0388. It flagged all ten wide screens for at least one cue. At other widths it flagged six of seven positive screens and nine of sixteen negative screens. Qwen recovered all seven eligible positive pairs at other widths, with twelve false cue flags. The 2,400-pixel group contains no negative screenshots, so it cannot estimate how often a model would flag an equally wide, cue-free screen. The groups also differ in cue mix, which limits attribution of performance differences to width. [Screenshot-level decisions](../benchmark/contextdp/study/test/screenshots.csv)

## Localization and error analysis

A hit requires the top region for the predicted cue to overlap any reference box for that cue at intersection over union (IoU) ≥ 0.50. The denominator is every annotated positive screenshot–cue pair, including sparse positives, missed detections, abstentions and detections without a region. The proposal ceiling counts pairs for which any native or layout-derived parser box meets the same criterion, even when the classifier missed the cue. [Localization scorer](../scripts/contextdp_regions.py) · [Results](../benchmark/contextdp/study/test/localization.csv)

| Source group | Images | Positive pairs | Detected | With a region | Top-region hits / positives | Proposal ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified web | 33 | 20 | 16 | 4 | 0/20 (0.0%) | 16/20 (80.0%) |
| Verified mobile | 66 | 39 | 18 | 12 | 5/39 (12.8%) | 32/39 (82.1%) |
| Unverified web | 2 | 2 | 2 | 0 | 0/2 | 2/2 |
| Unverified mobile | 2 | 2 | 2 | 0 | 0/2 | 2/2 |

On web, 12 detected positives had no returned region. Eleven of those had an available proposal meeting the IoU criterion. All four returned top regions fell below it. On mobile, the classifier missed 21 positives, including 19 with a qualifying proposal. The remaining mobile localization misses comprised six detections without a region and seven with an incorrect top region. [Per-image scores, decisions, ranked regions and reference boxes](../benchmark/contextdp/study/test/joined.jsonl)

### Traces from the original screenshots

Coordinates below are original-pixel corners `[x1, y1, x2, y2]`, rounded for display. The IDs resolve to source filenames and annotation IDs in the manifest. [Source manifest](../benchmark/contextdp/manifest.jsonl) · [Ranked evidence](../benchmark/contextdp/localization/test/regions.jsonl)

- **Correct mobile default choice, `mobile:304`.** An orange switch enables email notifications. Qwen scored 0.986. The ranker's `row:29` joined the OCR wording “Turn on all email notifications” to an element at the right edge captioned “A loading or buffering indicator.” Despite that uninformative caption, the predicted box `[21,410,1080,517]` covered the annotated row `[30,401,1032,550]` at IoU 0.686.
- **Mobile false alarm, `mobile:68`.** The reference labels this bus-booking screen `NO DP`. Qwen scored disguised ads 0.999. A cashback banner is visible below the search form, but the top region `row:34`, `[0,168,1080,379]`, covers the ordinary “Flights Bus Trains Hotels” navigation. The output supplies neither a matching reference cue nor a region over the banner.
- **Missed web countdown, `web:10`.** A shipping offer says to order within 23 hours and 17 minutes. The countdown reference is `[1299,1085,2153,1139]`. OCR retained the time, and the OCR classifier detected it. Qwen scored 0.047 and returned no region, although a parser proposal reached IoU 0.722. The full transformer also missed it and the transformer trained without CLIP detected it.
- **OCR fragmentation, `web:1`.** The screen says “95 users viewed this product in last 7 days.” Qwen detected activity (0.996). Its top region `padded:27`, `[906,506,1198,546]`, stops at “last.” EasyOCR put “days.” in a second region and dropped the 7. Against the full-line reference `[915,515,1250,536]`, the top region scored IoU 0.457. Another proposal reached 0.840.
- **CLIP crop and missing evidence, `web:124`.** The countdown sits at the right of a 2,400 × 1,300 sale banner screenshot. Its reference is `[1811,413,2239,525]`. CLIP's 224-square center crop retains approximately source x = 550–1850, or about 9% of the annotated width. CLIP and the full transformer missed the timer. OCR, the image-ablated transformer, and Qwen detected it. Qwen's score exceeded 0.999, yet no region cleared the ranker cutoff, despite a candidate at IoU 0.634. The crop establishes which digits the image branch could see. Its effect on the trained decision is uncertain.

## Limits and the separate text experiment

Two web crops (`web:160`, `web:161`) have unknown merchants. The two disputed mobile IDs (`mobile:256`, `mobile:272`) contain the same JPEG credited to different apps. All eleven methods scored 14/14 web and 10/10 mobile pairs in this diagnostic. Qwen detected both web high-demand labels and both mobile nagging labels, with three additional web cue flags and two additional mobile cue flags. Each group has just two IDs and zero eligible cues. The repeated mobile frame is one visual example. [Source ledger](../benchmark/contextdp/splits/sources.csv) · [Separate diagnostic rows](../benchmark/contextdp/study/test/per_cue.csv)

Source grouping reduces leakage, but generic app titles can conceal a shared package and perceptual review can miss a heavily altered duplicate. Several eligible cues have only two positive examples. One additional detection would change recall by 0.50 for such a cue. The comparisons come from one grouped split and one fitted run per architecture. A static frame can establish that a timer, prompt or preselected control is visible. Testing whether the timer resets, a default persists or a prompt recurs requires interaction over time. [Source and duplicate audit](../benchmark/contextdp/splits/README.md#source-and-duplicate-audit)

**Yada et al.** supplied e-commerce text snippets for a separate binary classification experiment. TF-IDF logistic regression achieved 0.9414 macro-F1 and 94.16% accuracy on 565 page-grouped held-out texts. Its inputs, labels, grouping unit and task differ from ContextDP screenshot cue detection. [Text experiment and confusion matrix](baseline_progress.md#full-corpus-evaluation--2026-11-14)

## Reproduction

From the repository root, this command regenerates the classification, per-cue, web-width and localization tables and the joined per-image output using the checked-in predictions, ranked regions, proposal coordinates and reference labels.

```sh
uv run --locked python -m scripts.score_contextdp_study
```

The command writes to `dataset/contextdp-study/test/`. Each prediction file must cover exactly 585 supported ID–cue pairs. The scorer checks the ranked file against the independent Qwen classification run and recomputes both top-region IoU and the proposal ceiling. The joined file includes negative labels, empty region lists, all eleven scores and decisions, and the source basis for each ID. A separate row per screenshot gives the decision across its supported cues. [Published tables and joined output](../benchmark/contextdp/study/test)

For fresh inference, prepare the [pinned screenshots and audited cache](../benchmark/contextdp/cache/README.md#rebuild) and the [baseline estimator checkpoint](../benchmark/contextdp/baselines/README.md#reproduce). Run the frozen predictors below. The recorded run used an Apple M5 Pro, MPS for Qwen, Python 3.11.15, PyTorch 2.15.0, Transformers 5.23.0 and scikit-learn 1.9.1. All 501 cache ledger rows and the three split checksums matched before evaluation.

```sh
uv run --locked python -m scripts.train_contextdp_baselines --predict-split test
uv run --locked python -m scripts.train_contextdp_fusion --predict-split test
for modality in image text geometry; do
  uv run --locked python -m scripts.train_contextdp_fusion --omit "$modality" --predict-split test
done
uv run --locked --extra vlm python -m scripts.run_contextdp_vlm --predict-split test --device mps
uv run --locked --extra vlm python -m scripts.localize_contextdp --predict-split test --device mps
```

To score these fresh predictions, ranked regions, and native parser records together, add `--data-dir dataset --output-dir dataset/contextdp-study/from-cache` to the table command. This also rebuilds the proposal coordinate archive. Both paths reproduced all six published output files byte for byte. [Frozen test IDs and checksums](../benchmark/contextdp/splits/SHA256SUMS) · [Scoring code](../scripts/score_contextdp_study.py)
