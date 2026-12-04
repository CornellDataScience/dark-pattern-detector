# What the held-out results show

**Member 3** [Name]

Slides 7–9 of 12

Build the quantitative slides from the verified-source test results. Keep web and mobile separate and use the same colors for the two platforms throughout.

## Slide 7. Which model led on each platform?

Make a grouped bar chart of macro-F1. In web/mobile order, plot Qwen 0.527/0.204, OCR logistic regression 0.364/0.421, fusion transformer 0.294/0.350. Label the sample sizes (33 web, 66 mobile). Macro-F1 gives each eligible cue equal weight. [Full results table](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/benchmark/contextdp/study/test/platforms.csv)

**On the slide** *[Chart headline and axis label]*

**Speaker notes** *[One sentence interpreting the change in winner]*

## Slide 8. Did the image vector help fusion?

Compare the full transformer with one retrained without its CLIP image vector. Web macro-F1 went from 0.294 to 0.333 and mobile from 0.350 to 0.403. Use paired dots or two rows of numbers. These differences describe one fitted run per model. [Modality comparison](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/reports/contextdp_held_out_study.md#which-inputs-helped-the-transformer)

**On the slide** *[Caption for the full-model and image-removed comparison]*

**Speaker notes** *[What this experiment tells us about this particular fusion model]*

## Slide 9. How often did Qwen point to the right place?

Show counts side by side. On web, Qwen detected 16 of 20 annotated cues and localized 0 of 20. On mobile it detected 18 of 39 and localized 5 of 39. A localization hit requires the top box to reach 0.50 intersection over union with a reference box. [Localization results](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/benchmark/contextdp/study/test/localization.csv)

**On the slide** *[Two column labels and both denominators]*

**Speaker notes** *[Introduce Member 4’s example of a correct detection with no box]*
