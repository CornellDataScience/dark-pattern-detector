# How the detector works

**Member 2** [Name]

Slides 4–6 of 12

Explain what each model can see and how a cue prediction becomes a highlighted region. Use the ticket timer as your running example.

## Slide 4. What can the models see?

Sketch three views of one screenshot showing the words recovered by optical character recognition (OCR), the image representation from CLIP, and the positions and sizes of parsed interface elements. Give one concrete example of each. [Screenshot inputs](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/benchmark/contextdp/cache/README.md#inputs-for-model-training)

**On the slide** *[Three labels for the diagram]*

**Speaker notes** *[What OCR preserves about the timer and what its coordinates add]*

## Slide 5. Which approaches did we compare?

Show three representative approaches from the 11 tested methods. OCR logistic regression reads extracted words. The fusion transformer combines a CLIP image vector with element text and coordinates. Frozen Qwen3-VL reads the screenshot and its OCR. [Model descriptions](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/reports/contextdp_held_out_study.md#study-design)

**On the slide** *[One row per model with its inputs]*

**Speaker notes** *[The difference in inputs you want the audience to remember]*

## Slide 6. How does a cue get a box?

Trace the released pipeline from Qwen’s cue score to a cue-specific detection threshold. A separate ranker scores candidate boxes from the parser. The overlay shows the top qualifying box. A detected cue can have no qualifying box. [Prediction example](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/README.md#predict-cues-in-a-screenshot) and [Region ranking](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/benchmark/contextdp/localization/README.md#training-and-matching)

**On the slide** *[Flow diagram labels, including the no-box outcome]*

**Speaker notes** *[Transition to Member 3 by asking how to score the cue and the box]*
