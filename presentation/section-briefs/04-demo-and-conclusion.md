# The demo and the conclusion

**Member 4** [Name]

Slides 10–12 of 12

Bring the opening question back on screen. Embed the existing images in the PowerPoint so the demo works offline. Collect the four sections and lead the final rehearsal.

## Slide 10. What did the detector highlight?

Return to slide 1’s fictional ticket page and reveal the saved overlay. Countdown timer and limited-time message share the box around “Ticket sale ends in 00:09:58.” Five web cues fired in total. Three had no supporting region. [Ticket overlay](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/examples/single-screenshot/overlay-e24852385db8b001.png) and [Prediction JSON](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/examples/single-screenshot/prediction.json)

**On the slide** *[Caption for the highlighted countdown]*

**Speaker notes** *[How the model’s answer compares with the audience’s first guess]*

## Slide 11. When does the highlight disappear?

Show the held-out sale banner from web:124 and enlarge the right-hand timer. Qwen scored the cue above 0.999. A candidate box overlapped the annotation at IoU 0.634, but none cleared the ranker’s score cutoff. Label any box you draw as the human reference. [Original banner](https://github.com/SageSELab/AidUI/blob/bb97865abf6321ff2564f064da8b48ac0a82f284/evaluation/evaluation_dataset/web/images/%28449%29www.victorianplumbing.co.uk_7777.jpg) and [Case analysis](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/reports/contextdp_held_out_study.md#traces-from-the-original-screenshots)

**On the slide** *[Caption distinguishing the reference from the model output]*

**Speaker notes** *[Why a strong cue score can coexist with an empty overlay]*

## Slide 12. What should the audience take away?

Close with the web/mobile result and the gap between detecting and locating a cue. Suggest one next experiment. Freeze a revised box ranker and test it on fresh sites and apps. Some cues had only two held-out positives. [Study limitations](https://github.com/CornellDataScience/dark-pattern-detector/blob/f18ed0d87afbe46f50c3d326db01e462ef72b397/reports/contextdp_held_out_study.md#limits-and-the-separate-text-experiment)

**On the slide** *[Closing headline and one proposed experiment]*

**Speaker notes** *[Final sentence to say before inviting questions]*
