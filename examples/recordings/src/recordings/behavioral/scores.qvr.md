---
title: "Scores for Natural Stories and Provo"
description: "Scores of the selected parser model and the baseline on self-paced reading times from new readers and new stories, and on eye movements from new readers and new passages."
---

The fits of the [behavioral guide](../behavioral.qvr.md) score each pool on readers and texts reserved from fitting, with the following output.

## Scores for Natural Stories

The scores below are the output of the example for the selected parser model and the baseline on self-paced reading times from new readers and new stories, and they illustrate the form of a report. The score is the mean held-out log-normal log density of a duration in seconds, and the reported difference $\Delta$ in (5) of [Held-out readers and texts](../behavioral.qvr.md#held-out-readers-and-texts) subtracts the baseline's score from the parser model's, in nats per observation.

The refit fold contains 561,359 observations. The joint assessment contains 27,655 durations from 25 readers across two stories. The additional reader holdout requested by `--reader-holdout` contains 130,300 durations from 32 readers on the eight other stories.

The table below gives the score of each model and the difference, under each comparator and for each evaluation set.

| Assessment | Comparator | Baseline | With parser features | Difference |
| --- | --- | ---: | ---: | ---: |
| New readers and stories | Word length and search controls | 0.527172 | 0.525527 | −0.001646 |
| New readers and stories | Additional lexical controls | 0.528225 | 0.527131 | −0.001094 |
| New readers on fitted stories | Word length and search controls | 0.682667 | 0.683595 | +0.000928 |
| New readers on fitted stories | Additional lexical controls | 0.683941 | 0.683821 | −0.000120 |

In this output, the sign of the difference depends on the comparator and on the evaluation set, and so the report gives each combination separately. The next table gives the difference on the joint holdout by story.

| Comparator | Item 2 | Item 10 |
| --- | ---: | ---: |
| Word length and search controls | −0.003990 | +0.001928 |
| Additional lexical controls | −0.001898 | +0.000132 |

The difference also varies in sign across the two stories. With only two assessment stories, it cannot be separated from variation between texts, and a study of these measures would need to reserve more stories for assessment.

## Scores for Provo

The scores below are the output of the example for the two models on first-pass fixations and gaze durations from new readers and new passages, and they illustrate the form of a report. A fixation is scored by its Bernoulli log mass and a gaze duration by its log-normal log density, as [Fixations](../behavioral.qvr.md#fixations) and [Durations](../behavioral.qvr.md#durations) define them, and the difference subtracts the baseline's score from the parser model's.

The assessment contains 4,500 fixation observations and 2,380 positive gaze durations from 15 readers across six passages. After validation, the baseline and parser models are refitted to 164,565 fixation observations or 91,825 positive gaze durations. The table below gives the scores for the reader and passage holdout, by comparator and outcome.

| Comparator | Outcome | Baseline | With parser features | Difference |
| --- | --- | ---: | ---: | ---: |
| Word length and search controls | Fixation | −0.614979 | −0.614424 | +0.000555 |
| Word length and search controls | Gaze duration | 0.944468 | 0.944950 | +0.000483 |
| Additional lexical controls | Fixation | −0.607636 | −0.608059 | −0.000424 |
| Additional lexical controls | Gaze duration | 0.949365 | 0.949718 | +0.000353 |

The fixation rows score a Bernoulli outcome and the gaze rows a log-normal density, so a score for one outcome is comparable only with the baseline for that outcome. The report also lists the difference by passage, and for fixation its sign varies across passages under both comparators.

The replay driver reruns these fits from the published predictors, as the [replication guide](../reproduce.qvr.md#replays-of-the-reported-fits) describes. The archive holds no reference reports for the behavioral fits, so its comparison step does not cover them.
