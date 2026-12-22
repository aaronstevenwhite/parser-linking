# Parser measures and time-aligned observations

A quantity computed from a parser becomes a prediction for a recording in several steps. The modules of this client work through them on a three-word sentence and then on public recordings.

The [timecourse example](examples/parse_timecourse.qvr.md) aligns a parser report with a recording clock and estimates the weights of two parser operations jointly with the distribution over two analyses. The [shared recording models](../../recordings/src/recordings/shared/recording_models.qvr.md), the [behavioral scores](../../recordings/src/recordings/behavioral/behavior_scores.qvr.md), and the [neural models](../../recordings/src/recordings/neural/neural_models.qvr.md) define the likelihoods that the behavioral and neural analyses use, and each of those modules documents its own declarations.

This root module imports every module of the client, so checking the root checks all of them.

```qvr
import examples.parse_timecourse
import examples.parse_timecourse_fit
```
