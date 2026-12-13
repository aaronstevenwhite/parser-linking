# Parser linking

A parser can resolve one dependency at a word while keeping others active across several words. The packages in this workspace define observations of those states and relate them to reading durations, fixation choices, and neural recordings.

| Package | Responsibility |
| --- | --- |
| [`state_measures`](packages/state_measures/qvr.toml) | Typed observations, learnable coefficients, semiring aggregation, and weighted moments |
| [`parser_observers`](packages/parser_observers/qvr.toml) | Prefix scans and completed-proof views with explicit evidence horizons |
| [`timecourse`](packages/timecourse/qvr.toml) | Clocks, evidence cuts, marked events and intervals, sampled streams, and Layers alignment |
| [`response_models`](packages/response_models/qvr.toml) | Reading and fixation likelihoods, neural encoding, and mixtures over coherent parser trajectories |

Each member has its own package version. The workspace release records which member versions belong together. Install a published member by its publisher-qualified name, for instance `qvr add @aaronstevenwhite.io/timecourse@0.1.0`.

Before the first release, run the source checks in a Python 3.14 environment with Quivers and its `layers` extra installed.

```sh
python .github/qvr-ci.py source
```

Each directory under `packages/` has its own manifest, README, changelog, and literate modules. The root manifest names the release members, and `examples/` holds studies that import several members. The source checks use a temporary copy of the workspace and the reviewed grammar source commits. The release manifests use publisher-qualified dependencies. See [the release workflow](RELEASING.md) for the steps that test the source and publish the workspace.

[The native QVR example](examples/parse_timecourse.qvr.md) places the parser, structural readout, alignment, and response likelihood in the same probabilistic model. Its [fit driver](examples/fit_parse_timecourse.py) checks both parser and measure gradients on synthetic data. [The adapter examples](examples/proof_ports/proof_ports.qvr.md) exercise checked MG, TLG, and CCG proof views. The MG prefix example reruns recognition on the available input at each cut.
