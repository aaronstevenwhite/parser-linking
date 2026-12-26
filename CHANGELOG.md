# Changelog

All notable changes to this workspace are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each package keeps its own changelog under [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The CCG replay example in `proof_ports` checks a chart certificate and interprets it as a derivation tree. Its leaves retain their token positions and lexical entry numbers.
- [State Measures](packages/state_measures/CHANGELOG.md) and [Parser Observers](packages/parser_observers/CHANGELOG.md) advance to 0.2.0. The latter depends on `grammar` 0.4.0.
- The workspace follows the common QVR layout. Its examples check against pinned revisions of Logics, Grammars, Time Series and Process Models.

### Removed

- **Breaking.** The workspace no longer includes `timecourse` or `response_models`. To migrate a client, change the dependencies and imports for the measurements it uses as described under [Lineage](#lineage), then run `qvr lock`.

## [0.1.0] - 2026-12-14

### Added

- The [first release](https://github.com/aaronstevenwhite/parser-linking/releases/tag/v0.1.0) included `state_measures`, `parser_observers`, `timecourse` and `response_models`, each at 0.1.0.

## Lineage

- `@aaronstevenwhite.io/timecourse` 0.1.0 continued as `@quivers.dev/timecourse` 0.1.0. For the revised stream and mark types, see the [0.2.0 migration notes](https://github.com/quivers-dev/timeseries/blob/main/packages/timecourse/CHANGELOG.md). Clock definitions and affine calibration move to `@quivers.dev/clocks`.
- Unreleased. The [Time Series](https://github.com/quivers-dev/timeseries) packages separate the observation laws, latency models, convolution and recording models of `response_models` 0.1.0. For the fixation likelihood, use `reading.sequences.lognormal_fixation` in `@aaronstevenwhite.io/reading` from [Process Models](https://github.com/aaronstevenwhite/process-models).
