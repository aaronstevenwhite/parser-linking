# Changelog

All notable changes to this workspace are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and each package keeps its own changelog under [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-01

### Added

- The `proof_ports` client has the module [`proof_ports.timed`](examples/proof_ports/src/proof_ports/timed.qvr.md), which runs an MG recognizer and a TLG prover in one timed task. Its TLG lexicon is read through the quotation that `grammars/categorial` derives for chart items.

### Changed

- [`state_measures`](packages/state_measures/CHANGELOG.md) and [`parser_observers`](packages/parser_observers/CHANGELOG.md) are at 0.2.0. `parser_observers` 0.2.0 depends on `grammars/grammar` 0.4.0.
- Every member requires Quivers 0.100 or later, and each manifest names a dependency by publisher, workspace and member, as in `@did:plc:34mbm5v3umztwvvgnttvcz6e/parser_linking/state_measures`.
- The workspace follows the common QVR workspace layout, with the members under `packages/` and the example clients under `examples/`. The clients are checked against pinned revisions of the Logics, Grammars, Time Series and Process Models workspaces.
- `qvr ci source` runs the source checks of the members and clients, including the laws of each declared `model`, and the release workflow plans, publishes and verifies a release with `qvr ci plan`, `qvr ci publish` and `qvr ci verify`. The script `.github/qvr-ci.py` is removed. Each Python check is in the `checks/` directory of the package it loads, where it was in a `checks/` directory at the workspace root.
- The CCG adapter of the `proof_ports` client, `combinatory_view`, takes the tokens, a goal item and a certificate of a Boolean chart, where it took a spine, a normal-form policy, crossing permissions, a proof and a list of lexical signs. It checks the certificate and interprets it as a derivation tree whose lexical leaves keep their token positions and the numbers of their lexical entries.
- The programs `vascular` and `vascular_kernel` of the `recordings` client declare as their codomains the types of the values they return, which are the 6 by 4 coefficient table and a `D.Result`. Their values are the same.

### Removed

- **Breaking.** The workspace does not include `timecourse` or `response_models`, which were members at 0.1.0. To migrate a client, change the dependencies and imports for the measurements it uses as described under [Lineage](#lineage), then run `qvr lock`.

### Fixed

- The workspace checks refuse a relative link on a member's page that resolves neither to a file of that member nor to a page that the workspace publishes. At 0.1.0 they accepted a link to any file of the repository.

## [0.1.0] - 2026-12-14

### Added

- The [first release](https://github.com/aaronstevenwhite/parser-linking/releases/tag/v0.1.0) included `state_measures`, `parser_observers`, `timecourse` and `response_models`, each at 0.1.0.

## Lineage

- Pending, unreleased. Succession of `timecourse`, in which `@aaronstevenwhite.io/parser_linking/timecourse` 0.1.0 continues as `@quivers.dev/timeseries/timecourse` 0.1.0. For the stream and mark types of `timeseries/timecourse` 0.2.0, see the migration notes in the [`timecourse` changelog](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/CHANGELOG.md). The clock definitions and the affine calibration of `timecourse` 0.1.0 are in `@quivers.dev/timeseries/clocks`.
- Pending, unreleased. Package derivation in which the [Time Series](https://github.com/quivers-dev/timeseries) packages `@quivers.dev/timeseries/convolution`, `observation`, `chronometry`, `electrophysiology` and `fmri`, each at 0.1.0, separate the observation laws, latency models, convolution and recording models of `@aaronstevenwhite.io/parser_linking/response_models` 0.1.0. For the fixation likelihood, use `reading.sequences.lognormal_fixation` in `@aaronstevenwhite.io/process_models/reading` from [Process Models](https://github.com/aaronstevenwhite/process-models).
