# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - Unreleased

### Added

- [`parser_observers.events`](src/parser_observers/events.qvr.md) defines the events, timer commands, and queue of pending events of a timed run. `parser_observers.timed` exports its names.
- [`parser_observers.timed`](src/parser_observers/timed.qvr.md) runs a parser in elapsed time. A model can set or cancel timers and issue actions, and a task responds to each action with a new task state and new inputs. A query reads a measure of the parser's state at a given time, together with the number of inputs processed by then.
- Timed queries read from the state at the latest event. An intermediate observation leaves the state used for the next transition intact.

### Changed

- Use the consolidated Grammars workspace's 0.4.0 grammar representations.

## [0.1.0] - 2026-12-14

- [`parser_observers.runs`](src/parser_observers/runs.qvr.md) scans an input with a parser's transition function and reports an observation of each transition together with the occurrence that triggered it and the length of the prefix consumed. A report at a prefix depends only on that prefix.
- [`parser_observers`](src/parser_observers.qvr.md) marks a derivation tree as evidence from a completed analysis and observes its shape: the ordered tree of inference steps that remains once lexical occurrences and inference labels are erased.
