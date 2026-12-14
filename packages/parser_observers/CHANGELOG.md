# Changelog

## 0.1.0

- [`parser_observers.runs`](parser_observers/runs.qvr.md) scans an input with
  a parser's transition function and reports an observation of each
  transition together with the occurrence that triggered it and the length of
  the prefix consumed. A report at a prefix depends only on that prefix.
- [`parser_observers`](parser_observers.qvr.md) marks a derivation tree as
  evidence from a completed analysis and observes its shape: the ordered tree
  of inference steps that remains once lexical occurrences and inference
  labels are erased.
