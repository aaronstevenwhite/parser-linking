# Changelog

## 0.1.0

- [`timecourse`](timecourse.qvr.md) represents streams of point events, intervals, and samples on
  a named clock, with each value carrying its occurrence and availability. It
  validates times, restricts a stream to an evidence cut, converts a stream
  by an affine calibration that must name the stream's clock, and holds
  samples over a declared extent.
- [`timecourse.alignment`](timecourse/alignment.qvr.md) allocates a mark to one or more anchors by shares
  that sum to one, and it names the occurrence whose anchors are missing or
  incomplete.
- [`timecourse.layers`](timecourse/layers.qvr.md) derives anchors with equal shares from a checked Layers
  token alignment and a table of acquisition times.
