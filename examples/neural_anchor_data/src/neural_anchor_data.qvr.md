---
title: "Predictors for the factorial comparisons"
description: "A data package that declares the archive of predictors read by the factorial EEG and MEG comparisons, and pins its bytes."
---

The factorial comparisons of the neural recordings are reproducible only if the predictors they read are the published ones. This package declares the archive that holds those predictors as the data entry `anchor_predictors`, and its lock pins a BLAKE3 digest of the archive. When a fit reads the entry, Quivers checks the bytes against that pin.

## The archive

The entry points to `data/parser-linking-anchor-predictors.zip`, an asset of the `predictors-2026-12-16` pre-release of this repository on GitHub, which holds the predictor archives separately from the tagged versions of the workspace. The archive is not tracked in the repository. The `fetch` subcommand of the [replay driver](../../recordings/benchmarks/reproduce.py) downloads it into `data/` and checks it against its SHA-256 digest, which the [factorial run guide](../../recordings/src/recordings/neural/factorial_runs.qvr.md) lists.

The archive contains the rich FeatureMG controls, the 44-cell measures, the raw word surprisals, and the formal and lexical score tables that the factorial run guide describes. Under `reference/` it holds the EEG summaries in the average-reference coordinates and the MEG summaries of the 60-channel analysis that the [factorial design](../../recordings/src/recordings/neural/factorial.qvr.md#implementation-and-open-comparisons) defines.

## Use

The package declares no QVR definitions. The [anchor replay](../../recordings/benchmarks/neural/replay_anchors.py) opens it as a Quivers workspace and reads the entry by name, and the factorial run guide gives the commands.
