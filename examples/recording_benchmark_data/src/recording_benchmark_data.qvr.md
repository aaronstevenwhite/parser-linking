---
title: "Predictors for the recording benchmarks"
description: "A data package that declares the archive of parser and language-model predictors read by the recording benchmarks, and pins its bytes."
---

A fit of the recording benchmarks is reproducible only if the predictors it reads are the published ones. This package declares the archive that holds those predictors as the data entry `predictors`, and its lock pins a BLAKE3 digest of the archive. When a fit reads the entry, Quivers checks the bytes against that pin, so a fit cannot proceed from an archive whose bytes differ from the published ones.

## The archive

The entry points to `data/parser-linking-predictors.zip`, an asset of the `predictors-2026-12-16` pre-release of this repository on GitHub, which holds the predictor archives separately from the tagged versions of the workspace. The archive is not tracked in the repository. The `fetch` subcommand of the [replay driver](../../recordings/benchmarks/reproduce.py) downloads it into `data/` and checks it against its SHA-256 digest, which the [replication guide](../../recordings/src/recordings/reproduce.qvr.md#fetch-the-predictor-archives) lists.

The archive holds the FeatureMG readouts and GPT-2 predictors keyed by run and word, in two profiles (`ordinary/` and `native/`), and the reference reports for the EEG and MEG fits under `reference/`. It excludes word strings, recording arrays, source corpora, and model weights. The raw recordings are not redistributed, and the replication guide gives the commands that import them from their original repositories.

## Use

The package declares no QVR definitions. The replay driver opens it as a Quivers workspace and reads the entry by name, and the [replication guide](../../recordings/src/recordings/reproduce.qvr.md) gives the commands.
