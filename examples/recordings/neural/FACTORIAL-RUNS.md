# Running the crossed EEG and MEG fits

The [factorial design](FACTORIAL.md) defines the 44 measures and reports the GPT-2 Small and OLMo 2 1B results. To refit these comparisons, first prepare the complete public EEG and MEG recordings, then pass the original predictor tables to the replay driver. The second part of this guide describes how to recompute those tables with the original FeatureMG runtime and model.

## Replay the anchor comparisons

Run the commands below from the workspace root in the [reference recording environment](../REPRODUCE.md#reference-environment). Preparation downloads the public source data, checks its version and digests, and writes the Lairs stores under `decoded` and the pool manifest under `inventory`.

```sh
prepared=work/recordings/prepared
cache=work/recordings/cache
run=work/recordings/factorial-replay
python -m examples.recordings.reproduce prepare \
  --prepared "$prepared" --cache "$cache" --only eeg meg
```

Request `parser-linking-anchor-predictors.zip` from the authors and place it in `examples/recordings/neural/anchor_data/data/`. The [Quivers data manifest](anchor_data/qvr.toml) and [lock](anchor_data/qvr.lock) identify the original bytes. The archive contains the rich FeatureMG controls, the 44-cell measures, original raw word surprisals, and the three formal and lexical score tables for each checkpoint. The tables contain event identifiers and predictors. Recording arrays, transcript strings, and model weights are obtained separately when needed. The predictor archive currently has no public download. Its SHA-256 is `70f03c8d68ec35caff39d730390224083f641a97801865157e134cfd7ed87ca5`.

```sh
python -m examples.recordings.neural.replay_anchors validate --prepared "$prepared"
python -m examples.recordings.neural.replay_anchors prepare \
  --prepared "$prepared" --cache "$cache" --workspace "$run"
for stage in development freeze assessment summarize; do
  python -m examples.recordings.neural.replay_anchors "$stage" \
    --prepared "$prepared" --workspace "$run" || exit
done
python -m examples.recordings.neural.replay_anchors compare --workspace "$run"
```

`validate` checks the archive against the event table for every imported acquisition. `prepare` stages the checked tables and computes acoustic controls on the local recording clocks. The fits use all 39 EEG acquisitions and all 196 MEG acquisitions, with 3,381 segments in the MEG pool.

`freeze` binds the 12 development reports and writes `development-summary.json`. Assessment uses their penalty choices, and `summarize` writes the paired effects and contrasts to `assessment-summary.json`. `compare` matches the comparison inventory to the original summaries in `inputs/reference/` and reports the largest difference in paired gains and interval endpoints. Use `raw-development` to repeat the earlier rich-panel and intact 44-cell comparisons against ordinary surprisal.

The stages run on one machine or under a scheduler. To schedule individual fits, pass `--modality`, `--model`, and `--projection` to `development` or `assessment`, while using the same prepared data and replay directories. Run `freeze` only after all development fits finish. The full MEG fits require tens of gigabytes of memory even when the fitter releases the sampled design once it has computed its moments. The fit replay needs no GPU.

## Regenerate the predictor tables

Regeneration needs the inputs and runtime in [Parser readouts](../PARSERS.md). Set `recordings=$prepared/decoded` and `pool=$prepared/inventory/pool.json`. The replay driver reads acquisitions in `inventory/runs.tsv` order. Use that order in manual fits if comparing order-sensitive report digests. The commands below produce predictor tables for refitting. The archive preserves the predictors used in the original fits and their receipts. Keep the parser and recording environments separate.

## Parser measures

Run the native extraction once with the pinned FeatureMG lexicon and
checkpoint in [Parser training and readouts](../PARSERS.md). The output contains
event keys, a value and availability flag for each requested measure, and a
receipt with the parser and event digests. Generate the rich controls used by the fitter in the same parser environment.

```sh
python -m examples.recordings.shared.parser_features \
  "$recordings"/eeg-* "$recordings"/meg-* \
  --backend trf --rich --lexicon "$lexicon" --checkpoint "$checkpoint" --cache "$cache"
python -m examples.recordings.neural.prepare_factorial \
  "$recordings"/eeg-* "$recordings"/meg-* \
  --lexicon "$lexicon" --checkpoint "$checkpoint" --cache "$cache" \
  --output-root "$measures"
```

The command prints the number of measures and acquisitions. The default adapter uses outstanding subproofs for the graph block and exports all 44 cells. The receipt lists the carrier, exact equivalences, and the number of available values per cell. The queue projection remains available with `--outstanding queue`.

## Common candidate scores

Use a single candidate vocabulary for the two recording pools and the language
models compared on that vocabulary. The support command includes each
normalized word form attested in the input transcripts. The weight command
scores candidate token sequences from a fixed left context. The resulting
normalized scores concern the declared finite support. The archived raw word
scores use their original scoring convention. The shared support has 2,314 candidate words and 7,992 distinct left contexts. Its SHA-256 is `237d52b0f1a03ffe6aae5db35c46fcd7e2ac3a350ab807d97c5ba1833411eb0f`.

```sh
python -m examples.recordings.shared.candidate_words support \
  "$recordings"/eeg-* "$recordings"/meg-* --candidates "$candidates"

python -m examples.recordings.shared.candidate_words weights \
  "$recordings"/eeg-* "$recordings"/meg-* --candidates "$candidates" \
  --model gpt2 --device cuda --cache "$cache" --batch-size 64 --output "$weights" \
  --receipt "$weights_receipt"

python -m examples.recordings.shared.featuremg_candidates \
  "$recordings"/eeg-* "$recordings"/meg-* --candidates "$candidates" \
  --checkpoint "$checkpoint" --lexicon "$lexicon" --cache "$cache" \
  --policy category-forecast --compact --output "$formal_candidates"
```

Use `olmo2-1b` in the second command for the other anchor model. The optional `--reuse-prefix-cache` uses a shared
prefix computation for supported causal decoders. Keep this setting and
the software versions fixed across shards. To use a revision from the
[checkpoint panel](MODEL-SAMPLE.md), replace `--model gpt2` with
`--repository`, `--revision`, and `--objective` from that row. For a tokenizer that
maps several forms to one token path, `--split-token-aliases` divides that
path's mass equally among the forms. Record the rule if it is used.

Each scorer accepts a device. Use `--shards N --shard-index I` to select contiguous ranges of
the same sorted prefix list. We ran eight shards per anchor model and 64 parser forecast shards. The receipt records the tokenizer, boundary tokens,
maximum left context, arithmetic precision, and candidate and weight digests.
Larger checkpoints can use `--device auto` with Accelerate for device placement.
Use the same precision across shards. To combine shards,
pass the completed files to `--shards` in their index order.

```sh
python -m examples.recordings.shared.merge_candidates \
  "$recordings"/eeg-* "$recordings"/meg-* --candidates "$candidates" \
  --output "$weights" --shards "$first_shard" "$second_shard"
```

For parser forecasts add `--grouped-parser`. The command checks the exact prefix
sequence and preserves one copy of the common candidate-to-group header. The
forecast command's optional `--compact` stores each distinct outcome
distribution once per prefix. The assembly reads either representation.
For a sharded forecast, first use `--proposals-only` on the full union to
write the observed-word proposals and their receipt. Pass that file to
each forecast with `--proposals`. Add `--resume` to keep completed prefixes
after interruptions. A resumed shard checks its candidate population,
event tables, proposals, lexicon, and checkpoint against the partial file.

The candidate parser runs one bounded forecast per grammatical category and
restricts the resulting scans to each candidate's attested features. The
`per-signature` policy instead searches for each distinct attested feature set.
Record this choice and identify the model, revision, parser, parser revision,
candidate support, and scoring protocol in a JSON object with string fields
`model`, `revision`, `parser`, `parser_revision`, `support`, and `protocol`.

```sh
python -m examples.recordings.shared.decompose_expectations \
  "$recordings"/eeg-* "$recordings"/meg-* --grouped-parser \
  --word-weights "$weights" --parser-probabilities "$formal_candidates" \
  --projection category --provenance "$provenance" --output-root "$expectations"
```

Repeat the last command with `features` and `operations` for the two finer
projections. For each projection the receipt binds the joined scores to the
candidate inputs and exact event table. Put the projection directories beneath
one expectations root and check their coarsening before fitting.

```sh
python -m examples.recordings.neural.factorial_predictors \
  "$recordings"/eeg-* "$recordings"/meg-* --expectations-root "$all_projections"
```

The check requires the same candidate inputs at all three levels, equal word
scores, and nondecreasing formal scores as distinctions are added. It also
checks the corresponding decrease in conditional lexical scores.

## Matched neural fits

Fit a common matched-word baseline and a baseline with separate formal and
lexical coefficients. To test a measure, add its word-locked values to each
baseline. Both fits also receive the same availability flag when an adapter
reports a value missing for a particular event. The command below demonstrates
one measure on the full EEG pool. Use the same options with the MEG directories
and `--modality meg`. Pass other supported cell IDs after `--measure` to
evaluate each in a separate paired fit. Use `--measure all` for the 44 registered cells.

```sh
python -m examples.recordings.neural.compare_meeg_models \
  "$recordings"/eeg-* --modality eeg --pool "$pool" --output "$development" \
  --acoustic --panel both --smooth-lags --observation ar2_student --release-design \
  --baseline matched-word conditioned --expectations-root "$expectations" \
  --measures-root "$measures" --measure uncertainty.coarse.shannon.reduction
```

For a raw-surprisal baseline, use the archived `word_surprisal.tsv` and receipt for the model, or regenerate the column at its pinned revision. The two aliases below resolve to GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and OLMo 2 revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`. Set `outputs` to a directory for generated tables and `lm_cache` to the language-model cache.

```sh
for model in gpt2 olmo2-1b; do
  python -m examples.recordings.shared.word_surprisal \
    "$recordings"/eeg-* "$recordings"/meg-* --model "$model" \
    --output-root "$outputs/lexical/$model" --cache "$lm_cache" || exit
done
```

To add the raw arm, pass `--lexical-root "$outputs/lexical/$model"` and include `lexical` in the baseline list. The archived run used separate raw and finite-support scoring protocols. Keep the two streams when repeating the comparison. For a manually assembled fit, first run `python -m examples.recordings.neural.acoustic_controls` on the prepared acquisition directories with `--cache "$cache"`. For assessment, pass `--assessment --development-report "$development"` to the development command with a distinct output path.


## Factorial contrasts

Check native measure ranges and availability by acquisition split before
interpreting the fitted effects.

```sh
python -m examples.recordings.neural.audit_factorial \
  --eeg "$recordings"/eeg-* --meg "$recordings"/meg-* --pool "$pool" \
  --measures-root "$measures" --output "$variability"
```

Save one comparison report for each modality, checkpoint, and parser projection.
Include the archived `lexical` arm once per anchor and modality, in the category
report, together with `matched-word` and `conditioned`. Reuse the matched-word
baseline at every projection and fit a new conditioned baseline for each finer
projection. Each report records acquisition coverage and per-block scores.

```sh
python -m examples.recordings.neural.factorial_results \
  "$development_reports"/*.json --sample examples/recordings/neural/model-sample.json \
  --require anchors --output "$development_summary"
```

For the fixed exploratory assessment, pass the assessment files and add
`--assessment`. The summary checks both modalities and all three projections.
It reports the paired gain for each measure, the difference between the split
and word-only baselines, and the change in the measure's gain after splitting.
Within each measure block it also reports marginal factor differences and
two-factor interactions. An unavailable measure contributes no matched settings.
We report exploratory 95% pointwise bootstrap intervals by resampling
listeners and retaining the run counts of the sampled listeners.

## Additional checkpoints

The 100-checkpoint comparison is on hold. The commands below describe the planned stages.

Use the checkpoint driver after both anchors have complete assessment
reports for the two recording pools. Its first stage verifies those reports
and records the event tables, native measures, candidate vocabulary, parser
forecasts, and fit manifest the subsequent stages must use.

```sh
python -m examples.recordings.neural.crossed_checkpoint anchor-gate \
  --workspace "$study" --anchor-reports "$anchor_assessments"/*.json \
  --eeg "$recordings"/eeg-* --meg "$recordings"/meg-* --pool "$pool" \
  --candidates "$candidates" --parser-probabilities "$formal_candidates" \
  --measures-root "$measures" --dtype bfloat16
```

Run `weights`, `scores`, and `development` with the same workspace and
`--model` followed by the IDs for a checkpoint batch. If weights were scored
in more than one shard, run `merge-weights` before `scores`. Run
`freeze-development` and then `assessment` using the same batch. These
stages keep raw-surprisal tables separate from the recording directories and
fit a raw arm only for causal checkpoints. The `report` stage takes the
anchor development reports in `--anchor-development-reports` and verifies
complete development and assessment results for the pinned panel. Each
stage can run as its own scheduler job using the same shared workspace.
