# Running the crossed EEG and MEG fits

The [factorial design](FACTORIAL.md) defines 44 parser measures and reports their gains for GPT-2 Small and OLMo 2 1B on the EEG and MEG pools. Those results rest on a long chain of computation: a parser run over every word, a language-model score for every candidate word in every left context, a decomposition of those scores, and 12 fit reports per partition, each covering every measure. A reader who wants to check the results needs to enter that chain at a point they can afford. This guide thus gives two routes. The first refits the reported comparisons from the published predictor tables, and needs the public recordings and no parser or language model. The second recomputes the tables themselves, and needs the FeatureMG runtime and model.

We describe the replay first, then each stage of regeneration in order (parser measures, candidate scores, the formal and lexical decomposition, the matched fits, and the contrasts), and finally the stages for further checkpoints. Run every command from the repository root in the [reference recording environment](../REPRODUCE.md#reference-environment).

## Replay the anchor comparisons

### Prepare the recordings and fetch the predictors

Preparation downloads the public EEG and MEG source data from their original repositories, checks the versions and digests, and writes the Lairs stores under `decoded` and the pool manifest under `inventory`.

```sh
prepared=work/recordings/prepared
cache=work/recordings/cache
run=work/recordings/factorial-replay
python -m examples.recordings.reproduce prepare \
  --prepared "$prepared" --cache "$cache" --only eeg meg
```

The predictor tables are published as `parser-linking-anchor-predictors.zip`, an asset of the `v0.1.0` release of this repository. The [replay driver](../reproduce.py) downloads it into `examples/recordings/neural/anchor_data/data/` and checks its SHA-256 digest, `70f03c8d68ec35caff39d730390224083f641a97801865157e134cfd7ed87ca5`.

```sh
python -m examples.recordings.reproduce fetch --only anchor
```

The [Quivers data manifest](anchor_data/qvr.toml) declares the archive, and its [lock](anchor_data/qvr.lock) pins a BLAKE3 digest that Quivers checks when a fit reads the archive. The archive contains the rich FeatureMG controls, the 44-cell measures, the original raw word surprisals, and the three formal and lexical score tables for each checkpoint, together with the summaries of the original fits under `reference/`. The tables contain event identifiers and predictors. Recording arrays, transcript strings, and model weights are not in the archive. The recordings come from the preparation step above, and regeneration obtains the model weights separately.

### Refit and compare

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

The stages of the [anchor replay script](replay_anchors.py) do the following.

1. `validate` checks the archive against the event table of every imported acquisition.
2. `prepare` stages the checked tables and computes acoustic controls on the local recording clocks.
3. `development` fits the 12 development reports: two modalities, two checkpoints, and three projections.
4. `freeze` binds those reports and writes `development-summary.json`.
5. `assessment` refits with the penalty choices of the frozen development reports.
6. `summarize` writes the paired effects and contrasts to `assessment-summary.json`.
7. `compare` matches the comparison inventory of both summaries to the original summaries in `inputs/reference/` and writes `reference-comparison.json`.

The fits use all 39 EEG acquisitions and all 196 MEG acquisitions, with 3,381 segments in the MEG pool. Each uses the acoustic controls, both parser panels, the smooth-lag penalty, and the Student AR(2) [observation model](README.md#observation-models).

For each partition, `compare` requires the replayed summary to hold the same comparisons as the original and reports two numbers over all of them. If comparison $k$ has gain $D_k$ and interval $[a_k,b_k]$ in the original summary and $D'_k$ and $[a'_k,b'_k]$ in the replay, these are

$$
\max_k\big|D_k-D'_k\big|\qquad\text{and}\qquad\max_k\max\big\{|a_k-a'_k|,\ |b_k-b'_k|\big\}. \tag{1}
$$

The stage accepts the replay when both quantities in (1) are at most $10^{-10}$ in each partition, and it exits with status 1 otherwise. That bound lies two orders of magnitude below the smallest gains reported for single cells, which are of order $10^{-6}$ nats per sensor sample in EEG and $10^{-8}$ in MEG. The results in the [factorial design](FACTORIAL.md#anchor-results) are those of the original summaries. We have not replayed the full set of fits, so we report no replayed value of (1). We did refit one of them, the GPT-2 development fit of the EEG pool under the category projection, from freshly imported recordings, and it reproduced all 7,088 numerical values of the original report exactly. Its acoustic-feature digests differ for all 39 acquisitions, as they do in the [benchmark replay](../REPRODUCE.md), where the recomputed sidecars hold equal arrays but record their alignment metadata under different fields.

Use `raw-development` to repeat the earlier rich-panel and intact 44-cell comparisons against ordinary surprisal.

The stages run on one machine or under a scheduler. To schedule individual fits, pass `--modality`, `--model`, and `--projection` to `development` or `assessment`, while using the same prepared data and replay directories. Run `freeze` only after all development fits finish. The full MEG fits require tens of gigabytes of memory even when the fitter releases the sampled design once it has computed its moments. The replay needs no GPU.

## Regenerate the predictor tables

Regeneration needs the inputs and runtime in [Parser readouts](../PARSERS.md#reference-inputs). Set `recordings=$prepared/decoded` and `pool=$prepared/inventory/pool.json`. The replay driver reads acquisitions in `inventory/runs.tsv` order, so use that order in manual fits when comparing order-sensitive report digests. The commands below produce predictor tables for refitting, whereas the archive preserves the predictors used in the original fits and their receipts. Keep the parser and recording environments separate.

The figure shows how the tables depend on one another.

```mermaid
flowchart TD
    R["Prepared recordings"] --> M["Parser measures (44 cells)"]
    R --> C["Candidate support"]
    C --> W["Language-model word weights"]
    C --> F["Parser forecasts per candidate"]
    W --> D["Formal and lexical scores, three projections"]
    F --> D
    M --> N["Matched neural fits"]
    D --> N
    N --> S["Summaries and contrasts"]
```

### Parser measures

Run the native extraction once with the pinned FeatureMG lexicon and checkpoint. The output of the [measure extraction](prepare_factorial.py) contains event keys, a value and an availability flag for each requested measure, and a receipt with the parser and event digests. Generate the rich controls used by the fitter in the same parser environment.

```sh
python -m examples.recordings.shared.parser_features \
  "$recordings"/eeg-* "$recordings"/meg-* \
  --backend trf --rich --lexicon "$lexicon" --checkpoint "$checkpoint" --cache "$cache"
python -m examples.recordings.neural.prepare_factorial \
  "$recordings"/eeg-* "$recordings"/meg-* \
  --lexicon "$lexicon" --checkpoint "$checkpoint" --cache "$cache" \
  --output-root "$measures"
```

The command prints the number of measures and acquisitions. The default adapter uses outstanding subproofs for the graph block and exports all 44 cells. The receipt lists the carrier, the exact equivalences between cells, and the number of available values per cell. The queue projection remains available with `--outstanding queue`.

### Common candidate scores

The [decomposition](FACTORIAL.md#the-additive-identity) needs, at every word, a probability for each word that could have occurred and the parser's analysis of each. Use a single candidate vocabulary $C$ for the two recording pools and for every language model compared on it. The `support` stage of the [candidate scorer](../shared/candidate_words.py) includes each normalized word form attested in the input transcripts. The `weights` stage scores the token sequence of each candidate from a fixed left context $h$, which gives a score $a_M(w,h)$ for model $M$. The normalized scores

$$
p^C_M(w\mid h)=\frac{\exp a_M(w,h)}{\sum_{v\in C}\exp a_M(v,h)} \tag{2}
$$

concern the declared finite support, whereas the archived raw word scores use their original scoring convention. The shared support has 2,314 candidate words and 7,992 distinct left contexts. Its SHA-256 is `237d52b0f1a03ffe6aae5db35c46fcd7e2ac3a350ab807d97c5ba1833411eb0f`.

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

Use `olmo2-1b` in the second command for the other anchor model. Four options of the `weights` stage change what is scored or how.

- `--reuse-prefix-cache` uses a shared prefix computation for supported causal decoders. Keep this setting and the software versions fixed across shards.
- `--repository`, `--revision`, and `--objective`, taken from a row of the [checkpoint panel](MODEL-SAMPLE.md), replace `--model gpt2` for a revision from that panel.
- `--split-token-aliases` divides the mass of a token path equally among the forms, for a tokenizer that maps several forms to one path. Record the rule if it is used.
- `--device auto` places larger checkpoints with Accelerate.

Each scorer accepts a device. Use `--shards N --shard-index I` to select contiguous ranges of the same sorted prefix list. We ran eight shards per anchor model and 64 parser forecast shards. The receipt records the tokenizer, boundary tokens, maximum left context, arithmetic precision, and candidate and weight digests. Use the same precision across shards. To combine shards, pass the completed files to `--shards` of the [merge script](../shared/merge_candidates.py) in their index order.

```sh
python -m examples.recordings.shared.merge_candidates \
  "$recordings"/eeg-* "$recordings"/meg-* --candidates "$candidates" \
  --output "$weights" --shards "$first_shard" "$second_shard"
```

For parser forecasts, add `--grouped-parser`. The command checks the exact prefix sequence and preserves one copy of the common candidate-to-group header.

The [candidate parser](../shared/featuremg_candidates.py) has its own options. With `--compact`, it stores each distinct outcome distribution once per prefix, and the assembly reads either representation. For a sharded forecast, first use `--proposals-only` on the full union to write the observed-word proposals and their receipt, and pass that file to each forecast with `--proposals`. Add `--resume` to keep completed prefixes after interruptions. A resumed shard checks its candidate population, event tables, proposals, lexicon, and checkpoint against the partial file.

The `category-forecast` policy runs one bounded forecast per grammatical category and restricts the resulting scans to each candidate's attested features. The `per-signature` policy instead searches for each distinct attested feature set. Record this choice and identify the model, revision, parser, parser revision, candidate support, and scoring protocol in a JSON object with string fields `model`, `revision`, `parser`, `parser_revision`, `support`, and `protocol`.

### Formal and lexical scores

The [decomposition script](../shared/decompose_expectations.py) joins the word weights in (2) with the parser forecasts and writes, for each word, the matched word surprisal $S$, the formal update $F$, and the conditional lexical surprisal $L$, which satisfy $S=F+L$.

```sh
python -m examples.recordings.shared.decompose_expectations \
  "$recordings"/eeg-* "$recordings"/meg-* --grouped-parser \
  --word-weights "$weights" --parser-probabilities "$formal_candidates" \
  --projection category --provenance "$provenance" --output-root "$expectations"
```

Repeat the command with `features` and `operations` for the two finer projections. For each projection, the receipt binds the joined scores to the candidate inputs and the exact event table. Put the projection directories beneath one expectations root and check their coarsening before fitting.

```sh
python -m examples.recordings.neural.factorial_predictors \
  "$recordings"/eeg-* "$recordings"/meg-* --expectations-root "$all_projections"
```

Writing $\ell=1,2,3$ for the category, features, and operations projections, the [projection check](factorial_predictors.py) requires the same candidate inputs at all three levels and, for every word,

$$
S_1=S_2=S_3,\qquad F_1\le F_2\le F_3,\qquad L_1\ge L_2\ge L_3, \tag{3}
$$

each to within $10^{-8}$ nats. The inequalities in (3) follow from the chain rule for the Kullback-Leibler divergence, so a violation indicates that the three tables were not computed from the same word law and parser annotation.

### Matched neural fits

Fit a common matched-word baseline and a baseline with separate formal and lexical coefficients. To test a measure, add its word-locked values to each baseline. Both fits also receive the same availability flag when an adapter reports a value missing for a particular event. The command below demonstrates one measure on the full EEG pool with the [comparison driver](compare_meeg_models.py). Use the same options with the MEG directories and `--modality meg`. Pass other supported cell identifiers after `--measure` to evaluate each in a separate paired fit, or `--measure all` for the 44 registered cells.

```sh
python -m examples.recordings.neural.compare_meeg_models \
  "$recordings"/eeg-* --modality eeg --pool "$pool" --output "$development" \
  --acoustic --panel both --smooth-lags --observation ar2_student --release-design \
  --baseline matched-word conditioned --expectations-root "$expectations" \
  --measures-root "$measures" --measure uncertainty.coarse.shannon.reduction
```

For a raw-surprisal baseline, use the archived `word_surprisal.tsv` and receipt for the model, or regenerate the column at its pinned revision with the [surprisal scorer](../shared/word_surprisal.py). The two aliases below resolve to GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and OLMo 2 revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`. Set `outputs` to a directory for generated tables and `lm_cache` to the language-model cache.

```sh
for model in gpt2 olmo2-1b; do
  python -m examples.recordings.shared.word_surprisal \
    "$recordings"/eeg-* "$recordings"/meg-* --model "$model" \
    --output-root "$outputs/lexical/$model" --cache "$lm_cache" || exit
done
```

To add the raw arm, pass `--lexical-root "$outputs/lexical/$model"` and include `lexical` in the baseline list. The archived run used separate raw and finite-support scoring protocols, so keep the two streams when repeating the comparison. For a manually assembled fit, first run the [acoustic control script](acoustic_controls.py) on the prepared acquisition directories with `--cache "$cache"`. For assessment, pass `--assessment --development-report "$development"` to the development command with a distinct output path.

### Factorial contrasts

Check native measure ranges and availability by acquisition split before interpreting the fitted effects. The [audit script](audit_factorial.py) writes both.

```sh
python -m examples.recordings.neural.audit_factorial \
  --eeg "$recordings"/eeg-* --meg "$recordings"/meg-* --pool "$pool" \
  --measures-root "$measures" --output "$variability"
```

Save one comparison report for each modality, checkpoint, and parser projection. Include the archived `lexical` arm once per anchor and modality, in the category report, together with `matched-word` and `conditioned`. Reuse the matched-word baseline at every projection and fit a new conditioned baseline for each finer projection. Each report records acquisition coverage and per-block scores.

```sh
python -m examples.recordings.neural.factorial_results \
  "$development_reports"/*.json --sample examples/recordings/neural/model-sample.json \
  --require anchors --output "$development_summary"
```

For the fixed exploratory assessment, pass the assessment files and add `--assessment`. The [summary script](factorial_results.py) checks both modalities and all three projections. Let $D^{\mathrm w}_j$ be the paired gain from adding cell $j$ to the matched-word baseline and $D^{\mathrm s}_j$ its gain over the baseline with separate formal and lexical terms. The summary reports four quantities.

1. The gain of each measure, $D^{\mathrm w}_j$ and $D^{\mathrm s}_j$, and its gain over the raw-surprisal arm where that arm was fitted.
2. The difference between the split and word-only baselines themselves.
3. The change in a measure's gain after splitting, $D^{\mathrm s}_j-D^{\mathrm w}_j$.
4. Within each block, the marginal difference between two levels $a$ and $a'$ of a factor, averaged over the matched settings $J$ of the remaining factors, and the two-factor interactions that difference such contrasts:

$$
\mathcal C(a,a')=\frac{1}{|J|}\sum_{k\in J}\big(D_{a,k}-D_{a',k}\big). \tag{4}
$$

An unavailable measure contributes no matched settings to (4). We report exploratory 95% pointwise bootstrap intervals by resampling listeners 2,000 times and retaining the run counts of the sampled listeners.

## Additional checkpoints

The 100-checkpoint comparison of the [checkpoint panel](MODEL-SAMPLE.md) has not been run. The commands below describe its stages.

Use the [checkpoint driver](crossed_checkpoint.py) after both anchors have complete assessment reports for the two recording pools. Its first stage verifies those reports and records the event tables, native measures, candidate vocabulary, parser forecasts, and fit manifest that the subsequent stages must use.

```sh
python -m examples.recordings.neural.crossed_checkpoint anchor-gate \
  --workspace "$study" --anchor-reports "$anchor_assessments"/*.json \
  --eeg "$recordings"/eeg-* --meg "$recordings"/meg-* --pool "$pool" \
  --candidates "$candidates" --parser-probabilities "$formal_candidates" \
  --measures-root "$measures" --dtype bfloat16
```

Run `weights`, `scores`, and `development` with the same workspace and `--model` followed by the identifiers for a checkpoint batch. If weights were scored in more than one shard, run `merge-weights` before `scores`. Run `freeze-development` and then `assessment` using the same batch. These stages keep raw-surprisal tables separate from the recording directories and fit a raw arm only for causal checkpoints. The `report` stage takes the anchor development reports in `--anchor-development-reports` and verifies complete development and assessment results for the pinned panel. Each stage can run as its own scheduler job using the same shared workspace.

The [neural guide](README.md) describes the response model that all of these fits share, and the [replication guide](../REPRODUCE.md) covers the benchmark fits that precede the factorial comparisons.
