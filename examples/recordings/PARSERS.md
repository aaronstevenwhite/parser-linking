# Parser readouts

At each word, we ask how many Merge and Move operations the parser assigns to the input it has observed. The causal feature-based Minimalist Grammar (MG) parser reports counts at its current scan. We also provide an adapter for Utrecht's publicly released parser, which generates an MG term for the prefix ending at that word.

Both adapters read `events.tsv` from a prepared recording and write `parser_features.tsv` keyed by `run_id` and `word_id`. The script uses the sentence boundaries and word order in the event table and strips punctuation at the edges of each word. It parses a repeated sentence once and copies the readouts to each occurrence, so each occurrence can retain its own timing.

## Causal feature-based parser

We use the text-trained FeatureMG parser from the TRF study for the recording examples. Its lexical model fine-tunes SmolLM2-360M for 6,000 updates on 141,923 training rows, including 38 directly annotated MG derivations. For the derived training rows, the corpus preparation projects headed constituent trees to MG feature sequences.

The lexical model predicts MG feature sequences from the observed words. The parser uses these scores in a beam of QVR-checked derivations. The two readouts are the beam-weighted expected numbers of Merge and Move operations at the current scan.

The adapter needs an installed `trf_tenure`, a causal checkpoint from `trf-tenure train`, and the matching `lexicon.json`. Train and export these files in the parser's own environment. Keep the fitted coefficients and recording artifacts in a separate environment if the parser and response model use different Quivers versions.

```sh
python examples/recordings/parser_features.py "$RECORDING" \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
```

## Public ParsePort model

ParsePort releases a BART-base model trained on about 80,000 MGBank derivations. To predict a readout at *the committee met*, we give the model those three words. At *the committee*, we give it only the first two. The adapter counts operations in the single term for each prefix. It checks that the brackets balance, that Merge and Move have the required arity, and that the multiset of overt lexical items matches the prefix. [ParsePort model description](https://parseport.hum.uu.nl/minimalist-parser/about) · [Release instructions](https://github.com/CentreForDigitalHumanities/parseport)

```sh
python -m pip install torch 'transformers>=4.57,<6'
curl --fail --location https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz \
  --output parseport-model.tar.gz
python examples/recordings/parser_features.py "$RECORDING" \
  --backend parseport --checkpoint parseport-model.tar.gz
```

The public adapter verifies the model archive and loads a pinned BART tokenizer. Each invocation accepts multiple recording directories. Use `--cache` to choose where the encoder files are read or stored, and `--device` to select CPU, CUDA, or Apple MPS.

## Failures and truncation

A word receives zero operation counts and `parser_failed=1` if it has no usable parser readout. Include the indicator alongside the counts to allow unavailable readouts to shift the fitted response. The `parser_search_truncated` column marks scans cut short by the FeatureMG search budget or prefixes cut short by the ParsePort generation limit. The provenance file records how the counts were computed and gives hashes for the model and the joined tables.
