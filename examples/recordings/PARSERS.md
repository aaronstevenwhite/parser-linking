# Parser readouts

The pooled recording analyses use measures of the beam before and after each scan in a causal feature-based Minimalist Grammar (MG) parser. These measures characterize the hypotheses available at a word, their relative weights, and how they change when the parser scans the word. The count-based pilots can also use Utrecht's publicly released parser, which generates an MG term for the prefix ending at that word.

Both adapters read `events.tsv` from a prepared recording and write `parser_features.tsv` keyed by `run_id` and `word_id`. The script uses the sentence boundaries and word order in the event table and strips punctuation at the edges of each word. It parses a repeated sentence once and copies the readouts to each occurrence, so each occurrence can retain its own timing.

## Causal feature-based parser

We use the text-trained FeatureMG parser from the TRF study for the recording examples. Its lexical model fine-tunes SmolLM2-360M for 6,000 updates on 141,923 training rows, including 38 directly annotated MG derivations. For the derived training rows, the corpus preparation projects headed constituent trees to MG feature sequences.

The lexical model predicts MG feature sequences from the observed words. The parser uses these scores in a beam of QVR-checked derivations. Alongside expected Merge and Move counts, the worked examples consider the five quantities in the table. Their availability depends on which scan's state they read.

| Predictor | Quantity | Evidence required |
| --- | --- | --- |
| `parser_prefix_entropy` | Shannon entropy of normalized weights over the retained analyses before this scan | Through the previous word |
| `parser_pending_predictions` | Expected number of outstanding predictions in the same beam | Through the previous word |
| `parser_update_nll` | Log mass of the previous beam minus log mass of the analyses retained at this scan | Through the current word |
| `parser_tag_entropy` | Shannon entropy of the trained classifier's distribution over lexical feature strings at this word | Through the current word |
| `parser_parse_depth` | Expected length of the analysis address at which the parser scanned this word | Through the current word |

The beam mass difference may be signed and depends on the search budget. Its interpretation thus differs from the surprisal of a word under a normalized lexical language model. For speech, a response model can place a measure whose evidence includes the current word at its offset, and a measure of the previous beam at the next word's onset.

The benchmark reports use the SmolLM2 encoder at revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. The parser retains 12 beam states, with at most 24 expansions, 36 epsilon steps, 32 shortlisted lexical tags, and 16 POS-backoff tags. The fitted checkpoint and lexicon are external inputs. Their SHA-256 digests identify the exact pair used for the reported scores.

| Input | SHA-256 |
| --- | --- |
| Causal checkpoint after update 6,000 | `939f3f709182ecafd1b082ea7a6eab6947523f1cea5963a33a40a8b7c22a484e` |
| Fitted lexicon | `33fed0a6bdbfb811d5b99e59a6fb5f1159f70a60f54800ba76c3a95d575561cf` |

The adapter reads a causal checkpoint from `trf-tenure train` and the lexicon from the same training run. Generation of the ordinary predictors used Quivers 0.79.2 at `e0b843452c27386a799ac138d04be50c918d931a`. The richer readouts used Quivers 0.79.4 at `27bf1ac14e896c21da752dcfaa2baa315ce3b401` and the FeatureMG source archive with SHA-256 `6f738fd8fcf262b39db09c97633580904e1725d2942c85e39922d2588a3d3f32`. That archive's `parse_aligned_words` accepts `state_summaries` and `dependency_readouts` for `--rich` and `scan_alternatives` for the factorial observer.

The checkpoint, fitted lexicon, and FeatureMG source archive require separate access. Some of the original training corpora are distributed under third-party licenses. The predictor archives described in the [replication guide](REPRODUCE.md) allow a refit from the frozen features if the original training inputs are unavailable. Use a separate environment for predictor generation so that the response fits can use the workspace runtime.

```sh
python -m examples.recordings.shared.parser_features "$RECORDING" \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
```

## Public ParsePort model

ParsePort releases a BART-base model trained on about 80,000 MGBank derivations. To predict a readout at *the committee met*, we give the model those three words. At *the committee*, we give it only the first two. The adapter counts operations in the single term for each prefix. It checks that the brackets balance, that Merge and Move have the required arity, and that the multiset of overt lexical items matches the prefix. [ParsePort model description](https://parseport.hum.uu.nl/minimalist-parser/about) · [Release instructions](https://github.com/CentreForDigitalHumanities/parseport)

```sh
python -m pip install torch 'transformers>=4.57,<6'
curl --fail --location https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz \
  --output parseport-model.tar.gz
python -m examples.recordings.shared.parser_features "$RECORDING" \
  --backend parseport --checkpoint parseport-model.tar.gz
```

The public adapter verifies the model archive and loads a pinned BART tokenizer. Each invocation accepts multiple recording directories. Use `--cache` to choose where the encoder files are read or stored, and `--device` to select CPU, CUDA, or Apple MPS.

## Lexical surprisal

The lexical comparison scores each normalized word under GPT-2 given its preceding words in the same sentence. We sum the negative log probabilities of its subword tokens in nats. A beginning-of-stream token conditions the first subword of each sentence, so a word at a sentence boundary receives a probability under the same model.

```sh
python -m examples.recordings.shared.word_surprisal "$RECORDING"
```

This produces an independent `word_surprisal.tsv` and provenance file keyed to the same event table. The lexical comparison assumes access to the current word and can be included in both members of a test for an additional structural predictor.

## Failures and truncation

A word receives zero operation counts and `parser_failed=1` if the current scan fails. Quantities that use the previous beam can still be observed. We encode unavailable values as zero and include the failure indicator alongside the readouts to allow failed scans to shift the fitted response. The `parser_search_truncated` column marks scans cut short by the FeatureMG search budget or prefixes cut short by the ParsePort generation limit. The provenance file records how the counts were computed and gives hashes for the model and the joined tables.
