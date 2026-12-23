---
title: "Parser readouts"
description: "The parsers that supply numbers attached to words for the recording analyses, and the readouts taken from each."
---

The recording analyses test, for each recording, whether the state of an incremental parser predicts a response, and for this test they need word-level predictors. We refer to a scalar computed from the parser at one word of one presentation as a *readout*.

Beyond its value, two properties of a readout constrain a response model. The first is what the readout summarizes, e.g. the operations a word triggered or the spread of weight over competing analyses. The second is what evidence it requires, since a quantity that depends on the current word cannot affect a response before that word has been perceived.

The examples use two parsers of [Minimalist Grammars](https://en.wikipedia.org/wiki/Minimalist_grammar) (MGs; [Stabler, 1997](https://doi.org/10.1007/BFb0052152)). The pooled analyses use a causal feature-based parser that maintains a weighted beam of analyses, and their readouts summarize that beam before and after each scan. The count-based pilots can use the public ParsePort parser, which generates one MG term for the prefix ending at each word.

The sections below describe the causal parser, its readouts, its accuracy, and its training. [The public ParsePort model](parseport.qvr.md) describes the second parser, the lexical surprisal control, and the treatment of failed and truncated scans.

Both parsers run through the [parser adapter](../../benchmarks/shared/parser_features.py), which reads `events.tsv` from a [prepared recording](mapping.qvr.md#local-repository) and writes `parser_features.tsv` keyed by `run_id` and `word_id`. Its [event module](../../benchmarks/shared/parser_events.py) reads the events and writes the table, and the two parsers have one backend module each ([FeatureMG](../../benchmarks/shared/trf_backend.py), [ParsePort](../../benchmarks/shared/parseport_backend.py)). The entry module imports both backends, so a run with either `--backend` requires PyTorch, Transformers, and `trf_tenure` to be importable.

The adapter uses the sentence boundaries and word order in the event table, folds the case of each word, and strips punctuation at its edges. It parses a repeated sentence once and copies the readouts to each occurrence, and each occurrence retains its own timing in the event table. Every word that a parser reads has a value for each measure that its backend declares, and the adapter stops with an error when a declared measure is missing.

## Causal feature-based parser

The causal parser is FeatureMG, a beam-search MG parser in the `trf_tenure` Python package, which has no public release. Its source, checkpoint, and lexicon are the external inputs listed under [reference inputs](#reference-inputs).

The recording examples use a FeatureMG model trained on text. Its lexical model fine-tunes SmolLM2-360M ([Allal et al., 2025](https://doi.org/10.48550/arXiv.2502.02737)) on 141,923 training rows, including 38 directly annotated MG derivations. For the derived training rows, the corpus preparation projects headed constituent trees to MG feature sequences. The [training instructions](#train-the-parser) give the corpora, the commands, and the settings.

The lexical model predicts MG feature sequences from the observed words, and the parser uses these scores in a beam of QVR-checked derivations. Let $B_{t}$ be the set of analyses retained after the scan of word $w_t$, with weights $\omega_t(a)>0$, and let

$$
\pi_t(a)=\frac{\omega_t(a)}{M_t},\qquad M_t=\sum_{a\in B_t}\omega_t(a), \tag{1}
$$

be the normalized weights and the retained mass. The count readouts are the expected numbers of Merge and Move steps taken at the scan of $w_t$, that is, $\sum_{a\in B_t}\pi_t(a)\,n_{\mathrm{Merge}}(a,t)$ and likewise for Move. Alongside these counts, the worked examples consider the five quantities in the following table, which gives the evidence each requires.

The first two read the beam $B_{t-1}$ as it stood before the scan of $w_t$, and the last three read the scan itself.

| Predictor | Quantity | Evidence required |
| --- | --- | --- |
| `parser_prefix_entropy` | Shannon entropy of normalized weights over the retained analyses before this scan | Through the previous word |
| `parser_pending_predictions` | Expected number of outstanding predictions in the same beam | Through the previous word |
| `parser_update_nll` | Log mass of the previous beam minus log mass of the analyses retained at this scan | Through the current word |
| `parser_tag_entropy` | Shannon entropy of the trained classifier's distribution over lexical feature strings at this word | Through the current word |
| `parser_parse_depth` | Expected length of the analysis address at which the parser scanned this word | Through the current word |

In the notation of (1), with $q(a)$ the number of outstanding predictions of analysis $a$, $c_t(f)$ the classifier's probability of feature string $f$ at $w_t$, and $d_t(a)$ the length of the address at which $a$ scanned $w_t$, the five readouts are

$$
\begin{aligned}
\text{prefix entropy}&: -\sum_{a\in B_{t-1}}\pi_{t-1}(a)\log\pi_{t-1}(a), &
\text{pending predictions}&: \sum_{a\in B_{t-1}}\pi_{t-1}(a)\,q(a),\\
\text{update}&: \log M_{t-1}-\log M_t, &
\text{tag entropy}&: -\sum_f c_t(f)\log c_t(f),\\
\text{parse depth}&: \sum_{a\in B_t}\pi_t(a)\,d_t(a).
\end{aligned} \tag{2}
$$

The entropies are [Shannon entropies](https://en.wikipedia.org/wiki/Entropy_(information_theory)) in nats. The FeatureMG runtime computes these quantities, and the adapter reads them from its output.

The update readout resembles a [surprisal](https://en.wikipedia.org/wiki/Information_content) ([Hale, 2001](https://doi.org/10.3115/1073336.1073357); [Levy, 2008](https://doi.org/10.1016/j.cognition.2007.05.006)), since it is a difference of log prefix masses. But the masses in (2) are sums over a pruned beam, so the difference may be negative and depends on the search budget. It is thus not the surprisal of a word under a normalized language model, which the [lexical control](parseport.qvr.md#lexical-surprisal) computes separately.

For speech, the evidence column determines where a response model may place a readout. A measure whose evidence includes the current word belongs at that word's offset, and a measure of the previous beam is available from the previous word's offset onward. The [source model](neural/meeg_models.qvr.md#lag-basis-and-design-matrix) states the anchors that the pooled fits use.

### Reference inputs

The benchmark reports use the SmolLM2 encoder at revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. The parser retains 12 beam states, with at most 24 expansions, 36 epsilon steps, 32 shortlisted lexical tags, and 16 POS-backoff tags. The fitted checkpoint and lexicon are external inputs, and the SHA-256 digests in the following table identify the pair used for the reported scores.

| Input | SHA-256 |
| --- | --- |
| Causal checkpoint, update 6,000 of the second epoch | `939f3f709182ecafd1b082ea7a6eab6947523f1cea5963a33a40a8b7c22a484e` |
| Fitted lexicon | `33fed0a6bdbfb811d5b99e59a6fb5f1159f70a60f54800ba76c3a95d575561cf` |

The adapter reads a causal checkpoint written by the package's `trf-tenure train` command and the lexicon from the same training run. Generation of the ordinary predictors, which the adapter writes by default, used Quivers 0.79.2 at `e0b843452c27386a799ac138d04be50c918d931a`. The richer readouts, which it writes with `--rich`, used Quivers 0.79.4 at `27bf1ac14e896c21da752dcfaa2baa315ce3b401` and the FeatureMG source archive with SHA-256 `6f738fd8fcf262b39db09c97633580904e1725d2942c85e39922d2588a3d3f32`. That archive's `parse_aligned_words` accepts `state_summaries` and `dependency_readouts` for `--rich` and `scan_alternatives` for the factorial observer.

The checkpoint, fitted lexicon, and FeatureMG source archive are not public, and the corpora behind the checkpoint and lexicon are distributed under third-party licenses. Every fit of this example can be replicated without them, since the predictors they produced are public. The commands that use them record how the predictors were computed. The following table states what each set of inputs allows.

| Inputs at hand | What can be replicated |
| --- | --- |
| None of the three | Every fit of this example, from the [predictor archives](reproduce.qvr.md#fetch-the-predictor-archives), and the count-based pilots with new predictors from [ParsePort](parseport.qvr.md#public-parseport-model) |
| Source archive, checkpoint, and lexicon | The predictor tables, by the steps under [Regenerate the parser predictors](reproduce.qvr.md#regenerate-the-parser-predictors) |
| Source archive and the licensed corpora | A new checkpoint and lexicon, by the steps under [Train the parser](#train-the-parser) |

### Accuracy of the parser

The predictors depend on the analyses that the parser finds, and thus on how well the parser recovers held-out analyses. On 388 development sentences, the classifier ranks the annotated feature sequence of a word first for 76% of the words. The same sentences were used to choose the checkpoint, so this figure may be optimistic.

We also ran the parser with the search settings above on 134 test sentences that were not used in training or selection. The following table gives, by sentence length, the number of sentences for which the parser returned a complete derivation, that is, one that covers the whole sentence.

| Test sentences | Sentences | Complete derivations |
| --- | ---: | ---: |
| Projected from the Penn Treebank, 1 to 10 words | 21 | 20 |
| 11 to 20 words | 45 | 18 |
| 21 to 30 words | 40 | 9 |
| 31 words or more | 22 | 3 |
| Annotated relative clause derivations | 6 | 0 |

The parser thus completes 50 of the 128 treebank sentences. Within those 50, it assigns the annotated feature sequence to 610 of 729 words, and it does so for every word in 16 sentences. It completes none of the six annotated relative clauses.

The readouts do not require a complete derivation, because they summarize the beam at each word. On the treebank sentences, the parser scanned 2,585 of the 2,663 words. But the analyses in the beam are often wrong in some respect, especially in long sentences and in sentences with relative clauses. A difference between models in these examples, whether positive or negative, may thus reflect errors of this parser, and it provides no evidence for or against the measures themselves.

The checkpoint comes from a single training run, so the variation of the readouts across training runs is unknown.

### Train the parser

Training takes four corpora from the Linguistic Data Consortium and one public set of derivations. The following table lists what each contributes.

| Source | Contribution |
| --- | --- |
| Penn Treebank 3 ([LDC99T42](https://catalog.ldc.upenn.edu/LDC99T42)) | Constituent trees, projected to MG feature sequences |
| OntoNotes 5.0 ([LDC2013T19](https://catalog.ldc.upenn.edu/LDC2013T19)) | Constituent trees from further genres, projected in the same way |
| CCGbank ([LDC2005T13](https://catalog.ldc.upenn.edu/LDC2005T13)) | Supertags for an auxiliary classifier |
| Penn Treebank coordination annotation ([LDC2015T08](https://catalog.ldc.upenn.edu/LDC2015T08)) | Labels for an auxiliary classifier of coordinating punctuation |
| MG derivations of the [Evaluating Tenure Online](https://osf.io/8amqp/) project | Directly annotated derivations, 38 of which are training rows |

Run the commands below in the [parser environment](reproduce.qvr.md#regenerate-the-parser-predictors). Set `PTB`, `CCG`, `ONTONOTES`, and `COORDINATION` to the four LDC archives as distributed. The Python program first downloads the derivations together with the listing pages of their folder, since the prepared rows record the address of each source file.

```sh
python - <<'PY'
import json
from pathlib import Path
from urllib.request import urlretrieve

folder = Path("desanto")
(folder / "derivations").mkdir(parents=True, exist_ok=True)
page = (
    "https://api.osf.io/v2/nodes/8amqp/files/osfstorage/"
    "67acd34b4f00795118c5c195/?page%5Bsize%5D=100"
)
number = 0
while page:
    number += 1
    index = folder / f"mg-derivations-index-{number}.json"
    urlretrieve(page, index)
    listing = json.loads(index.read_text(encoding="utf-8"))
    for entry in listing["data"]:
        target = folder / "derivations" / entry["attributes"]["name"]
        urlretrieve(entry["links"]["download"], target)
    page = listing["links"]["next"]
PY
python -m trf_tenure.gold_mg desanto gold-mg.jsonl
python -m trf_tenure.feature_corpus --ptb "$PTB" --ccg "$CCG" \
  --ontonotes "$ONTONOTES" --coordination "$COORDINATION" \
  --gold gold-mg.jsonl --output feature-syntax
python -m trf_tenure.feature_speech feature-syntax feature-speech
```

The last command removes editorial punctuation from the projected derivations. It drops the rows whose projection would be ambiguous without the punctuation, which reduces the training split from 142,086 rows to 141,923, and it writes the lexicon to `feature-speech/lexicon.json`. This preparation involves no fitted parameters, so its files can be checked against the digests in the following table.

| File | SHA-256 |
| --- | --- |
| `gold-mg.jsonl` | `2ec9610c3623c5f4e88ce390f77530d72f385cdc4d0f53311acffb618d52632b` |
| `feature-speech/train.jsonl` | `9ff0f7f28db9854674fce0cc625452d10af621d85c387d530efa9fa2dcb46d00` |
| `feature-speech/dev.jsonl` | `fa41fdfae6545597354e10dd2c83bd05cd04ab3f125dbc7367c10b86e0294bd4` |
| `feature-speech/test.jsonl` | `edc5aefd779f88b53112971e4bcf1d243b38bd93a8666da725423d9b36d2f113` |
| `feature-speech/lexicon.json` | `33fed0a6bdbfb811d5b99e59a6fb5f1159f70a60f54800ba76c3a95d575561cf` |

Part of the training loss compares the annotated feature sequence of a word with the alternatives that the parser could have scanned from the same state. The next two commands compute those alternatives for the 38 annotated derivations and for a sample of 48 projected ones.

```sh
python -m trf_tenure.feature_objective --train gold-mg.jsonl --converted 0 \
  --beam 12 --epsilon-steps 36 --output candidates-direct
python -m trf_tenure.feature_objective --train feature-speech/train.jsonl \
  --converted 48 --no-include-direct --selected-grammar --max-words 24 \
  --beam 12 --epsilon-steps 30 --output candidates-converted
```

The final command fits the lexical model for two epochs from the pinned encoder revision.

```sh
python -m trf_tenure.cli train --encoder HuggingFaceTB/SmolLM2-360M \
  --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 --causal \
  --data feature-speech --output parser \
  --deduction-candidates candidates-direct/candidates.jsonl \
  --deduction-candidates candidates-converted/candidates.jsonl \
  --epochs 2 --batch-size 24 --min-tag 4 --structured-examples 6 \
  --checkpoint-every 500 --validation-rows 384 --seed 112 --device cuda
```

The optimizer is AdamW with weight decay 0.01, a learning rate of $2\times 10^{-5}$ for the encoder, and a rate of $2\times 10^{-4}$ for the classifiers. The annotated derivations are repeated so that they stay represented beside the projected rows, which gives 153,741 sampled rows and 6,406 updates per epoch. Every 500 updates, the command scores the development sample by the proportion of words whose feature sequence the classifier ranks first, and `parser/best.pt` holds the checkpoint with the highest score. The checkpoint used here comes from update 6,000 of the second epoch, after 12,406 updates in all, with a development score of 0.760.

The training run used an NVIDIA A40 GPU, whose arithmetic is not guaranteed to repeat bit for bit. A new run is thus unlikely to reproduce the checkpoint digest, and predictors computed from a new checkpoint can differ from the archived ones.

### Run the parser

Use a separate environment for predictor generation, so that the response fits can use the released Quivers runtime. The following command writes the count readouts and the five readouts in (2) for one prepared recording.

```sh
python -m examples.recordings.benchmarks.shared.trf_features "$RECORDING" \
  --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
```

Add `--rich` to write the richer state readouts with this backend.

## References

- Allal, L. B., Lozhkov, A., Bakouch, E., Blázquez, G. M., Penedo, G., Tunstall, L., Marafioti, A., Kydlíček, H., Lajarín, A. P., Srivastav, V., Lochner, J., Fahlgren, C., Nguyen, X.-S., Fourrier, C., Burtenshaw, B., Larcher, H., Zhao, H., Zakka, C., Morlon, M., Raffel, C., von Werra, L., & Wolf, T. (2025). SmolLM2: When smol goes big. Data-centric training of a small language model. *arXiv*. [doi:10.48550/arXiv.2502.02737](https://doi.org/10.48550/arXiv.2502.02737)
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
- Stabler, E. (1997). Derivational minimalism. In C. Retoré (Ed.), *Logical aspects of computational linguistics* (Lecture Notes in Computer Science, Vol. 1328, pp. 68–95). Springer. [doi:10.1007/BFb0052152](https://doi.org/10.1007/BFb0052152)
