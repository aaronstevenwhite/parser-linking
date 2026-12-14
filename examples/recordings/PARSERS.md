# Parser readouts

The recording analyses ask whether the state of an incremental parser predicts a response. That question needs numbers attached to words: a *readout* is a scalar computed from the parser at one word of one presentation. Two properties of a readout matter to a response model beyond its value. The first is what it summarizes, e.g. the operations a word triggered or the spread of weight over competing analyses. The second is what evidence it requires, since a quantity that depends on the current word cannot affect a response before that word has been perceived.

We use two parsers of [Minimalist Grammars](https://en.wikipedia.org/wiki/Minimalist_grammar) (MGs; [Stabler, 1997](https://doi.org/10.1007/BFb0052152)). The pooled analyses use a causal feature-based parser that maintains a weighted beam of analyses, and their readouts summarize that beam before and after each scan. The count-based pilots can instead use the public ParsePort parser, which generates one MG term for the prefix ending at each word. We describe each parser and its readouts, then the lexical surprisal control, and then the treatment of failed and truncated scans.

Both parsers run through the [parser adapter](shared/parser_features.py), which reads `events.tsv` from a [prepared recording](MAPPING.md#local-repository) and writes `parser_features.tsv` keyed by `run_id` and `word_id`. The adapter uses the sentence boundaries and word order in the event table and strips punctuation at the edges of each word. It parses a repeated sentence once and copies the readouts to each occurrence, so each occurrence retains its own timing.

## Causal feature-based parser

We use the text-trained FeatureMG parser from the TRF study for the recording examples. Its lexical model fine-tunes SmolLM2-360M ([Allal et al., 2025](https://doi.org/10.48550/arXiv.2502.02737)) for 6,000 updates on 141,923 training rows, including 38 directly annotated MG derivations. For the derived training rows, the corpus preparation projects headed constituent trees to MG feature sequences.

The lexical model predicts MG feature sequences from the observed words, and the parser uses these scores in a beam of QVR-checked derivations. Let $B_{t}$ be the set of analyses retained after the scan of word $w_t$, with weights $\omega_t(a)>0$, and let

$$
\pi_t(a)=\frac{\omega_t(a)}{M_t},\qquad M_t=\sum_{a\in B_t}\omega_t(a), \tag{1}
$$

be the normalized weights and the retained mass. The count readouts are the expected numbers of Merge and Move steps taken at the scan of $w_t$, $\sum_{a\in B_t}\pi_t(a)\,n_{\mathrm{Merge}}(a,t)$ and likewise for Move. Alongside these counts, the worked examples consider the five quantities in the table. The first two read the beam $B_{t-1}$ as it stood before the scan of $w_t$, and the last three read the scan itself.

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

The update readout resembles a [surprisal](https://en.wikipedia.org/wiki/Information_content) ([Hale, 2001](https://doi.org/10.3115/1073336.1073357); [Levy, 2008](https://doi.org/10.1016/j.cognition.2007.05.006)), since it is a difference of log prefix masses. But the masses in (2) are sums over a pruned beam, so the difference may be negative and depends on the search budget. Its interpretation thus differs from the surprisal of a word under a normalized language model, which the [lexical control](#lexical-surprisal) supplies separately.

For speech, the evidence column fixes where a response model may place a readout. A measure whose evidence includes the current word belongs at that word's offset, and a measure of the previous beam is available from the previous word's offset onward. The [source model](neural/neural_models.qvr.md#lag-basis-and-design-matrix) states the anchors that the pooled fits use.

### Reference inputs

The benchmark reports use the SmolLM2 encoder at revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. The parser retains 12 beam states, with at most 24 expansions, 36 epsilon steps, 32 shortlisted lexical tags, and 16 POS-backoff tags. The fitted checkpoint and lexicon are external inputs, and their SHA-256 digests identify the exact pair used for the reported scores.

| Input | SHA-256 |
| --- | --- |
| Causal checkpoint after update 6,000 | `939f3f709182ecafd1b082ea7a6eab6947523f1cea5963a33a40a8b7c22a484e` |
| Fitted lexicon | `33fed0a6bdbfb811d5b99e59a6fb5f1159f70a60f54800ba76c3a95d575561cf` |

The adapter reads a causal checkpoint from `trf-tenure train` and the lexicon from the same training run. Generation of the ordinary predictors used Quivers 0.79.2 at `e0b843452c27386a799ac138d04be50c918d931a`. The richer readouts used Quivers 0.79.4 at `27bf1ac14e896c21da752dcfaa2baa315ce3b401` and the FeatureMG source archive with SHA-256 `6f738fd8fcf262b39db09c97633580904e1725d2942c85e39922d2588a3d3f32`. That archive's `parse_aligned_words` accepts `state_summaries` and `dependency_readouts` for `--rich` and `scan_alternatives` for the factorial observer.

The checkpoint, fitted lexicon, and FeatureMG source archive require separate access, and some of the original training corpora are distributed under third-party licenses. The predictor archives described in the [replication guide](REPRODUCE.md#fetch-the-predictor-archives) allow a refit from the frozen features when the original training inputs are unavailable. Use a separate environment for predictor generation, so that the response fits can use the released Quivers runtime.

```sh
python -m examples.recordings.shared.parser_features "$RECORDING" \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
```

Add `--rich` to write the richer state readouts with this backend.

## Public ParsePort model

ParsePort releases a BART-base model ([Lewis et al., 2020](https://doi.org/10.18653/v1/2020.acl-main.703)) trained on about 80,000 MGBank derivations ([model description](https://parseport.hum.uu.nl/minimalist-parser/about); [release instructions](https://github.com/CentreForDigitalHumanities/parseport)). The model maps a string to one MG term, so we obtain word-by-word readouts by parsing prefixes. To predict a readout at *the committee met*, we give the model those three words; at *the committee*, we give it only the first two. The adapter counts the Merge and Move operations in the single term for each prefix, and it checks that the brackets balance, that Merge and Move have the required arity, and that the multiset of overt lexical items matches the prefix.

```sh
python -m pip install torch 'transformers>=4.57,<6'
curl --fail --location https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz \
  --output parseport-model.tar.gz
python -m examples.recordings.shared.parser_features "$RECORDING" \
  --backend parseport --checkpoint parseport-model.tar.gz
```

The adapter verifies the model archive and loads a pinned BART tokenizer. Each invocation accepts multiple recording directories. Use `--cache` to choose where the encoder files are read or stored, and `--device` to select `cpu`, `cuda`, or `mps`.

A count from this parser differs in kind from a count in (2). The term for a prefix is a complete analysis of that prefix taken as a whole input, and the terms for successive prefixes need not extend one another. The count at a word is thus the size of a re-analysis and not the number of steps an incremental parser took at that word.

## Lexical surprisal

A structural readout might predict a response only because it covaries with how predictable the word is. The lexical comparison thus scores each word under GPT-2 given its preceding words in the same sentence. If word $w$ has subword tokens $x_1,\dots,x_n$ and the preceding context has tokens $c$, its surprisal is

$$
s(w)=-\sum_{j=1}^{n}\log p\big(x_j\mid \langle\mathrm{bos}\rangle,\,c,\,x_1,\dots,x_{j-1}\big) \tag{3}
$$

in nats. The beginning-of-stream token conditions the first subword of each sentence, so a word at a sentence boundary receives a probability under the same model.

```sh
python -m examples.recordings.shared.word_surprisal "$RECORDING"
```

The [surprisal scorer](shared/word_surprisal.py) writes `word_surprisal.tsv` and a provenance file keyed to the same event table. The quantity in (3) requires the current word, and it can be included in both members of a comparison that tests an additional structural predictor.

## Failures and truncation

A beam search can fail at a word, and a generator can reach its length limit. A word receives zero operation counts and `parser_failed=1` if the current scan fails, though quantities that use the previous beam can still be observed. We encode unavailable values as zero and include the failure indicator alongside the readouts, which allows failed scans to shift the fitted response by their own coefficient and keeps the zeros from being read as small values of the readout. The `parser_search_truncated` column marks scans cut short by the FeatureMG search budget or prefixes cut short by the ParsePort generation limit. The provenance file records how the counts were computed and gives hashes for the model and the joined tables.

The [behavioral](behavioral/README.md) and [neural](neural/README.md) guides describe the models that read these tables, and the [factorial design](neural/FACTORIAL.md) defines a larger family of readouts over the same beam.

## References

- Allal, L. B., Lozhkov, A., Bakouch, E., Blázquez, G. M., Penedo, G., Tunstall, L., Marafioti, A., Kydlíček, H., Lajarín, A. P., Srivastav, V., Lochner, J., Fahlgren, C., Nguyen, X.-S., Fourrier, C., Burtenshaw, B., Larcher, H., Zhao, H., Zakka, C., Morlon, M., Raffel, C., von Werra, L., & Wolf, T. (2025). SmolLM2: When smol goes big. Data-centric training of a small language model. *arXiv*. [doi:10.48550/arXiv.2502.02737](https://doi.org/10.48550/arXiv.2502.02737)
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
- Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., & Zettlemoyer, L. (2020). BART: Denoising sequence-to-sequence pre-training for natural language generation, translation, and comprehension. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 7871–7880. [doi:10.18653/v1/2020.acl-main.703](https://doi.org/10.18653/v1/2020.acl-main.703)
- Stabler, E. (1997). Derivational minimalism. In C. Retoré (Ed.), *Logical aspects of computational linguistics* (Lecture Notes in Computer Science, Vol. 1328, pp. 68–95). Springer. [doi:10.1007/BFb0052152](https://doi.org/10.1007/BFb0052152)
