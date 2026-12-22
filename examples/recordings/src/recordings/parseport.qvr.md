---
title: "The public ParsePort model"
description: "The publicly released ParsePort parser, a BART-base model trained on MGBank derivations, and its use as a source of parser readouts."
---

## Public ParsePort model

ParsePort releases a BART-base model ([Lewis et al., 2020](https://doi.org/10.18653/v1/2020.acl-main.703)) trained on about 80,000 MGBank derivations ([model description](https://parseport.hum.uu.nl/minimalist-parser/about); [release instructions](https://github.com/CentreForDigitalHumanities/parseport)). The model maps a string to one MG term, so the adapter obtains word-by-word readouts by parsing prefixes. For the readout at *met* in *the committee met*, the model receives those three words, and for the readout at *committee* it receives only the first two. The adapter counts the Merge and Move operations in the single term for each prefix, and it checks that the brackets balance, that Merge and Move have the required arity, and that the multiset of overt lexical items matches the prefix. The following commands install the inference dependencies, download the model archive, and parse one prepared recording.

```sh
python -m pip install torch 'transformers>=4.57,<6'
curl --fail --location https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz \
  --output parseport-model.tar.gz
python -m examples.recordings.benchmarks.shared.parser_features "$RECORDING" \
  --backend parseport --checkpoint parseport-model.tar.gz
```

The adapter verifies the model archive and loads a pinned BART tokenizer. Each invocation accepts multiple recording directories. Use `--cache` to choose where the encoder files are read or stored, and `--device` to select `cpu`, `cuda`, or `mps`.

A count from this parser differs in kind from the expected counts of the causal parser. The term for a prefix is a complete analysis of that prefix taken as a whole input, and the terms for successive prefixes need not extend one another. The count at a word is thus the number of operations in an analysis of the whole prefix. It does not give the number of steps that an incremental parser took at that word.

## Lexical surprisal

A structural readout might predict a response only because it covaries with how predictable the word is. The lexical comparison thus scores each word under GPT-2 given its preceding words in the same sentence. If word $w$ has subword tokens $x_1,\dots,x_n$ and the preceding context has tokens $c$, its surprisal is

$$
s(w)=-\sum_{j=1}^{n}\log p\big(x_j\mid \langle\mathrm{bos}\rangle,\,c,\,x_1,\dots,x_{j-1}\big) \tag{3}
$$

in nats. The beginning-of-stream token conditions the first subword of each sentence, so a word at a sentence boundary receives a probability under the same model. The following command scores the words of one prepared recording.

```sh
python -m examples.recordings.benchmarks.shared.word_surprisal "$RECORDING"
```

The [surprisal scorer](../../benchmarks/shared/word_surprisal.py) writes `word_surprisal.tsv` and a provenance file keyed to the same event table. The quantity in (3) requires the current word, and it can be included in both members of a comparison that tests an additional structural predictor.

## Failures and truncation

A beam search can fail at a word, and a generator can reach its length limit. A word receives zero operation counts and `parser_failed=1` if the current scan fails, though quantities that use the previous beam can still be observed. The adapter encodes unavailable values as zero, and the response models include the failure indicator alongside the readouts. Failed scans thus shift the fitted response by their own coefficient, and their zeros are not fitted as small values of the readout. The `parser_search_truncated` column marks scans cut short by the FeatureMG search budget or prefixes cut short by the ParsePort generation limit. The provenance file records how the counts were computed and gives hashes for the model and the joined tables.

The [behavioral](behavioral.qvr.md) and [neural](neural.qvr.md) guides describe the models that read these tables, and the [factorial design](neural/factorial.qvr.md) defines a larger family of readouts over the same beam.
