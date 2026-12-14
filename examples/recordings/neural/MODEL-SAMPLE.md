# Checkpoints for the crossed neural fits

The [factorial design](FACTORIAL.md#the-100-model-crossing) asks whether the gain from a parser measure depends on the language model whose expectations it is compared with. An answer for two models says little about model properties, since two models differ in size, architecture, and training at once. Attributing a difference to one property requires a sample in which that property varies while the others overlap, and the sample has to be fixed before its results are seen. The [provisional panel](model-sample.json) is that sample: it records 100 checkpoint identities ahead of the factorial assessment. This guide describes its composition, the three settings in which it supports a comparison between model properties, and the contrasts that its design can and cannot estimate.

## Composition

We start from a pinned inventory of language-model checkpoints, whose source commit and file digests the manifest records. We retain 91 checkpoints from that inventory and add nine, and the manifest gives the reason for each omission. We verified the immutable repository revisions against Hugging Face, though the inherited parameter counts and training budgets are approximate. The realized panel requires a successful scorer and tokenizer check for each revision.

The table counts the checkpoints by training objective and architecture.

| Objective | Dense Transformer | Mixture of experts | State space | Hybrid | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causal | 54 | 6 | 6 | 4 | 70 |
| Masked | 30 | 0 | 0 | 0 | 30 |

The two anchors are GPT-2 Small and OLMo 2 1B ([OLMo Team et al., 2024](https://doi.org/10.48550/arXiv.2501.00656)). Both must have complete measure, projection, and recording comparisons before the next checkpoints are scored. The first eight checkpoints after the anchors exercise the scoring path for dense, state-space, mixture-of-experts, hybrid, and masked models.

Two scoring conventions keep the conditioning text comparable across the panel. For instruction-tuned models, the primary analysis scores the same plain transcript given to the base checkpoint; a chat template would change the conditioning text and constitutes a separate analysis. For a masked model, each query places a mask after the observed prefix and any preceding candidate subtokens. We normalize the resulting word weights over the same candidate vocabulary as for causal models, as the [run guide](FACTORIAL-RUNS.md#common-candidate-scores) describes.

The public Hub metadata reports access gates for 14 entries, and the manifest records the gates. Each run receipt must record whether the loader and tokenizer passed the common scoring protocol. This preserves the record of failed comparisons and of any subsequent changes to the panel.

## Three matched comparisons

We examine differences attributable to model properties in three settings.

First, the Pythia 410M and 1.4B checkpoints ([Biderman et al., 2023](https://doi.org/10.48550/arXiv.2304.01373)) at 16,000, 64,000, and 143,000 steps test how the same measure comparisons change with training budget. Each size uses its own training trajectory and sees the same data in the same order as the other size ([Pythia 1.4B model card](https://huggingface.co/EleutherAI/pythia-1.4b#training-procedure)).

Second, we compare models at successive stages of post-training, including the base, supervised fine-tuning, direct preference optimization, and reinforcement learning with verifiable rewards checkpoints for OLMo 2 1B ([model card](https://huggingface.co/allenai/OLMo-2-0425-1B#model-description); [post-training stages](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct)).

Third, we compare model classes at overlapping sizes, including Pythia and Mamba ([Gu & Dao, 2023](https://doi.org/10.48550/arXiv.2312.00752)) pairs at four scales. This last comparison still varies the training procedure across classes, so a difference between the classes cannot be attributed to the architecture alone.

## Estimability

A sample supports a comparison only if its design separates the property of interest from the others. Let $X\in\mathbb R^{n\times p}$ be the design matrix of a between-checkpoint model, with one row per checkpoint and one column per coefficient. A contrast $c^\top\beta$ of the coefficients is estimable exactly when $c$ lies in the [row space](https://en.wikipedia.org/wiki/Row_and_column_spaces) of $X$, that is, when

$$
c^\top v=0\quad\text{for every } v \text{ with } Xv=0. \tag{1}
$$

When $\operatorname{rank}X<p$, the null space is nontrivial, and the contrasts that fail (1) are confounded in this sample whatever the responses turn out to be.

The causal design with an intercept, log total parameter count, and the main effects and size interactions for architecture, post-training, position, attention, and openness has rank 22 of 26. In the masked panel, the corresponding design with position, attention, and openness has rank 9 of 12. Four and three directions, respectively, are thus not identified.

The composition of the panel accounts for the deficiencies. The masked panel has one architecture and one training stage, and its five rotary position checkpoints are also its five fully open checkpoints. In the causal panel, only dense models provide reasoning checkpoints, and all six pure state-space checkpoints have neither attention nor positional embeddings. Mamba contributes five sizes, Falcon-Mamba one, and each hybrid lineage two.

We thus use within-lineage contrasts and reduced between-lineage models. Successive checkpoints on one Pythia trajectory vary training exposure at a fixed size, whereas comparing Pythia sizes at the same step holds training exposure and data order fixed, with any size-dependent training choices still in place.

The [factorial design](FACTORIAL.md#the-100-model-crossing) states the comparisons fitted within each checkpoint, and the [run guide](FACTORIAL-RUNS.md#additional-checkpoints) gives the stages that score a batch of checkpoints from this panel.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). Pythia: A suite for analyzing large language models across training and scaling. *arXiv*. [doi:10.48550/arXiv.2304.01373](https://doi.org/10.48550/arXiv.2304.01373)
- Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv*. [doi:10.48550/arXiv.2312.00752](https://doi.org/10.48550/arXiv.2312.00752)
- OLMo Team, Walsh, P., Soldaini, L., Groeneveld, D., Lo, K., Arora, S., Bhagia, A., Gu, Y., Huang, S., Jordan, M., Lambert, N., Schwenk, D., Tafjord, O., Anderson, T., Atkinson, D., Brahman, F., Clark, C., Dasigi, P., Dziri, N., ... Hajishirzi, H. (2024). 2 OLMo 2 furious. *arXiv*. [doi:10.48550/arXiv.2501.00656](https://doi.org/10.48550/arXiv.2501.00656)
