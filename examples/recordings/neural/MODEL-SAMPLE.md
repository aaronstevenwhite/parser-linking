# Checkpoints for the crossed neural fits

The [provisional panel](model-sample.json) records 100 checkpoint identities
before the factorial assessment. We start from the pinned TACL telicity
inventory, add nine checkpoints, and retain 91 from that inventory. The
manifest gives the source revision, input digests, and the reason for each
omission. We verified the immutable repository revisions against Hugging
Face. The inherited parameter counts and training budgets are approximate.
The realized panel requires a successful scorer and tokenizer check for
each revision.

| Objective | Dense Transformer | Mixture of experts | State space | Hybrid | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causal | 54 | 6 | 6 | 4 | 70 |
| Masked | 30 | 0 | 0 | 0 | 30 |

The two anchors are GPT-2 Small and OLMo 2 1B. Both must have complete
measure, projection, and recording comparisons before we score the next
checkpoints. The first eight checkpoints after the anchors exercise the scoring path
for dense, state-space, mixture-of-experts, hybrid, and masked models. For
instruction-tuned models, the primary analysis scores the same plain
transcript given to the base checkpoint. A chat template would change
the conditioning text and constitutes a separate analysis. For a masked model, each query places a mask after the observed prefix and
any preceding candidate subtokens. We normalize the resulting word weights
over the same candidate vocabulary as for causal models.

We examine differences attributable to model properties in three settings.
First, the Pythia 410M and 1.4B checkpoints at 16,000, 64,000, and 143,000
steps test how the same measure comparisons change with training budget.
Each size uses its own training trajectory and sees the same data in the same
order as the other size. Second, we compare models at successive stages of
post-training, including the base, supervised fine-tuning, direct preference
optimization, and reinforcement learning with verifiable rewards checkpoints
for OLMo 2 1B. Third, we compare model classes at overlapping sizes, including
Pythia and Mamba pairs at four scales. This last comparison still varies the
training procedure across classes. [Pythia 1.4B model card](https://huggingface.co/EleutherAI/pythia-1.4b#training-procedure) · [OLMo 2 1B model card](https://huggingface.co/allenai/OLMo-2-0425-1B#model-description) · [OLMo 2 1B post-training stages](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct)

**Estimability.** The causal design with an intercept, log total parameter count,
and the main effects and size interactions for architecture, post-training,
position, attention, and openness has rank 22 of 26. In the masked panel the
corresponding design with position, attention, and openness has rank 9 of 12.
The masked panel has one architecture and training stage. Its five rotary
position checkpoints are also its five fully open checkpoints. In the causal
panel, only dense models provide reasoning checkpoints, and all six pure
state-space checkpoints have neither attention nor positional embeddings.
Mamba contributes five sizes, Falcon-Mamba one, and each hybrid lineage two.
We use within-lineage contrasts and reduced between-lineage models. Successive
checkpoints on one Pythia trajectory vary training exposure at a fixed size.
Comparing Pythia sizes at the same step holds training exposure and data order
fixed, with any size-dependent training choices still in place. [Factorial design](FACTORIAL.md#the-100-model-crossing)

The public Hub metadata reports access gates for 14 entries. The manifest records the gates. Each run receipt must record whether the
loader and tokenizer passed the common scoring protocol. This preserves the
record of failed comparisons and any subsequent changes to the panel.
