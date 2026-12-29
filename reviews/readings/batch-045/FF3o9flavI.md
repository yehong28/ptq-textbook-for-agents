# Breaking Memory and Communication Barriers in Model-Parallel Fine-Tuning of Large Language Models

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 5 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=FF3o9flavI#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=FF3o9flavI) · [Chair](https://openreview.net/forum?id=FF3o9flavI&noteId=rNPlntEk9Z) · [Reject](https://openreview.net/forum?id=FF3o9flavI&noteId=TYIW8X5mmq)

## Which cost does the new idea remove?

SparQ cuts a Transformer inside a feed-forward block where quantization creates many zeros, then sends sparse values and positions across that boundary. With five perturbations, sharing the unperturbed loss requires six forward messages and five reverse scalars per round versus ten forward messages for central differences (pp. 4–6, 14–15). Despite p. 6, Table 2 only labels a forward SparQ column. In OPT-6.7B RTE, ordinary zeroth-order SGD already brings peak memory down from 202 to 29 GB at a cost of 71.1% to 63.5% accuracy. SparQ keeps the 29 GB, reduces reported communication from 63 to 9 GB and obtains 63.1% (p. 9). The communication saving is the clearest incremental contribution.

## Testing the assumptions behind the saving

[paKH](https://openreview.net/forum?id=FF3o9flavI&noteId=hFH8czo9uV) questions the compressor, perturbation budget, alternatives, scale and missing profiling. [The authors](https://openreview.net/forum?id=FF3o9flavI&noteId=DjRrgBnYqV) distinguish sparse parameter updates and CPU offload, acknowledge biased quantization and [describe the expected variance and decoding costs](https://openreview.net/forum?id=FF3o9flavI&noteId=DHmoqeXmRc) without measuring them. Both sides underplay the existing precision sweep (Table 1, p. 8). Figure 5 includes 13B for memory alone. The manuscript discloses author LLM language and style assistance on p. 14.

[8CVv](https://openreview.net/forum?id=FF3o9flavI&noteId=CSq4Kuf9ZQ) wants time to convergence on actual machines. [The reply](https://openreview.net/forum?id=FF3o9flavI&noteId=mVLwsruFdk) identifies A100s but confines the claim to resource counts. [zAG3](https://openreview.net/forum?id=FF3o9flavI&noteId=DCHjDO4E9O) asks for checkpointed first-order training, more partitions, harder tasks, other activation patterns and a definition of trainability. [The authors](https://openreview.net/forum?id=FF3o9flavI&noteId=qBBcZYX67x) report near-zero between-block accuracy verbally and cite three activation families. Neither checkpointed results nor a multi-split run follows. [LgFa](https://openreview.net/forum?id=FF3o9flavI&noteId=0RotB7ZUwE) questions novelty, model vintage, stability, formulation and the treatment of ZeRO. [The reply](https://openreview.net/forum?id=FF3o9flavI&noteId=crxnrCCxbQ) corrects the terminology and explains why repeated forward traffic makes split placement material. The [chair](https://openreview.net/forum?id=FF3o9flavI&noteId=rNPlntEk9Z) accepts some clarifications and rejects on scope, novelty and practical evidence.

## Two checks beyond the rebuttal

Assumption 5 (p. 6) bears an unbiasedness label but states a relative error bound. Removing the label still leaves a problem. Equation 41 (p. 21) retains a term proportional to squared compression error with coefficient independent of training length. The final bound on that page still contains a plus one inside the compression factor. This argument allows a residual error floor where Theorem 1 (p. 7) promises decay. Exact serialization of already quantized values cannot eliminate the original quantization error.

Check every tensor crossing the graph cut. With illustrative 16-bit indices, sparse four-bit values beat dense four-bit values only below 20% nonzero density, even before scales and offsets. A residual connection spanning the cut also needs a transport or recomputation plan. The single-activation calculation on pp. 14–15 cannot by itself settle the aggregate saving.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [paKH](https://openreview.net/forum?id=FF3o9flavI&noteId=hFH8czo9uV) | 60 | mixed | Connects bias and perturbation count to convergence cost. The fixed-bit criticism conflicts with the reviewer’s own acknowledgment of ablations. |
| [8CVv](https://openreview.net/forum?id=FF3o9flavI&noteId=CSq4Kuf9ZQ) | 50 | substantive | Separates measurable runtime from computable volumes. Gives limited evidence of independent checking beyond that distinction. |
| [zAG3](https://openreview.net/forum?id=FF3o9flavI&noteId=DCHjDO4E9O) | 70 | substantive | Links the specific Figure 4 labels to a missing outcome and identifies a consequential baseline setting. Sparsity instability is conjectural. |
| [LgFa](https://openreview.net/forum?id=FF3o9flavI&noteId=0RotB7ZUwE) | 60 | mixed | Pinpoints the ZeRO attribution and examines which traffic actually changes. A wording error carries little evidence about the authors’ technical competence. |

<!-- checked pages=1-23 reviews=all discussion=all -->
