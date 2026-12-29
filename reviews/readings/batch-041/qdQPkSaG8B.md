# GRAPHVQ — STRUCTURE-AWARE AUTOREGRESSIVE DECODING OVER CONTEXT-QUANTIZED GRAPH TOKENS

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=qdQPkSaG8B#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=qdQPkSaG8B) · [Chair](https://openreview.net/forum?id=qdQPkSaG8B&noteId=DJPctCCVMc) · [Reject](https://openreview.net/forum?id=qdQPkSaG8B&noteId=deUdnoMMnR)

## A decoder can matter more than the vocabulary

GraphVQ quantizes each node’s label and adjacency to the preceding eight positions of a randomized breadth-first traversal. A recurrent prior generates node tokens. A second network enumerates every candidate edge in the upper triangle, allowing connections beyond the first window. Within eight-edge chunks it averages projected pair features and emits conditionally independent Bernoulli decisions with separate readouts (pp. 3–6). This addresses a limitation of windowed emission. One-pass models allowed to emit arbitrary back-edges would not face that restriction.

On PROTEINS the final generator improves orbit MMD from 0.474 for one stage to 0.175 for two (Table 1, p. 9). Pair-derived features beat a global mean 0.174 to 0.248 in the three-seed ablation (p. 15). The random-label control removes this apparent benefit. Yet an independently trained unconditional decoder matches the conditioned result on SYN-RING-ROLE despite its informative labels (pp. 8, 13). Beating a poor summary and demonstrating a need for conditioning are different claims.

## Two corrections to the experimental record

[q6Uq](https://openreview.net/forum?id=qdQPkSaG8B&noteId=oq1eZNwieB) distinguishes constructing pair features from using them at the corresponding edge. The [authors](https://openreview.net/forum?id=qdQPkSaG8B&noteId=DEuQTKdQru) confirm that permuting those features within a chunk leaves logits effectively unchanged. Different output probabilities arise from position-specific heads on one shared state. The original continuous baseline also changes prior family. The [matched control](https://openreview.net/forum?id=qdQPkSaG8B&noteId=DSmj0wimbk) keeps the categorical prior, swapping joint VQ for post-hoc k-means. On revised MUTAG, orbit MMD is 0.359 versus 0.393, paired p = .20 across five seeds. A direct per-pair head gives 0.291 but lower connectivity. [q6Uq](https://openreview.net/forum?id=qdQPkSaG8B&noteId=OqZxk3j6xX) credits the evidence and keeps the novelty objection.

Section 4.2 specifies positive weight three on MUTAG while Table 1 uses unweighted training. Page 9’s claimed 0.36 versus 0.61 Raw comparison mixes protocols. The [correction](https://openreview.net/forum?id=qdQPkSaG8B&noteId=lZMGXn0D36) gives 0.359 versus 0.392 under matched weighting. The [diagnosis](https://openreview.net/forum?id=qdQPkSaG8B&noteId=qzcjhjC5XV) explains that weight three was selected using training-reference structural metrics. It changes a true 0.10 probability target to 0.25. Connectivity rises from 0.109 to 0.653 and mean rank improves from 4.75 to 2.60. Keep this revised density choice separate from probability calibration and the original ranking. Early sequence termination also makes sampled node count an upper bound.

## What generalized?

[YEuL](https://openreview.net/forum?id=qdQPkSaG8B&noteId=58SfxMZfm8) asks for larger graphs, variability, connectivity examples and resource costs. [Additional datasets](https://openreview.net/forum?id=qdQPkSaG8B&noteId=ZrYwdDiWHk) confirm gains over one-stage decoding without a clear win over Raw. [New profiling](https://openreview.net/forum?id=qdQPkSaG8B&noteId=cfWiqxUlau) reports faster execution than GraphRNN but 6.86 GB versus 287 MB peak on PROTEINS. [YEuL](https://openreview.net/forum?id=qdQPkSaG8B&noteId=gpSJMJYIXC) revises the score.

[fjbP](https://openreview.net/forum?id=qdQPkSaG8B&noteId=DTCIL3jP5c) questions application value and transfer. The [reply](https://openreview.net/forum?id=qdQPkSaG8B&noteId=k0T5ZcXZ82) finds better label-conditioned degree matching even with a size-restricted reference, yet similar same-label edge fractions. These are benchmark statistics. Cross-domain vocabulary transfer remains untested. The [chair](https://openreview.net/forum?id=qdQPkSaG8B&noteId=DJPctCCVMc) accepts the case for conditioning but rejects given limited novelty and weak separation from simpler controls. Page 10 discloses AI writing assistance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [q6Uq](https://openreview.net/forum?id=qdQPkSaG8B&noteId=oq1eZNwieB) | 70 | substantive | Identifies both the loss of pair identity and the prior confound, then recognizes improved controls while maintaining a novelty concern. The matched comparison covers one dataset. |
| [YEuL](https://openreview.net/forum?id=qdQPkSaG8B&noteId=58SfxMZfm8) | 60 | mixed | Contrasts actual method ranks and asks about disconnected examples. The original appendix already contained some uncertainty estimates, and the update gives no reasoning. |
| [fjbP](https://openreview.net/forum?id=qdQPkSaG8B&noteId=DTCIL3jP5c) | 60 | substantive | Asks what matching abstract graph statistics says about a real application and separates interface reuse from transfer. The suggested endpoint remains broad. |

<!-- checked pages=1-17 reviews=all discussion=all -->
