# bio2token — all-atom tokenization of any biomolecular structure with mamba

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 13 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=6ktqrC1Bpf#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=6ktqrC1Bpf) · [Chair](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=PSjawpOzv7) · [Reject](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=KATHeZ5jcg)

## Two different meanings of a good representation

The paper asks whether a shared discrete vocabulary can represent large point clouds accurately on limited hardware. The Mamba autoencoder assigns one token per input position by default (pp. 2–4). This reduces the precision of the representation while preserving sequence length. A standard 4,096-entry vocabulary costs 12 bits per fixed-width index. A method emitting one index per group rather than per point can therefore have the same vocabulary size and a much smaller total message. That distinction changes how to interpret the reconstruction comparisons.

The paper also combines results across models. Table 2 reports 41.7% passing the full small-molecule validity criteria for the **specialist** tokenizer. Table 6 (p. 16) gives less than 1% for the **shared** tokenizer even though average coordinate error is well under one angstrom. The shared-model RNA similarity score is 0.96 in Table 2 and 0.88 in Table 6. The text does not reconcile them. These data support a claim about average geometric reconstruction and leave validity and broader usefulness uncertain.

## A reviewer changes one conclusion at a time

[rmoF](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=2ZjNl4kGVn) challenges missing identity information, efficiency, coverage and apparent generalization. After the [authors ask for clarification](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=90IVkB6iYV), [the reviewer](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=14IsIjBXI7) proposes a concrete alternative explanation. Perhaps the tokens simply index a fixed spatial grid. The [revised account](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=foP1FDrov8) and [direct answer](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=us2ytt99Lg) discuss sequence compression and a same-vocabulary spatial baseline. Appendix A.3 adds a learned partition comparison. Its uniform-grid calculation integrates mean distance, which differs from root mean square distance and gives no worst-case guarantee. Even so, [rmoF raises the rating](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=IJRvej46W5), accepts the case against trivial discretization and maintains the objection about use beyond reconstruction.

[gfkK](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=PNuqTEi0cf) asks whether errors accumulate downstream. [The authors](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=wmweZ7rLwf) cite other tokenizers with successful applications. The reviewer updates favorably while explicitly retaining low confidence. The proposed ceiling argument leaves open how a second model responds to different error patterns.

[fpX1](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=1zC3WuritX) questions information per token sequence, score calibration, rotational invariance and the effects of additional data. The [first answer](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=bLT8rHFXui) explains the metric’s dependence on its unit of length. The [later update](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=rpoicOvKtG) separates changing token identities (Fig. 4) from apparently stable reconstruction error on one rotated example (Fig. 9). The authors say the reviewer’s unchanged rating preceded that update.

[6xss](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=jeAJUHhKfQ) requests design details, failure examples, timing and code. The [clarification](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=wBxhCMsLPy) and [revision](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=4xV3wCC5H0) point to §6, Table 1, Fig. 2F and Appendix A.2. Prediction confidence and alignment problems in generation are only partly relevant to reconstruction with known correspondence.

[odDL](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=LEty33K5OB) distinguishes a smaller runtime constant from better scaling. The [initial reply](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=yt1urscCkt) and [revision](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=uxpOjxUlSv) supply a fixed-length comparison. Table 5 reports 0.3 versus 1.0 seconds per step at batch one. A single length establishes neither the scaling exponent nor the crossover. The authors acknowledge leaving part of the validity request unanswered.

The [chair rejects](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=PSjawpOzv7) primarily over the missing downstream evidence. A research record should preserve both findings. The simple spatial explanation lost support, and the value to a consumer of the representation remained unknown.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [rmoF](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=2ZjNl4kGVn) | 80 | substantive | Turns a broad concern into a specific lower-complexity explanation, then withdraws only the objection the comparison addressed. The test does not establish downstream utility. |
| [gfkK](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=PNuqTEi0cf) | 70 | substantive | Separates expected benefit by analogy from direct evidence and explicitly retains uncertainty after updating. The error interaction remains conjectural. |
| [fpX1](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=1zC3WuritX) | 70 | substantive | Distinguishes invariance of codes and stability of error, and identifies unequal information budgets. The response timing prevents inferring a verdict on every revision. |
| [6xss](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=jeAJUHhKfQ) | 60 | mixed | Requests failure cases and timing that appear in the revision. Some requested machinery belongs to a different prediction setting. |
| [odDL](https://openreview.net/forum?id=6ktqrC1Bpf&noteId=LEty33K5OB) | 70 | substantive | Distinguishes scaling from a favorable constant and asks about validity independently of geometric error. Overlooks some existing comparator scores. |

<!-- checked pages=1-19 reviews=all discussion=all -->
