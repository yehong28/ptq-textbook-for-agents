# PepDiT — Structure-Tokenized Diffusion Transformers for Target-Spot Driven Antimicrobial Peptide Generation

Coverage | Paper: pp. 1–20, all extracted text including references, through Appendix G.2. This archive includes appendix material disputed in the reviews | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · wY3Ttt2nuY](https://openreview.net/pdf?id=wY3Ttt2nuY) · [Reject](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=1mOEfM9Oh7)

## A comparison that fails a desk check

This paper uses vector quantization to represent structures within a generative modeling study. It is peripheral to model PTQ. The useful lesson is whether the reported evidence can carry a claim. The authors present a new corpus, a representation, a generative model, a preference objective and a twelve-task benchmark. Those contributions require distinct evidence.

[Table 1](https://openreview.net/pdf?id=wY3Ttt2nuY#page=8) addresses reconstruction. A strong reconstruction score cannot establish performance on external endpoints. [Table 2](https://openreview.net/pdf?id=wY3Ttt2nuY#page=9) supplies the headline comparison. Its first hit-rate column has 58.6% for the proposed system and 14.8% for the highest listed comparator. Dividing gives about 3.96×. Using the comparator named in the prose at 9.6% gives about 6.10×. Neither reproduces the advertised 8.4×. The section names four evaluation targets while the table covers three. The definition of broad coverage in [§4.1](https://openreview.net/pdf?id=wY3Ttt2nuY#page=7) requires all seven categories, while [Table 5](https://openreview.net/pdf?id=wY3Ttt2nuY#page=17) uses at least five. The latter is a substantially different endpoint.

## Separate checkable contradictions from allegations

- [cbbH](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=V6svJTNt5R) sees possible independent value in the corpus but questions novelty relative to multimodal generation and preference optimization. This reviewer asks which of the twelve tasks are separate decision problems, how reported outcomes were obtained and whether the tokenizer was ablated. The archived [Table 6](https://openreview.net/pdf?id=wY3Ttt2nuY#page=19) does include representation ablations, although the requested codebook sensitivity study is absent. The provenance of the reported outcomes remains unclear. Precision in a results table cannot distinguish predictions from observations.
- [HMTM](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=cBR8Y6OKDt) reports searching for three bibliography entries, finding instead a similarly named paper with different metadata, and flags ethics and author AI disclosure concerns. This bears directly on [Table 2](https://openreview.net/pdf?id=wY3Ttt2nuY#page=9), which assigns performance to two questioned methods. The reviewer separately observes that the score source for both training and evaluation is unspecified. Even a corrected bibliography would leave open the question of which implementation produced each row.
- [REMq](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=MOKzQt7zt7) independently reconstructs the ratio discrepancy, questions references, source identifiers, corpus composition, split integrity and whether the mathematical description establishes the claimed properties. A fixed weighted objective does not itself demonstrate an entire trade-off frontier. The claim of no appendix or ablations is contradicted by the archived manuscript, [pp. 13–20](https://openreview.net/pdf?id=wY3Ttt2nuY#page=13). [Appendix B.2](https://openreview.net/pdf?id=wY3Ttt2nuY#page=14) also claims a structural separation criterion beyond sequence clustering. That text does not establish that the split was implemented correctly. External identifier status and alleged leakage were not independently verified here.

The [chair](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=BSvE9KYUlB) treats incorrect competitor references as a material reliability problem and records no rebuttal. [Page 10](https://openreview.net/pdf?id=wY3Ttt2nuY#page=10) limits declared author AI use to grammar, language and formatting. Two reviewers question the manuscript's provenance. The record does not establish how any error originated.

## Transfer to PTQ

For each headline factor, identify the numerator, strongest eligible denominator, task definition and exact model artifact. Redo the division. If the manuscript fails that check, withhold the factor even if the direction survives. Separately establish whether the comparator can be traced to a real implementation. The first problem can be a reporting error. The second can invalidate the comparison itself.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer cbbH](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=V6svJTNt5R) | 60 | mixed | Separates benchmark metrics from tasks and questions how outcomes were sourced. Overlooks the available component table. |
| [Reviewer HMTM](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=cBR8Y6OKDt) | 70 | substantive | Reports specific bibliographic searches and a near match and traces the disputed sources to comparison rows. Does not establish the cause. |
| [Reviewer REMq](https://openreview.net/forum?id=wY3Ttt2nuY&noteId=MOKzQt7zt7) | 70 | mixed | Recomputes the headline against two denominators and examines several source claims. The assertion of a missing appendix conflicts with this copy. |

<!-- checked pages=1-20 reviews=all discussion=all -->
