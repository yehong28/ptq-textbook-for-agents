# Chunk Based Speech Pre-training with High Resolution Finite Scalar Quantization

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 7 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ISSxXXiu3w#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=ISSxXXiu3w) · [Chair](https://openreview.net/forum?id=ISSxXXiu3w&noteId=adMOZ13WMn) · [Reject](https://openreview.net/forum?id=ISSxXXiu3w&noteId=lvke1q4ILA)

## Separate three contributions that share a training run

Chunk SSL aims to pretrain a single encoder for both streaming and offline speech recognition and translation. The training objective recovers masked frames in a final chunk given earlier audio and partial right context. Copy-and-append data augmentation (CADA) packs many such examples into one computation. A copy of the second chunk plays the role of the extension of the first. Attention masks and paired convolution handle the rearranged positions (pp. 2–4). Finally, a separately trained finite scalar quantizer produces targets. Predicting its channel indices separately makes a nominal vocabulary of 6,834,375 practical (pp. 5–6).

Each contribution calls for a different comparison. Assess shared pretraining against dedicated models at matched delay, packing against sequential execution of the same objective, and target choice under identical packing and optimization.

## How much did clarification resolve?

[TKjS](https://openreview.net/forum?id=ISSxXXiu3w&noteId=khPqfQDkWD) proposes batch expansion and asks for a sequential reference. The [authors](https://openreview.net/forum?id=ISSxXXiu3w&noteId=yTS8QAeR6y) explain which chunk owns the extension and disclose that they never built the sequential system. The [new control](https://openreview.net/forum?id=ISSxXXiu3w&noteId=sHWTvSjBOZ) varies targets within Chunk SSL. Offline average word error is 3.7 for both BEST-RQ and 50K FSQ, then 3.5 for 6.8M FSQ. Streaming averages are 4.6, 4.6 and 4.5 (Table 9, p. 15). The [reviewer](https://openreview.net/forum?id=ISSxXXiu3w&noteId=8nt6UVxkew) withdraws the indexing confusion and announces an intended move from 2 to 4 while maintaining the need for conventional self-supervision and measured efficiency.

[scQb](https://openreview.net/forum?id=ISSxXXiu3w&noteId=shLLAbyYFX) notices that zeroing a logit leaves positive softmax mass. [The reply](https://openreview.net/forum?id=ISSxXXiu3w&noteId=XSK5mFufck) calls it a typo. Revised Equation 1 and [pseudocode](https://openreview.net/forum?id=ISSxXXiu3w&noteId=gIe41MgToK) subtract a large penalty. The correction resolves that description. It does not verify equivalence of packed and sequential outputs. For instance, check the final copied chunk explicitly. Under ordinary half-open slicing, Algorithm 1 line 11 on p. 13 omits the last chunk despite allocating space for it. The reviewer also flags prior codec representations, unequal model sizes and a data-use concern about TED-derived speech, expressly declining to make that concern a penalty.

## Purity can increase when transfer gets worse

The same reviewer asks for complementary clustering evidence. The authors decline a metric that penalizes large vocabularies. Yet an index unique to each observed frame achieves perfect empirical phone purity without proving recurrence on unseen speech. From 6.8M to 791M codes, purity rises from 0.89 to 0.97 while dev-other error worsens from 5.0 to 5.4 (Table 4). Estimate the phone mapping on one split, test on another and report coverage of repeated codes. Grouped prediction also changes the loss. Two correlated channels can have identical marginal distributions under different joint assignments, so perfect-label equivalence does not imply equivalent objectives.

[Ve4f](https://openreview.net/forum?id=ISSxXXiu3w&noteId=gbR9yJfGPj) asks about continuous mel targets and mixed attention masks. The [reply](https://openreview.net/forum?id=ISSxXXiu3w&noteId=91h4tW4ffS) gives a rationale without testing either. Infinite chunks appear in supervised fine-tuning on p. 6, whereas pretraining uses finite chunks. [kQdN](https://openreview.net/forum?id=ISSxXXiu3w&noteId=wMkXX8jCEm) asks about weaker offline results and other speech tasks. The [authors](https://openreview.net/forum?id=ISSxXXiu3w&noteId=RpS4G1fUCD) suggest size and normalization differences, postponing wider tests. The [chair](https://openreview.net/forum?id=ISSxXXiu3w&noteId=adMOZ13WMn) still lacks matched comparisons after the [revision](https://openreview.net/forum?id=ISSxXXiu3w&noteId=wyLXPUmQev). Matching requires more than chunk length. At 320 ms chunks the reported base dev-other length-adaptive average lag is 682.6 ms (p. 14).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [TKjS](https://openreview.net/forum?id=ISSxXXiu3w&noteId=khPqfQDkWD) | 80 | substantive | Proposes an alternate implementation and explicitly revises several objections while retaining the missing control. Initial chunk interpretation was mistaken. |
| [scQb](https://openreview.net/forum?id=ISSxXXiu3w&noteId=shLLAbyYFX) | 70 | substantive | Traces a masking error through the softmax denominator and identifies vocabulary bias in phone purity. The implementation concern remains conditional on the text. |
| [Ve4f](https://openreview.net/forum?id=ISSxXXiu3w&noteId=gbR9yJfGPj) | 70 | substantive | Offers two simpler alternatives that would isolate target and packing effects. The infinite-chunk concern conflates stages. |
| [kQdN](https://openreview.net/forum?id=ISSxXXiu3w&noteId=wMkXX8jCEm) | 60 | substantive | Links strict equivalence to expected offline performance and flags optimization costs. Does not establish which model differences explain the gap. |

<!-- checked pages=1-15 reviews=all discussion=all -->
