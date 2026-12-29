# LatticeLoop — Learning Loop-Specific Weights from Shared Low-Bit Codes

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=oIaznhm0uU#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=oIaznhm0uU) · [Chair](https://openreview.net/forum?id=oIaznhm0uU&noteId=xRsw7ehD70) · [Reject](https://openreview.net/forum?id=oIaznhm0uU&noteId=rqlCBowgX8)

## Turn a format overhead into a learned degree of freedom

LatticeLoop asks which weights must differ between passes of a looped Transformer. Each block of 16 shares its four-bit E2M1 values. Its signs, zeros and within-block ratios are fixed across passes. Each loop learns its own positive scale per block, jointly with the shared weights from random initialization (pp. 3–4). Each additional loop needs 0.5 extra bits per core position, plus small tensor scales. At three loops the entire weight payload grows from 283.41 MB for full tying to 295.70 MB versus 394.00 MB for independent weights (Tables 5–6, pp. 14–15).

At equal exported bytes, the alternatives can untie about one ninth of rows or add rank-18 BF16 LoRA. Training and quality evaluation use simulated quantization with BF16 products. Timing uses real B200 kernels on random weights of the same layout. At batch one and three loops, decoding reaches 160.3 tokens/s versus 161.4 tied and 131.6 with unmerged LoRA (Appendix H, pp. 17–18). This is a pretraining design with a subsequent adaptation experiment.

## Tests that change what the paper establishes

[CxUG](https://openreview.net/forum?id=oIaznhm0uU&noteId=2PbfCFtqGm) cites prior scale-based adaptation in BitDelta, SSF and task-specific patches. The [authors](https://openreview.net/forum?id=oIaznhm0uU&noteId=u6hBXCf20S) distinguish per-task modulation from specializing passes within one model and point to [granularity and inference cost](https://openreview.net/forum?id=oIaznhm0uU&noteId=s3lzOHGYJg). [mWSL](https://openreview.net/forum?id=oIaznhm0uU&noteId=Q6BIQCCzEe) finds the incremental contribution sufficient. The [reply](https://openreview.net/forum?id=oIaznhm0uU&noteId=LTolubsJ3q) emphasizes that six passes beat twelve tied passes on average accuracy after 80B tokens, 47.9% versus 43.1%, while using more storage (Table 2).

[H6AL](https://openreview.net/forum?id=oIaznhm0uU&noteId=6JRkIfnAKd) sees that fitting coarse rescalings to a trained block model cannot predict what training the coarse models would accomplish. The [reply](https://openreview.net/forum?id=oIaznhm0uU&noteId=onfEoczkKZ) reports 22.4%, 33.1% and 37.6% of the tied-to-independent log-loss gap recovered with matrix, column and row scales, one seed each. These use fewer free scales. Block scales recover 91.7 ± 0.4% across three seeds. Table 1’s 92.5% uses each method’s best run. Four learning rates were tested for LoRA and partial untying.

[p58B](https://openreview.net/forum?id=oIaznhm0uU&noteId=OiicKUbI52) questions task choice, training cost, comparator coverage and a mechanism study performed on a different corpus (Appendix A, p. 13). Three loops were covered in Table 1. The [added six- and nine-loop controls](https://openreview.net/forum?id=oIaznhm0uU&noteId=ur2f1OPK4L) confirm the ordering at 20B tokens. [Repeating the analysis on Dolma](https://openreview.net/forum?id=oIaznhm0uU&noteId=PrqEjGyeuN) gives 31.2% of squared weight change explained by row scales versus 29.6% on FineWeb-Edu. More consequentially, freezing a tied checkpoint and training only scales for another 2B tokens gives perplexity 15.38 versus 15.69 for equal-storage LoRA. [Passage-based tests](https://openreview.net/forum?id=oIaznhm0uU&noteId=JMtKVplrXh) favour the block model and the authors clarify that the code alphabet is fixed.

[p58B accepts these answers but holds over scale](https://openreview.net/forum?id=oIaznhm0uU&noteId=08bUBDD8fd). A [subsequent 1.4B-configuration test](https://openreview.net/forum?id=oIaznhm0uU&noteId=D9ciKbkyhL) recovers 88.6% over 12.7B tokens. All three arms remain undertrained and neither equal-storage alternative enters this test. No later reviewer assessment is archived. The [chair narrowly rejects](https://openreview.net/forum?id=oIaznhm0uU&noteId=xRsw7ehD70) over novelty and generality. The strongest remaining claim concerns how to spend a fixed export budget. Repeating a three-arm gap calculation cannot settle the five-arm allocation decision. Page 10 discloses author AI assistance for writing, consistency and formatting.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [CxUG](https://openreview.net/forum?id=oIaznhm0uU&noteId=2PbfCFtqGm) | 60 | substantive | Locates three neighbouring scale-based designs and presses for a distinctive benefit. Does not revisit the granularity or storage comparisons. |
| [p58B](https://openreview.net/forum?id=oIaznhm0uU&noteId=OiicKUbI52) | 80 | substantive | Tracks checkpoint provenance and task mix, then names the specific generalization question left after several new experiments. Overlooks the three-loop comparison at first and never comments on the final larger model. |
| [H6AL](https://openreview.net/forum?id=oIaznhm0uU&noteId=6JRkIfnAKd) | 70 | substantive | Separates a descriptive reconstruction fit from training the restricted alternative, eliciting a direct test and the seed-selection disclosure. No follow-up weighs the parameter mismatch. |
| [mWSL](https://openreview.net/forum?id=oIaznhm0uU&noteId=Q6BIQCCzEe) | 50 | superficial | Acknowledges the storage and quality trade-off but gives no test, failure case or comparator-specific reasoning to evaluate. |

<!-- checked pages=1-18 reviews=all discussion=all -->
