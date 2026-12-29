# BRACE — Error-Guided Mixed-Precision LLM Quantization Without Backpropagation

Coverage | Paper: pp. 1–18, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · XnF8RSUPxE](https://openreview.net/pdf?id=XnF8RSUPxE) · [Reject](https://openreview.net/forum?id=XnF8RSUPxE&noteId=6QYlVO1Yi4)

## What the authors want to predict

Two equal rounding errors can force different adjustments to the remaining weights. BRACE uses that observation three times. [Equations 1–5, pp. 4–5](https://openreview.net/pdf?id=XnF8RSUPxE#page=4) score each 128-column group in GPTQ order at the target width and its neighbors. The cost includes the normalized residual and the burden placed on the next group under a diagonal metric. Dynamic programming minimizes the resulting additive table at an exact logical bit budget. The next group means the next columns in the processing order. The actual quantizer can still propagate errors to all remaining columns. [Appendix A, pp. 14–15](https://openreview.net/pdf?id=XnF8RSUPxE#page=14) confines the guarantee to this surrogate and restricts the subsequent budget refinement.

With the map frozen, [BARC, equations 6–8](https://openreview.net/pdf?id=XnF8RSUPxE#page=5) feeds both paths the same block input and fits a ridge correction to discrepancy accumulated within the block. It also regularizes the metric for discretizing the corrected center. RFGR estimates the marginal benefit of precision from adjacent-bit grids, then refits the chosen grid with those weights. The [acceptance check, p. 16](https://openreview.net/pdf?id=XnF8RSUPxE#page=16) can permit up to 5% higher ordinary curvature loss. Improvement in the weighted criterion has a price.

## How much does each distinctive idea buy?

[Table 1, p. 7](https://openreview.net/pdf?id=XnF8RSUPxE#page=7) favors the pipeline across six dense models under common C4 calibration. At two bits on Llama3-8B, [Table 3 and §4.3, pp. 8–9](https://openreview.net/pdf?id=XnF8RSUPxE#page=8) give WikiText2 perplexity of 15.12. Removing all of RFGR gives 261.83. Removing the second pass alone gives 16.81. The latter is the relevant estimate for the feedback refit. On Qwen3-8B, unregularized compensation at 18.42 is worse than omitting compensation at 12.72, against 11.34 for the full method. [Table 6, p. 17](https://openreview.net/pdf?id=XnF8RSUPxE#page=17) separates uniform allocation, current-group scoring and added successor cost on Llama3-8B at 17.00, 15.84 and 15.12.

## What changed in discussion

[1GJ7](https://openreview.net/forum?id=XnF8RSUPxE&noteId=kJZCdFy5Qx) liked the practical implementation but wanted GPTQ preliminaries and definitions of group and response. Why would local corrections beat a gradient-trained block objective that already sees propagated errors? Published SliM-LLM got 16.01 on Llama2-7B where Table 1 got 56.56. [Matching WikiText2 calibration](https://openreview.net/forum?id=XnF8RSUPxE&noteId=cRCCxyMS5J) brought the rerun to 18.15 and BRACE to 7.23. The C4-calibrated SliM-LLM+ comparison was 21.93 versus 8.67. This resolves much of the discrepancy. [1GJ7 held](https://openreview.net/forum?id=XnF8RSUPxE&noteId=hGQjBqknQf) because the dependencies between stages still gave little explanation for the size of the gain.

[L3hE](https://openreview.net/forum?id=XnF8RSUPxE&noteId=8NbWgbhNPC) asked about QEP overlap, missing mixed-width competitors, scale and GPTAQ. [The reply](https://openreview.net/forum?id=XnF8RSUPxE&noteId=Yyo2NCnaBh) swapped in QEP under the same maps and grid routine and lost six of six comparisons. That swap changes the reference and both uses of regularization together. Transferring the map to GPTAQ while adjusting the reference to avoid double compensation brought 37.69 to 8.35 with all three additions. KronQ lost at two bits but beat BRACE on Llama2-7B at 2.223 average bits. MixLLM targets different activation and weight formats. [Qwen3-32B results](https://openreview.net/forum?id=XnF8RSUPxE&noteId=dH8ezCAs7d) favor BRACE within that checkpoint, whose training variant differs from the smaller Base models.

[g7fU](https://openreview.net/forum?id=XnF8RSUPxE&noteId=jCLRsJ3cg9) valued the replacement controls but challenged overlap with SliM-LLM, TurboBoA and Qronos, joint optimality, horizon, reproducibility and deployment. [The authors](https://openreview.net/forum?id=XnF8RSUPxE&noteId=TXyGtti40B) described linked objectives and added GPQA Diamond at 22.7% versus QuIP# at 18.7% and original at 27.8%. That leaves long generation and separate component effects open. [Their continuation](https://openreview.net/forum?id=XnF8RSUPxE&noteId=alGulfqgRG) explains why interacting assignments destroy the simple cost table, describes a fused kernel with release conditional on acceptance and shows WaterSIC winning on WikiText2 but losing on C4 for Llama3-8B at unmatched storage. [g7fU held](https://openreview.net/forum?id=XnF8RSUPxE&noteId=wN2f7A1HKH). The [chair](https://openreview.net/forum?id=XnF8RSUPxE&noteId=DP079CcZbi) retained novelty and practical concerns.

## Transferable correction

Preserve two baselines for each stage, its removal and its closest stable substitute. Charge each distinctive mechanism only for the second gap. Also separate cost layouts. [Table 7, p. 18](https://openreview.net/pdf?id=XnF8RSUPxE#page=18) reports 172.38 versus GPTQ’s 198.62 tokens/s and 2.2 versus 2.1 GiB, discussing group offsets. The [compacted account](https://openreview.net/forum?id=XnF8RSUPxE&noteId=TXyGtti40B) puts the principal difference in zero-points at 96.5 versus 12.06 MiB, with 2.2584 versus 2.1463 effective bits. Measure speed again at the same packed footprint before claiming an efficiency win.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [g7fU](https://openreview.net/forum?id=XnF8RSUPxE&noteId=jCLRsJ3cg9) | 70 | substantive | Credits replacement controls and returns to specific competing methods when evaluating whether the combination is new. |
| [1GJ7](https://openreview.net/forum?id=XnF8RSUPxE&noteId=kJZCdFy5Qx) | 60 | mixed | Asks what makes local correction competitive with a trained alternative. Definitions and lingering intuition supply less process evidence. |
| [L3hE](https://openreview.net/forum?id=XnF8RSUPxE&noteId=8NbWgbhNPC) | 60 | substantive | Identifies QEP as the relevant substitution and asks for comparisons in the mixed-width regime. No reassessment visible. |

<!-- checked pages=1-18 reviews=all discussion=all -->
