# SparRotQuant — Patterned Sparsity-Aware Rotation-Based Quantization for LLM Compression

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: one reviewer follow-up, one author acknowledgement, chair report and decision. The substantive rebuttals referenced in the thread are absent

[Manuscript](https://openreview.net/pdf?id=VDdXI0OSRx#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=VDdXI0OSRx) · [Chair](https://openreview.net/forum?id=VDdXI0OSRx&noteId=hJok1GM9MZ) · [Reject](https://openreview.net/forum?id=VDdXI0OSRx&noteId=lEyqqbnxPd)

## A good mask can be learned or selected

A rotation that makes low-bit weights easier to represent can make neighboring weights harder to rank for pruning. SparRotQuant optimizes rotations, continuous gates and quantizer parameters while freezing pretrained weights. A score multiplies retention probability, diagonal sensitivity and squared rotated magnitude. The loss favors concentration on the top two entries per four and a wide gap between ranks two and three. Export keeps the top two by that score. The method applies the pattern to query, key, value, up and gate projections. Output and down projections stay dense (pp. 4–8, 13).

The recovered Llama 2 7B model at W4A4KV16 averages 61.89 versus 60.76 for sparse SpinQuant on eight tasks. Giving the fixed-mask baseline the same 2.8 hours raises it to 61.07. Both use quantizer recovery. This is a useful control for time (Tables B.1 and D.3, pp. 14, 20–21). It leaves a second attribution problem.

## What the five reviews separate

[g7qM](https://openreview.net/forum?id=VDdXI0OSRx&noteId=VikYKW2Qnl) notices that removing the separation loss also changes export to rank by probability alone. The drop to 55.73 therefore combines two changes. The probability-only row at 58.08 tests separation with a simpler score. The missing cell trains without separation and exports by the full score. Figure 7’s flip rate falls from 16.8% after rotation to 10.2% with the full method, but it tracks the minimum-cost pattern among six candidates, which may differ from the exported one (p. 20). Measure actual support changes and the quality jump from the final relaxed checkpoint to hard projection before recovery. Also specify how the sensitivity estimate follows the moving activation basis.

[c4Lu](https://openreview.net/forum?id=VDdXI0OSRx&noteId=cRCTg9wsGa) requests DenoiseRotator and RotPruner, all seven projections and matched model-wide budgets. The coupled-error argument on p. 4 is plausible. However, going from input-only to both placements changes reported storage from 3.39 to 2.91 GB while five-task accuracy falls from 65.22 to 60.31 (Table D.1, p. 19). Pruning more parameters could explain that loss. This reviewer reports retaining the negative assessment.

[c6pz](https://openreview.net/forum?id=VDdXI0OSRx&noteId=OCXfoUTVK1) finds the overall gains persuasive, asks for a clearer derivation and legible plots, and proposes reversing the sequence. Starting with a sparsity constraint before adapting quantization tests a different alternative from extending dense calibration. [DCJx](https://openreview.net/forum?id=VDdXI0OSRx&noteId=AAQfiReACS) asks what survives different patterns, numerical precision, hardware and model scales, including comparisons to MaskPro and flexible sparsity. The available manuscript supports a specific 2-of-4 use case. Fifty percent refers to targeted projections.

[xdAg](https://openreview.net/forum?id=VDdXI0OSRx&noteId=DrXkikZqtG) questions a roughly 1.5× kernel gain over dense INT4. Sparse weights are packed at four bits but expanded to INT8 registers for sparse multiply-accumulate (pp. 16–18). Establish the dense instruction path and time conversion and scaling consistently. The [reviewer follow-up](https://openreview.net/forum?id=VDdXI0OSRx&noteId=trbu4PXS0w) reports most concerns resolved. The [archived author reply](https://openreview.net/forum?id=VDdXI0OSRx&noteId=D93LmnThxa) acknowledges the assessment.

## What survives the decision

The [chair](https://openreview.net/forum?id=VDdXI0OSRx&noteId=hJok1GM9MZ) references additional baselines, stability tests and controlled ablations, yet recommends [rejection](https://openreview.net/forum?id=VDdXI0OSRx&noteId=lEyqqbnxPd) on novelty and scope. Those experimental replies are absent from this archive. The clean takeaway is to separate **training objective, export rule and execution format**. Hold two fixed for each comparison. Even a substantial speedup over dense computation gives little evidence about which optimizer found better masks when the sparse competitors can share a kernel.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [c4Lu](https://openreview.net/forum?id=VDdXI0OSRx&noteId=cRCTg9wsGa) | 60 | substantive | Identifies close pruning competitors and asks for matching model-wide budgets across all projections. No replication shown. |
| [g7qM](https://openreview.net/forum?id=VDdXI0OSRx&noteId=VikYKW2Qnl) | 70 | substantive | Spots a change to the export ranking when the separation loss is removed. The ablation changes two factors. |
| [c6pz](https://openreview.net/forum?id=VDdXI0OSRx&noteId=OCXfoUTVK1) | 60 | mixed | Reversing the sequence tests the claimed dependency. Requests for clearer plots alone would reveal little. |
| [xdAg](https://openreview.net/forum?id=VDdXI0OSRx&noteId=DrXkikZqtG) | 70 | substantive | Traces packed weights into INT8 register arithmetic and questions the dense INT4 comparison. Acknowledges the reply without a fresh timing. |
| [DCJx](https://openreview.net/forum?id=VDdXI0OSRx&noteId=AAQfiReACS) | 60 | substantive | Asks whether the pattern restriction survives comparison with flexible sparsity. Other generalization requests are broader. |

<!-- checked pages=1-21 reviews=all discussion=all -->
