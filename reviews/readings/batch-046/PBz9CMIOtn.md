# Rethinking the Spatiotemporal Distribution for High-Fidelity Parallel ANN-to-SNN Conversion

Coverage | Paper: pp. 1–21, all extracted text including references, through Appendix D. Figure 2 contains extraction debris, with readable caption and equations | Reviews: 4/4 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · PBz9CMIOtn](https://openreview.net/pdf?id=PBz9CMIOtn) · [Reject](https://openreview.net/forum?id=PBz9CMIOtn&noteId=RlaNLR3L6G)

## Reconstruct the operator before debating novelty

Parallel conversion sums the currents over a horizon T and emits all spike decisions by comparing that sum plus a shift against a descending sequence of thresholds [Eqs. 5–9](https://openreview.net/pdf?id=PBz9CMIOtn#page=4). At four steps the second layer of a converted ResNet-18 changes sparsity from 18.9% to 75.7% [Figure 1](https://openreview.net/pdf?id=PBz9CMIOtn#page=2). The authors refresh BatchNorm statistics and fit its affine parameters with a quantized ANN proxy. They then freeze those terms and fit one bias per channel before the parallel firing comparisons [§§4.2–3](https://openreview.net/pdf?id=PBz9CMIOtn#page=6), [Algorithms 1–3](https://openreview.net/pdf?id=PBz9CMIOtn#page=20).

An inexpensive test comes directly from [Eqs. 15–18](https://openreview.net/pdf?id=PBz9CMIOtn#page=7). Multiply the comparison by the positive denominator. The firing condition becomes **U + ψ ≥ (T − t + 1)(θ − Δb)**. For a fixed positive effective threshold this is exactly a channel threshold change in that comparison. If the next layer only uses the sum, permuting a fixed number of spikes cannot supply additional temporal information. Compare an implementation that emits the integer count directly with one that materializes all flags. Hold post-threshold amplitude fixed and check logits, storage and latency. A match would preserve the calibration result while sharply narrowing the mechanism.

## The questions and what the tables support

- [KFXJ, 6](https://openreview.net/forum?id=PBz9CMIOtn&noteId=B7GSpoodVb) notes that matching QCFS and simulation lengths can already preserve the intended count. The intervention might be local to practical conversion error and image CNNs. [The reply](https://openreview.net/forum?id=PBz9CMIOtn&noteId=5AvFFmT1H3) makes the useful case for off-the-shelf ReLU models and defers transformer coding. The narrower result is strong.
- [HeH2, 4](https://openreview.net/forum?id=PBz9CMIOtn&noteId=BTSoTHswa2) asks which parts differ from FS-PC, requests isolated accuracy, calibration size and pseudocode, and questions a 3,000-epoch figure, the gradient-free description and serial applicability. [The reply](https://openreview.net/forum?id=PBz9CMIOtn&noteId=Mhz5rA5cXw) says 3,000 was a batch-step limit, identifies the full training set and gives the update path. [Algorithms 2 and 3](https://openreview.net/pdf?id=PBz9CMIOtn#page=21) each specify one supervised epoch with AdamW, the latter with early stopping. Frozen main weights still require gradients through the network. Applicability to serial neurons remains an expectation.
- [C4a6, 2](https://openreview.net/forum?id=PBz9CMIOtn&noteId=FjWnUhbXmo) connects this to conventional quantization and prior SNN calibration, questions lost asynchrony and asks for a two-bit ANN and modern backbone comparison. [The authors](https://openreview.net/forum?id=PBz9CMIOtn&noteId=BsTd213Bhx) explain possible pipelining across samples and layers. A stateful interpretation needs reconciliation with [Appendix C](https://openreview.net/pdf?id=PBz9CMIOtn#page=19), which describes one pass without recurrent state. Four binary steps allow five counts including zero. Test both equal storage and equal attainable levels.
- [a7GX, 4](https://openreview.net/forum?id=PBz9CMIOtn&noteId=dkOl7MXZ1e) asks what is new, whether the method transfers across architectures and T, and what energy or activity it saves. [The novelty answer](https://openreview.net/forum?id=PBz9CMIOtn&noteId=12u8F0S3IW) emphasizes direct global fitting. [The horizon response](https://openreview.net/forum?id=PBz9CMIOtn&noteId=dAELP4tSJc) cites another work’s energy example and separates intermediate readouts. The 72.35% ResNet-34 headline at t = 2 comes from **T = 4** calibration. Dedicated T = 2 gives 68.41% versus FS-PC 42.45% [Table 1](https://openreview.net/pdf?id=PBz9CMIOtn#page=8). Intermediate output of an all-time aggregate does not establish a two-step cost.

## Pay for the second stage only after measuring it conditionally

[Table 3](https://openreview.net/pdf?id=PBz9CMIOtn#page=9) gives 25.20, 61.83, 55.55 and 62.28 on ResNet-18 at T = 4 for baseline, spatial alone, temporal alone and both. The temporal step adds 30.35 points on its own but just **0.45 after spatial calibration**. On ResNet-50 it lowers 71.28 to 70.79. Run repeated seeds against extra BatchNorm steps and direct threshold tuning before claiming complementary effects. The two ResNet-50 baseline cells in Tables 2 and 3 also differ.

[The recap](https://openreview.net/forum?id=PBz9CMIOtn&noteId=XoizfVOkXS) repeats the ambiguous headline. [The chair](https://openreview.net/forum?id=PBz9CMIOtn&noteId=g6ffqWouo1) accepts the cost and method clarifications while retaining novelty and energy objections. CIFAR also appears in Table 1 despite the chair’s ImageNet-only wording. Proposed score changes are conjecture.

[Page 13](https://openreview.net/pdf?id=PBz9CMIOtn#page=13) discloses LLM assistance with manuscript language, baseline code review and debugging, and related-work summaries.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer KFXJ](https://openreview.net/forum?id=PBz9CMIOtn&noteId=B7GSpoodVb) | 60 | mixed | Separates exact ideal count conversion from improvements in the off-the-shelf case. No matched alternative tested. |
| [Reviewer HeH2](https://openreview.net/forum?id=PBz9CMIOtn&noteId=BTSoTHswa2) | 60 | substantive | Obtains a precise correction to training scope and asks for independent stage endpoints. The archived revision already includes the ablation. |
| [Reviewer C4a6](https://openreview.net/forum?id=PBz9CMIOtn&noteId=FjWnUhbXmo) | 70 | substantive | Connects the operator to two named neighboring literatures and proposes a concrete hardware alternative. Equal levels need more care. |
| [Reviewer a7GX](https://openreview.net/forum?id=PBz9CMIOtn&noteId=dkOl7MXZ1e) | 60 | substantive | The fixed-horizon question uncovers a consequential distinction between calibration and readout. Energy and architecture requests remain broad. |

<!-- checked pages=1-21 reviews=all discussion=all -->
