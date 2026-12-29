# DECOUPLE QUANTIZATION STEP AND OUTLIER-MIGRATED RECONSTRUCTION FOR PTQ

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZtlcdjE1K3#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=ZtlcdjE1K3) · [Chair](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=2Yj3Vkuwvj) · [Reject](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=6AtFKpHedH)

## A prediction about what should stay fixed

The authors separate two choices that are usually made together. For weights, select the original integer cells using a frozen step and learn a different multiplier for reconstruction alongside adaptive rounding and activation scales. The deployed weights can be precomputed. For activations, duplicate selected channels around a ReLU, subtract the clipping threshold in the copy and let the next convolution sum both branches. The second intervention spends extra operations to recover values above the threshold (Eqs. 4–6 and 9–13, pp. 4–6). The [separate supplement](https://openreview.net/attachment?id=ZtlcdjE1K3&name=supplementary_material) referenced on p. 6 was recovered separately. We read all four pages of text, including the diagram captions. The archived attachment does not establish the contents of subsequent revisions.

Table 2 (p. 7) decomposes the headline MobileNet-v2 W2A2 gain of 12.93 ImageNet points. NWQ gets 26.42, DJOS reaches 31.43 and adding OMR at half coverage reaches 39.35. The overhead belongs to the last step. Table 6 describes the widened baseline as cost matched, yet the [reply](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=I2AzFoaMPF) lists its 32.02 result at twice the original cost and the 39.35 result at 1.5 times. Resolve the width and actual layer counts before treating these as equal budgets.

## Three different tests of the idea

[RfJv](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=YkfxY7gJFU) asks about clipping notation, non-ReLU models, runtime and transfer to quantization-aware training. The [authors](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=jHUPLEZGEa) report 44.43 minutes to calibrate ResNet-18, outline extensions and produce a negative transfer result. Adding DJOS to LSQ training drops W2A2 from 66.50 to 62.57 and W3A3 from 69.57 to 68.95. A frozen grid may become stale as weights move. A direct check would track cell assignments and periodically refresh the step. The [reviewer](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=wGdvseW1cJ) stays borderline positive and seeks MobileNet-v3 and noise comparisons. The [promise](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=SprquaO7qj) leaves that test open. Table 5 tests only DJOS on transformers.

[pf4t](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=nVpuqlvzSN) questions checkpoint matching, redundancy with batch normalization and novelty over outlier channel splitting. The [reply](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=WTCHthaORd) identifies BRECQ checkpoints and adds weight-only ResNet-18 results of 67.83 versus NWQ's 67.11 at two bits. The [follow-up](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=qLFoGZKvao) distinguishes the learned gain from normalization itself. The [authors](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=HwAB1JaPu7) explain that folding removes the trainable gain. This establishes a practical difference in the chosen pipeline. A restored trainable gain remains a good control. The [earlier OCS results](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=mBztorxT3M) provide context for its poor activation performance.

[wiuF](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=C5JXESmZUz) asks for cost, selection, layout and extension to weights. The [answer](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=I2AzFoaMPF) gives squared outlier energy where p. 6 describes a sum, and sketches weight migration without a test. The [last question](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=gkCR03XtZw) on splitting draws an [example](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=SXTsXHoZht) and a [rise to 6](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=nPmX28PKh2). The [chair](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=2Yj3Vkuwvj) reports no strong advocate and recommends rejection.

## Count the outputs of the deployed operator

The example makes a useful distinction. Two identically rounded halves can lose odd integers. A residual branch can recover some of them. But with the common step and duplicated downstream coefficients in Eqs. 12–13, two unsigned two-bit codes sum to 0 through 6. Seven totals are possible. The reply reconstructs eight by adding a conditional offset to the upper segment. Show where that operation occurs in the deployed sum. Equal task accuracies in Table 10 (p. 9) cannot establish code-by-code equivalence to a three-bit grid.

The [recovered proof](https://openreview.net/attachment?id=ZtlcdjE1K3&name=supplementary_material#page=1) shows a correct identity for continuous clipping. Add x clipped to [0,c] to x−c clipped to [0,c]. The sum is x clipped to [0,2c]. But at c = 3 and unit step the largest sum is still 6. The [algorithm](https://openreview.net/attachment?id=ZtlcdjE1K3&name=supplementary_material#page=3) duplicates the next weights and shifts the previous bias. It does not specify a separate upper-segment correction. The proof settles the continuous question while leaving the discrete one open.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [RfJv](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=YkfxY7gJFU) | 70 | substantive | Predicts a different training regime might benefit and returns for a concrete non-ReLU test. The negative transfer result leaves the proposed cause unverified. |
| [pf4t](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=nVpuqlvzSN) | 70 | substantive | Separates affine gain from normalization and supplies a concrete split example. Its even integers conceal a rounding difference. |
| [wiuF](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=C5JXESmZUz) | 70 | substantive | Obtains a cost curve and selection rule, then revisits novelty and updates. The example still needs a check against the downstream summation. |

<!-- checked pages=1-11 reviews=all discussion=all -->
