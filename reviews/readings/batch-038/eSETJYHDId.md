# StageCal — Shared Neuron Calibration for ANN-to-SNN Conversion with Few-Step Inference

Coverage | Paper: pp. 1–24, all extracted text including references | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · eSETJYHDId](https://openreview.net/pdf?id=eSETJYHDId) · [Reject](https://openreview.net/forum?id=eSETJYHDId&noteId=QsM8HqiyDq)

## Three claims that changed under audit

StageCal [freezes an artificial neural network](https://openreview.net/pdf?id=eSETJYHDId#page=4) and learns to convert it to a spiking one over several time horizons and activity budgets. [Equations 4–10](https://openreview.net/pdf?id=eSETJYHDId#page=5) feed activation statistics, depth and the operating point to a shared network that emits thresholds, initial potentials and mixture weights. A pilot conversion supplies [three residual means](https://openreview.net/pdf?id=eSETJYHDId#page=6) for clipping, static quantization and remaining mismatch. [Appendices A–B](https://openreview.net/pdf?id=eSETJYHDId#page=15) describe offline export, a 4,997-parameter policy trained with surrogate gradients, unlabeled supervision and a conditional error bound. The membrane balance is exact. The [scalar quantizer bound](https://openreview.net/pdf?id=eSETJYHDId#page=17) assumes constant input and zero correction. Neither establishes an advantage from sharing. [AI assistance](https://openreview.net/pdf?id=eSETJYHDId#page=10) covered explanation, interpretation, editing, formatting and the logo.

[Eg5m](https://openreview.net/forum?id=eSETJYHDId&noteId=CNW5nUqTEg) cross-checked a main table against the supplement, identified missing controls already specified in [C.2](https://openreview.net/pdf?id=eSETJYHDId#page=19) and [C.4](https://openreview.net/pdf?id=eSETJYHDId#page=20), and asked for teacher-disagreement counts. The [first response](https://openreview.net/forum?id=eSETJYHDId&noteId=MfsUL5wUdL) and [follow-up tables](https://openreview.net/forum?id=eSETJYHDId&noteId=bKqqodiSa7) change three conclusions.

1. [Table 13](https://openreview.net/pdf?id=eSETJYHDId#page=24) reports 79.36% on CIFAR-100 against a 77.42% teacher. [Table 12](https://openreview.net/pdf?id=eSETJYHDId#page=23) says 71.36. The authors confirm **71.36, or −6.06 points**. The appendix suite uses checkpoint B with a default 2,048 images, consistent with the [Table 8 sweep](https://openreview.net/pdf?id=eSETJYHDId#page=22). [Figure 3](https://openreview.net/pdf?id=eSETJYHDId#page=8) uses checkpoint A at 78.34 and 1,024 images. The 0.48 GPU-hour fitting cost remains attractive but native methods give higher accuracy.
2. [Table 4](https://openreview.net/pdf?id=eSETJYHDId#page=9) copied the CIFAR-100 operation count into ImageNet. Correcting 198.64M to 251.37M turns 4.24% fewer hidden synaptic operations than percentile conversion into **21.2% more**. The corrected 0.77 mJ still excludes [state updates, comparisons, resets and memory](https://openreview.net/pdf?id=eSETJYHDId#page=21). Estimated arithmetic cost and actual latency differ. The frozen ANN median of 1.21 ms beats StageCal’s 2.06.
3. [Table 1](https://openreview.net/pdf?id=eSETJYHDId#page=7) gives CLIP ViT-B/16 a 5.71-point ImageNet gain over 68.60. [Table R3](https://openreview.net/forum?id=eSETJYHDId&noteId=bKqqodiSa7) finds SNN-only and ANN-only correctness of 10.33% and 4.62%. Removing the output correction leaves 69.85, so 4.46 points depend on that intervention. [Eg5m’s reassessment](https://openreview.net/forum?id=eSETJYHDId&noteId=JwaZoSJJeQ) requests the same adaptation on the original ANN.

## What still holds

[Table 2](https://openreview.net/pdf?id=eSETJYHDId#page=8) compares 68.62 to 46.73 on ResNet-34 at four steps, but also changes the residual constraints. [Matched generation controls](https://openreview.net/forum?id=eSETJYHDId&noteId=bKqqodiSa7) give 65.20 with parameter-matched per-stage networks and 66.30 with larger ones. This supports sharing at two and four steps. The audit also identifies QCFS without native training and adapted SpikedAttention as author implementations.

[6Q1L](https://openreview.net/forum?id=eSETJYHDId&noteId=ERIoXgszvh) sought practical direct-training references. [The response](https://openreview.net/forum?id=eSETJYHDId&noteId=EjEZbN9ONc) places the four-step 68.62 near TET’s 68.00 at similar size and acknowledges a large one-step gap to larger models. [G5oy](https://openreview.net/forum?id=eSETJYHDId&noteId=5lvHFMK2pL) asked about stronger neuron models, low ANN baselines and attention products. [Authors](https://openreview.net/forum?id=eSETJYHDId&noteId=tkBcm6U2MP) specify zero-shot CLIP, temporal-corrective attention and comparisons to published parallel conversion. Multi-threshold competitiveness remains open. [The summary](https://openreview.net/forum?id=eSETJYHDId&noteId=0unpG0UQMW) swaps credit between 6Q1L and Eg5m. Their original notes settle attribution.

[The chair](https://openreview.net/forum?id=eSETJYHDId&noteId=nAwV6ewb1L) accepts evidence for sharing while rejecting the broader claims. For PTQ, run a two-by-two experiment crossing precision with head adaptation, using identical unlabeled images. Price the comparison with the same checkpoint and execution graph. Keep a recovered mechanism even when the headline reverses.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 6Q1L](https://openreview.net/forum?id=eSETJYHDId&noteId=ERIoXgszvh) | 50 | mixed | Identifies missing directly trained competitors relevant to practical evaluation. No concrete matching protocol distinguishes size and latency. |
| [Reviewer G5oy](https://openreview.net/forum?id=eSETJYHDId&noteId=5lvHFMK2pL) | 60 | substantive | Traces time-varying operands in attention and asks about the baseline’s low score. The broad dismissal of binary neurons adds little evidence. |
| [Reviewer Eg5m](https://openreview.net/forum?id=eSETJYHDId&noteId=CNW5nUqTEg) | 80 | substantive | Cross-checks published baselines and conflicting tables, specifies a matched test and reassesses each correction separately. Comparable adapted ANN results remain absent. |

<!-- checked pages=1-24 reviews=all discussion=all -->
