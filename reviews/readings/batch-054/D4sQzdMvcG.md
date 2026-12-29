# QAC:Quantization-Aware Conversion for Mixed-Timestep Spiking Neural Networks

Coverage | Paper: pp. 1–28, all extracted text including references, through §7.9. Some equation symbols and plot values are lost in extraction. Authors say the energy tables were supplied separately in discussion | Reviews: 4/4 | Discussion: 20/20 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · D4sQzdMvcG](https://openreview.net/pdf?id=D4sQzdMvcG) · [Reject](https://openreview.net/forum?id=D4sQzdMvcG&noteId=07L24g7Vyj)

## A conversion that creates its own competitor

[Theorem 1, pp. 4–5](https://openreview.net/pdf?id=D4sQzdMvcG#page=4) equates T soft-reset steps with an activation grid of 2^n intervals when inputs match and the residual membrane term is small. Counting both endpoints gives T+1 possible spike counts. That convention matters when quoting storage in integer bits. [Case 4, p. 6](https://openreview.net/pdf?id=D4sQzdMvcG#page=6) learns t and the range directly, so the reported schedules include three and five steps. They need not be powers of two. [Algorithm 1, p. 20](https://openreview.net/pdf?id=D4sQzdMvcG#page=20) starts without pretrained weights, trains the quantized ANN, copies weights and then adjusts initial potentials and thresholds against the ANN output. Only that last stage freezes weights.

For CIFAR-10 ResNet-18, [Table 1](https://openreview.net/pdf?id=D4sQzdMvcG#page=5) gives 95.90% ANN and 95.29% SNN at a mean 2.76 steps. ImageNet VGG-16 loses 5.74 points at 3.47 in [Table 2](https://openreview.net/pdf?id=D4sQzdMvcG#page=9). A mean over layers counts neither total arithmetic nor waiting between layers.

## Two explicit score increases

[6VHG](https://openreview.net/forum?id=D4sQzdMvcG&noteId=UDcE7rdA9U) asked why a user who already has an equivalent quantized ANN would convert it. The [first reply](https://openreview.net/forum?id=D4sQzdMvcG&noteId=XS36wypMl5) cited cheaper additions and an accuracy sweep. Its 91.76% at 3T for ResNet-20 belongs to CIFAR-10, with 67.01 on CIFAR-100 in [Table 5](https://openreview.net/pdf?id=D4sQzdMvcG#page=21). The reviewer [asked to see an actual comparison](https://openreview.net/forum?id=D4sQzdMvcG&noteId=jvyy5tDSe8). Authors supplied [operation energy assumptions](https://openreview.net/forum?id=D4sQzdMvcG&noteId=bDPQZISuWI), [formulas](https://openreview.net/forum?id=D4sQzdMvcG&noteId=7egXBDTJon) and [per-layer rates, schedules and totals](https://openreview.net/forum?id=D4sQzdMvcG&noteId=9ZWUyRvgHd). Their estimated ANN-to-SNN energy ratios span 2.75–6.23. The reviewer [raised the rating](https://openreview.net/forum?id=D4sQzdMvcG&noteId=VP8RXMBoqF). This is a model of arithmetic with assumed INT8 weights and extrapolated multiplier costs. A deployment comparison still needs buffering, accumulation precision, temporal alignment and data movement at matched accuracy.

[sfK2](https://openreview.net/forum?id=D4sQzdMvcG&noteId=yXYBXAZ1Bn) traced earlier work on bit budgets and parameterization, asked how mismatched layers communicate and challenged asynchronous execution on static data. Authors [distinguished direct timestep optimization](https://openreview.net/forum?id=D4sQzdMvcG&noteId=piYHabL2bi), [explained alignment](https://openreview.net/forum?id=D4sQzdMvcG&noteId=Hj16lAxQz7), and [acknowledged stalls, deferred dynamic inputs and revised figures](https://openreview.net/forum?id=D4sQzdMvcG&noteId=zE0DqZJeBe). The reviewer [noticed averaging could destroy binary spikes](https://openreview.net/forum?id=D4sQzdMvcG&noteId=soKIC1I3Nf). The [clarification](https://openreview.net/forum?id=D4sQzdMvcG&noteId=ImeMLVlJlJ) places averaging after convolution and before integrate-and-fire. Weighted currents can be fractional while spikes crossing into convolution are binary. The reviewer [raised the score](https://openreview.net/forum?id=D4sQzdMvcG&noteId=gq5BHVHTY4). This resolves signal type. [Appendix 7.7](https://openreview.net/pdf?id=D4sQzdMvcG#page=23) still requires waiting for a completed window on the multicore pipeline.

## Evidence that changes what deserves credit

- [ejRD](https://openreview.net/forum?id=D4sQzdMvcG&noteId=h11qj0mkwQ) asked how an ordinary binary neuron consumes a sequence of a different length. [The response](https://openreview.net/forum?id=D4sQzdMvcG&noteId=UehnAjtJsd) and [Eqs. 12–13](https://openreview.net/pdf?id=D4sQzdMvcG#page=8) average and repeat. Crucially the [QCFS transfer experiment](https://openreview.net/forum?id=D4sQzdMvcG&noteId=CF6yrcvYOl) takes CIFAR-100 ResNet-20 at L=8 and T=4 from 29.94 to 64.47 using this change alone. In [Table 8](https://openreview.net/pdf?id=D4sQzdMvcG#page=24) the advantage shrinks to zero by T=64 there. Give the fixed-step baseline the same alignment before crediting a learned schedule.
- [cCZ2](https://openreview.net/forum?id=D4sQzdMvcG&noteId=alK99yaXGC) asked whether calibration doubles cost and called for direct training comparisons. The [ablation](https://openreview.net/forum?id=D4sQzdMvcG&noteId=Wj1oL1Md3g) improves ImageNet from 63.21 to 66.38 but slightly hurts two CIFAR cells. Neither a doubling nor negligible overhead follows from the number of phases. [Comparisons](https://openreview.net/forum?id=D4sQzdMvcG&noteId=cIe5CpbLOg) and [complexity reasoning](https://openreview.net/forum?id=D4sQzdMvcG&noteId=l3FYiFbyjM) span unlike architectures and omit measured training time.

## Verdict and research practice

The [chair](https://openreview.net/forum?id=D4sQzdMvcG&noteId=ABvE2VgW9W) cites three 6s and one 5 without a strong advocate, unresolved inference costs and suspected discrepancies in rival timesteps. [Reject](https://openreview.net/forum?id=D4sQzdMvcG&noteId=07L24g7Vyj). The disputed ImageNet table is numbered 8 in discussion and 6 on [p. 22](https://openreview.net/pdf?id=D4sQzdMvcG#page=22). Some entries differ across versions, including TET and PSN. The external originals have not been checked here. Preserve a table of changes with source settings. The best response can persuade individual readers and still leave the paper without a clear case for preferring the final artifact over the intermediate model.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer ejRD](https://openreview.net/forum?id=D4sQzdMvcG&noteId=h11qj0mkwQ) | 60 | substantive | A single precise interface question exposes an unreported operation. No recorded assessment of the answer. |
| [Reviewer 6VHG](https://openreview.net/forum?id=D4sQzdMvcG&noteId=UDcE7rdA9U) | 70 | substantive | Identifies an intermediate model as the natural comparator and follows up on missing revision evidence. Accepts modeled savings without device tests. |
| [Reviewer cCZ2](https://openreview.net/forum?id=D4sQzdMvcG&noteId=alK99yaXGC) | 60 | substantive | Connects an extra optimization phase to comparator selection and a before-after test. Doubling is an unsupported cost assumption. |
| [Reviewer sfK2](https://openreview.net/forum?id=D4sQzdMvcG&noteId=yXYBXAZ1Bn) | 80 | substantive | Uses named prior methods, spots a new fractional-signal issue in the revision and updates after the operation order is specified. Pipeline throughput remains open. |

Additional thread records · [Authors 21](https://openreview.net/forum?id=D4sQzdMvcG&noteId=mOIsgDDxfY) · [Authors 22](https://openreview.net/forum?id=D4sQzdMvcG&noteId=TW2pnMxaih) · [Authors 24](https://openreview.net/forum?id=D4sQzdMvcG&noteId=UornSorK8I)

<!-- checked pages=1-28 reviews=all discussion=all -->
