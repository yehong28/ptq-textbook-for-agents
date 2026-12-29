# Achieving Ultra-Low Latency and Lossless ANN-SNN Conversion through Optimal Elimination of Unevenness Error

Coverage | Paper: pp. 1–17, all extracted text including references, through Appendix A.8. OCR obscures portions of pp. 4, 6, 8, 10 and 13 | Reviews: 4/4 | Discussion: 5/5 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · 9pZhYkf80k](https://openreview.net/pdf?id=9pZhYkf80k) · [Reject](https://openreview.net/forum?id=9pZhYkf80k&noteId=2CNZtXXUfz)

## The equivalence being tested

QVM seeks a lossless mapping from a quantized activation to the spike count of a soft-reset integrate-and-fire neuron. Match the threshold to the ANN clip level and set simulation length T to level count L. Aggregate the preceding layer's counts and feed a constant fraction of the weighted total at each step. Under bounded currents and correct incoming counts, the intended count is the floor of normalized total input plus initial voltage in threshold units. Zero voltage implements floor and half threshold implements half-up rounding. [Equations 1–3, pp. 2–3](https://openreview.net/pdf?id=9pZhYkf80k#page=2), [Theorem 1, p. 5](https://openreview.net/pdf?id=9pZhYkf80k#page=5), [Equation 9 and Algorithm 1, pp. 7–8](https://openreview.net/pdf?id=9pZhYkf80k#page=7).

There are three distinct checks. Uniformity alone cannot ensure that a signed weighted sum divided by T lies between zero and threshold. The ceil rule starts exactly at threshold. At zero input, the inclusive firing rule emits once for any positive T while ceil of zero is zero. Page 7 recognizes integer exceptions, but silent inputs can occur systematically. Finally, the [propagation argument on p. 14](https://openreview.net/pdf?id=9pZhYkf80k#page=14) treats zero previous error as necessary. An upper bound cannot show that when a perturbation can stay within one bin.

## What the reviewers tested

* [EnBu](https://openreview.net/forum?id=9pZhYkf80k&noteId=GTEOCZnPpZ) questions whether computing a complete count and redistributing it has simply recast multilevel quantization, and asks how genuine event streams enter this simulation. The [response](https://openreview.net/forum?id=9pZhYkf80k&noteId=kWKvMBzkgi) defends the role of matched voltage and clarifies frame integration and channel merging. [Table 4, p. 16](https://openreview.net/pdf?id=9pZhYkf80k#page=16) reports 84.50% at T = 4 for CIFAR10-DVS under that treatment. The voltage matters, but this leaves open when layer two can start if it needs all of layer one's counts.
* [Ac34](https://openreview.net/forum?id=9pZhYkf80k&noteId=4THu9iK6Ha) finds the argument convincing and asks about leaky dynamics, temporal codes, sensitivity, energy and transformers. There is no direct reply. The shared energy and transformer evidence below covers part of that request. Leak would reweight earlier spikes and requires a fresh conservation argument.
* [KkAx](https://openreview.net/forum?id=9pZhYkf80k&noteId=Zerd93ruly) asks why exact conversion changes accuracy, alongside exposition, notation and hardware concerns. The [revision account](https://openreview.net/forum?id=9pZhYkf80k&noteId=UabG74t6zO) fits the visible notation table and moved algorithm. The [follow-up explanation](https://openreview.net/forum?id=9pZhYkf80k&noteId=CsPNq9Czn9) invokes imperfect firing and current variations without locating their first occurrence under averaged replay. [Table 2, p. 9](https://openreview.net/pdf?id=9pZhYkf80k#page=9) reports ImageNet ResNet-34 at 74.74% versus ANN 74.32%. Even an improvement rules out identical predictions on the same examples. The VGG paragraph gives conflicting L values of 8 and 16.
* [mu5E](https://openreview.net/forum?id=9pZhYkf80k&noteId=OdFJdAS5s2) requests executable details, calibration cost, energy and modern architectures. The [authors](https://openreview.net/forum?id=9pZhYkf80k&noteId=7PNgdg12ov) distinguish ANN training from SNN tuning and simulate single-image T = 8 energy. For VGG-16 the 3.89× operation advantage becomes about 1.13× using 32.11/28.39, for ResNet-34 3.32× becomes 1.04×. Memory traffic matters. The [transformer extension](https://openreview.net/forum?id=9pZhYkf80k&noteId=W9X7QnJwbW) uses hybrid nonlinearities and drops from 77.07 to 71.23 on ViT-S and 80.12 to 72.49 on ViT-B. The [chair](https://openreview.net/forum?id=9pZhYkf80k&noteId=iYZTOlTOcW) retains practical and prior-art concerns including the comparison to QCFS.

## Keep the initialization result and test the stronger claims separately

[Table 5, p. 16](https://openreview.net/pdf?id=9pZhYkf80k#page=16) gives a strong matched control. For floor at L = T = 8, ResNet-18 reaches 78.62% with zero initial voltage versus 64.60% with half threshold. Yet round at its matched voltage reaches 79.81% at T = 16 versus 79.56% at 8. Treat T = L as a principled candidate. Check exact counts on silent, integer, signed and saturated inputs, then locate the first discrepant layer on real examples. Compare wall time with direct count arithmetic and streaming spikes, including buffering, fill and drain.

[Appendix A.8, p. 17](https://openreview.net/pdf?id=9pZhYkf80k#page=17) discloses author LLM assistance with writing, editing and figures. That statement concerns the manuscript.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer EnBu](https://openreview.net/forum?id=9pZhYkf80k&noteId=GTEOCZnPpZ) | 70 | substantive | Connects the count aggregation operation to two separate questions of computational equivalence and input timing. Leaves scheduling unmeasured. |
| [Reviewer Ac34](https://openreview.net/forum?id=9pZhYkf80k&noteId=4THu9iK6Ha) | 50 | mixed | Names several meaningful scope limits but largely accepts the theorem without checking its boundary cases. |
| [Reviewer KkAx](https://openreview.net/forum?id=9pZhYkf80k&noteId=Zerd93ruly) | 60 | substantive | Spots the tension between exactness and changed accuracy. Does not isolate the first faulty operation. |
| [Reviewer mu5E](https://openreview.net/forum?id=9pZhYkf80k&noteId=OdFJdAS5s2) | 60 | mixed | Energy and calibration questions prompt useful numbers. The pseudocode concern is partly a matter of placement. |

<!-- checked pages=1-17 reviews=all discussion=all -->
