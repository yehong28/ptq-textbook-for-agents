# Hadamard Domain Training with Integers for Class Incremental Quantized Learning

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=HwQ8NVvdmm#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=HwQ8NVvdmm) · [Chair](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=hCfFuTBsLk) · [Reject](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=lIKJOAC9V0)

## Can quantized training avoid compounding forgetting?

HDQT targets devices that update a classifier as disjoint classes arrive. It spreads the inputs to backward matrix multiplications with fixed Hadamard blocks, rounds sensitive tensors stochastically and divides forward reductions into 32-element tiles (§3, pp. 4–6). The software emulates four-bit multiply inputs and eight-bit accumulators. Comparison with FP16 at training time is central.

[2d5P](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=LqEfRYBdgH) requests normalization, clearer plots, recent incremental learners, larger tasks, a 12-bit comparison and a no-transform test. The [authors](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=MY81dJwP6Z) defend edge-scale data, add a failed LUQ comparison and normalize the recursion. Page 5 still mixes conventions. A normalized symmetric Hadamard matrix squares to the identity. Even an unnormalized matrix times its actual inverse yields the identity. The [ablation reply](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=SAYzZzomfD) supplies the central result. HAPT iCaRL accuracy without the transform is 48.11 with standard deviation 21.4 over five runs (A.4), versus 82.56 over twenty runs in Table 1.

[q1uv](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=GZTj0Y5sW3) initially suspects extra trainable parameters. The [authors](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=ifgpD7brNp) explain fixed blocks rebuilt when output size changes. In [follow-up](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=YjZBJuibGU) the reviewer distinguishes adaptive ranges from the transform itself. This matters because the ablation establishes usefulness within continual training. To establish a special role at task transitions, also remove the transform in ordinary training and measure the difference in penalties.

## Check the denominator of an energy claim

[ZGvQ](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=xT7LvJApFg) identifies forward Hadamard and chunked-accumulation precedents and asks about rounding bias, double quantization, forgetting and hardware. The [design reply](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=Qr5MN2G3Fa) narrows novelty to backward transforms and forward-only tiling (A.6). The [rounding reply](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=2s24sGU94f) adds gradient diagnostics (A.13–14). The [cost reply](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=pOPilGMMSX) reports negligible accuracy effects of avoiding requantization (A.7) but misstates transform savings. Tables 3 and 5 give HAPT hidden-layer estimates of **222.8 µJ without** and **1,078.3 µJ with** the transform, using a dense cost model. Subtracting the respective FP16-relative factors of 22.2 and 4.5 cannot produce a 17.7-fold saving. Narrowing only the HDQT accumulator from 16 to eight bits reduces 1,512.1 to 1,078.3 µJ.

[YCXn](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=p0Bwq2JX5F) presses for realistic use cases, from-scratch comparisons, runtime and random-rounding costs. The [new comparisons](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=B2WkxfWhK5) and [hardware discussion](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=GshxvdHB8t) earn a [score increase](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=XsDlpCEqrs). Fixed epochs and estimated per-step energy leave wall time and energy to target accuracy unresolved.

The [chair](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=hCfFuTBsLk) questions fundamental novelty. The useful empirical question survives. On CIFAR100, BiC loses 2.47 points while iCaRL loses 5.95 in Table 1. Comparing highly correlated accuracy curves cannot establish equal forgetting rates. Track each class from acquisition to retention because lower initial peaks can reduce a forgetting score mechanically.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ZGvQ](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=xT7LvJApFg) | 70 | substantive | Separates accumulator savings, double quantization and gradient errors. The response leaves the deployment estimate unresolved. |
| [YCXn](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=p0Bwq2JX5F) | 70 | substantive | Connects hardware assumptions to training costs and updates after new comparisons. No timing measurements followed. |
| [q1uv](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=GZTj0Y5sW3) | 60 | mixed | Initially misreads a fixed transform but correctly separates adaptive ranges in follow-up. |
| [2d5P](https://openreview.net/forum?id=HwQ8NVvdmm&noteId=LqEfRYBdgH) | 70 | substantive | Requests the most informative component removal and checks normalization. The proposed formula itself contains a recursive indexing slip. |

<!-- checked pages=1-24 reviews=all discussion=all -->
