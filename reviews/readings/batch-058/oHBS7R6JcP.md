# DuaRot — Dual Rotation for Advanced Outlier Mitigation in Rotated LLMs

Coverage | Paper: pp. 1–24, all extracted text including references, through Appendix F. Figures assessed through extracted text and captions | Reviews: 4/4 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · oHBS7R6JcP](https://openreview.net/pdf?id=oHBS7R6JcP) · [Reject](https://openreview.net/forum?id=oHBS7R6JcP&noteId=Wd97EEL6o6)

## Does the new parameterization generalize better than the old one?

DuaRot trains a full rotation followed by a block diagonal rotation of width 64 by default, then multiplies them together for deployment. [Eqs. 7–10, p. 5](https://openreview.net/pdf?id=oHBS7R6JcP#page=5) establish orthogonality of the product. A full orthogonal matrix could already represent the product, so the interesting claim concerns optimization. A second change benchmarks dense multiplication against Walsh–Hadamard transforms and learns small online matrices up to a cutoff of 512 [Eq. 11, p. 6](https://openreview.net/pdf?id=oHBS7R6JcP#page=6). The global product can be folded away. Online rotations for attention and feed-forward activations still run.

[Table 3, p. 8](https://openreview.net/pdf?id=oHBS7R6JcP#page=8) is the best attribution check. On Llama 3 8B W4A4KV4 RTN the WikiText-2 perplexities are 8.00 for SpinQuant, 7.70 with dual rotation, 7.56 with the hardware rule, 7.49 together. Only 0.07 separates the full method from the hardware rule alone. [Tables 1–2](https://openreview.net/pdf?id=oHBS7R6JcP#page=7) show the combined improvement shrinking from 0.51 to 0.12 with GPTQ. On Llama 2 13B W4A4KV16 RTN perplexity improves from 5.40 to 5.19 while average task accuracy falls from 63.98 to 63.09.

## What the reviews added

* [5woP](https://openreview.net/forum?id=oHBS7R6JcP&noteId=4FEfAxRHUu) asked about baseline sources, parameter overhead, decoding and whether a larger trainable model fits the calibration domain. [The authors](https://openreview.net/forum?id=oHBS7R6JcP&noteId=QyWVYQqrqW) confirmed public-code reproductions and added a crossover. In [Tables 4–5, p. 9](https://openreview.net/pdf?id=oHBS7R6JcP#page=9), changing Llama 3 8B calibration from WikiText to C4 worsens WikiText perplexity from 7.49 to 7.92 and improves C4 from 11.42 to 11.19. [5woP kept a 3](https://openreview.net/forum?id=oHBS7R6JcP&noteId=T4MQY8Vzcm), attributing most gain to overfitting. The experiment establishes sensitivity within DuaRot. It cannot assign 0.43 of the 0.51 competing-method gap to overfitting because the corresponding SpinQuant change is missing.
* [ssJM](https://openreview.net/forum?id=oHBS7R6JcP&noteId=2yCW5FUJO6) wanted DuQuant, a 70B model, outlier visualization and system costs. [The authors](https://openreview.net/forum?id=oHBS7R6JcP&noteId=8RMfRrlMeO) point to different insertion sites and a shared optimizer with SpinQuant. [The reviewer](https://openreview.net/forum?id=oHBS7R6JcP&noteId=SbE0H7WnTf) identifies a reason that model size matters, citing unusual weight outliers. After [the authors' analogy](https://openreview.net/forum?id=oHBS7R6JcP&noteId=J4VK119hE9), [ssJM](https://openreview.net/forum?id=oHBS7R6JcP&noteId=u40FFFsxto) questioned which method actually keeps queries at higher precision. [The authors acknowledged the oversight](https://openreview.net/forum?id=oHBS7R6JcP&noteId=sr3wQBMDLi) and cited compute limits. [Appendix E](https://openreview.net/pdf?id=oHBS7R6JcP#page=23) clarifies folding differences. A common latency and memory budget would still let users compare both systems.
* [VPVv](https://openreview.net/forum?id=oHBS7R6JcP&noteId=7MVbesd7X5) also asked for direct outlier, memory, speed and scale evidence. [The response](https://openreview.net/forum?id=oHBS7R6JcP&noteId=yh7RzXu5iW) supplies token error plots and A100 measurements. [Figures 6–11](https://openreview.net/pdf?id=oHBS7R6JcP#page=19) concern error at selected layers, an indirect test of activation tails. The large-model question remains.
* [EjJF](https://openreview.net/forum?id=oHBS7R6JcP&noteId=wJ9PskcgdC) disputed automatic hardware adaptation, requested broader timings and isolated rotations, and queried the width-128 near tie. [The reply](https://openreview.net/forum?id=oHBS7R6JcP&noteId=QPn6x05gah) gives training times around 25–30 minutes, clarifies the ablation baseline and adds [three GPU microbenchmarks](https://openreview.net/pdf?id=oHBS7R6JcP#page=22) and [local-only tests](https://openreview.net/pdf?id=oHBS7R6JcP#page=24). The instability explanation remains conjectural. [The reviewer raised the score to 6](https://openreview.net/forum?id=oHBS7R6JcP&noteId=aQIi8vDxQb).

## What survives

[Tables 11–14](https://openreview.net/pdf?id=oHBS7R6JcP#page=21) make two reference points essential. At batch one, 2048 prompt tokens and 50 decode steps, DuaRot takes 3912 ms end to end versus QuaRot 4591 and FP16 2459. At batch two DuaRot even trails QuaRot, 5120 versus 4547 ms. Peak memory at batch one falls from 13.663 to 3.898 GB for both quantized methods [Table 11](https://openreview.net/pdf?id=oHBS7R6JcP#page=20). Preserve the memory saving and phase-specific improvement.

[The chair](https://openreview.net/forum?id=oHBS7R6JcP&noteId=dbqFPWhNZF) emphasized unresolved transfer. Fit both methods on both corpora with matched clipping searches, repeat rotation seeds, and report their paired gap on each held-out corpus. That design distinguishes shared domain dependence from an extra sensitivity caused by the new parameterization.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 5woP](https://openreview.net/forum?id=oHBS7R6JcP&noteId=4FEfAxRHUu) | 70 | substantive | Requests a second corpus after spotting the discrepancy between perplexity and task scores. Follow-up draws a stronger comparative conclusion than the one-method crossover allows. |
| [Reviewer ssJM](https://openreview.net/forum?id=oHBS7R6JcP&noteId=2yCW5FUJO6) | 80 | substantive | Presses across multiple replies on the competing implementation and query precision, and motivates the size boundary with a model-specific failure mode. No direct comparator run. |
| [Reviewer VPVv](https://openreview.net/forum?id=oHBS7R6JcP&noteId=7MVbesd7X5) | 50 | mixed | Asks for relevant cost and outlier measurements without identifying which stage or statistic distinguishes the proposed changes. |
| [Reviewer EjJF](https://openreview.net/forum?id=oHBS7R6JcP&noteId=wJ9PskcgdC) | 70 | substantive | Finds the near tie at width 128, tests the meaning of the omitted component and distinguishes a cutoff from adaptation. Does not press on the incomplete large-factor answer after revision. |

<!-- checked pages=1-24 reviews=all discussion=all -->
