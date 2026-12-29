# k-Odd One Clear (k-OOC), a novel GPU kernel that improves quantization accuracy and speed of GPTQ algorithm
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=OioOio3bmx) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=OioOio3bmx&noteId=uKuSQ3AiqX)

## A speedup for making a model

The authors target the time required to create a very low-bit checkpoint. [Sections 2–3.3](https://openreview.net/pdf?id=OioOio3bmx#page=3) distinguish module reconstruction from whole-model perplexity. Keep a baseline GPTQ run and a second run that tries treating part of one salient group specially. For the latter, rank groups, scan a fraction, use a probe input to choose a local result, then propagate that run's activations. Validation perplexity picks between whole-model runs. This is selection with a baseline fallback, despite the paper's ensemble terminology.

Rows, independent model trajectories and candidate group choices are parallelizable. Error compensation still orders successive groups. [Figure 2 and §3.4](https://openreview.net/pdf?id=OioOio3bmx#page=6) explain batching choices into chunks bounded by GPU memory, with separate copies of quantized results and errors. [Algorithms 1–2](https://openreview.net/pdf?id=OioOio3bmx#page=15) offer a useful outline but omit a crucial implementation detail.

**What exactly changes in the selected group?** [Section 4.1](https://openreview.net/pdf?id=OioOio3bmx#page=7) sets high and low bits *both* to 2, the special fraction to 0.1 and scan fractions from 0.1 to 1. [Equations 4–5](https://openreview.net/pdf?id=OioOio3bmx#page=4) charge two sets of metadata in the exceptional group. This is consistent with potentially valuable extra scale freedom. The pseudocode only switches high and low precision and does not specify splitting or reconstructing the subset. A literal width switch does nothing here. Require an example with the actual scale groups, assignment, how the decoder identifies them, and a round-trip packed size. Framing the measured gain as extra bit depth is premature.

The [storage calculation](https://openreview.net/pdf?id=OioOio3bmx#page=12) usefully counts flags and masks. Check its arithmetic before citing it. With the given f = 16, g = 128, GPTQ(2) costs 2 + 18/128 = 2.140625 bits per weight before alignment. The PB-LLM limiting expression with h = 8, l = 1 and p = 0.1 gives 1 + 32/128 + 0.8 + 0.9 = 2.95, whereas the paper reports 2.75. The BiLLM example shifts between low widths one and two. Measured artifact sizes would settle these assumptions.

## The reports and the tables

* [KLZe, 5](https://openreview.net/forum?id=OioOio3bmx&noteId=magMfXm4IB) requested modern comparisons, kernel profiling, a roofline and actual occupancy. [Page 5](https://openreview.net/pdf?id=OioOio3bmx#page=5) multiplies a maximum resident block count by SM count. [Appendix A.3](https://openreview.net/pdf?id=OioOio3bmx#page=14) notes shared memory and one thread per block, which does not establish achieved utilization. Measure active warps, register and shared-memory limits, traffic and synchronization for each chunk size.
* [R4zW, 3](https://openreview.net/forum?id=OioOio3bmx&noteId=XmlAUrOlzb) also questioned occupancy, cited earlier effective-bit accounting and wanted QuIP at matched storage, modern models and downstream reasoning. [Table 1](https://openreview.net/pdf?id=OioOio3bmx#page=8) makes the quality concern concrete. C4 test perplexity on OPT-125M improves from 174.25 to 143.74 at full scan while FP16 is 22.14. On LLaMA 7B a 0.2 scan improves C4 from 24.22 to 23.76 while WikiText-2 worsens from 46.49 to 114.08. The caption's blanket improvement conflicts with these cells. [Tables 6–8](https://openreview.net/pdf?id=OioOio3bmx#page=17) add other calibration sets and an order study.
* [nUGr, 5](https://openreview.net/forum?id=OioOio3bmx&noteId=BP4AXvFrCJ) wanted MMLU/GSM8K and a real inference implementation. This is a useful distinction even if the predicted requirement for mixed-width GEMM does not follow at equal widths. Irregular scales and placement can still cost time. [Tables 2–3](https://openreview.net/pdf?id=OioOio3bmx#page=9) report 9.86× for small models with scanning **off** versus original GPTQ, 22.84× at full scan versus naive Python OOC, and just 1.03× at full scan for large models against the batched implementation. None times decoding.

The [chair](https://openreview.net/forum?id=OioOio3bmx&noteId=AEnD0VvR24) cited narrow baselines, workload, metrics and profiling. No rebuttal followed. Preserve independent candidate batching and the explicit fallback. Compare ordinary GPTQ, two independent GPTQ calibrations with the same fallback, and split-scale search with frozen probe and validation budgets. Report preprocessing time, peak memory, packed bytes, decode speed and held-out losses separately. This would reveal how much the exceptional group adds over purchasing a second chance to select a checkpoint.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [KLZe](https://openreview.net/forum?id=OioOio3bmx&noteId=magMfXm4IB) | 60 | substantive | Identified meaningful resource constraints beyond peak block counts. No measured profile or exact comparator was supplied. |
| [R4zW](https://openreview.net/forum?id=OioOio3bmx&noteId=XmlAUrOlzb) | 70 | substantive | Challenged the 132 × 32 occupancy calculation and prior accounting claims with named alternatives, without a matched rerun. |
| [nUGr](https://openreview.net/forum?id=OioOio3bmx&noteId=BP4AXvFrCJ) | 60 | mixed | Separated offline quantization from decoding. The assumed need for different operand widths is questionable at h = l = 2. |

<!-- checked pages=1-19 reviews=all discussion=all -->
