# MXSens — Sensitivity-Aware Mixed-Precision Quantization for Efficient LLM Inference

Coverage | Paper: pp. 1–23, all extracted text including references, through Table 10. The separate anonymous code and graphical traces were outside the extracted text | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · 883lVZEH6m](https://openreview.net/pdf?id=883lVZEH6m) · [Reject](https://openreview.net/forum?id=883lVZEH6m&noteId=qdRS9JZdmZ)

## What is actually assigned

The proposal spends one 8-bit block per linear layer on extreme outliers, then spreads intermediate precision across more modest outliers. A 32-element MXINT block shares one power-of-two scale. [Algorithm 1](https://openreview.net/pdf?id=883lVZEH6m#page=4) ranks input columns by the diagonal of XᵀX, the sum of squared activations per column. [Algorithm 3](https://openreview.net/pdf?id=883lVZEH6m#page=16) ranks **layers** by squared change in final activations when one layer is quantized, normalized by the largest change. This second score is measured directly, despite the chair’s description of two Hessian estimates. [Algorithm 2](https://openreview.net/pdf?id=883lVZEH6m#page=6) fixes the first 32 ranked columns at eight bits, assigns some of the rest six in proportion to layer sensitivity and leaves the remainder at four.

This is an interesting hypothesis about marginal returns. Is the next byte better spent widening moderately sensitive channels or giving the most sensitive channels two more bits? [Appendix A.4](https://openreview.net/pdf?id=883lVZEH6m#page=17) upgrades selected columns from six to eight incrementally. [A.7](https://openreview.net/pdf?id=883lVZEH6m#page=19) varies the number of eight-bit columns from 32 through 160. Both allow cost to change. A clean test exchanges one 8-bit block plus one 4-bit block for two 6-bit blocks at the same width, scale count and output dimension. Compare alternate assignments under the same physical grouping.

## Four requests, checked against the manuscript

[DuvT](https://openreview.net/forum?id=883lVZEH6m&noteId=GOGkHqDdrg) recognizes prior layer search and outlier protection, asks how heterogeneous tiles synchronize and points out that the ranking ignores the size of the weight perturbation. Eq. 1 itself includes that perturbation. Rank by estimated error saved upon upgrading, then measure actual improvement on held-out data. The request for MMLU already has partial coverage in [Table 4](https://openreview.net/pdf?id=883lVZEH6m#page=18), though baseline comparisons there remain missing.

[SpFs](https://openreview.net/forum?id=883lVZEH6m&noteId=6wNrbwE9Sz) says Atom’s implementation already contains the column score even though the paper omits it, and points to SliM-LLM and MixLLM. That is a precise lead to check in versioned code, not established here. Isolate what changes when the same ranking and budget are run with and without the intermediate tier and layer reallocation. A new storage format alone cannot answer that.

[DufF](https://openreview.net/forum?id=883lVZEH6m&noteId=Rq9ohN0UMe) requests modern mixed-precision and rotation comparisons, especially ResQ, evidence for rotation incompatibility and a layout avoiding alignment penalties. The fixed-32 objection needs narrowing. A.7 does compare larger multiples, but leaves zero blocks in some layers and reallocating their budget elsewhere untested. [Section 6](https://openreview.net/pdf?id=883lVZEH6m#page=9) estimates 3% latency overhead by making 1% of operations four times as costly. [A.2](https://openreview.net/pdf?id=883lVZEH6m#page=16) reports PyTorch emulation, leaving packing, gathers and utilization unmeasured.

[6VfQ](https://openreview.net/forum?id=883lVZEH6m&noteId=SvTknJB9VZ) asks about calibration memory, generalization to MXFP, block count and cache handling. The full matrix in Algorithm 1 is avoidable by streaming sums of squares. The separately repeated whole-model evaluations in Algorithm 3 still require timing. A.2 keeps Softmax in FP16 and uses 4/8 for cache, with limited detail on cache ranking. The reviewer’s Figure 1–2 characterization and claim of consistent wins are unreliable. [Page 5](https://openreview.net/pdf?id=883lVZEH6m#page=5) labels these as error propagation and allocation plots.

## Two checks before expensive jobs

First, [Theorem A.1](https://openreview.net/pdf?id=883lVZEH6m#page=16) solves a continuous average over input columns. Actual full blocks require integer multiples of 32, whereas Algorithm 2 floors to individual columns. One layer of width 4,096 already needs 4 + 128/4,096 = 4.03125 mantissa bits per value before a single six-bit block. A global budget can average across wider layers, but counting weight bytes also requires multiplying by output widths. Add 0.25 bits per value for the exponent as [Section 5.1](https://openreview.net/pdf?id=883lVZEH6m#page=7) does, then measure the serialized model.

Second, match the cache. The [abstract](https://openreview.net/pdf?id=883lVZEH6m#page=1) reports LLaMA-3-8B perplexity 7.63 at KV4. [Tables 2](https://openreview.net/pdf?id=883lVZEH6m#page=8) and [5](https://openreview.net/pdf?id=883lVZEH6m#page=19) both give **7.99 at KV4 and 7.63 at KV16**. KV4 still beats RRS at 8.42 there, while Qwen loses 9.95 to 9.37. Preserve the local result and withdraw universal superiority. The [chair](https://openreview.net/forum?id=883lVZEH6m&noteId=jcxL54ArSx) emphasizes novelty, hardware and baseline gaps. No author reply is archived. [A.1](https://openreview.net/pdf?id=883lVZEH6m#page=16) discloses language-model editing and guideline checks separately from evaluation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer DuvT](https://openreview.net/forum?id=883lVZEH6m&noteId=GOGkHqDdrg) | 70 | substantive | Links tile synchronization and the missing weight-error term to concrete risks. Misses existing MMLU rows. |
| [Reviewer SpFs](https://openreview.net/forum?id=883lVZEH6m&noteId=6wNrbwE9Sz) | 70 | substantive | Identifies a checkable implementation-level overlap and a prior global allocation comparison. No code revision is linked for independent confirmation. |
| [Reviewer DufF](https://openreview.net/forum?id=883lVZEH6m&noteId=Rq9ohN0UMe) | 60 | substantive | Connects grouping and the rotation premise to experiments. Overlooks the larger-block sweep and overstates the role of Hessians. |
| [Reviewer 6VfQ](https://openreview.net/forum?id=883lVZEH6m&noteId=SvTknJB9VZ) | 50 | mixed | Raises real cache and calibration questions, but describes the wrong figures and repeats claims contradicted by the tables. |

<!-- checked pages=1-23 reviews=all discussion=all -->
