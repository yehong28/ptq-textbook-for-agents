# Gradient Norms, Not Attention Mass — Cheap Proxies for Layer-Wise KV-Cache Bit Allocation

Coverage | Paper: pp. 1–12, all extracted text including references and Appendix A. The manuscript covers two backbones, while the chair describes a later extension | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · G3Bjxzn3w6](https://openreview.net/pdf?id=G3Bjxzn3w6) · [Reject](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=VY1wcahLDd)

## A cheap check before reproducing an allocation study

The stated contribution is to compare an inherited KVmix gradient norm against clipped-position attention mass, key reconstruction MSE and directly measured single-layer damage. The authors fix symmetric rowwise key quantization, leave values at FP16 and give every signal a greedy upgrade rule. [§§3–4, pp. 4–5](https://openreview.net/pdf?id=G3Bjxzn3w6#page=4) use different calibration subsets and window lengths for different signals. Quality comes from the decoded halves of 24 WikiText-2 documents. This is a comparison of allocation recipes under one evaluation protocol.

[Table 1, p. 6](https://openreview.net/pdf?id=G3Bjxzn3w6#page=6) gives gradient rank correlations of 0.60 and 0.76 against isolated two-bit damage. [Table 2, p. 7](https://openreview.net/pdf?id=G3Bjxzn3w6#page=7) shows a real contrast at 3.25 key bits. Phi cross-entropy is 2.3995 with gradients and 2.4257 with measured damage, Llama 3.6121 and 3.7021. At 3.5 bits Llama's measured table does slightly better, 2.9551 against 2.9636, with paired p = 0.33 [§6.4, p. 8](https://openreview.net/pdf?id=G3Bjxzn3w6#page=8). Random allocation itself beats the interpolated uniform reference in some settings. That reference is a line through two results, so compare with realizable allocations before claiming a practical gain.

## Where reviewers differed

- [sLhz](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=H74Tfllk5b) liked the common evaluation, negative controls and restricted choices, accepting the proposed failure diagnosis. Questions remained about transfer, calibration resampling, dependence on the backward loss and when wider menus cause trouble. Determinism conditional on one sample leaves the calibration distribution untested.
- [7Q1z](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=5IjFweC5so) distinguished isolating signals from defeating published KVTuner. The paper itself describes multi-objective precision-pair search [§2, p. 2](https://openreview.net/pdf?id=G3Bjxzn3w6#page=2). Its baseline feeds isolated key damage to a different optimizer. More importantly, removing eight bits at a four-bit budget forces uniform four when that budget is exhausted. Recovery is automatic. The reviewer requested exact optimization of the original table, predicted versus realized joint damage, and a focused transfer check.
- [TuSz](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=aYDFPUEMnF) valued random and inverted controls but flagged presentation, bolding the numerically worse Llama result, omitted original pruning and clustering, and no downstream tasks. They asked for stage timings, the smaller model's slower calibration and total memory saved. [Table 3, p. 7](https://openreview.net/pdf?id=G3Bjxzn3w6#page=7) bundles all proxies at 90.5 versus 24 seconds and extrapolates search from one pass. With equally sized keys and values, dropping only keys from four to 3.5 bits cuts raw combined payload by **2.5%** before metadata. That is a calculation, not a measured deployment result.
- [ENrN](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=VdQ1jW0uMi) questioned novelty, explanation, breadth, gain and timing. [§4, p. 5](https://openreview.net/pdf?id=G3Bjxzn3w6#page=5) answers the estimation rule. The blanket statistical objection needs narrowing given paired differences on Phi and at 3.25 on Llama. Practical significance still needs a task.

## Audit the path as well as its endpoint

An additional reproducibility check follows from [Appendix A, p. 12](https://openreview.net/pdf?id=G3Bjxzn3w6#page=12). With the wide menu, Phi's search histogram has one layer at two bits when averaging 3.5, then **three** at two bits when averaging four. Under the stated upgrade-only rule from identical initialization, fixed damage table and tie resolution, a longer common path cannot increase that count. Ask for the upgrade trace and any budget-dependent changes before assigning a cause. A literal cap at the average also excludes four-bit layers used by successful fractional allocations.

[The chair](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=S28znfILXa) cites dynamic programming and Qwen2.5-7B after rebuttal, with three negative ratings over novelty and coverage. Neither those results nor an author reply appears in the archived paper or discussion. Keep the diagnostic open. Compare greedy and exact solutions under identical predictions, then evaluate both and uniform jointly. A poor predicted objective implicates optimization. A predicted winner that loses when deployed implicates the damage model or its transfer. Both failures can coexist.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sLhz](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=H74Tfllk5b) | 60 | substantive | Links transfer concerns to the few evaluation documents and restricted candidate set. No independent ranking check. |
| [7Q1z](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=5IjFweC5so) | 70 | substantive | Compares the actual search implementation with published KVTuner and separates signal isolation from beating a deployed search. |
| [TuSz](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=aYDFPUEMnF) | 60 | mixed | Catches the incorrectly emphasized result and missing search features. Many style concerns have little bearing on the finding. |
| [ENrN](https://openreview.net/forum?id=G3Bjxzn3w6&noteId=VdQ1jW0uMi) | 50 | mixed | Timing matters, but the manuscript already states how it was estimated. The broader criticism misses some existing evidence. |

<!-- checked pages=1-12 reviews=all discussion=all -->
