# Not All Calibration Data Are Equal — Optimizing Calibration Data for Post-Training Quantization

Coverage | Paper: pp. 1–20, all extracted text including references | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · DC8YwjcpYE](https://openreview.net/pdf?id=DC8YwjcpYE) · [Reject](https://openreview.net/forum?id=DC8YwjcpYE&noteId=OgUVgUNzDg)

## The budget that actually binds

CalibSelect asks whether one can choose a good calibration set without running full PTQ on every candidate. [Equations 1–13, pp. 4–7](https://openreview.net/pdf?id=DC8YwjcpYE#page=4) describe two set scores. CARS averages log ratios of 90th to 10th percentiles across examples for four activation summaries. LSDS perturbs each layer separately and caches the positive part of each example’s NLL increase. It divides variation in mean sensitivity across layers by typical resampling variability within a layer plus a small constant. Both scores receive a robust sigmoid normalization fixed after the first round.

[Algorithm 1 and Appendices B–C, pp. 13–15](https://openreview.net/pdf?id=DC8YwjcpYE#page=13) screen 100 random sets, then refine the best two through up to 100 swaps each. The perturbation uses symmetric four-bit G128 weights regardless of which final quantizer runs. [Appendix H, pp. 19–20](https://openreview.net/pdf?id=DC8YwjcpYE#page=19) states a revealing failure mode. Identical sensitivity vectors with unequal layer entries can produce an enormous LSDS because resampling variability vanishes. Such samples can be redundant. Activation summaries also discard channel identity.

[Tables 1–2 and Figure 5, pp. 8–9](https://openreview.net/pdf?id=DC8YwjcpYE#page=8) support a benefit at fixed final sample count. On Qwen2.5-7B with AWQ the mixed-pool perplexity is 12.3919 versus 12.6837 without refinement. BoolQ improves 0.34 percentage points on average over random selection. [Appendix D, pp. 15–16](https://openreview.net/pdf?id=DC8YwjcpYE#page=15) reports 46 wins in 64 individual comparisons. The highlighted 8.23% is a maximum against ACDM.

## Which challenges drew useful evidence

- [3bfr](https://openreview.net/forum?id=DC8YwjcpYE&noteId=KOYh3Ymo6o) liked the result but asked where increased range and discrimination stop helping. [The rationale](https://openreview.net/forum?id=DC8YwjcpYE&noteId=VwJySXxAoC) treats coverage as a surrogate for encountering typical inference states. [Additional analyses](https://openreview.net/forum?id=DC8YwjcpYE&noteId=fmRzvJXXQx) report saturation with fluctuations and a qualitative match between sensitive layers identified by 128 LSDS-selected examples and a 2,000-example reference. [The authors](https://openreview.net/forum?id=DC8YwjcpYE&noteId=LyidqHHIbI) give no universal threshold. This still leaves room to quantify agreement at the top few layers and test it on a separate target distribution. No corresponding reviewer follow-up appears.
- [FGML](https://openreview.net/forum?id=DC8YwjcpYE&noteId=MxvXHJISBq) asked for a formal statistical argument, task accuracy, Hessian-based methods, SelectQ and calibration-free alternatives. [The derivation](https://openreview.net/forum?id=DC8YwjcpYE&noteId=1Kw1b0Lsef) correctly connects linear output error to the activation second moment. Scalar energy and marginal quantiles cannot identify its orientation relative to the weight error. [New tests](https://openreview.net/forum?id=DC8YwjcpYE&noteId=kxQ6sr7JeA) show gains with GPTQ and two-bit SpQR. [The broader comparison](https://openreview.net/forum?id=DC8YwjcpYE&noteId=xIS3zgxIv3) distinguishes complete pipelines from selectors. On Qwen, ReRound beats AutoRound with CalibSelect but loses to AWQ with CalibSelect. [FGML](https://openreview.net/forum?id=DC8YwjcpYE&noteId=9kgW2zioCR) acknowledged the answers without committing to a score change.
- [DkNK](https://openreview.net/forum?id=DC8YwjcpYE&noteId=hbJ5CyFLNC) asked about novelty, bit width, other domains, opposing metric trends and cost. [The reply](https://openreview.net/forum?id=DC8YwjcpYE&noteId=jqj6Hrm3FK) adds a VLM perplexity result and reports 1,541 seconds against 258 for CoLA, 127 for ACDM and 99 for SelectQ. That reply gives SelectQ AWQ perplexity 12.7057 versus 12.6693 in the answer to FGML. [The clarification](https://openreview.net/forum?id=DC8YwjcpYE&noteId=MUItHu0Q2G) compares scores only within budget. [DkNK retained cost concerns](https://openreview.net/forum?id=DC8YwjcpYE&noteId=iMyDQconT7). [A later answer](https://openreview.net/forum?id=DC8YwjcpYE&noteId=1SYeCjtCZM) reduces elapsed time to 387.47 seconds with multiple GPUs without specifying aggregate GPU time.

## A stronger baseline than another selector

The [chair](https://openreview.net/forum?id=DC8YwjcpYE&noteId=YPaKNuOtlF) recognized that [Table 7, p. 18](https://openreview.net/pdf?id=DC8YwjcpYE#page=18) gives 12.4660 with 16 selected examples against 12.5914 with 128 random ones, then asked when profiling the pool pays. For 100 independent uniform draws of m distinct examples from 1,400, the expected number touched is 1,400 × [1 − (1 − m/1,400)^100]. That is about 956 even at m = 16, and 1,387 at m = 64, before local search. Each new example can require L + 1 forwards. Compare full-pool calibration where feasible, progressively larger random subsets, first-layer-only selection and the full selector at matched total GPU time. Report first-use and cache-reuse costs separately. A small final set can represent a large data-access budget.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [DkNK](https://openreview.net/forum?id=DC8YwjcpYE&noteId=hbJ5CyFLNC) | 70 | substantive | Reconsiders the added evidence and singles out the remaining preparation overhead. Distinguishes it from accuracy and perplexity. |
| [FGML](https://openreview.net/forum?id=DC8YwjcpYE&noteId=MxvXHJISBq) | 60 | substantive | Connects a statistical justification to testing Hessian-based methods and task accuracy. The acknowledgment gives little evidence of reevaluation. |
| [3bfr](https://openreview.net/forum?id=DC8YwjcpYE&noteId=KOYh3Ymo6o) | 60 | substantive | Probes the point where greater range ceases to help discrimination. No independent threshold test visible. |

<!-- checked pages=1-20 reviews=all discussion=all -->
