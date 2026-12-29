# Quantize, Evict, or Both? When Mixed KV-Cache Allocation Pays, and Why its Distortion Proxy Misleads
Coverage | Paper: submitted extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=M33a4XnrZE) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=M33a4XnrZE&noteId=UnlnHskulC)

## Does the right allocation survive the choice of metric?

SIEVE is an instrument for asking when a key cache benefits from mixing eviction with several precisions. Values stay exact. [Section 2](https://openreview.net/pdf?id=M33a4XnrZE#page=3) linearizes the attention output with respect to each key's logit. With mean-zero residuals and vanishing cross-token covariance, the importance weight is squared attention times squared distance from the value to the head output. [Appendix B](https://openreview.net/pdf?id=M33a4XnrZE#page=14) derives the exact set-eviction error, which contains cross terms and a denominator depending on total removed attention mass. Discarding both yields a separable approximation where eviction costs one unit of distortion per importance weight. Quantizing to two bits becomes dominated where its logit-noise variance reaches one. D₂ counts the fraction of heads in that condition.

Two safeguards in the paper matter. The authors actually quantize or evict and recompute attention to score each assignment. They also let both the mixed policy and eviction use lagged information for the main comparison. [Sections 3–4](https://openreview.net/pdf?id=M33a4XnrZE#page=4) nevertheless use a hindsight gain G+ that clips head-level losses to a ratio of one. Its rank correlation of −0.978 with D₂ across 25 model-context cells characterizes the opportunity to lower output error if a selector knew the best family. [Table 6](https://openreview.net/pdf?id=M33a4XnrZE#page=18) shows the held-out model prediction advantage over simpler concentration statistics is much smaller. [Table 5](https://openreview.net/pdf?id=M33a4XnrZE#page=17) distinguishes slow family choice from fast token reassignment. The reported 90th-percentile family regret is 1.00, while frozen token assignments cost 2.52–4.30× the error of lag-one assignments.

## The counterexample worth keeping

[Table 9](https://openreview.net/pdf?id=M33a4XnrZE#page=19) compares Llama-3.1-8B at 128k and two key code bits. Routed SIEVE has output error 0.094 and task score 0.442. Dense TurboQuant has 0.706 and 0.942. This divergence persists **after exact recomputation**, so improving a local distortion approximation alone need not help. At both budgets 36% of the router's single- and multi-key answers retain the correct first three digits but miss the number. Only 23% are proper prefixes. [Section 5](https://openreview.net/pdf?id=M33a4XnrZE#page=7) reports positional pooling lowers that broad failure rate from 39% to 9% at 8k and 44% to 11% at 32k for the interior. It raises mean score from 0.458 to 0.756. Mistral's corresponding score rises only from 0.070 to 0.172. The prespecified test at 128k remains missing.

## What each reviewer would change

- [ARm4](https://openreview.net/forum?id=M33a4XnrZE&noteId=Tvwsv7Psgv) credits that diagnosis, paired evaluation and sensitivity to question visibility. They ask for non-retrieval tasks, lossy values, H2O with its customary protected tokens, reruns near the 0.15 interprocess difference threshold and real serving costs. [Appendices D–F](https://openreview.net/pdf?id=M33a4XnrZE#page=17) explain the median cross-process discrepancy of 0.04 and the LongBench-v2 screen. On two 52-question development blocks even a per-question oracle wins only three and two extra questions. A benchmark that barely distinguishes policies cannot validate broad transfer.
- [hRRP](https://openreview.net/forum?id=M33a4XnrZE&noteId=VMo5QvM9b5) separates the Lagrange subproblem in [Appendix C](https://openreview.net/pdf?id=M33a4XnrZE#page=15) from a globally optimal discrete allocation. A multiplier can skip feasible budgets. Test tiny exact allocations, reporting ties, unused bits and gaps to both a discrete surrogate optimum and a recomputed-error optimum. The reviewer also asks whether D₂ transfers to a second quantizer and whether smoothing recovers at least half the prespecified gap while changing actual error and truncation.
- [m6az](https://openreview.net/forum?id=M33a4XnrZE&noteId=nwYIizF2Sb) values the controlled measurements and asks whether a second quantizer preserves rank, threshold or both. They also request equal memory, paired uncertainty on Qwen, non-retrieval validation and a measured serving path. [Table 2](https://openreview.net/pdf?id=M33a4XnrZE#page=6) gives KIVI-128 and KVQuant scores 0.986 and 0.987 versus 0.962 for the router in the Qwen rerun. At nominal two bits they consume 2.25 and 2.33 versus 2.08 effective key bits. Table 7 flags that KVQuant was fit on the prompt itself.

No author response is archived. The [chair](https://openreview.net/forum?id=M33a4XnrZE&noteId=cEAdMazl5o) wanted systems evidence. Teach the comparison as a retrieval result under pre-question compression, fixed after prefill. A decisive next test randomizes answer token length while holding first-token salience fixed, matches effective bytes including values, and records span survival, distortion and accuracy together. The reported eager path [p. 21](https://openreview.net/pdf?id=M33a4XnrZE#page=21) leaves scoring, compaction and reallocation costs open.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ARm4](https://openreview.net/forum?id=M33a4XnrZE&noteId=Tvwsv7Psgv) | 70 | substantive | Notices the missing customary protection in the H2O comparator and links evaluation to question visibility. |
| [hRRP](https://openreview.net/forum?id=M33a4XnrZE&noteId=VMo5QvM9b5) | 70 | substantive | Distinguishes the multiplier solution from the discrete optimum. The possibility of unreachable budgets can be checked exactly on small cases. |
| [m6az](https://openreview.net/forum?id=M33a4XnrZE&noteId=nwYIizF2Sb) | 70 | substantive | Separates transfer of the rank from transfer of the switching threshold. Requests a second quantizer at equal memory. |

<!-- checked pages=1-21 reviews=all discussion=all -->
