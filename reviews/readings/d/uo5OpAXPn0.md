# DAMP · What can a shared decay factor change?

[ICLR 2027 manuscript](https://openreview.net/pdf?id=uo5OpAXPn0#page=1) · [Rejected](https://openreview.net/forum?id=uo5OpAXPn0&noteId=jZ8JecgP5k) · [Expert intuitions](../../intuition.md)

## Which workload exposes the damage?

A hybrid model keeps a fixed-size recurrent matrix alongside attention caches. Every decode step reads, updates and rewrites that matrix. The authors ask whether one can reduce this traffic without destroying long generated solutions. [Table 1](https://openreview.net/pdf?id=uo5OpAXPn0#page=7) on Qwen3.6-35B shows an unusually strong warning about the choice of test. After value scaling and reordering, nine-bit effective INT8 storage scores 84.59 on MMLU-Pro against 84.66 for FP32. [Table 6](https://openreview.net/pdf?id=uo5OpAXPn0#page=17) shows at most 0.13 point difference on RULER up to 128K. Yet AIME drops 85.46 to 63.98 and LiveCodeBench 86.95 to 64.51. Long input and repeated writing during generation can stress different parts of the system. The prefill path requantizes at chunk boundaries. Decode does it every step.

[Appendices A.1–A.4](https://openreview.net/pdf?id=uo5OpAXPn0#page=15) specify distinct splits of twelve prompts for fitting, choosing settings and validating, with six scoring anchors per trajectory. The model generated 4,096 tokens even when early stopping would have been possible. Each low-precision row pays eight bits plus one FP32 scale per 32 entries. Protecting 16 of 128 rows per head at 16 bits costs (16×16 + 112×9)/128 = **9.875 bits**. This is about 69% less storage than FP32 and 38% less than FP16, before any unrelated allocations. The projection permutations are absorbed offline. The fused update still uses FP32 arithmetic.

## Which score changes the allocation?

On fixed inputs, [Eq. 12](https://openreview.net/pdf?id=uo5OpAXPn0#page=4) propagates earlier state error using learned decay followed by a key-dependent partial erasure, then adds local error. Output also depends on the reading query. [Eq. 15](https://openreview.net/pdf?id=uo5OpAXPn0#page=6) is a cheaper surrogate. On FP32 calibration trajectories, measure each row's local error energy and multiply by the sum of squared survival factors through 256 future updates, including the initial error. Average these products over anchors. This omits the key-dependent erasure, cross-terms, downstream query and changes to future inputs.

KDA has different decay per row. GDN shares decay within a head. With fixed slots per head, a positive multiplier applied to final scores cannot change the order. But let eᵤ be row u's local error energy and w the common time-varying retention weight. The actual average is

    mean(w eᵤ) = mean(w) mean(eᵤ) + cov(w, eᵤ)

using the population convention. Only the covariance term can change the within-head order relative to mean error in GDN. For two equally weighted anchors take errors (4, 0) and (0, 3). With w = (1.1, 2), the first row wins by raw mean 2 versus 1.5 but loses by weighted mean 2.2 versus 3. [Appendix D](https://openreview.net/pdf?id=uo5OpAXPn0#page=18) explicitly makes the temporal distinction. A direct control is to permute the weights over anchors within a head, retaining their distribution while breaking alignment, then compare changed selections and held-out loss. The roughly 92–93% split agreement in Table 7 measures repeatability of the whole selector. It cannot isolate the additional effect of decay.

## Reviews and disposition

* [gLN6](https://openreview.net/forum?id=uo5OpAXPn0&noteId=nFYL09qfmq) credited the temporal premise and accuracy recovery. The key question was whether fixed-size states remain a significant fraction of memory and time as attention grows. The main [timings](https://openreview.net/pdf?id=uo5OpAXPn0#page=9) use prompts of 256 tokens and 64 outputs, batches 16–256. At 256, Qwen token time falls 19% against FP32 and Kimi-K3 7.3%. The 2.59× number is for an operator. The [four-turn test](https://openreview.net/pdf?id=uo5OpAXPn0#page=19) is a different benefit. Under fixed cache memory Kimi-K3 prefix hit rate rises from 56.96% with BF16 to 65.29%, mean first-token delay falls from 35.646 to 30.464 seconds.
* [NLn3](https://openreview.net/forum?id=uo5OpAXPn0&noteId=zQe4qKex7D) liked the cache test and asked for a practical batch near eight, the 16-bit comparator and mismatched calibration lengths and domains. Broad agreement of head decay across tasks does not answer the downstream mismatch question. Nor does the Qwen profile make state updates the largest expense. Figure 1 gives them 24.3% against 55.5% for GEMM.
* [wEq5](https://openreview.net/forum?id=uo5OpAXPn0&noteId=GD0j5GbYqG) wanted individual perturbations propagated by the full transition and the missing GDN error-only baseline. [Table 8](https://openreview.net/pdf?id=uo5OpAXPn0#page=19) compares random, state energy and DAMP only. The KDA comparison in [Table 4](https://openreview.net/pdf?id=uo5OpAXPn0#page=9) does include error-only. The last step buys 1.54 AIME, 0.71 GPQA and 0.68 LiveCodeBench points.
* [Zs9z](https://openreview.net/forum?id=uo5OpAXPn0&noteId=wN9Gakllti) valued the diagnostic independently and asked whether smaller groups, stochastic rounding or periodic refresh would suffice. Their [follow-up](https://openreview.net/forum?id=uo5OpAXPn0&noteId=Ps9SLS7QbF) reports 65.60 AIME with 16-entry groups and 77.89 with stochastic rounding at the original nine bits, against 83.82 with DAMP. In the matched layout, moving from random to error-only buys about 15.5 points, adding decay about 1.7. The reviewer remained positive but asked for paired problem resampling. The 128 generations per AIME problem reduce sampling uncertainty for each question. They do not create more than 30 problems. Interval overlap alone cannot settle the paired difference.
* The [chair](https://openreview.net/forum?id=uo5OpAXPn0&noteId=0KSwRQaMI9) reports a supportive perturbation study and new comparisons but only 1.8–7.4% lower token time against 16-bit storage and 1.80–4.36% less total memory on the tested 128K workloads. Three reviewers remained negative. No direct author rebuttal is archived here. The additional results come from the follow-up and chair report. The largest model has only two accuracy tasks in [Table 2](https://openreview.net/pdf?id=uo5OpAXPn0#page=8).

## What transfers

A method can expose an important failure even if its last ingredient buys little. Benchmark repeated writes separately from long inputs. Compare with the cheapest adequate precision, then isolate the gain from preprocessing, selecting channels and adding the new score. Measure memory at three levels, the representation, the live system and the requests it can serve under the real limit.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [gLN6](https://openreview.net/forum?id=uo5OpAXPn0&noteId=nFYL09qfmq) | 60 | substantive | Distinguishes fixed-size state costs from growing attention traffic, a concrete threat to the proposed savings. |
| [Zs9z](https://openreview.net/forum?id=uo5OpAXPn0&noteId=wN9Gakllti) | 80 | substantive | Proposes smaller groups and refresh, then evaluates task-specific comparisons and interval overlap in follow-up. Part of the response is absent. |
| [NLn3](https://openreview.net/forum?id=uo5OpAXPn0&noteId=zQe4qKex7D) | 60 | substantive | Chooses a realistic batch and asks how length and domain shifts affect the calibrated policy. |
| [wEq5](https://openreview.net/forum?id=uo5OpAXPn0&noteId=GD0j5GbYqG) | 70 | substantive | Requests propagation through the whole transition and identifies a particular missing error-only baseline. |

<!-- checked pages=1-19 reviews=all discussion=all -->
