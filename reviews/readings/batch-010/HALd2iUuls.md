# TAP-MoE — Task-Aware Profiling for Memory-Efficient Mixture-of-Experts Deployment

Coverage | Paper: pp. 1–29, all extracted text including references, proofs and appendices. No direct rebuttal is present despite the chair reference | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · HALd2iUuls](https://openreview.net/pdf?id=HALd2iUuls) · [Reject](https://openreview.net/forum?id=HALd2iUuls&noteId=6C202WgIoQ)

## How much of a systems win remains when the policy is off?

TAP-MoE estimates expert usage, local gradient energy, coactivation and activated feature means for 14 character classes. Reweight these by the intended workload, allocate bits, plan transfers using actual expert sizes, and correct mean output error using the same quantized weights. [§§3–4, pp. 3–6](https://openreview.net/pdf?id=HALd2iUuls#page=3) preserve native routing and shared experts. The 75% reduction applies to nominal routed-weight payload relative to BF16. The runtime budget also includes activations, KV state, workspaces and resident weights.

Two qualifications matter. [Theorem 1, p. 4](https://openreview.net/pdf?id=HALd2iUuls#page=4) leaves an explicit term for shifts within classes. Perfect knowledge of the class proportions cannot remove it. [Appendix A.3, p. 15](https://openreview.net/pdf?id=HALd2iUuls#page=15) models distortion using expert-specific error scale and full sequence gradients, while the deployed priority uses local energies. [Algorithm B.3, p. 21](https://openreview.net/pdf?id=HALd2iUuls#page=21) checks the resulting finite candidates with actual model loss. It gives no guarantee of optimizing that loss globally.

## Four readings of the same evidence

- [mb9c](https://openreview.net/forum?id=HALd2iUuls&noteId=8jX0oSgXGu) valued the coherent optimization and implementation. The favorable review posed a sharp transfer test. Match class proportions across two workloads while changing the contexts in which those tokens appear. Compare predicted sensitivities and observed expert use. A system can predict task identity from token mix without predicting sensitivity within a class.
- [68k6](https://openreview.net/forum?id=HALd2iUuls&noteId=uXBn1cdWCL) likewise valued integration, asking whether finer context-aware classes distinguish identifiers, mathematical expressions and ordinary words. [Table C.6, p. 25](https://openreview.net/pdf?id=HALd2iUuls#page=25) gives peak allocated and reserved memory but leaves the split among routed experts, fixed weights and cache unclear. Report all three under longer generations.
- [wH79](https://openreview.net/forum?id=HALd2iUuls&noteId=x8liJH68to) thought the trade-off promising but asked for clearer terminology, justification of the offline task boundary, comparisons with dynamic compression, a Pareto plot, longer decoding and other GPUs. The manuscript actually defines 14 classes across three domains [p. 3](https://openreview.net/pdf?id=HALd2iUuls#page=3), explains hats [p. 13](https://openreview.net/pdf?id=HALd2iUuls#page=13), and includes several ostensibly missing offload references in [Tables C.3–C.5, p. 24](https://openreview.net/pdf?id=HALd2iUuls#page=24). The construction of the classes and equivalence of implementations are still hard to evaluate.
- [DzNw](https://openreview.net/forum?id=HALd2iUuls&noteId=iwQsLcSFsT) valued the fact that availability changes can be tested without changing outputs [Proposition A.8, p. 19](https://openreview.net/pdf?id=HALd2iUuls#page=19), then applied that fact. OLMoE general takes 90.71 ms/token for eMoE, 58.39 for TAP **without caching**, and 54.98 with the complete policy [Tables 2 and D.4, pp. 7 and 29](https://openreview.net/pdf?id=HALd2iUuls#page=29). Only 3.41 of the 35.73 ms/token difference, about 9.5%, is the within-TAP increment from access management. The reviewer asked how accelerator-specific baselines ran on the A6000, requested raw logs for unusually regular timing ratios, and questioned the omission of the quantization scale under equivalent parameter rescalings. Regularity warrants checking logs. It cannot establish misconduct.

## Audit the weakest comparison twice

[Table D.1, p. 27](https://openreview.net/pdf?id=HALd2iUuls#page=27) shows why to include an almost costless predictor. Guessing uniformly among 64 experts costs six bits per selected expert. OLMoE general's pooled global predictor costs 6.414. Across the nine cells, five global predictors lose to their respective uniform guesses. On OLMoE math, a same-source global predictor even beats pooled classes, 5.654 versus 5.726. Yet [Table D.2](https://openreview.net/pdf?id=HALd2iUuls#page=27) favors synthesized over direct sensitivities on final PPL. Vary target sample size while holding total calibration effort fixed to distinguish useful pooling from model misspecification.

[The chair](https://openreview.net/forum?id=HALd2iUuls&noteId=MvO8nWUoCr) refers to a rebuttal unavailable in the archive and recommends rejection over distribution shift, complexity and uncertain speed attribution. Preserve the within-runtime ablation. Prefetching improves six cells and loses to caching alone in three [Table D.4](https://openreview.net/pdf?id=HALd2iUuls#page=29). Before claiming the full external gain, transplant the policy into a shared runtime and measure transfer bytes, unpack time, hits and stalls on identical requests.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [mb9c](https://openreview.net/forum?id=HALd2iUuls&noteId=8jX0oSgXGu) | 70 | substantive | Despite overall approval, proposes holding class proportions fixed across workloads to isolate conditional transfer. |
| [wH79](https://openreview.net/forum?id=HALd2iUuls&noteId=x8liJH68to) | 60 | mixed | Asks when the offline task boundary is knowable and identifies dynamic alternatives. Some concerns are terminological. |
| [68k6](https://openreview.net/forum?id=HALd2iUuls&noteId=uXBn1cdWCL) | 70 | substantive | Proposes splitting token identities by contextual role to test stability of the class-conditional statistics. |
| [DzNw](https://openreview.net/forum?id=HALd2iUuls&noteId=iwQsLcSFsT) | 70 | substantive | Applies the paper's invariance result to the reported behavior and checks timing granularity. Rounded figures alone cannot establish provenance. |

<!-- checked pages=1-29 reviews=all discussion=all -->
