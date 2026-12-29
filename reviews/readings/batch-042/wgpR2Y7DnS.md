# VeilMoE — Hierarchical Routing Envelopes for Privacy-Aware Mixture-of-Experts Inference

Coverage | Paper: pp. 1–24, all extracted text including references, through Appendix A.8. Several diagram labels on pp. 3–4 are garbled. No rebuttal or revised PDF available here | Reviews: 3/3 | Discussion: 3/3 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · wgpR2Y7DnS](https://openreview.net/pdf?id=wgpR2Y7DnS) · [Reject](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=HK3rb6oMC3)

## Do the strongest guarantee and fastest run describe one system?

This is a systems analogy for PTQ. The quantized quantity here is a group capacity. The authors want to retain sparse expert arithmetic while revealing a coarser routing structure. A trusted controller keeps the reference assignments, pads each expert in a touched group to a rounded group maximum, and restores the real outputs. They calibrate a nested partition by the expected extra work from each merge [§4.1](https://openreview.net/pdf?id=wgpR2Y7DnS#page=4). At fixed rounding rule and hierarchy, merging groups can only increase scheduled slots. The bound is about slots per real assignment, and the real-arithmetic identity assumes lossless execution. [Theorems 1–4](https://openreview.net/pdf?id=wgpR2Y7DnS#page=6) separate output correctness, visible scheduling structure and the additional assumptions needed to extend the result to trusted calls. [Appendix A.8](https://openreview.net/pdf?id=wgpR2Y7DnS#page=23) adds assumptions for sequences and excludes physical timing.

This precision is valuable. An implementation can obey an algebraic identity and change model predictions. [Table 3](https://openreview.net/pdf?id=wgpR2Y7DnS#page=9) gives OLMoE next-token agreement of 95.90% and a change of −0.22 percentage points over 3,198 utility questions, with a [paired interval](https://openreview.net/pdf?id=wgpR2Y7DnS#page=14) spanning zero. Neither statistic substitutes for the other. The [authors disclose](https://openreview.net/pdf?id=wgpR2Y7DnS#page=10) AI assistance with writing and proof derivation, checking and presentation, followed by independent author review. This disclosure concerns the manuscript.

## Where the reviewers diverge

- [n448](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=20TCuL9EI8) reports a different experience on Mixtral and MMLU, questions whether a semantic signal exists in real use, and requests established evaluations and a sharper account of the observation boundary. That anecdote is a reason to stratify workloads. It cannot overturn within-task measurements. Even with the same OLMoE setting, [Table 1](https://openreview.net/pdf?id=wgpR2Y7DnS#page=8) shows a substantial decrease on Banking77 from 84.38% to 27.47% but only 88.42% to 84.22% on AG News. The paper already distinguishes the channels. The unresolved issue is how they coexist in deployment.
- [LeMD](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=Zxd8UdGONs) traces the cover policy through the runtime and the offline evaluations. [Table 4](https://openreview.net/pdf?id=wgpR2Y7DnS#page=9) measures one configuration, [Table 15](https://openreview.net/pdf?id=wgpR2Y7DnS#page=19) compares several under a different protocol, and the [logical-call prototype](https://openreview.net/pdf?id=wgpR2Y7DnS#page=20) tests an abstract schedule. None of these rows jointly establishes measured latency and privacy in an isolated implementation. [Appendix A.4](https://openreview.net/pdf?id=wgpR2Y7DnS#page=15) attributes about 400 ms of 1,067 ms prefill time to listed GPU categories. Its account of orchestration still leaves unclear where trusted work runs. The useful test is one deployment diagram and one configuration identifier for every result.
- [8LCn](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=WCs5kNwFbc) sees the padding principle as familiar, grants the careful decomposition, and asks whether a much simpler all-expert endpoint costs about the same. At group size 64 the reported slot expansion is about 7.2–7.5 against 8 for a dense schedule at equal useful length. This justifies timing both with the same backend. It does not establish equal latency or equal protection. [Appendix A.1](https://openreview.net/pdf?id=wgpR2Y7DnS#page=13) explains why padding to public length can change the denominator. The review also asks for refresh costs. [Page 14](https://openreview.net/pdf?id=wgpR2Y7DnS#page=14) has a component-based 8.81-second extrapolation, distinct from an end-to-end deployment measurement. The value and routing protocols differ, limiting the reviewer's comparison of which leaks more.

## Where the record ends

The chair sent [three](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=1oedkjsbqm) [discussion](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=bX9s4hg7RD) [reminders](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=sHrXmRwai4). No author response is in this archive. The [chair alone](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=m78lhQkXjd) describes added all-expert and stronger evaluation results, nonzero covers and a CPU–GPU prototype. Credit that report as partial progress. The chair still lacks cost and protection together inside a trusted implementation.

In PTQ, require one reproducible run combining the actual packing, fallback policy, calibration, batch regime and quality test. A fast kernel measured with cheaper settings cannot establish the cost of the model that earned the quality result.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer n448](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=20TCuL9EI8) | 60 | mixed | Offers specific prior experience and questions transfer. The model and classification task differ from the submitted ones. |
| [Reviewer LeMD](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=Zxd8UdGONs) | 70 | substantive | Checks runtime and diagnostic cover settings against each other and asks where each controller operation runs. No direct implementation audit is available. |
| [Reviewer 8LCn](https://openreview.net/forum?id=wgpR2Y7DnS&noteId=WCs5kNwFbc) | 60 | substantive | Computes the simple dense endpoint and distinguishes the padding principle from the MoE contribution. Comparing separate value and routing protocols overreaches. |

<!-- checked pages=1-24 reviews=all discussion=all -->
