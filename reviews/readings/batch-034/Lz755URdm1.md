# Ghost Your System — Audit Fibers Expose Downstream Gaps Despite Passing Checks

Coverage | Paper: pp. 1–35, all extracted text including references, through Appendix D | Reviews: 5/5 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Lz755URdm1](https://openreview.net/pdf?id=Lz755URdm1) · [Reject](https://openreview.net/forum?id=Lz755URdm1&noteId=3uD7QPSEpB)

## What a replacement check certifies

The authors ask whether preserving the entire declared qualification output on each input guarantees the same downstream behavior. [§2](https://openreview.net/pdf?id=Lz755URdm1#page=3) distinguishes a replacement committed before an audit from an individual cache handed off on one prompt. [Theorem 4.1](https://openreview.net/pdf?id=Lz755URdm1#page=6) requires downstream agreement on the states actually reachable by allowed implementations with the same checks. The unrestricted version has a simple interpretation. Every downstream answer must be determined by the checked quantities. [Appendix A.1](https://openreview.net/pdf?id=Lz755URdm1#page=14) also separates this global condition from local sensitivity. A set of mathematically possible states can be much larger than those produced by a trusted quantizer.

[Table 2](https://openreview.net/pdf?id=Lz755URdm1#page=7) reports drops of 0.04 and 0.12 accuracy points across two benign precision changes. The 1% qualification example concerns relative loss. The second half compares the new artifact with its already accepted candidate under stronger output preservation. Neither comparison establishes ordinary retrieval quality. [Appendix D](https://openreview.net/pdf?id=Lz755URdm1#page=33) also says the wrapper calculations use float64. The precision label describes the underlying candidate.

## What each reviewer checked

- [1u3w](https://openreview.net/forum?id=Lz755URdm1&noteId=ICEsUKzCaV) values the fixed component and same-input requirement but catches a cohort switch. For the weight replacement, [p. 17](https://openreview.net/pdf?id=Lz755URdm1#page=17) gives full-output drift on 5,000 cached examples and prediction agreement on 100 raw images. The 5,000 raw examples in [Table 12](https://openreview.net/pdf?id=Lz755URdm1#page=23) test a different artifact. Request the complete checkpoint round trip at runtime precision, plus relevance and ranking stability for ordinary queries. [Table 21](https://openreview.net/pdf?id=Lz755URdm1#page=28) shows trajectory dependence in sampling, leaving complete task outcomes unmeasured.
- [sYPb](https://openreview.net/forum?id=Lz755URdm1&noteId=ViLBUNok6o) likes the probe count result and asks which gate each row supports and how much consumer information is needed. The review's framing as checking too few examples misses the post-commit challenge on [p. 33](https://openreview.net/pdf?id=Lz755URdm1#page=33). More inputs can still measure the same incomplete property.
- [6owY](https://openreview.net/forum?id=Lz755URdm1&noteId=eaddeDVjSr) links the theory to excessive invariance and asks what is new beyond familiar linear algebra. They convert the mean chord from [Table 7](https://openreview.net/pdf?id=Lz755URdm1#page=21) to about 22° and compare it with 5.15° median benign embedding drift. This motivates a cheap compatibility test. These are different summaries and experiments, so they cannot establish separation. The reviewer also asks who supplies the cache and why routine monitoring would miss a broad retrieval change.
- [3rye](https://openreview.net/forum?id=Lz755URdm1&noteId=afeamRDu0P) credits the framing but separates targeted results from continuous divergence. In [Table 13](https://openreview.net/pdf?id=Lz755URdm1#page=24) the 18.94× ratio refers to a normalized change across held-out consumers. Prediction change is 4.40% versus 2.03%. Neither measures targeted success with zero consumer information. [Table 17](https://openreview.net/pdf?id=Lz755URdm1#page=26) demonstrates numerical agreement for one nonlinear checker. Its scope falls short of the linear theorem.
- [k4Vk](https://openreview.net/forum?id=Lz755URdm1&noteId=gb7XdMeYbO) asks why the operator accepts an externally supplied component, whether it validates provenance and whether it would overlook compatibility with a retained gallery. The prompt-specific cache setting needs its own justification. Compare the utility and cost of a simple consistency check with more elaborate probes.

The [chair](https://openreview.net/forum?id=Lz755URdm1&noteId=Sv6G8AmKai) credits a rebuttal unavailable in this archive and doubts practical significance. The record establishes no concrete pipeline using exactly this qualification policy. It also cannot establish the chair's broader claim that none exist. The authors disclose generative AI for code, interpretation, literature, drafting and presentation on [p. 10](https://openreview.net/pdf?id=Lz755URdm1#page=10).

## Transfer to PTQ

Write down the result each deployed consumer needs before choosing a calibration metric. On held-out inputs record paired full-feature drift, classification changes, retrieval relevance and index compatibility for benign conversions. Choose acceptance limits on disjoint calibration data. Measure false rejection of legitimate updates alongside missed utility regressions. [Table 3b](https://openreview.net/pdf?id=Lz755URdm1#page=8) makes probe selection worth testing at fixed measurement cost, but its residual yields are specific to that test. This paper supports a limit on inference from partial checks. It does not estimate the frequency of failures under ordinary quantization.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 1u3w](https://openreview.net/forum?id=Lz755URdm1&noteId=ICEsUKzCaV) | 70 | substantive | Cross-checks the two weight cohorts and the actual statistic recorded for each. The full round trip remains a proposed test. |
| [Reviewer sYPb](https://openreview.net/forum?id=Lz755URdm1&noteId=ViLBUNok6o) | 50 | mixed | Identifies two different gates but confuses sampling more examples with measuring more outputs. Authorship evidence is limited. |
| [Reviewer 6owY](https://openreview.net/forum?id=Lz755URdm1&noteId=eaddeDVjSr) | 70 | substantive | Independently translates chord to angle and identifies a cheaper comparator. The cross-table calculation cannot estimate detection error. |
| [Reviewer 3rye](https://openreview.net/forum?id=Lz755URdm1&noteId=afeamRDu0P) | 60 | substantive | Distinguishes held-out exposure from targeted success and local numerical preservation from proof. No separate replication. |
| [Reviewer k4Vk](https://openreview.net/forum?id=Lz755URdm1&noteId=gb7XdMeYbO) | 60 | substantive | Contrasts trusted conversion with accepting an external artifact and separates cache provenance. No field evidence for how often either policy is used. |

<!-- checked pages=1-35 reviews=all discussion=all -->
