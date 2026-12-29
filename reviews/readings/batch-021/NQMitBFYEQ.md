# TrajeQ — Trajectory-Preserving Flow Matching Quantization for Low-Bit Video Generation

Coverage | Paper: pp. 1–40, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · NQMitBFYEQ](https://openreview.net/pdf?id=NQMitBFYEQ) · [Accept](https://openreview.net/forum?id=NQMitBFYEQ&noteId=hwIo6TLtlF)

## Which error should receive the next bit?

TrajeQ argues that low-bit flow matching can rotate a local velocity even when its reconstruction cost is small. [Equations 1–2](https://openreview.net/pdf?id=NQMitBFYEQ#page=3) distinguish changing a step's length from rotating it. [Algorithms 1 and 2](https://openreview.net/pdf?id=NQMitBFYEQ#page=22) make two distinct decisions. CAQ compares successive flattened activations at a layer and adds one activation bit above cosine distance 0.25. DBP profiles layers by mean cosine error divided by stabilized mean squared error and greedily keeps high-scoring layers in FP16 while they fit a parameter cap. [Algorithm 3](https://openreview.net/pdf?id=NQMitBFYEQ#page=23) computes weight scales at initialization and activation scales during inference. Layer ranking still requires offline examples.

There are unusually useful controls. The [main comparison](https://openreview.net/pdf?id=NQMitBFYEQ#page=7) gives rivals the same protected layers, [Table 3](https://openreview.net/pdf?id=NQMitBFYEQ#page=8) matches the number of boosted steps across rules, and [Table 10](https://openreview.net/pdf?id=NQMitBFYEQ#page=28) matches 17,337,600 preserved parameters with boosting off. [Table 5](https://openreview.net/pdf?id=NQMitBFYEQ#page=9) compares velocities at identical full-precision states, then separately measures the drift of free rollouts. At nominal W3A6, angle and mean normalized drift improve from 19.33° and 0.755 for ViDiT-Q to 10.96° and 0.452. Final drift is still 1.119. In Table 4, the combined W4A6 policy gives better dynamic degree than DBP alone, yet DBP alone has higher subject and overall consistency. The combination does not win every dimension.

## Three remaining tests

[dQeJ](https://openreview.net/forum?id=NQMitBFYEQ&noteId=PtsdwAt9Kp) asks whether those local interventions actually have the largest endpoint effect. [Table 6](https://openreview.net/pdf?id=NQMitBFYEQ#page=21) shows 83.9% precision for one projection in finding the largest full-precision turns at equal count. [Equations 16–20](https://openreview.net/pdf?id=NQMitBFYEQ#page=17) and [Lemma 3](https://openreview.net/pdf?id=NQMitBFYEQ#page=18) explain the gap between this and optimal allocation. Explicit time conditioning can change an activation, and later dynamics determine how much a current error matters. Replaying one saved state with just one boost and rolling both continuations to completion would measure the missing benefit. The reviewer also flags unspecified profiling prompts, possible overlap between threshold selection and the ten-prompt evaluation, single runs, simulation and omission of branch-based SVDQuant and DeltaQuant. [Appendix A](https://openreview.net/pdf?id=NQMitBFYEQ#page=15) explains the architectural scope. Broad efficiency leadership would require matching those methods on resources.

[iwDF](https://openreview.net/forum?id=NQMitBFYEQ&noteId=b54Ggps7CP) values trajectory diagnostics and asks for human preferences, composition with established quantizers and one- or two-step generation. The submitted [Tables 8–9](https://openreview.net/pdf?id=NQMitBFYEQ#page=27) address four steps. With one evaluation and no previous activation, Algorithm 1 has no turn to observe. Report DBP alone there. Sharing the preserved layer set already partially combines DBP with rivals, leaving the incremental effect of CAQ on each open.

[YuWe](https://openreview.net/forum?id=NQMitBFYEQ&noteId=ggFllDhQdw) identifies the cheaper competing hypothesis. Joint rescaling by a leaves cosine error unchanged and multiplies squared error by a². Away from the stabilizer the score therefore scales as 1/a². [Eq. 37](https://openreview.net/pdf?id=NQMitBFYEQ#page=20) contains exactly this scale factor. Add inverse squared norm alone to Table 10 and compare selected-set overlap and marginal quality. The reviewer also asks for element-weighted precision, FP16 reference and cache accounting. The [6.03-bit average](https://openreview.net/pdf?id=NQMitBFYEQ#page=30) weights calls. [Table 16](https://openreview.net/pdf?id=NQMitBFYEQ#page=33) estimates 0.71 GB model size while measured simulation peaks at 42,670 MB and takes 35.2 hours versus 37,499 MB and 33.5 hours for ViDiT-Q.

## Verdict

The [chair](https://openreview.net/forum?id=NQMitBFYEQ&noteId=g5m9jJivTw) credits human evaluations, further controls, baselines and few-step results in a rebuttal absent from this archive. Its precise comparisons cannot be checked. Keep the measured improvement in simulated low-bit quality. Whether direction adds information beyond scale, whether the selector finds high-impact errors, and whether deployment saves memory remain distinct questions. [Page 10](https://openreview.net/pdf?id=NQMitBFYEQ#page=10) discloses author AI assistance in translation, clarity, design feedback and proof consistency checks.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer dQeJ](https://openreview.net/forum?id=NQMitBFYEQ&noteId=PtsdwAt9Kp) | 60 | substantive | Distinguishes local change from final impact and questions reuse of prompts. Some calibration ambiguity is resolved by the algorithms. |
| [Reviewer iwDF](https://openreview.net/forum?id=NQMitBFYEQ&noteId=b54Ggps7CP) | 60 | substantive | Proposes composition, human assessment and shorter schedules. Does not notice the one-step degeneracy. |
| [Reviewer YuWe](https://openreview.net/forum?id=NQMitBFYEQ&noteId=ggFllDhQdw) | 70 | substantive | Derives the rescaling confound and proposes a cheap rival under the actual cap. Cannot infer the outcome without that comparison. |

<!-- checked pages=1-40 reviews=all discussion=all -->
