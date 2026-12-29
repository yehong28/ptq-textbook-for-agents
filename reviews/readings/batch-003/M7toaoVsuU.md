# SCORE: A Model Equality Test for Auditing Black-Box LLM APIs
Coverage | Paper: archived extracted text pp. 1–29 of 29 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=M7toaoVsuU) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=M7toaoVsuU&noteId=GcMVofOLeJ)

## Which equality can be tested?

A customer can sample from a reference model and from an endpoint claiming to serve it. The authors want an audit requiring only text from each endpoint. The null in [§§3–4, pp. 3–5](https://openreview.net/pdf?id=M7toaoVsuU#page=3) is equality of the conditional output laws over the specified probes under shared decoding settings. The interesting PTQ question is whether weight compression leaves a detectable behavioral signature at an affordable sampling budget.

For each eligible lexical position the auditor asks for a continuation with and without a control prefix. Five samples per condition supply the first lexical units. A frozen encoder scores semantic recovery of the held-out unit, and the score averages negative ratios of prefixed to original recovery with a small denominator offset. One target score competes against 20 independently sampled reference scores per probe. Random tie breaking and within-rank jitter give a uniform variable under conditional exchangeability. A Cramér–von Mises test pools 100 independent probes with 9,999 simulations for calibration.

[Appendix G, pp. 25–29](https://openreview.net/pdf?id=M7toaoVsuU#page=25) makes an unusually useful distinction. Finite-sample level follows under the sampling assumptions. Consistency against arbitrary changes does not follow. With one reference draw, even a uniform reference score and a target fixed at its midpoint can give uniform randomized ranks. A richer reference can still leave cancellation between probes with opposite shifts. A failure to reject gives little evidence about the weights themselves.

## What the experiments buy

[Table 2 and Eq. 17, p. 6](https://openreview.net/pdf?id=M7toaoVsuU#page=6) report areas under power curves as the per-request probability of substitution varies. These differ from classification AUROC. Four-bit changes give areas of 0.783–0.916, eight-bit changes only 0.088–0.102. If W counts eligible positions, ten completions per position cost 10W target and 200W reference samples. At 100 probes of length 50 these reach 49,000 and 980,000. Each probe remains one test unit. [The adaptation study, p. 7](https://openreview.net/pdf?id=M7toaoVsuU#page=7) uses rank-64 LoRA trained on 1,000 Alpaca or BeaverTails examples for five epochs. [Appendix E, pp. 19–23](https://openreview.net/pdf?id=M7toaoVsuU#page=19) also shows that changed decoding can move the statistic with fixed weights.

The most useful design evidence comes from [Tables 6–8, pp. 23–25](https://openreview.net/pdf?id=M7toaoVsuU#page=23). On the 20 replacement pairs, ten original-only samples yield area 0.6284, the paired semantic difference 0.7570, and the paired semantic ratio 0.8534. The exact-match ratio loses to the exact-match difference, 0.5079 versus 0.5561. Prefix variants span 0.8507–0.8552. This suggests testing the interaction of smoothing and normalization on independently regenerated data.

## What the reviewers disputed

* [KikC](https://openreview.net/forum?id=M7toaoVsuU&noteId=JQYyrH6MEp) values conditional calibration and text-only access, traces the rank construction to RUT, and asks how much semantic recovery and prefix normalization add beyond ideas in PETAL and ReCaLL. Those methods address membership, a different target. The review seeks equal-budget accounting across MMD, PTS, RUT and KS including privileged reference access. It also estimates about 0.830 from a Llama eight-bit MATH curve against 0.130 in [Table 3b, p. 8](https://openreview.net/pdf?id=M7toaoVsuU#page=8), and about 0.36 versus 0.062 for PTS. Those visual estimates are the reviewer's. Resolving them could reverse the apparent bit-width ordering.
* [KfM3](https://openreview.net/forum?id=M7toaoVsuU&noteId=TEOV2UQRVl) asks how a stationary test handles rolling updates and how generation costs compare with classifier fingerprints. [Appendix B, p. 14](https://openreview.net/pdf?id=M7toaoVsuU#page=14) explains the different attribution objective but supplies no cost comparison. Adaptation has some training detail. Quantizer implementation details and time-varying reference validity still need work.
* [Yc3B](https://openreview.net/forum?id=M7toaoVsuU&noteId=tOr9wrXPQV) identifies six alleged numerical matches with a previous RUT table across differing checkpoints, questions the commercial protocol's relationship to Gao et al., and flags proportional ablations. The external matches remain unverified here. The internal pattern can be checked. Dividing the five semantic difference entries by the corresponding semantic ratio entries gives 0.8869–0.8871. This warrants inspecting the underlying runs. There is no archived author response. The [chair](https://openreview.net/forum?id=M7toaoVsuU&noteId=axlsmA8Mlc) seeks traceable data, tables and plots tied to the same runs, and explicit count reconciliation.

## Textbook correction

[§5.6, pp. 8–9](https://openreview.net/pdf?id=M7toaoVsuU#page=8) reports flags on 15 of 31 endpoints. Rejecting both full and FP16 references tests their union for a single audit. The commercial setup also changes prompt counts and budget notation, uses 0.01 significance and ten repeats, then flags at least half rejecting. Reconcile costs with Eq. 17 and calibrate this aggregate separately, as [p. 29](https://openreview.net/pdf?id=M7toaoVsuU#page=29) cautions. Adaptive routing remains untested despite Table 1. Teach a controlled output discrepancy, conditional power, and causal attribution as three separate results. These data cannot identify a provider's quantization policy.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [KikC](https://openreview.net/forum?id=M7toaoVsuU&noteId=JQYyrH6MEp) | 70 | substantive | Decomposes the score into prior rank testing, semantic recovery and prefix normalization and asks what remains to be credited. |
| [KfM3](https://openreview.net/forum?id=M7toaoVsuU&noteId=TEOV2UQRVl) | 60 | substantive | Raises a specific deployment violation of stationarity under rolling model updates. No observed update schedule is available. |
| [Yc3B](https://openreview.net/forum?id=M7toaoVsuU&noteId=tOr9wrXPQV) | 70 | mixed | Cites six numerical matches under allegedly different checkpoints. This merits a source audit, while the stated integrity inference needs independent evidence. |

<!-- checked pages=1-29 reviews=all discussion=all -->
