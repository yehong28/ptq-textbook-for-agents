# Temporal Quantization for Diffusion Models with Certified Error Bounds

Coverage | Paper: pp. 1–23, all extracted text including references and appendices A–F. New appendices through K are represented only by the responses | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · qdmyQhwFss](https://openreview.net/pdf?id=qdmyQhwFss) · [Reject](https://openreview.net/forum?id=qdmyQhwFss&noteId=vQNxXZYFXH)

## Three different claims about one radius

TQDiff compares quantized and full-precision diffusion trajectories with shared prompts and noise. [Equations 4–10, pp. 4–5](https://openreview.net/pdf?id=qdmyQhwFss#page=4) split the **complete update** error into conditional bias and a centered innovation. Theorem 4.2 propagates the bias bound and two measures of stochastic uncertainty through nonlinear steps. Under valid Lipschitz and residual envelopes, a projection and exponential supermartingale argument [Appendices B–D, pp. 13–16](https://openreview.net/pdf?id=qdmyQhwFss#page=13) yields a high-probability terminal radius. This allows both rounding rules and compensators. The proposed planner minimizes that radius over a budgeted action sequence [Eq. 11](https://openreview.net/pdf?id=qdmyQhwFss#page=6).

Distinguish three tests.

1. Does the theorem hold under stated bounds?
2. Does inserting empirical estimates rank **candidate schedules** well enough to pick one?
3. After selection, how often does the chosen trajectory stay inside the claimed bounds on new inputs?

The numerical implementation [pp. 17–18](https://openreview.net/pdf?id=qdmyQhwFss#page=17) uses 1.1 times a maximum observed secant, an 80th-percentile bias estimate and sample covariance. None establishes a uniform envelope. The archived paper **already contains** terminal split-conformal calibration in Eqs. 29–30 and a separate tolerance guarantee in Eqs. 32–33. The [general response](https://openreview.net/forum?id=qdmyQhwFss&noteId=XKHPHN1AQG) changes the calibrated score to the maximum normalized deviation across steps after freezing a schedule. Its deployment guarantee comes from exchangeability and the calibration rank. A different frozen predictor could use that machinery too.

## Which evidence changed opinions?

[Moda](https://openreview.net/forum?id=qdmyQhwFss&noteId=pKGRuSx4A3) liked the nonlinear proof but asked for replay counts, extreme-tail calibration, matched costs, a fixed-backend CIFAR check and a scatterplot against cheap predictors. The [first reply](https://openreview.net/forum?id=qdmyQhwFss&noteId=NCmoGA18z3) correctly challenges one objection. Eight independent replays can yield an unbiased covariance **trace** despite rank deficiency. They cannot certify a sub-Gaussian envelope. The [second reply](https://openreview.net/forum?id=qdmyQhwFss&noteId=ln89QtllHe) reports no terminal violations over 2,000 trajectories, yet uncalibrated whole-path violations of 17.4–25%. With 500 calibration cases the 0.1% target yields an infinite radius. The [third reply](https://openreview.net/forum?id=qdmyQhwFss&noteId=UfUQm2pUwe) reports rank correlation 0.99 with mean terminal error and mean LPIPS across 41 SDXL schedules on 70 prompts, versus 0.21 for the unpropagated bias sum. [Moda explicitly raised the score from 2 to 3](https://openreview.net/forum?id=qdmyQhwFss&noteId=Gja5mU5P7e).

[dQ5C](https://openreview.net/forum?id=qdmyQhwFss&noteId=hnNGGaPNm7) questioned history-independent profiles, the default static PixArt result, costs, inconsistent labels and the CIFAR reversal. [Profiling the chosen schedule again](https://openreview.net/forum?id=qdmyQhwFss&noteId=kzxoQvxJkM) changed two or seven of fifty steps under two conventions with LPIPS intervals spanning zero. This supports local stability of the surrogate. The [other reply](https://openreview.net/forum?id=qdmyQhwFss&noteId=h2livj27AZ) gives a genuinely mixed PixArt schedule at a tighter budget and corrects swapped runtime and memory labels. On 50,000 CIFAR samples a fixed schedule improves LPIPS from 0.1101 to 0.0643 but worsens clean-FID from 5.90 to 15.78, corroborating [Table 4's direction](https://openreview.net/pdf?id=qdmyQhwFss#page=20). Restoring the last twenty steps recovers 5.91 at higher cost. This localizes damage without isolating frequency as its sole cause.

[7MAr](https://openreview.net/forum?id=qdmyQhwFss&noteId=kGMxCEdrmC) also asked for related methods and modern flow models. [Calibration details](https://openreview.net/forum?id=qdmyQhwFss&noteId=vjh6xw3XqL) clarify scope. [An adapted PTQD comparison](https://openreview.net/forum?id=qdmyQhwFss&noteId=sfdYxcvNX9) spends the same 27 high-precision steps at opposite ends of SDXL and reports LPIPS 0.130 early versus 0.369 late. TAC-Diffusion, AccuQuant and the requested flow models remain untested. [The new matched comparisons](https://openreview.net/forum?id=qdmyQhwFss&noteId=gT4CObokMF) favor TQDiff over TMPDiff at about 1.90 seconds, but [all-resident SDXL memory](https://openreview.net/forum?id=qdmyQhwFss&noteId=ln89QtllHe) rises to 7.97 versus 6.02 GiB. Sequential loading changes both latency and memory.

## The strongest result that survives

[7MAr kept the score](https://openreview.net/forum?id=qdmyQhwFss&noteId=lLmWZmHJvg) and the [chair](https://openreview.net/forum?id=qdmyQhwFss&noteId=LVHQdnbdm8) credited practical scheduling while questioning a title centered on analytical certification. Their description of calibration as newly introduced misses the original appendix. The substantive change is where the paper places the burden of guarantee.

For PTQ, compare planner rankings against cheap proxies at matched cost. Then apply identical independent calibration to each selected policy and compare interval widths at equal coverage. If the sophisticated rule selects better policies or yields tighter intervals, that is its measured contribution even when coverage comes from a generic procedure.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [7MAr](https://openreview.net/forum?id=qdmyQhwFss&noteId=kGMxCEdrmC) | 70 | substantive | Follows a change in the central comparison through rebuttal and explains its effect on the claimed contribution. |
| [dQ5C](https://openreview.net/forum?id=qdmyQhwFss&noteId=hnNGGaPNm7) | 70 | substantive | Uses the CIFAR reversal and history dependence to target a repeat profile under the chosen schedule. |
| [Moda](https://openreview.net/forum?id=qdmyQhwFss&noteId=pKGRuSx4A3) | 70 | substantive | Proposes holding the backend fixed and checking cheap predictors, then explicitly updates on the new runs. |

<!-- checked pages=1-23 reviews=all discussion=all -->
