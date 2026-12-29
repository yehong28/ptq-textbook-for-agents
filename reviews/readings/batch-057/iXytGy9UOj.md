# ARQ — A Mixed-Precision Quantization Framework for Accurate and Certifiably Robust DNNs

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 7 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=iXytGy9UOj#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=iXytGy9UOj) · [Chair](https://openreview.net/forum?id=iXytGy9UOj&noteId=ouelP6zGoA) · [Reject](https://openreview.net/forum?id=iXytGy9UOj&noteId=z24scqBRb4)

## Reward a radius or pass a threshold?

ARQ brings randomized smoothing into a mixed-precision search. A controller chooses layer widths under a bit-operation ceiling, each candidate undergoes short fine-tuning with Gaussian noise, and an incremental certificate reuses information about the starting model. The reward measures change in average certified radius (ACR). Full smoothing then evaluates the chosen network. The guarantees concern the smoothed classifier (§§2–4). Page 7 defines clean accuracy for that evaluation through §2.2, and uses one million noise samples per evaluation image. The headline 1.5% is a ratio of estimated bit operations per base computation. It cannot establish end-to-end inference time or instruction count.

Table 3 (p. 9) is the clearest experiment. At roughly three-bit cost on CIFAR-10, rewarding average radius gives 0.530 ACR versus 0.525 for rewarding certified accuracy at radius 0.5. At that very radius the targeted reward wins 43.8% to 43.2%. The correct objective depends on whether the application cares about a particular tolerance. The margin is three images in a 500-image evaluation. Report paired uncertainty and repeat the policy search.

Two implementation details matter for reproduction. Explain how abstentions contribute to Eq. 7, which writes the inverse normal CDF even for probabilities below half. In Algorithm 1 the best reward starts at zero and updates only for strictly positive improvements. That prescription returns no policy if every candidate falls short of the original. Table 3's original ACR is 0.539. Search and final estimates can differ, so the table illustrates why a fallback matters without demonstrating that the implementation failed.

## What the extra comparisons revealed

[L6Pe](https://openreview.net/forum?id=iXytGy9UOj&noteId=mzXax18UCf) asked for stronger conventional and robustness-aware competitors plus definitions of the certification routines. The [reply](https://openreview.net/forum?id=iXytGy9UOj&noteId=MrNiwqx8OJ) adds NIPQ on MobileNetV2. At noise scale 0.5 it gives ARQ 56.0% clean accuracy, whereas Table 1 (p. 8) says 54.0%. Both exceed NIPQ's 50.2%. The more instructive [follow-up](https://openreview.net/forum?id=iXytGy9UOj&noteId=if7tCDPWd9) asks why even the eight-bit ICR competitor loses at radius zero to three-bit-equivalent ARQ. The [clarification](https://openreview.net/forum?id=iXytGy9UOj&noteId=yZ0XRR0chW) reveals that ICR numbers came from another paper because code was unavailable, despite earlier language about running experiments. Eight-bit accuracy need not bound three-bit accuracy after different training. A new eight-bit ARQ result narrows one difference. A shared checkpoint, quantizer, tuning budget and certification sample would isolate the contribution better. Table 8 also shows ICR ahead at radii 1.25 and 1.50.

[dzkR](https://openreview.net/forum?id=iXytGy9UOj&noteId=ytOOnuIMiN) asked what the extra search time bought. The [reply](https://openreview.net/forum?id=iXytGy9UOj&noteId=c9aywCGvuK) and Appendix A.5 report that cutting ResNet-20 time from 3.30 to 0.72 hours at fixed bit cost lowers ACR from 0.530 to 0.521 and accuracy from 67.2 to 66.2. The authors also add HAWQ, ATMC and size measurements. Size remains an outcome of bit-constrained search. [j8qg](https://openreview.net/forum?id=iXytGy9UOj&noteId=fFDesqzPGk) asked about memory, hardware transitions, other certifiers, sequence models and adaptive inference. The [response](https://openreview.net/forum?id=iXytGy9UOj&noteId=7ciPeDUI0u) supplies training memory and hypothetical extensions without a device measurement.

[tKF2](https://openreview.net/forum?id=iXytGy9UOj&noteId=Zm2hDGWKl6) correctly points to Gaussian training dependence and narrow task coverage. The [authors](https://openreview.net/forum?id=iXytGy9UOj&noteId=nvZupsYVI5) [explain](https://openreview.net/forum?id=iXytGy9UOj&noteId=N16nihcG9f) that §2.2 defines certification and Eqs. 6–8 already constrain cost. A [negative update](https://openreview.net/forum?id=iXytGy9UOj&noteId=ghEZRy7IIZ) and [inventory of revisions](https://openreview.net/forum?id=iXytGy9UOj&noteId=DuQgFHCV2Q) leave the empirical value of reinforcement learning unresolved. The [chair](https://openreview.net/forum?id=iXytGy9UOj&noteId=ouelP6zGoA) cites limited comparisons and incremental novelty. A direct test would compare controllers under equal elapsed time, holding the certification reward fixed.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [j8qg](https://openreview.net/forum?id=iXytGy9UOj&noteId=fFDesqzPGk) | 50 | mixed | Names the memory gap and precision transitions, but most requests concern possible future systems and the strong endorsement overlooks cost distinctions. |
| [tKF2](https://openreview.net/forum?id=iXytGy9UOj&noteId=Zm2hDGWKl6) | 50 | mixed | Flags the dependence on the original training recipe and asks why this search algorithm. Misses the explicit cost constraint and gives little guidance after revisions. |
| [dzkR](https://openreview.net/forum?id=iXytGy9UOj&noteId=ytOOnuIMiN) | 70 | substantive | Cross-checks Tables 2 and 5 against the experiments and elicits a quantified search-time tradeoff. Equal-time comparisons with alternatives remain open. |
| [L6Pe](https://openreview.net/forum?id=iXytGy9UOj&noteId=mzXax18UCf) | 80 | substantive | Re-examines the new zero-radius result and uncovers the external origin of the comparison. The asymmetry alone cannot establish its direction of bias. |

<!-- checked pages=1-17 reviews=all discussion=all -->
