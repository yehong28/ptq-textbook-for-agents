# SPFQ — A Stochastic Algorithm and Its Error Analysis for Neural Network Quantization

Coverage | Paper: pp. 1–31, all extracted text including references, including Appendices A–H. The extraction ends in the caption for Figure 1 | Reviews: 4/4 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · vmiV4Z99lK](https://openreview.net/pdf?id=vmiV4Z99lK) · [Reject](https://openreview.net/forum?id=vmiV4Z99lK&noteId=Edji9ms77y)

## Where the new proof comes from

[Equations 8–17, pp. 4–5](https://openreview.net/pdf?id=vmiV4Z99lK#page=4) track a neuron's accumulated preactivation error as each weight is chosen. Stochastic rounding of the best real-valued correction yields centered conditional noise while unsaturated. Splitting data alignment from quantization makes it possible to control that noise using projections and Gaussian convex-order domination in [Lemma D.1, pp. 21–23](https://openreview.net/pdf?id=vmiV4Z99lK#page=22). [Algorithm 1, p. 6](https://openreview.net/pdf?id=vmiV4Z99lK#page=6) either solves for minimum infinity-norm weights reproducing the original preactivations exactly or uses r approximate sweeps. The fast linear scaling with weight count assumes fixed r and calibration size m.

There are three distinct results. [Theorem 3.1, p. 7](https://openreview.net/pdf?id=vmiV4Z99lK#page=7) bounds absolute output error on the given data for an infinite alphabet. [Eq. 26, p. 8](https://openreview.net/pdf?id=vmiV4Z99lK#page=8) normalizes by **expected** squared output under independent Gaussian weights with a width condition. [Theorems 4.1–4.2, pp. 8–9](https://openreview.net/pdf?id=vmiV4Z99lK#page=9) handle finite alphabets with perfect alignment, constraints on the aligned weights, then a Gaussian example involving the smallest singular value and activation mismatch. [Proposition C.9, p. 19](https://openreview.net/pdf?id=vmiV4Z99lK#page=19) shows why conditioning matters. Small input mismatch can require arbitrarily large aligned weights. Treat the double-log bit estimate as conditional, especially since a lower bound on the conditioning factor alone does not bound the alphabet size needed from above.

## Follow the disputed claims

- [dz6f](https://openreview.net/forum?id=vmiV4Z99lK&noteId=zKHyGkpjsa) questioned weight-only deployment and wanted MobileNetV2. [The authors](https://openreview.net/forum?id=vmiV4Z99lK&noteId=OAlDTiNuIL) claimed scalar activation rounding preserves Lipschitzness. [The reviewer](https://openreview.net/forum?id=vmiV4Z99lK&noteId=Ae4teTMGVM) retained the score, emphasizing empirical difficulty, and [the authors](https://openreview.net/forum?id=vmiV4Z99lK&noteId=FbGKjmCjRj) distinguished repeated activation work from offline weight quantization. Separate mathematical issue here. A rounding map jumps at thresholds. [Page 3](https://openreview.net/pdf?id=vmiV4Z99lK#page=3) allows an additive term, which needs propagation through the depth recursion before asserting the same theorem.
- [xzB6](https://openreview.net/forum?id=vmiV4Z99lK&noteId=nYD4lPp6OP) asked about tightness, design guidance, baselines, fine-tuning and the sign of the batch-size effect. [The reply](https://openreview.net/forum?id=vmiV4Z99lK&noteId=nLsqz6el2H) suggests a generalization trade. Indeed an upper bound growing with m need not predict worse held-out accuracy. [Appendix H, pp. 30–31](https://openreview.net/pdf?id=vmiV4Z99lK#page=30) does compare GPFQ directly, correcting the absence claim.
- [nVek](https://openreview.net/forum?id=vmiV4Z99lK&noteId=Lz9AvkQgXD) praised the decomposition but questioned the purpose of the variants, Gaussian scope and relevance without tightness tests. [The authors](https://openreview.net/forum?id=vmiV4Z99lK&noteId=DX6CD6se4l) clarified the proof motivation and hardware goal. [The reviewer](https://openreview.net/forum?id=vmiV4Z99lK&noteId=HipGAiiF1A) conceded the norm wording and asked for comparison to a trivial bound. [The final reply](https://openreview.net/forum?id=vmiV4Z99lK&noteId=PRwYlzkQgm) gives a real answer in the asymptotic Gaussian setting, contrasting width decay with a triangle-inequality bound for naive rounding. Finite checkpoints remain uncalibrated.
- [sBRp](https://openreview.net/forum?id=vmiV4Z99lK&noteId=lxPZNUP5fg) traced randomized rounding to prior work and asked about ordering, alternatives to Gaussian assumptions, attention and hardware. [The response](https://openreview.net/forum?id=vmiV4Z99lK&noteId=mXWiPmHGsS) credits prior art, specifies natural order, and separates offline randomness from inference. [The follow-up](https://openreview.net/forum?id=vmiV4Z99lK&noteId=y0DnfO94Tz) asks about representing the alphabet itself. [The clarification](https://openreview.net/forum?id=vmiV4Z99lK&noteId=aTHWxbb1Yz) still leaves packing unresolved. Eq. 5 includes zero and both endpoints, hence 2K+1 values. With K = 2^(b−1) in Eq. 86, reserve or merge an endpoint to fit b bits.

[The chair](https://openreview.net/forum?id=vmiV4Z99lK&noteId=Lhquyvwa8n) emphasized insufficient numerical evidence in the [rejection](https://openreview.net/forum?id=vmiV4Z99lK&noteId=Edji9ms77y). [Table 1, p. 29](https://openreview.net/pdf?id=vmiV4Z99lK#page=29) gives a 2.76 point drop for four-bit ResNet-50 and 0.47 at six bits, with approximate r = 1 alignment. That demonstrates feasibility outside the exact-alignment finite-alphabet theorem.

## Transfer

On small synthetic networks where the assumptions hold, plot measured calibration error, the theorem's upper bound and a trivial comparator in identical units. Then change one assumption at a time and record saturation and alignment residuals. This makes a theorem's value testable even when a modern benchmark sweep is unaffordable.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer dz6f](https://openreview.net/forum?id=vmiV4Z99lK&noteId=zKHyGkpjsa) | 60 | mixed | Returns to a real deployment distinction. The requested lightweight benchmark would address a different question from the proof. |
| [Reviewer xzB6](https://openreview.net/forum?id=vmiV4Z99lK&noteId=nYD4lPp6OP) | 60 | mixed | Catches the opposing batch-size trends. Overlooks the GPFQ comparison. |
| [Reviewer nVek](https://openreview.net/forum?id=vmiV4Z99lK&noteId=Lz9AvkQgXD) | 80 | substantive | Specifies which proof sections were checked, corrects a personal misstatement and proposes a concrete trivial-bound comparison. The asymptotic answer deserves credit. |
| [Reviewer sBRp](https://openreview.net/forum?id=vmiV4Z99lK&noteId=lxPZNUP5fg) | 80 | substantive | Checks prior stochastic rounding literature and refines the hardware concern to finite representation. Initially conflates the offline and inference steps. |

<!-- checked pages=1-31 reviews=all discussion=all -->
