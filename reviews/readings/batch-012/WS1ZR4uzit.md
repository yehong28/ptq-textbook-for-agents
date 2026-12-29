# QDSB — Quantized Diffusion Schrödinger Bridges

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=WS1ZR4uzit#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=WS1ZR4uzit) · [Chair](https://openreview.net/forum?id=WS1ZR4uzit&noteId=qd8sxinovi) · [Reject](https://openreview.net/forum?id=WS1ZR4uzit&noteId=lKvHFR3DVf)

## Which distribution has to be preserved?

Here quantization compresses a dataset for optimal transport. Given unpaired endpoint observations, SF2M repeatedly solves a transport problem on minibatches to supervise a stochastic bridge. QDSB chooses representatives by farthest-first traversal, gives each the mass of its nearest-anchor cell and solves a smaller transport problem. Training samples a matched cell pair and then independently draws raw points inside the two cells (pp. 4–6, Algorithm 1). The empirical endpoint marginals are exact. With one anchor at each end they remain exact even though all information about pairing is lost.

Table 1 (p. 7) reports broadly similar final distribution discrepancies to SF2M in 105 versus 205 seconds on toy data and 74 versus 318 seconds on the single-cell suite. Appendix D (p. 18) makes two important qualifications. Those experiments are two- and five-dimensional, with 256 anchors refreshed every 100 epochs. The 512-dimensional image example uses one seed, no refresh and qualitative comparisons only (Figs. 4–6, pp. 9, 16–17).

## Two objections answered and one sharpened

[AtHE](https://openreview.net/forum?id=WS1ZR4uzit&noteId=LUvc3P04n0) stress-tests Assumption 3.1 (p. 4) with uniform endpoints on −1 and +1. Matching equal signs costs zero. Matching opposite signs costs four under squared distance. The paper’s marginal-only distance assigns these plans zero separation. The reviewer also checks which solver ran. Table 1 uses unregularized transport, while Theorem 3.3 (p. 5) divides by positive regularization. The [reply](https://openreview.net/forum?id=WS1ZR4uzit&noteId=zyk6GGIUwE) confirms this mismatch and reruns three synthetic problems with Sinkhorn at 0.125, including setup and refresh costs on a different CPU. QDSB wins all six fixed-time mean comparisons. [AtHE](https://openreview.net/forum?id=WS1ZR4uzit&noteId=ecZwOqKaLG) raises the score and requests explicit documentation, which the [authors](https://openreview.net/forum?id=WS1ZR4uzit&noteId=zQrUHbTXFL) report adding.

[nsM6](https://openreview.net/forum?id=WS1ZR4uzit&noteId=jcv2WGDw78) also asks about the actual lifted coupling, caching, geometry and fidelity. The [corrected argument](https://openreview.net/forum?id=WS1ZR4uzit&noteId=Fxo1njlVx7) uses Wasserstein distance on the joint space. Mapping each lifted raw pair back to its anchors adds another quantization term by triangle inequality. The [experiment](https://openreview.net/forum?id=WS1ZR4uzit&noteId=B4QRuU9SG0) separates squared transport cost from the underlying metric and compares joint endpoint samples with a full entropic reference on 8Gaussians to Moons. Distances are 0.342 for QDSB, 0.541 for SF2M and 0.290 for reference resampling. Random anchors at equal refresh are often close to farthest-first. A cached plain-pair baseline is still absent. [nsM6](https://openreview.net/forum?id=WS1ZR4uzit&noteId=D3FT9x1yUM) raises the score to 3.

[hywz](https://openreview.net/forum?id=WS1ZR4uzit&noteId=bifZr5QerH) asks about alternative clustering, soft assignments, path accuracy and dimension. The [response](https://openreview.net/forum?id=WS1ZR4uzit&noteId=RAeMMgg7YU) motivates coverage, treats refresh as insurance against poor initialization and leaves soft assignment open. A Gaussian construction requires the transport-inequality constant for order two to grow at least as the fourth root of dimension. [hywz](https://openreview.net/forum?id=WS1ZR4uzit&noteId=aBUDifDzgI) remains concerned. The [authors](https://openreview.net/forum?id=WS1ZR4uzit&noteId=0Z83uweZux) point back to the image example.

## What changed the decision?

Two score increases coexist with [rejection](https://openreview.net/forum?id=WS1ZR4uzit&noteId=qd8sxinovi). The decisive missing intersection is quantitative fidelity with the analyzed solver where computation is difficult. Fix the anchor budget and vary intrinsic dimension on problems with tractable reference couplings. Compare equal-time cached pairings and random anchors. Endpoint fit can conceal arbitrary errors in the conditional map, so measure the joint law and intermediate distributions separately.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [AtHE](https://openreview.net/forum?id=WS1ZR4uzit&noteId=LUvc3P04n0) | 80 | substantive | Constructs equal-marginal endpoint couplings with different costs and revisits the corrected theory and experiment after the reply. |
| [nsM6](https://openreview.net/forum?id=WS1ZR4uzit&noteId=jcv2WGDw78) | 70 | substantive | Tracks which joint distribution is actually constructed and reassesses the revised distance argument. |
| [hywz](https://openreview.net/forum?id=WS1ZR4uzit&noteId=bifZr5QerH) | 70 | substantive | Returns to dimension dependence in a particular constant after the discussion of clustering and path accuracy. |

<!-- checked pages=1-19 reviews=all discussion=all -->
