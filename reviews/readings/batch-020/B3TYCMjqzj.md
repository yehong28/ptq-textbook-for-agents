# QuantWM — Temporally Consistent 2-Bit KV Cache Quantization for Video Generation and World Models

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 0 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=B3TYCMjqzj#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=B3TYCMjqzj) · [Chair](https://openreview.net/forum?id=B3TYCMjqzj&noteId=0Yp6whJTLJ) · [Accept](https://openreview.net/forum?id=B3TYCMjqzj&noteId=N5jgiI2DcD)

## A changed winner can hide a nearly unchanged distribution

The video cache stores centroid indices and two-bit residuals. QuantWM shortlists key centroids by historical diagonal query second moments, then scores the expected logit cost of quantizing each residual. Projected key errors in eight dominant query directions receive separate correction factors (pp. 5–8, 17–18). Page 10 discloses AI literature retrieval and language polishing by the authors. Separate video clips were unavailable here.

The authors have a good reason to question reconstruction error. In Table 1, p. 4, keys often incur smaller error than values yet cause worse output changes. The middle LingBot-v2 layer breaks the latter ordering. In Table 6, p. 9, attention compensation alone cuts top-token shifts to 22.90% against 38.17% for assignment alone. But assignment alone has **better** PSNR and LPIPS. The combination wins on all three. This distinction matters for anyone proposing a mechanism from two successful interventions. Check whether the interventions rank the same on the intermediate and final outcomes.

[fSYH](https://openreview.net/forum?id=B3TYCMjqzj&noteId=iA8pFkdcaY) supplies both counterexamples to the proxy. Near ties can switch harmlessly, and mass can redistribute while preserving the largest entry. The reviewer wants paired noise trajectories, uncertainty, temporal metrics and blinded comparisons. The one-minute test in Table 8, p. 14 returns to the VBench scores whose sensitivity the paper itself questions. The edited review reports most concerns resolved.

[iVgc](https://openreview.net/forum?id=B3TYCMjqzj&noteId=rhUsASckEF) asks what distinguishes the algorithm from earlier query-aware and low-rank methods, whether correction bytes could buy more base precision and whether actions matter. The [follow-up](https://openreview.net/forum?id=B3TYCMjqzj&noteId=agzrRO44sk) accepts the evidence for updating query statistics as actions change. Any changing visual conditioning could explain this. The archived manuscript title emphasizes world models, while the forum title names video generation too. Distinguish a valuable application from a mechanism that depends on it.

[Zj2S](https://openreview.net/forum?id=B3TYCMjqzj&noteId=r0bFTLdLh2) specifies stronger QVG centroids or stages for equal bytes, total peak memory, component timings and an offloading toggle. Table 11, p. 18 varies the candidate shortlist within a fixed codebook. It cannot answer the capacity question. Appendix D reconstructs BF16 buffers for native attention. LongCat alone speeds up in Table 7 and uses host offloading. Cache compression up to 6.20× gives no equivalent bound on peak memory.

The [chair](https://openreview.net/forum?id=B3TYCMjqzj&noteId=0Yp6whJTLJ) reports matched budgets, preference, temporal, action and revisiting results, two score increases from an initially negative panel, and partial resolution sufficient for [acceptance](https://openreview.net/forum?id=B3TYCMjqzj&noteId=N5jgiI2DcD). The archived notes omit the rebuttal. Precise new numbers and protocols cannot be verified here.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [iVgc](https://openreview.net/forum?id=B3TYCMjqzj&noteId=rhUsASckEF) | 70 | substantive | Reinterprets the fixed-query comparison after rebuttal and supplies a competing conditional-generation explanation. A specialized mechanism need not be required for application value. |
| [Zj2S](https://openreview.net/forum?id=B3TYCMjqzj&noteId=r0bFTLdLh2) | 70 | substantive | Reconstructs buffer lifetime and singles out offloading as a competing explanation. No follow-up on the reported matched comparisons. |
| [fSYH](https://openreview.net/forum?id=B3TYCMjqzj&noteId=iA8pFkdcaY) | 70 | substantive | Identifies two distinct failures of the top-token proxy and needed pairing controls. The final edit leaves individual resolutions unspecified. |

<!-- checked pages=1-19 reviews=all discussion=all -->
