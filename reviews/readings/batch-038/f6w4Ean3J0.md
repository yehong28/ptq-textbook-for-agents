# Beyond Scalar Assignments — Geometric Binary Quantization for Visual Tokenization

Coverage | Paper: pp. 1–21, all extracted text including references, through Appendix D. The extracted text includes the caption of Fig. 3, not the underlying images. Rebuttal revisions E and F are outside this copy | Reviews: 3/3 | Discussion: 13/13 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · f6w4Ean3J0](https://openreview.net/pdf?id=f6w4Ean3J0) · [Reject](https://openreview.net/forum?id=f6w4Ean3J0&noteId=3qqdRG2WYz)

## What is the strongest separable competitor?

A binary visual tokenizer normally assigns one sign per coordinate. GBQ maps all 256 sign patterns in each of four eight-bit blocks through a learned matrix and finds the nearest transformed vector. This gives 1,024 local candidate evaluations and 256 learned entries for a 32-bit token. The generator models signs, the decoder receives transformed vectors and the encoder uses a straight-through gradient [§§3.2–3.3](https://openreview.net/pdf?id=f6w4Ean3J0#page=5).

[Appendix B](https://openreview.net/pdf?id=f6w4Ean3J0#page=16) ties additive separability to a diagonal Gram matrix and to all codes lying on a common sphere. The [two-bit construction](https://openreview.net/pdf?id=f6w4Ean3J0#page=17) separates achievable distortion for fixed features even under complete use of all four identities. A jointly trained encoder can adapt. [Eq. 30](https://openreview.net/pdf?id=f6w4Ean3J0#page=19) bounds gradient discrepancy under a smoothness assumption, leaving convergence and cosine similarity open. [Table 8](https://openreview.net/pdf?id=f6w4Ean3J0#page=20) shows better reconstruction at each of five matched checkpoints. The much smaller [generation differences](https://openreview.net/pdf?id=f6w4Ean3J0#page=8) concern a different model and metric.

## How three reviewers drew different boundaries

- [4ESv](https://openreview.net/forum?id=f6w4Ean3J0&noteId=fqPwJrgNXX) sees the force of the theory and [Tables 4–7](https://openreview.net/pdf?id=f6w4Ean3J0#page=9) but finds an omitted corner of the design. Independent scaling and orthogonal rotation were tested separately. Combining them preserves a diagonal Gram matrix. The [new global rotation plus independent scale control](https://openreview.net/forum?id=f6w4Ean3J0&noteId=1CTPI81Ys0) yields rFID 0.91 versus GBQ 0.69. This substantially strengthens the coupling hypothesis, though the control uses a global rotation and scalar blocks. Three 250K-step runs give GBQ 0.6896 ± 0.0053 versus WeTok 0.8313 ± 0.0313. The reply also distinguishes FoldToken’s soft assignment. Generation variability remains unmeasured. [4ESv maintains the rating](https://openreview.net/forum?id=f6w4Ean3J0&noteId=4Zg3wnTrKd) without specifying which issue remains decisive.
- [iFVt](https://openreview.net/forum?id=f6w4Ean3J0&noteId=yuy9CdNsZI) asks to freeze the networks and compare with unrestricted product quantization. [Authors clarify](https://openreview.net/forum?id=f6w4Ean3J0&noteId=nvllzK51lP) that the original residual and alignment diagnostics use different trained checkpoints and pixel MSE gradients. On frozen WeTok features, fitting GBQ for 10K steps **ties** relative residual at 0.48 and improves alignment from 0.61 to 0.73. The original 0.15 residual belongs to jointly trained GBQ. Applying fixed signs to GBQ features gives 0.82. The two swap directions have unequal fitting freedom. [iFVt accepts the control and seed evidence](https://openreview.net/forum?id=f6w4Ean3J0&noteId=V4HM82S87y) but retains the score because the structured family fits inside unconstrained product quantization and sacrifices lookup-free assignment.
- [LXT3](https://openreview.net/forum?id=f6w4Ean3J0&noteId=USQXLMIAaY) asks whether the gain comes from grouped SimVQ, local search or the binary basis, and whether bit prediction errors are amplified. [Matched 50K-step results](https://openreview.net/forum?id=f6w4Ean3J0&noteId=l876SJSJja) give rFID 1.241 for free product quantization, 1.161 for grouped SimVQ and 1.132 for GBQ. These early comparisons leave convergence open. The claim that the submission lacks an appendix conflicts with [Appendices A–D](https://openreview.net/pdf?id=f6w4Ean3J0#page=14). After a [visualization request](https://openreview.net/forum?id=f6w4Ean3J0&noteId=aswvguiaBL), [updated figures](https://openreview.net/forum?id=f6w4Ean3J0&noteId=Md5akaMPZn) and a [variational modeling question](https://openreview.net/forum?id=f6w4Ean3J0&noteId=zM5jArFAeC), the [authors reason](https://openreview.net/forum?id=f6w4Ean3J0&noteId=Kad1lRKmTE) that isotropic covariance regularization could suppress coupling. [LXT3 explicitly raises 2 to 3](https://openreview.net/forum?id=f6w4Ean3J0&noteId=jKctVbeYFS). The archived review already records 3.

## What survives

The [chair](https://openreview.net/forum?id=f6w4Ean3J0&noteId=O6b85eSoiv) credits a potentially useful inductive bias yet finds the advance over PQ and SimVQ small. Preserve the successful combined control. For robustness, compute degradation alongside perturbed quality. In the [bit-flip experiment](https://openreview.net/forum?id=f6w4Ean3J0&noteId=l876SJSJja) GBQ leads by 0.541 dB clean and 0.289 dB after one random flip per token. Its drop is 4.054 dB versus WeTok’s 3.802 dB. Better absolute quality coexists with a larger loss. Test the actual generator’s error distribution before claiming improved resilience.

[Authors disclose language and formatting assistance](https://openreview.net/pdf?id=f6w4Ean3J0#page=10).

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer LXT3](https://openreview.net/forum?id=f6w4Ean3J0&noteId=USQXLMIAaY) | 70 | substantive | Requests matched grouped controls and revisits the revised evidence in several turns before raising the score. Incorrectly reports a missing appendix. |
| [Reviewer 4ESv](https://openreview.net/forum?id=f6w4Ean3J0&noteId=fqPwJrgNXX) | 70 | substantive | Derives the combined separable transformation and distinguishes FoldToken assignment from application domain. Supplies no explanation for the unchanged rating. |
| [Reviewer iFVt](https://openreview.net/forum?id=f6w4Ean3J0&noteId=yuy9CdNsZI) | 80 | substantive | Asks for frozen-network swaps, then explicitly accepts two tests while identifying the still nested hypothesis class. Does not assess the asymmetric fitting budget. |

Additional thread records · [Authors 12](https://openreview.net/forum?id=f6w4Ean3J0&noteId=AY5E6kqjsS) · [Authors 14](https://openreview.net/forum?id=f6w4Ean3J0&noteId=AefQMfZ3H3) · [Authors 15](https://openreview.net/forum?id=f6w4Ean3J0&noteId=eeafoIrs5Q)

<!-- checked pages=1-21 reviews=all discussion=all -->
