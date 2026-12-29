# Robust Training of Neural Networks at Arbitrary Precision and Sparsity

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 7 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=e6nZrzSccj#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=e6nZrzSccj) · [Chair](https://openreview.net/forum?id=e6nZrzSccj&noteId=3N6MRbIvmu) · [Accept (Poster)](https://openreview.net/forum?id=e6nZrzSccj&noteId=lufR4fK7PT)

## The training mechanism gets a harder test

The [2025 rejection](https://openreview.net/forum?id=i880EAXJ2x&noteId=wL7yflz9Vl) praised an idea with little direct comparative evidence at one bit. The 2026 paper retains its ridge-fitted dequantization, detached rounding residual and matrix multiplication with two rank-one corrections (pp. 4–6, 27–28). The earlier ImageNet, translation, block-size and regularization tables largely reappear on pp. 20–22. The main evidence now includes training trajectories on small language models and Gemma pretraining. The authors distinguish full affine reconstruction for asymmetric inputs from a simpler linear fit for sparse or ternary weights.

On Gemma 1B with 128-value groups and affine quantization, the advantage over the standard straight-through estimator (STE) on C4 accuracy grows from .0020 at four bits to .0354 at one (Table 1, p. 15). Both still produce a score at one bit. On the 26B-token comparison, sparse A4W1 Gemma 4B scores .4517 against .4494 for BF16 Gemma 1B and .4706 for BF16 Gemma 4B (Table 6). The larger compressed model can outperform a smaller baseline while losing quality against its own baseline.

## What the rebuttal genuinely separates

[BVSw](https://openreview.net/forum?id=e6nZrzSccj&noteId=HokCsxLliA) asks whether the improvement comes from an affine grid and grouping unavailable to the comparison methods. [The reply](https://openreview.net/forum?id=e6nZrzSccj&noteId=w4emDhdBd5) and published Appendix A.1.11 give Shakespeare validation loss near 2.1 for the linear version versus above 5 for linear STE, and near 1.9 with the affine version. Removing the extra offset keeps most of the advantage. This still changes forward reconstruction and its derivative together. The reply leaves hardware bottlenecks and larger models open. Figure 3's arithmetic proxy omits data movement. Table 5 now includes the sign and position of a single retained weight per four, yielding .75 bits before scale overhead.

[Rrwh](https://openreview.net/forum?id=e6nZrzSccj&noteId=KCk9p2C7Md) points out that gradients already depend on quantized values and questions the bias argument. [The authors concede dependence](https://openreview.net/forum?id=e6nZrzSccj&noteId=WOAuD7733M) and [derive a rank-one correction](https://openreview.net/forum?id=e6nZrzSccj&noteId=inAE84ysOK) for the local Jacobian of the fitted linear reconstruction. That derivative varies with the codes. Snippet 1 still gives the rounding step an identity surrogate, just as 2025 Appendix A.4 acknowledged. Equation 13 also needs the direct dependence of the fitted scale on the original input for a total derivative. Hold the forward reconstruction fixed and ablate only gradients through the fit to test causality.

[xFhy](https://openreview.net/forum?id=e6nZrzSccj&noteId=3lVNnY4cSW) raises compensating oscillations and successful ternary STE training. [The reply narrows the failure claim](https://openreview.net/forum?id=e6nZrzSccj&noteId=M4A98F02b6) to fragility under joint low precision, [reduces biological analogies](https://openreview.net/forum?id=e6nZrzSccj&noteId=gYktZKFz6O) and [reorganizes figures](https://openreview.net/forum?id=e6nZrzSccj&noteId=mZJK1rXVPL). No oscillation measurement establishes the proposed explanation. [nwiN](https://openreview.net/forum?id=e6nZrzSccj&noteId=lMXW71CnUH) asks about λ across architectures and downstream tuning. [The reply](https://openreview.net/forum?id=e6nZrzSccj&noteId=QYvAVKz9nq) cites a single translation sweep and broad reuse of a default. LoRA remains untested.

The [chair](https://openreview.net/forum?id=e6nZrzSccj&noteId=3N6MRbIvmu) credits the matched comparison, Jacobian and presentation repairs. The [poster acceptance](https://openreview.net/forum?id=e6nZrzSccj&noteId=lufR4fK7PT) is observed. The chair's projected score changes have no corresponding reviewer updates in this archive.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [nwiN](https://openreview.net/forum?id=e6nZrzSccj&noteId=lMXW71CnUH) | 60 | mixed | Distinguishes portability of a penalty from downstream tuning robustness. The review gives little detail on which architectures would stress the default. |
| [Rrwh](https://openreview.net/forum?id=e6nZrzSccj&noteId=KCk9p2C7Md) | 70 | substantive | Distinguishes local derivative from gradient values and proposes changing backward information gradually. The claim that asymmetric activation handling cannot affect dynamics is too broad. |
| [xFhy](https://openreview.net/forum?id=e6nZrzSccj&noteId=3lVNnY4cSW) | 70 | substantive | Offers oscillation as a rival explanation and confronts broad STE failure claims with ternary cases. Weight and activation precisions differ across those examples. |
| [BVSw](https://openreview.net/forum?id=e6nZrzSccj&noteId=HokCsxLliA) | 70 | substantive | Identifies a concrete grid and grouping confound and asks which operations dominate runtime. The new control still varies reconstruction and its gradient together. |

<!-- checked pages=1-28 reviews=all discussion=all -->
