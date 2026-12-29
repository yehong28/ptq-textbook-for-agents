# Pushing Toward the Simplex Vertices — A Simple Remedy for Code Collapse in Smoothed Vector Quantization

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 11 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Ia0EZQgalH#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=Ia0EZQgalH) · [Chair](https://openreview.net/forum?id=Ia0EZQgalH&noteId=PoiaEnjSzQ) · [Reject](https://openreview.net/forum?id=Ia0EZQgalH&noteId=avwSmNDUBM)

## Two identical average assignments can conceal opposite behavior

Suppose every input gives equal probability to every code. Compare a second model assigning each input to a single code with equal frequencies across the batch. Both maximize the entropy of the mean assignment. Only the second approximates hard inference. The authors use each one-hot vertex as an anchor and penalize squared distance or cross-entropy to its K closest assignments (Fig. 1, p. 2, Eq. 13, p. 5). Neighbors are local to each GPU. ImageNet reconstruction and wav2vec contrastive learning test quantization inside a network and in target construction, respectively.

[Zwav](https://openreview.net/forum?id=Ia0EZQgalH&noteId=4FhJBJZhtR) notes an asymmetry. Every code enters the penalty while most data points may never be selected within a batch. At the level of simplex probabilities, assigning K tokens exactly to each vertex leaves all remaining tokens free even at zero loss. Consequently, coverage among selected items and concentration of the remaining assignments demand separate measurements. A learned global temperature (p. 12) could link those quantities.

## What the new controls actually isolate

[PY24](https://openreview.net/forum?id=Ia0EZQgalH&noteId=zCEiSffl0d) requests assignment-level measurements, scaling and downstream use. [The added percentiles](https://openreview.net/forum?id=Ia0EZQgalH&noteId=Ee5gD8pR4Y) do real work. At 1,024 codes the 75th percentile of individual perplexity is 910.40 with the mean-perplexity objective and 1.18 with one local cross-entropy neighbor (Table 2, p. 6). The [cost argument](https://openreview.net/forum?id=Ia0EZQgalH&noteId=hCTWr3DgK4) alone cannot establish viability at 64K codes. Check exact code counts before reproducing the larger experiment. Tables 1 and 4 print 8,196 while Table 2 prints 8,192.

[Ssva](https://openreview.net/forum?id=Ia0EZQgalH&noteId=rUkWvf3nsz) asks why cross-entropy fares better than squared distance, particularly in speech. The [K sweep](https://openreview.net/forum?id=Ia0EZQgalH&noteId=UbqzKPBOKb), [baseline details](https://openreview.net/forum?id=Ia0EZQgalH&noteId=ZnxqcNMTkW) and [hardware clarification](https://openreview.net/forum?id=Ia0EZQgalH&noteId=AGoMfy88cW) strengthen the empirical case. A mechanism worth testing follows directly from softmax. For a fixed selected assignment with tiny probability on its target code, cross-entropy has target-logit derivative close to −1. The corresponding squared-distance derivative tends to zero. Track this gradient on underused codes early in training.

[249k](https://openreview.net/forum?id=Ia0EZQgalH&noteId=Ao5Ve1IooV) proposes dividing an unchanged batch into smaller search pools. The authors [compare temperature schedules](https://openreview.net/forum?id=Ia0EZQgalH&noteId=5Ssg9LeWNT), [add SimVQ](https://openreview.net/forum?id=Ia0EZQgalH&noteId=hImyT1ICO5) and [vary K](https://openreview.net/forum?id=Ia0EZQgalH&noteId=ORt0osgTTt). Varying K at fixed batch leaves the candidate pool unchanged. [Zwav’s thread](https://openreview.net/forum?id=Ia0EZQgalH&noteId=zE2rrtQG9z) also gets the [new baseline](https://openreview.net/forum?id=Ia0EZQgalH&noteId=riZRGZ4xkf). SimVQ uses the full codebook on images but collapses in speech. Cross-entropy with one neighbor per GPU reaches full speech usage (Table 3). The dual-codebook metric counts each component separately. Identical component choices could cover all 320 entries of each book while using only 320 of 102,400 pairs.

## The untested consequence

The [chair](https://openreview.net/forum?id=Ia0EZQgalH&noteId=PoiaEnjSzQ) accepts much of the [ablation case](https://openreview.net/forum?id=Ia0EZQgalH&noteId=lkYZInd2RK) and rejects for missing downstream validation. Speech recognition with matched fine-tuning could distinguish useful coverage from diversified noise. The [same-title 2027 manuscript](https://openreview.net/pdf?id=twWzyI8ALZ#page=7) shifts emphasis to image reconstruction, within-image usage and grouping. Its [chair](https://openreview.net/forum?id=twWzyI8ALZ&noteId=xrq75ez51O) emphasizes functioning modern comparators. Treat these as closely related evidence when counting independent discoveries. The title, objective and shared experiments establish substantial overlap, without establishing the authors’ reasons for changing scope.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Zwav](https://openreview.net/forum?id=Ia0EZQgalH&noteId=4FhJBJZhtR) | 60 | substantive | Identifies unselected data and an image setting where STE does better. Overstates the guarantee of complete use. |
| [PY24](https://openreview.net/forum?id=Ia0EZQgalH&noteId=zCEiSffl0d) | 60 | substantive | Separates missing sharpness measurement from coverage and downstream utility. Leaves the downstream operating point broad. |
| [Ssva](https://openreview.net/forum?id=Ia0EZQgalH&noteId=rUkWvf3nsz) | 70 | substantive | Uses the stronger distance sensitivity in speech to motivate a gradient-level comparison. The request for baseline weights misses an appendix setting. |
| [249k](https://openreview.net/forum?id=Ia0EZQgalH&noteId=Ao5Ve1IooV) | 70 | substantive | Proposes subdividing one batch to vary the candidate population at fixed training batch size. Offers no subsequent assessment of the partial response. |

<!-- checked pages=1-13 reviews=all discussion=all -->
