# Attention-aware Post-training Quantization without Backpropagation

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 18 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0L8wZ9WRah#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=0L8wZ9WRah) · [Chair](https://openreview.net/forum?id=0L8wZ9WRah&noteId=xUqRjFQNgV) · [Reject](https://openreview.net/forum?id=0L8wZ9WRah&noteId=QohLTjKr3j)

## Which rows deserve extra computation?

BoA changes the error metric used to compensate for rounding a weight. For queries, a perturbation matters according to its interaction with keys. Sections 3.2–3.3 start from attention output reconstruction but replace the expensive softmax Jacobian with a bound. Equations 15–16 retain the other projection’s Gram matrix. Algorithm 1 then updates other rows in the same head while quantizing corresponding rows of separate heads in parallel. This captures selected dependencies within attention. It leaves the feedforward layers with the conventional approximation (Table 1).

Appendix C.4 contains an informative trade-off. On OPT-30B at two bits, moving from GPTQ to BoA for queries and keys improves C4 perplexity from 14.45 to 14.11 at 21.25 GB. Adding values brings it to 13.84 at 39.74 GB (Table 14). Table 13 gives 3.689 versus 10.55 hours for GPTQ and full BoA. These are calibration costs. Section 4.1 reports the better of two ordering choices, leaving the selection split unclear. Table 15’s five calibration seeds strengthen the two-bit case, while Table 7 includes a small four-bit reversal on OPT-30B C4.

## When a reviewer catches a surprising baseline

[kfPf](https://openreview.net/forum?id=0L8wZ9WRah&noteId=E8wwM6rYVq) questions outdated models, timing and grouping. The [group sweep](https://openreview.net/forum?id=0L8wZ9WRah&noteId=q5trY7y8J7) and [timing explanation](https://openreview.net/forum?id=0L8wZ9WRah&noteId=usxLth2yjJ) specify QuaRot, grid search for GPTQ and 40 epochs for OmniQuant. After the [authors’ recap](https://openreview.net/forum?id=0L8wZ9WRah&noteId=56uyxQsqqE), [kfPf asks for learned rounding](https://openreview.net/forum?id=0L8wZ9WRah&noteId=WIc4DRmX4T), then [checks the published repository](https://openreview.net/forum?id=0L8wZ9WRah&noteId=qwyHPz4hmt) against the [authors’ comparison](https://openreview.net/forum?id=0L8wZ9WRah&noteId=NnufEVKu1i). The resulting [seven-seed test](https://openreview.net/forum?id=0L8wZ9WRah&noteId=pqi8HaxZyx) reports W2G128 Llama-2-7B WikiText perplexity ranges of **10.00–96.78 for AutoRound and 9.647–9.777 for BoA**. A single failure dominates AutoRound’s mean, yet the ranges remain separated. This suggests a reproducibility study with fixed code revision, transform and calibration draws. The reviewer cited accuracy, so the repository discrepancy remains open.

[RmBt](https://openreview.net/forum?id=0L8wZ9WRah&noteId=DWNT0QvOPW) obtains a [useful crossed comparison](https://openreview.net/forum?id=0L8wZ9WRah&noteId=dGbkuFE7g0). On Llama-3-8B the three-task advantage over GPTQ is 2.83 points without rotation and 8.68 with QuaRot. The [cost concession](https://openreview.net/forum?id=0L8wZ9WRah&noteId=V2UPYMOLJP) and [later defense](https://openreview.net/forum?id=0L8wZ9WRah&noteId=b4oE6HRLrn) leave [RmBt unconvinced](https://openreview.net/forum?id=0L8wZ9WRah&noteId=eWLgtfQdj2). The [timing response](https://openreview.net/forum?id=0L8wZ9WRah&noteId=vg84JchmIG) and [recap](https://openreview.net/forum?id=0L8wZ9WRah&noteId=xU96bWE0KV) show a substantial gain against AffineQuant but only 10.55 versus 11.57 hours against OmniQuant on OPT-30B.

[XkiM](https://openreview.net/forum?id=0L8wZ9WRah&noteId=sE71lBVbrP) questions novelty and comparison breadth. The [authors](https://openreview.net/forum?id=0L8wZ9WRah&noteId=TASnun3yLx) explain QuIP’s exclusion, give [additional results](https://openreview.net/forum?id=0L8wZ9WRah&noteId=iGrzEHOwbD) and [defend](https://openreview.net/forum?id=0L8wZ9WRah&noteId=khci894E6L) the rounding contribution [again](https://openreview.net/forum?id=0L8wZ9WRah&noteId=DP7cMSQzzp). [gH6w](https://openreview.net/forum?id=0L8wZ9WRah&noteId=p0sO5RRM3p) [raises to six](https://openreview.net/forum?id=0L8wZ9WRah&noteId=ZSG4dDYjH2) after the [novelty answer](https://openreview.net/forum?id=0L8wZ9WRah&noteId=GSN6IkYDZP) and [memory estimates](https://openreview.net/forum?id=0L8wZ9WRah&noteId=5Fq0L7txWG). Table 2 directly times simultaneous heads. Dense storage estimates alone cannot quantify the accuracy cost of relaxation.

The [chair](https://openreview.net/forum?id=0L8wZ9WRah&noteId=xUqRjFQNgV) questions added value. Correct the impression that modern models and QuaRot went untested. The [discussion](https://openreview.net/forum?id=0L8wZ9WRah&noteId=eDYCmydrLk) includes both. SpinQuant remains open.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [gH6w](https://openreview.net/forum?id=0L8wZ9WRah&noteId=p0sO5RRM3p) | 60 | mixed | Asks to isolate computational shortcuts and revises after reading other threads. Does not distinguish measured ablations from dense storage estimates. |
| [XkiM](https://openreview.net/forum?id=0L8wZ9WRah&noteId=sE71lBVbrP) | 50 | superficial | Lists methods and a toolkit without specifying the matched comparison. SmoothQuant integration was already in Table 5. |
| [RmBt](https://openreview.net/forum?id=0L8wZ9WRah&noteId=DWNT0QvOPW) | 70 | substantive | Checks the time table and asks for rotated GPTQ, then defends a deployment criterion. Understates the existing comparisons to learned transformations. |
| [kfPf](https://openreview.net/forum?id=0L8wZ9WRah&noteId=E8wwM6rYVq) | 80 | substantive | Follows group size and calibration cost through two rounds and independently checks reported AutoRound behavior. The external accuracy comparison uses another metric. |

<!-- checked pages=1-24 reviews=all discussion=all -->
