# Feature Discrimination Analysis for Binary and Ternary Quantization

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=34syfledje#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=34syfledje) · [Chair](https://openreview.net/forum?id=34syfledje&noteId=Jo4jzRTRJR) · [Reject](https://openreview.net/forum?id=34syfledje&noteId=Gkfnx6w10i)

## Can a feature become more discriminative without improving optimal accuracy?

Yes, even in the authors’ example. The goal is to explain why coarse feature quantization can help classification despite large reconstruction error. Equations 5–7 divide the expected squared distance between classes by the sum of squared within-class distances in expectation. With independent draws, this ratio equals one half plus the squared mean gap divided by twice the sum of variances. Theorems 1–2 and Appendix A (pp. 13–14) express when a binary or ternary threshold increases the ratio for balanced classes with opposite Gaussian means and equal variance.

Take Figure 1’s means ±.8 and standard deviation .6. The original ratio is about 2.278. At binary threshold zero, the wrong-side probability in either class is about .0912. Plugging those Bernoulli probabilities into Eq. 13 gives about 2.516. Yet the Bayes decision boundary already lay at zero. The binary feature preserves the optimal decision exactly. Error stays at 9.12%. More generally, any decision on a deterministic quantization is also available to a classifier that sees the original input. A finite-sample learner can benefit if the transform removes variation it would otherwise fit. That is a separate scientific claim.

## Which observation would make this a useful predictor?

[aSct](https://openreview.net/forum?id=34syfledje&noteId=lUBKogzebW) asks whether the conditions occur and how to choose a threshold without consulting accuracy. The [reply](https://openreview.net/forum?id=34syfledje&noteId=FfgMvzt1Uc) invokes standardization, bisection and Figure 17. The figure commentary concedes few coordinates reach the favorable ranges. Section 3.2’s approximate cutoffs of .76 and .66 come from numerical exploration. Bisection could locate a bracketed crossing. Selecting one threshold across many coordinates and class pairs still needs a rule.

[Ez39](https://openreview.net/forum?id=34syfledje&noteId=tuNTE2uEj2) asks for error, discrimination and accuracy along the **same threshold sweep**. The [response](https://openreview.net/forum?id=34syfledje&noteId=TJwg5X2Xqg) adds Figure 16 for one synthetic dimension and Euclidean five-neighbor classification. The [multiclass defense](https://openreview.net/forum?id=34syfledje&noteId=XKTkZEB81G) references ImageNet and Figure 18. Splitting observed values by sign creates distinct means even for one unimodal distribution with random labels. It cannot establish that every feature encodes a binary attribute predictive of class.

[JS4C](https://openreview.net/forum?id=34syfledje&noteId=BZO34RdXKB) obtains [MLP, tree and ImageNet results](https://openreview.net/forum?id=34syfledje&noteId=NdoEVCfgci) in Figures 19–22. The authors qualify the sparsity claim and leave higher precision open. In §4.1 the decaying means describe sparse **class signal**. The second moment stays one by construction. [JS4C’s remaining question](https://openreview.net/forum?id=34syfledje&noteId=b6arRbvzia) concerns quantizing deep models themselves. The [literature response](https://openreview.net/forum?id=34syfledje&noteId=Y0voKB05sb) offers no direct test. Page 8 describes classification of extracted features.

The [chair](https://openreview.net/forum?id=34syfledje&noteId=Jo4jzRTRJR) rejects despite scores 8, 5 and 5, citing restricted assumptions, unclear priority, missing threshold selection and the incorrect treatment of nearest neighbors as a linear classifier. A practical test would preselect thresholds by discrimination and reconstruction error separately on training data. Compare both with validation-selected thresholds and a full-precision classifier on untouched examples, repeating across training sizes. A shrinking advantage would support a finite-sample explanation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [aSct](https://openreview.net/forum?id=34syfledje&noteId=lUBKogzebW) | 60 | substantive | Asks how often the distributional condition holds in real features and how to set thresholds independently of accuracy. Does not question the link to optimal classification. |
| [Ez39](https://openreview.net/forum?id=34syfledje&noteId=tuNTE2uEj2) | 70 | substantive | Identifies the missing proxy-versus-proxy experiment and asks for a usable threshold across dimensions. No standalone follow-up on the new figure is archived. |
| [JS4C](https://openreview.net/forum?id=34syfledje&noteId=BZO34RdXKB) | 70 | substantive | Contrasts prior sparsity evidence and distinguishes a larger dataset from quantizing a larger network after seeing added tests. The latter request goes beyond the scalar theorem. |

<!-- checked pages=1-27 reviews=all discussion=all -->
