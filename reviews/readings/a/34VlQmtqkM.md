# Compress Locally, Predict Globally

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=34VlQmtqkM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=34VlQmtqkM) · [Chair](https://openreview.net/forum?id=34VlQmtqkM&noteId=2BIQceGsRM) · [Accept](https://openreview.net/forum?id=34VlQmtqkM&noteId=1OZGInAdZd)

## What the predictor promises

A block can halve every narrow lead while leaving block accuracy unchanged. A second block may then flip many answers. Sections 3.1–3.5 (pp. 3–4) fit a scale and residual variance to each isolated block's effect on the dense model's top two answers, holding their identities fixed. The fit needs no labels. Predicting accuracy requires dense scores and labels on the target reference set. The scales multiply, and each variance contribution is rescaled by subsequent blocks. Equation 5 is exact under a scalar model with uncorrelated centered noise. Applying it to transformer blocks is a hypothesis.

The MMLU protocol separates fitting, selection and testing (p. 5). Table 2 (p. 7) shows mean absolute errors of 1.10 points versus 1.55 and 1.42 for composing accuracy differences and ratios in five spaces. This changes both the information and its combination rule. The reviews separated them.

## What the controls taught

* [yeRW](https://openreview.net/forum?id=34VlQmtqkM&noteId=WhlgCfHx6l) asked for the same margin measurements and score model with additive combination. The [control and sequential rebuilds](https://openreview.net/forum?id=34VlQmtqkM&noteId=qJHDatWXRE) favor the proposed rule, 1.09 versus 1.38 points in the five spaces. More consequentially, the reviewer's suspicion from the scatter plots prompted [signed errors and slopes](https://openreview.net/forum?id=34VlQmtqkM&noteId=Xt62ZcQ6o1). Gemma-12B Wanda shows rank correlation 0.956 and +3.83 points mean error. K2-65B has only 0.68 points absolute error but rank correlation 0.421 and slope 0.20 over 16 assignments. The [follow-up](https://openreview.net/forum?id=34VlQmtqkM&noteId=bWdIVe903y) retained support and requested disclosure that offset correction costs measured configurations.
* [Awwo](https://openreview.net/forum?id=34VlQmtqkM&noteId=63w3pVcNHa) questioned a simple variance or KL ranking, the sparsity ranges available to OWL, and transfer to generation. In the [reply](https://openreview.net/forum?id=34VlQmtqkM&noteId=KFOQiVPXyC), summed KL on answer scores matches the predictor's reported gap to best on the first 16 spaces at 0.049 points. Next-token KL on C4 fares much worse. The predictor leads fitted answer KL on three further models. Gains over tuned OWL persist with narrower sparsity ranges. The rebuttal's K2 numbers differ from Table 4 (p. 9), so compare within each experiment. Generation remains open.
* [XVpN](https://openreview.net/forum?id=34VlQmtqkM&noteId=Op6yJ0iP92) distinguished covariance across answers from interaction across blocks, then asked what happens when the predictor is optimized. Section 4.7 (p. 8) had sampled only 24 allocations. The [joint tests and prospective search](https://openreview.net/forum?id=34VlQmtqkM&noteId=328d9G7XcR) find two-block residual standard deviations 0.88–0.95 of predictions. With a shared cache, 69.12% beats evolutionary search at 66.11% at comparable elapsed time. The reported zero regret means best measured. Only 35,392 candidates were scored in a space of over nine billion.

## What acceptance licenses

The [chair](https://openreview.net/forum?id=34VlQmtqkM&noteId=2BIQceGsRM) endorsed a useful estimator with the limits above. Start a predictor study by naming the decision. A quality floor needs calibrated levels. Trading extra storage for accuracy needs credible differences. Picking one configuration needs prospective regret and full search cost. Good averages alone can hide failure at any of these decisions.

## What the supplement changes

Table 5 (p. 15) supplies a useful check on an easy misreading. Independent Gaussian noise has lower accuracy MAE than the fitted covariance model, 1.03 versus 1.38 points. However the two estimate the noise scale differently (§D, p. 14), so this cannot establish independence. Timing has a similar dependency. Under the Vicuna protocol in Table 6 (p. 17), measuring the blocks consumes 71.47 GPU-minutes versus 19.74 for one full candidate. Reusing measurements across budgets can justify this investment. Screening two candidates alone would not.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [XVpN](https://openreview.net/forum?id=34VlQmtqkM&noteId=Op6yJ0iP92) | 70 | substantive | Separates covariance across answer choices from block interaction and anticipates selection error when optimizing a predictor. |
| [yeRW](https://openreview.net/forum?id=34VlQmtqkM&noteId=WhlgCfHx6l) | 70 | substantive | Specifies a matched additive control and returns to what the new comparison establishes. The experiment isolates a concrete alternative. |
| [Awwo](https://openreview.net/forum?id=34VlQmtqkM&noteId=63w3pVcNHa) | 60 | substantive | Proposes a cheaper KL ranking and questions which sparsity options the competitor could use. No visible follow-up. |

<!-- checked pages=1-18 reviews=all discussion=all -->
