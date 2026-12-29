# What "Form" of Uncertainty Does Conformal Prediction Quantify?

Coverage | Paper: pp. 1–30, all extracted text including references, through Appendix C.2 and Figures 17–18 | Reviews: 3/3 | Discussion: 2/2 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · yo3dumKWKk](https://openreview.net/pdf?id=yo3dumKWKk) · [Reject](https://openreview.net/forum?id=yo3dumKWKk&noteId=XSetKAMgDt)

## A theorem, an estimator and a decision can point in three directions

[Equation 2, p. 4](https://openreview.net/pdf?id=yo3dumKWKk#page=4) compares the split conformal margin with two refits. Fitting on calibration data changes both the candidate probability and the threshold. Adding a test example with proposed label c further changes its own probability by Φ and the threshold by T. The net incremental change is Φ − T. Set size counts only sign crossings. The middle fit is diagnostically useful, but reuses its calibration observations for fitting and scoring.

Under the [Bayesian update, pp. 15–17](https://openreview.net/pdf?id=yo3dumKWKk#page=15), with positive candidate probability w, reweighting the posterior by the candidate likelihood makes wΦ the exact variance of that likelihood. The threshold change depends on covariance with calibration scores. This is stronger than a verbal analogy and narrower than the abstract suggests. The [Gaussian experiment, pp. 22–23](https://openreview.net/pdf?id=yo3dumKWKk#page=22) checks the variance identity within 3 × 10⁻¹⁶. The two [MAP propositions, pp. 6–7](https://openreview.net/pdf?id=yo3dumKWKk#page=6) show that local curvature can miss remote mass and an optimal refit can change basins. Neither gives the error of substituting deterministic retraining for posterior integration.

## Three ways to stress the interpretation

- [HZ71](https://openreview.net/forum?id=yo3dumKWKk&noteId=PHR3Z7AOGt) asks for direct posterior validation and challenges the adaptation floor. A positive candidate shift can be smaller than the increase in threshold. The lower endpoint in [Eq. 8, p. 5](https://openreview.net/pdf?id=yo3dumKWKk#page=5) permits this whenever a calibration covariance exceeds candidate variance. The paper supplies no general ordering. Even convergence to the intermediate margin would leave the calibration adaptation term, and set membership can change at zero. The intermediate reference covers about 0.49 on one CIFAR setting at a nominal 0.90 [p. 24](https://openreview.net/pdf?id=yo3dumKWKk#page=24).
- [w79R](https://openreview.net/forum?id=yo3dumKWKk&noteId=UalwGtVrmC) asks about optimization sensitivity, alternative scores, cost and conditional coverage. [Figure 12, p. 25](https://openreview.net/pdf?id=yo3dumKWKk#page=25) uses the same cached refits with randomized adaptive prediction sets. Split wins in every grid cell. The [reply](https://openreview.net/forum?id=yo3dumKWKk&noteId=tcWGWrP8Dm) finds rank agreements across seeds of 0.969–0.987. HMC and refits match error-detection AUROC to three decimals on two tasks, which need not mean they rank the same individual points. An analytic synthetic comparison reports rank agreement of 1.00 overall. Optimizer and prior sensitivity in deep models remain open. On 200 images full refits cost an estimated 400 times a five-member ensemble for 0.842 AUROC, against 0.844 with base entropy. [Appendix C.2, pp. 28–29](https://openreview.net/pdf?id=yo3dumKWKk#page=28) uses a single approximate adapter step and differently cached controls. Entropy leads on language.
- [Wuzh](https://openreview.net/forum?id=yo3dumKWKk&noteId=b3c5tnM9rs) constructs two binary examples. A near-certain baseline can move through 91% of its remaining range yet score 0.018 in absolute variance, below an ambiguous baseline scoring 0.200 despite moving only 40% of the way. This is a valid change of ordering between distinct targets. It leaves the variance identity intact. The [chair](https://openreview.net/forum?id=yo3dumKWKk&noteId=dkWRUC9kK7) retained the weighting concern and judged the practical and theoretical evidence insufficient.

The [second response](https://openreview.net/forum?id=yo3dumKWKk&noteId=RdPpaIMXI9) reports identical worst-slab coverage of 0.885 on CoraML despite set sizes 2.80 versus 1.23. On CIFAR, sharpening a soft membership gap from width 1 to the hard decision changes AUROC from 0.721 to 0.453. The effect is large, though the soft gap still trails entropy and the continuous refit score. Also read [pp. 21–22](https://openreview.net/pdf?id=yo3dumKWKk#page=21) against [Figure 4, p. 4](https://openreview.net/pdf?id=yo3dumKWKk#page=4). At the centroid the analytic aleatoric reference stays at least 0.976 as density rises, contradicting the claim of a substantial increase there.

[Page 10](https://openreview.net/pdf?id=yo3dumKWKk#page=10) discloses author use of AI to implement and run experiments and assist with writing and proof presentation.

## What to test elsewhere

Check a sensitivity score against its claimed quantity directly on small instances, check the downstream ranking separately, then inspect which rankings survive thresholding. In PTQ, measure actual loss changes for selected layer perturbations, ranking agreement and final allocation regret. A tie on aggregate accuracy can hide incompatible per-layer recommendations.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer HZ71](https://openreview.net/forum?id=yo3dumKWKk&noteId=PHR3Z7AOGt) | 70 | substantive | Identifies the sign of the threshold term as a counterargument to a general floor and requests the right direct comparison. No follow-up evaluates it. |
| [Reviewer w79R](https://openreview.net/forum?id=yo3dumKWKk&noteId=UalwGtVrmC) | 70 | substantive | Uses the APS appendix to challenge scope and asks what the larger sets buy conditionally. The opening summary conflates the calibration-only fit with the split fit. |
| [Reviewer Wuzh](https://openreview.net/forum?id=yo3dumKWKk&noteId=b3c5tnM9rs) | 70 | mixed | Builds a numerical ranking reversal that clarifies absolute versus relative change. A different target does not disprove the stated variance identity. |

<!-- checked pages=1-30 reviews=all discussion=all -->
