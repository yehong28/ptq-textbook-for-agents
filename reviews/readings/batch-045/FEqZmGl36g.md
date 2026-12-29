# ESS-Flow — Training-free guidance of flow-based models as inference in source space

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 12 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=FEqZmGl36g#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=FEqZmGl36g) · [Chair](https://openreview.net/forum?id=FEqZmGl36g&noteId=vNhVWsRkqK) · [Reject](https://openreview.net/forum?id=FEqZmGl36g&noteId=yn0Xxa3saC)

## The experiment that makes the claimed advantage relevant

The authors aim to control a pretrained generator when a reward supplies values alone. Reweight the Gaussian source by the reward of its generated output. This avoids evaluating the transport Jacobian determinant (Eq. 3, p. 4). Elliptical slice sampling searches along prior-preserving rotations with repeated evaluations and no backpropagation (Algorithm 1, p. 5). Quantization here concerns discrete outputs and observations.

[DpS7](https://openreview.net/forum?id=FEqZmGl36g&noteId=x3DYalzxhM), [iqsg](https://openreview.net/forum?id=FEqZmGl36g&noteId=KtK6Chmn2A) and [C4du](https://openreview.net/forum?id=FEqZmGl36g&noteId=jGFZs5O8ad) independently want a discrete reward. [The authors](https://openreview.net/forum?id=FEqZmGl36g&noteId=gSSZXEB7wZ) had chosen differentiable predictors to make gradient baselines possible. Their [new binary symmetry task](https://openreview.net/forum?id=FEqZmGl36g&noteId=4p0gjADknZ) reports 92.3% raw success versus 2.5% unconditionally. Table 3 (p. 9) reports 81.9% versus 2.3% under its quality accounting and 25.5% versus 1.3% when also requiring stability, uniqueness and novelty. Reconcile the denominators before citing a single rate.

This case also limits the theory. Proposition 1 requires a potential bounded away from zero on compact sets. A binary indicator generally violates it. A chain initialized outside the accepted region has zero current potential, and the usual argument that nearby points eventually pass the slice test needs reconsideration. Document initialization, failures and which outputs the success denominator includes.

## Counting useful samples

[DpS7’s response](https://openreview.net/forum?id=FEqZmGl36g&noteId=TxvkY2LRks) leaves the alternative gradient-free sampler untested. [The added mixture test](https://openreview.net/forum?id=FEqZmGl36g&noteId=xQpvccPKDy) increases ambient dimension to 800 but observation dimension only to four (Table 5, p. 13). [24zR](https://openreview.net/forum?id=FEqZmGl36g&noteId=XoLpqUnljG) asks about concentration, runtime, stronger relaxations and independent realism checks. The [reply](https://openreview.net/forum?id=FEqZmGl36g&noteId=C2h7FLtbTF) distinguishes concentration in source space from invalid outputs. [New comparisons](https://openreview.net/forum?id=FEqZmGl36g&noteId=XghZG2cTdL) show competing realism and fit rankings (Table 4), low memory and high evaluation counts (Tables 6–8). A portable diagnostic of concentration is still missing.

[sKKR](https://openreview.net/forum?id=FEqZmGl36g&noteId=uwPpAc78BT) asks why Gaussian sampling, whether manifolds or shorter solvers work, and how many rejected proposals are hidden. [The authors](https://openreview.net/forum?id=FEqZmGl36g&noteId=vlP0v0TlXp) explain the prior requirement. [They report](https://openreview.net/forum?id=FEqZmGl36g&noteId=AsZNBl17Kn) 4.8–17.4 evaluations per accepted materials step. That count measures work within a step. The [chair](https://openreview.net/forum?id=FEqZmGl36g&noteId=vNhVWsRkqK) reads it as a cost multiple over baselines, which needs a separate calculation.

[iqsg’s requests](https://openreview.net/forum?id=FEqZmGl36g&noteId=AmyGa0PHsP) for matched metrics and multi-fidelity tests elicit [important negative results](https://openreview.net/forum?id=FEqZmGl36g&noteId=GNZ9LvdpVf). On band gap, reweighting improves mean absolute error from 1.85 to 0.85 while the joint success rate drops from 16.0% to 0.9% (pp. 15–16). Effective sample size falls to 0.1% of nominal count (p. 8). [C4du’s questions](https://openreview.net/forum?id=FEqZmGl36g&noteId=kYBv5PCvy4) about unoptimized properties, controlled mode separation and alternate evaluators remain mostly conceptual. The authors decline standard image restoration tests given concentrated targets. The chair credits the discrete example but remains concerned with breadth and efficiency. Score changes are predictions.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [DpS7](https://openreview.net/forum?id=FEqZmGl36g&noteId=x3DYalzxhM) | 60 | substantive | Suggests separating gradient avoidance from the particular sampler. One suggested training-based comparator changes the learning budget. |
| [24zR](https://openreview.net/forum?id=FEqZmGl36g&noteId=XoLpqUnljG) | 70 | substantive | Challenges the prior-overlap assumption and pairs an external realism check with a qualitative concern. An upfront diagnostic remains unspecified. |
| [iqsg](https://openreview.net/forum?id=FEqZmGl36g&noteId=KtK6Chmn2A) | 60 | substantive | Catches missing comparator metrics and asks whether the correction improves actual outputs. Standard image restoration may lie outside the intended regime. |
| [sKKR](https://openreview.net/forum?id=FEqZmGl36g&noteId=uwPpAc78BT) | 70 | substantive | Distinguishes rejected proposals from accepted updates and considers alternative samplers and manifold outputs. Explicitly limits domain expertise. |
| [C4du](https://openreview.net/forum?id=FEqZmGl36g&noteId=jGFZs5O8ad) | 60 | substantive | Suggests measuring unoptimized properties and engineering a controlled multimodal test. No evidence yet for how alternate evaluators change ranking. |

<!-- checked pages=1-17 reviews=all discussion=all -->
