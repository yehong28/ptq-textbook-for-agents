# Variational Inference for Dynamic Mixtures in Probabilistic Time-Series Forecasting

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Z7BQZUgzsZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Z7BQZUgzsZ) · [Chair](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=EA0Gj4pNlV) · [Reject](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=b9yOuwY3Ua)

## Is the model good because of its training loss?

CLS-PF subtracts a known function of recent history, predicts the nearest grid point of the residual with cross-entropy, and samples from a Gaussian mixture whose weights are the class probabilities. Adding the history term back translates all component locations together (Equations 1–5, pp. 2–4). This shift can improve a restricted fixed-grid model even though an unrestricted forecaster gains nothing from translating the target (p. 15). The total variation guarantee concerns probabilities assigned to cells, with an extra error for samples crossing cell boundaries (pp. 15–18). It says little about density within a cell.

The headline result is best continuous ranked probability score (CRPS) on eight of ten datasets, averaged over three backbones (pp. 6–7). The 24-step forecasts use observed future exogenous inputs (p. 19). The main likelihood comparator is a single Gaussian with learned mean and scale (p. 20). That comparison changes both the distribution family and training loss.

## How the questions narrowed the claim

[5RuL](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=mkFXGkISOm) values the ablations, notes the single output and asks why a mixture was chosen and where its weights come from. The [authors](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=bTPsv1k6YV) cite efficient multimodal sampling and confirm that the backbone parameterizes the mixing probabilities. The [acknowledgment](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=b3eTQHBaTm) adds no new technical judgment.

[DbrJ](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=fs7tUVJsjW) spots that Table 8 (pp. 23–24) assigns each competitor the order selected for CLS-PF. [Independent validation](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=f6t22VpH0b) leaves CLS-PF best or tied on six datasets. The reviewer also challenges the Gaussian interpretation. With the same classifier, [Gaussian decoding](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=RpabEtvLmA) beats uniform decoding on nine datasets, often narrowly. After [renewed objections](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=Gsxstf6QKy), the [authors](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=hqS4tlofRB) supply seed deviations and a toy example in which the ranking reverses as two peaks separate. The theoretical rule does not single out the Gaussian.

[Gn4y](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=VF7B8IQFGs) asks whether any moving center would do. [Matching search budgets](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=yh19hcMEUr) gives fractional differencing lower CRPS than moving and cycle averages across all ten datasets. Against ordinary first differencing the tuned order wins seven, ties one and loses two. The reviewer [then asks for exact likelihood within the same mixture](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=DKbZQHCstP). [Holding the decoder scale fixed](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=zMQdUrlWhr), cross-entropy wins two and loses five, with three ties at reported precision. The most tangible advantage is that a single trained classifier supports several decoder scales. The authors propose recentering the paper on the moving grid.

## A disagreement worth preserving

The [chair](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=EA0Gj4pNlV) treats failure to optimize the full posterior as invalidating the variational framing. A narrower criticism holds. At any fixed component, the logarithm of its weighted density bounds the log mixture density from below. Optimizing the network against that bound is legitimate. The nearest component maximizes the reconstruction term under the stated common Gaussian scale, with ties possible at midpoints. It need not maximize the bound after the mixing weights change. The experiment supports a useful approximation with flexible decoding. It does not establish a superior inference algorithm.

Page 10 discloses generative AI assistance with translation, mathematical formalization, grammar and style.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [5RuL](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=mkFXGkISOm) | 50 | mixed | Identifies the univariate limitation and clarifies where weights are learned. The positive theoretical assessment gives no check of posterior optimality. |
| [Gn4y](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=VF7B8IQFGs) | 80 | substantive | Separates generic history shifts from fractional differencing, then identifies the distribution-family confound after the reply. No final judgment on the matched likelihood table is archived. |
| [DbrJ](https://openreview.net/forum?id=Z7BQZUgzsZ&noteId=fs7tUVJsjW) | 70 | substantive | Catches borrowed hyperparameters, asks for the uniform control and revisits uncertainty. Overstates the consequence of leaving the posterior fixed. |

<!-- checked pages=1-33 reviews=all discussion=all -->
