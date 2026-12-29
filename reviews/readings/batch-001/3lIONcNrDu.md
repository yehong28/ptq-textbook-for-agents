# LoopQuant — Accurate and Efficient Post-Training Quantization for Looped Transformers

Coverage | Paper: pp. 1–39 of 39 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: one author summary of the rebuttal, chair report and decision. Referenced individual replies, follow-ups and revised tables are absent

[Manuscript](https://openreview.net/pdf?id=3lIONcNrDu#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=3lIONcNrDu) · [Chair](https://openreview.net/forum?id=3lIONcNrDu&noteId=NFcuvEEpbd) · [Reject](https://openreview.net/forum?id=3lIONcNrDu&noteId=6kZ0CIxdSp)

## Which gains require recurrence?

A looped transformer reuses one set of weights on several passes. A quantizer can keep the weights shared while calibrating on the different inputs encountered on each pass. A more ambitious hypothesis says that **which other passes are quantized** changes the value of protecting any one pass.

LoopQuant learns one scaling, rotation and ordering per reused module, penalizing the worst pass smoothly and aligning channels with large activations across passes. It then evaluates whole trajectories with different passes at A4 or A8. A pair gets an interaction term if reducing both precisions changes log loss by more or less than the sum of the individual changes in the same context. Finally, it learns small per-pass adjustments to clipping, gain and bias. The loss measures how an inherited state error changes the current pass’s effect on final logits, using a full-precision suffix to isolate that pass (§4, pp. 4–7 and Eqs. 61–64, 75–80, pp. 22–25).

Table 1 (p. 8) reports Ouro-2.6B at 68.89% average accuracy under W4A4 against 63.58% for W4A4 QuaRot and 68.30% for W4A8 QuaRot. **A4 on every pass leaves no placement decision.** By Eq. 69 (p. 23), the paper’s most striking result cannot establish the benefit of learning interactions for allocating bits. The relevant experiment is Table 4 (p. 9). On six-pass Huginn at average A6, the selected schedule puts A4 on the first three passes and A8 on the last three, scoring 49.09% against 47.54% for marginal sensitivity. That schedule coincides with a simple depth rule.

## What changed in discussion

Only an [author summary](https://openreview.net/forum?id=3lIONcNrDu&noteId=kwhvl6uAbS) records the new results and reviewer reactions. Its revised tables differ from the archived manuscript.

- [416G](https://openreview.net/forum?id=3lIONcNrDu&noteId=34QZBcKDTV) asked for a controlled LoopQ comparison and the price of producing the model. Table 6 (p. 39) compares against published scores. The [summary](https://openreview.net/forum?id=3lIONcNrDu&noteId=kwhvl6uAbS) instead claims W4A4 gains of 8.52 and 19.22 points over an independent reimplementation on the two Ouro sizes, and W4A6 calibration costs of 0.87 and 2.63 GPU-hours. These are distinct comparisons. Scaling with loop count cannot be inferred from two differently sized models.
- [aH2i](https://openreview.net/forum?id=3lIONcNrDu&noteId=MOIz4vDGJB) spotted incompatible storage numbers, broken references and missing exact throughput, cache precision, scale and variance details. Table 3’s 53.08 minus 52.51 MB yields 0.57 MB for the final stage. The [authors](https://openreview.net/forum?id=3lIONcNrDu&noteId=kwhvl6uAbS) confirm this corrects Table 9’s 1.46 MB. They report full-precision cache, 1.70× Ouro-2.6B decoding speedup, a 0.96-point gain on the language component of a 9B model and five-seed averaging. The summary leaves the repeated GSM8K scores unexplained.
- [jo8v](https://openreview.net/forum?id=3lIONcNrDu&noteId=Ic08SyVpL7) wanted W4A8 results, shared-weight baseline details, loop counts, variance and the value of each loop-specific addition to established methods. Matched W4A4 comparisons already existed. The [summary](https://openreview.net/forum?id=3lIONcNrDu&noteId=kwhvl6uAbS) adds W4A8 gains of 1.08–2.41 points, all-pass calibration for baselines and favorable new ablations without effect sizes. No response from this reviewer is recorded.

## Transfer

The [chair](https://openreview.net/forum?id=3lIONcNrDu&noteId=NFcuvEEpbd) described the loop-specific gains as modest and the replication as still confounded. Test the proposed interaction model against **always protect the last half** and all 20 ways to protect three of six passes. Hold transformations and calibration budgets fixed. Report how close each choice comes to the best held-out schedule. A simple rule winning would preserve a useful deployment result while changing the scientific explanation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [416G](https://openreview.net/forum?id=3lIONcNrDu&noteId=34QZBcKDTV) | 60 | substantive | Asks to control the LoopQ comparison and count production costs. Published scores leave the proposed control unsettled. |
| [aH2i](https://openreview.net/forum?id=3lIONcNrDu&noteId=MOIz4vDGJB) | 70 | substantive | Reconciles conflicting footprint figures and asks what precision and cache settings underlie throughput. Specific discrepancies carry the weight. |
| [jo8v](https://openreview.net/forum?id=3lIONcNrDu&noteId=Ic08SyVpL7) | 60 | substantive | Isolates the value of loop-specific additions over shared-weight baselines. Some lower-precision controls already exist. |

<!-- checked pages=1-39 reviews=all discussion=all -->
