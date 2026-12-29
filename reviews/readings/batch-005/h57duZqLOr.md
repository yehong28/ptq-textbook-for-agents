# Activation Steering under Low-Bit Quantization — A Geometric Perspective on Degradation and Recovery

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=h57duZqLOr#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=h57duZqLOr) · [Chair](https://openreview.net/forum?id=h57duZqLOr&noteId=auLvQ4YAgq) · [Reject](https://openreview.net/forum?id=h57duZqLOr&noteId=sNH4Qb2rw1)

## Preserve the intervention or rebuild it?

A model might remain steerable after quantization yet respond differently to the same control. Here the teacher sets the layer, direction and strength, which remain fixed for each student (pp. 1–3). The authors distinguish reconstruction error along the direction inside a layer, disagreement in next-token distributions under intervention, and the change in a generated behavior relative to the model’s own unsteered rate. These are three different targets.

[5VXp](https://openreview.net/forum?id=h57duZqLOr&noteId=QiSjHE253f) spotted that Table 1 (p. 6) matches ordinary KL on development prompts while comparing steered KL on held-out prompts. An ordinary generalization gap could explain the result. The [rerun](https://openreview.net/forum?id=h57duZqLOr&noteId=5N0BKThoUw) measures both on the same eight neutral prompts. It changes the numbers and strengthens a narrower claim. On Llama, hidden-state matching beats cross-entropy in ordinary KL (0.811 versus 1.003) yet loses under intervention (1.179 versus 1.070). The mean includes 96 random directions alongside two semantic ones. This rank reversal says little about any particular behavior.

## A predictable result becomes an informative control

[SYeR](https://openreview.net/forum?id=h57duZqLOr&noteId=WbdrmjC5KU) observed that the layer bound in Eq. 1 is Cauchy–Schwarz and the coverage increase in Eq. 11 explicitly penalizes the very error Table 3 measures. The targeted reduction is unsurprising. More informative evidence comes from the comparison with round-to-nearest and simpler predictors (Tables 2 and 5, pp. 7 and 11) and the missing downstream effect. The [authors explain](https://openreview.net/forum?id=h57duZqLOr&noteId=QOUIcSrVij) that large selective reductions of local error leave Llama response error unchanged at 0.0083 and raise Mistral’s from 0.0146 to 0.0208 (p. 8). A small initial error also limits the room to improve. This intervention tests the sufficiency of fixing one site. It cannot establish necessity or isolate the cause of the remaining error.

The reviewer also questioned which parameter perturbations the relative Fisher result covers. The [clarification](https://openreview.net/forum?id=h57duZqLOr&noteId=X4MEyrbqQg) restricts the empirical test to a line through one checkpoint’s error. The local expansion requires ordinary curvature there. At the full perturbation, Mistral’s observed ratio is 1.460 versus the local prediction 2.096 (p. 8). Theorem 3.2 (pp. 4, 12–13) places stronger conditions on a uniform bound.

## Test recovery at each level

[L4U8](https://openreview.net/forum?id=h57duZqLOr&noteId=nQhZewhdkD) requested implementation, scale, cost and two alternative repairs. The [implementation reply](https://openreview.net/forum?id=h57duZqLOr&noteId=O1SQvsLhHS) resolves an ambiguity on pp. 8–9. Two positive channel vectors per block train with simulated rounding and fold into the weights before final GPTQ. Global matching beats sequential block matching on steered KL in five of six comparisons. The [mixed-calibration baseline](https://openreview.net/forum?id=h57duZqLOr&noteId=03uH5CeWy4) reduces Llama Safety KL while leaving response error unchanged. At 32B, 300 steps reserve 175 GiB on a B200. Extending to 900 improves Safety response error from 0.0781 to 0.0156 while worsening its steered KL from 1.0412 to 1.2926.

[Paired intervals](https://openreview.net/forum?id=h57duZqLOr&noteId=5N0BKThoUw) requested by 5VXp favor distillation in three of six behavioral comparisons. They condition on teacher strength chosen on the same evaluation prompts. The [readouts](https://openreview.net/forum?id=h57duZqLOr&noteId=SQdo6B1zni) are lexical proxies. Figure 3 covers Safety only. The [chair](https://openreview.net/forum?id=h57duZqLOr&noteId=auLvQ4YAgq) reports unchanged ratings and rejects. Only [the authors’ account](https://openreview.net/forum?id=h57duZqLOr&noteId=btOBN7wDKk) of 5VXp’s follow-up survives in this archive. A useful next test would choose strength on a separate split and assess semantic behavior independently of the lexical scorer.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [SYeR](https://openreview.net/forum?id=h57duZqLOr&noteId=WbdrmjC5KU) | 70 | substantive | Recognizes the inequality and checks whether the optimized quantity already rewards what the validation metric measures. |
| [L4U8](https://openreview.net/forum?id=h57duZqLOr&noteId=nQhZewhdkD) | 60 | substantive | Traces the implementation ambiguity to the learned vectors and proposes alternative repairs. No independent implementation visible. |
| [5VXp](https://openreview.net/forum?id=h57duZqLOr&noteId=QiSjHE253f) | 70 | substantive | Notices that the unsteered and steered comparisons use different splits. A generalization gap could masquerade as a steering effect. |

<!-- checked pages=1-13 reviews=all discussion=all -->
