# Second-Order Modality-Expert Joint Quantization for MoE VLMs

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=iwAO151cah#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=iwAO151cah) · [Chair](https://openreview.net/forum?id=iwAO151cah&noteId=W8mEqobzDm) · [Reject](https://openreview.net/forum?id=iwAO151cah&noteId=mgKB8dVvgJ)

## Can a theoretically important weight change a single decision?

SOME-JQ aims to preserve experts and tokens whose quantization most damages multimodal predictions. With fixed routing, each expert’s contribution to an individual token is scaled by its gate, so that expert’s isolated squared error carries a squared gate. Equation 2 (p. 4) instead squares the **mean** gate over routed tokens. Averaging the squared token gates would differ by their variance, even before considering correlation with token error. Appendix C (pp. 13–14) also neglects cross-expert terms and assumes stable selection. The practical Hessian uses linear token affinity, a modality multiplier and a fusion correction (Eqs. 4–6, p. 5). The squared expert weight appears in the clipping objective (Eq. 8, p. 6).

[NuUw](https://openreview.net/forum?id=iwAO151cah&noteId=dsZTHNT2sD) asks what happens if each expert has a separate choice. Multiplying every candidate’s loss for that expert by the same positive number preserves its minimizer. [The authors agree](https://openreview.net/forum?id=iwAO151cah&noteId=yAo5y8LlrQ) and describe two additional uses of the squared weight, changing the candidate range and reweighting an aggregate update. Together they report 0.69 points over constant scaling alone. This measures the effect of adding those operations. The choice of exponent remains untested.

[411A](https://openreview.net/forum?id=iwAO151cah&noteId=pxxn4nle4E) asks how the experts actually interact. The [reply](https://openreview.net/forum?id=iwAO151cah&noteId=CfJaLDpXHH) reports a 0.71-point gain over independent calibration, a shared residual state, a single deployed tensor per expert, auxiliary temperature optimization by AdamW and a grid search for clipping. It also describes the 64 MMMU sensitivity items as held out. The [follow-up](https://openreview.net/forum?id=iwAO151cah&noteId=9W8l3yWQfS) keeps the overall rating. A shared input and coordinate updates on the separable loss still leave each expert independent. Squaring the error **after** combining expert outputs could create coupling but would change Eq. 8. An immediate diagnostic is to switch one expert’s candidate and check whether another expert’s candidate ordering changes under identical inputs.

## Read the decimal pattern before trusting the ablation

[Qr9U](https://openreview.net/forum?id=iwAO151cah&noteId=frL7JaWNqW) counted 31 of 36 new Table 1 scores near multiples of one ninth of a point, against 33 of 198 inherited cells. NuUw independently noticed the pattern. The [response](https://openreview.net/forum?id=iwAO151cah&noteId=so53ypsaPF) confirms reused VEQ baselines and different evaluation counts. The new [five-seed comparison](https://openreview.net/forum?id=iwAO151cah&noteId=IZbApHYAr4) gives a narrower defensible result. On Kimi-VL W3A16 the method gains 1.89 points over VEQ and 4.95 over GPTQ under one protocol. This summary does not validate every comparison in Tables 1–2 (pp. 7–8). In particular, 4.15 points on Kimi W2A4 comes from Table 2.

Start the ablation from VEQ. [Removing fusion](https://openreview.net/forum?id=iwAO151cah&noteId=so53ypsaPF) leaves only +0.03 for the revised Hessian, versus +0.86 with fusion. Clipping alone gives +1.11. The reply sources fusion scores from the last four decoder layers, correcting the projection-module account on p. 5. [Additional clarifications](https://openreview.net/forum?id=iwAO151cah&noteId=GOnkVblxab) separate calibration truncation from inference routing, address shared experts and correct best-score labels. Their cost estimate of about 1.2 times GPTQ conflicts with 78.5 versus 34.7 minutes in Table 7 (p. 16), a factor of 2.26.

[Qr9U](https://openreview.net/forum?id=iwAO151cah&noteId=tWpBLruUjg) found the revised evidence more credible and requested a direct linear versus squared comparison and clearer attribution to VEQ. The [chair](https://openreview.net/forum?id=iwAO151cah&noteId=W8mEqobzDm) cites unresolved coupling, novelty and weighting in rejecting. The chair mentions three reviewer replies. Only two are present in this archive.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [NuUw](https://openreview.net/forum?id=iwAO151cah&noteId=dsZTHNT2sD) | 70 | substantive | Checks whether a positive per-expert weight can alter a separate minimizer and notices the score granularity pattern. |
| [411A](https://openreview.net/forum?id=iwAO151cah&noteId=pxxn4nle4E) | 70 | substantive | Demands the actual coupling path and separates improvement in one evaluation criterion from the overall recommendation after the reply. |
| [Qr9U](https://openreview.net/forum?id=iwAO151cah&noteId=frL7JaWNqW) | 80 | substantive | Counts score granularity anomalies against inherited rows and specifies the evidence needed to reconsider. The pattern warrants explanation without establishing intent. |

<!-- checked pages=1-18 reviews=all discussion=all -->
