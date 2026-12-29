# TetraBack — Identifying and Correcting Optimization Bias in Microscaled 4-bit Training

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Hu4rFmLvX9#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Hu4rFmLvX9) · [Chair](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=QeSxR79dmH) · [Accept](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=eiR117MpFz)

## Make the diagnosis compete with treating its symptoms

The manuscript localizes a training failure in routed feedforward layers. Quantizing activations alongside weights raises pre-FFN RMSNorm gains, with weaker responses before unquantized attention. Increasing the residual error at the second linear input aggravates the effect. Removing SwiGLU clamping makes it worse (pp. 3–4, 19, 23–25). Under TetraBack’s backward surrogate, changing one group maximum affects every rounded output sharing the scale. Only that maximum receives the correction, yet its value uses every residual and upstream gradient. The staircase itself has zero derivative almost everywhere. Different surrogate slopes work about as well (pp. 20–23). Table 4 and Figure 16, pp. 26–27, separate ignoring, retaining diagonal terms and retaining all couplings. Page 10 discloses author AI assistance with implementation, validation and plots.

[KGzU](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=tGfcDkZDLG) notes that the oracle normalization intervention in Figure 4 already recovers nearly the same loss as the proposed correction. This matters even if the [authors](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=y7f4RuuCc4) intended it purely as a diagnostic. [Three seeds](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=kM8JAdW3B8) recover 48.85% of the validation gap versus 16.06% with the diagonal adjustment, isolating one change to Hu’s formulation. The [scale controls](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=YhsRUk1jhR) put oracle matching close at 3B but worse than doing nothing at 21B, where targets switch to W4A8. Block rotation alone scores 2.4905 validation loss versus 2.4821 combined. The reply distinguishes earlier FP8 instability and normalization for PTQ from the stable drift observed here.

[vdku](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=gh5VWaZ56V) challenges architecture specificity, the incomplete prior comparison and the small task gains in Table 1, p. 6. [New experiments](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=txT4vN7DUL) show drift moving to attention when its projections are quantized too, and recovery in dense models. They add downstream comparisons while preserving the narrow aggregation ablation. A disagreement between validation and benchmark ranks cannot itself identify noise. [Resampling test items](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=1k52QwgRHB) gives +0.69 ± 0.24 points SE at 94B, leaving pretraining variation open. [Score rises](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=i9pp3AwHYe).

[w57Q](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=DHzswPtwsW) asks whether the diagnosis transfers to fixed norms, dictionary learning or fine-tuning. [The reply](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=DPdaNbjCQ9) points out that bounding vector length still allows group maxima to change. Three fine-tuning seeds improve results with correction enabled throughout both stages. Dictionary transfer remains speculative. [Reviewer agrees on the distinction](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=e1rcqTSxdY). The [chair](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=QeSxR79dmH) recognizes stronger controls while retaining the uncertainty about stages and seeds. [Accepted](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=eiR117MpFz).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [w57Q](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=DHzswPtwsW) | 70 | substantive | Proposes a setting that decouples the symptom from the hypothesized cause and revisits it explicitly. Transfer remains conceptual. |
| [vdku](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=gh5VWaZ56V) | 70 | substantive | Identifies untested modules, counts benchmark losses and revises the score. Infers noise too confidently from rank differences. |
| [KGzU](https://openreview.net/forum?id=Hu4rFmLvX9&noteId=tGfcDkZDLG) | 70 | substantive | Compares intervention sizes, locates relevant alternatives and predicts an interaction through group maxima. No individual follow-up is archived. |

<!-- checked pages=1-28 reviews=all discussion=all -->
