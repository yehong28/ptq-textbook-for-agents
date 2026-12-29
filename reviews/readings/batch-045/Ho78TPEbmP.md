# Breaking the Bias — Quantifying the Attention of Industrial Anomaly Detection

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=Ho78TPEbmP#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=Ho78TPEbmP) · [Chair](https://openreview.net/forum?id=Ho78TPEbmP&noteId=94UcMM2Wap) · [Reject](https://openreview.net/forum?id=Ho78TPEbmP&noteId=oIdPJwMNdX)

## When a heatmap admits two explanations

An industrial inspection system learns on normal products. It combines local teacher–student discrepancy and global autoencoder–student discrepancy, then uses the maximum of the composite map for image detection. Some regions score high even on normal images. The authors interpret this as a misplaced focus on naturally variable parts. They quantize the networks, allocate more bits to layers with larger discrepancies (HQS), then tune the student and autoencoder again (pp. 3–7). Appendix B explicitly calls attention an analogy. The piecewise rule promised by Eq. 4 is absent from the archived appendices. Page 17 discloses author LLM writing assistance.

## The review missing from the chair’s breakdown

[3NGY](https://openreview.net/forum?id=Ho78TPEbmP&noteId=scBXKXVWgQ) supplies the strongest alternative account. At a fixed location in aligned products, the mean squared teacher–student residual equals its variance plus the squared mean residual, averaging over channels. A bright spot can therefore appear even when the residual is unbiased. Positions with higher normal variance receive larger expected scores by construction. Taking a spatial maximum can turn that into an image-level problem. This argument also qualifies the reviewer’s shorthand equating mean squared error with variance, which assumes a zero mean.

The reviewer attributes the losses and reconstruction to EfficientAD and BRECQ, isolates the layer rule, identifies the missing thresholds and asks about notation, learning rate, the Hessian and reported resources. Tables 4–5 (p. 13) give 113 versus 167 FPS and 61 versus 30.7 MB for RAAD versus EfficientAD-S. Fewer stored bits need not mean fewer parameters or faster execution. The local Taylor update (pp. 15–16) permits return toward the same minimum and provides no guarantee of improved generalization.

## Two controls that could divide the credit

[NiTp](https://openreview.net/forum?id=Ho78TPEbmP&noteId=m9XNum19X4) asks for a measurable definition of bias, map provenance, evidence across architectures and the missing full-precision fine-tuning cell. Training runs 70,000 steps with up to 60,000 more for fine-tuning. Table 3 bundles quantization and fine-tuning for the 96.98 to 98.77 image AUROC gain. HQS adds another 0.13 points. Run matched additional steps at full precision. Separately, standardize residuals with regularized scale estimates from held-out normal images. Compare false alarms by normal variance and recall for defects in otherwise stable regions.

[HvPx](https://openreview.net/forum?id=Ho78TPEbmP&noteId=rzAiukebOn) suggests simple smoothing and newer competitors, flags inconsistent pixel coverage and questions the weak reproduction. The alleged original scores are reviewer-supplied, and RAAD’s 98.9 on MVTec actually edges the cited 98.8. [Zh4b](https://openreview.net/forum?id=Ho78TPEbmP&noteId=KZ9quhzNvg) values using precision to alter detection and requests an explanation of mixed MVTec results. The [chair](https://openreview.net/forum?id=Ho78TPEbmP&noteId=94UcMM2Wap) rejects without rebuttal and appears to misattribute the bias and novelty critique to favorable Zh4b, omitting 3NGY by name. The technical argument is recoverable in the original reviews.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Zh4b](https://openreview.net/forum?id=Ho78TPEbmP&noteId=KZ9quhzNvg) | 60 | mixed | Distinguishes the new purpose of precision allocation and calls out mixed MVTec results. Treats teacher disagreement as information about defects without evidence. |
| [3NGY](https://openreview.net/forum?id=Ho78TPEbmP&noteId=scBXKXVWgQ) | 70 | substantive | Develops a rival explanation from image registration and discrepancy statistics and checks the appendix against the claims. The proposed normalization mechanism remains untested. |
| [HvPx](https://openreview.net/forum?id=Ho78TPEbmP&noteId=rzAiukebOn) | 60 | mixed | Names a cheap smoothing baseline and challenges reproduction quality. Describes map quantization where the manuscript quantizes the networks. |
| [NiTp](https://openreview.net/forum?id=Ho78TPEbmP&noteId=m9XNum19X4) | 70 | substantive | Identifies a specific missing arm in Figure 7 and connects the additional training budget to the causal question. Full parity would still leave the spatial explanation open. |

<!-- checked pages=1-17 reviews=all discussion=all -->
