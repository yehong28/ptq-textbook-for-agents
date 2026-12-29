# Not All Tokens Are Equal — Rethinking Quantization for Diffusion Language Models

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=WV17ZUKkZX#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=WV17ZUKkZX) · [Chair](https://openreview.net/forum?id=WV17ZUKkZX&noteId=LnhoEMzkA0) · [Reject](https://openreview.net/forum?id=WV17ZUKkZX&noteId=2HeLb1Vuhc)

## The conditioning path can matter more than the prediction path

MV-Quant starts from an asymmetry in masked diffusion. A visible position can change a prediction through the keys and values available to a masked query. Quantization error at the masked position has a more direct route. Eqs. 4–7 (p. 4) propagate both through a first-order approximation, with projection-specific coefficients detailed on pp. 14–17. Instead of estimating them during calibration, Eq. 9 (p. 6) substitutes the larger of the two total squared group errors for their sum in AWQ. The final query projection receives a special masked-only rule.

Tables 1–4 (pp. 7–8) give four-bit gains over AWQ averaging 1.5 points for Fast-dLLM v2, 1.6 for SDAR and 0.3 for LLaDA-1.5. Three-bit SDAR gains 2.0 points. Table 5 (p. 9) measures kernel benefits against full precision. Those are common to both methods.

## Three different meanings of higher error

[nCpB](https://openreview.net/forum?id=WV17ZUKkZX&noteId=TQjO6lPGON) asks for an intervention. The [authors](https://openreview.net/forum?id=WV17ZUKkZX&noteId=P723fwRZDk) apply AWQ only to visible positions and measure 3,757.54 final error at masked positions on Fast-dLLM v2, versus 3,361.31 when quantizing only masked positions. Quantizing both gives 4,451.11, reduced to 4,437.68 with MV. This establishes different aggregate impacts. Visible positions already start with higher total reconstruction error, so the larger effect could arise without higher sensitivity per unit of error.

[PCof](https://openreview.net/forum?id=WV17ZUKkZX&noteId=CQXHzRer1r) asks about the coefficients, FFNs, normalized groups, masking, deployment and transfer. The [two-layer check](https://openreview.net/forum?id=WV17ZUKkZX&noteId=0V3FVOJXJX) reports substantial variation across sequences and confirms applying MV to FFNs beyond the attention derivation. The [calibration protocol](https://openreview.net/forum?id=WV17ZUKkZX&noteId=2Y4eRXfSJS) samples a uniform mask probability per sequence. Equal expected counts leave substantial variation within a sequence. No comparison across mask ratios, count normalization or unequal fixed weights follows. A [further reply](https://openreview.net/forum?id=WV17ZUKkZX&noteId=p82tnNPo36) puts both calibration runs near 15 minutes with identical deployed kernels. The suggestion that autoregressive initialization amplifies group differences remains confounded with architecture and training data.

[MkoT](https://openreview.net/forum?id=WV17ZUKkZX&noteId=9dd2q6Mgai) distinguishes a better worst-case bound from a better quantizer. Eq. 64 (p. 18) caps each error separately, a stricter region than Eq. 60’s mean-square tolerance. The [actual sum of projection maxima](https://openreview.net/forum?id=WV17ZUKkZX&noteId=EtvVQEoVYi) falls from 110.73 to 110.36 million. [GPTQ gains 0.4 points](https://openreview.net/forum?id=WV17ZUKkZX&noteId=FoieWLbnEo) and a W4A4 DLLMQuant comparison is withdrawn from the W4A16 study. The [reviewer](https://openreview.net/forum?id=WV17ZUKkZX&noteId=Z7XzfLAYFO) remains unconvinced. The [authors correctly note](https://openreview.net/forum?id=WV17ZUKkZX&noteId=uOAexoaVHP) a matched two-bit Quant-dLLM experiment, gaining 0.8 points on a different model variant and task set.

## Which intervention would distinguish these stories?

The [chair](https://openreview.net/forum?id=WV17ZUKkZX&noteId=LnhoEMzkA0) highlights the missing weighted control. Search a small grid of fixed mixtures at equal calibration cost and compare their held-out performance with MV. Separately equalize the injected group error norm and stratify by mask fraction before measuring final prediction changes. Fixed deployed weights permit this diagnostic at every denoising stage. It distinguishes a larger exposed population, a noisier representation and a more sensitive prediction path.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [PCof](https://openreview.net/forum?id=WV17ZUKkZX&noteId=CQXHzRer1r) | 60 | substantive | Asks to measure the coefficients used to motivate grouping and check variation by projection. No independent measurement. |
| [nCpB](https://openreview.net/forum?id=WV17ZUKkZX&noteId=TQjO6lPGON) | 70 | substantive | Proposes quantizing visible positions alone and measuring the resulting error on masked positions. This isolates a propagation path. |
| [MkoT](https://openreview.net/forum?id=WV17ZUKkZX&noteId=9dd2q6Mgai) | 70 | substantive | Separates a stricter feasible region from evidence of a better quantizer and revisits the adequacy of the comparison. |

<!-- checked pages=1-19 reviews=all discussion=all -->
