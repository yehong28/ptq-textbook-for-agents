# Reshape and Adapt for Output Quantization (RAOQ) — Quantization-aware Training for In-memory Computing Systems

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=r5sikTJ94y#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=r5sikTJ94y) · [Chair](https://openreview.net/forum?id=r5sikTJ94y&noteId=ZnWWJojSqs) · [Reject](https://openreview.net/forum?id=r5sikTJ94y&noteId=uvByzgzwOg)

## Where can we change the signal?

RAOQ addresses a converter whose step size is fixed in hardware. A small dot product may use few codes even if weights and activations individually use their available ranges well (Eqs. 1–3, pp. 3–4). The method penalizes kurtosis of quantized weights, shifts activation codes with a compensating offset and trains with both the target converter and a randomly selected neighboring precision (Eqs. 4–10, pp. 5–7). Table 1, p. 8 shows substantial restoration. For BERT-base with four-bit operands and an eight-bit converter, F1 climbs from 82.43 to 87.67 against 87.75 without converter error. Appendix E.3 restricts the activation shift to suitable layers. The code screenshot on p. 21 is unavailable as text. The authors also mention separate example code, which was not inspected.

[5va5](https://openreview.net/forum?id=r5sikTJ94y&noteId=4GPPKnHOTY) asks why a fourth moment serves a second-moment objective and why known hardware specifications do not permit immediate analog rescaling. The [answer](https://openreview.net/forum?id=r5sikTJ94y&noteId=wDtqGT4aAm) cites the energy cost of variable gain. More revealingly, as the coefficient rises from 0.00004 to 0.002, MobileNetV2 accuracy falls from 69.62 to 56.25 under direct variance regularization and from 70.02 to 69.65 under kurtosis regularization. Equal coefficients need not produce equal gradient magnitudes. Compare the best achieved trade-offs over independent sweeps. The review's assertion of an untouched problem conflicts with §2.2 and Table 2.

## A useful correction to the proposed mechanism

[zm7p](https://openreview.net/forum?id=r5sikTJ94y&noteId=K6JPq8w9Is) challenges the distribution argument, optimization story, novelty, reproducibility and mapping overhead. The [first reply](https://openreview.net/forum?id=r5sikTJ94y&noteId=BlgFuGctIn) concedes that correlations after training prevent the proposed maximization argument. Figure 2 samples early layers. Indeed, shifting every input by a constant changes its second moment but leaves a dot product unchanged for any weight vector summing to zero. Stratify measured gains by that sum and by clipping. Table 9, p. 17 reports BERT-base collapsing from 87.67 to 6.62 as the hardware clipping factor rises from 4 to 16. The [second reply](https://openreview.net/forum?id=r5sikTJ94y&noteId=EtRdlpJwsV) distinguishes prior regularization on floating-point weights, explains code limits and residual paths, and proposes nearby digital units. Appendix C compares sampled bit sets. Appendix F's toy optimization and projected surfaces leave the real training mechanism open.

[dnyX](https://openreview.net/forum?id=r5sikTJ94y&noteId=gMqlLuV5uY) asks about transfer to digital systems, other training methods, uncertainty, sparsity, equal-accuracy energy and shifted data. The [answer](https://openreview.net/forum?id=r5sikTJ94y&noteId=HmNsDKPRXz) supplies selected three-run summaries and small sparsity differences. Table 10 confirms recovery across three training methods. Distribution shift remains untested. [7qFb](https://openreview.net/forum?id=r5sikTJ94y&noteId=aLALIQ7kA8) requests resource costs, model speed and a complete framework. The [reply](https://openreview.net/forum?id=r5sikTJ94y&noteId=6yO05v5o7h) and Appendices E and H supply the procedure and report 14% more GPU memory and 1.5× slower final training. Figure 5 models an operation. Measuring entire networks would account for the excluded layers and transfers.

The [chair](https://openreview.net/forum?id=r5sikTJ94y&noteId=ZnWWJojSqs) cites three below-threshold scores and clarity concerns even from the supporter. No reviewer follow-up establishes whether the revisions changed those judgments.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [5va5](https://openreview.net/forum?id=r5sikTJ94y&noteId=4GPPKnHOTY) | 70 | substantive | Distinguishes two deployment regimes by hardware knowledge and elicits a direct penalty comparison. The novelty endorsement ignores cited precedents. |
| [zm7p](https://openreview.net/forum?id=r5sikTJ94y&noteId=K6JPq8w9Is) | 70 | substantive | Separates changes in input errors and output utilization and traces costs to interspersed digital layers. The argument about shifting further overlooks the code limit. |
| [dnyX](https://openreview.net/forum?id=r5sikTJ94y&noteId=gMqlLuV5uY) | 60 | substantive | Connects changing distributions to sparsity and asks if energy comparisons hold accuracy fixed. Digital transfer remains speculative. |
| [7qFb](https://openreview.net/forum?id=r5sikTJ94y&noteId=aLALIQ7kA8) | 60 | mixed | Distinguishes macro efficiency from application speed but endorses practical implementation without evidence of execution on a chip. |

<!-- checked pages=1-23 reviews=all discussion=all -->
