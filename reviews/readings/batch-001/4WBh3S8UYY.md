# Compressing Protein Language Models — A Unified Benchmark

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: both author reminders, chair report and decision. The substantive rebuttal and overhaul described by the chair are unavailable here

[Manuscript](https://openreview.net/pdf?id=4WBh3S8UYY#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=4WBh3S8UYY) · [Chair](https://openreview.net/forum?id=4WBh3S8UYY&noteId=NwkDCY9oCe) · [Reject](https://openreview.net/forum?id=4WBh3S8UYY&noteId=p1Ok9M9uZu)

## Reconstruct the intervention behind the bar

The authors want to distinguish two explanations of a performance drop. A compressed model could have lost information, or the original downstream predictor could be reading changed features using its old parameters. Their benchmark spans 13 models and 19 compression configurations, measuring output differences, representation geometry and downstream performance (§§3–4, p. 3). The most important comparison holds the compressed features fixed. Evaluate the original predictor, the original predictor after a label-free alignment to the reference model, and a predictor retrained with labels (§5.3, pp. 5–6 and Table 22, p. 24). Each permits a different kind of recovery.

[oGSZ](https://openreview.net/forum?id=4WBh3S8UYY&noteId=D74nxRRrcW) reconstructed the central figure from Table 11 (p. 19). If baseline retention is .795, the lost fraction is .205. Label-free orthogonal alignment raises retention to .894, recovering .099/.205 or **48%** of the loss. Supervised refitting reaches .960, recovering **80%**. The Figure 1 caption (p. 7) calls the recovery label-free while allowing refitting. The reviewer reports the plotted height matches the supervised result here and in a second example. The arithmetic and caption can be checked from the text. The figure heights rely on the reviewer’s observation. Table 16 (p. 22) also shows a different label-free fit can outperform orthogonal alignment in some settings. The 48% estimate belongs to one intervention.

## Three standards for a benchmark

- [oGSZ](https://openreview.net/forum?id=4WBh3S8UYY&noteId=D74nxRRrcW) also identified a comparison that changes the set of weights compressed (Appendix F, p. 22), incomplete specification of alignment data and a negative AUC retention value inconsistent with an ordinary ratio (Table 14, p. 21). Table 1 (p. 5) lacks equivalence markers for several four-bit entries. Appendix C (p. 18) gives an equivalence p-value of .006 for a particular three-bit comparison, while Table 17 (p. 22) prints 1.0000 under a Holm-adjusted column for the corresponding row. A difference test and an equivalence test can return those respective large and small values for the same data. The table leaves the null hypothesis unclear.
- [HW46](https://openreview.net/forum?id=4WBh3S8UYY&noteId=n9de5VgyIX) valued the statistical design and asked which finding previous work would predict incorrectly. The reviewer also challenged the generality of the failure example, whether stronger corrections could succeed and whether analytic storage predicts true latency. Appendix A (p. 14) acknowledges an inconclusive positive control and appropriately limits the negative finding to tested repairs. Appendix C explicitly disclaims preregistration, correcting the reviewer’s characterization.
- [uuyu](https://openreview.net/forum?id=4WBh3S8UYY&noteId=3nRVSFDxxs) wanted a concrete advantage over simply choosing a smaller model and a clear primary contribution. The one hardware snapshot (Table 2, p. 13) shows reduced memory alongside longer latency at all three four-bit points. Repetition and undefined terms obscure which claim the evidence supports.

## What survives

The [two](https://openreview.net/forum?id=4WBh3S8UYY&noteId=tYVYZIwR6o) [author notes](https://openreview.net/forum?id=4WBh3S8UYY&noteId=omizYoJv6v) are reminders. The [chair](https://openreview.net/forum?id=4WBh3S8UYY&noteId=NwkDCY9oCe) reports substantial revisions that dissenting reviewers had yet to verify. Their contents cannot be inferred from those reminders. Preserve the distinction between fixed, aligned and retrained predictors. Any recovery plot should identify separately what labels, reference outputs and parameters each intervention used. A failed repair sets a limit on that procedure, leaving intrinsic information loss unresolved.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [HW46](https://openreview.net/forum?id=4WBh3S8UYY&noteId=n9de5VgyIX) | 60 | substantive | Asks which prediction older work would get wrong and how broadly the example fails. No independent test visible. |
| [uuyu](https://openreview.net/forum?id=4WBh3S8UYY&noteId=3nRVSFDxxs) | 60 | substantive | Makes a smaller model the practical alternative and asks what the saved memory actually buys. No matched run supplied by the reviewer. |
| [oGSZ](https://openreview.net/forum?id=4WBh3S8UYY&noteId=D74nxRRrcW) | 80 | substantive | Independently reconstructs the recovery fraction from the appendix, exposing how much the denominator matters. The numbers can be checked directly. |

<!-- checked pages=1-28 reviews=all discussion=all -->
