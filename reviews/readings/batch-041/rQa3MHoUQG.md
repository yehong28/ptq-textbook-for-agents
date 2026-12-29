# MarkovTS — Pretrained State–Transition Representations for Zero-Shot Time Series Generation

Coverage | Paper: pp. 1–44 of 44 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 13 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=rQa3MHoUQG#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=rQa3MHoUQG) · [Chair](https://openreview.net/forum?id=rQa3MHoUQG&noteId=vMgCXpETwi) · [Reject](https://openreview.net/forum?id=rQa3MHoUQG&noteId=bxHU58kf67)

## When copying earns a good score

MarkovTS freezes an encoder and a flow generator pretrained outside twelve target datasets. At each of five scales a 1,024-entry codebook captures standardized patch shape. A second codebook captures a contextualized difference between relations computed on continuous patches and on shape pairs. This can recover relative level and amplitude after local normalization. Each variable has its own condition, with shared noise across variables (pp. 4–5, 16–20). Conditioning and 16 Euler steps produce a stochastic sequence. The theory on pp. 20–21 concerns code stability and relation error.

One reference conditions each call. Table 1 (p. 6) pools **100 references** and 50 retained windows apiece. Each length-512 output contributes up to three length-168 windows (p. 21). Eighteen of 24 comparisons are wins including ties after rounding. The sharpest control in Table 2 fixes the noise and original affine restoration, then swaps the complete coded condition. Retrieval of the active reference among 100 stays near 63% either way (pp. 7, 27–28). A copier would also pass this test.

[U2zP](https://openreview.net/forum?id=rQa3MHoUQG&noteId=OZ2RoDdDLF) finds just that alternative in Table 21. Copying beats MarkovTS on Traffic, Taxi and Air MMD. The [new tests](https://openreview.net/forum?id=rQa3MHoUQG&noteId=WpoWlpw5gb) find no exact training-window matches in 2,783 outputs under a five-candidate protocol. With 100 candidates, coverage of held-out autocorrelation and spectral neighborhoods reaches 41.25% versus 24% for replication, 27.39% for Gaussian perturbation and 55.20% for TimeDP. Avoiding exact matches answers only the narrowest copying question.

## More variation can cover less

[Axbn](https://openreview.net/forum?id=rQa3MHoUQG&noteId=K8jp8w5HVg) asks about absent regimes and [few-shot support](https://openreview.net/forum?id=rQa3MHoUQG&noteId=HtC1cPm4S8). The [recombination variant](https://openreview.net/forum?id=rQa3MHoUQG&noteId=0kZcv265a3) rearranges blocks from overlapping crops of a longer reference. Within-reference shape distance rises from 0.302 to 1.324 with 16 crops while structural coverage falls to 32.92%. [Full-length diagnostics](https://openreview.net/forum?id=rQa3MHoUQG&noteId=KG2Xem4rXs) reverse the coverage ordering under different segmentations. [Axbn increases their assessment](https://openreview.net/forum?id=rQa3MHoUQG&noteId=hbGvSAXXBK). Check the versions before aggregating. The [recombination reply](https://openreview.net/forum?id=rQa3MHoUQG&noteId=sf3uEaxmGw) uses 0.134/0.098 for Temperature, matching stochastic controls in Table 22 rather than Table 1’s 0.211/0.137. That substitution alone would nearly explain the shift from 0.0669/0.1938 averaged over printed rows to 0.0605/0.1905.

[7EQW](https://openreview.net/forum?id=rQa3MHoUQG&noteId=NGrzaCxcYw) asks what the Markov interpretation, architecture and cross-variable generation contribute. The [authors](https://openreview.net/forum?id=rQa3MHoUQG&noteId=gqjIcTO3Of) confirm the analogy. Transition queries see the preceding context. Dispersion falls 18.1–29.7% against label permutations within state pairs (pp. 32–33). The single-codebook comparator changes encoder structure too. [Lagged correlation error](https://openreview.net/forum?id=rQa3MHoUQG&noteId=hEYPfcBkkZ) beats five generators but loses to Gaussian perturbation against the reference. [Support-matched](https://openreview.net/forum?id=rQa3MHoUQG&noteId=9v7uv8ey9g) Stock and Web results begin at three references. The [other benchmarks](https://openreview.net/forum?id=rQa3MHoUQG&noteId=FZI29fI8uZ) reuse the original score against baselines with varying access.

[Three forecasting seeds](https://openreview.net/forum?id=rQa3MHoUQG&noteId=N864OxERPB) give mean MAE 0.3450 against 0.3568 real-only. [Alternative augmentations](https://openreview.net/forum?id=rQa3MHoUQG&noteId=Fkgab90KJg) use one run each. Checkpoint reuse affects cost comparisons. The [chair](https://openreview.net/forum?id=rQa3MHoUQG&noteId=vMgCXpETwi) credits stronger validation but rejects over novelty, comparability and breadth of variation. The [revisions](https://openreview.net/forum?id=rQa3MHoUQG&noteId=yyC6vOpxlW) extend beyond this extraction. Page 10 discloses AI assistance with review, analyses, translation and editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Axbn](https://openreview.net/forum?id=rQa3MHoUQG&noteId=K8jp8w5HVg) | 60 | substantive | Distinguishes conditional consistency from support for missing regimes and updates after new experiments. The follow-up does not identify which evidence changed the assessment. |
| [7EQW](https://openreview.net/forum?id=rQa3MHoUQG&noteId=NGrzaCxcYw) | 70 | substantive | Connects variable-wise modeling to missing joint metrics and checks the evaluation length against the generator. The requested measurements still allow simple copies to win. |
| [U2zP](https://openreview.net/forum?id=rQa3MHoUQG&noteId=OZ2RoDdDLF) | 70 | substantive | Finds the omitted main-table comparator in the appendix and names three datasets where it wins. A nearest-window audit leaves approximate copying open. |

<!-- checked pages=1-44 reviews=all discussion=all -->
