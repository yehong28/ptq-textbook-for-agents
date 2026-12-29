# Pushing the KV Cache Beyond the 2-Bit Cliff via Spectral Transform Coding

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: no archived chair report and no archived decision

[Manuscript](https://openreview.net/pdf?id=OToCbu4d9u#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=OToCbu4d9u) · Chair · Decision unavailable

## When empty cells look like broken baselines

SPECTRA fits low-rank key and value projections under the activation second moment, corrects the output projection with reduced-rank regression, then spends bits preferentially on energetic latent coordinates. Zero bits removes a coordinate. Equations 1–3 and Appendices C–E, pp. 4–5 and 20–21, derive a reconstruction optimum and a continuous high-rate allocation. The former orders uncentered second moments. The latter models centered coefficients as independent and uses marginal variances. Neither guarantees a task optimum after rounding, grouping by 64 and paying metadata. Appendix G also sets an explicit rank ceiling and different key shares for two variants. Pages 10 and 18 disclose author AI assistance with implementation and grammar.

[g6Y6](https://openreview.net/forum?id=OToCbu4d9u&noteId=6gjPLW6Zog) reconstructs the operating points. In Table 7, p. 25, OTT scores 53.30 at 7.11× on Llama. SPECTRA equals dense at 53.29 and 7.65×, then scores 52.99 at 8.82×. The abstract rounds away the distinction. Missing higher-rate configurations cannot establish failure. Combine a low-rank baseline with two-bit OTT, then vary basis and allocation separately on actual tasks. Figure 1 mainly tests proxy errors. Two reviewer details need qualification. Table 1 appears to put Palu 4.41 and SPECTRA 4.57 in the same approximate 5× column, and Appendix G defines width as a total across keys and values. The substantive query about head structure survives. Equation 13 folds reconstruction into the query without explaining the position-dependent rotation in Figure 2.

[jfKy](https://openreview.net/forum?id=OToCbu4d9u&noteId=mPnimdyDmc) asks how users would assess calibration coverage before deployment and how ill-conditioned inversions are handled. Table 5, p. 23 gives a particularly informative interaction. Adding code costs 0.51 points at 7.65× but adds 4.54 at 11.09×. Table 6 used four LongBench test tasks to select the recipe. Keeping evaluation examples out of Gram estimation leaves selection dependence intact. Report calibration variation on untouched tasks. The reviewer also separates quality through 32K from throughput at 128K and asks for matched-batch latency alongside capacity gains. Table 4’s 3.43× uses 34 versus four sequences.

[8pxf](https://openreview.net/forum?id=OToCbu4d9u&noteId=HulKzYbUE0) endorses the comparisons and suggests moving related work, with an extended review already on p. 19. The register lists desk rejection despite the archived reviews. No author response or chair note identifies a reason.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [jfKy](https://openreview.net/forum?id=OToCbu4d9u&noteId=mPnimdyDmc) | 70 | substantive | Links rate-dependent calibration changes to deployment and distinguishes throughput from quality. Accepts the folded attention implementation without resolving rotations. |
| [g6Y6](https://openreview.net/forum?id=OToCbu4d9u&noteId=6gjPLW6Zog) | 80 | substantive | Reconstructs the comparison by effective rate, detects benchmark selection and proposes a hybrid baseline. Some bin and width interpretations look mistaken. |
| [8pxf](https://openreview.net/forum?id=OToCbu4d9u&noteId=HulKzYbUE0) | 50 | superficial | Summarizes the method accurately but offers only a presentation request without examining competing explanations. |

<!-- checked pages=1-28 reviews=all discussion=all -->
