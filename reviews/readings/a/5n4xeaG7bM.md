# CurveTQ and the difference between enabling a design and explaining its gains

Coverage | Paper: pp. 1–35 of 35 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns, especially the rotated task headers on pp. 26–31, so individual task rows are not independently reconstructed | Reviews: 3/3 | Discussion: all 11 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=5n4xeaG7bM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=5n4xeaG7bM) · [Chair](https://openreview.net/forum?id=5n4xeaG7bM&noteId=02PzbVganu) · [Accept](https://openreview.net/forum?id=5n4xeaG7bM&noteId=75vdvnXtsm)

## Four innovations with different jobs

The authors ask which jobs a random rotation does for a trellis codec. It evens local weight magnitudes, changes the distribution of values to encode and suppresses local variation in channel sensitivity. CurveTQ keeps native coordinates, addressing these with factored scales, layer-specific quantiles and a weighted path search. A fourth intervention spends 14 bits per 64 weights to let the path start freely at block boundaries (pp. 2–5). That last change transfers even to rotated competitors.

Equation 1 gives an exact columnwise feedback identity. The actual block search in Equation 2 drops couplings and conditions on some columns that block feedback cannot adjust. The high-resolution argument in Proposition 1 motivates a prediction. Table 3 (pp. 7–8) tests it in a fixed 2.29 bits-per-weight format. On Qwen3-VL-4B (called Qwen3-4B in the tables), weighting improves the native search by 2.44 points and the rotated search by only 0.36. Yet adding rotation to weighted search still gains 1.46. Both statements can hold.

## What the reviewers forced apart

* [RFpF](https://openreview.net/forum?id=5n4xeaG7bM&noteId=HOYL3QjdQV) asked about that residual benefit, a collapsed experimental cell, equal storage, perplexity and tuning. The [expanded factorial](https://openreview.net/forum?id=5n4xeaG7bM&noteId=aghEgWTuKW) has five complete comparisons across six checkpoints. Rotated Euclidean search leads native weighted search by 0.07–1.10 points across all six. Competitors with extra state and scales bracket the codec's rate, with the higher-rate condition tested on one calibration sample. The [rebuild and tuning results](https://openreview.net/forum?id=5n4xeaG7bM&noteId=vaRUioc8l1) narrow the downstream lead and put perplexity close to Proteus with added state on four of five models. [RFpF maintained the score](https://openreview.net/forum?id=5n4xeaG7bM&noteId=iUncytnB0j).
* [NKcV](https://openreview.net/forum?id=5n4xeaG7bM&noteId=n7o1LEn0nj) asked whether the exact choice of weight matters. [Raw and conditional diagonals](https://openreview.net/forum?id=5n4xeaG7bM&noteId=dpszeAUUmB) change paths in 50–62% of tested cells, yet downstream differences on the two rebuilt models are small and opposite in sign. [Independent calibration builds](https://openreview.net/forum?id=5n4xeaG7bM&noteId=baQyB3HkMj) support a two-bit advantage over Proteus with state on three smaller Instruct checkpoints. The [same-machine timings](https://openreview.net/forum?id=5n4xeaG7bM&noteId=LX8Vhaqyz2) strengthen Table 5 (p. 9). QTIP was remeasured, Proteus reimplemented. Adding the rotation to CurveTQ itself costs 4–11% at batch one on the tested GPU.
* [gwNb](https://openreview.net/forum?id=5n4xeaG7bM&noteId=9xslH7Cild) wanted an explanation for superiority if the search merely approaches parity. The authors separated [speed from representation](https://openreview.net/forum?id=5n4xeaG7bM&noteId=8F85Qx7Ksc), clarified notation and [matched one tuning stage](https://openreview.net/forum?id=5n4xeaG7bM&noteId=s87GXCPY6z). After tuning, the Llama-3.1-8B margin over Proteus with state includes zero. They [acknowledged](https://openreview.net/forum?id=5n4xeaG7bM&noteId=XT0A0sTEo3) no reliable predictor of the remaining gap to rotation. [gwNb remained unconvinced](https://openreview.net/forum?id=5n4xeaG7bM&noteId=t9TldnK484). The [last answer](https://openreview.net/forum?id=5n4xeaG7bM&noteId=KuVLWGaMpQ) distinguishes standard from strengthened baselines and reports a further 70B result.

## What acceptance settles

The [chair](https://openreview.net/forum?id=5n4xeaG7bM&noteId=02PzbVganu) credited the [authors' decomposition](https://openreview.net/forum?id=5n4xeaG7bM&noteId=yjNu1x6Mcv). Keep the claim of approximate substitution and the separately demonstrated value of the start state. Read the stronger suggestion that the table and scales only work without rotation cautiously. Table 4 (pp. 8–9) isolates their effect in the native codec. Establishing necessity would require toggling each in both bases with matched rates. A useful research design can survive a narrower account of why it works.

## What the supplement changes

Appendix B (pp. 17–18) reports an especially revealing failed control. A 256-column Hadamard left the weighted native search 1.3–2.8 points ahead across three models. Full-dimensional mixing erased that lead. A cheap approximation to the baseline would have supported the wrong mechanistic conclusion. Proposition 2 (p. 15) gives a reason to look at local structure. Two matrices can share a spectrum while placing all their variation inside coding blocks in one case and between them in the other. The predicted benefit reverses.

Tables J.1–J.3 (pp. 34–35) count coded linear weights only. On Qwen3-VL-4B, lengthening the state-free sequence from 64 to 256 elements at 2.0685 bits per coded weight lowers perplexity from 15.60 to 13.38. Storing starts raises the rate to 2.2872, reaches 11.54 in that rebuild and adds 4.2 task points over the long sequence (Table H.1, p. 31). The evidence supports spending those extra bits at that boundary. It cannot exclude a still longer state-free sequence catching up.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [RFpF](https://openreview.net/forum?id=5n4xeaG7bM&noteId=HOYL3QjdQV) | 60 | substantive | Insists on a residual gain at equal storage and investigates a collapsed result. The closing comment gives less detail. |
| [gwNb](https://openreview.net/forum?id=5n4xeaG7bM&noteId=9xslH7Cild) | 70 | substantive | Reconsiders the distinction between representation quality and search speed and judges the surviving speedup modest. |
| [NKcV](https://openreview.net/forum?id=5n4xeaG7bM&noteId=n7o1LEn0nj) | 60 | substantive | Asks if the weighting choice changes a practical result. The authors' comparison distinguishes path changes from downstream changes. |

<!-- checked pages=1-35 reviews=all discussion=all -->
