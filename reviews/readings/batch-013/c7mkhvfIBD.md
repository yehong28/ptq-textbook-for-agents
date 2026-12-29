# Who Pays for Compression? The Answer Depends on the Instrument

Coverage | Paper: pp. 1–10 of 10 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. No archived author replies or reviewer follow-ups

[Manuscript](https://openreview.net/pdf?id=c7mkhvfIBD#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=c7mkhvfIBD) · [Chair](https://openreview.net/forum?id=c7mkhvfIBD&noteId=dDCW3Z9pQm) · [Reject](https://openreview.net/forum?id=c7mkhvfIBD&noteId=ISKC1mqd7Q)

## When the predictor changes and when the outcome changes

Does an English calibration set push quantization error onto other languages? The authors measure how much weight error lies in the leading activation directions covering 90% of calibration energy, normalizing by the isotropic expectation. Across four models the GPTQ-En medians range from 0.071 to 0.277 (Table 1, p. 4). The abstract omits the low XLM-R value from its range. With the same total Frobenius error, isotropic noise incurs 1.51–11.61 times GPTQ’s loss increase (Table 2). Residual structure matters. This control changes more than alignment with one subspace and cannot establish equal protection for each language.

The prediction is that languages with more activation energy outside that subspace should suffer more. A correlation with GPTQ damage alone could reflect general fragility. The authors therefore ask how much more strongly the score tracks GPTQ damage than round-to-nearest damage. The useful experimental move is to hold quantized weights fixed and independently change the corpus used to estimate the score and the corpus used to measure damage (Table 5, p. 6).

On EuroBERT-210m with the predictor from parallel FLORES text, changing the outcome corpus to nonparallel Wikipedia shifts the gap from 0.142 to 0.317. Changing only the predictor corpus moves it to 0.144. On XLM-R the corresponding changes are −0.020 to 0.070 and −0.020 to 0.351. The source of instability can switch sides. Topic, translation and domain also change across corpora, so this cannot isolate parallelism itself.

## Three checks on the inference

[2D3z](https://openreview.net/forum?id=c7mkhvfIBD&noteId=c9xMrLHQiX) questions the headline explanation. Three masked-language encoders and one autoregressive decoder differ in architecture, objective and normalization. The decoder result covers fifteen languages and lacks AWQ. The evidence permits a difference between setups but does not identify its cause.

[riZP](https://openreview.net/forum?id=c7mkhvfIBD&noteId=OssA8WccXh) asks for token cross-entropy and bits per byte on the same decoder outputs. The review also catches a timing problem. Equation 2 (p. 3) uses activations alone within a layer. The aggregation in Appendix A (p. 9) needs the realized quantization residual and its alignment, and the source quantizer for those weights needs clarification. The aggregate as written is unsuitable for a purely pre-quantization screen. Table 7 (p. 7) tests balanced calibration, leaving open whether the score improves calibration selection.

[rdJs](https://openreview.net/forum?id=c7mkhvfIBD&noteId=dS2If1r1Gz) values the controls and asks for missing model rows, calibration details, languages and instrumented decoder blocks. The numerical concern is reproducible. Table 3 (p. 5) gives Qwen gaps of 0.900 − 0.402 = 0.498 and 0.805 − 0.079 = 0.726 from seed means. Table 4 reports 0.475 and 0.786. The first equals the difference between Table 6’s raw correlations, 0.918 and 0.443, suggesting different aggregation. Table 8 reports power 0.96 at 92 languages for a 0.34 gap while requiring over 150 for 0.80. Exact sample-size advice is unsafe.

## What survives

The [chair](https://openreview.net/forum?id=c7mkhvfIBD&noteId=dDCW3Z9pQm) cites unresolved concerns in the [rejection](https://openreview.net/forum?id=c7mkhvfIBD&noteId=ISKC1mqd7Q). Retain the crossed-corpus design. Add a crossed scoring test on fixed outputs, a residual-free predictor, and a budget-matched trial of score-guided calibration. Report individual language shifts alongside the average. Even the reported balanced intervention helps selected languages while worsening others.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [2D3z](https://openreview.net/forum?id=c7mkhvfIBD&noteId=c9xMrLHQiX) | 70 | substantive | Identifies architecture, normalization and objective changes hidden in the encoder-versus-decoder explanation. |
| [riZP](https://openreview.net/forum?id=c7mkhvfIBD&noteId=OssA8WccXh) | 70 | substantive | Requests token and byte metrics on the same outputs and checks the timing of inputs used by the formula. |
| [rdJs](https://openreview.net/forum?id=c7mkhvfIBD&noteId=dS2If1r1Gz) | 60 | substantive | Asks to fill missing model rows and instrument the relevant decoder blocks. The numerical question needs reconciliation. |

<!-- checked pages=1-10 reviews=all discussion=all -->
