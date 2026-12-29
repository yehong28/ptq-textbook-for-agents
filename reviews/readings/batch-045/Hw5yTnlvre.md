# The Language of Time — a Language Model Perspective on Time Series Foundation Models

Coverage | Paper: pp. 1–35 of 35 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 12 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Hw5yTnlvre#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=Hw5yTnlvre) · [Chair](https://openreview.net/forum?id=Hw5yTnlvre&noteId=RLXsoXbWyn) · [Reject](https://openreview.net/forum?id=Hw5yTnlvre&noteId=Qwr0f9gZpX)

## Can you prove how a model works without mentioning the model?

The aim is to explain transfer across time series with different dynamics. The authors cluster windows, plot motif frequencies across 37 datasets and describe next-window prediction as selecting a centroid and predicting an offset. They find common stable shapes and preferred transitions (pp. 4–7, 23–29). The full length-32 analysis in Figure 7 uses 88.5M windows. The 790M in Table 1 concerns the broader study. The authors disclose LLM writing and coding help (p. 12).

[4waQ](https://openreview.net/forum?id=Hw5yTnlvre&noteId=xNimB5Bp7W) makes the crucial distinction. Theorems A.3–4 (p. 15) apply the law of total probability and translate coordinates. They hold for any fixed partition. A predictor need never compute a motif label. [The authors](https://openreview.net/forum?id=Hw5yTnlvre&noteId=RWZognhKGH) invoke MSE minimization, but the conditional mean given history need equal neither a centroid nor even a likely future. Two equally likely futures at −1 and 1 give mean zero. A network returning zero and one predicting both modes could earn identical squared error.

The reviewer also notices that better rank statistics and tighter clustering favor different window lengths. The same reply reports P=32 winning three of four forecast comparisons, with P=16 slightly ahead on ETTm1 at horizon 96. The claimed victory over P=1 has no P=1 forecast row. Appendix D actually **sets** the point scores for context, consistency and complexity to 0, 0.1 and 0.05, respectively. Seventy percent of noise sensitivity follows a formula in P (pp. 32–35). Such measures cannot establish that a sequence model loses access to context across individual points.

## Separate the useful robustness results from their interpretation

[QRvq](https://openreview.net/forum?id=Hw5yTnlvre&noteId=Lc0hroCfWj) asks about fuzzy boundaries, 32 symbols, sampling scales and reconstruction. [The authors](https://openreview.net/forum?id=Hw5yTnlvre&noteId=Acw31ASsMF) distinguish nearest prototypes from additive bases and show tokenized PatchTST scores of 0.3206, 0.3173 and 0.3248 at horizon 96 for 16, 256 and 512 clusters. [The summary](https://openreview.net/forum?id=Hw5yTnlvre&noteId=dNonwPkrfu) and [public reply](https://openreview.net/forum?id=Hw5yTnlvre&noteId=1l5KSrXqeX) interpret this as marginalization. Sensitivity to K alone cannot distinguish that account from a predictor ignoring the finer distinctions. The public question itself is absent from this archive.

[XNEz](https://openreview.net/forum?id=Hw5yTnlvre&noteId=7zAU51i1vV) asks about distribution changes, bias and variance. [The replies](https://openreview.net/forum?id=Hw5yTnlvre&noteId=E25Fdg6GcA) describe tests of mixing with limited protocol detail and [propose](https://openreview.net/forum?id=Hw5yTnlvre&noteId=cm8jiYYh5I) refreshing explicit dictionaries under shift. [The authors’ second reply to QRvq](https://openreview.net/forum?id=Hw5yTnlvre&noteId=ne1YP20aEw) and the [common reply](https://openreview.net/forum?id=Hw5yTnlvre&noteId=VDpULJwj5U) treat mixing as a sufficient condition. An upper bound on dependence can also hold for a tokenizer returning a constant. It gives no assurance that predictive memory survives. The [ideal capacity argument](https://openreview.net/forum?id=Hw5yTnlvre&noteId=rAwWoICebb) needs all possible singleton values (pp. 16–18). A finite cover controls distortion under normalization, without restoring that inclusion.

[sGZr](https://openreview.net/forum?id=Hw5yTnlvre&noteId=MCqm0z0jz2) asks for different quantizers, within-cluster forecast errors, channel evidence and validation of the prior. [VQ-VAE results](https://openreview.net/forum?id=Hw5yTnlvre&noteId=1vveKXAXWw) strengthen the descriptive pattern across tokenizers. The [GEM explanation](https://openreview.net/forum?id=Hw5yTnlvre&noteId=OjYCXRtPmE) remains a modeling choice. The requested within-cell error analysis remains open.

## Ask what changes while the impressive statistic stays fixed

Permuting token order preserves every rank count. Compare the observed transitions to that control, then test whether a frozen model’s forecast depends on the excess structure in held-out domains. A first-order Markov control could further preserve ordinary persistence. The [chair](https://openreview.net/forum?id=Hw5yTnlvre&noteId=RLXsoXbWyn) credits the robustness work and rejects on the missing model evidence. No reviewer posts an update following the [request](https://openreview.net/forum?id=Hw5yTnlvre&noteId=5C8dOsdDJM).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [4waQ](https://openreview.net/forum?id=Hw5yTnlvre&noteId=xNimB5Bp7W) | 70 | substantive | Separates a partition identity from actual prediction and detects competing optima for two proxies. A performance curve alone would still leave causality open. |
| [QRvq](https://openreview.net/forum?id=Hw5yTnlvre&noteId=Lc0hroCfWj) | 60 | substantive | Connects fuzzy boundaries and sampling intervals to an observable token-only forecast. Comparing vocabulary sizes with text alone says little about fit quality. |
| [XNEz](https://openreview.net/forum?id=Hw5yTnlvre&noteId=7zAU51i1vV) | 60 | mixed | Asks concretely how a shifted codebook should evolve. Reads strict containment into a weak and idealized inclusion. |
| [sGZr](https://openreview.net/forum?id=Hw5yTnlvre&noteId=MCqm0z0jz2) | 70 | substantive | Identifies the assumed statistical mechanism and proposes a within-cell performance diagnostic. Several requested alternatives remain untested. |

<!-- checked pages=1-35 reviews=all discussion=all -->
