# GAQAT — Gradient-Adaptive Quantization-Aware Training for Domain Generalization

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 6/6 | Discussion: all 24 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZCPtUkkkUU#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=ZCPtUkkkUU) · [Chair](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=I8zI72GPaR) · [Reject](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=1v2K71pmDP)

## Which gradients disagree?

GAQAT trains quantized ResNet-50 models on source domains with learned scales and a sharpness-aware objective. Some scales appear to stop moving because task and smoothness updates oppose each other. Perturbing individual scales after training sometimes improves held-out scores (Table 1). This motivates examining the optimization path, though testing a perturbation on target data cannot by itself establish the cause of convergence.

[TWZa](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=6jCGavkKEU) questions how inconsistency can be computed for a single gradient stream. The [example](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=PG21czMaGa) uses four samples and three comparisons for K = 3, while Eq. 2 gives K samples, hence K−1 comparisons. The [follow-up](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=HBmvOK0jDa) produces a more important [distinction](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=Q9ojARwiVH). Disorder counts sign flips *over time* within the task gradient. Cancellation compares task and smoothness components *at the same scale*. A constant positive task gradient has zero disorder whether the smoothness gradient is +1 or −1. Fig. 2 and Fig. 3 suggest an association in selected layers. To test predictive validity, report how often the low-disorder flag correctly identifies opposing updates of similar magnitude across all layers and seeds.

Algorithm 1 continues updating flagged scales using smoothness alone. Task gradients are recorded throughout so the decision can reverse after K steps. [TWZa](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=tw8YCRbY9w) understands this after discussion and still finds the exposition hard to follow.

## When does the trick transfer?

[zrms](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=rFDE12BJcF) proposes freezing both components or alternating objectives. The [new tests](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=2fBKQnlfVq) find both worse than direct integration on the reported DomainNet subsets. [Repeated](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=HWqOhc4PPi) [questions](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=uUeYugcQZV) about specificity elicit [same-domain PACS runs](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=oGgMj1uFXe) with task disorder near 0.5 and little benefit. The [final claim of uniqueness](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=kDOHAl8zQM) goes too far. The control changes the domain composition and describes LSQ without clearly holding the sharpness objective fixed. Cross single versus multiple domains with and without that objective at matched budgets.

## Baseline improvement and practical gain

[L5zt](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=FVOSlYpQF9) questions scratch training, baseline choice and missing repeats. The [reply](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=EAAZFVGv0W) and §4.1 specify full-precision source training before quantization. A [reviewer-reported 80% three-bit LSQ result](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=N1H8SZqfMO) prompts an [initialization test](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=4EtSLvOlUm). Four-bit Art accuracy rises from 51.07 to 76.51 with different pretraining. This illustrates sensitivity, without reproducing the reviewer’s setting. Table 2 gives 61.33 on four-bit PACS, 4.40 points above SAGM+LSQ but only 2.35 above LSQ. On three-bit DomainNet the gain over SAGM+LSQ is 0.09. Page 7 specifies test-domain validation. Report source-only selection and independent repeats before inferring benefits on truly unseen domains.

[eFhm](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=GV0Hq3AYz8) [maintains a favorable score](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=Lt99hykkb3) after [Cartoon results](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=sYNNDK4sVg) show +4.58 points at five bits versus +0.11 at eight. [mcAp](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=WaWhxObM9y) challenges edge deployment. The [replies](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=vcBMfQWbg9) [defend benchmark comparability](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=1M0wimeCoz), leaving compact architectures open. [2JwQ](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=KUXF7g7CMy) requests other formats, estimators and language models. The [fixed-scale control](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=JORBNIPDc5) directly tests the proposed failure mechanism, even if weaker overall. [Other formats](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=LFl7y3DecW) and [language tasks](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=9UjVFqnEtc) broaden the question. The [chair](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=I8zI72GPaR) cites novelty and writing. The [closing response](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=Drz5CqJFgQ) leaves repeated runs for future work.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [TWZa](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=6jCGavkKEU) | 70 | substantive | Tracks two incompatible readings of gradient disagreement across replies and revises their understanding. Does not establish whether the proxy is accurate. |
| [zrms](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=rFDE12BJcF) | 70 | substantive | Obtains alternate update rules and a negative control. Initially misstates which update pauses and demands stronger exclusivity than the application requires. |
| [L5zt](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=FVOSlYpQF9) | 80 | substantive | Reports own LSQ result, distinguishes stages and presses on denominator choice. Pretraining equivalence is unverified and the chronology objection conflicts with the clarified procedure. |
| [eFhm](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=GV0Hq3AYz8) | 60 | mixed | Identifies the unusual low-disorder rule and requests boundary bit widths. Accepts limited preliminary tests. |
| [mcAp](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=WaWhxObM9y) | 50 | mixed | Distinguishes the deployment motivation from the benchmark architecture. The practical limitation is plausible but unsupported by measurements. |
| [2JwQ](https://openreview.net/forum?id=ZCPtUkkkUU&noteId=KUXF7g7CMy) | 60 | mixed | Proposes removing learned scales and testing estimator dependence. Treating language evaluation as essential goes beyond the vision claim. |

<!-- checked pages=1-13 reviews=all discussion=all -->
