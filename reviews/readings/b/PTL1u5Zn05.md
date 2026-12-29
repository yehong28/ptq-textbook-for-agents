# Fine-Tuning Leaves Clues — Calibration-Free Quantization via Task-Aware Basis

Coverage | Paper: pp. 1–18, all extracted text including references and appendices. Some figure labels and table marks are scrambled | Reviews: 3/3 | Discussion: 19/19 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · PTL1u5Zn05](https://openreview.net/pdf?id=PTL1u5Zn05) · [Reject](https://openreview.net/forum?id=PTL1u5Zn05&noteId=987xCd5MFy)

## Which model gets quantized?

A publisher holds a fine-tuned expert W and its aligned base W₀. The product is a low-bit copy of **the expert**. The publisher can compute τ = W − W₀ without seeing examples from fine-tuning or service traffic. This direction of the operation matters for reading the decision. See [pp. 1–2](https://openreview.net/pdf?id=PTL1u5Zn05#page=1) and the model lineage in [§4.1, p. 6](https://openreview.net/pdf?id=PTL1u5Zn05#page=6).

[Equations 5–11, p. 4](https://openreview.net/pdf?id=PTL1u5Zn05#page=4) make two approximations. Input second moments supply a layer reconstruction metric in place of loss curvature. The Gram matrix τᵀτ then stands in for those second moments. Expanding accumulated SGD updates produces within-step inputs weighted by squared gradient energy and cross-step products. [Appendix A, pp. 14–15](https://openreview.net/pdf?id=PTL1u5Zn05#page=14) discusses energy dependence, drift and correlated updates. Even favorable expectations leave a question about concentration on a single trajectory. A full singular decomposition simply rewrites the Gram penalty. [§3.3, p. 5](https://openreview.net/pdf?id=PTL1u5Zn05#page=5) and [Algorithm 1, p. 18](https://openreview.net/pdf?id=PTL1u5Zn05#page=18) alternate a scale solve, local integer moves and a scale refit, with penalties on weight error and scale displacement. Coupled moves are checked at row level. Monotonicity applies to this objective.

## Three different standards of evidence

- [piyo](https://openreview.net/forum?id=PTL1u5Zn05&noteId=aG5wyDI8ac) valued the cheap proxy and wanted general ability, tuning, SVD and initialization clarified. In the [generalization reply](https://openreview.net/forum?id=PTL1u5Zn05&noteId=uqLhvTiUVd), three-bit WizardMath 7B improves GSM8K over SINQ from 36.39 to 38.59 while WikiText perplexity rises from 7.83 to 7.95 and C4 from 10.51 to 10.75. Changing β from .02 to .2 gives 39.42 and 7.81/10.54. That attractive point needs a selection rule available before evaluation. The [second response](https://openreview.net/forum?id=PTL1u5Zn05&noteId=nxWAOh3Z8z) explains the equivalent SVD form and extra ViT-L settings. [piyo retained support](https://openreview.net/forum?id=PTL1u5Zn05&noteId=MnwRzDpgtE).
- [Q6Cx](https://openreview.net/forum?id=PTL1u5Zn05&noteId=zZSzq8HWvf) liked the proxy and low-bit gains, but pressed on four-bit returns, deployment, optimizer assumptions, lower precision and rotation comparisons. The [first reply](https://openreview.net/forum?id=PTL1u5Zn05&noteId=VSgtQwqEIy) explains saturation and access. The [additional tests](https://openreview.net/forum?id=PTL1u5Zn05&noteId=0vpccjtEu2) show two-bit promise and advantages for calibrated QuIP at three bits. RoBERTa trained with AdamW benefits empirically. [Q6Cx remained unconvinced](https://openreview.net/forum?id=PTL1u5Zn05&noteId=D3xe6rmzO3) because the operator might sample 128 unlabeled requests and the SGD argument still leaves a gap. The [publisher reply](https://openreview.net/forum?id=PTL1u5Zn05&noteId=8oBDyLtGrZ) identifies a separate actor who cannot sample requests. This is a plausible constraint whose frequency remains unmeasured.
- [C6d4](https://openreview.net/forum?id=PTL1u5Zn05&noteId=UmMY0uc0um) asked for recent methods, calibrated comparators, clarity on the selected precisions and an account of four-bit HumanEval losses. [Table 1, p. 6](https://openreview.net/pdf?id=PTL1u5Zn05#page=6) confirms a four-bit mean of 44.60 versus Hadamard+RTN at 44.31, yet the 7B HumanEval comparison is 52.44 versus 53.66. [Table 2, p. 7](https://openreview.net/pdf?id=PTL1u5Zn05#page=7) gives the larger three-bit RoBERTa win of 70.12 versus SINQ at 58.50. [Table 10, p. 17](https://openreview.net/pdf?id=PTL1u5Zn05#page=17) shows both at 81.97 for four bits. The [GPTQ and AWQ response](https://openreview.net/forum?id=PTL1u5Zn05&noteId=8sJOJty8Qm) adds a particularly informative control below. [Initial clarification](https://openreview.net/forum?id=PTL1u5Zn05&noteId=PKKnjjLCI6) and [repeated clarification](https://openreview.net/forum?id=PTL1u5Zn05&noteId=YbqerVHvSa) after [renewed questions](https://openreview.net/forum?id=PTL1u5Zn05&noteId=5lpLQUa0qH) identify SINQ as recent and distinguish data budgets. The [author summary](https://openreview.net/forum?id=PTL1u5Zn05&noteId=AEy6tpc4qJ) records silence after clarification. C6d4 never explicitly endorsed the answer.

## Read the interaction before exporting the proxy

Three-bit ViT-B/32 averages from [Table 6, p. 9](https://openreview.net/pdf?id=PTL1u5Zn05#page=9) and the [GPTQ reply](https://openreview.net/forum?id=PTL1u5Zn05&noteId=8sJOJty8Qm) give an unusually revealing comparison.

| Metric supplied | TIGER-Q | GPTQ |
|---|---:|---:|
| Measured input second moment | 81.84 | 82.01 |
| Task Gram | 79.61 | 60.43 |

The losses are 2.23 and 21.58 points. Match initialization, normalization and damping before attributing that interaction to the solver. [Table 4, p. 8](https://openreview.net/pdf?id=PTL1u5Zn05#page=8) supports weighted task directions within TIGER-Q, with 75.22 after flattening singular weights. [Table 8, p. 16](https://openreview.net/pdf?id=PTL1u5Zn05#page=16) shows just 79.57 to 79.61 from row acceptance. A matched wrong-task delta would help separate task specificity from generic structure.

The [chair](https://openreview.net/forum?id=PTL1u5Zn05&noteId=hiuxTyHtB4) correctly flags drifting representations and questions access, but the example of quantizing a base using an arbitrary fine-tune reverses the actual target. Preserve the resource question in the textbook. Compare the publisher with the service operator, charge for acquiring both checkpoints and freeze any tuning rule before generating a zero-example result. [Figure 2c, p. 9](https://openreview.net/pdf?id=PTL1u5Zn05#page=9) reports 7.0 minutes and 1.7 GB GPU memory on 7B. Those numbers alone do not settle acquisition cost.

Additional thread records · [Authors 10](https://openreview.net/forum?id=PTL1u5Zn05&noteId=hbBZEXsq0x) · [Authors 11](https://openreview.net/forum?id=PTL1u5Zn05&noteId=WfY9lSKggE) · [Authors 12](https://openreview.net/forum?id=PTL1u5Zn05&noteId=bxSXP2jKsX) · [Authors 14](https://openreview.net/forum?id=PTL1u5Zn05&noteId=xF2ogYZrF9) · [Area Chair VZKJ 15](https://openreview.net/forum?id=PTL1u5Zn05&noteId=0rGqcZAUx4) · [Authors 16](https://openreview.net/forum?id=PTL1u5Zn05&noteId=EFvRjP5jSN) · [Authors 17](https://openreview.net/forum?id=PTL1u5Zn05&noteId=Df5Sk9XLMi)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [piyo](https://openreview.net/forum?id=PTL1u5Zn05&noteId=aG5wyDI8ac) | 60 | substantive | Questions effects on general capability and narrows support to a specific use case after the answer. |
| [Q6Cx](https://openreview.net/forum?id=PTL1u5Zn05&noteId=zZSzq8HWvf) | 70 | substantive | Connects weaker four-bit returns to optimizer assumptions and asks for theory aligned with the deployed setting. |
| [C6d4](https://openreview.net/forum?id=PTL1u5Zn05&noteId=UmMY0uc0um) | 70 | substantive | Inspects the four-bit HumanEval regression and returns to the difference between a useful proxy and a full calibration replacement. |

<!-- checked pages=1-18 reviews=all discussion=all -->
