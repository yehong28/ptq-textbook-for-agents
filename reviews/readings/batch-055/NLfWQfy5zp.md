# Exploring the Trade-Off between Model Complexity and Numerical Precision for Efficient Edge AI Inference
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=NLfWQfy5zp) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=NLfWQfy5zp&noteId=yIl5jKRZRp)

## A different definition of optimal precision

The study asks how to spend a fixed inference memory budget. [Sections 2–3](https://openreview.net/pdf?id=NLfWQfy5zp#page=3) estimate this as parameters plus the largest activation, scale width and depth together by the cube root of a parameter multiplier, and choose the largest feasible scale at each weight precision. Activation bits generally equal weight bits plus 0, 1 or 2. [Equation 2 and LSQ](https://openreview.net/pdf?id=NLfWQfy5zp#page=5) therefore concern joint architecture selection and quantization-aware training. PTQ of an existing checkpoint answers a different question.

Three details change the interpretation.

1. [CIFAR-10, Figure 3](https://openreview.net/pdf?id=NLfWQfy5zp#page=6) reports width-only optima near three bits for compressed runs and six for the uncompressed budget. Compound scaling favors the lowest tested precision. The switch also replaces SGD with Adam, changes effective batch size from 128 to 1024 and changes the schedule. Some one-bit training exceeded the one-week cutoff. The comparison cannot assign the shift to architecture alone.
2. [ImageNet, §4.2](https://openreview.net/pdf?id=NLfWQfy5zp#page=7) targets 2.6 MB with an altered EfficientNet-B0, ReLU, partial loading of compatible pretrained weights and 30 epochs. This can change the fraction of pretrained parameters with scale. The text says a tenfold **reduction** used a multiplier of ten to the positive one-third power on both dimensions, which would increase size in this approximation. Publish actual rounded shapes. Even the training resize range starts at 256 here and 240 in [A.2](https://openreview.net/pdf?id=NLfWQfy5zp#page=14).
3. [WikiText-103, §4.3](https://openreview.net/pdf?id=NLfWQfy5zp#page=8) uses 32× compression, leaves activations in high precision after [erratic joint quantization](https://openreview.net/pdf?id=NLfWQfy5zp#page=15) and changes the quantizer above four weight bits. Its proposed baseline is 270M in prose and 247M in Table 1. [Speech Commands](https://openreview.net/pdf?id=NLfWQfy5zp#page=9) uses a 230 kB target and supports a two-bit choice for these ResNet and GRU runs. One bit lost on ResNet and the authors report dropping the poor GRU case.

## What each reviewer challenged

* [9xBC, 3](https://openreview.net/forum?id=NLfWQfy5zp&noteId=Y5tMqPMXxM) questioned hardware support for odd or intermediate precisions, latent FP32 training and optimizer memory, scale and presentation. Training cost is separate from the stated objective but demonstrably censors the lower boundary. Describe kernel availability for the target device and report training resources separately.
* [25rx, 6](https://openreview.net/forum?id=NLfWQfy5zp&noteId=Wxy9SDhQO4) used disagreement among prior bit optima to motivate treating the training recipe as a variable. Test the SiLU-to-ReLU change first at full precision, check convergence of the tiny ImageNet model, cross LSQ and plain linear quantization, fill one-bit gaps and expose the widths and parameter counts. The one-bit objection needs the qualification above. The issue is incomplete coverage.
* [tGLV, 5](https://openreview.net/forum?id=NLfWQfy5zp&noteId=h3plxeEsjh) read the compressed WikiText points as exceeding 40 perplexity against 18.7 in Appendix A.1.1, questioned runtime and the edge claim, requested the activation offset per setting and wanted the CIFAR budget and scaling comparisons repeated elsewhere. The figure estimate is the reviewer's. A matched runtime sweep would reveal whether the memory winner is useful.
* [sYmn, 1](https://openreview.net/forum?id=NLfWQfy5zp&noteId=DeASTjHDiU) reconstructed different implied budgets and read roughly 90% top-1 error for the shrunken ImageNet floating baseline. Its failure may explain an impressive relative advantage. Different budgets across tasks can be legitimate, and converting all bytes to weights ignores activations. Define a target device and a minimum viable score in advance, then show failures explicitly as infeasible cells.

The [chair](https://openreview.net/forum?id=NLfWQfy5zp&noteId=5JqoAmWNlK) cited budget ambiguity, unusable controls and missing runtime, with no rebuttal or discussion. Preserve the question and the local trade-offs. For PTQ, construct a separate comparison from pretrained models of several sizes under one calibration allowance. At each device budget, measure peak live bytes including simultaneously resident tensors, latency and quality. Show both the best feasible point and the shortfall to a minimum quality target. An optimum at the edge of an incomplete search is evidence for where to look next.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [9xBC](https://openreview.net/forum?id=NLfWQfy5zp&noteId=Y5tMqPMXxM) | 60 | mixed | Linked FP32 latent costs to the scaling rule. GPU support objections require a target platform. |
| [25rx](https://openreview.net/forum?id=NLfWQfy5zp&noteId=Wxy9SDhQO4) | 70 | substantive | Connected changes in activation and quantizer to distinct ablations. One-bit evidence is incomplete rather than wholly absent. |
| [tGLV](https://openreview.net/forum?id=NLfWQfy5zp&noteId=h3plxeEsjh) | 70 | substantive | Cross-checked compressed perplexity with the appendix and noticed missing experimental axes. Did not separate optimizer from scaling. |
| [sYmn](https://openreview.net/forum?id=NLfWQfy5zp&noteId=DeASTjHDiU) | 70 | substantive | Reconstructed budgets and identified a near-failed baseline. Treating all bytes as parameter capacity omits activation storage. |

<!-- checked pages=1-15 reviews=all discussion=all -->
