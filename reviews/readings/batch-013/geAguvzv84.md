# SQGen — Structured Quantum Image Generation with Latent-Modulated Quantized Tensor Trains

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. The chair describes rebuttal results absent from the archived notes

[Manuscript](https://openreview.net/pdf?id=geAguvzv84#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=geAguvzv84) · [Chair](https://openreview.net/forum?id=geAguvzv84&noteId=1MnmlZS3iY) · [Reject](https://openreview.net/forum?id=geAguvzv84&noteId=zFB6qkOQ1H)

## Which distribution was evaluated?

This is a useful retrieval false positive. Quantized tensor trains here organize binary coordinate indices at successive image scales. The paper concerns quantum image generation, outside low-bit post-training quantization. Its evaluation problem transfers well. A measurement samples a pixel address from a normalized image intensity distribution. Many measurements estimate the image. A separate latent draw changes the image being estimated. Variation in the first experiment and variety in the second have different meanings.

SQGen shares ancilla qubits across spatial scales and modulates rotation angles with fixed integer frequencies of a latent on a torus. During classical training an encoder maps each image to a latent, a reconstruction loss rewards matching its normalized pixel distribution, and a separate penalty encourages the encoded population to resemble the deployment prior. The encoder is discarded at deployment (Eqs. 4–10, pp. 4–5 and Algorithm 1, p. 14).

The MNIST reconstruction comparison favors SQGen among four circuit configurations, with KL 0.828 versus 0.876 for the vanilla Born machine. A fixed class average scores 0.753. Fashion-MNIST’s class average wins both reconstruction metrics (Table 5, p. 15). Under deployment sampling the static bond-only model scores best on nearest-neighbor KL, 0.419, with zero diversity. SQGen has 1.689 and diversity 0.525 (Table 7, p. 16). Matching one real item twice scores as well as matching two different ones under a one-way nearest-neighbor metric.

## Why the reviewers asked for different controls

[xGFh](https://openreview.net/forum?id=geAguvzv84&noteId=FPyq9UzIZG) values the interpretable synthetic targets, asks what is inherited from TNQE, and requests newer generators, a classical tensor train with modulation and a resource-matched generic circuit. Appendix C already concedes the angle fusion preserves the same function class. Its direct advantage is a smaller rotation count. The cost of repeated readout as resolution grows remains a separate question.

[ouYH](https://openreview.net/forum?id=geAguvzv84&noteId=iYMAAfgq8c) considers the architecture promising but challenges the depiction of Huang’s earlier generator as requiring a classical decoder. They ask why the components help together and insist the hardware comparison retain the simulation baselines. A depth-intensive amplitude preparation baseline alone makes it difficult to attribute hardware fidelity to the multiscale design.

[XUFG](https://openreview.net/forum?id=geAguvzv84&noteId=FnZ2blyww1) asks for prior coverage, independent seeds, numerical hardware results and post-compilation resources. The Fashion-MNIST KL advantage over vanilla is 0.005 and the spread is across classes. They also identify a gap between the classical rank-one factorization in Eq. 6 and the actual circuit. Appendix B includes direct connections between neighboring scales, another channel for dependence.

The [chair](https://openreview.net/forum?id=geAguvzv84&noteId=1MnmlZS3iY) reports new coverage metrics, three seeds, explicit rank bounds, matched baselines and an estimated 30,000 measurements for a 32×32 image at L1 error 0.1. These additions are available only through that summary here. All three recommendations reportedly remained negative before [rejection](https://openreview.net/forum?id=geAguvzv84&noteId=zFB6qkOQ1H).

## What survives

A strong evaluation switches off the training-only helper before measuring the headline outcome. Include a degenerate predictor that can score well for the wrong reason, then a metric that exposes its failure. For cache compression, the analogous distinction is between replay at queries taken from the dense model and generation under the compressed model’s own history.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [xGFh](https://openreview.net/forum?id=geAguvzv84&noteId=FPyq9UzIZG) | 60 | substantive | Separates prior ingredients from the architecture and requests a classical alternative with matched structure. |
| [ouYH](https://openreview.net/forum?id=geAguvzv84&noteId=iYMAAfgq8c) | 70 | substantive | Checks a specific claim about the decoder in an earlier generator and asks what assumption makes it necessary. |
| [XUFG](https://openreview.net/forum?id=geAguvzv84&noteId=FnZ2blyww1) | 60 | substantive | Asks for independent seeds and post-compilation evidence before interpreting the numerical hardware comparison. |

<!-- checked pages=1-17 reviews=all discussion=all -->
