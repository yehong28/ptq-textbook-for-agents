# Learned Straight-Through Estimators for Binarized Neural Networks

Coverage | Paper: pp. 1–25, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · llXLPsZe3K](https://openreview.net/pdf?id=llXLPsZe3K) · [Reject](https://openreview.net/forum?id=llXLPsZe3K&noteId=xSZovqkz6r)

## What exactly learned?

For a binary network trained with surrogate gradients, a backward-only parameter cannot affect the current forward loss. LSTE gives each weight and activation quantizer a scalar controlling the height and width of a triangular coefficient. [Equation 6, p. 4](https://openreview.net/pdf?id=llXLPsZe3K#page=4) sets peak 2θ and half-width 1/θ. Fixing the triangle's area does not equalize gradient magnitude under changing, nonuniform latent distributions. [Algorithm 1, p. 6](https://openreview.net/pdf?id=llXLPsZe3K#page=6) differentiates the next batch loss through a retained weight update, then computes a fresh weight gradient. [Appendix D.5–D.8, pp. 22–25](https://openreview.net/pdf?id=llXLPsZe3K#page=22) explains the one-step bias and the need to retain upstream weights to train activation parameters. The backward computation disappears at inference.

[Table 4, p. 9](https://openreview.net/pdf?id=llXLPsZe3K#page=9) is the strongest direct evidence for learning. On ReActNet ResNet-18 the fixed triangular rule scores 61.6%, learning either parameter type scores 62.1%, and learning both scores 62.4%. [Appendix B and Tables 5–7, pp. 16–18](https://openreview.net/pdf?id=llXLPsZe3K#page=16) distinguish the separately tuned ImageNet single-type settings from CIFAR-10's matched active learning rates. The comparison with θ = 1 leaves three possibilities alive. A different constant could suffice, different layers could need different constants, or online adaptation could matter.

## Where the reviews agree and where the manuscript decides

* [sNDH](https://openreview.net/forum?id=llXLPsZe3K&noteId=7DaLvEoEB6) valued zero inference overhead and the apparent preference of different modalities for different estimator shapes. They asked about SiBNN, the meaning of the peak, the clipped-looking distributions, notation and the paths shown in Figure 2. The peak bounds a multiplier, not the magnitude of an incoming gradient. The reviewer proposed testing a current-batch surrogate with a path to the shape parameter. That would change the computational graph. [Lemma 3, p. 21](https://openreview.net/pdf?id=llXLPsZe3K#page=21) explains why the existing graph supplies no direct gradient. It leaves open whether the extra time and memory buy accuracy against an alternative graph.
* [YWrG](https://openreview.net/forum?id=llXLPsZe3K&noteId=okpfiwshRh) endorsed the derivations and pressed the decisive comparison. Restart from the final learned per-quantizer values, then from their means by type. [Figure 4, p. 13](https://openreview.net/pdf?id=llXLPsZe3K#page=13) shows example weight parameters ending at 2.8–5.4 and activations at 1.6–2.1. The default of one is a weak test of the need for continued adaptation. The reviewer also requested equal compute, peak memory, repeated seeds and positioning against learned spiking surrogates and binary update rules outside STE training. A single-model binomial standard error gives context for effect size. A paired prediction comparison and independent training runs would address different uncertainties.
* [Ysmo](https://openreview.net/forum?id=llXLPsZe3K&noteId=NBhN9JZme7) liked the exposition and proofs but wanted intermediate Transformer benchmarks, repeats and greater precision for suspiciously regular margins. [Tables 1–2, pp. 8–9](https://openreview.net/pdf?id=llXLPsZe3K#page=8) contain several 0.2-point improvements, also 0.1 and 0.4. The pattern merits reporting unrounded numbers and run variability. It is insufficient evidence for a data problem. Llama is already a Transformer. The deeper gap is which intervention it tested.

## A distinction worth preserving

[Appendix A.3–A.6, pp. 14–16](https://openreview.net/pdf?id=llXLPsZe3K#page=14) tests several initializations for vision. On a single 30M language model the mixture starts almost entirely triangular, stays near that value for most weights, and crosses halfway for about half the activations. [Appendix C.3, p. 19](https://openreview.net/pdf?id=llXLPsZe3K#page=19) explicitly fixes both shape parameters at one for Table 3 and uses a preset support multiplier of 1.5 for weights and clipping threshold 1.3 for activations. The 30M and 50M controls are reruns. Larger baseline losses come from a published curve whose evaluation split needs confirmation given the caveat on p. 18.

The [chair](https://openreview.net/forum?id=llXLPsZe3K&noteId=ueNWb3WReT) found no rebuttal and distinguished the useful fixed recipe from evidence of continuous learning. For PTQ, learn settings on one calibration draw and replay them on fresh draws, with a type-mean and a per-layer control. Charge discovery cost once for a reusable recipe and every time for online adaptation. A successful replay changes what deserves credit even if the original performance stands.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sNDH](https://openreview.net/forum?id=llXLPsZe3K&noteId=7DaLvEoEB6) | 60 | substantive | Connects the learned peak shape to a specific predecessor. The mechanism remains conjectural. |
| [YWrG](https://openreview.net/forum?id=llXLPsZe3K&noteId=okpfiwshRh) | 70 | substantive | Specifies two restarts that separate final values, parameter sharing and the learning path. |
| [Ysmo](https://openreview.net/forum?id=llXLPsZe3K&noteId=NBhN9JZme7) | 60 | substantive | Flags unusually regular differences and requests more digits and repeats. Regularity alone has several explanations. |

<!-- checked pages=1-25 reviews=all discussion=all -->
