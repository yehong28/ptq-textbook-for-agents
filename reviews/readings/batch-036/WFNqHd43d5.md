# Exactness, Criticality, and Memory in Mean-Field Sampling
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=WFNqHd43d5) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=WFNqHd43d5&noteId=AwtJHfKvW0)

## A four-spin example makes the resource visible

Imagine generating four signs in order under a homogeneous nonzero interaction. After emitting one sign there are two possible sums. After two, the possibilities are −2, 0 and 2. When producing the third sign the generator can jointly sample the final sign, remember just that sign and emit it next. The successive state counts including the endpoints are 1, 2, 3, 2, 1. No need to keep the prefix sum after the switch. This is the small illustration [YaSi](https://openreview.net/forum?id=WFNqHd43d5&noteId=bGYieA7aVB) requests, constructed from [Definition 1 and Theorem 2](https://openreview.net/pdf?id=WFNqHd43d5#page=2). The clock and transition tables are free, emitted signs cannot be read back, and persistent randomness counts. Peak width three costs two label bits. Computing transition probabilities might cost far more.

[Appendix A](https://openreview.net/pdf?id=WFNqHd43d5#page=9) separates the lower bound from its realization. At each cut the output probability matrix factors through the hidden state, bounding its rank. For this rank-one interaction, after stripping positive row and column factors, distinct weighted sums index an exponential matrix of full smaller-side rank. The proof by counting zeros of exponential sums is algebraic. The harder compatibility question is whether one stochastic machine can attain all cut minima. Prefix support grows while suffix support shrinks. At their crossing, sampling the remaining sum allows the prefix to be discarded because the quadratic term is then constant among completions. This explains how the same machine attains every bound.

## Which distinctions survive an error allowance?

[Theorem 3](https://openreview.net/pdf?id=WFNqHd43d5#page=3) treats the homogeneous zero-field model, fixed positive coupling and fixed total-variation tolerance through 1/8. For even n at criticality the halves' sums differ on a square-root scale yet spread over an n to the three-quarters scale. [Appendix B](https://openreview.net/pdf?id=WFNqHd43d5#page=11) bins both with a common offset. Many bins have to agree across the cut, and no one bin holds much probability. The near-diagonal mixture inequality therefore forces order n to the one-quarter states even for nonsymmetric approximations. [Appendix C](https://openreview.net/pdf?id=WFNqHd43d5#page=13) quantizes an auxiliary field to match that order. Away from criticality one or two intervals of bounded total length suffice at fixed coupling. Constants can deteriorate near the critical point. Width and bits differ by a logarithm.

[Theorem 5](https://openreview.net/pdf?id=WFNqHd43d5#page=5) and [Appendix D](https://openreview.net/pdf?id=WFNqHd43d5#page=15) use tiny distinct fractional weight perturbations to separate exact and approximate complexity. For ten spins the [enumeration](https://openreview.net/pdf?id=WFNqHd43d5#page=6) jumps from six to 32 exact states while the smallest tested perturbation changes the law by roughly 0.00000381 in total variation. This uses increasingly precise inputs. The dyadic precision bound on page 16 limits the effect at fixed resolution. The [finite diagnostics](https://openreview.net/pdf?id=WFNqHd43d5#page=18) select among eight meshes. They provide feasible constructions and loose lower witnesses, with no claim of numerical optimality.

## What the rejection establishes

- [7pQ6](https://openreview.net/forum?id=WFNqHd43d5&noteId=s9WFaFqbH9) grants potential novelty to fixed-error critical scaling, identifies hidden Markov realization, computational mechanics, predictive-state and approximate-prediction literatures, and asks for links to learned recurrent models. Classical rank bounds are indeed distinct from a compatible stochastic construction. Prior critical mutual information results are acknowledged on page 2. The report leaves priority of the fixed-error result open.
- [YaSi](https://openreview.net/forum?id=WFNqHd43d5&noteId=bGYieA7aVB) reconstructs the problem in accessible terms and asks what solving this special case teaches. The near-equal laws with sharply different exact state requirements supply a clear answer. A low presentation score and a proof defect require different evidence. No specific failed inference is identified.
- [YcFD](https://openreview.net/forum?id=WFNqHd43d5&noteId=ERN1i4kEu7) finds the theory plausible but the venue link weak. The claim that almost no learning literature appears overlooks the recurrent language-model citation on [page 8](https://openreview.net/pdf?id=WFNqHd43d5#page=8). The missing practical connection to learned generators is a fairer criticism.

Both 7pQ6 and YaSi raise concerns about manuscript AI use. [The authors' statement](https://openreview.net/pdf?id=WFNqHd43d5#page=8) discloses assistance spanning conception, proofs, code, interpretation and writing, without claiming independent human verification. These are concerns about the paper. No rebuttal is archived. The [chair](https://openreview.net/forum?id=WFNqHd43d5&noteId=7stZZSqzfO) cites exposition and motivation.

For PTQ the defensible transfer is to compare exact state distinctions against distinguishability of future output distributions under an explicit tolerance. A large number of exact cache values alone establishes neither the bits required at a useful error level nor the cost of a real decoder.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [7pQ6](https://openreview.net/forum?id=WFNqHd43d5&noteId=s9WFaFqbH9) | 70 | substantive | Maps the formulation to established realization and prediction literatures while isolating a potentially novel converse. Priority is left unresolved. |
| [YaSi](https://openreview.net/forum?id=WFNqHd43d5&noteId=bGYieA7aVB) | 60 | mixed | Reconstructs the generator and asks for a small-alphabet walkthrough. The strong soundness objection lacks a specific mathematical error. |
| [YcFD](https://openreview.net/forum?id=WFNqHd43d5&noteId=ERN1i4kEu7) | 50 | superficial | Raises audience relevance but uses a citation count and overlooks a relevant recurrent-model reference. |

<!-- checked pages=1-19 reviews=all discussion=all -->
