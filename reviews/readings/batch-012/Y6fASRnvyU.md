# RADeMuon — Provable Resource-Aware Quantized Decentralized Muon via Finite-Step Newton--Schulz Orthogonalization

Coverage | Paper: pp. 1–33, all extracted text including references and appendices. Some multiline equations are interleaved in extraction | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Y6fASRnvyU](https://openreview.net/pdf?id=Y6fASRnvyU) · [Reject](https://openreview.net/forum?id=Y6fASRnvyU&noteId=YvmgFg1lZU)

## Ask whether the guarantee covers a single experimental configuration

The proposed system accepts three precision settings from outside for each client and round [§3, pp. 3–5](https://openreview.net/pdf?id=Y6fASRnvyU#page=3). It stochastically rounds parameters, gradients and momentum in blocks, applies a finite Newton–Schulz polynomial to quantized momentum, and sends the stored parameter codes and scales directly to neighbors. Each client keeps its own momentum across rounds. [Appendix A, p. 13](https://openreview.net/pdf?id=Y6fASRnvyU#page=13) constructs auxiliary momentum sequences to separate stochasticity, gradient quantization, forward parameter error and stored momentum error. Handling all of these before nonlinear orthogonalization is an interesting target.

The problem is the descent margin Δ in [Eq. S.57, p. 30](https://openreview.net/pdf?id=Y6fASRnvyU#page=30). Give the theorem every advantage by eliminating quantization error and making the polar approximation exact. The best possible margin is then

**Δ ≤ 1 − 2√r β / [K(1−β)]**, with r the smaller matrix dimension.

[Appendix B, pp. 32–33](https://openreview.net/pdf?id=Y6fASRnvyU#page=32) uses β = 0.95. For the 30 local pretraining steps the upper bound is already negative at r = 1. For the 50 image steps it is negative from r = 2 onward. The actual propagation factors in [Eq. S.53](https://openreview.net/pdf?id=Y6fASRnvyU#page=29) can only worsen this test. Furthermore, the corollary's β tends to one at fixed dimensions, clients and local steps as the number of rounds increases [Eqs. S.60–62](https://openreview.net/pdf?id=Y6fASRnvyU#page=31). Thus positivity eventually fails in that limit. Even when positive, the theorem includes stochastic, heterogeneity and parameter-error terms. [Remark 2, p. 7](https://openreview.net/pdf?id=Y6fASRnvyU#page=7) explicitly qualifies the leading fourth-root term. This is an applicability failure of the certificate. It does not show the update diverges.

## What the reviewers wanted to see

- [YXth](https://openreview.net/forum?id=Y6fASRnvyU&noteId=8e7sjOg6Te) distinguished generic momentum and decentralized error propagation from the specifically nonlinear transformation here. The reviewer wanted a precise difference from Adriana, treatment of related distributed Muon and error-feedback work, a positive-margin regime, vanishing residuals, clearer tables and elapsed time. The design accepts a schedule. Evidence about how to choose one is missing.
- [yoRP](https://openreview.net/forum?id=Y6fASRnvyU&noteId=gXqSyYBY0g) identified the feasibility arithmetic above and asked about near-singular momentum. [Lemma 3, p. 6](https://openreview.net/pdf?id=Y6fASRnvyU#page=6) needs a uniformly controlled starting orthogonality residual. A small nonzero singular value makes that residual close to one. The appendix lists five iterations, leaving the implemented polynomial and degree unclear. Compare fixed eight-bit RADeMuon and locally low-precision De-EF21-Muon on heterogeneous clients with changing topology and repeated seeds.
- [cPQA](https://openreview.net/forum?id=Y6fASRnvyU&noteId=zMyo6D8jSA) valued finite iteration analysis and a complete pretraining budget but emphasized the single server and the untested costs on real links. Why start at 32 bits if fixed low precision works? Why should the findings apply to all-reduce? Why does the Muon lead disappear in fine-tuning? [Table 4](https://openreview.net/pdf?id=Y6fASRnvyU#page=33) confirms 79.73 on GLUE versus 80.17 for DPSGD. That qualifies yoRP’s broad characterization of an advantage across tasks. Neither the reviewers’ proposed controls nor explanations followed. The [chair](https://openreview.net/forum?id=Y6fASRnvyU&noteId=M0jIe0XOBl) reports no rebuttal.

## Separate arithmetic savings from a learned result

One sixth at 32, one sixth at 16 and two thirds at eight bits gives 13⅓ bits on average. This alone predicts a 58.33% nominal reduction. [Tables 2–3](https://openreview.net/pdf?id=Y6fASRnvyU#page=8) show 17.92 versus 43 MB local cost on TinyImageNet and 24.51 versus 24.57 nanoGPT perplexity against full-precision De-EF21-Muon. Its communication-only eight-bit alternative uses 124.16 versus 204.38 MB on TinyImageNet while keeping the larger local state. Reconcile the absolute totals too. The reported 494.47 MB for all clients over 300 rounds is only about 11.5 times the listed 43 MB local figure. The accounting needs an explicit denominator and per-edge payload ledger. Evaluate schedule order at equal cumulative bits and measure time to target quality on a constrained link.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [YXth](https://openreview.net/forum?id=Y6fASRnvyU&noteId=8e7sjOg6Te) | 60 | substantive | Separates standard momentum effects from the nonlinear transform and asks for the part specific to the method. Limited evidence of testing. |
| [yoRP](https://openreview.net/forum?id=Y6fASRnvyU&noteId=gXqSyYBY0g) | 70 | substantive | Checks the feasibility arithmetic and asks whether the initial condition is controlled near singular momentum. |
| [cPQA](https://openreview.net/forum?id=Y6fASRnvyU&noteId=zMyo6D8jSA) | 60 | substantive | Distinguishes a complete training run from validation on real network links. No independent network measurement. |

<!-- checked pages=1-33 reviews=all discussion=all -->
