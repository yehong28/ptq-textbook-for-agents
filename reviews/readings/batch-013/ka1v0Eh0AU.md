# STE Is Not a Heuristic — A Variational Justification in Quantization-Aware Training

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ka1v0Eh0AU#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ka1v0Eh0AU) · [Chair](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=TncdjK7i0Y) · [Reject](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=xEQMytRbrZ)

## A local identity survives a counterexample

For fixed quantization levels, stochastic rounding assigns mass to neighboring codepoints so that their expected value equals the latent value. The expected loss bounds the discrete minimum from above (Eq. 2, p. 3). Taylor-expand the loss about the most probable hard assignment. Inside a cell away from saturation and mode changes, that expansion has exactly the straight-through estimator’s derivative with respect to the latent weight (Eqs. 5–9, pp. 4–5). The resulting design idea is to change the distribution. NUL-QAT uses an annealed Laplace distribution over all levels and optimizes nonuniform grids by block reconstruction on Qwen3 (pp. 5–7).

[8XrF](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=TRkoA33GgX) separates the identity from the guarantee with two levels, zero and one, latent 0.4 and squared error to 0.2. The hard mode is zero. The exact expectation is 0.28 and has slope +0.6. The linear surrogate equals −0.12, below even the minimum of 0.04, and has slope −0.4. Following its negative gradient increases the expectation. The [authors](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=W8ASsC2HDf) accept both limitations, distinguish preceding STE interpretations and correct the factorized softmax cost to O(NK). Streaming avoids materializing the tensor but still visits K levels. Their new two-bit comparison at 4B gives perplexities of 35.2 and 34.9 for ordinary and nonuniform STE initialization versus 28.6 for NUL-QAT. The requested fixed-grid Laplace control remains missing.

## Two nearly identical backward passes

[bWc6](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=Nm1GGYDSpv) asks for the promised grid derivative, notation fixes, activation extensions and approximation checks. The [reply](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=ExYLFTcdZ2) differentiates the expected grid value. Its direct coefficient on a moving codepoint is the soft probability. Under stochastic rounding, changes in assignment probabilities exactly cancel that direct term. Activation experiments remain open, and the authors report unsuccessful small-scale curvature corrections without numbers. The [reviewer](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=VquWzoAqAT) remains favorable.

[H71G](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=xMmCMsxM7Z) asks what actually runs. In the [implementation reply](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=mVvixKEFPU), the stop-gradient is applied to assignments **before** multiplying by the grid. The direct coefficient is therefore the hard indicator. The two derivatives differ by the indicator minus the probability, times the upstream gradient and scale. They agree for a fixed grid as far as this direct term is concerned. The cancellation argument cannot exclude learning codepoints under the implemented rule. Figure 2 (p. 4) instead stops gradients after computing weights.

[9nPV](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=1FdIbILcsT) asks for assumptions and a temperature ablation. The [authors](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=v36GEx2TN7) report sensitivity without a formal sweep. Their [other reply](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=W8ASsC2HDf) resolves the conflict on p. 14 in favor of a linear decline from 2.0 to 0.9.

## What the memory objection establishes

The [chair](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=TncdjK7i0Y) cites unresolved accounting, theory and inconsistent descriptions in the [rejection](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=xEQMytRbrZ). The [clarification](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=mVvixKEFPU) replaces the per-group grids described on pp. 7 and 9 with one grid per tensor and 0.5 bits per weight of shared-format group metadata. This removes the reviewers’ hypothesized one extra bit per weight at four levels, conditional on that implementation. Actual ternary packing and exported Qwen throughput remain unanswered. Table 4 (p. 15) reproduces Llama timings from another paper. Verify both the saved checkpoint and an autodiff trace before attributing the improvement to a particular gradient rule.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [9nPV](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=1FdIbILcsT) | 60 | substantive | Asks where the approximation holds and how the temperature affects it. Little independent analysis is visible. |
| [bWc6](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=Nm1GGYDSpv) | 60 | substantive | Pursues the missing derivative across messages. Several requests concern exposition. |
| [8XrF](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=TRkoA33GgX) | 80 | substantive | Constructs and evaluates a two-point counterexample to the jump from a local identity to an objective guarantee. |
| [H71G](https://openreview.net/forum?id=ka1v0Eh0AU&noteId=xMmCMsxM7Z) | 70 | substantive | Accounts for per-group storage and traces where the stop-gradient must act in the actual implementation. |

<!-- checked pages=1-15 reviews=all discussion=all -->
