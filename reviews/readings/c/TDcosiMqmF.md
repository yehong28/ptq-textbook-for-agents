# How Much do Language Models Regurgitate under Post-Training Quantization?
Coverage | Paper: extracted text pp. 1–37 of 37, including appendices and captions. Plot images and supplementary code excluded | Reviews: 5/5 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=TDcosiMqmF) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=TDcosiMqmF&noteId=gVpfjuVAaW)

## The cohort defines the finding

The authors want to understand when training text can still be reproduced after PTQ. [§§3.3–4.1, pp. 3–5](https://openreview.net/pdf?id=TDcosiMqmF#page=3) make an unusually strong control choice. They start from 338,440 strings whose final 32 tokens **all six** FP32 Pythia models from 70M to 6.9B greedily reproduce from 32 tokens of context. Everyone starts at 100%. This gives a controlled test of the survival of existing exact matches on the same strings. The denominator excludes every example on which a model could gain a new exact match. At INT2 almost all matches disappear, alongside a downstream accuracy decline. Among reduced-precision models the larger ones retain more. Neither observation identifies how often ordinary training examples are revealed.

There is a second selection step. [§4.3 and Appendix F, p. 25](https://openreview.net/pdf?id=TDcosiMqmF#page=25) intersect over all four splits from 8/56 to 32/32, leaving 105,456 strings. Increasing the context also shortens the target. For the same 64-token string and deterministic causal decoding, surviving the entire 56-token target **implies** surviving its last 32 tokens given the correct longer prefix. The model has already generated that prefix itself. With identical positional handling, the success sets are nested even if extra context has no independent benefit. A controlled study should hold the target and its length fixed and vary how much earlier context the model sees.

## What the measurement proves

[Proposition 1 and Appendix B, pp. 14–16](https://openreview.net/pdf?id=TDcosiMqmF#page=14) justify one parallel teacher-forced pass. If FP32 already reproduces the target, zero top-token disagreements exactly characterizes greedy preservation. At the first disagreement the two histories still match. Later teacher-forced errors need no longer describe free-running generation. Mean token flip rate alone cannot determine the share of strings with zero flips. In an illustrative pair of 32-token strings, two flips concentrated on one leave one exact match, while one per string leaves none. [Theorem 1 and Appendices C–D, pp. 16–20](https://openreview.net/pdf?id=TDcosiMqmF#page=16) bound expected flips by margin probabilities under symmetric uniform rounding and local Lipschitz continuity. Reducing precision loosens the bound. The observed rate need not follow it.

## Five reviews, no archived author reply

- [sjGk](https://openreview.net/forum?id=TDcosiMqmF&noteId=5owcFDhT2a) liked the cheap diagnostic but questioned whether common training volume confounds size with relative training and whether this transfers to OLMo. The concrete control is two mixed-precision allocations at one budget, fitting layer costs once on memorized-sequence negative log likelihood and once on ordinary language modeling. Unequal attention and MLP parameter counts also matter.
- [u3PC](https://openreview.net/forum?id=TDcosiMqmF&noteId=SeAVt9mhny) valued the systematic comparison and the held-out model fit, then asked for bound tightness by quantizer and precision, parameter- and error-matched module comparisons and external validation. The reviewer judged the top-token equivalence straightforward. [Tables 1–2 and Fig. 14, pp. 26–28](https://openreview.net/pdf?id=TDcosiMqmF#page=26) justify the split assessment. Validation MAE is 2.201 points on held-out 6.9B, yet 20–25 when INT3 or INT4 is withheld. Those two precisions identify the transition between saturated tails.
- [uf8r](https://openreview.net/forum?id=TDcosiMqmF&noteId=2fa08HqKxn) pressed on newly reproducible examples, partial matches, random versus model-specific cohorts, fixed suffixes and the missing-bit failure. These directly limit the population and context interpretations.
- [tBSt](https://openreview.net/forum?id=TDcosiMqmF&noteId=a6ei5WliCb) wanted a comparison against pruning and prior unlearning results, a distinction between general numerical sensitivity and reproduction-specific effects, tests on key spans, and better first-use attribution. [§6, pp. 8–9](https://openreview.net/pdf?id=TDcosiMqmF#page=8) tests modules and layer thirds with HQQ only up to 1.4B. [Appendix E.1, p. 20](https://openreview.net/pdf?id=TDcosiMqmF#page=20) compares three methods across INT8/4 through 2.8B on overall outcomes. Its wider scope cannot establish the module result.
- [763D](https://openreview.net/forum?id=TDcosiMqmF&noteId=b4McD4guuG) endorsed the exact greedy equivalence and requested partial-match or sampled evaluations, matching margins or relative noise across sizes, uncertainty and matched parameter counts, the missing larger-model ablations and sensitivity to calibration, group size and quantizer. The unestimated Lipschitz constant, mismatch to practical methods and six-parameter fit with c₂ at 10 warrant separate checks. [Appendix J, p. 29](https://openreview.net/pdf?id=TDcosiMqmF#page=29) acknowledges small gaps near the extremes.

The [chair](https://openreview.net/forum?id=TDcosiMqmF&noteId=h9aZIbVaTi) centered rejection on the selected cohort and omitted partial leakage. The paper itself describes an empirical study, with privacy as motivation. Retain the conditional result and remove any inference of erasure or privacy protection.

## A decisive extension

For a benign controlled corpus, report all four before/after exact-match cells, plus partial-span overlap and uncertainty. Measure gains and losses separately. Fit sjGk’s paired allocations on disjoint calibration sets, cross-evaluate both allocations on both held-out outcomes, and compare within baseline margin bins at matched ordinary-language loss. If allocation differences fail to transfer into selective held-out effects, general robustness remains sufficient to explain the apparent localization.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sjGk](https://openreview.net/forum?id=TDcosiMqmF&noteId=5owcFDhT2a) | 70 | substantive | Identifies a confound between scale and relative training at equal tokens and proposes a separate model family to test it. |
| [u3PC](https://openreview.net/forum?id=TDcosiMqmF&noteId=SeAVt9mhny) | 60 | substantive | Asks for tightness conditional on quantizer and precision and distinguishes matched parameters from matched error. |
| [uf8r](https://openreview.net/forum?id=TDcosiMqmF&noteId=2fa08HqKxn) | 70 | substantive | Considers newly recovered examples as well as lost ones and distinguishes a random population from one selected by each model. |
| [tBSt](https://openreview.net/forum?id=TDcosiMqmF&noteId=a6ei5WliCb) | 60 | substantive | Questions whether the result measures numerical sensitivity generally or something specific to reconstruction of training examples. |
| [763D](https://openreview.net/forum?id=TDcosiMqmF&noteId=b4McD4guuG) | 70 | substantive | Accepts the greedy derivation while asking for matched margins and noise across sizes plus tests under alternative decoding. |

<!-- checked pages=1-37 reviews=all discussion=all -->
