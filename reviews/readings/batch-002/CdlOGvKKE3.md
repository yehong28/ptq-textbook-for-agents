# RCDQ — Reference-Guided LLM Quantization with Interleaved Continuous Compensation and Discrete Decisions

Coverage | Paper: pp. 1–16, all extracted text including references | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CdlOGvKKE3](https://openreview.net/pdf?id=CdlOGvKKE3) · [Reject](https://openreview.net/forum?id=CdlOGvKKE3&noteId=GXBtXWSEHg)

## What can be precomputed

A floating-point correction can help locally and still move weights onto bad rounding boundaries. RCDQ asks which decisions should continue to see the full-precision target. [Sections 3.1–3.4, pp. 3–5](https://openreview.net/pdf?id=CdlOGvKKE3#page=3) match each projection to its native output, including the residual addition for two output projections. A partial group solve moves the weights toward that target. A search over 100 per-row scale multipliers then balances curvature-weighted perturbation cost with a directional term from the remaining target error. The selected scale feeds a single real GPTQ rollout.

[Appendix B, pp. 13–14](https://openreview.net/pdf?id=CdlOGvKKE3#page=13) makes the key distinction. When the same fixed positive-definite curvature determines both the reference gradient and the GPTQ correction, the triangular feedback update leaves that gradient unchanged on later free columns in exact arithmetic. With fixed order and coefficients one can precompute the continuous corrections within a projection. Earlier rounding still changes the weights seen by scale search. There is a reproducibility wrinkle. Equation 6 updates the statistic on the current and later groups. Algorithm 1 line 9 shows only later groups updated, yet line 13 needs the current group's post-correction gradient per Eq. 12. Log both values and check the implementation before reproducing the reported β.

[Tables 1–2, pp. 6–7](https://openreview.net/pdf?id=CdlOGvKKE3#page=6) show 14 W3 perplexity wins with dataset-specific calibration, originally one seed. [Table 4 and Figure 1, pp. 8–9](https://openreview.net/pdf?id=CdlOGvKKE3#page=8) show both stages outperforming either alone on Llama-2-7B. [Table 6, p. 15](https://openreview.net/pdf?id=CdlOGvKKE3#page=15) is an unusually useful check on the proxy. Replaying 100 choices on discarded branches gives only 27.79% exact agreement, yet median normalized regret is 2.05%. The 99th percentile reaches 92.56%. This is local regret against a grid, with tiny oracle gains excluded.

## What changed in review

- [jGQi](https://openreview.net/forum?id=CdlOGvKKE3&noteId=ZBjl1JvJdD) argued that reference compensation and interleaved search already exist and asked for constituent ablations and coefficient sweeps. [The answer](https://openreview.net/forum?id=CdlOGvKKE3&noteId=2I3V055WMv) compares a matched whole-layer solve, a pre-residual target and simpler scoring. For Llama-3-8B W2 C4, perplexity is 33.79 with the whole-layer solve, 91.17 with the pre-residual target and 29.23 with both proposed choices. The cleaner isolation of direction is β set to zero, retaining curvature. On Llama-2-7B W2 the default 0.05 gives 18.85 versus 21.27 at zero and 23.06 at one. A better fit to the exact frozen objective can be a worse policy.
- [46Sr](https://openreview.net/forum?id=CdlOGvKKE3&noteId=CcvoiLrYxC) questioned transfer to bigger and different models, generation, baseline coverage and variance. [The response](https://openreview.net/forum?id=CdlOGvKKE3&noteId=AORMlCzwpe) adds a 70B perplexity result, Qwen and DeepSeek, OmniQuant, GSM8K and HumanEval, plus five paired calibration seeds on two models. Llama-3-8B C4 perplexity has SD 0.0314 while GSM8K has SD 2.20 points. [The reviewer](https://openreview.net/forum?id=CdlOGvKKE3&noteId=IyVwhsZ2IL) accepted several additions but maintained the score over 70B scope and weight-only comparisons. [The final defense](https://openreview.net/forum?id=CdlOGvKKE3&noteId=vbh3sqOETD) cites AWQ with activations quantized, which leaves the requested weight-only comparison open. LeanQuant, SchurQuant and explicit long-context evaluation remain uncovered.
- [AAz2](https://openreview.net/forum?id=CdlOGvKKE3&noteId=ZGIpIYi4Nw) valued the invariance proof but queried heuristic ranges, memory, routing mismatch, stronger W2 methods, activation precision and reasoning. [The response](https://openreview.net/forum?id=CdlOGvKKE3&noteId=QCKeDfRoAq) reports 25.85 GiB allocated GPU peak during 70B quantization with 254.03 GiB host RSS, hybrid recurrence, aggregate token-aligned MoE targets with GPTQ on expert gate/up, rotated KronQ comparisons, W4A4 and MATH-500. Direct QuIP# and W2A4 remain open. [AAz2](https://openreview.net/forum?id=CdlOGvKKE3&noteId=Xry4EmfQWX) accepted the W4A4 addition but retained routing and tuning concerns.

## The decision rule to test

The [chair](https://openreview.net/forum?id=CdlOGvKKE3&noteId=IfBBHye6ZN) emphasized a concrete reversal. [Extending the upper scale endpoint](https://openreview.net/forum?id=CdlOGvKKE3&noteId=QCKeDfRoAq) from 1.20 to 1.40 improves W2 WikiText-2 perplexity from 13.29 to 12.99 on Llama-2-7B and worsens Mistral-Nemo from 14.25 to 18.68. More options can worsen the executed objective when selection uses a proxy. Freeze one grid before seeing a new family, compare it with a prespecified adaptive rule at equal candidate cost, and measure regret against a withheld grid sweep. These results show sensitivity to expansion. They leave open whether a fixed 1.20 endpoint transfers adequately.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [46Sr](https://openreview.net/forum?id=CdlOGvKKE3&noteId=CcvoiLrYxC) | 70 | substantive | Distinguishes improved transfer evidence from still missing weight-only comparisons after the authors add larger models. |
| [jGQi](https://openreview.net/forum?id=CdlOGvKKE3&noteId=ZBjl1JvJdD) | 60 | substantive | Traces two ingredients to prior methods and seeks incremental ablations and a coefficient sweep. Little evidence of later reassessment. |
| [AAz2](https://openreview.net/forum?id=CdlOGvKKE3&noteId=ZGIpIYi4Nw) | 60 | substantive | Separates the invariance result from heuristic ranges and routing behavior. The score acknowledgment gives few additional clues. |

<!-- checked pages=1-16 reviews=all discussion=all -->
