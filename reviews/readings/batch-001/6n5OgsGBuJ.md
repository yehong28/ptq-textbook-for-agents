# INT8-RL — Training–Inference Co-Optimization for Quantized Rollouts on Ascend

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. No archived author replies or reviewer follow-ups

[Manuscript](https://openreview.net/pdf?id=6n5OgsGBuJ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6n5OgsGBuJ) · [Chair](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=x4zUJiPdj8) · [Reject](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=FM9PvFv3Jw)

## The price of matching a moving policy

An RL system can pay twice for a cheap rollout. Training must mimic its numerical behavior, and each policy refresh must distribute new quantized weights. INT8-RL learns channel smoothing and weight steps while training with fake quantization. A deterministic threshold makes rounding reproducible for identical scalar inputs. Sensitive projections stay in floating point on openPangu-7B, while Qwen3-30B MoE retains attention in higher precision (§§3.1–3.4, pp. 2–5). Reproducible rounding has a different guarantee from unbiased independent stochastic rounding. Two different backends can still produce different inputs to the rounding function.

On the openPangu DAPO subset, reward climbs from 0.252 to 0.280 with fallback, to 0.299 with additional smoothing and to 0.305 after adding rounding. BF16 reaches 0.309. Over those last two improvements Pearson correlation falls from 0.9909 to 0.9825 (Table 1 and Figure 6, pp. 6–7). The paper establishes useful reward recovery on this reported training configuration. The mechanism linking that recovery to policy agreement is open.

## Three questions with different units

- **How small is small?** [i3Xk](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=pUY2oclwq5) compared a discrepancy to the size of two claims. The openPangu GSM8K rounding-only reward is 0.543 in Table 1 and 0.550 in Table A2. That 0.007 equals both the estimated gain from learning weight scales and the combined method’s advantage over BF16. Appendix A (pp. 11–12) preserves the disagreement without establishing run identity. This flags a resolution problem for the small claims. It supplies no variance estimate and does not erase the larger within-table gains. The reviewer also requested cost per component and a clearer advance over platform adaptation.
- **Which distribution is closer?** [qXuH](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=aYE2ItSfV0) proposed measuring token KL, log-probability bias and extreme importance weights under nearest, independent stochastic, synchronized stochastic and hash rounding. A strong QAT comparator needs the same high-precision fallback. Otherwise it may simply be solving a harder precision problem.
- **What was trained?** [4K6V](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=di0ODe5OKA) requested neither scale mechanism, each alone and both together under identical conditions. Table A1 changes both dataset and training precision between the two scale studies. Definitions of reward and the quantities entering Pearson, split details and uncertainty remain too coarse for replication.

## Compare the same system at the same quality

All three reviewers questioned complete training cost. Per-token decode improves from 26.4 to 21.2 ms. The 18.7% step-time saving at 10K response length disables training-side fake quantization (Figure 9, p. 8). Quality tests instead use 512 or 1,024 token limits (p. 5). Time to a prespecified reward should include training, generation, refresh and synchronization with all components active. The [chair](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=x4zUJiPdj8) records no rebuttal or revision. The rejection leaves rollout speed and task reward as separate results with no evidence that the combined system saves training time.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [i3Xk](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=pUY2oclwq5) | 70 | substantive | Compares a cross-table reward mismatch with the size of two claimed gains. A consequential numerical check. |
| [qXuH](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=aYE2ItSfV0) | 70 | substantive | Designs a four-way rounding comparison with separate token and importance-weight diagnostics. No independent run visible. |
| [4K6V](https://openreview.net/forum?id=6n5OgsGBuJ&noteId=di0ODe5OKA) | 70 | substantive | Identifies changing datasets and precisions and proposes a factorial control for the two scales. |

<!-- checked pages=1-12 reviews=all discussion=all -->
