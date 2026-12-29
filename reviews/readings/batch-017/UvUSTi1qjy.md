# REAL-Q — E2E LLM Quantization via Dynamic Gradient Descent

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=UvUSTi1qjy#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=UvUSTi1qjy) · [Chair](https://openreview.net/forum?id=UvUSTi1qjy&noteId=34TRIILnyY) · [Accept](https://openreview.net/forum?id=UvUSTi1qjy&noteId=GHyEB8NzXX)

## Can gradient feedback improve a solver that already compensates rounding error?

The abstract contrasts static analytical solvers with dynamic correction. Algorithm 1 (p. 15) clarifies the hybrid. Grouped saliency-weighted GPTQ still compensates each column, and the analytical Hessian stays fixed during the sweep. After each 128-column block, Adam updates the remaining columns using fresh gradients from the partially quantized model. The surrogate blends losses at two consecutive transformer outputs and switches to true output KL at the last block. Each cached Fisher matrix retains channel pairs but averages across tokens and omits cross-token curvature (Eqs. 4–8, pp. 4–6).

The static penalty bound assumes directional drift grows at least linearly (Appendix C.2, pp. 17–18). The descent condition concerns an unpreconditioned gradient step. Neither establishes a guarantee for this Adam implementation. Table 1 (p. 7) gives lowest KL in all twelve tested settings, yet Table 6 (pp. 22–23) shows how little reasoning can survive two-bit weights. On Qwen3-4B, 1.15% mean reasoning compares with 68.44% at full precision.

## What the reviewers could isolate

All three want full, diagonal and identity Fisher weights under the same updates. [FtDY](https://openreview.net/forum?id=UvUSTi1qjy&noteId=2u1iRfGvK8) also asks for gradients without analytical compensation, KronQ, a cost breakdown and actual optimizer behavior. The [reply](https://openreview.net/forum?id=UvUSTi1qjy&noteId=CPSOGo4jA1) fixes step and sample budgets, retuning learning rates. On Qwen3-4B W3A16 full, diagonal and identity score 57.81%, 53.68% and 52.06% mean reasoning. Adding gradient updates to nearest rounding cuts scaled KL from 564 to 50.2, still above the hybrid’s 14.98. KronQ edges it on Llama W3 reasoning. Actual Adam directions have a favorable inner product with true gradients in 83–96% of sampled steps. This is weaker than observing finite-step KL decreases.

[FtDY raises the score](https://openreview.net/forum?id=UvUSTi1qjy&noteId=mRzumaTHzV) but catches a cost puzzle. How can precomputation cost 0.075 GPU-hours when MSE saves just 0.037? [Both arms precompute Fisher](https://openreview.net/forum?id=UvUSTi1qjy&noteId=m1KN5cd5i4). The difference measures applying the full quadratic form. A production MSE implementation might avoid additional work.

[BzmP](https://openreview.net/forum?id=UvUSTi1qjy&noteId=c5WrUVKoSJ) requests six missing comparisons and larger-model alignment. The [authors](https://openreview.net/forum?id=UvUSTi1qjy&noteId=FA7HO4UKMq) distinguish upstream correction from downstream sensitivity and compare directly with QEP. Mean Fisher gradient cosine on MLPs falls from 0.344 on Qwen3-0.6B to 0.134 on Qwen3-8B, still above local MSE at 0.022. This uses post-rounding W4A16 states (p. 20). [BzmP](https://openreview.net/forum?id=UvUSTi1qjy&noteId=YLLt7fDCJ2) plans a score increase.

[ZjB7](https://openreview.net/forum?id=UvUSTi1qjy&noteId=n0pQbbuZ6D) flags implausible baseline perplexities and unequal preparation. [Retuning](https://openreview.net/forum?id=UvUSTi1qjy&noteId=P4Ls9aMapZ) lifts TurboBoA’s Qwen3-32B W3 reasoning from 1.58% to 66.96%, just above REAL-Q’s 66.82%. Additional tests add rotation and activation awareness for EfficientQAT and expand YAQA’s data budget. [ZjB7](https://openreview.net/forum?id=UvUSTi1qjy&noteId=qEcoOJmnxr) retains the rating because the requested metric is missing and the recovery matters. The [final reply](https://openreview.net/forum?id=UvUSTi1qjy&noteId=xKNLrIBSuI) supplies TurboBoA perplexity 385.14 to 7.98 versus REAL-Q 7.76. The replies mention different alpha values for the recovered case. Verify the exact configuration before reproducing it.

## What acceptance settles

The [chair](https://openreview.net/forum?id=UvUSTi1qjy&noteId=34TRIILnyY) emphasizes the two controlled loss comparisons. [Acceptance](https://openreview.net/forum?id=UvUSTi1qjy&noteId=GHyEB8NzXX) leaves an important distinction intact. The primary ranking can survive correction while the original estimate of the advantage becomes unusable.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FtDY](https://openreview.net/forum?id=UvUSTi1qjy&noteId=2u1iRfGvK8) | 80 | substantive | Checks the added optimizer timing against a concrete expected saving and follows up on a discrepancy of 0.037 GPU-hours. |
| [BzmP](https://openreview.net/forum?id=UvUSTi1qjy&noteId=c5WrUVKoSJ) | 60 | substantive | Names several close competitors and considers the new comparisons. Limited evidence on how each affected the rating. |
| [ZjB7](https://openreview.net/forum?id=UvUSTi1qjy&noteId=n0pQbbuZ6D) | 80 | substantive | Flags implausible reference performance before retuning and explains how the revised gaps alter the comparison. |

<!-- checked pages=1-23 reviews=all discussion=all -->
