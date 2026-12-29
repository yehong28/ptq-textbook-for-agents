# Full-Stack NVFP4 — Stable, Role-Aware 4-Bit LLM Pretraining Beyond Linear Projections

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=WVEhEexg1S#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=WVEhEexg1S) · [Chair](https://openreview.net/forum?id=WVEhEexg1S&noteId=crvHuOGWGh) · [Reject](https://openreview.net/forum?id=WVEhEexg1S&noteId=mlQwbUsSNB)

## Can two accurate measurements compose into one claim?

The authors want to extend four-bit pretraining beyond linear projections by protecting a different numerical quantity in each module. LoRA-SVD keeps a low-rank BF16 path and separates gradients by subspace. AdamW takes the square root of the second moment and removes the tile mean before Hadamard mixing. Root uses shape-specific coefficients and clipping for iterative matrix products. Attention keeps probability-sensitive products in BF16 (pp. 3–6, 13–15). Centering matters here. At a 500M checkpoint, direct second-moment reconstruction error is 0.0116, the complete recipe reaches 0.0053 and omitting the mean gives 0.0130 (pp. 4–5).

The 3B run uses 24 layers of width 3,072 and length 2,048 with simulated quantization and stochastic rounding in backward on A800s. After 64B tokens, losses are 2.286 versus 2.267 and average zero-shot accuracy differs by 0.10 percentage points (pp. 6–7, 17). Table 5 (p. 8) times four wider blocks at length 8,192 on one RTX 5090 without stochastic rounding. Combining these yields the 56.9–61.9% matched-loss time **estimate**. No training run measures that quantity.

## What the reviews disaggregate

[xh4Q](https://openreview.net/forum?id=WVEhEexg1S&noteId=UFL6lhJBSj) asks how much of the loss difference persists, whether GRASP competes and whether native execution agrees. The [reply](https://openreview.net/forum?id=WVEhEexg1S&noteId=UTCLuzJMKC) reports about 0.02 separation over the final eight billion tokens, no matched GRASP training and no full native training. The [breakdown](https://openreview.net/forum?id=WVEhEexg1S&noteId=atiRGFWD9n) distinguishes the 2.83× four-block step from the 3.23× isolated optimizer and 1.27× isolated attention speedups.

[47cs](https://openreview.net/forum?id=WVEhEexg1S&noteId=3Y1DIxdU99) questions the apparent benefit of adding quantization, the Muon comparator and low-bit optimizer alternatives. A [second seed](https://openreview.net/forum?id=WVEhEexg1S&noteId=nmirtpJwks) reverses the ordering of LoRA-SVD and Q-Attn in Table 3 (p. 6). LoRA-SVD still shrinks the projection gap from 1.57% to 0.66%. Isolated Q-Root costs 0.34% in loss relative to BF16 Root. Eight-bit Adam has a smaller gap than Q-AdamW, 0.59% versus 0.98%, with higher storage. The [four-block numerical check](https://openreview.net/forum?id=WVEhEexg1S&noteId=X7svfY3oq8) reports about 5% relative discrepancy between implementations.

[bRGv](https://openreview.net/forum?id=WVEhEexg1S&noteId=pGcjzolpNK) asks for matching settings and an incremental progression beyond Transformer Engine. The [authors](https://openreview.net/forum?id=WVEhEexg1S&noteId=r0rxXaORld) correct Appendix B’s FP32 master shards to BF16 storage with temporary FP32 factorization. Full-step baselines use Muon while quality comparisons use Root. [SVD costs](https://openreview.net/forum?id=WVEhEexg1S&noteId=TokbIrZgrD) are amortized locally, with distributed overhead unmeasured. [Separate activation views](https://openreview.net/forum?id=WVEhEexg1S&noteId=6bFACuxeHF) and incomplete backward fusion accompany an MLP slowdown of 11–17% versus Transformer Engine. The full AdamW step essentially ties that baseline in time. [bRGv](https://openreview.net/forum?id=WVEhEexg1S&noteId=NRCaIGJ1Sj) maintains rejection.

## What to keep

The [chair](https://openreview.net/forum?id=WVEhEexg1S&noteId=crvHuOGWGh) calls ablations single-seed, overlooking the [partial repeat](https://openreview.net/forum?id=WVEhEexg1S&noteId=5JHp7LeAeZ). The main concern stands. Start with a smaller model where the same native implementation can reach a prespecified loss. Match rounding, optimizer and shape to a simulator, then add one module at a time. A cheaper iterative update saves most when that optimizer occupies a large fraction of each step. Report this fraction again after sharding before projecting distributed savings.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [xh4Q](https://openreview.net/forum?id=WVEhEexg1S&noteId=UFL6lhJBSj) | 60 | substantive | Requests evidence of persistent advantage and agreement with native execution. No independent native run. |
| [bRGv](https://openreview.net/forum?id=WVEhEexg1S&noteId=pGcjzolpNK) | 70 | substantive | Requests a matched incremental progression and follows up after an inconsistency about stored master precision is corrected. |
| [47cs](https://openreview.net/forum?id=WVEhEexg1S&noteId=3Y1DIxdU99) | 70 | substantive | Questions the apparent benefit of quantization against the optimizer baseline, prompting a second seed that reverses the finding. |

<!-- checked pages=1-17 reviews=all discussion=all -->
