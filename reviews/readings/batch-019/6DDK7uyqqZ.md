# SteerQuant — Steering Quantization Error with Action-Guided Scaling in World–Action Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 20 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=6DDK7uyqqZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6DDK7uyqqZ) · [Chair](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=S4l17yNVBp) · [Accept](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=qrXWOUeByd)

## How much does a small reduction in action error buy?

A robot uses a single weight matrix for several token streams during denoising. Table 5, p. 14 injects matched relative errors within each block. Video errors matter more than action errors at Block 14 and less at Block 24. The intervention also doubles the error level across blocks, so run both levels at both depths before attributing the reversal solely to depth. Equations 5–9 use random projections of the final action derivative applied to each original quantization residual. These priorities guide shared channel scaling and then stream-specific activation ranges. The map stays fixed even as the residuals change. Appendix B distinguishes estimating each squared linear response from predicting the joint effect.

[dRvo](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=fTD5ULXvQ9) questions a saturated benchmark, implementation effects, reversed bit-width ordering and whether routing alone suffices. In [the 600-rollout ablation](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=A0sICfmXUB), the small action RMSE drop in Table 3 from 0.1224 to 0.1189 accompanies a [19.17-point success gain](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=Ul0Xxhvo6l). Request results split by precision and task before using the pooled change to price small RMSE differences. [RoboCasa](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=1LB5Q1CfHX) offers headroom. On 24 tasks with Cosmos-Policy the strongest rival trails by 5.55 points at W4A4. [Extra fusion](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=bbvZ90Bsc2) cuts QuaRot from 287 to 189 ms. [The reviewer](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=5igEhGjMcK) wants the rival equally optimized. The [clarification](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=Uv2b2fUen2) still gives SteerQuant additional block-level fusion. Narrowing the claim and [acknowledging unexplained RoboLab losses](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=Gxqrs5ZtA4) suffice for a [raise to 3](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=07TDi4daum).

[skbH](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=OGDCxpCwuE) proposes protecting non-video streams. The [test](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=JFwLi2p1BN) retains four-bit shared weights and protects those activations. A8 comes close on quality but takes 317 ms against BF16 at 261. A4 collapses. [Fixed-W4 QuantWAMs](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=P8KS947BiA) averages 5.65 activation bits by layer and step, and still trails. Action-free models need a new target. The [roofline](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=XhP3znOghm) distinguishes two limiting cases. [Measured fusion](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=NhXHDLQ1xD) eliminates 5,040 launches, with intermediate rounding changes in the final variant.

[1WVx](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=Ij2rPvqc4v) asks about implementation, data and return on effort. [Log-space Adam](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=SD5zHIOYw6) follows a map costing [218 of 298 minutes](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=VccYEi1o8U). [Recalibrating](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=j4vJ5OekVg) on 40 observations gives 94.44% against 98.33% for 320 in the small test despite high ranking stability. [Robot timing](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=E9UI0v2ePq) excludes motion. Table 4 averages three tasks including partial credit for packing across 12 trials per task.

The [chair](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=S4l17yNVBp) credits the simpler controls and combined deployment. Preserve that separation when borrowing the result. Page 10 discloses author AI language editing. [Revised tables](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=tdWNxVLZ42) are treated as discussion evidence beyond the archived submission.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [dRvo](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=fTD5ULXvQ9) | 80 | substantive | Rechecks which optimizations transfer after reading the new timings and explicitly revises the verdict. Full fusion parity remains open. |
| [skbH](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=OGDCxpCwuE) | 70 | substantive | Derives a cheaper control from token counts and requests measured costs. Overlooks the existing denoising timings. |
| [1WVx](https://openreview.net/forum?id=6DDK7uyqqZ&noteId=Ij2rPvqc4v) | 60 | mixed | Identifies missing optimization details in two equations. The speed objection specifies no required threshold. |

<!-- checked pages=1-20 reviews=all discussion=all -->
