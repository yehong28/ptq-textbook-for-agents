# ReAdam — Reformulating Adam for Low-Bit Quantization

Coverage | Paper: pp. 1–19, all extracted text including references and appendices A–B.4 | Reviews: 3/3 | Discussion: 13/13 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · E409U5SSEm](https://openreview.net/pdf?id=E409U5SSEm) · [Reject](https://openreview.net/forum?id=E409U5SSEm&noteId=NdqXpeS1Zv)

## Are the new coordinates easier to store or equally good for training?

The authors recast Adam in terms of the square root of the bias-corrected second moment and the effective normalized update. [Appendix A, pp. 14–15](https://openreview.net/pdf?id=E409U5SSEm#page=14) obtains recursive updates by normalizing the incoming gradient against the prior scale. Exact equivalence is an algebraic starting point, ignoring the stabilizer and handling zero scale separately. [Algorithm 1, p. 4](https://openreview.net/pdf?id=E409U5SSEm#page=4) then factors the second moment into row and column statistics, applies the current update, and quantizes the carried state with a fixed codebook. [Equations 6–7, pp. 5–6](https://openreview.net/pdf?id=E409U5SSEm#page=5) use mixed log and linear levels within ±1 and force one step toward zero when small gradients would otherwise leave the stored update stuck. The guarantee for the starting equations does not cover these changes.

[Table 1, p. 7](https://openreview.net/pdf?id=E409U5SSEm#page=7) averages three seeds on five tasks. Four are fine-tuning and two use parameter-efficient tuning. On the original from-scratch speech task, 4-bit ReAdam has 16.6 word error rate vs AdamW’s 16.2. [Table 2, p. 8](https://openreview.net/pdf?id=E409U5SSEm#page=8) reports a one-seed reversal at two bits, with no speech convergence but 78.0 GSM8K accuracy. Replicating two bits needs clarification. Equation 6’s exponent divides by N−1 and N equals one at two bits. Also 3 bits use 4-bit storage, and 5–6 bits use 8-bit storage.

## What the reviewers extracted

- [2fCA](https://openreview.net/forum?id=E409U5SSEm&noteId=MBLoUVfVj3) liked storing a scale-invariant update but wanted its actual bound, handling of nonmatrix tensors, timings, pretraining curves and clearer accounting against LPMM and newer alternatives. The [reply](https://openreview.net/forum?id=E409U5SSEm&noteId=rE5ylMKrS5) gives a bound of about 7.27 at standard decay settings. Thus clipping at one is empirical. Vectors use an 8-bit scale and higher-dimensional tensors factor the last two axes. Gefen remains future work. [Table 3, p. 9](https://openreview.net/pdf?id=E409U5SSEm#page=9) projects state savings to large models. The reviewer reduces the typical relative gain to 0.25/4.25 ≈ 5.9%. Absolute bytes grow with scale.
- [zMrA](https://openreview.net/forum?id=E409U5SSEm&noteId=9AU2gkllhi) questioned apparent wins over higher precision and asked for pretraining, memory and speed. [The authors](https://openreview.net/forum?id=E409U5SSEm&noteId=IgLMhXfKnl) report identical settings, attribute small wins to stochasticity and hypothesize that stale updates are more tolerable near a fine-tuning solution. [Updated evidence](https://openreview.net/forum?id=E409U5SSEm&noteId=y9A8u2zd6j) and a [follow-up request](https://openreview.net/forum?id=E409U5SSEm&noteId=c20YsV9XPq) drew no archived assessment from this reviewer.
- [M3rc](https://openreview.net/forum?id=E409U5SSEm&noteId=lCbIpgJwb2) asked if sharding had already solved this problem, doubted transfer from adapters and questioned apparent outperformance. [The authors](https://openreview.net/forum?id=E409U5SSEm&noteId=gH8HguLJcs) distinguish reduced replication from fewer bytes per unique state, correct the task mix and disclaim a quality advantage. The [additional results](https://openreview.net/forum?id=E409U5SSEm&noteId=3wkJE4vvNQ) and [reminder](https://openreview.net/forum?id=E409U5SSEm&noteId=ueKo1oPVtU) lack a reviewer follow-up. Combining sharding and compression remains untested here.

## A late experiment that changed the question

[Preliminary GPT-2 results](https://openreview.net/forum?id=E409U5SSEm&noteId=xqYleE16dG) and [profiling](https://openreview.net/forum?id=E409U5SSEm&noteId=xGUNJsDYtZ) show a fused implementation with a shape-dependent advantage. On 512×512×3×3 convolution weights it uses 8.50 MB vs 4.57 MB for 8-bit AdamW. [2fCA’s follow-up](https://openreview.net/forum?id=E409U5SSEm&noteId=1cAYejZiRR) accepted the throughput and size clarifications but wanted more curves, code, total times and a clipping ablation. [The expanded reply](https://openreview.net/forum?id=E409U5SSEm&noteId=LNU3B2DYwo) gives GPT-2 state memory of 375.3 vs 398.3 MB for LPMM, peak memory of 40.8126 vs 40.8350 GB, and 52.17 vs 53.98 hours. It calls Llama 2 both 271M and 291M. Llama 3 ran only 10k steps. After [a reminder](https://openreview.net/forum?id=E409U5SSEm&noteId=5vNPXFmSd1), [2fCA](https://openreview.net/forum?id=E409U5SSEm&noteId=GPeQTeZZD8) saw worse Llama curves and lacked time to run the late code. The archived paper ends at Appendix B.4, so the B.5 curves are unavailable here. [The chair](https://openreview.net/forum?id=E409U5SSEm&noteId=kyGbmBCjOi) judged pretraining mixed.

## What travels to PTQ

Choose the regime where a proposed representation should be hardest to maintain, and release a runnable small example early. Compare quality at equal elapsed time as well as equal steps. Test whether clipping causes a lag by varying only the clipping threshold on matched trajectories. The state saving survives even if the lag explanation fails.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [2fCA](https://openreview.net/forum?id=E409U5SSEm&noteId=MBLoUVfVj3) | 70 | substantive | Requests a bound on the stored update and returns to actual pretraining evidence after the reply. Distinguishes optimizer viability from implementation savings. |
| [zMrA](https://openreview.net/forum?id=E409U5SSEm&noteId=9AU2gkllhi) | 60 | substantive | Questions the higher-precision comparison and asks for the memory and speed implications in pretraining. |
| [M3rc](https://openreview.net/forum?id=E409U5SSEm&noteId=lCbIpgJwb2) | 60 | substantive | Identifies sharding as an alternative and asks what transfers from adapters. No matched systems run offered. |

<!-- checked pages=1-19 reviews=all discussion=all -->
