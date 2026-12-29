# Where the FP4 Pretraining Gap Sits, and Why That Decides What Transfers Across Scale

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only, no archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=eEicXkAWDk#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=eEicXkAWDk) · [Chair](https://openreview.net/forum?id=eEicXkAWDk&noteId=cdFnt3AQnm) · [Reject](https://openreview.net/forum?id=eEicXkAWDk&noteId=83F2t5JJfC)

## Can a small model tell us where to spend precision?

The authors try to reconcile conflicting advice about which computations to protect during pretraining. They simulate one NVFP4 recipe by rounding operands and running BF16 products. Each linear layer uses six separately quantized inputs. Activations and weights each appear in the forward product and again in a backward product, with different block axes. Gradients enter two backward products. Consequently the tensor split and a split by forward versus backward computation answer different questions (Figure 2, p. 3 and Table 2, p. 13).

At nominal 60M the smoothed training-loss gap over BF16 is 0.0740 nats. Rounding activations and weights alone costs 0.0660 and gradients alone cost 0.0097. At nominal 1B those numbers become 0.0863, 0.0360 and 0.0292. The residual grows to 0.0211, about a quarter of the total. It is small early, then appears by mid-training (Tables 4 and 6, pp. 16–17). The MXFP8 forward intervention recovers 74% of the gap at 60M and 40% at 1B (Table 8, p. 21).

## Why a measured share can fail as a bound

[Pgyh](https://openreview.net/forum?id=eEicXkAWDk&noteId=0DzSsPnqMp) asks whether approximate additivity implies independence, notes the nonmonotone total gap, and wants intermediate sizes, varying token budgets and tuning by recipe. Their central objection is testable from the tables. The isolated 1B activation-and-weight cost is 0.0360 with BF16 gradients. Its marginal cost with quantized gradients is 0.0863 minus 0.0292, or 0.0571. The difference is the interaction. Promoting only the forward copies might also attenuate some interaction. The measured 40% falls below 42%, but the universal ceiling on p. 9 needs another assumption. Even the Figure 1 caption records a tiny excursion during training.

[Cwgt](https://openreview.net/forum?id=eEicXkAWDk&noteId=c6mfPjogF1) finds the empirical question fresh but asks about clipping bias, explanation and transfer to much larger models. Stochastic rounding preserves expectation within a grid interval. Values clipped before this step can remain biased (pp. 14–15). Rounding scales upward removes clipping while also changing grid spacing. Its small net loss effect at 60M cannot isolate either mechanism.

[oi96](https://openreview.net/forum?id=eEicXkAWDk&noteId=AQlBA4BJc5) values the paired switch branches and seed checks, asks for held-out 1B loss, and questions dependence on data reuse and the unexplained residual. Both reviewers flag readability. The large full and activation-plus-weight runs have one seed each. Batch size, learning rate and tokens per counted parameter also change with scale (Table 1). A BF16 tail’s recovery is defined by that very intervention. The informative result is its time course. Appendix G reports 82–91% of the measured later advantage by 1,000 steps in two smaller-model comparisons, with some further increase. No rebuttal appears. The [chair](https://openreview.net/forum?id=eEicXkAWDk&noteId=cdFnt3AQnm) cites depth and scale in recommending [rejection](https://openreview.net/forum?id=eEicXkAWDk&noteId=83F2t5JJfC).

## What survives

A stronger lead sits in Appendix F (p. 20). Keeping the final block in BF16 helps both smaller models yet produces a gradient-norm surge near the precision boundary and a final gap around 0.18 on both 1B seeds. Move the boundary one block, vary peak learning rate separately and track where the surge goes. A moving failure would implicate a precision transition. A stationary one would point toward a particular layer.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Cwgt](https://openreview.net/forum?id=eEicXkAWDk&noteId=c6mfPjogF1) | 60 | substantive | Asks when clipping defeats the rounding argument and questions transfer to larger scales. No independent training run. |
| [oi96](https://openreview.net/forum?id=eEicXkAWDk&noteId=AQlBA4BJc5) | 70 | substantive | Separates held-out loss from reused data and probes residual damage after the paired switches. |
| [Pgyh](https://openreview.net/forum?id=eEicXkAWDk&noteId=0DzSsPnqMp) | 70 | substantive | Challenges the inference from approximate additivity to independence and points to the nonmonotone gap. |

<!-- checked pages=1-23 reviews=all discussion=all -->
