# Rethinking Quantized LLM Fine-Tuning — An Adaptive-Grouping Alternating Zeroth-Order Algorithm in Continuous Mapping Space

Coverage | Paper: pp. 1–33, all extracted text including references and appendices. Later revisions discussed in the thread differ from this manuscript | Reviews: 3/3 | Discussion: 19/19 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · kaA2itb1S8](https://openreview.net/pdf?id=kaA2itb1S8) · [Reject](https://openreview.net/forum?id=kaA2itb1S8&noteId=Om3vPyrwve)

## The proposed degree of freedom

CoZO fine-tunes a weight-quantized model using forward losses. Freeze a group’s integer code vector q. A scale can move weights along q, and a learned offset adds the all-ones direction, useful especially for positions with zero code. [Equations 18–19 and Figure 5, pp. 17–18](https://openreview.net/pdf?id=kaA2itb1S8#page=17) test this by projecting weights onto each attainable subspace. The extra direction is independent when q is nonconstant. The unrestricted equivalence to full weight tuning [on p. 4](https://openreview.net/pdf?id=kaA2itb1S8#page=4) assumes elementwise freedom. Actual groups still impose shared coefficients.

[Algorithms 1 and 2](https://openreview.net/pdf?id=kaA2itb1S8#page=6) alternate scale and offset updates, each needing two perturbed forward evaluations. Over K steps the algorithm collects the average absolute finite differences of the two updates. A window mean above its high quantile triggers merging by averaging adjacent groups. Below its low quantile the method splits by copying parameters. The argument for this rule involves the second moment of directional derivatives. The implemented decision uses an absolute statistic and its distribution over a changing trajectory.

## Three different controls

[1HLv](https://openreview.net/forum?id=kaA2itb1S8&noteId=R7axpi7BnC) liked the projection argument and memory results but asked whether more parameters explain the improvement. [Table 1](https://openreview.net/pdf?id=kaA2itb1S8#page=8) gives Llama-2-7B peaks of 14.01 GB for CoZO versus 13.98 for QZO and 31.45 for QuZO. That barely distinguishes fine grouping from coarse. [The authors’ matched W4-g128 comparison](https://openreview.net/forum?id=kaA2itb1S8&noteId=5NRRxh01A1) on OPT-1.3B gives CoZO 83.03, 67.86 and 60.58 on SST-2, CB and WSC versus 82.11, 62.50 and 60.58 at fixed final granularity. Here grouping subdivides each channel. Additional OPT-6.7B metadata costs 0.023438 bits per weight on SST-2 and RTE. The third storage column is WIC while the third final group count concerns WSC. The reviewer also found gains concentrated on older models. [Qwen3-8B](https://openreview.net/forum?id=kaA2itb1S8&noteId=z5ySjoVEuN) adds GSM8K strict exact match of 74.45 versus 67.85 for QZO.

[bk4m](https://openreview.net/forum?id=kaA2itb1S8&noteId=sGumSJMxqH) questioned novelty beyond learned offsets, the models, fine-tune-then-quantize alternatives, seed variation and reliability of the trigger. [The rationale](https://openreview.net/forum?id=kaA2itb1S8&noteId=HTUlaVAHgt) ties alternation and grouping to the dimension of each estimate. Replies add [newer tasks](https://openreview.net/forum?id=kaA2itb1S8&noteId=doZs1hHFzn), [SpinQuant and FlatQuant comparisons](https://openreview.net/forum?id=kaA2itb1S8&noteId=OUOlnIPe1L) and [three-seed averaging for the main zeroth-order runs](https://openreview.net/forum?id=kaA2itb1S8&noteId=0Kpar9O44c). The [window explanation](https://openreview.net/forum?id=kaA2itb1S8&noteId=4feg3ZSWaf) concedes an inexpensive proxy. It does not show that the direction chosen at each decision improves stability.

[aFVw](https://openreview.net/forum?id=kaA2itb1S8&noteId=lJWgGbeMwP) asked whether splits ever fired, whether the variance argument established an ordering, and whether the convergence result and ablations applied to the measured procedure. The authors supplied unusually useful corrections.

- [Event logs](https://openreview.net/forum?id=kaA2itb1S8&noteId=5TOB7uwFMF) show three splits, one merge and 36 unchanged decisions on SST-2. Several quantiles produce identical decisions. [Group-count and ablation reply](https://openreview.net/forum?id=kaA2itb1S8&noteId=cZFa50X68Q) discloses that some final counts required reruns and the original zero-point ablation changed alternation too.
- [Variance clarification](https://openreview.net/forum?id=kaA2itb1S8&noteId=dIWHH4fKKj) correctly notes the bounds share a symbolic dimension. The factor four in [equation 32](https://openreview.net/pdf?id=kaA2itb1S8#page=19) comes from loose inequalities. Comparing upper bounds cannot establish actual variance ordering.
- [Equations 96–103](https://openreview.net/pdf?id=kaA2itb1S8#page=27) charge positive loss increases to merges. If K grows proportionally with the horizon, bounded damage per merge suffices. At fixed K, a separate summability condition is needed for this argument. [The authors](https://openreview.net/forum?id=kaA2itb1S8&noteId=J6oZhntFp0) showed a K of 1,000 worked at 5,000 steps. Counting all 40 decisions at K of 125 as destructive merges overstates exposure.

## What survived

[aFVw’s follow-up](https://openreview.net/forum?id=kaA2itb1S8&noteId=zWnt4L6OCI) retracted specific objections, verified revisions and still held the rating. [The authors’ last reply](https://openreview.net/forum?id=kaA2itb1S8&noteId=zg26AWfKbm) acknowledges unmeasured cumulative loss and reports single-seed adaptive gains of 1.09, 1.30 and 2.20 points for scale-only tuning. A stronger test pairs seeds within each task, holding forward calls and parameter count fixed, and logs loss immediately before and after every merge. Replicates of the full method on other tasks cannot supply the uncertainty of this difference.

The [chair](https://openreview.net/forum?id=kaA2itb1S8&noteId=7fJEuIJ7Wt) judged the practical and conditional theoretical case sufficient. The [decision](https://openreview.net/forum?id=kaA2itb1S8&noteId=Om3vPyrwve) says Reject without explanation. This case rules out attributing the final outcome to a particular surviving complaint.

Additional thread records · [Authors 4](https://openreview.net/forum?id=kaA2itb1S8&noteId=B20lfwnUDq) · [Authors 7](https://openreview.net/forum?id=kaA2itb1S8&noteId=jw81LN5hUA) · [Authors 12](https://openreview.net/forum?id=kaA2itb1S8&noteId=kQr7Ak9xYZ) · [Authors 18](https://openreview.net/forum?id=kaA2itb1S8&noteId=R5OaJVdWz7) · [Authors 19](https://openreview.net/forum?id=kaA2itb1S8&noteId=1PnPDl7Zti) · [Authors 20](https://openreview.net/forum?id=kaA2itb1S8&noteId=E06QITAc7I)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [bk4m](https://openreview.net/forum?id=kaA2itb1S8&noteId=sGumSJMxqH) | 60 | substantive | Connects the stochastic trigger to seed variation but leaves several comparisons open. |
| [aFVw](https://openreview.net/forum?id=kaA2itb1S8&noteId=lJWgGbeMwP) | 80 | substantive | Recomputes the regrouping count, checks the revised artifact and distinguishes the direction of an effect from its size. |
| [1HLv](https://openreview.net/forum?id=kaA2itb1S8&noteId=R7axpi7BnC) | 70 | substantive | Spots a granularity change and specifies exactly which base quantizer to hold fixed. |

<!-- checked pages=1-33 reviews=all discussion=all -->
