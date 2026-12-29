# Early readout in quantized CLIP · Give the final layer the same training

ICLR 2027 · [Submission](https://openreview.net/pdf?id=SvI6SwedKB#page=1)

A frozen image encoder leaves a choice of **where to attach a classifier**. The authors seek cases where spending less computation can also improve accuracy. The comparison changes how a classifier is trained, its input, how many heads exist and which samples reach them. Reading all the replies changes which of these explanations belongs first.

## What was frozen?

[Equations 1–3](https://openreview.net/pdf?id=SvI6SwedKB#page=4) measure patch-average similarity to the final FP32 patch average, then the ratio of INT8 versus FP32 discrepancy to the FP32 layer-to-layer change, both in squared units. A drop in similarity to the final feature is not a drop in true-class margin. The denominator matters too. In [Table 7](https://openreview.net/pdf?id=SvI6SwedKB#page=17) the discrepancy increases from 49.05 to 53.36 in the authors' units on the last step, but the ratio falls from 75.64% to 24.28% as the reference movement more than triples. The numerator compares whole trajectories, including upstream error. Feeding the same state to the quantized and original block would measure a local injection instead.

After a fixed first candidate, the authors exclude layers whose FP32 similarity falls. A learned head uses mean patch features. A layer-specific logistic gate takes confidence, top-two gap and activation variance. Its label is **agreement with the full-depth prediction**. Agreement can reward two identical wrong answers and penalize a successful correction. [Appendix C](https://openreview.net/pdf?id=SvI6SwedKB#page=18) identifies the other supervision. Heads use 30,000 labeled images with distillation. The gate fit and the 99 × 11 threshold search share a separate 5,000 images, and the search uses accuracy. The 10,000-image evaluation is held out. Only the gate initialization varies in the original three-seed result. Three ViT-B/32 heads were reused.

[The stopping model](https://openreview.net/pdf?id=SvI6SwedKB#page=5) compares stopping to going all the way. With p the current probability of success, v the chance a correct answer will be spoiled and u the chance a wrong answer will be repaired, stop when pv ≥ (1−p)u. This is a useful decision rule if those probabilities are known. It does not identify them with the gate's agreement predictions. Negative drift alone need never flip a correct example. A margin of .5 reduced by .1 stays positive. [Appendix A.4](https://openreview.net/pdf?id=SvI6SwedKB#page=16) actually needs probability of crossing zero, stronger than the statement on page 5. A continuous symmetric perturbation can have bounded support. Positive variance alone need not cause flips either. Averaging correlated patch noise reduces variance under the assumed model but does not compare patch signal to the distinct CLS token's signal.

## What the initial experiments earn

* [Tables 1–2](https://openreview.net/pdf?id=SvI6SwedKB#page=6) show +.66 to +4.27 accuracy points on four INT8 backbones. On B/32, PABEE gets 60.48% at 3.64% fewer block FLOPs. [Margin alone](https://openreview.net/pdf?id=SvI6SwedKB#page=20) gets 60.47% at 12% fewer, against 60.65% at 11.1% fewer with all features. [Table 8](https://openreview.net/pdf?id=SvI6SwedKB#page=19) shows almost no exits at layers 4 and 6. Still evaluating these heads has a cost. The schedule is stricter early.
* [Table 4](https://openreview.net/pdf?id=SvI6SwedKB#page=9) gives 813 improvements and 489 regressions among 10,000 images. The net +3.24 points describes this one comparison. The three-seed mean is +3.27. Replaying the INT8-chosen exits through FP32 gives +2.42 and a reported paired difference of +.86. This holds routes fixed across precisions. It leaves open how much a separately trained FP32 routing policy would gain.
* [Table 3](https://openreview.net/pdf?id=SvI6SwedKB#page=8) gives 53.47% to a distilled **final patch-average** head trained with 128k images. The native final layer instead uses **CLS**. Giving more images to the wrong readout does not answer the matched-head question.
* [Appendix E](https://openreview.net/pdf?id=SvI6SwedKB#page=21) describes an earlier selection rule. Applying that policy unchanged costs 2.24 points on CIFAR-100 and 9.70 on Food-101. On Flickr30k retrieval, recalibrating thresholds even lowers R@1 from 62.50 to 58.90. Redefining the features gets 74.30 against 74.90 with only .3% block savings. Distinguish task mismatch from threshold mismatch.
* [Table 12](https://openreview.net/pdf?id=SvI6SwedKB#page=22) times actual early exit. No heads take 30.65 ms, five heads without exiting take 36.21 and active exits take 32.17. The 11.2% saving over the instrumented path coexists with a 5% slowdown versus the deployed original. The 4.04 ms saved includes skipped *heads*, so it cannot be treated as entirely fixed while making heads cheaper.

## The control that changes the ranking

[GzY7](https://openreview.net/forum?id=SvI6SwedKB&noteId=Qg3oP295FB) valued the honest negative results but identified two code mismatches. [The authors confirmed both](https://openreview.net/forum?id=SvI6SwedKB&noteId=7NXRHji0Cu). Dynamic quantization here shares an activation range across the batch. The original distillation comparison separately selected thresholds despite claiming fixed routes. Compare batch size one with larger mixed batches, and run the same image next to several companion sets. If the route changes, evaluate whether physically removing early exits changes predictions for survivors.

The [general reply](https://openreview.net/forum?id=SvI6SwedKB&noteId=eC4binCZJe) reports new runs with 128k images, including multiple head initializations. These are reply figures. The archived paper ends at extended related work on [page 23](https://openreview.net/pdf?id=SvI6SwedKB#page=23), without the revised Tables 14–22.

| Dynamic INT8 ViT-B/32 | Accuracy | Interpretation |
|---|---:|---|
| Native final CLS | 57.38% | Original no-adaptation reference |
| Early exits, native final CLS | 60.86% | Revised early-head recipe |
| Trained final CLS alone | 62.32% | Beats the preceding early-exit system |
| Early exits with trained final CLS | 63.13% | +.81 point and 7.9% fewer block FLOPs over trained final |

On the path through the trained final head, **4.94 of 5.75 points** arrive before enabling routing. The other path also teaches something. Enabling exits first adds 3.48 points, while enabling them after final training adds .81. Their difference of −2.67 points describes overlapping gains. It does not apportion sole causal credit to one mechanism. At the larger training budget, hard-label routing adds 3.36 points, and holding routes fixed leaves only .02 point between distilled and hard-label heads. Compare to the original +.50 and +2.77 with changed data and routing. No single correction explains the whole change.

The new reference set also matters. B/16's 30.06 dynamic batch-32 baseline becomes 36.67 at batch one and 54.12 with static per-channel PTQ. For B/32 static per-tensor, the +.43 with 30k heads becomes +3.80 in the new recipe. The revised maturity rule scores 60.86 against 61.00 for label-based selection over 255 subsets. The interval for their difference includes zero. This leaves room for a useful cheap heuristic without proving equivalence.

## Which objections survived?

* [WQdT](https://openreview.net/forum?id=SvI6SwedKB&noteId=YurZIj0WIL) wanted the phenomenon distinguished from algorithmic originality, a link to the theory, broader transfer and timing. [The authors](https://openreview.net/forum?id=SvI6SwedKB&noteId=51A8KGsVcA) narrowed scope, added FP32, distribution shifts, schedule and speed tests. [WQdT said the concerns were addressed and kept the score](https://openreview.net/forum?id=SvI6SwedKB&noteId=0vA0lx8US5). [Authors acknowledged](https://openreview.net/forum?id=SvI6SwedKB&noteId=Tiubs3JmST). The chair later mentions renewed latency concerns, which are not a separate visible comment here.
* [ECBk](https://openreview.net/forum?id=SvI6SwedKB&noteId=i0TAWGknTI) initially credited distillation and questioned the search. [The reply](https://openreview.net/forum?id=SvI6SwedKB&noteId=TVBuKyE4ns) gives +2.03 points with a fixed .5 threshold, with heads and gates still trained. ImageNet-V2 and Sketch gain 1.23 and .61, while R and A require recalibration. [ECBk returned to the trained final head](https://openreview.net/forum?id=SvI6SwedKB&noteId=QbMTGex0pB). [The authors then agreed](https://openreview.net/forum?id=SvI6SwedKB&noteId=vrspdU6GKm) that adaptation accounts for more accuracy and several trained readouts may contribute. [Editorial clarification](https://openreview.net/forum?id=SvI6SwedKB&noteId=Uhnx32GLEn).
* GzY7's timing question produced reported improvements of 2.1% and 6.6% with 20 and one thread at 61.77 against 58.54. Those numbers do not time the 63.13% matched-head configuration. The [closing summary](https://openreview.net/forum?id=SvI6SwedKB&noteId=n47011WGuz) and [note to the chair](https://openreview.net/forum?id=SvI6SwedKB&noteId=f5gHyJPmhF) restate evidence from the same controls. There is no visible GzY7 reassessment.
* [The chair](https://openreview.net/forum?id=SvI6SwedKB&noteId=EtERV6JNTQ) credited the improved comparisons and retained concerns about conditional theory, incremental novelty and timing under the strongest baseline. [Reject](https://openreview.net/forum?id=SvI6SwedKB&noteId=CYXHIiM2sc).

**General lesson.** Match the *representation* the baseline was designed to use, then donate the training. Cross this change with the intervention. Report all four cells and time the best incumbent against the proposed improvement under those exact settings. This preserves a real conditional improvement while exposing the less expensive discovery.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [WQdT](https://openreview.net/forum?id=SvI6SwedKB&noteId=YurZIj0WIL) | 60 | substantive | Separates a surprising observation from the originality of its remedy. The final confirmation is brief. |
| [ECBk](https://openreview.net/forum?id=SvI6SwedKB&noteId=i0TAWGknTI) | 70 | substantive | Reconsiders search after the fixed-threshold test and asks how to distinguish head adaptation from accumulated error. |
| [GzY7](https://openreview.net/forum?id=SvI6SwedKB&noteId=Qg3oP295FB) | 80 | substantive | Locates two specific code mismatches subsequently acknowledged by the authors. The technical correction is independently useful. |

<!-- checked pages=1-23 reviews=all discussion=all -->
