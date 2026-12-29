# Temporal Quantization for Adaptive Candidate Frame Construction in Video QA

Coverage | Paper: pp. 1–18, all extracted text including references and appendices. Some equations have broken glyphs | Reviews: 4/4 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · ADnB3N5A2D](https://openreview.net/pdf?id=ADnB3N5A2D) · [Reject](https://openreview.net/forum?id=ADnB3N5A2D&noteId=jMumxQAq2k)

## A useful comparison outside model compression

Here quantization means representing time with a finite set of frames. This is video question answering, so exclude the submission from counts of weight or activation PTQ results. Its review offers a remarkably clean lesson about the **comparator that governs the decision**.

[§2.2, p. 3](https://openreview.net/pdf?id=ADnB3N5A2D#page=3) separates observing N candidate frames from retaining K for inference. The question is whether a better candidate pool makes a fixed selector more useful. [§§3–4, pp. 4–6](https://openreview.net/pdf?id=ADnB3N5A2D#page=4) start from nearly uniform observations. For each interval multiply the temporal gap by the exponential of its normalized mean endpoint relevance. The multiplier lies between 1 and e. Bisect the highest-priority gap, score the new frame and update. [Proposition 3.1, p. 5](https://openreview.net/pdf?id=ADnB3N5A2D#page=5) minimizes the next worst weighted gap with current weights frozen and inherited by both children. [Algorithm 1, p. 16](https://openreview.net/pdf?id=ADnB3N5A2D#page=16) uses an available integer frame near the midpoint. Recomputing the score range can change priorities even in untouched intervals.

[Table 1, p. 7](https://openreview.net/pdf?id=ADnB3N5A2D#page=7) compares against uniform acquisition with fixed scorer, selector and frame counts. N is 128 and K usually 32, with 8 for Qwen2-VL. All 20 model–selector averages improve. [Appendix D, p. 17](https://openreview.net/pdf?id=ADnB3N5A2D#page=17) goes one step earlier, measuring coverage of annotated clues before selection. Gains on CG-Bench-mini correspond to 9–19 additional questions with a clue. [Table 9, p. 18](https://openreview.net/pdf?id=ADnB3N5A2D#page=18) shows MLVU at 70.37 versus 62.22 removing the gap term and 67.24 removing relevance. The raw maximum variant changes both aggregation and normalization.

## Four reviews, three levels of control

- [ZeB6](https://openreview.net/forum?id=ADnB3N5A2D&noteId=Q8xaGwnvxN) liked measuring the intermediate result but noticed the adaptive comparison in [Table 3, p. 8](https://openreview.net/pdf?id=ADnB3N5A2D#page=8) varies the relevance encoder, use of answer options, stopping and selector. [Appendix A.4, pp. 14–15](https://openreview.net/pdf?id=ADnB3N5A2D#page=15) confirms it. The [controlled reply](https://openreview.net/forum?id=ADnB3N5A2D&noteId=H9bCGNqiW4) disables both CSES stopping rules, shares BLIP with options, Qwen3-VL and the CSES selector, and fixes N and K. QUEST wins by 0.61 points on average. Against FOCUS the authors match the realized count per example, yielding +1.84, but the final selectors differ. [ZeB6 maintained the positive rating](https://openreview.net/forum?id=ADnB3N5A2D&noteId=71xMj9hqab).
- [pY9y](https://openreview.net/forum?id=ADnB3N5A2D&noteId=F5xQdFfO9Q) asked why a greedy midpoint beats sampling toward the more relevant endpoint, why denser AKS might lose, and whether the modest gains justify the novelty. The [placement reply](https://openreview.net/forum?id=ADnB3N5A2D&noteId=BzOq0d8sS5) changes only that choice. Moving toward the stronger endpoint costs 1.10 on MLVU and 0.65 on LVBench. More observations need not improve which K survive. This explanation for AKS remains tentative. The [budget reply](https://openreview.net/forum?id=ADnB3N5A2D&noteId=FuvAz4P7R5) reports larger gains at N = 64 on two tasks, yet [pY9y retained the novelty objection](https://openreview.net/forum?id=ADnB3N5A2D&noteId=uMUp1iTExn).
- [5Xfo](https://openreview.net/forum?id=ADnB3N5A2D&noteId=puQNzVmVFc) questioned the local proof, short unseen events, consistency and the adaptive controls. The [scope reply](https://openreview.net/forum?id=ADnB3N5A2D&noteId=8fvZwN4TFu) explicitly limits optimality to a single frozen step and gives a gap-only fallback for score range at most 0.0001. The [recovery analysis](https://openreview.net/forum?id=ADnB3N5A2D&noteId=q07NLBtuGU) and [matched runs](https://openreview.net/forum?id=ADnB3N5A2D&noteId=xipDbuWuT8) address different rivals. Neither demonstrates global optimality.
- [Kx6o](https://openreview.net/forum?id=ADnB3N5A2D&noteId=YLoVWaBXdv) distinguished semantic relevance from the incremental value of evidence. The [authors](https://openreview.net/forum?id=ADnB3N5A2D&noteId=HDF8oo41jq) concede the distinction. Among 652 initially missed LongVideoBench questions, QUEST recovers at least one evidence region in 65.49–65.80% versus 36.20–43.25% for relevance alone. The narrow low-endpoint subset requiring only one or two refinements is particularly favorable. Deeper misses remain possible. The [statistics reply](https://openreview.net/forum?id=ADnB3N5A2D&noteId=3sPwgbypfw) pairs by video and reports +0.874 points over uniform with 95% interval [0.580, 1.175]. VideoMME alone includes zero.

## Put the uncertainty on the closest rival

The [author summary](https://openreview.net/forum?id=ADnB3N5A2D&noteId=gcpfxwVs33) describes revisions. The archived paper ends at Appendix E and its Tables 4–5 are configuration tables. Treat the extra statistics as response evidence. The [chair](https://openreview.net/forum?id=ADnB3N5A2D&noteId=QbvVvNcnj6) accepted recovery and average reliability, then asked about **CSES**. The 0.61-point gap lacks its own interval. Two of the five gains are only 0.06 and 0.07. The uniform interval cannot be transferred to this contrast.

In PTQ, keep both the simple baseline and the strongest method already addressing the same failure. Use paired draws on the second contrast too. Measure intermediate recovery where the input was initially missing and ask how much of it survives to improve the final decision.

Additional thread records · [Area Chair XhNu 14](https://openreview.net/forum?id=ADnB3N5A2D&noteId=zLwuua2DAl)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ZeB6](https://openreview.net/forum?id=ADnB3N5A2D&noteId=Q8xaGwnvxN) | 70 | substantive | Finds the encoder, answer access and stopping rule all change with the adaptive sampler. The later score confirmation adds little. |
| [pY9y](https://openreview.net/forum?id=ADnB3N5A2D&noteId=F5xQdFfO9Q) | 70 | substantive | Pits the midpoint against a relevance-biased choice and revisits the claimed algorithmic novelty after the reply. |
| [5Xfo](https://openreview.net/forum?id=ADnB3N5A2D&noteId=puQNzVmVFc) | 70 | substantive | Connects the frozen-step proof to a short event missed by both endpoints. A concrete boundary on what greedy selection can guarantee. |
| [Kx6o](https://openreview.net/forum?id=ADnB3N5A2D&noteId=YLoVWaBXdv) | 70 | substantive | Separates the value of new evidence from relevance to the query. The authors acknowledge that distinction. |

<!-- checked pages=1-18 reviews=all discussion=all -->
