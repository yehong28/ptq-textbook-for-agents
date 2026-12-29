# Compress Now, Contaminate Later — One Quantizer for Every Huber Level

Coverage | Paper: pp. 1–36 of 36 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. The chair confirms no rebuttal

[Manuscript](https://openreview.net/pdf?id=9LOd0o5L5x#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9LOd0o5L5x) · [Chair](https://openreview.net/forum?id=9LOd0o5L5x&noteId=AW93bQnVu8) · [Reject](https://openreview.net/forum?id=9LOd0o5L5x&noteId=IjvIvrmON7)

## When will a distinction become valuable?

Consider two known distributions over symbols. An encoder must compress each observation in exactly the same way. Later, the decoder learns the common upper bound on how much of each sampling distribution may have been replaced by an arbitrary contaminant. Contamination acts on the input. What arrives late is **knowledge of the bound**. At each feasible bound, how many additional observations does compression cost if both worst-case errors must stay below or at one quarter (pp. 1–2)?

For clean data, a rare observation that strongly favors one law may be especially valuable. Robust tests cap how much that observation can count. As the cap falls, differences among routine, weak observations matter more. Keep the sign of the evidence. For strong observations, group by successive multiples of strength. For weak ones, take them in descending strength and increase the probability mass already assigned by a fixed factor with each complete bin. Split an atom randomly when necessary. Lemma 2 and Theorem 1 (pp. 3–4, 13–14) use clipped first moments to compare the testing thresholds after compression, then second moments to control information. With growth factor two, the guarantee is at least 1/32 of robust Hellinger information and at most 640 times the original sample count. The logarithmic budget counts **symbols**, with fixed-length bits logarithmic again.

## Three readings of the same theorem

[e6wE](https://openreview.net/forum?id=9LOd0o5L5x&noteId=S3z8Rf4rKS) finds the objective, motivation, prior work and even the growth factor obscure. The factor is specified on pp. 3–4. An effective revision could run the seven-atom example in Figure 1 before the theorem to show how the same factor controls two different operations. The reviewer’s conjecture about the writing process adds no evidence about correctness.

[487N](https://openreview.net/forum?id=9LOd0o5L5x&noteId=QN4x4owen1) reconstructs the algorithm accurately and values its novelty. The reviewer still has to work out why a bin crossing the clipping threshold can be handled by the mass above it. At growth factor two, the crossing bin has at most the mass already assigned. Each earlier unit contributes the full threshold before compression and at most half that threshold to the comparison at half the threshold. That surplus pays for the crossing bin. A separate comparison with the preceding bin handles the second moment. Showing this calculation would address a specific obstacle independent of the notation.

[fmZM](https://openreview.net/forum?id=9LOd0o5L5x&noteId=YzclEQsxy8) values the matching lower bound and independently checked synthetic baseline, but wants a learning application with real data. 487N sharpens the request. What process makes the bound unavailable at design and reliable later? Theorem 3 (p. 5) shows why that matters. On a geometric family, selecting one bit per known level costs a constant factor. Repeating one fixed bit can cost exponentially more, while a known schedule of different bits costs only a linear factor in the number of scales. A deployment with a shared observation index may already permit that schedule.

## A comparison that survives rejection

The [chair](https://openreview.net/forum?id=9LOd0o5L5x&noteId=AW93bQnVu8) notes the possible value of the construction and the absence of a rebuttal. Tables 4 and 12 (pp. 24, 30) are a sharper lesson than the clean comparison alone. At 146 outputs on the dense 64-scale pair, a design tuned to 90% of the overlap boundary and refined for clean information retains essentially everything at its target. Its worst tested robust retention is 0.00001707 versus 0.96362 for the reusable encoder. These are synthetic information ratios on a grid. Deployment errors were calculated from the laws (p. 29). When evaluating a representation for reuse, specify exactly what the decoder will learn later and include a design optimized for one plausible future use.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [e6wE](https://openreview.net/forum?id=9LOd0o5L5x&noteId=S3z8Rf4rKS) | 50 | mixed | The motivation concern is understandable. The growth factor is supplied and speculation about author effort adds little evidence. |
| [fmZM](https://openreview.net/forum?id=9LOd0o5L5x&noteId=YzclEQsxy8) | 60 | substantive | Recognizes the bound and asks what learning problem the synthetic result informs. Application relevance remains unresolved. |
| [487N](https://openreview.net/forum?id=9LOd0o5L5x&noteId=QN4x4owen1) | 60 | mixed | Reconstructs the approach and identifies a hard-to-follow threshold-crossing case. Most criticism is expository. |

<!-- checked pages=1-36 reviews=all discussion=all -->
