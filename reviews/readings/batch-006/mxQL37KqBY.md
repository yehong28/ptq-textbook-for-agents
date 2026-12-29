# Loopy — Low-Bit Quantization Framework for Looped Language Models

Coverage | Paper: pp. 1–31, all extracted text including references and appendices. On pp. 23–28 only figure captions and page numbers are extractable | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · mxQL37KqBY](https://openreview.net/pdf?id=mxQL37KqBY) · [Reject](https://openreview.net/forum?id=mxQL37KqBY&noteId=14x934XKIu)

## What can safely be reduced during a search?

When a model calls a shared block repeatedly, a configuration that looks safe on the first call can change later inputs to that same block. [Loopy](https://openreview.net/pdf?id=mxQL37KqBY#page=4) shares transformed weights over calls. It varies channel-scaling powers, signed Hadamard seeds and supported block sizes. Every screening run unrolls to deployment depth. [Algorithm 1](https://openreview.net/pdf?id=mxQL37KqBY#page=6) instead saves cost by dropping weak candidates while increasing the common set of calibration windows and reusing earlier scores.

The most useful argument is [Appendix C.3](https://openreview.net/pdf?id=mxQL37KqBY#page=18). In a two-coordinate contraction with decay factors 0.9 and 0.1, an error half the size repeated in the slow direction can overtake one in the fast direction by step four. The explicit example proves possibility. The [regret bound](https://openreview.net/pdf?id=mxQL37KqBY#page=19) separates window error from changes in pairwise losses across depths. Full-depth evaluation sets the latter to zero. It gives no certificate on the former or on test generalization.

[Fig. 17](https://openreview.net/pdf?id=mxQL37KqBY#page=31) is an important restraint. Among twenty configurations, the same one wins WinoGrande at depths one and four. Some ranks change yet the decision can stay identical. The more relevant [fixed-deployment experiment](https://openreview.net/pdf?id=mxQL37KqBY#page=15) finds perplexity improving from 12.83 to 11.41 on Ouro-1.4B W4A4, versus just 9.98 to 9.79 on Huginn W4A8 at selection costs of 847.3 to 3164.7 seconds. [Fig. 7](https://openreview.net/pdf?id=mxQL37KqBY#page=16) uses one run per setting. Separately, [Fig. 6](https://openreview.net/pdf?id=mxQL37KqBY#page=8) evaluates screening over ten calibration draws, claiming 4.2× and 3.5× less calibration time than exhaustive search.

## What the comparison still leaves open

- [Mnsj](https://openreview.net/forum?id=mxQL37KqBY&noteId=lkzZUiXcGe) wanted pool counts, retention schedules, why simple search beats learned methods, whether adaptations use final-depth loss, and when inference-depth changes force reselection. [Appendix B](https://openreview.net/pdf?id=mxQL37KqBY#page=15) specifies transform families, but expressly allows unequal calibration compute and activation symmetry despite the broader matching language in §4.1. The illustrative twenty-candidate ranking does not identify every search schedule. A full calibration-depth by test-depth grid would price reuse.
- [vb5L](https://openreview.net/forum?id=mxQL37KqBY&noteId=s2dp0aLnm9) credited the preserved execution depth and shared weights but requested random and fixed choices, scale-only and rotation-only controls, larger checkpoints and a mapping from accuracy to serving configurations. On Ouro-1.4B W4A4, LAMBADA accuracy is 55.81 in [Table 6](https://openreview.net/pdf?id=mxQL37KqBY#page=13) and 45.97 for BF16 KV in [Table 7](https://openreview.net/pdf?id=mxQL37KqBY#page=14). Different WikiText normalization and exclusion of MMLU explain why those metrics differ across protocols. They cannot explain a change in this individual task. [Appendix D](https://openreview.net/pdf?id=mxQL37KqBY#page=21) reports group-128 Loopy timing versus group-32 quality, a different offline configuration, and integer-path discrepancies. A valid deployment point still needs memory, latency and accuracy for one verified checkpoint.
- [QNPL](https://openreview.net/forum?id=mxQL37KqBY&noteId=C6trYniRBG) accepted the empirical observation while questioning how much of the advantage derives from adapting the baselines. The [main results](https://openreview.net/pdf?id=mxQL37KqBY#page=7) include catastrophic adaptation failures, a published LoopQ comparison and a Recurrent-Llama W4A4 case where SpinQuant wins. These make within-implementation comparisons especially valuable.

The [chair](https://openreview.net/forum?id=mxQL37KqBY&noteId=tQEezcjUr8) reports added ablations and corrected search-implementation inconsistencies but remains unconvinced on attribution, scale and rigor. No author replies are archived here to verify those corrections.

## Retain decision regret as the test

On a small exhaustive pool, pair shallow and full-depth screens at the same measured time. Record how often each discards all near-optimal candidates and the resulting held-out loss penalty. Compare a fixed default and random draws. If rankings move but selected losses barely do, spend the saved compute on representative windows or a broader candidate space.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Mnsj](https://openreview.net/forum?id=mxQL37KqBY&noteId=lkzZUiXcGe) | 60 | substantive | Requests actual pool and survival counts and checks whether competitors use the final-depth objective. No replication visible. |
| [vb5L](https://openreview.net/forum?id=mxQL37KqBY&noteId=s2dp0aLnm9) | 70 | substantive | Holds the quantization implementation fixed while separating scaling, rotation, depth scoring and progressive screening. |
| [QNPL](https://openreview.net/forum?id=mxQL37KqBY&noteId=C6trYniRBG) | 60 | substantive | Identifies baseline adaptation as a possible source of the margin in collapsed cases. Limited independent evidence on the implementation. |

<!-- checked pages=1-31 reviews=all discussion=all -->
