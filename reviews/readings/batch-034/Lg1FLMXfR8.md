# Order-Marginalized Generation of Semantic and Collaborative IDs for Generative Recommendation

Coverage | Paper: pp. 1–24, all extracted text including references, through Appendix J. Linked rebuttal graphics were outside the note text | Reviews: 3/3 | Discussion: 13/13 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Lg1FLMXfR8](https://openreview.net/pdf?id=Lg1FLMXfR8) · [Reject](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=l9d58OyQcX)

## Three places where order matters

LatticeRec predicts a user's next item through two three-code identifiers derived from text and collaborative embeddings. Each residual quantizer has an internal order, but the two chains can interleave 20 ways. [§§3.1–3.2](https://openreview.net/pdf?id=Lg1FLMXfR8#page=4) fix the next-step distribution given the two revealed prefixes. This assumption permits exact addition of incoming probability mass at 16 states for a known target. An unrestricted decoder could use arrival order too. [§3.4](https://openreview.net/pdf?id=Lg1FLMXfR8#page=6) prunes states at inference, making the search approximate.

[Proposition 2 and Appendix D](https://openreview.net/pdf?id=Lg1FLMXfR8#page=16) distinguish marginal likelihood training from uniform supervision over paths. At λ = 1 the marginal term drops out of the loss. [Table 9](https://openreview.net/pdf?id=Lg1FLMXfR8#page=20) selects that endpoint for Instruments and Games and 0.6 for Steam, explaining the Steam main score of 0.0544 versus the controlled 0.0535 at λ = 1. This makes training with all paths, posterior weighting and summing paths during decoding three different claims.

## Corrections and changes of mind

- [sNex](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=ofkuRzyyya) asks about restricted expressivity, the uniform prior, fixed-order strength and beam loss. [The authors](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=eqZaKBw9lp) concede restricted continuations and expand the validation-selected fixed-order sweep. NDCG at ten improves by 0.0007 and 0.0006 on Instruments and Steam, and 0.0003–0.0006 across three Games seeds. Avoiding 20 training runs is useful if the alternative is an exhaustive search. [The second answer](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=rANbxP4Ao5) distinguishes uniform gradient weights from uniform probabilities and reports exact rescoring on the same candidates. [sNex retains the score](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=K8TzcYINN3).
- [7vey](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=uZeXiKGY0Y) catches an actual labeling error. [The correction](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=E37GpWHK0O) says 0.0519 in [Table 2](https://openreview.net/pdf?id=Lg1FLMXfR8#page=7) uses a single fixed interleaving on the trained model. The 0.0527 in [Table 4](https://openreview.net/pdf?id=Lg1FLMXfR8#page=9) takes the best path per item. Invalid catalog transitions are removed without renormalizing. Early termination therefore gives an upper bound on that prefix's full contribution. [The objective reply](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=xBNXYYBCNt) disclaims pure marginal training superiority. [The cost and ablation reply](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=7MZCPUaGad) matches parameters and path supervision, yet equal beam widths retrieve 493.0 versus 113.8 distinct Games items with and without sharing. State representation and search breadth remain confounded. Peak memory is 35.71 vs TIGER's 23.93 GiB. [7vey raises the score](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=2cDcvnOCyU) but contrasts weak beam-time scaling with their own experiments. [The authors clarify](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=khzTxrgjYe) that timing divides elapsed time by processed examples. Their 99.39% Games overlap is now described as full-catalog, whereas the initial experiment explicitly fixes retrieved candidates. Confirm the denominator before inferring retrieval coverage. [Appendix J](https://openreview.net/pdf?id=Lg1FLMXfR8#page=24) already explores three views against six block orders.
- [ojgG](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=dmoxbWY4vB) requests fixed-candidate rescoring, budget-matched sampling and evidence that path concentration hurts. [The response](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=F4jQU2RCyI) finds median retained probability around 69–74% yet over 99% top-ten agreement among survivors. On Games, spending 3.15 GPU-hours on extra random updates or 3.59 on three sampled paths reaches 0.0523 or 0.0525, versus 0.0536 in 3.08 hours. [The reselection experiment](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=4XaP6nFDdd) fixes candidates and view probabilities. Replacing code scores alone raises Instruments from 0.0291 to 0.0296. Reselecting paths raises it to 0.0326. This challenges a pure scoring explanation under this hybrid test. [The reviewer maintains the rating](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=HXeiX7I4LO).

## Implication for PTQ

The [chair](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=z0hshWeTwl) credits the additional controls but weighs the small fixed-order margin and uniform endpoint heavily. Separate calibration, ranking among retained choices and coverage of the search. A large numerical perturbation can preserve ranking among survivors while excluding the right item before scoring. Measure each stage against its own reference, and report both single-request latency and batched throughput.

[The authors disclose](https://openreview.net/pdf?id=Lg1FLMXfR8#page=10) AI assistance for language polishing only.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer sNex](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=ofkuRzyyya) | 60 | substantive | Distinguishes model-specific exactness from general path merging and asks for cross-set order checks. The follow-up provides no rationale for retaining the score. |
| [Reviewer 7vey](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=uZeXiKGY0Y) | 80 | substantive | Matches two purportedly equivalent ablations, elicits a correction, updates the rating and draws on personal beam experiments to clarify batching. The personal setup is unspecified. |
| [Reviewer ojgG](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=dmoxbWY4vB) | 70 | substantive | Prescribes fixed-candidate rescoring and comparable compute and identifies how shared states complicate collapse claims. No detail on the final judgment. |

Additional thread records · [Authors 15](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=khYvESF3f0) · [Authors 16](https://openreview.net/forum?id=Lg1FLMXfR8&noteId=oTgXBXgSDa)

<!-- checked pages=1-24 reviews=all discussion=all -->
