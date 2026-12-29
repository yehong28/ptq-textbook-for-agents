# TailAlloc — Allocating the KV Cache by Tail-Risk Contribution, Not Standalone Risk

Coverage | Paper: pp. 1–54 of 54 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=ldBuJmMLzK#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ldBuJmMLzK) · [Chair](https://openreview.net/forum?id=ldBuJmMLzK&noteId=VeT7IYhEql) · [Reject](https://openreview.net/forum?id=ldBuJmMLzK&noteId=rUqZGZcPbx)

## Whose worst queries count?

A head with large errors on easy queries may contribute very little on the queries where many other heads fail. TailAlloc asks whether spending a fixed number of cache slots on those joint failures improves generation. It measures the worst fraction of the sum of local attention errors across layer and KV-head pairs. It then estimates each pair’s average contribution on the same bad queries. Regression shares information across queries since the top 1% of 512 observations amounts to roughly five observations, sometimes clustered. Recomputing the tail after reallocating slots changes the next allocation (pp. 4–6, 49–51).

One correction to Eq. 3 matters. Comonotonicity suffices for equality but is unnecessary at a fixed tail level. Consider two equally weighted lists of errors on the same twenty queries, both running from 1 to 20 except that the second swaps the first two values. The worst 5% coincide, so the tail averages add exactly despite reversed rankings below the cutoff. The narrower calculation under an elliptical law in Proposition 1 still helps explain a discrepancy. Neither identity guarantees that this sum predicts generation errors.

## Three reasons to demand the matched comparison

[zaPJ](https://openreview.net/forum?id=ldBuJmMLzK&noteId=2Uixc6gzx2) separates the exact greedy step on a separable relaxation from the heuristic outer loop. The 140 settings transform six captured histories on 7B and 8B models. In each, the three disjoint windows come from one generation and the replay holds history fixed (p. 6). All six reliably negative rows in the fixed-recipe block bootstrap come from the same capture at the 99% level (p. 50). More independent histories would tell us something additional parameter settings cannot.

[trEb](https://openreview.net/forum?id=ldBuJmMLzK&noteId=duCxwRg5rf) asks for the original LU-KV comparator and task comparisons across compression ratios and token selectors. SepAlloc shares the solver and isolates the objective change. Matching the original system addresses a separate deployment question. Appendix F.2 actually runs the key matched pair. On RULER-4096, changing the objective gains 0.15 points with a paired 90% interval of −0.52 to +0.83, although TailAlloc beats uniform by 2.59. The larger headline separable arm uses a different fitting window (pp. 25–26).

[HZA8](https://openreview.net/forum?id=ldBuJmMLzK&noteId=Xaq7rJoyNh) asks how to choose calibration data without task evaluation. The most instructive answer is already on pp. 41–42. At fixed four-level budget choices, calibrating on RULER text beats book calibration by 9.55 percentage points of relative proxy reduction on RULER. It **loses 2.53 task points**. This tests corpus matching on a single pair. It gives no general reason to choose novels.

The [chair](https://openreview.net/forum?id=ldBuJmMLzK&noteId=VeT7IYhEql) recommends rejection because even the one LongBench comparison favorable under both refusal rules goes against the proxy. No author reply is archived. trEb questions AI writing and flags ethics without further explanation. Page 10 discloses extensive agent participation in hypotheses, proofs, experiments, interpretation and writing, with human direction and approval. Recomputing numbers from data can check transcription while leaving the equality claim and choice of estimand open. The disclosure concerns the research team, independently of who wrote any review.

## Treat inability to run as an outcome

In capture s0003 the two allocations fail to run on 70 versus 9 LongBench items. Dropping failures yields +3.67 points and charging zero yields −0.13 (p. 38). Publish paired performance where both execute alongside coverage and the deployed fallback score. A minimum layer constraint may change the comparison itself. The strongest contribution here is a measured counterexample to a plausible calibration rule.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [zaPJ](https://openreview.net/forum?id=ldBuJmMLzK&noteId=2Uixc6gzx2) | 60 | substantive | Distinguishes six independent histories from grid expansion and questions outer optimality. Leaves the particular failure cluster unexamined. |
| [trEb](https://openreview.net/forum?id=ldBuJmMLzK&noteId=duCxwRg5rf) | 60 | mixed | Separates the original LU-KV comparison from objective ablation and proposes task sweeps. Understates existing matched evidence and gives no specific ethics rationale. |
| [HZA8](https://openreview.net/forum?id=ldBuJmMLzK&noteId=Xaq7rJoyNh) | 70 | substantive | Connects the sign reversal under domain matching to a practical selection dilemma. Total error over all queries would itself require a link to task value. |

<!-- checked pages=1-54 reviews=all discussion=all -->
