# Beyond Average Success — Outcome Reversals and Delayed Divergence in Quantized Vision-and-Language Navigation

Coverage | Paper: pp. 1–22, all extracted text including references and appendices. Three archived reviews despite four scores cited by the chair | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · JwPObstJCQ](https://openreview.net/pdf?id=JwPObstJCQ) · [Reject](https://openreview.net/forum?id=JwPObstJCQ&noteId=ycym9j7LA5)

## Count both directions of change

[Figure 1 and Table 1, pp. 2–4](https://openreview.net/pdf?id=JwPObstJCQ#page=2) ask what survives a replacement when the task average barely changes. Compressing 196 StreamVLN decoder projections to group-64 INT4 on R2R-CE loses 171 previously successful instructions and gains 169. Their difference over 1,839 instructions gives −0.11 percentage points, their sum 18.5% outcome turnover. Sequences change for 87.0%. Among 1,036 previous successes, roughly one in six is lost. Whether these losses matter more than gains depends on deployment commitments.

A mean path-length difference of 0.028 m coexists with mean endpoint separation of 2.406 m. The latter has no sign for progress toward the goal. [Appendix B, pp. 14–16](https://openreview.net/pdf?id=JwPObstJCQ#page=14) preserves route clusters within scenes. The 98.33% interval for success difference spans −2.58 to +2.39 points. No equivalence margin was set. On a separate English RxR subset, losses exceed gains by 34 of 1,024. Treat 26 unreachable endpoints as double failures for success and exclude them from metrics requiring finite distances.

## Why the intervention is stronger than the average

Fixed teacher inputs in one BF16-derived population show numerical shifts with zero queue changes across 1,823 events. Current-only and history-only substitutions change first actions at 2.44% and 2.49% on a *different* W4-derived population. [Appendix C, pp. 17–18](https://openreview.net/pdf?id=JwPObstJCQ#page=17) shows why overlapping instruction IDs cannot match observed states across calls and software branches. In a complete cohort under prescribed future inputs, disagreement attenuates from 2.37% to 0.334% over four calls.

[Section 6, p. 7](https://openreview.net/pdf?id=JwPObstJCQ#page=7) and [Appendix D.2, pp. 19–21](https://openreview.net/pdf?id=JwPObstJCQ#page=19) go further. A W4 shadow consumes reference tokens and observations but executes no actions. Substitute its incoming KV history into BF16 generation, enforce the reference execution queue after generation, retain the branch's own updated state, then continue in BF16. KV storage stays BF16 throughout. The unchanged branch with the same queue override reproduces all 128 episodes. Sixteen altered-history branches diverge one to five calls later, with one success gain and zero losses. Median separation at eight actions is zero. Delayed divergence, accumulation of numerical error and harm are three distinct claims.

## What the reviewers would test next

- [YNZS](https://openreview.net/forum?id=JwPObstJCQ&noteId=rfYiY8FP42) accepted the instability evidence but asked for meaningful failures, mitigation, transfer to manipulation and the efficiency trade. Specify which route deviations carry cost before analysis. Even among successes a detour may matter. On this hardware [Tables 4 and 14](https://openreview.net/pdf?id=JwPObstJCQ#page=9) and [Appendix E](https://openreview.net/pdf?id=JwPObstJCQ#page=22) show static FP8 StreamVLN taking 0.72× the BF16 time per fixed call yet 1.02× per episode. NaviLLM W4 cuts allocated memory while measured device use rises from 14,327 to 15,085 MiB.
- [L5mT](https://openreview.net/forum?id=JwPObstJCQ&noteId=RUtE59AuNE) praised queue control and asked for a margin-based bound, aligned trajectory timelines, lost-success clusters and real navigation. A top-two gap can protect an immediate choice against bounded score error. Later calls need their own margin and state-drift information. Start with STOP decisions. [Page 15](https://openreview.net/pdf?id=JwPObstJCQ#page=15) counts 184 W4 stops against BF16 movement versus 67 in reverse on NaviLLM. Join those to gains and losses before alleging harm.
- [H9Tv](https://openreview.net/forum?id=JwPObstJCQ&noteId=TU99KaJW0o) identified Dutta et al. as precedent for cancellation and margin sensitivity. The stronger contribution is delayed divergence with execution held fixed. The reviewer separates incoming KV, newly emitted tokens and resulting history, and asks how the original 256 events were selected. Hash selection of 128 within inspected routes answers only the second sampling stage.

The [chair](https://openreview.net/forum?id=JwPObstJCQ&noteId=s1cY2LK1AL) reports added token replay, theory, visuals and positioning but still questions carrier identity and simulated scope. No rebuttal appears here. The chair lists four scores while the archive contains three reviews. **Replicate on fresh routes**, preselect call positions, lock execution, then separately fix generated tokens and restore individual state buffers. Log first divergence and the eventual task cost for each intervention.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [YNZS](https://openreview.net/forum?id=JwPObstJCQ&noteId=rfYiY8FP42) | 60 | substantive | Asks which failures matter to the application and what the efficiency trade buys. No independent trial. |
| [L5mT](https://openreview.net/forum?id=JwPObstJCQ&noteId=RUtE59AuNE) | 70 | substantive | Connects queue handling to aligned trajectory comparisons and asks for conditional failures and a margin check. |
| [H9Tv](https://openreview.net/forum?id=JwPObstJCQ&noteId=TU99KaJW0o) | 60 | substantive | Locates a close precedent for cancellation and margin sensitivity. The empirical distinction needs its own validation. |

<!-- checked pages=1-22 reviews=all discussion=all -->
