# When Does Query-Aware Quantization Help? From Redundancy In-Distribution to Gains in Multimodal Retrieval

Coverage | Paper: pp. 1–11, all extracted text including references and appendices. Figure 1 on p. 5 refers to fuller panels in a supplement. I could check only the printed summary, not those additional plots | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · KMsf0LA5JG](https://openreview.net/pdf?id=KMsf0LA5JG) · [Reject](https://openreview.net/forum?id=KMsf0LA5JG&noteId=3bUSmQD9Q2)

## How much information does a task-aware calibration set add?

The paper asks when a retrieval index should spend calibration effort on queries. For a fixed database vector and residual r independent of the test query q, expected squared error in the dot product is exactly rᵀHr with H = E[qqᵀ]. [Theorem 1, p. 3](https://openreview.net/pdf?id=KMsf0LA5JG#page=3) establishes that identity. Actual neighbors are selected by their score relative to *other* vectors. The tail argument [p. 11](https://openreview.net/pdf?id=KMsf0LA5JG#page=11) bounds a perturbation exceeding a fixed threshold for a fixed pair. It does not convert smaller database-average reconstruction error into monotonically higher Recall@10, especially where many top-k margins are tiny.

[Sections 2–4, pp. 4–7](https://openreview.net/pdf?id=KMsf0LA5JG#page=4) compare leading query and data subspaces and check local query structure against shuffled assignments and independent halves. Global TAQ scales the eigenbasis by square-root eigenvalues and allocates bits from those eigenvalues again. LQ-PQ holds OPQ rotation and inverted-file routing fixed, groups coarse cells, shrinks each local query estimate toward the global one, and changes the metric used for residual codebook training.

## Three levels of evidence

1. **Repeatable structure.** MS-MARCO local split-half alignment is 0.679 versus 0.542 after shuffling. This says the estimate contains information about location. A separate test must establish whether the information improves a decision.
2. **Increment over an equally local alternative.** [Table 2, p. 8](https://openreview.net/pdf?id=KMsf0LA5JG#page=8) reports Recall@10 of 0.7650 with standard OPQ+IVFPQ, 0.7801 with unweighted local codebooks, 0.7975 with local data weighting and 0.7987 with local query weighting. The last increment is 0.12 percentage points with p = 0.20. Its value remains unresolved. On SIFT local query weighting loses to local data weighting at both rates. [Table 1, p. 6](https://openreview.net/pdf?id=KMsf0LA5JG#page=6) has an especially good implementation check. At the allocation floor two algorithms should coincide. Apparent recall 0.580 against 0.546 becomes 0.580 against 0.579 inside one harness.
3. **Transfer of the proposed rule.** At 200 bits on Yandex Text2Image [Table 3, p. 8](https://openreview.net/pdf?id=KMsf0LA5JG#page=8), LQ-PQ beats its data control by 1.48 points, while TAQ scores 0.3427 versus standard OPQ's 0.2721. The exhaustive raw-encoding gap is 1.4 points. That control changes routing and residual coding together. At 100 bits local data weighting wins.

## Reviewer verdict and a sharper test

- [5wda](https://openreview.net/forum?id=KMsf0LA5JG&noteId=BguX2VOJbV) valued the shared implementation and unweighted control but flagged QUIP and prior grouped query matrices, unclear presentation, missing ablations, practical costs and broad priority claims. The reviewer identifies double weighting. [Page 4](https://openreview.net/pdf?id=KMsf0LA5JG#page=4) itself acknowledges roughly squared eigenvalue emphasis. Success or failure there tests that particular recipe.
- [U1ZZ](https://openreview.net/forum?id=KMsf0LA5JG&noteId=5oHp6Zir7X) praised reporting negative results and requested APQ/AOPQ, same-modality domain shifts, separate transformation and allocation tests and measured recall–latency curves. The abstract's matched memory and search claim exceeds matching code length. Count regional codebooks, construction of multiple lookup tables and variable-width access. [Page 9](https://openreview.net/pdf?id=KMsf0LA5JG#page=9) discloses roughly a hundredfold prototype throughput gap, with implementation language also changing.
- [SPFn](https://openreview.net/forum?id=KMsf0LA5JG&noteId=k4FTs6T7BR) asked where query–data mismatch enters the theorem and for broader validation. The database appears in the averaged objective but no mismatch condition follows. Even the diagnostic compares uncentered query moments with **centered** data covariance on a 100K database sample [p. 4](https://openreview.net/pdf?id=KMsf0LA5JG#page=4), despite the parallel second-moment definition on p. 3 and the abstract's queries-only wording. The [chair](https://openreview.net/forum?id=KMsf0LA5JG&noteId=RIpLUl6CXF) concurs and records no replies.

**For PTQ**, hold grouping and calibration size fixed. Cross metric transformation on/off with adaptive allocation on/off. Add a data-only substitute to the strongest arm. Freeze a threshold for predicting its defeat, then test on new shifts at several budgets. Reproducibility of a signal and added decision value require different controls.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5wda](https://openreview.net/forum?id=KMsf0LA5JG&noteId=BguX2VOJbV) | 60 | mixed | Identifies specific prior grouped-query work and missing isolation. Several additional requests concern presentation. |
| [U1ZZ](https://openreview.net/forum?id=KMsf0LA5JG&noteId=5oHp6Zir7X) | 70 | substantive | Distinguishes a same-modality shift from the original transfer and asks to separate the transform and allocation. |
| [SPFn](https://openreview.net/forum?id=KMsf0LA5JG&noteId=k4FTs6T7BR) | 70 | substantive | Traces the claimed distribution mismatch into the theorem and asks where it is represented. Directly checkable against the objective. |

<!-- checked pages=1-11 reviews=all discussion=all -->
