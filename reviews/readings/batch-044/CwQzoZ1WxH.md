# Breaking the MoE LLM Trilemma — Dynamic Expert Clustering with Structured Compression

Coverage | Paper: pp. 1–11, all extracted text including references. The rank curves attributed to an appendix on p. 5 are absent from these eleven pages. Rebuttal extensions are separate notes | Reviews: 5/5 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · CwQzoZ1WxH](https://openreview.net/pdf?id=CwQzoZ1WxH) · [Reject](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=INmsXbpsE3)

## Co-design with several possible explanations

The proposal regroups experts during training using cosine similarity of weights and of moving-average routed inputs. A group shares a mean base, specialists retain low-rank deltas, and a learned router chooses a group before choosing experts. [Sections 3.1–3.4, pp. 4–7](https://openreview.net/pdf?id=CwQzoZ1WxH#page=4) add mixed precision and prefetching. The intended interaction is that the same grouping improves compressibility, balances traffic and reduces communication. Equal numbers of experts per group alone cannot ensure equal token demand.

[Tables 1–3](https://openreview.net/pdf?id=CwQzoZ1WxH#page=8) show a genuine trade-off. Against Switch-Top2 the main model goes from 875M to 188M parameters and 8.9 to 10.2 thousand tokens/s on GLUE, losing 1.6 points. On [WikiText-103](https://openreview.net/pdf?id=CwQzoZ1WxH#page=9) peak memory drops from 33.1 to 19.2 GB while perplexity rises from 24.5 to 26.8. Check even the worked compression example. [Equation 8](https://openreview.net/pdf?id=CwQzoZ1WxH#page=5) yields 8/(1 + 256/4096) ≈ 7.53 for the stated square matrices, versus 6.6 in prose. The main configuration uses four experts per group. With four full matrices replaced by one full base plus residuals, compression of that component must be below 4×. The reported whole-model ratio of 875/188 ≈ 4.65 requires additional architectural differences or different counting conventions.

## Where the reviews become diagnostic

- [uaS1](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=6gZQfgXZFL) wants external balance controls, scale, differentiation from adapter methods and actual uses of Equation 1's coefficients. [New GLUE comparisons](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=jo84lk6ulf) assign load coefficients of variation of 0.05 to a dense model and 0.28 to Expert Choice. [The second reply](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=hsmrCQlyp3) associates objective weights with architectural choices without showing an update. [The reviewer returns](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=V5e9an6jwJ) to ask what population the dense statistic even measures and how fixed expert capacities produce imbalance. Both questions remain open. Also, 0.36 divided by 0.12 is three, and a coefficient of variation is distinct from variance.
- [Humj](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=VtSi6rEK2k) endorses joint design while asking for precision and rank sweeps, topology, confidence intervals and failure behavior. No direct response to this report appears. The [three-seed results elsewhere](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=OX1nWRTrW4) give 85.1 ± 0.2 versus 83.5 ± 0.2. Those standard deviations strengthen the need to state the quality concession. Precision alternatives and topology remain untested here.
- [wcWz](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=gznRKxODqi) asks for exact precisions, inactivity intervals, modern delta baselines and the algebra of reuse. The [reply](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=zU88mZHHM1) specifies INT4 on both factors, FP16 base/router and three idle steps. It repeats the shared-input argument for the down projection. But after expert-specific gating the inputs hᵢ differ. Caching the base does not make its outputs identical. If only a weighted sum is needed, distribute the shared linear map over that sum and measure the required reductions.
- [NWQk](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=4qyJ3iBpkJ) identifies prior hierarchical routing. [A static-group comparison](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=s1R9hPaauB) offers evidence for adaptation, 83.5 versus 82.0 GLUE, and [larger experiments](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=IE7HAIVqol) expand scope. [The follow-up](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=meedOKBZ4O) still asks how prototypes track reassignment, what happens under severe imbalance and how to choose group count, interval and similarity weights.
- [c1m2](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=UZvgtvfGmR) requests a quality-constrained frontier and domain-shift and freezing tests. [Additional experiments](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=cwQwYIBxo2) vary training data across some comparisons. [The frontier](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=J4DfswBNub) spans 83.8–85.1 GLUE. [Freezing](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=OX1nWRTrW4) costs 0.7 points. Recheck the claim of 12% lower memory against the printed 210 versus 31.8 GB.

[The chair](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=TuwLI9mxu0) credits the expansion but retains balance validity, sensitivity and novelty concerns. [Rejected](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=INmsXbpsE3).

## What survives

Before comparing methods, hand-route a tiny balanced batch, a concentrated batch and a batch with dropped tokens. Log requested and served assignments separately. Fix the metric's unit, time window and expected null for each router. If those controls fail, more benchmarks cannot validate a balancing mechanism.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer uaS1](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=6gZQfgXZFL) | 80 | substantive | Anticipates group concentration and checks new numerical claims against two baselines with known structural constraints. No reply resolves the anomalies. |
| [Reviewer Humj](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=VtSi6rEK2k) | 60 | substantive | Checks the parity claim against several individual tasks and asks for downstream rank sensitivity. Leaves the counts unchecked. |
| [Reviewer wcWz](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=gznRKxODqi) | 70 | substantive | Expands the gated MLP to identify the exact point where common inputs cease to exist. The answer never resolves that distinction. |
| [Reviewer NWQk](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=4qyJ3iBpkJ) | 70 | substantive | Separates prior hierarchical routing from adaptive clustering and revisits prototype updates and severe imbalance after new runs. |
| [Reviewer c1m2](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=UZvgtvfGmR) | 60 | substantive | Requests fixed-quality comparisons and a frozen-group control. Does not audit the resulting tables in the archived thread. |

Additional thread records · [Area Chair aLjQ 14](https://openreview.net/forum?id=CwQzoZ1WxH&noteId=4XqqdLcdJT)

<!-- checked pages=1-11 reviews=all discussion=all -->
