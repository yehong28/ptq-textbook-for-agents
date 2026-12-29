# EvoPress — Towards Optimal Dynamic Model Compression via Evolutionary Search

Coverage | Paper: pp. 1–34, all extracted text including references, including revision additions in C.2, G and H. Figure colors and some equation symbols are lost | Reviews: 4/4 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · kWtP5ZOErR](https://openreview.net/pdf?id=kWtP5ZOErR) · [Reject](https://openreview.net/forum?id=kWtP5ZOErR&noteId=wSvFDnoC8M)

## What the search buys

For a fixed model budget, where should the next bit or intact block go? The authors cache independently compressed layers and evaluate whole assemblies using KL divergence from the dense model. [Table 1, p. 2](https://openreview.net/pdf?id=kWtP5ZOErR#page=2) motivates paying that cost. The caption says a strict increase in blocks removed on Llama 3 8B improved Wiki2 perplexity from 188.01 to 24.39 and C4 from 147.25 to 35.53. The following sentence muddles the direction of removal. The example challenges monotone degradation. It leaves open how accurate a linear ranking is **locally**, near the configurations the search will visit.

[Algorithm 1, p. 5](https://openreview.net/pdf?id=kWtP5ZOErR#page=5) generates budget-preserving swaps, eliminates weak offspring on small token batches, then admits the parent in the final comparison. [Table 3, p. 10](https://openreview.net/pdf?id=kWtP5ZOErR#page=10) gives a meaningful GPTQ result. At three bits on Llama 3 8B, Wiki2 drops from 12.19 uniform to 7.49, and mean zero-shot accuracy goes from 60.2 to 64.3. On Phi 3 Medium C4 the change is just 9.05 to 9.00. Swapping only between equal-sized projections restricts what the search can reach. The [sparsity comparison, p. 8](https://openreview.net/pdf?id=kWtP5ZOErR#page=8) uses the dynamic-programming component of SPDY without its later search stage.

## Why the recommendation split

[Reviewer X4pg](https://openreview.net/forum?id=kWtP5ZOErR&noteId=ER40cv0QuG) objected that the theorem analyzes a linear function and that Table 2 covers only 70% sparsity. The [reply](https://openreview.net/forum?id=kWtP5ZOErR&noteId=6Kbid3Rskd) correctly directs readers to [Tables 13–14, pp. 30–31](https://openreview.net/pdf?id=kWtP5ZOErR#page=30) for 50% and 60%. It defends linear fitness as a standard benchmark and an assumption also made by competing methods. That justifies studying the benchmark. It cannot explain superiority when the assumption breaks. [Theorem 1, p. 6](https://openreview.net/pdf?id=kWtP5ZOErR#page=6) concerns expected generations on a fixed-cardinality binary linear objective under a bound on offspring count. The [proof, pp. 17–23](https://openreview.net/pdf?id=kWtP5ZOErR#page=17) sets aside noisy minibatch decisions. In the extraction the last drift display on [p. 22](https://openreview.net/pdf?id=kWtP5ZOErR#page=22) lower-bounds next minus current inversions positively where a decrease is needed. Check the sign against the definition on p. 18 before reusing it.

[Reviewer wUQk](https://openreview.net/forum?id=kWtP5ZOErR&noteId=rZFj3KY8IT) wanted a schematic and evidence of transferable tuning. The [response](https://openreview.net/forum?id=kWtP5ZOErR&noteId=TBNTjgUbqZ) added [Figure 15](https://openreview.net/pdf?id=kWtP5ZOErR#page=34), identified a shared mutation distribution and explained the task-specific schedules in [Table 8](https://openreview.net/pdf?id=kWtP5ZOErR#page=26). A common mutation rule has broader support than a fixed screening schedule.

[Reviewer jZST](https://openreview.net/forum?id=kWtP5ZOErR&noteId=CdMeLKw6Qy) recognized random coordinate search under a different name and asked what depends on evolutionary machinery, how many stages help, and whether a single incumbent gets stuck. The [reply](https://openreview.net/forum?id=kWtP5ZOErR&noteId=oU4djqsJ5I) acknowledged the overlap, explained unit steps and two versus three selection stages, and supplied [joint pruning and quantization](https://openreview.net/pdf?id=kWtP5ZOErR#page=33). That run improves on initialization under alternating updates with one width per block. The [follow-up](https://openreview.net/forum?id=kWtP5ZOErR&noteId=Rd1jZoglna) accepted this as promising in a simplified space. A matched coordinate baseline remains valuable.

[Reviewer yr9o](https://openreview.net/forum?id=kWtP5ZOErR&noteId=IdK7QnnfIh) requested run variation and a bridge to realistic objectives. The [16-run test](https://openreview.net/forum?id=kWtP5ZOErR&noteId=e7b5oznkGQ) reports C4 33.82 ± 0.61 SD at 70% sparsity on Llama 3 8B against OWL's 52.32. This establishes repeatability for one variant, with no comparable baseline seed distribution. The [second answer](https://openreview.net/forum?id=kWtP5ZOErR&noteId=Z48bxy0ULI) points to reaching the optimum in six generations among 8,008 paired deletion configurations. The [reviewer welcomed both](https://openreview.net/forum?id=kWtP5ZOErR&noteId=ybgeVDqzUW). The [chair](https://openreview.net/forum?id=kWtP5ZOErR&noteId=dQnYykdPVC) still weighted the theory gap heavily in rejecting, alongside transfer and comparison concerns.

## A reusable experiment

On that enumerable problem fit additive scores on a subset, then count pairwise preference reversals across different backgrounds. Repeat the same comparisons with the actual screening token counts. Track how often a genuinely improving move is discarded, and compare regret per evaluated token to simple random pair swaps using identical cached layers. This separates interactions, noisy screening and optimizer choice. The empirical gains can survive a failed explanation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer X4pg](https://openreview.net/forum?id=kWtP5ZOErR&noteId=ER40cv0QuG) | 60 | mixed | Identifies the exact mismatch in the guarantee but misses two submitted sparsity tables. |
| [Reviewer wUQk](https://openreview.net/forum?id=kWtP5ZOErR&noteId=rZFj3KY8IT) | 60 | mixed | Separates mutation and selection transfer. Offers no concrete failure case or held-out test. |
| [Reviewer jZST](https://openreview.net/forum?id=kWtP5ZOErR&noteId=CdMeLKw6Qy) | 70 | substantive | Reinterprets the update as constrained coordinate search and reassesses a new mixed experiment while retaining a caveat about local minima. No matched run. |
| [Reviewer yr9o](https://openreview.net/forum?id=kWtP5ZOErR&noteId=IdK7QnnfIh) | 70 | substantive | Requests feasible variability checks and considers the real-objective link in a second exchange. Accepts an example without testing the underlying assumption. |

Additional thread records · [Authors 10](https://openreview.net/forum?id=kWtP5ZOErR&noteId=chI6hTUHjO) · [Authors 12](https://openreview.net/forum?id=kWtP5ZOErR&noteId=XoSczqaWwJ) · [Authors 14](https://openreview.net/forum?id=kWtP5ZOErR&noteId=3w6IX7z8O8)

<!-- checked pages=1-34 reviews=all discussion=all -->
