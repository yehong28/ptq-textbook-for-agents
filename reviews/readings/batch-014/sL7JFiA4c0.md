# Read What Matters — Query-Adaptive Quantization for KV Caches

Coverage | Paper: pp. 1–46, all extracted text including references and appendices. Some extracted tables have interleaved cells | Reviews: 3/3 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · sL7JFiA4c0](https://openreview.net/pdf?id=sL7JFiA4c0) · [Reject](https://openreview.net/forum?id=sL7JFiA4c0&noteId=r3wMzlJXRQ)

## What can be bought by reading fewer bits than were written?

A query cannot change how an earlier token was stored. It can change which parts of that record are worth fetching. A signed Hadamard transform and nested Gaussian Lloyd code make each prefix decodable. The query allocates refinements across key channels, reconstructed attention then allocates them across value tokens. See [Algorithms 1–2, pp. 5 and 20](https://openreview.net/pdf?id=sL7JFiA4c0#page=5) and the [earlier retained versus fetched precision work, p. 17](https://openreview.net/pdf?id=sL7JFiA4c0#page=17). Distinguish extra writes amortized across many reads from permanent capacity costs. W8/R4 retains about twice the payload of W4/R4 even after thousands of reads.

[Theorems 5–6, pp. 22–27](https://openreview.net/pdf?id=sL7JFiA4c0#page=22) exhibit families where conditioning *access* on the query improves worst-case distortion over query-independent access even with a query-aware decoder. The [counterexample, p. 27](https://openreview.net/pdf?id=sL7JFiA4c0#page=27) precludes universalizing this result. Greedy refinement exactly optimizes a stagewise separable proxy under diminishing gains. Conversion to output error depends on calibration and residual correlations evaluated at the chosen reconstruction [pp. 28–35](https://openreview.net/pdf?id=sL7JFiA4c0#page=28). Cross-token interactions account for median signed fractions of 64.6% and 72.6% of value error in two captures [p. 43](https://openreview.net/pdf?id=sL7JFiA4c0#page=43).

[Table 2, p. 7](https://openreview.net/pdf?id=sL7JFiA4c0#page=7) gives at most 0.66% C4 perplexity increase at W8/R4 across six models. The stronger mechanism test fixes the K/V split at (3,1) on Qwen3B. Calibration-only keys cost another 0.0187 nats per target, paired document interval 0.0139–0.0247. Restricting precision to two levels also hurts at matched feasible budgets [Appendices F.5–6, pp. 42–43](https://openreview.net/pdf?id=sL7JFiA4c0#page=43). The test supports intermediate refinements beyond a binary selection policy.

## What happened when the actual reader changed?

- [KSE2](https://openreview.net/forum?id=sL7JFiA4c0&noteId=PJojgBup9p) liked the controls and restricted theory. The GPU reader imposes per-head budgets, equal K/V rates, positive depths and paired values. At W8/R2 the flexible reader recovers 200/200 passkeys while the timed policy recovers 100–101. Equalizing the split causes most NLL loss along one ordering of restrictions [Table 9, p. 44](https://openreview.net/pdf?id=sL7JFiA4c0#page=44). The reviewer requested a joint measurement, matched memory, comparable exemptions, uncertainty, architecture sensitivity and a rounding citation fix. [Authors](https://openreview.net/forum?id=sL7JFiA4c0&noteId=a34AklNJeK) corrected the notation, reported all 18 paired W8/R4 comparisons favorable against each of Full Reader and protected TurboQuant, and a pooled QA difference versus KIVI-2 of +0.65 F1 with interval −0.18 to +1.50. Mistral pairing at a fixed split changes perplexity from 8.26 to 25.51. W6/R3 roughly halves accounted reads at similar storage to KIVI-4 while losing more quality. None establishes simultaneous workspace and speed superiority.
- [XWmM](https://openreview.net/forum?id=sL7JFiA4c0&noteId=TIEeGFIXJf) independently flagged the policy change, slower latency than dense and full reading, missing Xie comparison and the proxy mismatch. [Reply](https://openreview.net/forum?id=sL7JFiA4c0&noteId=FzpkDMazVH) separates a Xie-style emulation into tiered truncation, tiered progressive code and adaptive allocation. Qwen3B perplexity penalties fall from 42.90% to 8.73% to 3.85%. Against random or permuted feasible schedules, key choices win 89.9–99.9% of sampled output-error comparisons and value choices all. Useful ranking evidence leaves optimality open. The revised CUDA-core reader now retrieves all passkeys.
- [fMSz](https://openreview.net/forum?id=sL7JFiA4c0&noteId=HhKMR2m4Hs) asked when dependent addresses prevent prefetch. [Authors](https://openreview.net/forum?id=sL7JFiA4c0&noteId=i4MUXl4dIk) identify which base regions can be prefetched and report lower instruction count and traffic with tensor-core aggregation. Net timing includes both allocation stages. Overlap itself remains unmeasured.

## What the decision permits

[Table 10, p. 45](https://openreview.net/pdf?id=sL7JFiA4c0#page=45) times one existing A10G layer at 8K batch one. W8/R2 takes 0.093 ms versus 0.154 TurboQuant and 0.051 dense. [Rebuttal](https://openreview.net/forum?id=sL7JFiA4c0&noteId=XHuqs2dqdh) adds a different (3,1) implementation and full-model L40S reductions of 17.5% and 23.2% versus dense at batches 32 and 64. The 1.67× throughput comparison instead changes concurrency from 64 to 125. Fast-reader quality has one A10G seed at 10.60 versus 10.13 dense. The [chair](https://openreview.net/forum?id=sL7JFiA4c0&noteId=0GSBd0vmfY) wanted fresh review of those results and full-model comparisons against competing quantizers. The three author reminders elicited no archived reassessment.

**Research rule.** Before celebrating memory-limited throughput, race against a static compressed cache at the same capacity and quality. Then time the same code with allocation disabled, holding the read budget fixed. Those tests split the benefit of fitting more requests from the incremental benefit and cost of changing reads.

Additional thread records · [Authors 8](https://openreview.net/forum?id=sL7JFiA4c0&noteId=lCN5Za2Kjp) · [Authors 9](https://openreview.net/forum?id=sL7JFiA4c0&noteId=4FcfjlLSOp) · [Authors 10](https://openreview.net/forum?id=sL7JFiA4c0&noteId=0EzkNHKZAm)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [fMSz](https://openreview.net/forum?id=sL7JFiA4c0&noteId=HhKMR2m4Hs) | 70 | substantive | Walks through the two address dependencies and identifies which traffic might resist prefetch. |
| [KSE2](https://openreview.net/forum?id=sL7JFiA4c0&noteId=PJojgBup9p) | 70 | substantive | Cross-checks the two readers and the particular restrictions separating the quality and timing results. |
| [XWmM](https://openreview.net/forum?id=sL7JFiA4c0&noteId=TIEeGFIXJf) | 70 | substantive | Traces how the policy change affects low-rate quality, then checks the dense latency comparison and missing reference. |

<!-- checked pages=1-46 reviews=all discussion=all -->
