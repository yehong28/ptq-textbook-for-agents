# Blaze — Block-Level Adaptive KV Quantization Guided by Attention

Coverage | Paper: pp. 1–18, all extracted text including references and appendices. Figure and table columns overlap in extraction | Reviews: 2/2 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · AhbiH9yiFo](https://openreview.net/pdf?id=AhbiH9yiFo) · [Reject](https://openreview.net/forum?id=AhbiH9yiFo&noteId=HmrtIv3GJQ)

## First check whether the proposed components ever change a decision

Blaze uses prefill attention to choose which 64-token KV blocks can be stored at INT4 while others use INT8. [Equation 1, p. 3](https://openreview.net/pdf?id=AhbiH9yiFo#page=3) averages received attention across heads and all queries. Under causal masking later positions have fewer opportunities to receive attention, so the score includes a positional factor. [§§3.2–3.3, p. 4](https://openreview.net/pdf?id=AhbiH9yiFo#page=4) and [Algorithm 1, p. 13](https://openreview.net/pdf?id=AhbiH9yiFo#page=13) exclude the most attended 10% of positions from closure. Three consecutive layers below a decaying threshold suffice to mark a position closed. A block needs over 80% closed positions for INT4. The first and last 128 positions and blocks containing a top-ranked position at index 8,192 or above stay at INT8.

These are two different effects of protection. Even below the cutoff an excluded position counts against the block's closure ratio. At a prefix length of exactly 8,192 there is no zero-indexed position at or above 8,192. Consequently the reported protection difference at 8K needs the authors to specify precisely what else changed.

[Equation 2 and §3.4, p. 5](https://openreview.net/pdf?id=AhbiH9yiFo#page=5) count prefill payload only. Algorithm 2 defaults subsequent blocks to INT8. The actual prototype also keeps a recent FP16 window before converting older decode entries. Constant-time bookkeeping says little about the cost of reading and dequantizing the cache.

## Two reviewers followed the ablations

- [myBP](https://openreview.net/forum?id=AhbiH9yiFo&noteId=0D92oOQnf7) valued broad tests but highlighted [Appendix D, Table 11, p. 16](https://openreview.net/pdf?id=AhbiH9yiFo#page=16). Matching the protected block count and randomizing identity produced zero discordant retrieval samples across 150 cases. The [authors](https://openreview.net/forum?id=AhbiH9yiFo&noteId=dedx3lWozM) narrow this to the extra protection step, leaving the closure assignment intact. That is a useful distinction. A fixed alternating partition at nearly equal compression is 0.26 perplexity worse in [Table 3, p. 8](https://openreview.net/pdf?id=AhbiH9yiFo#page=8), but this one control does not isolate voting or decay. In response to long-prefix costs and limited threshold tests the authors add a Llama sweep and cap protection at 10% of blocks. At 32K that cap recovers compression from 57.3% to 68.8–68.9%. No protection still gives 74.8% and 96% retrieval on both models versus 90–92% capped.
- [kZ1n](https://openreview.net/forum?id=AhbiH9yiFo&noteId=jJhH6zJ3TQ) asked about redundant components, token versus block choices, recent adaptive competitors, practical latency and decision drift. In the [controlled ablation](https://openreview.net/forum?id=AhbiH9yiFo&noteId=ZsEwoWeqsX), using one layer or a constant threshold at the tested 16K point gives **identical assignments per example** and perplexity 10.05. This is stronger than identical averages. Token allocation achieves 72.2% compression and 10.01 versus 62.1% and 10.05 for blocks. Recomputing after 256 decode tokens changes 1.35–1.52% of block precisions in two models. Those small changes do not directly measure the loss from retaining the old choices.

## A requested experiment can lower a rating

The [shared response](https://openreview.net/forum?id=AhbiH9yiFo&noteId=kDaGJHwFFL) adds reimplementations of MiKV, ZipCache and SpectrumKV near the same compression with no clear consistent winner. It also reports true storage with unfused dequantization. At 32K, peak decode memory falls from 12.82 to 10.39 GB while median step time rises from 72.3 to 573.1 ms, about 7.9 times. The table labels stored cache in GiB, yet the [Figure 7 dimensions, p. 17](https://openreview.net/pdf?id=AhbiH9yiFo#page=17) imply 4.50 GiB for FP16 at 32K, about 4.83 decimal GB. Reconcile units and scale bytes before claiming exact agreement.

[kZ1n announced a lower score](https://openreview.net/forum?id=AhbiH9yiFo&noteId=zT8pD2nOqa). More INT8 blocks can explain an apparent protection win, and the measured latency undermined deployment. The [chair](https://openreview.net/forum?id=AhbiH9yiFo&noteId=R4ZEz96M1m) lists the new comparisons, ablations, drift and measurements as missing. Those results **are** in the replies even though the archived manuscript lacks the cited revision tables. Their presence changes the diagnosis. The evidence fails to establish the added components’ value, and the measured system trade-off is unfavorable. Preserve that distinction when mining decisions.

For another allocation project, log decision changes before running evaluations. Randomize protection independently from the core assignment at the same count, preserve boundary rules and stratify by position. Evaluate on cases where the choices disagree and report their frequency in the full population.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [kZ1n](https://openreview.net/forum?id=AhbiH9yiFo&noteId=jJhH6zJ3TQ) | 70 | substantive | Separates block selection from token choice and revisits completeness after component and latency comparisons. Score direction itself carries no weight. |
| [myBP](https://openreview.net/forum?id=AhbiH9yiFo&noteId=0D92oOQnf7) | 70 | substantive | Spots zero discordant outcomes under a count-matched randomization buried in Table 11. It directly tests whether identity matters. |

<!-- checked pages=1-18 reviews=all discussion=all -->
