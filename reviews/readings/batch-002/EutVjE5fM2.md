# Byte-Constrained Layer-Wise Quantization with Cost-Normalized Sensitivity

Coverage | Paper: pp. 1–36, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · EutVjE5fM2](https://openreview.net/pdf?id=EutVjE5fM2) · [Reject](https://openreview.net/forum?id=EutVjE5fM2&noteId=PbNzgzd0Hc)

## Separate the inventory, the score and the search

The paper asks two practical questions. Can an allocator predict the size of a file a runtime can execute, and will the assignment use those bytes well? [Section 2, p. 2](https://openreview.net/pdf?id=EutVjE5fM2#page=2) distinguishes the parameter-weighted nominal bit count from actual payload. For q2_K, q3_K, q4_0 and q5_K, scales and metadata raise nominal widths to 2.5625, 3.4375, 4.5 and 5.5. A positive affine relation between nominal and realized widths would preserve feasibility after a budget transformation. Here two equal-size tensors at 2 and 4 bits cost more together than two at 3 bits.

[Sections 3–5](https://openreview.net/pdf?id=EutVjE5fM2#page=3) probe each tensor at each width in an otherwise FP16 model, reading back the calibrated quantizer's weights and measuring next-token KL. Bisection on a byte price picks levels independently under the additive approximation. Greedy upgrades spend the slack. A separate build, measurement and retargeting loop handles full-file overhead. [Table 5](https://openreview.net/pdf?id=EutVjE5fM2#page=15) bounds the heuristic gap to a relaxed optimum **before** this loop, under the surrogate. It cannot certify the delivered model. [Appendix C](https://openreview.net/pdf?id=EutVjE5fM2#page=16) counts one ranking disagreement in 60 when predicted differences below 5% are called ties, 15 in 90 when all pairs count. Near-ties matter if those are exactly the decisions a better solver would change.

[Tables 2–3](https://openreview.net/pdf?id=EutVjE5fM2#page=6) report 25 lower perplexities in 30 comparisons against production presets and 53 in 60 on two outside corpora. At about 529 MiB Llama-3.2-1B drops from 18.78 to 11.28. Check the preset labels when citing maxima. [Appendix E](https://openreview.net/pdf?id=EutVjE5fM2#page=18) calls the C4 maximum the same configuration, but [Table 3](https://openreview.net/pdf?id=EutVjE5fM2#page=7) gives the largest C4 gain at Q2_K, versus Q2_K_S on WikiText. Only nine allocator files are no larger than their matched preset. All nine win. The two-sided tolerance is defensible for a comparison, but a hard deployment ceiling requires one-sided verification.

## What each review adds

* [8Zcs](https://openreview.net/forum?id=EutVjE5fM2&noteId=rIJAK2Bsr7) credits the runnable GGUFs, paired uncertainty and transfer, then points to existing knapsack and HAWQ-V3 work. Beating hand-designed presets leaves the incremental gain over published mixed-precision allocators open. [Table 7](https://openreview.net/pdf?id=EutVjE5fM2#page=19) supplies the most telling control. Uncorrected nominal pricing overshoots by 10.6–17.9%. Once retargeted to the measured size it is close on four models and beats byte pricing at all six Qwen2.5-7B budgets. The sizing benefit survives. A general quality benefit from more precise prices does not.
* [oCfV](https://openreview.net/forum?id=EutVjE5fM2&noteId=M7OPFeLOPE) reports checking saved outcomes offline without rerunning inference. The sharper critique concerns the 29/30 wins against raw sensitivity. The proposed allocator also changes the search. [Appendix P](https://openreview.net/pdf?id=EutVjE5fM2#page=33) fixes greedy demotion on one model at three budgets but divides by parameter count. A 3→2 demotion saves 0.875 bits per weight and a 4→3 demotion saves 1.0625. Run the same demotion code with three keys, KL increase, KL increase per parameter and KL increase per byte actually saved. Retarget each and compare with the full solver and an explicitly adapted published allocator. Separately resample training documents and rebuild **both** the importance matrix and the probe map. [Table 6](https://openreview.net/pdf?id=EutVjE5fM2#page=17) changes only the latter, with disjoint spans drawn from the test collection.
* [RAsj](https://openreview.net/forum?id=EutVjE5fM2&noteId=tGKAPOl5cn), writing after missing reviews, accepts the file-size tradeoff while questioning novelty and scaling. The larger-model concern has evidence within the paper. Of 21 corrected task gains, 19 occur at 3B or smaller. On Qwen2.5-7B at Q2_K, a 0.498 perplexity improvement coincides with a [4.17-point ARC-Easy loss](https://openreview.net/pdf?id=EutVjE5fM2#page=24). The [GPTQ and AWQ comparisons](https://openreview.net/pdf?id=EutVjE5fM2#page=31) use different harnesses and leave major tensors in FP16, so cannot settle relative allocation quality. There is no archived author response. The [chair](https://openreview.net/forum?id=EutVjE5fM2&noteId=T6WCZXR4bo) records the lack of resolution.

## A control worth reusing elsewhere

[oCfV](https://openreview.net/forum?id=EutVjE5fM2&noteId=M7OPFeLOPE) especially values [Section 8](https://openreview.net/pdf?id=EutVjE5fM2#page=8). Copy a tied tensor so lookup and output projection can be perturbed separately, first verifying identical logits. On Qwen2.5-1.5B at q2_K the separate densities sum to 2.492 versus 2.475 tied, in billionths of KL per parameter. The head accounts for 96.1% of the separate sum. This identifies the costly **use** of a shared object in this setting. Comparing models with different tying conventions would also change training and architecture.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [8Zcs](https://openreview.net/forum?id=EutVjE5fM2&noteId=rIJAK2Bsr7) | 60 | substantive | Relates the actual GGUF objective to prior constrained optimization and explains why preset baselines leave novelty open. |
| [oCfV](https://openreview.net/forum?id=EutVjE5fM2&noteId=M7OPFeLOPE) | 80 | substantive | Reports checking saved outcomes offline and proposes varying the normalization while fixing the allocator. Explicitly limits the check to saved data. |
| [RAsj](https://openreview.net/forum?id=EutVjE5fM2&noteId=tGKAPOl5cn) | 50 | mixed | The scaling concern is relevant but broadly stated. The brief novelty judgment supplies little process evidence. |

<!-- checked pages=1-36 reviews=all discussion=all -->
