# RampQ — Quantizing What Recovery Cannot Fix for Mixed-Precision LLM Quantization

Coverage | Paper: pp. 1–38, all extracted text including appendices and references. The initial rebuttal cited in follow-ups is missing from this archive | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · IQIVM8DEHx](https://openreview.net/pdf?id=IQIVM8DEHx) · [Reject](https://openreview.net/forum?id=IQIVM8DEHx&noteId=2JODgSl3QE)

## What changes when the deployed weight includes a correction?

A module with a large quantization error can be cheap to repair if the error concentrates in a few directions. [Figure 1 and Section 3, pp. 3–5](https://openreview.net/pdf?id=IQIVM8DEHx#page=3) hold correction rank at 32 to exhibit variation in the fraction of error left after recovery. On Llama 3.2 3B the combined priority has reported rank correlation 0.92 with NLL impact across 784 individually substituted candidates. This is a single-module replacement test in a full precision network. A budgeted swap inside a fully compressed model takes a different comparison.

[Algorithm 1 and Appendix B, pp. 19–21](https://openreview.net/pdf?id=IQIVM8DEHx#page=19) construct each candidate by alternating backbone quantization and a weighted low-rank fit, then quantize the factors to four bits. Actual ranks are 128, 128, 32 and 16 for backbone precisions one to four. The greedy stage charges both components, scales each residual by its own module's four-bit residual and multiplies by gradient energy. [Appendix A.4, p. 18](https://openreview.net/pdf?id=IQIVM8DEHx#page=18) motivates the product with a first-order bound. The bound uses inverse activation weighting on gradients and lacks that reference normalization. Those two changes are empirical design choices.

[Table 10, p. 26](https://openreview.net/pdf?id=IQIVM8DEHx#page=26) crosses initialization versus alternating reconstruction with pre- versus post-recovery scores. On Llama 2 13B at 2.5 bits, changing scores after reconstruction improves C4 perplexity only from 7.86 to 7.81. Subsequent search reaches 7.56. At three bits the same steps go from 7.49 to 7.15 to 7.12. The dominant source of improvement can switch with budget. This table includes only one search row.

## Where the reviews disagree with a simple success story

**[1ftQ](https://openreview.net/forum?id=IQIVM8DEHx&noteId=o8F2hLvxtc)** offered a sharp counterexample to the normalization. Equal-cost upgrades at equal sensitivity reduce error from 100 to 50 or from 20 to 2. The latter wins on ratio and the former on absolute error. Measure paired changes in end-to-end loss under jointly compressed neighbors to settle which matters. Search uplift alone does not isolate nonlinear interactions. The reviewer also requested joint weight and activation tests against rotations and an engine-specified AWQ batch sweep. The archive has no direct reply. The [chair](https://openreview.net/forum?id=IQIVM8DEHx&noteId=uIHQ8Be3ND) reports 62–70% of AWQ throughput under the original protocol.

**[u9Ak](https://openreview.net/forum?id=IQIVM8DEHx&noteId=VkuJlLAFC1)** asked whether all candidates must be optimized before allocation, if greedy suffices and whether fused deployment can scale to larger dense and expert models. [Tables 13–17, pp. 32–34](https://openreview.net/pdf?id=IQIVM8DEHx#page=32) separate costs. On Llama 3.1 8B shared preparation takes 15.62 hours on a 4090. Greedy takes under a second **after** that, then search another 23.55–30.31 hours per budget. On 3B, stopping at generation 40 comes within 0.8% of converged PPL. [Table 19, p. 36](https://openreview.net/pdf?id=IQIVM8DEHx#page=36) prices the separate correction branch at roughly 41–42% of total latency in the two tested models. The timings include amortized prefill. A faster search leaves that burden intact.

**[5DEc](https://openreview.net/forum?id=IQIVM8DEHx&noteId=mlslQlXBB8)** disputed novelty relative to AMLQ's joint bit and rank choice, requested a score-by-search factorial, depth-wise reranking and a reason to sacrifice four-bit quality. [The follow-up](https://openreview.net/forum?id=IQIVM8DEHx&noteId=xcr4Upgk8E) withdraws the AMLQ objection and credits the new factorial, also acknowledged by the chair. Its cells are unavailable here. The [depth and random-factor controls](https://openreview.net/forum?id=IQIVM8DEHx&noteId=X07LqOVb9f) show that assignments changed dramatically and that fitted corrections are essential to a jointly optimized backbone. Random factors at fixed allocation test fitting, separately from choosing the assignment. The [calibration rerun](https://openreview.net/forum?id=IQIVM8DEHx&noteId=sc27qULoxn) changes RampQ-G to AMLQ's reported WikiText protocol. The reverse comparison remains missing.

One reviewer statement needs particular care. The follow-up calls the new four-bit result better than FP16. Its quoted 55.41 and 22.23 on Llama 2 13B straddle [Table 2's FP16 values](https://openreview.net/pdf?id=IQIVM8DEHx#page=8) of 55.22 MMLU and 23.05 GSM8K. The three-seed response uses a different 3B model where four-bit RampQ trails FP16 on both. The same table in that response puts AWQ at 20.24 versus FP16 at 26.00 on GSM8K, directly qualifying the near-lossless premise.

## Keep the workload test

[The memory illustration](https://openreview.net/forum?id=IQIVM8DEHx&noteId=qOuCQetGzB) extrapolates Qwen3-32B weights from another checkpoint, leaving 1.34 GiB at 3.5 bits for other allocations after a 28,672-token cache. Tool-use scores come from Qwen3-14B. Neither demonstrates that the 32B model finishes that workload. [5DEc asked for one measured point](https://openreview.net/forum?id=IQIVM8DEHx&noteId=yg5vzhgyce), the [authors committed to one](https://openreview.net/forum?id=IQIVM8DEHx&noteId=Yn6kf1GW4n), and the chair rejected pending evidence. Keep the textbook's constrained comparison and require one checkpoint, request stream and device for both the claimed capacity gain and the capability loss.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1ftQ](https://openreview.net/forum?id=IQIVM8DEHx&noteId=o8F2hLvxtc) | 70 | substantive | Constructs equal-cost upgrades where normalization reverses the ranking by absolute error saved. |
| [5DEc](https://openreview.net/forum?id=IQIVM8DEHx&noteId=mlslQlXBB8) | 70 | substantive | Proposes crossing the score with the search and ties later objections to the memory limit and operating point. |
| [u9Ak](https://openreview.net/forum?id=IQIVM8DEHx&noteId=VkuJlLAFC1) | 60 | substantive | Questions whether allocation requires fitting every candidate and whether greedy search suffices. The rebuttal trail is incomplete. |

<!-- checked pages=1-38 reviews=all discussion=all -->
