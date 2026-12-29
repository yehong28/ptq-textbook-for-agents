# ThriftAttention and the missing middle of a trade-off

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. No archived author replies or follow-up comments

[Manuscript](https://openreview.net/pdf?id=8LqHKWRyvw#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=8LqHKWRyvw) · [Chair](https://openreview.net/forum?id=8LqHKWRyvw&noteId=MG0skB4UYb) · [Reject](https://openreview.net/forum?id=8LqHKWRyvw&noteId=0fFDad72tq)

## What selective precision protects

Equation 1 (p. 3) decomposes the first-order effect of score noise into the size of that noise, attention probability, and the distance between the corresponding value and attention output. A large probability is one factor. A value identical to the current output contributes zero through that first-order score term. The method estimates importance using dot products of mean query and key vectors over 64-token blocks. It promotes selected interactions to FP16 and retains all others in FP4 with approximate exponentiation, merging partial softmax states (Algorithm 1, pp. 4–5).

Table 4 (p. 7) averages 12 gap-recovery percentages. At 5% promotion the average is indeed 92.3%, including 108.7% on Llama LongBench-v1 where the method exceeds FP16. On the same Llama model RULER falls from 0.859 to 0.770. Table 6 (p. 8) adds an instructive denominator effect. Five-percent promotion recovers 40.3% of the negative log-likelihood gap at 4K and 76.6% at 128K, yet the residual gap grows from 0.040 to 0.053 as uniform FP4 deteriorates.

## Three unanswered reviews

* [vUaT](https://openreview.net/forum?id=8LqHKWRyvw&noteId=YHRwv8YKxY) credited the actual latency gains but saw a previously used block ranking repurposed for precision. An optimized dense FP8 control could show whether routing pays for itself. The approximate exponential microbenchmark (Table 1, p. 5) alone cannot settle that implementation choice.
* [K9um](https://openreview.net/forum?id=8LqHKWRyvw&noteId=UeNTKUr6dU) valued Table 7 (p. 9), where the same selection heuristics favor retaining low-precision blocks over deleting them at comparable idealized arithmetic cost. Table 3 (p. 6) complicates the serving claim. Time between tokens drops from 15.74 to 13.02 ms while resident memory rises from 20.21 to 25.78 GiB because both caches are kept. Appendix B (p. 17) tests a different noncausal B200 kernel with FP8 value multiplication. It leaves the complete method's fixed-memory throughput open.
* [aEHV](https://openreview.net/forum?id=8LqHKWRyvw&noteId=0SFEo7fdZn) added the dense eight-bit alternative, an aggressively compressed KV cache for decoding, different reported SageAttention3 speeds and the choice of a 25% SpargeAttention budget. Table 2 times the two prefill methods closely, but the matched arithmetic comparison in Table 7 retains 28.75% for sparsity. Neither establishes that the chosen prefill point is optimal. Cross-GPU speed claims in the review motivate a controlled test.

## What the rejection leaves open

The [chair](https://openreview.net/forum?id=8LqHKWRyvw&noteId=MG0skB4UYb) cited the same missing middle and dual-cache cost and recorded no author response. For a reader designing a comparison, report raw scores beside recovery fractions, then hold memory fixed across methods and maximize feasible throughput at each quality target. The within-heuristic sparsity experiment survives. The claim of superior deployment efficiency remains untested against the intermediate option.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vUaT](https://openreview.net/forum?id=8LqHKWRyvw&noteId=YHRwv8YKxY) | 60 | substantive | Separates ranking novelty from measured latency. An optimized intermediate precision is a relevant alternative. |
| [K9um](https://openreview.net/forum?id=8LqHKWRyvw&noteId=UeNTKUr6dU) | 60 | substantive | Distinguishes retaining low-precision blocks from deleting them under comparable arithmetic cost. The budget remains idealized. |
| [aEHV](https://openreview.net/forum?id=8LqHKWRyvw&noteId=0SFEo7fdZn) | 70 | substantive | Cross-checks speed figures and the chosen sparsity point against dense and compressed alternatives. |

<!-- checked pages=1-17 reviews=all discussion=all -->
