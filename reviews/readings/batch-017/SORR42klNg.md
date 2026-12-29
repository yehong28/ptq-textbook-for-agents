# Bridging KV-Cache Quantization and Linear Attention — From Theory to Pretrained Weight Migration

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 21 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=SORR42klNg#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=SORR42klNg) · [Chair](https://openreview.net/forum?id=SORR42klNg&noteId=AeDbckmlZQ) · [Accept](https://openreview.net/forum?id=SORR42klNg&noteId=bpnMTe7SIf)

## Where does a useful theorem stop applying?

A hard write into a codebook can recover quantized-key matching with soft reads. Softer writes and reads define a separable overlap, allowing recurrent aggregation. For rank-two projections onto circular codes with small scaled norms, its log approximates a scaled query-key dot product. Full address distributions and a readout weighted by accumulated write mass are central to the derivation (Theorem 1, pp. 4–6, Appendices A.1–A.5, pp. 13–19).

The authors exploit that construction to initialize an existing architecture. They align teacher projections, fold in the codebook, then recover heads, blocks and the full model, allowing unrestricted projections, forgetting and sparse routing. Over nine teachers the reported 87.1% averages relative gains above chance on qualifying tasks (Table 1, p. 8). At equal 500M-token budgets, staged training on Qwen2.5-1.5B gives 68.1 versus 66.6 six-task accuracy with full-model recovery alone. It trails early at 56.4M tokens, 51.7 versus 61.2 (Table 12, p. 26).

## What the reviewers learned by changing one constraint

[FkUG](https://openreview.net/forum?id=SORR42klNg&noteId=7CNifo8qQY) asks how theory survives truncation, whether contention accumulates and what inference costs. [Rank and sparsity tests](https://openreview.net/forum?id=SORR42klNg&noteId=fd9o1Wp7Mc) show that the top 32 slots retain just 52.1% of dense write mass at the recommended concentration. [Mass weighting](https://openreview.net/forum?id=SORR42klNg&noteId=OlYwl5QUv9) improves initial matching in six of nine cases, yet the standard readout gives lower final perplexity in eight (Tables 7–8, pp. 23–24). The [retrieval probe](https://openreview.net/forum?id=SORR42klNg&noteId=vBWpJF7Jfa) makes the limit concrete. With 4,096 slots at 32K, Qwen’s student scores 100% with repeated filler and 3.33% with natural text. The teacher gets 100% on both. Per-token write overlap is actually lower on the harder task. At 1,024 slots the overlap on natural text stays near 28% from 4K to 32K while subsequent writes per needle slot rise from 555 to 4,592. Content and cumulative exposure deserve separate tests. After [batched measurements](https://openreview.net/forum?id=SORR42klNg&noteId=SPagGAOWGU), [profiling](https://openreview.net/forum?id=SORR42klNg&noteId=ydDUrzr6N3) and [training costs](https://openreview.net/forum?id=SORR42klNg&noteId=euuIs09s5l), [FkUG](https://openreview.net/forum?id=SORR42klNg&noteId=Wc7Fk4IXN5) offers a 2-to-3 increase and requests the [INT4 breakdown](https://openreview.net/forum?id=SORR42klNg&noteId=GYxmnBCC2x).

[diKV](https://openreview.net/forum?id=SORR42klNg&noteId=iBBKlZinKV) notices the student replicates the teacher’s grouped KV heads. [Twelve independent states replace two shared heads](https://openreview.net/forum?id=SORR42klNg&noteId=eT86ZGm1p4), so default state memory breaks even at 6,192 tokens versus BF16, beyond the 4K migration window. [Training longer](https://openreview.net/forum?id=SORR42klNg&noteId=aPRXsuTfpG) from 500M to 2B tokens improves perplexity from 16.33 to 15.53 with accuracy essentially flat at 68.10 to 68.11. The [geometry clarification](https://openreview.net/forum?id=SORR42klNg&noteId=iEaLr0Ojfs) distinguishes angular plots from Cartesian ones. [diKV](https://openreview.net/forum?id=SORR42klNg&noteId=xEb03FGrB1) stays positive on conceptual grounds despite unresolved practical concerns, which the [authors acknowledge](https://openreview.net/forum?id=SORR42klNg&noteId=wMKYvYz3BV).

[ektz](https://openreview.net/forum?id=SORR42klNg&noteId=omDbxSFGQt) requests [conversion baselines](https://openreview.net/forum?id=SORR42klNg&noteId=cXO1zbYwjO), [speed](https://openreview.net/forum?id=SORR42klNg&noteId=AcaTSllrdb), [memory](https://openreview.net/forum?id=SORR42klNg&noteId=YoDYAdcb1M), [training curves](https://openreview.net/forum?id=SORR42klNg&noteId=9lgmlcaQfq) and an explanation of code completion losses. Changing [recovery data](https://openreview.net/forum?id=SORR42klNg&noteId=vm1Q2wFaDn) takes Mistral LCC from 33.41 to 42.59 against 70.04 for the teacher. [Weak rejection persists](https://openreview.net/forum?id=SORR42klNg&noteId=54sdkUXIYc). After [new comparisons](https://openreview.net/forum?id=SORR42klNg&noteId=kqgsb3AvLC), [ektz](https://openreview.net/forum?id=SORR42klNg&noteId=TopIXyGJsV) asks to price the configuration that passes retrieval. [At 32K](https://openreview.net/forum?id=SORR42klNg&noteId=6pWhrOL1fW), 4,096 slots save 24.4% state versus Qwen BF16, but peak prefill memory rises from 5.81 to 7.80 GiB and decode from 18.88 to 22.61 ms/token.

## Compare quality and cost in the same setting

The [chair](https://openreview.net/forum?id=SORR42klNg&noteId=AeDbckmlZQ) supports [acceptance](https://openreview.net/forum?id=SORR42klNg&noteId=bpnMTe7SIf) with substantial reservations. The conceptual connection has a demonstrated use at initialization. Any deployment argument must pair memory, peak allocation, latency and retrieval on the same teacher, slot count, context and distractor distribution. The favorable Llama throughput measurement at 8K cannot stand in for Qwen retrieval at 32K.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FkUG](https://openreview.net/forum?id=SORR42klNg&noteId=7CNifo8qQY) | 70 | substantive | Targets the place where sparse truncation can break a dense argument and revises after the tests. |
| [diKV](https://openreview.net/forum?id=SORR42klNg&noteId=iBBKlZinKV) | 70 | substantive | Notices the replication of shared states and reconsiders memory break-even in light of the changed head count. |
| [ektz](https://openreview.net/forum?id=SORR42klNg&noteId=omDbxSFGQt) | 70 | substantive | Follows the code-completion failure and asks how the proposed slot expansion changes practical costs. |

<!-- checked pages=1-27 reviews=all discussion=all -->
