# The Byte Economics of Trillion-Parameter MoE Inference on Consumer Hardware
Coverage | Paper: archived extracted text pp. 1–16 of 16 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=Srr981ILYv) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=Srr981ILYv&noteId=KniyEQNdCS)

## What moves across the link

OMOE aims to serve a model whose routed experts alone exceed CPU and GPU memory. [Sections 2–3](https://openreview.net/pdf?id=Srr981ILYv#page=3) charge each rank 16 experts × 92 layers × 8,773,632 bytes per batch-one token, about 12.915 GB before cache hits. GPU hits avoid host transfer. Pinned host hits avoid storage. Misses must come from storage, with partial overlap of transfers and computation. A second optimization pushes all prefill chunks through one layer at a time so an expert need be read from the store at most once. The system trades repeated expert reads for explicit management of intermediate state. [Figure 3](https://openreview.net/pdf?id=Srr981ILYv#page=6) and [Table 7](https://openreview.net/pdf?id=Srr981ILYv#page=15) show how replacing a full-request assignment ledger with a reusable window helped reduce writes from 25.133 to 3.017 TB at one million tokens.

[Table 6](https://openreview.net/pdf?id=Srr981ILYv#page=14) contains a useful controlled comparison. With the same 16 GiB host cache, overlap moves 1.890 to 1.767 seconds per token. Across all builds 4.616 becomes 1.649, with simultaneous engine and cache changes. [Table 5](https://openreview.net/pdf?id=Srr981ILYv#page=14) gives the final million-token run at 22,108 seconds to first token and 3.53 seconds per decode token. Consumer GPUs here rely on two enterprise Optane drives. Native routed MXFP4 records, hash consistency of the repacked store and eight successful source spot checks have distinct meanings. [Page 9](https://openreview.net/pdf?id=Srr981ILYv#page=9) specifies the checks and discloses substantial AI assistance with engineering and writing.

## A reviewer reconstructs a missing denominator

[K48f](https://openreview.net/forum?id=Srr981ILYv&noteId=YDDFWxrjqt) asks what GPU hit fraction would make the miss bytes in Table 6 consistent with the quoted host hit fraction. Computing 1 − 6.459 / (12.915 × (1 − 0.337)) gives about 0.246. Such a hit rate would invalidate the paper's unconditional floor of 12.915 / 22.4 ≈ 0.58 seconds per token. The reviewer also requests prediction errors rather than unexplained latency residuals, a definition of the reference execution and a K3 schedule control.

The [reply](https://openreview.net/forum?id=Srr981ILYv&noteId=CIWy2j5qIn) reveals that 0.337 included prefill, while the steady interval generating 6.459 GB had a host share around 0.50. Those scopes reconcile the numbers with zero device hits. The stated floor assumes zero GPU hits, zero overhead, complete host hits and one committed token per fetch. The [general correction](https://openreview.net/forum?id=Srr981ILYv&noteId=ob8OQHMWYE) reports an additional 24-prompt replay with steady host share 0.375, whole replay 0.345 and 1.894 seconds per token. Five further operating points using measured shares and fixed generation-four constants underpredict total time by 0.4–4.1%. This supports conditional timing estimates on this machine. No second storage medium was tested. [K48f's follow-up](https://openreview.net/forum?id=Srr981ILYv&noteId=5S7akyBgGd) accepts the accounting and retains the negative recommendation on validation and isolation.

## What verified execution means

[zsca](https://openreview.net/forum?id=Srr981ILYv&noteId=Fo9cznEq2n) separately challenges omitted prior layer-group scheduling, unequal baselines, hardware lanes, the 12.1× GLM result transferred to K3, assumed attention bottlenecks, storage accounting and whether projected gains were actually run. The concern about AI-assisted overstatement applies to manuscript claims. The testable contradictions carry more weight than inferences from wording.

The [response](https://openreview.net/forum?id=Srr981ILYv&noteId=WhT5QoO3Kc) acknowledges *From Tokens to Layers* and narrows novelty to bounded SSD reads with scratch spill. K3 on 4,090 tokens took 177.6 versus 142.1 seconds, reading 1,022.9 versus 588.6 GB per rank, but wave admission also changed. The actual GPU links were separate Gen5 x8 ports and RAM ran at 3600 MT/s. A 96K host timing ledger attributes 1,107.4 of 1,387.5 layer seconds to the expert path, an inclusive timer. A low mean disk utilization cannot identify the million-token bottleneck.

Three validation scopes must stay separate.

- The full converted model ran token-major on the same machine. Byte equality covers final-position logits for a 512-token prompt.
- A separate streamed attention probe measured relative L2 error of about 5.6 × 10⁻⁷.
- Long-context end-to-end evidence is retrieval. [Appendix A](https://openreview.net/pdf?id=Srr981ILYv#page=12) overstates coverage. Initial million-token depths were 2% and 98%, then only 2% per tier in the final build. A second million-token request would repeat prefill. The six-token discrepancy across appendices comes from templating.

[RQDF](https://openreview.net/forum?id=Srr981ILYv&noteId=WijST0yo1Q) asks about established offloading and vLLM or SGLang. The [reply](https://openreview.net/forum?id=Srr981ILYv&noteId=mDihAZfRbO) identifies SGLang as the base, extending it for SSD-backed experts. A capacity argument and same-hardware baseline timings remain distinct. The [chair](https://openreview.net/forum?id=Srr981ILYv&noteId=mB7osLONcx) cites prior overlap, unsupported projections, absent comparisons and validation gaps.

## A PTQ experiment suggested by the corrections

The [new replay and truncation data](https://openreview.net/forum?id=Srr981ILYv&noteId=ob8OQHMWYE) distinguish observed LRU host hits of 0.375 from simulated LFU 0.224 and oracle 0.605 at 20 GiB per rank. At router mass 0.95, speed rises 1.11× and teacher-forced NLL rises just 0.0066 nats per token, yet all eight greedy responses differ. Difference alone does not measure harm. Compare selective expert compression against dropping expert mass under equal **measured steady miss bytes**. Report prefill separately, score free-running answers and inspect first divergence. Preserve [Table 3](https://openreview.net/pdf?id=Srr981ILYv#page=7) as conditional design arithmetic. The projected 20–30 tokens per second and equal-quality premise remain unverified.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [K48f](https://openreview.net/forum?id=Srr981ILYv&noteId=YDDFWxrjqt) | 80 | substantive | Reverse-engineers the GPU hit rate, elicits the scope correction and updates one judgment while retaining a separate scheduling concern. The inferred rate was diagnostic, not observed. |
| [zsca](https://openreview.net/forum?id=Srr981ILYv&noteId=Fo9cznEq2n) | 70 | substantive | Cross-checks CPU lanes, depth schedules, reference scope and earlier layer grouping. Concerns about author AI use do not themselves establish invalidity. |
| [RQDF](https://openreview.net/forum?id=Srr981ILYv&noteId=WijST0yo1Q) | 50 | mixed | Asks for named framework comparisons but leaves the storage-capacity mismatch unresolved and foregrounds secondary GLM results. |

<!-- checked pages=1-16 reviews=all discussion=all -->
