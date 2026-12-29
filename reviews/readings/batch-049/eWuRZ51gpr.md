# SWAN — Sparse Winnowed Attention for Reduced Inference Memory via Decompression-Free KV-Cache Compression

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 5 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=eWuRZ51gpr#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=eWuRZ51gpr) · [Chair](https://openreview.net/forum?id=eWuRZ51gpr&noteId=3pUtyqFyHI) · [Reject](https://openreview.net/forum?id=eWuRZ51gpr&noteId=yP7iOsevHp)

## What did removing reconstruction save?

SWAN stores each old token’s largest key and value coordinates in calibrated orthogonal bases. Within a group of query heads it fits one basis jointly to post-RoPE queries and keys and another to values and output weights. It folds the latter basis into the model, applies the former online and reserves a dense buffer for recent tokens (§4, Algorithm 1). Adjusting how many coordinates survive requires no recalibration. Appendix A.2 establishes preservation before pruning. Table 4 offers a more informative test after pruning. At half retention, exchanging the two bases raises WikiText perplexity from 9.46 to 11.24. Random rotation gives 11.13. Basis choice matters even though both rotations preserve dot products before pruning.

## The proposed operation and the one measured

[sfm1](https://openreview.net/forum?id=eWuRZ51gpr&noteId=TWmgKdqVax) asks whether GPU kernels can realize savings from irregular sparse products. The [new A100 results](https://openreview.net/forum?id=eWuRZ51gpr&noteId=7svS4Flgze) in Table 1 show 40.06 versus 28.41 ms per decode step, roughly 41% higher latency for SWAN with a 128-token buffer and 64 active coordinates. Throughput falls from 35.11 to 19.02 tokens/s. The latter differs from the reciprocal of 40.06 ms, so the timing boundaries need clarification. Appendix A.3’s break-even length of 384 tokens counts ideal sparse arithmetic.

[Z7Mp](https://openreview.net/forum?id=eWuRZ51gpr&noteId=qJXePPST22) asks how the different indices per token are handled and requests channel-pruning, low-rank and long-context controls. [The reply](https://openreview.net/forum?id=eWuRZ51gpr&noteId=cRTiNTfBG0) points to extra LongBench tasks and defers RULER. The [revision summary](https://openreview.net/forum?id=eWuRZ51gpr&noteId=VSzvhUQSZa) reveals that the implementation unpacks coordinates into a zero-filled **full matrix**. It avoids estimating discarded values, yet still materializes the dense layout. Zero contributions alone do not establish that the hardware skips those operations.

[rx4F](https://openreview.net/forum?id=eWuRZ51gpr&noteId=t6s9yt3JUl) predicts that reconstruction compute may be affordable if it reduces memory traffic. [The authors](https://openreview.net/forum?id=eWuRZ51gpr&noteId=SzlwsDaget) explain prompt projection before cache storage and add Lexico quality curves (Figures 2 and 4), acknowledging its advantage at extreme compression. Missing matched Lexico timings leave that prediction open.

## Two ways to remove one component

[ZvMH](https://openreview.net/forum?id=eWuRZ51gpr&noteId=BSzue1kZIK) identifies an inference error. Removing the buffer demonstrates the importance of recent information conditional on sparse history. Removing the history asks how much the proposed compressor adds to an existing window. Both components could be essential. [The authors](https://openreview.net/forum?id=eWuRZ51gpr&noteId=YKQzXB1fDA) promise that second control and a length-adjusted ratio. The [chair](https://openreview.net/forum?id=eWuRZ51gpr&noteId=3pUtyqFyHI) treats the missing experiment and observed slowdown as material, and only forecasts possible score changes.

A fair follow-up would include both the 128-token window and a larger dense window matched in bytes. By §5.1, keeping 64 of 128 coordinates at FP16 costs 192 bytes including indices, saving only 25% per old vector. FP8 brings that to 128 bytes. At length 512 with 128 recent vectors dense, the latter saves 37.5% overall before temporary workspaces. Compare retrieval as a function of evidence age to separate extra reach from better representation at equal reach. Appendix A.1 discloses LLM assistance with manuscript language.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [sfm1](https://openreview.net/forum?id=eWuRZ51gpr&noteId=TWmgKdqVax) | 60 | substantive | Questions projection and kernel cost and asks for actual timing. The answer tests eager dense attention rather than the requested optimized alternatives. |
| [ZvMH](https://openreview.net/forum?id=eWuRZ51gpr&noteId=BSzue1kZIK) | 70 | substantive | Designs the reverse ablation and asks whether recent tokens count toward memory. Inferring most accuracy comes from the buffer is premature. |
| [Z7Mp](https://openreview.net/forum?id=eWuRZ51gpr&noteId=qJXePPST22) | 60 | substantive | Connects token-specific channel masks to GPU indexing and broader task coverage. The rank conjecture remains unmeasured. |
| [rx4F](https://openreview.net/forum?id=eWuRZ51gpr&noteId=t6s9yt3JUl) | 70 | substantive | Poses a competing prediction about reconstruction on bandwidth-bound hardware and separately asks about prefill. The response lacks the matched timing needed to decide. |

<!-- checked pages=1-20 reviews=all discussion=all -->
