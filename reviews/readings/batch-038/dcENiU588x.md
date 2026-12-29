# LZIP-P2P — LOSSLESS COMPRESSION SUPERCHARGED GPU COMMUNICATION

Coverage | Paper: pp. 1–12, all extracted text including references. Some plot labels are interleaved with text. Rebuttal Tables 3–4 are available in the replies | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · dcENiU588x](https://openreview.net/pdf?id=dcENiU588x) · [Reject](https://openreview.net/forum?id=dcENiU588x&noteId=37pyKfSygf)

## Send what has already stopped changing

[Figures 1–3, pp. 3–4](https://openreview.net/pdf?id=dcENiU588x#page=3) identify a useful mismatch. On H200 a 16 MB tensor takes about 90 µs to compress and a 4 MB one still takes 70 µs. Splitting into four smaller jobs buys little time before transmission. Yet after 14% of compression time, the sign and fraction half of each BF16 payload is already final. [Sections 3.3–4](https://openreview.net/pdf?id=dcENiU588x#page=5) send those bytes while the GPU encodes the exponents in large blocks. The scheduling idea can survive replacement of the codec. [The authors disclose AI assistance](https://openreview.net/pdf?id=dcENiU588x#page=10) with literature, drafting and measurement analysis.

[Section 5.2](https://openreview.net/pdf?id=dcENiU588x#page=6) reports 72.2 versus 47.2 GB/s on 1 GB synthetic transfers, near the ideal 47.2/0.64. [Figure 5](https://openreview.net/pdf?id=dcENiU588x#page=7) shows gains up to 47.5% on one 214 MB GLM weight tensor. At 8 MB [Figure 9 and §5.4.4](https://openreview.net/pdf?id=dcENiU588x#page=8) still lose 6% to uncompressed UCCL even though compression is enabled above 1 MB. A throughput gain of 47.5% for fixed bytes would imply about 32% less time for that transfer alone.

## The question that forced a new control

* [LYmN](https://openreview.net/forum?id=dcENiU588x&noteId=UNOeZdZjr6) valued portability and exactness while questioning novelty, codec choice and whole-step impact. [The codec comparison](https://openreview.net/forum?id=dcENiU588x&noteId=Hb0a1iY3Iz) finds similar ratios of 0.659–0.677 but very different encode and decode speeds. The transfer column adds codec time and estimated network time. ZipCCL code was unavailable. [The first GRPO table](https://openreview.net/forum?id=dcENiU588x&noteId=1G5t8Rst7o) compares Mooncake and LZip-P2P across two GH200 nodes on Qwen3-4B. [LYmN subtracts the rows](https://openreview.net/forum?id=dcENiU588x&noteId=ULKZ4As1UD). Why did synchronous and asynchronous steps shrink by **155 and 132 ms** when updates shrank by only **47 and 39 ms**?
* [The second table](https://openreview.net/forum?id=dcENiU588x&noteId=l8DF2JJl9q) adds UCCL without compression. Switching the transport alone saves 104 and 52 ms. The incremental step differences become 51 and 80 ms, about 2.5% and 7.7% of UCCL step time. Matched update differences are only 35 and 29 ms. The authors suggest host copies and process contention as reasons for backend effects. Even this control leaves 51 ms of the asynchronous incremental step difference outside the update. Measure waits and other phases before assigning all of it to compression.
* [gDWi](https://openreview.net/forum?id=dcENiU588x&noteId=QHINhTX70N) asked when timing ends and what prevents partial reconstruction. [The authors](https://openreview.net/forum?id=dcENiU588x&noteId=VbRkQG20iY) include decompression and destination placement for all three schedules. A sender metadata message follows completion of both writes. Receive returns after the kernel.
* [oNLh](https://openreview.net/forum?id=dcENiU588x&noteId=M423Dlc5bW) asked for stage timings, a chunk sweep, a bypass threshold, dispersion, load contention and the entire message mix. [The reply](https://openreview.net/forum?id=dcENiU588x&noteId=zbBHBWQc6S) reports five runs of 128 transfers after one warmup and GH200 variation ≤1.5%. At least 16 MB accounts for 45% of tensors and 95–96% of bytes. This supports a large-message path. An optimized sweep against split-send and realistic multiple competing flows remain open. Restricted SM availability tests a different question.

## What to carry into a PTQ experiment

[The chair record](https://openreview.net/forum?id=dcENiU588x&noteId=OsjwwZgnuS) specifically asks to retain the uncompressed UCCL control, recommends acceptance if space permits and records an override citing competition. The rejection leaves the scheduling finding intact. When an optimized quantized runtime beats the default dense server, demand a dense path in that **same** runtime. Subtract each reported component from the total wall-clock change. A large residual identifies the next trace to collect even when parallelism precludes adding all stage times.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer LYmN](https://openreview.net/forum?id=dcENiU588x&noteId=UNOeZdZjr6) | 80 | substantive | Checks both pairs of time differences in the new table and obtains a same-backend run. The remaining asynchronous discrepancy receives no further audit. |
| [Reviewer gDWi](https://openreview.net/forum?id=dcENiU588x&noteId=QHINhTX70N) | 60 | substantive | Follows the two payloads through the receiver and asks about synchronization and timing boundaries. Does not independently measure their cost. |
| [Reviewer oNLh](https://openreview.net/forum?id=dcENiU588x&noteId=M423Dlc5bW) | 70 | substantive | Connects the sign reversal at 8 MB to an empirical bypass rule and requests workload aggregation and a tuned competitor. No new results are assessed. |

<!-- checked pages=1-12 reviews=all discussion=all -->
