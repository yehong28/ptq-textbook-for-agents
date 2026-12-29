# Compact Activation Storage for ReLU Feed-Forward Networks

Coverage | Paper: pp. 1–25, all extracted text including references, through Appendix E.7. Later GH200 tests are described in replies | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · KF0jzKebwH](https://openreview.net/pdf?id=KF0jzKebwH) · [Reject](https://openreview.net/forum?id=KF0jzKebwH&noteId=8G2AjyM93x)

## What lossless means here

The PDF calls this BitSparse. [Equations 1–2](https://openreview.net/pdf?id=KF0jzKebwH#page=2) identify the sufficient information for squared-ReLU backpropagation, the unsquared positive activations and their locations. [Sections 3.2–3.6](https://openreview.net/pdf?id=KF0jzKebwH#page=3) pack each 64 × 64 tile into a bitmask, positive values and a 32-bit offset. A shared GPU buffer avoids a host synchronization on the variable payload size. The forward projection stays dense. Optional sign removal preserves the stored positive values. [Appendix D.3](https://openreview.net/pdf?id=KF0jzKebwH#page=18) makes the precision distinction clear. An FP8 cache can be recovered exactly as FP8 even though converting from BF16 rounds values.

[Equation 11](https://openreview.net/pdf?id=KF0jzKebwH#page=5) charges one mask bit, 1/128 offset bits and the retained payload per position before padding. The idealized independent uniform distribution upper-bounds actual entropy [Lemma B.1](https://openreview.net/pdf?id=KF0jzKebwH#page=15). Closeness to that reference at half sparsity need not mean near-optimal compression on real tensors. [Appendix E.1](https://openreview.net/pdf?id=KF0jzKebwH#page=19) counts zeros after squaring, which can slightly overstate sparsity in the unsquared cache.

## Three ways to audit the headline

- [bYSo](https://openreview.net/forum?id=KF0jzKebwH&noteId=Yh6Qsx0cn9) catches a bandwidth denominator corresponding to 0.8 rather than the listed 0.9 sparsity, and asks why dense allocation changes by about a GiB when only sparsity changes. [The authors](https://openreview.net/forum?id=KF0jzKebwH&noteId=vQITWlcwX1) confirm both errors, keeping 11,344 and 10,039 MiB as dense BF16 values for [Tables 3](https://openreview.net/pdf?id=KF0jzKebwH#page=7) [and 8](https://openreview.net/pdf?id=KF0jzKebwH#page=22). They also say a buffer overflow terminates execution. Observed minimum sparsity on 256 batches gives a sizing estimate with no future guarantee. Their GH200 FP8 fine-tune adds 2,000 optimizer updates and reduces peak from 50.004 to 43.983 GiB, 43.880 packed. [The reviewer](https://openreview.net/forum?id=KF0jzKebwH&noteId=yHlUoWoCEU) retains 2 because the structural-zero requirement excludes other widely used activations.
- [xCAW](https://openreview.net/forum?id=KF0jzKebwH&noteId=UwkhzVHczb) compares the abstract's one-percent claim with [Table 7](https://openreview.net/pdf?id=KF0jzKebwH#page=21). At microbatch 32, 7.668 versus 7.428 seconds is 3.23% slower. [The rerun](https://openreview.net/forum?id=KF0jzKebwH&noteId=JwAkxEsCwP) gives packed 7.649 versus 7.519, about 1.73%, and 7.502 at microbatch 64, with similar final losses. Prefer the raw times. The reply's percentage column also misstates 7.541 versus 7.519 as 0.03% instead of 0.29%. Phase timing locates the packed cost largely in forward. [The reviewer](https://openreview.net/forum?id=KF0jzKebwH&noteId=pG862PXeuD) accepts the explanation and breakdown, maintains the score and calls the distributed example a NanoGPT demo. The actual reply describes transferring a 4 GiB tensor with compression included. That measures communication, leaving distributed training scaling open.
- [43ev](https://openreview.net/forum?id=KF0jzKebwH&noteId=HnpXbv4GzG) asks for a modern bitmap control and full optimizer updates. [Figure 3](https://openreview.net/pdf?id=KF0jzKebwH#page=9) reports a 30% Nemotron reduction in the slope of peak memory against tokens. [Appendix D.4](https://openreview.net/pdf?id=KF0jzKebwH#page=19) explicitly releases gradients and omits optimizer state. With [full BF16 updates](https://openreview.net/forum?id=KF0jzKebwH&noteId=GWgV1zPnNA) peak falls from 77.806 to 64.912 GiB, roughly 16.6%. A flat unfused Triton bitmap already reaches 65.196 GiB. Fusion moves update time from 3.8974 to 3.8585 seconds for the tiled version. The buffer saves another 0.0052 seconds. Sign removal saves just 0.078 GiB over fused buffered storage while slowing it. [GH200 bandwidth tests](https://openreview.net/forum?id=KF0jzKebwH&noteId=HqhCWPJ7nq) reinforce that trade-off.

[rdJf](https://openreview.net/forum?id=KF0jzKebwH&noteId=aT4q1hQgHN) cites scope, prior sparse formats and weak scaling evidence. [Page 10](https://openreview.net/pdf?id=KF0jzKebwH#page=10) discloses AI proofreading and kernel optimization with manual direction, plus minor software help. [Page 21](https://openreview.net/pdf?id=KF0jzKebwH#page=21) mentions agent optimization of the PyTorch baseline.

## What survives

Claim reduced activation storage on naturally sparse architectures. Record payload, incremental memory per token, whole-step peak and time at fixed global work separately. Give the closest prior format the same hardware and engineering effort. Here most of the memory saving survives simplification, and fusion principally buys back time.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer bYSo](https://openreview.net/forum?id=KF0jzKebwH&noteId=Yh6Qsx0cn9) | 70 | substantive | Identifies the specific wrong sparsity and the anomalous dense allocation, both confirmed by the authors. The unchanged verdict rests on application scope. |
| [Reviewer xCAW](https://openreview.net/forum?id=KF0jzKebwH&noteId=UwkhzVHczb) | 60 | mixed | Recomputes same-microbatch slowdown and asks for convergence and phase timings. Mischaracterizes a tensor transfer as a two-GPU NanoGPT run. |
| [Reviewer 43ev](https://openreview.net/forum?id=KF0jzKebwH&noteId=HnpXbv4GzG) | 70 | substantive | Reads the gradient lifetime assumptions and specifies a matched bitmap, fusion and buffer decomposition. No later assessment of the resulting control is archived. |

<!-- checked pages=1-25 reviews=all discussion=all -->
