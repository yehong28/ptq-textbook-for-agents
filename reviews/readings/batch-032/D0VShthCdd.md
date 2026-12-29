# AdaSC-Muon | A faster implementation can send more data

[Submission](https://openreview.net/pdf?id=D0VShthCdd#page=1) · [Rejected](https://openreview.net/forum?id=D0VShthCdd&noteId=Cc9v78BNwB) · 32 extracted pages, all three reports and eight other archived notes. Four author reminders refer to missing rebuttals. Only the later answer to kkxr is available. No separate code, revision or trace audit.

## Why share a basis?

Muon applies a nonlinear orthogonalization to momentum. With common bases, projection commutes with averaging. Orthogonalization generally does not. With scalar inputs 2 and −1, averaging their signs gives zero while signing the average gives one. The [design](https://openreview.net/pdf?id=D0VShthCdd#page=5) aggregates small projected corrections before taking the polar direction. A full update every T steps lets the workers discover directions outside that space. The new local tracking error is the projection of the accumulated full-space error [Eq. A.53](https://openreview.net/pdf?id=D0VShthCdd#page=21). Resetting coordinates does not erase that error.

The [rate](https://openreview.net/pdf?id=D0VShthCdd#page=6) is for the full projected option, exact initialization, exact linear minimization and suitable steps and momentum. Rank determines the fraction of nuclear norm guaranteed at refresh. Drift and compression affect shorter-horizon terms. The [controlled comparison](https://openreview.net/pdf?id=D0VShthCdd#page=28) with normalized EF21 gives asymptotic sufficient upload ratios .912 and .782 for two shapes. Compare to a different published analysis and [even the no-compression-change case](https://openreview.net/pdf?id=D0VShthCdd#page=29) enjoys a factor of 288 in the sufficient iteration bounds at width 768. Neither comparison establishes actual speed. The runs use five BF16 Newton–Schulz steps. The diagonal variant can only change signs between refreshes with an exact polar factor [p. 32](https://openreview.net/pdf?id=D0VShthCdd#page=32).

## What actually got cheaper?

At 5B tokens the full method takes eight versus seventeen hours with minimum losses 3.274 versus 3.278. Its 24.6% saving measures uploaded bytes. The larger 47.8% saving is diagonal, with loss 3.332. At loss 3.350 the full option wins on time, the diagonal on upload [Tables 1–2](https://openreview.net/pdf?id=D0VShthCdd#page=9). At 17 hours the faster method has already uploaded **more** because it processes more tokens.

[bzET](https://openreview.net/forum?id=D0VShthCdd&noteId=9CHbY85F9d) normalizes 886.7 GiB by 17 hours, about 14.84 MiB/s per worker. Low average throughput cannot rule out a short synchronous bottleneck, but demands a trace. [L7tS](https://openreview.net/forum?id=D0VShthCdd&noteId=xMLnyfqWKt) calls the 24.6% a communication time change. That misreads the units. The request for a time breakdown, uncompressed baseline and controlled component tests remains useful. [kkxr](https://openreview.net/forum?id=D0VShthCdd&noteId=xUM8zmuDaW) points to per-step factorization in the baseline, rank 90% combined with lower precision, unequal tuning, and the gap between the theorem and five approximate steps. The [follow-up](https://openreview.net/forum?id=D0VShthCdd&noteId=jDYzHrmrEM) credits additional seeds, larger model, matched tuning, rank and period sweeps and the first 400 steps of profiling. It then asks about the reverse link.

The [answer](https://openreview.net/forum?id=D0VShthCdd&noteId=RbapzLp2Ti) states the training runs broadcast a dense FP32 update at every step **and** both bases every third step. Table R15 substitutes broadcasting the small core and letting workers reconstruct the update. Using [Appendix D](https://openreview.net/pdf?id=D0VShthCdd#page=30), 48 square and 24 rectangular hidden matrices give an amortized basis cost of 4 × 691 × (48 × 1536 + 24 × 3840) / 3 bytes, or 145.76 MiB. The core takes 4 × 72 × 691² bytes, or 131.14 MiB. Reconstruct the missing middle row, excluding embeddings and collective overhead as in R15.

| Hidden matrices, per worker per step | Upload MiB | Download MiB | Total MiB |
|---|---:|---:|---:|
| EF21 | 36.4 | 324.0 | 360.4 |
| AdaSC as run | 24.7 | 469.8 | 494.4 |
| AdaSC proposed broadcast | 24.7 | 276.9 | 301.6 |

Totals are from unrounded quantities. The original protocol costs 37.2% more and the proposed one 16.3% less by this measure. These are payload calculations. The second design could preserve the mathematics yet alter overlap and synchronization. The [chair](https://openreview.net/forum?id=D0VShthCdd&noteId=d6aSK7PNPL) credits the additional profiling and still wants actual multi-node evaluation.

**Transfer.** Whenever a representation is reused, charge for making it common and for every refresh. Measure the actual protocol at fixed useful output. If a proposed repair reverses the comparison, report its predicted cost and measure its own runtime before joining the two wins.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [bzET](https://openreview.net/forum?id=D0VShthCdd&noteId=9CHbY85F9d) | 70 | substantive | Independently reconstructs a rate from volume and elapsed time. A single calculation and no follow-up leave origin uncertain. |
| [L7tS](https://openreview.net/forum?id=D0VShthCdd&noteId=xMLnyfqWKt) | 60 | mixed | Names relevant comparators and asks for component times but confuses upload volume with communication time. No further interpretation is archived. |
| [kkxr](https://openreview.net/forum?id=D0VShthCdd&noteId=xUM8zmuDaW) | 80 | substantive | Credits new tuning and profiling while identifying a reversal from the additional broadcast and the short measurement window. No independent timing trace or workflow disclosure. |

<!-- checked pages=1-32 reviews=all discussion=all -->
