# LLM-QFA | What exactly deserves equal representation?

[Submission](https://openreview.net/pdf?id=RdG7LVGnQi#page=1) · [Rejected](https://openreview.net/forum?id=RdG7LVGnQi&noteId=nV9yajBIfm) · 15 extracted pages

[Each layer and bit width](https://openreview.net/pdf?id=RdG7LVGnQi#page=4) gets its own adapter on frozen quantized weights. Paths still share that adapter in different surrounding contexts. Independently sample {2,3,4} at 32 layers. [Equation 7](https://openreview.net/pdf?id=RdG7LVGnQi#page=5) gives mean width SD √(2/96) ≈ 0.144 bits. Every path is equally likely, but the all-2 path has probability 3⁻³². [D3na](https://openreview.net/forum?id=RdG7LVGnQi&noteId=nbxtosNSZs) asks what should be uniform. [Authors](https://openreview.net/forum?id=RdG7LVGnQi&noteId=zYqdRbRx6C) hypothesize that two-bit neighbors change the learning problem and [D3na](https://openreview.net/forum?id=RdG7LVGnQi&noteId=67OBd8dvbu) separates plausibility from statistical confirmation. Sample a target budget first. Compare schedules matched on each adapter’s update count but varying the rest of the layers conditionally. Test on independent requests weighted by deployment frequency.

[SLP8](https://openreview.net/forum?id=RdG7LVGnQi&noteId=BSlpBKVepm) found stale 13B averages [after a rerun](https://openreview.net/forum?id=RdG7LVGnQi&noteId=NmiAk8C05u), but prices all paths as if trained separately. [YayH](https://openreview.net/forum?id=RdG7LVGnQi&noteId=gvyNfZr8AP) asks why one-time cost matters and gets [Llama 3 results](https://openreview.net/forum?id=RdG7LVGnQi&noteId=cb8nCsey21). [Reply timing](https://openreview.net/forum?id=RdG7LVGnQi&noteId=JUhBqDjhr9) implies 12 + 0.5N vs 12N hours, winning from two requested budgets if all else matches. [Page 6](https://openreview.net/pdf?id=RdG7LVGnQi#page=6) gives eight hours for the supernet, so keep protocols separate. [Table 5](https://openreview.net/pdf?id=RdG7LVGnQi#page=14) shows 74.6 for both the supernet and a selected fixed configuration.

[s7p9](https://openreview.net/forum?id=RdG7LVGnQi&noteId=bH4hkEmMnK) draws out [storage vs computation and a purported bound](https://openreview.net/forum?id=RdG7LVGnQi&noteId=LALUE7ME6P). A fitted mean plus three standard deviations is a high quantile. Even under independent Gaussian draws, 1,000 attempts have roughly a 74% chance of exceeding it at least once. Run exhaustive search on small slices to measure regret. The [chair](https://openreview.net/forum?id=RdG7LVGnQi&noteId=ZCjPWL421u) wanted actual device evidence.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [SLP8](https://openreview.net/forum?id=RdG7LVGnQi&noteId=BSlpBKVepm) | 70 | mixed | Checks both averages and elicits a rerun explanation but conflates sampling with exhaustive tuning, and misreads adapter sharing. |
| [D3na](https://openreview.net/forum?id=RdG7LVGnQi&noteId=nbxtosNSZs) | 80 | substantive | Distinguishes two measures of fairness, asks for a testable mechanism and evaluates the new explanation separately from statistical certainty. |
| [YayH](https://openreview.net/forum?id=RdG7LVGnQi&noteId=gvyNfZr8AP) | 60 | mixed | Raises the amortization premise and elicits another model. No workload or cost threshold given. |
| [s7p9](https://openreview.net/forum?id=RdG7LVGnQi&noteId=bH4hkEmMnK) | 70 | substantive | Distinguishes width from parameter count and asks for regret against an infeasible optimum. No follow-up on the claimed bound. |

<!-- checked pages=1-15 reviews=all discussion=all -->
