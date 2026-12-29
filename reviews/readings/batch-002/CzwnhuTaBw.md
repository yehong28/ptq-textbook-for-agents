# SCOPE — From Analytical Scale Oracles to Candidate Scale Search for NVFP4 Quantized Training

Coverage | Paper: pp. 1–28, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CzwnhuTaBw](https://openreview.net/pdf?id=CzwnhuTaBw) · [Reject](https://openreview.net/forum?id=CzwnhuTaBw&noteId=Re6KFbFbii)

## What exactly is bounded

[Equations 1–6 and Algorithm 1, pp. 4–5](https://openreview.net/pdf?id=CzwnhuTaBw#page=4) optimize a normalized scale that multiplies the block maximum divided by six. For each of 16 elements there are seven positive E2M1 rounding thresholds. Sort at most 112 breakpoints, fit a scalar by least squares within each fixed-code interval, clip it to the interval and requantize. [Appendix E, pp. 17–20](https://openreview.net/pdf?id=CzwnhuTaBw#page=17) covers ties and degenerate blocks. This gives a lower bound on local squared error over a continuous search range. Rounding the block factor onto the E4M3 lattice changes that problem. The bound also says little about which model scores highest on a task.

[Equation 7, p. 6](https://openreview.net/pdf?id=CzwnhuTaBw#page=6) greedily assembles candidates offline. Four weight scales and eight activation scales are then reused across runs with an online error comparison for each block. The most compelling reason appears in [Appendix F, pp. 21–23](https://openreview.net/pdf?id=CzwnhuTaBw#page=21). Across checkpoints the same four activation scales cover about 82–83% of choices, yet a block's assignment at steps 5k and 21.4k agrees only 24.52% of the time against a reported 22.14% chance reference. Later, between 20k and 21.4k, agreement becomes 50.03%. A stable menu can coexist with unstable individual decisions.

## Three distinct objections

- [NzBG](https://openreview.net/forum?id=CzwnhuTaBw&noteId=tYQ69LO8qG) valued the analytical work and training runs but saw a familiar sweep at runtime. The reviewer asked which part of the 16.5% saving came from forward versus backward changes, whether the calibration source matters, and why Figure 4 switches baselines. [Figure 4, p. 8](https://openreview.net/pdf?id=CzwnhuTaBw#page=8) compares forward-only degradation on 50M with full training on 500M. [Tables 1 and 8, pp. 6 and 14](https://openreview.net/pdf?id=CzwnhuTaBw#page=14) help with quality attribution. Under MS-EDEN, changing forward choice lowers validation bits per byte from 0.7795 to 0.7771. With SCOPE forward, swapping to Had-SR gives 0.7763. Three-run variation makes the latter difference hard to interpret. The corresponding matched timings are missing. Checkpoint stability and [vision recalibration, pp. 24–25](https://openreview.net/pdf?id=CzwnhuTaBw#page=24) address only part of calibration sensitivity.
- [8DRF](https://openreview.net/forum?id=CzwnhuTaBw&noteId=QozmCdo0uH) questioned novelty beyond 4over6, Figure 3 clarity, QA-heavy PTQ coverage and larger-scale total training time. [Appendix H, pp. 26–28](https://openreview.net/pdf?id=CzwnhuTaBw#page=26) derives relative work proportional to activation candidate count divided by width plus weight candidate count divided by tokens per invocation. Increasing depth or total training tokens alone offers little amortization. Single-layer GB200 timings for 70B- and 175B-style shapes cannot supply full training overhead relative to NVIDIA. MoE routing and image retrieval broaden transfer evidence while reasoning and agents remain open.
- [JugT](https://openreview.net/forum?id=CzwnhuTaBw&noteId=FBHGvHKop4) credited the controlled ablations and asked for exact deployed rounding, candidate construction and validation at equal wall time. [Appendix B and Table 9, pp. 13–15](https://openreview.net/pdf?id=CzwnhuTaBw#page=13) give final candidates and compare equal counts on reconstruction, but conflate greedy gain with frequency ranking. Those can select different scales. Reproduce both on the same calibration blocks and log how many nominal choices collapse after FP8 rounding. Compare training at equal candidate count and equal elapsed time separately.

## What the textbook should keep

No response is archived. The [chair](https://openreview.net/forum?id=CzwnhuTaBw&noteId=TgXIWZ9Ill) flagged novelty, missing utilization references and persistence at scale. The 1.9B/38B-token result in [Table 6, p. 9](https://openreview.net/pdf?id=CzwnhuTaBw#page=9) reduces the excess over BF16 from 0.0100 to 0.0070 bits per byte versus Quartet-II. The timing is a separate 500M run, 1,071 minutes against 1,283 for Quartet-II and 950 for NVIDIA. Neither identifies the best model per hour. For PTQ, compare [Table 3, p. 7](https://openreview.net/pdf?id=CzwnhuTaBw#page=7) with [Table 12, p. 21](https://openreview.net/pdf?id=CzwnhuTaBw#page=21). On Qwen3-1.7B the oracle lowers logit MSE from 1.6364 to 1.3499 versus RTN while perplexity rises from 16.29 to 16.57. Even an improvement propagated to the final logits can miss the quantity that matters.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [NzBG](https://openreview.net/forum?id=CzwnhuTaBw&noteId=tYQ69LO8qG) | 70 | substantive | Splits the headline saving into forward and backward contributions and asks what the analytic result changes at runtime. |
| [8DRF](https://openreview.net/forum?id=CzwnhuTaBw&noteId=QozmCdo0uH) | 60 | mixed | Identifies a close 4over6 comparison and asks for training time. Figure clarity and general breadth requests carry less weight. |
| [JugT](https://openreview.net/forum?id=CzwnhuTaBw&noteId=FBHGvHKop4) | 70 | substantive | Follows the scale candidates into deployed rounding and asks for validation at equal wall time. A consequential implementation check. |

<!-- checked pages=1-28 reviews=all discussion=all -->
