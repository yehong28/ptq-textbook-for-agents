# TraceKV: Signed Error Feedback for KV-Cache Quantization
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=qSAFcuWbeQ) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=R01CUAMS6q)

## What changes at fixed storage

The authors ask how far one can improve generation by changing which legal reconstructions get stored in a fixed cache format. They generate a short greedy continuation in BF16, replay it from an independently quantized prompt cache, and differentiate one-step and cumulative output KL with respect to values [§§2–3, pp. 2–4](https://openreview.net/pdf?id=qSAFcuWbeQ#page=2). Initial keys stay fixed. Each token may be quantized independently or with half the incoming residual added. Separate running sums per objective, layer and head track signed gradient projections. The controller picks the action minimizing the largest absolute running sum across objectives. It can change fitted scales and offsets. The default processing order links nearby gradients within blocks of 32 tokens, then restores the original positions.

This distinction matters for interpreting the theory. The linearization on [p. 2](https://openreview.net/pdf?id=qSAFcuWbeQ#page=2) describes changes around the independently quantized cache. The running sum uses errors relative to clean values. [Lemma 1](https://openreview.net/pdf?id=qSAFcuWbeQ#page=11) accounts for the residuals exactly, but does not establish a KL bound. A fixed-gradient greedy descent control actually gets rejected by replay in all 128 pairs [Appendix I](https://openreview.net/pdf?id=qSAFcuWbeQ#page=19). The controller proposes candidates. Replay chooses among completed caches, including both baselines. This guarantees cumulative KL at the selection horizon no worse than either baseline on that trace. The first-step constraint compares against 1.01 times the *larger* baseline divergence.

[Table 11](https://openreview.net/pdf?id=qSAFcuWbeQ#page=17) puts KVarN K4V2 at 3.375 persistent bits per element. Temporary construction state disappears. Later 128-token blocks are quantized independently and unfinished suffixes remain BF16. [Tables 8–10](https://openreview.net/pdf?id=qSAFcuWbeQ#page=15) and [14–15](https://openreview.net/pdf?id=qSAFcuWbeQ#page=18) show sign ablations with relative cumulative 64-step KL of 0.744 versus 0.864 on 12 pairs and 0.732 versus 0.851 on nine fresh pairs. Evidence for the path is weaker. With signs retained, plain chronological order beats gradient order on the first set and loses on the second.

## What the reviews uncovered

[jx5E](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=5GKqf8YV1q) asked whether cumulative gains included the very tokens used to select the cache. They do. For instance, [Table 5](https://openreview.net/pdf?id=qSAFcuWbeQ#page=14) gives PatternKV ratios 0.515 at 64 and 0.729 at 128 including the first 64. Subtracting those ratios would be meaningless. The [authors’ new test](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vsKEdnEDKt) selects on 1–32 and computes differences in cumulative KL before forming ratios. With KVarN on 24 math prompts per model, Qwen3-4B and DeepSeek-8B reach 0.680 and 0.858 over 33–64, then 1.048 and 0.998 over 65–128. This is teacher-forced local transfer. It does not directly measure late free-running behavior or extend the PatternKV experiment.

The same reviewer requested broader accuracy, sensitivity and OptR comparisons. The [second answer](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=uCAN8CXhg9) describes stability of construction-window gains across nonzero feedback gains and block sizes, with little selection sensitivity to the tolerance. Over OptR at matched K2V2 storage, construction-window KL falls 13.3% and 17.2%. Qwen construction rises from 0.098 to 7.958 seconds. An offline-calibrated rotation and this per-input process have different cost structures.

[UFFm](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=8nV9WGnAW7) located novelty in trace-conditioned signed feedback given SQuat and OptR, and flagged small experiments, variable accuracy and unmeasured costs. [The response](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=yhfspw4yDp) expands MATH-500 to all questions, observing gains of 2.2 and 1.8 points. This overlaps the prior evaluation. [Tables 6–7](https://openreview.net/pdf?id=qSAFcuWbeQ#page=15) remain the clearest check. Capped prefix retention improves by 14.4 and 22.8 tokens, but the second source’s primary correctness result misses its gate, +2.5 points with interval −4 to +9. Its model-level gains even have opposite signs.

[fn6B](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vhvoK8XCVY) specifically requested time and peak memory by stage. The [breakdown](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=cGJwyunQ2Z) gives Qwen 0.50 seconds tracing, 2.05 gradients, 1.83 reconstruction and 1.49 replay. At 1,024 input tokens, batch one on RTX 6000D with eager quantize–dequantize, peak rises from 8.28 to 9.66 GiB, first-token time from 0.38 to 6.10 seconds and total time for 512 outputs from 9.06 to 14.77. Streaming the trace is a proposal that changes the evaluated restart protocol.

## Textbook verdict

The [chair](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=Lmw97WJ1gY) connects the two measurements. Long responses amortize startup, yet the best evidence for fidelity gains is early. Preserve the signed reconstruction result and qualify claims about long horizons. A useful experiment would spend a fixed startup budget on either cheaper signed feedback or additional BF16 generation before compression. Compare disjoint-window KL, correctness and time to the first usable answer. This asks when any user benefits from spending the extra compute on reconstruction.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [jx5E](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=5GKqf8YV1q) | 70 | substantive | Checks whether the tokens used to choose the cache contribute to the reported cumulative gain. This changes the relevant evaluation window. |
| [UFFm](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=8nV9WGnAW7) | 60 | substantive | Identifies what may be distinctive relative to two prior methods and asks how much it costs. No later judgment is recorded. |
| [fn6B](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vhvoK8XCVY) | 60 | substantive | Asks for both time and peak memory by stage. The breakdown reveals work that a single decode time would miss. |

<!-- checked pages=1-19 reviews=all discussion=all -->
