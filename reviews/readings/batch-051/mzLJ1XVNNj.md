# PatternKV: Flattening KV Representation Expands Quantization Headroom
Coverage | Paper: archived extracted text pp. 1–25 of 25 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 18 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=mzLJ1XVNNj) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=XI41qHWB7T)

## When should an online quantizer decline to use a pattern?

The system compresses KV caches without an external calibration corpus. [Sections 2–3](https://openreview.net/pdf?id=mzLJ1XVNNj#page=3) motivate subtracting a representative vector by the law of total variance. The useful equality holds for conditional means under a fixed partition. Holding a codebook fixed alone does not remove the between-group term. This distinction matters because [§§3.1–3.3](https://openreview.net/pdf?id=mzLJ1XVNNj#page=5) fit Euclidean K-means centroids at prefill, add coordinatewise midranges during decoding and choose the pattern minimizing the residual's coordinate range. These are three different objectives. The last one matches a full-vector min–max quantizer more directly than the **per-channel** K quantization specified on [p. 7](https://openreview.net/pdf?id=mzLJ1XVNNj#page=7).

The initial budget is 32 patterns per head after RoPE. New patterns come from windows of 128 tokens. Keys show stable outlier channels and changing positional structure. For values Eq. 3 measures the modal cluster frequency of a repeated token. Token identity, frequency and cluster imbalance can produce this association even without semantic categories. [Appendices B–C](https://openreview.net/pdf?id=mzLJ1XVNNj#page=15) ground the diagnostics in GSM8K. Appendix A discloses author LLM writing assistance.

[Table 1](https://openreview.net/pdf?id=mzLJ1XVNNj#page=8) shows an INT2 LongBench gain over KIVI from 44.33 to 45.33 for Llama-3.1-8B, but only 51.48 to 51.61 on 70B. Table 2 contains reversals on reasoning tasks. The Qwen-14B AIME 25 majority result falls from 50.50 to 46.67. [Table 7](https://openreview.net/pdf?id=mzLJ1XVNNj#page=20) has signed INT4 score differences from FP16 of −0.18, +0.06 and +0.06 points. Their signed mean is −0.02 points. The reported 0.08% should come with its aggregation and denominator.

## The most useful experiment came from a usage question

[2ewL](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=kf8na129Z5) asks for V utilization, a quantized speed comparator, itemized costs and readable plots. The authors supply [overheads](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=tWRHIeNZCk), [a threshold sweep and timings](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=xedxURuQ1h) and [a figure revision](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=wh5ldN9aY3). The sweep is unusually informative.

| Reported V pattern use | LongBench | GSM8K |
| --- | --- | --- |
| 94.72% | 45.32 | 76.87 |
| 95.71% | 44.19 | 72.13 |
| 96.42% | 40.03 | 47.55 |
| 97.17% | 31.84 | 10.01 |
| 100% | 24.67 | 0.30 |

A small increase in coverage accompanies a catastrophic change in generated answers. [Table 3](https://openreview.net/pdf?id=mzLJ1XVNNj#page=9) also shows 74.60 GSM8K with **no V pattern** versus 75.58 with gating. Most of the apparent importance of the gate comes from avoiding the harm of forcing every token through a new representation. The benefit over simply leaving V alone is much smaller. Removing new patterns even raises LongBench by 0.04. The paper's roughly 75% usage on TriviaQA and the reply's 90%+ require dataset and averaging details. Eq. 9 uses α for significance while the response calls it confidence.

[Eq. 8](https://openreview.net/pdf?id=mzLJ1XVNNj#page=6) assumes a high-resolution error model and drops covariance between the two quantization errors. The raw and transformed vectors share inputs. Their empirical ranges determine both step sizes, and testing a modeled mean divided by a modeled standard deviation does not verify actual errors at two bits. [Appendix D](https://openreview.net/pdf?id=mzLJ1XVNNj#page=17) gives an existence argument with an unrestricted finite covering whose size can grow exponentially with dimension. This leaves the online 32-pattern budget and pointwise V safety unproved.

## How the comparison changed

- [pQ7J](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=0htF41BwXp) asks for 16K–32K, more models, per-head costs and latent attention. The [length and MHA tests](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=qwGYfqaWYq) add Llama-2-7B, with peak memory 56.80 versus 30.65 GB at batch 64 against FP16. [The MLA response](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=BurpVb73k9) and [Appendix L](https://openreview.net/pdf?id=mzLJ1XVNNj#page=23) describe DeepSeek-V2-Lite key evolution. They leave latent-cache compression accuracy unmeasured. The [memory formulas](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=XbORUQ5HF4) need correction below.
- [GFhG](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=mMsSpfRn6N) connects RoPE to drift and requests a negative control, BF16, baseline parity, code, figure details, size trends and kernel costs. The [setup reply](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=QRUjSS2PFc) links code and reports BF16 GSM8K 78.61, KIVI INT2 73.46 and PatternKV INT2 77.71. [Appendix F](https://openreview.net/pdf?id=mzLJ1XVNNj#page=19) says a constant 32-token window matches an emptied 128-token buffer on average. A uniformly sampled 0–127 cycle would average 63.5, so this needs a retention trace. The [timing reply](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=MTNY5s9nno) gives breakdowns and the [ALiBi comparison](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=7qxWeGOyhw) shows weaker drift in MPT-7B. Switching models changes other factors too. Greater redundancy at 70B remains a hypothesis.
- [znsY](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=UvsBLrYCDl) asks which precision Figure 5 uses, why memory savings are small and what clustering, assignment and decoding cost. The authors provide [memory](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=cLgisSLAxz), [INT2 clarification, MHA and fused kernels](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=kGDs7bYHpZ), [direct comparisons](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=c9COsbvfOh) and [a length sweep](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=I5f0PzS0lD). The [reviewer returns](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=dLPJa0W4wV) to point out the reversed explanation of the length trend and a batch change. The [next reply](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=P0wO7oXgrL) reveals kernel updates and mining latency overhead rising from 6.60% at 1K to 18.48% at 4K. The [final reply](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=vtjY5GlMHl) clarifies that batch four used only 64 generated tokens. It loses to FP16 through 4K and wins from 8K. Batch 16 is near parity at 1K and ahead by 42.9% at 8K. The deployment recommendation changes with the request mix.

[Tables 10–12](https://openreview.net/pdf?id=mzLJ1XVNNj#page=22) show 2,683 versus 3,605 tokens/s for PatternKV versus KIVI at batch 128 and peaks of 64.81 versus 64.55 GB. The near-equal device peaks do not establish centroid bytes as a fraction of compressed cache. Page 22 counts INT2 as two **bytes**. With FP16 centers and packed INT2 payload, 32 centers per 8,192 tokens at batch one cost 3.125% of the payload before indices and scales. Also 36.69 s × 2,682.75 tokens/s divided by 128 gives about 769 counted tokens per sequence. [§4.4](https://openreview.net/pdf?id=mzLJ1XVNNj#page=9) specifies 1,024 input and 256 output. The throughput convention needs clarification.

The [revision list](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=9LBWllD9Zv) matches sections now in the archive. The authors' [performance](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=JCOOjCJjQT) and [method](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=62oeyovQpq) summaries defend the trade. The [chair](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=d0iBCRogpZ) credits the new controls but doubts the value over KIVI at scale. The possible score increases are chair estimates.

## Textbook experiment

Replay identical teacher-forced prefixes. Rank the disputed 94.72–97.17% band by actual V distortion, attention mass and downstream logit change. At the same fallback count compare a random mask, the range gate and a mask selected by measured error. Then roll out free generations. This separates intrinsically sensitive tokens from a trajectory that has changed before later gates even fire.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [pQ7J](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=0htF41BwXp) | 60 | substantive | Names a long-context scale and latent-attention countercase. The positive assessment does not test whether the variance objective matches channel quantization. |
| [2ewL](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=kf8na129Z5) | 70 | substantive | Requests the utilization experiment that exposes the steep quality collapse. Does not examine the statistical interpretation of the gate. |
| [GFhG](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=mMsSpfRn6N) | 70 | substantive | Proposes a positional-encoding control and inspects residual sizes and throughput comparators. The suggested cross-model control still changes the backbone. |
| [znsY](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=UvsBLrYCDl) | 80 | substantive | Reads the added table against the authors’ interpretation and returns with specific mismatches in batch, length and hardware comparisons. Does not challenge the byte accounting. |

<!-- checked pages=1-25 reviews=all discussion=all -->
