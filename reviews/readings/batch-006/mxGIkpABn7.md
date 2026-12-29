# Focus Calibration for Ultra-Low-Bit All-Reduce in Bandwidth-Constrained Collaborative LLM Inference

Coverage | Paper: pp. 1–18, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · mxGIkpABn7](https://openreview.net/pdf?id=mxGIkpABn7) · [Reject](https://openreview.net/forum?id=mxGIkpABn7&noteId=iX0d2po5w2)

## Compress the traffic that actually traverses the link

[§§5.1–5.2](https://openreview.net/pdf?id=mxGIkpABn7#page=5) address slow tensor-parallel communication after the output and down projections. Each rank encodes pairs of partial activations against its own centroids. Four- or five-bit indices give two or 2.5 bits per scalar if densely packed. Since indices cannot simply be summed, ranks all-gather them, decode and reduce locally. The second idea is to calibrate downstream codebooks with earlier compression active and randomly retain a fraction of the observed activations for clustering.

[Fig. 6](https://openreview.net/pdf?id=mxGIkpABn7#page=7) shows why clean calibration may mislead. One-shot calibration has the lowest logit MSE in the example but the worst symmetric KL and perplexity. [Figs. 7–8](https://openreview.net/pdf?id=mxGIkpABn7#page=8) demonstrate real edge latency reductions and dependence on interconnect contention. The abstract's largest reductions, 38.8% and 12.3%, compare two-bit VQ to MX FP3 [Table 1 discussion](https://openreview.net/pdf?id=mxGIkpABn7#page=9), where accuracy averages 65.9 versus 67.8. The 2.5-bit variant scores 69.1. Averages over hardware conditions and model sets cannot pick a deployment configuration by themselves.

## What the reviews uncovered

- [VBmi](https://openreview.net/forum?id=mxGIkpABn7&noteId=quqeImbrXe) credited the two-bit quality but challenged novelty, omission of non-quantization alternatives, copied values and the scaling of all-gather. The [authors](https://openreview.net/forum?id=mxGIkpABn7&noteId=RFCMPkxGaP) confirm that MX and TQ-MSE use the same gather and local reduction. Sequential calibration and subsampling have precedents. They correct Qwen3-1.7B MX FP2 in [Table 2](https://openreview.net/pdf?id=mxGIkpABn7#page=18) from the duplicated 48.8 to 39.6. Even the revised description should preserve that Llama-2-13B VQ 2.5 trails MX FP3, 71.2 versus 71.8. The [scaling reply](https://openreview.net/forum?id=mxGIkpABn7&noteId=ok4zCb8rrB) gives the crucial accounting. Relative per-rank bytes against BF16 ring all-reduce are approximately rank count times bits per scalar divided by 32. At two bits this reaches parity at 16 ranks. On Jetson at 2.5 bits, the first-token gain drops from 54.9% at four ranks to 30.2% at eight.
- [Beio](https://openreview.net/forum?id=mxGIkpABn7&noteId=hOMJ02Bjjt) valued real vLLM integration but inspected the supplied code and found missing calibration, stale filenames and a five-bit packer in the nominal two-bit path. The [authors](https://openreview.net/forum?id=mxGIkpABn7&noteId=dvtZ0lhFUw) give pseudocode and attribute the mismatch to supplement assembly, saying the measured compiled path packed correctly. That still calls for a measured packet trace. [Three-seed checks](https://openreview.net/forum?id=mxGIkpABn7&noteId=UXVoBCAZIu) reveal variability sometimes larger than sampling-rate effects, with independent development selection deferred. [Another correction](https://openreview.net/forum?id=mxGIkpABn7&noteId=ONgCMFzMzj) identifies a uniform-grid baseline labeled MX FP4. Actual OCP E2M1 averages 70.7 versus 70.4. Faster Hadamard-based TQ remains untested. [Single-batch A30 tests](https://openreview.net/forum?id=mxGIkpABn7&noteId=giynreys1X) put Qwen3-4B first-token time at 449.7 versus 377.1 ms unoccupied and 563.3 versus 1535.7 at 90% occupancy for 2.5 bits versus BF16. The authors decline to claim direct replication of prior TP systems.
- [cW9x](https://openreview.net/forum?id=mxGIkpABn7&noteId=5UrlQTqPHT) questioned the heuristic, high codec cost, relevance beyond slow links, small models, throttling and rare critical activations. The [reply](https://openreview.net/forum?id=mxGIkpABn7&noteId=TbweuMARMa) leaves precise break-even bandwidth unresolved. [Memory and robustness discussion](https://openreview.net/forum?id=mxGIkpABn7&noteId=B74shEv36J) correctly includes runtime buffers and cache in single-device feasibility. The slowest rank still gates execution and average task accuracy cannot resolve rare-feature loss.

## The subsampling explanation needs its own test

[Appendix A.3](https://openreview.net/pdf?id=mxGIkpABn7#page=14) studies one empirical centroid. For a fixed sample pool the uniform subset mean has expectation equal to the full mean. Its expected squared error to any fixed target equals the full mean's squared error **plus** the trace of subset-mean covariance. A greater chance of excluding every outlier cannot improve that expectation. The [authors’ finite-codebook argument](https://openreview.net/forum?id=mxGIkpABn7&noteId=ONgCMFzMzj) could still work through changed cluster assignments. Hold initialization fixed across subset rates, repeat draws, count centroids allocated to rare groups and score both recurrent and transient outliers on unseen data.

The [summary](https://openreview.net/forum?id=mxGIkpABn7&noteId=uKbsxHoB0y) narrows the novelty to integration. The [chair](https://openreview.net/forum?id=mxGIkpABn7&noteId=487AQVSa8H) retained overhead, hardware and scale concerns. Keep the measured slow-link result and report traffic, latency and calibration variance separately.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [VBmi](https://openreview.net/forum?id=mxGIkpABn7&noteId=quqeImbrXe) | 60 | substantive | Checks provenance of reused results and questions communication scaling. No independent runtime comparison. |
| [Beio](https://openreview.net/forum?id=mxGIkpABn7&noteId=hOMJ02Bjjt) | 80 | substantive | Reports inspecting the supplied implementation and finds a packer inconsistent with the named precision, alongside missing calibration code. |
| [cW9x](https://openreview.net/forum?id=mxGIkpABn7&noteId=5UrlQTqPHT) | 60 | substantive | Connects link throttling and rare critical activations to the proposed benefit. Exact deployment behavior remains unresolved. |

<!-- checked pages=1-18 reviews=all discussion=all -->
