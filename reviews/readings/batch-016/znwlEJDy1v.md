# Single Thread, Real Time — Heterogeneous Quantization for CPU Speech Recognition

Coverage | Paper: pp. 1–23, all extracted text including references and appendices. The chair references later material absent from the archive | Reviews: 3/3 | Discussion: 2/2 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · znwlEJDy1v](https://openreview.net/pdf?id=znwlEJDy1v) · [Reject](https://openreview.net/forum?id=znwlEJDy1v&noteId=j3f39xc46y)

## Kernel portability and useful transfer are different tests

The authors want useful local transcription leaving CPU cores free. Count operator-boundary activation values read and written per weight read. With FP16 weights and FP32 inter-operator buffers, traffic shares cross at A/W = 0.5. For a 20-second VibeVoice utterance the transformer decode step sits at 0.0039 and the acoustic stack at 16.4 [Eqs. 1–4, p. 4](https://openreview.net/pdf?id=znwlEJDy1v#page=4). The former uses packed ternary weights and INT8 dot products. The latter keeps buffers between operators in INT8 and fuses surrounding operations. A gradual increase in fake quantization helps training [Figures 4–5, pp. 5–6](https://openreview.net/pdf?id=znwlEJDy1v#page=5). Deployment is CPU-only. Training the transformer alone took approximately 3,000 A100-hours [Appendix F, p. 23](https://openreview.net/pdf?id=znwlEJDy1v#page=23).

[Tables 1–2, p. 7](https://openreview.net/pdf?id=znwlEJDy1v#page=7) show the trained system shrinking from 4.62 to 1.58 GiB and consuming 0.673 and 0.863 seconds per second of audio on one M4 or i7 thread. [Appendix C, p. 17](https://openreview.net/pdf?id=znwlEJDy1v#page=17) fixes outputs at 70 tokens, warms the graph and takes 15-run medians. This isolates work. It leaves actual utterance length variation and first-token delay distinct. [Table 15, p. 20](https://openreview.net/pdf?id=znwlEJDy1v#page=20) gives a 949 ms first-token wait on **eight EPYC threads** with a 2.93-second streaming window.

## Three reviewers on three levels of transfer

* [8cuu](https://openreview.net/forum?id=znwlEJDy1v&noteId=yASKVZLarI) valued the speed and small error increase but identified earlier integer ASR, native 4-bit Conformer training, staged quantization and BitNet. Where does a new prediction enter? The reviewer wanted competing quantizers and accuracy beyond one model, especially speech synthesis. The main [Table 5, p. 9](https://openreview.net/pdf?id=znwlEJDy1v#page=9) labels the within-model reference FP16, despite the review's BF16 wording. Its +0.43 is an average percentage-point increase mixing word and character error. [Appendix B, p. 16](https://openreview.net/pdf?id=znwlEJDy1v#page=16) does include rounding and GPTQ controls, on three subsets with one side fixed. It leaves a trained alternative at matched recognition quality open.
* [iXLK](https://openreview.net/forum?id=znwlEJDy1v&noteId=cEIh79QG1s) isolated the strongest control and the sharpest contradiction. On identical INT8 weights, scratch falls from 37,960 to 8,915 bytes per sample versus dynamic W8A8 [Table 4, p. 9](https://openreview.net/pdf?id=znwlEJDy1v#page=9). But the untrained ternary conversion of the main system hits 100% capped error on all three subsets in Table 8. Fixed-length timings on four other untrained conversions establish kernel execution even if output is unusable.
* [PYDY](https://openreview.net/forum?id=znwlEJDy1v&noteId=E4zRrmMzZ9) asked whether log-Mel front ends inherit the same bottleneck and requested single-core utilization, diarization and timestamps. [Table 7, p. 15](https://openreview.net/pdf?id=znwlEJDy1v#page=15) puts Qwen3-ASR's acoustic ratio at 1.42. On one M4 thread its real-time factor worsens from 0.510 to 0.528 [Table 11, p. 18](https://openreview.net/pdf?id=znwlEJDy1v#page=18). On eight EPYC threads its decoder takes 64.3% of FP16 time, while VibeVoice's encoder takes 68.7% [Tables 16–17, p. 21](https://openreview.net/pdf?id=znwlEJDy1v#page=21). Reuse, cache and fusion matter. The fixed-dataflow traffic ratio alone cannot predict speed.

## What the chair adds

[Bozd](https://openreview.net/forum?id=znwlEJDy1v&noteId=2Im0zg7Yk1) challenges the assumption that edge ASR needs a speech LM at all, naming CTC-Conformer. The [discussion reminder](https://openreview.net/forum?id=znwlEJDy1v&noteId=sEorvsA50y) and [chair report](https://openreview.net/forum?id=znwlEJDy1v&noteId=kKJ3tf40SR) mention author replies and a revision missing here. The chair says most initial concerns improved, with little reviewer engagement, and still rejects for limited novelty, missing explanation of architecture-dependent outcomes and no listening test. Specific revised experiments remain unverified.

Before a speed sweep, require intelligible output on each conversion. Then vary input duration and threads, predict where the preferred format switches, and check measured bytes, compute utilization and quality at those boundaries. A failed prediction on a nearby architecture can teach more than another peak speedup.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [8cuu](https://openreview.net/forum?id=znwlEJDy1v&noteId=yASKVZLarI) | 60 | substantive | Identifies prior integer speech and low-bit training methods and questions the incremental prediction. |
| [iXLK](https://openreview.net/forum?id=znwlEJDy1v&noteId=cEIh79QG1s) | 70 | substantive | Separates a matched scratch-memory comparison from an unchecked transfer claim using the appendix failure. |
| [PYDY](https://openreview.net/forum?id=znwlEJDy1v&noteId=E4zRrmMzZ9) | 70 | substantive | Identifies a particular front-end stride that could remove the claimed bottleneck. |

<!-- checked pages=1-23 reviews=all discussion=all -->
