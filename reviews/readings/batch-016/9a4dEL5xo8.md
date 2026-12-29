# LeapQuant — Efficient Linear Attention with Accurate Recurrent State Quantization

Coverage | Paper: pp. 1–18, all extracted text including references and appendices. Some mathematical notation and table columns are fragmented in extraction | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 9a4dEL5xo8](https://openreview.net/pdf?id=9a4dEL5xo8) · [Accept](https://openreview.net/forum?id=9a4dEL5xo8&noteId=Tl2gxmbFMw)

## Which part of compressing a changing object matters?

For recurrent state there are two separate choices. How often do we replace it by a rounded version, and how much distortion do we introduce when we do? [Sections 3.2–3.4, pp. 4–6](https://openreview.net/pdf?id=9a4dEL5xo8#page=4) keep a low-bit boundary state, buffer the next 16 token updates in higher precision, and form outputs from their sum with the appropriate decay. At the boundary a few leading rank-one terms become additional records readable by the same kernel. Only the remaining row-smoothed residual receives the low-bit encoding. [Eq. 8, p. 15](https://openreview.net/pdf?id=9a4dEL5xo8#page=15) tracks the injected errors under fixed layer inputs. It does not establish their correlation or a universal rate of growth for free-running generations.

[Table 2, p. 9](https://openreview.net/pdf?id=9a4dEL5xo8#page=9) is unusually revealing. Qwen3.5-9B AIME rises from 7.1 to 82.4 with windowing alone in INT8, then to 86.6 with compensators and 87.9 with smoothing. BF16 itself goes from 72.1 to 87.8 when windowed. This makes schedule a crucial control even for higher-precision competitors. [Table 5](https://openreview.net/pdf?id=9a4dEL5xo8#page=16) compares with numerous per-step encodings. [Figures 7–9](https://openreview.net/pdf?id=9a4dEL5xo8#page=8) separate layer, decoding and offline throughput. Two Flash models use eight-layer timing proxies only [§4.1](https://openreview.net/pdf?id=9a4dEL5xo8#page=6), Kimi inherits Qwen lengths for the offline workload, and 1.19 bytes per element for the boundary state excludes the active request's update buffer.

## What the discussion established

- [daei](https://openreview.net/forum?id=9a4dEL5xo8&noteId=XxyWFg2wjp) appreciated the decomposition but wanted lower bit widths, a credible BF16 serving comparison and window costs. [The response](https://openreview.net/forum?id=9a4dEL5xo8&noteId=9IF2dimDxA) pointed out existing 6- and 4-bit means of 72.4 and 60.4 against 75.5. The more diagnostic addition is a 4-bit factorial ablation. For windowed Qwen AIME, neither extra component alone lifts zero. Both together reach 58.1. A separate NVFP4 configuration reaches 85.0, so the representation still matters. Native BF16 with equal scheduling and memory limits trails by 1.13–1.36× across reported workloads. Counts of 229 versus 537 MB and 0.0592 versus 0.0912 ms support less traffic, although these two implementations cannot isolate all causal contributions. [Further tests](https://openreview.net/forum?id=9a4dEL5xo8&noteId=8IHsxU6Qfy) give 6.3 MB of buffering against 52 MB FP32 per request, 2.52× kernel speed with staggered boundaries versus 2.69× synchronized, length buckets and a Kimi sweep favoring 16. No reviewer response to the [reminder](https://openreview.net/forum?id=9a4dEL5xo8&noteId=IlunFUGa1c) is archived.
- [s6ar](https://openreview.net/forum?id=9a4dEL5xo8&noteId=8UpH0stkWZ) asked about quantizing the rest of the model and a rank-16 accuracy dip. [Eight-seed W8A8 results and rank sweeps](https://openreview.net/forum?id=9a4dEL5xo8&noteId=2IsmSX1nuh) show small state-induced changes and a localized LiveCodeBench dip, plausibly noisy. Rank 16 is expensive regardless, at 0.74× FP32 in Table 3. [The reviewer maintained support](https://openreview.net/forum?id=9a4dEL5xo8&noteId=wawgdUGzcG) and asked for W4A4. [The added comparison](https://openreview.net/forum?id=9a4dEL5xo8&noteId=VL65tODE8l) gives AIME 81.0 versus 80.5 and GPQA 76.6 versus 77.0 under W4A4 with FP32 versus 8-bit state. This tests incremental compatibility, leaving accelerator-specific latency open.
- [tEE8](https://openreview.net/forum?id=9a4dEL5xo8&noteId=tt3M7MxCUq) valued exploiting the update path and challenged the dismissal of Mamba2, attribution of low-rank structure and the overhead as heads shrink. [The authors conceded prior observations](https://openreview.net/forum?id=9a4dEL5xo8&noteId=WdLewbGFV1), distinguished input quantizers from recurrent rounding, ran Q-Mamba state quantization on Qwen and confirmed the predicted size dependence. Speedup fell from 2.52× at 128×128 to 1.88× at 64×64 because records grow with side lengths and the state with area. [Three block power iterations from a fixed random start](https://openreview.net/forum?id=9a4dEL5xo8&noteId=kIEwgIQPXc) approximate the ideal fit in Eq. 5. [The reviewer announced an increase](https://openreview.net/forum?id=9a4dEL5xo8&noteId=4Qq6c6doqT), [acknowledged by the authors](https://openreview.net/forum?id=9a4dEL5xo8&noteId=qDirGfwRpf).

The [chair](https://openreview.net/forum?id=9a4dEL5xo8&noteId=pesw1EgNAW) credited BF16, lower precision and overhead tests in recommending acceptance.

## Carry forward

Give a competitor the same update schedule. Then run all four combinations of two add-ons at each target precision. Here an 8-bit incremental improvement becomes a joint requirement at 4 bits in one configuration. A screening rule that discards each apparently unhelpful part independently would discard both.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [daei](https://openreview.net/forum?id=9a4dEL5xo8&noteId=XxyWFg2wjp) | 50 | mixed | Raises useful serving and window costs but overlooks existing lower-bit results. |
| [s6ar](https://openreview.net/forum?id=9a4dEL5xo8&noteId=8UpH0stkWZ) | 70 | substantive | Identifies the rank-specific dip and revisits the joint quantization evidence after additional seeds. |
| [tEE8](https://openreview.net/forum?id=9a4dEL5xo8&noteId=tt3M7MxCUq) | 70 | substantive | Questions attribution against Mamba2 and follows the head-size and prior-work clarifications to a changed score. |

<!-- checked pages=1-18 reviews=all discussion=all -->
