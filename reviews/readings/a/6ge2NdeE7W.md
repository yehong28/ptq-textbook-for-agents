# SealKV and the contribution that strengthens a competitor

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=6ge2NdeE7W#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6ge2NdeE7W) · [Chair](https://openreview.net/forum?id=6ge2NdeE7W&noteId=lKrXsCwgRs) · [Accept](https://openreview.net/forum?id=6ge2NdeE7W&noteId=EcFm82vyhM)

## What sealing buys

The newest token need not enter its final representation immediately. In §§2–3 (pp. 3–6), a protected window gives a block time to complete, so its rows can be encoded against a known mean. A rotation redistributes a shared mean while preserving its norm. Completed blocks let the encoder estimate a local mean and code each residual relative to the stored version. Equations 6–7 add the key correction per block and weight the value correction by attention mass. Those operations let attention use compressed history directly.

Table 3 (p. 8) raises a productive problem. Adding block-mean subtraction to other quantizers improves all 30 reported GPT-OSS comparisons at a small extra storage cost. A good intervention is portable. Portability also makes it harder to establish why the rest of the proposed system is necessary.

## Three tests of the full system

* [ktKc](https://openreview.net/forum?id=6ge2NdeE7W&noteId=V3nbUlrYGl) identified prior delayed grouping, concurrent trellis coding and sequence-wide key smoothing. The [codebook swap](https://openreview.net/forum?id=6ge2NdeE7W&noteId=F3iL3TFbH7) retains much of the benefit with QTIP-1MAD. More informative for novelty, the [mean comparison](https://openreview.net/forum?id=6ge2NdeE7W&noteId=SxImc7wKH9) holds the code and protected regions fixed. At two-bit payload, per-block means give KL of 0.01917 versus 0.03279 with running means stored at equal cost. Both use BF16 means and 3.125 total bits per sealed value in this ablation. This identifies locality separately from side information.
* [9QPU](https://openreview.net/forum?id=6ge2NdeE7W&noteId=ZI9SZBc8Jh) asked what remains beyond the enhanced baselines and how the system fares under load. [Matching means and protected regions](https://openreview.net/forum?id=6ge2NdeE7W&noteId=EcaoP6Lyvu) still gives SealKV lower KL on Qwen3-8B, although some enhanced alternatives edge ahead on individual GPT-OSS tasks. [Component removals and H200 tests](https://openreview.net/forum?id=6ge2NdeE7W&noteId=t1bfpn7O8h) strengthen the systems case. In [continuous batching](https://openreview.net/forum?id=6ge2NdeE7W&noteId=ghkpQ69DtQ), median latency worsens at one concurrent request but improves at 16. A large gain in time to first token under queue buildup describes a different workload from isolated prefill.
* [Gjey](https://openreview.net/forum?id=6ge2NdeE7W&noteId=qj0fzWmerk) challenged the throughput denominator, context, metadata and weak baseline. At 64K, Table 8 (p. 17) gives K2V2 3.44× BF16 peak decode throughput on H100 and 0.93× at batch one. [Including prefill on H200](https://openreview.net/forum?id=6ge2NdeE7W&noteId=4nbH8dkskn) gives 1.08× for 1K generated tokens. [Isolated prefill](https://openreview.net/forum?id=6ge2NdeE7W&noteId=zmjCm0fy8v) takes 27% longer. [Matched protection and 64K quality](https://openreview.net/forum?id=6ge2NdeE7W&noteId=BhIwD0qc7e) help, but [changing which layers are compressed](https://openreview.net/forum?id=6ge2NdeE7W&noteId=MTlJXuvLKp) rescues TurboQuant's Qwen3-4B retrieval from 0 to 94 at higher storage. The [whole cache](https://openreview.net/forum?id=6ge2NdeE7W&noteId=Ncu5vwykVq) saves a factor of 4.35 at 4K versus 6.6 for sealed history. [Gjey maintained weak acceptance](https://openreview.net/forum?id=6ge2NdeE7W&noteId=GoP4wTvw0B).

## How to read the outcome

The [decision](https://openreview.net/forum?id=6ge2NdeE7W&noteId=EcFm82vyhM) is acceptance despite the critical [chair assessment](https://openreview.net/forum?id=6ge2NdeE7W&noteId=lKrXsCwgRs). The authors credit concurrent CPTC with the base search, codebook and short-window operating point. The relationship between submissions remained open. Preserve the transferable finding. To isolate the extra value of the codec, put the strongest mean-enhanced scalar alternative through the same serving workload with matched protection, effective storage and kernel effort. Neither removal of a component nor substitution of another trellis code answers that question.

## What the supplement changes

The reference algorithm batches whole blocks. In the serving path a completed 16-token block supplies a mean, one position is encoded per decode step, and positions are batched across layers, heads and sequences (§H, pp. 23–24). The 256-row ring protects 225–256 recent tokens, beyond a fixed 128-token prefix. The 2.41-bit figure applies only to sealed K2V2 history. Three-bit payloads are reference configurations. The 1M × 32 BF16 kernel comparator is projected from 256K (§C, p. 16, Table 10, p. 18).

Cost per completed request is also distinct from throughput. On 337 paired SWE-bench traces, K4V4 generated 13% more tokens on average and 31% more at the 90th percentile than BF16 (Table 11, p. 18). Thirteen instances lacking complete traces were excluded. A fixed generation length cannot capture that workload effect.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [9QPU](https://openreview.net/forum?id=6ge2NdeE7W&noteId=ZI9SZBc8Jh) | 60 | substantive | Asks how much survives stronger baselines and load. No recorded reassessment of the controlled results. |
| [Gjey](https://openreview.net/forum?id=6ge2NdeE7W&noteId=qj0fzWmerk) | 70 | substantive | Challenges the throughput denominator and context conditions, then reassesses the practical case after the reply. |
| [ktKc](https://openreview.net/forum?id=6ge2NdeE7W&noteId=V3nbUlrYGl) | 70 | substantive | Triangulates delayed grouping, smoothing and competing trellis codes. The comparison identifies a replaceable component. |

<!-- checked pages=1-25 reviews=all discussion=all -->
