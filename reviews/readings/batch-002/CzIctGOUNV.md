# PICO — Lossless Compression Stacked on Pruning and Quantization for Efficient LLM Inference

Coverage | Paper: pp. 1–15, all extracted text including references in the original paper. Revised appendices D–G are described in responses only | Reviews: 3/3 | Discussion: 25/25 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CzIctGOUNV](https://openreview.net/pdf?id=CzIctGOUNV) · [Reject](https://openreview.net/forum?id=CzIctGOUNV&noteId=1sRLZRfqKd)

## What is lossless here

The input is a checkpoint already pruned and quantized. [Equations 1–2, p. 3](https://openreview.net/pdf?id=CzIctGOUNV#page=3) normalize code, mask and correction bits by the cost of storing the full matrix at b bits, zeros included. PICO reconstructs those codes exactly. Quality loss incurred upstream still matters. [Sections 4.1–4.2, pp. 5–6](https://openreview.net/pdf?id=CzIctGOUNV#page=5) constrain XOR connections, share an inversion pattern across a group of bit-plane vectors, and skip patch flags on clean groups. PICO-S uses a shift register to broaden the representable patterns. [Figure 6, p. 7](https://openreview.net/pdf?id=CzIctGOUNV#page=7) explains the design. Increasing per-vector choices can inflate size to 131.3%, sharing reduces it to 89.6%, and skipping flags changes the preferred group size from 16 to eight.

[Table 2, p. 8](https://openreview.net/pdf?id=CzIctGOUNV#page=8) averages 11.91% and 18.05% additional reduction at 50% sparsity for PICO and PICO-S. The apparent 4.5× speedup over FP16 includes the move to INT4. PICO's own projected gain is 1/(1−0.1191), about 1.14×, assuming bytes determine latency.

## The hand calculation that found an export bug

[MJAW](https://openreview.net/forum?id=CzIctGOUNV&noteId=snvYnd9prI) reconstructed a ceiling. With eight encoded bits per 16 source bits and one mask bit per weight, INT4 already spends 50% + 25% before headers and patches. How can 60%-sparse rows save more than 25%? And why is the gain in [Table 3, p. 9](https://openreview.net/pdf?id=CzIctGOUNV#page=9) nearly constant from W3 to FP8 if the mask fraction is 1/b?

[The reply](https://openreview.net/forum?id=CzIctGOUNV&noteId=bRPljXGg07) resolves the first puzzle by disclosing widths of 13, 16 and 20 at 40%, 50% and 60% sparsity. The second exposed W3 and FP8 inputs exported as four-bit indices, while accuracy used the intended formats. Qwen3-32B ALPS W3 falls from 11.97% to 4.16% savings. ALPS FP8 rises from 11.83% to 26.29%. The invariance claim fails. [The layout reply](https://openreview.net/forum?id=CzIctGOUNV&noteId=ZMk5cGbXwV) itemizes a 50% Qwen3-14B example as 50% payload, 25% mask, 6.25% map, 0.78% flag and 5.68% patches. Only the main records are fixed-size. Tile pointers and FIFO traversal service variable patches. The stated four-bit patch position still needs explanation for widths of 20. The reply also separates 14B two-epoch recovery from 32B one-epoch recovery, consistent with [p. 15](https://openreview.net/pdf?id=CzIctGOUNV#page=15).

## What the competing designs buy

- [MJAW](https://openreview.net/forum?id=CzIctGOUNV&noteId=snvYnd9prI) also wanted novelty beyond flipping bits and the omitted bitmap baseline. [The authors](https://openreview.net/forum?id=CzIctGOUNV&noteId=n75QtcSiqa) distinguish choosing decoder maps from flipping input vectors. [Their complete decoder comparison](https://openreview.net/forum?id=CzIctGOUNV&noteId=aP1bu7sRkR) lowers the area advantage over XOR-S from 31% to 17%. A bitmap plus packed values takes 75% of dense INT4 against PICO’s 87.71%, but its full decoder consumes 4.69× the area. At equal decoder area it runs at a simulated 0.68× against PICO’s 1.10×.
- [XM9u](https://openreview.net/forum?id=CzIctGOUNV&noteId=IvuljJ3mHW) challenged latency, metadata locality, dequantization and missing compression literature. [The simulation](https://openreview.net/forum?id=CzIctGOUNV&noteId=BzM7aAIPNu) counts patch stalls. [The placement explanation](https://openreview.net/forum?id=CzIctGOUNV&noteId=dxF2DaV6Rp) puts decoding between DRAM and an edge NPU. [XM9u withdrew two objections](https://openreview.net/forum?id=CzIctGOUNV&noteId=I27ryvSMp8) and updated to 2. [The second response](https://openreview.net/forum?id=CzIctGOUNV&noteId=vYvoE968zW) and [revision summaries](https://openreview.net/forum?id=CzIctGOUNV&noteId=alf2LEMQZf) [one round apart](https://openreview.net/forum?id=CzIctGOUNV&noteId=06O74pPlF5) report additional models and workloads. The final review still asks whether the full bitmap decoder is affordable as a fraction of the chip and faster when allowed that area. A simulation at one decoder budget cannot decide that.
- [UZaK](https://openreview.net/forum?id=CzIctGOUNV&noteId=esylK2lWtN) identified two inconsistencies and requested AutoPrune. [The corrections](https://openreview.net/forum?id=CzIctGOUNV&noteId=KrTlzSnksn) change Qwen2.5-7B at 60% to 21.54%, reversing the ordering against XOR-S at 20.80%, and reconcile Qwen3-14B Wanda AWQ accuracy at 65.65%. [New tests](https://openreview.net/forum?id=CzIctGOUNV&noteId=kfzNHD8Gnw) include AutoPrune and SparseGPT.

[MJAW's late citation objection](https://openreview.net/forum?id=CzIctGOUNV&noteId=ag89mDks54) was [disputed by XM9u](https://openreview.net/forum?id=CzIctGOUNV&noteId=dKkllhJDEs) over PDF versus metadata, with [the authors reporting removal](https://openreview.net/forum?id=CzIctGOUNV&noteId=hquBalaakj). The [chair](https://openreview.net/forum?id=CzIctGOUNV&noteId=lgx9NCtI2h) cited workload coverage, latency, bitmap comparison and venue fit despite two favorable scores. Retain the arithmetic check. Predict which quantities must change when bit width changes, inspect the serialized input, then compare storage and speed over several hardware budgets.

Additional thread records · [Area Chair c9x1 12](https://openreview.net/forum?id=CzIctGOUNV&noteId=Lee2Mjmovi) · [Authors 14](https://openreview.net/forum?id=CzIctGOUNV&noteId=4xFlsDCFuS) · [Authors 15](https://openreview.net/forum?id=CzIctGOUNV&noteId=8SaK47iPgw) · [Authors 16](https://openreview.net/forum?id=CzIctGOUNV&noteId=gcM4wi7H0l) · [Authors 17](https://openreview.net/forum?id=CzIctGOUNV&noteId=N9dQMgDH86) · [Authors 18](https://openreview.net/forum?id=CzIctGOUNV&noteId=DzgkzyRahr) · [Authors 19](https://openreview.net/forum?id=CzIctGOUNV&noteId=NIkIfYq1ju) · [Area Chair c9x1 21](https://openreview.net/forum?id=CzIctGOUNV&noteId=AHn3OXFIqA) · [Authors 23](https://openreview.net/forum?id=CzIctGOUNV&noteId=d6mWTwH8aE) · [Authors 24](https://openreview.net/forum?id=CzIctGOUNV&noteId=V4XK19uG3g)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [XM9u](https://openreview.net/forum?id=CzIctGOUNV&noteId=IvuljJ3mHW) | 60 | substantive | Connects stalls and metadata placement to execution and follows up with prior literature. Some references come from another reviewer. |
| [UZaK](https://openreview.net/forum?id=CzIctGOUNV&noteId=esylK2lWtN) | 70 | substantive | Locates two inconsistent comparisons. One corrected cell changes the ordering, a finding that can be checked independently. |
| [MJAW](https://openreview.net/forum?id=CzIctGOUNV&noteId=snvYnd9prI) | 80 | substantive | Reconstructs the mask overhead and checks bibliographic details again in discussion. The bit ceiling stands without a provenance inference. |

<!-- checked pages=1-15 reviews=all discussion=all -->
