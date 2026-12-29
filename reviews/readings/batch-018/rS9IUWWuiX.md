# Block-GTQ: RoPE-Block Rate Allocation for KV-Cache Quantization
Coverage | Paper: archived extracted text pp. 1–42 of 42 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=rS9IUWWuiX) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=rS9IUWWuiX&noteId=cI4CqSqXLQ)

## Why a pair is plausible and what the proof buys

[Section 3](https://openreview.net/pdf?id=rS9IUWWuiX#page=4) decomposes the key contribution to a logit into rotary pairs. The norm of the reconstruction error on each pair survives the position rotation. Triangle and Cauchy–Schwarz give an additive worst-case expression. The practical score averages marginal query and key energies and weights them by a prescribed fourfold distortion decrease per added bit. [Appendix A](https://openreview.net/pdf?id=rS9IUWWuiX#page=15) carefully separates the steps. The marginal score bounds a paired norm product with matching marginals. Grouped rotations can put error into even a zero-input pair. The reference distortion theorem uses a different codec variant. Greedy allocation is exact for separable diminishing returns with equal increment costs. Physical packing and actual logit distortion lie outside this guarantee. Authors disclose AI writing, design feedback and consistency checks [on p. 10](https://openreview.net/pdf?id=rS9IUWWuiX#page=10).

[Tables 1 and 7](https://openreview.net/pdf?id=rS9IUWWuiX#page=19) report better K-only logit MAE than uniform in every tested layer, with the MLA path measuring its rotary branch. [Table 10](https://openreview.net/pdf?id=rS9IUWWuiX#page=21) makes the strongest intervention. On paired 4K Qwen2.5-7B retrieval, uniform K-only fails while V-only equals FP16 at 72.22%. Keeping the mixed partition, rotations and group norms but switching all key widths to three yields 0.34%. Restoring mixed widths yields 72.22%. Grouping alone is inadequate. This still allows arbitrary mixed schedules to work. [Table 14](https://openreview.net/pdf?id=rS9IUWWuiX#page=23) varies scores on a different model. Direct logit scoring trails the energy default by only 0.14 points and wins multi-query.

The model and budget matter. On Qwen2.5-32B [Table 25](https://openreview.net/pdf?id=rS9IUWWuiX#page=29), LongBench gains 7.19 points at K2V2 but loses 0.48 at K3V3. In [Table 36](https://openreview.net/pdf?id=rS9IUWWuiX#page=42), substituting the nonrotary branch alone buys far more on GLM, while changing only the rotary branch buys more on DeepSeek-V2-Lite-Chat. A branch-codec replacement is distinct from moving a bit between branches.

## Why each review matters

- [CjYa](https://openreview.net/forum?id=rS9IUWWuiX&noteId=I9nYNbxPAW) asks for the missing channel-wise energy, attention-distortion and alternative channel-sensitivity controls under a common codec and budget. The score uses pairing without explicitly using frequency or offset. [Table 29](https://openreview.net/pdf?id=rS9IUWWuiX#page=31) gives useful accounting for other methods but mixes analytic, residual and logical rates. This review also requests larger-batch, jointly quality-validated latency with packing overhead separated.
- [PkpF](https://openreview.net/forum?id=rS9IUWWuiX&noteId=mdZB1MJ6rJ) derives a practical competitor. Since the layout uses nibbles for widths one through four [on p. 35](https://openreview.net/pdf?id=rS9IUWWuiX#page=35), uniform K4V4 should fit the same containers as K3V3. [Table 33](https://openreview.net/pdf?id=rS9IUWWuiX#page=38) reports 132 bytes per token per KV head for uniform K3V3 versus 158 for mixed, equivalent to 4.125 and 4.9375 allocated bits per coordinate across K and V. Ask what uniform can do with the available bytes. The reviewer also flags missing FP8, AIME uncertainty, flat Qwen FP16 retrieval and unusual KIVI KL. [Table 17](https://openreview.net/pdf?id=rS9IUWWuiX#page=25) places the ceiling in multi-answer tasks. A longer generation cap would test truncation. [Table 8](https://openreview.net/pdf?id=rS9IUWWuiX#page=20) localizes the cited KIVI values to one configuration. A software bug remains conjectural.
- [8jzK](https://openreview.net/forum?id=rS9IUWWuiX&noteId=k2yQBNY4U4) challenges novelty relative to frequency-sensitive and mixed-rate methods including FreqKV and SpectrumQuant. The contribution to defend is the particular pairing, proxy and packed implementation. The review proposes no isolating experiment.

[The chair](https://openreview.net/forum?id=rS9IUWWuiX&noteId=8xTmchQKTe) cites additional physical-memory and batched tests in rebuttal, but no author replies survive in this archive. Their results cannot be verified here. [Tables 31–32](https://openreview.net/pdf?id=rS9IUWWuiX#page=37) show batch-one mixed K3V3 slower than graphed FP16 throughout the quality-tested interval. The 8% win at one million tokens is an execution result beyond that interval.

## Textbook consequence

Run two independent controls. Shuffle width assignments while keeping the histogram, then change pair membership while retaining physical storage and the same grouping machinery. Compare a uniform method allowed to use spare container bits. These tests separately assess placement, grouping and value to a device owner.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [CjYa](https://openreview.net/forum?id=rS9IUWWuiX&noteId=I9nYNbxPAW) | 70 | substantive | Separates pair coupling from the score and proposes channel controls, with byte and latency checks. Cannot establish inferiority without those experiments. |
| [PkpF](https://openreview.net/forum?id=rS9IUWWuiX&noteId=mdZB1MJ6rJ) | 70 | substantive | Deduces a four-bit comparator from nibble packing and traces unusual task scores to an output-cap hypothesis. Suspected bug remains unverified. |
| [8jzK](https://openreview.net/forum?id=rS9IUWWuiX&noteId=k2yQBNY4U4) | 60 | mixed | Compares the discovery path with specific frequency methods. Does not test equivalence of the allocation units or codecs. |

<!-- checked pages=1-42 reviews=all discussion=all -->
