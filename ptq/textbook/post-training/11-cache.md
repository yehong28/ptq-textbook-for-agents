# KV-cache quantization

## Core

- [KVQuant (2024)](https://arxiv.org/abs/2401.18079) — Per-channel keys before rotary embedding, offline calibration, nonuniform levels and separate outliers address persistent channel structure. The method establishes why the coordinate system at write time matters. A new prompt can move beyond the fitted distribution. · [Repository walkthrough](../../repository-walkthroughs/091-KVQuant.md)

- [KIVI (2024)](https://arxiv.org/abs/2402.02750) — The calibration-free alternative groups keys across positions and values across channels, retaining a recent high-precision residual. It makes the asymmetry of the two tensors concrete. A token's precision can now change while the sequence grows. · [Repository walkthrough](../../repository-walkthroughs/258-KIVI.md)

- [GEAR (2024)](https://arxiv.org/abs/2403.05527) — A low-bit approximation is supplemented by a low-rank error term and sparse exceptions. This introduces structured residual correction as an alternative to uniformly increasing the bit width. Matrix error and future attention error may favor different corrections. · [Repository walkthrough](../../repository-walkthroughs/core/2403.05527.md)

- [QJL (2024)](https://arxiv.org/abs/2406.03482) — A sign sketch of a random projection pairs with an asymmetric inner-product estimator. This makes preserving query-key products a separate objective from reconstructing individual coordinates. Taking softmax still changes the statistical problem. · [Repository walkthrough](../../repository-walkthroughs/core/2406.03482.md)

## Methods

### Grids, transforms and the timing of a cache write

- [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888) — Per-token rounding of keys and values enters the student training graph. This learned alternative to frozen-model calibration does not automatically simulate a cache whose earlier entries change precision as it grows.

- [WKVQuant (2024)](https://arxiv.org/abs/2402.12065) — A joint weight and cache recipe introduces two-dimensional cache quantization and cross-block reconstruction. A combined score makes it important to separate weight error, key error and value error.

- [QuaRot (2024)](https://arxiv.org/abs/2404.00456) — Function-preserving rotations spread outliers before low-bit quantization across the model, including the cache. A rotation that reduces coordinate peaks need not minimize changes to the attention output.

- [SKVQ (2024)](https://arxiv.org/abs/2405.06219) — Rearranged channels, group clipping and a high-precision sliding window combine range control with recency. Old evidence can still matter more than the newest tokens.

- [Output-Aware Rotation for INT2 KV-Cache Quantization (2026)](https://arxiv.org/abs/2608.02691) — OptR optimizes error after the attention output projection, including directions where heads interact. The resulting basis depends on which future queries appear during calibration.

- [PRO-KV (2026)](https://arxiv.org/abs/2612.19709) — Subtracting a request-specific key offset before rotary embedding and restoring it exactly addresses common components that waste quantizer range. A single prompt mean can become stale across topic changes.

- [Locating the Errors That Matter in a Quantized KV Cache (2026)](https://arxiv.org/abs/2612.38796) — Matched-energy interventions show that correcting a particular error direction can matter more than correcting a large norm. First-layer key protection is a strong comparator whose transfer across architectures needs testing.

### Choosing positions and precision

- [IntactKV (2024)](https://arxiv.org/abs/2403.01241) — Constructing pivot-token cache entries with the original model protects a sensitive prefix even under weight quantization. Keeping already damaged entries at high precision would answer a different question.

- [ZipCache (2024)](https://arxiv.org/abs/2405.14256) — Channel-separable token quantization and a normalized attention score target salient tokens while accounting for unequal exposure. Observed importance cannot fully anticipate an unseen query.

- [KVTuner (2025)](https://arxiv.org/abs/2502.04420) — Searching layer-specific key and value bit pairs replaces a single global precision split. A configuration selected on short contexts can miss long-lived retrieval errors.

- [KVSink (2025)](https://arxiv.org/abs/2508.04257) — Predicting sink tokens extends protection beyond a fixed prefix. Whether a sink needs accurate keys, values or both depends on what the head does with it.

- [AnTKV (2025)](https://arxiv.org/abs/2506.19505) — An anchor score directs special treatment to tokens sensitive to aggressive vector quantization. The retained anchors and their precision count toward the quality comparison.

- [MoQAE (2025)](https://arxiv.org/abs/2506.07533) — Learns a router that selects quantization policies by chunk. Its experts correspond to different precision choices. Compare it with a fixed layer policy at the same average rate to isolate the value of conditioning on the input.

### Encoding vectors and products

- [Coupled Quantization (2024)](https://arxiv.org/abs/2405.03917) — Encoding channels together exploits dependencies lost by scalar grids. The useful grouping can change with the head and with rotary position.

- [PolarQuant by Wu and colleagues (2025)](https://arxiv.org/abs/2502.00527) — Grouping paired rotary coordinates into radii and angles tackles channel outliers in keys. Equal angular errors have different score effects at different radii.

- [PolarQuant by Han and colleagues (2025)](https://arxiv.org/abs/2502.02617) — A distinct method combines random preconditioning with a polar representation to obtain predictable angle distributions. The resulting distortion guarantee needs interpretation after softmax.

- [TurboQuant (2025)](https://arxiv.org/abs/2504.19874) — Random rotation and scalar reconstruction target vector distortion. A separate inner-product variant sketches the residual with QJL to remove estimation bias. Which objective serves a particular attention head remains open.

- [CommVQ (2025)](https://arxiv.org/abs/2506.18879) — An additive codebook constrained to commute with rotary embedding incorporates positional structure directly. Its symmetry reduces the space of available codebooks.

- [VecInfer (2025)](https://arxiv.org/abs/2510.06175) — Smoothing and Hadamard transforms reshape the key distribution before vector coding. Compare with scalar grids in the same transformed basis to isolate the contribution of the codebook.

### Changing what the model stores or learns

- [RAQ-MLA (2026)](https://arxiv.org/abs/2610.33625) — In multi-head latent attention the stored tensors are a compressed latent and a positional key. Separate value- and score-sensitive transformations address their different roles. Ordinary key and value assignments cannot simply be copied onto these tensors.

- [ReQAT (2026)](https://arxiv.org/abs/2606.15682) — Joint calibration of pre-rotation scaling and post-rotation shifts initializes four-bit cache recovery in reasoning models. Matching these transformations before training separates what calibration achieves from what the student learns.

### When the model also has recurrent memory

- [STEPQuant (2026)](https://arxiv.org/abs/2609.38169) — In delta-rule recurrent states, memory lifetime and key-row sensitivity inform allocation and two-axis scale fitting. Rewriting state every step introduces errors absent from an append-only cache.

- [Preserving Updates in Low-Bit Recurrent State Quantization (2026)](https://arxiv.org/abs/2610.15709) — A low-rank update buffer and directional rounding address updates that disappear or reverse. Their benefits depend on the dynamics of the recurrent part of the model.

- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (2026)](https://arxiv.org/abs/2611.38968) — A joint sweep distinguishes key-value errors from recurrent-state errors across hybrid model families. Weak interaction on one family cannot establish separability for every recurrence.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p11)

[Scissorhands](../../../output/main-conference.html#paper-Q348) · [Coupled Quantization](../../../output/main-conference.html#paper-Q358) · [KIVI](../../../output/main-conference.html#paper-Q078) · [KVQuant](../../../output/main-conference.html#paper-Q356) · [MiniCache](../../../output/main-conference.html#paper-Q396) · [ZipCache](../../../output/main-conference.html#paper-Q374) · [AQUA-KV](../../../output/main-conference.html#paper-Q136) · [Cake](../../../output/main-conference.html#paper-Q112) · [CommVQ](../../../output/main-conference.html#paper-Q123) · [KVTuner](../../../output/main-conference.html#paper-Q121) · [KVzip](../../../output/main-conference.html#paper-Q464) · [Lexico](../../../output/main-conference.html#paper-Q118) · [MUSTAFAR](../../../output/main-conference.html#paper-Q425) · [NSNQuant](../../../output/main-conference.html#paper-Q414) · [PolarQuant](../../../output/main-conference.html#paper-Q419) · [PrefixKV](../../../output/main-conference.html#paper-Q434) · [QuantSpec](../../../output/main-conference.html#paper-Q140) · [CAPKV](../../../output/main-conference.html#paper-Q246) · [EntroKV](../../../output/main-conference.html#paper-Q173) · [ParisKV](../../../output/main-conference.html#paper-Q215) · [PatternKV](../../../output/main-conference.html#paper-Q251) · [RaBitQCache](../../../output/main-conference.html#paper-Q194) · [STAR-KV](../../../output/main-conference.html#paper-Q150) · [xKV](../../../output/main-conference.html#paper-Q154)

### Manuscript studies

#### I.11.1 · Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time

**NeurIPS 2023 · #348** · Zichang Liu, Aditya Desai, Fangshuo Liao, Weitao Wang, Victor Xie, Zhaozhuo Xu, Anastasios Kyrillidis, Anshumali Shrivastava

[Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a452a7c6c463e4ae8fbdc614c6e983e6-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=1) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=9)

Scissorhands limits the number of earlier keys and values a language model stores during generation. It tracks how often each entry receives low attention over a recent history of queries. When the cache exceeds its budget, it protects a window of recent tokens and uses the counts to remove older entries that repeatedly received low scores.

At generation step t, the algorithm counts attention probabilities below 1/t over the history window. It resets the counts for protected tokens to zero and drops the entries with the highest remaining counts. Each compression event removes a number of entries equal to half the budget, leaving space for subsequent tokens. The authors give later layers more capacity and divide each layer’s allocation equally among its heads.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=1) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=9)

The authors split C4 examples into three length ranges and compare perplexity using the full cache, the recent window alone and their retention rule. A separate HellaSwag experiment adds four-bit quantization to cache compression.

The C4 comparison uses OPT-13B throughout. Its middle length group contains sequences between 512 and 1,024 tokens, where the recent-window, full-cache and Scissorhands perplexities are 29.3823, 9.1017 and 9.1011. The HellaSwag comparison fixes Scissorhands compression at twofold and reports accuracy with and without additional quantization for both OPT-6B and OPT-13B.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=1) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=7) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=9)

On OPT-13B C4 sequences of 256–512 tokens, recent-window perplexity is 81.8297 versus 8.7968 with full cache and 8.7972 with Scissorhands. At 1,024–2,048 tokens the values are 15.5883, 9.3005 and 9.3009 (Table 3). HellaSwag accuracy is 0.720 for all three OPT-13B settings in Table 4, including four bits with 2× cache compression.

##### From the paper  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=9)

> “At all sequence lengths, SCISSORHANDS's performance is comparable against the full cache model, while Local Window incurs a significant quality loss.”

##### Our interpretation of the idea

A name introduced early in a passage may keep attracting attention long after it falls outside a recent window. The severe short-sequence loss makes it worth checking which older entries are essential. I would compare past attention with preserving only the first few positions at the same cache budget. That would separate recurring references from a fixed preference for opening tokens.

#### I.11.2 · KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization

**NeurIPS 2024 · #358** · Tianyi Zhang, Jonah Yi, Zhaozhuo Xu, Anshumali Shrivastava

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/05d6b5b6901fb57d2c287e1d3ce6d63c-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=5) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=9)

Coupled Quantization gives several coordinates in a key or value vector one shared code. The code selects a representative vector from a table. For example, the one-bit setting uses an eight-bit index for a group of eight coordinates. A recent window of 32 tokens remains in FP16.

For each group of channels, the calibration data supply one short vector per observed token. The authors cluster these vectors and store the centers. During generation the cache records the index of a center for the whole group. This permits different combinations of values along the coordinates of a group. The paper considers both ordinary clustering and a version that uses second-order information to weight approximation errors.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=1) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=7) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=9)

The authors change how many coordinates share that index while keeping the window fixed. They evaluate Llama 2 on five multiple-choice tasks and compare the accuracy on each with the same model using an entirely FP16 cache.

The authors fit the centers once using 16 WikiText-2 sequences of 2,048 tokens each. For the four-, two- and one-bit settings in Table 4, a single eight-bit index covers two, four or eight coordinates respectively. The reported mean gives one score each to WinoGrande, PIQA, ARC-Challenge, ARC-Easy and HellaSwag.

##### Reported results  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=9)

In Table 4 the five-task average for Llama 2 7B goes from 64.768 with the original FP16 cache to 64.860 at four bits per compressed activation, 64.510 at two bits and 64.150 at one bit. At one bit HellaSwag falls from 57.14 to 55.11, while WinoGrande rises from 68.90 to 69.14.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf#page=1)

> “couples multiple key/value channels together for quantization to exploit their interdependence”

##### Our interpretation of the idea

We would judge a one-bit cache on a workload with a stated length distribution. The fixed high-precision window accounts for almost everything near the start and very little far into a long document. Preserving it could also protect local dependencies. Measuring the same examples with different window lengths would separate that benefit from the grouped representation.

#### I.11.3 · KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache

**ICML 2024 · #078** · Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf) · [Proceedings](https://proceedings.mlr.press/v235/liu24bz.html) · [OpenReview](https://openreview.net/forum?id=L057s2Rq8O)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=3)

A transformer saves one key and one value vector per past token. The authors find that large key entries recur in particular channels. KIVI gives each channel its own scale across a group of tokens, so an extreme entry does not widen the grid for other channels. Values show no comparable pattern. Their scales apply to groups of channels within a single token.

The choice of axis determines when the cache can be compressed. Keys wait in full precision until the buffer contains a prescribed multiple of the group size. KIVI quantizes them together and clears the buffer. Values can be compressed individually as they leave a queue of recent tokens. To score past tokens, the query reads both compressed and recent keys and concatenates the resulting scores.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=3)

The authors simulate two-bit attention caches under all four combinations of grouping keys and values by channel or token. These runs quantize every entry in groups of 32. They then test KIVI with a residual length of 128, leaving a recent portion of the cache at high precision. Evaluation includes reading comprehension and arithmetic reasoning.

The simulated comparison rounds the entire cache and converts it back before the attention calculation. The per-channel implementation pads incomplete groups. Table 1 gives all four axis combinations for Llama 2 13B. Table 3 includes the streaming version that maintains an uncompressed recent window. The task columns include CoQA, TruthfulQA and GSM8K alongside the corresponding full-precision references.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=3)

On Llama-2-13B, simulated two-bit G32 caches with both tensors grouped by channel scored 2.88 on CoQA and 0.00 on GSM8K. Changing just the values to per-token raised these to 63.53 and 12.21. Even then GSM8K lagged the 16-bit score of 22.67. KIVI with a high-precision recent window reached 20.77 at extra storage cost (Tables 1 and 3).

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bz/liu24bz.pdf#page=4)

> “Unlike key cache, value cache does not show the channel-wise outlier pattern.”

##### Our interpretation of the idea

Attention keys determine which earlier positions are selected. Their extreme values often recur in particular channels. Values supply the retrieved content and need not share that pattern. Changing only the value grouping tests the cost of imposing one layout on both tensors. Adding the recent window also changes storage, so the final recovery has two distinct sources.

#### I.11.4 · KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization

**NeurIPS 2024 · #356** · Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=1) · [pp. 4–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=4) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=9)

KVQuant changes how a language model stores the attention keys and values for earlier tokens. It rounds keys by channel before applying the positional rotation. Each layer gets its own set of quantization levels, with large outlying entries stored separately. The attention calculation then reads from this compressed history as the model generates more text.

The authors inspect the same key coordinates across successive tokens. Before positional rotation, some channels repeatedly contain large values. After rotation the large coordinates move between paired channels. The implementation therefore stores the compressed key before rotation and applies the position information when reading it. For values the quantization ranges follow individual tokens. Entries outside the dense range are recorded separately, with their positions, and contribute to the storage estimate.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=7)

The authors measure perplexity as well as scores on individual LongBench tasks. The latter include summarizing multiple news articles in MultiNews and answering questions about research papers in Qasper. The reported storage estimates use the average prompt length.

The LongBench experiment caps the input at 31,500 tokens for the 32K checkpoint. The three-bit KVQuant configuration separates 1% of entries as outliers. The table includes KIVI and the uncompressed model. It reports task scores separately from average bits per entry, which include storage in addition to the three-bit codes.

##### Reported results  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=7) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=9)

On Llama-2-7B-32K the LongBench average is 31.21 for KVQuant and 31.96 for FP16. MultiNews moves from 22.15 to 16.54 and Qasper from 10.51 to 13.67. At the average prompt length, the authors estimate 3.33 bits for this KVQuant setting and 3.17 for KIVI.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=1)

> “we quantize Key activations before the rotary positional embedding to mitigate its impact on quantization”

##### Our interpretation of the idea

We put more weight on MultiNews than on the average when the application requires synthesizing several sources. The gain on Qasper can cancel a summarization loss in a spreadsheet but cannot help a reader who only requests summaries. We would also match actual bytes on the same prompt lengths before treating the methods as equally costly.

#### I.11.5 · MiniCache: KV Cache Compression in Depth Dimension for Large Language Models

**NeurIPS 2024 · #396** · Akide Liu, Jing Liu, Zizheng Pan, Yefei He, Gholamreza Haffari, Bohan Zhuang

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/fd0705710bf01b88a60a3d479ea341d9-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=1) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=9)

MiniCache compresses entries for the same token across neighboring layers of a language model. It combines the directions of similar attention vectors and retains the length of each vector separately. A threshold determines which dissimilar entries remain separate. The model reconstructs the inputs needed by each layer from this representation.

For a pair of layers the method divides each vector by its norm, computes the angle between the two unit vectors and interpolates along the shorter arc of the unit sphere. It records the resulting direction together with information about the original lengths. Entries whose angular separation places them in the retained set bypass interpolation. The method applies this procedure to the key and value states of corresponding token positions.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=8)

The authors vary the threshold on the same Llama 2 7B checkpoint and evaluate conversational question answering, arithmetic word problems and truthfulness. They report the scores at multiple points between the two extreme threshold settings.

The threshold sweep includes 0, 0.01, 0.02, 0.05, 0.1 and 1. The authors give CoQA, GSM8K and TruthfulQA scores for each threshold and separately vary the interpolation parameter that determines where on the arc to place the merged direction. The figures below use the retention sweep.

##### Reported results  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=9)

On Llama 2 7B, thresholds 0, 0.05 and 1 give GSM8K scores of 0.108, 0.152 and 0.159. The corresponding CoQA scores are 0.603, 0.647 and 0.643.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/fd0705710bf01b88a60a3d479ea341d9-Paper-Conference.pdf#page=1)

> “KV cache states exhibit high similarity between the adjacent layers in the middle-to-deep portion of LLMs”

##### Our interpretation of the idea

The largest gain on math occurs when some exceptions first become available. We would want a curve against measured bytes before recommending a threshold. Two thresholds could be very close in quality while keeping substantially different numbers of entries. The very small change in conversational accuracy also needs repeated evaluations to support a preference.

#### I.11.6 · ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification

**NeurIPS 2024 · #374** · Yefei He, Luoming Zhang, Weijia Wu, Jing Liu, Hong Zhou, Bohan Zhuang

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7e57131fdeb815764434b65162c88895-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=1) · [pp. 5–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=5)

ZipCache assigns higher precision to the cached keys and values of tokens that receive more attention. An early token can receive attention from more positions than a late one. The authors normalize each score by the number of later positions that can access the token.

Each selected query supplies one row of the matrix of attention weights. The method combines those rows to estimate how much individual earlier tokens contribute across the prompt. Causal masking limits which pairs can contribute. The authors use the resulting ranking to decide which entries keep finer levels and which are represented more coarsely. Their implementation computes the selected rows separately from the main attention operation.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=1) · [pp. 6–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=6)

To estimate these scores without reading every attention weight, the authors sample query positions. They compare special tokens, random positions, the most recent positions and a combination of random and recent ones. The experiment keeps the proportions assigned to the two precision levels fixed and includes scoring with all queries.

The sampled strategies use 10% of the prompt positions as probes. The all-position run provides a reference ranking computed from the entire prompt. The fraction of queries used to estimate importance is separate from the 40% and 60% shares of the cache assigned to the two precisions. The authors evaluate how often each version produces the correct GSM8K answer.

##### Reported results  ·  [pp. 6–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=6)

On Llama 3 8B and GSM8K the reported accuracies are 46.78 for special-token probes, 47.46 for random probes, 51.10 for recent probes, 52.08 for random plus recent and 52.54 for all positions. The precision split is 40% and 60%.

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7e57131fdeb815764434b65162c88895-Paper-Conference.pdf#page=7)

> “Among the four strategies examined, a hybrid approach that combines recent tokens with randomly selected tokens emerges as the most effective.”

##### Our interpretation of the idea

A special token may receive a great deal of attention without being a useful place to measure what the next answer will need. We read the result as a warning about treating those two roles as interchangeable. Including recent queries is valuable here. Whether their advantage survives when the question comes before the supporting passage is a separate question.

#### I.11.7 · Cache Me If You Must: Adaptive Key-Value Quantization for Large Language Models

**ICML 2025 · #136** · Alina Shutova, Vladimir Malinovskii, Vage Egiazarian, Denis Kuznedelev, Denis Mazur, Surkov Nikita, Ivan Ermakov, Dan Alistarh

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/shutova25a.html) · [OpenReview](https://openreview.net/forum?id=COowwJOAZi)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=3)

AQUA-KV uses linear regression to predict the next layer’s keys from the previous layer’s reconstructed keys. It then predicts values from the previous values and the newly reconstructed keys. For each prediction it stores a quantized version of the remaining error. A competing method, KVSharer, assigns two layers a common cache.

At calibration time the first layer supplies the initial pair of key and value matrices. At each later layer the regression targets come from an ordinary forward pass. For the inputs to the next regression, the algorithm first encodes and decodes the residuals with the chosen quantizer and adds the predictions back. During generation, the reconstruction proceeds in the same layer order and only one layer needs to be expanded at a time.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=1) · [pp. 3–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=7)

The authors also run KVSharer with one or four pairs selected by its own procedure and test HIGGS directly with groups of 1,024. They evaluate perplexity on the base model and LongBench on the instruction-tuned checkpoint.

The detailed comparison uses the 3B Llama 3.2 family and a target near two bits. Quanto, QuaRot and HIGGS each appear as standalone compression methods and as encoders of the prediction residual. Table 1 gives an effective rate of 2.16 bits and a LongBench score of 44.26 for AQUA-KV with HIGGS.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=7)

In Table 1, KVSharer at one vs four shared pairs reduced effective bits from 15.43 to 13.71 but Llama 3.2 3B Instruct LongBench fell from 36.81 to 29.82, against 44.47 uncompressed. HIGGS at only 2.02 bits scored 43.25. Base-model perplexity and Instruct results come from different checkpoints.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=7)

> “sharing multiple layer pairs causes major accuracy drops.”

##### Our interpretation of the idea

Using another layer’s cache substitutes a different representation for every token in the affected layers. Even strongly correlated layers may differ in a small component that changes which token wins an attention comparison. A coarse correction could preserve that component at low cost. The two checkpoints prevent reading a perplexity change as the direct cause of the LongBench result.

#### I.11.8 · Compute or Load KV Cache? Why Not Both?

**ICML 2025 · #112** · Shuowei Jin, Xueshen Liu, Qingzhao Zhang, Zhuoqing Mao

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf) · [Proceedings](https://proceedings.mlr.press/v267/jin25d.html) · [OpenReview](https://openreview.net/forum?id=WOyOtaO6lQ)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=7)

When a server receives a familiar prompt, it can recompute the attention keys and values or retrieve a saved copy. Cake divides the prompt into chunks and starts both operations. The processors work forward from the first chunk while the storage system loads chunks starting at the end. Work stops when the two processes meet.

The authors profile prefill in chunks of 512 tokens. A chunk at a later position has more preceding keys to attend to, and its measured compute time grows approximately linearly with position. The cache for each complete chunk occupies the same amount of space. The scheduler uses this ordering and lets the progress of the two workers determine how many chunks each completes.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=7)

The evaluation compares time to first token against pure loading and pure computation while varying prompt length, available hardware and transfer bandwidth.

Table 5 uses LongAlpaca-13B with cached requests prepared in advance. Each cell gives the speedup over loading first and over computation second. At 4K tokens in the row labeled 100% utilization with two A100s and 7 Gbps, those ratios are 9.06 and 0.99. At 8K tokens the same row gives 8.65 and 1.04.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=7)

With a short sequence, two A100s and a 7 Gbps link, Cake took longer than computation alone. The authors report that the scheduler continued to assign part of the workload to loading under these conditions.

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/jin25d/jin25d.pdf#page=7)

> “there is a single scenario where Cake underperforms compared to compute-only methods.”

##### Our interpretation of the idea

Parallel work helps when the transfer completes before the processors would have finished the entire prompt on their own. For a short prompt, requesting even the smallest chunk from storage may take longer than that. A scheduler that estimates this crossover could skip the transfer and devote both GPUs to recomputation.

#### I.11.9 · CommVQ: Commutative Vector Quantization for KV Cache Compression

**ICML 2025 · #123** · Junyan Li, Yang Zhang, Muhammad Yusuf Hassan, Talha Chafekar, Tianle Cai, Zhile Ren, Pengsheng Guo, Foroozan Karimzadeh, Colorado Reed, Chong Wang, Chuang Gan

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf) · [Proceedings](https://proceedings.mlr.press/v267/li25du.html) · [OpenReview](https://openreview.net/forum?id=sbbyCB39HN)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=5) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=8) · [p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=13)

CommVQ stores a cached state as a sum of learned code vectors. Its codebook has a special constraint that allows decoding and the rotation that encodes a token’s position to exchange order. This lets the authors incorporate decoding into attention. They fit the codebook by alternating between assigning examples to centers and updating the centers under the rotation constraint.

Rotary position encoding operates on pairs of coordinates. CommVQ builds the key codebook within those two-dimensional subspaces, imposing the condition that applying the position rotation and decoding in either order yields the same result. For the constrained fit, each training vector contributes to the center statistics with a weight determined by its distance from that center. This gives even an initially unpopular center a share of the observations.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=8) · [p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=13)

The appendix describes replacing a nearest-center assignment with weights computed from distances to all centers. The authors start with a broad distribution and reduce its temperature exponentially so that assignments become sharper as fitting progresses.

The main experiments learn the encoder and codebooks from a FineWeb-Edu subset for Llama 3.1 8B Instruct and evaluate one-bit and two-bit configurations. The appendix discusses fitting difficulties for a codebook setting with 64 entries per component. It describes the behavior of the optimizer during fitting separately from the downstream benchmark results.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=8) · [p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=13)

The authors report frequent optimization failures with hard assignment for 4,096 constrained cluster centers. They do not report a count of failed runs.

##### From the paper  ·  [p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=13)

> “we found that the learning process was not stable and it would frequently fail to optimize”

##### Our interpretation of the idea

An initially poor center might receive no examples and therefore no useful signal to improve. Sharing examples early gives more centers a chance to move, while prolonged sharing could blur distinctions needed at decoding time. Counting unused centers across seeds under hard, soft and annealed assignments would separate this explanation from instability caused by the geometric constraints themselves.

#### I.11.10 · KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference

**ICML 2025 · #121** · Xing Li, Zeyu Xing, Yiming Li, Linping Qu, Hui-Ling Zhen, Yiwu Yao, Wulong Liu, Sinno Jialin Pan, Mingxuan Yuan

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf) · [Proceedings](https://proceedings.mlr.press/v267/li25dd.html) · [OpenReview](https://openreview.net/forum?id=zDwipF6h06)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=5) · [p. 17](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=17)

Attention uses a key to determine how much a past token matters and its value to supply the information carried forward. These quantities occupy separate arrays in every layer. KVTuner searches offline for a pair of bit widths for each layer, grouping layers with similar sensitivity to compression. The chosen widths are then fixed during generation.

At each layer the candidate set starts with all nine combinations of two, four and eight bits for keys and values. The search first removes pairs based on their layerwise errors and then clusters layers using their remaining candidates and relative attention-output errors. Each cluster receives one setting. The two search objectives are arithmetic accuracy and the equivalent precision needed to store the cache.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=17)

Alongside its mixed assignments the authors test uniform precision under two cache quantizers. They give each model four, eight or sixteen worked arithmetic examples, presented together or as separate conversation turns. The KIVI configuration uses a group size and residual length of 32.

The offline search uses the first 200 GSM8K samples as its accuracy objective. Figure 5 shows the four-example calibration comparison. Table 5 separately lists the three demonstration counts in each of two prompt formats, so the uniform two-bit rows can be compared against the BF16 row across all six columns.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=5) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=8)

Llama 3.1 8B Instruct averaged 0.7765 with four-bit per-token asymmetric KV but only 0.0195 at two bits across six GSM8K few-shot settings. Two-bit KIVI retained 0.6327 (Table 5).

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25dd/li25dd.pdf#page=9)

> “Reducing the quantization precision of the key for a crucial group of layers can significantly degrade the performance.”

##### Our interpretation of the idea

More demonstrations might compensate for an occasional damaged example. They can do little if the cache systematically corrupts the state needed to carry out each step. The uniformly poor two-bit per-token scores across all six prompts make a single unlucky prompt format unlikely. Separating key precision from value precision at a fixed buffer length would help locate the damage.

#### I.11.11 · KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction

**NeurIPS 2025 · #464** · Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, Hyun Oh Song

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4eaa4b8f2d08edb3f0af990d56134ea-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=1) · [pp. 4–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=4) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=9)

KVzip compresses the attention cache for a document before any question about it is available. The authors ask the model to reconstruct the document. They use the attention paid to individual key-value entries during reconstruction to decide which entries will remain available for subsequent queries.

After processing the document, the authors append an instruction to repeat it and supply the original text as the expected continuation. With all the target tokens known, the model can process the reconstruction positions in parallel. For each cached pair, KVzip records the largest attention score it receives across the reconstruction positions. The temporary prompt and reconstruction can then be discarded along with the low-scoring document entries.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=1) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=9)

The authors reuse the resulting cache on retrieval, document question answering and code tasks. They vary how much of the original cache is retained and report separate curves for different retrieval tasks.

The document is fixed when the authors construct the shortened cache. Each subsequent question starts from that same retained subset. In the prefix–suffix task, the query specifies parts of a passage and the model must recover the requested text. The paper scores retrieval and question answering separately from code generation, where it checks whether a single generated solution passes the tests.

##### Reported results  ·  [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=6) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=9)

On p. 7 the authors report that the 30% cache retains performance on the evaluated retrieval tasks with an explicit exception for prefix–suffix retrieval. The comparison is plotted across cache fractions, with no numerical gap stated in that passage.

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=7)

> “preserving performance at a 30% cache ratio except for Retr.Prefix-Suffix”

##### Our interpretation of the idea

The interesting assumption to us is that an entry useful for reconstructing the document will also be useful for an unknown future question. A predictable substring could be cheap to reconstruct and still be exactly what the reader later asks to copy. We would test strings with similar predictability and different future relevance. The paper’s exception motivates that test without proving the mechanism.

#### I.11.12 · Lexico: Extreme KV Cache Compression via Sparse Coding over Universal Dictionaries

**ICML 2025 · #118** · Junhyuck Kim, Jongho Park, Jaewoong Cho, Dimitris Papailiopoulos

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf) · [Proceedings](https://proceedings.mlr.press/v267/kim25ae.html) · [OpenReview](https://openreview.net/forum?id=Yh9vxlxnjA)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=1) · [pp. 4–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=4)

Lexico compresses the keys and values stored for past tokens by expressing each vector as a weighted sum of entries from a dictionary shared across prompts. It searches among 4,096 entries, repeatedly choosing a vector that explains part of the remaining error and refitting the coefficients. Each retained term costs an index and a coefficient, so the number of terms controls storage.

A separate dictionary is trained on cache vectors from each layer. Training alternates between solving for sparse coefficients with the dictionary held fixed and taking a gradient step on the dictionary to reduce squared reconstruction error. The stored representation uses one byte per nonzero coefficient, two for its index and a two-byte offset for the vector. A dense 128-coordinate FP16 vector occupies 256 bytes.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=5)

For the two Llama variants the authors vary the number of selected vectors from 24 to 14 to four. They compare arithmetic accuracy against KIVI, which uses a shorter buffer of recent tokens, 64 versus Lexico’s 128.

The GSM8K prompts contain five worked examples. Table 4 expresses average cache size as a fraction of the full FP16 cache. KIVI uses groups of 64, and the two larger Lexico settings approximate its four-bit and two-bit storage costs. The four-entry setting extends the sweep below either of those costs.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=6)

On GSM8K with Llama 3.1 8B Instruct, Lexico scored 76.88 at 36.9% of full cache storage against 78.17 for KIVI-4 at 38.2%. At 26.1% Lexico scored 75.06 against 67.93 for KIVI-2 at 25.7%. Four atoms gave 51.71 at 15.8% storage (Table 4).

##### From the paper  ·  [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25ae/kim25ae.pdf#page=6)

> “observing a noticeable drop in accuracy on the Llama-3.1-8B-Instruct model”

##### Our interpretation of the idea

The apparent crossover could reflect which part of the history gets compressed. A longer buffer protects more recent calculations but leaves fewer bytes for the older prompt at a fixed total budget. Equalizing the buffer length first, then adjusting the dictionary sparsity to match actual cache bytes, would help isolate how well each representation preserves the older material.

#### I.11.13 · MUSTAFAR: Promoting Unstructured Sparsity for KV Cache Pruning in LLM Inference

**NeurIPS 2025 · #425** · Donghyeon Joo, Helya Hosseini, Ramyad Hadidi, Bahar Asgari

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6ea69f8116b7c01e3c3e43b62e6868fc-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=4) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=7)

A language model uses attention keys to calculate the weights assigned to past tokens and combines their values using those weights. MUSTAFAR removes individual coordinates from these vectors. It records the positions of the remaining coordinates with a bitmap that its attention kernel can use directly.

The representation divides the cache into tiles of 64 elements. A 64-bit mask marks which positions in each tile survived pruning. The stored numerical array contains only the surviving values. A separate offset identifies where each tile’s values begin. The attention kernel uses the mask and offset together to associate the compact array with the original positions. The implementation performs pruning and packing as cache entries are produced.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=1) · [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=5) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=7)

The authors combine sparse storage with four-bit KIVI quantization. They remove 70% of the key elements in one run and 70% of the value elements in another, keeping the other matrix dense. The tasks include code completion on LCC and document summarization on GovReport.

The authors evaluate cases in which both keys and values are sparse as well as cases in which only one side is pruned. The numbers below use the latter comparison. The dense reference also uses KIVI at four bits. The 70% figure refers to coordinates removed inside vectors on the selected side of the cache.

##### Reported results  ·  [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=5) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=7)

With four-bit KIVI on Llama 3 8B, the dense, 70%-sparse-key and 70%-sparse-value variants score 57.35, 52.41 and 59.30 on LCC respectively. In that same order the GovReport scores are 29.84, 26.46 and 27.21.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/6ea69f8116b7c01e3c3e43b62e6868fc-Paper-Conference.pdf#page=1)

> “The Key cache benefits from prominent outlier elements, while the Value cache surprisingly benefits from a simple magnitude-based pruning”

##### Our interpretation of the idea

We would hesitate to allocate one sparsity target to both halves of the cache. In code completion the choice between deleting keys and deleting values changes the sign of the measured difference. Summarization loses under both changes. The gain on code could be incidental and would need paired examples before we described value deletion as beneficial.

#### I.11.14 · NSNQuant: A Double Normalization Approach for Calibration-Free Low-Bit Vector Quantization of KV Cache

**NeurIPS 2025 · #414** · Donghyun Son, Euntae Choi, Sungjoo Yoo

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3d8ee933c215fbb7b4d1948ff4906299-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=4) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=7)

Coupled Quantization (CQ) learns a vocabulary of key and value vectors from calibration text and stores an index for each group of coordinates. NSNQuant uses a fixed reference distribution. It normalizes each token, centers each channel and normalizes again, combining those operations with a Hadamard transform.

Within one attention head, the first normalization gives each token a length equal to the square root of the head dimension. The method computes a mean across tokens for each channel and subtracts it. Subtraction changes the lengths, so the authors normalize the tokens a second time. A Hadamard transform mixes the coordinates before quantization. The quantities used to scale and shift the vectors are retained for reconstruction.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=7)

In Table 2 the authors quantize the entire cache in a single forward pass and measure perplexity. They compare the same five models at several storage rates on WikiText-2 and C4. A separate generation experiment in the appendix retains additional residuals.

The authors evaluate both corpora at a context length of 4,096. The two methods use slightly different amounts of storage at their lowest rates, which the paper reports as average bits per entry. The perplexity comparison also includes a second pair near two bits. Appendix Table 17 evaluates generation with residual information retained.

##### Reported results  ·  [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=7)

At context length 4,096, CQ at 1.27 bits has lower WikiText-2 perplexity than NSNQuant at 1.23 bits on all five models. On C4, NSNQuant wins four of five. On Llama 3 8B the CQ and NSNQuant scores are 7.69 versus 11.70 on WikiText-2 and 43.78 versus 16.69 on C4. Mistral 7B v0.3 gives 9.60 versus 9.67 on C4.

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf#page=7)

> “on C4, NSNQuant consistently outperforms CQ in both 2-bit and 1-bit quantization.”

##### Our interpretation of the idea

We would choose a different one-bit cache depending on which corpus was used to make the decision. The authors attribute much of the reversal to a mismatch with the data used to calibrate CQ. That is plausible, but changing the evaluation text alone cannot establish the cause. We would also qualify their word “consistently” because the Mistral column on C4 is an exception.

#### I.11.15 · PolarQuant: Leveraging Polar Transformation for Key Cache Quantization and Decoding Acceleration

**NeurIPS 2025 · #419** · Songhao Wu, Ang Lv, xiao feng, Yufei zhang, Xun Zhang, Guojun Yin, Wei Lin, Rui Yan

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48aa1c882f99f5cdd3c76f7c0ede44a7-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=1) · [pp. 5–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=5)

Rotary position embeddings rotate pairs of key coordinates together. PolarQuant describes each pair by its radius and angle in that plane and quantizes those two quantities. The authors implement the contribution of a pair to a query-key inner product using a table lookup.

For each pair of key coordinates, the vector’s length gives its radius and its orientation gives its polar angle. The positional operation adds an angle while leaving the radius unchanged. The authors encode the possible angles as discrete indices. When a query arrives the decoder prepares terms for the allowed angles and looks up the one identified by each code, scaling by the radius to form that pair’s contribution to the attention score.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=1) · [pp. 6–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=6)

The authors compare cache methods on GSM8K arithmetic word problems with five worked examples in the prompt. They test chat and instruction-tuned checkpoints from two generations of Llama and report a separate comparison on distilled reasoning models.

The arithmetic evaluation places five worked problems before each test question. The paper presents the small differences between completed Llama runs in one comparison and the Qwen-based reasoning models in another. It identifies methods for which the authors omitted results in the second comparison. The reported scores below preserve that distinction.

##### Reported results  ·  [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=7)

On five-shot GSM8K, ZipCache-4 and PolarQuant44 score 23.12 and 22.61 on Llama 2 7B Chat, then 78.70 and 78.77 on Llama 3.1 8B Instruct. Table 3 states that ZipCache results on Qwen2.5 are omitted because performance collapsed.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf#page=1)

> “Outliers generally appear in only one of the two dimensions, which are rotated together by a specific angle”

##### Our interpretation of the idea

We would keep the difference between two successful runs separate from the risk that one configuration never produces useful output. The small GSM8K gaps alone give little confidence about ordering. Dropping a failed run from an average answers a narrower question about runs that finished. A deployment decision also needs to account for unsupported combinations.

#### I.11.16 · PrefixKV: Adaptive Prefix KV Cache is What Vision Instruction-Following Models Need for Efficient Generation

**NeurIPS 2025 · #434** · Ao Wang, Hui Chen, Jianchao Tan, Kefeng Zhang, Xunliang Cai, Zijia Lin, Jungong Han, guiguang ding

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/87b8bc2289d95bda4a8b620fc2232a9b-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=1) · [pp. 4–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=4)

PrefixKV sorts the attention cache in each layer of a vision-language model by estimated importance. It retains a prefix of each sorted list, which can contain tokens from anywhere in the input. A binary search assigns different cutoffs to different layers while respecting the total number of entries available.

Within a layer the method normalizes the scores and forms a running sum over the ranked entries. For a proposed retention target it finds how far down each list it must go to reach that fraction of the total score. A layer with a few dominant entries reaches the target sooner. The algorithm adds the lengths across layers and changes the target until the total fits the available cache.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=1) · [pp. 6–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=6)

Table 4 compares this allocation with one that gives every layer the same number of entries and with a pyramid allocation. The authors report perplexity at several retention rates and with all entries retained.

The table sweeps the fraction of stored entries from 10% to 90% in steps of ten percentage points. Each retention column has the same overall budget for all three allocations. The authors give the uncompressed perplexity separately. The comparison below follows the low-budget end and the point at which two methods reach the reference to the displayed precision.

##### Reported results  ·  [pp. 6–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=6)

Table 4 reports perplexity of 5.28 for the intact model. At 10% retention the uniform baseline gives 41.8, Pyramid gives 20.8 and PrefixKV gives 7.38. At 80% retention both Pyramid and PrefixKV give 5.28.

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=7)

> “as the compression budget gradually decreases from 90% to 10%, its superiority becomes increasingly evident”

##### Our interpretation of the idea

We would test the allocation rule under the tightest budget we might actually use. With most entries retained there is little difference between the learned cutoffs and a simpler layer schedule. The dramatic ten-percent result shows the cost of an equal split in this model. It also leaves a visible gap to the uncompressed model.

#### I.11.17 · QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache

**ICML 2025 · #140** · Rishabh Tiwari, Haocheng Xi, Aditya Tomar, Coleman Richard Charles Hooper, Sehoon Kim, Maxwell Horton, Mahyar Najibi, Michael W. Mahoney, Kurt Keutzer, Amir Gholami

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf) · [Proceedings](https://proceedings.mlr.press/v267/tiwari25b.html) · [OpenReview](https://openreview.net/forum?id=7SHbJENgHX)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=5) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=8) · [p. 16](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=16)

QuantSpec uses a cheaper version of the target architecture with four-bit weights and a hierarchical four-bit cache to draft several tokens in succession. The target model checks those proposals together in one pass. Accepted tokens advance the output without separate full-model passes. The cost of each attempt includes all the work spent drafting, including proposed tokens that are eventually discarded.

The cache stores two four-bit pieces for each eight-bit target entry. During prompt processing the system converts the full-precision keys and values into upper and lower portions. Drafting reads the upper portion, while verification can use both portions to recover the eight-bit representation. The draft and verifier therefore share the high-order bits of each cached entry without requiring an additional copy of the draft cache.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=8) · [p. 16](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=16)

SnapKV provides a comparison in which the draft reads only a subset of cached tokens. Each method is timed at several proposal lengths. On PG19 the selected lengths are one token for SnapKV and two for QuantSpec.

The comparison uses autoregressive generation by the target model as the speed reference. At 8K context each run uses one GPU. The reported peak memory for the PG19 runs is 18.10 GB for SnapKV and 17.66 GB for QuantSpec. The appendix also reports acceptance as proposal length varies within each method.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=8) · [p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=13) · [p. 16](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=16)

At 8K PG19 and batch one, Llama-2-7B-32K-Instruct accepted 94.39% of SnapKV proposals and 89.88% of QuantSpec proposals. Speedups over autoregressive generation were 1.31× and 1.44× respectively. At 8K Multi-LexSum they were 1.01× and 1.61×. Table 4 averages ten examples at each method’s optimal speculation length.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/tiwari25b/tiwari25b.pdf#page=8)

> “We observe that QuantSpec provides consistently better speedups for all context lengths.”

##### Our interpretation of the idea

Acceptance rate counts the fraction of proposals that survive. A more expensive draft can achieve a higher fraction yet deliver fewer tokens per second, especially when it triggers a verification pass after every proposal. The appendix also gives both methods at length one, where the remaining speed difference is less confounded by how often verification runs.

#### I.11.18 · Rethinking KV Cache Eviction via a Unified Information-Theoretic Objective

**ICML 2026 · #246** · Jiaming Yang, Chenwei Tang, Liangli Zhen, Jiancheng Lv

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf) · [Proceedings](https://proceedings.mlr.press/v306/yang26bv.html) · [OpenReview](https://openreview.net/forum?id=2fPbFUJ87k)

##### What the paper does  ·  [pp. 1–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=1) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=9)

CAPKV treats the choice of cached keys and values as a joint selection problem. Under a linear model of attention with Gaussian variables, the authors derive a measure of the information retained by a subset. A matrix determinant in the approximation depends on the relationships among retained entries, so a token’s contribution depends on which others are already present.

The approximation assigns a weight to each key based on alignment with the query distribution. The associated value vector stands in for its output contribution. The authors combine these terms into a shared capacity matrix, calculate a leverage score for each entry relative to that matrix and retain the highest-scoring indices up to the cache budget. The same matrix enters each score.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=1) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=9)

The authors apply the same four-bit HQQ quantizer to the entries that survive each eviction policy. They report individual LongBench tasks and a mean at two rates of compression.

In Table 4 the authors run Qwen3-8B at compression ratios of 0.5 and 0.75. The six columns cover 2WikiMultihopQA, Lcc, MultiNews, MultiFieldQA, paragraph retrieval and TREC. The mean combines these task scores. The four alternatives in this test are EA, KeyDiff, KNorm and SnapKV.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=1) · [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=9)

With Qwen3-8B and four-bit HQQ on retained entries, CAPKV leads SnapKV 51.26 to 50.28 on the reported mean at 0.75 compression, yet trails 51.51 to 67.73 on Lcc. Paragraph retrieval goes the other way, 97.58 to 88.09 (Table 4).

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=9)

> “CAPKV remains effective when combined with 4-bit HQQ KV-cache quantization and achieves the best average performance at both compression ratios.”

##### Our interpretation of the idea

A group of entries can span a wide range of directions while omitting several nearly identical tokens that a code completion must copy exactly. That creates a tension between diversity and local continuity. The retrieval and code results suggest testing matched prompts in which the required evidence is either a single distinct passage or a sequence of small variations on the same line.

#### I.11.19 · EntroKV: Entropy-Guided Dynamic Budget Allocation for KV-Cache Compression

**ICML 2026 · #173** · Wenhao Gao, Haoran Cao, Yueyan Li, Yonggao Xiao, Caixia Yuan, Xiaojie Wang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/gao26a.html) · [OpenReview](https://openreview.net/forum?id=xhAMjsnWUe)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=4) · [p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=14)

An attention head that puts nearly all its weight on one token has low entropy. A head spreading the same total weight over many tokens has higher entropy. EntroKV measures this spread during inference and gives higher-entropy heads more places in the cache. An existing selection method then decides which individual tokens occupy those places.

At each decision point the algorithm reuses attention weights from recent queries. It divides entropy by the logarithm of sequence length, placing the score between zero and one. A calibration set supplies a reference averaged over examples, layers and heads. A weighted combination of the reference and current head score determines the retention fraction, which the selection method converts into a token count.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=1) · [p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=14)

The authors test whether changing the allocation of cache space helps when the rule for choosing tokens stays fixed. They pair SnapKV, CaM and D2O with their respective EntroKV variants at 30% retention. Table 4 uses 4K contexts and Table 5 uses 16K contexts. Both include the corresponding full-cache scores.

RULER reports 13 separate task scores. In the retrieval tests, S1 and S3 denote the first and third single-key cases, while MK3 denotes the third multiple-key case. This breakdown lets the reader check whether a model that retrieves a single item can still find the requested item among several keys. Other tests cover multiple values or queries, variable tracking, word extraction and question answering.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=1) · [p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=14)

At 30% retention on Llama 3.1 RULER-4K, SnapKV kept NIAH-S1 at 100 but reduced MK3 from 99.50 to 34.33. Entro-SnapKV reached 54.00 on MK3. On S3 the change was 66.33 to 66.50 against 100 with a full cache (Table 4).

##### From the paper  ·  [p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gao26a/gao26a.pdf#page=14)

> “the harder variants (notably S3 and MK3) exhibit sharp drops under fixed-budget compression.”

##### Our interpretation of the idea

Broad attention can signal that many tokens matter, or simply that the head is uncertain. Giving that head more slots helps only if the important entries are ranked high enough to fill them. The different responses of MK3 and S3 suggest checking the rank of each required token before eviction to distinguish a capacity shortage from a scoring error.

#### I.11.20 · ParisKV: Fast and Drift-Robust KV-Cache Retrieval for Long-Context LLMs

**ICML 2026 · #215** · Yanlin Qi, Xinhang Chen, Huiqiang Jiang, Qitong Wang, Botao Peng, Themis Palpanas

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf) · [Proceedings](https://proceedings.mlr.press/v306/qi26b.html) · [OpenReview](https://openreview.net/forum?id=wxD4wTYQXt)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=3) · [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=13) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=20)

ParisKV splits the coordinates of each cached key into subspaces and builds a search index while processing the prompt. During generation, each subspace nominates likely matches for a query. Keys that receive repeated votes form a shortlist. The method estimates their dot products using compact quantized codes and retrieves the corresponding values for the final attention calculation.

After rotation the algorithm splits each key and query into contiguous pieces. It separates each piece’s direction from its length. Direction determines the votes in the first stage, while the length enters the estimated inner product in the second. The GPU stores both summaries and updates them for new tokens. The system transfers selected full-precision keys and values from CPU memory after reranking.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=3) · [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=13) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=20)

At batch size one the latency study separates time to the first token from time per subsequent token for 128K, 256K and 384K prompts. It records when a method exceeds the available memory.

Table 7 times complete prompt processing in seconds and subsequent generation in milliseconds per token, with separate columns for each policy. At the longest prompt, RetroInfer, MagicPIG, PQCache, ShadowKV and ParisKV complete both phases. ParisKV’s measurements there are 290.40 seconds and 37.19 milliseconds per token.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=1) · [p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=13) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=20)

At 128K, ParisKV took 43.00 seconds to prefill and 24.42 milliseconds per decode token against 33.30 and 23.13 for full attention. At 256K the figures were 139.50 seconds and 32.16 milliseconds against 116.20 and 33.29. Full attention ran out of memory at 384K (Table 7).

##### From the paper  ·  [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/qi26b/qi26b.pdf#page=20)

> “At 384K, full attention OOMs even at bs=1”

##### Our interpretation of the idea

At 256K, the extra 23.30 seconds before the first token would take roughly 20,600 generated tokens to repay at the measured saving of 1.13 milliseconds per token, assuming constant rates. That makes response length as important as prompt length for latency. At 384K, fitting in memory is itself the practical advantage over full attention.

#### I.11.21 · PatternKV: Flattening KV Representation Expands Quantization Headroom

**ICML 2026 · #251** · Ji Zhang, Yiwei Li, Shaoxiong Feng, Peiwen Yuan, Xinglin Wang, Yueqi Zhang, Jiayi Shi, Chuyi Tan, Boyuan Pan, Yao Hu, Kan Li

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf) · [Proceedings](https://proceedings.mlr.press/v306/zhang26ci.html) · [OpenReview](https://openreview.net/forum?id=ozV2cpEgnZ)

##### What the paper does  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=7)

PatternKV uses shared structure among a prompt’s keys and values to compress the attention cache. It estimates representative vectors as the prompt arrives and assigns each cache vector to its closest representative. Only the deviation from that representative goes through the low-bit quantizer. Reconstructing an entry adds the shared pattern back to its decoded residual.

Prompt processing uses Euclidean k-means independently for each attention head. During decoding the method updates representatives using centers that minimize the worst distance within a group. When choosing a pattern for a particular vector, it subtracts each candidate and measures the difference between the largest and smallest residual coordinates. The index of the pattern giving the narrowest range is stored with the quantization parameters.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=7)

The authors compare two-bit caches across categories of LongBench, including code and multi-document questions. They separately test extended mathematical reasoning with repeated generations and majority voting on a different set of models.

LongBench reports results by task category for each checkpoint. The reasoning experiment instead uses eight generations per problem on AIME 2024 and 2025 and AMC 2023 and 2024. Table 2 reports both accuracy averaged over generations and the result of selecting an answer by majority vote.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=7)

On Llama-3.1-70B-Instruct LongBench, code scores are 46.80 for FP16, 59.97 for two-bit OTT and 47.65 for PatternKV. Multi-document QA scores are 52.68, 40.72 and 52.45 respectively (Table 1). In the separate Llama-8B reasoning test, AIME 2024 Maj@8 scores are 14.0 for KIVI, 21.33 for PatternKV and 61.55 for FP16 (Table 2).

##### From the paper  ·  [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ci/zhang26ci.pdf#page=7)

> “some baselines achieve notable improvements on code-related tasks yet fail to generalize to other categories”

##### Our interpretation of the idea

A recurring pattern is cheap to encode, yet the detail distinguishing two similar passages may be the only clue to the answer. The opposing task scores make it worth varying how often the critical fact appears while keeping the prompt length fixed. Majority voting adds another complication because a cache can preserve the same wrong answer across otherwise independent samples.

#### I.11.22 · RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference

**ICML 2026 · #194** · Wenhao Li, Jinhao Dong, Hailin Zhang, Wenhang Shi, Wei Lu, Xiaoyong Du

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf) · [Proceedings](https://proceedings.mlr.press/v306/li26al.html) · [OpenReview](https://openreview.net/forum?id=zc8ZDMJmKB)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=5) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=8) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=22)

RaBitQCache builds a short binary representation of each key after a randomized rotation. The model can score these codes against a query before reading the full entries. It uses the estimated concentration of attention to vary how many entries to retrieve, so the cost includes both the preliminary search and the final attention calculation.

The retrieval rule sets a target for the cumulative probability carried by selected tokens. To find a cutoff without sorting every score, the implementation starts from the minimum and maximum estimates and inserts two pivots between them. It accumulates the probability above each pivot and uses those totals to narrow the interval containing the desired cutoff.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=8) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=22)

For LongBench prompts of 10K to 30K tokens the authors time prompt processing and decoding separately. They report each sparse implementation’s speed relative to the dense implementation in its own serving system.

The timing study measures elapsed time to the first token during prompt processing and time between tokens during generation. For the former, the system overlaps key rotation and quantization with dense attention in another GPU stream. The authors report under 10% extra time to the first token relative to the FlashAttention reference.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=8) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=22)

The authors report that competing sparse implementations in preliminary tests did not beat full attention in vLLM with FlashInfer and FlashAttention-2. Figure 2 reports a peak relative decoding speedup of 3.88× under the within-system comparison.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=8)

> “we normalize the execution time of each method against the Full Attention implementation within its respective system.”

##### Our interpretation of the idea

Searching for a useful subset introduces scoring, selection and scattered reads. A highly tuned dense kernel can finish before those costs are recovered. Normalizing within each implementation estimates the improvement available to someone using that system. A deployment decision across systems still requires absolute time per generated token on the same hardware and workload.

#### I.11.23 · STAR-KV: Low-Rank KV Cache Compression via Soft Thresholding for Adaptive Rank Control

**ICML 2026 · #150** · Priyansh Bhatnagar, Ashkan Moradifirouzabadi, Se-Hyun Yang, Seungjae Lee, Jungwook Choi, Mingu Kang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/bhatnagar26a.html) · [OpenReview](https://openreview.net/forum?id=lJjH1q6RwY)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=4) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=6) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=16)

STAR-KV projects each attention head’s cached vectors into fewer dimensions. It learns thresholds for keeping directions and can assign different ranks to keys and values. A second step reduces the precision of the surviving coordinates. The authors use a Hadamard transform within blocks to redistribute large entries and retain an extra bit for selected high-magnitude channels.

The decomposition operates on each key or value projection matrix. Its singular values order the directions, and a separate scalar threshold in each block determines which directions survive. A smooth gate allows gradients to change the threshold during fitting. When a direction is removed, the corresponding column of the left factor and row of the right factor are both discarded.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=6) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=16)

After reducing the cache by 75%, the authors compare a global rotation with uniform precision, mixed precision without rotation and mixed precision with a blockwise rotation. Their table covers OpenBookQA, PIQA, two ARC splits and HellaSwag.

Table 9 gives the average precision over coordinates still present after rank reduction. The global transform uses 3.0 bits per coordinate and both mixed settings use 3.2. The authors report the individual task scores as well, including separate columns for ARC-Easy and ARC-Challenge.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=6) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=16)

At 75% low-rank cache compression, allocating four bits to the largest 20% of channels and three elsewhere averaged 57.27 on five tasks. Uniform three bits with a global Hadamard transform scored 58.23, and block Hadamard plus mixed precision scored 59.18 (Table 9).

##### From the paper  ·  [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/bhatnagar26a/bhatnagar26a.pdf#page=16)

> “selective bit allocation without structured rotation is insufficient”

##### Our interpretation of the idea

A global rotation can spread concentrated energy across many channels, undermining a policy that reserves extra bits for a few. Rotating within blocks could preserve the distinction between protected and ordinary channels. The comparison between the two mixed settings holds average precision fixed. A global rotation with the same mixed allocation would test whether block boundaries themselves help.

#### I.11.24 · xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction

**ICML 2026 · #154** · Chi-Chih Chang, Wei-Cheng Lin, Chien-Yu Lin, Hung-Yueh Chiang, Yash Akhauri, Xilai Dai, Huiqiang Jiang, Yucheng Li, Luis Ceze, Kai-Chiang Wu, Mohamed S. Abdelfattah

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chang26d.html) · [OpenReview](https://openreview.net/forum?id=XDb69lykA8)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=7) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=16)

xKV groups neighboring layers and uses a singular value decomposition to find directions they share in their cached keys and values. Each layer keeps coefficients in that basis. Sharing a basis still permits distinct vectors for the same token in different layers. The selective reconstruction variant expands only the entries chosen for the current attention calculation.

During prompt processing, the algorithm concatenates the matrices for a window of layers along the feature axis. With L tokens, width d per layer and retained rank r, it stores L times r numbers once and r times d numbers per layer. Dense decoding multiplies these factors for every token. Selective decoding takes the required rows of the shared factor before multiplying.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=7) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=16)

The authors evaluate Llama 3.1 8B Instruct on ten RULER tasks with 64K tokens of context. Table 2 compares full attention and Quest with two pairs of methods. ShadowKV and xK-SR compress keys, while the extended ShadowKV and xKV-SR also compress values. Individual task scores separate retrieval of one item from recall of several values.

The compression column measures the reduction in total cache storage. Where some entries move off the GPU, a second figure in parentheses measures the reduction in GPU memory alone. Table 5 repeats the evaluation at additional compression rates.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=7) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=16)

On Llama 3.1 8B Instruct at 64K, extending ShadowKV to also compress values raised total compression from 1.64× to 5.51× and cut RULER from 87.17 to 70.94. Single-needle N-S1 stayed at 100 but multi-value recall went from 94.53 to 45.83. xKV-SR scored 89.69 at 5.35× compression (Tables 2 and 5).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chang26d/chang26d.pdf#page=1)

> “the dominant singular vectors of KV-Cache are well aligned across layers.”

##### Our interpretation of the idea

A model can still locate the right key while receiving a distorted value. That error may be invisible on an easy single-item lookup and become decisive when several distinct values must all survive reconstruction. Adding value compression also changes the total memory budget. The similarly sized xKV configuration helps gauge how much of the loss is avoidable at that budget.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A learned eviction policy forgets one fact while tracking variables better

[Inference-Time Hyper-Scaling, NeurIPS 2025, Table 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/0d781fa5f639bf2caf728a68e9678362-Paper-Conference.pdf#page=20) adapts Llama-3.2-1B-Instruct at 4K context. With fourfold compression and a 16-token delay, DMS retrieves a planted fact at 96.8% versus the original 96.4%. At 8K it gets 12.2% versus 97.2%. Yet its 8K variable-tracking score beats the original 57.2 to 41.2. Twofold DMS still retrieves at 99.4% there.

**Test.** Vary compression and length independently. Pair questions that require one exact memory with questions whose state can be updated repeatedly. An average over those tasks could hide the first context length where recall becomes unreliable.

### How long does a 32-token preview help?

[TraceKV: Signed Error Feedback for KV-Cache Quantization](https://openreview.net/pdf?id=qSAFcuWbeQ)

Two rounding errors can nearly disappear when a model reads them together. Suppose two words in a prompt contribute to the same component of an attention output. Rounding each value to its nearest level might push the output up by 0.1 twice. If the second word has another legal rounding choice that pushes it down by 0.12, taking the larger individual error leaves a combined error of only 0.02. To make that choice you need some idea of how much attention each word will get when the model starts answering.

That information usually arrives too late. A model stores a key and a value for each prompt token so it can refer back to the prompt without processing it again. Each new question the model asks of this cache determines how strongly it will weight the individual values. Compress the cache before the first word of the answer and you have to guess which values will matter together.

TraceKV gets a preview by letting the original BF16 model begin the answer. It records the next-token probabilities along this short draft, compresses the prompt cache in the usual way, then replays the same words through the model with the compressed cache. At each step it can measure how much the probability distribution changed. The measure is KL divergence. Zero means the two distributions agree exactly.

Working backward through the replay gives a gradient for each cached value, an estimate of how a small change to that value would affect the divergence. TraceKV keeps track of whether the estimated effects of rounding point in the same direction or cancel. It can feed some of the error left by one token into the rounding decision for another. Finally it replays complete candidate caches to see which one actually preserves the draft’s predictions best. The winner uses the same storage format as the ordinary quantizer. The draft, gradients and other candidates can all be discarded.

**How long does the draft predict what matters?**

Suppose the ordinary cache accumulates ten units of divergence over the first 32 tokens and ten more over the next 32. A fitted cache that scores five on the first stretch and ten on the second would still look 25% better at token 64. Every bit of that lead came from the words used to choose it.

> “Although the paper evaluates beyond the selection horizon, cumulative KL ratios **do not isolate improvements on subsequent tokens**.”
>
> [Reviewer jx5E · Official review](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=5GKqf8YV1q) · On measuring later tokens separately

**Primary benchmark** · Output fidelity · Keep the compressed model’s predictions close to the original. The first generation test measures how long the answers match exactly. A second test makes answer correctness primary.

**Secondary checks** · Check MATH-500 and HumanEval answers, time to first token and peak memory. The reviewer asks what happens after the draft ends.

**Model and memory** · Qwen3-4B and DeepSeek-R1-Distill-Llama-8B. The paper uses KVarN with four-bit keys and two-bit values. The follow-up used 24 math prompts per model and the first 32 tokens to choose the cache.

In response, the authors used tokens 1–32 for fitting and selection, then began counting again at token 33 and again at token 65. Both compressed models saw the same reference words from the BF16 model throughout. Otherwise, one different word could send them down entirely different paths and make the later probabilities hard to compare. The table gives the percentage changes implied by the geometric mean of the divergence ratios against ordinary KVarN.

| Change in divergence | Tokens 33–64 | Tokens 65–128 |
| --- | ---: | ---: |
| Qwen3-4B | 32.0% lower | 4.8% higher |
| DeepSeek 8B | 14.2% lower | 0.2% lower |

On both models the benefit carried over into the next 32 tokens. By the following stretch, DeepSeek was almost even and Qwen had a small disadvantage. With 24 prompts per model, the experiment gives little basis for picking a precise token at which to stop trusting the draft. It does show why a lower cumulative score at token 128 can coexist with worse predictions over the last half of that span.

**A correct answer can take a different path**

In the paper’s first generation study, the authors let the models choose their own words. They counted how many tokens matched the original answer before the first disagreement, stopping at 1,024. Across 74 math and coding prompts run on both models, TraceKV extended that opening run by an average of 14.4 tokens. A change from ‘first’ to ‘next’ could end a match just as decisively as a wrong digit.

The second study made mathematical correctness the main test. On 100 fresh problems evaluated with both models, the gain was 2.5 percentage points and missed the prespecified statistical threshold (p = 0.53). In a separate follow-up on all of MATH-500, Qwen rose from 65.0% to 67.2% and DeepSeek from 72.2% to 74.0%. That amounts to **11 more correct answers for Qwen and 9 for DeepSeek**. An early decision about which equation to solve could affect the entire solution. These totals alone cannot tell us which early decisions changed.

The timing experiment puts a price on the preview. In the authors’ batch-one simulation on an RTX 6000D, a 1,024-token prompt on Qwen raised peak memory from 8.28 to 9.66 GiB with TraceKV. Time to first token rose from 0.38 to 6.10 seconds. Generating 512 tokens took 14.77 seconds in total, up from 9.06. Almost the entire difference was already there before the answer began.

After that point the controller is gone. Newly completed blocks of 128 tokens are quantized independently. Long answers spread the preparation cost over many tokens, precisely where the draft gives the weakest evidence about later predictions. For a service willing to spend those extra seconds, the question is how often protecting the opening steps saves a solution that would otherwise go wrong.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=qSAFcuWbeQ) · [Token windows and timing](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vsKEdnEDKt) · [MATH-500](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=uCAN8CXhg9)

## Future work

### Can a cache preserve the queries it has yet to see?

OptR measures attention output on observed queries. Fit a distribution of plausible future queries conditioned only on the prefix, then optimize key codes against both typical and rare directions. Compare with independent key reconstruction and a retrospective oracle that sees the eventual question. Include delayed questions about incidental details that appeared unimportant when written. If the oracle wins but the causal predictor fails, quantify the value of future information before increasing calibration complexity.

### Which key errors can values repair for every query?

GEAR corrects reconstruction residuals. Consider instead a fixed compressed key matrix and solve for the smallest allowed value edits that recover reference outputs across a query set. Characterize the component outside the column space of the perturbed attention matrix, then quantify the additional error from a discrete value grid. Compare against independent value correction at equal bits. Evaluate unseen queries that reverse the ordering of competing keys. A fit confined to observed queries would expose an identifiability problem.

### What distortion measure survives rotary position changes?

KVQuant and PRO-KV exploit key structure before rotation. Derive the expected score distortion when future relative positions follow a specified distribution, keeping correlations between paired rotary channels. Optimize bit allocation across radius and angle against that objective, then compare with both PolarQuant constructions. Deliberately shift the distance distribution while preserving the underlying content. If relative phases mix enough to erase anisotropy, a simple radial weighting may recover the gain of a position-specific allocation.

### When is a shared key sketch safe across query heads?

QJL and TurboQuant estimate inner products using randomness shared by many reads. In grouped-query attention, several query heads also share the same compressed key. Derive a simultaneous bound on their score margins under shared sketch noise. Compare one shared sketch, independent smaller sketches and a shared sketch plus a head-specific residual at equal total bits. Include nearly parallel queries with opposing output projections. Marginally unbiased scores can still create a correlated error that survives head aggregation.

### Can precision follow evidence without predicting the question?

KIVI protects recent positions, while ZipCache and AnTKV use evidence of importance. Model precision choice as an irreversible sequential decision in which discarded bits cannot be retrieved. Seek a regret bound against a selector that sees all future questions, given a bound on how fast query relevance can shift. Test streams with abrupt and gradual changes under identical token counts. A lower bound under abrupt changes would explain where any relevance predictor must retain a uniform precision floor.

### Is an attention sink valuable for its content or for the mass it absorbs?

IntactKV and KVSink motivate preserving selected positions. Perturb their keys while restoring their attention mass, then perturb their values while holding mass fixed. Track how each intervention changes retrieval of other positions and the downstream residual stream. Compare real sinks, synthetic high-mass positions and ordinary tokens matched for value norm. If restoring the scalar mass recovers behavior even with randomized sink values, a dedicated normalization correction could replace expensive content protection for those heads.

### Can a fixed correction remove a moving key offset?

PRO-KV estimates one mean per prompt. Fit a low-dimensional dictionary of offsets that can change at sequence boundaries inferred from past inputs. Restore each offset in the appropriate rotary coordinates and test whether the piecewise correction remains exact without quantization. Compare with one prompt mean and an oracle segmentation on identical streams in different orders. If improvements vanish after matching per-group ranges, the effective intervention was local scale adaptation rather than modeling offset drift.

### Which cache errors persist after the model writes new tokens?

The directional interventions in Locating the Errors That Matter suggest a dynamical test. Estimate the map from one perturbed key to later keys written under teacher forcing. Use its leading directions to predict the effect of a low-rank correction several layers earlier. Compare with direct first-layer protection, random directions of matched energy and interventions confined to the original read. If downstream restoration removes the excess error, future writes explain the apparent sensitivity of that layer.

### How should a hybrid model divide precision between its memories?

The joint hybrid study and STEPQuant expose different lifetimes for recurrent and explicit memories. Derive a horizon-dependent allocation from the decay of recurrent perturbations and the probability of rereading old keys. Hold stored bits fixed while varying the distance between fact and question. Include tasks that require both precise recall and an evolving summary. If independent allocations fail only on these conjunctions, estimate the joint term by restoring one memory at a time.

### What precision does a shared latent deserve?

RAQ-MLA distinguishes the positional key and compressed latent, but the latent can influence both the values read and the scores deciding the read. Estimate the cross term between those paths under a low-rank perturbation of the stored latent. Compare a role-separated transform with a joint fit whose number of parameters is matched. Then suppress each path in turn. A difference that survives both path deletions would implicate the grid or optimization rather than the proposed interaction.

### Can training reproduce a cache transition it never sees in parallel?

LLM-QAT rounds whole sequences, while KIVI changes the representation read by a query when a buffer fills. Construct a parallel training operator in which each query sees the precision that would be available at that exact decoding step. Check forward equality against a deterministic sequential reference. Compare with static rounding and randomly varying precision at equal training tokens. A gain concentrated near transition boundaries would implicate the timing of the precision change rather than general robustness to noise.
