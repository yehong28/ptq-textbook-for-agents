# Activation quantization and outliers

## Core

- [ZeroQuant (2022)](https://arxiv.org/abs/2206.01861v1) — Combines token-wise activation quantization with grouped weight quantization and optional layerwise distillation. This establishes a comparison that adapts to changing token ranges. A single unusual channel can still set an entire token’s scale. · [Partial implementation](../../repository-walkthroughs/179-ZeroQuant.md)

- [LLM.int8() (2022)](https://arxiv.org/abs/2208.07339v2) — Identifies concentrated outlier features and separates their products into a higher-precision path. It establishes why a small set of channels can dominate the error. The correction depends on which features are protected. · [Repository walkthrough](../../repository-walkthroughs/085-LLM-int8.md)

- [SmoothQuant (2022)](https://arxiv.org/abs/2211.10438v7) — Moves part of the activation range into the matching weight columns through a function-preserving diagonal change of units. This makes explicit the trade between weight and activation error when both operands are compressed. · [Partial implementation](../../repository-walkthroughs/155-SmoothQuant.md)

## Methods

### Locating the outlier and determining its function

- [Outlier Suppression (2022)](https://arxiv.org/abs/2209.13325v3) — Moves normalization gains into subsequent operations and clips selected token extremes. This targets an identifiable amplification mechanism, with weaker leverage on extremes that arise before normalization.

- [Quantizable Transformers (2023)](https://arxiv.org/abs/2306.12929) — Links some extremes to heads seeking a negligible update and tests clipped softmax and gating during training. An architectural remedy does not immediately transfer to an existing checkpoint.

- [Massive Activations in Large Language Models (2024)](https://arxiv.org/abs/2402.17762) — Isolates rare token-channel spikes with bias-like effects and analyzes their relation to concentrated attention. Replacing their magnitudes can disturb a persistent signal.

- [The Spike, the Sparse and the Sink (2026)](https://arxiv.org/abs/2603.05498) — Studies when attention sinks and massive activations separate under architectural interventions. Their co-occurrence alone cannot determine which phenomenon a quantizer must preserve.

### Shifting, rescaling and reorganizing channels

- [Outlier Suppression+ (2023)](https://arxiv.org/abs/2304.09145v3) — Shifts asymmetric channels before scaling them. The extra centering freedom requires a valid location for the corresponding compensation in the downstream graph.

- [AWQ (2023)](https://arxiv.org/abs/2306.00978v6) — Uses activation statistics to protect sensitive weight channels through equivalent rescaling and clipping. A scale chosen to preserve quantized weights can be poor when activations also have a narrow grid.

- [RPTQ (2023)](https://arxiv.org/abs/2304.01089v4) — Reorders channels and fits clusters with comparable ranges. It avoids imposing one extreme range on unrelated channels while requiring consistent channel identities across connected operations.

- [AdaDim (2023)](https://arxiv.org/abs/2309.15531v4) — Changes the grouping axis of weight quantization to isolate columns activated by outliers. The preferred grouping depends on whether sensitivity concentrates by input feature or output row.

- [QLLM (2023)](https://arxiv.org/abs/2310.08041v3) — Splits exceptionally large channels and reassembles channels to control width. Splitting redistributes magnitude, while combining dissimilar features can introduce a separate approximation error.

- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137v3) — Optimizes equivalent channel transformations and clipping together under block reconstruction. The learned parameters can adapt to nonlinear interactions but may specialize to the calibration examples.

- [FPTQ (2023)](https://arxiv.org/abs/2308.15987v1) — Selects activation treatment by layer difficulty and uses logarithmic equalization for difficult layers alongside fine-grained weight quantization. The W4A8 recipe relies on finding the difficult layers before deployment.

- [OutlierTune (2024)](https://arxiv.org/abs/2406.18832v1) — Develops channel-wise activation quantization that accommodates different dynamic ranges across input features. A range fitted for a channel can still fail on unusual positions within that channel.

### What to preserve and what to transform

- [QUIK (2023)](https://arxiv.org/abs/2310.09259v2) — Extends a high-precision feature path to low-bit weight and activation quantization for the remaining channels. A fixed exception budget leaves uncertainty about rare, input-dependent events.

- [PrefixQuant (2024)](https://arxiv.org/abs/2410.05265v2) — Places selected tokens in a fixed prefix to isolate exceptional activation patterns and support static quantization. The intervention also changes the context seen by every prompt.

- [DuQuant (2024)](https://arxiv.org/abs/2406.01721v3) — Combines outlier-guided local rotations with a permutation that redistributes peaks across blocks. A lower maximum in one block can displace error into another.

- [FlatQuant (2024)](https://arxiv.org/abs/2410.09426v4) — Fits structured affine transformations to flatten both operands. The feasible transformation family constrains how much channel dependence it can remove.

- [InfoQuant (2026)](https://arxiv.org/abs/2605.26175v2) — Optimizes activation dispersion alongside peak suppression and selects informative outlier tokens. Selection changes which extremes shape the transform and can miss rare deployment conditions.

- [OffQ (2026)](https://arxiv.org/abs/2606.07116v1) — Concentrates a leading outlier direction into one channel and absorbs it through an offset. A single direction may be insufficient when domains activate distinct subspaces.

- [DualQuant (2026)](https://arxiv.org/abs/2610.13767v1) — Derives scales for joint weight and activation quantization from weight reconstruction without calibration inputs. The approach depends on how much activation structure the weights reveal.

### Quantizing both operands at different precisions

- [LLM-FP4 (2023)](https://arxiv.org/abs/2310.16836) — Fits low-precision floating-point ranges, moving per-channel activation scales into the exponent biases of weights. This gives a different way to control activation outliers from an integer rescaling.

- [QQQ (2024)](https://arxiv.org/abs/2406.09904) — Combines adaptive smoothing with Hessian-based compensation at W4A8. Compare the effects of conditioning the inputs and repairing the resulting weight error separately.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p2)

[FP8 exponent study](../../../output/main-conference.html#paper-Q313) · [LLM.int8()](../../../output/main-conference.html#paper-Q322) · [Outlier Suppression](../../../output/main-conference.html#paper-Q314) · [SmoothQuant](../../../output/main-conference.html#paper-Q059) · [IM-Unpack](../../../output/main-conference.html#paper-Q088) · [Quamba2](../../../output/main-conference.html#paper-Q098) · [MXFP4 macro-block scaling](../../../output/main-conference.html#paper-Q161) · [OSAQ](../../../output/main-conference.html#paper-Q193) · [PsumQuant](../../../output/main-conference.html#paper-Q181)

### Manuscript studies

#### I.2.1 · FP8 Quantization: The Power of the Exponent

**NeurIPS 2022 · #313** · Andrey Kuzmin, Mart van Baalen, Yuwei Ren, Markus Nagel, Jorn Peters, Tijmen Blankevoort

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5e07476b6bd2497e1fbd11b8f0b2de3c-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=1) · [p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=5) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=7)

With eight bits available, increasing the exponent width extends the range of magnitudes at the expense of the bits used to distinguish neighboring values. The exponent bias determines where that range falls. The authors test fixed layouts, layouts with adjustable bias and formats that also allow the division of bits to vary.

For a chosen division of the bits, the authors examine how the quantization error changes as the bias moves the grid across the observed values. They distinguish biases constrained to integers from continuously adjustable values. A finite upper endpoint clips large inputs, while the position of the smallest available levels determines which small magnitudes round to zero. The adaptive procedure chooses settings for individual channels.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=7)

The authors convert pretrained models to these formats and INT8. For a subset including BERT they repeat the comparison after training with quantization, reporting fixed formats separately from formats with adjustable parameters.

Table 1 selects the best configuration within each format family for each pretrained model. Table 2 revisits ResNet18, MobileNetV2 and BERT with quantization during training. The basic training row is separate from subsequent rows that learn additional quantizer parameters. The DeepLabV3 comparison comes from the conversion-only table.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=7)

BERT-base GLUE scores after conversion are 83.08 for fixed FP8 E4M3 with bias 9 and 71.03 for INT8. After quantization-aware training the best fixed FP8 and INT8 results are 83.56 and 83.26. On DeepLabV3 the best fixed FP8 conversion scores 9.42 against 72.58 with flexible bias (Tables 1–2).

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=7)

> “since increasing the number of mantissa bits implies reducing dynamic range, finding the right value for the bias for each channel is important.”

##### Our interpretation of the idea

Exponents can protect rare large values while retaining fine spacing around zero. That flexibility may matter most when the checkpoint must be used as it stands. The narrowing BERT gap after training suggests that some of the advantage depends on what adaptation is allowed. I would track clipping rates before and after training to see whether the integer model learns to avoid large excursions.

#### I.2.2 · LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale

**NeurIPS 2022 · #322** · Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c3ba4962c05c49636d4c6206a97e9c8a-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=4) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=8)

The authors measure the largest hidden activations across increasing model sizes and identify feature dimensions that repeatedly contain extreme values across many tokens. LLM.int8 separates those columns of the hidden state and the corresponding rows of the weight matrix. It computes their contribution in higher precision and adds it to a vector-wise eight-bit product over the remaining dimensions.

In the eight-bit product each row of the hidden state and each output column of the weight matrix receives a normalization constant. The two sets of constants form an outer product used to rescale the integer accumulations. For mixed precision the authors first check each hidden dimension across the sequence. Any dimension with a magnitude exceeding six enters the separate 16-bit product.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=8)

The fairseq experiments compare scaling by absolute maxima with a rule that also uses a zero point. The authors test both with and without the separation of outlier dimensions on C4 validation text.

Table 1 covers fairseq checkpoints from 125 million through 13 billion parameters. It reports validation perplexity on C4 for a floating-point reference and several integer conversion rules. The two largest sizes share the same evaluation and both have entries for vector-wise quantization before and after outlier separation.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=8)

On the fairseq C4 validation sweep, moving from 6.7B to 13B reduces floating-point perplexity from 13.30 to 12.45. Vector-wise INT8 absmax perplexity rises from 14.13 to 16.48 and vector-wise zeropoint from 13.38 to 13.47. Both LLM.int8 variants reach 12.45 at 13B (Table 1).

##### From the paper  ·  [p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=6)

> “8-bit 13B perplexity is worse than 8-bit 6.7B perplexity.”

##### Our interpretation of the idea

A small set of consistently large coordinates can dictate the step size used for many ordinary values. Adding parameters may then make the converted model worse even as its floating-point predictions improve. The scaling reversal is particularly informative because it appears under both scaling rules. A matched control could reserve the same number of randomly chosen coordinates to test whether their identities matter.

#### I.2.3 · Outlier Suppression: Pushing the Limit of Low-bit Transformer Language Models

**NeurIPS 2022 · #314** · Xiuying Wei, Yunchen Zhang, Xiangguo Zhang, Ruihao Gong, Shanghang Zhang, Qi Zhang, Fengwei Yu, Xianglong Liu

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f6db140de9c9f111b12ef8a216320a9-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=5) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=8)

A learned multiplier in layer normalization can amplify a few feature channels before the activation tensor is rounded. The authors move that multiplication into subsequent operations that can absorb the scale while preserving the original floating-point calculation. They then use the distribution of values across tokens to choose clipping thresholds.

The multiplier moved out of layer normalization is shared by all tokens. The authors incorporate it into the weights of the following linear operation and use a normalization output without that scaling at the rounding point. To choose a clipping interval they summarize extreme values per token, search candidate ranges and refine the step size using squared distance between the compressed and original model outputs.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=8)

The authors evaluate the resulting quantized BERT models across GLUE tasks. Their comparison with PEG includes configurations where the two methods insert quantization at the same locations in the network as well as a separate choice of locations.

Table 4 marks entries that use PEG’s placement of the quantizers. The authors report both a marked comparison and runs using their other placements. GLUE includes task-specific measures such as Matthews correlation for CoLA and classification accuracy for SST-2. The percentile baseline selects among three candidate thresholds on development data.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=8)

Using matched quantization nodes, BERT PEG averages 82.45 on eight-bit GLUE and 54.11 at six bits. At six bits PEG scores 90.14 on SST-2 and 9.46 on CoLA. Outlier suppression scores 77.31 overall at the matched nodes and 81.19 in another configuration (Table 4).

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=1)

> “some outliers provided by a few tokens cover a large area but can be clipped sharply without negative impacts.”

##### Our interpretation of the idea

A change in where rounding occurs can remove the difficult tensor from a comparison entirely. I would use matched locations to estimate how much the treatment of outliers helps, then consider other locations when selecting the best deployable model. CoLA and SST-2 also use different metrics, so within-task changes are more informative than the distance between their raw scores.

#### I.2.4 · SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models

**ICML 2023 · #059** · Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han

[Paper](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf) · [Proceedings](https://proceedings.mlr.press/v202/xiao23c.html) · [OpenReview](https://openreview.net/forum?id=sHfSV8eYEp)

##### What the paper does  ·  [p. 1](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=1) · [pp. 4–6](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=4)

SmoothQuant identifies activation channels that repeatedly take unusually large values. Before eight-bit conversion it divides each channel by a scale factor and multiplies the corresponding weights by the same factor. This preserves the full-precision matrix product while moving part of the numerical range from activations to weights.

The smoothing rule uses the maximum activation magnitude seen on calibration inputs and the maximum magnitude of the associated weights. An exponent controls the division of range between them. With an exponent of one half, the channel scale is the square root of the ratio of these two maxima. The transformed channel and its weights then have the same maximum magnitude on the calibration data.

##### How the authors studied it  ·  [p. 1](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=1) · [pp. 4–6](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=4)

The authors test OPT-175B on seven zero-shot tasks and WikiText. Alongside direct conversion and several quantizers, they try preserving the input to self-attention in floating point. They repeat the comparison on other large models including BLOOM-176B.

Table 2 distinguishes three SmoothQuant implementations. O1 chooses activation scales dynamically for each token, O2 dynamically for each tensor and O3 statically for each tensor. Table 3 averages LAMBADA, HellaSwag, PIQA, WinoGrande, OpenBookQA, RTE and COPA with equal weight. The language modeling column reports perplexity separately from this seven-task average.

##### Reported results  ·  [p. 1](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=1) · [p. 6](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=6)

For OPT-175B, ZeroQuant gave 35.8% mean accuracy over seven tasks and WikiText perplexity 84,648, versus 66.9% and 10.99 in FP16. The authors also tried keeping the self-attention input in FP16 as for GPT-NeoX-20B. It did not solve the loss. SmoothQuant-O1 reached 66.5% and 11.11 (Table 3). BLOOM-176B was less sensitive even to naive W8A8.

##### From the paper  ·  [p. 6](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=6)

> “The W8A8, ZeroQuant, and Outlier Suppression baselines produce nearly random results”

##### Our interpretation of the idea

Leaving one sensitive input untouched should help if most of the damage occurs at that boundary. If large channels recur throughout the network, the remaining layers still have to share their limited resolution with those extremes. Comparing two models of almost equal size helps check whether parameter count alone predicts the severity of this problem.

#### I.2.5 · IM-Unpack: Training and Inference with Arbitrarily Low Precision Integers

**ICML 2024 · #088** · Zhanpeng Zeng, Karthikeyan Sankaralingam, Vikas Singh

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf) · [Proceedings](https://proceedings.mlr.press/v235/zeng24g.html) · [OpenReview](https://openreview.net/forum?id=b2D9PBNNQ2)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=1) · [pp. 4–6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=4)

IM-Unpack first rounds the operands of a matrix product to integers. Where an integer exceeds the range of the hardware, the method decomposes it into smaller components and expands the matrix to hold them. Multiplying these expanded matrices recovers the original integer product using narrow arithmetic.

In the row-based procedure an out-of-range entry triggers a split of the entire row. Division by a power of two produces a quotient row and a remainder row. A companion matrix records the multiplier needed to recombine them. The algorithm processes the added row again if any quotient still exceeds the allowed range. Rows whose entries fit remain at their original width.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=4)

To determine the required numerical range, the authors first train with rounded integer operands. Figure 3 varies whether the forward tensors and three selected gradient tensors share the same bound, and Tables 4–5 cover RoBERTa and ViT-Small.

The authors use nearest rounding and record validation loss during training. The vision comparison keeps the bound for the forward operands at 31 while testing larger limits of 1,023 and 16,383 for the selected gradients. Table 5 also includes the floating-point half-precision reference. Table 4 reports log perplexity separately for the small and base RoBERTa models.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=4)

On ViT-Small, setting the same integer range for forward products and gradients led to divergence during training at both tested bounds, 31 and 127 (Figure 3). With bound 31 for forward tensors and 1,023 for the selected gradients, top-1 reached 79.17% versus 78.91% FP32. RoBERTa-Small reached validation log perplexity 1.840 at bound 31 versus 1.869 in FP32.

##### Further evidence  ·  [p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=3)

Table 1 covers a different use of low-bit integers, weight-only inference on LLaMA-7B. The authors vary the number of available integer values and report average storage per weight. At 3.5 bits the nearest-rounding and entropy-coding procedure scores 43.9% on ARC-Challenge, 77.3% on BoolQ and 56.3% on HellaSwag. At 2.5 bits those scores fall to 39.3%, 69.9% and 53.4%. The corresponding 16-bit scores are 43.1%, 77.8% and 57.2%.

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zeng24g/zeng24g.pdf#page=4)

> “it may be necessary to allow the gradients ∇Y,∇P,∇O of the model to have higher bit-widths.”

##### Our interpretation of the idea

The distribution of a layer’s outputs gives only partial guidance about the numbers needed in its backward pass. Gradients can contain rare large entries that carry decisive information about the update. Expanding the gradient range alone provides a direct check, while the RoBERTa experiment shows why one successful architecture is insufficient for fixing a universal range.

#### I.2.6 · Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models

**ICML 2025 · #098** · Hung-Yueh Chiang, Chi-Chih Chang, Natalia Frumkin, Kai-Chiang Wu, Mohamed S. Abdelfattah, Diana Marculescu

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/chiang25a.html) · [OpenReview](https://openreview.net/forum?id=Zm0Kper4yx)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=4) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6)

Quamba2 compresses a state space language model whose internal state evolves as tokens arrive. It sorts and clusters the channels entering the recurrence and quantizes the input-dependent parameters in groups of states. The implementation also allows different layers to retain different activation precisions.

The authors group heads and then cluster channels within each head group. Reordering the corresponding weights offline lets each channel group use its own scale without sorting activations on every token. A Hadamard transform also mixes features entering the output projection, with the quantization scale folded into the transform. A separate search assigns the precision of the activation path at block level.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6)

Quamba2 keeps Mamba2-8B weights at four bits and varies activation precision across its 56 layers. Three mixed configurations use 16-bit activations for the first 14 layers, the last 14 or an equal number selected by evolutionary search. The authors measure zero-shot LAMBADA, five-shot MMLU and time to first token alongside uniform activation settings.

The latency protocol uses a batch of one and a prompt of 1,024 tokens. Table 7 reports the A5000 first-token timing alongside accuracy, with a single shared entry for the three allocations containing 42 eight-bit and 14 sixteen-bit layers. Table 5 separately times subsequent token production and includes an Orin Nano deployment.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6)

Quamba2-8B W4A8 scored 41.2% on five-shot MMLU. Using 16-bit activations in the last 14 layers gave 42.1%, the first 14 gave 43.1% and 14 searched layers gave 44.0%. Uniform W4A16 reached 45.3% and FP16 reached 47.0%. Time to first token was 140.78 ms for W4A8, 158.36 ms for mixed precision and 209.19 ms for W4A16 (Table 7).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=8)

> “We handcraft two mixedprecision models that replace the last 14 layers and the first 14 layers with W4A16”

##### Our interpretation of the idea

An early error has many layers in which to propagate. A late error leaves few opportunities for correction. Both arguments make layer position sound predictive, yet neither accounts for the size of a layer’s rounding errors or how strongly later computations amplify them. Equal counts of wider layers let us test both shortcuts against a search at the same nominal budget.

#### I.2.7 · Unveiling the Potential of Quantization with MXFP4: Strategies for Quantization Error Reduction

**ICML 2026 · #161** · Jatin Chhugani, Geonhwa Jeong, Bor-Yiing Su, Yunjie Pan, Hanmei Yang, Aayush Ankit, Jiecao Yu, Summer Deng, Yunqing Chen, Nadathur Satish, Changkyu Kim

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chhugani26a.html) · [OpenReview](https://openreview.net/forum?id=oWvUK1mbYq)

##### What the paper does  ·  [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=4) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=8)

MXFP4 uses a four-bit floating-point grid whose largest finite magnitude is six. The standard scaling rule places a block’s largest magnitude between four and eight before rounding, so some peaks exceed the grid. Overflow-aware scaling shifts this interval to above three and a half and at most seven, changing the balance between clipping peaks and resolving smaller values.

The algorithm begins with six divided by the block maximum and drops mantissa bits from this multiplier. If that puts the largest magnitude between 3 and 3.5, doubling the multiplier moves it into the saturation region. For example, 3.3 rounds to 3, whereas 6.6 saturates at 6. Dividing back by the respective multipliers gives the same reconstructed peak in both cases.

##### How the authors studied it  ·  [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=4) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=8)

The authors compare the standard MXFP4 group of 32 values with groups of 16 and then add overflow-aware scaling at the smaller group size. Each group shares a power-of-two scale. On Llama 3.1 8B Instruct they report GSM8K alongside MMLU-Pro, HellaSwag, WinoGrande and the two ARC splits.

Table 3 reports one column per downstream task and averages all six, giving the two ARC splits separate contributions. The BF16 checkpoint scores 83.18 on GSM8K and 70.53 overall. The same table includes MX+ and variants with a further scale shared across blocks.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=4) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=8) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=17)

Halving the scale block from 32 to 16 increases storage from 4.25 to 4.5 bits per element. Llama 3.1 8B Instruct GSM8K nevertheless fell from 65.37 to 62.49 and six-task accuracy from 61.25 to 60.55. Adding overflow-aware scaling at block 16 recovered 69.50 and 63.39 (Table 3).

##### From the paper  ·  [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chhugani26a/chhugani26a.pdf#page=5)

> “We observe OAS is triggered for 18.03% of all blocks”

##### Our interpretation of the idea

Shorter groups expose fewer ordinary values to a distant outlier, but each group still has to round its scale to an allowed power of two. More local maxima can mean more values near the overflow boundary. Holding group size fixed while changing the scaling rule tests whether the additional scale storage can be made useful.

#### I.2.8 · OSAQ: Outlier Self-Absorption for Accurate Low-bit LLM Quantization

**ICML 2026 · #193** · Zhikai Li, Zhen Dong, Xuewen Liu, Jing Zhang, Qingyi Gu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf) · [Proceedings](https://proceedings.mlr.press/v306/li26aj.html) · [OpenReview](https://openreview.net/forum?id=9mo5O8m7vv)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=1) · [pp. 3–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=3)

An extreme weight can set the scale for a whole channel. OSAQ looks for combinations of weight changes along which the estimated loss has very little curvature across calibration inputs. It adds a correction along those directions to bring extreme entries closer to the rest before rounding. The correction can therefore involve several weights even when only one entry is unusually large.

An eigendecomposition of the estimated Hessian supplies a basis for its null space. The authors fit one vector of coefficients per output channel to combine these basis directions. Their objective weights squared adjusted entries with a softmax that concentrates on large magnitudes and regularizes the coefficients. The paper derives a linear solution for the coefficients with the weights in this objective held fixed.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=3) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=5)

The Llama evaluation pairs OSAQ with GPTQ, which compensates for a weight’s rounding error by adjusting other weights. The authors test three-bit weights with one scale per channel and with separate scales for groups of 128.

For the GPTQ combination, the authors use 128 calibration samples of length 2,048 and a grid search over the added transformation’s hyperparameters. Table 1 reports both C4 and WikiText-2 for Llama 2 at 7B, 13B and 70B and Llama 3 at 8B and 70B, including FP16 references.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=6)

On Llama 3 8B W3A16 without grouping, adding OSAQ to GPTQ reduced C4 perplexity from 45.9 to 23.1, still worse than ordinary GPTQ at group 128 (13.7). Grouped OSAQ plus GPTQ reached 13.4 (Table 1).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26aj/li26aj.pdf#page=1)

> “we identify a stable null space of the Hessian and then construct an additive weight transformation”

##### Our interpretation of the idea

Reducing an outlier gives the rest of its channel a finer grid. Grouping confines the effect of the same outlier to a smaller set of neighbors, potentially delivering much of that benefit already. The smaller incremental gain after grouping is consistent with this overlap. The extra scale metadata matters when choosing between the ungrouped and grouped models.

#### I.2.9 · PsumQuant: In-line Post-training Partial Sum Quantizer for Energy Efficient NPU Inference

**ICML 2026 · #181** · Sangwoo Hwang, Yeeun Hong, Jaeha Kung

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/hwang26a.html) · [OpenReview](https://openreview.net/forum?id=6Qbb6IcCVy)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=1) · [pp. 6–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=6)

In a matrix multiplier the sum of many products may require a wider register than either input. Hardware that divides the product into tiles must retain partial sums until later tiles have been processed. PsumQuant learns a scale predictor for each tile and uses the crest factor of the partial sums to weight training examples with unusually large peaks.

At inference the actual scale predictor takes the absolute value of a dot product between the activation vector and a learned tile vector and adds a bias initialized to the static scale. The same vector serves different sequence positions. The crest factor enters during training, where its ratio to the mean crest factor weights the gradient of each partial-sum vector.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=1) · [pp. 6–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=6)

The authors hold SmoothQuant weights and activations at eight bits and compare full INT32 accumulation, fixed partial-sum quantization and the input-dependent rule on a 128 by 128 systolic array. They evaluate perplexity and five zero-shot tasks.

The language-model tests quantize partial sums to eight bits. Table 2 averages accuracy across PIQA, HellaSwag, WinoGrande, ARC-Challenge and OpenBookQA. For the 8B checkpoint, full accumulation and fixed scaling score 66.9 and 66.1 on that average, respectively. Perplexity appears in a separate column.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=8)

For Llama 3.1 8B, Table 2 reports perplexity of 6.10 with INT32 accumulation, 6.46 with static partial-sum quantization and 6.14 with PsumQuant. The authors report severe degradation with percentile clipping but give no numerical row for it.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/hwang26a/hwang26a.pdf#page=8)

> “As percentile-based psum clipping caused severe accuracy degradation, we therefore omit it from the comparisons.”

##### Our interpretation of the idea

Individual products may fit their intended ranges while a long sequence of similarly signed products drives the sum well beyond a typical value. A static limit must either accommodate rare peaks or clip them. Estimating the scale for each input could reduce both errors, provided the input projection predicts how much the terms reinforce one another.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Giving every token a scale can miss the outlier

When tokens have different amplitudes, sharing one range across all of them wastes levels. On OPT-6.7B, moving from one activation scale per tensor to one per token raises the four-task mean from 39.9 to 42.5. On OPT-175B the ordering reverses, 32.3 to 31.7, far below 71.6 in FP16. Simulated per-channel INT8 reaches 71.4. See [SmoothQuant, ICML 2023, Table 1](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=3).

**Diagnostic.** Mark which features set the range of each token. If the same few channels dominate across rows, changing row scales leaves other entries crowded near zero. A per-channel simulation diagnoses this pattern. Moving the scale through the dot product still needs an implementation.

### An asymmetric grid nearly fixes INT8 until the next model size

In [LLM.int8(), NeurIPS 2022, Table 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=6), vector-wise asymmetric quantization comes close to FP32 on a 6.7B fairseq model, with C4 perplexity 13.38 against 13.30. At 13B, FP32 improves to 12.45 while asymmetric INT8 worsens to 13.47. Symmetric INT8 reaches 16.48. Once exceptional feature dimensions run in higher precision, both grids reach 12.45.

**Test.** Plot the gain from changing zero points before and after isolating the exceptional columns. The larger-model comparison suggests that both remedies address some of the same errors. Other architectures can develop outliers at different sizes.

## Future work

### Is a large feature carrying input information or a nearly constant bias?

Massive Activations and The Spike, the Sparse and the Sink suggest that some large features behave like implicit parameters. Fit a constant, a position-conditioned value and a token-dependent predictor for each extreme feature. Replace only that feature during replay, first before quantization and then after it. A constant that preserves attention weights but damages final predictions would separate a routing role from a value-path role. Include small features matched on downstream influence as controls.

### Can a shared normalization output serve several incompatible consumers?

SmoothQuant moves difficulty from activations to weights. Query, key and value projections can share the same normalized input yet favor different diagonal scales. Derive the optimal common scale under a weighted maximum of their output errors and bound the advantage of allowing separate scales. Evaluate the resulting attention output because query and key errors interact. If independent projections improve while attention degrades, the joint criterion needs their cross term.

### Which shifts survive nonlinearities and residual additions?

Outlier Suppression+ centers channels with compensating changes downstream. Characterize the affine shifts that can pass through a transformer graph with shared branches, biases, normalization and gated products while preserving the original function. For the remaining shifts, derive a bound on the deterministic error before quantization. Compare exact and approximate shifts at equal grid precision. If a candidate changes the dense model, measure that change separately from any reduction in quantization error.

### Can one identify the right unit of protection before observing a spike?

LLM.int8() and QUIK protect features, while PrefixQuant addresses particular tokens. Fit a model separating persistent channel effects, token effects and their interaction in the error induced by a low-bit cast. Choose whole columns, individual positions or small rectangles under the same number of protected products. Evaluate unseen token identities and later positions. A large interaction that disappears after conditioning on position would favor a simpler position-dependent rule.

### What is the smallest intervention that reproduces a useful prefix?

PrefixQuant can change both the activation range and the dense model’s predictions. Compare its prefix with random matched-length prefixes, fixed attention states copied from that prefix and a direct correction of the dominant hidden feature. Align positions and measure the dense and quantized responses separately. If only the original token sequence helps, test whether semantic conditioning explains the gain. If a fixed state transfers across prompts, characterize which layers actually need it.

### Can reassembly preserve the subspace a gate uses?

QLLM merges channels after splitting large ones. Two channels that look interchangeable before a gate can differ precisely when that gate opens. Weight their similarity by the local derivative of the gated product and derive the cost of a merge after the output projection is refitted. Compare with activation similarity alone and an oracle measuring the complete block. Hold out contexts that reverse gate activity to expose replacements supported only by ordinary tokens.

### When does concentrating an outlier beat spreading it?

DuQuant distributes extremes across channels. OffQ instead isolates a dominant direction for offsetting. Model a low-rank signal superimposed on a diffuse background and derive where the preferred strategy changes with rank, intermittency and group width. Vary the orientation of the signal while fixing its energy and marginal peak. Compare both methods with the same calibration sample. If the predicted transition disappears on real layers, examine correlations between the signal and the remaining features.

### Can clipping account for errors shared by both operands?

AWQ and SmoothQuant emphasize different sides of the same product. Construct scale candidates using the signed alignment of weight-only error and activation-only error, including their product term. Estimate that alignment from a small number of random output projections. Compare against minimizing the sum of the two separate squared errors. Independently permuting their token assignments supplies a control that destroys alignment. A real benefit should disappear under this control and persist on new paired inputs.

### When does a calibration-free scale require a data-dependent exception?

DualQuant predicts scaling from weights, while OutlierTune can use observed activation ranges. Start with the weight-derived scales and collect only a stream of threshold violations per feature. Derive a decision rule for which channels deserve a full range estimate while controlling false discoveries across features. Test on documents from an unseen domain and compare with uniformly sampling the same number of observed values. If failures come from isolated token combinations, a marginal violation count may be insufficient.

### Can outlier prevention during training improve an existing model?

Quantizable Transformers changes how an attention head can suppress its own update. Insert a narrowly constrained gate into a frozen checkpoint and distill its original output while penalizing activation spikes. Compare with a matched update to the output projection and with post-training channel rescaling. Track whether large values migrate to adjacent layers. A reduction in the measured head that simply reappears in the residual stream would undermine the proposed mechanism.

### How should static clipping protect rare but consequential requests?

InfoQuant selects outlier tokens for fitting. Replace peak magnitude with the predicted change in a task margin caused by clipping that token, and learn a static threshold under a bound on the worst affected fraction of requests. Compare against maximum coverage and percentile clipping on matched calibration data. Evaluate ordinary text and rare formats separately. Severe failures that recur on examples with modest activation peaks would expose a limitation of magnitude-based selection.
