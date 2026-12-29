# Quantizing attention scores and probabilities

## Core

- [PTQ4ViT (2021)](https://arxiv.org/abs/2111.12293) — Twin uniform quantization treats post-softmax activations as a distribution needing its own grid. A Hessian-guided selection criterion links rounding choices to the task. These experiments concern vision transformers, leaving long causal text as a transfer question. · [Repository walkthrough](../../repository-walkthroughs/core/2111.12293.md)

- [FQ-ViT (2021)](https://arxiv.org/abs/2111.13824) — Log-Int-Softmax uses logarithmic spacing to retain the long tail of attention weights at four bits. It establishes an alternative to uniform probability rounding. A fixed logarithm base can fit different heads unevenly. · [Repository walkthrough](../../repository-walkthroughs/core/2111.13824.md)

- [Softmax Bias Correction for Quantized Generative Models (2023)](https://arxiv.org/abs/2309.01729) — The authors isolate systematic bias introduced by rounding softmax outputs and fold a correction into quantization parameters. This connects probability error to generation quality, with evidence on diffusion and a small OPT model. · [Paper only](../../repository-walkthroughs/core/2309.01729.md)

- [SageAttention (2024)](https://arxiv.org/abs/2410.02367) — Subtracting a shared key mean uses softmax shift invariance to improve INT8 query-key products. Separate choices for the value product expose a central asymmetry. Accurate scores can still give a poor answer if the weighted sum loses mass. · [Repository walkthrough](../../repository-walkthroughs/319-SageAttention.md)

## Methods

### Changes of grid and basis

- [RepQ-ViT (2022)](https://arxiv.org/abs/2212.08254) — A finer logarithmic grid after softmax is reparameterized for base-two inference. The design separates the calibration grid from the final representation. Transfer to causal attention requires testing unseen context lengths.

- [AdaLog (2024)](https://arxiv.org/abs/2407.12951) — Searching the logarithmic base adapts the grid to post-softmax and post-GELU distributions in vision transformers. Calibration can still favor common heads over rare retrieval behavior.

- [FlashAttention-3 (2024)](https://arxiv.org/abs/2407.08608) — Block FP8 quantization uses incoherent processing to spread large coordinates before rounding. This supplies a transform-based comparison for centering, without guaranteeing uniform precision across all attention scores.

- [INT-FlashAttention (2024)](https://arxiv.org/abs/2409.16997) — A token-level INT8 design applies quantization to the attention inputs and the two matrix products. Uniform integer grids still risk losing the collective contribution of many small weights.

### Four-bit products and their accumulation

- [SageAttention2 (2024)](https://arxiv.org/abs/2411.10958) — Centers queries and explicitly restores the missing score term. Comparing this correction with key centering reveals which transformations preserve a softmax distribution and which can reorder tokens.

- [SageAttention2++ (2025)](https://arxiv.org/abs/2505.21136) — Narrowing FP8 operand ranges allows FP16 partial accumulation and less frequent conversion to FP32. The admissible range depends on how many products accumulate before conversion.

- [SageAttention3 (2025)](https://arxiv.org/abs/2505.11594) — Both products use microscaled FP4. An outer row scale protects tiny local scales of unnormalized probabilities from E4M3 underflow. Extreme disparities within a row can still erase groups.

- [ThriftAttention (2026)](https://arxiv.org/abs/2605.23081) — A selector promotes important query-key block pairs to FP16 and merges the two precision paths through online softmax. Importance and actual improvement from promotion can rank tiles differently.

- [MpFA (2026)](https://arxiv.org/abs/2609.33135) — A mixed NVFP4 score product and FP8 value product retain more precision in the weighted sum. Rank-one smoothing compensation provides a controlled alternative to uniformly increasing the score precision.

- [ZenAttention (2026)](https://arxiv.org/abs/2611.35314) — Streaming video diffusion attention consumes a persistent NVFP4 cache directly, corrects score bias and gives the newest frame eight bits. Transfer to autoregressive text requires testing which positions actually need protection.

### Probability generation and normalization

- [HiFA4 (2026)](https://arxiv.org/abs/2607.04302) — An Ascend HIF4 implementation rescales channels after rotary embedding and accumulates the denominator from the same rounded weights used for the value product. This repairs total mass while leaving redistribution errors.

- [VC-Attention (2026)](https://arxiv.org/abs/2609.15810) — For video generation, clustering similar values allows block mean subtraction. ExpCast approximates probability codes directly from scores. Clustering and rearranging causal text tokens introduces different masking costs.

- [EFQ-Softmax (2026)](https://arxiv.org/abs/2609.09721) — Local exponent scales and an affine mapping produce E2M1 probability operands directly, avoiding a high-precision exponential followed by quantization. The mapping must preserve relevant relative weights as well as normalization.

### Learned alternatives to calibration

- [Attn-QAT (2026)](https://arxiv.org/abs/2603.00040) — Matching low-precision score recomputation and revisiting the identities used in the backward pass address instability in FP4 attention training. This supplies a learned comparator for centering and probability correction at fixed precision.

- [Pretraining Transformers with Quantized Softmax in Attention (2026)](https://arxiv.org/abs/2609.33591) — Discretizing the exponential into intervals separates grid calibration, interpolation and gradient approximation. The same grid can behave differently in a frozen model and a model trained with it.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p10)

[aespa](../../../output/main-conference.html#paper-Q387) · [BoA](../../../output/main-conference.html#paper-Q116) · [SageAttention2](../../../output/main-conference.html#paper-Q146) · [SALE](../../../output/main-conference.html#paper-Q184)

### Manuscript studies

#### I.10.1 · Towards Next-Level Post-Training Quantization of Hyper-Scale Transformers

**NeurIPS 2024 · #387** · Junhan Kim, Chungman Lee, Eulrang Cho, Kyungphil Park, Ho-young Kim, Joonyoung Kim, Yongkweon Jeon

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ab6eba9a853087993addff937c8cec87-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=1) · [pp. 4–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=4)

An attention module uses query and key projections to determine the weights applied to the projected values. When aespa rounds one of these projections, it estimates the change in the output of the combined attention calculation. The method works through the projections one at a time, using the other projections in the error estimate.

For the value projection the authors hold queries and keys in full precision. The attention probabilities computed from them determine how a local value error contributes to each output position. The authors collect products of the calibration activations weighted by these interactions and use them to evaluate candidate weights. For the query and key projections they also approximate the effect of a change to the attention probabilities. Once accumulated, the statistics can be reused in the search.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=1) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=8)

The authors compare this procedure with other methods for quantizing pretrained language models. They repeat the comparison at several precisions and report the perplexity of the resulting models on WikiText-2.

The OPT table includes checkpoints from 125M to 6.7B parameters. For OPT-6.7B the original model gives 10.86 perplexity. The authors mark configurations that ran out of memory separately from configurations that produced a model with very high perplexity. The OmniQuant and aespa entries below are completed evaluations.

##### Reported results  ·  [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=8)

OmniQuant on OPT-6.7B goes from 12.87 WikiText-2 perplexity at three bits to roughly 4,900 at two bits. In the same table aespa changes from 11.23 to 15.71.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/ab6eba9a853087993addff937c8cec87-Paper-Conference.pdf#page=1)

> “perform quantization layer-wise for efficiency while targeting attention-wise reconstruction to consider the cross-layer dependency”

##### Our interpretation of the idea

We see a practical risk in choosing a two-bit pipeline by its three-bit ranking. A modest difference at three bits grows into a failure of one implementation at two. The authors discuss how much tuning the competing method takes. A second comparison with an equal time allowance for retuning at each width would help distinguish an optimization failure from a limit of the representation.

#### I.10.2 · BoA: Attention-aware Post-training Quantization without Backpropagation

**ICML 2025 · #116** · Junhan Kim, Ho-Young Kim, Eulrang Cho, Chungman Lee, Joonyoung Kim, Yongkweon Jeon

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf) · [Proceedings](https://proceedings.mlr.press/v267/kim25j.html) · [OpenReview](https://openreview.net/forum?id=Uvj6XcSJ5d)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=5) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=9)

BoA chooses how to round weights by estimating the sensitivity of an attention module as a whole. It builds curvature matrices that account for interactions among the projections used to form attention, including the query and key projections. The procedure uses calibration data without running backpropagation.

BoA factors the curvature approximation into row and column terms and uses separate Cholesky factors to propagate each rounding error. Within an attention head, rounding one row can therefore alter the still unrounded entries of other rows. The implementation assumes independence between heads. It stacks the corresponding rows across heads so that it can quantize them together before moving to the next row.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=6) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=9)

On Llama 2 7B the authors apply nearest rounding, GPTQ and BoA after a common SpinQuant transformation. Table 7 reports WikiText-2 perplexity and eight zero-shot task scores with two-bit weights, four-bit activations and a four-bit key-value cache.

Calibration uses 128 randomly sampled WikiText-2 sequences of 2,048 tokens each. The paper tests GPTQ and BoA with and without sensitivity-based ordering and reports the better result for each. The accuracy average includes ARC Challenge and Easy, BoolQ, HellaSwag, LAMBADA, OpenBookQA, PIQA and WinoGrande. Perplexity uses the WikiText-2 test split.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=6) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=9)

At W2A4KV4 on Llama 2 7B, AffineQuant diverged and OmniQuant reached about 100,000 WikiText-2 perplexity. After SpinQuant, GPTQ gave 24.29 versus 23.23 for nearest rounding, with eight-task accuracy of 37.54% and 37.55% respectively. BoA after SpinQuant scored 11.80 and 47.14% against 5.473 and 67.13% for FP16 (Table 7).

##### From the paper  ·  [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/kim25j/kim25j.pdf#page=9)

> “we approximated the Hessian matrices by exploiting the attention reconstruction error rather than the layer-wise reconstruction error.”

##### Our interpretation of the idea

A small error in one query can be magnified when it meets an error in a key, changing which token receives attention. Optimizing each projection separately can miss this interaction. Holding the transformation fixed helps assess whether a more elaborate rounding objective earns its cost. The full-precision scores show how much task performance remains to recover even when perplexity improves.

#### I.10.3 · SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization

**ICML 2025 · #146** · Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf) · [Proceedings](https://proceedings.mlr.press/v267/zhang25ae.html) · [OpenReview](https://openreview.net/forum?id=nC8XliUxeg)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=4) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=9)

An attention score is the dot product of a query and a key. Large channel averages can occupy much of the range available to a four-bit quantizer. SageAttention2 subtracts a sequence-wide mean vector from the keys and a separate mean vector from the queries in each block. It quantizes these centered vectors and computes their matrix product with four-bit integers.

The two subtractions have different consequences. For a given query, the removed key mean contributes the same offset to every score, which cancels in softmax. The removed query mean gives a different contribution for each key. Preprocessing computes its dot product with every centered key once per block. The attention kernel adds this shared vector to each row after rescaling the integer product.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=4) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=9)

For the end-to-end comparison, attention probabilities and values stay at full precision while smoothing is enabled or disabled. On CogVideoX the study also compares smoothing either operand alone, smoothing both and using a Hadamard transform, with three measures of reconstruction error.

The CogVideoX comparison averages across layers and includes relative absolute error alongside cosine similarity and root mean square error. The end-to-end table covers three outputs, accuracy on the language completion task, language modeling perplexity and a technical video quality score. Each has a full-precision reference.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=4) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=7) · [p. 23](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=23)

With INT4 queries and keys and full-precision probabilities and values, Llama 3.1 WikiText perplexity rose from 6.013 to 11.698 without smoothing and fell to 6.219 after smoothing both inputs (Table 5). In a separate CogVideoX test, a Hadamard approach alone gave slightly worse attention cosine similarity than no smoothing, 79.77% vs 80.04%, while RMSE fell from 0.2223 to 0.2180 (Table 4).

##### From the paper  ·  [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhang25ae/zhang25ae.pdf#page=4)

> “both Q and K have significant outliers, so trading the quantization accuracy between them with SmoothQuant cannot work effectively”

##### Our interpretation of the idea

A dot product depends on how the errors in one operand line up with the other. A transform that slightly reduces absolute error may still alter the direction of the output or change the ordering of two nearby scores. The separate language and video tests support checking both reconstruction metrics and downstream behavior within each model.

#### I.10.4 · SALE : Low-bit Estimation for Efficient Sparse Attention in Long-context LLM Prefilling

**ICML 2026 · #184** · Xiaodong Ji, Hailin Zhang, Fangcheng Fu, Bin Cui

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf) · [Proceedings](https://proceedings.mlr.press/v306/ji26m.html) · [OpenReview](https://openreview.net/forum?id=WyGEJKjvJN)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=4) · [pp. 19–20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=19)

SALE divides attention over a long prompt into a selection step and an output calculation. It first estimates the importance of query and key pairs with four-bit dot products. The estimates define a mask over blocks of the attention matrix. It then recomputes scores at eight bits inside the selected regions before using them to combine values.

A block is skipped when all estimated entries fall below a threshold calibrated for its head. Calibration starts from a relatively high threshold, then progressively lowers it while measuring the absolute difference between approximate and full attention outputs, summed and divided by sequence length. At runtime a thread group processes one query block and checks successive blocks of keys.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=5) · [pp. 19–20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=19)

One variant reuses the four-bit scores in the final attention calculation. Another computes dense four-bit scores without pruning any blocks. All four-bit variants use the same smoothing technique from SageAttention2.

The paper tests selection itself by comparing retained blocks with reference selections at context lengths from 8K to 128K. It reports block recall of 98.2% and 95.4% at the two endpoints. The separate downstream table scores answers on key-value retrieval and English multiple choice under the three scoring variants.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=5) · [pp. 19–20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=19)

On InfiniteBench Retrieve.KV, four-bit selection followed by eight-bit scoring reached 56.4. Reusing the four-bit scores gave 35.8, and dense four-bit scoring gave 41.4. En.MC scores were 66.38, 63.30 and 60.26 respectively (Table 10).

##### From the paper  ·  [p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ji26m/ji26m.pdf#page=19)

> “Even if we do not prune any blocks, a significant score drop still occurs.”

##### Our interpretation of the idea

Selecting a relevant region may require only a rough ordering of blocks. Mixing the values inside that region can require a much finer distinction between two nearby candidate tokens. The dense run keeps every block, so its remaining retrieval loss shows why simply increasing the number of selected blocks may fail to rescue a cheap final calculation.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Faster four-bit multiplication can slow down attention

Quantize attention probabilities as they are produced and use an NVFP4 matrix product with the values. In [Attn-QAT, ICML 2026, Appendix B.2, Table 6](https://proceedings.mlr.press/v306/zhang26eq.html), this takes 0.027 ms against 0.041 ms for BF16 at 1,024 tokens and 16 heads on B200. It loses in all five reported configurations at 4K or longer. At 32K, batch one, 24 heads and width 128, the operation takes 27.053 ms against 22.617 ms.

**Control.** Benchmark probability conversion and multiplication together. Vary length at fixed head count and tile shape. The table changes several dimensions and cannot locate a universal crossover. Full attention can still benefit from lowering the precision of queries and keys alone.

## Future work

### Can a quantizer guarantee prefix invariance?

SageAttention removes a mean shared across keys. An exact score shift cancels, but a mean computed using a masked suffix can move visible keys across rounding thresholds. Derive conditions on scaling groups, reductions and tile corrections under which appending arbitrary tokens cannot change an earlier prediction. Construct a quantizer using completed prefix summaries and compare it with whole-sequence centering. Vary only the masked suffix while keeping tile shapes fixed. Check agreement between whole-prefix and incremental evaluation.

### Which information about values should survive probability rounding?

HiFA4 uses the same rounded weights in both sums, preserving a constant value vector. Generalize this constraint to a small learned subspace of value directions. A tile could preserve its mass and one or two projected moments while rounding individual weights aggressively. Bound the remaining output error through the residual value energy. Compare with spending the same operations on extra probability bits. Shuffling value rows within tiles tests whether preserving moments helps through actual score-value correspondence.

### Can the online softmax state be made independent of partitioning?

[FlashAttention](https://arxiv.org/abs/2205.14135) combines partial results in a common exponential scale. Low-bit rounding before merging can make two legal reductions disagree even without overflow. Characterize which representations admit an associative merge up to a specified output tolerance. Try a shared exponent lattice and bounded residual carried between merges. Compare serial traversal, balanced trees and arbitrary split counts on identical operands. An impossibility bound for a fixed state size would clarify when reproducibility requires repeating part of the computation.

### What causes correction factors to fail across lengths?

Softmax Bias Correction and HiFA4 address output scale in different ways. Model the mass lost to rounding as a function of the score gap distribution and the number of competitors. Hold entropy fixed while moving probability mass across grid thresholds. Compare a global correction, a head-specific correction and exact renormalization. If two rows with identical entropy require opposite corrections, identify the smallest additional statistic that predicts the sign on held-out context lengths.

### Can selective precision estimate the benefit of a correction?

ThriftAttention selects important blocks, but a high-mass tile may already be represented accurately. Estimate the change in the final normalized output from upgrading a tile using a sampled residual and the running output. Measure the gap from an oracle that actually recomputes each candidate tile. Hold the promoted fraction and number of protected entries fixed. If pairwise upgrades often reverse the predicted ordering, model their interaction through the shared denominator before adding complexity to the selector.

### Is there a better invariant than subtracting the mean?

SageAttention and SageAttention2 exploit an equivalence class of logits. Optimize over the common key shift, a paired change of query and key basis, and query correction rank under an explicit cost constraint. Target pairwise score margins weighted by downstream value differences. Compare with ordinary centering, an orthogonal transform alone and independent grid tuning at equal search cost. A strong result would characterize when the minimizer collapses to a simple mean and when one rare direction dictates the transform.

### What is the best grid for a bounded value space?

EFQ-Softmax and Direct-P map scores directly to codes. Formulate the inverse problem of finding a monotone set of score thresholds minimizing worst-case normalized output error for bounded values. Include repeated near-threshold scores, where tiny scalar errors can accumulate into a large mass discrepancy. Compare threshold tables, affine mappings and explicit exponentiation with the same number of codes. A tight lower bound would distinguish limits of the destination grid from avoidable approximation error.

### When does an unbiased score estimator distort retrieval?

Unbiased dot products, as targeted by [QJL](https://arxiv.org/abs/2406.03482), can still favor keys whose score estimates have larger variance after exponentiation. Derive a correction for unequal, correlated noise across keys sharing a projection. Compare it with a single temperature and an empirical head bias on rows where the leading alternatives have equal true scores. Test skewed errors and many near ties. A variance-only correction that reverses its ranking under skew would motivate modeling higher moments.

### Which attention errors really require adapting the weights?

Attn-QAT gives a learned recovery path when direct FP4 rounding fails. Fit a frozen-model correction in the span of allowable key shifts, query corrections and probability rescalings. Project the changes produced by short attention training onto that span on disjoint prompts. If the projection transfers most gains, a calibrated substitute may suffice. If it misses only particular score-margin regimes, localize the smallest trainable intervention and test at equal token exposure.

### Does compressed attention amplify a directional error over time?

ZenAttention reports feedback through a video cache. For a text decoder, linearize the map from an error at one attention output to future queries and newly written keys. Estimate finite-horizon amplification for systematic and zero-mean perturbations matched in local norm. Replace later cache entries with reference values to isolate the persistent path. Compare teacher-forced and free-running continuations. A large local error with small measured amplification would argue against assigning precision by current-layer error alone.

### Can the two products compensate for each other's errors?

SageAttention3 and MpFA use different precision splits across the score and value products. Given a frozen score quantizer, fit value scales against the original attention output on the perturbed probability rows. Compare separate reconstruction, joint reconstruction and greater value precision at the same total bit budget. Then replace perturbed probabilities with reference probabilities. A gain disappearing in this counterfactual would distinguish compensation from a broadly better value grid. Repeat after shifting the prompt distribution.
