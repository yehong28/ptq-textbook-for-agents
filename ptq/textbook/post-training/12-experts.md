# Mixture-of-experts quantization

## Core

- [QMoE (2023)](https://arxiv.org/abs/2310.16795) — The Switch Transformer study demonstrates aggressive, sub-bit average compression of an enormous expert bank. It establishes how far expert representation can depart from uniform dense quantization, leaving transfer to models with multiple simultaneous experts open. · [Repository walkthrough](../../repository-walkthroughs/core/2310.16795.md)

- [QuantMoE-Bench (2024)](https://arxiv.org/abs/2406.08155) — Fine-grained comparisons across model components distinguish shared experts from selectively routed experts. This provides a baseline for asking which tensors deserve more precision before designing an importance score. · [Partial implementation](../../repository-walkthroughs/core/2406.08155.md)

- [MC-MoE (2024)](https://arxiv.org/abs/2410.06270) — Expert importance enters a constrained mixed-precision allocation, alongside a separate intervention on token-dependent expert use. It makes the bit budget explicit. The value of one upgrade can still depend on the precision of its neighbors. · [Repository walkthrough](../../repository-walkthroughs/201-MC-MoE.md)

- [MoEQuant (2025)](https://arxiv.org/abs/2505.03804) — Expert-balanced self-sampling addresses unequal coverage, while affinity-guided quantization distinguishes differently weighted examples within an expert. This separates obtaining relevant observations from deciding how strongly each observation should influence a fit. · [Repository walkthrough](../../repository-walkthroughs/175-MoEQuant.md)

## Methods

### Precision allocation and its objective

- [MoPEQ (2025)](https://arxiv.org/abs/2509.02512) — Vision-language MoE experiments compare activation frequency and Hessian-trace sensitivity under layer and model budgets. Whether an expert matters can depend on modality even when its overall traffic is low.

- [Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees (2026)](https://arxiv.org/abs/2604.06515) — A generalization analysis motivates allocation using changes in router norms during training. A released checkpoint may omit the training history required for that signal.

- [GEMQ (2026)](https://arxiv.org/abs/2605.23078) — Global linear programming, progressively updated importance and router adaptation relax fixed layer quotas. A fair comparison separates the larger feasible set from changes in scoring and tuning.

- [AlphaQ (2026)](https://arxiv.org/abs/2606.04980) — Heavy-tailed spectral statistics provide a calibration-free allocation signal when expert traffic is uncertain. Weight spectra cannot directly identify which future examples will depend on a specialist.

- [Colla-Q (2026)](https://arxiv.org/abs/2609.18131) — Activation entropy informs a minimax precision balance across experts. Equalizing a proxy for expert quality can conflict with minimizing error on the weighted sum actually consumed by the model.

- [Beyond Expert Rankings (2026)](https://arxiv.org/abs/2610.20353) — NatScale calibrates the contrast of importance scores while preserving rank and evaluates combinations of gate, up and down projections. The spacing of scores now matters even if the order never changes.

- [Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy for Quantization Sensitivity (2026)](https://arxiv.org/abs/2610.20826) — Comparing phase-guided allocation with random reassignment at matched quality tiers challenges frequency-based explanations. The negative evidence is specific to the tested allocation space.

- [What to Measure When Allocating Precision in MoE Models (2026)](https://arxiv.org/abs/2612.20436) — Decomposing distortion into a fixed-route term and a signed routing residual explains why adding separately measured routing effects can mislead an allocator. Cancellation may change under a new traffic mixture.

### Router preservation and expert coverage

- [EAQuant (2025)](https://arxiv.org/abs/2506.13329) — Expert-aware smoothing and routing consistency alignment address activation outliers and changes in expert selection jointly. An unchanged selection can still combine badly quantized outputs.

- [Value-and-Structure Alignment for Routing-Consistent Quantization (2026)](https://arxiv.org/abs/2606.05688) — VSRAQ matches routing scores and protects the ordering near top-k boundaries. It supplies a direct control for whether preserving routing structure improves the final task.

- [Detecting a Route Flip Is Easier Than Knowing Whether to Fix It (2026)](https://arxiv.org/abs/2608.11212) — Interventions separate detecting an expert change from predicting its effect on loss. Router margins can reveal instability without identifying whether a particular replacement is harmful.

- [What to Protect When You Quantize a Mixture of Experts (2026)](https://arxiv.org/abs/2612.13752) — Replaying reference routes and pricing router protection tests whether expert-selection invariance deserves a fixed share of precision. The average effect can obscure a minority of consequential changes.

- [No Expert Left Behind (2026)](https://arxiv.org/abs/2612.29854) — FEED generates calibration directions from router decision boundaries with normalization correction. This targets unobserved experts directly, while leaving open how synthetic directions represent the nonlinear inputs of real specialists.

### Sharing representations, correcting errors and pruning

- [MiLo (2025)](https://arxiv.org/abs/2504.02658) — Adaptive low-rank compensators recover errors in highly compressed MoE weights without calibration data. A large weight residual may lie in directions that routed tokens rarely excite.

- [TileQ (2026)](https://arxiv.org/abs/2605.09281) — Tiling permits low-rank factors to share structure across the input and output dimensions of experts. Excessive sharing can constrain specialists whose residuals lie outside the common basis.

- [BitsMoE (2026)](https://arxiv.org/abs/2606.00079) — A shared spectral basis and expert-specific components replace whole experts as the units of allocation. One shared basis error can induce correlated mistakes across several simultaneously active experts.

- [ProQuant (2026)](https://arxiv.org/abs/2610.30779) — Joint pruning and mixed precision allow stronger retained experts to replace severely degraded ones, with normalization adaptation addressing routing drift. The contribution of substitution needs a comparator with the same surviving experts.

- [DartMoQP (2026)](https://arxiv.org/abs/2612.18252) — Assigning zero bits to a micro-expert places structured pruning and positive precision in one dynamic program. Exact optimization of its proxy still depends on comparability between removal and rounding losses.

- [MC# (2025)](https://arxiv.org/abs/2510.10962) — Extends MC-MoE with an allocation based on expert importance and distortion together with token-dependent expert pruning. Comparing the fixed expert set before and after bit allocation isolates its quantization effect from the change in routing.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p12)

[MoEQuant](../../../output/main-conference.html#paper-Q096) · [MxMoE](../../../output/main-conference.html#paper-Q101) · [GEMQ](../../../output/main-conference.html#paper-Q165) · [TileQ](../../../output/main-conference.html#paper-Q177)

### Manuscript studies

#### I.12.1 · MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance

**ICML 2025 · #096** · Zhixuan Chen, Xing Hu, Dawei Yang, Zukang Xu, Xu Chen, Zhihang Yuan, Sifan Zhou, Jiangyong Yu

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf) · [Proceedings](https://proceedings.mlr.press/v267/chen25aa.html) · [OpenReview](https://openreview.net/forum?id=0epuNvt5Dj)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=1) · [pp. 4–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=4)

In a mixture of experts, each token reaches only a few experts and contributes to each with a different routing weight. MoEQuant generates a calibration sample that spreads examples more evenly among experts. It then weights each example’s contribution to quantization according to its affinity with the expert being calibrated.

Sample generation treats a sequence as a path through possible next tokens. A probability filter removes unlikely continuations, and a score that combines sequence likelihood with imbalance in expert use guides the remaining search. In the quantizer, a token’s expert contribution includes the router multiplier on the expert output. This multiplier also enters the error incurred when the output changes under rounding.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=4) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=7)

In a separate test on DeepSeekMoE-16B, the authors vary calibration data among WikiText-2, HumanEval, GSM8K and their expert-balanced sample. They measure the standard deviation of expert routing frequencies alongside average downstream accuracy.

The sampling study sets the temperature to 1.2 and keeps four branches. The reported reasoning suite includes MMLU, HumanEval, GSM8K, BoolQ, HellaSwag, OpenBookQA and MathQA. Table 4 gives the floating-point and nearest-rounding accuracies as references, then pairs the accuracy from each calibration source with the dispersion of expert use.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=7)

For WikiText-2, HumanEval, GSM8K and balanced sampling respectively, mean accuracy was 39.01, 38.90, 38.88 and 39.87. The standard deviations of routing frequencies were 0.0427, 0.0877, 0.0928 and 0.0052 (Table 4).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=1)

> “the uneven distribution of samples across experts, which leads to insufficient and biased calibration for less frequently utilized experts”

##### Our interpretation of the idea

A code corpus may contain many specialized examples while leaving experts responsible for other domains almost unused. If the target is general accuracy, balanced coverage might help more than matching a particular topic. The aggregate score still leaves open whether the specialists improved on their own tasks at the expense of other experts.

#### I.12.2 · MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design

**ICML 2025 · #101** · Haojie Duanmu, Xiuhong Li, Zhihang Yuan, Size Zheng, Jiangfei Duan, Xingcheng Zhang, Dahua Lin

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/duanmu25a.html) · [OpenReview](https://openreview.net/forum?id=pXoZLGMNDm)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=1) · [pp. 3–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=3)

MxMoE assigns different precisions to the linear operations inside a mixture of experts. It uses the sensitivity of the parameters, the number of tokens routed to each expert and the capabilities of the hardware to select weight and activation formats. It generates kernels that can run matrix products of different precisions in parallel.

The allocator estimates intermediate output error for each expert block and execution time from previously profiled costs of individual matrix tiles. An integer program chooses supported formats and tile configurations under a memory limit on the weights. The objective combines the error and time estimates with adjustable exponents. Once the formats are assigned, the authors apply randomized Hadamard transformations and use GPTQ on the weights.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=3) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=6)

Figure 5 compares throughput for the expert computation on an RTX 4090 at 512 and 8,192 tokens. The authors pair these measurements with WikiText-2 perplexity for the corresponding models.

The plotted workloads cover DeepSeek-V2-Lite, Qwen1.5-MoE, Qwen2-MoE and Mixtral 8×7B. Fixed W4A16 uses asymmetric per-channel weights. The fixed joint weight and activation formats use symmetric per-channel quantization. Fractional labels identify average bit widths across mixed assignments. Stars give the corresponding perplexities on a separate axis from throughput.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=3) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=6)

At 512 tokens W8A8 was slower than W4A16 and mixed W4.25A15.5. MxMoE improved throughput by up to 25% over W4A16 on Qwen1.5-MoE. At 8,192 tokens W4A4 increased throughput and perplexity, while mixed W5A5 improved throughput by up to 29.4% over W8A8 (Figure 5).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/duanmu25a/duanmu25a.pdf#page=8)

> “W8A8 consistently underperforms both W4A16 and W4.25A15.5, as the limited tokens per expert make MoE block computations memory-bound.”

##### Our interpretation of the idea

A rarely used expert may read an entire matrix to process a handful of tokens. Halving the size of the activations saves little if the weights double in size. With more tokens routed to each expert, those weights are reused often enough for faster arithmetic to matter. A single throughput ranking can therefore mislead across workloads.

#### I.12.3 · GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE LLMs

**ICML 2026 · #165** · Jianing Deng, Song Wang, Dongwei Wang, Zijie Liu, Tianlong Chen, Huanrui Yang, Jingtong Hu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf) · [Proceedings](https://proceedings.mlr.press/v306/deng26t.html) · [OpenReview](https://openreview.net/forum?id=5Q4ts0pr9T)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=5) · [p. 18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=18)

In a mixture-of-experts model a router chooses a few subnetworks to process each token. GEMQ estimates the error associated with giving each expert different bit widths and solves a linear program to distribute a single storage budget across the whole model. The procedure also fine-tunes the router as the experts change under quantization.

The loss estimate uses a local expansion around a reference model. A change to one expert can alter which experts are subsequently selected for a token. GEMQ therefore proceeds through successive budgets, updating the router and using the resulting model as the reference for estimating the cost of the next reduction. This changes the point at which expert importance is evaluated.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=6) · [p. 18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=18)

For Mixtral the authors hold the average expert budget and attention precision fixed while varying which bit widths the optimizer may choose. They separately allow zero bits, four bits or both, then evaluate two text corpora and seven tasks.

The same four candidate sets are tested at a second budget of 2.5 bits per expert weight. Allowing zero removes an expert from the allocation, while allowing four permits a higher precision for selected experts. Each row gives the optimized objective, both perplexities and an average over seven zero-shot tasks.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=6) · [pp. 18–19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=18)

GEMQ Table 18 fixes Mixtral-8×7B attention at four bits and experts at 1.5 bits on average. Expanding {1,2,3} to {0,1,2,3,4} improved the optimization objective from 0.0353 to 0.0308 and C4 perplexity from 19.42 to 16.85. WikiText perplexity worsened from 8.81 to 9.65 and seven-task accuracy fell from 49.80 to 49.35.

##### From the paper  ·  [p. 18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/deng26t/deng26t.pdf#page=18)

> “improved optimization toward the calibration set slightly hinders generalization performance on other tasks, which is more evident in the 1.5-bit regime.”

##### Our interpretation of the idea

Expanding the menu makes the original allocation available alongside more extreme alternatives. The fitted objective can improve simply because the optimizer has more choices. Dropping an expert entirely could be cheap on calibration text and expensive on prompts that depend on it. Tracking which experts are routed to on each corpus would test whether that shift explains the divergent perplexities.

#### I.12.4 · TileQ: Efficient Low-Rank Quantization of Mixture-of-Experts with 2D Tiling

**ICML 2026 · #177** · Hongyaoxing Gu, Xinzhe Chen, Lijuan Hu, Liu Fangfang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf) · [Proceedings](https://proceedings.mlr.press/v306/gu26c.html) · [OpenReview](https://openreview.net/forum?id=ReSBUj2514)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=8) · [p. 27](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=27)

A low-rank correction expresses the rounding error of an expert as a product of two thin matrices. Storing a separate pair for every expert can consume a substantial part of the memory saved by quantization. TileQ arranges the experts in a grid. Experts in one row share a factor on one side of the product, and those in one column share the other factor.

The implementation projects each token through the shared row factors. For each selected expert the router supplies a coefficient and the tile supplies a destination column. The algorithm sums the weighted projections assigned to each column into a compact buffer. Multiplication by the flattened second factor then computes the combined correction without materializing a separate output tensor for every row and column pair.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=8) · [p. 27](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=27)

The authors compare the tiled and untiled versions with a run that omits the low-rank correction entirely. A separate sweep over 60 experts varies the grid’s aspect ratio and measures decoding latency.

The layout sweep fixes batch size at 16 and reports prefill and decoding overhead separately. In addition to the two extreme arrangements it includes 2 by 30, 4 by 15 and 8 by 8. The grid must have at least 60 positions, so the square arrangement has four spare positions.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4) · [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=8) · [p. 24](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=24) · [p. 27](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=27)

On two-bit Qwen1.5-MoE-A2.7B, extra factor storage was 0.04 bits per weight with tiling and 0.31 without. Perplexities were 7.35 and 7.49, rising to 12.5 without the low-rank correction (Table 3). The authors report over 13% decode overhead for layouts of 1 by 60 or 60 by 1.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=8)

> “removing 2D-Tiling maintains accuracy but increases bitwidth by 8×”

##### Our interpretation of the idea

An independent correction for each expert offers more freedom, but much of that freedom may describe similar errors across experts. The large loss from removing correction and the small change from sharing it address different questions. Even when sharing is effective, a long narrow layout can turn a compact factorization into a costly sequence of scattered memory accesses.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### More bit widths improve the objective while task accuracy falls

At 1.5 average expert bits on Mixtral-8×7B, [GEMQ, ICML 2026, Tables 17–18](https://proceedings.mlr.press/v306/deng26t.html) lets the solver add zero and four to the original choices of one, two or three bits. Its objective falls from 0.0353 to 0.0308 and C4 perplexity improves from 19.42 to 16.85. WikiText-2 worsens from 8.81 to 9.65 and the seven-task mean slips from 49.80 to 49.35. A separate per-layer minimum with the original choices raises the mean to 53.42.

**Missing comparison.** Try the wider choices with the same minimum. Log routes where every selected expert receives at most one bit. That tests whether coverage explains the advantage of restricting the search.

### Reading fewer bits still requires storing the extra ones

[IncMoE: Active-Path Precision Increment for Calibration-Free Mixture-of-Expert Quantization](https://openreview.net/pdf?id=DIQey66k9W)

A token moving through Mixtral selects two of the eight experts in each mixture layer. Sometimes the router gives one expert nearly all the weight. If that expert is about to dominate the answer, why spend just as many bits reading the other one? On the next token their roles might reverse. A fixed assignment has to live with both decisions.

IncMoE stores each expert weight as an eight-bit integer split into four ordered two-bit pieces. The first piece gives a rough value. Each additional piece refines it. A group of nearby weights, called a tile, gets the same number of pieces. Reading six bits for one tile and two for another equally large tile costs the same weight payload as reading four bits for each.

Before serving, the method inspects the weights and ranks the possible refinements. During generation, the router’s scores help decide where to spend them. The scheduler applies this rule to the gate, up and down projections inside the active experts. Attention, token embeddings and the router itself keep their original precision. A four-bit target therefore specifies an average over the expert weights used by a token. The service has to keep the later pieces available in case the next token needs them.

**Primary benchmark** · Serving efficiency · Preserve WikiText perplexity and task performance at a fixed average number of bits read, with one stored copy that can switch precision without calibration.

**Secondary checks** · Decode latency and resident bytes. The task mean combines BoolQ, MMLU, HellaSwag, GSM8K, TruthfulQA and MBPP.

**Model and memory** · Mixtral-8×7B. IncMoE’s expert representation occupies 44.46 GiB including eight-bit data, metadata and priorities. Three separate four-, six- and eight-bit versions would take 95.98 GiB.

**Two ways to spend four bits**

First take away the scheduler. Give every active tile the first four bits of its existing eight-bit integer. The authors kept the integers, scales, zero points and tile layout identical, so this comparison isolates the value of deciding which pieces to fetch. Then give a second baseline the benefit of knowing in advance that it will always run at four bits. GPTQ can choose the four-bit weights directly and compensate for rounding errors during fitting.

| Four-bit execution | Perplexity ↓ | Milliseconds per token ↓ |
| --- | ---: | ---: |
| Uniform truncation | 5.84 | 36.39 |
| IncMoE | 5.68 | 37.62 |
| Fixed GPTQ | 5.60 | 36.18 |

On the NVIDIA H20, moving bits between tiles improved perplexity from 5.84 to 5.68 and added 1.23 milliseconds per token. That is evidence that the scheduler found something useful. Yet GPTQ reached 5.60 in 36.18 milliseconds per token and needed roughly half the raw weight payload in memory. Truncation has to accept whatever four-bit approximation falls out of the eight-bit representation. A dedicated four-bit fit can use its sixteen levels differently.

The task results complicate that judgment. IncMoE led the six-task mean **63.54 to 63.30**, with higher scores on GSM8K, TruthfulQA and MBPP. That average mixes different measures, including overlap with a reference answer on TruthfulQA and the fraction of programs passing tests on the first try on MBPP. The small lead does not establish a reliable advantage on every kind of request.

> “The paper does not yet show a serving setting where this flexibility **outweighs the extra memory and latency**.”
>
> [Reviewer 8zBk · Follow-up](https://openreview.net/forum?id=DIQey66k9W&noteId=NBbe6NH2TQ) · On serving costs

The authors’ storage comparison makes sense for a server that would otherwise keep several versions ready. On the same stored expert weights, increasing the execution budget from four to six bits brought perplexity down to 5.36, close to the full-precision 5.34. Decode time rose to 45.88 milliseconds per token. A fixed six-bit GPTQ model scored 5.42 in 44.71 milliseconds. Now the flexible system has a small quality advantage on this measure too.

How often would the service actually need to switch? A useful test would mix requests with different deadlines and quality targets, then give both systems the same total GPU memory. The fixed system could keep the versions that fit and use the remaining space for more requests. IncMoE could change precision as each token arrives. Count how many answers clear both the quality target and the deadline. That gives the ability to switch a measurable value.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=DIQey66k9W) · [Decoding test](https://openreview.net/forum?id=DIQey66k9W&noteId=RUkMaIaCl1) · [Stored bytes](https://openreview.net/forum?id=DIQey66k9W&noteId=ORlDTtopF8)

## Future work

### When do two expert upgrades reverse each other's value?

What to Measure When Allocating Precision separates route changes from fixed-route loss. Within the fixed route, derive a sparse quadratic model of upgrade benefits using cross-products of weighted residuals. Estimate only the interactions that could reverse a budget-feasible swap, with bounds on omitted pairs. Compare against independent scoring and exact joint enumeration in small layers. Measure interactions in high precision. If the apparent reversals disappear when residual arithmetic is widened, a more elaborate allocation solver is unnecessary.

### Which changed routes are worth restoring?

VSRAQ preserves ordering, while Detecting a Route Flip questions whether a detected change predicts harm. Train a small estimator using the difference between the incoming and displaced experts' outputs projected onto a downstream loss direction. Intervene on expert membership and gate weights separately, holding the expert parameters fixed. Test on unseen checkpoints and prompt families. If the estimator predicts flip frequency but fails to beat random restoration among flipped tokens, it has learned the wrong decision.

### Can synthetic coverage provide a confidence interval for a rare expert?

FEED generates inputs from router boundaries. MoEQuant instead seeks balanced coverage through model-generated sequences. Treat synthetic directions as a prior over the expert's activation covariance, then shrink toward natural samples as they arrive. Derive a coverage diagnostic for directions missed by both sources. Hold expert counts constant across methods and test rare domains deliberately omitted from calibration. A covariance estimate that improves average loss but worsens its upper tail should trigger wider uncertainty rather than automatic precision reduction.

### Is there a budget-independent scale for expert sensitivity?

NatScale changes score contrast without changing rank. Fit a curve of expected loss versus stored bits for each expert using a few measured upgrades, then estimate the common marginal exchange rate across layers. Test whether a curve fitted at three bits predicts reallocations near two bits. Compare with ordinal ranking, fixed layer quotas and an unconstrained global optimizer using the same measured costs. Abrupt reversals near a representation switch would invalidate a smooth sensitivity law.

### Can one shared correction survive several plausible routes?

BitsMoE exposes shared and private factors. [BitMoE](https://openreview.net/forum?id=eTic76nLQW) already fits a routed mixture jointly. Extend the target from one observed route to the set of alternatives reached by small upstream perturbations, fitting a shared correction under a bounded distribution shift. Evaluate on naturally occurring flips after quantizing the prefix. Match the parameter count and compare with fitting the observed route alone. A gain confined to artificial perturbations would indicate an overly broad uncertainty set.

### How much evidence does a low-frequency specialist deserve?

AlphaQ avoids empirical traffic estimates, while MoPEQ contrasts frequency and curvature. Allocate calibration queries sequentially to experts where uncertainty could change a bit decision. Derive a stopping rule from confidence bounds on the next feasible swap, accounting for correlated tokens from one document. Compare with equal expert counts and natural routing at equal calibration tokens. If low-frequency experts remain uncertain but no possible swap changes the objective appreciably, further sampling has little decision value.

### When can pruning and rounding share a loss model?

DartMoQP prices a removed micro-expert alongside positive bit widths. Removing an entire routed expert can also redistribute probability to surviving alternatives. Derive separate terms for the lost function and the induced redistribution, then test whether a single local surrogate orders both structural removal and precision reduction. Evaluate with fixed routing, renormalized gates and full rerouting. If predicted gains depend on the routing convention, the pruning option needs a conditional price in the allocator.

### Can expert precision preserve a tiny task without overprotecting it?

Colla-Q balances expert quality, but a rare task may depend on several individually ordinary experts. Estimate a task-by-expert response matrix from interventions on held-out calibration examples. Optimize a worst-group loss subject to a bound on average degradation and a fixed byte budget. Compare with a minimax expert allocation and random task labels. If protecting groups succeeds only when the labels reveal the evaluation domain, test unsupervised groups formed from activation geometry before claiming robustness.

### Does the gate projection deserve bits when the down projection is coarse?

NatScale jointly evaluates the three projections of a gated expert. Develop a conditional allocation model for the nonlinear product of its gate and up branches followed by the down projection. Separate sign changes in the gate from changes in amplitude, then predict the best projection upgrade after the other two have been rounded. Use exhaustive three-way precision combinations as a reference. If linearized errors fail only on near-zero gates, concentrate the nonlinear model there.

### Can router adaptation conceal a loss of specialization?

GEMQ adapts the router after allocating precision. Test whether recovered accuracy reflects healthier selected experts or a retreat toward a few interchangeable ones. Construct paired prompts requiring the same knowledge in different languages and compare route diversity, expert substitution outcomes and accuracy after adaptation. Replay the original router on the adapted experts to identify the source of recovery. A loss on underrepresented languages despite stable aggregate quality would motivate a constraint on preserving specialist coverage.

### When is the nominal bit budget a misleading fairness criterion?

QMoE and BitsMoE distribute information differently between shared structure and expert-specific weights. Define two matched experiments using equal total representation bits and equal expected precision along active paths. Count shared factors once globally and wherever they affect a selected computation. Test the allocations under deliberate changes in the prompt mixture. If rankings reverse without any parameter changes, a quality comparison must report both the representation budget and which subset of that budget supports the evaluated tasks.
