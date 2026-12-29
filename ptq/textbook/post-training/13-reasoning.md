# Quantization of reasoning models

## Core

- [Quantization Hurts Reasoning? (2025)](https://arxiv.org/abs/2504.04823) — A cross-family study separates weight, activation and KV-cache precision across mathematics, science and programming. It establishes the importance of model origin and task difficulty, with aggregate accuracy leaving the failure mechanism unresolved.

- [Quantization Meets Reasoning (2025)](https://arxiv.org/abs/2505.11574) — Step-aligned diagnosis distinguishes conceptual, procedural and execution failures and targets early errors with curated recovery examples. A first visible mistake can still be downstream of an earlier internal perturbation. · [Paper only](../../repository-walkthroughs/core/2505.11574.md)

- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (2026)](https://arxiv.org/abs/2606.00206) — The study identifies traces that contain a correct answer before the model changes course and tests penalties on reconsideration markers. This separates finding a solution from committing to it. · [Related code comparison](../../repository-walkthroughs/core/2606.00206.md)

## Methods

### Where a solution changes course

- [When Reasoning Meets Compression (2025)](https://arxiv.org/abs/2504.02010) — Attribution patching and comparisons among pruning, distillation and quantization probe the role of specific components in reasoning. Replacing a component's activation is a stronger intervention than preserving a few weights.

- [QuantLRM (2026)](https://arxiv.org/abs/2602.02581) — The channel importance signal uses changes between base and reasoning-tuned weights, protecting both ends of the update distribution. It requires access to a suitable ancestor checkpoint.

- [Extreme Low-Bit Inference in Reasoning Models (2026)](https://arxiv.org/abs/2606.02011) — Separating path-finding and commitment failures motivates a high-precision outline and a loop rescue policy. These interventions supply additional information or change generation, so they also serve as diagnostic upper bounds for a fixed low-bit model.

- [Quantization Inflates Reasoning (2026)](https://arxiv.org/abs/2606.25519) — Measuring reasoning length alongside correctness exposes behavior hidden by a final score. Pooled means still mix changes on jointly solved items, new failures and trajectories censored by a token cap.

### Learning from histories and decisions

- [RECAP (2026)](https://arxiv.org/abs/2610.15259) — Dynamic-prefix calibration rebuilds historical keys and values with the current quantizer and supervises shorter active blocks. A read-sensitive objective goes beyond matching cache entries in isolation. Teacher histories may still miss prefixes visited after an early student error.

- [OnPTQ (2026)](https://arxiv.org/abs/2609.36828) — In multimodal models, short counterfactual branches estimate the consequences of eroded token margins on student trajectories. Applying this logic to long text reasoning requires validating whether a short rollout predicts eventual correctness.

- [FisherQuant (2026)](https://arxiv.org/abs/2612.33476) — Competing short responses to each prompt define a centered trajectory sensitivity for choosing low-bit scales. This avoids long labeled target-domain traces, while depending on whether short solutions expose the important forks in harder problems.

### Stopping, reflection and expert allocation

- [RATIO (2026)](https://arxiv.org/abs/2609.39801) — Model-specific identification of overthinking tokens and individual logit penalties replace a generic marker list. The intervention changes decoding, so a successful rescue can coexist with an unchanged quantized checkpoint.

- [RTAQ (2026)](https://arxiv.org/abs/2611.37751) — Termination-aware allocation protects routed experts associated with closing the reasoning span while assigning the remaining precision under a budget. Delimiter specialization and general completion quality must be distinguished.

- [ConciseQuant (2026)](https://arxiv.org/abs/2612.24291) — A one-sided penalty targets excess reflection relative to the teacher on matched prefixes. The method changes learned rotations and reconstruction targets offline. A useful correction must preserve legitimate self-revision.

### What changes if some learning is allowed?

- [The Impact of Quantization on Large Reasoning Model Reinforcement Learning (2025)](https://arxiv.org/abs/2511.15694) — Comparisons among post-training conversion, low-bit adapters and quantization-aware reinforcement learning reveal that training through rounding can impair learning in the tested setting. Initialization and reward density remain plausible moderators.

- [What Makes Low-Bit Quantization-Aware Training Work for Reasoning LLMs? (2026)](https://arxiv.org/abs/2601.14888) — A broader study identifies distillation and a viable PTQ initialization as important ingredients for learned recovery. Comparisons should separate the initial quantizer from later supervised and reward-driven updates.

- [LAQuant (2026)](https://arxiv.org/abs/2605.08755) — A layer-wise weight-only training loss looks one layer ahead to protect the next residual stream. Reasoning-domain calibration is part of the recipe, requiring matched contexts to attribute gains to lookahead.

- [ReQAT (2026)](https://arxiv.org/abs/2606.15682) — Repeated reasoning traces, selective entropy minimization and calibrated cache transformations address four-bit errors at confident symbolic decisions. This gives a counterpoint to approaches centered on ambiguous choices or stopping.

- [Train Where the Quantized Model Goes (2026)](https://arxiv.org/abs/2609.26708) — On-policy distillation queries a frozen teacher on the low-bit student's own prefixes. This tackles exposure bias directly, but extra generated data and teacher supervision can explain part of the recovery.

### Calibrating on the model’s own reasoning

- [Attend to Your Own Thoughts (2026)](https://arxiv.org/abs/2608.01078) — ScaleQ-1.58 uses teacher-generated reasoning and final answers as calibration context for ternary quantization. It supplies a strong trace-aware comparator for methods that prioritize a particular step or decision.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p13)

[R-KV](../../../output/main-conference.html#paper-Q423) · [ArborKV](../../../output/main-conference.html#paper-Q157) · [Chain-of-thought expressivity](../../../output/main-conference.html#paper-Q152) · [Choosing reasoning heads](../../../output/main-conference.html#paper-Q167) · [ForesightKV](../../../output/main-conference.html#paper-Q166) · [Semantic density](../../../output/main-conference.html#paper-Q200)

### Manuscript studies

#### I.13.1 · R-KV: Redundancy-aware KV Cache Compression for Reasoning Models

**NeurIPS 2025 · #423** · Zefan Cai, Wen Xiao, Hanshi Sun, cheng Luo, Yikai Zhang, Ke Wan, Yucheng Li, Yeyang Zhou, Li-Wen Chang, Jiuxiang Gu, Zhen Dong, Animashree Anandkumar, Abedelkadir Asi, Junjie Hu

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/57e0358aed314784cad14a26e1eba642-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=1) · [pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=4) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=7) · [p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=9)

R-KV limits the attention cache while a language model generates a long reasoning trace. It scores earlier entries by their relevance and by how much information they share with other entries. It retains a subset of the trace and uses that subset when computing attention for the next token.

For each head the method uses attention weights to estimate which earlier positions contribute to current predictions. It also compares the key vectors for those positions. A candidate can receive substantial attention and still be close to another candidate in key space. The selection rule combines the two measurements before allocating the available places in that head. An entry removed from the cache takes its corresponding value with it.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=7)

The authors time two serving conditions. First they generate one sequence at a time. Then they increase the batch size separately for each method until they reach the GPU’s capacity. At 16K context length they limit R-KV to 1,024 entries.

Table 1’s generation-length comparison includes 8K and 16K settings. At 16K the fixed 1,024-entry configuration saves 93.75% of the nominal cache. The single-sequence rows generate 16,286 tokens each. For the maximum batches the authors record the combined number of tokens generated by all sequences and divide by elapsed decoding time.

##### Reported results  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=9)

At 16K, batch-one throughput on Llama 3 8B goes from 69.41 tokens/s with the full cache to 80.95 with R-KV. At the respective maximum batches, the full cache serves 30 sequences at 347.03 tokens/s and R-KV serves 402 at 3,188.82 tokens/s.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/57e0358aed314784cad14a26e1eba642-Paper-Conference.pdf#page=1)

> “a novel method specifically targeting redundant tokens in reasoning models”

##### Our interpretation of the idea

We read the large maximum-throughput difference chiefly as an opportunity to serve more concurrent users. The batch-one comparison is closer to what someone waiting for an isolated answer would experience. Even that comparison leaves open how compression changes the number of tokens needed to reach a correct answer. We would measure time per solved problem as well.

#### I.13.2 · ArborKV: Structure-Aware KV Cache Management for Scaling Tree-based LLM Reasoning

**ICML 2026 · #157** · Yeqiu Chen, Ziyan Liu, Zhenxin Huang, Runquan Gui, Hong Wang, Lei Liu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chen26cd.html) · [OpenReview](https://openreview.net/forum?id=WIk0aJfcbK)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=1) · [pp. 5–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=5)

Tree search keeps several candidate solutions alive at once. A token on the current path may be shared by many descendants, while an inactive branch can go unused until the search backtracks. ArborKV estimates the usefulness of individual entries, allocates cache space according to the tree and restores discarded material when a branch is revisited.

Each token block receives a retention fraction that depends on its importance and its distance from the current search path. This fraction decays with distance and receives a further discount for off-path branches. The controller converts it to an integer quota, with a minimum that always accommodates a protected suffix of recent tokens. A short block may remain intact.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=1) · [pp. 6–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=6)

All cache policies use the same search controller and verifier. The memory sweep uses branching factor three, depth six, 64 expansions and 128 tokens per node. It covers arithmetic, competition mathematics and Game of 24.

The two instruction models are Llama 3.1 8B and Qwen2.5 7B. Sampling uses temperature 0.7 and top-p 0.9 across policies. The authors reset GPU memory statistics before each episode and track both peak allocation and the number of evicted blocks restored to the active path during search.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=1) · [pp. 6–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=6)

At a quarter cache budget, Llama 3.1 8B with ArborKV retained 64.8% MATH500 accuracy vs 79.8% with all KV and 60.2% with H2O. Peak memory fell from 23.5 to 5.9 GiB (Table 1).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26cd/chen26cd.pdf#page=1)

> “inactive subtrees have low short-term reuse probability yet must remain recoverable for backtracking”

##### Our interpretation of the idea

A branch can receive no attention for several steps solely because another candidate is being explored. Ranking tokens by recent use could therefore discard information that becomes valuable as soon as the search returns. The remaining gap to an unrestricted cache could be investigated by measuring errors separately on branch revisits and first visits at each depth.

#### I.13.3 · The Expressive Power of Low Precision Softmax Transformers with (Summarized) Chain-of-Thought

**ICML 2026 · #152** · Moritz Brösamle, Stephan Eckstein

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf) · [Proceedings](https://proceedings.mlr.press/v306/brosamle26a.html) · [OpenReview](https://openreview.net/forum?id=OehZzGGY7Z)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=7)

The paper analyzes what a transformer can compute when its stored activations and attention weights are rounded. Its theoretical constructions allow network depth and width to grow with context length. The authors use Sudoku to examine whether a network can learn a related long computation from examples. A depth-first solver provides individual decisions and backtracking steps that the network is trained to reproduce.

The solver picks the cell with the fewest remaining choices and breaks ties in lexicographic order, producing a deterministic sequence for each puzzle. In the segmented version, a summary records the solver state between stretches of 512 ordinary tokens. The authors first vary depth on this version to select a model size, then train the same architecture to emit uninterrupted traces.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=7)

The Sudoku experiment measures performance on traces of increasing length. After a six-layer model fails on the longest inputs, the authors repeat training with eight layers and separately repeat the six-layer experiment with FP32 activations under the same protocol.

Training uses sudoku-extreme puzzles and 20 billion nonpadding tokens per standard run. The models have width 512 and eight attention heads. For each limit from 1,024 to 16,384 tokens in powers of two, the training examples fit within that limit. Evaluation uses deterministic generation and checks the final grid against the correct solution.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=7)

Depth-six transformers trained to imitate Sudoku search still failed at context length 16,384 after replacing mixed BF16 activations with FP32. Increasing depth to eight at the original precision did extend the usable context (§5.3).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/brosamle26a/brosamle26a.pdf#page=8)

> “scaling the model size cleanly extends the CoT context length while scaling activation precision does not”

##### Our interpretation of the idea

If the model had trouble distinguishing distant positions because it lacked numerical precision, widening the activation format might have restored accuracy. The benefit from added depth suggests that learning the relevant operations also matters. Extra layers increase both the available computation and parameter count, so the experiment leaves open whether a wider six-layer network could also succeed.

#### I.13.4 · Which Heads Matter for Reasoning? RL-Guided KV Cache Compression

**ICML 2026 · #167** · Wenjie Du, Li Jiang, Keda Tao, Xue Liu, Huan Wang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf) · [Proceedings](https://proceedings.mlr.press/v306/du26e.html) · [OpenReview](https://openreview.net/forum?id=fBRIgbTvId)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=5)

Each attention head reads from a history of earlier tokens. RLKV trains adapters with rewards based on generated solutions to identify the heads whose access to that history affects reasoning. It keeps the full sequence for selected heads and restricts the others to a cache of constant size as the sequence grows.

To generate training problems the authors retain examples the original model solves correctly, then sample 3,000 using solution length to organize a curriculum. A penalty on the sum of absolute adapter weights favors sparsity. The training rule changes its coefficient according to the reward signal so that the relative penalty changes as the model succeeds or fails on sampled solutions.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=6)

The authors cap training rollouts at 8K tokens and test generalization on the 64K-input subset of LongReason, with 70K tokens available for the input and generated response together. They first measure accuracy with full attention. They exclude Qwen 2.5 7B R1 from the comparison after it scores only 0.5% in that setting.

For Llama 3.1 8B R1 and Qwen3 4B Thinking, Table 2 compares R-KV, DuoAttention, KVZip and RLKV at sparsities of 0.2, 0.4, 0.6 and 0.8. Each run has an absolute accuracy and a change from the same model’s full-attention score. H2O runs out of memory, so the authors cannot report its accuracy.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=1) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=6) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=17)

Llama 3.1 8B R1 scored 49.25 with full attention on LongReason at 70K context. R-KV scored zero at every tested sparsity from 0.2 to 0.8. RLKV achieved 52.5 at 0.4 but only 15.0 at 0.8 (Table 2). H2O ran out of memory.

##### From the paper  ·  [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/du26e/du26e.pdf#page=6)

> “RLKV's adapters are trained with rollouts capped at 8K tokens and evaluated at 70K context length.”

##### Our interpretation of the idea

A head that looks dispensable over a short solution may be essential for revisiting a premise tens of thousands of tokens later. Moderate sparsity can spare such heads even when the allocation is imperfect. The steep loss at the largest sparsity leaves two possibilities worth distinguishing, failure to identify the right heads and too little remaining capacity even for those heads.

#### I.13.5 · ForesightKV: Optimizing KV Cache Eviction for Reasoning Models by Learning Long-Term Contribution

**ICML 2026 · #166** · Zican Dong, Peiyu Liu, Junyi Li, Zhipeng Chen, Han Peng, Shuo Wang, Xin Zhao

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf) · [Proceedings](https://proceedings.mlr.press/v306/dong26h.html) · [OpenReview](https://openreview.net/forum?id=znV8JHv8b8)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=5) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=17)

When an attention cache fills, the model has to evict an entry before it knows which entries later tokens will need. ForesightKV first records complete solutions so that the authors can look ahead at future attention. Their Golden Eviction procedure labels which entries to remove at each step. A learned policy uses these pairwise rankings and further training rewards to make decisions during generation.

The original model produces a matrix of attention weights for each head over the complete trace. The procedure groups future query positions by the eviction interval and averages attention within each group and across query heads sharing cached entries. An entry’s score is its highest average in any remaining interval. At each eviction the algorithm keeps enough high-scoring entries to leave space for one new interval.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=5) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=17)

The authors vary how often an online policy and this retrospective procedure remove cached entries. A separate training experiment computes the reward using all tokens or just the half or four fifths with lowest entropy.

Table 2 crosses cache sizes of 1,024 and 2,048 tokens with eviction intervals of 128 and 256 tokens. Each loss is divided by the corresponding original model loss. The reward threshold experiment fixes the smaller budget, changes the fraction of tokens contributing to training rewards and scores completed AIME solutions.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=5) · [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=17)

Qwen3-4B with a 1,024-token budget and H2O had loss ratios to the full cache of 1.2730 when evicting every 256 tokens and 1.4106 every 128. Golden Eviction gave ratios of 1.0711 and 1.0715 respectively (Table 2). AIME 2024 also favored training rewards on the lowest-entropy 80% of tokens (54.5) over all (52.5) or half (51.0, Table 10).

##### From the paper  ·  [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/dong26h/dong26h.pdf#page=17)

> “using only the lowest-entropy 50% tokens performs worse because too few tokens contribute to the reward”

##### Our interpretation of the idea

More frequent eviction creates additional opportunities for a locally plausible decision to remove a state needed later. The retrospective procedure changes little with frequency, suggesting that predicting future use contributes to the penalty. Selecting reward tokens poses a related tradeoff. Discarding uncertain tokens can reduce noise while leaving too little evidence to distinguish useful policies.

#### I.13.6 · Semantic Integrity Matters: Benchmarking and Preserving High-Density Reasoning in KV Cache Compression

**ICML 2026 · #200** · Xiang Liu, Zhenheng Tang, Hong Chen, Peijie Dong, Zeyu Li, Xiuze Zhou, Bo Li, Xuming Hu, Xiaowen Chu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf) · [Proceedings](https://proceedings.mlr.press/v306/liu26dz.html) · [OpenReview](https://openreview.net/forum?id=1fGD4sKs8j)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=5) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=7) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=20) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=22) · [p. 27](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=27)

The KVFundaBench study examines how discarding cached tokens affects different uses of a long prompt. Some tasks ask for a particular item mentioned earlier, while others rely on complete demonstrations of how to solve a problem. The authors separate retention during prompt processing from retention of the new steps generated as a solution unfolds.

The proposed ShotKV policy assigns one score to each worked demonstration during prompt processing. For a particular layer it sums attention over the heads and all positions belonging to the demonstration, then divides by its token count. Selection preserves complete examples. The authors also implement a version that performs the same prompt selection and omits dynamic compression during generation.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=5) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=7) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=20) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=22) · [p. 27](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=27)

The authors compare token eviction policies on the same Llama checkpoint at several retained fractions of the attention cache. Alongside LongBench they use many worked examples in an arithmetic prompt of about 4K tokens.

The matched comparison in Table 11 evaluates ChunkKV and H2O relative to full-history scores of 41.46 for LongBench and 79.45 for many-shot GSM8K. The differences are in absolute score points. Tables 12 and 13 separately compare ShotKV with its prompt-only version on long-generation and many-shot GSM8K.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=5) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=20) · [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=22) · [p. 27](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=27)

Table 11 matches Llama 3.1 8B Instruct and cache budget across tests. At 10% retention, ChunkKV lost 0.95 LongBench points but 13.79 on many-shot GSM8K. H2O lost 4.40 and 34.42 respectively. At 30% retention ChunkKV gained 0.13 and lost 1.82.

##### From the paper  ·  [p. 22](https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26dz/liu26dz.pdf#page=22)

> “LongBench-style retrieval remains comparatively stable, while many-shot GSM8K degrades sharply at 10%”

##### Our interpretation of the idea

A single preserved fact can suffice for a lookup even when neighboring tokens disappear. A worked example can lose its usefulness if an intermediate operation vanishes while the question and answer survive. The benchmark difference is consistent with that failure mode. Matching prompt length and selectively removing either whole examples or isolated steps would test it more directly.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A four-bit winner needs five times as many reasoning tokens as its rival at three bits

On Qwen3-4B-Thinking-2507, [EMNLP 2026, Tables 1–2](https://aclanthology.org/2026.emnlp-main.2059.pdf#page=4) reports that AWQ beats GPTQ on a six-task reasoning mean at four bits, 73.2 to 71.6. At three bits AWQ trails 45.7 to 67.1, even though general-task scores are 60.3 and 61.0. On the same 100 MBPP problems, three-bit AWQ averages 49,609 reasoning tokens and scores 41%, against 9,704 tokens and 88% for GPTQ.

**Test.** Use the same prompts, stopping rule and generation budget for every format. Count completions and correct answers per million generated tokens. These greedy-decoding results on limited subsets warrant a full run before generalizing.

### Is a second, more precise model worth keeping ready?

[RetryPrec: Precision as a Retry-Time Resource under an External Verifier](https://openreview.net/pdf?id=ICN47EWhiX)

Suppose a coding assistant can run its own unit tests. Most of the easy functions pass on the first try, so a fast four-bit model can take care of those. Now a function has failed twice. Would you spend the remaining time sampling the same model again, or give the original sixteen-bit weights one chance to get it right?

Even if every attempt starts from an empty conversation, the failures tell the service something. Imagine a collection of tasks where the four-bit model has a 90% chance of solving some and a 10% chance of solving others. After two independent tries, only one in a hundred of the easy tasks is still open, compared with 81 in a hundred of the hard ones. The model has learned nothing from its mistakes. The mix of problems waiting for another attempt has changed dramatically.

The crucial question is which problems the original model also finds hard. If both copies reliably fail on the same functions, the extra precision might buy very little. The authors measured the chance of success per second on the problems still open. For Qwen2.5-32B on code, four-bit GPTQ began ahead of BF16, 0.1176 against 0.0765. After two four-bit failures, both rates had fallen, but BF16 now led 0.0328 to 0.0295. On this group of problems the extra chance of success could justify a slower attempt.

RetryPrec uses a separate set of calibration problems to choose how many tries to give each copy. It runs the cheap attempts first and stops as soon as the verifier accepts a solution. The calculation assumes independent restarts and a verifier that accepts only correct answers. A coding agent that reads a stack trace and repairs its previous program would have a different chance of success on the next attempt.

The main comparison crossed three Qwen2.5 sizes, 7B, 32B and 72B, with four task families. For each setting the authors estimated success probabilities from 64 attempts per precision on each of 240 evaluation problems. They used those estimates to compare the schedules under the same deadline. On average, allowing a switch gained **2.83 percentage points** over spending the whole time on four-bit attempts.

> “once the memory needed to keep both copies loaded is counted as a cost, **the method chooses low precision throughout**”
>
> [Reviewer GURd · Official review](https://openreview.net/forum?id=ICN47EWhiX&noteId=e7B7WNeICT) · On charging for both models

**What does the server reserve while the first attempt runs?**

**Primary benchmark** · Serving efficiency · Maximize the fraction solved under the same time limit. Across twelve settings, switching reached 78.78%, versus 75.95% for repeating the low-precision model.

**Secondary checks** · Count both memory and time. The study also compares the policy with several other retry schedules on code, math, reasoning and agent tasks.

**Model and memory** · Qwen2.5-32B on code. The GPTQ four-bit checkpoint occupies 19.1 GB. Its BF16 counterpart occupies 67.4 GB. Keeping both ready takes 86.5 GB. The table gives each policy 1,617.6 GB-seconds.

In the 32B coding example, one four-bit attempt takes 4.37 seconds, a BF16 attempt takes 7.15 seconds and the switch adds 0.094 seconds. Five cheap attempts fit inside the original 24-second deadline. Switching is quick because both sets of weights are already in memory. Even a function that passes its first test has had the larger model standing by.

The paper asks what happens if the service pays for every gigabyte it reserves each second. Take the cost of keeping the 67.4 GB model available for 24 seconds, or 1,617.6 GB-seconds. A four-bit attempt now costs about 83.5 GB-seconds. The service can afford nineteen. With both models ready, two cheap attempts and one expensive attempt use about 1,382 GB-seconds. One more cheap attempt would put that schedule over budget.

| Attempts allowed | Resident memory | Problems solved ↑ |
| --- | ---: | ---: |
| 19 four-bit attempts | 19.1 GB | 86.78% |
| 2 four-bit, then 1 BF16 | 86.5 GB | 69.97% |

The nineteen-attempt schedule can take **83 seconds** if every attempt fails. A user who needs the answer in 24 seconds could never choose it. The two experiments describe different services. One promises a response by a deadline. The other lets a small job run longer in exchange for leaving room on the device for other work.

With both copies charged for the entire run, the original schedule search chose four-bit attempts alone in all twelve settings. The authors then considered loading the larger model only when needed or sending retries to a separate pool of servers. In their revised Table 37, switching regained a lead of 0.44 to 0.54 percentage points under the memory charge. The failures still identify a group worth sending to the better model. Whether that group is large enough to justify keeping a copy idle depends on who else can use it.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=ICN47EWhiX) · [Appendix B.7 and Table 22](https://openreview.net/pdf?id=ICN47EWhiX) · [Memory accounting](https://openreview.net/forum?id=ICN47EWhiX&noteId=uQDOKvVePA)

## Future work

### Can rounding preserve the decision to continue and later stop?

RTAQ identifies termination experts and ConciseQuant suppresses excess reflection. Instead of increasing closing-token preference everywhere, preserve its change between two points on one identical history. Score candidate weight edits by how well they preserve both that change and the absolute margins. Compare with fitting the same endpoints separately and with random pairings matched for elapsed length. Test genuine continuation, useful revision and truncated attempts. A shorter trace with more premature closures would be a failed correction.

### Which wrong intermediate steps actually change the answer?

Quantization Meets Reasoning targets the first visibly incorrect step. Some models recover unaided, while an earlier plausible step may close off the correct path. Estimate the effect of replacing each disputed step using several valid alternatives and repeated continuations. Compare with an intervention of equal length and fluency that preserves the original error. A method based on causal importance should improve free generation more than a first-error curriculum at equal examples, especially on problems admitting multiple solution paths.

### Can short trajectories predict rare long-chain failures?

FisherQuant infers weight importance from variation across short responses. Construct paired tasks sharing a mathematical operation but requiring progressively more uses of it. Measure whether the subspace of sensitive directions converges as sampled trace length grows. Compare equal calibration tokens split between many short responses and a few complete solutions. If sensitivity learned on short responses preserves early decisions but misses final commitments, combine it with a separate late-stage statistic and test on unseen compositions.

### What history must the calibration pass preserve?

RECAP reconstructs earlier caches, while Attend to Your Own Thoughts supplies realistic content. Vary the content and numerical fidelity of historical context independently. Pair valid alternative derivations leading to the same intermediate claim, then exchange their prefix representations only where position and token identity permit. Compare losses under clean and compressed histories. If matching the logical state suffices across different explanations, calibration can target reasoning dependencies more selectively than retaining every preceding token.

### Does the teacher know how to recover from a student error?

On-policy distillation places the teacher on student prefixes. OnPTQ adds branch consequences. A confident teacher may still continue a contradiction introduced by the student. Build a dataset of prefixes with a known last reversible step, using symbolic checks where available. Compare teacher imitation with supervision that explicitly retracts the error and with simply restarting from a clean prefix. Measure independent student recoveries on new problems. Improvement confined to familiar error phrases would indicate superficial repair.

### How can useful reconsideration survive a penalty on reflection?

RATIO and ConciseQuant intervene when the model appears to reconsider. Evaluate the same marker after a correct intermediate conclusion and after an incorrect one. Estimate the conditional effect of suppressing it using paired continuations and an independent verifier. Fit a context-dependent correction only where suppression increases final correctness. Compare with a marker penalty tuned to the same mean length and with paraphrased markers. A response to spelling alone would undermine the intended behavioral interpretation.

### Is nontermination a missing expert or an accumulated loss of evidence?

RTAQ points to experts active near the closing delimiter. RECAP suggests the history being read may already be corrupted. Cross restoration of termination-related experts with restoration of historical keys and values on the same stalled prefixes. Include randomly chosen experts matched for frequency and parameter count. Measure whether the intervention changes the hazard of closing after a valid solution. If clean history eliminates the effect of expert restoration, the expert may be responding to upstream damage.

### Can we protect a solution family instead of one token sequence?

OnPTQ prioritizes particular token decisions, yet many sequences can express the same proof. Use executable intermediate claims or equivalence checks to cluster branches into solution families. Fit quantization scales to preserve probability mass across families while allowing vocabulary-level probabilities to move within them. Compare with ordinary token divergence, teacher traces and equally sized random clusters. If the objective improves verified answer diversity without reducing single-attempt correctness, it captures information a single reference trajectory discards.

### What can be learned from a model that reached the answer but never emitted it?

Extreme Low-Bit Inference distinguishes commitment from path finding. An intermediate string equal to the correct answer might be an unendorsed candidate. At randomly sampled boundaries, branch into forced answer extraction, ordinary continuation and a request for verification. Measure agreement across independent continuations and sensitivity to inserting plausible distractor numbers. If apparent commitment failures disappear under this stricter test, intermediate string matching is an unreliable target for designing a quantizer.

### Which failures survive after removing the generation cap?

Quantization Inflates Reasoning reports longer traces. A fixed cap hides the outcome a stalled model would eventually reach, and raising it only for interesting failures biases the estimate. Randomly extend a prespecified sample of unfinished attempts at each cap. Estimate separate cumulative probabilities of correct commitment, incorrect commitment and remaining unfinished. Compare teacher and student at the same horizons. If the curves converge, delayed completion and permanent loss of capability call for different interventions.

### Can the benefit of quantization-aware training be predicted before training?

LAQuant and studies of reasoning QAT suggest that recovery depends on what the initial PTQ model still knows. Measure the overlap between feasible grid edits and the loss-reducing directions from a short teacher-supervised run. Use that overlap to predict when refitting scales alone will suffice and when the master weights must change. Match teacher examples and validation effort. Test checkpoints with similar starting accuracy but different error profiles. Prediction beyond starting accuracy would justify using the diagnostic.
