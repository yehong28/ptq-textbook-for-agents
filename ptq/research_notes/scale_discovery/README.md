# Large-model PTQ beyond the original 200 papers

[Open the 30 records](scale_candidates.csv) · [Original catalog](../../literature_index.csv)

Each addition has a checked result from a model with at least **50 billion total parameters**. Twelve papers reach 100B or more, including four with a 671B model. Nineteen introduce a PTQ method and six evaluate PTQ. Three combine quantization with other compression techniques. Two are model reports with dedicated quantization experiments.

## What to read first

- **When does a better reconstruction metric fail to improve the model?** [ReQuant, Table 6](https://arxiv.org/html/2608.07019v1) reduces UltraChat KL on Qwen3-235B-A22B while perplexity rises from 3.98 to 4.12. [REAL-Q, Table 5](https://arxiv.org/html/2609.00049v2) slightly lowers WikiText-2 perplexity relative to GuidedQuant on Llama 3.1 70B while the ten-task mean falls from 72.52 to 72.13.
- **What scales to 405B?** [LeanQuant, Tables 2–3](https://arxiv.org/html/2407.10032v3) compares two reported 4.25-bit configurations on Llama 3.1 405B Instruct. [ThinQuant, Table 2](https://arxiv.org/html/2609.36120v1) instead studies rotations at W4A4 and reports perplexity on Llama 3.1 405B. Preserve the checkpoint, activation precision and metric when comparing.
- **When does saving memory change latency?** [FineQuant, Table 3](https://arxiv.org/html/2308.09723v1) fits OPT 175B on two GPUs with grouped INT4. FP16 uses eight. Batch-one decoder steps take 43 vs 40 ms and prompt processing takes 121 vs 60 ms. This is a capacity comparison across different device counts.
- **How sensitive is an average to the aggregation rule?** [DQ3_K_M, Table 2](https://arxiv.org/html/2505.02390v2) reports a 0.34% drop relative to the FP8 API on DeepSeek-R1. The weighted scores give 100 × (85.82 − 85.53) / 85.82 ≈ 0.34%. The plain averages give 100 × (83.48 − 83.03) / 83.48 ≈ 0.54%. Label the denominator when reusing the number.

## Checks that affect interpretation

[CCQ, Table 2](https://arxiv.org/html/2507.07145v1) lists three task scores for DeepSeek-V3-0324. An equal-weight mean gives 89.677 for GPTQ and 89.910 for AWQ. The printed means are 90.04 and 89.43, reversing that ordering. The discrepancy exceeds rounding at the displayed precision. Verify task weights and underlying scores before ranking those two baselines.

[QuantLRM, Table 4](https://arxiv.org/html/2602.02581v1) describes its method as best in the caption, but AWQ leads on the displayed four-task mean, 75.60 vs 75.35. QuantLRM leads on GPQA-Diamond. The methods also use different default calibration data.

[DB-LLM, Table 7](https://arxiv.org/html/2402.11960v1) and [CAT-Q, Table 4](https://arxiv.org/html/2606.26650v1) display identical DB-LLM scores on five Llama 2 70B tasks. Each paper has its own contribution. Count those shared baseline numbers once when synthesizing evidence.

## Scope and verification

The search used arXiv metadata and full-text search for discovery. The accepted rows were checked against named tables or passages in versioned primary texts on 2026-12-26 UTC. **Selected primary text** means the listed passages were inspected. Abstract screens alone, projections to larger sizes, papers that only mention a large model as a teacher, and smaller-model methods were excluded. No complete-paper read or independent model run is claimed. The results are a targeted sample.

The numeric field `largest_verified_b` is the largest explicitly checked total size in the row’s chosen evidence. A paper may contain additional experiments. For sparse models the total differs from active parameters per token. For pruning studies the size refers to the starting checkpoint. The 52B record counts the authors’ training experiment, excluding comparison-only BLOOM references. The 70B R1 distill and full 671B R1 are separate checkpoints.

Use `scope` to separate isolated PTQ evidence from hybrid interventions and model reports. The `locator` column identifies the checked table or section. The `source_url` column links to the versioned article and `abstract_url` to its metadata. The byline on the Nemotron report is abbreviated to NVIDIA et al. Figures were used through author discussion where indicated. Reported memory sizes and bit labels retain the source conventions.

All 30 IDs are distinct from the [original 200](../../literature_index.csv). I checked normalized titles across both collections and reviewed close matches. Numeric overlap between baselines can persist even when paper IDs and titles are different.

## Reading index

| Checked scale | Primary text | Scope | Comparison |
|---|---|---|---|
| 671B | [CCQ](https://arxiv.org/html/2507.07145v1) | PTQ method | Convolutional codes, weight only |
| 671B | [Collaborative Compression](https://arxiv.org/html/2509.25689v1) | Hybrid compression | Mixed precision, expert pruning and routing changes |
| 671B | [DQ3_K_M](https://arxiv.org/html/2505.02390v2) | PTQ method | Dynamic 3-bit weights |
| 671B | [When Reasoning Meets Compression](https://arxiv.org/html/2504.02010v3) | PTQ evaluation | Unsloth GGUF, GPTQ, AWQ and GPTAQ |
| 405B | [LeanQuant](https://arxiv.org/html/2407.10032v3) | PTQ method | Loss-aware affine and nonuniform grids |
| 405B | [ThinQuant](https://arxiv.org/html/2609.36120v1) | PTQ method | Learned rotations, W4A4 and W4A4KV4 |
| 235B | [CAT-Q](https://arxiv.org/html/2606.26650v1) | PTQ method | Ternary W1.58A16 |
| 235B | [INT vs FP](https://arxiv.org/html/2510.25602v1) | PTQ evaluation | Direct-cast low-bit formats with and without rotation |
| 235B | [ReQuant](https://arxiv.org/html/2608.07019v1) | PTQ method | W4 fixed-grid refinement after QuaRot |
| 176B | [GLM-130B quantization](https://arxiv.org/html/2210.02414v2) | Model report | Absmax and zero-point INT4 |
| 175B | [FineQuant](https://arxiv.org/html/2308.09723v1) | PTQ method | Weight-only INT4, grouped and per-column |
| 120B | [Nemotron 3 Super PTQ](https://arxiv.org/html/2604.12374v1) | Model report | Mixed NVFP4, FP8 and BF16 after training |
| 72B | [Long-context quantization](https://arxiv.org/html/2505.20276v3) | PTQ evaluation | GPTQ INT8 and INT4, AWQ INT4 |
| 70B | [BRQ](https://arxiv.org/html/2511.04214v1) | PTQ method | Block rotations for MXFP4 |
| 70B | [Budget-aware compression](https://arxiv.org/html/2608.30076v3) | Hybrid compression | AWQ, pruning and PyramidKV |
| 70B | [DB-LLM](https://arxiv.org/html/2402.11960v1) | PTQ method | Dual binarization, W2A16 |
| 70B | [decoupleQ](https://arxiv.org/html/2404.12759v1) | PTQ method | W2A16 uniform |
| 70B | [Llama 3 PTQ study](https://arxiv.org/html/2404.14047v3) | PTQ evaluation | Weight only, G128 |
| 70B | [MicroScopiQ](https://arxiv.org/html/2411.05282v4) | PTQ method | Outlier-aware W2A16 |
| 70B | [Per-channel sensitivity](https://arxiv.org/html/2408.15301v2) | PTQ method | W8 per-channel with selective grouping |
| 70B | [Quantization Hurts Reasoning](https://arxiv.org/html/2504.04823v2) | PTQ evaluation | Weights, activations and cache |
| 70B | [QuantLRM](https://arxiv.org/html/2602.02581v1) | PTQ method | W4A16 with fine-tuning signals |
| 70B | [REAL-Q](https://arxiv.org/html/2609.00049v2) | PTQ method | Per-row W4A16 |
| 70B | [SAGE-PTQ](https://arxiv.org/html/2606.05429v1) | PTQ method | Low-bit lookup and scale compression |
| 66B | [AQAS and SLAC](https://arxiv.org/html/2311.05161v2) | PTQ method | AQAS, dINT4 and OPTQ |
| 66B | [GPTQT](https://arxiv.org/html/2407.02891v1) | PTQ method | Two-stage weight quantization |
| 65B | [M-ANT](https://arxiv.org/html/2502.18755v1) | PTQ method | Adaptive numerical format |
| 65B | [MoFQ](https://arxiv.org/html/2305.12356v1) | PTQ method | W4A16 integer and floating-point mixture |
| 65B | [STBLLM](https://arxiv.org/html/2408.01803v2) | Hybrid compression | Structured sparsity and binary weights |
| 52B | [Quantization at scale](https://arxiv.org/html/2305.19268v1) | PTQ evaluation | Column-wise INT4 weight only |
