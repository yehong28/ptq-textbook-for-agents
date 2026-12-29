# A candidate for improving low-bit MoE benchmark scores

26 December 2026 · [First Claude assignment](first_run.md) · [Estimator and counterexample](moments.py) · [Related expert-swap experiment](../../research_notes/review_synthesis/moe.md)

**Test whether changing the calibration statistics improves the benchmark score under the same quantization constraints.** Experts receive different inputs, yet the least frequently selected ones have very little data. Try a shared estimate, keep the final weight format unchanged and compare against the strongest eligible recipe. A reduction in local error can justify a benchmark run. Only the target score can promote the recipe.

## When to try this

Use this experiment if the benchmark allows MoE weight quantization and a strong baseline still loses useful accuracy. Run simple clipping and damping controls first. If a simpler recipe scores better, keep it. If mixed precision is allowed, test [equal-byte expert swaps](../../research_notes/review_synthesis/moe.md) using the same cached routes. Keep final evaluation examples outside the search loop.

## Why a larger model changes the question

In Qwen3-235B, [22B parameters activate per token](https://huggingface.co/Qwen/Qwen3-235B-A22B). The full BF16 checkpoint is roughly 470 GB. High memory capacity helps keep expert weights, inputs and competing quantizations available for comparison. Effective throughput on the Intel GPUs is unknown. [IST-DASLab already reports a 671B GPTQ conversion](https://github.com/IST-DASLab/MoE-Quant/) on eight H100s. Size alone offers a weak contribution.

At 65,536 nonpadding tokens, the mean number of observations per expert equals tokens × active experts / total experts. Counts for individual experts can differ widely.

| Architecture | Active / total | Mean observations | Gate/up input width | Mean observations / width | FP32 moments per layer, separate → proposed |
|---|---:|---:|---:|---:|---:|
| [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/main/config.json) | 8 / 64 | 8,192 | 2,048 | 4 | 1,024 → 17.5 MiB |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) | 8 / 128 | 4,096 | 2,048 | 2 | 2,048 → 25.1 MiB |
| [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json) | 8 / 128 | 4,096 | 4,096 | 1 | 8,192 → 74.1 MiB |

**Prediction to test before seeing 235B results.** For a fixed token budget, sharing should help more as the number of routed observations per input dimension falls. Halve the 30B calibration data to mimic the average ratio at 235B. Then vary data within each checkpoint. The ratio is a proxy. Token correlation, routing skew, effective rank and training differences can break it. Test whether it predicts improvement better than raw token count alone.

The table counts stored dense statistics for gate/up only. For input width d and E experts, compare 4Ed² bytes with 4[d² + d(E+1) + E(E+1)²] bytes, excluding counts. Streaming one expert at a time also reduces memory. A fully pooled matrix is smaller still. Measure actual peak memory and running time separately, including any per-expert factorization.

## First ten hours of human work

1. **Two hours to verify one layer.** Capture normalized expert inputs, pre-softmax router logits, actual selected expert IDs and mixing weights from one OLMoE layer. Reconstruct the unquantized mixture and check against the recorded output. Time capture, one quantized expert, a complete layer and scoring separately. Compare a CPU reference with one XPU device. If this is Aurora, [the usual PyTorch configuration exposes one tile per device](https://docs.alcf.anl.gov/aurora/data-science/frameworks/pytorch/). Check visible memory before sizing workers.
2. **Three hours to freeze comparisons.** Start with W3, groups of 128, gate/up only. Keep the router, down projections and upstream inputs fixed. Compare ordinary routed GPTQ with tuned damping, all-token pooling, count-based blending, and the router estimator below. Add matched-rank PCA and random features while keeping the same actual routes. Match grids, clipping options and tuning budgets. Use one small layer to verify every arm before running a batch.
3. **Three hours to inspect the evidence.** On four spaced layers, use three paired document draws and nested 16,384 / 65,536 token budgets. Add a 262,144-token routed reference on a subset to test whether more data even helps. Use disjoint documents for tuning and evaluation. Measure the sum of squared errors of the mixed expert output divided by total reference output energy. Report actual traffic-weighted results and rare-expert results separately. Resample paired documents and calibration draws. Experts sharing tokens are correlated.
4. **Two hours to decide.** If more data barely helps and the router estimate also ties simple pooling, stop. A proposed hurdle for expanding to 30B is 10% lower relative mixture error at 65,536 tokens against the strongest tuned cheap control, replicated across draws on two distinct domains. If uncertainty spans the hurdle, allow one prespecified repeat. Stop if the result is still unclear. These are screening choices, not expected gains.

## The estimator and the way it can fail

The gate and up projections see the same input vector x. Let z be the raw router logits with a constant appended. Regress x on z once per layer, writing x = Bz + r. Estimate the second moment for expert e by

    H_e = mean_all(r rᵀ) + B mean_routed_to_e(z zᵀ) Bᵀ

This keeps separate statistics in a much smaller space. It is exact in the population if the residual has zero conditional mean and constant conditional second moment given z, with routing determined by z. Global least-squares orthogonality alone does not guarantee either condition within an expert. Check the residual variance and cross terms by expert. For unseen experts use the global moment.

The essential comparison mixes n_e routed observations with τ observations' worth of the pooled moment. Tune τ separately from damping, including fully pooled and fully local endpoints. Also try a pooled covariance with an expert-specific mean. [EXL3](https://github.com/turboderp-org/exllamav3/blob/master/doc/convert.md) already offers shared and affinity-weighted statistics. [MoEQuant](https://proceedings.mlr.press/v267/chen25aa.html) balances samples and weights by affinity. [FEED](https://arxiv.org/html/2612.29854v1) generates calibration inputs from router geometry. Include these comparisons before making a novelty claim. The distinctive hypothesis concerns **which part of the input distribution needs expert-specific data**.

Run `python -B ptq/research_opportunities/expert_calibration/moments.py` from the workspace root. For recorded NumPy arrays use `model = fit(x, logits, routed)` and `model.matrix(e)`. The CPU reference returns an undamped matrix for a GPTQ solver. It does not perform quantization. Its synthetic checks reproduce an exact case and a failure where the two true residual variances are 1 and 9 but it estimates 5 for both. No checkpoint quality or Intel timing has been measured.

## Five months with a five-hour weekly budget

| Weeks | Decision |
|---|---|
| 1–2 | Reproduce the benchmark baseline and measure how well the cheaper OLMoE screen predicts development scores. Drop unreliable shortcuts. |
| 3–6 | Reproduce on 30B, separate low sample count from domain shift, and test the stronger published baselines. Drop the method if a cheap control explains the effect. |
| 7–11 | Assemble and reload a packed checkpoint, applying the same standard quantization to down projections in every arm. Evaluate held-out next-token loss, divergence from the full model and paired task accuracy. Freeze the estimator and large-model prediction. |
| 12–16 | Time a representative 235B layer and evaluation batch. Estimate the full cost across 94 layers, calibration draws and controls with a 2× scheduling cushion. Only expand if the allocation permits. Test 65,536 tokens against equal-budget controls and a 262,144-token routed baseline, with margins fixed from development results. |
| 17–21 | Reload the winning checkpoint, rerun the benchmark independently, and audit exclusions and costs. Investigate which change explains the gain for a possible paper. |

Give Claude a fixed evaluator and a queue of bounded experiments. Keep the untouched evaluation data outside its working directory. Log the model revision, sampled document IDs, seeds, code revision, timings, bytes, exceptions and AI contributions. Permit one retry for transient failures. Pause on numerical mismatches, repeated failure or a spending cap. Measure the weekly allowance in allocated device-hours after the first benchmark. Reserve one hour for failures, two for scientific review, one for replication and one for the next batch. A five-hour week is plausible only after the basic Intel path works.

**Publication timing.** [ICML 2027](https://icml.cc/Conferences/2027/CallForPapers) closes abstracts January 14 and papers January 22, 2027. A five-month effort from late December runs into late May. Target a later deadline. Keep an AI-use record from day one and check the eventual venue's disclosure rules.
