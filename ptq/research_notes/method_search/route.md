# A viable edit to a released 30B, 80B or 235B MoE

**Keep the code payload and routing logic fixed. Change the existing FP16 singular magnitudes in the down projections.** The current kernel contains exactly this degree of freedom. The main uncertainty is whether exposing the solver to several routed combinations improves independent live-routing scores beyond a simple joint least-squares refit. If it does not, drop that complexity. For a more ambitious alternative consider [re-encoding the shared basis or jointly choosing discrete codes](moe.md).

This note updates the [earlier proposal and small numerical solver](../../research_opportunities/mixture_refit/README.md). No model was loaded. The earlier synthetic allocation-ranking test was slightly negative, and did not test the multi-route objective.

## The release actually permits this intervention

I inspected [commit df4231f57](https://github.com/ntuliuteam/BitsMoE/commit/df4231f5767cb034fb482f5a78ae4a1894ca0d51) of the authors' public code. The following observations are from the Transformers-side code path. Check vLLM separately if used for evaluation.

| Source | Consequence for implementation |
|---|---|
| [base_mlp.py, lines 184–266](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/bitsmoe/models/base_mlp.py#L184-L266) | For down, the packed direction is `down_proj.vh`. Distinguish the group dequantizer `down_proj.vh.scale_buffer` from the separate per-component `down_proj.s_buffer`. The alternative materialized state uses `down_s_buffer`. Both arrays load as FP16. Only change the latter singular magnitudes. |
| [triton_moe.py, lines 11–45](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/bitsmoe/algorithms/triton_moe.py#L11-L45) | Single-bit rows encode signs. Multibit rows use biased codes. Sixteen-bit rows store half values. Respect the slab, bit-plane and 128-column tile layout. A naive integer matrix reshape would give a different model. |
| [triton_moe.py, lines 99–138](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/bitsmoe/algorithms/triton_moe.py#L99-L138) | The down kernel multiplies a row's dot product by its singular value and routing weight, then accumulates into the **logical** direction using the index map. The singular buffer uses the **physical** row index. Group columns for the solver by logical direction, scatter results back by physical row. |
| [base_block.py, lines 94–140](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/bitsmoe/models/base_block.py#L94-L140) and [shared_basis_marlin.py](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/bitsmoe/models/shared_basis_marlin.py#L12-L38) | A common W8 basis acts after summing expert responses. The packed path explicitly requires CUDA. Verify physical-to-logical mapping against a reference layer. Include the basis quantization in the score. |
| [Qwen3 block](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/bitsmoe/models/qwen3moe/bitsmoe_block.py#L34-L53) | Match the FP32 router softmax, top-k selection, model-specific renormalization and casting of mixing weights. For a shared expert or hybrid architecture verify its separate branch. |
| [30B config](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/configs/qwen3moe/eval.yaml) and [80B config](https://github.com/ntuliuteam/BitsMoE/blob/df4231f5767cb034fb482f5a78ae4a1894ca0d51/configs/qwen3next/eval.yaml) | Both examples specify GSM8K alone and differ in chat-template handling. Recreate all seven tasks, shot counts and metric variants before comparing [the table](benchmarks.md). Do not infer an exact reproduction from an unmodified example. |

The [release notes](https://github.com/ntuliuteam/BitsMoE#readme) list inference components and pretrained checkpoints. The full offline encoder was absent at inspection. There is a noncommercial-use notice. Check terms before choosing a release plan. A dense decoded layer is sufficient to test reconstruction. No speed or packed-residency claim follows from that test. Prefer a baseline with a directly available calibration path for the first short project if reference decoding proves expensive.

## What has already been tried

* [BitMoE, without the s, §3.1 Eq. 4 and Appendix A](https://openreview.net/forum?id=eTic76nLQW) directly minimizes aggregate routed output error on quantized-prefix inputs with a deployed route. It adapts shared factors and binary components, including scales. A paper pitched simply as jointly fitting co-active experts would overlap substantially. [SAGE-VQ Eqs. 9–10](https://openreview.net/forum?id=sm22EahEaf) fits routing-weighted output-channel scales per expert. [RTAQ Eq. 13](https://arxiv.org/pdf/2611.37751#page=7) uses one gain per expert. Both belong in the controls.
* [VSRAQ](https://arxiv.org/abs/2606.05688) protects selection structure, including margins. [FEED](https://arxiv.org/abs/2612.29854) synthesizes calibration vectors from router differences to cover starved experts. [What to Measure, Tables 1–2](https://arxiv.org/html/2612.20436) reports that fixed-routing joint distortion alone ranked full distortion with Spearman ≥0.978 across three models for the sampled INT4 configurations. Additive single-expert routing effects were largely canceled. This makes an ordinary fixed-route solve a serious favorite.
* [What to Protect, Table 2](https://arxiv.org/html/2612.13752) found that flips were poor damage indicators in its setting. [A causal OLMoE study, Table 1](https://arxiv.org/html/2608.11212) finds meaningful route-mediated loss from KV perturbations but weak detection. Different interventions can produce different conclusions. A small margin is a reason to sample a second possibility, never a label saying a token is damaged.
* [RouteLens, pp. 1–4](https://www.alphaxiv.org/abs/2612.routelens-moe-quantization-errors.pdf) separates changing weights on the same selected set from changing membership and shows that numerical precision can dominate tiny pair-interaction estimates. Log both effects, test FP32 residual scoring, and evaluate deployment casts independently.
* Two reviews of BitMoE challenge the [active-path budget](https://openreview.net/forum?id=eTic76nLQW&noteId=7J8UfDxoRh) and [router precision and baseline strength](https://openreview.net/forum?id=eTic76nLQW&noteId=vtJGeyZIQo). Treat these as useful objections from an archived discussion, not independently verified numerical results. Holding the format and router fixed removes those ambiguities between the main arms. Report active-path bytes, shared traffic and the full checkpoint for comparisons across formats.

## A specific change beyond one fixed route

Fit the magnitudes to the **expected squared error over alternative routes**, including how differently two routes respond to the same edit. A naive implementation might average the two routes before solving. That loses the exact penalty on partner-specific cancellation.

On a separate set of documents measure how often replacing a high-precision prefix by the low-bit prefix changes the last winner to the first runner-up. Bin by layer and original gap, shrink low-count bins toward that layer's rate, and split by document to avoid fitting a token's own probability. Distinguish unchanged, single exchange and multi-exchange. This models uncertainty across related inputs or prefix builds. For a fixed checkpoint and fixed token the router is deterministic. Frequencies are an augmentation hypothesis. If they fail to predict held-out transitions or most changes are more complex, use empirical route pairs observed from multiple prefix builds, and compare to just the current deployed route.

Let s∈{0,1} denote the winner and alternative route. Use the same student hidden state for both forced memberships. Within each route normalize exactly as at deployment. Evaluate the high-precision experts on that input and membership to supply the matching teacher y_s. An alternative experiment uses a common full-teacher y for both, thereby penalizing route-induced output differences as well. Keep these targets separate. Exclude unchanged shared-expert contributions consistently.

For one token and direction k, let z_s be a sparse row indexed by expert. Its entries are routing weight × decoded down-direction dot product with that expert's quantized gated hidden state. Let a be the existing vector of singular magnitudes across experts. With an orthonormal output basis, y_s below is the teacher projected onto k. Define e_s = z_s a − y_s. The following identity also holds directly for vector residuals.

    (1−p)||e₀||² + p||e₁||²
       = ||(1−p)e₀ + p e₁||² + p(1−p)||e₁ − e₀||²

For the solve stack the mean row and a difference row scaled by √(p(1−p)), with the targets transformed identically. For more routes use their probability-weighted rows directly. Add λ||a−a₀||² and restrict to nonnegative stored components. Absent components stay absent. The two-row expression is algebraically equivalent to weighted data augmentation. Its value is the exact control obtained by deleting the difference row. The identity itself is elementary.

The actual W8 decoded basis B is not guaranteed orthogonal. Score ||B z(a)−y||² at full output width. For a direction k subtract the other directions from y, project the remainder onto B_k divided by ||B_k||², and weight that scalar fit by ||B_k||². Cycle directions with residual updates, cap the number of sweeps and check regularized loss after rounding. With few observations, freeze that expert or shrink strongly to its original value. A numerically stable least-squares solve on CPU is a useful reference.

### Why ample HBM could help

With 16,384 calibration positions and 2,048 possible basis directions, caching one FP32 response per selected or replacement expert needs the following space for one layer, assuming a single exchange and no rank truncation. Counts come from [Table 6](https://arxiv.org/pdf/2606.00079#page=16) and the [30B](https://huggingface.co/zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit/blob/main/config.json) and [80B](https://huggingface.co/zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit/blob/main/config.json) configurations.

| Model | E | k | Dense T × E × 2048 | Union of k+1 |
|---|---:|---:|---:|---:|
| 30B | 128 | 8 | 16 GiB | 1.125 GiB |
| 80B | 512 | 10 | 64 GiB | 1.375 GiB |

Cache raw responses once and multiply by either set of gates. The estimates exclude basis, targets, activations, routing indices and solver temporaries. With uniform routing the 80B cache sees only 320 selections per expert on average. The tail can be much lower. More HBM is useful for **more distinct routed examples** and independent held-out residuals. Process the Hessian or design matrix in direction tiles. Preserve calibration statistics across trials only if upstream inputs and gate/up parameters match.

## Which result would actually change our mind?

1. Reproduce a decoded layer against the official reference for signs, multibit rows, omitted ranks, routing casts and the shared basis. Read, write unchanged, reload. Check numerical variability under repeat execution. If no reference is available, use an ordinary scalar MoE for the algorithm study.
2. On identical inputs compare the unchanged checkpoint, one expert gain, per-component independent fitting and ordinary joint refitting. Then compare real prefix replay alone, extra tokens at the same cost, a constant p, a shuffled p, the averaged route without the difference penalty and the full conditional rule. Preserve the same number of teacher expert evaluations where possible.
3. Select by live routing on new documents. If real prefix replay or constant mixing is as good, discard the conditional model. A tiny training loss change does not justify a full rebuild. If a real difference appears, test 30B Base then 80B Instruct at the exact [released weight-shard bytes](moe.md). Include the strong GEMQ comparator on 30B. Reserve 235B for a frozen rule that already transfers.
4. Verify the only changed serialized tensors are the intended FP16 buffers. Report complete score vectors and paired intervals. If the buffer change fails, the next distinct recovery operator is to refit and repack the W8 shared basis using the aggregate residual, described in [the MoE memo](moe.md).

[Back to the recommendations](README.md)
