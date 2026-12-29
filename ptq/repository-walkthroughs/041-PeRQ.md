# PeRQ | Balancing channel mass before a block Hadamard transform

**Sai Sanjeet, Ian Colbert, Pablo Monteagudo-Lago, Giuseppe Franco, Yaman Umuroglu and Nicholas J. Fraser.** *Pushing the Limits of Block Rotations in Post-Training Quantization*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf)

PeRQ chooses which features share an online rotation. For a row $x$ of a calibration activation matrix, split the $d=nb$ coordinates into $n$ blocks of width $b$. Applying the same normalized Hadamard matrix $R$ to each block gives

$$
\|x(I_n\otimes R)\|_\infty \le \max_j \|x_{B_j}\|_1/\sqrt b .
$$

This is [§3.2, Proposition 3.2, Eq. (2), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=4) after substituting the definition of the local concentration ratio. Even a good transform can leave an outlier if one block receives several large coordinates. MassDiff uses a calibration sample to spread these features over different blocks before rotation and rounding.

**Execution path.** The pinned [Brevitas checkout](https://github.com/Xilinx/brevitas/tree/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925) is `ptq/codebases/git-clones/Xilinx/brevitas/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`. The main example follows [the PeRQ star command](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/README.md#L22-L39). [The README](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/README.md#L72-L75) directs exact paper reproduction to a separate branch. This trace covers commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925` only.

## 1. Choose the pipeline and prepare the calibration streams

**Main body.** [Figure 2, p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=2) and [§4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=5) place the permutation before rotations and rounding. [§5, Figure 7 and implementation details, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=7) distinguish two pipelines. PeRQ star uses full Hadamards at $R_1,R_2$, a block Hadamard at the MLP down projection $\widetilde R_3$ and Qronos. PeRQ dagger learns the full rotations, retains the same block transform and uses nearest rounding.

**Released code.** The [console entry](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/setup.py#L60-L63) dispatches `brevitas_ptq_llm --config llama3-perq_star-int4.yml` to [argument parsing and model quantization](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L842-L846). [The configuration](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/llama3-perq_star-int4.yml#L9-L38) selects Llama-3.2-1B-Instruct, bfloat16, seed 42, W4A4 and test evaluation.

[src/brevitas_examples/papers/perq/llama3-perq_star-int4.yml, L2–L7](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/llama3-perq_star-int4.yml#L2-L7) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```yaml
disable_block_rotation_for_fused: true  # online block rotations; fused full rotations
permute_fn: massdiff
rotation: fused_no_fx  # fuse rotations whenever possible
rotation_block_size: 32
qronos: true
qronos_alpha: 1e-3
```

[Dataset defaults](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_args.py#L65-L99) give 128 examples of 2048 tokens from WikiText2 and a [calibration batch size of one](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_args.py#L587-L591). [The loader](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L292-L325) keeps calibration, evaluation and the optional rotation-training stream separate. [The sampler](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/data.py#L161-L201) draws random offsets in concatenated training text and uses contiguous windows on the test split.

**Comparison.** The 128-sequence setting in §5 is the error-correction budget. [Appendix B, p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=14) separately specifies one sequence for MassDiff and 800 for training the optional full rotations. Each stream has a distinct use below.

## 2. Find the input where a permutation can replace an expensive rotation

**Main body.** [§4, Definition 4.1, Remark 4.2 and Figure 6, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) identify a useful asymmetry. Applying one permutation to the outputs of both MLP branches commutes through Swish and elementwise multiplication. A general rotation does not commute through Swish. Consequently the permutation can be folded into the two input projections and the down projection while the intervening Hadamard runs online.

**Released code.** [The driver](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L417-L418) selects `fused_rotation_no_fx`. Despite the name, [a temporary graph](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L121-L165) comes from Dynamo export. The routine merges normalization parameters, prepares RMSNorm replacements and delays the rotation rewrites. [Entering the permutation context](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L366-L381) uses the proposed rotation regions to find candidate sinks.

[src/brevitas/graph/permute.py, L358–L364](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L358-L364) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        permute_regions = []
        for region in regions:
            # Optionally disable permutations for fused rotations by skipping those regions
            if self.disable_for_fused_rotations and (len(region.srcs) > 0):
                continue
            permute_regions.append(region)
        return permute_regions
```

[The option passed at the call site](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L167-L174) disables permutation of regions already having rotation sources. [The remaining regions](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L221-L269) must contain more than one complete block and have width divisible by 32. The graph walk goes upstream again, this time allowing [permutation-equivariant operations including multiplication](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L164-L174), and discards unsupported traversals.

**Comparison.** A sink with no source for a *rotation* may have multiple valid sources for a *permutation*. This distinction locates the MLP pattern in Figure 6. The implementation selects regions structurally, so matching another architecture would require checking its exported graph.

## 3. Measure the full-precision inputs before changing the weights

**Main body.** [§4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=5) fits the ordering once on the full-precision model. Algorithm 1 treats each token as an activation vector.

**Released code.** [Hooks on the sink modules](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L207-L219) record their inputs during the single instrumented forward. The earlier Dynamo export creates the graph and does not supply a second batch to the statistic.

[src/brevitas_examples/llm/main.py, L177–L182](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L177-L182) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
            fx_model = rpm.model
            # Run calibration on fx_model to collect activation statistics
            with torch.no_grad():
                fx_model(**next(iter(calibration_loader)))
            # Get rewriters from the context manager
            rewriters = rpm.rewriters
```

[src/brevitas/graph/permute.py, L201–L205](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L201-L205) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        inp = inp.reshape(-1, inp.shape[-1])  # [batch_size * seq_len, dim]
        if name not in self.float_act_map:
            self.float_act_map[name] = []
            self.float_act_dev[name] = inp.device
        self.float_act_map[name].append(inp.detach().cpu())
```

**Comparison.** The first batch contributes one sequence by default. Flattening combines batch and token dimensions while retaining each coordinate as a column. [Region assembly](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L277-L284) concatenates equal-shaped observations along the sample axis and returns without permuting if shapes disagree. This is a data-dependent fit prior to weight quantization, with no per-token refit at inference.

## 4. Build a balanced permutation

**Main body.** [§4, Algorithm 1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) ranks coordinates by their mean absolute magnitude. It assigns each next coordinate to an eligible block minimizing the average mass after insertion. A block is removed when it reaches capacity.

**Released code.** [The implementation](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L122-L147) returns the identity for a single block. For multiple blocks it initializes each block with one of the largest features.

[src/brevitas/graph/permute.py, L129–L135](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L129-L135) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
    scores = torch.abs(x).mean(dim=0)
    _, indexes = torch.sort(scores, descending=True)
    num_blocks = x.shape[-1] // block_size
    # initialize the block norms and indexes
    block_norm = torch.stack([torch.abs(x[:, i]) for i in indexes[:num_blocks]], dim=1)
    block_idxs = [[i] for i in indexes[:num_blocks]]
    for i in indexes[num_blocks:]:
```

[src/brevitas/graph/permute.py, L137–L147](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L137-L147) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        norms_after_adding = block_norm + torch.abs(x[:, i]).unsqueeze(1)
        norms_after_adding = torch.mean(norms_after_adding, dim=0)
        min_block = torch.argmin(norms_after_adding)
        # update the block norm and indexes
        block_norm[:, min_block] += torch.abs(x[:, i])
        block_idxs[min_block].append(i)
        # mark block as full
        if (len(block_idxs[min_block]) == block_size):
            block_norm[:, min_block] = float('inf')
    indexes = torch.tensor(block_idxs).flatten()
    return indexes
```

**Comparison.** For each token, `block_norm` stores one sum of absolute values per block. For a fixed incoming coordinate, its mean magnitude adds the same quantity to every eligible score. Thus the greedy decision picks a least-loaded block by average mass. Seeding the first $n$ coordinates together implements the empty-block preference for strictly positive scores. Zero-valued ties can yield another valid ordering. Setting the selected column to infinity excludes a full block. This targets the paper's upper bound through a greedy proxy. The procedure neither computes a global optimum over all partitions nor minimizes a measured quantization error at every assignment.


## 5. Fold the index order into both sides, then apply the rotation rewrites

**Main body.** [Remark 4.2, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) rewrites $\Phi(xW_1)W_2$ as $\Phi(xW_1P)P^\top W_2$ using the paper's row-vector convention.

**Released code.** [Leaving the context](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L378-L381) applies the permutation before removing the hooks. Every participating layer uses the same order.

[src/brevitas/graph/permute.py, L283–L289](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/permute.py#L283-L289) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        list_of_act_val = torch.cat(list_of_act_val, dim=0).to(device)
        new_indexes = permute_fn(list_of_act_val, block_size=block_size)

        for src in region.srcs.values():
            src.permute(new_indexes)
        for sink in region.sinks.values():
            sink.permute(new_indexes)
```

[Source wrappers](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L723-L747) index the output axis and any corresponding bias. [Sink wrappers](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L777-L791) index the input axis. For a PyTorch linear weight stored as $[\text{out},\text{in}]$, this selects gate and up rows and down columns. The multiplication therefore pairs the same channels after reordering.

[src/brevitas_examples/llm/main.py, L191–L197](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L191-L197) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        remove_hooks(fx_model)
        # Remap before offloading: offloaded (meta) weights cannot be matched by storage
        rewriters = fix_rewriter(rewriters, model, 'weight')
        model = offload_model(model)
        model = apply_rewriters(model, rewriters, delay_rewriters=False)

    remove_hooks(model)
```

**Comparison.** The delayed graph transformations are retargeted to the original model after the permutation. The surrounding weights encode the order. An extra index lookup on each generated token would repeat a change already made offline.

## 6. Keep a full rotation where fusion is possible and a block transform elsewhere

**Main body.** [§5, Figure 7, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=7) keeps $R_1$ and $R_2$ full-width in their respective regions. The down projection needs an online transform because the nonlinearity prevents merging it backward.

**Released code.** [The rotation planner](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1621-L1639) treats regions without sources as requiring an explicit module.

[src/brevitas/graph/equalize.py, L1590–L1600](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1590-L1600) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
    if not insert_rotation_module and disable_block_rotation_for_fused:
        apply_block_rotation = False

    if apply_block_rotation:
        # Check block_rotation is compatible with the current shape
        if (hidden_dim // rotation_block_size > 1) and (hidden_dim % rotation_block_size == 0):
            hidden_dim = rotation_block_size
        else:
            logging.info(
                f"Block rotation shape is not compatible with hidden_dim={hidden_dim}."
                " Falling back to full-vector rotation.")
```

[The star path](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1649-L1672) selects the Hadamard implementation. [Source and sink rewrites](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1687-L1743) modify the corresponding weight axes and add `RotatedModule` for a source-free sink. [Weight transformation](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/utils/parametrization_utils.py#L48-L74) reshapes to the chosen width, rotates, and restores the original shape. [The fallback transform](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/hadamard.py#L107-L128) uses butterfly sums and differences followed by division by $\sqrt b$ on a block. [The fast path](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/hadamard.py#L144-L156) supplies the same normalization.

**Comparison.** With the same orthogonal change on activation rows and stored weight rows, $(xR)(WR)^\top=xW^\top$ before quantization. A width that cannot support multiple complete blocks triggers full-vector sizing and disqualifies the permutation. Unsupported Hadamard dimensions can also cause the planner to skip a region. The model-specific pattern in Figure 7 depends on the graph and dimension checks.

## 7. Set the weight and activation grids

**Main body.** [§5, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=7) separates the transformed graph from the rounding algorithm. [Appendix B, Eq. (4), p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=13) specifies symmetric per-channel weights with MSE-selected scales and asymmetric dynamic per-token activations for the integer setting.

**Released code.** [The star configuration](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/llama3-perq_star-int4.yml#L21-L38) sets the widths and granularities. The [remaining input defaults](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_args.py#L186-L217) select integer, statistics-based, asymmetric input quantization. [The driver](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L482-L512) passes these choices to [the weight map](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/common/generative/quantize.py#L104-L110) and [dynamic activation map](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/common/generative/quantize.py#L197-L208). The generic classes have eight-bit names but the recipe [overrides input width](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/common/generative/quantize.py#L382-L398) and [weight width](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/common/generative/quantize.py#L423-L428).

[src/brevitas_examples/common/generative/quantize.py, L515–L521](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/common/generative/quantize.py#L515-L521) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        if input_quant_granularity == 'per_row':
            linear_input_quant = linear_input_quant.let(
                **{
                    'dynamic_scaling_broadcastable_fn': lambda x,
                                                        shape: x.view(*shape[:-1], 1),
                    'permute_dims': None,
                    'stats_reduce_dim': 1})
```

**Comparison.** The broadcast shape keeps a scale for each token row. The same 32 features sharing a rotation do not necessarily share a quantization scale. [The layer map](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L523-L551) with [the first/last-layer switch off](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_args.py#L320-L326) omits embedding quantization and blacklists the language-model head in the non-FX model.

## 8. PeRQ star corrects inherited activation error before rounding

**Main body.** [§5, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=7) chooses Qronos. [Appendix B, p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=14) specifies descending diagonal order and damping $\lambda=10^{-3}\sigma_1$ for the covariance of already transformed and quantized inputs.

**Released code.** [The dispatch](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L719-L733) takes the YAML value $10^{-3}$ over [the generic $10^{-6}$ default](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_args.py#L330-L332). [The wrapper](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/gpxq.py#L373-L402) selects a Qronos implementation and [uses paired passes block by block](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/gpxq.py#L309-L330). The [callback](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/gpxq.py#L69-L84) runs the quantized pass first and a pass with quantization disabled second.

[src/brevitas_examples/llm/llm_quant/gpxq.py, L198–L202](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/gpxq.py#L198-L202) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
                if reset_float_cache_every is not None and (index +
                                                            1) % reset_float_cache_every == 0:
                    float_cached_args = deepcopy(quant_cached_args)
                    float_cached_kwargs = deepcopy(quant_cached_kwargs)
                    continue
```

The helper sets `reset_float_cache_every=1`. After each block [the quantized outputs](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/gpxq.py#L184-L202) seed both caches for the next block. The floating reference therefore shares preceding blocks' quantized outputs. It can detect mismatch introduced within the current block.

With token columns $X$ for the floating pass and $Z$ for the quantized pass, [the update hook](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L58-L91) accumulates $H=ZZ^\top/N$ and $G=XZ^\top/N$. It saves normalized $Z$ until the corresponding $X$ arrives.

[src/brevitas/graph/qronos.py, L140–L146](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L140-L146) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
            for group_index in range(self.groups):
                # Estimate the maximum eigenvalue with power iteration.
                damp[group_index] = self.alpha * power_iteration(self.H[group_index], 30)
                self.iH[group_index, diag, diag] += damp[group_index]
                self.iH[group_index] = torch.linalg.cholesky(self.iH[group_index])
                self.iH[group_index] = torch.cholesky_inverse(self.iH[group_index])
                self.G[group_index, diag, diag] += damp[group_index]
```

[src/brevitas/graph/qronos.py, L159–L162](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L159-L162) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
        for group_index in range(self.groups):
            weight[group_index].copy_((
                weight_orig[group_index].to(self.dtype).matmul(self.G[group_index]).matmul(
                    self.iH[group_index])).to(dtype))
```

[The ordering helper](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/gpxq.py#L283-L290) sorts $\operatorname{diag}(H)$ descending. [The ordered inverse](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L166-L197) gets an upper Cholesky factor $U$. For each chosen column, [the quantizer](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L207-L229) calculates the rounded column and sends residuals to later columns.

[src/brevitas/graph/qronos.py, L215–L223](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L215-L223) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
                    q = q_groups[group_index].to(self.dtype)  # [OC/groups]
                    w = weight[group_index, :, perm[i1 + i]].to(self.dtype)  # [OC/groups]
                    d = h_inv_block[group_index, i, i]  # [1]
                    error = (w - q) / d  # [OC/groups]
                    error_block[group_index, :, i] = error
                    # Update the remaining weights in the block.
                    weight[group_index, :, perm[i1 + i:i2]] -= (
                        error.unsqueeze(1).matmul(h_inv_block[group_index, i,
                                                              i:].unsqueeze(0))).to(dtype)
```

**Comparison.** Power iteration estimates the largest eigenvalue of the positive semidefinite covariance. The implementation adds damping to both matrices, initializes the working weights at $W_{\rm orig}(G+\lambda I)(H+\lambda I)^{-1}$, then distributes $(w_i-q_i)/U_{ii}$ within and across column blocks. This temporary order serves error correction and is separate from the MassDiff order encoded into weights. [Failed inverse computation](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/qronos.py#L147-L153) warns and ends the update for that layer.


## 9. PeRQ dagger trains the full rotations instead

**Main body.** [§5, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=7) pairs learned rotations with nearest rounding. [Appendix B, p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=14) explains that weight and activation quantizers participate during training and describes 100 epochs of Cayley SGD.

**Released code.** The [dagger configuration](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/llama3-perq_dag-int4.yml#L2-L19) keeps the 32-wide transform and MassDiff. [The parser](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/common/parse_utils.py#L76-L103) forwards additional YAML entries to the trainer, while [validation](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_args.py#L627-L634) translates the deprecated `optimize_rotations` switch to `fine_tune`.

[src/brevitas_examples/papers/perq/llama3-perq_dag-int4.yml, L7–L15](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/llama3-perq_dag-int4.yml#L7-L15) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```yaml
optimize_rotations: true
rotation_dtype: float32
nsamples_rot_calibration: 800
learning_rate: 1.5
weight_decay: 0.0
lr_scheduler_type: cosine
max_steps: 100
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
```

[The planner](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L2162-L2182) defers fusion of the full rotations. [Their initial random Hadamard matrices](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1652-L1659) become [trainable parameters](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1684-L1701). [Training](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/rotation_optimization.py#L161-L210) initially freezes model parameters and [selects only the rotation matrices](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/llm_quant/rotation_optimization.py#L44-L59) for the Stiefel optimizer.

[src/brevitas/optim/cailey_sgd.py, L171–L178](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/optim/cailey_sgd.py#L171-L178) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
                    W_hat = MX - 0.5 * XXMX
                    W = W_hat - W_hat.t()
                    t = 1. / (matrix_norm_one(W) + epsilon)
                    alpha = min(t, lr)

                    p_new = cayley_loop(unity.t(), W, V, alpha, iters)
                    param.copy_(p_new)  # update shadow weights
                    p.data.copy_(p_new.view(p.size()).to(p.data.dtype))  # update param.data
```

[After training](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L630-L652), [fusion](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/graph/equalize.py#L1797-L1809) keeps the transformed parameter values. [The dagger recipe](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/papers/perq/llama3-perq_dag-int4.yml#L21-L50) enables no Qronos or GPTQ pass. The quantizers are already present during optimization.

**Comparison.** The YAML specifies 100 optimizer **steps**. At one example per microbatch, eight microbatches per update and a single device, that budget corresponds to 800 example presentations, approximately one pass over the stated 800 samples. The pinned recipe does not specify the appendix's 100 epochs.

## 10. Execute the remaining online operation and delimit the artifact

**Main body.** [§4, Figure 6, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/sanjeet26a/sanjeet26a.pdf#page=6) eliminates runtime permutation overhead. The block Hadamard remains on the down-projection input.

**Released code.** [The runtime wrapper](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/nn/equalized_layer.py#L91-L116) reshapes to blocks, calls a CUDA transform when available or the generic Hadamard otherwise, and restores the incoming shape.

[src/brevitas/nn/equalized_layer.py, L118–L122](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas/nn/equalized_layer.py#L118-L122) · commit `8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925`

```python
    def forward(self, inp, **kwargs):
        inp = self.rotation_forward(inp)
        o = self.layer(inp, **kwargs)

        return o
```

[Quantized evaluation](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L749-L767) removes original weight copies and evaluates in inference mode. [LightEval, checkpoint writing and export](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L804-L828) are separate options. With a supplied checkpoint name the writer serializes a state dictionary. [Reload](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L681-L687) expects an already constructed model, and [the Qronos condition](https://github.com/Xilinx/brevitas/blob/8efc4b1305c5fdc1c1d0fee88b90e95e88b8f925/src/brevitas_examples/llm/main.py#L719-L725) avoids applying error correction again.

**Scope.** The two recipes describe Brevitas quantization and evaluation. A packed INT4 matrix kernel, a successful checkpoint round trip and reproduction of the separate paper branch remain unverified. This is a static source comparison.
