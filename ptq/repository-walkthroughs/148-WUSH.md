# WUSH | Which second moment controls each step?

**Jiale Chen, Vage Egiazarian, Roberto L. Castro, Torsten Hoefler and Dan Alistarh.** *WUSH: Near-Optimal Adaptive Transforms for LLM Quantization*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf) · [Pinned source](https://github.com/IST-DASLab/WUSH/tree/0b69f66cb88aae673d63ae8b5fd96ac751c5a957)

WUSH fits a separate change of basis for every input group. In the GPTQ version, the weight second moment changes with the corrections from previous groups. The activation statistic used to construct the transform stays tied to the original group, while the statistic used for rounding reflects which groups have already been processed. The implementation carries both through the same call.

**Source boundary.** The checkout is `ptq/codebases/git-clones/IST-DASLab/WUSH/HEAD` at commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`. This trace follows the README's Llama-3.2-3B-Instruct MXFP4 command through calibration, error propagation, packed inference and Transformers reload.

## 1. Resolve the experiment and the objective

**Main body.** Section 3, Eqs. (1)–(4) ([p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=2)) minimizes mean squared output error after quantizing both operands. Partitioning the input dimension gives an exact sum of block products. Replacing the squared norm of the sum of block errors by the sum of their squared norms is an approximation that drops cross terms. The construction aligns each transform with one quantization group.

[README.md, L92–L96](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/README.md#L92-L96) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```bash
python -m main \
    --model_name_or_path=meta-llama/Llama-3.2-3B-Instruct \
    --format=mxfp4 \
    --eval_openllm=1 \
    --save_path=quantized_models/Llama-3.2-3B-Instruct-mxfp4-gptq-wush
```

The command inherits GPTQ, WUSH, damping ratio 0.01, automatic model dtype, CPU offloading and seed zero ([src/main.py, L62–L86](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L62-L86), [src/main.py, L95–L141](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L95-L141)). The driver disables model caching and gradients, builds calibration inputs and calls the quantizer with `force_rtn=not args.gptq` ([src/main.py, L246–L275](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L246-L275), [src/main.py, L289–L310](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L289-L310)). The layer call explicitly requests the joint weight and activation route, `WA` ([src/quantize_model.py, L24–L35](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L24-L35)).

Section 6.1 ([p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=8)) uses 32 FineWeb-Edu examples for the Qwen3-8B layerwise comparison. The end-to-end README command instead requests 1,024 sequences of 2,048 tokens ([src/main.py, L143–L160](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L143-L160)). The loader streams the FineWeb-Edu sample-10BT training split, shuffles with a 1,000-example buffer and takes a random contiguous window from each eligible long document ([src/common_utils.py, L9–L13](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/common_utils.py#L9-L13), [src/data_utils.py, L121–L143](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/data_utils.py#L121-L143)). This command also targets a different model from the Llama-3.1-8B-Instruct table in Section 6.2 ([p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=9)).

## 2. Capture seven projections, then propagate the replaced decoder block

A pre-hook interrupts the first decoder block and records its arguments for each sample ([src/quantize_model.py, L152–L182](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L152-L182)). A potential source of ambiguity is the list of fused projections.

[src/quantize_model.py, L198–L206](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L198-L206) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        use_fused_layers: bool = False
        layer_sequences: list[list[str]] = [
            ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'],
            ['self_attn.o_proj'],
            ['mlp.gate_proj', 'mlp.up_proj'],
            ['mlp.down_proj'],
        ]  # for vllm (fused)
        if not use_fused_layers:
            layer_sequences: list[list[str]] = [[v] for v in itertools.chain.from_iterable(layer_sequences)]  # for non-vllm
```

Flattening this list leaves seven independent fits. Even Q, K and V, which receive the same hidden states, have separate weight moments and can receive different transforms. Hooks run on **all seven** during a pass through the current unreplaced decoder block ([src/quantize_model.py, L188–L195](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L188-L195), [src/quantize_model.py, L210–L220](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L210-L220)).

[src/quantize_model.py, L72–L77](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L72-L77) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    def update(self, inp: torch.Tensor) -> None:
        inp = inp.flatten(end_dim=-2).contiguous()
        if self.hessian is None:
            self.hessian = torch.zeros(inp.size(-1), inp.size(-1), dtype=torch.float32, device=inp.device)
        accumulate_hessian(mat_hessian=self.hessian, mat_input=inp)  # X^T X
        self.num_samples += inp.size(0)
```

The accumulator works on token rows. Its ordinary path invokes the Triton kernel ([src/triton_kernels/accumulate_hessian.py, L122–L158](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/triton_kernels/accumulate_hessian.py#L122-L158)). Dividing by the accumulated row count at [src/quantize_model.py, L230–L240](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L230-L240) gives the input second moment `H = XᵀX/n` in row-sample notation. The code collects all seven statistics before replacing any projection in that decoder block.

The apparent search over configurations at [src/quantize_model.py, L223–L229](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L223-L229) is a product of two singleton lists. After installation the code reruns the complete decoder block, computes a normalized squared output difference and retains the outputs of the selected configuration ([src/quantize_model.py, L249–L285](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L249-L285)). With the example flags there is one candidate. Its outputs become the next block's inputs, as described on [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=4).

[src/quantize_model.py, L289–L295](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L289-L295) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        for inp_args, inp_kwargs, out in zip(input_args, input_kwargs, best_outputs):
            if len(inp_args) > 0:
                inp_args[0].data = out
            elif 'hidden_states' in inp_kwargs:
                inp_kwargs['hidden_states'] = out
            else:
                raise ValueError('Unsupported block input format.')
```

## 3. Separate the transform statistic from the rounding statistic

**Main body.** Algorithm 2 ([p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=3)) factors the inverse of the damped activation moment once. Denote its lower Cholesky factor by `L`. For group `i`, WUSH uses the original diagonal block `Hᵢᵢ`. The GPTQ rounding subproblem uses `(LᵢᵢLᵢᵢᵀ)⁻¹`, which includes the effect of eliminating earlier groups.

The dispatcher chooses GPTQ for both the outer group loop and the inner coordinate loop. Its `WA` setting selects the full-space activation moment for the transform ([src/quantize_layer.py, L375–L410](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L375-L410)). The outer loop adds 1% of the mean diagonal to the full Gram diagonal, inverts, factors and takes the current slice of its mutable weights ([src/compute_gram.py, L116–L132](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/compute_gram.py#L116-L132), [src/quantize_layer.py, L224–L235](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L224-L235)).

[src/quantize_layer.py, L236–L240](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L236-L240) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        result: dict = inner_fn(
            x=x_block,  # (..., d_out, d)
            hessian_sub_space=hessian_dampened[..., i1:i2, i1:i2] if force_rtn_outer else l[..., i1:i2, i1:i2].cholesky_inverse(upper=False),  # (..., d, d), (l_ii @ l_ii.t()).inverse() = effective blockwise Hessian after eliminating the preceding blocks
            hessian_full_space=hessian[..., i1:i2, i1:i2],  # (..., d, d)
        )
```

[src/quantize_layer.py, L87–L90](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L87-L90) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    transform: torch.Tensor = get_transform_fn(
        gram_weight=dampen_gram(gram=get_gram(x, dtype=None) / d_out, ratio=dampen_ratio, inplace=True),  # (..., d, d)
        gram_activation=dampen_gram(gram=hessian_full_space, ratio=dampen_ratio, inplace=False) if use_full_space_hessian else hessian_sub_space,  # (..., d, d)
    )[..., None, :, :]  # (..., 1, d, d)
```

The local weight second moment divides the current row-layout weight block's Gram matrix by the number of outputs ([src/compute_gram.py, L6–L23](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/compute_gram.py#L6-L23)). Both local moments receive their own trace-scaled damping. This is distinct from the full-matrix damping used to construct `L`. Subsequent WUSH fits see updated weights because this call occurs inside the outer loop. The optional RTN branch groups all columns up front and processes the groups in parallel ([src/quantize_layer.py, L193–L210](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L193-L210)).

## 4. Recover the paper's SVD from the code's eigendecomposition

**Main body.** Equations (5)–(8) and Algorithm 1 ([p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=3)) take lower Cholesky factors `A` and `B` of the damped weight and activation moments. Write `AᵀB = U S Vᵀ`. With normalized Hadamard matrix `P`, the activation transform is `T = P S^(−1/2) Uᵀ Aᵀ`.

[src/block_transform.py, L198–L204](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L198-L204) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    cholesky_weight: torch.Tensor = torch.linalg.cholesky_ex(gram_weight, upper=False, check_errors=True).L  # (..., d, d), lower triangular, cholesky_weight @ cholesky_weight.t() = gram_weight
    gram: torch.Tensor = torch.einsum(
        '...ai,...ab,...bj->...ij',
        cholesky_weight,  # (..., d, d)
        gram_activation,  # (..., d, d)
        cholesky_weight,  # (..., d, d)
    )  # (..., d, d), cholesky_weight.t() @ gram_activation @ cholesky_weight
```

[src/block_transform.py, L207–L207](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L207-L207) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    eigenvalues, eigenvectors = torch.linalg.eigh(gram, UPLO='L')  # (..., d) ascending, (..., d, d)
```

The matrix passed to `eigh` is `Aᵀ(BBᵀ)A = U S² Uᵀ`. Thus the eigenvalues are squared singular values. Raising them to `−1/4` supplies exactly the factor `S^(−1/2)`. This avoids explicitly constructing the activation Cholesky factor and the right singular vectors.

[src/block_transform.py, L224–L231](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L224-L231) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    transform: torch.Tensor = torch.einsum(
        '...,...is,...s,...ks,...jk->...ij',
        scaling,  # (...)
        hadamard,  # (d, d)
        eigenvalues ** -.25,  # (..., d)
        eigenvectors,  # (..., d, d)
        cholesky_weight,  # (..., d, d)
    )  # (..., d, d), scaling * hadamard @ (eigenvalues ** -.25).diag() @ eigenvectors.t() @ cholesky_weight.t()
```

The selected `balanced` convention sets the extra scalar to one, and the code explicitly selects the normalized SciPy Hadamard construction ([src/quantize_layer.py, L154–L162](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L154-L162), [src/block_transform.py, L3–L10](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L3-L10), [src/block_transform.py, L209–L222](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L209-L222)). This is the same algebraic construction up to the choice of eigenvector order, signs and bases within repeated eigenspaces. Different numerical decompositions need not yield identical rounded codes. The transform is rounded to the source weight dtype and cast back for computation ([src/quantize_layer.py, L347–L355](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L347-L355), [src/block_transform.py, L233–L235](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L233-L235)). The displayed path checks finiteness but has no separate positive floor on the eigenvalues before the negative power.

Theorem 4.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=5)) and the multiplicative, zero-mean noise model in Eq. (18) ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=6)) concern an expected loss under assumptions. They do not certify that deterministic FP4 rounding with GPTQ minimizes end-to-end perplexity. The integer analysis in Section 4.3 is outside the two released low-bit formats ([README.md, L105–L106](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/README.md#L105-L106)).

## 5. Quantize in the new basis and propagate in the old one

In the paper, `W` and `X` have features down rows. In the source, a group of weights is an `[out,32]` matrix `R` and an activation slice is a row `x`. The pair in Eq. (8) becomes `R T⁻¹` for weights and `x Tᵀ` for activations. Before rounding, `(x Tᵀ)(R T⁻¹)ᵀ = x Rᵀ`. The right solve with `left=False` implements that weight operation ([src/block_transform.py, L37–L61](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L37-L61)). The inner metric is transformed by congruence, `T (LᵢᵢLᵢᵢᵀ)⁻¹ Tᵀ` ([src/quantize_layer.py, L91–L112](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L91-L112), [src/block_transform.py, L81–L94](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/block_transform.py#L81-L94)).

[src/quantize_layer.py, L351–L355](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L351-L355) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        case 'MXFP4':
            block_size: int = 32
            scale_scale: float = 4.
            global_scale: float = 1. / 3.
            scale_dtype: torch.dtype = torch.float8_e8m0fnu
```

The FP4 helper takes each group's absolute maximum `m`. On this MXFP4 branch it converts `m / (4 × 1/3)` to a representable E8M0 scale and uses that stored scale times 1/3 as the effective step ([src/quantize_fp4.py, L99–L114](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_fp4.py#L99-L114)). The codebook has magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6. The nearest-value choice uses ties to even, preserves zero sign and packs the even-indexed code in the low nibble ([src/quantize_fp4.py, L20–L46](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_fp4.py#L20-L46), [src/quantize_layer.py, L364–L373](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L364-L373)). The scale divisor and the largest codebook magnitude differ.

[src/quantize_layer.py, L35–L43](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L35-L43) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    l /= l.diagonal(offset=0, dim1=-2, dim2=-1)[..., None, :].clone()  # (..., d, d)
    result: dict = quant_fn(x, existing_scale=None)  # group scales are computed once from the initial block and frozen during error propagation (standard GPTQ group behavior)
    x = x.clone()  # (..., d_out, d)
    for i1 in range(d):
        i2: int = i1 + 1
        result: dict = quant_fn(x, existing_scale=result['scale_quant'])
        error: torch.Tensor = (x if force_rtn_inner else result['fake_quant'])[..., :, i1:i2] - x[..., :, i1:i2]  # (..., d_out, 1)
        x[..., :, i1:] += error * l[..., i1:, i1:i2].transpose(-2, -1)  # (..., d_out, d - i1)
    result['coefficient'] = result['fake_quant']  # (..., d_out, d)
```

The inner GPTQ factor comes from the inverse transformed metric ([src/quantize_layer.py, L29–L34](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L29-L34)). The initial group scale stays fixed as the algorithm rounds one coordinate at a time. Error here means decoded value **minus** current value. Adding that error times a column of the normalized factor writes the chosen value at the current coordinate and adjusts later ones.

For propagation between groups the decoded transformed weight is multiplied on the right by `T`, giving `coefficient` in the original coordinates ([src/quantize_layer.py, L113–L121](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L113-L121)). The packed transformed codes are kept separately.

[src/quantize_layer.py, L241–L249](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L241-L249) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        error: torch.Tensor = (x_block if force_rtn_outer else result['coefficient']) - x_block  # (..., d_out, d)
        ll: torch.Tensor = torch.linalg.solve_triangular(
            l[..., i1:i2, i1:i2],  # (..., d, d)
            l[..., i1:, i1:i2],  # (..., d_in - i1, d)
            upper=False,
            left=False,
            unitriangular=False,
        )  # (..., d_in - i1, d)
        x[..., :, i1:] += error @ ll.transpose(-2, -1)  # (..., d_out, d_in - i1)
```

The triangular solve computes `L[j,i] L[i,i]⁻¹` for the remaining block rows. The transpose in the update accounts for the source's weight layout. This is the inter-group correction in Algorithm 2. Applying the correction directly to the transformed codes would mix coordinate systems.

## 6. Follow a new token into packed inference

The collation step joins codes and scales along input groups and stacks the associated transforms ([src/quantize_layer.py, L293–L312](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_layer.py#L293-L312)). The model wrapper passes packed E2M1 weights, group scales, the transform and scalar factors to a bias-free `QuantLinear` ([src/quantize_model.py, L36–L49](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quantize_model.py#L36-L49)). Its buffers store packed bytes and FP8 scales. The activation global scale defaults to a copy of the weight global scale ([src/quant_module.py, L109–L129](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L109-L129)). For MXFP4, the nominal storage per output weight is four code bits plus `8/32` scale bits. A separate 16-bit transform for each group adds `16×32/out_features` bits per weight when stored in that dtype, before scalar and serialization overhead. This is the overhead term discussed on [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=4).

[src/quant_module.py, L257–L261](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L257-L261) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
    def _run(self, quant_backend: str, matmul_backend: str, x: torch.Tensor) -> torch.Tensor:
        x2d: torch.Tensor = x.reshape(-1, self.in_features)  # (..., in) -> (M, in)
        a_packed, a_scale = getattr(self, f'_quantize_{quant_backend}')(x2d)
        y: torch.Tensor = getattr(self, f'_matmul_{matmul_backend}')(a_packed, a_scale, x.dtype)  # weight operand + scales read from self
        return y.reshape(*x.shape[:-1], self.out_features)  # (M, out) -> (..., out); bias is intentionally NOT applied
```

Equation (9) ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=4)) quantizes the transformed incoming activations dynamically. The wrapper resolves quantization and matrix multiplication independently. The default order is CUDA, Triton, then PyTorch subject to eligibility checks ([src/quant_module.py, L263–L295](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L263-L295)). The PyTorch route transforms, packs, dequantizes both operands and multiplies dense matrices ([src/quant_module.py, L182–L188](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L182-L188), [src/quant_module.py, L230–L235](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L230-L235)). Triton fuses transform, group scaling and packing ([src/quant_module.py, L190–L194](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L190-L194), [src/triton_kernels/fused.py, L72–L92](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/triton_kernels/fused.py#L72-L92), [src/triton_kernels/fused.py, L120–L132](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/triton_kernels/fused.py#L120-L132)).

**CUDA layout.** Section 5 ([p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26z/chen26z.pdf#page=7)) describes moving the layout conversion offline. The qualifying BF16 QuTLASS path constructs a contiguous transposed argument inside the activation quantization call.

[src/quant_module.py, L206–L208](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L206-L208) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        if self.scale_quant.dtype == torch.float8_e8m0fnu:  # mxfp4
            if self.transform is not None and self.transform.dim() == 3:  # per-block -> WushMx (B = (G, C*G), = w[c].T per block)
                packed, scale = fusedQuantizeWushMx(x_bf16, self.transform.to(dtype=torch.bfloat16).reshape(-1, g).transpose(-2, -1).contiguous())
```

For `C` groups the stored tensor has shape `[C,32,32]`. Reshaping and transposing here presents `[32,C×32]` to the custom operator. The eager path therefore includes a layout operation at inference. The code flows through [cuda_kernels/qutlass/ops.py, L92–L94](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/cuda_kernels/qutlass/ops.py#L92-L94), [cuda_kernels/qutlass/__init__.py, L181–L193](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/cuda_kernels/qutlass/__init__.py#L181-L193) and [cuda_kernels/qutlass/csrc/bindings.cpp, L328–L350](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/cuda_kernels/qutlass/csrc/bindings.cpp#L328-L350). The CUTLASS host launcher fixes the reduction width at 32 and selects a 128×32×32 tile ([cuda_kernels/qutlass/csrc/fused_quantize_wush_mx.cu, L117–L134](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/cuda_kernels/qutlass/csrc/fused_quantize_wush_mx.cu#L117-L134)). The later CUDA product uses blocked scales and the product of the two global scalars ([src/quant_module.py, L241–L252](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L241-L252)). Kernel eligibility and realized throughput require runtime evidence.

## 7. Inspect what reload needs

[src/main.py, L313–L316](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L313-L316) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        if args.save_path:
            model.config.quantization_config = WushQuantConfig()
            model.save_pretrained(args.save_path, max_shard_size=args.max_shard_size)
            tokenizer.save_pretrained(args.save_path)
```

Loading a saved path skips quantization ([src/main.py, L258–L265](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L258-L265), [src/main.py, L289–L299](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L289-L299)). Importing the registration module connects the `wush` configuration to its custom loader ([src/main.py, L27–L31](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L27-L31), [src/quant_hf.py, L32–L38](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_hf.py#L32-L38), [src/quant_hf.py, L66–L79](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_hf.py#L66-L79)). The loader infers which linear modules to replace and whether the stored scales are E8M0 or E4M3.

[src/quant_hf.py, L80–L91](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_hf.py#L80-L91) · commit `0b69f66cb88aae673d63ae8b5fd96ac751c5a957`

```python
        suffix: str = '.e2m1'
        quant_scale_dtypes: dict[str, torch.dtype] = {}
        for path in checkpoint_files or ():
            with safe_open(path, framework='pt') as f:
                for key in f.keys():
                    if key.endswith(suffix):
                        prefix: str = key[:-len(suffix)]
                        st_dtype: str = f.get_slice(f'{prefix}.scale_quant').get_dtype()
                        if st_dtype not in safetensors_fp8_to_torch:
                            raise ValueError(f"{prefix}.scale_quant has unsupported fp8 dtype {st_dtype!r}; expected one of {sorted(safetensors_fp8_to_torch)}")
                        quant_scale_dtypes[prefix] = safetensors_fp8_to_torch[st_dtype]
        replace_with_quant_linear(module=model, quant_scale_dtypes=quant_scale_dtypes)
```

For each packed key it reads the associated scale from the **same open safetensors file**. This assumes those tensors remain together across sharding. A split between them would leave that lookup unresolved. Matching modules receive placeholders, with buffer shape and dtype accommodation in the state-dict loader ([src/quant_hf.py, L47–L63](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_hf.py#L47-L63), [src/quant_module.py, L148–L160](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L148-L160)). The constructor can infer group size from the packed width and scale count ([src/quant_module.py, L132–L146](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/quant_module.py#L132-L146)).

The default perplexity path tokenizes WikiText-2 test text, takes complete windows, shifts labels within each window and exponentiates token-weighted cross-entropy ([src/main.py, L323–L327](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L323-L327), [src/data_utils.py, L9–L21](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/data_utils.py#L9-L21), [src/evaluate_perplexity.py, L17–L35](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/evaluate_perplexity.py#L17-L35)). The README also enables a separate task harness, including Llama chat-template evaluation and HumanEval code execution ([src/main.py, L348–L385](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L348-L385), [src/main.py, L400–L440](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L400-L440), [src/main.py, L453–L478](https://github.com/IST-DASLab/WUSH/blob/0b69f66cb88aae673d63ae8b5fd96ac751c5a957/src/main.py#L453-L478)).

**Verification limits.** These findings come from pinned source and algebraic inspection. No downloaded code, generated programs, checkpoints, kernels or benchmarks were run. The actual backend pair, shard layout, numerical reload agreement and latency remain unverified.
