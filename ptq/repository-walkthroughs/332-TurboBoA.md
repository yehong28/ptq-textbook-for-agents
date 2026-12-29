# TurboBoA | Where the output-channel correction actually runs

**Junhan Kim, Yeo Jeong Park, Seungwoo Son, Chungman Lee, Ho-young Kim, Joonyoung Kim and Yongkweon Jeon.** *TurboBoA: Faster and Exact Attention-aware Quantization without Backpropagation*, ICLR 2026. [Paper](https://openreview.net/pdf?id=HA0TnV8r7x) · [Local manuscript text](https://openreview.net/pdf?id=HA0TnV8r7x)

**Release.** [SamsungLabs/TurboBoA at `ea88f93cd4b3730a4731d2dce7bc49971896bb18`](https://github.com/SamsungLabs/TurboBoA/tree/ea88f93cd4b3730a4731d2dce7bc49971896bb18) is a snapshot at `ptq/codebases/collection/SamsungLabs/TurboBoA/ea88f93cd4b3730a4731d2dce7bc49971896bb18`. This static reading follows the README's two-bit example through one transformer block and the evaluation call. Llama's rotary and grouped-query branches are identified separately. No downloaded code was executed.

## 1. Select the three features

**Main body.** [§§3.1–3.3 and Algorithm 1, pp. 3–6](https://openreview.net/pdf?id=HA0TnV8r7x#page=5) combine joint row processing, compensation for deviations propagated from earlier layers, and adaptive grid selection followed by scale refinement. [§4.1, pp. 6–7](https://openreview.net/pdf?id=HA0TnV8r7x#page=6) uses Llama models, 128 WikiText-2 samples of length 2,048, 16 rows per update and one refinement sweep.

[README.md, L32–L32](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/README.md#L32-L32) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```bash
python main.py --llm_path facebook/opt-125m --w_bits 2 --block_v --n_quant_rows 16 --consider_dX --adaptive_qparam --refine_qparam
```

[utils/process_args.py, L32–L37](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/process_args.py#L32-L37) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
    parser.add_argument('--n_quant_rows', type=int, default=16, help="Number of jointly quantized out-channels (feature 1).")
    parser.add_argument('--consider_dX', action='store_true', help='Whether to consider the input deviation induced by the quantization of preceding layers (feature 2).')
    parser.add_argument('--alpha', type=float, default=.25, help='Percent of the residual term (feature 2). GPTAQ heuristic.')
    parser.add_argument('--adaptive_qparam', action='store_true', help='Whether to determine qparam adaptively to match the updated distribution (feature 3).')
    parser.add_argument('--refine_qparam', action='store_true', help='Whether to refine qparam after assigning integer weights (feature 3).')
    parser.add_argument('--n_iters', type=int, default=1, help='Number of iterations for coordinate descent-based scale refinement (feature 3).')
```

The example chooses OPT-125M. The [model loader](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/model_utils.py#L14-L32) also selects a custom Llama implementation and requests eager attention. [Parser defaults](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/process_args.py#L19-L31) give the paper's calibration size, two-bit asymmetric row quantization, Hessian grid search and a single group across the input dimension. The example explicitly enables the value objective, input compensation, adaptive grid flag and refinement. A bare invocation leaves those switches off.

The [entry point](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/main.py#L11-L41) bypasses calibration under `--eval_fp`. Otherwise [cached or newly tokenized calibration data](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/data_utils.py#L14-L25) come from [seeded selection](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/data_utils.py#L42-L46) of [random contiguous windows of the joined WikiText-2 train text](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/data_utils.py#L59-L72). The timer covers the quantization call after data preparation and before evaluation.

## 2. Carry two trajectories between blocks

**Main body.** [§3.2, Eq. (6), p. 4](https://openreview.net/pdf?id=HA0TnV8r7x#page=4) separates the current weight error from the input deviation. Let `X` denote inputs after previously quantized blocks and `X_fp` denote inputs after their original versions. The paper defines `ΔX = X − X_fp`.

[quantize.py, L21–L22](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L21-L22) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
    quant_inps, block_kwargs = cache_first_transformer_input(llm, calib_data)
    fp_inps = quant_inps.clone() if turboboa_opts["consider_dX"] else None
```

A [temporary first-block catcher](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/model_utils.py#L76-L121) records hidden states and the first example's keyword arguments. Each block [gets quantizer wrappers before any weights are overwritten](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L30-L49). With input compensation on, the [collector first advances the FP trajectory through the untouched block](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L131-L144), then [runs that same block on quantized-prefix inputs](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L145-L157).

[utils/hessian_utils.py, L51–L54](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/hessian_utils.py#L51-L54) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
            fp_inp = preprocess(self.fp_inp.pop())
            quant_inp = preprocess(inp[0].data)
            res = fp_inp - quant_inp
            self.dXXT, self.n_data_res_in = compute_cov(self.dXXT, self.n_data_res_in, res, quant_inp)
```

[The running covariance](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/hessian_utils.py#L73-L81) uses a factor of two divided by the accumulated token count, with [features arranged along rows](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/hessian_utils.py#L57-L70). The stored residual is **FP minus quantized-prefix input**. After [multiplication by alpha](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L237-L246), `dXXT` corresponds to the negative of the paper's stabilized `R` under this normalization. This sign explains both the row update and scale correction below.

## 3. Construct the two Hessian factors and dispatch by projection

**Main body.** [Table 1, p. 3](https://openreview.net/pdf?id=HA0TnV8r7x#page=3) pairs a feature covariance with a head-local output factor. Q uses K's covariance and K uses Q's. For V the table gives attention-weighted inputs and a Gram matrix of the corresponding output projection.

The [hooks collect shared Q/K/V inputs at V and separate Q and K outputs](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L102-L122). [Q and K inherit the unweighted input covariance](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L163-L173). On OPT the assignment is direct.

[quantize.py, L200–L202](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L200-L202) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
    if rotary_matrix is None:
        wrappers[QKV_NAMES["query"]].H_out = cov_collectors[QKV_NAMES["key"]].YYT
        wrappers[QKV_NAMES["key"]].H_out = cov_collectors[QKV_NAMES["query"]].YYT
```

For Llama the [model exposes post-rotation identities](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/custom_modelings/modeling_llama.py#L239-L249). The runner [constructs the position-wise matrices](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L71-L86) and [averages conjugated cross-head covariances](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L195-L206). With grouped queries it averages query Grams within a sharing group and expands the key Grams across queries. In the single-GPU path `n_shared` is [defined inside the block-value branch](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L176-L182) but [also used for grouped Q/K](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L196-L198). Disabling `--block_v` with unequal head counts can leave it undefined. [The multi-GPU path defines it again](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L321-L325).

[quantize.py, L149–L154](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L149-L154) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
                    quant_A = transformer_block(quant_inps[j].unsqueeze(0), **block_kwargs)[-1]
                    quant_inp_value = cov_collectors[QKV_NAMES["value"]].quant_inp.pop()
                    quant_inp_value = torch.einsum('bhli, bid -> bhld', quant_A, quant_inp_value)
                    quant_inp_value = preprocess(quant_inp_value, n_heads)
                    
                    XXT_value, n_data_in_value = compute_cov(XXT_value, n_data_in_value, quant_inp_value)
```

**The value path differs from the full table.** With `--block_v`, the runner computes the Gram of the attention-weighted input and [the deviation between separately weighted trajectories](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L140-L157). It [assigns V's input factor and optional residual](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L176-L193). The [wrapper initially has no output factor](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L23-L26). Only Q and K receive one in [single-GPU](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L195-L211) and [multi-GPU](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L302-L338) collection.

[quantizers/turboboa.py, L53–L57](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L53-L57) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
        if H_out is None:
            Q, scale, zero = self.gptq(W, H_in, U_in, P)
            if self.refine_qparam:
                Q, scale = self.optimize_qparam_gptq(W, Q, H_in, dXXT, scale, zero, self.quantizer.maxq)
        else: 
```

Consequently V uses the input-only routine, with attention weighting if requested, and its corresponding scale optimizer. The joint output-channel solve and attention-aware coordinate descent in [the other branch](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L59-L68) apply to Q and K. The named flag alone is insufficient evidence for the `W_outᵀ W_out` factor of Table 1.

## 4. Prepare the inverse factors and choose a grid

**Main body.** [Algorithm 1, lines 4–10, p. 5](https://openreview.net/pdf?id=HA0TnV8r7x#page=5) forms upper Cholesky factors of inverse Hessians and chooses scales just before each row block is quantized. The [preprocessor](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L237-L267) casts weights to FP32 and reshapes into heads, rows, groups and columns. [Dead-feature filtering and damping](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/quant_utils.py#L110-L147) zero affected weights, replace zero diagonals with [the reciprocal sequence length](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/process_args.py#L58-L63) and add one percent of the mean diagonal. [The inverse-factor helper](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/utils.py#L6-L19) retries with additional damping on failure.

[quantizers/turboboa.py, L50–L51](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L50-L51) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
        U_in = get_cholesky_of_inverse(H_in)
        P = (dXXT @ U_in.transpose(-1, -2)).triu(diagonal=1) @ U_in if dXXT is not None else None 
```

`P` carries input compensation to later **columns**. [Optional column and row ordering](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L44-L72) wraps the solve. [The README](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/README.md#L55-L59) describes selecting among four ordering combinations. [§4.1, p. 7](https://openreview.net/pdf?id=HA0TnV8r7x#page=7) separately selects alpha from three candidates. This invocation uses neither permutation and fixes alpha to 0.25.

[quantizers/turboboa.py, L142–L149](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L142-L149) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
        for r1 in range(0, head_dim, N_rows):
            r2 = min(r1 + N_rows, head_dim)

            if N_rows != 1:
                U_out_sub_inv = torch.linalg.solve_triangular(U_out[:, r1:r2, r1:r2], torch.eye(r2-r1).repeat(n_heads, 1, 1).to(dev), upper=True)
            else:
                U_out_sub_inv = 1 / U_out[:, r1:r2, r1:r2]
            P2 = U_out.transpose(-1, -2)[:, r2:, r1:r2] @ U_out_sub_inv.transpose(-1, -2)
```

The tensor retains a head dimension. The triangular solve inverts only the current diagonal block, with a scalar reciprocal for a single row. `P2` is the cross-block product in [Proposition 3.1, Eq. (5), p. 4](https://openreview.net/pdf?id=HA0TnV8r7x#page=4). It couples the remaining rows to all rows being fixed now.

[quantizers/turboboa.py, L151–L154](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L151-L154) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
            Q_sub, scale_sub, zero_sub = self.gptq(W_update[:, r1:r2, :, :].clone(), H_in, U_in, P)
            Q[:, r1:r2, :, :] = Q_sub
            scale[:, r1:r2, :, :] = scale_sub
            zero[:, r1:r2, :, :] = zero_sub
```

The [inner routine always finds scales on its received weights](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L91-L102). The [Hessian search](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/minmax.py#L49-L53) tests [shrinking ranges and floor or ceiling zero points](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/quant_utils.py#L28-L40), scoring each [quadratic input-weighted error](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/quant_utils.py#L41-L54). The [default grid has 100 steps](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/minmax.py#L31-L46).

**Ablation caveat.** Turning off `adaptive_qparam` [precomputes grids for all rows](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L127-L138), but the call shown above passes the updated slice alone, and its returned grid overwrites that slice's entries. The switch does not enforce a frozen initial grid in this revision. Within the inner routine grid selection uses its incoming `W`, while the column corrections operate on a separate `W_update`.

## 5. Fix columns within the block, then compensate later rows

**Main body.** [Algorithm 1, lines 10–11 and Proposition 3.2, Eqs. (7)–(8), p. 5](https://openreview.net/pdf?id=HA0TnV8r7x#page=5) distinguish the inner GPTAQ assignment from the matrix correction for subsequent rows.

[quantizers/turboboa.py, L104–L109](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L104-L109) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
            for c1 in range(group_size):
                w = W_update[..., idx_group, c1].unsqueeze(-1)
                q = fake_quantize(w, scale_group, zero_group, self.quantizer.maxq)
                Q[..., idx_group, c1] = q.squeeze(-1)

                err = (w - q) / U_in[..., c_start+c1, c_start+c1].unsqueeze(-1).unsqueeze(-1)
```

[The quantization helper](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/quant_utils.py#L4-L10) rounds and clamps codes then immediately restores floating values. The [column update](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L111-L116) subtracts normalized error times the upper inverse factor, with a separate `w P` adjustment. It updates later columns in this and subsequent groups. Rows in the current block proceed together.

[quantizers/turboboa.py, L156–L160](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L156-L160) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
            if RHinv is not None:
                update_rows = torch.einsum('hrn, hngd -> hrgd', P2, (W_update[:, r1:r2, :, :].reshape(n_heads, r2-r1, -1) @ RHinv).reshape(n_heads, r2-r1, n_groups, group_size) + (W_update[:, r1:r2, :, :] - Q_sub))
            else:
                update_rows = torch.einsum('hrn, hngd -> hrgd', P2, (W_update[:, r1:r2, :, :] - Q_sub))
            W_update[:, r2:, :, :] -= update_rows
```

[The preceding product](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L121-L127) gives `RHinv = dXXT H_in⁻¹`. Hence the subtracted bracket is `W_B − Q_B + W_B dXXT H_in⁻¹`. Replacing `dXXT` by the negative paper residual recovers the sign of Eq. (8). With the residual absent, Eq. (5) remains. Already fixed rows never receive another row correction. The closed form applies to the continuous correction under the chosen factors, while the discrete assignments still use greedy column rounding and grid search.

## 6. Hold the codes fixed and revisit the scales

**Main body.** [§3.3, Eq. (9) and Proposition 3.3, p. 6](https://openreview.net/pdf?id=HA0TnV8r7x#page=6) update one scale at a time with all integer assignments fixed.

[quantizers/turboboa.py, L198–L200](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L198-L200) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
    def optimize_qparam_turboboa(self, W, Q, H_in, H_out, dXXT, scale, zero, maxq):
        Q_int = quantize(Q, scale, zero, maxq)
        Q_int_shifted = Q_int - zero
```

The effective basis consists of integers **shifted by their zero points**. The [precomputation](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L205-L213) stores the input quadratic diagonal and the optional residual contribution. The [row loop](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L214-L219) multiplies the former by the output Hessian diagonal and uses the current error across all rows in the numerator.

[quantizers/turboboa.py, L218–L221](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L218-L221) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
                    if dXXT is not None:
                        numerator += diag_HWdXXTQ[:, idx_row]
                    scale[:, idx_row] += numerator / denominator
                    Q = scale.unsqueeze(-1) * Q_int_shifted
```

Rebuilding `Q` immediately makes the next coordinate depend on the new scale. The positive residual term follows the sign convention established in step 2. [Multiple groups skip this refinement](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L228-L234). [The input-only variant](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L165-L195) instead computes independent scale corrections without a dense output factor.

## 7. Propagate the quantized block and identify the inference artifact

[quantizers/turboboa.py, L79–L81](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantizers/turboboa.py#L79-L81) · commit `ea88f93cd4b3730a4731d2dce7bc49971896bb18`

```python
        self.layer.weight.data = Q.reshape(self.org_shape).to(dtype=self.org_dtype, device="cuda:0")
        self.quantizer.scale = scale.reshape(self.quantizer.scale.shape).to(device="cuda:0")
        self.quantizer.zero = zero.reshape(self.quantizer.zero.shape).to(device="cuda:0")
```

[After all wrappers have run](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/quantize.py#L52-L68), the runner replays the quantized block to advance the other trajectory, moves the block back to CPU and eventually restores the cache setting. Thus the next block sees the actual quantized prefix. The current block's Hessians were collected together before its individual projections changed.

[§4.1, p. 6](https://openreview.net/pdf?id=HA0TnV8r7x#page=6) specifies perplexity and eight zero-shot tasks. [The evaluator](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/eval_utils.py#L17-L43) always tests WikiText-2 and C4-new, with zero-shot evaluation gated by `--lm_eval`. [The successful task branch](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/utils/eval_utils.py#L102-L125) combines two LAMBADA variants before averaging. That routine saves the model on a task failure. The [normal main path](https://github.com/SamsungLabs/TurboBoA/blob/ea88f93cd4b3730a4731d2dce7bc49971896bb18/main.py#L27-L41) evaluates the in-memory floating reconstruction. It neither packs two-bit kernels nor applies the pre-transform used in [Table 2, p. 7](https://openreview.net/pdf?id=HA0TnV8r7x#page=7). The source establishes a weight reconstruction algorithm, without establishing a packed or transformed-model serving path.
