# UniSVQ | When can four two-bit weights stand for a vector?

**Haoyu Wang, Haiyan Zhao, Xingyu Yu, Zhangyang Yao, Xu Han, Zhiyuan Liu and Maosong Sun.** *UniSVQ: 2-bit Unified Scalar-Vector Quantization*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf) · [Pinned source tree](https://github.com/AI9Stars/UniSVQ/tree/eaa14a5a6b978924ea3809782dab140f2af42c82)

[§2.1, Eq. (1), p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=2) asks for a low-bit representation that keeps the projection output near `XWᵀ`. For input rows `X` and a weight error `E`, the squared discrepancy is `tr(E XᵀX Eᵀ)`. The choice of weight grid and the statistics used to measure its errors are separate decisions.

[Fig. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=3) and [§3.1, Eq. (4), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=4) generate codewords as `Az + B`, with `z ∈ {0,1,2,3}⁴`. There are 256 four-dimensional choices. An unconstrained FP16 table takes `256 × 4 × 2 = 2,048` bytes. A shared affine map takes `(4 × 4 + 4) × 2 = 40` bytes, a factor of 51.2 for these components. The same integer tuple can serve as a lookup index or as four scalar operands. Those alternatives lead to different implementations of inference.

**Which release is being traced?** The checkout `ptq/codebases/git-clones/AI9Stars/UniSVQ/eaa14a5a6b978924ea3809782dab140f2af42c82` contains two companion projects. Its README describes changes since publication and distinguishes UniSVQ PTQ, conversion for LC-QAT, training and evaluation ([README.md, L1–L10](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L1-L10), [README.md, L62–L81](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L62-L81)). The following static trace starts with the documented PTQ script ([README.md, L85–L104](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L85-L104)). Its model and experiment directories are placeholders. With `stage=1` the script requests offline statistics, quantization with reconstruction tuning, then Hugging Face export ([unisvq_qwen3_1.7B.sh, L7–L29](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L7-L29), [unisvq_qwen3_1.7B.sh, L33–L47](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L33-L47), [unisvq_qwen3_1.7B.sh, L64–L70](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L64-L70)).

## 1. Construct the output-error metric from token rows

[§§4.1–4.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=5) describe Qwen-3 and Llama-3 models from 4B to 32B and 1,024 RedPajama sequences of length 2,048. The released recipe targets Qwen3-1.7B. Its offline pass uses batches of 64.

[unisvq_qwen3_1.7B.sh, L23–L29](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L23-L29)

```bash
    python quantize/hessian_general_model.py \
        --batch_size 64 \
        --devset_size 1024 \
        --ctx_size 4096 \
        --base_model $base_model_path \
        --save_path $hess_path \
        --dataset_path $dataset_path
```

With `pajama.jsonl` the loader draws 128 random records at a time, truncates each text to the context limit, takes token prefixes according to the attention mask and concatenates until it can reshape the stream to `[1024,4096]` ([quantize/hessian_general_model.py, L71–L89](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L71-L89), [lib/utils/data_utils.py, L107–L129](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/data_utils.py#L107-L129)). That requests 4,194,304 tokens, twice the paper's count. The two stages call the sampler independently ([quantize/hessian_general_model.py, L191–L198](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L191-L198), [quantize/quantize_finetune.py, L135–L147](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L135-L147), [quantize/quantize_finetune.py, L214–L220](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L214-L220)). Both default to seed zero, but the second constructs a codebook before sampling ([quantize/quantize_finetune.py, L103–L109](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L103-L109)). No saved token tensor links the draws, so identity of the two sets is unverified.

Each original Transformer block runs in order, overwriting its input buffer with its output for the next block ([quantize/hessian_general_model.py, L32–L49](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L32-L49), [quantize/hessian_general_model.py, L164–L186](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L164-L186)). Forward pre-hooks on Q, attention output, up and down capture four input distributions. The Q statistic serves Q/K/V, and up serves up/gate ([quantize/hessian_general_model.py, L153–L162](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L153-L162)). For a linear layer with `n` inputs, a hook accumulates in FP64.

[quantize/hessian_general_model.py, L142–L145](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L142-L145)

```python
                x = x[0].reshape(-1, n).to(torch.float64)
                H.addmm_(x.T, x)
                mu.add_(x.sum(dim=0))
                ct += len(x)
```

The writer divides by the row count and subtracts the outer product of the mean. It stores a flattened lower triangle, an FP32 mean, the dimension and the count ([quantize/hessian_general_model.py, L52–L68](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L52-L68), [lib/utils/data_utils.py, L21–L24](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/data_utils.py#L21-L24)). The weight quantizer reverses the centering.

[lib/algo/quip.py, L491–L498](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L491-L498)

```python
    H_data = torch.load(hessian_path, map_location=torch.device('cpu'), weights_only=True)
    H = utils.flat_to_sym(H_data['flatH'], H_data['n'])
    mu = H_data['mu']
    H.add_(mu[None, :] * mu[:, None])
    n = H_data['n']
    W = torch.vstack([weights[i].to(dtype_) / scales[i] for i in range(len(weights))]).to(dtype_)
    H = utils.regularize_H(H, n, args.sigma_reg)
    hatW, attr = quantize(H, W, args.lora_rank, cb, args, device)
```

Consequently, up to precision, the Hessian used for Eq. (1) starts from `XᵀX/T` for `T` token rows. The code divides by its mean diagonal before adding `0.01 I` ([lib/utils/math_utils.py, L50–L54](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/math_utils.py#L50-L54), [quantize/quantize_finetune.py, L22–L29](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L22-L29)). The regularizer in [§4.2, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=6) is therefore relative to mean diagonal energy here. The original projection is independently divided by its RMS ([lib/algo/quip.py, L481–L486](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L481-L486)). Existing per-projection files bypass this computation ([lib/algo/quip.py, L487–L489](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L487-L489)).

## 2. Resolve the affine grid and the rotations

The launcher specifies `identical` as the codebook, sets the scale override to 0.83 and configures layer reconstruction ([unisvq_qwen3_1.7B.sh, L47–L61](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L47-L61)).

[unisvq_qwen3_1.7B.sh, L56–L61](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L56-L61)

```bash
        --devset_size 1024 \
        --ft_valid_size 128 \
        --scale_search_iters 3 \
        --blockwise_hadamard \
        --codebook_bit 2 \
        --ft_epoch 1 2>&1 | tee $log_path/log.txt
```

The registry selects `Index_codebook` and `IndexLinear`, ID 20 ([lib/codebook/__init__.py, L6–L25](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/__init__.py#L6-L25)). The constructor sets vector length four and a byte index at two bits per coordinate ([lib/codebook/index_codebook.py, L11–L37](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L11-L37)). It enumerates the Cartesian product of four copies of `0,…,3` and constructs a BF16 linear map with bias ([lib/codebook/index_codebook.py, L39–L45](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L39-L45)).

[lib/codebook/index_codebook.py, L47–L53](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L47-L53)

```python
        ortho_mat = torch.eye(_LI_CODESZ)
        ortho_mat = ortho_mat.to(device=linear_proj.weight.device, dtype=linear_proj.weight.dtype)
        proj_mean = (2**self.codebook_bit-1)/2
        proj_scale = (torch.pow(torch.arange(2**self.codebook_bit, dtype=torch.bfloat16), 2).mean().item() - proj_mean**2)
        proj_scale = 1/math.sqrt(proj_scale)
        linear_proj.weight.data = ortho_mat * proj_scale
        linear_proj.bias.data = -nn.functional.linear(torch.ones(1, _LI_CODESZ, device=linear_proj.weight.device, dtype=linear_proj.weight.dtype), ortho_mat).squeeze() * proj_scale * proj_mean
```

The centering constant is 1.5. The variance of an equiprobable integer coordinate is 1.25, giving scale `1/√1.25 = √(12/15)` as in [§3.2.2, Eq. (6), pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=4). The paper specifies a random orthogonal `G`. **The active grid uses the identity**, so before rounding effects the affine map is coordinatewise `s(z − 1.5)`. The alternate `linear_guassian` class reads a stored orthogonal matrix ([lib/codebook/index_guassian_codebook.py, L32–L48](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_guassian_codebook.py#L32-L48)). The command never selects that class.

The constructor evaluates and stores the grid and squared norms as buffers, alongside copies of the affine coefficients ([lib/codebook/index_codebook.py, L54–L59](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L54-L59)). Even though all codewords can be generated from 20 values, this route materializes the whole table. The quantizer deep-copies the codebook and casts it to the working precision, normally FP32 ([lib/algo/quip.py, L340–L356](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L340-L356)). That cast preserves the initialization's earlier BF16 rounding.

For [§3.2.1, Eq. (5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=4), the release samples two sign vectors. In this repository's layout `SU` is indexed by input feature and `SV` by output feature. The Hessian uses the input transform on both axes, while the weight uses both input and output transforms ([lib/algo/quip.py, L10–L21](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L10-L21)).

[lib/algo/quip.py, L46–L50](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L46-L50)

```python
    if args.incoh_mode == "had":
        SU = (torch.randn(n, device=device).sign() + 1e-5).sign().to(dtype_)
        SV = (torch.randn(m, device=device).sign() + 1e-5).sign().to(dtype_)
        Hr = RHT_H(Hr, SU)
        Wr = RHT_W(Wr, SU, SV)
```

The signs are followed by normalized sums and differences within groups of 128 ([lib/utils/matmul_had.py, L20–L48](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/matmul_had.py#L20-L48)). The CUDA helper also fixes `n=128` ([lib/utils/matmul_had.py, L61–L65](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/matmul_had.py#L61-L65)). Thus the README's blockwise modification ([README.md, L160–L162](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L160-L162)) is implemented inside the transform itself. The command flag is recorded in the configuration ([quantize/quantize_finetune.py, L112–L127](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L112-L127)). The transformation mixes coordinates within each block, leaving different 128-wide blocks unmixed.

## 3. Assign codes in reverse order with LDL feedback

For separate Qwen projections the driver processes V, Q, K, O, up, gate and down in that order ([quantize/quantize_finetune.py, L66–L93](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L66-L93)). Each receives its group's offline Hessian, its own codebook instance and a projection-specific output path ([lib/algo/finetune.py, L91–L104](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L91-L104)). The default low-rank correction is off and the routine uses the regular buffered solver unless a fallback changes precision ([quantize/quantize_finetune.py, L26–L40](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L26-L40), [lib/algo/quip.py, L377–L395](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L377-L395), [lib/algo/quip.py, L419–L424](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L419-L424)).

A block Cholesky construction extracts four-by-four diagonal factors, computes their products with their transposes to build `D` and right-normalizes each block column to obtain unit block diagonal `L` ([lib/utils/math_utils.py, L14–L40](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/math_utils.py#L14-L40)). This supplies the off-diagonal coefficients for [Eq. (7), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=5). The quantizer computes the transformed weight RMS divided by the codebook scale and then by the positive override 0.83 ([lib/algo/quip.py, L401–L405](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L401-L405)). The specified three search iterations do not result in three candidates.

[lib/algo/quip.py, L414–L418](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L414-L418)

```python
    for wscale_grid_search_factor in [1.0]: # torch.linspace(0.8, 1.2, args.scale_search_iters):
        Wscale_search = Wscale*wscale_grid_search_factor

        Wr_search = Wr / Wscale_search
        codebook = codebook.to(device)
```

The main solver requires an input width divisible by 128. Each buffer holds 32 four-coordinate groups ([lib/algo/quip.py, L168–L185](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L168-L185)). It scans buffers from the highest column indices down, then scans their groups in reverse order ([lib/algo/quip.py, L189–L196](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L189-L196)).

[lib/algo/quip.py, L197–L201](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L197-L201)

```python
        for i in reversed(range(buf_size)):
            WXWX = b_Wr_T[cb.codesz * i : cb.codesz * (i + 1)] + \
                b_L[cb.codesz * (i + 1):, L_offset + cb.codesz * i : L_offset + cb.codesz * (i + 1)].T @ \
                (b_Wr_T[cb.codesz * (i + 1):] - b_hatWr_T[cb.codesz * (i + 1):]) + \
                b_prod[cb.codesz * i : cb.codesz * (i + 1)]
```

The first term is the unrounded target. The second propagates already incurred errors within the buffer through the corresponding blocks of `L`. The final cached product accounts for completed buffers and is updated after each buffer ([lib/algo/quip.py, L203–L208](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L203-L208)). Equation (7) indexes previously quantized groups in increasing order. In these stored coordinates the previous groups are to the right. Each output row gets one nearest-vector assignment.

[lib/codebook/index_codebook.py, L62–L67](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L62-L67)

```python
    def quantize(self, w, return_idx=True, **kwargs):
        assert w.shape[-1] == self.codesz
        wqidx = (2 * w @ self.grid.T - self.grid_norm).argmax(1)
        wq = self.grid[wqidx, :]
        if return_idx:
            return wq, wqidx.to(self.idx_dtype)
```

Maximizing `2w·c − ‖c‖²` minimizes `‖w − c‖²` because the omitted `‖w‖²` is independent of the candidate. This compares all 256 generated vectors. The selected index fits in one byte.

## 4. Revisit assignments and save the projection

There is a second optimization loop before any blockwise backpropagation. The default `--quip_tune_iters 10` ([quantize/quantize_finetune.py, L34–L34](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L34-L34)) triggers ten reverse sweeps of the quantized groups. The residual is recomputed at the start of a sweep, then maintained as each group changes ([lib/algo/quip.py, L214–L232](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L214-L232)). For the chosen four-coordinate grid the proposal is the current reconstructed group plus the corresponding block row of the transformed Hessian applied to the residual, premultiplied by the inverse diagonal block. This uses the full residual, including groups on both sides.

[lib/algo/quip.py, L234–L242](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L234-L242)

```python
                if ie < args.quip_tune_iters - 1:
                    b_hatWr_T[cb.codesz * i:cb.codesz * (i + 1)] = cb.quantize(
                        WXWX.T,
                        return_idx=False,
                        resid_scale_override=args.resid_scale_override).T
                else:
                    q_out = cb.quantize(WXWX.T, resid_scale_override=args.resid_scale_override)
                    b_hatWr_T[cb.codesz * i:cb.codesz * (i + 1)] = q_out[0].T
                    b_Qidxs_T[i] = q_out[1]
```

Only the last sweep needs to refresh the index tensor. The routine returns the final reconstruction and indices in output-by-input-group orientation ([lib/algo/quip.py, L244–L251](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L244-L251)). This refinement goes beyond the single sequential recurrence shown in Eq. (7).

After restoring the scale and undoing the rotations ([lib/algo/quip.py, L78–L91](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L78-L91)), the caller compares a normalized weighted error `tr(EHEᵀ)/tr(WHWᵀ)` against its running bound ([lib/algo/quip.py, L426–L437](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L426-L437)). The one-element scale loop leaves no competing scale when the candidate is accepted. `maybe_pack_idxs` returns the existing byte tensor unchanged ([lib/codebook/index_codebook.py, L70–L71](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L70-L71)). There is already one index for four scalar weights.

[lib/algo/quip.py, L467–L474](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L467-L474)

```python
    attr = {
        'Qidxs': Qidxs.to(orig_device),
        'A': A,
        'B': B,
        'SU': SU.to(torch.float16).to(orig_device),
        'SV': (SV * best_Wscale.to(SV.device)).to(torch.float16).to(orig_device),  # fuse Wscale into SV
        'scaleWH': scaleWH,
    }
```

The fields `A` and `B` here belong to an optional low-rank residual and are both `None` at rank zero ([lib/algo/quip.py, L455–L460](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L455-L460)). They do not store the paper's affine map. The saved output multiplier absorbs the transformed scale and, for the single-matrix call, the original RMS too. Shapes and bias accompany the statistics ([lib/algo/quip.py, L500–L511](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L500-L511)).

## 5. Determine the training inputs and which parameters move

[§3.2.3, Eqs. (8)–(9), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=5) treats the affine transformation as differentiable with fixed integer weights. The paper describes a block loss using inputs from the previous quantized layer and original-model targets. The release constructs the teacher output **before** replacing the current block's projections. The initial input is the original embedding, and the loaded model uses automatic dtype ([quantize/quantize_finetune.py, L103–L109](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L103-L109), [quantize/quantize_finetune.py, L147–L162](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L147-L162), [quantize/quantize_finetune.py, L165–L193](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L165-L193)).

[quantize/quantize_finetune.py, L203–L211](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L203-L211)

```python
            device=device,
            pre_orig_emb=embedding_cache["input"],
            orig_emb=embedding_cache["output"],
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            mixed_percision_rules=mixed_percision_rules
        )

        embedding_cache['input'] = embedding_cache['output'].detach().clone()
```

The caller advances with a clone of the cached original output. The fitting routine pairs slices of the supplied tensors with each other ([lib/algo/finetune.py, L72–L81](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L72-L81), [lib/utils/data_utils.py, L242–L249](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/data_utils.py#L242-L249)). There is no student replay into the caller's output cache. By induction, later fitting pairs are original-model inputs and original-model outputs. The quantized block receives those inputs during its own optimization.

For each projection, `unpack_quip` copies indices, multipliers and any bias into a fresh `QuantizedLinear` ([lib/algo/finetune.py, L104–L113](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L104-L113), [lib/utils/data_utils.py, L191–L216](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/data_utils.py#L191-L216)). The module holds its index array as a buffer of shape `[out, in/4]` ([lib/linear/quantized_linear.py, L55–L63](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/linear/quantized_linear.py#L55-L63)).

[lib/algo/finetune.py, L114–L119](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L114-L119)

```python
        quant_linear.SU = nn.Parameter(quant_linear.SU.float(), requires_grad=True)
        quant_linear.SV = nn.Parameter(quant_linear.SV.float(), requires_grad=True)
        if "tuneable" in args.codebook:
            quant_linear.codebook_class.codebook.linear_proj.to(dtype=torch.float)
        split_attr = linear_attr.split('.')
        setattr(attrgetter('.'.join(split_attr[:-1]))(mixed_layer), split_attr[-1], quant_linear)
```

The chosen class freezes the temporary projection parameters and retains only buffers for the grid and affine coefficients ([lib/codebook/index_codebook.py, L42–L45](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L42-L45), [lib/codebook/index_codebook.py, L54–L59](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L54-L59)). The registry has no `tuneable` entry ([lib/codebook/__init__.py, L6–L14](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/__init__.py#L6-L14)). Consequently this invocation optimizes trainable input and output vectors and any other trainable block parameters, including ordinary norms, with the grid and index assignments fixed. The initial signs are free to change in magnitude. This is a different set of degrees of freedom from adapting a full four-by-four affine matrix and four-vector in §3.2.3.

The release keeps the paper's 896/128 training/validation split and patience of three. Its default argument parser resolves the script's unique abbreviation `--ft_epoch 1` to `--ft_epochs`, overriding the five-epoch default ([quantize/quantize_finetune.py, L17–L22](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L17-L22), [quantize/quantize_finetune.py, L41–L50](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L41-L50), [unisvq_qwen3_1.7B.sh, L47–L61](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L47-L61)). Microbatches contain four sequences, with a step every two microbatches or at the end. The effective full step covers eight sequences, compared with the paper's batch of 16 ([§4.2, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=6)). Adam receives `5×10⁻⁴` for SU/SV and `5×10⁻⁵` for other trainable parameters ([lib/utils/finetune.py, L6–L29](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/finetune.py#L6-L29)).

[lib/algo/finetune.py, L44–L50](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L44-L50)

```python
                output = layer(**layer_kwargs)[0]
                loss = nn.MSELoss()(output, targets.to(device))
            scaler.scale(loss).backward()
            if bidx % args.ft_update_freq == args.ft_update_freq - 1 or bidx == len(train_dl) - 1:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad()
```

The target pass includes an explicit causal attention mask. Training and validation pass hidden states and position information without that explicit mask ([quantize/quantize_finetune.py, L175–L192](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L175-L192), [lib/algo/finetune.py, L31–L45](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L31-L45), [lib/utils/finetune.py, L42–L65](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/finetune.py#L42-L65)). Causality in those passes depends on the decoder implementation. Validation begins before training, and the best state is restored after the epoch ([lib/algo/finetune.py, L21–L30](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L21-L30), [lib/algo/finetune.py, L52–L69](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L52-L69)). The projection files receive FP16 SU/SV, and two normalization weights get a separate file ([lib/algo/finetune.py, L136–L142](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L136-L142), [lib/utils/finetune.py, L32–L39](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/finetune.py#L32-L39), [quantize/quantize_finetune.py, L95–L99](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L95-L99)). Other trainable parameters are not automatically included by those writes.

## 6. Trace the PTQ checkpoint to its actual matrix multiply

The export script recreates a half-precision base model, installs quantized linears and loads layer norms and per-projection data ([quantize/hfize.py, L23–L30](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hfize.py#L23-L30), [quantize/hfize.py, L47–L81](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hfize.py#L47-L81), [model/general_model.py, L61–L110](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/general_model.py#L61-L110)). It saves the resulting model and tokenizer ([quantize/hfize.py, L85–L92](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hfize.py#L85-L92)). The interactive example uses a hard-coded checkpoint directory, calls `load_quantized_model` and generates tokens ([infer_unisvq.py, L6–L26](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/infer_unisvq.py#L6-L26)). The loader requires `quip_params`, constructs the matching modules and dispatches the checkpoint with strict loading ([model/general_model.py, L126–L159](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/general_model.py#L126-L159)).

The first forward prepares index buffers and folds the module's `Wscale` into `SV` ([lib/linear/quantized_linear.py, L94–L114](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/linear/quantized_linear.py#L94-L114)). The driver then calls the class chosen by codebook ID ([lib/linear/quantized_linear.py, L83–L89](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/linear/quantized_linear.py#L83-L89), [lib/linear/quantized_linear.py, L138–L157](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/linear/quantized_linear.py#L138-L157)).

[lib/codebook/index_codebook.py, L97–L105](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L97-L105)

```python
        x = x * SU

        x = matmul_hadU_cuda(x, had_left_T, K_left) / self.scale
    
        W_decompressed = self.codebook.by_idxs(Qidxs_list[0])
        x = (x.to(W_decompressed.dtype) @ W_decompressed.T).to(torch.float32)

        x = matmul_hadU_cuda(x, had_right, K_right)
        x = x * SV * self.scale
```

The lookup converts indices to long, gathers four-component rows and reshapes into a dense matrix ([lib/codebook/index_codebook.py, L73–L77](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L73-L77)). Input and output Hadamard transforms surround the matrix product, and a temporary factor of 32 cancels in real arithmetic ([lib/codebook/index_codebook.py, L81–L85](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L81-L85)). The direct PTQ route therefore stores byte indices but reconstructs a floating weight matrix on the forward path. [Eq. (9), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=5) instead describes moving the affine operation to the activations and multiplying by an integer matrix. Algebraic availability of that form does not establish its execution here.

## 7. Keep the companion CUDA path separate

The README's subsequent conversion step ([README.md, L106–L126](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L106-L126)) expands each PTQ index into base-four digits from right to left, rebalances SU/SV and maps the coordinates into latent weights ([scripts/create_qwen3_ckpt_from_quip.py, L59–L64](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L59-L64), [scripts/create_qwen3_ckpt_from_quip.py, L76–L109](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L76-L109)). With `identical` the converter chooses `hadamard_identical` and extracts one scalar scale and offset from the affine buffers ([scripts/create_qwen3_ckpt_from_quip.py, L111–L129](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L111-L129)). It starts from the original model, visits only projection modules and saves a new checkpoint ([scripts/create_qwen3_ckpt_from_quip.py, L161–L205](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L161-L205)). The compression class later rounds and clamps projection weights, packing four coordinates into one byte from most to least significant bits ([model/modeling_qwen3_vq.py, L89–L108](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/modeling_qwen3_vq.py#L89-L108), [model/compress_utils.py, L10–L23](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/compress_utils.py#L10-L23)).

The separate throughput script uses batch one and a different loader ([quantized_infer.sh, L7–L9](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.sh#L7-L9), [quantized_infer.py, L143–L167](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.py#L143-L167), [model/hadaquant_infer_model.py, L244–L263](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L244-L263)). Its key remapper expects packed projection weights and scalar code-generator fields ([model/hadaquant_infer_model.py, L82–L102](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L82-L102)). At up to eight flattened input rows by default, fused matrix-vector computation sits between two 128-wide transforms. Larger inputs use `F.linear` with either cached or newly dequantized weights ([model/hadaquant_infer_model.py, L14–L14](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L14-L14), [model/hadaquant_infer_model.py, L186–L210](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L186-L210)).

[hadaquant/csrc/v1_cuda_kernel.cu, L172–L175](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/hadaquant/csrc/v1_cuda_kernel.cu#L172-L175)

```cpp
    out[0] = cb_scale * (float)((byte_val >> 6) & 3) + cb_zero;
    out[1] = cb_scale * (float)((byte_val >> 4) & 3) + cb_zero;
    out[2] = cb_scale * (float)((byte_val >> 2) & 3) + cb_zero;
    out[3] = cb_scale * (float)( byte_val        & 3) + cb_zero;
```

The small-input kernel decodes 16 values from four bytes at a time and accumulates floating-point products ([hadaquant/csrc/v1_cuda_kernel.cu, L208–L244](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/hadaquant/csrc/v1_cuda_kernel.cu#L208-L244)). This path establishes a specialized decoder for a scalar affine grid after conversion. It does not demonstrate general learned four-dimensional affine inference from the PTQ checkpoint. No model, training job or CUDA extension was executed for this comparison.
