# LC-PTQ and LC-QAT | From a four-weight index to trainable proxy weights

**Haoyu Wang, Xingyu Yu et al.** *LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf) · [Pinned source](https://github.com/AI9Stars/UniSVQ/tree/eaa14a5a6b978924ea3809782dab140f2af42c82)

LC-QAT aims to preserve a good two-bit post-training initialization while allowing individual weight assignments to change under gradient descent. Four base-four digits identify one of 256 vectors. The paper decodes those digits with a shared affine map. Training maintains a continuous proxy for every digit, rounds it in the forward pass and supplies an approximate derivative in the backward pass.

**Source boundary.** The checkout is `ptq/codebases/git-clones/AI9Stars/UniSVQ/eaa14a5a6b978924ea3809782dab140f2af42c82` at commit `eaa14a5a6b978924ea3809782dab140f2af42c82`. The authors share this repository with a companion UniSVQ paper and identify later changes to the codebook, Hadamard transform and training data ([README.md, L1–L10](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L1-L10)). The following trace uses the released Qwen3-1.7B commands. The selected decoder has a single scale and offset per projection. This distinction affects which aspects of the paper the example can test.

## 1. Recover the second moment used for the PTQ initialization

**Main body.** Sections 2.2 and 4.3 ([p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=3), [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=6)) use LDLQ with Hadamard preprocessing and 1,024 RedPajama samples. Section 5.3.2 ([p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=8)) calls the initialization LC-PTQ. The repository names the first stage UniSVQ.

[unisvq_qwen3_1.7B.sh, L22–L29](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L22-L29) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```bash
if [[ $stage -eq 1 ]]; then
    python quantize/hessian_general_model.py \
        --batch_size 64 \
        --devset_size 1024 \
        --ctx_size 4096 \
        --base_model $base_model_path \
        --save_path $hess_path \
        --dataset_path $dataset_path
```

The script starts at stage one, then falls through to quantization and Hugging Face conversion ([unisvq_qwen3_1.7B.sh, L7–L18](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L7-L18), [unisvq_qwen3_1.7B.sh, L33–L34](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L33-L34), [unisvq_qwen3_1.7B.sh, L64–L70](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L64-L70)). The input is a local `pajama.jsonl` file. The loader draws text rows, tokenizes, concatenates and truncates them into 1,024 windows of 4,096 tokens each ([quantize/hessian_general_model.py, L80–L87](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L80-L87), [lib/utils/data_utils.py, L107–L129](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/data_utils.py#L107-L129)). The README supplies the provenance of the file ([README.md, L86–L97](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L86-L97)).

Four pre-hooks suffice because Q/K/V share inputs and up/gate share inputs. The other two hooks cover the output and down projections. Each hook flattens token positions and accumulates $X^\top X$, column sums and a token count in the original block pass ([quantize/hessian_general_model.py, L135–L162](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L135-L162), [quantize/hessian_general_model.py, L164–L185](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L164-L185)).

[quantize/hessian_general_model.py, L57–L64](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hessian_general_model.py#L57-L64) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
        mu.div_(ct)
        H.div_(ct)
        H.addmm_(-mu.unsqueeze(-1), mu.unsqueeze(0))
        save_path = f"{args.save_path}/{transformer_layer_index}_{linear_name}.pt"
        torch.save(
            {
                'flatH': utils.sym_to_flat(H),
                'mu': mu.to(torch.float32),
```

The saved matrix is a **centered** covariance. LDLQ uses a different quantity.

[lib/algo/quip.py, L491–L498](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L491-L498) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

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

Adding $\mu\mu^\top$ recovers the uncentered second moment, up to storage precision. The routine normalizes by its mean diagonal and adds 0.01 to that diagonal ([lib/utils/math_utils.py, L50–L54](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/math_utils.py#L50-L54), [quantize/quantize_finetune.py, L22–L35](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L22-L35)). Each weight matrix is separately divided by its RMS before the transform ([lib/algo/quip.py, L481–L486](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L481-L486)).

## 2. Resolve which codebook LDLQ actually searches

**Main body.** Equations (3)–(4) in Section 2.2 ([p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=2), [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=3)) use $c=Az+B$ with $A=sG$, $B=-sG\mu\mathbf 1$, a random orthogonal $G$, $\mu=1.5$ and $s=\sqrt{12/15}$ at two bits. Section 4.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=6)) sets $d=4$, giving 16 matrix entries and four offsets per projection.

[unisvq_qwen3_1.7B.sh, L47–L61](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/unisvq_qwen3_1.7B.sh#L47-L61) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```bash
    python quantize/quantize_finetune.py \
        --save_path $ckpt_path \
        --codebook identical \
        --batch_size 32 \
        --ft_bs 4 \
        --scale_override 0.83 \
        --base_model $base_model_path \
        --hessian_path $hess_path \
        --dataset_path $dataset_path \
        --devset_size 1024 \
        --ft_valid_size 128 \
        --scale_search_iters 3 \
        --blockwise_hadamard \
        --codebook_bit 2 \
        --ft_epoch 1 2>&1 | tee $log_path/log.txt
```

The `identical` choice resolves to `Index_codebook` ([lib/codebook/__init__.py, L6–L19](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/__init__.py#L6-L19)). Its two-bit branch uses a byte index, builds the Cartesian product of four digits and constructs a frozen projection ([lib/codebook/index_codebook.py, L11–L45](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L11-L45)).

[lib/codebook/index_codebook.py, L47–L53](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L47-L53) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
        ortho_mat = torch.eye(_LI_CODESZ)
        ortho_mat = ortho_mat.to(device=linear_proj.weight.device, dtype=linear_proj.weight.dtype)
        proj_mean = (2**self.codebook_bit-1)/2
        proj_scale = (torch.pow(torch.arange(2**self.codebook_bit, dtype=torch.bfloat16), 2).mean().item() - proj_mean**2)
        proj_scale = 1/math.sqrt(proj_scale)
        linear_proj.weight.data = ortho_mat * proj_scale
        linear_proj.bias.data = -nn.functional.linear(torch.ones(1, _LI_CODESZ, device=linear_proj.weight.device, dtype=linear_proj.weight.dtype), ortho_mat).squeeze() * proj_scale * proj_mean
```

The computed scale is $1/\sqrt{1.25}$, equal to the paper's $s$ before dtype rounding. Here $G=I$. The grid therefore contains every combination of four independently centered scalar levels. Any coupling between coordinates in the initial assignments can also come from preprocessing and error feedback.

[lib/codebook/index_codebook.py, L62–L67](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/codebook/index_codebook.py#L62-L67) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    def quantize(self, w, return_idx=True, **kwargs):
        assert w.shape[-1] == self.codesz
        wqidx = (2 * w @ self.grid.T - self.grid_norm).argmax(1)
        wq = self.grid[wqidx, :]
        if return_idx:
            return wq, wqidx.to(self.idx_dtype)
```

Maximizing $2w^\top c-\|c\|^2$ selects the nearest entry in Euclidean distance, since $\|w\|^2$ is independent of the candidate. This explicit search happens during PTQ. The later QAT forward pass can change the digits by rounding without searching the grid.

## 3. Apply error feedback, then fit the block once

**Main body.** Section 2.2 ([p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=3)) describes sequential compensation of group errors. The script fixes the transform width, order of groups, number of refinements and weight scale.

Independent random sign vectors `SU` and `SV` accompany the weight transformation on its two axes. The input-side transform also acts on the second moment ([lib/algo/quip.py, L10–L18](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L10-L18), [lib/algo/quip.py, L46–L60](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L46-L60)). The actual Hadamard routines hard-code width 128 and normalize by $\sqrt{128}$ ([lib/utils/matmul_had.py, L20–L48](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/matmul_had.py#L20-L48), [lib/utils/matmul_had.py, L61–L70](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/matmul_had.py#L61-L70)). The default single-precision path factors the transformed moment into four-column blocks and selects buffered LDLQ ([lib/utils/math_utils.py, L14–L40](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/math_utils.py#L14-L40), [lib/algo/quip.py, L384–L396](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L384-L396), [lib/algo/quip.py, L418–L424](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L418-L424)).

[lib/algo/quip.py, L401–L405](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L401-L405) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    Wscale = Wr.square().mean().sqrt() / getattr(codebook, "codebook_scale", 1.0)
    if args.scale_override > 0:
        Wscale /= args.scale_override
    else:
        Wscale /= codebook.opt_scale
```

[lib/algo/quip.py, L414–L417](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L414-L417) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    for wscale_grid_search_factor in [1.0]: # torch.linspace(0.8, 1.2, args.scale_search_iters):
        Wscale_search = Wscale*wscale_grid_search_factor

        Wr_search = Wr / Wscale_search
```

The command requests three search iterations. The loop visits only `1.0`, leaving the transformed RMS divided by the codebook scale and 0.83 as its sole candidate. The code still computes a normalized quadratic reconstruction error ([lib/algo/quip.py, L426–L437](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L426-L437)).

[lib/algo/quip.py, L197–L205](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L197-L205) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
        for i in reversed(range(buf_size)):
            WXWX = b_Wr_T[cb.codesz * i : cb.codesz * (i + 1)] + \
                b_L[cb.codesz * (i + 1):, L_offset + cb.codesz * i : L_offset + cb.codesz * (i + 1)].T @ \
                (b_Wr_T[cb.codesz * (i + 1):] - b_hatWr_T[cb.codesz * (i + 1):]) + \
                b_prod[cb.codesz * i : cb.codesz * (i + 1)]
            # print("here", type(cb))
            q_out = cb.quantize(WXWX.T, resid_scale_override=args.resid_scale_override)
            b_hatWr_T[cb.codesz * i:cb.codesz * (i + 1)] = q_out[0].T
            b_Qidxs_T[i] = q_out[1]
```

Within each 128-column buffer, the loop proceeds right to left. The candidate includes feedback from later groups in that buffer plus cached contributions from previously processed buffers ([lib/algo/quip.py, L168–L196](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L168-L196), [lib/algo/quip.py, L207–L208](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L207-L208)). Ten refinement sweeps then correct each group using the current residual and the inverse of its diagonal Hessian block. The final sweep records indices ([quantize/quantize_finetune.py, L30–L37](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L30-L37), [lib/algo/quip.py, L214–L246](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L214-L246)). The selected scale and original weight RMS are absorbed into `SV` ([lib/algo/quip.py, L465–L474](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L465-L474), [lib/algo/quip.py, L500–L512](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/quip.py#L500-L512)).

For separate Qwen projections the order is V, Q, K, O, up, gate, down ([quantize/quantize_finetune.py, L70–L79](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L70-L79)). The original block outputs are computed before replacement and cloned as inputs for the next block ([quantize/quantize_finetune.py, L165–L211](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L165-L211)). All seven replacements precede the single block-level fit ([lib/algo/finetune.py, L91–L139](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L91-L139)). The final 128 windows are held out, leaving 896 for training ([lib/utils/data_utils.py, L242–L249](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/data_utils.py#L242-L249)). The script's `--ft_epoch 1` abbreviates `--ft_epochs`. Adam uses $5\times10^{-4}$ for `SU/SV` and $5\times10^{-5}$ for other enabled parameters. It accumulates two four-sequence batches per step, minimizes block-output MSE and restores the best validation state, including the option to keep the initial state ([quantize/quantize_finetune.py, L41–L49](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/quantize_finetune.py#L41-L49), [lib/utils/finetune.py, L6–L29](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/finetune.py#L6-L29), [lib/algo/finetune.py, L18–L69](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/algo/finetune.py#L18-L69)).

## 4. Turn the byte back into four floating-point proxies

**Main body.** Section 3.4, Eqs. (11)–(12) ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=5)), defines $W_p=s(W_z-t)$ to preserve the PTQ digits at initialization. At two bits $t=1.5$ and $s=(2/3)\sqrt{6/(m+n)}$ for an $m\times n$ projection.

The PTQ exporter rebuilds the seven projections with indexed buffers, copies the selected indices, scales and layer norms, then saves a model and tokenizer ([model/general_model.py, L61–L70](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/general_model.py#L61-L70), [model/general_model.py, L79–L112](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/general_model.py#L79-L112), [lib/linear/quantized_linear.py, L54–L63](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/linear/quantized_linear.py#L54-L63), [quantize/hfize.py, L47–L92](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantize/hfize.py#L47-L92)). The QAT converter starts from the original model and requires a single `model.safetensors` in the PTQ directory. Its replacement loop reads only names ending in `_proj`, so PTQ changes to normalization weights do not transfer through that loop ([scripts/create_qwen3_ckpt_from_quip.py, L156–L205](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L156-L205)).

The converter reads `SU` and `SV`, incorporates `Wscale` and balances the norms of the two vectors using a common geometric mean ([scripts/create_qwen3_ckpt_from_quip.py, L76–L96](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L76-L96)). Integer division and remainders recover four base-four digits, most significant first ([scripts/create_qwen3_ckpt_from_quip.py, L59–L64](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L59-L64)).

[scripts/create_qwen3_ckpt_from_quip.py, L107–L109](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L107-L109) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    xavier_zero_point = (max_var)/2
    xavier_scale = math.sqrt(out_features+in_features)/2
    weight = (weight - xavier_zero_point)/xavier_scale
```

The actual multiplier is $2/\sqrt{m+n}$, a factor $\sqrt{3/2}$ larger than the paper's. It still recovers the initial digits in exact arithmetic because the QAT forward pass undoes this same scaling before rounding.

The selected codebook maps to `hadamard_identical` ([scripts/create_qwen3_ckpt_from_quip.py, L124–L152](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L124-L152)). The converter takes the first diagonal element and first bias value from the PTQ projection ([scripts/create_qwen3_ckpt_from_quip.py, L111–L120](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/create_qwen3_ckpt_from_quip.py#L111-L120)). The weight generator then declares two scalars.

[model/lc_qat_linear.py, L85–L88](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L85-L88) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
        self.codebook_zero_point = nn.Parameter(torch.tensor(0.0, **factory_kwargs), requires_grad=False)
        self.codebook_scale = nn.Parameter(torch.tensor(1.0, **factory_kwargs), requires_grad=False)

        self.weight_scale = math.sqrt(out_features+in_features)/2
```

Thus the local module initializes these scalars with gradients disabled, while the proxies, `SU` and `SV` are trainable parameters ([model/lc_qat_linear.py, L139–L154](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L139-L154)). A training framework could change gradient flags. Even in that case this decoder lacks the off-diagonal entries of the paper's general $4\times4$ map.

## 5. Trace forward rounding and the actual gradient estimator

**Main body.** Figure 3 and Eqs. (5)–(8) ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=4)) separate hard discretization from affine decoding. Equations (9)–(10) ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=5)) define the differentiable gradient estimator. Section 4.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=6)) sets $\delta=1$ and $k=5$.

[model/lc_qat_linear.py, L55–L57](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L55-L57) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    ori_weight = weight_scale * weight + max_var/2
    w = DGEFunction.apply(ori_weight, max_var, 5.0, 3.0)
    w = codebook_scale*w + codebook_zero_point
```

The custom forward rounds and clamps to $[0,3]$ ([model/lc_qat_linear.py, L18–L27](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L18-L27)). The scalar affine map then decodes each digit. The module scales the input, applies a block Hadamard transform, multiplies by the reconstructed matrix, then transforms and scales the output ([lib/utils/matmul_had.py, L79–L95](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lib/utils/matmul_had.py#L79-L95)).

[model/lc_qat_linear.py, L161–L167](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L161-L167) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    def forward(self, inputs):
        inputs = inputs * self.SU
        inputs = matmul_hadU_cuda_blockwise(inputs)
        weight = self.code_generator.quant_weight(self.weight)
        outputs = F.linear(inputs, weight)
        outputs = matmul_hadU_cuda_blockwise(outputs)
        outputs = outputs * self.SV
```

This training path materializes the reconstructed weight for `F.linear`. Equation (8) instead moves the small matrix multiplication onto activation groups to expose an integer-weight multiplication.

[model/lc_qat_linear.py, L37–L48](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L37-L48) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
        q_idx = torch.floor(w).clamp(0, qmax)
        q_center = q_idx
        rel = w-q_center
        dy = power_derivative(rel, 1.0, k, power_clamp_max=power_clamp_max)
        grad = grad_output * dy

        grad_update_rate = 1.0
        grad_shape = grad.shape
        num_blocks = 128
        block_size = grad.numel() // num_blocks
        block_mask = (torch.rand(num_blocks, device=grad.device) < grad_update_rate).to(grad.dtype)
        grad_input =  grad.view(num_blocks, block_size) * block_mask.unsqueeze(1)
```

The local coordinate is $r=w-\mathrm{clip}(\lfloor w\rfloor,0,3)$. The multiplier is $\min(3, |2r-1|^{-0.8}/5)$ ([model/lc_qat_linear.py, L12–L15](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L12-L15)). The cap bounds the derivative at half-integers. The forward clamp does not enforce a zero backward gradient outside the digit range. The README describes stochastic masking ([README.md, L158–L166](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L158-L166)), but the local rate of 1.0 keeps every one of the 128 blocks. The separate `set_rate` method changes an instance attribute unused by this backward function ([model/lc_qat_linear.py, L103–L115](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/lc_qat_linear.py#L103-L115)).

## 6. Resolve the training command and token budget

**Main body.** Sections 4.3–4.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=6)) describe roughly four billion FineWeb tokens for foundation models, 16 A100s, 1,024 sequences per update and about 1,900 updates. Qwen3-1.7B uses a learning rate of $10^{-4}$.

The converter example writes under `Qwen3-1.7B-pretrain/init_ckpt`, the conversion shell script writes under `init_ckpt`, and the QAT launcher reads `Qwen3-1.7B/init_ckpt`. These paths need alignment ([README.md, L106–L115](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L106-L115), [convert_ckpt.sh, L3–L11](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/convert_ckpt.sh#L3-L11), [lc_qat_1.7B.sh, L8–L17](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lc_qat_1.7B.sh#L8-L17)). The launcher supplies the checkpoint and `qwen3_lcqat` model type to Swift. Importing the model package registers this type with Transformers, whose custom model replaces all seven block projections ([model/register.py, L6–L30](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/register.py#L6-L30), [model/__init__.py, L1–L10](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/__init__.py#L1-L10), [model/modeling_qwen3_vq.py, L20–L47](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/modeling_qwen3_vq.py#L20-L47)).

[configs/1.7B.yaml, L16–L20](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/configs/1.7B.yaml#L16-L20) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```yaml
max_steps: 8000
per_device_train_batch_size: 4
per_device_eval_batch_size: 1
learning_rate: 1e-4
gradient_accumulation_steps: 16
```

The launcher sets `NPROC_PER_NODE=2` despite the README's four-GPU description ([lc_qat_1.7B.sh, L1–L4](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lc_qat_1.7B.sh#L1-L4), [README.md, L130–L132](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/README.md#L130-L132)). Assuming one node, ordinary data parallelism and full 4,096-token packs, the nominal capacity is $2\times4\times16=128$ sequences per update, or 4,194,304,000 token positions in 8,000 updates. Four processes would double that number. The YAML sets a placeholder dataset, BF16, packing, ZeRO-3 and warmup-stable-decay scheduling ([configs/1.7B.yaml, L3–L13](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/configs/1.7B.yaml#L3-L13), [configs/1.7B.yaml, L25–L30](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/configs/1.7B.yaml#L25-L30)). The counts are arithmetic bounds for those configurations. The actual training data and token count behind the README's expanded eight-billion-token run remain unverified.

## 7. Distinguish dense evaluation from the packed CUDA path

**Main body.** Section 3.2 ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=4), [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26kc/wang26kc.pdf#page=5)) motivates a two-bit weight kernel. The repository has separate paths for evaluating reconstructed weights and measuring generation with packed weights.

The evaluation shell reads `$iter` under `set -u`, so it needs a checkpoint number in the environment ([lm_eval.sh, L3–L23](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/lm_eval.sh#L3-L23)). Its unpacker generates each effective weight, applies the two block transforms, folds both channel vectors into a dense matrix and exports a model using the reference configuration ([scripts/unpack_model.py, L19–L36](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/unpack_model.py#L19-L36), [scripts/unpack_model.py, L170–L196](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/scripts/unpack_model.py#L170-L196)). The six-task harness requests BF16 weights from that model.

Packing belongs to a separate compression class. Its save method converts projection proxies back to digits, stores original shapes and packs the digits into bytes ([model/modeling_qwen3_vq.py, L50–L62](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/modeling_qwen3_vq.py#L50-L62), [model/modeling_qwen3_vq.py, L89–L108](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/modeling_qwen3_vq.py#L89-L108)). Its ordinary reload path can recover floating-point proxies ([model/modeling_qwen3_vq.py, L111–L148](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/modeling_qwen3_vq.py#L111-L148)). The training launcher selects the other registered class. The commands above do not demonstrate an automatic transition from a Swift checkpoint to this packed export.

[model/compress_utils.py, L16–L19](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/compress_utils.py#L16-L19) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
    packed = (flat_tensor[:, 0] << 6) | \
             (flat_tensor[:, 1] << 4) | \
             (flat_tensor[:, 2] << 2) | \
             (flat_tensor[:, 3])
```

For example, digits $(0,1,2,3)$ occupy byte $0\times64+1\times16+2\times4+3=27$. The CUDA model remaps byte-valued weight keys to `Qint` and maps the two codebook scalars to buffers. It assigns the embedding weights to the language head and loads strictly ([model/hadaquant_infer_model.py, L82–L125](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L82-L125), [model/hadaquant_infer_model.py, L244–L263](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L244-L263)). It selects an implementation using the number of input rows after flattening batch and sequence dimensions.

[model/hadaquant_infer_model.py, L194–L205](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L194-L205) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```python
        x = _hq_fused_su_had128(x.contiguous(), self.SU)

        if M <= _GEMV_THRESHOLD:
            out = _hq_fused_dequant_gemv(x, self.Qint, self._cb_s, self._cb_z)
        else:
            if self._cached_w is not None:
                out = F.linear(x, self._cached_w)
            else:
                w = _hq_dequant_weight(self.Qint, self._cb_s, self._cb_z)
                out = F.linear(x, w)

        out = _hq_fused_had128_sv(out.contiguous(), self.SV)
```

With the default threshold of eight, one-token decoding at batch one takes the fused matrix-vector path. A prompt longer than eight tokens at that same batch size takes the dense path, using a cached or freshly dequantized matrix ([quantized_infer.sh, L5–L9](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.sh#L5-L9), [model/hadaquant_infer_model.py, L12–L14](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L12-L14), [model/hadaquant_infer_model.py, L168–L192](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L168-L192)). The packed extension reads four weights per byte in the same order as the exporter ([model/hadaquant_infer_model.py, L42–L54](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/model/hadaquant_infer_model.py#L42-L54), [hadaquant/csrc/v1_cuda.cpp, L20–L40](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/hadaquant/csrc/v1_cuda.cpp#L20-L40)).

[hadaquant/csrc/v1_cuda_kernel.cu, L172–L175](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/hadaquant/csrc/v1_cuda_kernel.cu#L172-L175) · commit `eaa14a5a6b978924ea3809782dab140f2af42c82`

```cuda
    out[0] = cb_scale * (float)((byte_val >> 6) & 3) + cb_zero;
    out[1] = cb_scale * (float)((byte_val >> 4) & 3) + cb_zero;
    out[2] = cb_scale * (float)((byte_val >> 2) & 3) + cb_zero;
    out[3] = cb_scale * (float)( byte_val        & 3) + cb_zero;
```

The kernel uses the scalar map inline, multiplying decoded values by BF16 activations with floating-point accumulation ([hadaquant/csrc/v1_cuda_kernel.cu, L204–L245](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/hadaquant/csrc/v1_cuda_kernel.cu#L204-L245), [hadaquant/csrc/v1_cuda_kernel.cu, L409–L427](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/hadaquant/csrc/v1_cuda_kernel.cu#L409-L427)). Timing encloses tokenization, prefill, decoding and text conversion. Cache warming for weights depends on the requested batch size, while kernel selection in the layer uses flattened rows ([quantized_infer.py, L105–L140](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.py#L105-L140), [quantized_infer.py, L157–L166](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.py#L157-L166), [quantized_infer.py, L197–L220](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.py#L197-L220), [quantized_infer.py, L238–L265](https://github.com/AI9Stars/UniSVQ/blob/eaa14a5a6b978924ea3809782dab140f2af42c82/quantized_infer.py#L238-L265)). A batch-one run can therefore include both kernel paths.

**Verification limits.** The source and quoted ranges were checked at the pinned revision. The scale comparison, packing example and nominal token counts are independent arithmetic. No downloaded project code, Swift training, model conversion, task evaluation or CUDA kernel was executed. The launch files contain local path placeholders. Their static structure establishes the released variant's operations and leaves its end-to-end performance unverified.
