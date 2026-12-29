# ResQ | Reserve eight bits for the directions that carry the most activation energy

**Utkarsh Saxena, Sayeh Sharify, Kaushik Roy and Xin Wang.** *ResQ: Mixed-Precision Quantization of Large Language Models with Low-Rank Residuals*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf)

[§4.1, Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=3) splits an orthogonal basis into $U=[U_l,U_h]$. An input with $d$ features sends its last $r$ projected coordinates to the higher precision grid. [Eqs. (3)–(4) and Figure 2, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=4) split the weights on the corresponding input axis. Before rounding, $(XU_l)(U_l^\top W)+(XU_h)(U_h^\top W)=XW$. Keeping both products preserves the full dimension. The low rank refers to the width of the high-precision term. With $r=d/8$, four bits for the majority and eight for the suffix average 4.5 bits per coefficient, excluding scales, padding and exceptions.

**Execution path.** [The README](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/README.md#L31-L40) of [utkarsh-dmx/project-resq at `cb87d0d059455858daaa66f7410da4afebee978a`](https://github.com/utkarsh-dmx/project-resq/tree/cb87d0d059455858daaa66f7410da4afebee978a) calls `0_get_basis.sh` then `2_eval_ptq.sh`. The local checkout is `ptq/codebases/project-resq`. The README names Llama-3.2-3B, while [the basis command](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/0_get_basis.sh#L8-L19) and the evaluation command both select 1B.

[fake_quant/2_eval_ptq.sh, L10–L21](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/2_eval_ptq.sh#L10-L21) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```bash
torchrun --nnodes=1 --nproc_per_node=1 --master_port=24544 ptq.py \
--input_model meta-llama/Llama-3.2-1B \
--per_device_eval_batch_size 1 \
--model_max_length 2048 \
--fp16 False \
--bf16 True \
--w_bits 16 \
--a_bits 4 \
--k_bits 4 \
--v_bits 4 \
--high_bits 8 \
--low_bits 2 \
```

**The main reproduction difference is the weight precision.** [Table 1, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=6) and [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=7) describe mixed 4/8-bit weights with GPTQ. The command keeps weights in BF16 and simulates mixed precision on activations, keys and values. [The remaining flags](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/2_eval_ptq.sh#L22-L35) enable asymmetric activation and cache grids, set `high_fraction=0.125` and leave `low_fraction=0`. Thus the optional two-bit group is empty. The weight branch below explains where the paper's setting would enter.

## 1. Collect features at the points where the projections will act

**Main body.** [§4.2, Eqs. (6)–(7) and Theorem 4.2, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=4) motivate retaining directions with large $\|XP_h\|_F$. Under the stated normality assumption, increasing the energy in that subspace lowers the activation error bound. The implementation estimates second moments on calibration data. [Appendix C, p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15) distinguishes the 512 projection samples from the 128 used for GPTQ.

**Released code.** [The ResQ entry](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L860-L865) loads [an FP32 causal model and tokenizer](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L293-L335), folds norm scales and disables caching. [The data dispatcher](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/data_utils.py#L165-L176) routes the script's 512 samples of length 2,048 to [random windows of concatenated WikiText-2 training text](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/data_utils.py#L37-L50). [The catcher](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L350-L386) intercepts the inputs to the first decoder block. [Hooks](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L529-L561) capture the inputs of the query, up and down projections and outputs of Q, K and V. [Layer replay](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L584-L628) reshapes the heads and explicitly applies rotary position embeddings to Q and K before estimating the key statistics.

[fake_quant/get_basis.py, L647–L653](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L647-L653) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
                    H_mlp[i] += torch.sum(
                        input_up_proj.double().mT @ input_up_proj.double(), dim=0
                    ).to(cov_device)  # shape : [hidden_dim, hidden_dim]

                    H_attn[i] += torch.sum(
                        input_qkv_proj.double().mT @ input_qkv_proj.double(), dim=0
                    ).to(cov_device)  # shape : [hidden_dim, hidden_dim]
```

[fake_quant/get_basis.py, L654–L660](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L654-L660) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
                    H_value[i] += torch.sum(
                        value_states.double().mT @ value_states.double(), dim=0
                    ).to(cov_device)  # shape : [num_heads, head_dim, head_dim]

                    H_key_pos[i] += torch.sum(
                        key_states_pos.double().mT @ key_states_pos.double(), dim=(0)
                    ).to(cov_device)  # shape : [num_kv_heads, head_dim, head_dim]
```

**Comparison.** The paper writes $XX^\top$ in its discussion of covariance. Given its $n\times d$ input convention, the feature-space eigenvectors belong to $X^\top X$. The code takes that second product in double precision, without subtracting a feature mean. It uses post-RoPE keys for the key basis and unrotated value outputs for the value basis. [The down-projection statistic](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L662-L680) pools chunks of width 256. The code removes the hooks and swaps the input and output buffers to advance to the next block.

## 2. Sort directions once, then rotate inside each precision group

**Main body.** [§4.2, Eq. (5) and Figure 3, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=4) factor $U=P\,\mathrm{diag}(R_l,R_h)$. Ascending eigenvalue order puts the most energetic directions at the end. Random orthogonal mixing spreads outliers inside each group while preserving its total energy.

**Released code.** The `full_shared` branch pools attention and MLP inputs across layers and tokens for a single residual-stream basis.

[fake_quant/get_basis.py, L736–L743](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L736-L743) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        elif "full_shared" in rotation_granularity.lower():
            # eigen decomposition of attn and mlp
            eval_attn_mlp, evec_attn_mlp = perform_eigen_decomp(
                (H_attn.sum(0) + H_mlp.sum(0)) / (2 * nbatches * nlayers * seqlen)
            )

            basis_dict["config"] = "full_shared_rotation"
            basis_dict["attn_mlp"] = evec_attn_mlp.cpu()
```

[The other decompositions](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L748-L768) yield one value basis per KV head per layer, a single post-RoPE key basis averaged across KV heads per layer and a down-projection basis per layer. [The head loop](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L828-L846) and the shared case add 1% of the mean diagonal to every diagonal element. This shifts the eigenvalues equally and preserves eigenspaces in exact arithmetic.

[fake_quant/get_basis.py, L848–L855](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L848-L855) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        H = Cov_matrix
        damp = 0.01 * torch.mean(torch.diag(H))
        diag = torch.arange(H.shape[-1]).to(device=H.device)
        H[diag, diag] = H[diag, diag] + damp
        X = torch.linalg.eigh(H.to(torch.float64))
        index = torch.argsort(X[0])
        eval = X[0][index]
        evec = X[1][:, index]
```

[The widths](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L397-L409) are integer fractions of the hidden dimension or head width. Separate random matrices for the [hidden groups](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L449-L466) and [head groups](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L469-L486) come from Gaussian QR with sign correction.

[fake_quant/utils/hadamard_utils.py, L154–L157](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/hadamard_utils.py#L154-L157) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
    random_matrix = torch.randn(size, size, dtype=torch.float64).to(device)
    q, r = torch.linalg.qr(random_matrix)
    q *= torch.sign(torch.diag(r)).unsqueeze(0)
    return q
```

**Artifact boundary.** [The filenames and existence checks](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L489-L528) separate the random rotations `R` from the eigenvectors `U` and eigenvalues `E`. [The basis writer](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/get_basis.py#L815-L825) skips an existing basis. The two paths in the evaluation command select `R` and `U` directly. The file called `U` therefore supplies the paper's $P$ before mixing. The names omit the seed and sequence length, so changing either while keeping the directory can reuse old matrices.


## 3. Fold the residual-stream transform into the model

**Main body.** [§4.3 and Figure 4a, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=5) carry the residual stream in one common coordinate system. [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=7) specifies a single $U_A$ for all layers. The output of a residual addition then stays in the same basis as both inputs.

**Released code.** [The evaluation driver](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/ptq.py#L291-L318) loads [the local Llama implementation](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/ptq.py#L15-L20) in BF16. For tied embeddings it turns off tying and [copies the embedding weights into the head](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/ptq.py#L333-L341) before transformation. [Norm fusion](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/fuse_norm_utils.py#L51-L92) mean-centers each embedding vector, [absorbs the norm gains](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/fuse_norm_utils.py#L15-L26) into the adjoining linear weights and resets the gains to ones. This embedding centering is a separate change to the inputs. The orthogonal identity in §4.1 alone does not prove that the entire preprocessing preserves the original logits.

[fake_quant/eval_utils/main.py, L25–L32](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L25-L32) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
    if not args.rotate_mode == "none":
        fuse_norm_utils.fuse_layer_norms(model)
        if args.rotate_mode == "resq" or args.rotate_mode == "quik":
            rotation_utils.fuse_basis_to_model(model, args)
        else:
            rotation_utils.rotate_model(model, args)
        if args.rotate_mode == "resq" or args.rotate_mode == "quik":
            rotation_utils.rearrange_columns(model, args, False)
```

[Shared-mode dispatch](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L304-L313) loads [the pooled basis and both hidden rotations](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L378-L395). The zero-length third group makes `R1_0` null.

[fake_quant/eval_utils/rotation_utils.py, L397–L404](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L397-L404) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        R1 = torch.block_diag(R1_1, R1_2)
        R1_0 = R_dict["R1_0"]
        if R1_0 is not None:
            R1 = torch.block_diag(R1_0.cuda().to(torch.float64), R1)
        
        

        U_attn = torch.matmul(U_attn, R1)
```

[The embedding](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L59-L64) and [output head](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L136-L141) both right-multiply their stored weights by $U_A$. PyTorch stores a linear weight as output by input, transposed relative to Eq. (3). Thus the Q/K/V and [up/gate inputs](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L96-L102) use $W_{\rm torch}U_A$.

[fake_quant/eval_utils/rotation_utils.py, L78–L81](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L78-L81) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
    for W in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]:
        dtype = W.weight.dtype
        W_ = W.weight.to(device="cuda", dtype=torch.float64)
        W.weight.data = torch.matmul(W_, R1).to(device="cpu", dtype=dtype)
```

[Attention output](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L84-L93) and [MLP output](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L105-L111) instead use $U_A^\top W_{\rm torch}$. The fused products run in double precision and return to the stored dtype. This accounts for both sides of the basis change without inserting an explicit matrix multiply at each residual boundary.

## 4. Align the head-local value coordinates and the output projection

**Main body.** [§4.3 and Figure 4b, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=5) apply $U_B$ on the output of V and compensate on the input of O. The attention probabilities mix tokens, so the value feature transform can pass through that sum.

**Released code.** [Each layer loads its own stack of value bases](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L408-L421). The supplied rotation filename takes the branch for untrained rotations, which reuses the two head-size blocks across layers.

[fake_quant/eval_utils/rotation_utils.py, L429–L435](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L429-L435) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
            else:
                R2_1 = R_dict["R2_1"].cuda().to(torch.float64)
                R2_2 = R_dict["R2_2"].cuda().to(torch.float64)
                R2 = torch.block_diag(R2_1, R2_2)
                R2_0 = R_dict["R2_0"]
                if R2_0 is not None:
                    R2 = torch.block_diag(R2_0.cuda().to(torch.float64), R2)
```

[The composition and fusion calls](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L438-L446) form `U_value @ R2` and [pass the result to both linears](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L165-L175). [The value-side loop](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/hadamard_utils.py#L221-L245) rotates each KV head separately. [The O-side loop](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/hadamard_utils.py#L246-L265) repeats the appropriate inverse transpose for the query heads that share a KV head.

**Layout detail.** After fusion, [the per-layer rearrangement](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L522-L537) gathers [the high-precision suffix of every head](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L239-L257) into one contiguous suffix of the O weight. This allows the same column cutoff used by GPTQ on ordinary residual-stream inputs.

[fake_quant/eval_utils/rotation_utils.py, L259–L266](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L259-L266) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
    remaining_columns = all_columns[mask]
    new_column_order = torch.cat((columns_to_beginning, remaining_columns, columns_to_end))
    permutation_matrix = torch.eye(in_dim)[:, new_column_order]

    # rearrange weights of o_proj
    if not training:
        Wo = o_proj.weight.data
        o_proj.weight.data = Wo[:, new_column_order]
```

[The attention module stores the indices](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L269-L272) and [passes them to the output projection](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/modeling_llama_2.py#L782-L797). At runtime the activation wrapper quantizes in the original head layout first, then applies the identical permutation. A permutation before headwise range fitting would group different features together.

[fake_quant/utils/quant_utils.py, L424–L430](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L424-L430) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        if self.quantizer.bits < 16:  # Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        if column_order is not None:
            x = x[..., column_order]
```

## 5. Locate the weight quantizer that the example bypasses

**Main body.** [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=7) calls for per-channel symmetric GPTQ after projection fusion. [Figure 4c, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=5) makes the down projection uniformly low precision. [Appendix C, p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15) specifies four bits there.

**Released code.** The script's 16-bit setting skips [the entire weight branch](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L49-L77), including `--w_clip`, load and save. For a four-bit request without a saved model, [the defaults](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/process_args.py#L116-L157) select GPTQ with 128 samples, no groups or activation reordering and 1% damping.

[fake_quant/eval_utils/main.py, L60–L68](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L60-L68) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        elif not args.w_rtn:  # GPTQ Weight Quantization
            trainloader = data_utils.get_wikitext2(
                nsamples=args.nsamples,
                seed=args.seed,
                model=model_args.input_model,
                seqlen=2048,
                eval_mode=False,
            )
            quantizers = gptq_utils.gptq_fwrd(model, trainloader, "cuda", args)
```

[GPTQ recaptures hidden states](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L265-L315) from a fresh loader. It [visits K/V/Q together, O, up/gate together, then down](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L317-L354). [The inclusion list](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L356-L394) gives the first six projections a mixed split and leaves down uniform. The row grids have separate scales for the main group and the high suffix.

[fake_quant/eval_utils/gptq_utils.py, L132–L137](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L132-L137) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        if mp:
            W_l, W_m, W_h = W[:, :low_dim], W[:, low_dim:high_dim], W[:, high_dim:]
            if not self.quantizer.ready():
                self.quantizer.find_params(W_m)
            if not self.high_quantizer.ready() and self.high_bits_length !=0:
                self.high_quantizer.find_params(W_h)
```

The optional [clipping search](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L513-L539) scores candidate ranges by a sum of absolute errors raised to [the default power 2.4](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L464-L480), even though its switch is called `mse`. The [input Gram](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L100-L118) and [damped inverse factor](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L167-L195) span the complete input dimension. The bit decision changes at the boundary, while [error compensation](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L220-L240) continues into later columns and blocks.

[fake_quant/eval_utils/gptq_utils.py, L211–L216](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L211-L216) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
                if mp and (i1+i) >= high_dim:
                    q = self.high_quantizer.quantize(w.unsqueeze(1)).flatten()
                elif mp and (i1+i) < low_dim:
                    q = self.low_quantizer.quantize(w.unsqueeze(1)).flatten()
                else:
                    q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
```

[Hooks and layer replay](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/gptq_utils.py#L405-L456) refresh the statistics for each projection group and propagate the updated block's outputs. The wrapper already exists, but [activation quantization is configured after the weight pass](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L75-L103). These details explain the paper's possible weight path. They cannot turn the checked-in evaluation command into a measurement of 4.5-bit weights.


## 6. Fit separate activation ranges and keep the FFN exception

**Main body.** [§3, Eq. (1), p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=3) describes quantization followed by reconstruction. [§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=7) specifies asymmetric per-token activations and per-head cache values.

**Released code.** [The wrapper constructor](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L342-L355) gives each linear an input and output quantizer, [initially at 16 bits](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L137-L142). The default [activation group size of −1](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/process_args.py#L90-L106) means one token at a time. [The value output and O input](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L93-L137) instead group by the derived head dimension, even though the command also passes `--v_groupsize`. A 64-wide head has 56 ordinary coordinates and eight higher-precision ones. The language-model head skips input quantization.

[Grouped ranges](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L245-L281) use the observed minima and maxima of each slice. [Ungrouped ranges](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L283-L330) also include zero. For each asymmetric grid the implementation rounds $-x_{\min}/s$ to an integer zero point. This differs slightly from using the real minimum as the offset in Eq. (1).

[fake_quant/utils/quant_utils.py, L106–L108](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L106-L108) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        else:
            q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
        return scale * (q - zero)
```

[fake_quant/utils/quant_utils.py, L178–L183](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L178-L183) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        else:
            x = AsymSTEQuantize.apply(x_m, self.scale, self.zero, self.maxq)

            if self.high_bits_length != 0:
                x_h = AsymSTEQuantize.apply(x_h, self.scale_h, self.zero_h, self.maxq_h)
                x = torch.cat([x, x_h], dim=-1).to(x_dtype)
```

**The down projection.** [Figure 4c, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=5) places $U_D$ after the nonlinearity. [The ordinary Llama MLP path](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/modeling_llama_2.py#L355-L359) sends the product of the activated gate and up projection into the down wrapper. The shared path [passes a null `R4`](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L440-L446), selects [an offline Hadamard transform of the input axis of the weight](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L127-L130) and [enables the online transform](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L35-L43). The down basis stored during calibration plays no part in this branch.

[fake_quant/utils/quant_utils.py, L390–L396](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L390-L396) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        if self.online_full_had:
            if self.fp32_had:  # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(
                    x_dtype
                )
            else:  # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
```

[The CUDA helper](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/hadamard_utils.py#L165-L176) normalizes by the square root of the full width. [The down-layer configuration](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L149-L165) zeros both special widths. With [the INT8 override off](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/process_args.py#L161-L165), the input uses a uniform four-bit grid after the transform. The weight still follows the global 16-bit setting.

## 7. Project after RoPE and quantize the key a second time

**Main body.** [§4.3, Eq. (8), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=5) preserves the attention dot product by multiplying Q and K by the same orthogonal $U_C$ after RoPE. [Implementation details, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=7) give the runtime projection matrix and its inputs eight bits. This intermediate step matters when interpreting the 16-bit query in [Appendix C, p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=15).

**Released code.** [The key branch](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L168-L196) selects `apply_rotary_pos_emb` and computes the group widths from the head dimension. It [constructs the same block-diagonal head rotation](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L199-L207) used for V, now with the layer's post-RoPE key basis.

[fake_quant/eval_utils/main.py, L208–L214](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L208-L214) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
                    k_rotation = U_cpk[f"layer.{idx}.self_attn.key_pos"].cuda()
                    k_rotation = torch.matmul(k_rotation, R2)
                    quantizer = quant_utils.WeightQuantizer()
                    quantizer.configure(8)
                    quantizer.find_params(k_rotation)
                    k_rotation = quantizer.quantize(k_rotation)
                    k_had = False
```

The projection uses [the weight quantizer's global symmetric defaults](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L464-L505). [The wrapper installation](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/main.py#L218-L225) intercepts [the rotary call inside attention](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L637-L656). It [sets an eight-bit input quantizer](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L579-L593) and [calls the original RoPE function first](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L595-L601).

[fake_quant/eval_utils/rotation_utils.py, L602–L609](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L602-L609) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
            self.pre_rotation_quantizer.find_params(q)
            q = self.pre_rotation_quantizer(q).to(dtype)
            q = torch.matmul(q, self.k_rotation.to(q))
            self.pre_rotation_quantizer.free()

            self.pre_rotation_quantizer.find_params(k)
            k = self.pre_rotation_quantizer(k).to(dtype)
            k = torch.matmul(k, self.k_rotation.to(k))
```

[fake_quant/eval_utils/rotation_utils.py, L623–L630](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L623-L630) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        else:  # head-wise quantization
            per_head_k = k.contiguous().view(-1, head_dim)
            self.k_quantizer.find_params(per_head_k)
            k = (
                self.k_quantizer(per_head_k)
                .reshape((bsz, num_heads, seq_len, head_dim))
                .to(q)
            )
```

**Comparison.** Q reaches the dot product as a floating-point tensor carrying error from the eight-bit inputs and projection matrix. Only K gets a second, mixed 4/8-bit rounding pass. Eq. (8) holds for the exact orthogonal matrix, while rounding its entries can break exact orthogonality. [The head-width checks](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L550-L567) require a power of two and accept either the head width or −1. [The latter branch raises immediately](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/rotation_utils.py#L611-L615). The example sets 64 explicitly.

## 8. Separate numerical evaluation from the packed inference claim

**Main body.** [§5.2, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=7) evaluates perplexity and zero-shot tasks. [§5.3, p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/saxena25b/saxena25b.pdf#page=8) describes offline INT4/INT8 weights, a fused online quantizer, CUTLASS matrix products and packed KV storage.

**Released code.** [The linear wrapper](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/quant_utils.py#L440-L448) calls the wrapped module and applies any output quantizer to its result. V therefore arrives at attention already rounded and reconstructed. In [the SDPA path](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/modeling_llama_2.py#L727-L765), the optional cache receives the transformed K and V before KV heads are repeated. The tensors retain the model dtype.

[fake_quant/eval_utils/modeling_llama_2.py, L757–L765](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/eval_utils/modeling_llama_2.py#L757-L765) · commit `cb87d0d059455858daaa66f7410da4afebee978a`

```python
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
```

[The driver](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/ptq.py#L339-L363) calls [WikiText-2 evaluation with caching disabled](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/ptq.py#L159-L176). It [drops the incomplete final window](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/eval_utils.py#L36-L44), [replays blocks and exponentiates the mean shifted-token loss](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/eval_utils.py#L105-L139), then restores the cache setting. [The evaluation harness](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/ptq.py#L194-L220) receives the task list with [zero examples by default](https://github.com/utkarsh-dmx/project-resq/blob/cb87d0d059455858daaa66f7410da4afebee978a/fake_quant/utils/process_args.py#L278-L281).

**Evidence boundary.** The supplied path exercises rounding, dequantization and the online Hadamard operation. Its ordinary dense module calls and reconstructed cache tensors do not demonstrate packed storage or the pair of integer GEMMs in §5.3. This is a static source trace. No model, benchmark or hardware kernel was run.
