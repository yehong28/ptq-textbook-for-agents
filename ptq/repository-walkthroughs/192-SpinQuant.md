# 192 · SpinQuant: LLM Quantization with Learned Rotations

[ICLR 2025 manuscript](https://openreview.net/pdf?id=ogO6DGE6FZ) · [Local manuscript text](https://openreview.net/pdf?id=ogO6DGE6FZ) · [facebookresearch/SpinQuant at `8f47aa3f00e8662caf1a484153920a07e5281c3a`](https://github.com/facebookresearch/SpinQuant/tree/8f47aa3f00e8662caf1a484153920a07e5281c3a)

## Fit two changes of basis before fitting the weights

[Section 3.2, Eq. 2, p. 5](https://openreview.net/pdf?id=ogO6DGE6FZ#page=5) chooses orthogonal matrices to minimize the task loss of a quantized model on calibration tokens. The pretrained parameters remain fixed. In exact arithmetic the paired rotations preserve the underlying linear maps. Once a tensor is rounded, its rotated coordinates affect the grid and which errors survive cancellation. The choice of quantizers present while learning the rotations is therefore part of the objective.

[Section 4.1, p. 6](https://openreview.net/pdf?id=ogO6DGE6FZ#page=6) specifies two calibration problems. The first learns rotations with the weights at 16 bits. The second uses GPTQ to discretize the rotated weights. The repository gives a general four-bit command at [README.md L51–52](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/README.md#L51-L52) and the more specific GPTQ recipe at [README.md L72–73](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/README.md#L72-L73). For Llama 2 7B the latter passes 16, 4, 4 to the first script and 4, 4, 4 to the second. Their path placeholders must refer to the same rotation file.

[scripts/10_optimize_rotation.sh L21–30](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/10_optimize_rotation.sh#L21-L30)

```bash
--learning_rate 1.5 \
--weight_decay 0. \
--lr_scheduler_type "cosine" \
--gradient_checkpointing True \
--save_safetensors False \
--max_steps 100 \
--w_bits $2 \
--a_bits $3 \
--k_bits $4 \
--v_bits $4 \
```

The last positional argument controls both key and value widths. The launcher enables asymmetric activation and cache grids, clipping for the weight quantizer and cache groups of 128 ([scripts/10_optimize_rotation.sh L31–36](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/10_optimize_rotation.sh#L31-L36)). During this first stage the weight option is dormant because of the following guard.

[train_utils/main.py L36–37](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/main.py#L36-L37)

```python
    if args.w_bits < 16:
        quantizers = rtn_utils.rtn_fwrd(model, "cuda", args)
```

## Separate normalization fusion from the orthogonal identity

[Section 3.1, pp. 4–5](https://openreview.net/pdf?id=ogO6DGE6FZ#page=4) rotates residual rows from $X$ to $XR_1$. A linear projection with stored weight $W$ computes $XW^\top$. Replacing the reader by $WR_1$ gives $XR_1R_1^\top W^\top=XW^\top$. A projection writing to the residual instead uses $R_1^\top W$, so the new output is the original one multiplied on the right by $R_1$. Both terms of each residual addition now use the same coordinates.

A learned diagonal RMS normalization gain generally fails to commute with a rotation. The preparation step at [train_utils/main.py L21–34](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/main.py#L21-L34) first folds each gain into the input columns of the following matrices ([utils/fuse_norm_utils.py L23–26](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/fuse_norm_utils.py#L23-L26)). The attention input projections and the MLP gate and up projections receive the appropriate gains. The normalization weights are reset to ones and the final gain is absorbed by the head ([utils/fuse_norm_utils.py L49–74](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/fuse_norm_utils.py#L49-L74)).

[utils/fuse_norm_utils.py L42–45](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/fuse_norm_utils.py#L42-L45)

```python
    # Embedding fusion
    for W in [model.model.embed_tokens]:
        W_ = W.weight.data.double()
        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)
```

The same helper also subtracts the mean of each token embedding. That extra operation is independent of the orthogonal cancellation argument. For instance the embedding $(1,1)$ becomes $(0,0)$, which changes its norm. The invariance proof for $R_1$ applies relative to the prepared network. By itself it supplies no equivalence guarantee between this centered model and arbitrary uncentered embeddings.

[optimize_rotation.py L69–79](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L69-L79)

```python
    model = prepare_model(ptq_args, model)
    for param in model.parameters():
        param.requires_grad = False
    R1 = random_hadamard_matrix(model.config.hidden_size, "cuda")
    model.R1 = RotateModule(R1)
    for i in range(model.config.num_hidden_layers):
        # Each head dim = 128 for Llama model
        R2 = random_hadamard_matrix(
            model.config.hidden_size // model.config.num_attention_heads, "cuda"
        )
        model.model.layers[i].self_attn.R2 = RotateModule(R2)
```

The order keeps the new matrices trainable after freezing the existing parameters. Each rotation is stored as a float32 parameter ([optimize_rotation.py L30–33](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L30-L33)), while the base model here is loaded in bfloat16 ([scripts/10_optimize_rotation.sh L15–19](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/10_optimize_rotation.sh#L15-L19), [optimize_rotation.py L59–67](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L59-L67)). The hidden-size matrix is global. Each layer gets one head-size matrix shared across its heads. The training model rotates the embedding and undoes that basis change at the model output ([train_utils/modeling_llama_quant.py L1088–1094](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L1088-L1094), [train_utils/modeling_llama_quant.py L1377–1386](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L1377-L1386)).

## What can move through attention?

[Figure 5, p. 5](https://openreview.net/pdf?id=ogO6DGE6FZ#page=5) exploits a distinction between token and feature dimensions. With fixed attention probabilities $P$, the transformed values satisfy $P(VR_2)=(PV)R_2$. The output projection can undo this rotation head by head. The attention calls show which projections receive the extra matrix.

[train_utils/modeling_llama_quant.py L460–462](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L460-L462)

```python
        query_states = self.q_proj(hidden_states, R1)
        key_states = self.k_proj(hidden_states, R1)
        value_states = self.v_proj(hidden_states, R1, R2=self.R2.weight)
```

[train_utils/modeling_llama_quant.py L538–538](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L538-L538)

```python
        attn_output = self.o_proj(attn_output, R1, R2=self.R2.weight, transpose=True)
```

During optimization the weight is rebuilt inside the differentiable linear operation. The two residual cases use opposite sides of the stored matrix.

[train_utils/quant_linear.py L22–31](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/quant_linear.py#L22-L31)

```python
        if R1 is not None:
            dtype = self.weight.dtype
            if not transpose:
                weight = (self.weight.to(torch.float64) @ R1.to(torch.float64)).to(
                    dtype
                )
            else:
                weight = (R1.T.to(torch.float64) @ self.weight.to(torch.float64)).to(
                    dtype
                )
```

For the value projection the routine transposes, partitions the new last dimension into head-sized slices, right-multiplies each slice by $R_2$, then transposes back. For the output projection it partitions the input dimension directly ([train_utils/quant_linear.py L32–48](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/quant_linear.py#L32-L48)). Conversion through float64 protects the products, but returning to the weight dtype still incurs rounding. In the 16-bit weight recipe the optional quantizer at [train_utils/quant_linear.py L51–56](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/quant_linear.py#L51-L56) has no RTN calibration from the preparation branch above.

Two fixed transforms remain online. For $R_3$, the wrapper is attached after the rotary-position call ([train_utils/main.py L85–101](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/main.py#L85-L101)). It applies the same normalized Hadamard to queries and keys so their dot products agree before rounding.

[train_utils/apply_r3_r4.py L76–80](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/apply_r3_r4.py#L76-L80)

```python
    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        q = (HadamardTransform.apply(q.float()) / math.sqrt(q.shape[-1])).to(dtype)
        k = (HadamardTransform.apply(k.float()) / math.sqrt(k.shape[-1])).to(dtype)
```

For the supplied head width the cache branch flattens per head, finds a key grid and restores the head layout ([train_utils/apply_r3_r4.py L92–101](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/apply_r3_r4.py#L92-L101)). The value projection has its own output quantizer grouped by head width. The output projection input also uses that width, and the language-model head input stays at 16 bits ([train_utils/main.py L58–80](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/main.py#L58-L80)). For $R_4$ the down-projection weight receives the compensating transform at [train_utils/apply_r3_r4.py L24–29](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/apply_r3_r4.py#L24-L29). Its runtime input is transformed before the activation grid is fitted and applied ([utils/quant_utils.py L249–255](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py#L249-L255), [utils/quant_utils.py L283–295](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py#L283-L295)). This places the rotation after the nonlinear gate, where a general basis change cannot simply commute through the elementwise product.

## What one rotation step does

The driver takes WikiText-2 training text and groups up to 2,048 tokens per block ([optimize_rotation.py L94–102](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L94-L102)). The dataset copies the token IDs as labels ([utils/data_utils.py L90–103](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/data_utils.py#L90-L103)), and the causal model shifts logits and targets for cross-entropy ([train_utils/modeling_llama_quant.py L1409–1418](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L1409-L1418)).

[optimize_rotation.py L104–109](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L104-L109)

```python
    trainable_parameters = [model.R1.weight] + [
        model.model.layers[i].self_attn.R2.weight
        for i in range(model.config.num_hidden_layers)
    ]
    model.seqlen = training_args.model_max_length
    optimizer = SGDG(trainable_parameters, lr=training_args.learning_rate, stiefel=True)
```

The optimizer is passed to the trainer at [optimize_rotation.py L115–126](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L115-L126). Eight processes, a local batch of one and 100 steps give 800 example positions under one update per distributed batch ([scripts/10_optimize_rotation.sh L10–26](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/10_optimize_rotation.sh#L10-L26)). That arithmetic does not establish 800 unique examples. The main text in [§4.1, p. 6](https://openreview.net/pdf?id=ogO6DGE6FZ#page=6) specifies linear decay from 1.5 to zero. The launcher requests cosine decay. Even the scheduled rate is only an upper bound on the implemented step.

The optimizer normalizes rows, takes the manifold branch for square matrices and occasionally applies a QR retraction when a random integer from 1 through 101 equals one ([train_utils/optimizer.py L133–148](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L133-L148)). The default momentum is zero ([train_utils/optimizer.py L88–96](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L88-L96)). In transposed storage the proposed direction is then the negative transposed gradient.

[train_utils/optimizer.py L158–168](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L158-L168)

```python
                    V = param_state["momentum_buffer"]
                    V = momentum * V - g.t()
                    MX = torch.mm(V, unity)
                    XMX = torch.mm(unity, MX)
                    XXMX = torch.mm(unity.t(), XMX)
                    W_hat = MX - 0.5 * XXMX
                    W = W_hat - W_hat.t()
                    t = 0.5 * 2 / (matrix_norm_one(W) + episilon)
                    alpha = min(t, lr)

                    p_new = Cayley_loop(unity.t(), W, V, alpha)
```

The subtraction produces a skew-symmetric matrix. The cap uses the largest absolute column sum ([train_utils/optimizer.py L26–30](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L26-L30)), so a large projected gradient reduces the step below the scheduled rate. The implementation approximates the inverse in [Eqs. 3–4, pp. 5–6](https://openreview.net/pdf?id=ogO6DGE6FZ#page=6) by iteration.

[train_utils/optimizer.py L33–39](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L33-L39)

```python
def Cayley_loop(X, W, tan_vec, t):  #
    [n, p] = X.size()
    Y = X + t * tan_vec
    for i in range(5):
        Y = X + t * torch.matmul(W, 0.5 * (X + Y))

    return Y.t()
```

At convergence the recurrence solves $(I-\alpha W/2)Y=(I+\alpha W/2)X$. This is the Cayley transform in the optimizer's orientation. Five iterations give an approximation. The exact transform's orthogonality proof does not imply zero residual or exact orthogonality after this finite loop. The returned transpose is copied to the model parameter ([train_utils/optimizer.py L168–172](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L168-L172)).

## Reload the rotations, then calibrate GPTQ

[optimize_rotation.py L132–143](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L132-L143)

```python
    R_dict = {
        key.replace(".weight", ""): value
        for key, value in cpu_state.items()
        if "R1.weight" in key or "self_attn.R2" in key
    }
    if local_rank == 0:
        os.makedirs(model_args.output_rotation_path, exist_ok=True)
        path = os.path.join(model_args.output_rotation_path, "R.bin")
        torch.save(
            R_dict,
            path,
        )
```

The file contains the shared matrix and layer-specific value rotations with the weight suffix removed. It has no final four-bit model. The evaluator passes the second width tuple, requests rotation and supplies the file ([scripts/2_eval_ptq.sh L19–30](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/2_eval_ptq.sh#L19-L30)). The fresh model enters the evaluation preparation at [ptq.py L40–50](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/ptq.py#L40-L50).

[eval_utils/rotation_utils.py L123–127](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py#L123-L127)

```python
def rotate_model(model, args):
    R1 = get_orthogonal_matrix(model.config.hidden_size, args.rotate_mode)
    if args.optimized_rotation_path is not None:
        R_cpk = args.optimized_rotation_path
        R1 = torch.load(R_cpk)["R1"].cuda().to(torch.float64)
```

[eval_utils/rotation_utils.py L137–147](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py#L137-L147)

```python
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        if args.optimized_rotation_path is not None:
            key = f"model.layers.{idx}.self_attn.R2"
            R2 = torch.load(R_cpk)[key].cuda().to(torch.float64)
        else:
            R2 = get_orthogonal_matrix(head_dim, args.rotate_mode)
        rotate_attention_inputs(layers[idx], R1)
        rotate_attention_output(layers[idx], R1)
        rotate_mlp_input(layers[idx], R1)
        rotate_mlp_output(layers[idx], R1)
        rotate_ov_proj(layers[idx], num_heads, head_dim, R2=R2)
```

The loaded matrices replace the fallback rotations. At evaluation these products are absorbed into the embeddings, head, attention and MLP weights ([eval_utils/rotation_utils.py L116–119](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py#L116-L119), [eval_utils/rotation_utils.py L133–135](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py#L133-L135)). The driver installs activation wrappers and the down-projection Hadamard before the weight pass ([eval_utils/main.py L26–40](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/main.py#L26-L40)). It configures the requested activation and cache grids **after** that pass ([eval_utils/main.py L92–137](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/main.py#L92-L137)). Thus the order differs from optimizing rotations with four-bit activations already active.

The second script omits `--w_rtn`. With no prequantized checkpoint the resulting branch uses 128 WikiText-2 sequences of length 2,048 ([utils/process_args.py L125–148](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/process_args.py#L125-L148), [eval_utils/main.py L57–75](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/main.py#L57-L75)). The default weight grouping is unrestricted within a row, the weight grid is symmetric and activation ordering is off ([utils/process_args.py L114–124](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/process_args.py#L114-L124), [utils/process_args.py L150–155](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/process_args.py#L150-L155)).

[eval_utils/gptq_utils.py L224–233](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/gptq_utils.py#L224-L233)

```python
    sequential = [
        [
            "self_attn.k_proj.module",
            "self_attn.v_proj.module",
            "self_attn.q_proj.module",
        ],
        ["self_attn.o_proj.module"],
        ["mlp.up_proj.module", "mlp.gate_proj.module"],
        ["mlp.down_proj.module"],
    ]
```

The groups run in sequence. Each projection uses per-channel parameters with the clipping search enabled ([eval_utils/gptq_utils.py L241–257](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/gptq_utils.py#L241-L257)). The option named `mse` minimizes summed absolute error raised to power 2.4 by default ([utils/quant_utils.py L309–327](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py#L309-L327), [utils/quant_utils.py L424–448](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py#L424-L448)). GPTQ adds one percent of the mean curvature diagonal, then takes the upper Cholesky factor of the inverse ([eval_utils/gptq_utils.py L89–95](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/gptq_utils.py#L89-L95)). A rounded column's error divided by the corresponding factor diagonal updates remaining columns, with a batched correction across blocks ([eval_utils/gptq_utils.py L125–142](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/gptq_utils.py#L125-L142)).

Finally the weight receives the reconstructed tensor. Separate integer and scale buffers are conditional on the export branch ([eval_utils/gptq_utils.py L149–156](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/gptq_utils.py#L149-L156)). Saving a quantized checkpoint is itself conditional ([eval_utils/main.py L80–89](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/main.py#L80-L89)). The ordinary evaluation command therefore establishes a second calibration and inference path distinct from the small rotation artifact produced by the first command.
