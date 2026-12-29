# OSTQuant | Which transformations cancel, and when are the weights quantized?

**Xing Hu, Yuan Cheng, Dawei Yang, Zukang Xu, Sifan Zhou, Jiangyong Yu, Chen Xu, Zhixuan Chen, Zhe Jiang and Zhihang Yuan.** *OSTQuant: Refining Large Language Model Quantization with Orthogonal and Scaling Transformations for Better Distribution Fitting*, ICLR 2025. [Paper](https://openreview.net/pdf?id=rAcgDBdKnP) · [Local manuscript text](https://openreview.net/pdf?id=rAcgDBdKnP)

**Release.** [BrotherHappy/OSTQuant at `ab64362da147291612d077accaab5d3ed7b508b6`](https://github.com/BrotherHappy/OSTQuant/tree/ab64362da147291612d077accaab5d3ed7b508b6) is checked out at `ptq/codebases/git-clones/BrotherHappy/OSTQuant/ab64362da147291612d077accaab5d3ed7b508b6`. This reading follows the LLaMA-2-7B W4A4KV4 launcher from temporary differentiable transforms through their permanent merge and GPTQ. The four-bit weights enter **after** learning on this path. The [README's weight-only launcher](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/README.md#L25-L30) makes a different choice.

## 1. Translate the distribution argument into a training objective

**Main body.** [§3, Eqs. (2)–(8), p. 5](https://openreview.net/pdf?id=rAcgDBdKnP#page=5) relates quantization-space utilization to the covariance spectrum, orientation and occupied range. Rotating the basis can reduce an extreme coordinate. A diagonal scaling can also change the relative channel variances. [Figure 5, §4.1, Eqs. (9)–(10), p. 6](https://openreview.net/pdf?id=rAcgDBdKnP#page=6) turn that argument into a network optimization. In the ideal adjacent pair, OΛ is followed by Λ⁻¹Oᵀ, so the product cancels without rounding. With quantizers inserted the output depends on both factors. The training loss compares prediction distributions, leaving the geometric ratio as motivation.

[scripts/w4a4kv4.sh, L2–L7](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/scripts/w4a4kv4.sh#L2-L7) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```bash
torchrun --nnodes 1 --nproc_per_node 8 --master-addr localhost --master-port 8902 main.py \
 --output_dir output/llama2_w4a4kv4 --model weights/Llama-2-7b-hf  \
 --loss_type=kl_top --post_attn=True \
 --rotate_ov=True --rotate_post_rope=False --online_qk_hadamard=True --smooth_qk=True --smooth_ov=True --smooth_up_down=True --smooth_norm_linear=True --bf16=True --lm_eval=True --per_device_train_batch_size=4 \
 --max_steps=100 --a_bits=4 --v_bits=4 --k_bits=4 --down_bits=4 \
 --train_enable_wquant=False --sub_mean False  --distribute=True --use_klt
```

[The default weight width is four and GPTQ is enabled](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L248-L260). The [rotation and full-quantization defaults](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L176-L185) enable transform training and disable the additional full-quantization sites. The script uses eight processes, four examples per device, 100 optimizer steps, BF16 and `--train_enable_wquant=False`. The [driver](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L21-L36) sets the student quantization state, fits or reloads transforms, then merges them.

| Released script | During transform training | Initialization and online Q/K change |
|---|---|---|
| [W4A4KV4](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/scripts/w4a4kv4.sh#L2-L7) | A4 and KV4, temporary weight rounding off | Weight covariance initialization and Q/K Hadamard on |
| [W4A4KV16](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/scripts/w4a4kv16.sh#L2-L7) | A4, KV16, temporary weight rounding off | Weight covariance initialization on, Q/K Hadamard off |
| [W4A16KV16](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/scripts/w4a16kv16.sh#L2-L7) | Temporary W4 rounding on, activation and cache quantizers at 16 | Default randomized Hadamard initialization, Q/K Hadamard off |

The [resume example](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/README.md#L13-L23) takes another branch. It sets `train_rotate=False` and reads a saved transformation state before the merge.

## 2. Fold the original normalization gains and initialize the learned basis

**Main body.** [§4.1, Weight Outlier Minimization Initialization and Inter-Block Learning, p. 7](https://openreview.net/pdf?id=rAcgDBdKnP#page=7) derive the common residual rotation from the covariance of projection weights consuming the residual stream. The release [requires a LLaMA model name](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L46-L54), [loads the custom model](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L71-L84) and [installs quantization-aware wrappers](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L104-L114). The [original linear parameters](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L113-L129), [normalization gains](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L350-L363) and [embedding](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L454-L471) are frozen or buffered.

[quant/ost_model_utils.py, L155–L164](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L155-L164) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        for layer in tqdm.tqdm(layers,desc="fusing layernorming"):
            fuse_ln_linear(layer.post_attention_layernorm, [layer.mlp.up_proj, layer.mlp.gate_proj])    
            fuse_ln_linear(layer.input_layernorm, [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj])
            layer.post_attention_layernorm.fuse_weight = True
            layer.post_attention_layernorm.weight.fill_(1.)
            layer.input_layernorm.fuse_weight = True
            layer.input_layernorm.weight.fill_(1.)
        fuse_ln_linear(model.model.norm,[model.lm_head])
        model.model.norm.weight.fill_(1.)
        model.model.norm.fuse_weight = True
```

[The fusion helper](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/rotation_utils.py#L10-L23) multiplies the consumer's input columns by the old RMSNorm gain. Resetting that gain to one leaves normalization by the vector RMS, which commutes with an orthogonal change of basis. The launchers disable [optional embedding mean subtraction](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L149-L153).

[The `use_klt` dispatch](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L187-L189) combines [the Q, K, V, up and gate weights from every block](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L543-L551) along their output rows.

[quant/ost_model_utils.py, L552–L557](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L552-L557) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
    params = params-params.mean(dim=0)
    
    cov_matrix = torch.cov(params.float().T) 
    eigs,eiv =  torch.linalg.eigh(cov_matrix)
    H = hadamard_utils.random_hadamard_matrix(params.size(-1),params.device) 
    return (eiv.double()@H).float()
```

The code uses the eigenvectors returned by `eigh` and right-multiplies by a [randomly sign-modulated Hadamard matrix](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/hadamard_utils.py#L85-L90). The paper writes QᵂHᵀ. The release uses its generated H directly, so identifying a particular numeric initialization requires the sign convention and seed. [The per-head version](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L559-L572) derives one covariance from each KV head's slice of the output weight, including all query groups sharing it. It does not concatenate the V weight into that covariance.

[quant/ost_model_utils.py, L23–L27](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L23-L27) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        if R_init is not None:
            
            self.weight = geoopt.ManifoldParameter(R_init.to(dtype=torch.float32,device="cuda"),manifold=Stiefel())
        else:
            self.weight = nn.ParameterList([geoopt.ManifoldParameter(R_inits[i].to(dtype=torch.float32,device="cuda"),manifold=Stiefel()) for i in range(len(R_inits))])
```

The [diagonal scales](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L35-L44) are ordinary FP32 parameter vectors. [Up/down, Q/K and V/O scales](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L215-L241) and [both RMSNorm scales](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L325-L336) start at ones. [The V/O rotations](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L313-L320) are separate Stiefel parameters. Invertibility of the diagonal factors requires nonzero entries. The direct divisions below rely on that condition.

## 3. Trace the global rotation and the normalization pairs

**Main body.** [Figure 5, pp. 6–7](https://openreview.net/pdf?id=rAcgDBdKnP#page=6) uses one residual rotation throughout the network. The [causal model](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/models/modeling_llama.py#L1183-L1197) passes its current rotation to the backbone and final head only in temporary mode. [Embedding lookup](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L474-L492) right-multiplies the output by R. [The decoder](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L268-L293) augments R with its local factors.

[quant/quant_ops.py, L214–L219](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L214-L219) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
            if R_res is not None and self.name in ["q", "k", "v", "up", "gate"]:
                temp_weight = temp_weight.to(Rdtype) @ R_res.to(Rdtype)
            elif R_res is not None and self.name in ["down", "o"]:
                temp_weight = R_res.T.to(Rdtype) @ temp_weight.to(Rdtype)
                if self.bias is not None:
                    temp_bias = R_res.T.to(Rdtype) @ temp_bias.to(Rdtype)
```

With weights stored as output rows, (xR)(WR)ᵀ = xWᵀ. For a projection returning to the residual stream, the transposed stored weight RᵀW produces yR. Both residual additions therefore stay in the same coordinates. [The head weight](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L266-L268) also right-multiplies by R, undoing the rotation before the logits.

[quant/quant_ops.py, L369–L375](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L369-L375) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        weight = self.weight
        if self.temporary and S is not None:  
            weight = weight / S

        out = (weight * hidden_states).to(i_dtype)
        if self.use_act_quant:
            out = self.act_quantizer(out)
```

[Q/K/V input columns and the up/gate input columns](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L256-L263) receive the corresponding scale multiplier. That cancels the RMSNorm division before quantization. The activation quantizer lies **between** the two operations, so the fit can redistribute quantization error.

## 4. Check the local transformation order instead of assuming every pair cancels

**Value and output.** [Eq. (11), p. 7](https://openreview.net/pdf?id=rAcgDBdKnP#page=7) places the value transformation and its inverse on opposite sides of the head computation. In row-vector notation, the release divides V coordinates by the learned scale and then rotates them. [The V code](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L186-L189) and [headwise rotations](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L222-L253) imply the order D⁻¹R. The compensating matrix would have order RᵀD.

The temporary and permanent O scaling expressions differ in their broadcast axis. The first is in the differentiable forward.

[quant/quant_ops.py, L199–L199](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L199-L199) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
                temp_weight = temp_weight.to(Rdtype) * (S_ov.view(-1, 1))
```

The second is in the permanent merge.

[quant/ost_model_utils.py, L452–L452](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L452-L452) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
            o.weight.data = (o.weight.to(RD) * (S_ov.to(RD).view(1,-1)))
```

For a square LLaMA output projection both expressions are shape-compatible. The first multiplies **output rows** and the second multiplies **input columns**. [The merge divides V rows](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L441-L451) before [rotating V and O by head](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L487-L506). Its column multiplication supplies the expected inverse in head coordinates. The temporary version need not implement the same map once scale entries differ. Uniform identity scales can conceal this discrepancy.

**Queries and keys.** [§4.1, p. 7](https://openreview.net/pdf?id=rAcgDBdKnP#page=7) motivates reciprocal scaling after rotary position encoding and a shared Hadamard rotation. [The implementation](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L168-L183) instead multiplies K projection rows and divides Q projection rows. [Permanent fusion](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L425-L438) does the same, replicating scales across grouped queries where necessary. Both operations precede [construction and application of the position-dependent rotation](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L133-L153).

The ordering matters algebraically. With row-vector rotary matrices Pᵢ and Pⱼ, the paired logit now contains D⁻¹PᵢPⱼᵀD. This equals PᵢPⱼᵀ when D commutes with the relative rotation, as when each rotary coordinate pair shares a scale. [The initialized vector](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L229-L232) has an entry per key output and the [rotary matrix](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L17-L25) couples the two halves. The displayed training path does not tie those entries in pairs. Consequently exact invariance for arbitrary learned entries is unproven even before rounding.

[quant/quant_ops.py, L336–L342](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L336-L342) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        out = torch.matmul(x, Wrope.to(x.dtype))
        out = self.may_hadamard_transform(out)
        if self.use_act_quant:
            b, l, h, d = out.shape
            out = out.reshape(b, l, -1)
            out = self.act_quantizer(out)
            out = out.reshape(b, l, h, d)
```

The [fixed Hadamard switch](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L300-L306) is enabled on both Q and K in W4A4KV4. This common post-RoPE rotation preserves their dot product before rounding. The ordinary mode rounds K here and leaves Q unrounded at this site. [Cache insertion and KV repetition](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L155-L163) occur afterward.

**Feed-forward path.** The paper also pairs up and down projections. [The implementation prepares an online Hadamard and transforms the down weight once](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L288-L297) using [the input-axis helper](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/hadamard_utils.py#L124-L137). [Temporary scaling](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L160-L165) and [permanent scaling](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L404-L410) divide up rows and multiply columns of the already transformed down matrix.

[quant/quant_ops.py, L420–L427](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L420-L427) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
    def forward(self, x1, x2):
        out = x1 * x2
        
        
        out = self.may_hadamard_transform(out)
        if self.use_act_quant:
            out = self.act_quantizer(out)
        return out
```

The [gated product](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L55-L61) receives the reciprocal scale before this online Hadamard, while down columns receive their multiplier after the change of basis. For a row vector u, the intervening factor is D⁻¹HD. It generally differs from H for nonuniform D. This is a separate source-level qualification to Eq. (9)'s adjacent cancellation. No size of the discrepancy is inferred without fitted factors.


## 5. Determine the numerical formats the loss actually sees

**Main body.** [§5, p. 8](https://openreview.net/pdf?id=rAcgDBdKnP#page=8) gives asymmetric per-token activation and symmetric per-channel weight quantization. The [parser constructs different parameter dictionaries](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L20-L67) from [the bit and group defaults](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L238-L275). The activation switch alone enables six sites.

[quant/quant_layer.py, L321–L326](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L321-L326) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        self.input_layernorm.use_act_quant = use_act_quant or use_fully_quant  
        self.self_attn.ropek.use_act_quant = use_act_quant or use_fully_quant  
        self.self_attn.v_proj.use_act_quant = use_act_quant or use_fully_quant  
        self.self_attn.pv_matmul.use_act_quant = use_act_quant or use_fully_quant  
        self.post_attention_layernorm.use_act_quant = use_act_quant or use_fully_quant  
        self.mlp.mul.use_act_quant = use_act_quant or use_fully_quant  
```

[The additional sites](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L327-L338) require the separate `fully_quant` flag. For W4A4KV4, the two RMSNorm outputs and the MLP product use the token's feature range. K after RoPE, V at [the linear output](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_ops.py#L277-L284) and the input to O after [scaled dot-product attention](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quant_layer.py#L210-L214) use 128-wide groups. The label does not imply four-bit residuals, softmax or Q at the corresponding post-RoPE site.

[Range fitting](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quantizer.py#L71-L89) computes extrema for each token or group and includes zero. [The asymmetric branch](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quantizer.py#L115-L126) divides the range by 15 at four bits and rounds the negative minimum in step units to obtain the zero point.

[quant/quantizer.py, L53–L59](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quantizer.py#L53-L59) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        if self.dynamic:
            if self.bits >= 16:
                return x
            s,zp = self.dynamic_quant_params(x)
            
            x_fake = ((round_ste(x/s) + zp).clip(self.qmin,self.qmax) - zp)*s
            return x_fake.to(x_dtype)
```

[The rounding surrogate](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quantizer.py#L13-L14) detaches the rounding correction. The output stays in the incoming floating dtype. The attention cache therefore stores values perturbed by low-bit reconstruction. This path provides no packed four-bit cache storage.

## 6. Reconstruct KL-Top and the optimization schedule

**Main body.** [§4.2, Eqs. (12)–(13), p. 8](https://openreview.net/pdf?id=rAcgDBdKnP#page=8) select the teacher's high-probability tokens and sum their teacher-weighted log probability ratios. [The gradient-free reference pass](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L152-L166) uses the same model with a temporary state change.

[quant/trainer.py, L183–L190](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L183-L190) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        set_temporary(acc.unwrap_model(model), False)
        set_quant_state(acc.unwrap_model(model), False, False, False)
        outputs = model(**inputs, output_hidden_states=True)
        set_temporary(acc.unwrap_model(model), True)
        set_quant_state(
            acc.unwrap_model(model), args.train_enable_wquant, True, args.fully_quant
        )
        return outputs
```

The teacher uses frozen weights with normalization fusion and already configured fixed Hadamards. Learned temporary factors and simulated quantizers are disabled for that pass. Immediately afterward the student re-enables temporary transforms and the script-selected quantizers on the same input. [The active loss](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L76-L84) removes labels and sets k = 1,000 for `kl_top`.

[quant/trainer.py, L85–L89](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L85-L89) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
            top_ori_logits, indices = ori_logits.topk(k, dim=-1, sorted=False)
            if args.post_attn:
                ref = F.softmax(ori_logits,dim=-1).gather(-1,indices).flatten(0,-2)
                can = F.log_softmax(logits,dim=-1).gather(-1,indices).flatten(0,-2)
                loss = F.kl_div(can,ref,reduction="batchmean")
```

**Comparison.** The indices come from teacher logits, which have the same ordering as teacher probabilities. With `post_attn=True`, both distributions are normalized over the **entire vocabulary** before gathering. Flattening the batch and sequence dimensions and using `batchmean` averages the retained sum per position. The selected mass can be less than one. Increasing an omitted student's logit still changes the denominator and therefore the loss. [The other branch](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L90-L97) gathers logits first and renormalizes within the selected set, removing that dependence.

[The training loader](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_train.py#L78-L104) reads a cache or tokenizes WikiText-2 train. [Concatenation and grouping](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/data_utils.py#L175-L203) produce 2,048-token chunks. This route exposes the grouped data to the trainer without an explicit first-1,000-example slice. [§5, p. 8](https://openreview.net/pdf?id=rAcgDBdKnP#page=8) instead specifies 1,000 examples, 150 iterations at batch eight, initial rates 0.02 and 0.03 and cosine decay. The launcher sets 100 steps and four per device. The actual distinct example count depends on sampling and distributed execution.

[quant/_get_args.py, L205–L207](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L205-L207) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
    opt_type: str = field(default="RAdam", metadata=dict(choices=["SGDG", "RAdam", "RSGD"], help="Optimizer type for training"))
    rotate_lr: float = field(default=0.01689753172873217, metadata=dict(help="Learning rate for rotation"))
    smooth_lr: float = field(default=0.0017898822675917248, metadata=dict(help="Learning rate for smoothing"))
```

[The optimizer groups](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L192-L219) separate two-dimensional trainable parameters from the scale vectors. [The RAdam branch](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/trainer.py#L228-L237) selects Geoopt RiemannianAdam with stabilization every ten steps and no weight decay, then delegates scheduling to the trainer. The example does not explicitly request the paper's cosine schedule. The [training wrapper](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_train.py#L39-L55) disables the model cache for optimization.

## 7. Merge the fitted parameters, then solve a second calibration problem

**Main body.** [§4.1, Eq. (10), p. 6](https://openreview.net/pdf?id=rAcgDBdKnP#page=6) freezes pretrained parameters during transform learning and anticipates merging the learned factors into existing weights. The [training checkpoint](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_train.py#L55-L74) retains [only names requiring gradients](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_train.py#L120-L125). Resuming this file still requires the original model and compatible transformation settings.

[Permanent merge](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L342-L359) rewrites the embedding, head and decoder weights, removes local parameter dictionaries and turns off temporary mode. [The embedding and head](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L362-L377) and [decoder products](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L455-L463) use FP64 intermediates by default. [Normalization scalings and dtype restoration](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/ost_model_utils.py#L509-L522) complete the merge. Fixed online Hadamards still execute during inference.

[main.py, L45–L48](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L45-L48) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
    if args.w_bits < 16: 
        lm.set_quant_state(use_act_quant=False,use_fully_quant=False)  
        if args.force_clip:
            args.w_clip = True
```

[The subsequent GPTQ call](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L56-L66) obtains a fresh calibration stream with activation rounding off. The [defaults](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L248-L260) select 128 WikiText-2 training windows, no weight grouping, no activation-order permutation and 1% damping. [Window sampling](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/data_utils.py#L15-L26) differs from the contiguous chunk dataset used for the KL objective.

[utils/gptq_utils.py, L332–L337](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L332-L337) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
        sequential = [
                    ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
                    ['self_attn.o_proj'],
                    ['mlp.up_proj', 'mlp.gate_proj'],
                    ['mlp.down_proj']
                ]
```

The [successive hook and replay loop](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L339-L384) refits inputs after preceding groups have changed. Within a projection, [the input Gram matrix](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L170-L183) supplies curvature. [Dead columns and damping](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L193-L225) precede the upper Cholesky factorization of the inverse. [The row grid](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L63-L87) uses zero point zero and a step accommodating −8 and +7. The 128-column GPTQ processing block is independent of the ungrouped weight scale.

**Clipping detail.** [The quantizer's defaults](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L45-L53) name the switch `mse` but specify exponent 2.4, 100 grid divisions and maximum shrinkage 0.8. [The search](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L89-L117) evaluates 80 shrinking candidates, scoring the sum of absolute reconstruction errors raised to 2.4 per output row. The temporary W4 quantizer used by the weight-only recipe instead [squares candidate errors](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/quantizer.py#L90-L111).

[utils/gptq_utils.py, L251–L257](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L251-L257) · commit `ab64362da147291612d077accaab5d3ed7b508b6`

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

[The remainder update](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L259-L269) propagates each block's error and writes the reconstructed matrix in the original weight dtype. [The symmetric quantize/dequantize helper](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/utils/gptq_utils.py#L27-L35) returns scaled floating values. This second-stage error compensation is distinct from the KL-driven transform optimization.

## 8. Identify the state used for evaluation

[The optional quantized checkpoint](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L67-L73) includes the model state and weight quantizers. [Its reload branch](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L49-L55) loads the model entry after the rotation setup. It serves a different purpose from the smaller trainable-parameter checkpoint. [Dynamic evaluation](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L109-L113) turns activation rounding on without another pass of per-forward weight quantization. [The task runner](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/main.py#L85-L104) passes the resulting model to the evaluation harness and averages task scores from [the configured list](https://github.com/BrotherHappy/OSTQuant/blob/ab64362da147291612d077accaab5d3ed7b508b6/quant/_get_args.py#L285-L298).

**Scope.** These paths support a static account of what is optimized, merged and evaluated. No downloaded code was executed. Exact unquantized equivalence for learned, nonuniform scales, agreement between temporary and merged logits, checkpoint round trips and task scores remain unverified. The order and broadcasting issues above identify concrete reasons to check those equalities rather than infer them from the transformation diagram.
