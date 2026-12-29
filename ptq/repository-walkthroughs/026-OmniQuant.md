# OmniQuant | What the Llama-2 W4A4 calibration loop learns

**Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao and Ping Luo.** *OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models*, ICLR 2024. [Paper](https://openreview.net/pdf?id=8Wuvhh0LYW) · [Local text](https://openreview.net/pdf?id=8Wuvhh0LYW)

OmniQuant fits two sets of parameters to reproduce a Transformer block's output. Learnable equivalent transformation (LET) moves scale between connected operators. Learnable weight clipping (LWC) selects the range of each transformed weight row. The same forward pass exposes both choices to the reconstruction loss.

**Execution path.** The Llama-2-7B W4A4 example in `OpenGVLab/OmniQuant` at [commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`](https://github.com/OpenGVLab/OmniQuant/tree/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14) is traced below. The local checkout is `ptq/codebases/OmniQuant`. All excerpts are literal source at that revision.

## 1. Resolve the training settings from the script and parser

**Main body.** [§4.1, pp. 6–7](https://openreview.net/pdf?id=8Wuvhh0LYW#page=7) describes 128 WikiText2 windows of 2,048 tokens, batch size one, 20 epochs for W4A4, both learned components and AdamW with zero weight decay.

**Released code.**

[scripts/Llama-2/Llama-2-7b/w4a4.sh, L1–L5](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w4a4.sh#L1-L5) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
--model /PATH/TO/LLaMa/Llama-2-7b --eval_ppl \
--epochs 20 --output_dir ./log/Llama-2-7b-w4a4 \
--wbits 4 --abits 4 --lwc --let  \
--let_lr 1e-3 --alpha 0.75
```

[The parser](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L198-L225) supplies the remaining defaults. [The model loader](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/LMClass.py#L23-L30) loads FP16 weights on CPU. [The driver](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L261-L286) fixes sequence length at 2,048, switches to evaluation mode, freezes the existing parameters and sets asymmetric per-row weights and dynamic per-token activations.

**Comparison.** The order of the two learning rates matters. [The optimizer](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L243-L249) passes each option to its own named parameter group.

| Setting | §4.1 | Parser alone | Script after parsing |
|---|---:|---:|---:|
| LWC learning rate | 0.005 | 0.01 | 0.01 |
| LET learning rate | 0.01 | 0.005 | 0.001 |
| Epochs | 20 | 10 | 20 |
| Weight decay | 0 | 0 | 0 |

A positive epoch count [requires LWC or LET](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L237-L247). The script enables both and changes the initial scale exponent from 0.5 to 0.75. The 7B training recipe therefore differs from the paper even though it uses the same data volume and epoch count.

## 2. Prepare the calibration windows and two statistics files

**Main body.** [§4.1, p. 7](https://openreview.net/pdf?id=8Wuvhh0LYW#page=7) initializes scaling from SmoothQuant and shifting from Outlier Suppression+.

**Released code.** [The preparation command](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/README.md#L86-L93) accepts a model path. For this script it must identify the corresponding Llama-2 checkpoint. [The generator defaults](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/generate_act_scale_shift.py#L105-L135) choose seed 2 and the same window count and length. [The loader](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/datautils.py#L35-L54) tokenizes the joined training text, samples start indices independently and returns token/label pairs. Only the token input enters block reconstruction.

[generate_act_scale_shift.py, L30–L37](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/generate_act_scale_shift.py#L30-L37) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
    def stat_tensor(name, tensor):
        hidden_dim = tensor.shape[-1]
        tensor = tensor.view(-1, hidden_dim).abs().detach()
        comming_max = torch.max(tensor, dim=0)[0].float().cpu()
        if name in act_scales:
            act_scales[name] = torch.max(act_scales[name], comming_max)
        else:
            act_scales[name] = comming_max
```

[The first hook pass](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/generate_act_scale_shift.py#L39-L57) takes an absolute input maximum per linear input channel across windows. [The second](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/generate_act_scale_shift.py#L64-L94) starts from the first window's range midpoint and averages subsequent midpoints with previous-state weight 0.99. [Separate files](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/generate_act_scale_shift.py#L135-L144) are keyed by the model directory name.

**Comparison.** [The driver](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L316-L351) loads both files whenever LET is active, even though this Llama path will discard the shifts. Its dataloader cache key includes the model family, dataset and sample count. It omits the seed, full checkpoint name and sequence length. A warm cache can therefore preserve earlier windows after those settings change.

## 3. Keep the teacher and student trajectories separate

**Main body.** [§3.1, Eq. (1), pp. 4–5](https://openreview.net/pdf?id=8Wuvhh0LYW#page=5) compares floating-point and quantized block outputs. [Appendix A1, Algorithm 1, lines 1–3 and 18, p. 13](https://openreview.net/pdf?id=8Wuvhh0LYW#page=13) spells out two streams of inputs.

**Released code.** [The Llama branch](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L53-L69) disables caching and selects the decoder stack. [An interceptor](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L102-L143) replaces block zero briefly, records its input and stops each example by raising `ValueError`. The FP16 capture tensor has shape $[128,2048,d]$. The last mask and position IDs are retained for reuse.

[quantize/omniquant.py, L162–L164](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L162-L164) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
    quant_inps = inps
    fp_inps = copy.deepcopy(inps)   # take output of fp model as input
    fp_inps_2 = copy.deepcopy(inps) if args.aug_loss else None # take output of quantization model as input
```

[The wrapped decoder](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/int_llama_layer.py#L191-L257) implements attention and the MLP with their residual additions. Quantization is initially off.

[quantize/omniquant.py, L208–L215](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L208-L215) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
        set_quant_state(qlayer, weight_quant=False, act_quant=False)
        if args.epochs > 0:
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    for j in range(args.nsamples):
                        fp_inps[j] = qlayer(fp_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
                        if args.aug_loss:
                            fp_inps_2[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
```

**Comparison.** The floating-point pass replaces `fp_inps` with the target **output** of block $i$ before fitting it. The student still receives `quant_inps` from the preceding finalized block. After the first block these inputs can differ, so the loss includes accumulated upstream error. The script leaves `--aug_loss` off. Enabling it would add the teacher output on the student's inputs as a second target. [The loss function](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L166-L181) is mean squared error over output elements.

## 4. Initialize the transform and decide which parameters can move

**Main body.** [§3.3, Eqs. (3)–(5), p. 6](https://openreview.net/pdf?id=8Wuvhh0LYW#page=6) introduce input shift $\delta$, input scale $s$ and attention scale $s_a$.

**Released code.** [The setup](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L217-L237) switches on activation quantization while leaving automatic weight quantization off. It initializes the attention scales to one. [The Llama mapping](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L64-L69) uses Q, the output projection and the MLP up projection to initialize three other scale vectors.

[quantize/omniquant.py, L229–L237](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L229-L237) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
                            act = act_scales[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype).clamp(min=1e-5)
                            weight = module.weight.abs().max(dim=0)[0].clamp(min=1e-5)
                            scale = (act.pow(args.alpha)/weight.pow(1-args.alpha)).clamp(min=1e-5)
                            if use_shift and not is_llama:
                                shift = act_shifts[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype)
                            else:
                                shift = torch.zeros_like(scale)
                            qlayer.register_parameter(f"{pairs[key]}_smooth_shift",torch.nn.Parameter(shift))
                            qlayer.register_parameter(f"{pairs[key]}_smooth_scale",torch.nn.Parameter(scale))
```

**Comparison.** For input channel $j$, the example starts with $s_j=a_j^{0.75}/b_j^{0.25}$, subject to the indicated floors, where $a_j$ is the input maximum and $b_j$ is the maximum absolute value down that projection's weight column. K and V inherit Q's choice. The gate inherits the up projection's choice. For Llama, `use_shift` is false. [Parameter selection](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L8-L29) includes names containing `smooth_scale` and `bound_factor`. The zero shift tensors are registered but excluded from AdamW. Thus this instance of Eq. (3) uses $\delta=0$.

## 5. Build a temporary transformed block before each loss evaluation

**Main body.** [Figure 3, p. 4](https://openreview.net/pdf?id=8Wuvhh0LYW#page=4) and [§3.3, Eqs. (3)–(4), p. 6](https://openreview.net/pdf?id=8Wuvhh0LYW#page=6) move the division by $s$ into an upstream operator and multiply the corresponding input channels of the next linear weight by $s$.

**Released code.** [The helper](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L44-L77) first truncates small scale magnitudes to 0.01 using their sign. An exact zero would stay zero. The transformations then follow this order.

[quantize/utils.py, L68–L77](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L68-L77) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
        if isllama:
            smooth_ln_fcs_temporary(model.input_layernorm,[model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj],
                                    model.qkv_smooth_scale,model.qkv_smooth_shift)
            smooth_ln_fcs_temporary(model.post_attention_layernorm,[model.mlp.up_proj,model.mlp.gate_proj],
                                    model.fc1_smooth_scale,model.fc1_smooth_shift)
            smooth_fc_fc_temporary(model.self_attn.v_proj,model.self_attn.o_proj,
                                model.out_smooth_scale, model.out_smooth_shift)
            smooth_q_k_temporary(model.self_attn.q_proj, model.self_attn.k_proj,
                                model.qkt_smooth_scale)
            model.mlp.down_proj.temp_weight = model.mlp.down_proj.weight
```

[The normalization transform](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/transformation.py#L24-L41) divides the upstream gain by $s$ and multiplies each consumer's input columns by $s$. [RMSNorm](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omni_norm.py#L52-L63) selects the temporary gain and bias during fitting. [The V/output transform](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/transformation.py#L44-L60) divides already transformed V rows by the output scale and multiplies the matching output-projection columns. [The MLP](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/int_llama_layer.py#L33-L45) consumes one shared normalized input for gate and up.

**Comparison.** PyTorch stores weight matrices as output rows, the transpose of the paper's convention. This accounts for the input-column multiplication. The down projection skips LET across the nonlinear gated product, consistent with the second-FFN exception in §3.3. It still receives LWC and input quantization. The original weights remain available while the temporary tensors are rebuilt.


## 6. Apply attention scaling before rotation and rounding after rotation

**Main body.** [§3.3, Eq. (5), p. 6](https://openreview.net/pdf?id=8Wuvhh0LYW#page=6) uses the identity $(QD^{-1})(KD)^\top=QK^\top$ for a diagonal matrix $D$ of output-channel scales. It also discusses quantizing Q, K and V.

**Released code.** The temporary transform changes rows of the Q and K projections.

[models/transformation.py, L66–L69](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/transformation.py#L66-L69) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
    q_proj.temp_weight = q_proj.temp_weight/scales.view(-1,1)
    q_proj.temp_bias = q_proj.temp_bias/scales.view(-1)
    k_proj.temp_weight = k_proj.temp_weight*scales.view(-1,1)
    k_proj.temp_bias = k_proj.temp_bias*scales.view(-1)
```

[The attention forward pass](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/int_llama_layer.py#L117-L135) computes projections, reshapes to heads, applies rotary position embeddings to Q and K, concatenates any previous K/V and constructs the optional cache tuple. It then repeats K/V where needed and quantizes the operands of the score product.

[models/int_llama_layer.py, L138–L143](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/int_llama_layer.py#L138-L143) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        
        query_states = self.qkt_matmul.quant_x1(query_states)
        key_states = self.qkt_matmul.quant_x2(key_states)
        attn_weights = self.qkt_matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
```

**Comparison.** Eq. (5) is exact for adjacent reciprocal scalings. In this Llama path the diagonal maps act **before** rotary position embeddings. For column vectors at positions $i,j$, the resulting score contains $D^{-1}R_i^\top R_j D$. Equality with $R_i^\top R_j$ requires commutation, for example equal scales within each rotated pair. [The learned vector](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L222-L225) has one entry per Q output and the transform shows no such tying. Identity initialization satisfies the condition. Arbitrary trained entries need not. This is an algebraic limitation of applying Eq. (5) across those rotations, with no measurement of the resulting error.

[The mask, FP32 softmax and value product](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/int_llama_layer.py#L151-L174) follow. [The parameter dictionaries](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L282-L309) give Q/K/V four bits and probabilities 16. The [16-bit bypass](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L118-L130) runs before the probability quantizer's special case. [Matrix multiplication](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/int_matmul.py#L31-L43) receives decoded floating-point operands. The earlier cache tuple, when enabled, contains K/V before this simulated rounding. It does not establish low-bit cache storage.

## 7. Fit the weight grid after transformation

**Main body.** [§3.2, Eq. (2), p. 5](https://openreview.net/pdf?id=8Wuvhh0LYW#page=5) scales the upper and lower extrema by separate sigmoid outputs $\gamma$ and $\beta$. [Eq. (4), p. 6](https://openreview.net/pdf?id=8Wuvhh0LYW#page=6) applies the quantizers in transformed coordinates.

**Released code.** [The quantizer constructor](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L44-L83) creates two logits per output row, each initialized to 4, giving $\sigma(4)\approx0.982$. The example sets no weight group size. [The temporary weight loop](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L93-L101) calls the weight quantizer once before the block forward.

[quantize/quantizer.py, L140–L145](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L140-L145) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
        reduce_shape = [-1]
        xmin = x.amin(reduce_shape, keepdim=True)
        xmax =  x.amax(reduce_shape, keepdim=True)
        if self.lwc:
            xmax = self.sigmoid(self.upbound_factor)*xmax
            xmin = self.sigmoid(self.lowbound_factor)*xmin
```

[The asymmetric branch](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L151-L159) computes $h=(\gamma\max W-\beta\min W)/15$ with bounds $[10^{-5},10^4]$ and rounds $-\beta\min W/h$ after clipping it to $[-10^4,10^4]$.

[quantize/quantizer.py, L103–L110](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L103-L110) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
        x_int = round_ste(x / scale)
        if round_zero_point is not None:
            x_int = x_int.add(round_zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = x_int
        if round_zero_point is not None:
            x_dequant = x_dequant.sub(round_zero_point)
        x_dequant = x_dequant.mul(scale)
```

**Comparison.** Eq. (2) describes integer codes. The final subtraction and multiplication immediately decode them. [The rounding estimator](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L15-L19) passes the incoming gradient through code rounding, whereas the zero point uses ordinary rounding. [The linear wrapper](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/int_linear.py#L48-L65) chooses the precomputed temporary weight, dynamically quantizes the current input and calls floating-point linear algebra. Reduction over the last axis gives one weight grid per row, one activation grid per token in a linear layer and one grid per token **per head** for the reshaped Q/K/V operands. The activation grids have no learned clipping factors.

## 8. Update both parameter sets and finalize once per block

**Main body.** [§3.1, Eq. (1), p. 5](https://openreview.net/pdf?id=8Wuvhh0LYW#page=5) optimizes the two sets jointly. [Appendix A1, Algorithm 1, lines 6–18, p. 13](https://openreview.net/pdf?id=8Wuvhh0LYW#page=13) separates temporary transforms during fitting from the final one.

**Released code.** [The optimizer setup](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L243-L255) converts the wrapped block to FP32 for mixed-precision training. Each epoch traverses the cached windows in the same order. With 128 samples and unit batches, 20 epochs give 2,560 loss evaluations per block.

[quantize/omniquant.py, L257–L262](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L257-L262) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
                    with traincast():
                        smooth_and_quant_temporary(qlayer, args, is_llama)
                        quant_out = qlayer(quant_inps[index:index+args.batch_size,], attention_mask=attention_mask_batch,position_ids=position_ids)[0]
                        loss = loss_func(fp_inps[index:index+args.batch_size,], quant_out)
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[index:index+args.batch_size,], quant_out)
```

[The gradient step](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L263-L274) clears gradients and delegates backward, unscaling, norm measurement and stepping to [the AMP scaler](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/utils.py#L27-L46). The original linear parameters are [buffers](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/int_linear.py#L23-L44). Each new forward uses the latest scale and clipping choices.

[quantize/omniquant.py, L275–L286](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L275-L286) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
            clear_temp_variable(qlayer)
            del optimizer
        qlayer.half() 
        # real smooth and quantization
        smooth_and_quant_inplace(qlayer, args, is_llama)
        if args.epochs>0:
            # update input of quantization model
            with torch.no_grad():
                # with torch.cuda.amp.autocast():
                with traincast():
                    for j in range(args.nsamples):
                        quant_inps[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
```

**Comparison.** Finalization converts the block to FP16 before [folding the transformations and quantizing weights in place](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L111-L136). [The in-place functions](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/transformation.py#L71-L114) modify both sides of each transform, including the reciprocal Q/K pair. Only after that pass does the student stream advance. The finalized block retains dynamic input quantization. Its already decoded weights bypass a second weight quantizer call.

## 9. Distinguish a calibration checkpoint from inference storage

**Main body.** [Figure 3, p. 4](https://openreview.net/pdf?id=8Wuvhh0LYW#page=4) describes eliminating learned transformations after fitting. [§4.1, p. 7](https://openreview.net/pdf?id=8Wuvhh0LYW#page=7) describes evaluation.

**Released code.** [The buffer registration](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L161-L165) saves weight scales and zero points in the module. [The block loop](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L287-L293) moves the finalized block to CPU and writes `omni_parameters.pth` after each completed block.

[quantize/utils.py, L31–L37](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L31-L37) · commit `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

```python
def omni_state_dict(model, destination=None, prefix='', keep_vars=False):
    if destination is None:
        destination = OrderedDict()
    for name, param in model.named_parameters():
        if name.find('smooth') > -1 or name.find('bound_factor') > -1:
            destination[prefix + name] = param if keep_vars else param.detach()
    return destination
```

**Comparison.** The dictionary holds the auxiliary learned values, including shift entries. [Resume](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L185-L193) uses these [per-block initializers](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L239-L249) with a new optimizer. It does not restore optimizer or epoch state. [Full-model saving](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L354-L370) requires a separate directory option absent from this script. [Real packing](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L294-L310) explicitly requires two-, three- or four-bit weights with at least 16-bit activations. W4A4 cannot enter that path successfully.

[Evaluation](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L88-L145) moves the modified model to the selected device, runs complete WikiText2 and C4 windows without caching, applies the language head and exponentiates the mean shifted cross entropy. The script exercises a floating-point simulation of W4A4.

**Verification boundary.** This comparison is a static source trace for the cited Llama-2-7B script. No external checkpoint or activation files were loaded. Numerical convergence, behavior under other Transformers versions, measured cache memory, model export and hardware speed remain unverified.
