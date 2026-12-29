# DuQuant | Which coordinate does the greedy rotation target?

**Haokun Lin, Haobo Xu, Yichen Wu, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun and Ying Wei.** *DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf) · [Pinned source](https://github.com/Hsu1023/DuQuant/tree/ed1dd6915dd569a7580f669579a3ed246ae0c4f5)

DuQuant spreads a large feature within a block, moves features between blocks and mixes each block again. The first question for the implementation is what it treats as the location of the largest feature. Flattening tokens and blocks into one axis leaves two separate indices, the row containing the outlier and the feature position within that row. The release uses the former to select the swap.

**Source boundary.** The checkout is `ptq/codebases/DuQuant` at commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`. This trace follows the original Llama 2 7B W4A4 workflow and its learned-clipping alternative, then checks where the later packed CUDA implementation forks. The README identifies these as separate entry points ([README.md, L38–L47](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/README.md#L38-L47), [README.md, L115–L121](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/README.md#L115-L121)).

## 1. Establish the active configuration and calibration samples

**Main body.** Section 4 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=6)) distinguishes DuQuant with fixed clipping from DuQuant+LWC with trained clipping. The base configuration applies a weight ratio of 0.8 and activation ratio of 0.9.

[run.sh, L3–L15](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/run.sh#L3-L15) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```bash
python main.py \
    --block_size 128 \
    --max_rotation_step 256 \
    --epochs 0 \
    --wbits 4 \
    --abits 4 \
    --model meta-llama/Llama-2-7b-hf \
    --lwc \
    --alpha 0.6 \
    --smooth \
    --lac 0.9 \
    --swc 0.8 \
    --eval_ppl \
```

The shell script also passes `--lwc`. Its effect depends on precedence in the quantizer and the zero epoch count. The parser defaults to one permutation, per-token activations, per-channel weights, asymmetric grids, no weight grouping, no smooth-training epochs and no post-rotation learnable equivalent transformation ([main.py, L214–L232](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L214-L232), [main.py, L247–L251](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L247-L251)). The driver sets the method to `duquant`, freezes the base parameters and specifies a sequence length of 2,048 ([main.py, L315–L326](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L315-L326), [main.py, L340–L377](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L340-L377)).

Two calibration products feed this workflow.

- The preprocessing script attaches linear-input hooks, records a running absolute maximum for each channel and separately saves scale and shift files ([generate_act_scale_shift.py, L30–L57](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/generate_act_scale_shift.py#L30-L57), [generate_act_scale_shift.py, L124–L144](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/generate_act_scale_shift.py#L124-L144)). It defaults to 128 WikiText-2 windows with seed 2 ([generate_act_scale_shift.py, L109–L118](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/generate_act_scale_shift.py#L109-L118)).
- The quantization driver loads calibration windows, using the same defaults or a cached loader ([main.py, L198–L210](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L198-L210), [main.py, L411–L446](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L411-L446)). WikiText-2 samples are contiguous slices from the concatenated training split ([datautils.py, L35–L55](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/datautils.py#L35-L55)). The loader cache key includes family, dataset and count, omitting seed and exact model revision.

[quantize/duquant.py, L134–L138](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L134-L138) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
    quant_inps = inps
    rotate_inps = copy.copy(inps).mean(dim=0)

    fp_inps = copy.deepcopy(inps)   # take output of fp model as input
    fp_inps_2 = copy.deepcopy(inps) if args.aug_loss else None # take output of quantization model as input
```

After a catcher intercepts first-layer inputs ([quantize/duquant.py, L83–L125](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L83-L125)), the rotation search receives the mean across calibration **sequences**, preserving token positions. With 128 windows of 2,048 tokens this gives one $2048\times d$ matrix. Each transformed block passes the result of this single sequence to the next block ([quantize/duquant.py, L272–L283](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L272-L283)). The next layer therefore sees the previous layer evaluated on the mean input. A nonlinear decoder need not produce the mean of the 128 separate outputs. The channel maxima for smoothing still come from the separate hook pass.

## 2. Trace the diagonal smoothing before either rotation

**Main body.** Section 3.2 and Figure 2 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=4)) move part of the activation range into the weights with $\Lambda_j=\max|X_j|^\alpha/\max|W_j|^{1-\alpha}$. The paper highlights the danger of creating large weight columns at the FFN down projection.

[quantize/duquant.py, L207–L217](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L207-L217) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
                for name,module in qlayer.named_modules():
                    if isinstance(module, QuantLinear):
                        for key in pairs.keys():
                            if key in name:
                                act = act_scales[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype).clamp(min=CLIPMIN)
                                weight = module.weight.abs().max(dim=0)[0].clamp(min=CLIPMIN)
                                scale = (act.pow(args.alpha)/weight.to(act.device).pow(1-args.alpha)).clamp(min=CLIPMIN)
                                if use_shift and not is_llama:
                                    shift = act_shifts[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=dtype)
                                else:
                                    shift = torch.zeros_like(scale)
```

The driver uses the query projection as the scale source for QKV, the up projection for gate and up, and separate output and down scales ([quantize/duquant.py, L53–L65](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L53-L65)). It disables shifts for Llama even though the main program loads both statistics files ([quantize/duquant.py, L190–L196](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L190-L196)). The base command sets $\alpha=0.6$. Small denominators are protected by the quantizer constants, and the fold applies a second magnitude threshold of 0.01 ([quantize/const.py, L1–L2](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/const.py#L1-L2), [quantize/utils.py, L71–L86](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/utils.py#L71-L86)).

[quantize/utils.py, L187–L196](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/utils.py#L187-L196) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        smooth_ln_fcs_inplace(model.input_layernorm,[model.self_attn.q_proj, model.self_attn.k_proj, model.self_attn.v_proj], model.qkv_smooth_scale,model.qkv_smooth_shift)
        smooth_ln_fcs_inplace(model.post_attention_layernorm,[model.mlp.up_proj,model.mlp.gate_proj],
                                model.fc1_smooth_scale,model.fc1_smooth_shift)
        smooth_fc_fc_inplace(model.mlp.up_proj,model.mlp.down_proj,
                            model.down_smooth_scale, model.down_smooth_shift)
        try:
            smooth_fc_fc_inplace(model.self_attn.v_proj,model.self_attn.o_proj,
                                model.out_smooth_scale, model.out_smooth_shift)
            smooth_q_k_inplace(model.self_attn.q_proj, model.self_attn.k_proj,
                                model.qkt_smooth_scale)
```

The norm fold divides the norm gain and multiplies matching consumer columns. Across the gated MLP, the up projection's output rows are divided by the down scale, while down-projection input columns are multiplied by it ([models/transformation.py, L87–L121](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/transformation.py#L87-L121)). The gate nonlinearity stays untouched. The value/output pair follows the same rule for the chosen model. The exception branch for incompatible head shapes instead installs an explicit input scale on the output projection ([quantize/utils.py, L197–L203](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/utils.py#L197-L203), [models/transformation.py, L131–L134](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/transformation.py#L131-L134), [quantize/quantizer.py, L343–L345](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L343-L345)).

## 3. Construct one candidate matrix and reuse it

**Main body.** Equation (2) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=4)) swaps the target coordinate with the first coordinate before and after applying $\widetilde R\,\mathrm{diag}(1,Q')$. Equation (3) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=5)) makes the operation block diagonal. Remark 2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=6)) shares one block matrix across the input width.

[get_rot.py, L25–L34](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/get_rot.py#L25-L34) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
    for i in tqdm(range(n-1)):
        rot_i = torch.eye(n).to(device)
        cos = 1 / np.sqrt(i+2)
        sin = np.sqrt(i+1) / np.sqrt(i+2)
        rot_i[i, i] = rot_i[i + 1, i + 1] = cos
        rot_i[i, i + 1] = -sin
        rot_i[i + 1, i] = sin
        R = torch.matmul(rot_i, R)

    R = exchange(0, n-1, R).cpu()
```

The preprocessing script composes planar rotations with the displayed sine and cosine, then exchanges the first and last rows and columns. This places a uniform row in the first position of the base matrix. The script stores matrices for powers of two in `Rot.pkl` ([get_rot.py, L8–L22](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/get_rot.py#L8-L22), [get_rot.py, L35–L41](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/get_rot.py#L35-L41)).

[utils.py, L101–L110](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/utils.py#L101-L110) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        if Rot.get(n) is None:
            Rot[n] = pickle.load(open("Rot.pkl", "rb"))[n]
        R = Rot[n].to(device)
        random_matrix = torch.randn(n-1, n-1).to(device)
        q, r = torch.linalg.qr(random_matrix)
        q = torch.cat([torch.zeros(n-1, 1).to(device), q], dim=1)
        q = torch.cat([torch.zeros(1, n).to(device), q], dim=0)
        q[0, 0] = 1
        R = torch.matmul(R,q)
        return R
```

The helper draws a Gaussian matrix and embeds its orthogonal QR factor below a leading one. The base matrix is cached by size. Importantly, the call to `get_rot` occurs before the 256-step loop ([quantize/quantizer.py, L208–L224](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L208-L224)). The code therefore uses one random complement per rotation search and changes the swaps at each iteration. Algorithm 1 in Appendix G ([p. 26](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=26)) places the random draw inside the loop.

## 4. Distinguish the searched coordinate from the scored prefix

**Main body.** Section 3.2 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=5)) selects the channel with largest absolute entry and chooses a prefix minimizing the maximum absolute transformed entry. Section 3.3, Eq. (6) ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=6)) concerns the maximum absolute value within a block.

[quantize/quantizer.py, L230–L238](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L230-L238) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
            else:
                r, c = divmod(weight.argmax().item(), weight.shape[-1])
                r2, c2 = divmod(weight.argmin().item(), weight.shape[-1])
                peak_values.append((weight[r, c] - weight[r2, c2]).item())
            exchange_id = r if weight[r,c].abs() > weight[r2, c2].abs() else r2
            exchange_ids.append(exchange_id)
            R = Rot.clone()
            R = exchange_row_col(R, 0, exchange_id % self.block_size).to(weight)
            weight = torch.matmul(weight, R)
```

The active call supplies neither `other` nor a custom score ([quantize/quantizer.py, L279–L298](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L279-L298)). The tensor has already been reshaped into rows of 128 features. For a flattened extremum, `divmod` gives a row $r$ and a within-block column $c$. The code reads the correct value at $(r,c)$, but saves $r$ or $r_2$ and exchanges coordinate `exchange_id % self.block_size`. For example, a unique largest magnitude in row 5, column 97 causes an exchange with coordinate 5. A feature-based selection would exchange coordinate 97. The helper swaps both rows and columns as Eq. (2) requires ([utils.py, L86–L96](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/utils.py#L86-L96)).

[quantize/quantizer.py, L257–L266](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L257-L266) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        select_length = torch.argmin(torch.tensor(peak_values)).item()
        exchange_ids = exchange_ids[:select_length]
        peak_values = peak_values[:select_length+1]

        R_ = torch.eye(self.block_size).to(weight)
        for exchange_id in exchange_ids:
            R = Rot.clone()
            R = exchange_row_col(R, 0, exchange_id % self.block_size).to(R_)
            R_ = torch.matmul(R_, R)
        weight = torch.matmul(weight.reshape(-1, self.block_size), R_).reshape(-1,hidden_dim)
```

The recorded score is the global maximum minus the global minimum. It is measured before each step and once after the last step ([quantize/quantizer.py, L242–L252](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L242-L252)), so the identity is an eligible prefix. The selected swaps are replayed to construct one product shared by all blocks. A smaller global range can coexist with a larger absolute extreme. For instance, endpoints $[-4,4]$ span eight, while $[-2,5]$ span seven. The scoring rule alone therefore cannot certify the per-block maximum in Eq. (6).

## 5. Rebalance the channels and match the weight transform

**Main body.** Equation (4) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=5)) describes variance across block means of channel maxima. The zigzag rule distributes high-ranked features across blocks. It avoids evaluating that variance for every possible permutation.

[quantize/quantizer.py, L180–L196](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L180-L196) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        def zigzag(numbers):
            cur = 0
            up = True
            l = [[] for i in range(hidden_dim // self.block_size)]
            for i in range(len(numbers)):
                l[cur].append(numbers[i])
                if up:
                    cur += 1
                    if cur == len(l):
                        cur -= 1
                        up = False
                else:
                    cur -= 1
                    if cur == -1:
                        cur += 1
                        up = True
            return l
```

The routine computes each transformed channel's maximum absolute magnitude across rows and sorts the channels in descending order ([quantize/quantizer.py, L173–L179](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L173-L179)). For three blocks the destinations begin 0, 1, 2, 2, 1, 0. A final within-block sort and concatenation produce the actual gather index ([quantize/quantizer.py, L197–L206](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L197-L206)). A second rotation search follows the gather. With one permutation the stored state has two small matrices and one full channel index vector ([quantize/quantizer.py, L283–L303](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L283-L303)).

[quantize/int_linear.py, L49–L60](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/int_linear.py#L49-L60) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
    def forward(self, input: torch.Tensor):
        if self.use_act_quant and not self.disable_input_quant:
            input = self.act_quantizer(input)
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        elif self.use_weight_quant:
            if not self.init_duquant_params:
                self.weight_quantizer.copy_duquant_params(self.act_quantizer)
                self.init_duquant_params = torch.tensor(1) 
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
```

The activation quantizer fits the transforms first. The weight quantizer then copies them before transforming the weight rows ([quantize/quantizer.py, L437–L445](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L437-L445)). The variable named `weight` in the greedy search therefore holds calibration activations at first use. Query supplies the same transform to key and value, and gate supplies it to up ([models/int_llama_layer.py, L118–L124](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/int_llama_layer.py#L118-L124), [models/int_llama_layer.py, L41–L48](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/int_llama_layer.py#L41-L48)). The down and output projections see separate inputs and perform their own searches.

Equation (5) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=5)) places the inverse transform on a mathematical weight matrix shaped input by output. PyTorch stores its transpose. Writing $T=R_1 P R_2$ for the orthogonal part after smoothing, the code applies $T$ to both row arrays. The unrounded product is $(XT)(WT)^\top=XTT^\top W^\top=XW^\top$. Saved factors replay in rotation, gather, rotation order ([quantize/quantizer.py, L313–L337](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L313-L337)). The explicit `squeeze(0)` before indexing the second axis assumes a singleton batch for a three-dimensional activation. The script's default batch size of one meets that assumption.

## 6. Resolve fixed clipping and learned clipping

**Main body.** Equation (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=3)) defines the affine grid. Section 4 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=6)) introduces separate learned lower and upper factors in the LWC variant.

[quantize/quantizer.py, L395–L406](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L395-L406) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        reduce_shape = [-1]
        xmin = x.amin(reduce_shape, keepdim=True).to(x.device)
        xmax =  x.amax(reduce_shape, keepdim=True).to(x.device)
        if self.swc:
            xmax = self.swc*xmax
            xmin = self.swc*xmin
        elif self.lwc:
            xmax = self.sigmoid(self.upbound_factor.to(x.device))*xmax
            xmin = self.sigmoid(self.lowbound_factor.to(x.device))*xmin
        elif self.lac:
            xmax = self.lac*xmax
            xmin = self.lac*xmin
```

For the base weight grid, `swc=0.8` takes precedence over the allocated LWC parameters. The epoch count skips gradient updates. Linear activation grids receive `lac=0.9`. With four bits, the implementation divides the clipped range by 15, clamps the scale and rounds the zero point ([quantize/quantizer.py, L413–L418](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L413-L418)). Fake quantization rounds in float, adds the zero point, clamps to $[0,15]$ and decodes ([quantize/quantizer.py, L126–L141](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L126-L141)). The rounding estimator passes gradients through during training ([quantize/quantizer.py, L13–L17](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L13-L17)).

[run_lwc.sh, L6–L14](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/run_lwc.sh#L6-L14) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```bash
    --epochs 20 \
    --wbits 4 \
    --abits 4 \
    --model meta-llama/Llama-2-7b-hf \
    --lwc \
    --alpha 0.5 \
    --smooth \
    --lac 0.9 \
    --eval_ppl \
```

The learned alternative changes $\alpha$ to 0.5, omits `--swc` and requests 20 epochs. This comparison changes smoothing strength as well as clipping. Sigmoid factors start from logits of four for each output row ([quantize/quantizer.py, L72–L85](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L72-L85)). Full-precision target outputs are computed before smoothing and rotation calibration. AdamW then minimizes layer-output MSE using inputs propagated by preceding quantized layers ([quantize/duquant.py, L177–L190](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L177-L190), [quantize/duquant.py, L307–L344](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L307-L344)). The optimizer collects post-scales and bound factors, but the script leaves `--let` off, so the post-scale branch creates no trainable parameters ([quantize/duquant.py, L285–L303](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L285-L303), [quantize/utils.py, L18–L32](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/utils.py#L18-L32)).

[quantize/duquant.py, L361–L370](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L361-L370) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        qlayer.half()
        quant_inplace(qlayer)
        set_quant_state(qlayer, weight_quant=False, act_quant=True)

        if args.epochs>0 :
            # update input of quantization model
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    for j in range(args.nsamples):
                        quant_inps[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
```

For both variants the final pass replaces each linear's weight with the decoded transformed weight, then disables further weight quantization and keeps activation quantization on ([quantize/utils.py, L205–L210](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/utils.py#L205-L210)). Only the trained branch replays every calibration sample at this point. The base route has already advanced its mean-input search stream.

## 7. Inspect the attention operands and cached tensors

**Main body.** Section 4 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9febda1c8344cc5f2d51713964864e93-Paper-Conference.pdf#page=6)) exempts the softmax output from low-bit activation quantization. There is also a separate choice about which tensors are transformed inside attention.

[models/int_llama_layer.py, L129–L142](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/int_llama_layer.py#L129-L142) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        query_states = self.qkt_matmul.quant_x1(query_states)
        key_states = self.qkt_matmul.quant_x2(key_states)

        # [bsz, nh, t, hd]
    
        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None
```

For the QK multiplication, the constructor sets `rotate=None` and the driver copies the ordinary activation configuration into both operand quantizers ([models/int_llama_layer.py, L93–L98](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/int_llama_layer.py#L93-L98), [quantize/duquant.py, L163–L168](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L163-L168)). This setting selects a normalized Hadamard on 128-feature blocks after RoPE ([quantize/quantizer.py, L104–L109](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L104-L109), [quantize/quantizer.py, L305–L313](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L305-L313), [utils.py, L116–L123](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/utils.py#L116-L123)). The same transform on both operands preserves their inner product before rounding.

[models/int_llama_layer.py, L165–L169](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/int_llama_layer.py#L165-L169) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = self.pv_matmul.quant_x1(attn_weights)
        value_states = self.pv_matmul.quant_x2(value_states)
        attn_output = self.pv_matmul(attn_weights, value_states)
```

The probability operand has 16 bits and returns before fixed-range rounding. The value operand has four bits and its own configuration without the activation clipping ratio or dual transform ([main.py, L395–L404](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L395-L404), [quantize/quantizer.py, L305–L309](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L305-L309), [quantize/quantizer.py, L375–L385](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/quantizer.py#L375-L385)). The cache tuple above is formed **before** value rounding at the probability/value multiplication. It holds decoded rounded keys and the projected values as floating tensors. This differs from storing a packed KV4 cache.

## 8. Separate the saved calibration parameters from the CUDA backend

The evaluation driver uses WikiText-2 and C4 next-token perplexity plus the selected zero-shot tasks ([main.py, L96–L141](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L96-L141), [main.py, L153–L161](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/main.py#L153-L161)). In the original workflow `QuantLinear` still calls `F.linear` after transforming and decoding its inputs ([quantize/int_linear.py, L24–L40](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/int_linear.py#L24-L40), [quantize/int_linear.py, L61–L66](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/int_linear.py#L61-L66)). With `--save_dir`, the output file is `duquant_parameters.pth` ([quantize/duquant.py, L371–L381](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L371-L381)).

[quantize/utils.py, L58–L64](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/utils.py#L58-L64) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
    for name, param in model.named_parameters():
        if name.find('smooth') > -1 or name.find('bound_factor') > -1 or name.find('trans') > -1 or name.find('post')>-1:
            destination[prefix + name] = param if keep_vars else param.detach()
    for name, param in model.named_buffers():
        if name.find('init_duquant_params') > -1 or name.find('R') > -1 or name.find('permutation_list') > -1:
            destination[prefix + name] = param if keep_vars else param.detach()
    return destination
```

The saved dictionary selects smoothing and clipping parameters, transform buffers and initialization flags. Resume starts from base weights and reloads this state per layer ([quantize/duquant.py, L158–L166](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L158-L166), [quantize/duquant.py, L197–L205](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/quantize/duquant.py#L197-L205), [models/int_llama_layer.py, L385–L407](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/models/int_llama_layer.py#L385-L407)). It still needs the original model.

The later CUDA code explicitly reuses the original activation search to export the two rotations and permutation ([duquant_cuda/calibration.py, L78–L100](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/duquant_cuda/calibration.py#L78-L100)). Its standalone linear has a different storage and execution contract.

[duquant_cuda/backend.py, L349–L356](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/duquant_cuda/backend.py#L349-L356) · commit `ed1dd6915dd569a7580f669579a3ed246ae0c4f5`

```python
def pack(q):
    return (q[..., ::2] | (q[..., 1::2] << 4)).contiguous()


def transform(x, r1, perm, r2):
    shape = x.shape
    z = (x.reshape(-1, 128) @ r1).reshape(-1, shape[-1])
    return (z[:, perm].reshape(-1, 128) @ r2).reshape(shape)
```

The constructor stores packed weights together with scale, zero and row sums ([duquant_cuda/backend.py, L416–L430](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/duquant_cuda/backend.py#L416-L430)). The forward path checks for contiguous FP16 CUDA inputs, then dispatches a small-input implementation or activation processing followed by the appropriate multiplication kernel ([duquant_cuda/backend.py, L702–L744](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/duquant_cuda/backend.py#L702-L744)). The newer symmetric weight export can encode signed values by adding eight and also offers GPTQ ([duquant_cuda/ptq.py, L34–L49](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/duquant_cuda/ptq.py#L34-L49), [duquant_cuda/ptq.py, L89–L116](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/duquant_cuda/ptq.py#L89-L116)). The README's newer benchmark configuration adds reconstruction and KV4 ([README.md, L79–L81](https://github.com/Hsu1023/DuQuant/blob/ed1dd6915dd569a7580f669579a3ed246ae0c4f5/README.md#L79-L81)). Those measurements cannot be assigned to the original zero-epoch command.

**Verification limits.** This is a static comparison of the pinned source and manuscript. The row-index and range examples illustrate the code's decisions. No downloaded code, calibration, checkpoint, kernel, test or benchmark was run.
