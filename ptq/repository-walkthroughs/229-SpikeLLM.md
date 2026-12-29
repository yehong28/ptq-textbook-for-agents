# SpikeLLM | Where do the extra spiking steps appear?

**Xingrun Xing, Boyan Gao, Zheng Liu, David A. Clifton, Shitao Xiao, Wanpeng Zhang, Li Du, Zheng Zhang, Guoqi Li and Jiajun Zhang.** *SpikeLLM: Scaling up Spiking Neural Network to Large Language Models via Saliency-based Spiking*, ICLR 2025. [Paper](https://openreview.net/pdf?id=ZadnlOHsHv) · [Archived text](https://openreview.net/pdf?id=ZadnlOHsHv) · [Pinned source](https://github.com/Xingrun-Xing2/SpikeLLM/tree/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891)

SpikeLLM allocates more representational levels to selected channels. For a four-bit activation with four merged steps, a linear input in the selected set gets a six-bit grid. The same experiment gives selected keys and values a five-bit grid. Both calculations run through ordinary floating-point matrix products. The difference arises in the quantizer constructors, before any attention scores are computed.

**Source boundary.** The checkout is `ptq/codebases/git-clones/Xingrun-Xing2/SpikeLLM/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891` at commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`. The README identifies the paper ([README.md, L1–L2](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/README.md#L1-L2)). The concrete experiments are in `arun.sh`. This trace compares its Llama-2-7B two-step and four-step W4A4 commands and checks how far the same code supports the paper's separate weight-spiking and additive experiments.

## 1. Translate the experiment names into calibration settings

**Main body.** Equation (5) in Section 4.1 ([p. 5](https://openreview.net/pdf?id=ZadnlOHsHv#page=5)) combines multiple binary events into a multilevel step. Table 2 ([p. 7](https://openreview.net/pdf?id=ZadnlOHsHv#page=7)) assigns two steps to 10% or four steps to 5% of channels in the W4A4 setting. Each step has 16 levels. Section 5 ([p. 7](https://openreview.net/pdf?id=ZadnlOHsHv#page=7), [p. 8](https://openreview.net/pdf?id=ZadnlOHsHv#page=8)) specifies WikiText2 calibration and layer-wise fitting.

[arun.sh, L13–L17](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/arun.sh#L13-L17) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```bash
CUDA_VISIBLE_DEVICES=2 nohup python main.py \
--model /share/xingxingrun/Llama-2-7b --eval_ppl \
--epochs 20 --output_dir ./log/llama2-7b-w4a4-t4-200 \
--wbits 4 --abits 4 --lwc --let \
--tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande --let_lr 1e-3 --alpha 0.75 --seed 2 --addbit 2 --low_p 0.95 > llama-2-7b-t4-200.log 2>&1 &
```

The companion command uses `--addbit 1 --low_p 0.9` ([arun.sh, L7–L11](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/arun.sh#L7-L11)). The script provides author-local model paths. The loader opens an FP16 model on CPU, then the driver freezes its parameters and overrides the sequence length to 2,048 ([models/LMClass.py, L22–L30](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/LMClass.py#L22-L30), [main.py, L269–L277](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L269-L277)). Defaults specify 128 WikiText2 windows and batch size one ([main.py, L200–L209](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L200-L209)). On a cache miss the loader samples offsets into a concatenated token stream ([datautils.py, L35–L54](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/datautils.py#L35-L54)). The driver fixes `initial_seed = 2` and passes it to the sampler. A cache hit reuses a file keyed by model family, dataset and count, omitting the seed and full model path ([main.py, L242–L248](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L242-L248), [main.py, L341–L353](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L341-L353)).

[main.py, L354–L359](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L354-L359) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        act_scales = None
        act_shifts = None
        if args.let:
            act_scales = torch.load(args.act_scales)
            act_shifts = torch.load(args.act_shifts)
        spike_omniquant(
```

The launcher enables learnable equivalent transformations (LET). Both files must be present at the paths resolved from the model basename ([main.py, L331–L334](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L331-L334)). The separate generator hooks linear inputs to collect absolute maxima and moving midranges, then saves both dictionaries ([generate_act_scale_shift.py, L30–L57](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/generate_act_scale_shift.py#L30-L57), [generate_act_scale_shift.py, L64–L72](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/generate_act_scale_shift.py#L64-L72), [generate_act_scale_shift.py, L105–L144](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/generate_act_scale_shift.py#L105-L144)). Llama later sets shifts to zero, although the initial file load is unconditional under LET. A checkout and a model alone leave this prerequisite unmet.

## 2. Determine which inputs rank the channels

**Main body.** Theorem 1 and Equation (9) in Section 4.3 ([p. 6](https://openreview.net/pdf?id=ZadnlOHsHv#page=6)) give activation saliency as `X ⊙ (WᵀWX)` with tokens in columns. Remark 2 ([p. 7](https://openreview.net/pdf?id=ZadnlOHsHv#page=7)) reduces that matrix to one score per channel and retains a static mask.

The quantization driver disables caching, intercepts block zero and stores its inputs, attention mask and position IDs ([spike_driven_quant/spike_omniquant.py, L90–L106](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L90-L106), [spike_driven_quant/spike_omniquant.py, L139–L179](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L139-L179)). It keeps separate tensors for the outputs of the original and progressively quantized networks ([spike_driven_quant/spike_omniquant.py, L199–L218](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L199-L218)). The replacement decoder wraps the attention projections, both attention products and all three MLP projections ([models/spike_llama_layer.py, L33–L45](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/spike_llama_layer.py#L33-L45), [models/spike_llama_layer.py, L72–L95](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/spike_llama_layer.py#L72-L95)). For each layer, quantization is initially disabled. The reference stream produces reconstruction targets, while a second pass through the unquantized current layer computes saliency using `quant_inps` from the already fitted prefix ([spike_driven_quant/spike_omniquant.py, L229–L251](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L229-L251)).

[spike_driven_quant/spike_omniquant.py, L67–L75](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L67-L75) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
    for name in subset:
        handles.append(subset[name].register_forward_hook(add_batch(name)))
    for j in range(samples):
        res = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
    for h in handles:
        h.remove()
    
    for name in subset:
        subset[name].static()
```

The hooks find both linear and matrix product wrappers ([spike_driven_quant/spike_omniquant.py, L43–L63](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L43-L63)). The linear wrapper uses tokens as rows, so the matrix products appear in the reverse orientation to the paper.

[spike_driven_quant/spike_linear.py, L61–L66](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L61-L66) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        inp = inp.to(dtype=torch.float32)
        weight = self.weight.data.to(dtype=torch.float32)

        grad = torch.mm(inp.squeeze(0), weight.transpose(0,1))
        grad = torch.mm(grad, weight).unsqueeze(0)
        inp = grad * (inp)
```

This computes `X ⊙ ((XWᵀ)W)` without differentiating the language model loss. The entries are signed. They are accumulated across examples, divided by the sample count and then averaged over tokens ([spike_driven_quant/spike_linear.py, L68–L82](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L68-L82)). Taking absolute values first could change the ordering.

[spike_driven_quant/spike_linear.py, L84–L88](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L84-L88) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        low_quota = int(self.low_p*input.shape[2])
        thresh = torch.sort(mean.flatten())[0][low_quota - 1]
        mask_low = mean <= thresh

        return mean, mask_low
```

The low mask includes all ties at the cutoff. For width 4,096 with distinct scores, the two-step setting keeps 3,686 low channels and promotes 410. The four-step setting keeps 3,891 low and promotes 205. The procedure is local to each projection, so two projections receiving the same activation can choose different channels. The placement of `static` inside the positive-epoch branch also matters. With zero epochs these masks retain their all-true initialization ([spike_driven_quant/spike_linear.py, L49–L54](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L49-L54), [spike_driven_quant/spike_matmul.py, L35–L40](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_matmul.py#L35-L40), [spike_driven_quant/spike_omniquant.py, L238–L247](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L238-L247)).

## 3. Trace the two attention operands and the cache

**Main body.** Figure 2 and Equation (7) ([p. 6](https://openreview.net/pdf?id=ZadnlOHsHv#page=6)) give salient K/V channels additional steps while keeping the other side of each product at one step. The Llama layer forms projected Q/K/V and applies rotary embeddings to Q and K first ([models/spike_llama_layer.py, L117–L125](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/spike_llama_layer.py#L117-L125)).

[models/spike_llama_layer.py, L135–L141](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/spike_llama_layer.py#L135-L141) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        past_key_value = (key_states, value_states) if use_cache else None

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        
        attn_weights = self.qkt_matmul((query_states, key_states.transpose(2, 3))) / math.sqrt(self.head_dim) 
```

A requested cache would contain the projected and rotated K and projected V before repetition and before the two attention-product quantizers. The products operate on repeated heads. Attention probabilities come from FP32 softmax cast back to the query dtype, then enter the second product ([models/spike_llama_layer.py, L151–L161](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/spike_llama_layer.py#L151-L161)). The calibration routine ends with caching disabled ([spike_driven_quant/spike_omniquant.py, L353–L360](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L353-L360)). These operations demonstrate simulated quantization at the point of use and provide no packed KV-cache format.

[spike_driven_quant/spike_matmul.py, L44–L49](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_matmul.py#L44-L49) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        qp = (inp[0].data).to(dtype=torch.float64) # q [b h l c_h] # attn [b h l l]
        kv = (inp[1].data).to(dtype=torch.float64) # k [b h c_h l] # v [b h l c_h]

        grad = torch.matmul(qp.transpose(2,3), qp) # [b h c_h c_h] # [b h l l]
        grad = torch.matmul(grad, kv)              # [b h c_h l]   # [b h l c_h]
        inp = grad * kv
```

For the first product, `qp` is Q and `kv` is Kᵀ. For the second they are P and V. The score is the second operand multiplied elementwise by the result of applying the first operand's Gram matrix. The Kᵀ reduction averages axis 3 and the V reduction averages axis 2, both token axes. Flattening the remaining head and feature scores gives a single cutoff across heads, with the quota based on the configured hidden width ([spike_driven_quant/spike_matmul.py, L58–L74](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_matmul.py#L58-L74), [models/spike_llama_layer.py, L90–L95](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/spike_llama_layer.py#L90-L95)).

This mask reduction differs from the reduction for *scales*. The affine quantizer always takes extrema over the last dimension ([spike_driven_quant/quantizer.py, L162–L189](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L162-L189)). Thus Kᵀ has a range across key positions per head feature, whereas V has a range across features per head and token. Calling both per-token based on their configuration names would hide the transposition.

## 4. Count the actual levels on the selected channels

**Main body.** Sections 3.1 and 4.1 ([p. 4](https://openreview.net/pdf?id=ZadnlOHsHv#page=4), [p. 5](https://openreview.net/pdf?id=ZadnlOHsHv#page=5)) explain the interpretation of spike sums as quantization levels and distinguish merged GPU execution from expanded one-bit events. The active mode makes the distinction concrete.

[spike_driven_quant/spike_linear.py, L52–L54](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L52-L54) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        self.mode = "fake_binary_simulate"
        self.steps = int(2**act_quant_params["addbit"])
        self.step_levels = 2**act_quant_params["n_bits"]
```

[spike_driven_quant/spike_linear.py, L110–L113](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L110-L113) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
            if self.training or self.mode == "fake_binary_simulate" or self.mode == "fake_quant":
                inputs = self.act_quantizer(inputs) * mask_low + self.act_quantizer_high(inputs) * (~mask_low)
                out = self.fwd_func(inputs, weight, bias, **self.fwd_kwargs)
                return out
```

The linear module creates two affine quantizers and applies both to the entire input before masking ([spike_driven_quant/spike_linear.py, L20–L37](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L20-L37)). The low and high grids therefore see the same extrema. The selected coordinates get the finer reconstruction, while the unselected coordinates still influence its scale. Rounding uses a straight-through gradient, and the forward pass rounds, adds the zero point, clips, subtracts the zero point and multiplies by scale ([spike_driven_quant/quantizer.py, L15–L19](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L15-L19), [spike_driven_quant/quantizer.py, L112–L124](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L112-L124)). The result goes to `F.linear`.

[spike_driven_quant/spike_matmul.py, L22–L25](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_matmul.py#L22-L25) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        self.x1_quantizer = UniformAffineQuantizer(**x1_quant_params)

        self.x2_quantizer = UniformAffineQuantizer(**x2_quant_params)
        self.x2_quantizer_high = UniformAffineQuantizer(**x2_quant_params, high=True, Refine=True)
```

[spike_driven_quant/quantizer.py, L46–L49](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L46-L49) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        if Refine:
            addbit = 1
        if high:
            n_bits += addbit
```

For ordinary linear inputs the high quantizer adds the configured extra bits. For the second operand of both attention products `Refine=True` forces one extra bit. The first operands use single quantizers. Q uses the base activation width and P passes through the 16-bit bypass ([main.py, L290–L323](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L290-L323), [spike_driven_quant/quantizer.py, L151–L160](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L151-L160), [spike_driven_quant/spike_matmul.py, L80–L92](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_matmul.py#L80-L92), [spike_driven_quant/spike_matmul.py, L115–L124](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_matmul.py#L115-L124)).

| W4A4 setting | Ordinary linear input | Selected linear input | Selected Kᵀ or V | Q in QKᵀ | P in PV |
| --- | --- | --- | --- | --- | --- |
| Two steps | 4 bits | 5 bits | 5 bits | 4 bits | Bypass |
| Four steps | 4 bits | 6 bits | 5 bits | 4 bits | Bypass |

At four steps the selected linear input has 64 nominal codes, compared with 32 for the selected attention operand. The latter still uses the new 5% target fraction. Changing step count therefore changes both selection and resolution for linear inputs, but only selection for K/V.

The dormant explicit simulation also deserves a separate check. One linear branch caps each event at 15, sums events and constructs a mixed activation. It then replaces that result with a linear call using the original input ([spike_driven_quant/spike_linear.py, L114–L134](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L114-L134)). Another branch explicitly multiplies stacked spikes ([spike_driven_quant/spike_linear.py, L136–L156](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L136-L156)). With a cap of 15, two events can sum to at most 30 and four to 60, short of the affine code maxima 31 and 63 ([spike_driven_quant/quantizer.py, L53–L60](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L53-L60)). Neither branch runs in the supplied commands. The paper's ACE and Sparse ACE comparisons ([p. 8](https://openreview.net/pdf?id=ZadnlOHsHv#page=8), Table 5 on [p. 9](https://openreview.net/pdf?id=ZadnlOHsHv#page=9)) cannot be inferred from the runtime of this dense simulation.

## 5. Follow the masks through fitting and export

After collecting the masks, the driver enables activation quantization and initializes smooth scales from observed maxima and weight magnitudes. The launcher sets α to 0.75. The Q/K balancing factor starts at one, and the Llama branch excludes shifts from the optimizer ([spike_driven_quant/spike_omniquant.py, L251–L274](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L251-L274), [spike_driven_quant/utils.py, L8–L29](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/utils.py#L8-L29)). Learnable clipping shrinks each weight row's extrema through sigmoid factors ([spike_driven_quant/quantizer.py, L77–L89](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L77-L89), [spike_driven_quant/quantizer.py, L170–L185](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L170-L185)). Each optimizer step temporarily applies the normalization-to-projection, V-to-output and reciprocal Q/K transformations and fake-quantizes the weights ([spike_driven_quant/utils.py, L62–L77](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/utils.py#L62-L77), [spike_driven_quant/utils.py, L93–L101](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/utils.py#L93-L101), [models/transformation.py, L63–L69](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/models/transformation.py#L63-L69)).

[spike_driven_quant/spike_omniquant.py, L292–L297](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L292-L297) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
                        with traincast():
                            smooth_and_quant_temporary(qlayer, args, is_llama)
                            quant_out = qlayer(quant_inps[index:index+args.batch_size,], attention_mask=attention_mask_batch,position_ids=position_ids)[0]
                            loss = loss_func(fp_inps[index:index+args.batch_size,], quant_out)
                            if args.aug_loss:
                                loss += loss_func(fp_inps_2[index:index+args.batch_size,], quant_out)
```

AdamW uses separate groups for the transformation and clipping parameters. The active objective is block-output MSE between the reference stream and the quantized stream. The second loss is optional and disabled here ([main.py, L213–L220](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L213-L220), [spike_driven_quant/spike_omniquant.py, L277–L305](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L277-L305)). The masks stay fixed through all 20 epochs.

[spike_driven_quant/utils.py, L131–L136](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/utils.py#L131-L136) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        smooth_q_k_inplace(model.self_attn.q_proj, model.self_attn.k_proj,
                            model.qkt_smooth_scale)
    for name, module in model.named_modules():
        if isinstance(module, SpikeQuantLinear):
            module.weight = module.weight_quantizer(module.weight)
            module.use_temporary_parameter=False
```

The final pass folds the transforms into the block and writes reconstructed weights. Replaying that block advances the quantized inputs. The driver stores scale and zero-point buffers and saves `omni_parameters.pth` incrementally ([spike_driven_quant/spike_omniquant.py, L313–L328](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L313-L328), [spike_driven_quant/quantizer.py, L191–L195](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/quantizer.py#L191-L195)).

[spike_driven_quant/utils.py, L31–L37](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/utils.py#L31-L37) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
def omni_state_dict(model, destination=None, prefix='', keep_vars=False):
    if destination is None:
        destination = OrderedDict()
    for name, param in model.named_parameters():
        if name.find('smooth') > -1 or name.find('bound_factor') > -1 or name.find('mask') > -1:
            destination[prefix + name] = param if keep_vars else param.detach()
    return destination
```

The filter mentions masks, yet it iterates over parameters. Both `mask_low_mse` tensors are registered as buffers. The ordinary resume path therefore relies on recomputing them before loading the partial state ([spike_driven_quant/spike_omniquant.py, L238–L247](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L238-L247), [spike_driven_quant/spike_omniquant.py, L273–L274](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L273-L274)). A full `save_pretrained` export is separately gated by `--save_dir`, absent from the launcher ([main.py, L368–L384](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L368-L384)). The optional packing branch requires at least 16 activation bits ([spike_driven_quant/spike_omniquant.py, L332–L347](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_omniquant.py#L332-L347)). The W4A4 runs instead evaluate the in-memory model on WikiText2 and C4, then request the six zero-shot tasks listed in Section 5 ([main.py, L96–L119](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L96-L119), [main.py, L121–L156](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L121-L156)).

## 6. Bound the evidence for weight spiking

**Main body.** Equation (10) ([p. 7](https://openreview.net/pdf?id=ZadnlOHsHv#page=7)) ranks weights with an inverse Hessian diagonal. Section 5.2 ([p. 10](https://openreview.net/pdf?id=ZadnlOHsHv#page=10)) separately studies additive ternary layers from Equation (6). The W4A4 script supplies conventional weight clipping settings without a high-order weight branch ([main.py, L281–L289](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/main.py#L281-L289), [spike_driven_quant/spike_linear.py, L30–L37](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/spike_linear.py#L30-L37)). Its salience hooks operate on inputs.

[spike_driven_quant/gptq.py, L29–L35](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/gptq.py#L29-L35) · commit `2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891`

```python
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.low_quantizer = low_quantizer
        self.high_quantizer = high_quantizer
        self.mid_quantizer = mid_quantizer
        self.salient_metric = salient_metric  # "magnitude" or "hessian"
        self.disable_gptq = disable_gptq
```

The separate `MaskHelper` constructor accepts only the layer, yet reads several names absent from its arguments and module globals ([spike_driven_quant/gptq.py, L1–L28](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/gptq.py#L1-L28)). Its batch method accumulates a Gram matrix and the file ends there ([spike_driven_quant/gptq.py, L37–L57](https://github.com/Xingrun-Xing2/SpikeLLM/blob/2acef4e503a8fd6cfc3e0fd9dd78a2bf58bea891/spike_driven_quant/gptq.py#L37-L57)). The traced launcher supplies neither the remaining inverse-diagonal ranking nor a ternary accumulation kernel. Simply setting `--wbits 2` would change the ordinary affine grid.

**Verification limits.** This is a static comparison of the pinned release and the main text. Channel counts assume distinct scores. No model, author-local statistics, calibration run, spiking hardware or evaluation suite was used. The W4A4 simulation is traceable while the separate additive and weight-spiking results remain unverified.
