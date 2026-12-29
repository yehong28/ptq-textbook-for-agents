# 126 · SliderQuant: Accurate Post-Training Quantization for LLMs

[ICLR 2026 manuscript](https://openreview.net/pdf?id=YNqZqw4fLT) · [Local manuscript text](https://openreview.net/pdf?id=YNqZqw4fLT) · [deep-optimization/SliderQuant at `bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf`](https://github.com/deep-optimization/SliderQuant/tree/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf)

SliderQuant reconstructs overlapping sets of decoder layers. [Eq. 1, §3.1, p. 4](https://openreview.net/pdf?id=YNqZqw4fLT#page=4) measures the mismatch at a window's output. Two loops matter for reproducing that objective. The outer loop determines how much of each matrix has been quantized, and the inner loop determines which layers can change together. The released Llama-2-7B W2A16 example also changes the window width, stride and learnable parameters relative to the paper's general formulation.

## 1. Resolve the two invocations

The instructions in [README.md L91–118](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/README.md#L91-L118) select a task directory. The shell sources [task_list.conf L1–10](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/task_list.conf#L1-L10), specifying one worker and the two-bit configuration. The training launcher runs a distributed fit and then a second interpreter with `--test_mode --weight_merge --resume` ([auto_train_ddp.sh L116–132](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/auto_train_ddp.sh#L116-L132)). Standalone evaluation makes the same choice of weights ([auto_test_one.sh L115–122](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/auto_test_one.sh#L115-L122)).

[configs/llama2-7b-w2a16/config.yaml L1–12](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/configs/llama2-7b-w2a16/config.yaml#L1-L12)

```yaml
model: model_zoo/Llama-2-7b-hf
wbits: 2   
abits: 16
epochs: 60
use_bfloat16: true
eval_ppl: true
quant_mode: lora_only  # [fp16,slider,lora_only] slider is for W4A4, lora_only is for WXA16.
batch_size: 3
low_memory: true
nsamples: 128        # the num pf calibration data
calib_dataset: wikitext2       
test_datasets: wikitext2,c4
```

The parser sets defaults from YAML and parses the command line again. Test mode, weight merging, tasks, output location and perplexity flags are among the exclusions from YAML ([main.py L151–160](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L151-L160)). Weight and activation options are populated separately ([main.py L228–242](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L228-L242)). The weight grid defaults to per-output-channel asymmetric quantization with no smaller group and the calibration length defaults to 2,048 ([main.py L86–87](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L86-L87), [main.py L116–119](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L116-L119), [main.py L134–137](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L134-L137)).

The controller loads a cached calibration loader or collects WikiText-2 samples and shuffles them ([main.py L273–306](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L273-L306)). The ordinary 2,048-token cache filename contains model name, corpus and sample count but lacks a seed. A change in the sampling seed alone may therefore reuse an old sample. The first-layer catcher saves hidden states on CPU along with attention and position metadata ([quantize/sliderquant.py L277–310](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L277-L310)). There is no second teacher model in this configuration ([main.py L53–54](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L53-L54), [main.py L308–321](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L308-L321)).

## 2. Count the outer stages and the actual windows

**Main body.** [Fig. 2 and §3, p. 5](https://openreview.net/pdf?id=YNqZqw4fLT#page=5) grow the shallow window from layer zero, move a two-layer middle window by one layer and shrink the deep window toward the last layer. The default edges contain four layers each. Two stages with $\gamma=0.5$ extend the quantized portion from half to all of each matrix. **Appendix B.4 and Table A, p. 16** reiterate the middle width and stride and list 60 epochs for W2A16.

[configs/llama2-7b-w2a16/config.yaml L15–17](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/configs/llama2-7b-w2a16/config.yaml#L15-L17)

```yaml
num_layer: 4     # middle sliding window size
sliding_layer: 2  # middle sliding stride
fill_window_size: 4   # progressive sliding size
```

[quantize/sliderquant.py L439–441](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L439-L441)

```python
        if args.fill_start_window_size is not None:
            start_layer_windows_scheduler = [list(range(i+1))  for i in range(args.fill_start_window_size)]
            start_len = (args.fill_start_window_size -  args.sliding_layer)
```

[quantize/sliderquant.py L446–448](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L446-L448)

```python
        if args.fill_end_window_size is not None:
            end_start_layer_windows_scheduler = [list(range(total_num_layers-args.fill_end_window_size +i,total_num_layers))  for i in range(args.fill_end_window_size)]
            end_len = (args.fill_end_window_size -  args.sliding_layer)
```

[quantize/sliderquant.py L452–460](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L452-L460)

```python
        mid_len = total_num_layers - start_len - end_len

        mid_round = math.ceil((mid_len - args.num_layer) / args.sliding_layer) + 1 
        mid_layer_windows_scheduler = [
            [i for i in range(r * args.sliding_layer + start_len , min(r * args.sliding_layer + args.num_layer + start_len ,len(layers)))]
            for r in range(mid_round)
        ]
        layer_windows_scheduler = start_layer_windows_scheduler + mid_layer_windows_scheduler + end_start_layer_windows_scheduler
        num_round = len(layer_windows_scheduler)
```

For the 32-layer case, the edge lengths subtracted before forming the middle are $4-2=2$ each. That leaves 28 positions, giving $1+\lceil(28-4)/2\rceil=13$ middle windows. The schedule in zero-based inclusive notation is

| Phase | Windows in order | Count per stage |
|---|---|---:|
| Grow | [0], [0,1], [0,2], [0,3] where each pair denotes an inclusive interval | 4 |
| Move | [2,5], [4,7], …, [26,29] | 13 |
| Shrink | [28,31], [29,31], [30,31], [31] | 4 |

The first middle window shares layers 2 and 3 with the final growing window. At the other end, the last middle window shares 28 and 29 with the first shrinking window. This yields 21 windows per stage. With the paper's width two, stride one and one shared layer at each boundary, the same recurrence gives 25 middle windows and 33 total. The counts of layer appearances are closer, 72 and 70, because the wider middle windows process twice as many layers at once.

**Loop order.** The YAML has `quant_rate: 0.5` ([configs/llama2-7b-w2a16/config.yaml L21–26](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/configs/llama2-7b-w2a16/config.yaml#L21-L26)). With the default two steps and no explicit rate list ([main.py L58–60](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L58-L60), [main.py L91–99](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L91-L99)), the scheduler generates both fractions independently of that single rate.

[quantize/sliderquant.py L392–395](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L392-L395)

```python
    init_quant_rate = args.quant_rate

    if args.quant_rate_list is None:
        args.quant_rate_list = np.linspace(0, 1, args.quant_step+1).tolist()[1:]
```

[quantize/sliderquant.py L493–499](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L493-L499)

```python
    for step,quant_rate in enumerate(args.quant_rate_list):
        if args.circular_aug is True and  step+1 == len(args.quant_rate_list):
            windows_quant_inps[:,-1] =    copy.deepcopy(inps)
            windows_fp_inps[:,-1]    =    copy.deepcopy(inps)  
        else:
            windows_quant_inps =    copy.deepcopy(inps).unsqueeze(1).repeat(1,args.last_round_inp_num,1, 1) # if None, not need cache. if True, need but had not been cached  
            windows_fp_inps    =    copy.deepcopy(windows_quant_inps) # if None, not need cache. if True, need but had not been cached
```

The generated rate is assigned before the round loop ([quantize/sliderquant.py L512–531](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L512-L531)). All 21 windows run at one half before the schedule restarts from the first input at one. Each window receives $60/2=30$ epochs per stage ([quantize/sliderquant.py L607–608](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L607-L608)). The model is initialized once before either sweep ([quantize/sliderquant.py L406–418](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L406-L418)). Learned parameters carry forward, while the optimizer and its linear schedule are rebuilt for each round ([quantize/sliderquant.py L624–643](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L624-L643)). Thus two passes over the stack differ from completing both rates in one window before moving on.

## 3. Resolve what Eq. 2 learns

[Eq. 2, p. 6](https://openreview.net/pdf?id=YNqZqw4fLT#page=6) uses reciprocal input scaling, a corresponding weight scaling and an additive rank-four update before quantization. The launcher has an equivalent-transformation flag enabled by default ([main.py L124–127](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L124-L127)), but the layer initializer excludes `lora_only` from that transform ([train_utils.py L54–76](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/train_utils.py#L54-L76)). The YAML also sets the scale learning rate to zero ([configs/llama2-7b-w2a16/config.yaml L35–39](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/configs/llama2-7b-w2a16/config.yaml#L35-L39)). Each selected layer takes one rank-four adapter per wrapped projection ([quantize/sliderquant.py L363–381](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L363-L381), [models/int_llama_layer.py L40–61](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L40-L61), [models/int_llama_layer.py L165–196](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L165-L196)). These settings give a weight-only specialization of Eq. 2.

[quantize/int_linear_lora.py L78–82](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/int_linear_lora.py#L78-L82)

```python
        if self.r >0 :  #sign_lora is in weight_quantizer
            out_features, in_features = self.weight.shape
            self.lora_A = nn.ParameterList([nn.Parameter(self.weight.new_zeros((r, in_features))) for _ in range(self.lora_iter_num)])
            self.lora_B = nn.ParameterList([nn.Parameter(self.weight.new_zeros((out_features, r))) for _ in range(self.lora_iter_num)])
            self.scaling = self.lora_alpha / r
```

The first factor uses Kaiming initialization and the second starts at zero ([quantize/int_linear_lora.py L94–99](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/int_linear_lora.py#L94-L99)). With the default LoRA multiplier of one ([quantize/int_linear_lora.py L42–49](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/int_linear_lora.py#L42-L49)), PyTorch storage gives $W_{\rm eff}=W+BA/4$. This transposes the factor order relative to the paper's right multiplication by weights. The constant can be absorbed into the factors for representation, although it affects their gradients.

[quantize/int_linear_lora.py L114–121](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/int_linear_lora.py#L114-L121)

```python
        if self.merged:
            weight = weight
        else:
            if self.use_temporary_parameter or self.use_weight_quant:
                if self.r > 0:
                    weight = self.weight_quantizer(weight + self.lora_B[0] @ self.lora_A[0] * self.scaling, self.quant_rate)
                else:
                    weight = self.weight_quantizer(weight, self.quant_rate)
```

[models/int_llama_layer.py L428–430](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L428-L430)

```python
        else:
            self.set_quant_state(weight_quant=True,act_quant=bool(args.abits<16),quant_rate=args.quant_rate)
            self.clear_temp_variable()
```

The ordinary inputs bypass activation quantization since `abits=16`. In the decoder forward path `lora_only` also skips temporary smoothing ([models/int_llama_layer.py L466–475](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L466-L475)). There is no separately applied floating-point adapter output after the weight product. Quantization sees the summed matrix.

**Optimizer.** The clip parameters remain trainable. With batch size three, the visible base rates of 0.0005 for the factors and 0.01 for clipping become optimizer group rates of 0.0015 and 0.03 before scheduling. The channel scale group is absent. The multiplication by batch size is unconditional at this site, even though the log prints a separate auto-scaling flag.

[quantize/sliderquant.py L620–621](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L620-L621)

```python
            lr_factor = args.batch_size
            logger.info(f"auto lr scale is {args.auto_lr_scale} lora_lr is {args.lora_lr*lr_factor} scale_lr is {args.scale_lr*lr_factor} lwc_lr is {args.lwc_lr*lr_factor}")
```

[quantize/sliderquant.py L627–632](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L627-L632)

```python
            if args.use_lora is True and (r not in littlt_bs_round or args.quant_mode == "lora_only"):
                params.append({"params":get_slider_parameters(sub_layers, ["lora_"]),"lr":args.lora_lr*lr_factor,"weight_decay":0.0})
            if args.scale_lr > 0:
                params.append({"params":get_slider_parameters(sub_layers, ["scale"]),"lr":args.scale_lr*lr_factor,"weight_decay":0.0})
            if args.lwc_lr > 0:
                params.append({"params":get_lwc_parameters(sub_layers),"lr":args.lwc_lr*lr_factor,"weight_decay":0.0})
```

[Appendix B.4, Table A](https://openreview.net/pdf?id=YNqZqw4fLT#page=16) lists 0.0001 for LoRA. The distinction between this value, the YAML entry and the rate passed into AdamW matters when matching an optimization trajectory.

## 4. Which half of a matrix is quantized?

**Main body.** The two-stage description on [p. 5](https://openreview.net/pdf?id=YNqZqw4fLT#page=5) leaves the fitting population for a partial matrix open. **Appendix B.1** describes the uniform quantizer. The release computes the grid before slicing out the prefix.

[quantize/quantizer.py L166–174](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/quantizer.py#L166-L174)

```python
        if self.n_bits >= 16 or not self.enable:
            return x
        if self.metric == "fix0to1":
            return x.mul_(2**self.n_bits-1).round_().div_(2**self.n_bits-1)

        if self.dynamic_method == "per_token" or self.dynamic_method == "per_channel":
            self.per_token_dynamic_calibration(x)
        else:
            raise NotImplementedError()   
```

For the weight configuration, the extrema reduce along each row of the complete refined matrix. Learned sigmoid factors multiply the upper and lower extrema independently. The asymmetric spacing is the clipped range divided by three and the zero point is the rounded negative lower bound in units of the step ([quantize/quantizer.py L200–227](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/quantizer.py#L200-L227)). Code selection uses straight-through rounding followed by zero-point addition, clamping, subtraction and multiplication by the spacing ([quantize/quantizer.py L138–157](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/quantizer.py#L138-L157)).

[quantize/quantizer.py L183–190](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/quantizer.py#L183-L190)

```python
        if quant_rate < 0.99:
            x_dim_size = x.shape[-1]
            quant_dim_size =  clamp(math.ceil(x.shape[-1] * quant_rate),0,x_dim_size)
            quant_x = self.fake_quant(x[...,:quant_dim_size], self.scale[:scale_quant_dim_size], self.round_zero_point[:scale_quant_dim_size])
            non_quant_x = x[..., quant_dim_size:]
            x = torch.cat((quant_x, non_quant_x), dim=-1)
        else:
            x = self.fake_quant(x, self.scale, self.round_zero_point)
```

With no groups, every row's parameters remain available ([quantize/quantizer.py L177–181](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/quantizer.py#L177-L181)). Stage one quantizes the first $\lceil d_{\rm in}/2\rceil$ columns of each projection and concatenates the unrounded suffix. This suffix already includes the low-rank update. The procedure does not select half the projection modules.

**Independent arithmetic.** Hold both clipping multipliers at one for illustration. The row $(0,1,2,9)$ gives spacing 3 and rounds the second entry to zero in the first stage. If only the suffix changes to $(2,3)$, the spacing becomes 1 and the same second entry decodes to one. Thus an unrounded weight can affect a rounded value before its own code is active.

## 5. Track the two inputs to the reconstruction loss

For weight-only quantization, [Eq. 1, p. 4](https://openreview.net/pdf?id=YNqZqw4fLT#page=4) writes one input $X$ on both sides. At the initial window the two tensors do coincide. The released path then propagates two different prefixes.

The default teacher uses the same layer objects in a mode that disables weight and activation quantization and clears temporary parameters ([quantize/sliderquant.py L470–477](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L470-L477), [train_utils.py L156–169](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/train_utils.py#L156-L169), [models/int_llama_layer.py L388–395](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L388-L395)). The reference output is computed from the full-precision trajectory ([quantize/sliderquant.py L572–602](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L572-L602)). The distributed student wrapper switches layers back to their active modes for each call ([quantize/sliderquant.py L647–658](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L647-L658), [train_utils.py L193–222](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/train_utils.py#L193-L222)).

[quantize/sliderquant.py L132–136](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L132-L136)

```python
            for w_idx in range(quant_input_list.shape[1]):
                quant_input,fp_input,quant_tar,fp_tar = quant_input_list[:,w_idx],fp_input_list[:,w_idx],quant_tar_list[:,w_idx],fp_tar_list[:,w_idx]
                inp_list = [quant_input] if args.use_fp_inp_loss is False else [quant_input,fp_input]
                for inp_idx,inp in enumerate(inp_list):
                    if inp_idx == 0 and (args.use_base_loss == "none" or args.use_base_loss == "last" and w_idx != quant_input_list.shape[1] -1) and args.use_quant_tar_loss is False:
```

[quantize/sliderquant.py L151–155](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L151-L155)

```python
                        if inp_idx == 0:
                            # out is quant_out
                            if args.use_base_loss == "all" or  (w_idx == quant_input_list.shape[1] -1 and args.use_base_loss == "last"):
                                loss_base = loss_func(out, fp_tar.to(out.device))
                                loss_list.append(loss_base)
```

With one cached history, base loss `last`, both auxiliary losses off and MSE enabled ([main.py L119–119](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L119-L119), [main.py L130–133](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/main.py#L130-L133), [quantize/sliderquant.py L536–542](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L536-L542)), this reduces to the mean squared difference between the student's output on the propagated student input and the teacher's output on the propagated teacher input. Backpropagation and the update follow at [quantize/sliderquant.py L175–197](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L175-L197).

[quantize/sliderquant.py L691–693](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L691-L693)

```python
            sliding_layer = layer_windows_scheduler[min(r+1,num_round-1)][0] - layer_windows_scheduler[r][0]
            if r < num_round-1 and sliding_layer>0:  
                sub_layers = to_dev(sub_layers, [dev] * len(sub_layers))  #single gpu   
```

The difference between consecutive **start** indices determines how far to advance. A growing window keeps both inputs fixed. At the first middle window, the teacher and student each consume two layers of their own trajectory to produce the input at layer 2. Their cached inputs can now differ despite 16-bit activations ([quantize/sliderquant.py L695–722](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L695-L722)). Only the departing prefix is advanced. Forwarding the entire old window would process its overlapping layers twice.

## 6. What survives the final sweep?

The driver updates a shared dictionary by layer number after each window. A repeated layer replaces its previous entry ([quantize/sliderquant.py L724–746](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L724-L746)). On the distributed path rank zero writes `slider_parameters.pth`. The filter stores selected parameters rather than a dense export of the frozen base.

[quantize/utils.py L246–252](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/utils.py#L246-L252)

```python
def slider_state_dict(model, destination=None, prefix='', keep_vars=False):
    if destination is None:
        destination = OrderedDict()
    for name, param in model.named_parameters():
        if name.find('smooth') > -1 or name.find('bound_factor') > -1 or name.find('lora_') > -1 or name.find('Q_') > -1 :
            destination[prefix + name] = param if keep_vars else param.detach()
    return destination
```

The test command reads that dictionary, applies per-layer parameters with `strict=False`, skips the round loop and requests merged weights ([quantize/sliderquant.py L351–360](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L351-L360), [train_utils.py L97–110](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/train_utils.py#L97-L110), [quantize/sliderquant.py L522–530](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L522-L530), [quantize/sliderquant.py L752–758](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/sliderquant.py#L752-L758), [train_utils.py L132–148](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/train_utils.py#L132-L148)). In merge mode it disables subsequent on-the-fly weight quantization, sets the adapter's merged flag and folds the reconstructed weight once ([models/int_llama_layer.py L395–407](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L395-L407)).

[models/int_llama_layer.py L410–417](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/models/int_llama_layer.py#L410-L417)

```python
                            if args.lora_rank > 0 :
                                for i in range(module.lora_iter_num):
                                    if args.export_model_path and args.export_model_mode =="fp16":
                                        module.weight = module.weight + module.lora_B[i] @ module.lora_A[i] * module.scaling
                                    else:
                                        module.weight = module.weight_quantizer(module.weight + module.lora_B[i] @ module.lora_A[i] * module.scaling)
                            else:
                                module.weight = module.weight_quantizer(module.weight)
```

The explicit floating-point export alternative is gated on an export path. The selected test invocation takes the quantizer branch, whose default rate is one. The projection then uses the stored reconstructed tensor with the ordinary forward operator ([quantize/int_linear_lora.py L124–131](https://github.com/deep-optimization/SliderQuant/blob/bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf/quantize/int_linear_lora.py#L124-L131)). The adapter checkpoint, merged floating tensor and packed two-bit deployment weights are different artifacts. No packed kernel, training, external checkpoint or model output was tested here.
