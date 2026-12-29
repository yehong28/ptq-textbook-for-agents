# 176 · FP8 Quantization: The Power of the Exponent

[NeurIPS 2022 manuscript](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf) · [Qualcomm-AI-research/FP8-quantization at `ede19a9bbe603edf9ec106af7545d9691b3a350c`](https://github.com/Qualcomm-AI-research/FP8-quantization/tree/ede19a9bbe603edf9ec106af7545d9691b3a350c)

FP8 assigns more widely spaced reconstruction levels to larger magnitudes. The number of exponent bits governs how many ranges are available. The mantissa controls the spacing inside each range. There is also a continuous choice, the maximum $c$ that the grid must cover. The ImageNet example fixes the bit split and calibrates that maximum separately for different tensors.

## 1. Resolve the example to an actual format

**Main body.** [§2.3, p. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=3) introduces a scale for the floating grid. [§§5.1–5.2, p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=7) consider several ways of calibrating weights and activations. The supplied example describes one setting within this family.

[README.md L63–68](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/README.md#L63-L68)

```bash
python image_net.py validate-quantized --images-dir </PATH/TO/IMAGENET> 
--architecture <ARCHITECTURE_NAME> --batch-size 64 --seed 10
--model-dir </PATH/TO/PRETRAINED/MODEL> # only needed for MobileNet-V2
--n-bits 8  --cuda --load-type fp32 --quant-setup all --qmethod fp_quantizer --per-channel 
--fp8-mantissa-bits=5 --fp8-set-maxval --no-fp8-mse-include-mantissa-bits
--weight-quant-method=current_minmax --act-quant-method=allminmax --num-est-batches=1 
```

The lines form an argument list to be joined after substituting paths and the model name. This trace takes `resnet18_quantized`, one of the two architectures named at [README.md L71–71](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/README.md#L71-L71). It uses the pretrained FP32 path with batch size 64 and seed 10. That explicit load type matters because the validation command otherwise defaults to loading a quantized state ([image_net.py L36–48](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/image_net.py#L36-L48), [utils/click_options.py L62–66](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L62-L66), [utils/qat_utils.py L12–30](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/qat_utils.py#L12-L30), [models/resnet_quantized.py L136–150](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/models/resnet_quantized.py#L136-L150)).

Both weight and activation quantization default on ([utils/click_options.py L320–364](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L320-L364)). The activation method falls back to the weight method and its width falls back to the weight width ([utils/click_options.py L436–436](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L436-L436), [quantization/base_quantized_classes.py L71–75](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/base_quantized_classes.py#L71-L75)). The option `fp_quantizer` maps to `FPQuantizer` ([quantization/quantization_manager.py L22–25](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantization_manager.py#L22-L25)). The FP8 options enter both weight and activation dictionaries ([utils/click_options.py L490–508](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L490-L508), [quantization/base_quantized_classes.py L89–100](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/base_quantized_classes.py#L89-L100)).

[utils/click_options.py L445–457](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L445-L457)

```python
    @click.option("--fp8-maxval", type=float, default=None)
    @click.option("--fp8-mantissa-bits", type=int, default=4)
    @click.option("--fp8-set-maxval/--no-fp8-set-maxval", is_flag=True, default=False)
    @click.option("--fp8-learn-maxval/--no-fp8-learn-maxval", is_flag=True, default=False)
    @click.option(
        "--fp8-learn-mantissa-bits/--no-fp8-learn-mantissa-bits", is_flag=True, default=False
    )
    @click.option(
        "--fp8-mse-include-mantissa-bits/--no-fp8-mse-include-mantissa-bits",
        is_flag=True,
        default=True,
    )
    @click.option("--fp8-allow-unsigned/--no-fp8-allow-unsigned", is_flag=True, default=False)
```

The example overrides the mantissa to five and enables setting the maximum from observed ranges. The flags for learning either parameter and for allowing unsigned values stay off. Thus the sign consumes one bit, the mantissa five and the exponent two, the paper's 5M2E convention. A nonnegative activation tensor still uses this signed layout. The MSE option does not initiate a search when the chosen estimators are min/max estimators.

## 2. Locate quantization relative to the residual and normalization

The ResNet wrapper converts the main sequence and final linear layer under the `all` setting ([models/resnet_quantized.py L49–78](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/models/resnet_quantized.py#L49-L78), [models/resnet_quantized.py L91–124](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/models/resnet_quantized.py#L91-L124)). In a basic residual block the main branch contains convolution, batch normalization, ReLU, convolution and batch normalization. The downsample, if present, is converted separately ([models/resnet_quantized.py L29–37](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/models/resnet_quantized.py#L29-L37)).

[models/resnet_quantized.py L39–46](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/models/resnet_quantized.py#L39-L46)

```python
    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.features(x)

        out += residual
        out = self.relu(out)

        return self.quantize_activations(out)
```

The block's own activation quantizer runs after addition and ReLU. Within a branch, the converter also recognizes adjacent convolution and normalization modules. The helper is called `fold_bn`. Its implementation copies the weights, affine parameters and running statistics into a common module ([quantization/autoquant_utils.py L266–289](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/autoquant_utils.py#L266-L289), [quantization/autoquant_utils.py L298–306](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/autoquant_utils.py#L298-L306)).

[quantization/quantized_folded_bn.py L35–48](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantized_folded_bn.py#L35-L48)

```python
        # Get quantized weight
        weight, bias = self.get_params()
        res = self.run_forward(x, weight, bias)

        res = F.batch_norm(
            res,
            self.running_mean,
            self.running_var,
            self.gamma,
            self.beta,
            self.training,
            self.momentum,
            self.epsilon,
        )
```

The forward operation still computes batch normalization after the convolution with its quantized weight. This distinction resolves the apparent tension with [§5.1](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=7), which describes avoiding folding the normalization constants into weights before quantization. The wrapper can then apply an activation function and quantize its output ([quantization/quantized_folded_bn.py L49–56](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantized_folded_bn.py#L49-L56)). The input-quantization switch is tied to a different setup, `LSQ_paper` ([utils/click_options.py L490–502](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L490-L502)).

## 3. Fit one range per weight channel and one per activation tensor

[image_net.py L57–70](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/image_net.py#L57-L70)

```python
    if load_type == "fp32":
        # Estimate ranges using training data
        pass_data_for_range_estimation(
            loader=dataloaders.train_loader,
            model=model,
            act_quant=config.quant.act_quant,
            weight_quant=config.quant.weight_quant,
            max_num_batches=config.quant.num_est_batches,
        )
        # Ensure we have the desired quant state
        model.set_quant_state(config.quant.weight_quant, config.quant.act_quant)

    # Fix ranges
    model.fix_ranges()
```

The training loader supplies the data. During this first pass the model is in evaluation mode and the helper runs without gradients. It checks the batch limit **after** processing a batch ([quantization/utils.py L74–81](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/utils.py#L74-L81), [quantization/utils.py L98–115](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/utils.py#L98-L115)). With the example's limit of one, the first training batch determines the observed activation extrema.

[quantization/hijacker.py L50–55](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/hijacker.py#L50-L55)

```python
        self.activation_quantizer = QuantizationManager(
            qmethod=self.act_method,
            init=self.act_range_method,
            qparams=self.act_qparams,
            range_estim_params=self.act_range_options,
        )
```

[quantization/hijacker.py L62–68](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/hijacker.py#L62-L68)

```python
        self.weight_quantizer = QuantizationManager(
            qmethod=self.method,
            init=self.weight_range_method,
            per_channel=self.per_channel_weights,
            qparams=self.weight_qparams,
            range_estim_params=weight_init_params,
        )
```

The per-channel flag goes to the weight manager. The activation manager keeps the default `per_channel=False` ([quantization/quantization_manager.py L52–72](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantization_manager.py#L52-L72)). The current min/max estimator flattens each weight channel after the leading axis and takes the extrema along that flattened dimension ([quantization/range_estimators.py L59–76](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/range_estimators.py#L59-L76)). For a convolution this gives one range for each output channel. The activation estimator takes extrema over its tensor and updates the minimum and maximum over all observed calls ([quantization/range_estimators.py L79–100](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/range_estimators.py#L79-L100)). A single batch can still call a shared module more than once.

[quantization/quantization_manager.py L114–122](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantization_manager.py#L114-L122)

```python
    def forward(self, x):
        if self.state == Qstates.estimate_ranges or (
            self.state == Qstates.estimate_ranges_train and self.training
        ):
            # Note this can be per tensor or per channel
            cur_xmin, cur_xmax = self.range_estimator(x)
            self.set_quant_range(cur_xmin, cur_xmax)

        return self.quantizer(x)
```

While estimating, the manager passes the range to the quantizer **before** rounding the same input. Thus subsequent modules can observe errors from already quantized upstream layers during calibration. Fixing the range changes the manager state and stops the estimator updates ([quantization/quantization_manager.py L89–98](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantization_manager.py#L89-L98)). It does not disable quantization.

[quantization/quantizers/fp8_quantizer.py L236–240](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L236-L240)

```python
            mx = torch.abs(torch.max(torch.abs(x_min), x_max))
            self.maxval = mx

            if not isinstance(self.maxval, torch.Tensor) or len(self.maxval.shape) == 0:
                self.maxval = torch.Tensor([self.maxval])
```

With unsigned conversion disabled and `set_maxval` enabled, the range setter reduces the endpoints to $c=\max(|x_{\min}|,|x_{\max}|)$ for ordered extrema ([quantization/quantizers/fp8_quantizer.py L216–237](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L216-L237)). The maximum is independent for each weight channel. The formula that follows presumes $c>0$. This setter has no positive floor for an all-zero range.

## 4. Recover the bias and check the printed sign

**Main body.** [§4.1, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=5) gives the largest representable value as $c=(2-2^{-M})2^{2^E-1-b}$, with $M$ mantissa bits, $E$ exponent bits and bias $b$. Taking logarithms and solving for the bias gives

$$
b=2^E-1-\log_2 c+\log_2(2-2^{-M}).
$$

The inline rearrangement in [§4.2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=6) prints a **minus** before the final logarithm. The [typeset page](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=6) confirms the sign. The forward implementation uses the plus required by the maximum-value formula.

[quantization/quantizers/fp8_quantizer.py L105–113](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L105-L113)

```python
    M = torch.clamp(round_ste_func(num_mantissa_bits), 1, n_bits - sign_bits)
    E = n_bits - sign_bits - M

    if maxval.shape[0] != 1 and len(maxval.shape) != len(x_float.shape):
        maxval = maxval.view([-1] + [1] * (len(x_float.shape) - 1))
    bias = 2**E - torch.log2(maxval) + torch.log2(2 - 2 ** (-M)) - 1

    minval = -maxval if sign_bits == 1 else torch.zeros_like(maxval)
    xc = torch.min(torch.max(x_float, minval), maxval)
```

For 5M2E take $c=7.875$. The significand limit is $63/32$ and $c=4(63/32)$. The code yields $b=1$, which recovers 7.875 on substitution. The other sign gives $1-2\log_2(63/32)$ and a recovered maximum larger by $(63/32)^2$. These expressions generally cannot describe the same grid. The separate helper computing maximum from bias also agrees with the first equation ([quantization/quantizers/fp8_quantizer.py L82–88](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L82-L88)).

The vector reshape in the excerpt broadcasts each channel's calibrated maximum over its own input dimensions. A change in one channel's extreme therefore moves all grid boundaries in that channel. Keeping the bit allocation fixed does not make the physical spacing universal.

## 5. Decode an ordinary number and a very small number

**Paper.** [Eqs. 8–9, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=5) implement floating-point quantization by local uniform grids, with a minimum step for subnormal values. After clipping to $[-c,c]$, the active forward helper computes

[quantization/quantizers/fp8_quantizer.py L128–133](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L128-L133)

```python
    log_scales = torch.clamp((torch.floor(torch.log2(torch.abs(xc)) + bias)).detach(), 1.0)

    scales = 2.0 ** (log_scales - M - bias)

    result = round_ste_func(xc / scales) * scales
    return result
```

For a clipped value $x_c$ the step is
$$
s=2^{\max(1,\lfloor\log_2|x_c|+b\rfloor)-M-b},
\qquad \widehat x=s\,\mathrm{round}(x_c/s).
$$

With the previous $b=1$, the minimum step is $1/32$. At 0.02 the result is 0.03125. At 4.1 the step is $1/8$, giving 4.125. At 10 the input first saturates to 7.875. The addition of the bias **inside** the floor accounts for nonintegral bias values. Moving a fractional part outside the floor would shift the boundaries.

[quantization/quantizers/rounding_utils.py L12–19](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/rounding_utils.py#L12-L19)

```python
class RoundStraightThrough(Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, output_grad):
        return output_grad
```

The forward call uses ordinary tensor rounding via the registered straight-through function ([quantization/quantizers/rounding_utils.py L151–151](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/rounding_utils.py#L151-L151), [quantization/quantizers/fp8_quantizer.py L194–205](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L194-L205)). Backward passes its incoming gradient through the rounding operation. The exponent-bin selection above is detached, as discussed in [§4.2](https://proceedings.neurips.cc/paper_files/paper/2022/file/5e07476b6bd2497e1fbd11b8f0b2de3c-Paper-Conference.pdf#page=6). Trainable maxima and mantissa counts have their own parameter-conversion routines ([quantization/quantizers/fp8_quantizer.py L242–260](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/quantization/quantizers/fp8_quantizer.py#L242-L260)). The validation command never needs an optimizer for those values.

## 6. Count the second pass and identify the output

[image_net.py L87–95](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/image_net.py#L87-L95)

```python
    # BN Re-estimation
    if config.qat.reestimate_bn_stats:
        ReestimateBNStats(
            model, dataloaders.train_loader, num_batches=int(0.02 * len(dataloaders.train_loader))
        )(None)

    print("Start quantized validation")
    evaluator.run(dataloaders.val_loader)
    final_metrics = evaluator.state.metrics
```

The default normalization re-estimation flag is true ([utils/click_options.py L185–190](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/click_options.py#L185-L190)). This second pass runs after range fixing. Its requested batch count is $\lfloor0.02L\rfloor$ for a training loader of length $L$. The code places the model in evaluation mode, then enables training behavior and unit momentum on the combined normalization modules alone ([utils/qat_utils.py L45–57](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/qat_utils.py#L45-L57)). It accumulates each batch's running mean and variance.

[utils/qat_utils.py L75–90](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/utils/qat_utils.py#L75-L90)

```python
            for name, module in model.named_modules():
                if isinstance(module, BNFusedHijacker):
                    module.running_mean_sum += module.running_mean
                    module.running_var_sum += module.running_var

            batch_count += 1
            if batch_count == num_batches:
                break
    # At the end we normalize the buffer and write it into the running mean/var
    for name, module in model.named_modules():
        if isinstance(module, BNFusedHijacker):
            module.running_mean = module.running_mean_sum / batch_count
            module.running_var = module.running_var_sum / batch_count
            # We reset the momentum in case it would be used anywhere else
            module.momentum = org_momentum[name]
    model.eval()
```

The final statistics are arithmetic means of batch statistics. An average of within-batch variances excludes between-batch variation. For a sufficiently short loader the requested count could be zero. Since the loop increments before testing equality, zero would fail to stop the loop on its first batch. The one-batch setting in the command governs quantizer ranges only.

Validation consumes reconstructed floating-point tensors and reports metrics ([image_net.py L93–100](https://github.com/Qualcomm-AI-research/FP8-quantization/blob/ede19a9bbe603edf9ec106af7545d9691b3a350c/image_net.py#L93-L100)). The quantizer returns a scaled rounded value. The example supplies neither an FP8 byte writer nor evidence of a native FP8 arithmetic kernel. The other architectures and learned-format training runs discussed in the paper cannot be verified from this ResNet validation command.
