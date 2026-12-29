# 189 · Accurate Post Training Quantization With Small Calibration Sets

[ICML 2021 manuscript](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf) · [Local manuscript text](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf) · [papers-submission/CalibTIP at `05354a94feec1c1fe5b642289b45784599d9a0b0`](https://github.com/papers-submission/CalibTIP/tree/05354a94feec1c1fe5b642289b45784599d9a0b0)

## What the calibration examples determine

[Section 3.1, Eqs. 1–2, p. 3](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=3) changes the quantity that selects a low-precision layer. A weight-only criterion treats equal-sized errors alike. A layer trained on input examples can exploit both unequal input energies and cancellation. With a single example $x=(1,1)$, errors $(1,-1)$ and $(1,1)$ have equal squared length, yet their squared output errors are zero and four. Once the input itself is quantized, a comparison must retain the original target $y$ and evaluate the candidate on its own quantized argument. AdaQuant can vary both quantization grids and the underlying weights. The perturbation of a weight can move it to a different cell.

The [advanced procedure, §4, p. 5](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=5) first builds alternatives at fixed precision. A separate optimization assigns them to layers. The [release linked on p. 1](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=1) gives a concrete ResNet-50 example.

[scripts/advanced_pipeline.sh L1–12](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/scripts/advanced_pipeline.sh#L1-L12)

```bash
sh scripts/adaquant.sh resnet resnet50 4 4 True
sh scripts/adaquant.sh resnet resnet50 8 8 True
sh scripts/integer-programing.sh resnet resnet50 4 4 8 8 50 loss True

# Uncomment to run first configuration only
#for cfg_idx in 0
for cfg_idx in 0 1 2 3 4 5 6 7 8 9 10 11
do
   # TODO: run bn and bias tuning in loop on all configurations
   sh scripts/bn_tuning.sh resnet resnet50 8 8 $cfg_idx
   sh scripts/bias_tuning.sh resnet resnet50 8 8 $cfg_idx
done
```

The fifth argument selects the fitted variant in [scripts/adaquant.sh L6–10](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/scripts/adaquant.sh#L6-L10). Both weight and activation widths change together. Inside each call the shell folds batch normalization, measures the per-channel configuration with batches of 100, then requests fitting with batches of 200 on the calibration set.

[scripts/adaquant.sh L20–24](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/scripts/adaquant.sh#L20-L24)

```bash
# measure range and zero point on calibset
python main.py --model $model  --nbits_weight $nbits_weight --nbits_act $nbits_act --num-sp-layers $num_sp_layers --evaluate results/$workdir/$model.absorb_bn --model-config "{'batch_norm': False,'measure': True, 'perC': $perC}" -b 100 --rec --dataset imagenet_calib --datasets-dir $datasets_dir
if [ "$5" = True ]; then
# Run adaquant to minimize MSE of the output with respect to range, zero point and small perturations in parameters
python main.py --optimize-weights  --nbits_weight $nbits_weight --nbits_act $nbits_act  --num-sp-layers $num_sp_layers  --model $model -b 200 --evaluate results/$workdir/$model.absorb_bn.measure$perC_suffix --model-config "{'batch_norm': False,'measure': False, 'perC': $perC}" --dataset imagenet_calib --datasets-dir $datasets_dir --adaquant
```

## Which input is paired with the original output?

[Section 3.1, p. 3](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=3) distinguishes fitting each layer independently from compensating for already quantized predecessors. The distinction concerns the *contents* of the cache. A Python loop over layers suffices for either approach. The hook records input zero and the output as detached CPU tensors at [main.py L431–435](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L431-L435). The program disables quantization in the supported convolution and linear modules before collecting any targets.

[main.py L441–448](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L441-L448)

```python
        for name, m in model.named_modules():
            if isinstance(m, QConv2d) or isinstance(m, QLinear):
            #if isinstance(m, QConv2d) or isinstance(m, QLinear):
            # if isinstance(m, QConv2d):
                m.quantize = False
                if count < 1000:
                # if (isinstance(m, QConv2d) and m.groups == 1) or isinstance(m, QLinear):
                    handlers.append(m.register_forward_hook(partial(hook,name)))
```

[main.py L451–460](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L451-L460)

```python
        # Store input/output for all quantizable layers
        trainer.validate(train_data.get_loader())
        print("Input/outputs cached")

        for handler in handlers:
            handler.remove()

        for m in model.modules():
            if isinstance(m, QConv2d) or isinstance(m, QLinear):
                m.quantize = True
```

The resulting pairs describe the reference computation through the modified architecture. The shell never requests `seq_adaquant`. The independent fits can therefore supply candidates for a precision assignment that has yet to be chosen. In the optional sequential branch, [main.py L465–477](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L465-L477) runs the current model again for layer indices above zero. Only entry zero of the list is replaced, with the old output retained. For more than one cached batch the later concatenation can mix two input sources. That qualification matters when generalizing the sequential option beyond one batch.

## The handoff to the optimizer

There is a source-level obstacle to obtaining the fitted candidates through this command. The import at [main.py L24–25](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L24-L25) brings the following helper into scope.

[main.py L478–480](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L478-L480)

```python
            print("\nOptimize {}:{} for {} bit of shape {}".format(i, layer.name, layer.num_bits, layer.weight.shape))
            mse_before, mse_after, snr_before, snr_after, kurt_in, kurt_w = \
                optimize_layer(layer, cached_input_output[layer], args.optimize_weights, batch_size=args.batch_size, model_name=args.model)
```

[utils/adaquant.py L93–94](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L93-L94)

```python
def optimize_layer(layer, in_out, optimize_weights=False):
    batch_size = 100
```

The function accepts neither `batch_size` nor `model_name` and has no catch-all keyword parameter. Python argument binding would fail at this call if reached. The six returned quantities at [utils/adaquant.py L125–146](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L125-L146) match the unpacking count. They cannot repair the call signature. The following trace describes the helper and the consumers of its intended results separately. It does not establish that the chain of shell commands generated the checkpoints.

The helper concatenates the stored pairs, permutes their indices and takes at most 100 examples for its before-and-after diagnostic ([utils/adaquant.py L100–106](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L100-L106)). The command's `--optimize-weights` selects this branch.

[utils/adaquant.py L113–120](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L113-L120)

```python
    if optimize_weights:
        mse_before, mse_after = adaquant(layer, cached_inps, cached_outs, test_inp, test_out, iters=100, lr1=1e-5, lr2=1e-4)
        mse_before_opt = mse_before
        print("MSE before adaquant: {}".format(mse_before))
        print("MSE after adaquant: {}".format(mse_after))
        torch.cuda.empty_cache()
    else:
        mse_before, mse_after = optimize_qparams(layer, cached_inps, cached_outs, test_inp, test_out)
```

The two nominal rates passed to `adaquant` do not determine its optimizer rates. Its own signature supplies a training batch size of 50 ([utils/adaquant.py L43–45](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L43-L45)), and the body fixes four rates.

[utils/adaquant.py L50–60](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L50-L60)

```python
    lr_qpin = 1e-1#lr_factor * (test_inp.max() - test_inp.min()).item()  # 1e-1
    lr_qpw = 1e-3#lr_factor * (layer.weight.max() - layer.weight.min()).item()  # 1e-3
    lr_w = 1e-5#lr_factor * layer.weight.std().item()  # 1e-5
    lr_b = 1e-3#lr_factor * layer.bias.std().item()  # 1e-3

    opt_w = torch.optim.Adam([layer.weight], lr=lr_w)
    if hasattr(layer, 'bias') and layer.bias is not None: opt_bias = torch.optim.Adam([layer.bias], lr=lr_b)
    opt_qparams_in = torch.optim.Adam([layer.quantize_input.running_range,
                                       layer.quantize_input.running_zero_point], lr=lr_qpin)
    opt_qparams_w = torch.optim.Adam([layer.quantize_weight.running_range,
                                      layer.quantize_weight.running_zero_point], lr=lr_qpw)
```

The release updates the parameter itself, so its displacement from the original weight plays the role of the perturbation in Eq. 2. The bias, when present, has its own optimizer. Each iteration resamples the shared cache. The diagnostic subset can overlap the fitted examples.

[utils/adaquant.py L63–70](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L63-L70)

```python
    for j in (tqdm(range(iters)) if progress else range(iters)):
        idx = torch.randperm(cached_inps.size(0))[:batch_size]

        train_inp = cached_inps[idx]#.cuda()
        train_out = cached_outs[idx]#.cuda()

        qout = layer(train_inp)
        loss = F.mse_loss(qout, train_out)
```

All optimizers clear their gradients, share one backward pass and then step ([utils/adaquant.py L73–81](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L73-L81)). The final diagnostic reuses the initial test tensors ([utils/adaquant.py L89–90](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/adaquant.py#L89-L90)). There is no held-out selection of a best iterate in this routine.

## What a grid update changes

For a convolution, [models/modules/quantize.py L500–510](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L500-L510) distinguishes range measurement from parameters used during fitting. The fitted input range is shared, while the per-channel setting gives each output filter a weight range. Both constructions here use `self.num_bits`. The equal-width recipe avoids a possible disagreement with the separate `num_bits_weight` field. The threshold module constructs its quantization parameters from the stored range and zero point ([models/modules/quantize.py L351–359](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L351-L359)).

[models/modules/quantize.py L239–243](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L239-L243)

```python
    running_range=qparams.range.clamp(min=1e-6,max=1e5)
    scale = running_range / (qmax - qmin)
    running_zero_point_round = Round().apply(qmin-zero_point/scale,False)
    zero_point = (qmin-running_zero_point_round.clamp(qmin,qmax))*scale
    output.add_(qmin * scale - zero_point).div_(scale)
```

[models/modules/quantize.py L247–252](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L247-L252)

```python
    # quantize
    output = Round().apply(output.clamp_(qmin, qmax),inplace)
    if dequantize:
        output.mul_(scale).add_(
            zero_point - qmin * scale)  # dequantize
    return output
```

Here the range divided by the number of intervals is the step. The offset is expressed in real units. Converting it to a rounded, bounded integer zero code and then converting back ensures a representable zero. The second rounding acts on the input expressed in that grid. The custom rounding backward passes the gradient through unchanged ([models/modules/quantize.py L166–173](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L166-L173)). The preceding clamp remains a distinct operation. These details specify how changing an offset or a step can influence the loss despite hard rounding in the forward pass.

[models/modules/quantize.py L515–517](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L515-L517)

```python
    def forward(self, input):
        qinput = self.quantize_input(input) if self.quantize else input
        qweight = self.quantize_weight(self.weight * self.equ_scale) if self.quantize and not self.cal_params else self.weight
```

The filter product includes a per-output scale initialized to one. It is absent from the four optimizer groups above. With quantization enabled outside measurement, the bias uses the sum of the two widths. The ordinary convolution then receives reconstructed values ([models/modules/quantize.py L525–531](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/models/modules/quantize.py#L525-L531)). This path describes a numerical simulation and supplies no packed integer deployment format.

## The second objective buys a fixed amount of storage

[Section 3.2, p. 4](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=4) chooses one alternative per layer subject to a resource budget. The script at [scripts/integer-programing.sh L32–36](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/scripts/integer-programing.sh#L32-L36) first requests single-layer calibration losses and then invokes the integer program. The default replacement widths are four ([main.py L154–155](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L154-L155)). Each trial starts from the eight-bit state and copies the selected keys of a four-bit layer, including fitted parameters and grid state ([main.py L420–421](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L420-L421)).

[main.py L512–519](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L512-L519)

```python
        for layer_idx,layer in enumerate(args.names_sp_layers):
            model.load_state_dict(int8_opt_model_state_dict,strict=False)
            model = search_replace_layer(model,[layer],num_bits_activation=args.nbits_act,num_bits_weight=args.nbits_weight)
            layer_keys = [key for key in int8_opt_model_state_dict for qpkey in quant_keys if layer+qpkey==key]
            for key in layer_keys:
                model.state_dict()[key].copy_(int4_opt_model_state_dict[key])
            calib_results = trainer.validate(train_data.get_loader())
            model = search_replace_layer(model, [layer], num_bits_activation=8, num_bits_weight=8)
```

This marginal cost measures a network with one changed layer. Summing such costs cannot model interactions between two changes. The loss option and the fixed `bops=False` at [mpip_compression_pytorch_multi.py L18–28](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/mpip_compression_pytorch_multi.py#L18-L28) select the loss column, element counts and a linear dependence on bit width. The solver floors a replacement's increase at $10^{-6}$, gives the baseline zero cost, and minimizes the sum of selected costs ([mpip_compression_pytorch_multi.py L44–62](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/mpip_compression_pytorch_multi.py#L44-L62)). Even a measured improvement receives a small positive charge.

[mpip_compression_pytorch_multi.py L68–72](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/mpip_compression_pytorch_multi.py#L68-L72)

```python
        prob += lpSum([Indicators[layer][i] * accLoss[layer][i] for i in Combinations[layer]]) == S[layer]  # Accuracy loss per layer
        prob += lpSum([Indicators[layer][i] for i in Combinations[layer]]) == 1  # Constraint of only one indicator==1
        prob += lpSum([Indicators[layer][i] * memorySaved[layer][i] for i in Combinations[layer]]) == DeltaL[layer]  # Acc loss per layer

    prob += lpSum([DeltaL[layer] for layer in DeltaL.keys()]) >= total_performance*(1- Degradation*(32/base_precision)) # Total acc loss constraint
```

For an eight-bit baseline with $P$ elements, a threshold $d$ requires savings of at least $8P(1-4d)$ bits. Equivalently the remaining weights may consume at most $32Pd$ bits. At $d=0.20$, the mean width must be at most 6.4. With only four and eight available, at least 40 percent of the elements must move to four bits. Counting layers would give the wrong budget whenever their sizes differ.

## What reaches the final correction?

[Section 3.3, pp. 4–5](https://proceedings.mlr.press/v139/hubara21a/hubara21a.pdf#page=4) restores normalization, estimates its statistics and folds the transformation back into each affected layer. The shell reads both a configuration and its checkpoint path ([scripts/bn_tuning.sh L19–24](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/scripts/bn_tuning.sh#L19-L24)). The Python branch imports the original affine parameters, inserts normalization, collects statistics and saves a state with the suffix `.bn_tuning` ([main.py L593–616](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/main.py#L593-L616)). The folding traversal calls `absorb_bn` and restores the original forward method ([utils/absorb_bn.py L142–151](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/absorb_bn.py#L142-L151)). The per-channel updates at [utils/absorb_bn.py L31–49](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/utils/absorb_bn.py#L31-L49) rescale the weight range and offset along with the filter. A common positive multiplier scales the reconstructed values while preserving the integer assignments, provided the range clamp stays inactive.

The next command deserves an independent path check.

[scripts/bias_tuning.sh L19–24](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/scripts/bias_tuning.sh#L19-L24)

```bash
export cmp_idx=${5:-0}
prec_dict=$(python ip_config_parser.py --cfg-idx $cmp_idx --config-file results/$workdir/IP_${model_vis}_loss.txt)
export ckp_name=resnet.absorb_bn.mixed-ip-results.comp_0.13_loss

# Run bias tuning
python main.py -lpd "$prec_dict" --bias-tuning --model $model -b 200 --evaluate results/$workdir/$ckp_name --model-config "{'batch_norm': False,'measure': False, 'perC': $perC}" --dataset imagenet_calib --datasets-dir $datasets_dir --save results/$workdir/bias_ft -b 50  --fine-tune --update_only_th --kld_loss --epochs 10
```

The index selects a precision dictionary, yet the checkpoint name stays at compression 0.13 and omits the normalization suffix. The loop alone does not show that each corrected state flows into its own bias pass. The command also supplies `-b` twice, ending at 50. KL mode reads a precomputed embedding table ([trainer.py L76–79](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/trainer.py#L76-L79)) and compares student log probabilities against the softmax of entries indexed by the supplied targets ([trainer.py L167–175](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/trainer.py#L167-L175)). This requires the table and the loader's indices to agree.

[trainer.py L81–86](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/trainer.py#L81-L86)

```python
        if update_only_th and not optimize_rounding:
            for name,p in model.named_parameters():
                if 'fc' not in name and 'bias' not in name:
                # if 'fc' not in name and 'bias' not in name and '.weight' not in name:
                # if 'zero_point' not in name and 'range' not in name and 'fc' not in name and 'bias' not in name and 'running_min' not in name and 'running_max' not in name and 'equ_scale' not in name:
                    p.requires_grad=False
```

The initial name filter permits classifier and bias parameters. A second filter clears gradients for matrices and tensors with leading dimension 1,000 ([trainer.py L194–198](https://github.com/papers-submission/CalibTIP/blob/05354a94feec1c1fe5b642289b45784599d9a0b0/trainer.py#L194-L198)). In the illustrated classifier this removes both its weight and bias from the update. The remaining bias adjustment is a separate network-level distillation step. Its inputs, gradient filters and checkpoint choice are all necessary to interpret the final state.
