# 291 · ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference

[ICLR 2026 manuscript](https://openreview.net/pdf?id=1USeVjsKau) · [Local manuscript text](https://openreview.net/pdf?id=1USeVjsKau) · [z-lab/paroquant at `9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1`](https://github.com/z-lab/paroquant/tree/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1)

## Factor the compensation between two operands

[Section 4.1, Eqs. 3–8, pp. 4–6](https://openreview.net/pdf?id=1USeVjsKau#page=4) transforms the input channels of a weight matrix so that its groups are easier to round. For row-oriented inputs, let $D$ denote the learned diagonal scale and $R$ the ordered product of rotations. Before rounding, the weight is $WDR$ and the compensating input is $XD^{-1}R$. Their product is unchanged because $RR^\top=I$ and the two scalings cancel. After rounding, the location of each scale and the order of the rotations matter.

The Qwen3-8B command at [README.md L145–159](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/README.md#L145-L159) invokes the four-bit optimization script followed by the converter. The two lists below describe two successive training stages.

[experiments/optimize/4bit.sh L10–16](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/experiments/optimize/4bit.sh#L10-L16)

```bash
python3 -m paroquant.cli.optimize \
    --model $model_path \
    --params "channel_scales:0.05,angles:0.05" "weight:1e-5,quantizer:1e-6" \
    --epochs 5 5 \
    --group-size 128 \
    --n-bit 4 \
    --num-rotations 8 \
```

The script skips the named gates, shared experts and two linear-attention modules ([experiments/optimize/4bit.sh L17–20](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/experiments/optimize/4bit.sh#L17-L20)). It specifies 2,048 calibration sequences of length 2,048 from WikiText-2, C4 and RedPajama, with a separate 64-example Pile validation set. Batch size is sixteen, accumulation one and the seed zero ([experiments/optimize/4bit.sh L21–31](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/experiments/optimize/4bit.sh#L21-L31)). The resume flag can reuse earlier checkpoints.

## Build independent channel pairs

The optimizer reshapes a projection into groups and asks for half as many pairs as channels. With width 128 this requests up to 64 pairs per round. It initializes each angle to zero.

[paroquant/cli/optimize.py L243–257](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L243-L257)

```python
        weight_grouped = weight.view(weight.shape[0], -1, group_size).permute(1, 0, 2)
        all_pairs = get_random_rotation_pairs(
            weight_grouped,
            group_size=group_size,
            num_rotations=num_rotations,
            num_pairs_factor=0.5,
            seed=seed,
        )
        all_pairs = [torch.tensor(pairs, device="cpu", dtype=torch.int32) for pairs in all_pairs]
        initial_angles = [torch.zeros(pairs.shape[0], device="cpu") for pairs in all_pairs]
        npairs, angles, mask = transform_to_kernel_data(
            all_pairs,
            initial_angles,
            group_size=group_size,
        )
```

Despite a parameter called `sensitivity_input`, the pair routine uses its group count and device. It enumerates unordered pairs and shuffles them with a seeded generator ([paroquant/optim/train.py L56–75](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L56-L75)). It greedily walks that order in each round. Two availability structures enforce different exclusions.

[paroquant/optim/train.py L29–37](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L29-L37)

```python
        available_in_rotation = available.clone()
        # Greedily select pairs that are independent
        for i, j in pairs:
            if len(independent_pairs) == num_pairs_each:
                break
            if available_in_rotation[i, j] == 0:
                continue
            # Simply select the first available pair.
            independent_pairs.append((i, j))
```

[paroquant/optim/train.py L41–49](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L41-L49)

```python
            available_in_rotation[i, :] = 0
            available_in_rotation[j, :] = 0
            available_in_rotation[:, i] = 0
            available_in_rotation[:, j] = 0
            # Mark the pair as unavailable for future selections.
            # i and j are still available for any other pairs
            # in next rotations.
            available[i, j] = 0
            available[j, i] = 0
```

Clearing rows and columns in the temporary matrix prevents a channel from appearing twice within one round. Clearing just the selected pair in the persistent matrix permits different partners in later rounds. The code offsets each group's indices before combining groups ([paroquant/optim/train.py L77–91](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L77-L91)). A round can run out of compatible partners. The layout helper fills unused spots, assigns zero angles and marks them for masking ([paroquant/optim/rotation.py L35–65](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/rotation.py#L35-L65)).

The final tensors have short pair indices and a Boolean mask ([paroquant/optim/rotation.py L76–86](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/rotation.py#L76-L86)). The module freezes the pairs, makes the angles parameters and starts the channel multipliers at one when no scales are supplied ([paroquant/optim/qlinear.py L55–70](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L55-L70)). The post-step callback restores the masked zeros ([paroquant/cli/optimize.py L454–457](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L454-L457), [paroquant/cli/optimize.py L499–503](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L499-L503), [paroquant/optim/train.py L206–215](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L206-L215), [paroquant/optim/qlinear.py L225–226](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L225-L226)).

## Follow one training projection

The wrapper holds an FP16 copy of the weight, checks divisibility by the group size and can take an optional additive update ([paroquant/optim/qlinear.py L27–37](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L27-L37), [paroquant/optim/qlinear.py L79–87](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L79-L87)). Its forward multiplies the incoming activations by a reconstructed weight. The forward rotation is therefore only half of the training surrogate.

[paroquant/optim/qlinear.py L89–98](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L89-L98)

```python
    def _pseudo_quantize(self, weight: torch.Tensor) -> torch.Tensor:
        weight = weight * self.channel_scales
        weight = self.checkpointed(
            scaled_pairwise_rotation,
            weight,
            self.pairs_grouped,
            self.angles_grouped,
            None,
            self.group_size,
        )
```

In the first stage the grid is calculated from the transformed weight. When the quantizer is initialized, the module instead calls that instance ([paroquant/optim/qlinear.py L99–109](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L99-L109)). The quantizer computes a range-derived step ([paroquant/optim/quantizer.py L10–24](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/quantizer.py#L10-L24)) and uses straight-through rounding and clamping. The unsigned offset uses the **negative** of the stored rounded zero-point parameter.

[paroquant/optim/quantizer.py L99–114](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/quantizer.py#L99-L114)

```python
        qmin, qmax = 0, 2**n_bits - 1
        if scale is None or zero_point is None:
            scale, zero_point = _calc_scales_and_zero_points(x, group_size, qmin, qmax)

        scale = clamp_ste(scale, min=1e-5, max=1e5)
        round_zero_point = clamp_ste(-round_ste(zero_point), qmin, qmax)
        dim1, dim2 = x.shape
        x = x.reshape(-1, group_size)
        x_int = round_ste(x / scale)
        assert torch.isnan(x_int).sum() == 0, (x_int, scale.min(), scale.max())
        x_int = x_int + round_zero_point
        x_int = clamp_ste(x_int, qmin, qmax)
        x_dequant = x_int
        x_dequant = x_dequant - round_zero_point
        x_dequant = x_dequant * scale
        x_dequant = x_dequant.reshape(dim1, dim2)
```

Let $Z$ denote this decoded transformed matrix. To use the original activations, the forward needs $ZR^\top D^{-1}$. Reversing the list and negating all angles performs the transpose. Reversing only the angles without their corresponding partner lists would apply the wrong rotations.

[paroquant/optim/qlinear.py L110–123](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L110-L123)

```python
        if self.pairs_grouped is not None:
            flipped_pairs = torch.flip(self.pairs_grouped, dims=[0])
            flipped_angles = torch.flip(self.angles_grouped, dims=[0])
            weight = self.checkpointed(
                scaled_pairwise_rotation,
                weight,
                flipped_pairs,
                -flipped_angles,
                None,
                self.group_size,
            )
        if self.channel_scales is not None:
            weight = weight / self.channel_scales.view(1, -1)
        return weight
```

Consequently $X(ZR^\top D^{-1})^\top=XD^{-1}RZ^\top$. This is the equality needed to switch to a packed inference implementation. It assumes nonzero scales and exact arithmetic. It does not assert bitwise equality between half-precision execution orders.

## Optimize one decoder block at a time

[Section 4.2, Eq. 9, p. 6](https://openreview.net/pdf?id=1USeVjsKau#page=6) compares a student block on previously quantized inputs with the original block on original inputs. A separate teacher pass supplies training and validation targets ([paroquant/cli/optimize.py L270–291](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L270-L291)). The student's first block starts on the same inputs. Later blocks see the new outputs.

[paroquant/cli/optimize.py L293–307](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L293-L307)

```python
        if layer_idx > 0:
            layer_args_batches = make_layer_args_batches(
                new_layer_output_batches,
                other_args_batches_list[layer_idx],
            )
            layer_val_args_batches = make_layer_args_batches(
                new_layer_val_output_batches,
                val_other_args_batches_list[layer_idx],
            )
        else:
            layer_args_batches = og_layer_args_batches
            layer_val_args_batches = og_layer_val_args_batches

        train_args_batches = layer_args_batches
        train_output_batches = og_layer_output_batches
```

The implementation chooses a specific loss within the paper's norm notation. The launcher supplies no override for the default smooth L1 objective.

[paroquant/cli/optimize.py L51–52](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L51-L52)

```python
    # Loss function to use.
    loss: Literal["mse", "smooth_l1"] = "smooth_l1"
```

[paroquant/optim/train.py L126–132](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L126-L132)

```python
    optimizer = torch.optim.AdamW(optim_params)
    scaler = torch.amp.GradScaler()
    if loss_fn == "mse":
        loss = nn.MSELoss()
    elif loss_fn == "smooth_l1":
        loss = nn.SmoothL1Loss()
    else:
```

The optimizer creates parameter groups only for the names listed in the current stage ([paroquant/cli/optimize.py L471–484](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L471-L484)). During the first five epochs, angles and channel scales receive rate 0.05. During the next five, the weight receives $10^{-5}$ and quantizer parameters receive $10^{-6}$. The second stage initializes its learned grid from weights transformed by the first stage ([paroquant/optim/qlinear.py L134–164](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/qlinear.py#L134-L164)). The initial range therefore reflects the current scaling and rotations.

The loop computes a block-output loss, applies scaled backpropagation and steps the optimizer ([paroquant/optim/train.py L190–215](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L190-L215)). Validation improvements save a copy of the state. The routine restores its best state before returning ([paroquant/optim/train.py L225–228](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L225-L228), [paroquant/optim/train.py L250–252](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/optim/train.py#L250-L252)). Training targets for the next block remain on the original stream ([paroquant/cli/optimize.py L539–540](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/optimize.py#L539-L540)).

## Export the forward basis and reciprocal scales

Conversion defaults to `real`. The separate `pseudo` mode takes a different branch ([paroquant/cli/convert.py L470–490](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/convert.py#L470-L490)). The converter loads the optimized weight, pairs, angles, scale parameters and zero-point state ([paroquant/cli/convert.py L241–261](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/convert.py#L241-L261)). It explicitly recomputes integer codes in the transformed basis.

[paroquant/cli/convert.py L176–188](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/convert.py#L176-L188)

```python
    rotated = scaled_pairwise_rotation(weight * channel_scales, pairs, theta, None, group_size)
    n_groups = in_features // group_size

    zero_points = torch.clamp(-torch.round(zp_flat), 0, (1 << bits) - 1)
    quantized = (
        torch.clamp(
            torch.round(rotated.reshape(-1, group_size) / scales_flat) + zero_points,
            0,
            (1 << bits) - 1,
        )
        .to(torch.int32)
        .reshape(out_features, in_features)
    )
```

The AWQ conversion packs transposed codes and zeros and stores transposed half-precision steps ([paroquant/cli/convert.py L194–204](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/convert.py#L194-L204)). The learned input-channel multipliers have a different role from those group steps.

[paroquant/cli/convert.py L264–273](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/cli/convert.py#L264-L273)

```python
    channel_scales = (1.0 / channel_scales_opt).to(torch.float16).cpu()
    if channel_scales.ndim == 1:
        channel_scales = channel_scales.unsqueeze(0)

    buffers: dict[str, torch.Tensor] = {
        **_to_awq_buffers(quantized, scales_2d, zeros_2d),
        "theta": theta.to(torch.float16).cpu(),
        "pairs": pairs.cpu(),
        "channel_scales": channel_scales,
    }
```

For instance, a channel multiplied by four during weight transformation must be multiplied by one quarter before the activation rotation. Storing four in the activation buffer would give an uncancelled factor of sixteen in that coordinate even without integer rounding.

## Read the fused rotation at inference

[Section 4.3, pp. 6–7](https://openreview.net/pdf?id=1USeVjsKau#page=6) exploits independence within a group and within a round. The Transformers backend requires FP16 input, rotates it with the saved reciprocal scales and passes it to the packed linear operator.

[paroquant/inference/backends/transformers/modules.py L57–71](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/inference/backends/transformers/modules.py#L57-L71)

```python
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.float16, f"Expected float16 input, got {x.dtype}"
        x = torch.ops.rotation.rotate(x, self.pairs, self.theta, self.channel_scales)
        y = WQLinearMMFunction.apply(
            x,
            self.qweight,
            self.qzeros,
            self.scales,
            self.w_bit,
            self.group_size,
            self.bias,
            self.out_features,
        )
        return y.reshape(*x.shape[:-1], self.out_features)
```

The CUDA kernel loads the group and the rotation data, synchronizes the threads and applies successive rounds in shared memory.

[paroquant/kernels/cuda/rotation.cu L27–39](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/kernels/cuda/rotation.cu#L27-L39)

```cuda
  // fetch sin/cos + idx into registers
  float reg_theta[KROT];
  int reg_idx[KROT];
  RotateAccess<scalar_t>::template load_coeffs<KROT, GROUP_SIZE>(reg_theta, reg_idx, idx_ij, theta,
                                                                 h, g, t);
  __syncthreads();

// apply all KROT rotations
#pragma unroll
  for (int r = 0; r < KROT; r++) {
    RotateAccess<scalar_t>::template apply_one<CTA_M>(x_grp, reg_idx[r], reg_theta[r]);
    __syncthreads();
  }
```

The paired half implementation uses a positive sine contribution for the first output and a negative one for the second ([paroquant/kernels/cuda/rotation.cuh L132–146](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/kernels/cuda/rotation.cuh#L132-L146)).

[paroquant/kernels/cuda/rotation.cuh L147–150](https://github.com/z-lab/paroquant/blob/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1/paroquant/kernels/cuda/rotation.cuh#L147-L150)

```python
      yi.x = fmaf(c_, xi.x, s_ * xj.x);
      yi.y = fmaf(c_, xi.y, s_ * xj.y);
      yj.x = fmaf(c_, xj.x, -s_ * xi.x);
      yj.y = fmaf(c_, xj.y, -s_ * xi.y);
```

The operations for disjoint pairs in a single round can proceed independently. The explicit barrier after each round ensures that a new partner reads the updated value from the preceding round. The paper's discussion of independence within a rotation should therefore be distinguished from the ordering required across all eight rounds. This reading verifies the transform and conversion conventions. Training, kernel fusion in an installed backend and numerical equivalence on hardware remain untested.
