# 049 · FPTQuant

[ICML paper, Q227](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf) · [Qualcomm-AI-research/fptquant at `830eca19ba6e086ea1301c01c4e9142cd40a9e82`](https://github.com/Qualcomm-AI-research/fptquant/tree/830eca19ba6e086ea1301c01c4e9142cd40a9e82) · [Independent arithmetic](checks.py)

FPTQuant changes the coordinates in which a transformer is rounded. The exact model should compute the same function on either side of the change. The rounded model can behave differently because the transformation changes which numbers share a grid. The training problem has two stages. It first makes large weight entries less extreme and then adjusts both the coordinate changes and grids to reproduce a teacher distribution. The analysis below follows the documented static example. The command, the unmodified preset and the paper specify different details.

## 1. Resolve the actual training command

**Main body.** [§4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=6) uses WikiText-2 sequences of length 2,048 and a training budget of 1,024 steps with batch size 16. §3.2 separates the local weight objective from the teacher objective.

**Release.** [README.md L25–38](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/README.md#L25-L38) selects a small Llama checkpoint. [config/experiment/main_exp_static.yaml L1–4](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/main_exp_static.yaml#L1-L4) inherits [config/experiment/_exp_base.yaml L3–27](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L3-L27), which selects the transform PTQ pipeline, three grid rules, the weight-only initializer and a separate range estimator. The actual overrides matter.

[README.md L31–38](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/README.md#L31-L38)

```bash
uv run main.py \
  experiment=main_exp_static \
  llm=llama_v32_1B_instruct \
  quant.batch_size=4 \
  quant.max_num_batches=16 \
  train.training_args.use_liger_kernel=false \
  train.training_args.per_device_train_batch_size=1 \
  train.training_args.gradient_accumulation_steps=16
```

**Comparison.** [config/experiment/_exp_base.yaml L44–65](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L44-L65) sets 1,024 steps and originally combines four examples per device with four accumulation steps. On one device the example keeps 16 sequences per optimizer step by using one example and accumulating 16 times. The calibration batch size of four has a separate role. The command also turns off the fused loss. That selects the ordinary logits loss examined in step 11. The example checkpoint is distinct from the 3B instruction model named in §4.

## 2. Place the grids before estimating them

**Main body.** [§4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=6) describes learning ranges after initialization. That requires identifying the exact tensors which will be rounded.

**Release.** [main.py L117–127](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/main.py#L117-L127) instantiates the model and the quantization pipeline. [packages/fasttransforms/config/pipeline.py L10–23](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/config/pipeline.py#L10-L23) resolves `transform_ptq`. [packages/fasttransforms/pipeline.py L64–83](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L64-L83) prepares the classes and attaches quantizers before setting up any transforms.

[config/quant/rules/w4.yaml L1–10](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/rules/w4.yaml#L1-L10)

```yaml
linear_weights:
  _target_: quant_tools.QueryQuantizationRule
  query: '&linear_weights_decoder'
  quantizer:
    _target_: fastforward.nn.linear_quantizer.LinearQuantizer.factory
    num_bits: 4
    granularity:
      _target_: fastforward.quantization.granularity.PerChannel
      channel_dim: 0
    symmetric: true
```

[config/quant/rules/a4.yaml L1–9](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/rules/a4.yaml#L1-L9) selects asymmetric four-bit per-tensor grids on `ao`, `mm`, `na` and `nm`. [config/quant/rules/kv4.yaml L1–9](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/rules/kv4.yaml#L1-L9) gives the same grid family to `ke` and `ve`. The actual tensors are identified in [packages/lm_tools/utils/model_aliases.py L46–81](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/model_aliases.py#L46-L81) and the decoder weight selector in [packages/lm_tools/utils/model_aliases.py L158–159](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/model_aliases.py#L158-L159).

**Comparison.** A row of a PyTorch linear weight has its own symmetric grid. The activation rules select the output of attention, the gated product and the outputs of the two normalization layers. The K grid sees keys after the position transform. The V selector refers to the head-shaped value tensor. These rules do not insert a four-bit grid on every intermediate expression or specify packed cache memory.

## 3. Change the residual coordinates and arrange the gated product

**Main body.** [Fig. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=3) and [§3.1.4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=5) introduce the shared orthogonal residual transform $T_r$, the channel scale $T_u$ and the Hadamard $T_d$ at the down projection.

**Release.** [config/quant/transforms/fptquant_pdr_o_d.yaml L1–3](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/transforms/fptquant_pdr_o_d.yaml#L1-L3) combines [config/quant/transforms/fptquant_no_pdr.yaml L1–7](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/transforms/fptquant_no_pdr.yaml#L1-L7) with a residual scaling chain. [packages/fasttransforms/pipeline.py L70–83](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L70-L83) folds normalization parameters and instantiates the operations. The `R1_train` entry registers under `R1` and uses a hook at the embedding output with its inverse at the final normalization input. See [packages/lm_tools/config/quant/transforms.py L72–107](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L72-L107).

[packages/lm_tools/config/quant/transforms.py L91–103](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L91-L103)

```python
            LinearParametrizationConfig(
                pattern="{&q_proj,&k_proj,&v_proj,&up_proj,&gate_proj}",
                inv=True,
                input=True,
            ),
            LinearParametrizationConfig(
                pattern="{&o_proj,&down_proj}",
                inv=False,
                input=False,
            ),
        ],
        per_layer=False,
        priority=1,
```

The per-layer `Pu` pair lands on the output axis of the up projection and the input axis of the down projection. The latter site also has the inverse of the transform chosen for `MM`. [packages/lm_tools/config/quant/transforms.py L309–322](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L309-L322) and [packages/lm_tools/config/quant/transforms.py L109–131](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L109-L131) distinguish the weight operations from the hook on `mm`.

**Comparison.** The residual stream can remain in a rotated basis across additions. Input projections undo the change and output projections restore it. The gate is unchanged by $T_u$. Elementwise multiplication commutes with a diagonal channel scale on the up branch. A general mixing matrix would mix features before their gates and break that argument. The Hadamard instead acts on the completed product, which leaves an online operation even when its weight counterpart can be folded.

## 4. Match RoPE pairs before grouped queries separate

**Main body.** [Theorem 3.1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=3) and [Eqs. (1)–(4), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=4) require the same rotation and reciprocal scales on a query/key pair. Each KV head supplies parameters to all of its query heads.

**Release.** [packages/lm_tools/config/quant/transforms.py L349–363](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L349-L363) marks the key operation forward and the query operation inverse. [packages/fasttransforms/config/transform.py L46–53](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/config/transform.py#L46-L53) takes head counts from the model. [packages/fasttransforms/nn/transforms/fptquant.py L55–83](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L55-L83) creates one angle and scale per half-dimension per KV head.

[packages/fasttransforms/nn/transforms/fptquant.py L103–117](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L103-L117)

```python
        data = data.reshape(*data.shape[:-1], num_heads, head_dim)
        scales = transform.scales.repeat_interleave(transform.num_key_value_groups, dim=0).repeat(1, 2)
        angles = transform.angles.repeat_interleave(transform.num_key_value_groups, dim=0)
        data = data / (scales + 1e-8)
    else:
        num_heads = transform.num_key_value_heads
        if data.shape[-1] != num_heads * head_dim:
            raise ValueError(f"Expected key dimension {num_heads * head_dim}, got {data.shape[-1]}.")
        data = data.reshape(*data.shape[:-1], num_heads, head_dim)
        data = data * transform.scales.repeat(1, 2)
        angles = transform.angles

    cos = torch.cos(angles).repeat(1, 2)
    sin = torch.sin(angles).repeat(1, 2)
    data = data * cos + _rotate_half(data) * sin
```

**Comparison.** The query divides while the key multiplies. The two paths then have the **same** sign of the sine term. [packages/fasttransforms/nn/transforms/fptquant.py L23–25](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L23-L25) pairs coordinate $i$ with $i+d_{\rm head}/2$. Repeating each scale across the halves makes it a scalar on each rotation plane. Repeating the KV head before this duplication ensures the correct grouped queries share that scale. In exact arithmetic the common rotation commutes with each positional rotation and cancels in the dot product. The release adds $10^{-8}$ only to the divisor, so the literal multiplier becomes $s/(s+10^{-8})$ before finite-precision effects. [packages/fasttransforms/nn/transforms/fptquant.py L94–102](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L94-L102) and [packages/fasttransforms/nn/transforms/fptquant.py L115–119](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L115-L119) show the axis and dtype handling.

**Scope of the identity.** The theorem prints $O(2)$. A reflection reverses the sign of a rotation angle under conjugation and need not commute with RoPE at different positions. The angle parameterization in this code generates proper rotations, the narrower family used by the cancellation argument. A zero scale also lacks a mathematical inverse.

## 5. Use a full per-head transform for values

**Main body.** [§3.1.2, Eq. (5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=4) uses $A(VT)T^{-1}W_o=AVW_o$. Attention acts on the token axis, so $T$ can mix all features inside one value head.

**Release.** [packages/lm_tools/config/quant/transforms.py L227–252](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L227-L252) binds the forward leg to the output of V and the inverse to the input of O. [packages/fasttransforms/config/transform.py L61–70](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/config/transform.py#L61-L70) and [packages/fasttransforms/nn/transforms/fptquant.py L125–149](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L125-L149) give separate matrices by default. [packages/fasttransforms/nn/transforms/fptquant.py L152–175](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L152-L175) initializes them from identities.

[packages/fasttransforms/nn/transforms/fptquant.py L197–204](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L197-L204)

```python
    matrix = transform.matrix
    if inv:
        eye = torch.eye(transform.head_dim, device=matrix.device, dtype=matrix.dtype)
        if matrix.ndim == 3:
            eye = eye.unsqueeze(0)
        matrix = torch.linalg.inv((matrix + transform.eps * eye).float()).to(matrix.dtype)
    if transpose:
        matrix = matrix.mT if matrix.ndim == 3 else matrix.T
```

[packages/fasttransforms/nn/transforms/fptquant.py L214–224](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L214-L224)

```python
    elif data.shape[-1] == full_dim:
        reshaped = data.reshape(
            *data.shape[:-1],
            transform.num_key_value_heads,
            transform.num_key_value_groups,
            transform.head_dim,
        )
        if matrix.ndim == 2:
            output = torch.einsum("... h g j, j k -> ... h g k", reshaped, matrix.to(data.dtype))
        else:
            output = torch.einsum("... h g j, h j k -> ... h g k", reshaped, matrix.to(data.dtype))
```

**Comparison.** In the full-width branch the group index `g` survives and the head index `h` picks the matrix. All copies of one value head thus use the same inverse. In the forward branch [packages/fasttransforms/nn/transforms/fptquant.py L206–213](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L206-L213) operates at KV width. The inverse is computed on $T+10^{-6}I$ in FP32. The exact cancellation assumed by the paper becomes $T(T+10^{-6}I)^{-1}$ in idealized row-vector notation. Transposing the parameter operation is necessary when a weight is stored with output rows.

## 6. Locate the per-token scale in this preset

**Main body.** [§3.1.3, Eq. (6), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=4) requires each returning branch to carry the same token multiplier as the bypass. [Fig. 2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=5) illustrates how moving the scale earlier can also change the range of the intermediate FFN product.

**Release.** [config/quant/transforms/pdr_o_d.yaml L3–6](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/transforms/pdr_o_d.yaml#L3-L6) passes `&o` and `&d` into the resolver. [config/quant/transforms/pdr_base.yaml L3–10](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/transforms/pdr_base.yaml#L3-L10) defines a separate scaling transform for each layer.

[config_resolvers.py L29–39](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config_resolvers.py#L29-L39)

```python
    configs = [
        _hook_config("&decoder_layers/input_quantizer", first=True),
        _hook_config(attention_pattern, **attention_kwargs),
        _hook_config("&ra"),
        _hook_config(mlp_pattern, rescale=True),
        {
            **_hook_config("&rm", inv=True),
            "pre_hook": False,
        },
    ]
    return OmegaConf.to_yaml(configs)
```

**Comparison.** [packages/lm_tools/utils/model_aliases.py L46–81](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/model_aliases.py#L46-L81) resolves the two rescaling sites to the **outputs** of the attention output projection and the down projection. Both additions can therefore receive the correct scale. This positioning does not move the FFN scale through the down projection into the gated product. The alternative chain registered at [packages/lm_tools/config/quant/transforms.py L325–347](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/config/quant/transforms.py#L325-L347) contains `&ap` and `&mm`. Its presence alone would give the wrong reading of the selected recipe.

## 7. Track the accumulated scale and where it is undone

**Main body.** [Eqs. (7)–(8), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=5) derive $S_n=S_{n-1}/\operatorname{RMS}(\widetilde Z_{n-1})$. The preceding multiplier is already present on the residual. The paper notes that the final RMSNorm can eliminate the need to undo a positive scalar at the end.

**Release.** [packages/fasttransforms/nn/transforms/fptquant.py L319–331](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L319-L331) supplies $10^{-8}$ as the variance guard. [packages/fasttransforms/nn/transforms/fptquant.py L407–408](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L407-L408) computes a reciprocal RMS in the last dimension. The first hook initializes the running scale and the attention residual advances it.

[packages/fasttransforms/nn/transforms/fptquant.py L383–394](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L383-L394)

```python
    data_dtype = data.dtype
    compute_data = data.float() if data.dtype != torch.float64 else data
    norm = _dynamic_norm(compute_data, dim=dim, variance_epsilon=transform.variance_epsilon)
    if first or transform.tmp_norm is None:
        transform.tmp_norm = norm
        transform.count = 1
    else:
        transform.tmp_norm = transform.tmp_norm * norm
        transform.count += 1
    if transform.detach_norm:
        transform.tmp_norm = transform.tmp_norm.detach()
    return (compute_data * norm).to(data_dtype)
```

[packages/fasttransforms/nn/transforms/fptquant.py L349–367](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L349-L367) reapplies the stored factor for the projections. The final hook is a post-hook on the MLP residual. It consumes and clears that state.

[packages/fasttransforms/nn/transforms/fptquant.py L397–404](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/nn/transforms/fptquant.py#L397-L404)

```python
def _dynamic_unscale(data: torch.Tensor, dim: int, transform: DynamicScalingTransform) -> torch.Tensor:
    del dim
    if transform.tmp_norm is None:
        raise RuntimeError("DynamicScalingTransform inverse called before a scale was recorded.")
    data_dtype = data.dtype
    norm = transform.tmp_norm
    transform.reset()
    return (data.float() / (norm + transform.variance_epsilon)).to(data_dtype)
```

**Comparison.** The returning hidden state needs only the latest reciprocal RMS since earlier factors have already been applied. The unscaled branch needs the product stored in `tmp_norm`. The release divides that product back out at the end of each decoder layer and starts fresh at the next. The printed recurrence could instead span the whole stack. Epsilon in both normalization and undoing the scale also limits an exact identity.

## 8. Fit the weight transforms without using tokens

**Main body.** [§3.2.1, Eq. (9), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=5) optimizes the residual rotation first and sums individual weight norms with $p=4$. Each subsequent fit sees the preceding changes.

**Release.** [packages/fasttransforms/config/quant/parameter_setting.py L15–18](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/config/quant/parameter_setting.py#L15-L18) resolves the initializer. [packages/fasttransforms/pipeline.py L88–107](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L88-L107) calls it before constructing the loader. [packages/fasttransforms/parameter_setting/weight_optimization.py L99–105](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L99-L105) supplies 200 steps, a learning rate of 0.01 and groups of at most 16 weight operations for each backward pass. [packages/fasttransforms/parameter_setting/weight_optimization.py L17–46](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L17-L46) visits unique modules and reads the current parametrized tensor, while [packages/fasttransforms/parameter_setting/weight_optimization.py L122–164](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L122-L164) associates each operation with its transform by object identity. [packages/fasttransforms/parameter_setting/weight_optimization.py L166–182](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L166-L182) skips inverse-only weight transforms, for which shrinking the weight could transfer arbitrarily large magnitudes to an unpenalized activation.

[packages/fasttransforms/parameter_setting/weight_optimization.py L78–87](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L78-L87)

```python
    total: torch.Tensor | None = None
    for chunk in flat_tensor.split(chunk_size):
        chunk_sum = chunk.float().abs().pow(p).sum()
        total = chunk_sum if total is None else total + chunk_sum

    assert total is not None
    # `eps` keeps the outer root away from zero: `pow(1/p)` has an infinite derivative at 0, so
    # an all-zero tensor would otherwise produce a NaN gradient that silently poisons the
    # transform parameters and propagates into range setting.
    return (total / flat_tensor.numel() + eps).pow(1.0 / p)
```

[packages/fasttransforms/parameter_setting/weight_optimization.py L232–236](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L232-L236)

```python
                        loss = None
                        with torch.nn.utils.parametrize.cached():
                            for operation in group:
                                operation_loss = _lp_norm(_weight_from_parametrization(operation), self.p)
                                loss = operation_loss if loss is None else loss + operation_loss
```

[packages/fasttransforms/parameter_setting/weight_optimization.py L190–196](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L190-L196) sets up AdamW for the current transform and freezes the original weights. [packages/fasttransforms/parameter_setting/weight_optimization.py L210–226](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L210-L226) splits the operations. [packages/fasttransforms/parameter_setting/weight_optimization.py L238–270](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/parameter_setting/weight_optimization.py#L238-L270) accumulates gradients, steps once per iteration when finite, restores the previous leaf flags and clears gradients.

**Comparison.** The implemented quantity per weight is $(\sum_i |w_i|^4/n+10^{-12})^{1/4}$. Relative to the conventional vectorized $L_4$ norm, the factor $n^{-1/4}$ changes the relative weighting of matrices with different numbers of entries. It is constant only within an equal-size collection. Splitting the backward pass leaves the additive objective intact. The estimator follows module traversal order, with no explicit residual-first sort in this loop. Previous transforms remain attached through parametrization. The next fit sees that composition without a physical overwrite of each preceding weight.

## 9. Set the static ranges and count the calibration batches

**Main body.** [§4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=6) initializes grids with a norm of quantization error. This is a different objective from reducing large entries of a transformed weight.

**Release.** [config/experiment/_exp_base.yaml L21–27](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L21-L27) chooses the range estimator with $p=3$. [config/quant/calibration_set/wikitext2_2048_128.yaml L1–5](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/quant/calibration_set/wikitext2_2048_128.yaml#L1-L5) requests 128 examples. [packages/lm_tools/data_processing/simple.py L83–92](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/data_processing/simple.py#L83-L92) selects the requested rows after optional shuffling. The example in step 1 asks for batches of four and a maximum of 16. [packages/fasttransforms/pipeline.py L39–48](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L39-L48) stores both settings. [packages/fasttransforms/pipeline.py L99–107](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L99-L107) uses the batch size to build the loader. The initializer is weight-only, so [packages/fasttransforms/pipeline.py L109–117](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L109-L117) bypasses the forward estimation branch. [packages/fasttransforms/pipeline.py L119–131](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L119-L131) shows exactly which arguments reach calibration.

[packages/fasttransforms/pipeline.py L124–131](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L124-L131)

```python
        # 7) Calibrate the ranges of the weight quantizers
        estimate_quantizer_ranges(
            model,
            calibration_loader=calibration_loader,
            range_estimator=self._range_estimator,
            forward_call=self._forward_call,
            logger=logger,
        )
```

The omitted argument defaults to `None` in [packages/quant_tools/range_setting/core.py L15–22](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/quant_tools/range_setting/core.py#L15-L22). [packages/quant_tools/range_setting/core.py L44–62](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/quant_tools/range_setting/core.py#L44-L62) excludes stubs and modules with initialized clipping, then exits early if no settable quantizers remain.

[packages/quant_tools/range_setting/core.py L64–67](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/quant_tools/range_setting/core.py#L64-L67)

```python
    weights_only = all(q.full_name.endswith("weight_quantizer") for q in range_settable_quantizers)
    if not max_num_batches:
        max_num_batches = len(calibration_loader)
    effective_batches = 1 if weights_only else max_num_batches
```

**Comparison.** The example's `max_num_batches=16` does not reach this call. With 128 returned examples, batches of four and at least one settable activation grid, the source predicts 32 batches. The weight-only case is one. [packages/quant_tools/range_setting/core.py L75–89](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/quant_tools/range_setting/core.py#L75-L89) slices the iterator at the selected count. These are conditional counts from the program. No loader was run.

## 10. Choose which parameters learn and construct the teacher

**Main body.** [§3.2.2, Eq. (10), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=6) freezes the pretrained model and fits the transforms and quantization parameters using both distributions on the same sequences.

**Release.** [main.py L123–138](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/main.py#L123-L138) runs a dtype check before enabling trainable parameters. [config/experiment/_exp_base.yaml L29–31](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L29-L31) selects names containing `quantizer` or `._transform`. [main.py L39–46](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/main.py#L39-L46) sets each flag and [main.py L56–76](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/main.py#L56-L76) checks the resulting partition. The example disables the fused loss.

[packages/lm_tools/utils/train/kd_trainer.py L123–134](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/train/kd_trainer.py#L123-L134)

```python
        if self.args.use_liger_kernel and self.loss_type == LossType.jsd.value:
            return self._compute_liger_jsd_loss(model=model, inputs=inputs, return_outputs=return_outputs)

        # Liger's fused linear CE path skips materializing logits when labels are
        # passed in training mode. KD computes its own distribution loss, so the
        # model forwards must not receive labels.
        model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        student_outputs = model(**model_inputs)
        with torch.no_grad(), ff.disable_quantization(model):
            teacher_outputs = model(**model_inputs)

        loss = self._compute_loss_func(student_outputs=student_outputs, teacher_outputs=teacher_outputs)
```

**Comparison.** The second pass shares the same model and inputs, switches off quantization and stops gradient recording. The transform hooks are not explicitly removed by this code. Consequently the teacher equals the original model to the extent the coordinate changes cancel, including the precision caveats above. The helper at [main.py L79–107](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/main.py#L79-L107) uses in-place `copy_` with an FP32 source. Copying into an existing lower-precision destination preserves the destination dtype. If such an initialized quantizer reaches this guard, the independent dtype check can still fail. This conditional issue does not establish a failure on the documented checkpoint.

## 11. Distinguish the loss called JSD from Jensen–Shannon divergence

**Main body.** [Eq. (10), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=6) specifies Jensen–Shannon divergence. For two distributions $P,Q$ and $M=(P+Q)/2$, the equal-mixture loss is $\tfrac12[D_{\mathrm{KL}}(P\Vert M)+D_{\mathrm{KL}}(Q\Vert M)]$.

**Release.** [config/experiment/_exp_base.yaml L47–55](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L47-L55) selects `jsd`. The explicit README override chooses the ordinary logits path. [packages/lm_tools/utils/train/kd_trainer.py L55–76](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/train/kd_trainer.py#L55-L76) shows both arguments of each KL calculation.

[packages/lm_tools/utils/train/kd_trainer.py L67–71](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/train/kd_trainer.py#L67-L71)

```python
        student_dist = Categorical(logits=student_logits)
        teacher_dist = Categorical(logits=teacher_logits.detach())

        if self.loss_type == LossType.jsd.value:
            return (kl_divergence(student_dist, teacher_dist) + kl_divergence(teacher_dist, student_dist)) / 2.0
```

[packages/lm_tools/utils/train/kd_trainer.py L140–153](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/train/kd_trainer.py#L140-L153) masks positions whose labels are $-100$ and divides by the active count or the supplied batch item count.

**Comparison.** The executable target is half the Jeffreys divergence. Each distribution is compared directly with the other. The mixture is absent. For $P=(0.9,0.1)$ and $Q=(0.1,0.9)$ the equal-mixture loss is about 0.3681 nats while this formula gives about 1.7578 nats. This changes the loss even before considering gradients or quantization error. The [independent calculation](checks.py) uses natural logarithms.

**Separate branch.** The preset without the README override sets `use_liger_kernel: true` in [config/experiment/_exp_base.yaml L51–65](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L51-L65). That branch intercepts the language-model head at [packages/lm_tools/utils/train/kd_trainer.py L22–40](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/train/kd_trainer.py#L22-L40) and passes hidden states, shared weights, labels and 0.5 to an external fused implementation at [packages/lm_tools/utils/train/kd_trainer.py L88–105](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/utils/train/kd_trainer.py#L88-L105). The ordinary logits formula supplies no evidence about that external kernel or the authors' historical run.

## 12. Distinguish fitted state from an inference representation

**Main body.** [Fig. 1 and §3.1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=3) describe mergeable weight operations. [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/van-breugel26a/van-breugel26a.pdf#page=6) describes a separate INT4 kernel setup. A trainable parametrization, a folded matrix and a packed array are three different objects.

**Release.** [packages/fasttransforms/pipeline.py L24–33](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L24-L33) defaults to leaving transforms attached. [packages/fasttransforms/pipeline.py L119–123](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/fasttransforms/pipeline.py#L119-L123) guards fusion with that flag. [config/experiment/_exp_base.yaml L44–49](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/config/experiment/_exp_base.yaml#L44-L49) also controls the checkpoint filter. [packages/lm_tools/train/_base.py L333–337](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/train/_base.py#L333-L337) installs it and [packages/lm_tools/train/_base.py L168–186](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/train/_base.py#L168-L186) rejects omitted trainable parameters.

[packages/lm_tools/train/_base.py L194–198](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/train/_base.py#L194-L198)

```python
        model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        if state_dict is None:
            state_dict = model.state_dict()

        filtered_state_dict = {name: tensor.detach().cpu() for name, tensor in state_dict.items() if _matches(name)}
```

[packages/lm_tools/train/_base.py L207–211](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/packages/lm_tools/train/_base.py#L207-L211) writes the selected state and configuration. [main.py L140–152](https://github.com/Qualcomm-AI-research/fptquant/blob/830eca19ba6e086ea1301c01c4e9142cd40a9e82/main.py#L140-L152) evaluates the model object already in memory with cached parametrizations and writes measurements to a CSV.

**Comparison.** The saved tensor subset presupposes the matching original checkpoint, configuration and parameter names on reload. The shown path neither materializes all transformed weights in a standalone INT4 checkpoint nor reloads such a checkpoint for the final evaluation. Packed inference, the external fused loss, fitted parameter values and exact runtime token counts remain unverified. This is a static reading of the paper and pinned source.
