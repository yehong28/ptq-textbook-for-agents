# 190 · CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf) · [IntelChina-AI/BitTern at `5a8fcd4f7e0366554b732d300a37e6ea467c3c35`](https://github.com/IntelChina-AI/BitTern/tree/5a8fcd4f7e0366554b732d300a37e6ea467c3c35)

## What has to survive the conversion?

CAT-Q fits a ternary approximation to several successive layers. [Section 2.4, Eq. 7, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=5) compares the reference window and its ternary counterpart on the same calibration features. The squared error is measured at the window output. A perturbation in one layer may therefore be corrected downstream. Within each weight group the training problem has three controls. The shift and threshold decide which entries survive. The scale also fixes how much each surviving entry contributes.

The release description at [projects/cat-q/README.md L110–113](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/README.md#L110-L113) separates the trained state and its inference tools from the training procedure. The executable example here is the packed deployment command at [projects/cat-q/README.md L146–152](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/README.md#L146-L152). Its inputs are a base model, a configuration and layer parameters. It reconstructs decisions that were already learned. This distinction determines which portions of the paper can be checked at this revision.

## Resolve the model before interpreting a default

The shell sources the task list, which selects Qwen3-4B ([projects/cat-q/task_list.conf L1–3](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/task_list.conf#L1-L3)). It asks for two files in that directory and fails early if either is absent ([projects/cat-q/export_gguf.sh L9–22](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/export_gguf.sh#L9-L22)). The checked-out example includes the YAML. The learned `parameters.pth` must be supplied separately.

[projects/cat-q/export_gguf.sh L30–35](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/export_gguf.sh#L30-L35)

```bash
python main.py \
  --config "${config_path}" \
  --output_dir "${export_path}" \
  --export_gguf_path "${export_path}" \
  --gguf_float_type f16 \
  --checkpoint "${checkpoint_path}"
```

[projects/cat-q/configs/qwen3-4b/config.yaml L1–7](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/configs/qwen3-4b/config.yaml#L1-L7)

```yaml
# Model and quantization
model: Qwen/Qwen3-4B
wbits: 1
abits: 16
group_size: 128
quant_mode: cat-q
use_scaling: false
```

The parser keeps recognized configuration keys as defaults before parsing the final command line ([projects/cat-q/main.py L126–139](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/main.py#L126-L139)). Training-only fields are logged as ignored ([projects/cat-q/main.py L190–194](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/main.py#L190-L194)). The width field `wbits: 1` is a mode setting in this recipe. Three possible symbols require more than one bit in a fixed-width representation. The exporter's physical layout determines the byte count.

The exporter registers a callback on the checkpoint merge ([projects/cat-q/main.py L201–218](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/main.py#L201-L218)). The merge requires equivalent scaling to be disabled for export. It builds the weight quantizer settings from the resolved options and loads the saved parameters ([projects/cat-q/quantize/merge.py L13–29](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/merge.py#L13-L29), [projects/cat-q/quantize/merge.py L169–177](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/merge.py#L169-L177)). Each selected layer needs a nonempty parameter mapping. The restored decoder enables a single low-rank update ([projects/cat-q/quantize/merge.py L179–205](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/merge.py#L179-L205)), and the supplied rank is 64 ([projects/cat-q/configs/qwen3-4b/config.yaml L45–47](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/configs/qwen3-4b/config.yaml#L45-L47)).

[projects/cat-q/quantize/merge.py L217–225](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/merge.py#L217-L225)

```python
        incompatible = qlayer.load_state_dict(layer_parameters, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Layer {layer_id} checkpoint has unsupported keys: {incompatible.unexpected_keys[:10]}"
            )

        qlayer.float()
        captured = ternary_sink(layer_id, qlayer) if ternary_sink is not None else None
        qlayer.update_quant_mode("weight_merge", args=args)
```

The callback runs in floating point before the layer switches to weight merging. A missing state entry and an unexpected key receive different treatment at this load site. The latter raises explicitly, while `strict=False` permits missing entries. The code alone cannot certify that every intended factor has a learned value in an external checkpoint.

[projects/cat-q/quantize/ternary_export.py L101–107](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py#L101-L107)

```python
def _merged_weight(module):
    """Weight seen by the quantizer, i.e. with the LoRA update already applied."""
    weight = module.weight
    if isinstance(module, LoRAQuantLinear) and module.r > 0:
        for index in range(module.lora_iter_num):
            weight = weight + module.lora_B[index] @ module.lora_A[index] * module.scaling
    return weight
```

Where present, the scaled low-rank product enters *before* group statistics and hard assignment. The packer sees the sum. Adding a dense correction after decoding a ternary tensor would implement a different linear map. Only linear modules carrying a ternary quantizer flow through this iterator ([projects/cat-q/quantize/ternary_export.py L117–131](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py#L117-L131)).

## Rebuild the three controls in order

[Section 2.2, Eq. 3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=4) sets $\mu_0=\operatorname{mean}(W)$ and $\alpha_0=\operatorname{mean}|W-\mu_0|$. The transformed coordinate is $(W-\mu)/\alpha$, with $\mu=\mu_0+\delta_\mu\alpha_0$ and $\alpha=\delta_\alpha\alpha_0$. A third factor multiplies the initial threshold $\Delta_0=0.5$. The selected configuration fixes a consequential detail of this computation.

[projects/cat-q/configs/qwen3-4b/config.yaml L29–35](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/configs/qwen3-4b/config.yaml#L29-L35)

```yaml
learnable_factor_act: sigmoid
learnable_scale: true
learnable_mu: true
learnable_round: true
shift_mu: true
drop_quant_mu: true
init_scale_from_raw_weights: true
```

The parser defaults to the absolute-mean branch ([projects/cat-q/main.py L82–89](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/main.py#L82-L89)). Each row is split into groups of 128 input coordinates, and the export checks that the row contains only whole groups ([projects/cat-q/quantize/ternary_export.py L49–59](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py#L49-L59)). The inference module does the following.

[projects/cat-q/quantize/quantizer.py L94–103](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py#L94-L103)

```python
    def forward(self, weight, quant_rate=1.0):
        del quant_rate
        original_shape = weight.shape
        grouped = weight.reshape(-1, self.group_size)
        mean = grouped.mean(dim=-1, keepdim=True) if self.shift_mu else grouped.new_zeros((grouped.shape[0], 1))
        if self.ter_scale_type == "absmean":
            absmean_values = grouped if self.init_scale_from_raw_weights else grouped - mean
            scale = absmean_values.abs().mean(dim=-1, keepdim=True) + 1e-6
        elif self.ter_scale_type == "variance":
            scale = grouped.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
```

For this example the arithmetic mean still initializes the shift. The scale uses $\operatorname{mean}|W|+10^{-6}$ because `init_scale_from_raw_weights` is true. The centered expression in Eq. 3 is the other arm of that conditional, up to the stabilizer. The alternative called `variance` actually computes a population standard deviation. The loaded factors then act in a specific order.

[projects/cat-q/quantize/quantizer.py L107–113](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py#L107-L113)

```python
        if self.learnable_mu:
            mean = mean + self.generate_mu_factor() * scale
        if self.learnable_scale:
            scale = self.generate_scale_factor() * scale
        threshold = self.init_round_thd
        if self.learnable_round:
            threshold = threshold * self.generate_round_factor()
```

The shift consumes the *initial* scale. Scaling first would also multiply the learned shift by $\delta_\alpha$. Sigmoid mode returns twice a sigmoid for the scale and threshold and twice a sigmoid minus one for the shift ([projects/cat-q/quantize/quantizer.py L56–60](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py#L56-L60), [projects/cat-q/quantize/quantizer.py L83–92](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py#L83-L92)).

[projects/cat-q/quantize/quantizer.py L13–20](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py#L13-L20)

```python
    def __init__(self, dim, alpha=1.0, beta=0.0):
        super().__init__()
        self.scale = alpha
        self.shift = beta
        self.bound_factor = nn.Parameter(torch.zeros((dim, 1)), requires_grad=False)

    def forward(self):
        return torch.sigmoid(self.bound_factor) * self.scale + self.shift
```

An input parameter of zero thus produces multipliers of one and a shift correction of zero. The parameters here have gradients disabled. Their names indicate what the checkpoint can carry, without establishing the optimization that produced them.

Consider a group made of 64 ones and 64 threes, with those neutral factors. Its mean is two. The centered absolute mean is one and the raw absolute mean is two. Both kinds of entry sit one unit from the mean. Under the centered rule their magnitudes exceed half the scale and they receive opposite signs. Under the supplied raw rule half the scale is just above one with the stabilizer, so both receive zero. The example isolates a change in grid initialization. Learned factors need not remain neutral.

## The smooth path and its hard endpoint

[Figure 3 and Eq. 5, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=4) use the sum of two hyperbolic tangents centered at the negative and positive thresholds, divided by $2\tanh(s)$. At small positive sharpness $s$ the linear terms of the numerator sum to $2sW$, and the denominator tends to $2s$. This explains the identity limit. At large $s$ the two signs cancel between the thresholds and reinforce outside them.

[Equation 6, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=5) starts from the pretrained weights, increases sharpness as $s_0t/\gamma$ through the first phase and switches to hard assignments for the remaining epochs. The authors describe reusing the last smooth iteration's gradients for subsequent factor updates. The example lists 60 epochs, 512 examples, a progressive ratio of 0.8 and a sharpness constant of 30 ([projects/cat-q/configs/qwen3-4b/config.yaml L9–16](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/configs/qwen3-4b/config.yaml#L9-L16), [projects/cat-q/configs/qwen3-4b/config.yaml L21–28](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/configs/qwen3-4b/config.yaml#L21-L28)). It also names Huber loss, while Eq. 7 specifies squared error. The inference parser and the discarded `quant_rate` argument above provide no training loop with which to resolve the loss, the actual window schedule or the gradient reuse. Those training details remain unverified.

The final discrete rule can be checked directly against [Eq. 2, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=3) and [Eq. 4, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26dr/wang26dr.pdf#page=4).

[projects/cat-q/quantize/quantizer.py L115–118](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/quantizer.py#L115-L118)

```python
        quantized = torch.clamp(torch.round(((grouped - mean) / scale) * 0.5 / threshold), -1, 1) * scale
        if self.shift_mu and not self.drop_quant_mu:
            quantized = quantized + mean
        return quantized.reshape(original_shape)
```

For positive $\Delta$, a normalized magnitude of $\Delta$ reaches exactly one half before rounding. Round-to-even sends either boundary to zero. Larger magnitudes round to at least one in absolute value, then saturate at one. The selected `drop_quant_mu` leaves only $\alpha T$ after reconstruction. A shifted decision boundary can therefore change a sign without requiring an additive offset in the deployed matrix.

## What the packed file can express

The extractor repeats the fitted statistics and factor order ([projects/cat-q/quantize/ternary_export.py L59–79](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py#L59-L79)). It explicitly rejects a retained group mean and checks its own reconstruction against the inference module.

[projects/cat-q/quantize/ternary_export.py L81–92](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py#L81-L92)

```python
    if quantizer.shift_mu and not quantizer.drop_quant_mu:
        raise ValueError(
            "drop_quant_mu is disabled: the merged weight keeps a per-group mean offset "
            "and is therefore not representable as scale * ternary"
        )

    codes = torch.clamp(torch.round(((grouped - mean) / scale) * 0.5 / threshold), -1, 1)
    reconstructed = (codes * scale).reshape(original_shape)
    if not torch.equal(reconstructed, quantizer(weight)):
        raise AssertionError(
            "Extracted ternary codes and scales do not reproduce the fake-quantized weight"
        )
```

This equality check precedes conversion to half precision. The code and scale arrays leave the extractor as signed bytes and floating-point scales ([projects/cat-q/quantize/ternary_export.py L94–98](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/ternary_export.py#L94-L98)). Architecture-specific query and key permutations, where required, move the corresponding scale rows together with the codes ([projects/cat-q/quantize/gguf_export.py L166–178](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/gguf_export.py#L166-L178)). The packer checks row divisibility, scale count and code range ([projects/cat-q/quantize/q2_0.py L53–68](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/q2_0.py#L53-L68)).

[projects/cat-q/quantize/q2_0.py L70–78](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/q2_0.py#L70-L78)

```python
    levels = (quants + np.int8(1)).astype(np.uint8).reshape(n_blocks, QK2_0 // 4, 4)
    shifted = levels << np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4)
    qs = shifted[..., 0] | shifted[..., 1] | shifted[..., 2] | shifted[..., 3]

    d = scales.astype(np.float16).reshape(n_blocks, 1).view(np.uint8)

    blocks = np.concatenate([d, qs], axis=-1)
    assert blocks.shape == (n_blocks, BLOCK_BYTES)
    return blocks.reshape(*lead_shape, out_features, in_features // QK2_0 * BLOCK_BYTES)
```

For example, $(-1,0,1,0)$ becomes $(0,1,2,1)$ and occupies a byte with value $0+4+32+64=100$. A fourth bit pattern is unused. A decoder shifts, masks, subtracts one and multiplies by the stored scale.

[projects/cat-q/quantize/q2_0.py L83–88](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/q2_0.py#L83-L88)

```python
    raw = np.ascontiguousarray(blocks).reshape(-1, BLOCK_BYTES)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    shifted = qs.reshape(qs.shape[0], -1, 1) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4)
    codes = (shifted & 0x03).reshape(qs.shape[0], QK2_0).astype(np.int8) - np.int8(1)
    return (codes.astype(np.float32) * d).reshape(shape)
```

The block size is $2+128/4=34$ bytes ([projects/cat-q/quantize/q2_0.py L24–25](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/q2_0.py#L24-L25)), or 2.125 bits per weight. The three-symbol alphabet has information capacity $\log_2 3$ bits per symbol. The difference comes from fixed two-bit slots and the shared half-precision scale. A nonrepresentable scale can change decoded nonzero values even when the earlier equality test succeeds. Other tensors have their own floating-point serialization ([projects/cat-q/quantize/gguf_export.py L372–379](https://github.com/IntelChina-AI/BitTern/blob/5a8fcd4f7e0366554b732d300a37e6ea467c3c35/projects/cat-q/quantize/gguf_export.py#L372-L379)). The block calculation excludes those tensors and the file metadata.
