# QWHA | Which Walsh–Hadamard coefficients are worth training?

**Hyesung Jeon et al.** *QWHA: Quantization-Aware Walsh-Hadamard Adaptation for Parameter-Efficient Fine-Tuning on Large Language Models*, ICLR 2026. [Paper](https://openreview.net/pdf?id=QMN4ERDdp4) · [Archived text](https://openreview.net/pdf?id=QMN4ERDdp4) · [Pinned source](https://github.com/vantaa89/qwha/tree/fc8d2884698737619fbfb13eb939c2ab5da53676)

QWHA starts with a quantized projection and learns a correction in a transform basis. Three decisions are easy to conflate. The initializer assigns a count of trainable coefficients to each output channel, chooses their locations within the channel, then refits their values. The release implements each step explicitly. The first two depend on different statistics from the ones a direct reading of the paper would suggest.

**Source boundary.** The checkout is `ptq/codebases/git-clones/vantaa89/qwha/fc8d2884698737619fbfb13eb939c2ab5da53676` at commit `fc8d2884698737619fbfb13eb939c2ab5da53676`. This trace follows the README's intended Llama-3.2-3B two-bit initialization and GSM8K training path, including the repository's modified PEFT package ([README.md, L17–L25](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/README.md#L17-L25), [README.md, L29–L65](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/README.md#L29-L65)). The separate shell scripts have different defaults.

## 1. The base checkpoint determines the residual

**Main body.** Section 4 and Table 3 ([p. 8](https://openreview.net/pdf?id=QMN4ERDdp4#page=8)) use GPTQ with MagR, groups of 64, and a parameter budget matching rank-64 LoRA. The README requests two-bit groupwise MagR with static groups. In the supplied Llama runner, two bits also select 30 rounds of coordinate refinement ([MagR/llama.py, L138–L150](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/llama.py#L138-L150), [MagR/llama.py, L203–L211](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/llama.py#L203-L211)).

[MagR/optq.py, L78–L84](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/optq.py#L78-L84) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
        if magr:

            if groupsize != -1:

                print('per group!')

                W = W_proximal_preprocess_groupwise(W, self.X, self.dev, group_size=groupsize)
```

Quantization propagates column errors to later weights and then refines the quantized columns using activation statistics. The packer writes a GPTQ v2 configuration ([MagR/optq.py, L156–L174](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/optq.py#L156-L174), [MagR/optq.py, L192–L217](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/optq.py#L192-L217), [MagR/optq.py, L229–L249](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/optq.py#L229-L249), [MagR/llama.py, L465–L474](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/llama.py#L465-L474)). This step determines the matrix the adapter must repair.

[src/utils.py, L69–L76](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/utils.py#L69-L76) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
    if quant_method.lower() == "gptq":
        print("GPTQ Quantize")
        quantized_model_id = f"{model_id}-{bits}bits-g{group_size}"
        if os.path.exists(f"{GPTQ_CACHE_PATH}/{quantized_model_id}"):
            print(f"Found existing model {GPTQ_CACHE_PATH}/{quantized_model_id}")
            quantized_model = AutoModelForCausalLM.from_pretrained(f"{GPTQ_CACHE_PATH}/{quantized_model_id}", device_map="auto")
        else:
            print(f"No pre-quantized model {quantized_model_id}. Start GPTQ.")
```

The initializer expects a path under `QWHA_CACHE_PATH/gptq_models` including the full model ID ([src/utils.py, L15–L20](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/utils.py#L15-L20)). A cache miss constructs a Transformers GPTQ configuration and saves that result, bypassing the preceding MagR procedure ([src/utils.py, L77–L89](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/utils.py#L77-L89)). The standalone MagR script writes a relative directory without the model namespace ([MagR/quant.sh, L14–L17](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/MagR/quant.sh#L14-L17)). The companion initializer also sets four bits, whereas GSM8K requests two ([src/init/init.sh, L1–L5](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/init.sh#L1-L5), [src/sft/train_gsm8k.sh, L1–L11](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.sh#L1-L11)). The README and helper scripts use `GROUPS` for the intended group size, a special array name in Bash. The explicit numeric setting and the resolved checkpoint path both matter when reproducing this sequence.

The PEFT configuration targets all seven attention and MLP projections ([src/utils.py, L51–L65](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/utils.py#L51-L65)). The initializer compares each quantized module with the corresponding full-precision module by name, accepting the extra `.base_layer` suffix ([src/init/initialize.py, L95–L111](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L95-L111)).

[src/init/initialize.py, L112–L113](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L112-L113) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                    quantized_module.quant_error = (base_module.weight.to(device).T - quantized_module.dequantize_weight().to(device)
                                                    ).cpu()  # set new attribute quant_error. indexed by [in_features, out_features]
```

The sign is original minus reconstructed. The stored residual has shape input by output. The paper writes output by input, so the code's columns correspond to the paper's output rows.

## 2. Calibration builds a factor of a damped Gram matrix

**Main body.** Equations (5)–(6) and Algorithm 1 ([p. 6](https://openreview.net/pdf?id=QMN4ERDdp4#page=6)) replace the full calibration activations in a layer-output error objective by a factor of their second moment. The code obtains those activations from the full-precision model, transfers the factors to corresponding adapter modules, and releases the dense model before initializing coefficients ([src/init/initialize.py, L55–L92](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L55-L92)).

[src/init/initialize.py, L131–L137](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L131-L137) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
    max_length = min(model.config.max_position_embeddings, 4096)
    register_hook(model)

    if dataset_id == "wikitext2":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        encodings = tokenizer("\n\n".join(
            dataset["text"]), return_tensors="pt")
```

The script traverses the concatenated WikiText-2 **test split** in windows of at most 4,096 tokens. It pads the final window with token ID zero, masks padded labels and passes the window without an attention mask ([src/init/initialize.py, L154–L172](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L154-L172)). Projection pre-hooks flatten all positions, including that padding, into the Gram product. A CPU float64 accumulator receives each product, with recomputation in float64 if a product is nonfinite ([src/init/initialize.py, L192–L212](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L192-L212)).

[src/init/initialize.py, L234–L237](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L234-L237) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
            avg_diag_H = H[range(H.shape[0]), range(H.shape[0])].mean()
            H += torch.diag(torch.Tensor([0.0001 * avg_diag_H] * H.shape[0])).to(H.device)  # 0.01 to 0.0001 for mistrals
            try:
                eigenval, eigenvec = torch.linalg.eigh(H)
```

[src/init/initialize.py, L241–L243](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L241-L243) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
            sqrt_eigenval = torch.sqrt(torch.clamp(eigenval, min=0))
            R = torch.diag(sqrt_eigenval) @ eigenvec.T
            module.register_buffer("xtx_root", R.cpu())
```

For the code's orientation the factor satisfies RᵀR ≈ XᵀX + λI, with λ equal to 0.0001 times the mean diagonal. A transposed eigendecomposition here serves the same purpose as the paper's SVD factor, with additional damping. This introduces a small penalty on weight error in directions the calibration sample scarcely excites. The optional WikiText perplexity check uses the same named test split ([src/eval/perplexity_test.py, L32–L35](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/eval/perplexity_test.py#L32-L35), [src/eval/perplexity_test.py, L91–L103](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/eval/perplexity_test.py#L91-L103)). It is an in-calibration diagnostic, separate from downstream GSM8K evaluation.

## 3. Allocation uses the dense spectrum

**Main body.** Equation (7) ([p. 6](https://openreview.net/pdf?id=QMN4ERDdp4#page=6)) allocates a fraction of the layer budget proportional to the norm of each channel's activation error raised to temperature t. The implementation uses the default exponent one ([src/init/initialize.py, L357–L375](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L357-L375)). The budget p is r times the sum of input and output widths. For a square 4,096-wide projection and r = 64, that gives 524,288 values. The expression adapts to rectangular layers ([src/init/initialize.py, L285–L295](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L285-L295)).

[src/init/initialize.py, L297–L304](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L297-L304) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                bases = wht(R) / R.shape[-1]

                # Need to represent each column of r_delta_w using linear combination of b columns of N
                # r_delta_w = bases @ X, where each column of X contains a predefine number of nonzeros
                delta_w = module.base_layer.quant_error.cuda()
                r_delta_w = R @ delta_w  # [in, out]

                spectrum_temp = torch.linalg.solve(bases, r_delta_w).cpu()
```

The unnormalized transform operates across the final dimension ([src/init/hadamard.py, L5–L20](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/hadamard.py#L5-L20), [src/init/hadamard.py, L110–L132](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/hadamard.py#L110-L132)). Writing D for the transposed residual and H for this transform, the dense solve takes the form (RH/d)S = RD, with d the input width. For invertible R, that factor cancels. Because H is orthogonal up to a constant, each column norm of S is proportional to the corresponding column norm of D in exact arithmetic.

[src/init/initialize.py, L311–L312](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L311-L312) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                per_chan_num_spectrum_ratio = (spectrum_temp**2).sum(dim=0).sqrt()**ALPHA
                num_spectrum_per_chan = _allocate_spectrum_to_channels(per_chan_num_spectrum_ratio, n_frequency, module.in_features)
```

Thus the distribution across output channels is governed by the **dense coefficient norm**. It need not track ∥RDᵢ∥ when the activation second moment is anisotropic. Calibration still affects the later basis scores and refit. The allocator floors the normalized shares, caps oversized channels, spreads a common quotient across uncapped channels and gives the final remainder to the smallest allocations ([src/init/initialize.py, L259–L280](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L259-L280)). The code does not enforce a minimum count per output channel or explicitly verify the final rank.

## 4. Position selection uses basis energy, then a restricted solve

**Main body.** Section 3.2, Equations (8)–(9) ([p. 7](https://openreview.net/pdf?id=QMN4ERDdp4#page=7)), selects the largest-magnitude entries of a dense channel solution and refits those selected locations. The release computes a more specific score.

[src/init/initialize.py, L314–L318](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L314-L318) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                for i in range(module.out_features):
                    col_vectors_magnitude = ((bases**2).sum(dim=0).cpu() * spectrum_temp[:, i]**2).cpu()
                    _, top_col_indices = torch.topk(
                        col_vectors_magnitude, k=num_spectrum_per_chan[i], dim=0)
                    top_col_indices = top_col_indices.tolist()
```

Each squared coefficient is multiplied by its basis column's squared norm. This is the squared norm of that coefficient's individual contribution to the transformed target. It reduces to coefficient-only ranking when the column norms are equal. With unequal norms a smaller coefficient can win. This scoring step considers one column at a time.

[src/init/initialize.py, L320–L324](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L320-L324) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                    selected_cols = bases[:, top_col_indices]
                    col_values = torch.linalg.solve(selected_cols.T @ selected_cols, selected_cols.T @ r_delta_w[:, i]).detach().cpu().numpy()

                    spectrum_indices.extend([(i, j) for j in top_col_indices])
                    spectrum_values.extend(col_values.tolist())
```

The restricted solve then considers selected columns jointly. If B contains those columns and v is the weighted target, the code solves (BᵀB)c = Bᵀv. This matches the paper's refinement after transposing conventions. It allows the remaining columns to compensate for omitted terms. The implementation uses normal equations with no separate pseudoinverse fallback here.

[src/init/initialize.py, L326–L332](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L326-L332) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                indices = torch.IntTensor(spectrum_indices).transpose(0, 1).contiguous()

                module.qwha_spectrum["default"] = torch.nn.Parameter(
                    torch.Tensor(spectrum_values).cpu(), requires_grad=True
                ) / scaling * sqrt(module.out_features)  # multiply sqrt of out_features to compensate layer.py dividing it again

                module.update_indices("default", indices)
```

The selected coordinates are output-channel and input-frequency pairs. The layer's update routine stores the new indices in both its lookup dictionary and its registered buffer ([peft/src/peft/tuners/qwha/layer.py, L99–L111](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/layer.py#L99-L111)). The initializer discards the temporary root and residual, writes the adapter checkpoint, then optionally runs perplexity evaluation ([src/init/initialize.py, L334–L345](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L334-L345), [src/init/initialize.py, L377–L405](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/init/initialize.py#L377-L405)).

## 5. The training scale changes while the initial correction is preserved

The GSM8K script requests a scale of 4,000, learning rate 0.00007, six epochs, BF16 and a maximum sequence length of 512 ([src/sft/train_gsm8k.sh, L1–L36](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.sh#L1-L36)). Initialization defaults to 0.25. Training first constructs a fresh quantized adapter model and then reads the initialization checkpoint keyed by model, bits and rank ([src/sft/train_gsm8k.py, L325–L328](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.py#L325-L328), [src/sft/train_gsm8k.py, L348–L354](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.py#L348-L354)). The training lookup is consistent with the initializer's omission of the group suffix at group size 64. Other group sizes add a suffix at initialization that this lookup omits.

[src/utils.py, L278–L284](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/utils.py#L278-L284) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
                checkpoint_key = f"{name}.qwha_spectrum"
                module.qwha_spectrum["default"].data = checkpoint[checkpoint_key].data.to(model.device)
                checkpoint_key = f"{name}.qwha_indices_default"
                module.qwha_indices["default"].data = checkpoint[checkpoint_key].data.to(model.device)
                if scale is not None:
                    module.qwha_scaling["default"] = scale
                    module.qwha_spectrum["default"].data *= adapter_config['scaling'] / scale
```

The loader multiplies the incoming spectrum by old scale divided by new scale. The forward representation compensates for this change.

[peft/src/peft/tuners/qwha/layer.py, L119–L124](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/layer.py#L119-L124) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
    def get_delta_weight(self, adapter) -> torch.Tensor:
        spectrum = self.qwha_spectrum[adapter]
        indices = self.qwha_indices[adapter].to(spectrum.device)
        return torch.sparse_coo_tensor(
            indices, spectrum * self.qwha_scaling[adapter] * 1 / math.sqrt(self.out_features), (self.out_features, self.in_features)
        )
```

Combining this multiplier with the initializer's √output-width factor and inverse scale recovers the refined coefficient before finite-precision effects. It also explains why the numerical value of the configured scale alone is a poor measure of the initial correction. The indices are buffers, the spectrum contains trainable values, and the tuner freezes parameters outside its prefix ([peft/src/peft/tuners/qwha/layer.py, L72–L94](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/layer.py#L72-L94), [peft/src/peft/tuners/qwha/model.py, L156–L175](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/model.py#L156-L175)).

## 6. Inference transforms both operands

**Main body.** Equation (4) ([p. 4](https://openreview.net/pdf?id=QMN4ERDdp4#page=4)) gives the effective correction FH⁻¹. In the enabled, unmerged path the PEFT layer first reconstructs the quantized matrix and transforms it ([peft/src/peft/tuners/qwha/layer.py, L231–L243](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/layer.py#L231-L243)). The initializer and PEFT copies of the transform have identical Git contents ([peft/src/peft/tuners/qwha/hadamard.py, L5–L20](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/hadamard.py#L5-L20)).

[peft/src/peft/tuners/qwha/layer.py, L244–L248](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/peft/src/peft/tuners/qwha/layer.py#L244-L248) · commit `fc8d2884698737619fbfb13eb939c2ab5da53676`

```python
            for active_adapter in self.active_adapters:
                if active_adapter not in self.qwha_spectrum.keys():
                    continue
                base_w += self.get_delta_weight(active_adapter)
            result = F.linear(wht(x), base_w.to(x.dtype)) / self.in_features
```

For row-vector input x the base contribution is (xH)(WH)ᵀ/d = xWᵀ. The sparse addition contributes (xH)Fᵀ/d, the corresponding inverse-transform correction in this orientation. This implementation materializes the dequantized base and transforms it inside the forward method. A sparse parameter count alone cannot determine inference memory or latency.

GSM8K preprocessing masks the prompt labels and retains answer supervision ([src/sft/train_gsm8k.py, L122–L148](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.py#L122-L148)). The trainer measures initial perplexity, trains, evaluates through the generation callback and saves its state and model ([src/sft/train_gsm8k.py, L356–L380](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.py#L356-L380)). The callback samples up to 256 new tokens at temperature 0.1 and scores extracted numerical answers ([src/sft/train_gsm8k.py, L222–L245](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.py#L222-L245), [src/sft/train_gsm8k.py, L284–L302](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/train_gsm8k.py#L284-L302)). The standalone evaluator also reconstructs the quantized model and loads a supplied adapter ([src/sft/test_gsm8k.py, L158–L178](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/test_gsm8k.py#L158-L178), [src/sft/test_gsm8k.py, L231–L241](https://github.com/vantaa89/qwha/blob/fc8d2884698737619fbfb13eb939c2ab5da53676/src/sft/test_gsm8k.py#L231-L241)).

**Verification limits.** The comparisons use the pinned source and algebraic identities. The shell commands, generated checkpoint paths, numerical conditioning, spectrum ranks, held-out accuracy and timing were not tested. No downloaded code was run.
