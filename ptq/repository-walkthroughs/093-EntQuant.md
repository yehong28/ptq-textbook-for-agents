# EntQuant | How can Float8 weights occupy fewer than eight bits each?

**Patrick Putzky, Martin Genzel, Mattes Mollenhauer, Sebastian Schulze, Thomas Wollmann and Stefan Dietzel.** *Float8@2bits: Entropy Coding Enables Data-Free Model Compression*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf) · [Pinned source tree](https://github.com/merantix-momentum/entquant/tree/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98)

[§2.1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=3) starts with an ordinary symmetric weight quantizer. For each output row `j`, scaling by `sⱼ` and casting to Float8 gives a sequence of byte-valued symbols `Wq`. The reconstructed matrix is `Ŵ = diag(s) Wq`. [Fig. 2 and §2.2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=4) separate the loss from choosing these symbols from the subsequent lossless compression of their byte stream. A small average code length is possible if a few symbols occur very frequently. A rare weight can still use a different Float8 value.

**Execution path.** The release points to `uv run python scripts/quickstart.py` at [README.md, L71–L73](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/README.md#L71-L73). In `ptq/codebases/git-clones/merantix-momentum/entquant/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98` the script selects Llama-2-7B, BF16 model tensors, Float8 weights and one GPU ([scripts/quickstart.py, L26–L30](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L26-L30)). It chooses a nominal **four-bit** rate setting despite the paper title.

[scripts/quickstart.py, L35–L35](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L35-L35)

```python
LAMBDA, LR = 3.9, 1.0  # ~ 4-bit (default)
```

[scripts/quickstart.py, L89–L96](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L89-L96)

```python
optimizer = SymmetricEntropyOptimizer(lr=LR, reg_param=LAMBDA)
optimizer_fb = WrappedAbsmaxOptimizer()

model = EntQuantModel.from_pretrained(
    MODEL,
    quantize=True,
    compress=True,
    save_dir=SAVE_DIR,
```

The call also supplies `weight_qtype`, dtype, optimizers and the fallback set ([scripts/quickstart.py, L97–L103](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L97-L103)). Super-weight detection is disabled, leaving that set empty. The optional timing benchmark and checkpoint saving are also disabled. The selected evaluation loads text only after compression ([scripts/quickstart.py, L40–L51](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L40-L51), [scripts/quickstart.py, L76–L85](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L76-L85), [scripts/quickstart.py, L120–L140](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L120-L140)). This order is central to the data-free claim in [Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=5).

## 1. Load the model one decoder block at a time

The model ID path dispatches to `_stream_build`. Defaults select `model.layers.*`, no activation quantizer and no inclusion or exclusion filters ([entquant/model/entquant_model.py, L291–L309](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L291-L309), [entquant/model/entquant_model.py, L378–L432](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L378-L432)). The builder instantiates an empty model in evaluation mode, groups safetensors keys by matching block prefixes and filters against model keys ([entquant/model/entquant_model.py, L714–L743](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L714-L743), [entquant/model/streaming.py, L121–L143](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/streaming.py#L121-L143), [entquant/model/streaming.py, L164–L180](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/streaming.py#L164-L180)). The quickstart's `device_map=None` resolves to CUDA ([scripts/quickstart.py, L60–L71](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L60-L71), [entquant/model/streaming.py, L261–L263](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/streaming.py#L261-L263), [entquant/model/streaming.py, L316–L317](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/streaming.py#L316-L317)). Embeddings, the final normalization and the language head are outside the decoder-block pattern and are loaded separately ([entquant/model/entquant_model.py, L782–L798](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L782-L798)).

[entquant/model/entquant_model.py, L809–L816](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L809-L816)

```python
        for shard_idx, (block_name, keys) in enumerate(sorted(block_groups.items()), start=2):
            block_module = model.get_submodule(block_name)
            target_device = block_device_map[block_name]

            if quantize:
                for key in keys:
                    tensor = shard_reader.get_tensor(key)
                    set_module_tensor_to_device(model, key, target_device, value=tensor, dtype=dtype)
```

The shard reader opens the needed file lazily ([entquant/model/streaming.py, L46–L74](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/streaming.py#L46-L74)). Once the current block's tensors have been installed, the builder calls `quantize_block` ([entquant/model/entquant_model.py, L817–L828](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L817-L828)). It visits linear modules inside this block, selecting the entropy optimizer because the fallback set is empty ([entquant/quantization/quantizer.py, L63–L89](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/quantizer.py#L63-L89)). This gives two distinct units of work. Scale fitting is per linear matrix, while the eventual byte stream combines multiple matrices.

## 2. Initialize and parameterize one scale per output row

[Eq. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=3) sets the initial scale to `max |Wⱼ| / Qmax`. [Algorithm 1, steps 1–3, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=5) tunes only those scales. The release delegates the initial reduction to Quanto's `AbsmaxOptimizer`, forwarding the quantization axis. The original weight is detached and cloned for repeated objective evaluations ([entquant/quantization/optimizer.py, L112–L117](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L112-L117), [entquant/quantization/optimizer.py, L175–L185](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L175-L185)).

[entquant/quantization/optimizer.py, L67–L71](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L67-L71)

```python
    def __init__(self, scale: Tensor, weight_dtype: dtype, weight_qtype: qtype):
        super().__init__()
        self.weight_dtype = weight_dtype
        self.weight_qtype = weight_qtype
        self.log_scale = torch.nn.Parameter(torch.log2(scale.float()))
```

The optimized parameter is the FP32 logarithm of the scale. A one-unit increase doubles a positive scale. The scale property first casts that logarithm to the model weight dtype and evaluates `2^log_scale` with `ldexp`. Reconstruction multiplies by this scale in the weight dtype ([entquant/quantization/optimizer.py, L73–L82](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L73-L82)). The forward normalization uses the uncast logarithm.

[entquant/quantization/optimizer.py, L89–L95](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L89-L95)

```python
        x = x.ldexp(-self.log_scale)  # This line is essential for optimization
        if not self.weight_qtype.is_floating_point:
            x = Round.apply(x)
        x = STClamp.apply(x, self.weight_qtype.qmin, self.weight_qtype.qmax)
        if self.weight_qtype.is_floating_point:
            x = FakeFloatCast.apply(x, self.weight_qtype.dtype)
        return x
```

For Float8 the integer rounding branch is skipped. The code clamps to the type's range, converts to Float8 and back, and uses straight-through derivatives. Both the cast **and the clamp** pass the incoming gradient through unchanged ([entquant/quantization/optimizer.py, L36–L57](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L36-L57)). The resulting surrogate can supply a scale gradient even when the forward value saturates. The code returns both the reconstructed matrix and the quantized symbols to the objective ([entquant/quantization/optimizer.py, L97–L101](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L97-L101)).

The selected type name resolves through Quanto ([entquant/utils.py, L98–L114](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/utils.py#L98-L114), [README.md, L82–L87](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/README.md#L82-L87)). The pinned release locks that dependency to 0.2.7 ([uv.lock, L1683–L1686](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/uv.lock#L1683-L1686)). Its loader explicitly reconstructs the saved quantized matrix with `axis=0` ([entquant/quantization/quantizer.py, L154–L162](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/quantizer.py#L154-L162)), consistent with output-row scaling. The original initialization and final freeze are library calls, so their arithmetic beyond this interface is outside the pinned source comparison.

## 3. Distinguish the optimized proxy from empirical entropy

[Eq. 2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=4) uses the histogram of quantized symbols. The repository has a direct estimator.

[entquant/quantization/utils.py, L69–L71](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/utils.py#L69-L71)

```python
    val, counts = torch.unique(vec, return_counts=True)
    p = counts / counts.sum()
    ent = -torch.sum(p * torch.log2(p))
```

This statistic appears in diagnostics before and after optimization ([entquant/quantization/optimizer.py, L187–L197](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L187-L197), [entquant/quantization/optimizer.py, L226–L236](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L226-L236)). The optimizer follows [Eq. 3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=4) instead, combining relative reconstruction error with a differentiable proxy for the rate.

[entquant/quantization/optimizer.py, L209–L215](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L209-L215)

```python
            optimizer.zero_grad()
            _deq_base, _quant_base = quantizer(_base)

            rec_loss = self.dist_fun((_deq_base - _base), _base)
            reg_loss = self.reg_param * self.reg_fun(_quant_base, weight_qtype)
            loss = rec_loss + reg_loss
            loss.backward()
```

The reconstruction default is `norm_type="relative"` with `p=1`. Flattening the whole matrix gives `‖Ŵ−W‖₁ / (‖W‖₁ + 10⁻⁶)`, matching the ratio in the paper up to the additive floor. The similarly named `relative_entrywise` alternative would divide each coordinate before reduction. The L2 distance is a logging metric ([entquant/quantization/optimizer.py, L120–L129](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L120-L129), [entquant/quantization/optimizer.py, L144–L149](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L144-L149), [entquant/quantization/utils.py, L15–L21](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/utils.py#L15-L21), [entquant/quantization/utils.py, L42–L53](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/utils.py#L42-L53)).

[entquant/quantization/optimizer.py, L104–L109](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L104-L109)

```python
def l1_reg_fun(x: Tensor, weight_qtype: qtype) -> Tensor:
    """L1 entropy regularizer scaled by qtype range."""
    if weight_qtype.is_floating_point:
        return (torch.abs(x) * 4.0).mean()
    else:
        return (torch.abs(x) / 128.0).mean()
```

The regularizer sees the **quantized symbols**, before row scales restore the original units. The paper writes an entrywise L1 norm. For an `M × N` matrix the active Float8 implementation uses `4 ‖Wq‖₁/(MN)`. Thus the quickstart adds `15.6 × mean(|Wq|)`. This normalization changes the numerical meaning of λ across matrix sizes and formats. Increasing a row scale can reduce the typical symbol magnitude, but it also changes the reconstruction error. Neither entropy nor the actual compressed byte count appears in the closure. The selected λ sets a trade-off and imposes no exact four-bit constraint.

## 4. Fit scales, freeze the byte representation and prepare Marlin

[entquant/quantization/optimizer.py, L199–L205](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L199-L205)

```python
        optimizer = torch.optim.LBFGS(
            quantizer.parameters(),
            lr=lr,
            max_iter=self.maxiters,
            history_size=100,
            line_search_fn="strong_wolfe",
        )
```

The L-BFGS call receives only the quantizer's parameters, with a maximum of 500 iterations. A NaN loss raises `ValueError`. The handler retries from the original input with half the learning rate and no explicit retry limit. A successful call returns detached scales on the host tensor's device ([entquant/quantization/optimizer.py, L216–L239](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/optimizer.py#L216-L239)).

[entquant/quantization/quantizer.py, L91–L98](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/quantizer.py#L91-L98)

```python
        quantize(
            model,
            weights=weight_qtype,
            activations=activation_qtype,
            include=f"*{full_name}*",
            optimizer=optimizer,
        )
        freeze(model)
```

This is the integration point where Quanto installs the requested quantizer and freezes the weights. The loop runs once per selected linear module. Afterward, the release canonicalizes signed zeros for floating types and rebuilds the inference tensors ([entquant/quantization/quantizer.py, L102–L109](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/quantizer.py#L102-L109)).

[entquant/quantization/tensor.py, L114–L121](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/tensor.py#L114-L121)

```python
    data_float = data.float()
    data_float[data_float == -0.0] = 0.0
    data = data_float.to(data.dtype)

    if packed:
        tensor._data = MarlinF8PackedTensor.pack(data.cuda()).to(tensor.device)
    else:
        tensor._data = data
```

A negative zero and positive zero represent equal real values but distinct byte patterns. The replacement merges them before the byte histogram and ANS encoding. If the tensor was already packed, the helper unpacks it first ([entquant/quantization/tensor.py, L103–L111](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/tensor.py#L103-L111)). CUDA E4M3 weights are candidates for a `MarlinF8QBytesTensor` carrying the original scale. Other representations can use Quanto's own optimization path ([entquant/quantization/tensor.py, L44–L57](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/tensor.py#L44-L57), [entquant/quantization/tensor.py, L67–L86](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/tensor.py#L67-L86)).

**Appendix comparison.** [Appendix A.1, p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=16) specifies the Quanto backend, Marlin for Float8, signed-zero canonicalization and a learning rate of 1.0 for `λ ≤ 30`. The selected recipe agrees. The optimizer accepts an explicit learning rate, so choosing a different λ alone does not implement the appendix's lower starting rate above 30.

## 5. Assemble one byte stream per block

[Algorithm 1, steps 4–6, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=5) flattens a quantized matrix and entropy-codes its symbols. The same page's block-wise pipeline combines all eligible matrices. The streamed builder first records formats, optionally saves the quantized shard, then calls `compress_block` and `register_block` ([entquant/model/entquant_model.py, L843–L865](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L843-L865)). The compressor gathers linear **weights** only ([entquant/compression/compressor.py, L145–L165](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L145-L165)). For a packed Marlin tensor, `get_tensor_data` descends to the actual storage underneath the wrapper ([entquant/quantization/tensor.py, L20–L33](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/tensor.py#L20-L33)). The rows need not appear in the original logical matrix order.

[entquant/compression/compressor.py, L166–L174](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L166-L174)

```python
            size = weight_data.numel() * weight_data.element_size()
            weight_meta[rel_name] = {
                "shape": weight_data.shape,
                "dtype": weight_data.dtype,
                "size": size,
                "byte_offset": byte_offset,
            }
            weights_all.append(weight_data.flatten())
            byte_offset += size
```

These records are sufficient to locate each matrix in a decoded block. Biases and per-channel scale tensors remain accessible separately. The concatenated data are reinterpreted as contiguous unsigned bytes ([entquant/compression/compressor.py, L71–L83](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L71-L83)).

[entquant/compression/compressor.py, L180–L185](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L180-L185)

```python
        weights_bytes = torch.cat(weights_all).view(self.dtype_compressed).contiguous()
        original_size = weights_bytes.numel() * weights_bytes.element_size()
        block_entropy = float(entropy(weights_bytes))

        compressed = self.backend.compress(weights_bytes)
        compressed_size = compressed.numel() * compressed.element_size()
```

For ordinary one-byte symbols consumed in a different order, a permutation alone preserves the histogram. For a packed layout the actual statistic here is explicitly the histogram of the exposed **bytes**. It is computed jointly across the block. There is no separate ANS object for every output channel.

The default backend uses nvCOMP with a chunk size of `2¹⁸` bytes. A CUDA extension links against the library under `NVCOMP_ROOT` ([entquant/compression/backends.py, L69–L77](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backends.py#L69-L77), [entquant/compression/backends.py, L89–L118](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backends.py#L89-L118), [entquant/compression/backend/compression_bindings.cu, L13–L27](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_bindings.cu#L13-L27)). It constructs one ANS manager per device with a stream and event ([entquant/compression/backend/compression_backend.cuh, L100–L117](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L100-L117)). Compression checks for a contiguous CUDA byte tensor and allocates the maximum required workspace ([entquant/compression/backend/compression_backend.cuh, L131–L148](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L131-L148)).

[entquant/compression/backend/compression_backend.cuh, L150–L158](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L150-L158)

```cpp
        res.manager->compress(
            input.data_ptr<uint8_t>(),
            temp_output.data_ptr<uint8_t>(),
            comp_config
        );

        size_t compressed_size = res.manager->get_compressed_output_size(
            temp_output.data_ptr<uint8_t>()
        );
```

The actual compressed length determines the retained tensor. The backend copies the used bytes, synchronizes its stream and returns the result ([entquant/compression/backend/compression_backend.cuh, L160–L175](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L160-L175)). The Python module registers this tensor as `_compressed_weights` and stores the slice descriptors and size statistics in a separate block record ([entquant/compression/compressor.py, L190–L203](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L190-L203)). This separates the codec's own metadata from the tensor layout needed by the model.

## 6. Decode into shared storage immediately before computation

[Algorithm 2 and the block-wise pipeline, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=5) describe inverse ANS, a view into the result and a quantized matrix multiplication. The operation order in Python is slightly different. Each view is set up **once**, before any forward pass. The data behind it change on every block transition.

The builder estimates each block's linear-weight byte count from the empty model and takes the maximum per device ([entquant/model/entquant_model.py, L801–L804](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L801-L804), [entquant/compression/compressor.py, L110–L120](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L110-L120)). A device-indexed dictionary allocates its byte buffer lazily ([entquant/compression/compressor.py, L37–L52](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L37-L52), [entquant/compression/compressor.py, L276–L282](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L276-L282)). Registration rebinds each raw weight's storage to its slice.

[entquant/compression/compressor.py, L292–L297](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L292-L297)

```python
        for rel_name, meta in block.weights.items():
            weight_data = get_tensor_data(all_weights[rel_name])
            buffer = self._decompression_buffer[weight_data.device]
            offset = meta["byte_offset"]
            buffer_slice = buffer[offset : offset + meta["size"]]
            weight_data.set_(buffer_slice.view(meta["dtype"]).view(meta["shape"]))
```

The shapes and dtypes recover the exact layout expected by the quantized linear layer. The block registers a forward pre-hook that calls `decompress(name)`. This retrieves the compressed buffer and passes the shared destination on the same device to the backend ([entquant/compression/compressor.py, L222–L233](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L222-L233), [entquant/compression/compressor.py, L243–L249](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/compressor.py#L243-L249), [entquant/compression/backends.py, L120–L126](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backends.py#L120-L126)). The first use of a block name builds the decompression configuration from the compressed header. Later calls reuse it ([entquant/compression/backend/compression_backend.cuh, L187–L208](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L187-L208)).

[entquant/compression/backend/compression_backend.cuh, L210–L217](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L210-L217)

```cpp
        res.manager->decompress(
            output_buffer.data_ptr<uint8_t>(),
            compressed.data_ptr<uint8_t>(),
            it->second
        );

        // Record event on our stream after decompression
        CUDA_CHECK(cudaEventRecord(res.event, res.stream));
```

The extension makes PyTorch's current stream wait on the event ([entquant/compression/backend/compression_backend.cuh, L219–L222](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/compression/backend/compression_backend.cuh#L219-L222)). This establishes the decode-before-read dependency. The shown event is one-way. Safe replacement of the shared contents also requires prior readers to have finished. The excerpt alone cannot establish stream safety under arbitrary concurrent execution.

During the selected evaluation, `model(batch)` reaches the normal model forward with the pre-hooks attached ([scripts/quickstart.py, L131–L139](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L131-L139), [entquant/eval/eval_ppl.py, L156–L165](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/eval/eval_ppl.py#L156-L165), [entquant/model/entquant_model.py, L97–L103](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L97-L103)). Quanto's linear layer consumes the decoded weight representation and the retained scales, as in [Fig. 3, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=6). ANS restores quantized storage exactly by design. It does not undo the earlier lossy choice of Float8 symbols. The next block reuses the same space, so a weight view outside its block's execution window need not hold that block's values.

## 7. Interpret the reported size and the optional checkpoint

The quickstart logs the compressed payload, the baseline-size estimate for those same injected weights, their ratio and a separate entropy statistic ([scripts/quickstart.py, L107–L116](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/scripts/quickstart.py#L107-L116)). The latter is a weighted average of the previously measured block entropies.

[entquant/model/entquant_model.py, L143–L147](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L143-L147)

```python
        avg_entropy = (
            sum(s["entropy"] * s["quantized_bytes"] for s in per_block.values()) / injected_quantized
            if injected_quantized > 0
            else 0.0
        )
```

For one-byte logical weights the measured payload rate is `8 × injected_compressed_bytes / injected_quantized_bytes`. It can differ from this estimated entropy because the codec stores finite chunks and headers. The code also computes broader totals for other model parameters and buffers ([entquant/model/entquant_model.py, L127–L140](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L127-L140), [entquant/model/entquant_model.py, L151–L181](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L151-L181), [entquant/model/entquant_model.py, L183–L198](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L183-L198)). Neither the quickstart's printed ratio nor the entropy alone gives the full peak-memory quantity discussed in [§2.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/putzky26a/putzky26a.pdf#page=5). The live decode buffer, scale storage, cache and temporary allocations matter separately.

The default `SAVE_DIR=None` skips persistence. Two optional paths expose the same distinction between the persistent checkpoint and the compressed representation used in VRAM.

- **Streaming save** writes the block state before compression and records the quantization format, pattern and Quanto module map ([entquant/model/entquant_model.py, L852–L865](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L852-L865), [entquant/model/entquant_model.py, L886–L897](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L886-L897)).
- **Saving an already compressed model** explicitly decodes each block before requesting its state dictionary ([entquant/model/entquant_model.py, L248–L262](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L248-L262), [entquant/model/entquant_model.py, L265–L286](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L265-L286)). The shard writer skips the registered compressed bytes.

[entquant/model/streaming.py, L366–L374](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/streaming.py#L366-L374)

```python
    state_dict = block_module.state_dict()
    prefixed: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key == "_compressed_weights":
            continue
        full_key = f"{block_name}.{key}"
        prefixed[full_key] = tensor.cpu().contiguous()

    save_file(prefixed, str(save_dir / shard_name))
```

On reload the builder checks the saved quantization configuration and requires `quanto_qmap.json` ([entquant/model/entquant_model.py, L381–L399](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L381-L399), [entquant/model/entquant_model.py, L756–L765](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L756-L765)). It reads `weight._data` and `weight._scale`, constructs the typed weight, chooses a packed layout and installs a frozen `QLinear` with its bias where present ([entquant/quantization/quantizer.py, L136–L168](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/quantizer.py#L136-L168), [entquant/quantization/quantizer.py, L175–L203](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/quantization/quantizer.py#L175-L203)). With `compress=True` the same ANS encoding and hook registration run again ([entquant/model/entquant_model.py, L829–L840](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L829-L840), [entquant/model/entquant_model.py, L863–L865](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/entquant/model/entquant_model.py#L863-L865)). This avoids repeating scale optimization, while still paying the cost of encoding the reloaded bytes.

**Verification boundary.** The repository contains CUDA tests for decompression against an uncompressed quantized reference, save/reload logits and Marlin tensor classes ([tests/test_entquant_model.py, L120–L145](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/tests/test_entquant_model.py#L120-L145), [tests/test_entquant_model.py, L201–L216](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/tests/test_entquant_model.py#L201-L216), [tests/test_entquant_model.py, L260–L278](https://github.com/merantix-momentum/entquant/blob/a957fec2f68ec5cd51fe3401bf3c6d6e2693ce98/tests/test_entquant_model.py#L260-L278)). They specify checks that could validate the implementation. This walkthrough verifies the release source and paper correspondence only. It did not run the tests, compile the extension, or verify the external Quanto, Marlin or nvCOMP kernels.
