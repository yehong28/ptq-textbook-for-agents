# SqueezeLLM | Fit nonuniform weight tables and store sparse corrections

**Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney and Kurt Keutzer.** *SqueezeLLM: Dense-and-Sparse Quantization*, ICML 2024. [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf)

[§4.1, Eqs. (1)–(4), p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=4) start with the cost of perturbing a pretrained model's weights. For a model near a stationary point, the quadratic term of the loss expansion motivates spending more representation accuracy on sensitive weights. [Eqs. (5)–(6), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=5) approximate curvature with diagonal Fisher information, yielding $\sum_i F_{ii}(w_i-Q(w_i))^2$. A small lookup table per output channel represents ordinary weights. A sparse correction preserves selected exceptions. Inference reads packed indices, reconstructs the table values and multiplies by unquantized activations.

**Execution path.** [SqueezeAILab/SqueezeLLM at `a5fd71f353bf569feb7b55737c1c1493e78e8f31`](https://github.com/SqueezeAILab/SqueezeLLM/tree/a5fd71f353bf569feb7b55737c1c1493e78e8f31) is checked out at `ptq/codebases/SqueezeLLM`. [The top-level guide](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/README.md#L41-L50) points to the custom-model recipe. Despite [an opening dense-only warning](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md#L3-L5), the same guide gives commands for both dense and sparse fitting and packing. The trace follows its four-bit LLaMA example.

[quantization/README.md, L68–L68](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md#L68-L68) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```bash
python nuq.py --bit 4 --model_type llama --model [MODEL_CHUNKS_PATH] --gradient [GRADIENT_CHUNKS_PATH] --output [LUT_PATH] --outlier_config [OUTLIERS_CONFIG_PATH]/outlier_config_o0.45.json --sensitivity 0.05
```

[quantization/README.md, L87–L87](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md#L87-L87) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```bash
python pack.py --model [MODEL_PATH] --wbits 4 --folder [LUT_PATH] --save [PACKED_CKPT_PATH] --include_sparse --balance
```

[The parser](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L16-L46) defaults to three bits, a null outlier configuration and zero sensitivity extraction. The command explicitly changes all three. The recipe uses abbreviated options such as `--output` and `--balance`. The corresponding full options are `--output_folder` and [`--balanced`](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L128-L142). The dense-only route omits the two extraction arguments and both sparse packing flags.

## 1. Match each weight matrix to an externally computed sensitivity matrix

**Main body.** [§4.1, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=5) approximates each $F_{ii}$ by averaging squared loss gradients over examples. [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) specifies 100 random samples from C4 training data for LLaMA and the Vicuna training set for Vicuna.

**Released code.** [The instructions](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md#L18-L31) delegate gradient-square production to a separate repository. This checkout expects a second checkpoint shaped like the original model, with the sensitivity estimates occupying its weight tensors. Both checkpoints pass independently through [the same chunking program](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/chunk_models.py#L14-L37).

[quantization/chunk_models.py, L38–L45](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/chunk_models.py#L38-L45) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
for i, layer in tqdm(enumerate(layers)):
    data = {}
    modules = get_modules(layer, model_type)
    module_names = get_module_names(model_type)

    for lin, name in zip(modules, module_names):
        data[name] = lin.weight.data
    torch.save(data, os.path.join(args.output_path, f"layer_{i}.pt"))
```

[The LLaMA mapping](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/model_parse.py#L32-L63) orders Q, K, V, O, gate, up and down consistently. [The clustering driver](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L119-L145) reads the corresponding `layer_i.pt` from each directory, then joins them by projection name. The model's output head is outside these decoder files.

**Comparison.** The supplied arrays enter clustering directly. A raw gradient could be negative, and squaring a mean gradient would differ from averaging squared gradients. This pin establishes neither the external reduction nor the samples that created a particular sensitivity checkpoint. Existing layer LUT files also cause the driver to skip that layer, even if fitting options have changed.

## 2. Derive magnitude cutoffs and count exceptions

**Main body.** [§4.2, Figures 4–5, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=5) writes $W=D+S$. Moving a few extreme values to $S$ contracts the range the centroids of $D$ must cover. [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) specifies a total sparse share of 0.45%, split into 0.4% magnitude outliers and 0.05% sensitive entries.

**Released code.** [The configuration command](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md#L40-L47) takes a range multiplier. For each entire projection matrix, it computes the quartiles, extends both ends by multiples of the interquartile range and makes the two thresholds symmetric about zero.

[quantization/generate_outlier_config.py, L47–L53](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/generate_outlier_config.py#L47-L53) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
        q1 = np.quantile(weights_np, 0.25)
        q3 = np.quantile(weights_np, 0.75)
        minimum = q1 - threshold_range * (q3 - q1)
        maximum = q3 + threshold_range * (q3 - q1)
        minimum, maximum = -max(abs(minimum), abs(maximum)), max(
            abs(minimum), abs(maximum)
        )
```

[The counts](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/generate_outlier_config.py#L54-L78) use strict inequalities, accumulate across modules and layers, then round the global percentage to two decimals for the filename. The JSON contains a separate positive cutoff for each projection in each layer. The percentage describes an observed outcome of choosing the multiplier. It is not a fixed quota.

**Recipe difference.** [The sparse example](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md#L64-L71) calls for a file labelled **0.45% outliers** plus a separate **0.05% sensitive** request. That differs from the main text's **0.4% plus 0.05%**. Overlap, rounding and ties all affect the final stored count.

## 3. Remove sensitive entries first, then magnitude outliers

**Main body.** [§4.2, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) gives the most sensitive entries a second role. They can bypass clustering completely, leaving the centroids free to represent the remaining distribution.

**Released code.** [The driver reads the thresholds](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L65-L78) and [calls the extractor](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L147-L157) before constructing any clustering tasks. [The dispatcher](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/outliers.py#L89-L111) first processes sensitivities per matrix.

[squeezellm/outliers.py, L14–L23](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/outliers.py#L14-L23) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
    def _body(gweight, weight):
        num_outliers = int(gweight.numel() * sensitivity / 100)
        thres = gweight.reshape(-1).topk(k=num_outliers).values[-1]

        t = gweight > thres

        outlier_weight = weight * t
        weight = weight * ~t
        # print((weight == 0).sum().item() / weight.numel())
        return weight.to(weight.dtype), outlier_weight, t.sum().item(), t.numel()
```

The threshold is the $k$th largest entry in that matrix, with $k=\lfloor n\,\mathrm{sensitivity}/100\rfloor$. The strict comparison keeps $k-1$ if all scores differ and possibly fewer with ties. If $k=0$, indexing the last element of the empty selection has no fallback. [The updated model dictionary](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/outliers.py#L25-L37) now contains zeros where the sensitive values were removed.

[squeezellm/outliers.py, L52–L60](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/outliers.py#L52-L60) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
    def _body(weight, thres):
        t = torch.logical_or(
            weight >= thres,
            weight <= -thres,
        )

        outlier_weight = weight * t
        weight = weight * ~t
        return weight.to(weight.dtype), outlier_weight, t.sum().item(), t.numel()
```

[The magnitude pass](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/outliers.py#L62-L75) adds the newly selected weights to the same sparse component. At a positive cutoff an already extracted entry is zero and cannot be counted twice. This pass includes equality at the cutoff, in contrast to the strict count used in the filename and the strict outside-range condition in the paper.

**Boundary case.** A positive `--sensitivity` alone activates outlier mode, but the caller indexes `outlier_config[l]` even when the configuration is null. The two-argument recipe avoids that failure. The helper's support for a missing magnitude threshold does not establish that the CLI can run a sensitivity-only fit.

## 4. Fit the dense lookup table one output row at a time

**Main body.** [Eq. (6), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=5) weights scalar squared errors by sensitivity. [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) assigns each output channel its own table. For fixed assignments, each nonempty cluster's centroid is the weighted mean of its members. The bit width limits the number of centers and leaves their spacing free.

**Released code.** [The task constructor](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L162-L168) converts both arrays to floating point and sets the cluster count to $2^b$. The four-bit example fits 16 centers for each output row. Its entries become one-dimensional training samples.

[quantization/nuq.py, L169–L176](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L169-L176) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
            for i in range(module_weight.shape[0]):
                weights_np_temp = _weights_np[i, :]
                weights_np = weights_np_temp.reshape(-1, 1)
                weight_mask = weights_np_temp != 0
                sample_weight = g[i, :] * weight_mask
                if np.sum(sample_weight) == 0:
                    sample_weight = np.ones_like(sample_weight)
                kmeans_tasks.append((weights_np, sample_weight, n_cluster))
```

[quantization/nuq.py, L50–L58](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L50-L58) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
def kmeans_fit(row_data):
    weights_np, sample_weight, n_cluster = row_data
    kmeans = KMeans(
        n_clusters=n_cluster,
        random_state=0,
        n_init="auto",
        max_iter=50,
    ).fit(weights_np, sample_weight=sample_weight)
    return kmeans.cluster_centers_.reshape(-1), np.cast["byte"](kmeans.labels_)
```

[The worker pool and writer](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py#L179-L202) restore the original module and row order. Each row receives a single pair of centers and byte labels in `lut/l{i}.pkl`. The extracted tensors go to separate sparse files in `outliers/`.

**Comparison.** The mask removes all zero weights from the weighted objective, including genuine zeros in the original model. The zero placeholders still receive labels. If every sample weight sums to zero, the fallback gives all entries unit weight, including the placeholders. The fit is a seeded, iteration-limited K-means computation. Eq. (6) states the objective without guaranteeing that any one initialization finds its global minimum.


## 5. Correct the dense representation of zero before packing

**Main body.** [Figure 4, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=5) places zeros in $D$ at the positions kept in $S$. [§4.2, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) adds the two matrix products. A nonuniform lookup table need not contain an exact zero, so a zero input to clustering can still contribute to the reconstructed dense product.

**Released code.** [The packer](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L17-L55) reads both files and maps the ordered sparse tensors back to the seven named linears. [It replaces these modules](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L68-L96) with `QuantLinearLUT` objects and calls `pack2` using the original module, row tables and sparse tensor. [The nearest-center helper](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L8-L24) minimizes absolute distance.

[squeezellm/quant.py, L111–L123](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L111-L123) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
        num_channels = len(lut)
        for channel in range(num_channels):
            centroid, indices = lut[channel][0]  # last 0 is for group 0
            intweight[channel] = torch.from_numpy(indices)
            self.lookup_table[channel] = torch.from_numpy(centroid)

            if include_sparse:
                zero_mapping = round_to_nearest_pole_sim(torch.zeros(1), centroid)
                nonzero_vals = torch.nonzero(outliers[channel])

                outliers_channel = outliers[channel]
                outliers_channel[nonzero_vals] -= zero_mapping
                outliers[channel] = outliers_channel
```

Suppose a selected coefficient was $w$ and the nearest center to zero in its row is $c_0$. Its dense label reconstructs $c_0$. The sparse payload stores $w-c_0$, so the sum recovers $w$ when the label and the correction use the same nearest center. Adding an unadjusted copy of $w$ would leave an error of $c_0$.

[squeezellm/quant.py, L125–L131](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L125-L131) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
        if include_sparse:
            outliers = outliers.to_sparse(layout=torch.sparse_csr)

            # save sparse matrix (already in CSR)
            self.register_buffer("rows", outliers.crow_indices().to(torch.int32))
            self.register_buffer("cols", outliers.col_indices().to(torch.int32))
            self.register_buffer("vals", outliers.values().to(torch.float32))
```

[The module buffers](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L42-L71) use an FP32 table, int32 packed weights, int32 CSR offsets and indices, and FP32 correction values. This differs from the FP16 storage description in §4.3. [The optional balanced metadata](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L134-L169) starts from the requested ten nonzeros per thread, rounds the thread count up to a multiple of 128, recomputes the work per thread and stores starting row indices.

## 6. Pack the indices and save the information needed for reload

**Main body.** [§4.3, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) uses three- or four-bit indices into channel-specific tables. Only those indices receive the nominal bit width.

**Released code.** [The packer transposes the labels](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L171-L178) so consecutive input coordinates for one output channel can share a machine word. At four bits, eight coordinates fill a 32-bit word.

[squeezellm/quant.py, L179–L184](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L179-L184) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
        while row < qweight.shape[0]:
            if self.bits in [2, 4, 8]:
                for j in range(i, i + (32 // self.bits)):
                    qweight[row] |= intweight[j] << (self.bits * (j - i))
                i += 32 // self.bits
                row += 1
```

[The three-bit branch](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L185-L208) instead splits the eleventh and twenty-second codes across word boundaries, fitting 32 indices into three words. The allocation formula assumes the input width is divisible by 32. Both branches end with a signed int32 buffer carrying the packed bit patterns.

[quantization/pack.py, L173–L181](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L173-L181) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
    model_dict = model.state_dict()

    if args.include_sparse:
        # need to merge in sparse dict
        for k, v in numvals.items():
            model_dict["sparse_threshold." + k] = v

    # save model
    torch.save(model_dict, args.save)
```

Despite the key prefix `sparse_threshold`, [the saved scalar for each matrix](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L86-L96) is the length of its CSR values array. [The small JSON file](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L184-L190) records the bit width. Neither field describes the original interquartile range multiplier.

## 7. Resolve the branch the inference loader actually selects

**Main body.** [§4.3, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/kim24f/kim24f.pdf#page=6) describes a balanced sparse kernel with ten nonzeros per thread, one call handling the two products and FP16 arithmetic after table lookup.

**Released code.** [The inference instructions](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/README.md#L141-L163) demonstrate three-bit checkpoints and require `--include_sparse` for sparse models. A four-bit checkpoint needs `--wbits 4` in [the loader's own arguments](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/llama.py#L268-L276). [The driver](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/llama.py#L296-L323) defaults `--num_dense_channels` to ten and passes that value as `topX`. [The loader](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/llama.py#L136-L169) uses the sparse lengths to allocate buffers, exempts the vocabulary head, then loads the state dictionary non-strictly.

[llama.py, L172–L182](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/llama.py#L172-L182) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
    for name in ["lm_head"]:
        if name in layers:
            del layers[name]
    make_quant_lut(
        model, layers, wbits, include_sparse=include_sparse, numvals=num_vals, topX=topX
    )
    del layers

    print("Loading model ...")
    state_dict = torch.load(checkpoint)
    model.load_state_dict(state_dict, strict=False)
```

**Two different meanings of ten.** [The module factory](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L386-L421) defaults `balanced` to false. The loader supplies `topX` but never forwards a balanced flag. Ten dense channels selects a hybrid kernel, distinct from ten sparse nonzeros per thread. [The extra dense rows and row indices](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L74-L81) start at zero. The [custom packer call](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/pack.py#L68-L78) leaves `topX` at zero when authoring its checkpoint. On this round trip those extra buffers have no saved data, while saved `startrows` are unused by the unbalanced loader.

[squeezellm/quant.py, L266–L273](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L266-L273) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```python
            elif self.bits == 4:
                x = x.float()
                if self.include_sparse and self.topX > 0:
                    quant_cuda.vecquant4matmul_spmv_hybrid_nuq_perchannel(
                        self.rows,
                        self.cols,
                        self.vals,
                        x,
```

For one activation vector [the hybrid branch comes first](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L266-L311). [Multiple vectors](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L350-L383) use a batched variant. Setting the dense-channel count to zero with this loader selects the ordinary sparse path. [The installed extension](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/setup_cuda.py#L5-L9) exports [ordinary and hybrid kernels](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda.cpp#L257-L269). Its binding list lacks the balanced symbols named by [the separate Python branch](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L281-L294).

## 8. Follow a single token into the CUDA computation

[The benchmark loop](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/llama.py#L223-L236) passes one token at a time. [The C++ hybrid binding](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda.cpp#L210-L224) reaches [a CUDA launcher](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda_kernel.cu#L523-L575) with three separate launches contributing to one output. The first handles the packed dense labels, the second handles CSR corrections and the third handles selected dense rows.

[The four-bit kernel](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda_kernel.cu#L831-L863) loads each output channel's 16 float values into shared memory. It decodes fields at offsets 0 through 28 and multiplies them by consecutive entries of the activation vector.

[squeezellm/quant_cuda_kernel.cu, L864–L869](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda_kernel.cu#L864-L869) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```cuda
    tmp = as_unsigned(mat[i]);

    res += deq2[(tmp >>  0) & 0xf][off] * blockvec[k + 0];
    res += deq2[(tmp >>  4) & 0xf][off] * blockvec[k + 1];
    res += deq2[(tmp >>  8) & 0xf][off] * blockvec[k + 2];
    res += deq2[(tmp >>  12) & 0xf][off] * blockvec[k + 3];
```

[The remaining fields and atomic add](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda_kernel.cu#L870-L879) complete the dense contribution. The sparse kernel assigns a row to each thread, follows that row's CSR interval and adds into the same output.

[squeezellm/quant_cuda_kernel.cu, L1049–L1057](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda_kernel.cu#L1049-L1057) · commit `a5fd71f353bf569feb7b55737c1c1493e78e8f31`

```cuda
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int start_elem = rows[row];
        int end_elem = rows[row+1];
        for (int i = start_elem; i < end_elem; i++) {
            dot += mat[i] * vec[cols[i]];
        }
        atomicAdd(&mul[row], dot);
```

[The additional dense-row kernel](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant_cuda_kernel.cu#L1111-L1122) addresses outputs by the provided row indices. The Python module [casts the result back](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/quant.py#L306-L312) to the incoming dtype. The released route therefore demonstrates on-demand dequantization and additive sparse correction, with FP32 operands and accumulators and row-based sparse work. The paper's balanced FP16 execution cannot be inferred from the packing flags.

**Evidence boundary.** The source comparison covers checkpoint ingestion, fitting, packing, reconstruction and CUDA dispatch. The separate gradient producer, downloaded checkpoints, runtime behavior and measured latency remain unverified.
