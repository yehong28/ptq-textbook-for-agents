# Ex Uno Pluria | How does stochastic rounding turn one checkpoint into an ensemble?

**Giung Nam and Juho Lee.** *Ex Uno Pluria: Insights on Ensembling in Low Precision Number Systems*, NeurIPS 2024. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf) · [Pinned source tree](https://github.com/cs-giung/lpe-bsr/tree/c356ff929f8b111fb1ea21b3a4570279cd4cb431). The local checkout is `ptq/codebases/git-clones/cs-giung/lpe-bsr/HEAD`.

[Fig. 1, p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=2) starts from a single pretrained model. A low-precision grid admits many different models near that point. Low Precision Ensembling with Bernoulli Stochastic Rounding (LPE-BSR) draws one nearby weight vector per member, evaluates each on the same inputs, and averages their categorical probabilities. In [§4, Eqs. (4)–(5), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=4), the distribution over weights is specified by the rounding rule. Its probabilities come directly from the pretrained weights and the grid. The Monte Carlo notation does not entail a learned Bayesian posterior.

## 1. Choose the center of the distribution

The README describes a minimal zero-shot CLIP release ([README.md, L3–L7](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/README.md#L3-L7)). Its example selects the large OpenAI vision transformer.

[README.md, L7–L7](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/README.md#L7-L7)

```bash
>>> python scripts/eval_lpe_bsr.py --model_name openai/clip-vit-large-patch14
```

The default dataset is ImageNet 2012 with validation batches of 64. No checkpoint override is supplied ([scripts/eval_lpe_bsr.py, L37–L50](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L37-L50), [scripts/eval_lpe_bsr.py, L66–L73](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L66-L73)). The following settings match the five-bit convention of [§3, Eq. (1), p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=3) and the 20-member setup in [§4.5, pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=9). The ten draws in [§4.1, p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=4) belong to a different motivating example.

[scripts/eval_lpe_bsr.py, L52–L57](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L52-L57)

```python
    parser.add_argument(
        '--quantization', default='Q5_0', type=str,
        help='apply fake quantization if specified (default: Q5_0)')
    parser.add_argument(
        '--num_samples', default=20, type=int,
        help='the number of samples for ensembling (default: 20)')
```

The loader accepts two named CLIP models. Their vision stacks have 24 and 48 layers with projected widths of 768 and 1,280 respectively ([src/models/clip_vision/default.py, L13–L34](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L13-L34)). It loads FP32 PyTorch weights, converts the vision parameters into a JAX tree on CPU and separately loads the classifier ([src/models/clip_vision/default.py, L37–L45](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L37-L45), [src/models/clip_vision/default.py, L53–L79](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L53-L79)).

[scripts/eval_lpe_bsr.py, L85–L91](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L85-L91)

```python
    if args.model_name in (
            'openai/clip-vit-large-patch14',
            'laion/CLIP-ViT-bigG-14-laion2B-39B-b160k',
        ):
        config = load_jx_config(args.model_name)
        params = load_jx_params(args.model_name)
        head = jnp.load(f'./scripts/{args.model_name}.npy')
```

The two versioned NumPy files have FP32 headers with shapes `[768,1000]` and `[1280,1000]`. This agrees with the image projection dimensions and 1,000 output classes. The headers were inspected directly in `scripts/openai/clip-vit-large-patch14.npy` and `scripts/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k.npy`, and both files match the pinned Git objects. The evaluator uses these fixed classifiers throughout. It does not recompute text embeddings for every draw. **Appendix context.** [Appendix A, p. 15](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=15) describes the source of the zero-shot heads, and [Appendix E, p. 18](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=18) specifies that the head remains fixed.

[§4.2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=5) also permits a fine-tuned center. Supplying `--model_ckpt` replaces the parameter tree by a saved `position_mean.pickle` if present or a checkpoint's `.position` otherwise ([scripts/eval_lpe_bsr.py, L93–L103](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L93-L103)). The separate SWAG-centered LPE script averages eleven saved positions from steps 80,000 through 100,000 inclusive, then applies the same Bernoulli operation ([scripts/eval_lpe_bsr_swag.py, L93–L98](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr_swag.py#L93-L98), [scripts/eval_lpe_bsr_swag.py, L165–L186](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr_swag.py#L165-L186)). Neither branch is needed for the README command. The CLIP model whitelist also limits this comparison. The LLaMA case discussed in [§4.5, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=8) has no entry in that loader.

## 2. Draw each model from the same original tree

Equation (5) factors the rounding distribution across weight coordinates. The release allocates a fresh subkey per tree leaf for each member.

[scripts/eval_lpe_bsr.py, L167–L174](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L167-L174)

```python
    for sample_idx in range(args.num_samples):

        SKIP_PATTERNS = ('embeddings', 'projection')

        tree = jax.tree_util.tree_structure(params)
        keys = jax.random.PRNGKey(sample_idx)
        keys = jax.tree_util.tree_unflatten(
            tree, jax.random.split(keys, tree.num_leaves))
```

The shared argument parser accepts `--seed` and generates a value when omitted ([scripts/default.py, L41–L53](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/default.py#L41-L53)). Here the root key is constructed from `sample_idx` alone. Changing that CLI seed does not change the rounding keys in this loop. Holding the tree structure, software and grid fixed, a longer run begins with the same sequence of member keys. Restructuring the tree can alter the split because it includes leaves subsequently skipped.

[scripts/eval_lpe_bsr.py, L176–L183](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L176-L183)

```python
        if args.quantization in [f'Q{e}_0' for e in range(3, 9)]:
            BITS = int(args.quantization[1])
            def _quantizer(path, param, key):
                if param.ndim < 2:
                    return param
                if any(isinstance(e1, jax.tree_util.DictKey) and any(
                        e2 in e1.key for e2 in SKIP_PATTERNS) for e1 in path):
                    return param
```

The path filter narrows the paper's generic product over parameters. Biases and layer-normalization vectors have fewer than two dimensions. The embeddings subtree and the final visual `projection` also bypass rounding, even where the tensors have two dimensions ([src/models/clip_vision/default.py, L69–L83](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L69-L83), [src/models/clip_vision/default.py, L144–L156](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L144-L156)). The attention names `q_proj`, `k_proj`, `v_proj` and `o_proj` and the MLP names `u_proj` and `d_proj` contain no `projection` substring ([src/models/clip_vision/default.py, L99–L143](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L99-L143)). Thus six matrices per transformer block are sampled. The remaining coordinates and external head are constant across members.

[scripts/eval_lpe_bsr.py, L184–L188](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L184-L188)

```python
                qaram = BernoulliSymmetricQuantizedArray.quantize(
                    key, param, bits=BITS,
                    contraction_axis=0, group_size=1)
                return qaram.materialize()
            qarams = jax.tree_util.tree_map_with_path(_quantizer, params, keys)
```

The tree map takes `params` each time. Quantization errors from one member do not become the next member's starting point. The sampler accepts `Q3_0` through `Q8_0`. The `none` branch simply reuses the same parameters. Other names raise an error ([scripts/eval_lpe_bsr.py, L176–L195](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L176-L195)). A separate nearest-rounding helper exists ([src/quantization/core.py, L49–L61](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L49-L61)), but the evaluator imports the Bernoulli class ([scripts/eval_lpe_bsr.py, L20–L26](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L20-L26)).

## 3. Determine which coordinates share a step

[§3, Eq. (1), p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=3) defines a symmetric grid with integer endpoints `±(2^(B−1) − 1)`. The critical orientation is established when the PyTorch linear matrices are transposed into `[input, output]` order.

[src/models/clip_vision/default.py, L99–L106](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/default.py#L99-L106)

```python
                'mlp': {
                    'u_proj': {
                        'weight': pt2jx(hf_params[
                            f'vision_model.encoder.layers.{i}.'
                            f'mlp.fc1.weight'].T),
                        'bias': pt2jx(hf_params[
                            f'vision_model.encoder.layers.{i}.'
                            f'mlp.fc1.bias'])},
```

At the quantizer call the contraction axis is zero and the group size is one. The implementation moves the input dimension to the end and reshapes the transposed matrix into `[output, 1, input]`.

[src/quantization/core.py, L129–L137](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L129-L137)

```python
        arr = arr.transpose(*chain(
            range(contraction_axis),
            range(contraction_axis + 1, len(arr.shape)),
            [contraction_axis]))
        arr = arr.reshape(-1, group_size, arr.shape[-1])

        max_q = 2 ** (bits - 1) - 1
        max_x = jnp.max(jnp.abs(arr), axis=(1, 2))
        scale_factor = (max_x / max_q).astype(dtype)
```

The maximum over axes 1 and 2 therefore gives one step `Δⱼ = maxᵢ |Wᵢⱼ| / 15` per output channel at five bits. For the large model's up projection, a `[1024,4096]` weight receives 4,096 scales, each shared by 1,024 inputs. A group size of one here counts output channels sharing a scale. It does not mean an independent grid for each scalar.

The scales depend solely on the original weights. Even though the evaluator recomputes them inside each sample, they are identical for the same input matrix. No image statistics or labels are used to set them. A wholly zero column produces a zero scale. The subsequent division has no explicit guard, so the normalized-coordinate interpretation below assumes a positive scale.

## 4. Interpret Bernoulli probabilities in units of one grid step

[§3, Eq. (2), p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=3) writes probabilities as distances to neighboring grid points. For a general spacing `Δ` the two raw distances sum to `Δ`. To obtain probabilities they must be expressed in grid units. The executable calculation makes that normalization explicit.

[src/quantization/core.py, L139–L142](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L139-L142)

```python
        q_value = arr / scale_factor[:, None, None]
        q_value = jnp.floor(q_value) + jax.random.bernoulli(
            rng_key, p=(q_value - jnp.floor(q_value)), shape=q_value.shape)
        q_value = jnp.clip(q_value, -max_q, max_q).astype(itype)
```

For `u = w/Δ`, let `a = floor(u)` and `f = u − a`. The draw gives integer `a+1` with probability `f` and `a` with probability `1−f`. For example, `u = −2.25` gives `a = −3` and `f = 0.75`. The code therefore chooses `−2` three quarters of the time and `−3` one quarter. An exact grid point has zero chance of incrementing. The Bernoulli tensor has the shape of the entire transformed matrix, so sharing the scale does not force the same rounding direction on all its entries.

In exact arithmetic for an in-range scalar, `E[ŵ] = Δ(a+f) = w`, while `Var(ŵ) = Δ² f(1−f)`. This explains how changing the grid can induce diversity even though the mean weight is unchanged. The fractional part also changes with the grid. A larger step alone does not guarantee more variance at every coordinate. The nonlinear classifier further means that an unbiased weight does not imply an unchanged mean prediction.

## 5. Materialize each member before inference

The five-bit setting allows 31 signed levels from −15 to 15. The sampler keeps the temporary integer values in `int8` and carries the original shape, scale vector and dtype ([src/quantization/core.py, L108–L127](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L108-L127)).

[src/quantization/core.py, L145–L148](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L145-L148)

```python
        return SymmetricQuantizedArray(
            q_value=q_value, scale_factor=scale_factor,
            contraction_axis=contraction_axis, group_size=group_size,
            bits=bits, shape=shape, dtype=dtype, itype=itype)
```

The evaluator immediately calls `materialize()`, which rescales and restores the original axis order ([scripts/eval_lpe_bsr.py, L184–L188](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L184-L188), [src/quantization/core.py, L78–L88](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L78-L88)).

[src/quantization/core.py, L73–L77](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/quantization/core.py#L73-L77)

```python
        arr = q_value * scale_factor[:, None, None]
        arr = arr.reshape(
            shape[:contraction_axis]
            + shape[contraction_axis+1:]
            + (shape[contraction_axis],))
```

The resulting floating-point arrays are sharded on their final dimension and passed to validation ([scripts/eval_lpe_bsr.py, L197–L199](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L197-L199)). This implements the fake quantization described in [§6, p. 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=10). The bit count per representable code describes the model family. This route neither packs five-bit codes into a persistent artifact nor executes five-bit matrix products.

The order of inputs matters because predictions are accumulated by array position. The validation pipeline center-crops to 224 pixels, disables file shuffling, batches with the remainder retained, then repeats the batched dataset ([scripts/input_pipeline.py, L144–L172](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/input_pipeline.py#L144-L172)).

[scripts/input_pipeline.py, L174–L177](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/input_pipeline.py#L174-L177)

```python
    data = data.map(decode_example, num_parallel_calls=tf.data.AUTOTUNE)
    data = data.batch(batch_size, drop_remainder=False)
    data = data.repeat()
    data = data.prefetch(tf.data.AUTOTUNE)
```

The loader zero-pads the short final batch. For each member, the evaluator consumes exactly `ceil(dataset_size/batch_size)` batches, copies logits and labels to CPU and trims the padding ([scripts/input_pipeline.py, L78–L94](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/input_pipeline.py#L78-L94), [scripts/input_pipeline.py, L179–L186](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/input_pipeline.py#L179-L186), [scripts/eval_lpe_bsr.py, L150–L163](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L150-L163)). Sampling happens outside that complete pass. The same member evaluates every image before the next draw.

[scripts/eval_lpe_bsr.py, L114–L118](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L114-L118)

```python
        input_pixels = (images / 255.0 - IMAGE_MEAN) / IMAGE_STD
        inputs = CLIPVisionInputs(input_pixels=input_pixels)
        output = _forward_fn(params, inputs, config).proj_hidden_states
        output = output / jnp.linalg.norm(output, axis=-1, keepdims=True)
        return output @ head
```

The encoder uses the original patch, class and position embeddings ([src/models/clip_vision/modeling.py, L59–L75](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/modeling.py#L59-L75)). Each block normalizes inputs, applies the sampled attention projections and adds the residual, then repeats the normalization and residual pattern around its sampled MLP ([src/models/clip_vision/modeling.py, L102–L152](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/modeling.py#L102-L152), [src/models/clip_vision/normalization.py, L40–L46](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/normalization.py#L40-L46)). The model reshapes the sampled weights into heads and computes ordinary scaled softmax attention ([src/models/clip_vision/attention.py, L56–L73](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/attention.py#L56-L73)). The large model uses QuickGELU between its two MLP products ([src/models/clip_vision/mlp.py, L44–L55](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/mlp.py#L44-L55)). The final class token passes through the preserved normalization and visual projection ([src/models/clip_vision/modeling.py, L157–L171](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/models/clip_vision/modeling.py#L157-L171)). L2 normalization and multiplication by the separate head produce a logit vector per image.

## 6. Read the two ensemble outputs separately

[§3, Eqs. (3)–(4), pp. 3–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=3) requires the arithmetic mean of class probabilities. The evaluator initializes a probability accumulator from the first softmax and a separate logit accumulator from the first raw output ([scripts/eval_lpe_bsr.py, L209–L212](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L209-L212)). For each subsequent sample with zero-based index `s`, it reconstructs the previous sum from `s` times the mean, adds the new prediction and divides by `s+1`.

[scripts/eval_lpe_bsr.py, L213–L218](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L213-L218)

```python
                all_ens_probs = all_ens_probs * sample_idx
                all_ens_probs = all_ens_probs + jax.nn.softmax(logits)
                all_ens_probs = all_ens_probs / (sample_idx + 1)
                all_ens_logit = all_ens_logit * sample_idx
                all_ens_logit = all_ens_logit + logits
                all_ens_logit = all_ens_logit / (sample_idx + 1)
```

The `ens/` fields use `meanₛ softmax(zₛ)`. The `ens_logit/` fields use `softmax(meanₛ zₛ)`. These quantities generally differ. A softmax of mean logits gives a normalized geometric mean of the class probabilities. [§4.3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=6) reserves logit averaging for diversity analysis and specifies probability averaging for the main predictive distribution.

[scripts/eval_lpe_bsr.py, L227–L234](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L227-L234)

```python
                'ens/acc': accuracy(
                    all_ens_probs, labels),
                'ens/nll': categorical_negative_log_likelihood(
                    all_ens_probs, labels),
                'ens/ece': expected_calibration_error(
                    all_ens_probs, labels),
                'ens_logit/acc': accuracy(
                    jax.nn.softmax(all_ens_logit), labels),
```

The `ind/` fields describe the most recently sampled member. The evaluator computes accuracy, categorical negative log-likelihood and a fifteen-bin expected calibration error for each of the three outputs ([scripts/eval_lpe_bsr.py, L123–L148](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L123-L148), [scripts/eval_lpe_bsr.py, L220–L241](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L220-L241)). It does not directly report the paper's ambiguity decomposition. Optional `--save` writes each member's validation logits and one label vector to pickle files ([scripts/eval_lpe_bsr.py, L201–L207](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/scripts/eval_lpe_bsr.py#L201-L207), [src/tree_util.py, L32–L45](https://github.com/cs-giung/lpe-bsr/blob/c356ff929f8b111fb1ea21b3a4570279cd4cb431/src/tree_util.py#L32-L45)). These permit prediction aggregation afterward. They contain no sampled weight codes or quantized model loader. This comparison verifies the source paths and static classifier headers only. The checkpoints, data pipeline and predictions were not executed.
