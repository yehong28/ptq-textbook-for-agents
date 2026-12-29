# LQER | How the calibration batch changes the low-rank correction

**Cheng Zhang, Jianyi Cheng, George A. Constantinides and Yiren Zhao.** *LQER: Low-Rank Quantization Error Reconstruction for LLMs*, ICML 2024. [Proceedings](https://proceedings.mlr.press/v235/zhang24j.html) · [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf)

The goal is to approximate a pretrained linear layer $XW$ with one large, low-precision matrix product and two small, higher-precision products. LQER fits the small matrices to the part of $W$ lost during quantization. The activation-aware variant, L²QER, first uses calibration tokens to decide which input channels deserve the most accurate reconstruction. Its correction remains separate from the base weight through inference.

**Execution path.** The [released LLaMA-7B example](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/README.md#L55-L82) selects W4A8 L²QER with MXINT emulation. The [source tree](https://github.com/ChengZhang-98/lqer/tree/88b6960c696a9dd1d52a28bc40ab868be883e597) is `ChengZhang-98/lqer` at commit `88b6960c696a9dd1d52a28bc40ab868be883e597`. The local snapshot is `ptq/codebases/collection/ChengZhang-98/lqer/88b6960c696a9dd1d52a28bc40ab868be883e597`. All source excerpts below are literal spans from that revision.

**Notation.** With tokens in rows, $X$ has shape $t\times m$ and the paper's $W$ has shape $m\times n$. The PyTorch weight $P=W^\top$ has shape $n\times m$. The factors $A$ and $B$ have shapes $m\times k$ and $k\times n$. The only weight that changes orientation between the paper and the implementation is the dense base weight. The distinction matters when interpreting a 16-element block.

## 1. Resolve the actual rank, precision and branch

**Main body.** [§3.1, Eqs. (7)–(9), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=5) starts from the residual $E_q=W-W_q$ and truncates its singular value decomposition. [§3.2, Eqs. (10)–(12), and §4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) introduce the scaled decomposition and select $k=32$ for W4A8. The input to the fit is a pretrained checkpoint, its tokenizer and calibration text. There is no gradient update.

**Released code.**

[README.md, L80–L81](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/README.md#L80-L81) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```bash
cd experiments/pipeline
./sweep_lqer_act.sh ../configs/template/llama-7b.toml my-llama-7b-tag
```

[experiments/pipeline/sweep_lqer_act.sh, L84–L88](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L84-L88) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```bash
declare -a rank_options=(32)
declare -a w_precisions=(4)
declare -a x_precisions=(8)
declare -a w_block_size_options=("1,16")
declare -a x_block_size_options=("1,16")
```

The sweep passes each combination to `run_pipeline`. There is one combination. The [argument assignment and sample count](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L20-L32) and the following flags determine the values that reach Python.

[experiments/pipeline/sweep_lqer_act.sh, L46–L55](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L46-L55) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```bash
        --profile:num_samples=$num_profile_samples \
        --approximate:name="lqer-act" \
        --approximate:approximator:default:rank=$rank \
        --approximate:approximator:default:W_quantizer:width=$w_precision \
        --approximate:approximator:default:W_quantizer:block_size=:ast:[$w_block_size] \
        --approximate:approximator:default:A_quantizer:width=$x_precision \
        --approximate:approximator:default:A_quantizer:block_size=:ast:[$x_block_size] \
        --approximate:approximator:default:B_quantizer:width=$x_precision \
        --approximate:approximator:default:B_quantizer:block_size=:ast:[$x_block_size] \
        --l_config:linear:rank=$rank \
```

[The remaining flags](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L56-L74) set the inference quantizers, enable all four stages and disable W&B. The [template](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L8-L22) supplies `huggyllama/llama-7b` and `disable_lqer=false`. The [entry point](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/pipeline.py#L4-L11) calls `run_pipeline()`. Its parser [loads the TOML first](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/utils.py#L244-L264), then [casts each override to the existing type or parses the `:ast:` literal](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/utils.py#L159-L182). The resulting lists are real block shapes.

| Quantity | LLaMA-7B template | Active sweep |
|---|---|---|
| Profile samples | 64 | 32 |
| Sequences per batch | 2 | 2 |
| Fitted rank / loaded rank | 128 / 32 | 32 / 32 |
| Weight / activation / factor widths, including sign | 4 / 8 / 8 | 4 / 8 / 8 |
| Block shapes of stored $P$, $A$, $B$ | $1\times16$, $16\times1$, $16\times1$ | $1\times16$ for all three |
| Shared exponent widths of $P$, $A$, $B$ | 8 bits each | 8 bits each |

[experiments/configs/template/llama-7b.toml, L30–L37](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L30-L37) · [experiments/configs/template/llama-7b.toml, L40–L97](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L40-L97) · [experiments/pipeline/sweep_lqer_act.sh, L90–L95](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L90-L95)

**Comparison.** The sweep aligns the two ranks. Invoking the template alone leaves incompatible factor shapes. The [pipeline](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L348-L401) profiles the floating-point model, fits the correction, then builds evaluation models. Each enabled stage updates configuration paths for the next one. The [class selector](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/__init__.py#L9-L14) maps `lqer-act` to `ModelApproximatorLqerAct`. The separate [plain LQER implementation](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_svd.py#L36-L47) performs Eq. (8) directly on $E_q$. Only the scaled implementation runs in this example.

## 2. Build the calibration inputs

**Main body.** [§3.2, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) motivates statistics from pretraining data. [§4.1, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=7) specifies the substitute when those data are unavailable. It uses 32 sequences of 2,048 tokens drawn from SlimPajama with Wikipedia excluded.

**Released code.** The profiler loads the tokenizer and an eager-attention model in FP32 by default. It ties weights when supported, dispatches the model according to the profile device map and attaches input hooks to all `torch.nn.Linear` modules. The hooks therefore observe the original model before any projection is replaced. Each hook is named after its module with a `.scale` suffix.

[src/lqer/runners.py, L63–L82](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L63-L82) · [src/lqer/statistic_profiler/scale.py, L54–L69](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/statistic_profiler/scale.py#L54-L69)

The [dataset selector](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/datasets/__init__.py#L46-L75) takes the first 4,096 raw records of each split before preprocessing. These are candidates for tokenization, distinct from the 32 sequences forwarded. The [SlimPajama loader](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/datasets/slim_pajama.py#L4-L32) opens `DKYoon/SlimPajama-6B`, uses EOS for an absent or unknown pad token and joins the texts in each map batch with two newlines. The next map concatenates the token lists and slices them into windows.

[src/lqer/datasets/slim_pajama.py, L38–L49](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/datasets/slim_pajama.py#L38-L49) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= max_length:
            total_length = (total_length // max_length) * max_length
        # Split by chunks of block_size.
        result = {
            k: [t[i : i + max_length] for i in range(0, total_length, max_length)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
```

For a group long enough to yield at least one full window the tail is discarded. A shorter group retains its short window. The [loader](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L84-L108) iterates the train split without shuffling, with the causal-language-model collator and batch size two. The [forward loop](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/evaluate/evaluate_lm.py#L31-L65) sets evaluation mode, computes `num_samples // eval_dataloader.batch_size`, checks that sequence length stays constant and calls `model(**batch)` under `torch.no_grad()`. The first length probe uses a separate iterator and does not itself forward a batch.

**Comparison.** With full windows the recipe consumes 16 batches, or 65,536 token positions. The local preprocessing contains no Wikipedia filter. Whether the selected upstream records already exclude Wikipedia cannot be established from this code.

## 3. Reduce activations over tokens and sequences

**Main body.** [§3.2, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) assigns channel $j$ the largest per-sample mean absolute activation. Writing $a_{ij}=t^{-1}\sum_u|X_{iuj}|$, the statistic before normalization is $\max_i a_{ij}$.

**Released code.**

[src/lqer/statistic_profiler/scale.py, L32–L40](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/statistic_profiler/scale.py#L32-L40) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
            x = input[0].float()
            scale = self.scales[name].to(x.device)
            # x.shape = [batch_size, seq_len, in_features]
            # x_abs.shape = [in_features]
            x_abs = x.abs().view(-1, x.shape[-1]).mean(0)
            # scale.shape = [in_features]
            scale = torch.maximum(scale, x_abs)
            self.scales[name] = scale
            self.is_profiled[name] = True
```

The hook flattens both batch and token dimensions before the mean. Its accumulator starts at zero and updates once per forward call. For equal-length sequences and a batch size of two the result is

$$
r_j = \max_{b=1,\ldots,16}\frac{a_{2b-1,j}+a_{2b,j}}{2}.
$$

**Comparison.** Each pair average is bounded by its larger member. An isolated large mean is diluted by its partner. For one channel with four sequence means $10,0,8,0$, the manuscript gives 10, the paired loop gives 5 and regrouping the same examples as $10,8,0,0$ gives 9. This arithmetic shows why the pairing matters even if all token IDs are unchanged. Batch size one would reproduce the manuscript's reduction for fixed, unpadded sequences. The hook does not inspect a padding mask.

## 4. Normalize the scale and pass it to the solver

**Main body.** [§3.2, Eqs. (10)–(11), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) requires an invertible diagonal matrix $S$. The paper assumes each input channel is active somewhere.

**Appendix detail.** [Appendix A, Eqs. (13)–(14), p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=12) spells out the sample reduction and divides each maximum by the geometric mean of the smallest and largest channel maxima.

**Released code.**

[src/lqer/statistic_profiler/scale.py, L44–L51](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/statistic_profiler/scale.py#L44-L51) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    def get_scale_dict(self) -> dict[str, torch.Tensor]:
        assert self.is_all_profiled(), "Not all scales are profiled."
        for name, scale in self.scales.items():
            scale = scale.clamp(min=SCALE_CLAMP_MIN)
            scale = scale / torch.sqrt(scale.min() * scale.max())
            self.scales[name] = scale

        return self.scales
```

[src/lqer/runners.py, L112–L119](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L112-L119) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    scale_dict = profiler_factory.get_scale_dict()
    scale_dict = {k: v.cpu() for k, v in scale_dict.items()}

    torch.save(
        scale_dict,
        project_path / f"scale_dict.pt",
    )
    config["profile"]["scale_dict"] = project_path.joinpath("scale_dict.pt").as_posix()
```

**Comparison.** The [floor](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/statistic_profiler/scale.py#L1-L3) is $10^{-4}$. The code applies the appendix normalization to the floored batch statistics. An entirely silent layer would receive an all-ones scale. The common normalization cancels in exact arithmetic when $S^{-1}$ undoes the scale after truncation, for the same retained singular subspace. Changing individual channel ratios through batching or flooring can change that subspace. The factor quantizers also interrupt exact cancellation.

## 5. Bind each layer's weight, factor quantizers and input scale

**Main body.** [§§3.1–3.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=5) describe a single linear transformation. The deployment recipe must identify its instances.

**Released code.** [The approximation stage](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L124-L149) reloads the pretrained model at the profile dtype, takes its state dictionary and constructs one approximator per matched weight. The template defines the matching rule.

[experiments/configs/template/llama-7b.toml, L47–L50](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L47-L50) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```toml
    [approximate.approximator]
        # 'default' means use the entry named default
        'model\.layers\.[0-9]+\.self_attn\.(k|q|v|o)_proj\.weight'="default"
        'model\.layers\.[0-9]+\.mlp\.(gate|down|up)_proj\.weight'="default"
```

The [pattern matcher](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/utils.py#L114-L126) requires a full name match and rejects ambiguity. The [constructor](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L116-L147) looks up `default` and binds three separate quantizer functions with their own widths and shapes. The [base class](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/base.py#L33-L41) holds the original frozen $P$ and allocates two factor arrays. The saved channel vector for each projection is retrieved by name.

[src/lqer/approximate/lqer_act.py, L153–L159](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L153-L159) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    def load_scale_dict(self, scale_dict: dict[str, torch.Tensor]):
        for w_name, approximator in self.approximators.items():
            approximator: WeightApproximatorLqerAct
            scale_name = ".".join(w_name.split(".")[:-1] + ["scale"])
            w_scale = scale_dict[scale_name]
            assert w_scale.shape == approximator.scale.shape
            approximator.initialize_scale(w_scale)
```

**Comparison.** All four attention projections and the gate, up and down MLP projections qualify in each decoder block. Embeddings, norm gains and the vocabulary head are outside these patterns, even where a profiler hook exists. Each scale has as many entries as there are columns in $P$. [Initialization](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L58-L69) simply copies the normalized vector. The [solver loop](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L161-L181) visits all matched weights, moving one approximator at a time to the configured CUDA device. The template's chunk settings do not limit this loop. Later weights are fitted from the same original checkpoint and profile, independently of earlier fitted weights.

## 6. Quantize the base weight in the correct orientation

**Main body.** [§2.2 and Fig. 2, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=4) describe a shared exponent over a group of signed fixed-point numbers. [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) assigns an 8-bit shared exponent to activations and a 4-bit shared exponent to each group of weights or factors. Its $X$ blocks have shape $1\times16$ and its $W_q,A,B$ blocks have shape $16\times1$.

**Released code.** The [registry](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/__init__.py#L7-L14) maps `block_fp` to the [block quantizer](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/block_fp.py#L111-L142), whose [forward](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/block_fp.py#L85-L103) calls `_block_fp_quantize`. The [shape dispatch](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/utils.py#L261-L284) sends the two-dimensional $P$ to the weight path because `skip_first_dim=false`. After right-aligning block dimensions, limiting oversized blocks and padding the edge as necessary, that path extracts nonoverlapping patches.

[src/lqer/quantize/quantizers/utils.py, L173–L181](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/utils.py#L173-L181) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    padded_x = padded_x.unsqueeze(0).unsqueeze(0)
    # [1, 1, in_features, out_features] -> [1, block_size_0 * block_size_1, num_blocks]
    blocked_x = F.unfold(
        padded_x, kernel_size=block_shape, dilation=1, padding=0, stride=block_shape
    )

    # [1, block_size_0 * block_size_1, num_blocks] -> [block_size_0 * block_size_1, num_blocks]
    blocked_x = blocked_x.squeeze(0)
    per_block_max = torch.abs(blocked_x).max(dim=0, keepdim=True)[0]
```

[src/lqer/quantize/quantizers/utils.py, L42–L83](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/utils.py#L42-L83) · [src/lqer/quantize/quantizers/utils.py, L186–L208](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/utils.py#L186-L208)

**Comparison.** In $P$, the 16 entries are consecutive input coordinates at fixed output. Transposition places them along a column of the paper's $W$. This reconciles the two descriptions of the dense weight orientation. The shared exponent width differs. The [template](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L51-L73) specifies eight for all three matrices and the [sweep](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L46-L59) leaves those fields alone. Equal names such as W4A8 do not determine exponent range or metadata cost.

## 7. Determine the grid and round each block

**Main body.** [§2.2, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=4) gives the format. [Eq. (7), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=5) treats the quantizer $q$ as a function. Its exact clipping and near-zero behavior determine the matrix passed to the SVD.

**Released code.** The block maximum is the largest absolute value $M$. If every block is zero, [the code substitutes ones](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/block_fp.py#L33-L53) for these maxima. Otherwise it replaces zero maxima with the smallest nonzero block maximum in the tensor. The TOML [loader](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/utils.py#L58-L74) converts `"NA"` to `None`, giving the default bias $2^{8-1}-1=127$.

[src/lqer/quantize/quantizers/block_fp.py, L53–L68](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/block_fp.py#L53-L68) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    mantissa_integer_max = 2**mantissa_bits - 1
    # sign
    per_block_sign = torch.sign(blocked_x + 1e-9)
    # exponent
    per_block_value = torch.abs(blocked_x) + 1e-9
    per_block_exponent = torch.ceil(torch.log2(per_block_max))
    per_block_exponent = clamp_ste(per_block_exponent, exponent_min, exponent_max)
    # mantissa
    per_block_mantissa = per_block_value / 2**per_block_exponent
    shift = 2**mantissa_bits
    per_block_mantissa_integer = clamp_ste(
        round_ste(per_block_mantissa * shift), 0, mantissa_integer_max
    )
    per_block_mantissa = per_block_mantissa_integer / shift

    per_block_msfp = per_block_sign * (2**per_block_exponent) * per_block_mantissa
```

For signed width $b$, let $h=2^{b-1}$, $e=\operatorname{clip}(\lceil\log_2 M\rceil,-127,128)$ and $\Delta=2^e/h$. The code computes the sign with $x+10^{-9}$ and rounds $(|x|+10^{-9})/\Delta$ to a magnitude index clipped to $[0,h-1]$. The [forward operations](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/utils.py#L11-L35) call PyTorch `clamp` and `round`. After restoring the original array shape, the [last mask](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/block_fp.py#L69-L82) passes through entries judged close to zero. The expression describes ordinary finite values, with arithmetic carried out in the tensor dtype.

**Comparison.** A block with $M=1$ and $b=4$ has $\Delta=1/8$. Its largest representable magnitude is $7/8$, so the positive maximum contributes $1/8$ to $E_q$. The factor and activation quantizers instead allow magnitude indices through 127. This is software emulation with decoded floating-point outputs. The function returns neither packed codes nor a separate exponent array.

## 8. Form the signed residual and select 32 singular directions

**Main body.** [Eq. (7), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=5) subtracts the quantized value from the original. [Eq. (10), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) factors $S E_q$ with $S=\operatorname{diag}(s)$ and retains its largest $k$ singular values.

**Released code.**

[src/lqer/approximate/base.py, L49–L49](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/base.py#L49-L49) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        return (self.W - self.W_quantizer(self.W)).transpose(0, 1)
```

[src/lqer/approximate/lqer_act.py, L81–L91](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L81-L91) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        return torch.diag(self.scale) @ super().q_error_T()

    @torch.no_grad()
    def approximate(self, *args, **kwargs) -> None:
        scaled_q_error_T = self.q_error_T()

        U, S, V_T = torch.linalg.svd(scaled_q_error_T)

        U_k = U[:, : self.rank]
        S_k = S[: self.rank]
        V_T_k = V_T[: self.rank, :]
```

The first line computes $(P-q(P))^\top$. The subclass multiplies on the left by the activation diagonal. In the returned tuple, the variable `S` is the vector of singular values, while `self.scale` holds the activation multipliers. The code requests an SVD of the whole scaled residual and only then slices the first 32 columns of $U$, entries of the singular value vector and rows of $V^\top$.

**Comparison.** This is the paper's order and sign. The dense base grid is decided before applying channel salience. In exact arithmetic the unquantized correction $C=S^{-1}[S E_q]_k$ minimizes

$$
\left\|S(E_q-C)\right\|_F^2 = \sum_j s_j^2\left\|(E_q-C)_{j,:}\right\|_2^2,\qquad \operatorname{rank}(C)\le k.
$$

The equality follows by scaling the rows. Since $S$ is invertible, multiplication by $S$ preserves rank and the truncated SVD solves the transformed problem. The calibration inputs affect this objective through diagonal weights only. A full output-error objective $\|X(E_q-C)\|_F^2$ would include cross-channel products from $X^\top X$.

## 9. Undo the channel scaling and quantize the two factors

**Main body.** [Eq. (11), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) places $S^{-1}$ in $A$ and the retained singular values in $B$. Section 3.1 assigns the factors the higher precision shared with the activations.

**Released code.**

[src/lqer/approximate/lqer_act.py, L93–L97](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L93-L97) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        A = torch.diag(self.scale).inverse() @ U_k
        B = torch.diag(S_k) @ V_T_k

        self.A.data.copy_(self.A_quantizer(A))
        self.B.data.copy_(self.B_quantizer(B))
```

The formulas implement $A=S^{-1}U_k$ and $B=\Sigma_k V_k^\top$. The two calls that follow store $A_q=q_8(A)$ and $B_q=q_8(B)$. The factors are quantized separately after the inverse scale has been absorbed. The [base allocation](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/base.py#L34-L41) and [linear-layer allocation](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_layers/linear.py#L134-L143) agree on orientation.

**Comparison.** Unlike the stored $P$, neither factor is transposed. The [sweep overrides](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/pipeline/sweep_lqer_act.sh#L49-L54) change both [template factor block shapes](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L60-L73) from $16\times1$ to $1\times16$. The $A$ quantizer now groups 16 rank coordinates within one input row. The $B$ quantizer groups 16 output coordinates within one rank row. The manuscript groups inputs in $A$ and rank coordinates in $B$. A shared exponent can therefore couple different entries even at the same precision. The exact low-rank optimum above applies before these quantizers.

## 10. Separate the inference tensors from the diagnostic

**Main body.** [Eq. (12), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) needs the factors in the original channel coordinates. The activation diagonal has already been absorbed.

**Released code.**

[src/lqer/approximate/lqer_act.py, L178–L186](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L178-L186) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
            approx.to(device)
            approx.approximate()

            q_error_T = approx.q_error_T()
            l1_norm_error = torch.linalg.vector_norm(
                approx.approximated_q_error_T() - q_error_T, ord=1
            )
            l1_norm_error /= q_error_T.numel()
            l1_norm_error = l1_norm_error.cpu().item()
```

[src/lqer/approximate/lqer_act.py, L198–L200](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L198-L200) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
            error_T_dict[w_name] = q_error_T.cpu()
            low_rank_dict[".".join(w_name.split(".")[:-1] + ["A"])] = approx.A
            low_rank_dict[".".join(w_name.split(".")[:-1] + ["B"])] = approx.B
```

[The runner](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L155-L166) saves the keyed factors as `low_rank_dict.pt`, the scaled errors as `error_T_dict.pt` and the diagnostic table as `results.pkl`. It points the evaluation configuration to the first file. The ordinary quantized projection weights are absent from that dictionary and will be formed again at inference.

**Appendix comparison.** [Appendix B, Eq. (15), p. 12](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=12) defines a mean absolute error between $E_q$ and its approximation. The [factor product](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L93-L104) already includes inverse scaling. The target returned by [`approx.q_error_T()`](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/approximate/lqer_act.py#L72-L81) still contains $S$. The logged statistic therefore computes the entrywise mean of $|A_q B_q-S E_q|$. Even a hypothetical exact $A_q B_q=E_q$ would leave $|(I-S)E_q|$ in this diagnostic. To calculate Eq. (15) independently, its target should be the unscaled residual from step 8. This discrepancy affects interpretation of the saved table. It feeds no update into the factors.

## 11. Rebuild the decoder and load the correction

**Main body.** [§2.3, p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=4) keeps the low-rank matrices separate for deployment. [Eq. (12), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) presumes the same base weight and factors fitted together.

**Released code.** The [first evaluation path](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L201-L223) loads the original model with eager attention, this time in FP16 by default. [Model dispatch](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/__init__.py#L21-L27) selects LLaMA. Its [configuration builders](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L423-L482) distribute one linear configuration and one rank to all seven projections in every layer. The [linear registry](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_layers/__init__.py#L3-L16) selects `LinearFlexibleLqer`.

[src/lqer/models/llama_decoder.py, L502–L508](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L502-L508) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        # replace the decoder layer with quantized decoder layer
        new_decoder_layer = LlamaQuantizedDecoderLayer(
            model.config, layer_id, layer_q_config, layer_l_config
        )
        new_decoder_layer.to(next(iter(model.parameters())).dtype)
        new_decoder_layer.load_state_dict(ori_decoder_layer.state_dict(), strict=False)
        model.model.layers[layer_id] = new_decoder_layer
```

[src/lqer/runners.py, L220–L223](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L220-L223) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        AB_dict = _load_tensor_dict(eval_config["low_rank_dict"])
        AB_dict = {k: v.to(dtype) for k, v in AB_dict.items()}
        model.load_state_dict(AB_dict, strict=False)
        logger.info("🔉 Evaluating LQER model")
```

The first load supplies original layer tensors. The second fills the extra `.A` and `.B` slots by module path. Both calls allow missing keys. Since the [factor slots start at zero](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_layers/linear.py#L134-L143), a missing factor could silently remove a correction. The code does not examine the returned incompatible-key lists. The [downstream path](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L282-L314) repeats this construction in a fresh model.

**Comparison.** The stored state preserves the separate correction. The base weight is re-quantized from the evaluation model, with FP16 input to the quantizer instead of the fit's FP32. Exact equality of the two base grids would require checking the decoded matrices. The source alone cannot establish that any particular value changed.

## 12. Evaluate one corrected projection

**Main body.** [Eq. (12), p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) adds $XW_q$ and $(XA)B$. [§3.1, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=5) describes two branches that can execute in parallel. The equation suppresses intermediate rounding.

**Released code.** The [template](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L78-L109) selects `is_ptq=true`. The [constructor](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_layers/linear.py#L23-L36) initializes `w_is_quantized` to false. Both [factor output quantizers](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_layers/linear.py#L112-L132) fall back to the input quantizer configuration. For a three-dimensional activation it [groups consecutive final-axis values](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantizers/utils.py#L211-L237) in blocks of 16 within one token and sequence.

[src/lqer/quantize/quantized_layers/linear.py, L145–L157](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_layers/linear.py#L145-L157) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    def forward(self, x):
        if self.is_ptq:
            with torch.no_grad():
                x = self.x_quantizer(x)
                if self.w_is_quantized is False:
                    self.weight.copy_(self.w_quantizer(self.weight.data))
                    if self.bias is not None:
                        self.bias.copy_(self.b_quantizer(self.bias.data))
                    self.w_is_quantized = True
                xA = self.A_out_quantizer(torch.matmul(x, self.A))
                xAB = self.B_out_quantizer(torch.matmul(xA, self.B))
                out = F.linear(x, self.weight, self.bias) + xAB
            return out
```

**Comparison.** The actual expression, omitting any bias and writing $Q$ for the 8-bit activation emulation, is

$$
X_q=Q(X),\qquad
Y=X_q\,q_4(P)^\top+Q\!\left(Q(X_q A_q)B_q\right).
$$

Both branches share the same $X_q$. The first forward overwrites the dense weight and any bias with their decoded quantized values. Later forwards reuse them. Every call rounds the rank-sized intermediate and the output-sized correction, then adds that correction to the dense result. There is no explicit output quantizer after this sum. Rounding between the two products prevents algebraic fusion into a single fixed weight in general. The source orders the low-rank products before `F.linear` and specifies no concurrent streams or packed MXINT kernel.

## 13. Follow the corrected values through attention and the MLP

**Main body.** [§4.1, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhang24j/zhang24j.pdf#page=6) specifies the W4A8 format. The linear-layer equations leave open the exact placement of attention operand quantization, cache updates and softmax.

**Released code.** The [decoder](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L390-L420) applies input RMS normalization before attention. [Eager attention](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L200-L234) rejects `pretraining_tp > 1`. On the supported branch it applies the three corrected projections and reshapes by head. [RoPE and any cache update](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L236-L266) precede KV repetition and the score product. The score multiplication receives $Q_{\rm head}$ and $K_{\rm head}^\top$ in that order.

[src/lqer/quantize/quantized_functions/matmul.py, L25–L29](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_functions/matmul.py#L25-L29) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
    x = x_quantizer(x)
    y = w_quantizer(y)

    product = matmul(x, y)
    return product
```

The [function registry](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_functions/__init__.py#L3-L18) and [matmul configuration](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/experiments/configs/template/llama-7b.toml#L110-L126) select [8-bit rounding of both operands](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/quantize/quantized_functions/matmul.py#L12-L33). The last axis of transposed keys is the key-position axis. The code divides scores by the square root of the head dimension, applies the mask, computes [FP32 softmax](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L274-L287) and casts back.

[src/lqer/models/llama_decoder.py, L288–L297](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L288-L297) · commit `88b6960c696a9dd1d52a28bc40ab868be883e597`

```python
        # *: matmul of attention weights and V
        attn_output = torch.matmul(attn_weights, value_states)
        attn_weights = attn_weights.reshape(bsz * self.num_heads, q_len, kv_seq_len)
        value_states = value_states.reshape(
            bsz * self.num_heads, kv_seq_len, self.head_dim
        )
        attn_output = get_quantized_func("matmul", q_config=self.q_config["matmul_0"])(
            attn_weights, value_states, q_config=self.q_config["matmul_1"]
        )
        attn_output = attn_output.reshape(bsz, self.num_heads, q_len, self.head_dim)
```

The ordinary probability–value product at line 289 is overwritten. The returned path uses the second product with rounded probabilities and values. Both [matmul configurations](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L423-L443) coincide here, so the function lookup through `matmul_0` followed by the arguments from `matmul_1` selects the same implementation. Heads are [merged for the corrected output projection](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L299-L321). The decoder adds the residual, normalizes again, applies the [gated MLP](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L97-L106) and adds the second residual. The gate and up projections each receive the same normalized input. Their activated product feeds the corrected down projection.

**Comparison.** These extra low-precision operands affect the next projection's input. They are separate from the low-rank correction. In particular the optional cache receives keys and values before operand quantization, so an 8-bit score product does not establish 8-bit cache storage. Only [the decoder layers are replaced](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/models/llama_decoder.py#L485-L512). The original model retains its embedding, final normalization and vocabulary projection. The [WikiText path](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L225-L259) dispatches the rebuilt model and forwards [raw test windows](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/datasets/wikitext2.py#L4-L54) through that model.

## Source coverage and remaining gaps

The comparison uses the ICML proceedings manuscript, especially §§2.2–3.2 and the experimental setup in §4.1. Appendix A supplies the normalization formula and Appendix B supplies the diagnostic definition. This is a targeted methods reading and a static trace of the released LLaMA-7B sweep. No model execution, measured speedup, checkpoint identity or full review-thread reading is claimed.

The snapshot's 99 ordinary files match the local Git tree manifest by blob hash. Its [harness submodule](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/.gitmodules#L1-L4), recorded at `25cd00332205f513cfa04eefa1cbad91786eae6b`, is absent. [Package initialization](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/__init__.py#L1-L8) adds its intended path, and [the runner](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/runners.py#L21-L28) imports [the harness bridge](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/src/lqer/evaluate/harness_evaluate.py#L1-L2) at startup. A compatible `lm_eval` installation is therefore needed even to enter the pipeline. [The dependency file](https://github.com/ChengZhang-98/lqer/blob/88b6960c696a9dd1d52a28bc40ab868be883e597/requirements.txt#L1-L12) pins PyTorch and Transformers. The checkpoint, tokenizer and dataset loaders pass no revision identifier. Their exact contents and the downstream harness behavior remain unverified.
