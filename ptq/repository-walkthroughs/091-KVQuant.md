# KVQuant | Which cache statistics can be fixed before the next token arrives?

**Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer and Amir Gholami.** *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*, NeurIPS 2024. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf) · [Pinned source tree](https://github.com/SqueezeAILab/KVQuant/tree/57a238357f0ffe50084670fcd5781c9848f80ea2)

[§2.1, p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=3) identifies the growing cost of rereading historical keys and values during decoding. [Fig. 2 and §3.1, p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=4) show why the two caches need different quantization axes. Large key coordinates recur in particular channels before rotary position embedding (RoPE). A fixed range per channel can represent those coordinates over many tokens. Values have no comparably stable channel pattern, so each incoming token receives its own range. Both sides reuse a small table of normalized levels fitted offline.

**Execution path.** The checkout at `ptq/codebases/KVQuant` separates activation sensitivity estimation, simulated quantization and packed deployment ([README.md, L43–L49](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/README.md#L43-L49)). These are the LLaMA-7B commands for four-bit nonuniform levels with a nominal 1% sparse fraction, in their respective directories.

[gradients/README.md, L19–L19](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/README.md#L19-L19)

```bash
CUDA_VISIBLE_DEVICES=0 python run-fisher.py --model_name_or_path [MODEL_PATH] --output_dir [OUTPUT_PATH] --dataset wikitext2 --seqlen 2048 --maxseqlen 2048 --num_examples 16 
```

[quant/README.md, L31–L31](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/README.md#L31-L31)

```bash
CUDA_VISIBLE_DEVICES=0 python llama_simquant.py <path-to-llama-7b-hf> --abits 4 --nsamples 16 --seqlen 2048 --nuq --fisher <path-to-fisher-info> --quantize --include_sparse --sparsity-threshold 0.99 --quantizer-path quantizers.pickle ;
```

[deployment/README.md, L32–L33](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/README.md#L32-L33)

```bash
cp ../quant/quantizers.pickle .
CUDA_VISIBLE_DEVICES=0 python llama.py <path-to-llama-7b-hf> wikitext2 --abits 4 --include_sparse --sparsity-threshold 0.99 --quantizer-path quantizers.pickle --benchmark 128 --check
```

The middle command fits thresholds and levels. The separate evaluation command at [quant/README.md, L34–L36](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/README.md#L34-L36) simulates reconstruction. The last command installs those levels in the local Transformers fork and exercises the packed cache. It feeds one token at a time from a fixed 128-token slice, even on the first call ([deployment/llama.py, L68–L87](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/llama.py#L68-L87), [deployment/llama.py, L202–L216](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/llama.py#L202-L216)). The multi-token prompt path and free-running generation are distinct from this particular benchmark.

## 1. Associate one sensitivity with each projected activation

[§3.3, Eq. 1, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=5) minimizes a sum of squared activation errors weighted by diagonal Fisher information. [§4.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=7) specifies 16 WikiText-2 training sequences of length 2,048. Each loader seeds its window sampler with zero and slices the double-newline-joined training text ([gradients/run-fisher.py, L213–L220](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/run-fisher.py#L213-L220), [gradients/datautils.py, L10–L39](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/datautils.py#L10-L39), [quant/llama_simquant.py, L307–L314](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L307-L314), [quant/kvquant/datautils.py, L8–L28](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/datautils.py#L8-L28)). The loader for the sensitivity pass can fall back to a fast tokenizer. Agreement in tokenization, sample order and window length matters because the fitting pass aligns arrays by flat position.

The sensitivity model runs in BF16. Its key and value projections use `LinearAct`, exposing the output of the linear map before any rotary transformation ([gradients/run-fisher.py, L228–L248](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/run-fisher.py#L228-L248), [gradients/src/transformers/models/llama/modeling_llama.py, L336–L337](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/src/transformers/models/llama/modeling_llama.py#L336-L337), [gradients/src/transformers/models/llama/modeling_llama.py, L519–L533](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/src/transformers/models/llama/modeling_llama.py#L519-L533)).

[gradients/src/transformers/models/llama/modeling_llama.py, L297–L301](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/src/transformers/models/llama/modeling_llama.py#L297-L301)

```python
        y = F.linear(x, self.weight, self.bias)
        if self.retain_grad:
            y.retain_grad()
        self.act = y
        return y
```

The script enables retention on those two projections, supplies the token sequence itself as the labels and backpropagates the model loss ([gradients/run-fisher.py, L266–L279](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/run-fisher.py#L266-L279)). It collects **activation gradients** at the original projection shape.

[gradients/run-fisher.py, L282–L286](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/run-fisher.py#L282-L286)

```python
        for i, layer in enumerate(_layers):
            print(f'weight layer {i}')
            k_proj, v_proj = get_modules_kv(layer)
            kgrad = (k_proj.act.grad ** 2).float().cpu()
            vgrad = (v_proj.act.grad ** 2).float().cpu()
```

The squaring precedes the explicit FP32 conversion. The script concatenates results along the sequence dimension and puts those arrays in the K and V weight slots before saving the model ([gradients/run-fisher.py, L288–L306](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/gradients/run-fisher.py#L288-L306)). This explains why the next program looks for `model.layers.i.self_attn.k_proj.weight` or its V counterpart even though the wanted quantity belongs to activations. The original model is loaded separately for calibration ([quant/llama_simquant.py, L402–L425](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L402-L425), [quant/llama_simquant.py, L431–L450](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L431-L450), [quant/llama_simquant.py, L257–L264](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L257-L264)).

## 2. Capture unrotated keys and choose the reduction axis

[§§3.1–3.2, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=4) require the key **before** RoPE, since position-dependent rotation mixes paired channels. Calibration intercepts the first decoder input, then uses forward hooks on the projections themselves, before attention reshapes or rotates their outputs ([quant/llama_simquant.py, L149–L193](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L149-L193), [quant/llama_simquant.py, L238–L255](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L238-L255)). Each block supplies its unquantized outputs to the next block during this fit ([quant/llama_simquant.py, L286–L295](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L286-L295)).

[quant/llama_simquant.py, L335–L341](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L335-L341)

```python
    parser.add_argument(
        '--perchannel', type=json.loads, default=["k_proj"],
        help='Tensors to use channel-wise quant.'
    )
    parser.add_argument(
        '--pertoken', type=json.loads, default=["v_proj"],
        help='Tensors to use token-wise quant.'
```

The collector flattens each batch into rows of tokens and concatenates them ([quant/kvquant/simquant_module_quantizer.py, L386–L398](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L386-L398)). At the selected sample count the resulting matrix has 32,768 rows. Although both `SimQuant` instances receive `perchannel=True`, the key constructor passes `qchannel=0` and the value constructor passes `qchannel=-1` ([quant/llama_simquant.py, L205–L234](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L205-L234)). Reducing across token rows yields one interval per key channel. Reducing across the last dimension yields one interval per value token.

## 3. Exclude extremes, then fit one shared table for each projection

[§3.4, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=5) assigns a separate outlier threshold to each vector. With `--include_sparse` and threshold 0.99 the code sets `t = 1 − (1 − 0.99)/2 = 0.995` ([quant/kvquant/simquant_module_quantizer.py, L412–L418](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L412-L418)). The documented command leaves the optional key cap off ([quant/llama_simquant.py, L267–L282](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L267-L282), [quant/llama_simquant.py, L383–L390](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L383-L390)), selecting the ordinary percentile path.

[quant/kvquant/simquant_module_quantizer.py, L463–L466](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L463-L466)

```python
        if self.perchannel:
            #per-channel - remove tokenwise outliers and normalize range to [-1,1]
            outlier_threshold_upper = np.percentile(data, t*100, axis=self.qchannel)
            outlier_threshold_lower = np.percentile(data, (1-t)*100, axis=self.qchannel)
```

For each vector the midpoint `z = (upper + lower)/2` and half-range `s = (upper − lower)/2` give normalized coordinates `u = (A − z)/s`. The default mask removes entries strictly outside [−1, 1] ([quant/kvquant/simquant_module_quantizer.py, L472–L488](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L472-L488)). Surviving scalars from all vectors of this projection enter one one-dimensional fit with `2⁴ = 16` clusters ([quant/kvquant/simquant_module_quantizer.py, L497–L505](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L497-L505)).

[quant/kvquant/simquant_module_quantizer.py, L508–L515](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L508-L515)

```python
            if fisher is not None:
                fisher_info = fisher.flatten()
                fisher_info_tmp_without_outliers = fisher_info[~outlier_mask]
                kmeans = KMeans(
                    n_clusters=n_cluster,
                    random_state=0,
                    n_init="auto",
                    max_iter=50,
```

[quant/kvquant/simquant_module_quantizer.py, L516–L519](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L516-L519)

```python
                ).fit(
                    act_distn_np_without_outliers,
                    sample_weight=fisher_info_tmp_without_outliers,
                )
```

The mask indexes the sensitivity tensor in precisely the same order. The result is one set of shared centers for K and a separate set for V in every layer. With the optional normalization adjustment off, each pickle entry contains upper thresholds, lower thresholds and a list holding the centers ([quant/kvquant/simquant_module_quantizer.py, L530–L533](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L530-L533), [quant/kvquant/simquant_module_quantizer.py, L550–L552](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L550-L552), [quant/llama_simquant.py, L452–L470](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L452-L470)). No sequence of packed prompts is in that pickle.

**Appendix comparison.** [Appendix D, p. 16](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=16) motivates squared activation gradients. [Appendix E, Eqs. 4–7, pp. 16–17](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=17) also accounts for rescaling a normalized error by `s`. The squared-error objective in the original units therefore requires `Fᵢᵢ sᵢ²` as the sample weight on normalized coordinates. The displayed call supplies the masked `Fᵢᵢ` directly. For two equally sensitive entries with identical normalized errors and a twofold difference in half-range, Eq. 7 assigns a fourfold difference in cost. The call assigns equal cost.

## 4. Separate attention sinks from numerical outliers

[§3.5, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=6) preserves the first token in FP16 and excludes it from both the table fit and offline key range estimation. The LLaMA examples above leave `--first_few_fp16` at −1 for calibration and simulation and zero for deployment ([quant/llama_simquant.py, L383–L390](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L383-L390), [deployment/llama.py, L157–L158](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/llama.py#L157-L158)). Both settings skip preservation. The distinct DBRX example explicitly sets this option to one ([quant/README.md, L50–L55](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/README.md#L50-L55)).

[quant/kvquant/simquant_module_quantizer.py, L491–L495](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L491-L495)

```python
        if first_few_fp16 > -1:
            for i in range(0,self.nsamples):
                start = i*2048
                end = i*2048 + first_few_fp16
                outlier_mask[start:end,:] = True
```

If enabled on the uncapped calibration path, this marks complete prefix rows **after** the percentile calculation. It excludes them from k-means while leaving them in the range estimates. The indexing also assumes exactly 2,048 positions per sample. Simulation restores those rows at the end ([quant/kvquant/simquant_module_quantizer.py, L353–L359](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L353-L359)). Deployment has separate prefix buffers, a key-score concatenation and an added value contribution when requested ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1464–L1466](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1464-L1466), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1932–L1962](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1932-L1962), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1980–L1995](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1980-L1995)).

## 5. Distinguish the simulation from the compressed cache

The simulated evaluation reloads the pickle by module name and selects static quantization for keys and dynamic quantization for values ([quant/llama_simquant.py, L476–L533](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py#L476-L533), [quant/kvquant/simquant_module_quantizer.py, L600–L619](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L600-L619)). Each replacement first computes the projection, then finds outliers and reconstructs the result ([quant/kvquant/simquant_module_quantizer.py, L698–L734](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L698-L734), [quant/kvquant/simquant_module_quantizer.py, L752–L767](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L752-L767)). Static keys use strict comparisons against stored thresholds. Dynamic values include equality at the online quantiles ([quant/kvquant/simquant_module_quantizer.py, L48–L54](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L48-L54), [quant/kvquant/simquant_module_quantizer.py, L95–L108](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L95-L108)).

[quant/kvquant/simquant_module_quantizer.py, L304–L312](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L304-L312)

```python
            outliers = inp * outlier_mask
            median = torch.median(inp, dim=qchannel).values
            median = median.unsqueeze(qchannel)
            median_mask = median * outlier_mask

            # recenter using mean to avoid having outliers skew quant distribution
            tmp_inp = inp - outliers + median_mask
            maxval = torch.max(tmp_inp, dim=qchannel).values
            minval = torch.min(tmp_inp, dim=qchannel).values
```

Replacing extremes temporarily by the median gives the extrema of the retained value range. Nearest-center lookup uses an absolute-distance argmin, after centering and dividing by the half-range ([quant/kvquant/simquant_module_quantizer.py, L318–L337](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L318-L337), [quant/kvquant/simquant_module_quantizer.py, L17–L28](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L17-L28)). For masked coordinates the simulator zeros the reconstructed centered contribution and adds the original centered outlier before restoring the midpoint ([quant/kvquant/simquant_module_quantizer.py, L345–L354](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py#L345-L354)). This matches the separation in [§3.4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=6) at the level of a reconstructed floating tensor. It does not itself pack a four-bit cache.

## 6. Load the packed implementation and prepare per-token values

[§§3.6–3.7, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=6) move key ranges offline and leave value ranges online. The deployment driver requests FlashAttention 2 in the local fork ([deployment/llama.py, L27–L36](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/llama.py#L27-L36), [deployment/transformers/src/transformers/modeling_utils.py, L1353–L1368](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/modeling_utils.py#L1353-L1368), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L2197–L2209](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L2197-L2209)). The layer constructs separate K and V cache objects, taking the model's positional limit when no explicit capacity is set ([deployment/llama.py, L135–L140](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/llama.py#L135-L140), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1430–L1461](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1430-L1461)). The driver reads the pickle once, identifies the layer by path, resets the matching cache and loads its table ([deployment/llama.py, L177–L201](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/llama.py#L177-L201)).

For K the loader sorts the centers, computes one midpoint and half-range per channel, and expands them into a `[heads, head_dim, 16]` table ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L447–L461](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L447-L461), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L475–L493](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L475-L493)). For V it retains the sorted normalized centers and allocates a separate table row for each token ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1011–L1019](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1011-L1019), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1054–L1066](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1054-L1066)). The calibration V thresholds have no role in decoding a new token.

The single-token branch asserts batch size one. It projects V first and flattens the new token across all heads. Q and K are projected on the default stream, while the top-k path uses a second CUDA stream and moves V to the CPU ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1799–L1820](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1799-L1820)).

[deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1813–L1816](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1813-L1816)

```python
                v = v.cpu() # asynchronous mem copy, CPU can now run ahead
                threshold_k = int(((1-self.kcache.sparsity_threshold) / 2) * self.hidden_size) + 2
                upper_outlier_vals,upper_outlier_indices = torch.topk(v,threshold_k)
                lower_outlier_vals,lower_outlier_indices = torch.topk(v,threshold_k,largest=False)
```

At width 4,096 and threshold 0.99 the requested count is 22 per tail. The last of each sorted list provides the range boundary. The remaining 21 on each side are candidates for separate storage ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1091–L1100](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1091-L1100)). This online calculation occurs before the attention scores are available. A fresh multi-token prompt instead computes top-k by token on the GPU and calls parallel packers ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1822–L1836](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1822-L1836), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1861–L1878](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1861-L1878), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1896–L1927](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1896-L1927)).

## 7. Append a pre-RoPE key and accumulate the query-key product

The query receives its rotary transformation before the single-token branch calls the key cache with the unrotated key ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1843–L1861](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1843-L1861), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1964–L1973](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1964-L1973)). The default `use_orig_sparse=False` selects the capped implementation ([deployment/transformers/src/transformers/models/llama/configuration_llama.py, L140–L142](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/configuration_llama.py#L140-L142), [deployment/transformers/src/transformers/models/llama/configuration_llama.py, L172–L174](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/configuration_llama.py#L172-L174)). Its four-bit append call is at [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L661–L679](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L661-L679). The installed extension binds Python names to the CUDA source ([deployment/kvquant/setup_cuda.py, L4–L10](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/setup_cuda.py#L4-L10), [deployment/kvquant/quant_cuda.cpp, L402–L411](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda.cpp#L402-L411)).

The append kernel compares each new coordinate against all 16 entries in that channel's table. It also writes the signed normalized value for later tail selection ([deployment/kvquant/quant_cuda_kernel.cu, L1713–L1722](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L1713-L1722), [deployment/kvquant/quant_cuda_kernel.cu, L1742–L1773](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L1742-L1773)). Eight indices share one 32-bit word.

[deployment/kvquant/quant_cuda_kernel.cu, L1776–L1780](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L1776-L1780)

```cpp
  int row = packedoffset + (threadIdx.x / 8);
  int i = fullwidth * row + width;
  int word_offset = (threadIdx.x % 8) * 4;
  int word_to_add = (smallest_idx << word_offset);
  atomicAdd(&mat[i], word_to_add);
```

The packed row spans the entire allocated sequence width, with the current token selecting the column. On CPU the cache selects the 21 largest and 21 smallest normalized key coordinates for this width ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L707–L718](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L707-L718)). The dense code remains present even for an extreme coordinate. The sparse correction subtracts the value already represented by the corresponding endpoint.

[deployment/transformers/src/transformers/models/llama/modeling_llama.py, L730–L736](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L730-L736)

```python
            upper_outliers = upper_outliers - lut[upper_outlier_indices,numvals-1]
            lower_outliers = lower_outliers - lut[lower_outlier_indices,0]

            # make sure not storing more than needed
            # if normalized is between -1 and 1, then it isn't an outlier
            upper_outliers_zeros = upper_outliers_tmp <= 1
            lower_outliers_zeros = lower_outliers_tmp >= -1
```

Candidates still within the calibrated interval receive zero correction. Sorting keeps the index and correction paired in two fixed-width buffers ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L740–L751](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L740-L751)). If more than 21 entries cross one tail, only the selected ones receive corrections. The simulation recipe above has no corresponding key cap by default.

After incrementing the cache length, the four-bit wrapper launches a dense rotary product and a separate sparse rotary accumulation into the same output ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L781–L796](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L781-L796), [deployment/kvquant/quant_cuda.cpp, L205–L211](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda.cpp#L205-L211), [deployment/kvquant/quant_cuda_kernel.cu, L3586–L3621](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3586-L3621)). The dense kernel loads the table and per-channel frequencies, forms the absolute position from the cache column and prefix offset, and reads the paired query coordinates ([deployment/kvquant/quant_cuda_kernel.cu, L3066–L3092](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3066-L3092), [deployment/kvquant/quant_cuda_kernel.cu, L3105–L3120](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3105-L3120)).

[deployment/kvquant/quant_cuda_kernel.cu, L3122–L3129](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3122-L3129)

```cpp
        tmp1 = deq2[(tmp >>  0) & 0xf][k];
        theta = deq2[16][k];

        c = cosf(theta * pos);
        s = sinf(theta * pos);

        res += tmp1 * c * blockvec[k];
        res += sign * tmp1 * s * blockvec2[k];
```

This folds rotation into the dot product. Each decoded coordinate contributes to its own query lane through the cosine and its partner through the signed sine. The sparse kernel applies the same rotation to every retained correction before accumulation ([deployment/kvquant/quant_cuda_kernel.cu, L500–L518](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L500-L518)). The result is the sum of the two contributions in [§3.2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=5) without keeping a second cache of rotated keys. The dense sign switch at lane 64 matches the 128-wide head in this recipe ([deployment/kvquant/quant_cuda_kernel.cu, L3116–L3123](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3116-L3123)).

## 8. Append a value and read the weighted sum

The attention layer divides by the square root of the head dimension and applies softmax in FP32. The resulting scores and the earlier top-k selections go to the value cache ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1971–L1977](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1971-L1977), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1997–L2006](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1997-L2006)). It rescales the shared V centers using this token's boundaries and stores the resulting table ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1091–L1100](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1091-L1100)).

[deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1112–L1114](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1112-L1114)

```python
        v = v.float()
        lookup_table = torch.tensor(self.lut).float() * sf.float().item() + offset.float().item()
        self.lookup_table[self.vlen - self.first_few_fp16] = lookup_table
```

The V encoder uses a different residual convention. For a strict threshold crossing the packed code is seven. Otherwise the encoder finds the nearest of the 16 token-specific values ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1123–L1135](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1123-L1135), [deployment/kvquant/quant_cuda_kernel.cu, L2035–L2043](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L2035-L2043), [deployment/kvquant/quant_cuda_kernel.cu, L2070–L2101](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L2070-L2101)).

[deployment/kvquant/quant_cuda_kernel.cu, L2082–L2085](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L2082-L2085)

```cpp
  int smallest_idx = 0;
  if ((newvecval < lower_threshold) || (newvecval > upper_threshold)) {
    smallest_idx = 7; //zero-point
  } else {
```

[deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1169–L1172](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1169-L1172)

```python
            outlier_values_cat = torch.cat((upper_outlier_vals, lower_outlier_vals), dim=-1) - zeropoint
            outlier_indices_cat = torch.cat((upper_outlier_indices, lower_outlier_indices), dim=-1)
            outlier_indices,idx = outlier_indices_cat.sort()
            outlier_vals = outlier_values_cat[idx]
```

Here `zeropoint` is table entry seven, which need not equal numerical zero. Adding the stored residual to the decoded entry recovers the selected extreme. A tie spanning the top-k cutoff deserves care. The residual list is selected by rank, whereas the dense encoder special-cases only **strict** crossings. A selected value exactly on a boundary can therefore receive a different dense code.

The V product loads the 16 levels by **sequence column**, extracts each four-bit index, multiplies the decoded value by the corresponding head's probability and reduces over tokens ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1206–L1221](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1206-L1221), [deployment/kvquant/quant_cuda.cpp, L231–L237](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda.cpp#L231-L237), [deployment/kvquant/quant_cuda_kernel.cu, L3238–L3247](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3238-L3247), [deployment/kvquant/quant_cuda_kernel.cu, L3278–L3298](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3278-L3298), [deployment/kvquant/quant_cuda_kernel.cu, L3324–L3342](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3324-L3342)). A separate sparse launch adds the weighted residuals to the same output ([deployment/kvquant/quant_cuda_kernel.cu, L3663–L3689](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3663-L3689)).

[deployment/kvquant/quant_cuda_kernel.cu, L461–L467](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L461-L467)

```cpp
            int row = outlier_indices[i];
            int headid = row / headdim;
            float vval = vec[headid * seqlen + col];

            dot = outliers[i] * vval;

            atomicAdd(&mul[row], dot);
```

**Storage and verification boundary.** [§3.7, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf#page=7) describes FP16 lookup recovery and CSR/CSC storage. This release also contains older sparse entry points ([deployment/kvquant/quant_cuda.cpp, L432–L435](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda.cpp#L432-L435)), but the traced path allocates fixed arrays of 42 FP32 residuals and 42 integer indices per token on each side ([deployment/transformers/src/transformers/models/llama/modeling_llama.py, L390–L397](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L390-L397), [deployment/transformers/src/transformers/models/llama/modeling_llama.py, L1011–L1019](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/transformers/src/transformers/models/llama/modeling_llama.py#L1011-L1019)). The dense kernels consume float lookup tables ([deployment/kvquant/quant_cuda_kernel.cu, L3040–L3046](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3040-L3046), [deployment/kvquant/quant_cuda_kernel.cu, L3211–L3217](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/deployment/kvquant/quant_cuda_kernel.cu#L3211-L3217)). For this width, the two four-bit payloads occupy 4,096 bytes per token per layer. The two correction arrays with their indices add 672 bytes and the per-token V table adds 64 bytes, before static key tables, allocator overhead or optional prefixes. Those figures follow from the declared types and shapes. This comparison checks source at the pinned revision without running model calibration, compiling kernels or measuring memory.
