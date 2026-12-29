# TileQ | Which experts share a factor, and what survives the save?

**Hongyaoxing Gu, Xinzhe Chen, Lijuan Hu and Liu Fangfang.** *TileQ: Efficient Low-Rank Quantization of Mixture-of-Experts with 2D Tiling*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf) · [Pinned source tree](https://github.com/grysgreat/TileQ/tree/4b9df16eaaddf77bb3063513b66698094e0cb6ad)

[§3, Eqs. (3)–(4), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=3) asks how the low-rank part of a routed expert can share parameters along **both** feature axes. For one projection type, let the framework store each expert's weight as `Wₖ[o,i]`. TileQ assigns expert `k` to a cell `(m,n)`. A row selects an input factor `Uₘ[i,r]` and a column selects an output factor `Vₙ[r,o]`. The learned contribution for a row-vector input is `x Dₖ⁻¹ Uₘ Σ Vₙ`, with `Dₖ` the expert's calibration scale. A separate quantizer fits the remainder. The scale is important when comparing the decomposition to the compact inference formula.

## 1. Trace the scalar recipe and its two launch constraints

The checkout is `ptq/codebases/git-clones/grysgreat/TileQ/HEAD` at the revision above. The quick start points to the shell script ([README.md, L22–L33](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/README.md#L22-L33)). Its settings choose Qwen1.5-MoE-A2.7B, 2-bit GPTQ, rank 32, 8-bit factors and an intended eight tile rows.

[example/tileq.sh, L6–L11](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/example/tileq.sh#L6-L11)

```bash
low_bit=8
method=gptq
declare -a qbit_s=(2)
declare -a models=("Qwen1.5-MoE-A2.7B")
declare -a fix_ranks=(32)
declare -a tile_rows=(8)
```

The shell loops over bit, model and rank ([example/tileq.sh, L15–L23](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/example/tileq.sh#L15-L23)). It supplies group size 128 but passes `$row` without ever binding it to an element of `tile_rows`.

[example/tileq.sh, L28–L31](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/example/tileq.sh#L28-L31)

```bash
          --fix_rank $rank  \
          --lora_bit $low_bit \
          --method $method \
          --tile_row $row
```

With no inherited `row` value, `--tile_row` is left without an integer. The parser's default applies only when the option is omitted ([tileq/run_quantize.py, L283–L293](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L283-L293)). The independent command in [README.md, L50–L61](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/README.md#L50-L61) explicitly supplies eight and bypasses this problem. That command leaves `--lora_bit` at the parser's 16, whereas the script requests eight ([tileq/run_quantize.py, L255–L271](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L255-L271)). Both leave sketch iterations at eight, Walsh block width at 256 and identity width at 256 ([tileq/run_quantize.py, L273–L281](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L273-L281)). The later rotation has a separate divisibility constraint for this model. The following trace distinguishes reachable calculations from what would happen after those constraints were met.

## 2. Gather calibration features before quantizing a block

[§3.1, Eq. (5), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=3) specifies an input-feature scale per expert. The runner loads FP16 weights, disables caching and collects C4 data ([tileq/run_quantize.py, L26–L27](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L26-L27), [tileq/run_quantize.py, L82–L102](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L82-L102)). The loader walks the first English shard, accepts up to 128 nonempty documents no longer than 4,096 tokens, concatenates them and discards the final incomplete block ([tileq/utils/get_calib_data.py, L188–L222](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/get_calib_data.py#L188-L222)). The 128 counts documents. The number of complete token windows is determined later.

A temporary catcher records the first layer's input and keyword arguments ([tileq/run_quantize.py, L108–L140](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L108-L140)). Hooks on every linear detach its input to CPU ([tileq/run_quantize.py, L151–L170](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L151-L170)). Each unmodified block advances the hidden states **before** fitting the factors and storing them separately in `WR`.

[tileq/run_quantize.py, L172–L179](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L172-L179)

```python
        inps  = layer(inps, **layer_kwargs)[0]
        if isinstance(inps, tuple):
            inps  = inps[0]
        for h in handles:
            h.remove()
        input_feat = {k: torch.cat(v, dim=0) for k, v in input_feat.items()}
        layer, W_R_layer = get_layers_2Dlora(layer, input_feat,quant_infos ,w_bit=qbit, fix_rank=fix_rank, ratio = ratio, group_size = group_size, index = i, lora_bit = lora_bit,loratool=loratool,lora_iter = lora_iter,row = row)
        WR.append(W_R_layer)
```

The name filter recognizes `mlp.experts` as regular and `shared_expert` as shared ([tileq/utils/moe_utils.py, L9–L16](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/moe_utils.py#L9-L16), [tileq/utils/moe_utils.py, L50–L78](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/moe_utils.py#L50-L78)). Normal and shared linears get individual decompositions ([tileq/get_scale_quant.py, L296–L321](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L296-L321), [tileq/get_scale_quant.py, L248–L271](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L248-L271)). Regular experts are tiled separately for gate, up and down. A missing hook record is replaced by two all-ones feature rows ([tileq/get_scale_quant.py, L323–L346](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L323-L346)). Thus the three projections need not have the same placement map. The subsequent scalar pass selects only regular experts.

For each regular projection, the scale starts at the channelwise mean absolute routed input raised to 2.4. Infinities are replaced with half the dtype maximum. The FP16 path floors the values at `10⁻⁴` and divides by the geometric mean of their extremes ([tileq/get_scale_quant.py, L181–L196](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L181-L196)). The exponent decreases in steps of 0.2 when the extreme ratio reaches `10⁵`, with a lower bound of 0.5 and a ten-attempt counter.

[tileq/get_scale_quant.py, L199–L208](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L199-L208)

```python
        while attempt < max_attempts:
            scales = get_proper_scale(input_feat, scale_time, first_value.device)
            ratio = scales.max() / scales.min()

            if torch.any(torch.isnan(scales)):
                continue
            if ratio < 1e5:
                break
            scale_time = max(0.5, scale_time - 0.2)
            attempt += 1
```

A NaN takes `continue` before the counter advances. A persistently NaN scale could therefore prevent the later all-ones fallback from running. For valid data, the implementation retains the reciprocal and computes the scaled transpose in FP64.

[tileq/get_scale_quant.py, L210–L216](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L210-L216)

```python
        if input_feat.numel() == 0 or torch.any(torch.isnan(scales)):
            scales = torch.ones(( weight.shape[1]), device=weight.device,dtype=weight.dtype)
        Sa = (torch.tensor(1.0, dtype=torch.float32)/scales.float())
        W_scale_T = torch.diag(scales.to(torch.float64)).cuda() @ weight.T.to(torch.float64)
        
        weightsArr[name] = W_scale_T
        scaleARR[name] = Sa
```

This resolves the orientation implicit in Eq. (5). Each tile is `Dₖ Wₖᵀ[i,o]`, so the input side is the left singular space.

## 3. Cluster the two spaces and resolve duplicate coordinates

The [Qwen1.5 configuration in Table 2, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=6) has 60 regular experts with widths 2,048 and 1,408. The code chooses `M = 8` and `N = ceil(60/8) = 8`. For gate or up the large matrix has shape `[16,384,11,264]`. Four cells stay zero. The initial sequential coordinates only supply the count. A new placement is returned by clustering ([tileq/get_scale_quant.py, L168–L173](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L168-L173), [tileq/get_scale_quant.py, L221–L223](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L221-L223), [tileq/get_scale_quant.py, L340–L350](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L340-L350)).

[Eqs. (6)–(8), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=3) obtain two normalized vectors from each approximate decomposition. Here `s = fix_rank // 2 = 16`. For nonzero tiles a Gaussian power sketch produces paired directions, with FP16 outer products used for successive deflation ([tileq/get_scale_quant.py, L48–L57](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L48-L57), [tileq/sketch/r1_sketch.py, L42–L63](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/sketch/r1_sketch.py#L42-L63), [tileq/sketch/r1_sketch.py, L123–L133](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/sketch/r1_sketch.py#L123-L133)). The helper stacks each set of directions, transposes the right stack, flattens each and normalizes each expert vector independently ([tileq/get_scale_quant.py, L63–L85](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L63-L85)). A consistent permutation of entries in a feature vector leaves Euclidean distances unchanged. The code does not align signs across experts, so a simultaneous sign flip in a singular pair can change cluster distances even though it leaves the outer product unchanged.

[tileq/get_scale_quant.py, L94–L101](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L94-L101)

```python
        kmeans_u = KMeans(n_clusters=R, random_state=0, n_init=10)
        row_groups = kmeans_u.fit_predict(U_features)

    if C == 1:
        col_groups = np.zeros(k, dtype=int)
    else:
        kmeans_v = KMeans(n_clusters=C, random_state=0, n_init=10)
        col_groups = kmeans_v.fit_predict(V_features)
```

Both KMeans fits use ten initializations with seed zero. The Gaussian vectors come from NumPy before the later WikiText loader seeds it ([tileq/sketch/r1_sketch.py, L45–L49](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/sketch/r1_sketch.py#L45-L49), [tileq/run_quantize.py, L178–L203](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L178-L203), [tileq/utils/get_calib_data.py, L55–L59](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/get_calib_data.py#L55-L59)). The KMeans seed alone cannot fix the embeddings. Experts with the same pair of labels are queued together in encounter order ([tileq/get_scale_quant.py, L104–L116](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L104-L116)).

[Eq. (9), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=3) minimizes total Manhattan displacement subject to a unique cell per expert. Eq. (10) proposes Chebyshev rings for the greedy search. The release visits offsets with `|dr| + |dc| = radius` and wraps coordinates at both boundaries.

[tileq/get_scale_quant.py, L133–L140](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L133-L140)

```python
            for dr in range(-radius, radius + 1):
                for dc in [-(radius - abs(dr)), radius - abs(dr)] if radius - abs(dr) != 0 else [0]:
                    r = (base_r + dr) % M
                    c = (base_c + dc) % N
                    if not used[r, c] and assigned < len(block_keys):
                        key = block_keys[assigned]
                        i0, j0 = r * p, c * q
                        A_big[i0:i0 + p, j0:j0 + q] = B_map[key].to(device=device)
```

For a collision at `(0,0)` on the 8-by-8 grid, the first radius-one candidate is `(7,0)`. Its ordinary Manhattan distance from the anchor is seven. This is a wrapped diamond search. The used mask preserves uniqueness and a final row-major scan fills any remaining assignments ([tileq/get_scale_quant.py, L141–L165](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L141-L165)). Copying the scaled transpose into the chosen region realizes [Eq. (11), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4).

## 4. Fit one rank-32 correction to the whole grid

The plug-in in [§3.1, Eq. (13), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4) replaces a full SVD by repeated rank-one extraction. For current matrix `A` the code samples a standard normal `x`, forms `y = Ax` and repeats `y ← A(Aᵀy)` eight times ([tileq/sketch/r1_sketch.py, L17–L28](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/sketch/r1_sketch.py#L17-L28)). Its scalar is `‖Aᵀy‖₂/‖y‖₂`. Both normalized directions are rounded to E5M2 before the residual changes ([tileq/sketch/r1_sketch.py, L29–L40](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/sketch/r1_sketch.py#L29-L40)).

[tileq/sketch/r1_sketch.py, L84–L94](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/sketch/r1_sketch.py#L84-L94)

```python
    work_rank = fix_rank
    for i in range(0,work_rank):
        r1_L,r1_R,S = compute_r1sketch_fp8_ret(weights,max_sketch_iter)
        r1_L_FP16 = r1_L.to(torch.float16)
        r1_R_FP16 = r1_R.to(torch.float16)
        r1_L_FP16 = r1_L_FP16* S
        r1_matrix = torch.outer(r1_L_FP16, r1_R_FP16)
        weights = weights - r1_matrix
        skethc_L.append(r1_L)
        skethc_R.append(r1_R)
        S_arr.append(S.item())
```

Deflation therefore uses the rounded directions converted back to FP16. The number of iterations is exactly the fixed rank. Neither residual error nor the `ratio` argument selects it here. The tiled call always chooses this FP8 helper, even if `lora_bit=16`. It then stacks FP16 copies of the factors ([tileq/get_scale_quant.py, L226–L232](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L226-L232)). The individual, untiled path has a separate SVD switch ([tileq/get_scale_quant.py, L268–L271](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L268-L271)).

The placement selects contiguous slices along the input and output axes. Each expert also retains its own inverse scale.

[tileq/get_scale_quant.py, L353–L356](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L353-L356)

```python
                W_R_layer[name]["U"] = U_all[:,r*module.weight.shape[1]:(r+1)*module.weight.shape[1]].T
                W_R_layer[name]["V"] = V_all[:,c*module.weight.shape[0]:(c+1)*module.weight.shape[0]]
                W_R_layer[name]["Si"] = S_all.to(module.weight.dtype)
                W_R_layer[name]["Sa"] = ScaleAll[name].to(module.weight.dtype)
```

The correction in framework orientation is `Lₖ = (Dₖ⁻¹ Uₘ Σ Vₙ)ᵀ`, the transpose of the scaled tile reconstruction in [Eq. (12), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4). If any residual entry exceeds 60 in magnitude, `U` is set to `None` ([tileq/get_scale_quant.py, L359–L363](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L359-L363)). The scalar pass then skips the whole projection. A skipped expert keeps its original weight.

## 5. Fit the residual on a second set of activations

[§3.1, Step 5, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=4) defines `R = W − L` and allows both scalar and vector quantizers with low-rank rotation. The runner now samples 128 random 4,096-token windows from concatenated WikiText-2 training text, seed zero. It selects GPTQ on exact equality with `gptq` and GPTVQ otherwise ([tileq/utils/get_calib_data.py, L39–L69](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/get_calib_data.py#L39-L69), [tileq/run_quantize.py, L190–L207](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L190-L207)). The first-layer catcher records this second set of hidden states ([tileq/quantizer/scalar_quant_utils_lora.py, L216–L264](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L216-L264)).

For each block a single group of all regular linears receives input hooks and asymmetric per-output-channel quantizers ([tileq/quantizer/scalar_quant_utils_lora.py, L268–L305](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L268-L305)). For input rows `X` the accumulated matrix is proportional to `XᵀX`. The running denominator counts leading batch entries after a 2D routed input is unsqueezed. It need not equal the number of selected tokens ([tileq/quantizer/scalar_quant_utils_lora.py, L61–L71](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L61-L71)). The code rejects missing factors, rank below 16 or an entirely zero Hessian and otherwise subtracts the correction in FP32 ([tileq/quantizer/scalar_quant_utils_lora.py, L74–L92](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L74-L92)).

[tileq/quantizer/scalar_quant_utils_lora.py, L83–L88](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L83-L88)

```python
        lora = (self.lora["U"].to(W.dtype) @ torch.diag(self.lora["Si"])@ self.lora["V"].to(W.dtype))
        lora = (torch.diag(self.lora["Sa"]) @ lora).T

        W = W.float()
        lora = lora.float().to(W.device)
        res = W - lora
```

Dead coordinates are set to unit curvature with zero residual ([tileq/quantizer/scalar_quant_utils_lora.py, L96–L103](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L96-L103)). The rotation sorts columns by ascending mean absolute residual divided by `1 + log₂ Hⱼⱼ − minₖ log₂ Hₖₖ`. This permutation still applies when `act_order=False`. The first 256 sorted positions get the identity and remaining complete blocks receive a normalized Walsh transform ([tileq/quantizer/scalar_quant_utils_lora.py, L106–L120](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L106-L120), [tileq/utils/hadamard_utils.py, L5–L17](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/hadamard_utils.py#L5-L17), [tileq/utils/hadamard_utils.py, L46–L56](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/hadamard_utils.py#L46-L56), [tileq/utils/hadamard_utils.py, L73–L86](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/hadamard_utils.py#L73-L86)).

**A second constraint on the documented example.** The full Walsh matrix is created before the identity replacement ([tileq/quantizer/scalar_quant_utils_lora.py, L106–L109](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L106-L109)).

[tileq/utils/hadamard_utils.py, L19–L24](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/utils/hadamard_utils.py#L19-L24)

```python
def block_diagonal_walsh_matrix(m, n, device, normalized=True):

    if m % n != 0:
        raise ValueError("m must integer times of n!")
    if n & (n - 1) != 0 or n < 1:
        raise ValueError("n must power of 2!")
```

Gate and up have input size 2,048. A down projection of input size 1,408 leaves remainder 128 at the default width 256. A down projection reaching this helper with the dimensions of Table 2 will raise an exception. The 128-wide GPTQ groups do not control this test. A compatible Walsh width such as 128 satisfies this particular divisibility check. The repository was left unchanged.

For compatible shapes, with `P` denoting the combined permutation and rotation, the code transforms both operands.

[tileq/quantizer/scalar_quant_utils_lora.py, L126–L127](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L126-L127)

```python
        res = res @ PD_rot
        H = PD_rot.T @ H @ PD_rot
```

This gives the correct curvature for errors in the transformed basis. The routine adds 1% of the mean diagonal and constructs the upper Cholesky factor of the inverse, with a small regularized symmetric retry on failure ([tileq/quantizer/scalar_quant_utils_lora.py, L133–L145](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L133-L145)).

The scalar quantizer refits at every group boundary on the current transformed residual ([tileq/quantizer/scalar_quant_utils_lora.py, L147–L168](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L147-L168)). It includes zero in the row extrema, substitutes `[−1,1]` for a zero row and uses an unsigned two-bit range. It searches 90 shrink factors from 1 down to 0.11 ([tileq/quantizer/quantizer.py, L158–L173](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/quantizer.py#L158-L173), [tileq/quantizer/quantizer.py, L181–L207](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/quantizer.py#L181-L207)). The flag named `mse` actually selects the smallest sum of absolute errors raised to **2.4**. The candidate step is the shrunken range divided by three.

[tileq/quantizer/quantizer.py, L215–L223](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/quantizer.py#L215-L223)

```python
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
```

The quantizer returns decoded floating-point values via `scale × (clamp(round(w/scale) + zero, 0, 3) − zero)` ([tileq/quantizer/quantizer.py, L122–L132](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/quantizer.py#L122-L132), [tileq/quantizer/quantizer.py, L238–L244](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/quantizer.py#L238-L244)). Each column error is normalized by the inverse-Cholesky diagonal. The trailing columns of the block are updated immediately, and later blocks receive the accumulated update ([tileq/quantizer/scalar_quant_utils_lora.py, L171–L178](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L171-L178)).

**Vector alternative.** Changing the method switches to the separate GPTVQ driver. Three bits select dimension two and group argument 32,768. Other widths select dimension four and 65,536. Its configuration requests 256 columns per group, Mahalanobis initialization, ten KMeans iterations and eight-bit codebooks ([tileq/quantizer/vector_quant_utils_lora.py, L467–L490](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/vector_quant_utils_lora.py#L467-L490)). The driver disables Hessian-weighted *lookups* while retaining vector error feedback from the inverse factor ([tileq/quantizer/vector_quant_utils_lora.py, L505–L525](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/vector_quant_utils_lora.py#L505-L525), [tileq/quantizer/vector_quant_utils_lora.py, L307–L341](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/vector_quant_utils_lora.py#L307-L341)). It too reconstructs a dense weight ([tileq/quantizer/vector_quant_utils_lora.py, L348–L353](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/vector_quant_utils_lora.py#L348-L353)).

## 6. Distinguish the saved model from the factor storage estimate

The scalar routine rotates the decoded residual back, casts both terms to the original dtype, adds the correction and replaces the weight.

[tileq/quantizer/scalar_quant_utils_lora.py, L182–L187](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L182-L187)

```python
        Q = Q.reshape(self.layer.weight.shape)

        Q = (Q @ PD_rot.T)
        QR = Q.to(self.layer.weight.data.dtype) + lora.to(self.layer.weight.data.dtype)
        
        self.layer.weight.data = QR
```

After all regular projections change, the block runs again. Its updated outputs feed the next block's Hessian pass ([tileq/quantizer/scalar_quant_utils_lora.py, L308–L329](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/quantizer/scalar_quant_utils_lora.py#L308-L329)). Thus the first pass computes low-rank factors using original upstream states, while later residual fits see previously quantized blocks.

The caller saves the ordinary model and tokenizer ([tileq/run_quantize.py, L209–L212](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L209-L212)). The separate `WR` list, placements and packed two-bit codes are absent from that save. The WikiText evaluator uses ordinary pretrained loading, evaluates decoder blocks in order, then applies the final norm, head and shifted cross-entropy ([eval/evaluation.py, L10–L26](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/eval/evaluation.py#L10-L26), [eval/evaluation.py, L97–L129](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/eval/evaluation.py#L97-L129), [eval/evaluation.py, L175–L189](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/eval/evaluation.py#L175-L189)). The shell uses the save directory for that evaluator but the input base directory for the other task commands and a final removal operation ([example/tileq.sh, L32–L40](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/example/tileq.sh#L32-L40), [example/tileq.sh, L49–L57](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/example/tileq.sh#L49-L57)). Distinct directories therefore have different effects on what is evaluated or removed.

[§3.3, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=6) discusses the storage of a factored representation. The runner computes a theoretical count based on the requested bit widths ([tileq/get_scale_quant.py, L238–L242](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/get_scale_quant.py#L238-L242), [tileq/run_quantize.py, L215–L221](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/tileq/run_quantize.py#L215-L221)). It counts `r(Mo + Ni)` factor entries, whereas the sliced factors above have `r(Mi + No)`. These coincide for square grids. The count also omits the per-expert inverse scales, placements and singular values. It cannot establish the serialized size of the dense checkpoint.

## 7. Follow the compact inference operation independently

[§3.2, Fig. 2 and Eqs. (14)–(16), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=5) split the quantized and low-rank contributions. The dedicated benchmark ([README.md, L63–L70](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/README.md#L63-L70), [Inference/inference_bench.py, L575–L581](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/inference_bench.py#L575-L581)) constructs random factors, inputs, selected experts and routing weights, with a sequential position table for all `M × N` cells ([Inference/tileq_mlp.py, L6–L20](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L6-L20), [Inference/inference_bench.py, L139–L176](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/inference_bench.py#L139-L176)). For the first Qwen example this draws from 64 positions despite the model configuration listing 60 regular experts ([Inference/inference_bench.py, L355–L384](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/inference_bench.py#L355-L384)). It does not load the fitted correction.

The unoptimized helper repeats the projected tensor over columns, places weighted slices in an initially zero accumulator and sums the row results ([Inference/tileq_mlp.py, L24–L68](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L24-L68)). Its `self.out_features` attribute is not initialized by the displayed constructor. The active `forward` instead projects once and gathers the selected tile rows using the position table ([Inference/tileq_mlp.py, L71–L87](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L71-L87)).

[Inference/tileq_mlp.py, L89–L97](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L89-L97)

```python
        if routing_weights!=None:
            selected_vals = selected_vals * routing_weights.unsqueeze(-1)


        # 6. y_idx: (bs, topk) → expand to (bs, topk, rank)
        y_idx_exp = y_idx.unsqueeze(-1).expand(bs, topk, self.rank)  # (bs, topk, rank)
        # Initialize accumulator: (bs, col, rank)
        x_weight_sum_3d = torch.zeros(bs, self.col, self.rank, dtype=x.dtype, device=device)
        x_weight_sum_3d.scatter_add_(dim=1, index=y_idx_exp, src=selected_vals)
```

The scatter adds contributions sharing a column. Flattening `[B,N,r]` and multiplying by the reordered right factors realizes the compact sum of Eq. (16) ([Inference/tileq_mlp.py, L98–L102](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L98-L102)). For a single map and consistent factor layout the work is the two dense products plus one weighted rank-sized update per route, corresponding to [Eq. (18), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26c/gu26c.pdf#page=6).

Three details limit the inference comparison.

- **Layout.** The fitted input factors are contiguous blocks of `i` rows per tile. The benchmark uses a plain `view(i,M r)` on `[Mi,r]` ([Inference/tileq_mlp.py, L77–L79](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L77-L79)). With `M=i=2` and rank one, rows `[a,b,c,d]` become `[[a,b],[c,d]]`. Preserving the fitted block order requires `[[a,c],[b,d]]`. Its single-linear reference uses the same view ([Inference/element_wise_mlp.py, L73–L74](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/element_wise_mlp.py#L73-L74), [Inference/element_wise_mlp.py, L92–L111](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/element_wise_mlp.py#L92-L111), [Inference/inference_bench.py, L333–L351](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/inference_bench.py#L333-L351)), so that comparison cannot detect a missing layout conversion.
- **Scaling and placement.** The benchmark signature contains no per-expert `Dₖ⁻¹` and passes one position table to all three projections. Two experts in the same tile row can have different input scales in the fit. The source shows no conversion that absorbs both into the same row factor.
- **Nonlinearity.** The benchmark sums gate and up contributions before applying the activation and multiplication. Only the down projection receives routing weights.

[Inference/tileq_mlp.py, L134–L137](https://github.com/grysgreat/TileQ/blob/4b9df16eaaddf77bb3063513b66698094e0cb6ad/Inference/tileq_mlp.py#L134-L137)

```python
    def forward(self, x, routing_weights, selected_experts, Lpositions):
        gate_out = self.gate_proj(x, selected_experts = selected_experts, Lpositions = Lpositions)
        up_out = self.up_proj(x, selected_experts = selected_experts, Lpositions = Lpositions)
        return self.down_proj(self.act_fn(gate_out) * up_out, routing_weights = routing_weights, selected_experts = selected_experts, Lpositions = Lpositions)
```

In general, activating a sum and multiplying by another sum introduces cross-expert terms that are absent when each expert computes its own gated MLP before routing. The single-linear check does not establish equality for this nonlinear block or its combination with the quantized residual. These conclusions concern the pinned implementation and independent shape arithmetic. No downloaded program, model or benchmark was executed.
