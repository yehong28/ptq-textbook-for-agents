# TaSQ | Where does the key transformation execute?

**Anonymous authors.** *Tailoring the Quantization Space for 1-Bit KV Cache Compression*, ICLR 2027 submission. [Paper](https://openreview.net/pdf?id=lWUM9JOGww) · [Archived text](https://openreview.net/pdf?id=lWUM9JOGww) · [Pinned source](https://github.com/mscheong01/TaSQ/tree/28532bc03266a87c4e079e2c3da52dab257c115a)

TaSQ changes the coordinates in which a vector quantizer compares keys. The paper uses future queries to estimate which directions matter, pools a scale across heads and groups correlated rotary pairs. The release exposes three distinct representations of the same key. A Qwen layer produces a normalized key before rotary position embedding (RoPE). The cache writer transforms that key. The decode kernel reads a codeword whose channel weighting has already been undone. Identifying those boundaries explains the cost of each operation.

**Source boundary.** The checkout is `ptq/codebases/git-clones/mscheong01/TaSQ/28532bc03266a87c4e079e2c3da52dab257c115a` at commit `28532bc03266a87c4e079e2c3da52dab257c115a`. The trace follows the README's Qwen3-4B general evaluation with default calibration and one tensor-parallel rank.

## 1. Two commands choose the data and the cache policy

[README.md, L69–L70](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/README.md#L69-L70) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```bash
./experiments/build/build_artifacts.sh Qwen/Qwen3-4B tasq
./experiments/non_reasoning_bench/scripts/qwen3_4b__gsm8k.sh tasq
```

**Main body.** Section 5.1 ([p. 6](https://openreview.net/pdf?id=lWUM9JOGww#page=6), [p. 7](https://openreview.net/pdf?id=lWUM9JOGww#page=7)) distinguishes greedy general evaluation from sampled reasoning. The build wrapper forwards the selected arm to the bundle builder ([experiments/build/build_artifacts.sh, L9–L15](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/experiments/build/build_artifacts.sh#L9-L15)). Its defaults are 64 windows of 2,048 tokens, 16 from code, seed zero, groups of eight and ten index bits ([config.sh, L39–L57](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/config.sh#L39-L57)). For the coordinate fit, the sampler draws 48 random windows from concatenated GPQA Main questions, explanations and correct answers and 16 from the first 300 streamed CodeParrot Clean records. Each call resets the random seed ([codebooks/make_tasq.py, L64–L68](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L64-L68), [codebooks/make_tasq.py, L98–L106](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L98-L106)).

The GSM8K wrapper picks the chain-of-thought task, the common runner sets `SHORT_TASKS`, and the sweep translates `tasq` to the VQ engine with separate K and V bundles, pre-RoPE storage and FP16 scales ([experiments/non_reasoning_bench/scripts/qwen3_4b__gsm8k.sh, L4–L6](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/experiments/non_reasoning_bench/scripts/qwen3_4b__gsm8k.sh#L4-L6), [experiments/common.sh, L190–L201](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/experiments/common.sh#L190-L201), [scripts/run_sweep.sh, L46–L61](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/scripts/run_sweep.sh#L46-L61), [scripts/run_sweep.sh, L104–L109](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/scripts/run_sweep.sh#L104-L109)).

[config.sh, L115–L121](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/config.sh#L115-L121) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```bash
if [[ "$REASONING" == "1" ]]; then
  PREFIX_TOKENS="${PREFIX_TOKENS:-64}"
  RECENT_TOKENS="${RECENT_TOKENS:-256}"
else
  PREFIX_TOKENS="${PREFIX_TOKENS:-0}"
  RECENT_TOKENS="${RECENT_TOKENS:-64}"
fi
```

These overrides matter. The short run retains 64 recent tokens at high precision and no mandatory prefix. Reasoning keeps the first 64 and most recent 256. The server's standalone fallbacks would otherwise obscure this distinction ([scripts/serve_method.sh, L100–L107](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/scripts/serve_method.sh#L100-L107), [scripts/serve_method.sh, L119–L136](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/scripts/serve_method.sh#L119-L136)).

## 2. Query statistics define the channel metric

**Main body.** Section 4.1, Equation (1) ([p. 4](https://openreview.net/pdf?id=lWUM9JOGww#page=4)), takes the diagonal of a second moment in each key's pre-RoPE coordinates, averaged over causally valid query–key pairs. This differs from an unconditional mean of squared post-RoPE queries. A key at position p can be read only by queries at t ≥ p, and each rotary pair mixes two query coordinates.

The builder runs `make_tasq.py` when the transform file is missing ([codebooks/build_bundles.sh, L159–L169](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_bundles.sh#L159-L169)). Projection hooks apply Qwen's query and key norms before collecting the unrotated outputs ([codebooks/make_tasq.py, L153–L173](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L153-L173)). After rotating Q and averaging over query heads sharing a KV head, each token contributes two moments.

[codebooks/make_tasq.py, L210–L213](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L210-L213) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            d_t = (qt ** 2).sum(1) / NREP                                 # (NKV, T, D)
            x_t = (qt[..., :HALF] * qt[..., HALF:]).sum(1) / NREP         # (NKV, T, HALF)
            Sd = torch.flip(torch.cumsum(torch.flip(d_t, [1]), 1), [1])   # suffix sums over t
            Sx = torch.flip(torch.cumsum(torch.flip(x_t, [1]), 1), [1])
```

At position p the suffix contains exactly the eligible queries. Squared cosines and sines weight the two diagonal moments, and a signed cross term accounts for their mixing. The denominator accumulates T(T+1)/2 for each window. A direct first-head calculation checks the optimized expression ([codebooks/make_tasq.py, L214–L238](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L214-L238)).

[codebooks/make_tasq.py, L246–L249](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L246-L249) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
basis = (mkc_num / mkc_den).cpu().numpy()                                 # (L, NKV, D)
weps = np.clip(basis.max(-1, keepdims=True) * 1e-6, 1e-30, None)
Wsqrt = np.sqrt(np.clip(basis, weps, None)
                / np.clip(basis, weps, None).mean(-1, keepdims=True))     # mean(w^2) = 1
```

The script floors the moment at a millionth of the largest coordinate within the head, subject to an absolute lower bound. Its square-root multiplier has mean square one within each head. That normalization can change relative head amplitudes because the next scale spans several heads.

## 3. Pool the token, then match whole rotary pairs

**Main body.** Sections 4.2–4.3 ([p. 4](https://openreview.net/pdf?id=lWUM9JOGww#page=4), [p. 5](https://openreview.net/pdf?id=lWUM9JOGww#page=5)) use one weighted RMS per token and a determinant cost for grouping. A second pass accumulates centered covariance after the shared normalization ([codebooks/make_tasq.py, L263–L281](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L263-L281)).

[codebooks/make_tasq.py, L266–L269](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L266-L269) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            k = buf[(li, "k")].double()                                   # (NKV, T, D)
            kw = k * Wt[li].unsqueeze(1)                                  # [W]  k^w
            s = kw.pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-8)   # (1,T,1)
            z = kw / s                                                    # [N]  k^wn
```

The two reduced axes are KV heads and features. For matching, however, each head gets its own covariance. A candidate union of d coordinates costs exp(log det(Σ + εI)/d). The ridge is 0.0001 times the head's mean variance with a numerical floor. A nonpositive determinant receives infinite cost ([codebooks/make_tasq.py, L284–L291](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L284-L291), [codebooks/make_tasq.py, L313–L324](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L313-L324)).

[codebooks/make_tasq.py, L304–L308](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L304-L308) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
        for i, j in itertools.combinations(range(n), 2):
            G.add_edge(i, j, weight=det_cost(S, units[i] + units[j], eps))
        m = nx.min_weight_matching(G, weight="weight")
        assert len(m) == n // 2, "expected a perfect matching on a complete graph"
        units = [units[i] + units[j] for i, j in m]
```

The units begin as channel p and its partner p + D/2 ([codebooks/make_tasq.py, L294–L303](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/make_tasq.py#L294-L303)). Two rounds combine pairs into quartets and then octets. A minimum-weight perfect matching solves each round. The second round inherits the first round's choices, so this procedure does not globally optimize over all octet partitions. Preserving a pair within a group is necessary for local RoPE. Export additionally verifies that each pair remains adjacent and in the expected order ([codebooks/build_tasq_bundle.py, L91–L100](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_tasq_bundle.py#L91-L100)).

## 4. Which Fisher diagonal weights the fit?

**Main body.** Section 4.4 ([p. 6](https://openreview.net/pdf?id=lWUM9JOGww#page=6)) sums squared loss derivatives with respect to the final transformed coordinates and fits one weighted k-means problem per layer, head and group. The release first runs a separate gradient collection job. It wraps K and V linear layers to retain their outputs, computes language-model loss with the input IDs as labels, and saves squared gradients in place of the corresponding checkpoint weights ([codebooks/build_bundles.sh, L136–L144](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_bundles.sh#L136-L144), [third_party/kvquant/run_fisher.py, L215–L239](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/run_fisher.py#L215-L239), [third_party/kvquant/run_fisher.py, L365–L399](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/run_fisher.py#L365-L399)).

[third_party/kvquant/run_fisher.py, L379–L380](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/run_fisher.py#L379-L380) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            kgrad = (k_proj.act.grad ** 2).float().cpu()
            vgrad = (v_proj.act.grad ** 2).float().cpu()
```

The centroids see a different coordinate system. The calibration hooks apply the model's key norm, and the fit loads the learned permutation and channel weights ([third_party/kvquant/llama_simquant.py, L338–L352](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/llama_simquant.py#L338-L352), [third_party/kvquant/llama_simquant.py, L718–L741](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/llama_simquant.py#L718-L741)). The default head group comes from model metadata with a fallback of eight. The fitter applies the channel weights and divides by the pooled RMS rounded to FP16 with a 0.0001 floor. It then permutes the features and gradient statistics together ([codebooks/build_bundles.sh, L34–L44](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_bundles.sh#L34-L44), [third_party/kvquant/kvquant/simquant_module_quantizer.py, L506–L544](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/kvquant/simquant_module_quantizer.py#L506-L544)).

[codebooks/build_bundles.sh, L174–L175](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_bundles.sh#L174-L175) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```bash
  FISHER_NATIVE_COORD="${FISHER_NATIVE_COORD:-1}"
  fnc=(); [[ "$FISHER_NATIVE_COORD" != "0" ]] && fnc=(--fisher-native-coord)
```

[third_party/kvquant/kvquant/simquant_module_quantizer.py, L582–L587](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/kvquant/simquant_module_quantizer.py#L582-L587) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            if self.perm is not None:
                _w = _w[self._perm_idx.to(_w.device)]
            _w = _w.reshape(-1, self.c).clamp(min=1e-12)          # (n_groups, c)
            weight = (fisher / _w[:, None, :]).sum(dim=-1)        # (n_groups, n_tokens)
        else:
            weight = fisher.sum(dim=-1)                      # (n_groups, n_tokens)
```

[third_party/kvquant/kvquant/simquant_module_quantizer.py, L591–L593](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/kvquant/simquant_module_quantizer.py#L591-L593) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            ps = self._ptscale.to(weight.device).to(weight.dtype)          # (n_tokens, H)
            g_per_head = weight.shape[0] // ps.shape[1]
            weight = weight * (ps ** 2).T.repeat_interleave(g_per_head, dim=0)[:, :weight.shape[1]]
```

With `--ptnorm-weight` and the default native-coordinate switch ([codebooks/build_bundles.sh, L180–L189](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_bundles.sh#L180-L189)), a token contributes s² times the sum of raw gradient squares divided by the corresponding squared multipliers. This is the change of variables for a fixed scale and a diagonal map followed by a permutation. There is an additional boundary for Qwen3. The gradients are retained at the linear output before the model's key norm, whereas the fitting vectors include that norm. The scripts do not directly differentiate the loss with respect to the final fitted vectors. The code normalizes the weights by a common maximum and requests 2¹⁰ centroids ([third_party/kvquant/kvquant/simquant_module_quantizer.py, L599–L599](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/kvquant/simquant_module_quantizer.py#L599-L599), [third_party/kvquant/kvquant/simquant_module_quantizer.py, L650–L659](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/third_party/kvquant/kvquant/simquant_module_quantizer.py#L650-L659)).

## 5. The writer still executes a map

**Main body.** Section 4.4's runtime construction ([p. 6](https://openreview.net/pdf?id=lWUM9JOGww#page=6)) folds the key transform and query permutation into projection weights offline. The export command instead produces two cache bundles ([codebooks/build_bundles.sh, L202–L208](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_bundles.sh#L202-L208)). For row-vector inputs the following matrix gathers coordinates in the fitted order after weighting.

[codebooks/build_tasq_bundle.py, L106–L110](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_tasq_bundle.py#L106-L110) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            P = torch.zeros(D, D, dtype=torch.float64)
            P[perm, torch.arange(D)] = 1.0
            fwd = torch.diag(w) @ P
            k_forward[l, h] = fwd
            k_inverse[l, h] = torch.linalg.inv(fwd)
```

The key bundle contains this map, its inverse, the per-group FP16 tables, frequency indices and flags for pooled scaling and permuted RoPE. The value bundle uses an identity transform and no token normalization ([codebooks/build_tasq_bundle.py, L113–L134](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_tasq_bundle.py#L113-L134), [codebooks/build_tasq_bundle.py, L138–L159](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/codebooks/build_tasq_bundle.py#L138-L159)). Qwen's pre-RoPE branch still executes the usual QKV projection and Q/K normalization. During decode it passes a rotated Q and the raw normalized K. Prefill uses rotated K for local attention and writes the raw version separately ([python/sglang/srt/models/qwen3.py, L294–L314](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/models/qwen3.py#L294-L314), [python/sglang/srt/models/qwen3.py, L315–L336](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/models/qwen3.py#L315-L336)).

[python/sglang/srt/mem_cache/unified_kv_pool.py, L945–L947](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L945-L947) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
                k_hp = vq_map_k(
                    cache_k, self._vq.forward[idx], self._vq.mean[idx]
                ).to(self.hp_dtype)
```

This is the nonidentity branch used in preparing the cache ([python/sglang/srt/mem_cache/unified_kv_pool.py, L934–L948](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L934-L948), [python/sglang/srt/mem_cache/unified_kv_pool.py, L964–L980](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L964-L980), [python/sglang/srt/mem_cache/unified_kv_pool.py, L1019–L1045](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L1019-L1045)). The server enables the fused K-map implementation by default ([scripts/serve_method.sh, L134–L145](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/scripts/serve_method.sh#L134-L145)). That kernel subtracts the mean, loads a head-specific matrix, and executes a dot product ([python/sglang/srt/mem_cache/vq_codebook.py, L373–L379](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L373-L379), [python/sglang/srt/mem_cache/vq_codebook.py, L452–L466](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L452-L466), [python/sglang/srt/mem_cache/vq_codebook.py, L409–L418](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L409-L418)). The transformation therefore runs during cache preparation in this path. Its fusion into one writer-side operation leaves a different cost profile from the paper's offline projection rewrite.

## 6. Ten bits per group, one scale per token

**Main body.** Table 1 ([p. 7](https://openreview.net/pdf?id=lWUM9JOGww#page=7)) reports 1.266/1.250 bits per K/V coordinate. The pool routes high-precision positions away from the quantized write, encodes the remaining rows, then stores their packed indices and scale. Aging rows use the same fused encoder when flush optimization is enabled ([python/sglang/srt/mem_cache/unified_kv_pool.py, L1194–L1227](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L1194-L1227), [python/sglang/srt/mem_cache/unified_kv_pool.py, L1285–L1296](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L1285-L1296), [python/sglang/srt/mem_cache/vq_codebook.py, L919–L935](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L919-L935)).

[python/sglang/srt/mem_cache/vq_codebook.py, L864–L867](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L864-L867) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
    if G == 8 and os.environ.get("SGLANG_VQ_ENCODE_DOT", "1") == "1":
        if pool_heads:
            scale = rf.pow(2).mean(dim=(2, 3)).sqrt().clamp_min(1e-8)
            scale = scale.unsqueeze(-1).expand(L, n, H).contiguous()
```

The inference RMS uses FP32 and a smaller floor than the fit. The score is the inner product with a centroid minus half its squared norm. Maximizing it gives the nearest centroid in squared Euclidean distance because the omitted input norm is independent of the candidate ([python/sglang/srt/mem_cache/vq_codebook.py, L875–L892](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L875-L892)).

[python/sglang/srt/mem_cache/vq_codebook.py, L811–L815](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L811-L815) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
        scores = tl.dot(x, tl.trans(c), allow_tf32=False) - csq[None, :]
        loc_val = tl.max(scores, axis=1)
        loc_arg = tl.argmax(scores, axis=1).to(tl.int32) + k0
        upd = loc_val > best_val
        best_idx = tl.where(upd, loc_arg, best_idx)
```

The temporary index can occupy 16 bits. For 16 groups per head the pool packs the 1,024-way choices as ten bits each, or five 32-bit words for 128 coordinates. Other group counts have an unpacked fallback ([python/sglang/srt/mem_cache/vq_codebook.py, L489–L493](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L489-L493), [python/sglang/srt/mem_cache/vq_codebook.py, L505–L527](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L505-L527), [python/sglang/srt/mem_cache/unified_kv_pool.py, L641–L651](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L641-L651), [python/sglang/srt/mem_cache/unified_kv_pool.py, L1182–L1192](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L1182-L1192)). The wide-group pool reserves one scale slot and collapses its head axis. Constant V scales broadcast from one base value ([python/sglang/srt/mem_cache/unified_kv_pool.py, L697–L714](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L697-L714), [python/sglang/srt/mem_cache/unified_kv_pool.py, L804–L811](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L804-L811), [python/sglang/srt/mem_cache/unified_kv_pool.py, L1130–L1158](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L1130-L1158), [python/sglang/srt/mem_cache/unified_kv_pool.py, L1166–L1179](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L1166-L1179)). With eight heads of width 128, K takes 10/8 + 16/(8 × 128) = 1.265625 bits per coordinate. V takes 10/8. These are compressed payload rates. Residual windows, tables, staging arrays and allocator overhead still consume memory.

## 7. Decode restores the score in the attention kernel

The K loader requests a separate decoder table ([python/sglang/srt/mem_cache/unified_kv_pool.py, L272–L281](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/unified_kv_pool.py#L272-L281), [python/sglang/srt/mem_cache/vq_codebook.py, L316–L318](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L316-L318)). It removes the channel weights once and recomputes the encoder table and norms from the rounded result.

[python/sglang/srt/mem_cache/vq_codebook.py, L346–L350](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/mem_cache/vq_codebook.py#L346-L350) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
    L, H, NG, K, G = vq.cb16.shape
    w5 = vq.w_perm.view(L, H, NG, 1, G)
    dec = (vq.cb16.to(torch.float32) / w5).to(torch.float16).contiguous()
    vq.cb16 = (dec.to(torch.float32) * w5).to(torch.float16).contiguous()
    vq.cb_sq = (0.5 * vq.cb16.to(torch.float32).pow(2).sum(-1)).contiguous()
```

The backend bypasses the ordinary Q map for `perm_rope` and selects the folded table ([python/sglang/srt/layers/attention/triton_backend.py, L2174–L2190](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_backend.py#L2174-L2190), [python/sglang/srt/layers/attention/triton_backend.py, L2238–L2254](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_backend.py#L2238-L2254)). For the ordinary Qwen query layout the wide-group kernel reads the two halves of each query at the saved frequency indices ([python/sglang/srt/layers/attention/triton_ops/decode_attention.py, L3718–L3735](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L3718-L3735), [python/sglang/srt/layers/attention/triton_ops/decode_attention.py, L3755–L3759](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L3755-L3759)). It unpacks the index, gathers its key pair, gets sine and cosine for the absolute position, skips another inverse weighting for a folded table, and rotates the two components ([python/sglang/srt/layers/attention/triton_ops/decode_attention.py, L3789–L3818](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L3789-L3818), [python/sglang/srt/layers/attention/triton_ops/decode_attention.py, L3857–L3900](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L3857-L3900)).

[python/sglang/srt/layers/attention/triton_ops/decode_attention.py, L3966–L3967](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L3966-L3967) · commit `28532bc03266a87c4e079e2c3da52dab257c115a`

```python
            qk = tl.dot(q1.to(tl.float16), tl.trans(k1).to(tl.float16))
            qk += tl.dot(q2.to(tl.float16), tl.trans(k2).to(tl.float16))
```

The shared scale multiplies the resulting score before attention scaling and masking ([python/sglang/srt/layers/attention/triton_ops/decode_attention.py, L3969–L3987](https://github.com/mscheong01/TaSQ/blob/28532bc03266a87c4e079e2c3da52dab257c115a/python/sglang/srt/layers/attention/triton_ops/decode_attention.py#L3969-L3987)). A scalar commutes with both rotation and dot product. This realizes the paper's fused score reconstruction even though the transformation at the cache writer occurs online.

**Verification limits.** The comparison follows source and defaults at the pinned revision. The rate calculation is analytical. Calibration data, generated bundles, numerical equality, device memory, kernel latency and benchmark scores were not independently reproduced. No downloaded code was run.
