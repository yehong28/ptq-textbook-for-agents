# 268 · RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf) · [Sakuraaa0/RaBitQCache at `02e486d417eb43b0af3b76607fff61aba83bd0a3`](https://github.com/Sakuraaa0/RaBitQCache/tree/02e486d417eb43b0af3b76607fff61aba83bd0a3)

## Separate the selection experiment from packed serving

[Algorithms 1 and 2, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=4) use a small binary index over centered keys to estimate attention. The estimates determine which original KV pairs to read. Two releases in this tree implement different parts of that specification. The LongBench runner in [README.md L44–54](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/README.md#L44-L54) passes an algorithm file to the prediction script ([benchmark/scripts/run_longbench.sh L65–71](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/benchmark/scripts/run_longbench.sh#L65-L71), [benchmark/LongBench/pred.py L291–301](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/benchmark/LongBench/pred.py#L291-L301)). The separate efficiency tree contains the packed query-key product and a CUDA threshold search.

[benchmark/configs/configs_rabitq/rabitq_0.65.json L6–18](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/benchmark/configs/configs_rabitq/rabitq_0.65.json#L6-L18)

```json
  "selector": {
    "type": "rabitq",
    "quantize_interval": 128,
    "top_p": 0.65
  },
  "weight_estimator": {
    "type": "none"
  },
  "weight_pruner": {
    "type": "none"
  },
  "use_estimated_weights_in_attn": false,
  "skip_first_two_layers": true
```

The requested interval is 128 and the cumulative target is 0.65. The predictor resets the global state per example ([benchmark/LongBench/pred.py L125–129](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/benchmark/LongBench/pred.py#L125-L129)). The attention implementation imports the centered selector ([rabitqcache/pyimpl/attention.py L43–44](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/attention.py#L43-L44)) and uses its arguments at [rabitqcache/pyimpl/attention.py L438–445](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/attention.py#L438-L445). Skipping the first two layers governs selection during decode. The prefill routine checks the selector type directly.

## Fit centers and generate the random basis

The cache receives the original KV heads before the selector expands them ([rabitqcache/pyimpl/attention.py L285–299](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/attention.py#L285-L299)). For prefill indexing the implementation repeats those keys to the query-head count. This is significant for the physical size of the Python representation.

[rabitqcache/pyimpl/attention.py L319–331](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/attention.py#L319-L331)

```python
        # RabitQ: Train and quantize in prefill stage (needs expanded heads)
        if self.state.selector == IndexSelectorType.RABITQ:
            from .rabitq import get_rabitq_state
            rabitq_state = get_rabitq_state(
                self.state.selector_args.get("quantize_interval", 512)
            )
            # Expand KV for RaBitQ operations
            key_states_expanded = repeat_kv(key_states, self.num_key_value_groups).contiguous()
            # Train centroids using prefill data for this layer
            if self.layer_id not in rabitq_state.is_trained or not rabitq_state.is_trained[self.layer_id]:
                rabitq_state.train(query_states, key_states_expanded, self.layer_id)
            # Quantize prefill keys for this layer
            rabitq_state.quantize_initial_keys(key_states_expanded, self.layer_id)
```

[Algorithm 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=4) subtracts a key centroid and encodes signs after an orthogonal rotation. The Python state draws a Gaussian matrix and uses the orthogonal factor of a QR decomposition ([rabitqcache/pyimpl/rabitq.py L75–83](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L75-L83)). It fits separate query and key centroids per head, pooling the prompt and batch dimensions. The last scalar below is useful when restoring the original inner product.

[rabitqcache/pyimpl/rabitq.py L86–96](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L86-L96)

```python
            q_reshaped = query_states.transpose(1, 2).reshape(bs * prefill_len, num_heads, head_dim)
            k_reshaped = key_states.transpose(1, 2).reshape(bs * prefill_len, num_heads, head_dim)

            # Compute per-head centroids: [num_heads, head_dim] - stay on layer's GPU
            self.q_centroids[layer_id] = q_reshaped.mean(dim=0)  # [num_heads, head_dim]
            self.k_centroids[layer_id] = k_reshaped.mean(dim=0)  # [num_heads, head_dim]

            # Compute per-head dot products: [num_heads]
            self.cq_dot_ck[layer_id] = (self.q_centroids[layer_id] * self.k_centroids[layer_id]).sum(dim=-1)

            self.is_trained[layer_id] = True
```

The helpers use row vectors. `inv_rotation` applies $P^\top$ and `rotation` applies $P$ ([rabitqcache/pyimpl/rabitq.py L51–59](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L51-L59)). The encoder forms a centered key $z=k-c_k$, stores its norm and constructs the normalized reference direction $u=z/\|z\|$ with a small stabilizer ([rabitqcache/pyimpl/rabitq.py L123–134](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L123-L134)).

[rabitqcache/pyimpl/rabitq.py L137–147](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L137-L147)

```python
        Krc_rotated = self.inv_rotation(Krc, layer_id)  # [bs, num_heads, batch_size, head_dim]

        # Quantize to 1-bit (sign-based quantization) - on rotated data
        Xbarb = (Krc_rotated > 0).to(torch.int8)  # [bs, num_heads, batch_size, head_dim]

        # Reconstruct with forward rotation (like Faiss: rotation((2*Xbarb-1)/sqrt(d)))
        Kbar_unrotated = (2 * Xbarb.float() - 1) / math.sqrt(head_dim)
        Kbar = self.rotation(Kbar_unrotated, layer_id)  # Apply forward rotation

        # Compute <o, obar> with rotated reconstruction
        o_Kbar = (K * Kbar).sum(dim=-1)  # [bs, num_heads, batch_size]
```

Multiplying a nonzero vector by its positive inverse norm cannot change its signs, so the sign extraction can rotate the unnormalized key. Exact zero maps to a zero bit. The signed vector has components $\pm1/\sqrt d$. Its rotation back gives the proxy direction used in the alignment $\alpha=u\cdot\bar u$.

[rabitqcache/pyimpl/rabitq.py L151–159](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L151-L159)

```python
        cq_dot_kr = (keys_to_quantize * q_centroid.view(1, num_heads, 1, head_dim)).sum(dim=-1)  # [bs, num_heads, batch_size]

        # Store quantized data on GPU (same device as the layer) for speed
        self.quantized_data[layer_id]['codes'].append(Xbarb)
        self.quantized_data[layer_id]['norms'].append(K_norms)
        self.quantized_data[layer_id]['o_Obar'].append(o_Kbar)
        self.quantized_data[layer_id]['cq_dot_kr'].append(cq_dot_kr)

        self.num_quantized_tokens[layer_id] = end_idx
```

The state stores the norm, alignment and $c_q\cdot k$ in addition to indicators. A binary alphabet in an int8 Python tensor costs a byte per coordinate. Bit packing occurs in the other implementation discussed below.

## Establish which positions can compete

The initial protected region and the trailing buffer are separate from the scored region. Prefill skips the first 128 and includes even an incomplete final batch in the index.

[rabitqcache/pyimpl/rabitq.py L170–179](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L170-L179)

```python
        total_seq_len = key_states.shape[2]

        # Quantize from [quantize_interval, total_seq_len) in batches
        # First quantize_interval tokens are always selected, no need to quantize
        start = self.quantize_interval

        while start < total_seq_len:
            end = min(start + self.quantize_interval, total_seq_len)
            self.quantize_keys_batch(key_states, layer_id, start, end)
            start = end
```

Decode instead waits for a full new interval.

[rabitqcache/pyimpl/rabitq.py L190–204](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L190-L204)

```python
        if layer_id not in self.num_quantized_tokens:
            # Should not happen - quantize_initial_keys should be called first in prefill
            return

        total_seq_len = key_states.shape[2]
        num_already_quantized = self.num_quantized_tokens[layer_id]

        # Check if we have accumulated enough new tokens for a new batch
        if total_seq_len >= num_already_quantized + self.quantize_interval:
            # Quantize new complete batches
            start = num_already_quantized
            while start + self.quantize_interval <= total_seq_len:
                end = start + self.quantize_interval
                self.quantize_keys_batch(key_states, layer_id, start, end)
                start = end
```

For a prompt of length 300 the indexed interval is $[128,300)$. With 127 additional positions the right boundary remains 300. At 428 total tokens it advances to 428. The start need not be an absolute multiple of 128 after the initial prefill. The selector always keeps the initial interval and any positions after the last indexed one ([rabitqcache/pyimpl/rabitq.py L351–384](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L351-L384)).

There is a short-prompt edge case. The per-layer counter is initialized inside the batch encoder ([rabitqcache/pyimpl/rabitq.py L107–114](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L107-L114)). A prefill of at most 128 positions never enters the batch loop. For a fresh state with no counter, the decode updater returns early and the selector uses 128 as the default boundary. The growing tail can consequently stay fully selected.

## Restore the dot product in the Python path

[Equation 2, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=3) separates the centered product from the centroid terms. The Python query retains its magnitude during rotation.

[rabitqcache/pyimpl/rabitq.py L249–257](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L249-L257)

```python
        # Process query with per-head centroid
        # q_centroid: [num_heads, head_dim] -> [1, num_heads, 1, head_dim]
        Qrc = query_states - q_centroid.view(1, num_heads, 1, head_dim)

        # Apply inverse rotation to query (like Faiss: inv_rotation(Q))
        Qrc_rotated = self.inv_rotation(Qrc, layer_id)  # [bs, num_heads, 1, head_dim]

        # Use rotated query directly (no quantization)
        qbar = Qrc_rotated  # [bs, num_heads, 1, head_dim]
```

[rabitqcache/pyimpl/rabitq.py L260–267](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L260-L267)

```python
        Kbar_unrotated = (2 * codes.float() - 1) / math.sqrt(head_dim)  # [bs, num_heads, quantized_seq_len, head_dim]

        # Compute dot product: qbar · Kbar_unrotated (both in rotated space)
        xbar_qbar = (qbar.unsqueeze(3) * Kbar_unrotated.unsqueeze(2)).sum(dim=-1)  # [bs, num_heads, 1, quantized_seq_len]

        # Debias the 1-bit reconstruction magnitude (Faiss / RabitQ: <obar, q> / <obar, o>)
        # This estimates <Qrc, Krc / ||Krc||> (query is NOT normalized here).
        q_dot_k_unit = xbar_qbar / (o_Kbar.unsqueeze(2) + 1e-8)
```

This estimates the inner product of the centered query with the unit key direction, correcting for alignment. Multiplying by the stored key norm restores the scale. Expanding $(q-c_q)\cdot(k-c_k)$ explains the other three terms and their signs.

[rabitqcache/pyimpl/rabitq.py L271–280](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L271-L280)

```python
        qr_dot_ck = (query_states * k_centroid.view(1, num_heads, 1, head_dim)).sum(dim=-1, keepdim=True)  # [bs, num_heads, 1, 1]

        # Complete inner product formula (per-head cq_dot_ck)
        # <q_r, k_r> = <q_r-c_q, k_r-c_k> + q_r·c_k + c_q·k_r - c_q·c_k
        # and <q_r-c_q, k_r-c_k> = ||k_r-c_k|| * <Qrc, (k_r-c_k)/||k_r-c_k||>.
        # cq_dot_ck: [num_heads] -> [1, num_heads, 1, 1]
        inner_product = (norms.unsqueeze(2) * q_dot_k_unit
                        + qr_dot_ck
                        + cq_dot_kr.unsqueeze(2)
                        - cq_dot_ck.view(1, num_heads, 1, 1))
```

The result includes query magnitude already. Multiplying by a second query norm here would distort the softmax temperature. Algorithm 2 explicitly quantizes the query to four bits. The Python branch retains floating queries and therefore omits that source of error.

## Test what the cumulative threshold means

Only the middle region enters the approximate softmax ([rabitqcache/pyimpl/rabitq.py L381–389](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L381-L389)). The probability target thus excludes both protected intervals. The Python code sorts probabilities and compares the inclusive prefix sum to the target.

[rabitqcache/pyimpl/rabitq.py L392–401](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L392-L401)

```python
            sorted_probs, sorted_indices = torch.sort(quantized_probs, dim=-1, descending=True)

            # Compute cumulative probabilities
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

            # Find tokens that contribute to top-p mass
            top_p_mask = cumsum_probs <= top_p

            # Always include at least one token (the one with highest probability)
            top_p_mask[:, :, :, 0] = True
```

Scattering restores time order ([rabitqcache/pyimpl/rabitq.py L403–408](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/rabitq.py#L403-L408)). For probabilities $(0.50,0.30,0.20)$ and target 0.65, cumulative sums are $(0.50,0.80,1.00)$. The rule keeps only the first item, for mass 0.50. For a dominant first item of 0.80 the forced inclusion alone exceeds the target. This differs from the smallest set covering the target described in [§3.3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=4).

The LongBench attention path computes full query-key scores before it calls the selector.

[rabitqcache/pyimpl/attention.py L382–392](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/attention.py#L382-L392)

```python
    # Compute full attention weights, which is OK (will not OOM) for decode
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(
        self.head_dim
    )

    # torch.set_printoptions(profile="full")
    # print(f"Layer {self.layer_id}, Real Weights: ", attn_weights)

    start_layer = 2 if self.state.skip_first_two_layers else 0

    if self.layer_id >= start_layer:
```

Estimated weights are disabled by the recipe. The code masks the original logits, normalizes in FP32 and multiplies by the value tensor ([rabitqcache/pyimpl/attention.py L505–524](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/rabitqcache/pyimpl/attention.py#L505-L524)). A sparse Boolean mask on this path establishes the selected set. It does not establish that unselected keys were skipped during the first product.

## Trace the alternative packed product

The vLLM backend preprocesses queries through a fused or compiled routine ([RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py L1843–1882](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py#L1843-L1882)). It loads packed key signs and correction terms and passes them to the custom operator ([RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py L1887–1911](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py#L1887-L1911)). The entry point checks divisibility by 32 and launches the warp kernel ([RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L538–561](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L538-L561), [RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L575–595](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L575-L595)). The inner loop reads query codes in byte lanes while extracting binary coordinates from 32-bit words ([RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L190–221](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L190-L221)).

[RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L225–235](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L225-L235)

```cuda
    const float delta_val = delta_ptr[head];
    const float v_l_val = v_l_ptr[head];
    const float sum_q_val = sum_q_ptr[head];
    const float sum_x_val = sum_x_ptr[head];

    const float term1 = 2.f * delta_val * static_cast<float>(inner_product);
    const float term2 = 2.f * v_l_val * sum_x_val;
    const float term3 = -delta_val * sum_q_val;
    const float term4 = -static_cast<float>(head_size) * v_l_val;

    const float x_bar_dot_q = term1 + term2 + term3 + term4;
```

The four terms expand $\sum_i(2x_i-1)(\Delta q_i+v_l)$ with the supplied scaling conventions. The kernel guards its alignment denominator, restores both norms and adds the centroid corrections. This particular kernel reduces the score by maximum over its head loop ([RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L188–193](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L188-L193)).

[RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L237–252](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L237-L252)

```cuda
    float denom = k_bar_ptr[head];
    if (fabsf(denom) < denom_eps) {
      denom = denom >= 0.f ? denom_eps : -denom_eps;
    }

    const float approx_kq = x_bar_dot_q / denom;

    float score = q_norm_ptr[head] * key_norm_ptr[head] * approx_kq;
    score += qr_dot_ck_ptr[head] + cq_dot_kr_ptr[head] - cq_dot_ck[head];

    if (score > max_score) {
      max_score = score;
    }
  }

  scores_out[token_idx * num_quantized + kv_idx] = max_score;
```

## Locate the two-pivot search

The efficiency backend dispatches the CUDA probability mask when the top-p argument is present ([RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py L1918–1928](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/vllm/v1/attention/backends/rabitq.py#L1918-L1928)). The discussion on [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26al/li26al.pdf#page=5) describes the search. The detailed Algorithm 3 belongs to the appendix. The kernel starts with zero and the maximum probability as bounds ([RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L786–798](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L786-L798)).

[RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L799–803](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L799-L803)

```cuda
  do {
    double pivot_0 = (high + 2 * low) / 3;
    double pivot_1 = (2 * high + low) / 3;

    float aggregate_gt_pivot_0 = 0, aggregate_gt_pivot_1 = 0;
```

Each pivot receives the sum of probabilities strictly above it ([RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L815–837](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L815-L837)). As the threshold rises this sum decreases. The lower endpoint is kept on the side with sufficient mass.

[RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L858–868](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L858-L868)

```cuda
    if (aggregate_gt_pivot_1 >= p) {
      low = pivot_1;
      sum_low = aggregate_gt_pivot_1;
    } else if (aggregate_gt_pivot_0 >= p) {
      low = pivot_0;
      high = min(pivot_1, max_le_high);
      sum_low = aggregate_gt_pivot_0;
    } else {
      high = min(pivot_0, max_le_high);
    }
  } while (min_gt_low != max_le_high);
```

[RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu L877–883](https://github.com/Sakuraaa0/RaBitQCache/blob/02e486d417eb43b0af3b76607fff61aba83bd0a3/RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu#L877-L883)

```cuda
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      uint32_t idx = (i * BLOCK_THREADS + tx) * VEC_SIZE + j;
      if (idx < d) {
        mask[row_idx * d + idx] = (probs_vec[j] > low);
      }
    }
```

For the three distinct probabilities above this rule targets the first two items. Equal probabilities at the boundary can enter together. Thus a shared parameter name across releases does not guarantee matching masks. Both examples are arithmetic traces. The full model, serving backend and CUDA kernels were not run.
