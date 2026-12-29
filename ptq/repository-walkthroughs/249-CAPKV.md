# CAPKV | What makes a cache row worth retaining?

**Jiaming Yang et al.** *Rethinking KV Cache Eviction via a Unified Information-Theoretic Objective*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf) · [Pinned source tree](https://github.com/jiamingyy/CapKV/tree/cf9c89429a19cabb5ae44621c185ee74b1f7b89e). The local checkout is `ptq/codebases/git-clones/jiamingyy/CapKV/cf9c89429a19cabb5ae44621c185ee74b1f7b89e`.

Two computations in this repository use the word *capacity*. The eviction policy solves a linear system to assign one score to each candidate row. The logger computes determinants of whole groups of rows before and after eviction. The logger’s values never enter the score. That distinction matters when tracing the paper’s information-theoretic objective to an inference-time decision.

## The entry point and the limits of the release

[§3.1, Eq. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=3) starts with ordinary attention and an explicit budget B on retained pairs. In the README’s Qwen3-8B example, KVPress supplies a text-generation pipeline, a context and a separate question ([README.md, L51–L58](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/README.md#L51-L58)). The example requests removal of half of the cache.

[README.md, L61–L62](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/README.md#L61-L62)

```python
cap_press = CapPress(compression_ratio=0.5, record_capacity=True)
answer = pipe(context, question=question, press=cap_press)["answer"]
```

This call imports `CapPress` from the installed KVPress package. The local copy shows which pieces come from that package.

[cap_press.py, L11–L16](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L11-L16)

```python
from kvpress.presses.scorer_press import ScorerPress
from kvpress.utils import get_prerope_query_states


@dataclass
class CapPress(ScorerPress):
```

The checked-in class inherits `ScorerPress` alone. The diagnostic fields belong to `CapacityLoggerMixin` ([record_mixin.py, L11–L25](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L11-L25)). The README describes replacing the base hook and adding the mixin **before** the scorer in the inheritance list ([README.md, L33–L46](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/README.md#L33-L46)). The example’s `record_capacity` argument therefore presupposes an integrated class. Importing the local scorer by itself does not supply the logging implementation.

The release includes the scoring module, the revised hook and the logger. The inherited compression routine, pre-RoPE query utility and pipeline are external. In particular, the local base class leaves `compress` abstract ([base_press.py, L49–L57](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L49-L57), [base_press.py, L80–L87](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L80-L87)). The following trace distinguishes what this pin establishes from the top-k selection and gathering delegated to KVPress.

## Where the decision takes effect

The base context manager attaches the model’s rotary embedding to each participating attention module, skips Gemma3 sliding-window layers, registers forward hooks and removes them on exit ([base_press.py, L264–L279](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L264-L279)). A forward hook runs after attention has already produced its output. It takes the hidden states and cache for that layer, using the last cache position to distinguish prefill from subsequent steps.

[base_press.py, L199–L206](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L199-L206)

```python
        hidden_states = kwargs["hidden_states"]
        cache = kwargs["past_key_values"]
        cache_layer = cache.layers[module.layer_idx]
        q_len = hidden_states.shape[1]

        # Don't compress after pre-filling
        if kwargs["cache_position"][-1] > q_len:
            return output
```

For a zero-based prompt of length T the last position is T − 1, so the hook proceeds. A later single-token call with position greater than one returns early. The comparison is strict. A call whose last position equals the local input length still proceeds, which matters for short prompts or nonstandard chunking.

The hook extracts K and V and passes the original tensors to the first callback. It rebinds both names to the result of compression and passes the shorter pair to the second callback.

[base_press.py, L211–L216](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L211-L216)

```python
        self.pre_compression(module, hidden_states, keys, values, output[1], kwargs)

        keys, values = self.compress(module, hidden_states, keys, values, output[1], kwargs)

        # Call post_compression hook after compressing
        self.post_compression(module, hidden_states, keys, values, output[1], kwargs)
```

The resulting cache affects **future** attention. The hook returns the original layer output ([base_press.py, L224–L229](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L224-L229)). The score itself discards attention weights and extra keyword arguments ([cap_press.py, L247–L250](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L247-L250)). It can reconstruct the needed statistic from hidden states and cached vectors without receiving a materialized prompt attention matrix.

## From a channel model to one score per row

[§§3.2–3.3, Eqs. 2–4, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=3) treat the retained rows as fixed and the future query as random. The surrogate output is Y = U_C K_C q + ε. Under independent Gaussian noise, [Theorem 3.2, Eq. 5, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=4) gives a log determinant involving the query covariance and noise covariance. The query mean cancels in that model.

[§3.5, Eqs. 6–8 and Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=5) replace that objective with a tractable rule. Each token contributes wᵢvᵢvᵢᵀ to an identity-regularized matrix A. A value in a direction already well covered by other rows receives a small quadratic form vᵢᵀA⁻¹vᵢ. The weight wᵢ represents demand for that direction. The mean query returns here as a practical prior. The scorer estimates neither covariance from Eq. 5.

The release chooses a temperature of 5, a look-ahead of 512 positions, four protected sink tokens and ε = 10⁻⁶ ([cap_press.py, L59–L67](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L59-L67)). It rejects a cache no longer than the sink prefix, removes the prefix from both K and V and repeats KV heads to match the number of query heads.

[cap_press.py, L252–L260](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L252-L260)

```python
        keys_no_sink = keys[:, :, self.n_sink :]
        values_no_sink = values[:, :, self.n_sink :]

        bsz, num_key_value_heads, q_len, d = keys_no_sink.shape
        num_key_value_groups = module.config.num_attention_heads // num_key_value_heads

        # Repeat KV heads to attention-head space for query-aligned scoring.
        keys_rep = repeat_kv(keys_no_sink, num_key_value_groups)
        values_rep = repeat_kv(values_no_sink, num_key_value_groups)
```

This makes the matrix specific to each **query** head. Two heads sharing exactly the same value vectors can still give those vectors different weights.

## How the historical query prior changes

Equation 8 exponentiates a raw dot product with the historical mean. The code first removes sink hidden states and delegates the query projection to a KVPress utility ([cap_press.py, L84–L85](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L84-L85)). It requests the rotary angles for positions T through T + 511 using the original hidden-state length T ([cap_press.py, L106–L119](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L106-L119)). It constructs the signed half-swap and takes the elementwise mean of the resulting rotation matrices ([cap_press.py, L121–L137](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L121-L137)).

[cap_press.py, L179–L182](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L179-L182)

```python
        q_len = hidden_states.shape[1]
        query_states = self._query_states_pre_rope(module, hidden_states)
        query_states = self._apply_avg_rope(module, query_states, q_len)
        return query_states.mean(dim=2)
```

Every nonsink query receives this same averaged transform through multiplication by its transpose ([cap_press.py, L156–L162](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L156-L162)). By linearity this is a rotation average applied to the mean pre-RoPE query. Different frequencies can cancel over the look-ahead interval, so the average need not preserve length. These future positions supply phases only. No future text enters the computation.

[cap_press.py, L200–L204](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L200-L204)

```python
        query_anchor = F.normalize(query_anchor, p=2, dim=-1)
        keys_rep = F.normalize(keys_rep, p=2, dim=-1)

        statistic = torch.einsum("bhd,bhtd->bht", query_anchor, keys_rep)
        return statistic.clamp(-1.0, 1.0)
```

Normalizing the anchor and each key turns the statistic into clipped cosine similarity. Key magnitude no longer directly controls importance. A second change occurs before exponentiation.

[cap_press.py, L219–L221](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L219-L221)

```python
        logits = self.tau * statistic
        logits = logits - logits.amax(dim=-1, keepdim=True)
        return torch.exp(logits)
```

Subtracting the maximum places the largest weight at one. Relative weights within each head survive the shift. Absolute scale still matters here because A contains an unscaled identity. If all weights are multiplied by c, the score becomes wᵢvᵢᵀ(c⁻¹I + ∑wⱼvⱼvⱼᵀ)⁻¹vᵢ, ignoring ε. Thus the shift changes the effective regularization.

For example, suppose three values are (1, 0), (1, 0) and (0, ½), and every logit is 5. With equal weight w the first two scores are w/(1 + 2w) and the third is w/(4 + w). Before the shift w = exp(5) and the third score is largest. After the shift w = 1 and the third score is smallest. The shift can change which tokens survive even though it preserves weight ratios.

## Building and solving the capacity matrix

The output-direction proxy is the raw repeated value, as in Eq. 6. The implementation absorbs the weight into both sides of an outer product.

[cap_press.py, L268–L271](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L268-L271)

```python
        capacity_vectors = values_rep

        sqrt_weights = torch.sqrt(weights + self.epsilon).unsqueeze(-1)
        scaled_vectors = capacity_vectors * sqrt_weights
```

[cap_press.py, L279–L283](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L279-L283)

```python
        capacity_matrix = identity + torch.einsum(
            "bhtd,bhte->bhde",
            scaled_vectors,
            scaled_vectors,
        )
```

With N nonsink tokens and width d, the contraction reduces the token axis to a d × d matrix per head. The identity has the scaled vectors’ dtype ([cap_press.py, L273–L277](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L273-L277)). Only after the contraction does the code explicitly promote the matrix to FP32. That sequence leaves any rounding incurred in the earlier reduction in place.

[cap_press.py, L285–L291](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L285-L291)

```python
        capacity_matrix = capacity_matrix.to(dtype=torch.float32)

        capacity_vectors_t = capacity_vectors.transpose(2, 3).to(dtype=torch.float32)
        solution = torch.linalg.solve(capacity_matrix, capacity_vectors_t)

        leverage = (capacity_vectors_t * solution).sum(dim=2)
        scores = weights * leverage
```

Solving against all N value columns computes A⁻¹Vᵀ in one call. The elementwise product and sum extract the N diagonal quadratic forms without a token-by-token matrix. This is the source of the paper’s O(Nd² + d³) per-head cost. The additive ε affects the matrix through the square root, while the final score multiplies by the original weight. The scorer builds one matrix for all candidates. It does not refit after each proposed removal.

[Algorithm 1, steps 10–13, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=5) keeps the largest scores. The code first restores KV-head granularity and puts the protected prefix back into the score tensor.

[cap_press.py, L294–L300](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/cap_press.py#L294-L300)

```python
        scores = scores.view(bsz, num_key_value_heads, num_key_value_groups, q_len)
        scores = scores.mean(dim=2)

        # If you want to fully reproduce the results from the paper,
        # you can remove the +1 and use only scores.max().item() as the score for sink.
        # standard top-k retention.
        scores = F.pad(scores, (self.n_sink, 0), value=scores.max().item() + 1)
```

The group mean occurs after the nonlinear solve. A single solve with averaged weights would generally give different scores. Each sink receives the global maximum plus one, so the sinks outrank ordinary positions when that increment is representable. If a budget could retain fewer than four entries, the tie among sinks would require a separate selection rule. The exact integer budget rounding, tie handling and gather order are outside the pinned scorer.

For a Transformers quantized cache the hook re-quantizes the compressed tensors using the cache layer’s own key and value axes, clears the floating buffers and replaces the cumulative length ([base_press.py, L218–L223](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/base_press.py#L218-L223)). Ordinary caches simply receive the two shortened tensors. The capacity rule selects positions. Any low-bit representation here comes from the cache implementation.

## What the diagnostic callbacks actually measure

[§4.1, Eqs. 9–11, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26bv/yang26bv.pdf#page=6) describe three isotropic proxies for retained key, value and joint capacity. The mixin records all three together with the shapes before compression ([record_mixin.py, L73–L88](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L73-L88)), computes them again for the returned pair ([record_mixin.py, L122–L139](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L122-L139)), then records post/pre ratios and the retained token fraction ([record_mixin.py, L141–L161](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L141-L161)). The post callback occurs before cache re-quantization, so it cannot measure the error from that final write.

For either K or V the code uses the feature-space Gram matrix. At unit regularization, det(I + XᵀX) equals det(I + XXᵀ), which avoids forming a long sequence-by-sequence matrix.

[record_mixin.py, L201–L208](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L201-L208)

```python
        batch_size, num_heads, _, feature_dim = X.shape
        X_flat = X.to(torch.float32).reshape(batch_size * num_heads, -1, feature_dim)
        gram = X_flat.transpose(-1, -2) @ X_flat

        identity = torch.eye(feature_dim, device=X.device, dtype=torch.float32).unsqueeze(0)
        matrix = gram + (1.0 + eps) * identity

        return self._spd_logdet_mean(matrix, eps=eps)
```

The shared log-determinant helper adds an identity again.

[record_mixin.py, L417–L425](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L417-L425)

```python
        dim = matrix.size(-1)
        identity = torch.eye(dim, device=matrix.device, dtype=torch.float32).unsqueeze(0)

        base = identity + matrix
        jitter = eps

        for _ in range(6):
            try:
                chol = torch.linalg.cholesky(base + jitter * identity)
```

Consequently the first factorization for either standalone proxy uses XᵀX + (2 + 2ε)I. The paper writes a single identity. The distinction persists when ε tends to zero. The helper computes twice the sum of log Cholesky diagonals, averages over batch and heads, and retries with larger jitter before falling back to a signed log determinant ([record_mixin.py, L426–L436](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L426-L436)).

The joint callback uses `_logdet_total_capacity` with length normalization enabled by default ([record_mixin.py, L291–L298](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L291-L298)). Its input values are unweighted ([record_mixin.py, L367–L368](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L367-L368)).

[record_mixin.py, L328–L334](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L328-L334)

```python
        channel = U_flat.transpose(-1, -2) @ K_flat
        if scale_by_sqrtT:
            channel = channel / (num_tokens ** 0.5)

        matrix = self._channel_gram(channel)

        return self._spd_logdet_mean(matrix, eps=eps)
```

The helper takes the smaller of the channel’s two Gram matrices ([record_mixin.py, L392–L398](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L392-L398)), then the shared routine adds the identity once. Relative to Eq. 11 the channel product is divided by the current token count inside the determinant. Since the pre- and post-compression lengths differ, this changes their ratio. The records are keyed by layer and can be reset between runs ([record_mixin.py, L28–L39](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L28-L39), [record_mixin.py, L163–L184](https://github.com/jiamingyy/CapKV/blob/cf9c89429a19cabb5ae44621c185ee74b1f7b89e/record_mixin.py#L163-L184)). Reproducing the manuscript’s per-input layer average requires aggregating those records separately. None of those logging choices changes the returned retention scores.
