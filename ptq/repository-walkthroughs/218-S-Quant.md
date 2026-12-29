# 218 · S-Quant: Rethinking Weight Quantization with Seed-Based Generation

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf) · [wmz-max/S-Quant at `5b834b0725640bf145c26e451e9b540bc9b36407`](https://github.com/wmz-max/S-Quant/tree/5b834b0725640bf145c26e451e9b540bc9b36407)

## What a seed selects

[Section 3.1, Eqs. 2–8, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=4) represents a block of weights by a subspace and coordinates within that subspace. A seed generates a reproducible sequence. Consecutive segments of that sequence become basis vectors. A block with $k$ vectors needs one seed and $k$ scalar coefficients. The decoder also needs to know when to stop reading coefficients, a detail that affects the storage calculation for adaptive $k$.

The release commands at [README.md L40–46](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/README.md#L40-L46) first compress a Hugging Face checkpoint and then export a restored model. The command dispatcher routes those actions to different functions ([squant/cli.py L139–146](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/cli.py#L139-L146)). The compression command supplies a fixed configuration.

[configs/gpu.json L1–12](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/configs/gpu.json#L1-L12)

```json
{
  "block_size": 16,
  "seed_bits": 8,
  "group_size": 32,
  "energy_threshold": 0.9,
  "max_bases": 16,
  "seed_chunk": 64,
  "block_chunk": 256,
  "cache_mb": 512,
  "device": "cuda:0",
  "strict_threshold": true
}
```

The CLI filters names with the projection expression at [squant/checkpoint.py L8–8](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/checkpoint.py#L8-L8) and excludes names matching the output head or embeddings ([squant/cli.py L49–55](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/cli.py#L49-L55)). A tensor must also be floating point and two-dimensional. The writer saves unmatched tensors unchanged and includes their cost separately ([squant/checkpoint.py L80–99](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/checkpoint.py#L80-L99)). Thus a bits-per-weight figure for an eligible matrix cannot simply be applied to every parameter.

## Generate one candidate matrix

The compressor checks that the array is finite and nonempty, converts it to float64, flattens it and zero pads the last block ([squant/codec.py L134–148](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L134-L148)). A block is a run of 16 consecutive entries in that flat ordering. The codec imposes no extra boundary at the end of a short matrix row.

[squant/lfsr.py L25–30](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/lfsr.py#L25-L30)

```python
def candidate_seeds(config):
    count = 2**config.seed_bits - 1
    if config.seed_budget is None or config.seed_budget == count:
        return np.arange(1, count + 1, dtype=np.uint32)
    rng = np.random.default_rng(config.random_seed)
    return np.sort(rng.choice(count, size=config.seed_budget, replace=False) + 1).astype(np.uint32)
```

The GPU configuration leaves `seed_budget` at its default of `None` and the initial number of bases at two ([squant/config.py L10–23](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/config.py#L10-L23)). There are 255 candidate seeds. A chunk of 64 divides the search into three groups of 64 and a last group of 63. The search still considers every candidate. Supplying a smaller seed budget would instead sample without replacement.

[Section 2.2, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=3) introduces the shift register. In the release the initial state is also the first output. A zero seed is rejected. The eight-bit mask is `0xB8` ([squant/config.py L3–5](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/config.py#L3-L5), [squant/config.py L53–54](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/config.py#L53-L54)).

[squant/lfsr.py L10–14](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/lfsr.py#L10-L14)

```python
    result = np.empty((state.size, length), dtype=np.uint32)
    for i in range(length):
        result[:, i] = state
        state = (state >> 1) ^ ((state & 1) * np.uint32(mask))
    return result
```

[squant/lfsr.py L17–22](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/lfsr.py#L17-L22)

```python
def bases(seeds, config: QuantConfig, k):
    """Consecutive length-B segments become columns of U: (seeds, B, k)."""
    z = states(seeds, config.block_size * k, config.seed_bits, config.mask)
    mid = 2 ** (config.seed_bits - 1)
    normalized = (z.astype(np.float64) - mid) / (mid - 1)
    return normalized.reshape(-1, k, config.block_size).transpose(0, 2, 1)
```

The normalized entries for the smallest and largest nonzero states are −1 and 1. Equation 3 gives this same centering and denominator. For a given seed, the first 16 values fill the first column. The next 16 fill the second column. Increasing $k$ preserves the earlier columns of that seed's basis. The selected seed itself may change when the search repeats at the next $k$.

## Project each block and choose the first sufficient dimension

[Equation 11, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=5) calls for least squares. For each chunk of seeds the implementation constructs the candidate matrices and their pseudoinverses. The selected GPU path uses float64 with a relative tolerance of $10^{-10}$.

[squant/codec.py L84–94](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L84-L94)

```python
        seed = self.seeds[start:start+self.config.seed_chunk]
        u = bases(seed, self.config, k)
        if self.torch is None:
            inverse = np.linalg.pinv(u, rcond=1e-10)
            size = u.nbytes + inverse.nbytes
        else:
            t = self.torch
            u = t.as_tensor(u, dtype=t.float64, device=self.config.device)
            inverse = t.linalg.pinv(u, rtol=1e-10)
            size = (u.numel() + inverse.numel()) * u.element_size()
        value = (u, inverse)
```

The cache key consists of the basis count and seed-chunk offset. The compressor owns the configuration and the candidate order, so these keys can be reused across successive blocks and tensors. The byte limit controls eviction ([squant/codec.py L79–84](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L79-L84), [squant/codec.py L95–102](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L95-L102)). It does not restrict how many candidates are scored.

[squant/codec.py L122–132](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L122-L132)

```python
                a = t.einsum("skb,nb->snk", inverse, w)
                residual = t.einsum("sbk,snk->snb", u, a) - w[None]
                err = (residual * residual).sum(-1)
                e, idx_t = err.min(dim=0)
                coeff = a[idx_t, t.arange(n, device=c.device)].cpu().numpy()
                e, idx = e.cpu().numpy(), idx_t.cpu().numpy()
            better = e < errors
            errors[better] = e[better]
            best_seeds[better] = self.seeds[start + idx[better]]
            best_coeff[better] = coeff[better]
        return errors, best_seeds, best_coeff
```

For each seed the first contraction computes $a=U^+w$. The second computes $Ua-w$. Squaring and summing over block coordinates gives one residual energy per seed and block. The minimum runs across seeds, independently for each block. The strict cross-chunk comparison retains the previous winner on an exact tie. The NumPy branch at [squant/codec.py L114–120](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L114-L120) computes the same contractions.

For any fixed nonzero block, minimizing this error maximizes $1-\|w-Ua\|^2/\|w\|^2$. This agrees with the projection criterion in [Eqs. 9–10, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=4). Orthogonality of a least-squares residual is what permits the explained-energy interpretation. The normalized error alone does not imply orthogonality once the fitted coefficients are rounded.

[squant/codec.py L149–159](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L149-L159)

```python
        ks = [c.fixed_bases] if c.fixed_bases is not None else range(c.min_bases, c.max_bases+1)
        for first in range(0, n, c.block_chunk):
            active = np.arange(first, min(n, first+c.block_chunk))
            for k in ks:
                err, seed, coeff = self._best(blocks[active], k)
                ratio = np.ones(len(active))
                nonzero = energy[active] > 0
                ratio[nonzero] -= err[nonzero] / energy[active][nonzero]
                accept = (ratio >= c.energy_threshold - 1e-10) | (k == c.max_bases) | (c.fixed_bases is not None)
                chosen = active[accept]
                seeds[chosen], counts[chosen] = seed[accept], k
```

Each accepted block records its own seed, basis count, floating coefficients and error. Only the remaining blocks enter the next search ([squant/codec.py L160–164](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L160-L164)). The all-zero case starts at ratio one. It therefore gets the minimum count even though two zero coefficients contain no useful signal. The tolerance and maximum count supply termination conditions beyond [Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=5).

[squant/codec.py L165–173](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L165-L173)

```python
        pre_ratio = np.ones(n)
        np.divide(pre_error, energy, out=pre_ratio, where=energy > 0)
        pre_ratio = np.where(energy > 0, 1-pre_ratio, 1)
        failed = int(np.count_nonzero(pre_ratio < c.energy_threshold - 1e-9))
        if failed and c.fixed_bases is None:
            message = f"{failed}/{n} blocks missed pre-quantization threshold at max_bases={c.max_bases}"
            if c.strict_threshold:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning)
```

Reaching the maximum forces the candidate into the result array. The selected strict mode can then reject the tensor if a block still misses the pre-quantization target. It applies a slightly different tolerance at this check. The fixed-count option bypasses that adaptive failure condition.

## Why an accepted block can later miss 90 percent

The last step of [Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=5) shares a scale over consecutive blocks. Here 32 blocks contribute their coefficients to one maximum. The implementation creates a half-precision scale array and uses the smallest positive half as a floor for nonzero groups ([squant/codec.py L174–176](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L174-L176)).

[squant/codec.py L177–185](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L177-L185)

```python
        for g, start in enumerate(range(0, n, c.group_size)):
            coeff = all_coeff[start:start+c.group_size]
            peak = float(np.abs(coeff).max())
            scale = max(peak/127, tiny) if peak else 1.0
            if scale > np.finfo(np.float16).max:
                raise OverflowError("Coefficient scale does not fit FP16; change block/seed configuration")
            scales[g] = scale
            q[start:start+c.group_size] = np.clip(np.rint(coeff / float(scales[g])), -127, 127).astype(np.int8)
        packed_coeff = np.concatenate([row[:int(k)] for row, k in zip(q, counts)])
```

The scale is rounded to FP16 *before* dividing the coefficients. A zero group gets scale one. An excessive scale raises an error. Only the active prefix of each rounded row enters the packed coefficient stream.

Consider a group with peak coefficient 127 and a different block whose only nonzero coefficient is 0.49. The scale is exactly one. That small coefficient rounds to zero. Even an exact original projection for the smaller block can lose all its energy at this step. The release decompresses the stored representation, recomputes the residual and records pre- and post-quantization misses separately ([squant/codec.py L188–200](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L188-L200)). It does not restart the search for a block that failed only after rounding.

## The extra stream in the file

[Equation 13, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=5) counts the seed, eight bits per coefficient and an amortized 16-bit scale. The implementation exposes that measure alongside two other payload measures.

[squant/codec.py L28–38](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L28-L38)

```python
    @property
    def count_bits(self):
        return self.config.max_bases.bit_length()

    def storage(self):
        n = len(self.seeds)
        seed_bits = n * self.config.seed_bits
        coeff_bits = self.coefficients.size * 8
        scale_bits = self.scales.size * 16
        count_bits = n * self.count_bits
        payload_bytes = (seed_bits + 7) // 8 + (count_bits + 7) // 8 + self.coefficients.nbytes + self.scales.nbytes
```

The width is the bit length of the largest allowable count. With maximum 16 this is five bits per block. For 32 full blocks of length 16 with three bases apiece, the paper's numerator is $32(8+24)+16=1040$ bits. The count stream adds 160 bits. The two rates are 2.03125 and 2.34375 bits per weight. Both streams happen to end on byte boundaries in this example. For smaller tensors the byte-rounded payload can differ again ([squant/codec.py L39–44](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L39-L44)).

[squant/codec.py L254–260](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L254-L260)

```python
    buffers = {"seeds.bin": pack_unsigned(tensor.seeds, tensor.config.seed_bits),
               "counts.bin": pack_unsigned(tensor.counts, tensor.count_bits),
               "coefficients.bin": tensor.coefficients.tobytes(),
               "scales.bin": tensor.scales.astype("<f2").tobytes()}
    manifest = {"format": "squant", "version": 1, "shape": list(tensor.shape),
                "config": tensor.config.to_dict(), "metrics": tensor.metrics,
                "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in buffers.items()}}
```

The archive also contains a manifest, checksums and container overhead. The writer reports actual file bytes separately ([squant/codec.py L261–268](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L261-L268)). On reload the decoder computes coefficient offsets by cumulative counts, multiplies by the corresponding group scale and regenerates enough basis vectors for the largest count in the current chunk.

[squant/codec.py L216–222](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/codec.py#L216-L222)

```python
        kmax = int(tensor.counts[start:stop].max())
        coeff = np.zeros((stop-start, kmax))
        for local, index in enumerate(range(start, stop)):
            coeff[local, :tensor.counts[index]] = tensor.coefficients[offsets[index]:offsets[index+1]] * float(tensor.scales[index//c.group_size])
        u = bases(tensor.seeds[start:stop], c, kmax)
        output[start:stop] = np.einsum("nbk,nk->nb", u, coeff)
    return output.ravel()[:tensor.numel].reshape(tensor.shape).astype(np.float32)
```

Shorter rows contribute zeros for the unused basis vectors. After trimming padding the decoder restores the shape and returns float32. The Hugging Face exporter casts this back to the recorded dtype and writes dense shards ([squant/checkpoint.py L140–160](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/checkpoint.py#L140-L160)). This is the inference model targeted by the documented export command.

## Configuration search and the hardware proposal

[Section 3.4, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=5) searches block length, seed width, sharing group and energy threshold. This outer search has a separate command ([squant/cli.py L122–130](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/cli.py#L122-L130)). The supplied grid has 36 configurations ([squant/search.py L33–38](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/search.py#L33-L38)). After random initial choices the search fits independent Matérn models for error and rate ([squant/search.py L41–71](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/search.py#L41-L71)). Shared Gaussian draws estimate expected hypervolume improvements for the remaining choices.

[squant/search.py L75–81](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/search.py#L75-L81)

```python
            mu, sigma = np.stack(means, 1), np.stack(stds, 1)
            # Common random numbers reduce acquisition-comparison noise.
            noise = rng.standard_normal((mc_samples, 2))
            base_hv = hypervolume(normalized, reference)
            scores = [np.mean([max(0., hypervolume(np.vstack([normalized, sample]), reference)-base_hv)
                               for sample in mu[j]+sigma[j]*noise]) for j in range(len(remaining))]
            index = remaining[int(np.argmax(scores))]
```

The objectives include **logical** bits with counts and mean squared error per weight ([squant/search.py L87–102](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/search.py#L87-L102)). An explicit rate cap selects minimum error among feasible frontier points. Without one, normalized distance to the ideal point breaks the trade-off. The fixed GPU configuration above bypasses this outer optimization.

[Section 3.5 and Figure 4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=6) describe lookup-based weight generation feeding a systolic array. The repository includes a separate serial integer reference. Its default block length and maximum count are both eight ([hardware/weight_generator.sv L1–18](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/hardware/weight_generator.sv#L1-L18)). Its multiplier consumes a centered state and a signed byte ([hardware/weight_generator.sv L30–38](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/hardware/weight_generator.sv#L30-L38)).

[hardware/weight_generator.sv L64–73](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/hardware/weight_generator.sv#L64-L73)

```verilog
                COMPUTE: begin
                    accum[b_index] <= accum[b_index] + product;
                    lfsr <= (lfsr >> 1) ^ (lfsr[0] ? MASK : {S{1'b0}});
                    if (b_index == B-1) begin
                        b_index <= 0;
                        if (k_index == k_latched-1) begin
                            mode <= EMIT;
                            emit_index <= 0;
                        end else k_index <= k_index+1;
                    end else b_index <= b_index+1;
```

Each compute cycle advances the state once. The generator then enters a separate emission phase with backpressure ([hardware/weight_generator.sv L75–80](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/hardware/weight_generator.sv#L75-L80)). Its output is a numerator. Recovering a codec weight also requires the group scale and the normalization denominator. The cycle model counts $Bk$ compute cycles before emission ([squant/hardware.py L21–39](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/squant/hardware.py#L21-L39)), and the array maintains valid-gated sums ([hardware/systolic_array.sv L29–45](https://github.com/wmz-max/S-Quant/blob/5b834b0725640bf145c26e451e9b540bc9b36407/hardware/systolic_array.sv#L29-L45)). These components illustrate the arithmetic. They do not establish the paper's single-cycle table access or an integrated accelerator running the dense export.
