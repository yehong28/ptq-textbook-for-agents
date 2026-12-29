# 237 · SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability

[ICLR 2027 manuscript](https://openreview.net/pdf?id=K6mOMIOghl) · [Local manuscript text](https://openreview.net/pdf?id=K6mOMIOghl) · [Zincwolf/sage at `cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2`](https://github.com/Zincwolf/sage/tree/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2)

## What the budget buys

[Section 3.1, Eqs. 1–3, p. 4](https://openreview.net/pdf?id=K6mOMIOghl#page=4) splits eight adjacent weights of one output into signs, a nonnegative unit direction chosen from a matrix-wide codebook, and a positive radius. Changing from 64 to 256 directions needs two additional index bits. The radius then has two bits instead of four. Every candidate uses $8+10=18$ bits for the vector. The quoted 2.25 bits per weight excludes metadata.

The recipe at [README.md L61–79](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/README.md#L61-L79) runs `uv run wvq sage run --config configs/sage/qwen3.yaml` after preparing local paths. Several operations are additions to a dependency ([README.md L45–59](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/README.md#L45-L59)). The numbered diff lines below are the released patches in application order. The example starts with a dense Qwen3 teacher.

[configs/sage/qwen3.example.yaml L1–7](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/configs/sage/qwen3.example.yaml#L1-L7)

```yaml
# Original dense HF model and pre-tokenized train/validation calibration.
model: /path/to/Qwen3-4B-Instruct-2507
calibration: outputs/calibration/calibration.pt
output_dir: outputs/sage/qwen3
# Optional packed HF export preserves each matrix's bit split and ESG permutation.
export_compressed: false
device: 0
```

The packed reader in the last section requires a deliberate change to that export switch. The supplied configuration also enables both energy-stratified grouping (ESG) and adaptive bit split (ABS). The six-bit setting alone cannot predict the resulting format.

[configs/sage/qwen3.example.yaml L11–17](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/configs/sage/qwen3.example.yaml#L11-L17)

```yaml
esg: true
adaptive_bits: true
energy_power: 0.75
# Used only when adaptive_bits=false; 6 reproduces the SPHQuant 64/4 split.
codebook_bits: 6
sample_size: 65536
kmeans_iterations: 20
```

## Measure the teacher before replacing a projection

[Section 3.4, p. 6](https://openreview.net/pdf?id=K6mOMIOghl#page=6) describes chat-formatted prompts, greedy teacher responses and packing into fixed-length calibration sequences. The optimization example consumes an already tokenized file. The separate data preparation instructions are at [README.md L63–71](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/README.md#L63-L71). The file path alone cannot establish the mixture of prompts in a particular run.

[Section 3.2, Eq. 4, p. 5](https://openreview.net/pdf?id=K6mOMIOghl#page=5) uses the input second moment for each column. Hooks are attached to eligible linear modules for the original forward pass and removed in a finally block before the next phase ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L104–119](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L104-L119)).

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L95–102](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L95-L102)

```diff
+        def collect_energy(name, _module, inputs, _output):
+            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
+            energy_sum = x.square().sum(dim=0)
+            if name in energy_statistics:
+                previous, count = energy_statistics[name]
+                energy_statistics[name] = (previous + energy_sum, count + x.shape[0])
+            else:
+                energy_statistics[name] = (energy_sum, x.shape[0])
```

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L120–124](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L120-L124)

```diff
+        channel_energy = {
+            name: (energy / count).cpu()
+            for name, (energy, count) in energy_statistics.items()
+            if count
+        }
```

Thus a forward with twice as many token rows contributes twice the mass. The count belongs to the observed module. It can differ across projections if routing changes the number of tokens. The default disallows missing coverage ([weight_vq/sage/config.py L25–32](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/sage/config.py#L25-L32)). The initializer raises when energies are required but absent ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L236–242](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L236-L242)). The replacement receives the vector by module name, with the seed offset by layer index ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L162–178](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L162-L178)).

## Interleave channels and fit a direction

[Section 3.2, Eqs. 5–6, p. 5](https://openreview.net/pdf?id=K6mOMIOghl#page=5) distributes important channels among vectors. The same column permutation is applied across all output rows. With sixteen ranked columns, the first vector contains ranks 0, 2, …, 14 and the second contains 1, 3, …, 15.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L249–258](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L249-L258)

```diff
+                if esg:
+                    # One channel from each of eight energy tiers per subvector.
+                    order = energy.argsort(descending=True).reshape(VECTOR_SIZE, -1).T.flatten()
+                    weight = weight[:, order]
+                    energy = energy[order]
+                    tempered = energy.reshape(-1, VECTOR_SIZE).pow(energy_power)
+                    mean = tempered.mean(dim=1, keepdim=True)
+                    position_weights = torch.where(
+                        mean > 0, tempered / mean.clamp_min(1e-12), torch.ones_like(tempered)
+                    ).repeat(weight.shape[0], 1)
```

The power $0.75$ compresses the ratios of the second moments. Dividing by each vector's mean preserves their internal ratios while equalizing total fit weight across nondegenerate vectors. When the mean vanishes all positions receive unit weight. The positive coordinates $p=|w|$ are fitted separately from signs ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L443–453](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L443-L453)).

For a proposed direction $c$, the radius minimizing $\sum_i\omega_i(p_i-rc_i)^2$ is the weighted projection below. Substitution leaves a common energy term minus the reduction achieved by that direction. This explains the squared numerator and the single power of the denominator in the assignment.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L343–346](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L343-L346)

```diff
+        block_weights = weights[start:end].float()
+        numerator = ((block_weights * positive[start:end].float()) @ transposed).square()
+        denominator = (block_weights @ squared).clamp_min(1e-12)
+        assignments[start:end] = (numerator / denominator).argmax(dim=1)
```

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L355–357](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L355-L357)

```diff
+    numerator = (weights * positive * selected).sum(dim=1)
+    denominator = (weights * selected.square()).sum(dim=1).clamp_min(1e-12)
+    return numerator / denominator
```

The sampled initialization also uses weighted positive-coordinate energy ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L369–381](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L369-L381)). Reassignment and radius fitting alternate with a coordinate-wise least-squares update. A sample contributes $\omega_i r p_i$ to the numerator and $\omega_i r^2$ to the denominator of its assigned center. Empty centers retain their previous values. Renormalizing gives a unit direction.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L411–423](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L411-L423)

```diff
+        assignments = assign_directions_weighted(sampled_positive, centers, sampled_weights)
+        radii = weighted_ls_radius(
+            sampled_positive, centers[assignments], sampled_weights
+        ).clamp_min(1e-12)
+        scaled = sampled_weights * radii[:, None]
+        numerator = torch.zeros_like(centers)
+        denominator = torch.zeros_like(centers)
+        numerator.index_add_(0, assignments, scaled * sampled_positive)
+        denominator.index_add_(0, assignments, scaled * radii[:, None])
+        nonempty = denominator.sum(dim=1) > 0
+        centers[nonempty] = numerator[nonempty] / denominator[nonempty].clamp_min(1e-12)
+        centers.clamp_min_(0)
         centers /= centers.norm(dim=1, keepdim=True).clamp_min(1e-12)
```

The full set then gets its own indices and radii ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L443–450](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L443-L450)). Continuous projection is only the first approximation.

## Compare candidates after rounding the grid

[Section 3.3, Eqs. 7–9, p. 6](https://openreview.net/pdf?id=K6mOMIOghl#page=6) compares decoded candidates at the same payload. A row group of 128 weights contains sixteen radii ([patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch L353–357](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch#L353-L357), [patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch L413–424](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch#L413-L424)). The SAGE patch changes the earlier implementation of Eq. 2. It computes the step from full-precision extrema, then rounds the offset and step separately to half precision **before** encoding the radii.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L308–321](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L308-L321)

```diff
     maximum = detached.amax(dim=-1, keepdim=True)
     levels = (1 << bits) - 1
     scale = (maximum - minimum) / levels
+    # The deployed grid stores offset and step in FP16, not the extrema.
+    # Choose codes and reconstruct against that same rounded grid in every path.
+    minimum = minimum.to(torch.float16).float()
+    scale = scale.to(torch.float16).float()
     safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
     codes = torch.round((detached - minimum) / safe_scale).clamp(0, levels)
     dequantized = minimum + codes * safe_scale
     dequantized = torch.where(scale > 0, dequantized, minimum)
     dequantized = dequantized.reshape_as(radius)
-    return radius + (dequantized - radius).detach()
+    return dequantized + (radius - radius.detach())
```

A zero step maps every entry to the rounded minimum. Away from that edge case, rounding both endpoints first could produce a different step. The final added expression has the decoded forward value and identity derivative with respect to the radius. Two half-precision grid parameters cost another $32/128=0.25$ bits per weight before counting the codebook, permutation and any padding.

ABS iterates over six, seven and eight index bits ([patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L218–218](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L218-L218), [patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L260–273](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L260-L273)). The reference and reconstruction are both in permuted column order. Permuting the corresponding energies preserves the sum in Eq. 8.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L274–285](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L274-L285)

```diff
+                    if adaptive_bits:
+                        reconstructed = materialize_spherical_weight(
+                            **candidate,
+                            radius_bits=INDEX_AND_RADIUS_BITS - bits,
+                            group_size=GROUP_SIZE,
+                        )
+                        reference = (weight.square() * energy).sum()
+                        error = float(
+                            ((weight - reconstructed).square() * energy).sum()
+                            / reference.clamp_min(1e-30)
+                        )
+                        candidate_errors[bits] = error
```

Raw $e_i$ restores importance differences across vectors. The score approximates normalized output error with a diagonal second-moment matrix, dropping cross-channel terms. Even when two vectors have the same normalized fit weights they need not contribute equally here. A strict comparison retains the earlier candidate on a tie. The initialized tensors survive selection without a new fit.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L289–298](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L289-L298)

```diff
+                    if initialized is None or error < best_error:
+                        best_error = error
+                        initialized = candidate
+                        codebook_bits = bits
+                initialized["channel_unpermutation"] = order.argsort()
+
+        super().__init__(linear, codebook_bits=codebook_bits, initialized=initialized)
+        self.register_buffer("channel_unpermutation", initialized["channel_unpermutation"])
+        self.register_buffer("sage_version", torch.tensor(1, dtype=torch.int32))
+        self.candidate_errors = candidate_errors
```

## Optimize blocks and choose a representation

[Section 3.4, Eq. 10, p. 6](https://openreview.net/pdf?id=K6mOMIOghl#page=6) compares the student on preceding quantized outputs against teacher outputs from the original stream. The example schedules twenty epochs, batches of sixteen and a learning rate of 0.001 ([configs/sage/qwen3.example.yaml L19–29](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/configs/sage/qwen3.example.yaml#L19-L29)). The shared spherical module distinguishes the discrete state from the two continuous parameters.

[patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch L589–599](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch#L589-L599)

```diff
+        self.register_buffer("signs", initialized["signs"].contiguous())
+        self.register_buffer(
+            "direction_indices",
+            initialized["direction_indices"].contiguous(),
+        )
+        self.radius_logits = nn.Parameter(
+            initialized["radius_logits"].float().contiguous()
+        )
+        self.angle_logits = nn.Parameter(
+            initialized["angle_logits"].float().contiguous()
+        )
```

The angle map constructs positive unit directions ([patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch L368–391](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch#L368-L391)), and the module also handles a bias when present ([patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch L600–604](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0002-Add-SPHQuant-optimization-and-dense-export.patch#L600-L604)). The stored permutation and format belong to the fixed state. Reconstructing a dense linear weight restores the original column order, so ordinary dense inference consumes the original inputs.

[patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch L300–302](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/patches/paroquant/0004-Add-SAGE-ESG-and-ABS-with-FP16-grid-QDQ.patch#L300-L302)

```diff
+    def materialized_weight(self) -> torch.Tensor:
+        # Dense QDQ absorbs ESG into the weights; no activation transform remains.
+        return super().materialized_weight()[:, self.channel_unpermutation]
```

The alternative packed exporter retains the permuted weight order, converts the direction table to FP16 and recomputes radius codes on the rounded grid ([weight_vq/sphquant/packing.py L24–41](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/sphquant/packing.py#L24-L41)). A main word stores eight signs, the direction index and any remaining low radius bits. The two high bits per vector occupy one additional 32-bit word per group.

[weight_vq/sphquant/packing.py L43–51](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/sphquant/packing.py#L43-L51)

```python
    signs = (state["signs"].reshape(n, groups, 16, 8) < 0).long()
    sign_words = (signs << torch.arange(8, device=signs.device)).sum(-1)
    low_bits = 8 - bits
    words = (
        sign_words
        | (state["direction_indices"].long().reshape(n, groups, 16) << 8)
        | ((codes & ((1 << low_bits) - 1)) << (8 + bits))
    )
    high = ((codes >> low_bits) << (2 * torch.arange(16, device=codes.device))).sum(-1)
```

## Follow a packed call into the kernel

[Section 3.5, p. 6](https://openreview.net/pdf?id=K6mOMIOghl#page=6) distinguishes compiled and eager gathers. The exporter inverts the saved inverse permutation, using an empty tensor for identity ([weight_vq/sphquant/packing.py L68–76](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/sphquant/packing.py#L68-L76)). For a compiled call with fewer than sixteen flattened input rows, the Python wrapper makes the gather visible to the compiler and clears the argument to prevent a second application.

[weight_vq/inference/linear.py L293–299](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/inference/linear.py#L293-L299)

```python
        if (
            torch.compiler.is_compiling()
            and x.numel() // self.in_features < 16
            and permutation.numel()
        ):
            x = x.index_select(-1, permutation)
            permutation = permutation[:0]
```

The wrapper passes contiguous half inputs, casts the answer back to the input dtype and adds any bias ([weight_vq/inference/linear.py L300–309](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/inference/linear.py#L300-L309), [weight_vq/inference/ops.py L42–57](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/weight_vq/inference/ops.py#L42-L57)). Eager execution can gather inside GEMV only for input widths at most 4,096 ([csrc/sage/sage_gemv_cuda.cu L114–116](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemv_cuda.cu#L114-L116)). Larger widths and prefill perform the gather outside that kernel.

[csrc/bindings.cpp L49–54](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/bindings.cpp#L49-L54)

```cpp
  const bool gather = rows < 16 && sage_gemv_fuses_permutation(out_features, k);
  if (permutation.numel() && !gather)
    input = at::index_select(input, -1, permutation);
  if (rows < 16) {
    sage_gemv_cuda(
        reinterpret_cast<const half *>(input.data_ptr<at::Half>()),
```

The decoder combines the two pieces of the radius. With 256 directions the shift by sixteen yields zero in the low part and all radius information comes from the auxiliary word.

[csrc/sage/sage_gemv_cuda.cu L66–70](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemv_cuda.cu#L66-L70)

```cuda
      for (int v = 0; v < 4; ++v) {
        const uint32_t code = ((v < 2 ? words.x : words.y) >> (16 * (v & 1))) & 0xffffu;
        const int vector = chunk * 4 + v;
        const uint32_t r = (code >> (8 + DirectionBits)) |
            (((extra >> (2 * vector)) & 3u) << (8 - DirectionBits));
```

Direction values receive their signs by bitwise XOR before packed half dot products ([csrc/sage/sage_gemv_cuda.cu L73–82](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemv_cuda.cu#L73-L82)). The automatic specializations for widths 2,560, 4,096 and 9,728 select float radius accumulation ([csrc/sage/sage_gemv_cuda.cu L123–151](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemv_cuda.cu#L123-L151), [csrc/sage/sage_gemv_cuda.cu L84–92](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemv_cuda.cu#L84-L92)). Explicit tuning also admits half accumulation ([csrc/sage/sage_gemv_cuda.cu L161–170](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemv_cuda.cu#L161-L170)). At sixteen rows the binding changes to matrix multiplication ([csrc/bindings.cpp L61–72](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/bindings.cpp#L61-L72)). The prefill implementation chooses a 32- or 64-row tile according to grid size and width ([csrc/sage/sage_gemm_cuda.cu L500–519](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemm_cuda.cu#L500-L519)) and can divide the reduction over blocks ([csrc/sage/sage_gemm_cuda.cu L155–156](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemm_cuda.cu#L155-L156), [csrc/sage/sage_gemm_cuda.cu L189–215](https://github.com/Zincwolf/sage/blob/cadca0e3ec1628c1c5d88da39e4ad4f2cfa0ecb2/csrc/sage/sage_gemm_cuda.cu#L189-L215)). These branches describe the optional packed path. Applying the dependency patches, observing compiler fusion and running either export on hardware remain unverified.
