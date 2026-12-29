# The Super Weight in Large Language Models | How can one scalar affect a whole quantization group?

[Paper 0Ag8FQ5Rr3](https://openreview.net/pdf?id=0Ag8FQ5Rr3) · [haziq-exe/SuperWeightQuantization at `53dba7eb592a700d200bb480b1b0a77ef1e68eca`](https://github.com/haziq-exe/SuperWeightQuantization/tree/53dba7eb592a700d200bb480b1b0a77ef1e68eca)

The ICLR 2025 submission distinguishes two effects of a large scalar. Its original value can matter to the network, while its inclusion in a group's range can make ordinary entries harder to represent. The proposed intervention changes the range used for quantization, then restores the selected value after decoding. Sections 4.1 and 4.2 use different operations to achieve this for activations and weights.

**Independent implementation.** No author executable was identified for the linked submission. The pinned repository is a third-party implementation citing the [public preprint](https://arxiv.org/abs/2411.07191) and targeting OLMo-1B only ([README.md, L1–L6](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/README.md#L1-L6), [README.md, L17–L23](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/README.md#L17-L23)). It illustrates part of the weight path. It cannot establish which code produced the authors' results.

## 1. Infer candidate coordinates from a product

Section 3.1 ([p. 3](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=3), [p. 4](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=4)) considers the down projection of a gated MLP. Write $X$ for its token-by-intermediate input and $W$ for the output-by-intermediate weight. If one summand dominates $Y_{ij}=\sum_k X_{ik}W_{jk}$, then a spike in output feature $j$ and input feature $k$ for the same token $i$ identifies a candidate $W_{jk}$. Both activations and the output layer number are relevant. Ranking all weights globally by magnitude would ignore the input multiplier.

Figure 3 ([p. 5](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=5)) illustrates finding the down projection with the spike. The text describes removing the identified scalar and repeating until the maxima are suppressed. A single prompt is sufficient for the initial inspection, while finding further coordinates can require additional passes on the modified network. A numerical stopping threshold is unspecified. Table 2 ([p. 4](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=4)) lists coordinates that can also be reused directly.

[SuperWeightQuantizer.py, L35–L40](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L35-L40) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
        self.super_weights = {
            "allenai/OLMo-1B": [
                (1, "mlp.down_proj", 1764, 1710),
                (1, "mlp.down_proj", 1764, 8041)
            ]
        }
```

These two entries agree with Table 2 for OLMo-1B. They share output feature 1764 and have distinct intermediate coordinates. The code never runs the spike detector. It maps the logical down projection to the OLMo block's `ff_out` and bounds-checks each coordinate ([SuperWeightQuantizer.py, L148–L176](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L148-L176)).

## 2. Separate the two restoration interventions

Section 4 ([p. 6](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=6)) defines an asymmetric round-to-nearest map relative to the tensor minimum. A large outlier increases the step, so restoring only the outlier after fitting the full original range would still leave the inlier error from that coarse grid.

For activations, Section 4.1, Eq. (1) ([p. 7](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=7)), replaces the exceptional activation with a median value, quantizes and decodes the changed tensor, and puts back the original FP16 activation. The value to save depends on the current input. Section 5.1 ([p. 8](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=8)) specifies simulated W8A8 with per-tensor weights and per-token activations under FP16 arithmetic. The selected implementation contains no corresponding activation replacement or attention-matmul route. Which median population and runtime index handling the authors used remains unverified.

For weights, Section 4.2, Eq. (2) ([p. 7](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=7)), clips **all** outliers, including the super weight, before quantization. The preserved coordinate is restored only after decoding. The paper describes selecting the clipping threshold by minimizing reconstruction error on 500 WikiText-2 training examples. This is distinct from the single-prompt coordinate identification in Section 3.1. Using the tabulated coordinates alone does not reproduce threshold tuning.

## 3. Check the example before tracing the proposed weight path

[example_main.py, L3–L4](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/example_main.py#L3-L4) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
quantizer = SuperWeightQuantizer("allenai/OLMo-1B")
quantizer.load_model()
```

[SuperWeightQuantizer.py, L42–L49](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L42-L49) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
    def load_model(self, device):

        print(f"Loading {self.model_name}...")
        self.model = OLMoForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float16,
            device_map="auto"
        ).to(device)
```

The stored example omits the required `device` argument. As written, the direct call raises a missing-argument error if imports and object construction succeed. The fallback load inside `quantize_model` also omits it ([SuperWeightQuantizer.py, L215–L220](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L215-L220)). The following comparison traces what the methods specify **given an already loaded compatible model**, without claiming that the example completes.

The intended invocation passes a $512\times512$ block shape ([example_main.py, L14–L14](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/example_main.py#L14-L14)). The driver deduplicates the layer and module keys in its coordinate table ([SuperWeightQuantizer.py, L226–L241](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L226-L241)). Both tuples identify one projection, so the loop selects that one weight matrix. Other projections remain untouched. A $512\times512$ tile can hold 262,144 values. This is a two-axis choice in the independent code, and should not be inferred solely from a scalar group-size label.

## 4. Save the originals, clip the matrix and fit the tiles

[SuperWeightQuantizer.py, L167–L172](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L167-L172) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
        for sw in self.super_weights[self.model_name]:
            sw_layer, sw_module, row, col = sw
            if sw_layer == layer_idx and 'down_proj' in sw_module:
                if row < W_original.shape[0] and col < W_original.shape[1]:
                    super_weight_coords.append((row, col))
                    super_weight_values.append(W_original[row, col].item())
```

The original values are saved before the clip call at [SuperWeightQuantizer.py, L183–L183](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L183-L183). This matters because clipping can move both coordinates. The implementation uses a fixed threshold of three, explicitly described as an approximate choice by its author ([README.md, L36–L42](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/README.md#L36-L42), [SuperWeightQuantizer.py, L141–L146](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L141-L146)).

[SuperWeightQuantizer.py, L54–L63](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L54-L63) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
        mean = W.mean()
        std = W.std()
        
        z_scores = (W - mean) / std
        
        W_clipped = W.clone()
        outlier_mask = torch.abs(z_scores) > z_threshold
        
        upper_bound = mean + z_threshold * std
        lower_bound = mean - z_threshold * std
```

The mean and standard deviation are over the full projection. The next operation clamps only entries beyond the threshold ([SuperWeightQuantizer.py, L65–L71](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L65-L71)). Thus clipping statistics are shared across tiles while quantization ranges are local. The helper's default tile size is $128\times128$, overridden by the caller ([SuperWeightQuantizer.py, L73–L91](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L73-L91), [SuperWeightQuantizer.py, L189–L196](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L189-L196)).

[SuperWeightQuantizer.py, L93–L98](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L93-L98) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
                min_val = block.min()
                max_val = block.max()
                delta = (max_val - min_val) / (n_levels - 1)
                
                quantized = torch.round((block - min_val) / delta)
                quantized = torch.clamp(quantized, 0, n_levels - 1).to(torch.int8)
```

The implementation uses 16 possible codes and divides the clipped range by 15. It temporarily stores each code in an eight-bit tensor. A constant tile has zero step, for which this expression has no explicit guard. The helper retains the minimum, maximum, step and tile origin ([SuperWeightQuantizer.py, L100–L108](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L100-L108)). Dequantization allocates a full FP16 matrix, reconstructs each tile as minimum plus step times code and writes it back at its saved location ([SuperWeightQuantizer.py, L120–L139](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L120-L139)).

## 5. Determine what generation would read

[SuperWeightQuantizer.py, L199–L205](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L199-L205) · commit `53dba7eb592a700d200bb480b1b0a77ef1e68eca`

```python
        W_final = W_dequant.clone()
        for (row, col), original_value in zip(super_weight_coords, super_weight_values):
            W_final[row, col] = original_value
            print(f"Restored super weight at [{row}, {col}] = {original_value:.4f}")
        
        W_final = W_final.to(original_device)
        module.weight.data = W_final
```

Both coordinates overwrite their reconstructed values in the dense tensor. They are not added as a second correction, which would double count any contribution still present after clipping. Every other position in this projection keeps its reconstructed value.

The return record contains the module, coordinates, number of tiles and block shape ([SuperWeightQuantizer.py, L207–L213](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L207-L213)). It does not export a packed matrix, scale tensors or an exception stream. The example's intended second generation uses that same in-memory model, with greedy selection from the final logits ([example_main.py, L16–L20](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/example_main.py#L16-L20), [SuperWeightQuantizer.py, L269–L295](https://github.com/haziq-exe/SuperWeightQuantization/blob/53dba7eb592a700d200bb480b1b0a77ef1e68eca/SuperWeightQuantizer.py#L269-L295)). This is a one-projection simulation of Eq. (2). It establishes neither compact INT4 storage nor a complete model quantization pass.

**Verification boundary.** The coordinate table, call mismatch and transformation order were checked statically. Author code, automatic discovery, threshold tuning, activation restoration and packed inference remain unverified. No downloaded code or model was executed.
