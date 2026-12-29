# What does four bits tell you about a product?

**Find the other numbers that change when one input changes.** A token-wide integer grid, a fixed channel bias and a scale shared by 32 features give different answers. A fractional rate on a weight matrix can leave the inputs entirely unquantized. This distinction determines which errors a control can isolate.

| Implementation | What a low-bit value means | What else you need to decode it |
|---|---|---|
| [QUIK](traces/QUIK.md) | Signed integer in the ordinary columns | Activation minimum and step, output weight scale and row sum, protected feature indices and weights |
| [LLM-FP4](traces/LLM-FP4.md) | Simulated floating level with a fitted exponent and mantissa split | Operand format, row bias or activation channel bias and its shared interval |
| [FP-Quant](traces/FP-Quant.md) | E2M1 value in a microscaling block | Post-transform group boundary, encoded group scale and global multiplier |
| [Q-Palette](traces/Q-Palette.md) | Bits spent on a scalar, vector or trellis transition in the weights | Chosen decoder, lookup data, input transform, output scales and any split between codecs |

## Move an outlier across a boundary

Probe the **input of the quantizer**, after any rotation. Use 32 consecutive ordinary features, with index 0 equal to 1.125, index 1 equal to zero and index 2 equal to 6. Start index 16 at 6 and raise it to 24. Keep all other values in [0,6]. For a wider layer, repeat the test away from padding and keep the remaining features within the same range. Inspect the reconstructed value at index 0 before taking the dot product.

| Frozen setup | Before | After | Reason |
|---|---:|---:|---|
| QUIK asymmetric INT4, both features ordinary | 1.2 | 1.6 | The step across ordinary features changes from 0.4 to 1.6. |
| LLM-FP4, E2M1 with effective bias 1 at index 0 | 1 | 1 | The fitted channel bias stays fixed at inference. |
| FP-Quant MXFP4, min–max | 4/3 | 0 | The shared effective step multiplier changes from 4/3 to 16/3. |
| FP-Quant NVFP4, min–max with global multiplier 112 | 1 | 1 | The first 16 features keep maximum 6, encoded scale 112 and effective multiplier 1. |
| Q-Palette, weight-only projection | 1.125 | 1.125 | The input at this position stays in floating point. |

The MX case moves from a normalized magnitude of 0.84375 to about 0.211. The smallest positive E2M1 level is 0.5, so the second value rounds to zero. Move the 24 to index 15 and repeat. NV now shares that peak with the probe. Its encoded scale becomes 448 and effective multiplier 4, so 1.125 rounds to 2. Keeping the global multiplier fixed prevents the test from also measuring global-scale tracking.

These are scalar predictions under the stated conditions. In QUIK repeat with the moving feature protected and a separate ordinary feature fixed at 6. If the ordinary grid still changes, inspect the index partition. In a transformed model, moving one coordinate **before** the transform can spread it across many groups. That experiment asks a different question.

## Identify the first operation that diverges

**Equal codes, different products.** Reconstruct both operands before the multiply. For QUIK a signed INT4 activation k represents `s k + a + 8s`, where a is the ordinary minimum. Dropping the constant changes the output by `(a+8s) × sum(ordinary decoded weights)`. A test row with zero sum cannot detect this bug. For FP-Quant the corresponding scale issue is multiplicative. Decoding an MX group with its stored scale alone makes its values three times too large in the traced path.

**Different codes at the same normalized value.** Verify that the format really is E2M1 and that scale arithmetic agrees. Then try 0.75 and its immediate representable neighbors. FP-Quant's calibration maps 0.75 to 1 and the traced pseudoquantization kernel maps it to 0.5. Agreement on either side helps distinguish midpoint handling from a whole-group mismatch. A simulated result cannot resolve the tie convention of a separate packed kernel.

**Different widths under a shared budget.** Count the bytes on the same projection. For a 4,096-square matrix, MX codes and local scales cost 8.5 MiB and NV costs 9 MiB. QUIK with 256 FP16 columns already spends 9.5 MiB on weights alone. Q-Palette's uniform 3.25-bit trellis choice spends about 6.502 MiB including its lookup table, before sign and row metadata. LLM-FP4 saves fitted parameters for a floating model. A four-bit label supplies no packed byte count for that artifact. Include omitted metadata and check what remains resident before using these arithmetic totals in a memory comparison.

## Test the latency claim on the selected route

For a Q-Palette plan targeting 200 tokens per second, the batch-one allowance is 5 ms per token. Suppose other operations cost 4.7 ms. Charging a candidate 0.2 ms makes it feasible, while charging 0.4 ms rules it out. In the optional CUDA Core search, the saved string flag and the optimizer's integer comparison can select different coefficient keys. Recompute the cost using the saved backend and merge flags before blaming measurement noise. The numbers here are synthetic.

Finally, compare prefill and cached decode separately. QUIK's example benchmark starts each window with no past. Q-Palette's mixed trellis path switches between a small-row product and full decompression above eight flattened rows. For either one, record actual sequence lengths, flattened row counts and the kernel invoked. Only a paired run on the same workload can establish a throughput ordering.

Continue with [allocation](allocation.md), [rounding](rounding.md) or [mixed precision](../core/mixed-precision.md).
