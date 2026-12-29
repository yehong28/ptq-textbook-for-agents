# OWQ and the six columns that stay in floating point

The 3.01-bit example for LLaMA-7B protects six columns of each 4,096 by 4,096 attention matrix. They can finish with **different values from the checkpoint** even though the quantizer never rounds them. Following the last update explains why, and following the packer explains what those columns cost.

Source revision `03cfc9941cfbe951ca7dbc614c66bc625fbb9857`. This is a static trace of [the two LLaMA examples](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/README.md#L75-L108). [Paper and table notes](https://arxiv.org/abs/2306.02272v4) cover the separate weak column tuning experiments.

## From C4 to the first decoder block

```text
python main.py huggyllama/llama-7b c4 --wbits 3 --target_bit 3.01
```

The script uses 128 examples, seed zero, asymmetric grids, a single grid per output row and damping 0.01. Sequence length follows the model configuration, with 2,048 as a fallback. The dtype defaults to automatic selection. [Parser](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L367-L420) · [Model setup](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L465-L492) · [Argument processing](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/utils/misc.py#L39-L81)

A temporary first block records each incoming hidden state and raises an exception to stop that forward pass. The loop catches every ValueError, so check the capture count if a different model fails. It keeps a single set of keyword arguments from the final call. This assumes compatible masks and positions for the entire batch. Two device buffers alternate as inputs and outputs. For FP16, 128 × 2,048 × 4,096 × 2 bytes is 2 GiB per buffer before weights and fitting workspace. The script replays the converted block to feed its successor. Within a block it collects all the projections together unless `--true-sequential` splits them into ordered groups. [Capture](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L21-L68) · [Hooks and replay](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L91-L165)

## How a budget becomes six indices

The code divides the nominal extra capacity across the enabled projections. All seven are enabled by default. Their multipliers are 1 for attention and 0.375 for the MLP. Each projection gets its input width times that multiplier times `12 × (3.01 − 3) / (16 − 3) / 7`. Round to the nearest integer, then increase odd counts by one. This turns 5.401 into 6 in attention, 2.025 into 2 for up and gate, and 5.444 into 6 for the 11,008-wide down projection. Changing a target slightly can leave every allocation identical. [Budget](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L70-L89) · [LLaMA dimensions and order](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/model_config.json#L26-L50) · [Layer selection](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/utils/misc.py#L123-L140)

For a linear map with weights [output, input], the hook flattens examples and tokens, transposes, casts to float and accumulates twice the input Gram matrix divided by the number of examples. Equal-length windows give the same ranking as dividing by the number of tokens. With unequal lengths, a longer sequence contributes more terms. A trial quantizer fits every row and sums squared weight errors down each column. Multiplying that error by the corresponding Gram diagonal estimates the output loss of rounding the column alone. The top six move to the right end. The export list sorts their original indices, separately from the solve order. [Moment and ranking](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/recon.py#L35-L82) · [Trial fit](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L124-L136)

The trial and final grids differ. The trial uses 40 widths on the whole row. The final fit uses 100 on its unprotected portion. The option called `mse` actually minimizes the mean absolute error raised elementwise to **2.4** before averaging. At three bits the asymmetric loop tests eight zero points per width. Furthermore, simply removing the target argument switches the default to min–max in argument processing. A direct comparison of those two commands changes more than column protection. [Loss definition](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/quant.py#L42-L56) · [Search](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/quant.py#L105-L131) · [Default override](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/utils/misc.py#L69-L81)

## Why the saved values move

GPTQ supplies the damped inverse factor and the sequential error update. OWQ keeps selected columns available to absorb that error. In `fasterquant`, the outer loop stops at the last ordinary column. **The trailing update at line 150 extends to the end of the matrix.** Only afterward does line 157 copy the protected tail into the result and undo the permutation. This is the key distinction from copying original outliers back. [Factorization and solve](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/recon.py#L97-L164)

Take one row with an ordinary weight 0.4 rounded to 0 and a protected weight 1.0. Suppose the upper inverse factor has first row [1, −0.5]. The normalized error is 0.4. The protected value becomes 1.0 − 0.4 × (−0.5) = 1.2. For an input [1, 2] the original output is 2.4 and the updated output is also 2.4. Restoring 1.0 would give 2.0. An input [0, 1] reverses the preference. The benefit depends on which correlations survive beyond calibration.

## Accounting for a packed layer

The first command evaluates dense floating-point reconstructions. The README's save example adds `--no-eval --save llama-7b_3_01.pth --packing`. Benchmarking exits before saving. [Program order](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L494-L528) · [Checkpoint branches](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/utils/modelutils.py#L105-L129)

For one 4,096-square FP16 projection, the registered packed buffers occupy the following space. [Buffer definitions](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/quant.py#L261-L284) · [Bit layout](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/quant.py#L290-L353)

| Buffer | Shape and storage | Bytes |
|---|---|---:|
| qweight | 384 × 4,096 int32 | 6,291,456 |
| scales and bias | Two vectors of 4,096 FP16, even for zero bias | 16,384 |
| zeros | Two four-bit fields per byte | 2,048 |
| oweight | 6 × 4,096 FP16 | 49,152 |
| outlieridx | Six int32 | 24 |
| Total | 16,777,216 original weights | 6,359,064 |

That gives **3.03224 bits per weight** for this layer, excluding file framing. The packer still assigns every protected position a three-bit code equal to the row's zero point. Compare the paper's [Appendix B.2 accounting](https://arxiv.org/abs/2306.02272v4), which separately discusses a storage-saving layout and a 3.012-bit estimate with placeholder codes. The layer calculation includes metadata and actual integer counts. Neither quantity establishes whole-model file size.

On reload the loader reads the base model too. The ordinary kernel setup promotes protected weights and scales to FP32. The faster option requires even counts. A single flattened token reaches an outlier matrix-vector kernel. More tokens trigger reconstruction of the dense matrix, overwriting the selected rows before a floating-point linear call. A batch of one with a long prompt takes the latter branch. [Loader](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/utils/modelutils.py#L43-L77) · [Dispatch](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/quant.py#L355-L450) · [Reconstruction](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/quant.py#L221-L238)

## What would isolate the gain?

Table 2 reports LLaMA-7B WikiText-2 perplexity of 8.13 for three-bit OPTQ and 6.66 for 3.01-bit OWQ. To isolate compensation, keep the selected indices, row grids, order and calibration fixed. Compare the updated tail with the original values restored. First test one block on held-out tokens, then compare paired token losses with a packed reload for each. If restoring the original values works equally well, the result supports preserving precision but gives little evidence for compensation into the tail.

The [hardware note](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/README.md#L65-L71) reports a single 80 GB A100 and reconstruction through 30B on a 24 GB RTX 3090. The paper reports under three hours for OPT-66B on an A100. Neither supplies the elapsed time here for a LLaMA-7B fit. On 80 GB the relevant checks are a one-block replay, a full fit, and a separate packed evaluation. Reproducing all model sizes, datasets and fine-tuning runs goes beyond those checks. No model or CUDA kernel ran for this trace.

[Compare implementations](../rounding.md) · [Check the arithmetic](../checks/rotations.py)
