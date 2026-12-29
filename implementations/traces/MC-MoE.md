# MC-MoE can lower an expert's precision when the budget rises

Do not initialize the next budget by promoting experts and freezing previous promotions. In the released Mixtral-8×7B plans, block 18 changes from [3,1,3,3,3,3,1,2] at budget 19 to [2,1,3,3,3,3,3,2] at budget 20. Expert 0 gives back a bit. Expert 6 gains two. All indices here start at zero.

Source revision `7aa062c251f9992d03e86ead7a63eb0c11d2c1f4`. [MC-MoE, Eqs. 3–4 and Fig. 10](https://arxiv.org/abs/2410.06270v2) · [Mixtral example](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/README.md#L36-L52)

## Which quantity does the filename describe?

The [launcher](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/scripts/quant.sh#L1-L12) supplies a dictionary of block IDs, each mapped to eight expert IDs and their widths. For the README's 20-bit combination, the mean over experts is 20/8 = 2.5. The program uses a base of two, adds one for high experts and subtracts one for low experts. The [three matrices per expert](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L21-L46) share that decision. The [assignment logic](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L148-L186) passes attention precision to other selected modules. A different base width would reinterpret the same plan. Whole-model bits also depend on the non-expert weights, scale and zero storage, and padding.

I inspected the integer dictionary entries in all nine supplied plans by reading the pickle opcodes as data. The check covers 32 blocks × 8 experts × 9 budgets, or 2,304 assignments. Every block sums exactly to its filename budget and has at least one two-bit and one three-bit expert. The last column counts decreases relative to the preceding file, comparing the same expert and block each time.

| Budget | Mean expert bits | One bit | Two bits | Three bits | Decreases |
|---|---:|---:|---:|---:|---:|
| 12 | 1.500 | 160 | 64 | 32 | — |
| 13 | 1.625 | 158 | 36 | 62 | 7 |
| 14 | 1.750 | 126 | 68 | 62 | 1 |
| 15 | 1.875 | 125 | 38 | 93 | 6 |
| 16 | 2.000 | 94 | 68 | 94 | 4 |
| 17 | 2.125 | 93 | 38 | 125 | 8 |
| 18 | 2.250 | 62 | 68 | 126 | 3 |
| 19 | 2.375 | 61 | 38 | 157 | 4 |
| 20 | 2.500 | 30 | 68 | 158 | 3 |

These 36 decreases are events across eight transitions, potentially involving the same expert more than once. At budget 16 a uniform two-bit assignment has exactly the same average. It is excluded by the minimum representation constraints. Keep it as an external control.

## What evidence reaches the allocator?

[Factor collection](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/awareness.py#L87-L110) loads the model for routing statistics and again for isolated distortion. In [the routing wrapper](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L49-L76), a token's gate probabilities are computed across all experts. The code selects the top entries, accumulates the **original** probabilities and increments counts, then renormalizes the selected subset for dispatch. If selected probabilities are 0.4 and 0.2, the statistics receive 0.4 and 0.2, while the expert outputs are weighted by 2/3 and 1/3. A monitor that collects only dispatched weights records a different statistic.

For distortion, [order_quant](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/models/wrapper.py#L243-L278) clones one expert's three matrices, rounds all three with block width 128 at each candidate precision, replays cached MoE inputs, sums norms of differences from the stored outputs and restores the original weights between trials. Summing norms over samples differs from the norm after concatenation. Errors of lengths three and four cost seven in the former and five in the latter. The isolated score already reflects which tokens reached the expert and what gate mass they had. Frequency and gate weighting can emphasize those tokens again.

## A solver detail that can reverse the winner

[The objective builder](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L23-L45) normalizes the count and weight tensors within the block when requested. With f for normalized count, w for normalized mass and e for the isolated loss, its coefficient is 1,000 × f^alpha × w^beta × e^alpha. [CLI defaults](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L99-L132) supply alpha = 1, beta = 1.5 and gama = 2. The coefficient reuses alpha for e. Changing gama alone leaves the constructed coefficients unchanged. The [paper's objective](https://arxiv.org/pdf/2410.06270v2#page=6) gives distortion an independent exponent.

Consider two experts of equal significance with one upgrade available. A's distortion goes from 10 to 8, B's from 4 to 1. Linear loss saves 2 versus 3 and favors B. Squared loss saves 36 versus 15 and favors A. The example isolates the exponent with all other experts fixed. It cannot tell us which version generated the supplied plans.

The [linear program](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/precision_solver.py#L47-L72) limits total bits with an inequality and chooses exactly one width per expert. Each block has just 3⁸ = 6,561 unconstrained assignments. Enumerating them with the same coefficients and constraints provides an independent check. Compare objective values before comparing exact assignments, since ties may admit several optima. Decode the expert ID from the variable name when auditing the result. The release zips selected widths in solver traversal order with increasing expert IDs.

Use the [independent check](../checks/allocation.py) with the argument `--plans` pointing to `experts_mixture_bit_selection` in the pinned checkout to repeat the count. It reads only integer entries and checks the opcode types without deserializing Python objects.

## Which artifact can be evaluated?

The [conversion pass](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/main.py#L188-L223) fits GPTQ on the selected linears. With packing enabled it installs [QLinear](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L524-L575), reshaping into groups of 128 for the example and storing shape, width, scale, zero and packing type. [The PyTorch path](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/quant/QLinear.py#L649-L670) materializes dequantized weights for matrix multiplication. [Saving](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/utils/pack.py#L35-L52) writes qmodel.pt. For a round trip, compare each expert's output before and after reload with the same routing indices, then allow the router to respond to earlier errors. Hold online dynamic pruning off for the first comparison.

The [factor collector](https://github.com/Aaronhuang-778/MC-MoE/blob/7aa062c251f9992d03e86ead7a63eb0c11d2c1f4/expert_weight.py#L63-L85) explicitly moves later blocks to a second CUDA device. The paper reports fitting 8×7B on two 80 GB A100s and evaluating the compressed model on one. A single device can check a reduced expert or a compatible prepared checkpoint without establishing the full fitting cost. No model, solver or kernel was run here.

[Compare implementations](../allocation.md) · [Check the arithmetic](../checks/allocation.py)
