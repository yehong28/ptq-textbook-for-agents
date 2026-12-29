# What did the extra bit buy?

An added bit can refine a code, protect an exceptional value or identify which decoder to use. Ask which bytes the consumer reads and how they change the output. A lower reconstruction loss can come from changing the target before any bits are spent.

## Start with a projection that fits on paper

Take 4,096 rows of 4,096 weights. Encode groups of eight with additive tables shared across the projection. Use FP16 entries, one FP16 scale per row and no padding. Both [AQLM](traces/AQLM.md) designs below spend 16 index bits on every eight weights. There are 2,097,152 groups.

| Quantity in bytes | One 16-bit index | Two 8-bit indices |
|---|---:|---:|
| Indices | 4,194,304 | 4,194,304 |
| Tables | 1,048,576 | 8,192 |
| Row scales | 8,192 | 8,192 |
| Total | 5,251,072 | 4,210,688 |
| Effective bits per weight | 2.50390625 | 2.0078125 |

That difference is 1,040,384 bytes for this projection. The two-book representation forms sums of two vectors. Even when all 65,536 pairs decode to different values, those vectors share parameters. For example, the sum of entries (i, j) and (k, l) equals the sum of entries (i, l) and (k, j). A free table need not obey this identity. Equal numbers of addresses give different fitting problems.

Now hold the table size fixed and reduce the row count to 128. Keeping one shared table per projection makes the 16-bit design cost 18.00390625 bits per weight. Even a raw FP16 copy is smaller. For this table, the break-even condition against FP16 is `2 + 16/4096 + 8 × 1048576 / (4096 × rows) < 16`. The smallest integer row count is 147. Recompute the threshold if the tables are sharded or shared across projections. Check [the arithmetic](comparisons.py) before extrapolating a large-layer ratio to every expert.

## Allocate the bit to a decision

| Decision | What the consumer needs | Test that isolates it |
|---|---|---|
| [BiLLM](traces/BiLLM.md) spends a second sign on selected columns | Group membership, offsets, scales, signs and a tie convention | Compare masks fitted on scores with signs fitted on weights. Check a centered zero. Compare one block with two to expose feedback. |
| [SqueezeLLM](traces/SqueezeLLM.md) restores sparse entries | A dense index and its actual decoded value, plus sparse indices and values | At one extracted position, verify that dense value plus correction equals the intended value. Zero input to a codebook can decode to a nonzero centroid. |
| [SliM-LLM](traces/SliM-LLM.md) exchanges bits between input groups | A width plan and the matching grids | Replay an identical plan from a pristine calibration matrix. Compare the dead-column mask before evaluating quality. |
| [MC-MoE](traces/MC-MoE.md) assigns widths across experts | One width per expert, a packing scheme and the route taken by each token | Expand every plan to block and expert IDs. Refit independently at each budget and freeze routes for the first distortion comparison. |

A budget constraint does not impose an ordering on individual assignments. Block 18 of MC-MoE is a concrete counterexample. At 19 bits the eight widths are `3 1 3 3 3 3 1 2`. At 20 bits they are `2 1 3 3 3 3 3 2`. The total rises by one while expert 0 gives back a bit. Across all adjacent budgets in the nine supplied files there are 36 such decreases. An optimizer that forbids decreases searches a smaller feasible set. Count these changes before using the previous budget as a hard constraint.

For this block, suppose a workload calls only experts 0 and 1 with equal frequency. The mean selected width falls from 2 to 1.5, though the stored mean rises from 2.375 to 2.5. A workload calling only experts 6 and 7 sees its selected mean rise from 1.5 to 2.5. Neither frequency-weighted mean measures memory traffic. One expert's weights can serve a batch of tokens, and the implementation may decode an entire group even for one selected row.

## Follow one address across the export boundary

**Wrong answer only on selected input columns.** In [VPTQ](traces/VPTQ.md), separate the address in packed, permuted order from the input column that supplies its scale and offset. Test one nontrivial cycle of the permutation with unequal scales and unit-vector inputs. Include a packed field crossing a word boundary. A constant input can hide a permutation error. Then repeat with one, two and three flattened rows to check dispatch.

**Integers match but decoded values disagree.** In [DeepCompressor](traces/deepcompressor.md), a group can use a post-scale zero. For code 6, subscale 3, post-scale zero 8 and row scale 1/8, the weight is `(6 × 3 − 8)/8 = 1.25`. Subtracting 8 first gives −0.75. This exact two-unit gap survives even with perfect nibble extraction. Check the [consumer](traces/omniserve.md) against the producer's convention before changing calibration.

**Decoded values match but the teacher gap remains.** In [QEP](traces/qep.md), a fitted continuous weight of 2.25 can round straight back to 2. Record original W, corrected C and decoded U on paired teacher inputs X and student inputs Z. Compare `WX−WZ`, `WX−CZ` and `WX−UZ`. The second comparison tests whether the correction helped and the third tests whether that gain survived the available codes. Keep the correction's damping separate from the rounding solver's damping.

## What to record with a result

Preserve an actual shape and a reconstruction equation for each tensor family. Count codes, tables, scales, masks, sparse indices, padding and any high-precision copy that stays resident. Distinguish checkpoint bytes, peak live bytes while converting and bytes read by a request. Report one held-out loss with fixed routes or token histories and one with those choices free to change. The first isolates the representation. The second measures what happens when its outputs affect future computation.

Continue with [mixed precision](../core/mixed-precision.md), [vector codes](../core/vectors.md) or [routing and coverage](../core/experts.md).
