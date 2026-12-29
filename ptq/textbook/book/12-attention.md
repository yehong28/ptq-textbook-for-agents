# Attention arithmetic

Keeping the keys and values in FP16 still leaves two large matrix products inside attention. A kernel can lower the precision of either product while leaving the stored cache untouched. The difficult part is that the first product decides which errors in the second one will matter.

## Core

### Two products with different reduction axes

Here tokens occupy rows, following the attention papers. In one head, $Q$ contains queries, $K$ keys and $V$ values. Each query and key has width $d_h$. With additive mask and bias $B$, attention computes

$$S=QK^\top/\sqrt{d_h}+B,\qquad P=\mathrm{softmax}(S),\qquad O=PV.$$

Softmax acts across each row. Start with symmetric INT8 codes from $-127$ to $127$. Give every query and key row a scale equal to its maximum magnitude divided by 127. Use step one for a zero row. Here is a NumPy reference for the first product, with integer code matrices and one-dimensional scale arrays.

```python
import numpy as np

def scores(cq, ck, sq, sk):
    dots = cq.astype(np.int32) @ ck.astype(np.int32).T
    scale = sq[:, None] * sk[None, :]
    return dots * scale / np.sqrt(cq.shape[1])
```

Each score sees one scale product across the head dimension. Restore those units before adding biases and applying the mask. A masked entry gets negative infinity.

In $PV$ the reduction runs over **tokens**. A scale for each value token now sits inside the sum. To keep a single scale product per output entry, try a scale per row of $P$ and per column of $V$. The axes are legal. The remaining question is whether a uniform grid preserves the attention mass that matters.

### Stable softmax without a probability matrix

For one row of scores $s_t$, subtract the largest visible score $m$ before exponentiation. The ratio is unchanged, even when the raw exponentials would overflow.

$$y=\frac{\sum_t e^{s_t-m}v_t}{\sum_t e^{s_t-m}}.$$

A tiled kernel learns the maximum gradually. Keep the current maximum $m$, denominator $\ell$ and vector numerator $u$. For each new tile $J$, skip masked entries and set

$$m'=\max(m,\max_{t\in J}s_t),\qquad a=e^{m-m'}.$$

$$r_t=e^{s_t-m'},\quad \ell'=a\ell+\sum_{t\in J}r_t,\quad u'=au+\sum_{t\in J}r_tv_t.$$

Initialize $m=-\infty$, $\ell=0$, $u=0$. Skip tiles with no visible entries. An entirely masked row needs an explicit output convention. Without that guard, subtracting two negative infinities can produce a NaN.

Take two one-token tiles with scores $0,\log 3$ and scalar values $2,6$. After the first tile, $\ell=1$ and $u=2$. The next tile raises the maximum. Multiply both old sums by $1/3$ before adding the new contribution. The result is $(2/3+6)/(1/3+1)=5$. Averaging the two independently normalized tile results gives 4.

This is the forward recurrence in [FlashAttention-2, §3.1 and Algorithm 1](https://arxiv.org/pdf/2307.08691#page=6). The second matrix product consumes the **unnormalized** tile weights $r_t$, often written $\widetilde P$. The division by the final denominator happens only after visiting every tile.

### A small weight can belong to a large tail

Keep the scores and values exact. Quantize the unnormalized weights only for the value product, leaving the denominator in high precision. For a single tile, the output error is exactly

$$\hat y-y=\frac{\sum_t(\hat r_t-r_t)v_t}{\sum_t r_t}.$$

Put one score at zero and 256 scores at $-\log 512$. The largest weight is 1. Each other weight is $1/512$. Give the first position value zero and every other position value 6. The 256 small weights have total mass $1/2$, so the answer is $3/1.5=2$.

With step $1/127$, every small weight rounds to zero. The answer becomes zero. Renormalizing the surviving weights also gives zero. The lost positions were carrying the entire signal.

Change every value to 6. The exact answer is now 6. With the original denominator and rounded numerator the answer is 4. Renormalizing the surviving weights does recover 6 in this case.

These tests isolate two effects. Rounding can change the sum of the weights used by the value product. It can also change the mix of values even after correcting that sum. A constant-value head reveals the first problem. A head where many low-weight tokens share a distinctive value reveals the second. Test both before relying on an average error per probability entry.

## Methods

### SageAttention centers keys before INT8 products

A large common component across keys consumes dynamic range yet carries no information about which position should win. Let $\mu$ be the mean key vector across tokens. Subtract it after any rotary embedding. For a given query each visible logit moves by the same amount,

$$q^\top(k_t-\mu)/\sqrt{d_h}=q^\top k_t/\sqrt{d_h}-q^\top\mu/\sqrt{d_h}.$$

The exact softmax is unchanged. A common shift still cancels in the presence of a fixed additive mask or bias.

Consider a scalar query 1 and keys 1,024 and 1,025. A shared INT8 step of $1025/127$ makes both codes 127. Attention on the second key falls from $1/(1+e^{-1})$, about 0.731, to 0.5. Subtract 1,024.5 first. The centered keys $-0.5,0.5$ use opposite endpoints of a much finer grid and recover the original probability.

[SageAttention, equation 6 and Table 6](https://arxiv.org/html/2410.02367v9#S4), uses key centering with several kernel choices. Its SAGEAttn-B variant quantizes queries and centered keys by block to INT8, retains floating online softmax and computes the value product with FP16 operands and FP16 accumulation. The choice keeps small weights off a uniform integer grid.

The shift must be common to every key a query compares. Subtracting a different mean in each key tile changes relative attention between tiles. To use tile means, restore each tile's omitted score offset before updating the running maximum.

### SageAttention2 restores the query correction

At four bits even a modest outlier can absorb most of the grid. [SageAttention2, §§3.1–3.2](https://arxiv.org/html/2411.10958v7#S3), additionally centers the queries within a tile. Let $\nu$ be that tile's mean query and $k'_t=k_t-\mu$. Ignoring the common score shift and writing the products before division by $\sqrt{d_h}$, the required score is

$$q^\top k'_t=(q-\nu)^\top k'_t+\nu^\top k'_t.$$

The last term changes with the key. Compute this correction vector once for all query rows in the tile, then add it to the decoded INT4 product.

Take scalar queries 1 and 3 and centered keys $-1,1$. The mean query is 2. Centering makes the first query $-1$, reversing its preference. Its scores become $(1,-1)$. Adding the correction $(-2,2)$ restores $(-1,1)$. With one query in the tile, the centered query is zero and the correction does all the work. The opportunity to amortize this operation depends on the number of query rows.

The paper also groups scales by the layout of a GPU matrix instruction. Query rows spaced eight apart within a warp's tile can share a scale. Key rows are grouped in corresponding pairs repeated every eight positions. Each thread can apply one scale product to its output fragment. Copying that pattern to another instruction requires checking the thread-to-output mapping again.

### The accumulator limits the FP8 range

[SageAttention2, §§3.3–3.4](https://arxiv.org/html/2411.10958v7#S3), uses FP8 E4M3 for the second product, scaling the unnormalized weights by 448 and fitting values per channel. The floating exponent helps retain small positive weights. The authors also observed reduced effective accumulation precision on the instructions they tested. Their implementation accumulates short tile products separately, then combines them in an FP32 buffer.

[SageAttention2++, equations 1–3](https://arxiv.org/html/2505.21136v3#S3), explores an FP8 multiply with FP16 accumulation. Now a bound on the **scaled operands** is essential. Suppose the largest encoded magnitudes are $A$ and $B$. A group of 32 products can reach $32AB$ before any external scales are restored. FP16 tops out at 65,504. Two values near 448 already overflow that range in a single product.

To combine two successive groups before transferring to FP32, impose

$$64AB\leq 65504.$$

The paper chooses $A=224$ and $B=4.5$, so the bound is 64,512. Increasing $B$ to 9 would fit a single group and fail the two-group bound. Each conversion saved changes how much headroom the operands need.

This calculation bounds the exact partial sum starting from zero. It leaves rounding error, subnormal handling and hardware reduction order to be tested. Construct same-sign products for overflow and alternating signs for cancellation. Compare short and long reductions while holding the encoded operands fixed.

### SageAttention3 protects the scale itself

[SageAttention3, Algorithm 1 and equation 5](https://arxiv.org/html/2505.11594v3#S3), uses microscaled FP4 for both products. In the selected NVFP4 format, groups of 16 use E2M1 values with maximum magnitude 6 and an E4M3 scale. The scale can be the first quantity to disappear.

Consider a row of a softmax tile with maximum 1. One group of 16 has every weight equal to $2^{-10}$. Its ideal local scale is $2^{-10}/6$. The smallest positive E4M3 subnormal is $2^{-9}$ [FP8 Formats for Deep Learning, Table 1](https://arxiv.org/pdf/2209.05433#page=3). Rounding that scale to nearest gives zero. A zero-scale fallback discards the group.

First introduce an FP32 outer step for the row of this tile,

$$s_1=\max_t r_t/(448\times6).$$

Divide all its entries by $s_1$, then fit the FP4 groups. The small entries become $2688/1024=2.625$. Their group step is $2.625/6=0.4375$, exactly representable in E4M3. Code 6 reconstructs each scaled entry. Apply $s_1$ to the tile product before combining it with earlier contributions. The small weights now survive exactly in this example.

The largest group sets the outer step, so a much smaller group can still underflow. Handle rows whose tile weights all vanish without dividing by zero. Keep the denominator in its original units. Using the rescaled weights there would mix incompatible units across tiles.

### Locate an error in a fused implementation

Capture the actual query, key and value tensors entering one head after positional transforms. Save masks, score biases, scale factors and the order of tiles. Compute a stable floating-point reference on a small subset of rows. The CPU examples in `attention_checks.py` check the mathematical transformations independently of a GPU.

Replace one operation at a time. A useful trace includes the following comparisons.

| Change | Check |
| --- | --- |
| Centering only | Row score differences |
| Quantized query and key | Attention on competing positions |
| Rounded tile weights | Constant-value output |
| Rounded values | Output using original weights |
| Narrow accumulation | Same codes, wider reference sum |

For centering, subtract one common visible score from every score in that row before comparing. Raw scores can differ substantially for an exact transformation. For the full pipeline also compare output error after concatenating heads and applying the output projection. Some directions are amplified there.

Test short last tiles, entirely masked tiles and sequences crossing a tile boundary. Keep the same inputs when comparing kernels. A prefill call containing many queries and a one-query decode call can select different implementations. Record whether the requested path actually ran.

Collect latency measurements separately from the trace. Include centering, scale estimation, query correction and any data rearrangement needed to feed the kernel. A throughput figure for a matrix instruction alone cannot establish the cost of this attention operation.

## Future work

### Does a masked suffix change the prefix?

In real arithmetic a common key shift disappears from every softmax row. With finite grids, the shift can determine which distinctions survive. A causal mask excludes future logits. It does not automatically exclude future keys from the statistics used to encode visible keys.

Use a scalar query of 1 with visible keys 0 and 1. Append a masked key of 2. A global mean of 1 leaves visible keys $-1,0$, reproduced exactly on a shared symmetric INT8 grid fitted to those two values. Change only the masked key to 4,097. The mean becomes 1,366. Both visible keys now round to the same code. The probability on the second position changes from 0.731 to 0.5. The visible grid was fitted without the masked token in both cases.

How large is this effect on ordinary prompts? Hold a prefix fixed and vary only the suffix across natural continuations, shuffled text and padding. Compare whole-sequence means, prefix-local means with the required tile corrections, and fixed shifts estimated offline. First isolate key centering with full-precision queries. Then repeat with query centering and block scales. Keep tile shapes and execution order fixed to separate changes in statistics from ordinary numerical variation.

Measure prefix-logit drift, changed greedy choices and disagreement between batched prefill and incremental replay. Include a floating-point control. If changing the statistics leaves drift at that control level, investigate masking and reduction order. If suffix dependence follows the centering window, evaluate whether a causal rule restores agreement at an acceptable preprocessing cost.

### Which small weights need more precision?

The tail example is deliberately coherent. If the same low-weight positions carry independent, centered values, their sum may nearly cancel. A kernel that protects every small weight spends resources even when the missing contribution would be negligible. Could a cheap statistic of the value tile identify the important cases?

Capture complete attention tiles and replay a low-bit value product. Compare three policies with the same fraction of tiles recomputed at higher precision. Rank tiles by discarded weight mass, by that mass times the norm of the mean value, or by an independent random score. Include an offline reference ranking using the actual lost output vector. Its cost makes it unsuitable for online selection, but its advantage measures the room for a better predictor.

Shuffle value rows within each tile while holding the scores and value histogram fixed. A predictor based only on mass and mean cannot see this change. If its accuracy collapses, the association between specific keys and values carries information the predictor misses. Also repeat with constant values and exact normalization to isolate denominator mismatch.

Measure the final error after all tile contributions have been rescaled and summed. Correcting one tile can remove cancellation with another. Require gains on held-out heads and downstream tasks. Only then benchmark a fused selector, charging for statistics, divergent execution and collecting rare fallback tiles. If an oracle ranking barely improves over uniform precision at the same budget, additional selection logic has little numerical justification.
