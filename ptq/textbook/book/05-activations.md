# Activation quantization and outliers

A projection has one input channel with unusually large activations. Before fitting a scale, find out what runs at low precision. The same change of units can improve a weight-only kernel and make its integer counterpart less accurate.

## Core

### The error that scaling can move

Take $W$ of shape $m\times d$ and $X$ of shape $d\times n$, with tokens in columns. Choose positive channel multipliers and put them on the diagonal of $D$. The full-precision identity is

$$WX=(WD)(D^{-1}X).$$

Let $Q$ include decoding. Write $U'=Q_W(WD)$ and $Z=D^{-1}X$. With exact activations the reconstructed weight in the original coordinates is $U=U'D^{-1}$. The error from quantizing a transformed weight in column $j$ gets divided by $D_{jj}$ when mapped back. Increasing one multiplier can therefore protect a column. It can also enlarge the step for every weight sharing its group.

With quantized activations the output residual is

$$WX-U'Q_X(Z)=(WD-U')Z+U'(Z-Q_X(Z)).$$

The terms can cancel. Sum them before squaring when scoring a candidate.

One quick check saves an entire search. Suppose both quantizers fit steps proportional to each group’s maximum magnitude, stored exactly. Multiplying a whole group by $k>0$ leaves its integer codes fixed and multiplies its reconstruction by $k$. If every affected group on both sides gets a single multiplier and the factors cancel at each product, the output cannot change. A useful search needs a group that spans differently scaled channels, or some other break in this symmetry.

### A reversal on one dot product

Take $W=(0.75,1)$ and $x=(4,1)^\top$. The target is 4. Multiply the first weight by $d_1$ and divide its input by the same number.

Use seven signed levels per vector. Set the step to the largest magnitude divided by three. Round to nearest with ties to even. The scaled weights and inputs have separate steps.

| First multiplier | Decoded weights | Exact scaled input | Decoded input |
| ---: | --- | --- | --- |
| 1 | (2/3, 1) | (4, 1) | (4, 4/3) |
| 2 | (1.5, 1) | (2, 1) | (2, 4/3) |

With only the weights rounded, the two outputs are $11/3$ and $4$. Choose 2. With both operands rounded, they are $4$ and $13/3$. Choose 1.

In the first row the weight error costs a third of a unit at the output. Rounding the second input upward adds that third back. The second row fixes the weight error and leaves the input error exposed.

This is a useful unit test for a calibration loop. Disable activation rounding and check that the preferred candidate changes. If the two sweeps agree here, inspect whether the evaluator used the deployed activation quantizer and whether it restored the original weights between candidates. Searching the same two divisors against stale weights silently compounds the transformations.

## Methods

### Weight-only search with AWQ

AWQ uses calibration activations to decide which weight channels deserve finer resolution. Collect the mean absolute input per channel after normalization, excluding padding. Let $a_j$ denote that mean. Search a scalar exponent with $D_{jj}=a_j^\alpha$, applying a positive floor for silent channels.

For a single projection the following PyTorch sketch scores the equivalent weights. Here `fake_w` fits the exact deployed grouping and returns decoded weights. The reference path and the score use floating point.

```python
def search(W, X, fake_w):
    W, X = W.float(), X.float()
    a = X.abs().mean(dim=1)
    target = W @ X
    best, choice = float("inf"), None
    for i in range(20):
        d = a.pow(i / 20).clamp_min(1e-4)
        d = d / (d.max() * d.min()).sqrt()
        U = fake_w(W * d[None, :]) / d[None, :]
        cost = (target - U @ X).square().mean().item()
        if cost < best:
            best, choice = cost, d
    return choice
```

For a shared producer, evaluate all affected readers together. Score the attention or MLP output if changes to several projections interact. Keep the input convention fixed. The [AWQ preprocessing loop, lines 193–207](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/pre_quant.py#L193-L207) saves the next layer’s input before the present layer is rescaled and clipped.

[AWQ, p. 5, Eq. 5](https://arxiv.org/pdf/2306.00978v6#page=5) gives the search family. The [released search, lines 118–147](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L118-L147) tests 0 through 0.95, including the normalization above. Record the actual grid. A minimum at its edge merits a wider validation sweep.

### Activation scaling with SmoothQuant

For W8A8, a single large feature can set the step for an entire token. SmoothQuant migrates some of that range into the weights. For each channel collect $a_j=\max_t |X_{jt}|$ and the maximum absolute weight $b_j$ over its column in **every projection sharing that input**.

$$D_{jj}=\frac{a_j^\alpha}{b_j^{1-\alpha}}.$$

At $\alpha=1/2$ both transformed peaks equal $\sqrt{a_j b_j}$. This balances maxima. Select the actual exponent against the joint output loss. Use a positive floor on each statistic or leave unobserved channels unchanged. A zero activation maximum on calibration gives no license to divide by zero later.

For an RMSNorm feeding Q, K and V, divide the gain by the chosen vector and multiply the matching columns of all three matrices. Apply the same rule to gate and up projections sharing an MLP input. If the normalization has an additive bias, divide it too. An extra reader, such as a router, must also receive the compensating change.

Run the transformed block with quantization disabled. Compare outputs on masked batches against the original before measuring any low-precision error. Then enable the intended activation policy. A maximum recomputed on each arriving tensor makes that scale dynamic even if it is shared by every token.

See [SmoothQuant, pp. 4–5, Eq. 4 and Table 2](https://arxiv.org/pdf/2211.10438v7#page=4) and the [RMSNorm implementation, lines 49–71](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L49-L71).

### Separate paths for exceptional channels

Some channels remain expensive to round at any shared step. LLM.int8() selects a set $J$ of input features whose magnitude exceeds a threshold somewhere in the current input matrix. Let $K$ contain the remaining features. With a high-precision branch and an integer branch, compute

$$Y\approx W_{:,J}X_{J,:}+Q_W(W_{:,K})Q_X(X_{K,:}).$$

Estimate the low-precision ranges after excluding the exceptional features. Otherwise the values sent down the expensive path can still set the spacing on the cheap one. Make the partitions disjoint. Zeroing a dense column and adding it back through a side path is a different storage layout from removing it.

The threshold is a runtime decision. If a new token introduces another exceptional feature, the union for its batch can grow. Measure the distribution of $|J|$ separately for long prefill and single-token decoding. Include the cost of forming indices, gathering features and adding the second result. Verify where the more precise weights come from when a previously quiet column first crosses the threshold.

If the offending features are stable, reserve specific weight columns in advance as in OWQ. If the expensive mistakes are scattered, SpQR can isolate individual entries. Both change the layout and the cost of indexing. Neither requires the batch-dependent detection step above.

See [LLM.int8(), p. 5, Eq. 8](https://arxiv.org/pdf/2208.07339v2#page=5), [OWQ, p. 4, Eq. 6](https://arxiv.org/pdf/2306.02272v4#page=4) and [SpQR, p. 7, Algorithm 1](https://arxiv.org/pdf/2306.03078v1#page=7).

### Further reading and implementation checks

A scale search and a clipping search can give different winners even when both report squared output error. In the [AWQ clipping code, lines 35–49](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py#L35-L49), the program compares each group’s contribution separately. If two groups produce errors $e_1$ and $e_2$ on the same output, the full loss contains an interaction.

$$(e_1+e_2)^2=e_1^2+e_2^2+2e_1e_2.$$

Suppose one proposed pair of clipping bounds leaves group errors $(1,-1)$ on every token. Another leaves $(0.4,0.4)$. The grouped objective falls from 2 to 0.32, but the actual squared output error rises from 0 to 0.64. The proxy can guide a cheap search. Verify the selected bounds on the full output.

The [same implementation, lines 69–77](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py#L69-L77) skips certain query and key projections by name. A fused QKV layer or different naming convention can change coverage. Print the actual module list and the shares of winning exponents and clipping ratios at the search endpoints.

For a clean comparison, evaluate four variants with identical grouping and calibration inputs. Use direct rounding, scaling alone, clipping alone and both. For the joint weight and activation case also record the activation axis, when its step is measured and which operands remain in higher precision. Compare memory and latency after export. The [SmoothQuant simulated linear operation, lines 98–107](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L98-L107) illustrates why numerical agreement alone cannot establish integer throughput.

## Future work

### Do exceptional channels travel with a prompt?

A service that batches unrelated prompts gives a useful test of the outlier model. Imagine a French translation sharing a batch with a long program. A feature crossing the threshold once in the program can change the arithmetic used for every French token. In a union-based implementation of [LLM.int8(), Eq. 8](https://arxiv.org/pdf/2208.07339v2#page=5), the batch itself becomes part of the numerical experiment.

One hypothesis is that most crossings identify a small, stable set of features. A static path could capture their benefit and avoid detection. Another is that feature identity follows the task or a particular prefix. In that case the same number of protected features could have very different value across requests.

Estimate the probability $p_j$ that feature $j$ fires at least once in a request. For $b$ independent, identically distributed requests the expected union size is

$$\mathbb{E}|J|=\sum_j (1-(1-p_j)^b).$$

Test this curve on fresh requests, then form deliberately homogeneous and mixed batches matched for length. Compare a fixed list learned on calibration, a per-request list and a batch union. Replay identical token IDs. Use the same high-precision weight source, activation ranges and fallback policy. Log list overlap, changes to a fixed probe’s logits, and latency conditional on union size.

Frequent list changes with negligible loss at fixed static capacity would undermine frequency as a measure of importance. To separate batching from floating-point reduction order, repeat with a frozen list on the same batch shapes. A remaining logit shift needs another explanation.

### How much does a shared scale cost?

A single RMSNorm gain can encode one diagonal change of units for Q, K and V. The search is economical, but those three readers use the normalized state for different purposes. For example, rounding V perturbs the values of a weighted average. Rounding K can redirect attention altogether. Is sharing a scale ever the dominant obstacle to improving attention accuracy?

Use the [SmoothQuant shared maximum](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L49-L71) as a baseline. Fit two numerical controls with identical calibration data. First search one common vector using the error at the attention output. Then allow a separate vector for each reader, explicitly rescaling the input three times. Alternate updates across readers. Keep the common choice available in the second search. Match the number of block evaluations and vary that budget to check for optimization effects.

Record both the output error and the share of queries whose highest-scoring key changes. Split by the dense gap between the first and second attention scores. If the separate scales help primarily on small gaps, repeat with Q and K protected in turn. Keep the original positional transform and quantize the cache at the intended insertion point.

A persistent gap would motivate an intermediate implementation. Split V from a shared QK path and try folding its extra multiplier into activation packing. Time the extra reads, scale reductions and any loss of fused QKV execution. If gains disappear after matching the search budget or after cache rounding, the case for a more complicated kernel weakens.
