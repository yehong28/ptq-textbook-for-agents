# Binary and ternary networks

A binary weight group contains a sequence of signs and, usually, one shared magnitude. A weight close to zero has to take the same magnitude as the largest weight in its group. Giving the group a third symbol changes which entries have to compromise.

## Core

### Approximate a row by signs

Let $w$ have $d$ entries. Choose $b_i\in\{-1,1\}$ and $a\ge0$ to minimize $\|w-ab\|^2$. Expand the square.

$$\|w-ab\|^2=\|w\|^2-2a\,w^\top b+d a^2.$$

At fixed positive $a$, maximize the inner product by matching the sign of every nonzero entry. Assign either sign to zero. Differentiate in $a$ to obtain

$$a=\frac1d\sum_i |w_i|,\qquad \min\|w-ab\|^2=\|w\|^2-d a^2.$$

This is the binary filter approximation used in [XNOR-Net, Section 3.1](https://arxiv.org/pdf/1603.05279#page=6). An all-zero group takes scale zero. Beware of library functions that return zero as the sign of zero. A one-bit decoder has no third code.

For $w=(-3,-0.2,0.3,2.5)$ the best magnitude is 1.5. The reconstruction is $(-1.5,-1.5,1.5,1.5)$. Its squared error is $2.25+1.69+1.44+1=6.38$.

For quantizing a trained model the row error is only a starting point. If the second input channel is almost always zero, its overestimated weight hardly matters. The same overestimate on a frequently large input can dominate the output.

### Give zero its own code

Allow $b_i\in\{-1,0,1\}$. For fixed $a>0$, entries smaller in magnitude than $a/2$ now prefer zero. For fixed support of size $k$, the best magnitude is the mean absolute weight on that support.

Sort the magnitudes $v_1\ge\ldots\ge v_d$. Among supports with $k$ entries, keeping the largest $k$ maximizes the sum of magnitudes. Write $S_k=\sum_{i=1}^k v_i$. The best support size maximizes $S_k^2/k$. Sorting and one cumulative sum solve the entire problem.

```python
def ternary(w):
    w = np.asarray(w, dtype=float)
    assert w.ndim == 1 and w.size > 0
    order = np.argsort(-np.abs(w), kind="stable")
    sums = np.cumsum(np.abs(w[order]), dtype=float)
    score = sums**2 / np.arange(1, len(w) + 1)
    k = int(score.argmax()) + 1
    b = np.zeros_like(w, dtype=np.int8)
    b[order[:k]] = np.sign(w[order[:k]])
    return sums[k-1] / k, b
```

For the previous row, the best pair of magnitudes to retain is 3 and 2.5. Their average is 2.75. The two middle entries go to zero and squared error falls to 0.255. The exact search assumed equal costs for errors in each coordinate. Correlations between inputs break the sorting argument.

In storage, a direct code takes two bits. Five ternary symbols fit in one byte because $3^5=243$. This yields 1.6 bits per weight before scales, padding and the cost of decoding base three.

## Methods

### XNOR-Net and what a binary dot product buys

When **both** operands contain signs, a matching pair contributes $+1$ and a mismatch contributes $-1$. Store a positive sign as a set bit. Count the equal bit positions with XNOR and a population count. For $d$ valid positions the result is

$$b^\top c=2\,\mathrm{popcount}(\mathrm{XNOR}(b,c))-d.$$

If the last word contains fewer than the machine word size, mask the padding after XNOR. Two identical strings of padding otherwise look like perfectly matching signs. Multiply the integer result by the two magnitudes. [XNOR-Net, Section 3.2](https://arxiv.org/pdf/1603.05279#page=7) explores the additional approximation of the input needed for this computation.

A binary-weight language model commonly retains several bits for activations. For integer activations $q_i$ the relevant identity is instead

$$\sum_i b_iq_i=2\sum_{i:b_i=1}q_i-\sum_i q_i.$$

The final sum is shared across rows with the same input group. With ternary weights one can subtract the negative subset sum from the positive subset sum and skip zeros. Whether either identity helps depends on the cost of unpacking, gathering and accumulating.

Compare an implementation against an ordinary higher-bit matrix product at the same batch sizes. Include the preparation of any input tables. A single population count no longer computes the product once one operand has several magnitude bits.

### BiLLM spends extra bits on selected columns

The binary approximation forces the largest entries and the small majority to share a scale. [BiLLM, Sections 3.1–3.2](https://arxiv.org/pdf/2402.04291v2#page=4) separates salient columns from the rest and uses different approximations for the two populations.

For the salient part, first fit signs and magnitude. Form the residual $r=w-a_1b_1$ and repeat the binary fit on $r$. Decoding now gives

$$\hat w=a_1 b_1+a_2 b_2.$$

For the four-entry example, $r=(-1.5,1.3,-1.2,1)$. The second magnitude is 1.25. Reconstruction gives $(-2.75,-0.25,0.25,2.75)$ with squared error 0.13. The extra signs can bring a small value close to zero while increasing a large one.

For the remaining weights, BiLLM splits the central region from the tails using a magnitude threshold and binarizes the two regions separately. This gives the central mass its own magnitude. A decoder must also recover which region an entry belongs to.

When comparing a residual scheme with ternary encoding, count the signs on each path, scales, column selectors, group membership and alignment. A threshold used during fitting does not automatically tell a decoder which magnitude to use after the original weights are gone. An estimate based on the main sign plane alone can miss the entire cost of that decision.

### BitNet trains with a discrete forward pass

A post-training projection asks how well a fixed matrix can be approximated. [BitNet](https://arxiv.org/pdf/2310.11453#page=3) changes training itself. Its BitLinear layer centers weights before taking signs, normalizes the activation path, quantizes activations and rescales the output. A high-precision trainable copy can accumulate small changes even when the signs stay fixed.

[BitNet b1.58, Section 2](https://arxiv.org/pdf/2402.17764#page=2) introduces a zero code. With a matrix-wide mean absolute value $\gamma$ it computes ternary codes using

$$b_{ij}=\mathrm{clip}\left(\mathrm{round}\left(\frac{w_{ij}}{\gamma+\epsilon}\right),-1,1\right).$$

The training rule is cheap to repeat on every step. The earlier sorted search solves a different question about one fixed row. A change in the training rule changes the gradients the network sees and may change the final distribution of weights.

The paper trains from scratch with eight-bit activations. The name refers to $\log_2 3\approx1.585$ bits of alphabet capacity. It does not specify a physical kernel layout. Compare trained models at matched parameter counts, training tokens and compute, then compare the bytes and latency of their actual deployments.

Quantizing a pretrained network with the same ternary formula is a useful control. It estimates how much can be achieved by the projection alone, leaving open what joint training of representations and discrete weights can recover.

## Future work

### Are the zeros in a trained model replaceable?

A zero code can do two jobs. It can remove the error from forcing a tiny weight to a large magnitude, or it can produce a specific pattern of missing connections that the rest of the network exploits. The two mechanisms have different implications for an implementation that prefers zeros in regular groups.

Start with a trained ternary model and a fixed set of layer inputs. Within each row, exchange zeros with nonzeros whose underlying trainable magnitudes are close to the threshold. Preserve the number of zeros and the counts of positive and negative signs. Compare randomly chosen exchanges with exchanges selected to create groups of four that are easier to skip.

Match the two interventions by squared change in decoded weights. Then match them again by local output change on development inputs. If the structured exchanges still carry a larger loss on fresh text, inspect which channels repeatedly lost connections. The kernel constraint may concentrate damage on a shared feature.

A stronger test permits a short recovery run with the new zero mask frozen. Repeat with the same training tokens and an unconstrained mask. Recovery only under the free mask would support the value of the original connectivity. Equal recovery would encourage a direct trial of structured training.

This test requires the trainable weights for the threshold comparison. If only packed codes survive, report that limitation and select exchanges by activation statistics instead. Those experiments identify different populations of weights.

### When does a second sign plane beat a smaller group?

An extra sign plane adds magnitude levels. Shorter groups let the scale follow local changes. Both can reduce error near zero. Their storage costs grow differently, which makes a fixed nominal bit-width comparison misleading.

Take 128 weights with one FP16 scale. The baseline needs 144 bits. Dividing them into eight groups of 16 raises the total to 256 bits. A second full sign plane with its own scale would take 288 bits. At the same 256-bit limit, the second plane could instead cover 96 predetermined entries with a shared scale. Choosing those entries from arbitrary positions incurs an additional indexing cost.

Search a small family of legal layouts with the same total bytes. Include a predetermined contiguous region, a region chosen from a few encoded offsets and groups of different lengths. Fit each on identical weights, measure held-out output error and evaluate unpacking on the intended machine. A mixed design may save arithmetic at the expense of another read stream.

The interesting predictor is the spatial pattern of the first binary residual. Slowly varying magnitudes should favor short groups. Large residuals scattered within otherwise uniform groups may favor a second plane. Shuffle columns together with their inputs to destroy locality while preserving the floating-point function. If the advantage survives that shuffle, an explanation based only on neighboring magnitudes is incomplete.
