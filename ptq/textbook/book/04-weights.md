# Weight-only quantization

Weight-only post-training quantization replaces trained weights with low-bit codes while keeping activations in their usual floating-point format. GPTQ uses examples of layer inputs to decide how an error made in one weight can be absorbed by weights that remain free.

## Core

### Start with independent rounding

For a linear layer $W$ of shape $m\times d$, let $X$ contain $n$ input columns, each of length $d$. A quantizer produces a decoded weight matrix $U$. The local objective measures the change in outputs on these examples.

$$E=W-U,\qquad H=XX^\top/n.$$

$$D(U)=\|EX\|_F^2/n=\mathrm{tr}(EHE^\top).$$

Choose a legal grid for each group of weights. A uniform grid represents a stored integer $c$ by $s(c-z)$ for a step $s>0$ and integer zero point $z$. With fixed metadata, this NumPy function implements round-to-nearest and returns decoded values.

```python
import numpy as np

def nearest(w, s, z, bits):
    c = np.clip(np.rint(w / s) + z, 0, 2**bits - 1)
    return s * (c - z)
```

For diagonal $H$, each weight contributes a nonnegative multiple of its own squared error. Independent rounding minimizes $D$. With correlated input channels, errors can cancel.

Take a row $w=(0.44,0.42)$ with binary levels zero and one. Let both input channels have unit second moment and cross moment $0.8$. Independent rounding gives $(0,0)$ and cost $0.66568$. Choosing $(1,0)$ increases the first weight's absolute error but changes its sign. The output cost drops to $0.11368$.

### Accumulate the statistic you intend

A calibration hook collects the inputs to a projection before its matrix multiply. For batches with token vectors in the last dimension, select the valid rows, then accumulate outer products. Only a $d\times d$ matrix and a scalar count need persist.

```python
def moment(batches, d):
    gram = np.zeros((d, d), dtype=np.float64)
    n = 0
    for states, valid in batches:
        x = states[valid].reshape(-1, d).astype(np.float64)
        gram += x.T @ x
        n += len(x)
    if not n:
        raise ValueError("No valid calibration tokens")
    return gram / n
```

Every selected token has equal mass here. To weight sequences equally, divide each sequence's contribution by its valid length, then average over nonempty sequences.

The original [GPTQ accumulator, lines 32–58](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L32-L58) counts the leading batch dimension before flattening a three-dimensional input. Its linear-layer statistic is twice the sum of token outer products divided by the number of sequences. That global denominator still gives longer sequences more influence. The hook receives no validity mask.

Inversion requires care when $H$ is singular or poorly conditioned. Use $K=H+\lambda I$ with $\lambda>0$. This changes the objective to $D(U)+\lambda\|W-U\|_F^2$. Setting $\lambda$ proportional to the mean diagonal preserves the relative penalty under a global rescaling of $H$. If all inputs vanish, that rule yields zero. Skip the solve and investigate the capture.

## Methods

### Optimal Brain Quantization

The Optimal Brain Quantizer, or OBQ, commits one weight at a time. Every remaining weight may move continuously to offset the new error. For one output row, let $F$ contain the free indices and let $v$ be their current continuous minimizer given all previous commitments. Initially $v=w$.

Write $A=(K_{FF})^{-1}$. At $v$ the free gradient vanishes, so moving by a row $\delta$ increases the damped objective by exactly $\delta K_{FF}\delta^\top$. Forcing coordinate $j$ to the legal level $u_j$ requires $\delta_j=-r$ with $r=v_j-u_j$. The minimizing change and its cost are

$$\delta=-\frac{r}{A_{jj}}A_{j,:},\qquad \Delta D_\lambda=\frac{r^2}{A_{jj}}.$$

To verify this, read the $j$th entry of $\delta$, then multiply $\delta$ by $K_{FF}$. Only position $j$ remains nonzero. Every other free derivative is therefore zero after the move. Positive definiteness guarantees the unique conditional minimum.

For a given $j$, choosing its nearest level minimizes the immediate cost. OBQ compares these costs across positions to choose the next commitment. [Optimal Brain Compression, p. 7, Eqs. 6–7](https://arxiv.org/pdf/2208.11580v2#page=7) derives the update and discusses making unusually large errors early, while more compensating weights are available.

The qualification *immediate* matters. A later commitment must quantize a weight that was temporarily free. The formula gives no guarantee that its new value is easy to represent.

### GPTQ shares an elimination order

Different output rows generally choose different OBQ orders. Their free sets diverge, requiring separate inverse updates. [GPTQ, p. 4, Eqs. 2–3](https://arxiv.org/pdf/2210.17323v2#page=4) uses one column order for all rows. Every row then has the same free matrix and uses the same feedback coefficients.

Put the next column first in the free set and denote all later columns by $R$. After committing the first, the new inverse is

$$(K_{RR})^{-1}=A_{RR}-A_{R1}A_{1R}/A_{11}.$$

This follows by block multiplication of $AK_{FF}=I$. The trailing slice $A_{RR}$ alone would retain the benefit of a variable that can no longer move.

Factor $A=T^\top T$ with $T$ upper triangular and positive diagonal. Then $A_{11}=T_{11}^2$ and $A_{1,:}=T_{11}T_{1,:}$. Substitution cancels the first row's contribution to the trailing product. The updated inverse is exactly $T_{RR}^\top T_{RR}$. One factor computed before rounding supplies every subsequent update.

For the two-weight example, set $\lambda=0$ since $H$ is positive definite. Rounding $0.44$ to zero first pushes the second value to $0.42+0.8(0.44)=0.772$. It rounds to one, giving cost $0.12168$. Reversing the order yields $(1,0)$ and cost $0.11368$. Both paths make an exact conditional update at every step. Sharing an order saves computation while restricting which paths a layer can take.

### A blocked implementation

In [GPTQ, p. 5, Algorithm 1](https://arxiv.org/pdf/2210.17323v2#page=5), columns within a tile see feedback immediately. Updates to later tiles can wait. They sum to a matrix product between normalized errors and the appropriate rectangle of $T$.

```python
def gptq(W, K, decode, block=128):
    # K is positive definite and already damped.
    d = K.shape[0]
    L = np.linalg.cholesky(K[::-1, ::-1])
    T = np.linalg.solve(L, np.eye(d))[::-1, ::-1]
    V = W.astype(np.float64, copy=True)
    U = np.empty_like(V)
    total = 0.0
    for a in range(0, d, block):
        b = min(d, a + block)
        D = np.empty((len(V), b - a))
        for j in range(a, b):
            U[:, j] = decode(j, V[:, j])
            r = (V[:, j] - U[:, j]) / T[j, j]
            D[:, j-a] = r
            V[:, j:b] -= r[:, None] * T[j, j:b]
        V[:, b:] -= D @ T[a:b, b:]
        total += np.sum(D * D)
    return U, total
```

Here `decode(j, v)` rounds a column on its predetermined grids and returns floating-point values. Packing codes is a separate step. To obtain $T$ without forming $K^{-1}$, let $J$ reverse the order of coordinates. The code factors $JKJ=LL^\top$ and sets $T=JL^{-1}J$. Multiplication verifies $T^\top T=K^{-1}$. A triangular solve can replace the generic solve above.

### Audit the factor and the loss

The return value `total` adds the cost of each commitment, summed over rows. With $V$ initialized at $W$ and fixed $K$, the initial error is zero. The changes telescope to the final objective.

$$\sum_{\mathrm{tiles}}\|D_{\mathrm{tile}}\|_F^2=\mathrm{tr}((W-U)K(W-U)^\top).$$

```python
decode = lambda j, v: nearest(v, 1.0, 0, 1)
U, total = gptq(W, K, decode)
E = W - U
np.testing.assert_allclose(total, np.sum((E @ K) * E))
```

This catches using the lower triangle in place of the upper, dividing by the wrong pivot and missing a trailing update. Repeat with tile widths one, a nondivisor of $d$ and the entire row. Fixed grids and order should give identical codes in exact arithmetic. Near rounding boundaries, compare the unrounded inputs before diagnosing a different algorithm.

The [reference routine, lines 75–143](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L75-L143) replaces zero diagonal entries by one and zeros the corresponding weight columns before damping. Its loss accumulator also divides by two under its Hessian convention. Match the starting weights, matrix and normalization when testing against it. A channel unseen in calibration may still matter at inference.

Accumulation costs $O(nd^2)$, factorization $O(d^3)$ and shared feedback $O(md^2)$. Tiling changes memory traffic and matrix multiplication efficiency. It leaves the arithmetic order of growth intact. A single FP32 square matrix at $d=11008$ already occupies about 462 MiB.

### Ordering, group fitting and the exported model

An activation order sorts columns by decreasing $H_{jj}$. Permute both axes of $H$ and the input axis of $W$ together. After solving, restore the original order for inference or arrange to permute the activations consistently.

With static groups, fit scales before sorting and look up the group by the original column index. Restoring the original order then restores contiguous membership. With groups defined in sorted order, adjacent original columns can belong to different groups. Undoing the weight permutation alone and decoding with contiguous groups silently changes the model. Export a membership map or retain a compatible permutation.

Dynamic group fitting introduces another dependency. In the [reference loop, lines 106–143](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L106-L143), `W1` receives feedback within a tile. New group statistics are read from the outer `W`, which includes feedback from previous tiles only. With group width 32 and tile width 128, the second group can be fitted to values that have already moved in `W1`. Both variants round the updated column.

For a group crossing a tile boundary, a refreshed fit must also account for deferred feedback beyond the tile. Gather the current slice and apply just the pending product for its missing columns. Keep that temporary update out of the outer matrix or the tile-end product will apply it twice.

Finally, compare the unpacked model against $U$ after metadata conversion. Agreement with a floating-point solver alone cannot detect an exported group-map error.

## Future work

### When should a grid be refreshed?

[GPTQ, p. 8](https://arxiv.org/pdf/2210.17323v2#page=8) motivates fitting group parameters to current weights. Does this adaptation improve predictions, or does it mainly replace one set of near-equivalent codes with another? A [paired synthetic experiment](../../research_opportunities/pilot/README.md) used 32 seeds, three bits, 32-column groups and 128-column tiles. With equal token weights, refreshing changed 12.26% of codes. The mean relative change in balanced reconstruction loss was $-0.024\%$, with a paired bootstrap interval from $-0.655\%$ to $+0.646\%$ at 95% confidence. This leaves small effects in either direction plausible.

One hypothesis predicts a benefit where feedback pushes extremes outside the original range. Another predicts that fitting a moving maximum sacrifices resolution for most weights. Separate them by recording, before each group is fit, the fraction of values outside its tile-start range, the change in the maximum and the energy of the deferred update.

Compare static, tile-start and refreshed fits on identical layer inputs. Add a fourth condition that refreshes only when clipping increases. Freeze its threshold on separate layers. Match ordering, damping, grid precision and the search budget. Groups aligned one per tile provide a control where the two dynamic methods must agree.

Evaluate held-out output error, logits and extra calibration time. Pair the measurements by model and document. A refresh advantage unrelated to measured clipping would weaken the first mechanism. If the gain disappears after rounding scales to the deployed type, optimizing that metadata representation becomes the more relevant intervention.

### Can a shared order anticipate future error?

OBQ scores a commitment by its immediate cost. GPTQ can use one order across rows because all rows share input statistics. An open design choice is how much candidate-specific information can improve that order within a fixed factorization budget.

Test two explanations for activation ordering. High-energy columns might benefit from early access to many compensators. Alternatively, highly predictable columns might be safe to defer because the remaining inputs still explain most of their activity. These explanations disagree on an energetic column whose predictors will themselves be committed early.

On small submatrices, enumerate the final losses of all orders under fixed legal grids. At each prefix, record the best attainable continuation, immediate normalized rounding costs and conditional residual variances. Include a diagonal matrix as a control. All orders should tie there. Generate a second control with identical diagonal and varying off-diagonal correlations.

For full layers, compare decreasing diagonal, a random order and an order chosen by simulating a few candidate prefixes on sampled rows. Charge every trial factorization and compare against several random restarts at equal wall time. Keep groups in original coordinates throughout. Otherwise changing which weights share a scale can masquerade as an ordering effect.

An ordering rule has little practical value if its prefix advantage vanishes on unsampled rows or after hard packing. If it beats the diagonal only on synthetic correlated inputs, measure how frequently those correlation patterns occur in real projections before paying for the search.
