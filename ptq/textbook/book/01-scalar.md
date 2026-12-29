# Scalar quantization

An integer weight can move when its stored bits stay fixed. Change the scale of a group and every nonzero weight in it moves. This coupling makes the choice of scale an optimization problem even when the encoder rounds every weight to its nearest level.

## Core

### Specify the decoder first

A uniform affine quantizer stores a $b$-bit unsigned code $c$. A group shares a positive step $s$ and an integer zero point $z$. Write $K=2^b$. The decoder and one common nearest encoder are

$$u=s(c-z),\qquad c\in\{0,\ldots,K-1\}.$$

$$c=\mathrm{clip}(\mathrm{round}(w/s)+z,0,K-1).$$

Requiring $0\leq z<K$ makes exact zero available. At two bits, $z=2$ gives levels $(-2s,-s,0,s)$. Choosing $z=1$ puts the extra level on the positive side. A symmetric range with both endpoints of equal magnitude and an exact middle zero needs an odd number of distinct levels. A signed implementation may deliberately leave a code unused.

The decoder determines the metadata bill. With 128 weights per group, two bits per code and a 16-bit step, a fixed zero point costs 2.125 bits per weight. Packing an independent two-bit zero point raises this to 2.140625. Storing a second 16-bit parameter instead brings it to 2.25, before alignment or padding.

A free real offset $a$ in $u=sc+a$ can place the grid between integer multiples of $s$. It supports a larger family of fits. Hardware that computes $s(c-z)$ with integer $z$ can reproduce the chosen offset only if $-a/s$ is a legal zero point.

### What does a good scale preserve?

Let $w$ be a row of weights, $u$ its reconstruction and $e=w-u$. For input columns $X=[x_1,\ldots,x_n]$, the mean squared change in the row's output is

$$D=eHe^\top,\qquad H=XX^\top/n.$$

Choosing $H=I$ instead measures the sum of squared weight errors. Keeping just $h_i=H_{ii}$ weights each error by the mean squared value of its input channel. In either diagonal case, one can minimize over codes independently for a fixed scale. Each term is $h_i(w_i-u_i)^2$, so a nearest level is optimal. When $h_i=0$ any code ties.

Consider $w=(1,1,1,4)$ with levels $(0,s,2s,3s)$. Covering the full range requires $s\geq4/3$. A smaller step clips the largest weight and better resolves the three ones.

| Step | Reconstruction | Squared weight error |
| --- | --- | --- |
| $4/3$ | $(4/3,4/3,4/3,4)$ | $1/3$ |
| $5/4$ | $(1.25,1.25,1.25,3.75)$ | $1/4$ |
| $1$ | $(1,1,1,3)$ | $1$ |

All three rows use codes $(1,1,1,3)$. Now give the last input channel four times the energy of each other channel, taking $h=(1,1,1,4)$. The middle row costs $3/16+4/16=7/16$, so the first row wins their comparison. The best step depends on the work those weights do. The range of $w$ alone cannot resolve the choice.

## Methods

### From absolute maxima to fitted scales

[SmoothQuant, p. 2, Eq. 1](https://arxiv.org/pdf/2211.10438v7#page=2) starts from a symmetric integer grid with step $\max_i |w_i|/(2^{b-1}-1)$. This simple baseline uses only a reduction over the group. To implement its symmetric range with unsigned storage, choose $z=2^{b-1}-1$ and leave the highest code unused.

```python
import numpy as np

def absmax(w, bits):
    # One finite group, at least two bits.
    w = np.asarray(w, dtype=float)
    z = (1 << (bits - 1)) - 1
    peak = np.max(np.abs(w))
    s = peak / z if peak else 1.0
    c = np.clip(np.rint(w / s) + z, 0, 2*z)
    return c.astype(np.int64), s, z
```

How much should a quantizer give up at the extremes? [AWQ, p. 5, following Eq. 5](https://arxiv.org/pdf/2306.00978v6#page=5) applies weight clipping after its channel scaling search. The [clipping routine, lines 30–55](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py#L30-L55) tries a sequence of narrower symmetric bounds, requantizes, then measures changes in each group's contribution to the output on sampled inputs.

That scoring rule retains correlations inside the group. It ignores cancellation between groups, since it squares each group's error before summation. The extra calibration passes buy a better-informed decision than a range statistic can supply. The search is still limited to the chosen bounds. To see what a sweep can miss, first solve the continuous problem between code changes.

### Fit a scale conditional on its codes

Write $q=c-z$ for the row of centered integers. While $q$ stays fixed, the output loss is quadratic even for a dense positive semidefinite $H$.

$$D(s)=A s^2-2B s+C.$$

$$A=qHq^\top,\qquad B=qHw^\top,\qquad C=wHw^\top.$$

For $A>0$, completing the square gives $D(s)=A(s-B/A)^2+C-B^2/A$. On a permitted interval $[l,r]$ with $l>0$, clamp $B/A$ to that interval. If $A=0$, then $qH=0$ and every step ties. With only the open constraint $s>0$ and $B\leq0<A$, the infimum lies at zero and is unattained for these codes.

For $(1,1,1,4)$ with unit weights, the numerator is $3+12=15$ and the denominator is $3+9=12$. This gives $5/4$. Weighting the last coordinate by four gives $51/39$.

With diagonal $H$, alternately rounding and refitting never increases the objective. It can stop at a poor solution. Take binary levels $(0,s)$ and $w=(1,1,1,3.2)$ with unit weights. Starting at $s=1$ assigns all four entries to the upper level. Their mean is $1.55$, whose rounding threshold $0.775$ still leaves every entry above it. The squared error is $3.63$.

At $s=3.2$, only the last weight uses the upper level. This gives error $3$. Moving to the better solution requires crossing a threshold where the current assignments cease to be optimal.

### Search every rounding interval

For a diagonal metric, the last example admits a global solution at modest cost. Fix $z$ and a positive closed step range $[l,r]$. Adjacent centered codes $k,k+1$ exchange preference when

$$s=w_i/(k+1/2),\qquad -z\leq k<K-1-z.$$

Keep only interior crossings. Between successive crossings every nearest code stays fixed. Minimize that interval's quadratic, including both endpoints. At a boundary the adjacent choices have equal squared error, so either interval assigns the correct value there.

```python
import numpy as np

def best_step(w, h, bits, z, lo, hi):
    w, h = np.asarray(w, float), np.asarray(h, float)
    low, high = -z, (1 << bits) - 1 - z
    cuts = {lo, hi}
    for k in range(low, high):
        cuts.update(t for t in w / (k + 0.5) if lo < t < hi)
    edges = sorted(cuts)
    best = (np.inf, lo)
    for a, b in zip(edges, edges[1:]):
        q = np.clip(np.rint(w / ((a + b) / 2)), low, high)
        A = (h * q) @ q
        s = np.clip(((h * q) @ w) / A, a, b) if A else a
        best = min(best, (h @ (w - s * q)**2, s))
    return best
```

This NumPy reference assumes $0<l<r$, finite data and nonnegative weights. It recomputes sums for a whole group at each interval. For $g$ weights, sorting $O(gK)$ events and incrementally updating $A,B$ brings the real-arithmetic search to $O(gK\log(gK))$. Enumerate allowed zero points outside the search. Coincident events must advance together.

### The step must survive storage

The interval argument also solves a finite scale problem. Intersect each interval with the sorted set of representable steps. Discard empty intersections. For $A>0$ use the member closest to $B/A$ in each intersection. This follows directly from the completed square. It can take more work than rounding a single continuous optimum, because a different interval may have a better representable minimum.

Even a small conversion error can change the codes. The nearest binary16 value to $s=1/3$ is $\hat s=0.333251953125$. Choose the positive weight

$$w=(s+\hat s)/4.$$

Its value falls strictly below $s/2$ and above $\hat s/2$. With levels starting at zero, rounding against $s$ emits code zero. Rounding against the stored step emits one. If packing converts metadata after encoding, score the actual pair of stored codes and metadata. Re-encoding after conversion can improve this pair under a diagonal metric.

Halfway conventions matter separately. At $w/s=0.5$ and $z=1$, ties to even gives $\mathrm{round}(w/s)+z=1$ and $\mathrm{round}(w/s+z)=2$. Both choices are optimal for that scalar. They can lead to different feedback updates when errors are correlated.

For a reference test, decode the packed bytes with the kernel's arithmetic, including scale conversion, zero-point convention and clipping. Check an all-zero group, both endpoints and values just to either side of a midpoint. A tiny difference in division versus multiplication by a rounded reciprocal can also change a boundary decision.

### Correlations couple groups

For dense $H$, one can still fit the step exactly for fixed codes. Independent rounding now needs justification. Hold all errors except $e_j$ fixed. The terms involving $e_j$ are

$$H_{jj}e_j^2+2e_j\sum_{k\ne j}H_{jk}e_k.$$

For $H_{jj}>0$ the best available level is nearest to $w_j+\sum_{k\ne j}H_{jk}e_k/H_{jj}$. A sweep of these conditional updates can improve a row while preserving a fixed grid. The scalar interval search no longer certifies the joint optimum.

The same issue arises with multiple scales. Construct $M$ with one row per group, containing that group's centered codes and zeros elsewhere. For the column of scales $s$, reconstruction is $s^\top M$. Differentiation yields the normal equations

$$(MHM^\top)s=MHw^\top.$$

Take $w=(1,2,1,1)$, two adjacent pairs with all centered codes one, and $H$ equal to the identity except $H_{23}=H_{32}=0.8$ using one-based indices. Fitting the groups independently gives scales $(1.5,1)$ and loss $0.5$. The coupled system has diagonal $2$, off-diagonal $0.8$ and right side $(3.8,3.6)^\top$. Its solution $(1.405,1.238)$, rounded here, costs about $0.405$. The last two weights were individually exact before the joint fit. Their new errors partially cancel the first group's error.

If a bound becomes active, solve the constrained quadratic. Clamping a coordinate changes the best free scales through the off-diagonal terms. A singular system can have many equivalent fits on the calibration data.

### GPTQ, H-Scale and the scope of a search

Three meanings of *scale search* occur in implementations. To compare them, hold the decoder fixed and record which scales were candidates, which codes were allowed at each step and which loss ranked them.

Consider [the GPTQ quantizer, lines 55–78](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L55-L78). For the mixed-sign pair $(-1,1)$ with two bits and `sym=True`, that implementation sets $s=2/3$ and $z=2$. Its decoded endpoints are $-4/3$ and $2/3$. The positive maximum clips even though the nominal range was constructed symmetrically.

The same implementation's optional [search, lines 80–95](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L80-L95) shrinks the range in discrete steps. Its `mse` switch uses an absolute error raised to [a configurable power, default 2.4](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L21-L33). An exact squared-error solver can legitimately return a different grid.

[Scale sensitivity, pp. 3–4, Eq. 2](https://arxiv.org/pdf/2609.37416v1#page=3) defines an activation-dependent loss with nearest projection. [H-Scale, p. 3, Eqs. 5–6](https://arxiv.org/pdf/2608.28113v1#page=3) retains diagonal activation weights and searches a finite set of legal floating-point scales. Exhaustiveness over a candidate set is a useful guarantee whose scope depends on the construction of that set.

The [reference checks](lab/theory_checks.py) compare interval search with enumeration of every code vector on small groups. That test detects missed thresholds without relying on a dense sampling of real steps.

## Future work

### How far should a scale search look?

A narrow search saves calibration time if its candidates cover the useful part of the scale grid. [H-Scale, p. 9, Table 7](https://arxiv.org/pdf/2608.28113v1#page=9) tests windows around an initial floating-point scale. Its results motivate looking above as well as below the initial value. How should that window change for an integer grid with a stored binary16 scale and larger groups?

Two mechanisms predict different answers. If rare extrema dominate the initial fit, clipping should usually help and a downward search should capture most of the benefit. If many interior magnitudes lie just above their nearest nonzero levels, increasing the step can improve the fit even when the largest value was exactly representable.

Start with the interval solution under a diagonal metric and enforce binary16 storage. For every group record whether the optimum is above or below the smallest covering step, the improvement available on each side and how many codes change. Compare equal-sized downward, symmetric and threshold-guided candidate sets. Freeze the zero point, admissible bounds, tie rule and activation samples. Vary bit width and group width separately.

Measure excess loss relative to the exact finite-grid minimum, including the worst decile. Recheck the selected grids against full layer outputs on fresh documents. If the wider search closes the diagonal gap yet leaves held-out reconstruction unchanged, the priority shifts to the scoring metric. A method requiring midpoint sorting must also beat a parallel fixed sweep at a realistic time budget.

### When do group correlations pay for a joint fit?

AWQ's local clipping score and the diagonal proxy in H-Scale discard different interactions. The coupled normal equations show that even a perfect independent fit can leave a gain available across group boundaries. The missing quantity is how often that gain persists after rounding the metadata and changing the input sample.

Freeze codes from a common encoder. Compare independent scale fits, a joint fit over neighboring groups and a whole-row fit. Use the same positive bounds and storage conversion. Adding a fourth condition that couples groups with large measured error correlations would test whether proximity in memory is a useful proxy for interaction. Select those pairs on a separate sample.

As a diagnostic, decompose the initial row error into group output vectors $r_g$. Its cross-group term is $2\sum_{g<h}r_g r_h^\top/n$. A large signed total can signal systematic reinforcement or cancellation. A small total can conceal many large terms of opposite signs. Record both the signed sum and the sum of absolute magnitudes.

One explanation predicts that stable activation correlations make joint fitting worthwhile. A competing explanation predicts unstable cancellation fitted to a few documents. Test the fitted scales on independently sampled domains and on the same domains with short and long contexts balanced. If joint fitting wins only before the scale cast, repeat with representable coordinate updates. If its advantage vanishes on new inputs even in real arithmetic, extra numerical precision cannot address the underlying failure.
