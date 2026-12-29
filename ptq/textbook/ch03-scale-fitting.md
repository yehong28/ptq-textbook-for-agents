# Chapter 3. How to fit a quantization scale

You have four positive weights $(1,1,1,4)$ and two bits. You can store four integer codes and one common scale. A colleague sets the step to $4/3$ because that makes the largest weight exact. Another sets it to $5/4$, deliberately representing 4 as 3.75. Which choice loses less information?

Under ordinary squared weight error, the second choice wins. The gain is easy to check and surprisingly easy to miss in a grid search. This chapter derives an exact small-group solver, explains what it can certify, and shows how to use it when debugging a much larger implementation.

[Chapter 2](ch02-reconstruction-geometry.md) introduced the input metric. Here we begin with independent coordinates and return to correlations at the end. All examples are constructed. The [reference solver and tests](../research_notes/check_grid_chapters.py) require only NumPy.

## 1. State the format completely

Let the stored unsigned code be $c_i\in\{0,\ldots,2^b-1\}$. A group has a common positive scale $s$ and an integer zero point $z$ in the same range. Write

$$
q_i=c_i-z,\qquad
L=-z,\quad U=2^b-1-z,\qquad
\hat w_i=sq_i.
$$

Once $z$ is specified, $q_i$ ranges over consecutive integers from $L$ to $U$ and includes zero. For a fixed scale, a nearest code is

$$
q_i(s)=\operatorname{clip}(\operatorname{round}(w_i/s),L,U).
$$

For definiteness the implementation uses nearest-even ties in these **signed coordinates**. A kernel that adds an odd zero point before rounding can break ties differently. For example, rounding $0.5$ to even yields 0, whereas rounding $0.5+1$ to even and subtracting 1 yields 1. Both have the same absolute scalar error. Further decisions that use the residual can diverge.

Several familiar formats fall outside this exact definition. A narrow signed three-bit grid with codes from −3 to +3 leaves one of eight bit patterns unused. A two-level grid $\{-s,+s\}$ has no zero code. A floating-point offset may move the grid so zero is absent. State the actual levels before comparing fit quality.

### First calculation

For $z=0$, $b=2$ and $(1,1,1,4)$, both steps in the opening example give codes $(1,1,1,3)$.

| Step | Decoded values | Sum of squared errors |
|---:|---|---:|
| $4/3$ | $(4/3,4/3,4/3,4)$ | $3(1/3)^2=1/3$ |
| $5/4$ | $(1.25,1.25,1.25,3.75)$ | $4(1/4)^2=1/4$ |

The squared error drops by 25%. Nothing about the memory layout or the codes changed. The candidate that sacrifices one large entry improves three smaller ones.

## 2. Solve each half of the problem

Allow each coordinate to have nonnegative importance $h_i$. For a diagonal input second moment these are its diagonal entries. The group objective is

$$
D(s,q)=\sum_i h_i(w_i-sq_i)^2.
$$

For a fixed $s$, every coordinate with $h_i>0$ independently chooses the nearest feasible code. A zero-weight coordinate may use any code. We still choose the nearest for deterministic storage.

For a fixed code vector, define the three sufficient statistics

$$
A=\sum_i h_iq_i^2,\qquad B=\sum_i h_iw_iq_i,\qquad C=\sum_i h_iw_i^2.
$$

Then $D=As^2-2Bs+C$. If $A>0$ the unconstrained optimum is $s^*=B/A$. Under a positive interval constraint $[\ell,u]$, project this value onto that interval. If $A=0$, every coordinate carrying positive weight has code zero and the objective is constant.

For the opening example $A=12$ and $B=15$. This gives $s^*=5/4$. Increase the importance of the first three entries to 4 each and keep the last at 1. The same code vector now gives $A=21$, $B=24$ and $s^*=8/7$. The largest decoded weight falls to $24/7$, while the repeated small weights move closer to 1.

### A useful diagnostic for learned scales

For an interior fitted scale with fixed codes, the residual is orthogonal to the code vector in the weighted inner product.

$$
\sum_i h_iq_i(w_i-s^*q_i)=0.
$$

If this quantity is large, compare the stored scale with $B/A$. A difference could come from code updates after scale fitting, clipping constraints, a different fitting metric, metadata rounding or optimizer error. The diagnostic is a question about one declared objective. A separate task loss can deliberately favor a different point.

## 3. Why alternating steps can stop too early

Take $w=(0.2,0.3,0.4,1.5)$ and codes $\{0,1\}$. At $s=0.4$, all values greater than $0.2$ round up, while the exact half-step tie can round down. Start slightly lower, say $s=0.39$, so all four round up. The fitted scale becomes 0.6. At that scale the next code vector drops the two smaller entries under nearest-even rounding. Depending on the starting point, an update can therefore cross several code boundaries.

A cleaner trap uses $w=(1,1,1,3)$ with the same two codes. Starting at $s=1$ assigns all ones. The scale update gives $s=1.5$. Its threshold is $0.75$, so all entries remain assigned to one and the total loss is $3(0.5)^2+1.5^2=3$. Starting at $s=3$ assigns only the last coordinate to one and gives loss 3 as well. Distinct fixed points can tie.

Move the largest value from 3 to 3.2. The all-ones fixed point has $s=1.55$, still with threshold below 1. Its error is $3(0.55)^2+1.65^2=3.63$. The sparse fixed point at $s=3.2$ still costs 3. A small change exposes a genuine local optimum. Monotone progress in alternating updates cannot certify a globally optimal fit.

## 4. Enumerate the intervals where codes are constant

For one weight the rounding decision changes when the scaled value crosses a midpoint between neighboring codes. For each integer $k$ with $L\leq k<U$, solve

$$
w_i/s=k+\tfrac12,\qquad s=\frac{w_i}{k+\tfrac12}.
$$

Retain finite positive crossings. Clipping makes all thresholds beyond the extreme codes irrelevant. Merge duplicate crossings, sort and append the two ends 0 and $+\infty$. Within every open interval all nearest codes are constant. Use a point inside the interval to recover those codes, solve the scalar quadratic from Section 2 and project its optimum onto the closed interval.

At a finite crossing the two neighboring scalar reconstructions have exactly equal squared error. Their common boundary value can therefore be evaluated using either tie decision for this diagonal objective. Several coordinates can change together. The argument still holds because their contributions add.

```text
best = infinity
for each interval between successive positive crossings:
    choose an interior scale
    compute nearest clipped codes at that scale
    compute A, B and C for these codes
    if A is zero, use the interior scale
    otherwise clamp B/A to the interval
    recompute nearest codes at the resulting positive scale
    keep the scale and codes if their loss is the best so far
```

**Why this is sufficient.** The intervals cover every positive scale except their finite shared boundaries, which have already been included by continuity. Each piece is a convex quadratic or a constant. The best of their individual minima is globally optimal for the declared objective. With zero representable, all finite entries eventually decode to zero for sufficiently large $s$. At the small-scale end a useful sign-compatible nonzero weight gives a positive first-piece optimum or a finite right endpoint. If every positive-importance entry is either zero or of an unrepresentable sign, zero codes already attain the minimum.

**Cost.** With $m$ weights and $K$ feasible levels there are at most $m(K-1)$ crossings before duplicates are removed. The transparent implementation recomputes all $m$ codes per interval, costing $O(m^2K)$ after sorting. A sweep can update $A$ and $B$ by removing the old contribution and adding the new one at each crossing. Handle tied events as a group. The sweep then costs $O(mK\log(mK))$ including sorting. The reference favors transparency on small test cases.

## 5. Fit the zero point as a discrete variable

For an affine unsigned format with an integer zero point, solve the previous problem at each legal $z$. The smallest resulting loss is exact for this family, given a real-valued positive step and a diagonal metric.

Return to the mixed-sign row from [Chapter 1](ch01-quantization-foundations.md), $(-1,-0.4,0.25,2)$. There are four choices for the two-bit zero point.

| Zero point | Effective codes allowed | Optimal step, approximately | Effective codes used | Squared error |
|---:|---|---:|---|---:|
| 0 | 0 to 3 | 0.6667 | 0, 0, 0, 3 | 1.2225 |
| 1 | −1 to 2 | 1.0000 | −1, 0, 0, 2 | 0.2225 |
| 2 | −2 to 1 | 1.5000 | −1, 0, 0, 1 | 0.7225 |
| 3 | −3 to 0 | 0.3400 | −3, −1, 0, 0 | 4.0665 |

At $z=1$, the unsigned payload is $(0,1,1,3)$. Confusing this with the effective codes would change both the apparent zero density and the arithmetic needed by a kernel.

### Which other variables can be optimized independently?

If every group owns a separate scale and zero point, and the metric is diagonal, minimizing each group separately minimizes the total loss for that fixed partition. A global constraint on the number of groups, a shared scale, or a palette of metadata values learned jointly across groups adds coupling. For a fixed finite scale palette, direct enumeration of allowed levels is often a cleaner reference. For a limited global bit budget, see [Chapters 15–16](ch15-16-mixed-precision-and-sensitivity.md).

## 6. Metadata precision can move a rounding decision

Suppose the ideal scale is $s=1/3$. Its nearest binary16 representation is $s_h=0.333251953125$. Choose $x=(s+s_h)/4$. Then

$$
s_h/2 < x < s/2.
$$

A nonnegative grid rounds $x$ to zero with the real scale and to one with the binary16 scale. These are two plausible export paths.

- **Fit, round, store.** Choose codes with the high-precision scale, then store the rounded scale.
- **Fit, store, round.** Round the scale to the storage format first and choose codes with that scale.

When comparing the two implementations, record both codes and the actual stored step. Reconstruct from serialized bytes. Comparing only the high-precision training tensors can conceal a difference introduced at export.

If the only restriction on $s$ is membership in a finite ordered set of representable steps, each interval needs at most the representable neighbors surrounding its continuous optimum, restricted to the interval. An interval with no admissible value contributes no candidate. For a fixed code vector, convexity justifies this test. Rounding only the globally best continuous scale can miss a better representable solution in a different interval.

## 7. What breaks when inputs are correlated?

For input metric $H$, the row objective becomes

$$
D_H(s,q)=(w-sq)H(w-sq)^\top.
$$

The fixed-code update still works with $A=qHq^\top$ and $B=wHq^\top$. The nearest-code update can fail. Consider $w=(0.44,0.42)$, $s=1$, $q_i\in\{0,1\}$ and

$$
H=\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}.
$$

Nearest scalar rounding gives $(0,0)$ with cost $0.66568$. The alternative $(1,0)$ costs $0.11368$. It accepts a larger error on the first weight to make the two residuals cancel more strongly along a high-energy direction. An interval sweep over nearest-code patterns would exclude that alternative at $s=1$.

For tiny groups the [exhaustive reference](../research_notes/check_grid_chapters.py) enumerates every discrete vector $q$ and optimizes its scalar $s$. The cost grows as $K^m$. For realistic matrices, correlated compensation and learned rounding become attractive. [Chapter 4](ch04-obs-second-order.md) derives the continuous correction under a fixed decision. [Chapters 10–11](ch10-11-learned-rounding-and-blockwise.md) examine reconstruction with adjustable decisions.

### Which weights did the fitter see?

A sequential quantizer changes future entries after each decision. A scale fitted to the original row can cease to minimize error for the inputs seen during the sweep. Recomputing it during fitting changes future decisions again. The [2PTC reading](../research_notes/fast_methods/2PTC.md) distinguishes a previously recorded trajectory from a new pass. The [group-grid experiment](../research_opportunities/pilot/README.md) checks how often the stored codes change when an implementation uses updated values inside a block.

The same distinction matters in channel rescaling. [AWQ, p.5](https://arxiv.org/pdf/2306.00978v6#page=5) searches a transformation using a layer reconstruction objective. The transformation changes which scalar grid is available to each weight in the original coordinate system. A solver that is exact for one fixed transformed group cannot certify the best transformation.

## 8. A debugging sequence for a new implementation

1. Use one group with a few weights, a fixed integer zero point and an identity input metric. Enumerate all code vectors and optimize the scale on each.
2. Compare the interval solver against enumeration for asymmetric and one-sided grids. Include repeated thresholds, zero weights, a constant group and zero-importance coordinates.
3. Fix one scale and perturb exactly one weight around a half-step. Specify whether zero-point addition happens before rounding.
4. Replace the fitted scale by the value decoded from the export format. Evaluate both code-selection paths in Section 6.
5. Add a nondiagonal metric. Compare the independent result with a dense exhaustive optimum on the tiny group. A difference here can reflect the objective rather than a rounding bug.
6. Inspect the cost after every update. Record whether a scale uses original, block-start or already compensated weights.

The reference test suite compares 100 deterministic four-weight instances against exhaustive enumeration across five code ranges. It also checks matrix weighting, centering, bias shift, null directions and the transfer coefficient from Chapter 2. Run `python -B ptq/research_notes/check_grid_chapters.py`.

## Exercises with checks

1. **Two values and one nonzero level.** For positive weights $(a,b)$ with $0<a<b$ and codes $\{0,1\}$, fitting both to their mean costs $(b-a)^2/2$. Keeping only the larger costs $a^2$. The latter wins when $b/a>1+\sqrt2$. Enumerating both patterns handles the threshold constraint.
2. **Perturb a fitted scale.** At an interior optimum with unchanged codes, replacing $s^*$ by $s^*+\epsilon$ increases loss by exactly $A\epsilon^2$. For the opening example $\epsilon=1/12$ gives an increase of $1/12$.
3. **A grouped counterexample.** Give the first three entries of $(1,1,1,4)$ one scale and the last another. Both groups can now be exact. If each scale costs 16 bits, the rate for these four weights jumps from 6 to 10 bits per weight before any zero-point charge. The improvement has a measurable cost.
4. **Signed binary grid.** For $q_i\in\{-1,1\}$ and fixed positive $s$, use the sign of $w_i$. The optimal step is the weighted mean of $|w_i|$ when total weight is positive and some active weight is nonzero. The zero-containing-grid solver requires a separate branch for this format.
