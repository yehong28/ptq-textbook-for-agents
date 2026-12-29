# Chapter 2. What a reconstruction loss actually measures

Two quantizers give the same mean squared weight error. On yesterday’s traffic the first loses less information. On today’s traffic the second does. Which number changed?

The answer can fit inside a two-by-two matrix. This chapter builds that matrix from individual tokens, shows exactly when two candidate rankings reverse, and gives a test for whether calibration constrains the directions needed at deployment. It also explains when subtracting a mean changes the layer you are trying to fit.

All worked numbers below are constructed examples. The [numerical checks](../research_notes/check_grid_chapters.py) run with NumPy. A [second experiment](../research_opportunities/pilot/cached_fits.md) uses three synthetic linear layers to test a related question with a complete quantizer.

## 1. Start with the decision

Suppose the reference is one linear output $y=w x$, with $w$ a row of length two. The available compressed rows have residuals

$$
u=w-\hat w_1=(0.4,0.1), \qquad v=w-\hat w_2=(0.1,0.4).
$$

Both have squared length $0.17$. Now suppose that a fraction $p$ of the tokens have input $x=(1,0)^\top$, and the rest have $x=(0,1)^\top$. The mean squared output errors are

$$
R_1=0.16p+0.01(1-p),\qquad
R_2=0.01p+0.16(1-p).
$$

| Fraction on the first axis | First row | Second row | Preferred row |
|---:|---:|---:|---|
| 0.2 | 0.040 | 0.130 | First |
| 0.5 | 0.085 | 0.085 | Tie |
| 0.8 | 0.130 | 0.040 | Second |

The difference is $0.15(2p-1)$. Its slope is a useful sensitivity measure. A point estimate of the best row is less informative than the interval of mixtures over which the row wins.

This example describes a shift in which directions the inputs occupy. The weights, the two quantizers and even the set of distinct token vectors stayed fixed.

## 2. Derive the matrix from a weighted sample

Use the convention of [Chapter 1](ch01-quantization-foundations.md). A weight matrix $W$ has $m$ outputs and $d$ inputs. The columns of $X\in\mathbb R^{d\times n}$ are token vectors $x_i$. Let $E=W-\hat W$. Give the columns nonnegative weights $p_i$ summing to one and set $P=\mathrm{diag}(p_1,\ldots,p_n)$.

The following three expressions are equal.

$$
\begin{aligned}
R_P(E)
 &= \sum_{i=1}^{n}p_i\,\|E x_i\|_2^2\\
 &= \|E X P^{1/2}\|_F^2\\
 &= \operatorname{tr}(E H_P E^\top), \qquad H_P=X P X^\top.
\end{aligned}
$$

The first line names the quantity to average. The second shows how to implement weighting through a rescaling of columns. The third makes it possible to discard the columns after accumulating their second moments. To see the last equality, expand each squared norm as a scalar trace, then collect $\sum_i p_i x_i x_i^\top$.

For fixed inputs and a linear map this expression is exact. The approximation enters when we use it to stand in for a different quantity, such as change in the final language-model loss. [AdaRound, pp. 2–5](https://arxiv.org/pdf/2004.10568v2#page=2) and [BRECQ, pp. 3–5](https://arxiv.org/pdf/2102.05426v2#page=3) give useful points of comparison for how task-level curvature and reconstruction objectives are related.

### Three normalizations to keep apart

1. Summing over tokens gives $XX^\top$ for a uniform sample.
2. Averaging over tokens gives $XX^\top/n$.
3. Differentiating a squared residual twice gives a further factor of two. For a row perturbation $\delta$, the Hessian of $\delta H_P\delta^\top$ with respect to the corresponding column of parameters is $2H_P$.

A positive global multiplier leaves an exact minimizer unchanged when the feasible set and every term in the objective scale together. An additive penalty on a fixed scale, finite stopping tolerance or absolute clipping threshold can break that equivalence. Compare the explicit inverse in [GPTQ Algorithm 1](https://arxiv.org/pdf/2210.17323v2#page=5) with the convention used in [Chapter 4](ch04-obs-second-order.md).

## 3. Centering is a modeling choice

Call $\mu=\sum_i p_i x_i$ the mean and $\Sigma$ the corresponding centered covariance. Expanding $(x_i-\mu)(x_i-\mu)^\top$ gives

$$
H_P=\Sigma+\mu\mu^\top,
\qquad R_P(E)=\operatorname{tr}(E\Sigma E^\top)+\|E\mu\|^2.
$$

The second term is the squared mean output shift caused by changing the weights. A covariance routine that silently subtracts the sample mean removes this term.

Now allow the compressed layer to receive a bias correction $c$. The reference has bias $b$ and the approximation uses $b+c$. The resulting error is $Ex-c$. Completing the square gives

$$
R_P(E,c)=\operatorname{tr}(E\Sigma E^\top)+\|E\mu-c\|^2.
$$

For fixed $E$, the optimal unconstrained correction is $c^*=E\mu$. In that model the centered covariance is the right matrix for the remaining weight error. A frozen bias, a bias-free kernel or a restriction on representable bias values changes this argument.

### A correction that travels badly

Take scalar error $E=0.5$ and equally weighted inputs 1 and 3. Before correction the mean squared error is $(0.5^2+1.5^2)/2=1.25$. The correction is $c=1$, leaving errors $-0.5$ and $0.5$, hence loss $0.25$.

Reverse the signs of both inputs at deployment. The centered covariance stays the same. The old correction now leaves errors $-1.5$ and $-2.5$, hence loss $4.25$. Keeping the original bias would have given $1.25$. This is a concrete reason to log the calibration and validation means separately when comparing offset methods.

## 4. Correlation makes choices interact

Write the residual of one row as $e=(e_1,e_2)$. For a matrix with unit diagonal and correlation-like entry $\rho$,

$$
R(e)=e_1^2+e_2^2+2\rho e_1e_2.
$$

A positive off-diagonal favors residuals of opposite signs. For $\rho=0.8$, residuals $(0.4,0.4)$ and $(0.4,-0.4)$ have identical per-weight magnitudes. Their output losses are 0.576 and 0.064, respectively. The ninefold ratio comes entirely from the cross term.

The geometric interpretation follows from an eigendecomposition $H=U\Lambda U^\top$. Let $u_j$ be column $j$ of $U$. Then

$$
R(E)=\sum_j \lambda_j\|E u_j\|^2.
$$

The dominant eigenvector in this example is proportional to $(1,1)^\top$. Errors along this direction cost nine times as much as errors along $(1,-1)^\top$. Independent weight rounding sees the coordinate axes, which need not coincide with either direction.

**A useful distinction.** The sum over rows of $E$ separates when the output metric is ordinary squared Euclidean distance. The sum over input coordinates only separates for a diagonal $H$. A codebook shared across rows, a group scale shared across input coordinates or a fixed total bit budget can couple the feasible decisions even when the objective separates.

## 5. What can a calibration set certify?

If $H_C$ is singular, some weight changes may have exactly zero calibration cost. Take inputs that all equal $(1,1)^\top$. The row $e=(1,-1)$ produces zero error on every calibration token. At the held-out input $(1,-1)^\top$ the output error is 2 and its square is 4. Repeating the calibration token a million times leaves this blind direction unchanged.

The next statement gives a sharp way to compare two input distributions for this particular loss.

### A transfer bound

Let $H_C$ and $H_T$ be the calibration and target second moments, with compatible normalizations. If

$$
H_T \preceq \kappa H_C,
$$

then for every residual matrix $E$,

$$
R_T(E)\leq \kappa R_C(E).
$$

Here $A\preceq B$ means $v^\top(B-A)v\geq0$ for every vector $v$. Apply that definition to each transposed row of $E$ and add. Conversely, a bound for every row implies the matrix inequality by choosing one arbitrary row. This is a condition on a whole class of errors. One fixed quantizer may transfer well despite a poor worst-case bound.

For positive definite $H_C$ the smallest admissible coefficient is

$$
\kappa_*=\lambda_{\max}(H_C^{-1/2} H_T H_C^{-1/2}).
$$

Set $z=H_C^{1/2}v$ in the ratio $v^\top H_Tv/(v^\top H_Cv)$ to obtain the usual maximum Rayleigh quotient. With singular $H_C$, a finite coefficient requires every calibration null direction to lie in the target null space. If that condition holds, restrict the matrices to the range of $H_C$ and use the same derivation there.

For $H_C=\mathrm{diag}(0.8,0.2)$ and $H_T=\mathrm{diag}(0.4,0.6)$, the two ratios are 0.5 and 3. The second axis attains the bound 3. Calibration loss of 0.01 limits target reconstruction loss to 0.03 under these **specified** moments. Estimation uncertainty, input shifts beyond the target sample and downstream nonlinearities remain separate.

### A two-sided ranking certificate

If $aH_C\preceq H_T\preceq bH_C$ with $0<a\leq b$, then candidate 1 is guaranteed to beat candidate 2 whenever $bR_C(E_1)<aR_C(E_2)$. Equality guarantees that the first is no worse. If the upper bound for the first exceeds the lower bound for the second, this test is inconclusive. Additional information may settle the question. For example, $E_2=2E_1$ implies $R_T(E_2)=4R_T(E_1)$ for every target second moment.

For the previous matrices $a=0.5$ and $b=3$. A candidate at 0.01 has a guaranteed advantage over a candidate at 0.07, since $0.03<0.035$. The same argument cannot decide the comparison with a candidate at 0.05.

## 6. Damping changes the question

Replacing $H_C$ with $H_C+\lambda I$ changes the row loss by $\lambda\|e\|^2$. The formerly free directions now cost something. The inverse becomes well defined when $\lambda>0$ and the largest and smallest eigenvalues shift by the same amount.

Two interpretations are possible. One is a preference for small changes in the weights. The other is a modified input model. If independent, zero-mean noise with covariance $\lambda I$ is added to each input, its expected second moment adds exactly this diagonal term. Either interpretation is an assumption. It does not establish that held-out inputs actually have that covariance.

A relative rule $\lambda=\eta\,\operatorname{tr}(H_C)/d$ scales with a uniform rescaling of $H_C$. Keeping $\lambda$ fixed while changing from sums to means gives a different tradeoff. If all inputs are zero the relative rule produces zero damping too. A robust implementation must handle that layer separately.

## 7. When a document counts as one sample

Let document $j$ contain $L_j$ retained positions, with second moment $G_j=L_j^{-1}\sum_t x_{jt}x_{jt}^\top$. For $M$ documents the two common estimates are

$$
H_{\rm token}=\frac{\sum_j L_jG_j}{\sum_j L_j},\qquad
H_{\rm doc}=\frac{1}{M}\sum_jG_j.
$$

To interpolate, weight each token by $L_j^{-\alpha}$ and renormalize across all retained positions. The resulting document mass is proportional to $L_j^{1-\alpha}$. A square-root weighting corresponds to $\alpha=1/2$. Applying the weights to the input matrix means multiplying token vectors by the **square root of the normalized token weight**, as derived in Section 2.

The quantity $G_j$ may itself change with context length. A fixed-activation replay keeps it under experimental control. A fresh forward pass additionally tests positions, attention, padding and any context-dependent changes in execution. Compare the [MaCa reading](../research_notes/discovery/MaCa.md) with the [execution check](../research_notes/discovery/calibration-execution.md).

### Effective counts depend on what is independent

Consider 20 windows of 16 positions and 20 windows of 64. Equal document weights put half the mass on 320 short-window positions and half on 1,280 long-window positions. If the individual contributions to a particular matrix entry are independent with the same variance $\sigma^2$, then

$$
\operatorname{Var}\left(\sum_i p_iZ_i\right)=\sigma^2\sum_i p_i^2,
\qquad N_{\rm eff}=\frac{1}{\sum_i p_i^2}=1{,}024.
$$

Equal token weights give 1,600 under that model. Now suppose instead that the contributions within each document are identical, with independent documents of equal variance. Equal document weights give 40 effective units. Equal token weights give $1/(0.2^2/20+0.8^2/20)\approx29.41$. The ordering changes because the assumed unit of independence changed.

For arbitrary covariance $C$ between contributions, the exact variance is $p^\top C p$. No single count based only on lengths generally predicts the variance of every entry, much less the error of a discrete minimizer. The [sample-size controls](../research_opportunities/pilot/controls.md) give a numerical example.

## 8. A practical test before fitting the next model

1. Capture post-mask activation rows for each calibration and hold-out document. Record sequence IDs, original order and tokenizer settings.
2. Compute uncentered second moments and means in batches. Test the direct loss against the trace expression on a small batch.
3. Compare equal-token and equal-window weighting on the same activations. Keep the grid, damping rule, block order and deployment loss fixed.
4. Inspect both topic-specific errors and the mixture that will be used for selection. Keep a final evaluation split out of that choice.
5. If switching window weights changes the winner, repeat with original context lengths and freshly captured activations. Record attention backend and input shapes.

The [cached-activation runner](../research_opportunities/pilot/cached_fits.md) implements step 3 with a fixed-grid solver. It provides a working example of the difference between changing the fitting population and changing the population used for scoring.

## Exercises with checks

1. **Bias penalty.** Add $\tau\|c\|^2$ to the bias-correction loss. Differentiation gives $c^*=E\mu/(1+\tau)$ for $\tau\geq0$. The limit as $\tau$ increases recovers a frozen correction of zero.
2. **Correlation under signed residuals.** For $\rho=0.8$ and $e=(a,-a)$, the loss is $0.4a^2$. For $e=(a,a)$ it is $3.6a^2$. At $\rho=0$ the distinction vanishes.
3. **Coverage.** Give mass $\epsilon$ to the missing direction $(1,-1)^\top$ in the singular example. A target concentrated on that direction requires a transfer coefficient at least $1/\epsilon$. The residual $(1,-1)$ attains it.
4. **Selection bias.** If the deployment set was used to choose the best mixture, why should its loss be labeled a validation result? The choice already depends on those observations. Use a distinct test set to evaluate the chosen rule.

Run `python -B ptq/research_notes/check_grid_chapters.py` from the workspace root. Continue to [Chapter 3](ch03-scale-fitting.md) to see what can be solved exactly once the metric is fixed.
