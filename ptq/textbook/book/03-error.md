# Quantization error and sensitivity

Should a quantizer spend an extra bit on a column with unusually large activations? The answer depends on the rounding error, the ability of other columns to compensate and the downstream cost of changing the output. Each of these questions has a different mathematical measure of sensitivity.

## Core

### The exact reconstruction metric

Let $W$ be an $m\times d$ weight matrix, $U$ its reconstruction and $E=W-U$. Feed both layers the same $n$ input columns $X=[x_1,\ldots,x_n]$. The mean squared Euclidean output error is

$$R_H(E)=\|EX\|_F^2/n=\mathrm{tr}(EHE^\top),\qquad H=XX^\top/n.$$

The identity follows by expanding the squared Frobenius norm as a trace. It holds for errors of any size. Each output row contributes its own quadratic $eHe^\top$, with row Hessian $2H$. Sharing a scale across output rows can still couple their feasible choices. Check the two routes in NumPy on a small batch.

```python
import numpy as np

E = W.astype(float) - U
H = X.astype(float) @ X.T / X.shape[1]
direct = np.sum((E @ X)**2) / X.shape[1]
np.testing.assert_allclose(direct, np.sum((E @ H) * E))
```

Two errors with the same weight norm can have very different costs. Suppose both input channels have unit second moment and cross moment $0.9$. For $e=(1,1)$ the cost is $3.8$. For $e=(1,-1)$ it is $0.2$. Replacing $H$ with its diagonal assigns both a cost of $2$.

This distinction matters for calibration. Averaging a squared norm over individual output elements adds a factor $1/m$. It leaves rankings for one layer unchanged. When combining layers of different widths, the choice determines the influence of each layer. Similarly, replacing token weights with equal sequence weights can change the shape of $H$ itself.

### Centering assumes a free bias

Assign each input a nonnegative mass $p_t$ with $\sum_t p_t=1$. Set $P=\mathrm{diag}(p)$, $\mu=Xp$, $H_P=XPX^\top$ and $\Sigma=H_P-\mu\mu^\top$. For equal weight per sequence with $S$ sequences, each included position in a sequence of length $L$ gets mass $1/(SL)$. Include only valid positions when counting $L$.

Suppose the quantized layer adds a correction $\beta$ to its original output bias. Write $x_t=(x_t-\mu)+\mu$ and expand the loss. The centered part averages to zero, giving

$$\sum_t p_t\|Ex_t-\beta\|^2=\mathrm{tr}(E\Sigma E^\top)+\|E\mu-\beta\|^2.$$

With a fixed bias, $\beta=0$ and the raw second moment gives the correct metric. With an unrestricted bias, the optimal correction is $\beta=E\mu$. Centering is exactly equivalent to eliminating that free variable. A bias-free model needs somewhere to store and execute the correction for this interpretation to apply.

For a scalar error $E=0.5$ and equally likely inputs $1,3$, the loss is $1.25$. Adding $\beta=1$ lowers it to $0.25$. On inputs $-1,-3$ the old loss is still $1.25$, while the corrected loss rises to $4.25$. The calibration mean has become part of the deployed model.

If the bias itself has a restricted representation, minimize the second term over admissible corrections. The estimated benefit of centering is an upper bound on the saving available from that representation.

### Which directions did calibration measure?

If $v^\top X=0$, changing a weight row by $v^\top$ is invisible to the reconstruction objective. A small training residual can coexist with a large error along such a direction. Even with millions of tokens, near dependencies can leave some directions weakly constrained.

Let $G$ be the second moment of a second population, with the same normalization. When does a bound $R_G(E)\leq b R_H(E)$ hold for every error matrix? Test one nonzero row at a time. The condition is precisely

$$G\preceq bH,$$

where the difference $bH-G$ must be positive semidefinite. A finite $b$ requires every null direction of $H$ to be a null direction of $G$. If this holds, the smallest nonnegative bound for nonzero $H$ is the largest eigenvalue of $H^{-1/2}GH^{-1/2}$ on the range of $H$. This follows by substituting $y=H^{1/2}v$ in the ratio of the two quadratic forms.

A two-sided comparison $aH\preceq G\preceq bH$ can certify a ranking. If $bR_H(E_1)<aR_H(E_2)$, the first candidate wins on $G$. Wide bounds often leave the ranking unresolved.

Adding $\lambda I$ to $H$ charges $\lambda\|E\|_F^2$ for weight movement. This regularizer makes inversion possible for $\lambda>0$. The extra curvature in an unseen direction comes entirely from the penalty. To assess that direction empirically, measure it on new inputs.

## Methods

### AdaRound and the task Hessian

AdaRound asks when changing individual rounding decisions could improve the task loss. For twice differentiable $L$, define $g=\nabla_W L$ and let $A$ be its Hessian with respect to the column-stacked weight vector. Write $v=\mathrm{vec}(E)$. A local approximation gives

$$L(W-E)-L(W)\approx-\langle g,E\rangle+\frac{1}{2}v^\top A v.$$

Dropping the linear term assumes its contribution is small for the moves under consideration. A checkpoint trained on another distribution need not be stationary on the calibration examples. Large low-bit moves can also make the omitted higher orders substantial.

For one use of $W$ on fixed inputs, denote the preactivations by $a_t=Wx_t$ and the corresponding blocks of the loss Hessian by $D_{tu}=\partial^2 L/\partial a_t\partial a_u^\top$. The chain rule gives

$$A=\sum_{t,u}(x_t x_u^\top)\otimes D_{tu}.$$

Here $\otimes$ denotes the Kronecker product. It places a scaled copy of $D_{tu}$ in each input-coordinate block. Downstream attention can create cross-token blocks even if the final loss is a sum over positions.

Ignore cross-token terms and suppose $D_{tt}$ is a fixed positive diagonal matrix divided by $n$. Each output row then has curvature proportional to $H$. Those row multipliers drop out when every row has its own feasible set. They matter for a shared bit budget. [AdaRound, p. 4, Eqs. 14–20](https://arxiv.org/pdf/2004.10568v2#page=4) develops the corresponding single-input reduction and makes the assumption of input-independent diagonal curvature explicit.

### BRECQ and the cost of a logit error

Take a teacher with two equal logits and predicted probabilities $p=(1/2,1/2)$. A student adds either $(1,1)$ or $(0.1,-0.1)$ to the logits. Squared reconstruction costs are $2$ and $0.02$. The first change leaves the softmax exactly unchanged. For the second, the divergence from teacher to student is

$$D_{\mathrm{KL}}(p\|\hat p)=\log\left((e^{0.1}+e^{-0.1})/2\right)\approx0.004992.$$

At matching logits, teacher cross-entropy has zero gradient and Hessian $D=\mathrm{diag}(p)-pp^\top$. The common shift is a null direction. The quadratic prediction for the second move is $0.005$. Replacing $D$ by its diagonal loses the cancellation that makes the first move free.

For a supervised label of class one, the second move actually lowers cross-entropy. Its change is $\log(\cosh(0.1))-0.1$. The linear term distinguishes pushing up the correct class from pushing it down.

For a parameter-to-logit map $f$ with Jacobian $J$, the generalized Gauss–Newton approximation uses $J^\top D J$. It omits the Hessians of individual logits weighted by their loss gradients. When the logits exactly match a fixed teacher, these gradient coefficients vanish. For labeled data this simplification generally needs justification. [BRECQ, p. 3, Eqs. 5–6](https://arxiv.org/pdf/2102.05426v2#page=3) separates the two terms.

### GuidedQuant and gradient-weighted reconstruction

The model Fisher averages score outer products over labels sampled from the model. For softmax cross-entropy this expectation gives the logit matrix $\mathrm{diag}(p)-pp^\top$. An empirical Fisher instead uses observed labels. A single observed gradient outer product has rank at most one. Its direction depends on the label, even when the logit Hessian is label-independent.

One practical surrogate weights each squared preactivation error by a squared derivative $g_{it}^2$ for output $i$ at position $t$. Its row metric is

$$H_i=\frac{1}{n}\sum_t g_{it}^2 x_t x_t^\top.$$

For independent examples with one input per example this is the corresponding diagonal row block of the empirical Fisher. If a sequence gradient sums contributions from many positions, squaring after the sum also creates cross-position terms. Squaring per position discards them. And if the loss for obtaining gradients is teacher divergence at exact agreement, every such gradient vanishes.

At $d=4096$, one dense FP32 metric costs 64 MiB. For 4096 outputs, materializing every metric would cost 256 GiB. [GuidedQuant, pp. 4–5, Eqs. 4–7](https://arxiv.org/pdf/2505.07004v4#page=4) averages metrics over groups of outputs. For one group, accumulate batches using the same token count for the final normalization.

```python
# X has shape (d, tokens), grad has shape (rows, tokens)
mass = (grad[rows].astype("float64") ** 2).mean(axis=0)
gram_sum += (X * mass) @ X.T
```

The [gradient hook, lines 94–112](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py#L94-L112) squares before grouping. Opposite gradient signs would cancel if averaged first.

### OWQ and conditional sensitivity

If only input column $j$ changes, the exact reconstruction cost is $H_{jj}\|E_{:,j}\|^2$. [OWQ, p. 4, Eq. 6](https://arxiv.org/pdf/2306.02272v4#page=4) uses this form to rank columns. Its [trial quantization](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L125-L135) supplies the error factor and [column selection](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/recon.py#L60-L83) combines it with the diagonal.

A different experiment forces an error in columns $Q$ and lets the remaining columns $F$ move freely. Assuming $H$ positive definite, differentiate the quadratic with respect to $E_F$ to obtain

$$E_F^*=-E_Q H_{QF}H_{FF}^{-1}.$$

Substitution replaces $H_{QQ}$ by the Schur complement

$$S=H_{QQ}-H_{QF}H_{FF}^{-1}H_{FQ}.$$

For a single forced column, $S$ is its input's residual mean square after linear regression on the free inputs. The more accurately these inputs predict it, the cheaper the forced change becomes.

Suppose the first two inputs have second moments $9$ and $1$ with cross moment $2.97$. A third input has unit second moment and zero cross moments. With equal forced error magnitudes, the first column costs nine times the third in isolation. Allowing compensation reduces its multiplier to $9-2.97^2=0.1791$. The third still costs one. Their ranking reverses.

This continuous minimum is a lower bound when the compensating weights must eventually be quantized. It describes the freedom available at that stage of the solver. A final allocation decision also needs the cost of encoding the protected weights and the residual after the other columns are committed.

## Future work

### Can a cheap curvature estimate rank real edits?

The reduction in AdaRound, squared derivatives in [BRECQ, p. 5, Eq. 10](https://arxiv.org/pdf/2102.05426v2#page=5) and grouped metrics in GuidedQuant make progressively different assumptions about downstream sensitivity. A useful comparison would ask which estimate picks the best *available* edit. Small average prediction error can coexist with repeatedly choosing a poor winner.

Build a common library of legal changes to a quantized projection. Include one-code moves, paired moves with opposing activation errors and group-scale changes. Keep the rest of the model fixed. Score each change relative to the same incumbent by differencing the two predicted losses. Measure realized changes in teacher divergence and labeled loss separately on held-out documents.

One hypothesis predicts that gradient weighting helps most where task-sensitive outputs are rare. Another predicts that averaging noisy squared gradients erases useful coupling, especially for coordinated moves. Compare unweighted, consecutive-group and gradient-clustered metrics at equal storage. Include an expensive reference computed by propagating a small sample of perturbations through the downstream Jacobian.

Vary the perturbation size and measure the excess realized loss of each chosen winner over the best tested edit. If the Jacobian reference fails only for large moves, local linearization is suspect. If every quadratic fails on labels, add the measured first-order term before rejecting the curvature estimate. Refit groups on independent samples and charge the backward passes. A gain that requires nearly evaluating every edit directly offers little value for a search procedure.

### Which columns deserve protection after compensation?

OWQ's diagonal score estimates the cost of rounding a column in isolation. The Schur complement estimates a lower bound when other columns can absorb the error. At very low precision these criteria can disagree sharply. Which better predicts the value of storing a column at higher precision?

Define value by a paired intervention. Quantize a layer, then rerun the same solver with one selected column protected. Evaluate the difference on fresh inputs. Repeat for a stratified sample of columns where diagonal and conditional rankings agree or reverse. Keep the original group grids fixed initially, so removing a large value from a range estimate cannot explain a gain.

An input-predictability explanation favors protecting columns with high residual variance after regression. A competing explanation is that remaining weights cannot realize the compensating moves on coarse grids. Record both the continuous saving and the fraction retained after the remaining weights are rounded. Repeat at several bit widths using the same activation capture and elimination order.

Then release the fixed-grid restriction. If gains now concentrate on columns that set group extrema, an important benefit of protection came from changing neighboring scales. Compare several protected columns jointly to expose redundant choices, and include index storage, alignment and the cost of a separate high-precision multiply. A ranking that predicts isolated savings but loses to a simpler allocation at equal deployed bytes has missed the quantity the system needs.
