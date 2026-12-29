# Block reconstruction and error propagation

Suppose a projection in a transformer survives quantization perfectly. Every weight is exactly representable. Yet when the quantized model runs, its output at this projection disagrees with the original model on nearly every token. The projection has inherited the mistakes of the layers before it.

There are two reasonable responses. Preserve the projection, so it still does the same thing to any input it receives. Or deliberately change its weights so that, on the inputs it actually receives, it produces something closer to the original answer. The second approach spends some of the accuracy of the current layer to repair the prefix. Its success depends on what information survived that prefix and on what the rest of the model will do with the repair.

## Core

### AdaRound and the choice of teacher

Let $W$ be the original $m\times d$ weight matrix of a linear projection. A quantizer returns codes and scales that decode to a matrix $U$. Write $E=W-U$. Stack the inputs to the projection at $n$ token positions as the columns of $X\in\mathbb{R}^{d\times n}$. Capture the same positions again, this time after quantizing the preceding layers, to get $Z$. If the projection consumes quantized activations, include that last activation quantizer in the path producing $Z$.

The original network serves as the *teacher*. The question is where to run it. Three losses that are often described simply as layer reconstruction can have different minimizers. Here and throughout the chapter, a squared Frobenius norm sums over all output coordinates and tokens. Dividing by $n$ gives the mean squared vector error per token.

| What the fit preserves | Teacher | Candidate | Residual |
| --- | --- | --- | --- |
| Original map on original inputs | $WX$ | $UX$ | $EX$ |
| Original map on deployed inputs | $WZ$ | $UZ$ | $EZ$ |
| Original model output | $WX$ | $UZ$ | $WX-UZ$ |

The last row is *asymmetric reconstruction*. Each network follows its own path up to the comparison. [AdaRound, equations 21–25](https://arxiv.org/abs/2004.10568v2) makes this distinction explicit when learning how to round a layer. To see its consequences, add and subtract $WZ$ in the last residual and define $R=W(X-Z)$.

$$WX-UZ=R+EZ.$$

The first term is the error that would remain even with exact weights. The second measures the effect of replacing the weights on the deployed inputs. For fixed $Z$ the first term is constant, yet it changes the fit.

$$\|WX-UZ\|_F^2=\|R\|_F^2+\|EZ\|_F^2+2\langle R,EZ\rangle_F.$$

The inner product sums entrywise products. Where the prefix has caused an undershoot, rounding the layer upward can help. The same upward change may hurt other tokens, and every token must share the weights.

#### Three tokens and three different answers

Take one output row $W=(1.4,1.3)$. Allow each weight to round to either of its two neighbors, 1 or 2. The following table is a paired capture. The input pairs in each row are one column of $X$ and the corresponding column of $Z$.

| Token | Original input | Deployed input | $WX$ | $WZ$ | Inherited error |
| --- | --- | --- | --- | --- | --- |
| A | $(2,0)$ | $(1,1)$ | 2.8 | 2.7 | 0.1 |
| B | $(0,2)$ | $(0,1)$ | 2.6 | 1.3 | 1.3 |
| C | $(1,0)$ | $(1,0)$ | 1.4 | 1.4 | 0 |

On the original inputs each weight is observed in isolation. On the deployed inputs token A sees their sum. Token B still sees only the second weight, but the input has halved. Here are the **sums** of squared errors for every legal row.

| $U$ | Original inputs, same map | Deployed inputs, same map | Asymmetric |
| --- | --- | --- | --- |
| $(1,1)$ | **1.16** | 0.74 | 3.36 |
| $(2,1)$ | 2.16 | **0.54** | 2.96 |
| $(1,2)$ | 2.76 | 0.74 | **0.56** |
| $(2,2)$ | 3.76 | 2.54 | 2.16 |

Nearest rounding wins the first comparison. In the second, it pays to get the sum close to 2.7. Either middle row gives three on A. Rounding 1.4 up costs less than rounding 1.3 up on the remaining tokens, so $(2,1)$ wins. In the third comparison, B needs an output of 2.6. It becomes worth rounding the *smaller* weight up. On A and C the result is already close.

For $(1,2)$ the local residual on deployed inputs is $(-0.3,-0.7,0.4)$. Its inner product with $R=(0.1,1.3,0)$ is $-0.94$. Adding $1.70$ of inherited squared error to $0.74$ of local squared error gives just $0.56$ after the interaction. Reporting only the two error magnitudes would miss most of the improvement.

#### Learning a discrete choice

A row with $d$ independent up-or-down decisions can have $2^d$ distinct roundings. AdaRound replaces each decision with a continuous variable. For scale $s>0$ and integer bounds $l,h$ in centered code units, a relaxed weight is

$$\widetilde w=s\,\mathrm{clip}(\lfloor w/s\rfloor+f(v),l,h),\qquad f(v)=\mathrm{clip}(1.2\,\sigma(v)-0.1,0,1).$$

The sigmoid $\sigma$ is stretched so that $f$ can hit both endpoints at finite values of $v$. Initializing $f(v)$ to the fractional part of $w/s$ reproduces an in-range weight. The optimizer changes $v$ while the original $w$ and the grid stay fixed. With an activation function $\phi$, AdaRound fits an objective of the form

$$\|\phi(WX)-\phi(\widetilde W Z)\|_F^2+\lambda\sum_{ij}\left(1-|2f(v_{ij})-1|^\beta\right).$$

The penalty vanishes at either legal choice. For large $\beta$ its slope is small over much of the interior, giving reconstruction room to move. Lowering $\beta$ makes more of the interior feel a pull toward the endpoints. A final hard decision provides the actual codes.

There are two reasons to measure the hardened loss during fitting. First, several soft choices can cooperate to produce an output that no legal combination can reach. Second, the activation matters. A rectifier gives identical outputs for preactivations of $-3$ and $-1$. The same preactivation discrepancy across zero can switch on a channel. A loss evaluated after the activation distinguishes those cases.

### BRECQ and the reconstruction boundary

Consider two successive scalar layers. On a particular token the teacher produces an intermediate value of $2.6$ and a final value of $4$. The second teacher weight is $20/13$. The quantized first layer can produce either 2 or 3, and the second weight can round to 1 or 2.

Fitting the intermediate value selects 3. The best final output is then 3 and the squared error is 1. Choosing 2 would have allowed the second layer to hit 4 exactly. Even an exact search over the first layer, with a perfectly matched teacher and no sampling noise, would have committed to the wrong pair.

[BRECQ, sections 3.2–3.3 and Algorithm 1](https://arxiv.org/abs/2102.05426v2) moves the comparison to the output of a block and optimizes the rounding of its constituent layers together. Moving the boundary changes what counts as an error. Intermediate quantities are free to differ if their differences cancel by the end of the block. Enlarging the block also gives the optimizer more ways to fit accidental patterns in a small calibration set.

For a transformer residual block write the original map as $B(X)=X+F(X)$ and the candidate as $\widehat B(Z)=Z+\widehat F(Z)$. Assume the skip path carries its input unchanged. The output residual is

$$B(X)-\widehat B(Z)=(X-Z)+F(X)-\widehat F(Z).$$

Matching the branch outputs alone asks $\widehat F(Z)$ to reproduce $F(X)$. Matching after the addition asks it to produce $F(X)+(X-Z)$. A hook placed just before the addition silently removes one route for compensating earlier layers.

#### Equal hidden errors can have unequal consequences

BRECQ also changes the metric. Let $D$ be the teacher block output minus its quantized counterpart, and $g_{it}$ the derivative of a downstream loss with respect to output coordinate $i$ at position $t$. Its diagonal Fisher approximation gives the score

$$\sum_{i,t} g_{it}^2 D_{it}^2.$$

If two candidate errors on one token are $(0.1,0)$ and $(0,0.3)$, ordinary squared error favors the first. At $g=(5,1)$ their weighted costs are $0.25$ and $0.09$. The preference reverses.

There is an important qualification to the name *Fisher*. For a probabilistic model the Fisher matrix averages outer products of score gradients over labels drawn from the model. Squared gradients from a particular calibration loss provide a proxy. Moreover, keeping the diagonal discards interactions. At $g=(5,1)$ an error $(0.1,-0.5)$ has zero first-order effect on that loss, yet the diagonal score is $0.5$. Block reconstruction retains interactions among the layers *inside* the boundary. A diagonal score can still miss interactions among the coordinates *at* that boundary.

### ZeroQuant and the shared prefix

[ZeroQuant, equation 1](https://arxiv.org/abs/2206.01861v1) turns reconstruction into layerwise knowledge distillation for transformers. The teacher and quantized versions of the current transformer layer receive the **same** hidden states $A$ from the preceding layers. The objective is a mean squared difference between $B(A)$ and $\widehat B(A)$. Only the current layer is updated.

This is an economical way to learn how a transformer layer behaves on realistic hidden states. It also clarifies a frequent ambiguity. Processing layers in sequence and feeding them activations from the quantized prefix still gives a same-input objective if the teacher block receives those activations too. Asymmetry requires a second stream carrying the original teacher states.

The distinction matters when selecting calibration data. In [ZeroQuant, section 5.6, Table 10](https://arxiv.org/abs/2206.01861v1), the authors report WikiText-2 perplexity for a 350-million-parameter GPT model with mixed 4- and 8-bit weights and 8-bit activations. The baseline scores 92.1. Layerwise distillation with random token IDs gives 40.6, with Wikipedia text 30.4, and with original data 31.1. Even random inputs let the student observe some useful behavior of the teacher. The gap to text also shows why the input distribution still matters when the labels come entirely from the network.

For an asymmetric fit, run both paths on identical token IDs, positions and attention masks. Exclude padding consistently. A comparison of free-running generations can pair hidden states from wholly different sentences after the first disagreement. With routed experts, check that the same tokens actually reach the two copies of an expert, or compare at the mixture output. The cross term in the opening example depends on pairing each local error with the inherited error for that very token.

## Methods

### How much of the inherited error can a linear layer repair?

An inherited error of large norm might be a simple gain change. Doubling a weight can undo a halved input. A different prefix might collapse two distinct inputs into the same vector. Once that happens, a linear projection must give those two tokens identical outputs. The distinction is visible in a least-squares problem before we make a single rounding decision.

#### QEP and the reachable output

[Quantization Error Propagation (QEP), equations 3–5](https://arxiv.org/abs/2504.09629v3) converts the asymmetric fit into an ordinary quantization problem around a shifted matrix. Start by asking how much of $R$ a real-valued update $A$ can reproduce through $AZ$. Each output row of $AZ$ is a linear combination of the rows of $Z$. Write $P=Z^\dagger Z$ for the orthogonal projector onto that row space, using the Moore–Penrose pseudoinverse. Then

$$R=RP+R(I-P).$$

The first component is reachable. Taking $A=RZ^\dagger$ reproduces it. The second is orthogonal to the output of every possible linear update. With $U_*=W+RZ^\dagger$, this gives an identity for *every* candidate $U$.

$$\|WX-UZ\|_F^2=\|R(I-P)\|_F^2+\|(U_*-U)Z\|_F^2.$$

The first term is a floor set by the input representation. The second is ordinary same-input reconstruction around $U_*$. The equality also holds for rank-deficient $Z$, where the chosen correction has minimum Frobenius norm among the continuous solutions. On a fixed grid the two formulations give precisely the same candidate ordering. Redesigning the grid around $U_*$ is an additional decision.

In the three-token example, every prediction on A must equal the sum of those on B and C. The teacher violates this identity by $2.8-2.6-1.4=-1.2$. The coefficients of that subtraction form the vector $(1,-1,-1)$, perpendicular to both rows of $Z$. The projection of the teacher onto this direction is

$$\frac{-1.2}{3}(1,-1,-1)=(-0.4,0.4,0.4).$$

Removing this component gives the reachable target $(3.2,2.2,1.0)$. The continuous center is $U_*=(1,2.2)$. Its squared loss is $0.48$. The best legal row $(1,2)$ adds only $0.08$, because decreasing the second weight by $0.2$ affects A and B. Even allowing arbitrary precision at this projection could remove only $0.08$ of the remaining $0.56$.

![Figure 4.1. In both fits the prediction for A must equal the sum of those for B and C. The teacher violates this constraint.](figures/04-reachable.svg)

#### What to accumulate

For original-input reconstruction the relevant second moment is $H=XX^\top/n$. For an asymmetric fit define

$$H_Z=ZZ^\top/n,\qquad C=RZ^\top/n,\qquad b=\|R\|_F^2/n.$$

Expanding the loss gives

$$L(U)=b+2\langle E,C\rangle_F+\mathrm{tr}(E H_Z E^\top).$$

The gradient with respect to $U$ at $U=W$ is $-2C$. Even a large $R$ creates no pressure to move the layer if $C=0$. The normal equations for the shift are $A H_Z=C$. These moments can be added across batches before dividing by the total token count. Each batch must supply the same valid tokens in the same order on both paths.

```python
gram = np.zeros((d, d), dtype=np.float64)
cross = np.zeros((m, d), dtype=np.float64)
base = count = 0
for X, Z in paired_batches:
    X, Z = X.astype(np.float64), Z.astype(np.float64)
    R = W @ (X - Z)
    gram += Z @ Z.T
    cross += R @ Z.T
    base += np.sum(R * R)
    count += Z.shape[1]

H_Z, C, b = gram / count, cross / count, base / count
```

Cast the operands before subtracting or multiplying if they were captured at low precision. A wide accumulator cannot recover a difference already lost in a low-precision product. Check the result against direct paired evaluation of a trial $U$. When $Z$ is available and ill-conditioned, solving the original least-squares problem by QR or SVD avoids squaring its condition number in the normal equations.

#### Partial correction, CoreQ and regularization

As $Z$ approaches full column rank, nearly any pattern on the calibration tokens can be reproduced. At full column rank $P=I$ and every residual can be fitted exactly by a continuous update. A perfect calibration fit then says little about whether the update will help on another document.

QEP introduces a scalar strength $\alpha$ and quantizes around $W+\alpha RZ^\dagger$. Equivalently, fit the target $WZ+\alpha R$. At zero, preserve the original map on deployed inputs. At one, attempt full repair. In the running example, subtract the squared cost of $(1,2)$ from that of $(2,1)$ under this interpolated target.

$$L_{\mathrm{sum}}(2,1)-L_{\mathrm{sum}}(1,2)=-0.20+2.60\alpha.$$

The preferred row changes at $\alpha=1/13$. For a fixed set of candidates each pairwise difference is affine in $\alpha$ because the common quadratic term cancels. A continuous sweep can leave the winning codes unchanged over a wide interval, then flip them abruptly.

[CoreQ, equations 5–7](https://arxiv.org/abs/2602.05902v3) selects a layer-specific strength from the mismatch geometry. Its criterion measures how far the mixed target lies from the fully reachable target $WZ+RP$. For nonzero $R$,

$$\min_\alpha (1-\alpha)^2\|RP\|_F^2+\alpha^2\|R(I-P)\|_F^2$$

gives

$$\alpha_{\mathrm{corr}}=\frac{\|RP\|_F^2}{\|R\|_F^2}.$$

This gives $1.22/1.70\approx0.718$ in the example. The unreachable component acts as a proxy for uncertainty. It can also reflect a stable loss of information in the prefix. Conversely, in the interpolating case the coefficient becomes one even if the learned correction transfers poorly. The geometry supplies a rule for shrinkage, with no direct measurement of sampling error.

![Figure 4.2. Of the original 1.70 units of squared error, 1.22 can be corrected by a continuous change of weights. The best legal row recovers 1.14 of those units.](figures/04-floor.svg)

A different control penalizes weight movement. For $\lambda>0$ the minimizer of $L(U)+\lambda\|U-W\|_F^2$ is

$$U_\lambda=W+C(H_Z+\lambda I)^{-1}.$$

In an eigendirection of $H_Z$ with eigenvalue $\gamma>0$, this multiplies the full correction by $\gamma/(\gamma+\lambda)$. Weakly observed directions shrink most. Completing the square also changes the metric for rounding around $U_\lambda$ to $H_Z+\lambda I$. Keeping the original metric after shifting the center optimizes a different objective.

[SARQC, equation 8](https://arxiv.org/abs/2605.05693) adds a saliency-weighted movement penalty to same-input calibration. In our notation the penalty is proportional to $\|(U-W)S\|_F^2$ with channel weights in $S$. Applying the same idea to the asymmetric problem adds $\lambda SS^\top$ to $H_Z$ in the regularized solve. This separates the evidence that a change helps on captured tokens from the cost assigned to moving a sensitive weight.

### When a solver commits one column at a time

A closed-form center settles the continuous part of the problem. The discrete solver must still decide when each coordinate sees the correction. Rounding an uncorrected value and moving the remaining weights can give a different answer from correcting every value before the first rounding.

#### Qronos and the residual after a commitment

Follow one output row. Let $y$ be its original teacher output, $v$ the current row including earlier commitments, and $r=y-vZ$. Denote row $j$ of $Z$ by $z_j$. Changing $v_j$ by $a$ leaves $r-a z_j$. If the other coordinates stay fixed, the best continuous value for coordinate $j$ is

$$v_j+\frac{r z_j^\top}{\|z_j\|_2^2}.$$

Choose the closest legal level to that value. If $z_j$ is zero, this coordinate cannot affect the captured predictions. After committing the level, let $F$ denote the remaining free coordinates. Their best continuous update is

$$\delta_F=(r-a z_j) Z_F^\dagger.$$

[Qronos, equations 3–6 and Theorem 3.1](https://arxiv.org/abs/2505.11695v3) alternates these two steps, beginning with the original row. The same derivation covers an activation quantizer in the input path. In the example the first proposed value is $1.4+0.1/2=1.45$, which rounds to 1. The remaining weight must now account for $2.8-1$ on A and $2.6$ on B. Their average is 2.2. Rounding that value gives the winning pair.

Why does the first step have a special status? After the least-squares update, the new residual is orthogonal to every remaining input row. The correction fraction in the coordinate formula is then zero at the next step. Under exact undamped solves, the solver can simply round the updated value and diffuse its error. The first decision can still differ from rounding $U_*$ because the other weights were held at their initial values when choosing it.

For example, let the two deployed rows be $(1,0)$ and $(1,1)$, the teacher output $(3,2)$ and the starting row $(1.4,1.3)$. Full regression gives $(1,2)$ exactly. Holding the second weight at 1.3 makes the first proposal $3-1.3=1.7$. Its commitment to 2 prevents an exact fit. The continuous second weight becomes 1.5, and either rounding leaves squared error 1. Even this two-coordinate problem distinguishes two ways of incorporating exactly the same teacher information.

#### GPTAQ and a moving reference

[GPTAQ, equations 14–17](https://arxiv.org/abs/2504.02692v3) incorporates input mismatch during successive column updates. Its efficient decomposition apportions a mismatch contribution to each step. For a current working matrix $V$, the contribution associated with input channel $j$ has the outer-product form

$$V_{:,j}(X-Z)_{j,:}.$$

The corresponding cross products with remaining inputs can be computed from $(X-Z)Z^\top$. The solver combines the resulting adjustments with those that diffuse the local rounding error. The timing matters because earlier steps have already changed some columns of $V$.

[ResComp, equations 13–17](https://arxiv.org/abs/2604.07955) identifies what is lost when the current compensated weights also serve as the teacher. At any one state,

$$WX-VZ=V(X-Z)+(W-V)X.$$

The first term compares two inputs through today's weights. The second restores the difference between today's weights and the original teacher on the original inputs. ResComp carries a contribution from this second term through the column decomposition. In particular, if $X=Z$, the first term vanishes even though changes to $V$ may have left a real output error.

The identity describes a full residual. A sequential implementation distributes contributions across steps, so summing terms evaluated at different working matrices need not equal a single evaluation of that identity. A useful diagnostic is to freeze the committed codes, subtract their output from $WX$, and solve afresh for the free coordinates. Compare *predictions* with the working row. If $Z_F$ is singular, two equally good weight vectors can disagree in its null space. Reapplying a correction already absorbed by an exact free-coordinate solve would count the same error twice.

### Sensitivity depends on the proposed change

A low reconstruction error is most convincing when the remaining discrepancy lies in directions that the rest of the model ignores. A layer with a very sharp loss landscape could still be easy to quantize if the rounding errors lie in flat directions. To assess that possibility, one needs a description of both the landscape and the errors.

#### From layers to columns

Let $K$ be the Hessian of a downstream loss with respect to the parameters of one layer, written as a vector. This is a different matrix from the input moment $H$. Near a stationary point, a small parameter perturbation $e$ costs approximately $e^\top K e/2$. For equally long perturbations, the largest eigenvalue controls the worst upward change in this quadratic approximation. [HAWQ](https://arxiv.org/abs/1905.03696) uses leading Hessian eigenvalues to guide which layers merit more precision.

[HAWQ-V2](https://arxiv.org/abs/1911.03852) uses average curvature. If $e$ has fixed length $\rho$ and uniformly random direction in $p$ dimensions, symmetry gives $\mathbb{E}[ee^\top]=\rho^2 I/p$, so

$$\mathbb{E}[e^\top K e]=\frac{\rho^2}{p}\mathrm{tr}(K).$$

The distinction is large for a matrix with one eigenvalue of 100 and 99 eigenvalues of zero. The worst curvature is 100, the mean is 1, and a specific quantizer can see anything between 0 and 100 per unit squared length. Both summaries discard the orientation of the actual perturbation.

[What Makes Quantization for Large Language Models Hard?, Figure 4](https://arxiv.org/abs/2403.06408v1) tests this issue experimentally by injecting perturbations into weights and activations at controlled strength. In those tests, changing which entries received the larger perturbations could be far more damaging than changing the sampling distribution among several standard choices. A noise experiment probes the imposed error pattern. A rounding solver can create very different correlations.

[OWQ, equation 6](https://arxiv.org/abs/2306.02272v4) scores a specific proposed error. If only column $j$ is changed, the squared output cost per token is exactly

$$H_{jj}\|E_{:,j}\|_2^2.$$

This explains why the product of activation energy and trial weight error is useful for selecting columns to retain at higher precision. It also gives the limit of the score. If two input rows coincide, opposite errors in their weight columns cancel exactly. Summing isolated column scores would charge for both. For simultaneous edits the off-diagonal entries of $H$ supply the missing interactions.

#### GuidedQuant and row-specific metrics

Return to BRECQ's squared-gradient weighting. For a linear map, let $e_i$ be row $i$ of $E$, $x_t$ column $t$ of $X$, and $g_{it}$ the derivative of the end loss with respect to the corresponding projection output. [GuidedQuant, equations 4–7](https://arxiv.org/abs/2505.07004v4) exploits a useful rearrangement.

$$\frac{1}{n}\sum_t g_{it}^2(e_i x_t)^2=e_i H_i e_i^\top,\qquad H_i=\frac{1}{n}\sum_t g_{it}^2 x_t x_t^\top.$$

The solver can still work with a $d\times d$ input moment. Its effective calibration distribution now depends on the output row. One row might influence the loss primarily on closing delimiters, another on ordinary words. The two rows then see different input statistics even on the same text. All input correlations within each row survive. The omitted terms couple different output rows.

One moment per output can be prohibitive. GuidedQuant averages the moments within groups of outputs. Equivalently, average the **squared** sensitivities within a group at each token before accumulating the moment. Squaring the mean gradient would let positive and negative derivatives erase each other.

For an asymmetric extension, the weighted residual for row $i$ is $R_{it}+e_i z_t^{\mathrm{in}}$, where $z_t^{\mathrm{in}}$ denotes column $t$ of $Z$. Apply the same weights to the cross moment as to the Gram matrix. Otherwise the two parts of the normal equations represent different token distributions.

#### First-order effects during rounding

For a same-input linear objective the derivative at $W$ vanishes by construction. At a later working matrix $V$, the asymmetric objective has gradient

$$\nabla L(V)=2(V-W)H_Z-2C.$$

There are two independent sources of a first-order term. The working matrix has moved, and the teacher may already have disagreed with the original weights on the deployed inputs. An exact least-squares update can make the gradient vanish on the free coordinates even while it remains large on committed ones.

[First-Order Error Matters (FOEM)](https://arxiv.org/abs/2507.11017v2) estimates the gradient generated by displacement of the working weights from the original weights using curvature times displacement. This is the linear term in a Taylor expansion of the gradient. It is exact for the change in gradient of a fixed quadratic. Recovering the whole gradient also requires the initial gradient, which here is $-2C$.

For a nonlinear block the curvature changes along the path. [G²PTQ, equations 10–13](https://arxiv.org/abs/2609.31009) computes current gradients by backpropagation and estimates curvature from gradient outer products, refreshing estimates at block boundaries. It uses hidden-state reconstruction for intermediate blocks and teacher-to-student KL divergence for the final block. A trust-region rule scales the gradient-driven part of the compensation according to a budget for predicted loss change.

Why estimate curvature separately when a gradient is already available? Let $h$ be a hidden vector of dimension $k$ and $J$ its Jacobian with respect to the parameters. The loss $\|h-y\|^2/(2k)$ has zero gradient at $h=y$, yet its Hessian there is $J^\top J/k$. Set a temporary target equal to the current output plus random noise $\epsilon$ of mean zero and covariance $kI$. Hold this target fixed during differentiation. The resulting gradient is $-J^\top\epsilon/k$, whose expected outer product is exactly $J^\top J/k$. This illustrates the noisy-target construction in G²PTQ. Away from agreement, second derivatives of the network weighted by the residual also enter the exact Hessian. The outer product estimates the part due to the Jacobian.

### Fitting a nonlinear block

The projection formula fixes the input path, the feature basis and the output metric. A transformer block contains several projections interleaved with normalization, gating and attention. Moving a gate threshold changes the input seen by the next matrix. A practical block optimizer has to decide which parameters are free, how discrete choices become permanent, and which outputs count most.

#### Learning the grid or the assignments

[OmniQuant, sections 3.2–3.3](https://arxiv.org/abs/2308.13137v3) gives a block optimizer a small set of shared controls. For a mixed-sign weight group with extrema $w_{\min},w_{\max}$, lower and upper clipping fractions $\beta,\gamma$ determine a $b$-bit grid with

$$s=\frac{\gamma w_{\max}-\beta w_{\min}}{2^b-1},\qquad z=-\mathrm{round}(\beta w_{\min}/s).$$

A change to either endpoint can alter the decoded value of every weight in the group. An additional family of controls uses equivalent transformations. For any invertible diagonal $D$, $WX=(WD)(D^{-1}X)$. Quantizing the two factors breaks this equivalence. Learning $D$ lets the optimizer distribute difficulty between activations and weights using the loss of the whole block. A gain in block reconstruction can therefore come from a better choice of units even with the same rounding rule.

[SignRound, equations 3–6](https://arxiv.org/abs/2309.05516v5) gives each weight a trainable offset inside rounding, alongside learnable clipping factors. Its update subtracts the learning rate times the sign of the estimated gradient. For an in-range value $w/s=1.4$ an offset just above $0.1$ is enough to switch the code from 1 to 2. Increasing the offset further has no immediate effect until another threshold is crossed. A signed step puts coordinates with very different gradient magnitudes on a comparable schedule for crossing thresholds. It discards evidence about the relative strength of those gradients.

[TesseraQ, Algorithm 1 and equation 6](https://arxiv.org/abs/2410.19103v1) tackles the transition to hard codes explicitly. It ranks soft assignments using their distance from $0.5$, hardens a growing subset, and refits the remaining soft variables and dequantization scales. Its published schedule takes the smallest distances first. These are the most ambiguous assignments. Committing them early leaves many other variables available to absorb the resulting jumps. A frozen code can still change its decoded weight when the shared scale moves, so final evaluation has to use both the final codes and the final scales.

#### Changing what the block sees

[QDrop, Algorithm 1](https://arxiv.org/abs/2203.05740) randomly bypasses activation quantization for individual entries during reconstruction. For a fixed activation $a$ and quantized value $q$, let $\tilde a=a$ with probability $p$ and $\tilde a=q$ otherwise. The mean is $pa+(1-p)q$, but fitting this average alone misses part of the objective. For a scalar downstream weight $u$ and target $y$,

$$\mathbb{E}[(y-u\tilde a)^2]=(y-u\mathbb{E}[\tilde a])^2+u^2p(1-p)(a-q)^2.$$

The extra term discourages reliance on an activation whose quantized and unquantized values disagree. Across a nonlinear block this simple variance calculation no longer describes the whole effect. The masked inputs expose the block to more error patterns than one deterministic prefix would, including patterns that may never occur together in a deployed model.

[ReCast, section 3.2](https://arxiv.org/abs/2612.19368) lets a short window of the prefix itself change. It holds earlier integer codes fixed while adjusting their scales and, where used, zero points. It recomputes the current block's inputs as these parameters move. Within the current block it shapes floating weights for a subsequent quantizer, penalizing distance from legal levels through a smooth grid-attraction term. Now $Z$ changes during fitting. A cross moment cached before those updates is stale.

ReCast also balances tokens by dividing each output error norm by the teacher output norm with a small floor. For teacher norms 100 and 1, two 10% relative errors contribute 100 and 0.01 to a sum of squared absolute errors. They contribute equally to the mean relative norm. GuidedQuant would give more weight to the token with the larger measured loss derivative for the coordinate in question. A small hidden vector can carry a decision the model is especially sensitive to.

#### Matching distributions and preserving correspondences

A block might recover useful population statistics even when individual tokens are imperfectly reconstructed. [Sliced-Wasserstein Distribution Alignment, section 3.4](https://arxiv.org/abs/2601.07878v1) supplements paired reconstruction in methods including OmniQuant and TesseraQ with a distributional term. Project the teacher and student token vectors onto a random unit direction, sort the two sets of scalars independently, and average the absolute differences at equal ranks. Averaging over directions gives the empirical sliced Wasserstein-1 score.

For teacher values $(2,0,-1)$ and student values $(-1,0,2)$, sorting gives identical lists. The paired sum of squared errors is 18. Permuting whole token vectors defeats every projection in precisely the same way. An auxiliary distributional term can constrain the spread of outputs, but carries no information about which token should receive a particular output.

[Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching, sections 3.2–3.3](https://arxiv.org/abs/2607.14630v1) separates the roles of matching statistics and transporting errors across depth. To write its finite-difference identity in our sign convention, let $h$ be a teacher hidden state, $e$ its difference from the student state, and $B,\widehat B$ the two blocks. Then the next residual is

$e'=\left[B(h)-\widehat B(h)\right]+\left[\widehat B(h)-\widehat B(h-e)\right].$

The first bracket measures local error, the second the effect of propagating the input discrepancy. The identity uses two evaluations of the student block, so it is exact even across a gate transition. It assigns the local error to the teacher input. Our opening decomposition assigned the local error to the deployed input. Either gives the same total. Comparing their individual terms without specifying the reference can produce a misleading account of which layer caused the damage.

The paper also fits feature means, projected covariances and centered empirical kernels. Its ablations on Qwen2.5-1.5B separate improved agreement on those statistics from improved perplexity. Transporting errors across layers accounted for the main quality gain in that setting. A statistic can be well estimated and easy to match while omitting precisely the discrepancy that changes the next prediction.

### Spending rank on the residual that matters

So far the corrected matrix has had to live on the quantizer's grid. Suppose the format allows an additional matrix $A$ of rank at most $r$, implemented as a product of two thin factors. Keep the decoded base $U$ fixed. Which discrepancy should these factors repair?

[ZeroQuant-V2](https://arxiv.org/abs/2303.08302v3) takes a truncated singular value decomposition of $E=W-U$. This is optimal for squared weight error. [LQER](https://arxiv.org/abs/2402.02446v3) also develops an activation-scaled variant, called L²QER, that reshapes the residual before truncation. A large weight error in a channel that is almost never used has less claim on the rank budget.

[QERA](https://arxiv.org/abs/2410.06040v2) derives the corresponding optimum for expected same-input output error. In a finite sample with $H=XX^\top/n$, that objective is $\|(E-A)H^{1/2}\|_F^2$. For invertible $H$, truncate $EH^{1/2}$ to rank $r$ and undo the scaling on the right. [EoRA, section 3](https://arxiv.org/abs/2410.21271v6) projects the compression error into an activation eigenspace, weighting directions by square roots of their eigenvalues before factorization. The chosen calibration inputs determine which directions the correction favors.

#### Reduced-rank regression against the original teacher

The asymmetric counterpart follows from the projection argument. Define $D=WX-UZ$, the total discrepancy left by the fixed base. We seek a rank-limited $A$ minimizing $\|D-AZ\|_F^2$. With $P=Z^\dagger Z$ as before,

$$\|D-AZ\|_F^2=\|D(I-P)\|_F^2+\|DP-AZ\|_F^2.$$

The reachable part $DP$ contains both $EZ$ and $RP$. Let $[DP]_r$ retain its largest $r$ singular components. This matrix is a best rank-$r$ approximation, and its rows still lie in the row space of $Z$. Consequently the lower bound from singular value truncation can actually be attained. Take

$$A_r=[DP]_r Z^\dagger.$$

Multiplication by $Z$ returns $[DP]_r$, and the correction has rank at most $r$. This derivation includes singular input moments. It also shows exactly what cannot be bought with additional rank. The residual $D(I-P)$ survives even if we remove the rank constraint altogether.

Consider $W=\mathrm{diag}(1.4,1)$, $U=Z=I$ and $X=\mathrm{diag}(1,2)$. The local weight error lies entirely in the first coordinate. A rank-one correction there removes it perfectly, leaving squared teacher error 1 on the second coordinate. The asymmetric discrepancy is $\mathrm{diag}(0.4,1)$. The best rank-one correction spends its entire budget on the second coordinate, leaving squared error $0.16$. The weight it changes was originally represented exactly.

### What survives the rest of the network?

A repair can be correct at its own boundary and unnecessary farther downstream. [Why Does Post-Training Quantization Work?](https://arxiv.org/abs/2609.11716v1) examines this effect in residual networks. The authors find that the error in a block's update can point against the error already in its input. They also analyze how a hidden-state rotation changes its angles to the vocabulary vectors at the language-model head. A visible change in hidden state can have a much smaller effect on the scores that dominate the prediction.

For a concrete test, take the state after the final normalization and let $a$ and $b$ be the vocabulary rows for two competing tokens. A hidden residual $e$ changes their logit margin by $(a-b)e$. A large residual orthogonal to $a-b$ leaves this contest untouched. A smaller one along $a-b$ can reverse it. Neither the hidden norm nor a single pairwise margin captures every possible error, but the margin explains a reversal that an intermediate squared loss cannot.

In the opening example it mattered that token B had lost half its input. On a new document, a layer that doubles its response to the second channel is a good repair only insofar as that loss recurs. Evaluate the fixed, hardened block on fresh paired inputs. Measure the inherited error, the part added by the new block and their inner product. Then follow the same tokens to the logits. These comparisons distinguish a correction that failed to transfer from one that transferred faithfully and repaired a discrepancy the rest of the model could already tolerate.

## Negative results

### When correcting the input drift makes the model worse

Earlier layers pass their rounding errors downstream. Could we predict the shift, adjust the next layer’s weights and then quantize them? If accumulated error is the problem, the repair should help most at two bits.

We counted how often correction helped across five models in [Quantization Error Propagation, NeurIPS 2025, Tables 1 and 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8). The task score averages ARC-Easy, PIQA and StoryCloze.

| Precision and base method | Lower WikiText-2 perplexity | Higher task mean |
| --- | ---: | ---: |
| 4 bits, all four methods | 20 of 20 | 14 of 20 |
| 3 bits, all four methods | 20 of 20 | 20 of 20 |
| 2 bits, RTN, GPTQ and AWQ | 8 of 15 | 6 of 15 |
| 2 bits, QuIP | 5 of 5 | 5 of 5 |

At three bits the correction wins every comparison. At two bits on Llama-2-7B, perplexity rises from 17,784 to 97,153 with nearest rounding but falls from 65.59 to 11.97 with QuIP. All eight wins in the third row still leave perplexity above 50. These comparisons reuse the same models and tasks.

**Why might the repair fail?** The shift might disappear on fresh text. Or it might recur exactly as predicted while the available codes cannot express the repair. Test the corrected matrix before and after rounding on identical fresh inputs. If only the rounded version fails, check how much of the repair survived rounding.

A [rejected ICLR 2027 study of fixed-grid refinement](https://openreview.net/pdf?id=Loi7z1kAY2) found that 18 of 32 three-bit AWQ edits improved the layer fit but worsened perplexity on the same calibration text.

> “Figure 1(a), however, shows worsening model PPL **even on the same calibration examples**.”
>
> [Reviewer Qff3 · Official review](https://openreview.net/forum?id=Loi7z1kAY2&noteId=xRLHlCvefG) · On testing the same text

PPL means perplexity. Changing datasets cannot explain this reversal. [Full-model tests](https://openreview.net/forum?id=Loi7z1kAY2&noteId=PDR31367YH) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Emphasis added.

The [numerical examples](examples/reconstruction.py) reproduce the three-token search, the sequential decisions and the rank-constrained fit using NumPy.
