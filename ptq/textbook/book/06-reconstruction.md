# Cross-layer error and reconstruction

Quantizing a layer changes the inputs to every layer downstream. The next layer can reproduce its original map on those altered inputs, compensate for damage already done, or leave some error for a later layer to absorb. These goals can select different weights even with the same calibration examples.

## Core

### Three reconstruction targets

Let $W$ be an $m\times d$ weight matrix, $U$ its decoded low-bit replacement and $E=W-U$. Collect the same $n$ token positions twice. The original model supplies input columns $X$. A copy with its preceding layers quantized supplies $Z$. The three common squared losses compare different pairs.

| Reference | Candidate | Difference |
| --- | --- | --- |
| Original map on original inputs | $UX$ | $EX$ |
| Original map on deployed inputs | $UZ$ | $EZ$ |
| Original model output $WX$ | $UZ$ | $WX-UZ$ |

The first two rows are *same-input reconstruction*. The third is *asymmetric reconstruction*. Its reference and candidate follow their own upstream paths. To see what this changes, define the inherited residual $R=W(X-Z)$. Then

$$WX-UZ=R+EZ.$$

The squared norm includes the interaction $2\langle R,EZ\rangle$. A local error opposing the inherited residual can lower the combined loss.

Take three scalar layers with weights $1.3,2,20/13$, input one and allowed levels $0,1,2,3$. The first weight becomes one. At the middle layer both same-input objectives keep two. The original middle output was $2.6$, so the asymmetric objective prefers three. The final target is four. Starting from two, the last weight can hit four exactly. Starting from three, it can only produce multiples of three.

### What to capture during calibration

Run both models on identical token IDs, positions and attention masks. Teacher forcing supplies a common prefix even when the models would generate different continuations. Match rows after removing padding. For a routed model, different experts may receive different tokens. Align examples at the mixture output or explicitly join by token identity.

For a linear projection, the asymmetric objective can be evaluated without retaining every activation. With $H_Z=ZZ^\top/n$ and $C=RZ^\top/n$, expansion gives

$$\|WX-UZ\|_F^2/n=\|R\|_F^2/n+2\langle E,C\rangle+\mathrm{tr}(EH_ZE^\top).$$

Accumulate these sufficient statistics on paired batches. Use floating-point accumulators wide enough for the small difference $X-Z$.

```python
# W, X and Z use one common working precision.
R = W @ (X - Z)
gram += Z @ Z.T
cross += R @ Z.T
base += np.sum(R * R)
count += Z.shape[1]
```

Divide all three sums by `count` after accumulation. Check a sample candidate against a direct paired forward pass. Permuting just the teacher columns preserves its marginal statistics while corrupting the cross term.

The [GPTQ LLaMA runner, lines 75–125](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L75-L125) illustrates a related distinction. Its `true_sequential` option reruns the block after quantizing subsets of projections, so later projections observe upstream changes. The input Gram alone still targets the original map on those inputs. Recovering the original model output also requires information from the other path.

## Methods

### QEP and the recoverable residual

[Quantization Error Propagation, p. 5, Eqs. 3–5](https://arxiv.org/pdf/2504.09629v3#page=5) shifts the center of a linear reconstruction problem. Let $Y=WX$. The gradient of $\|Y-UZ\|_F^2/n$ at $U=W$ is $-2C$. Even a large inherited error creates no pressure to move if $RZ^\top=0$.

To allow rank deficiency, let $Z^\dagger$ be the Moore–Penrose pseudoinverse and $P=Z^\dagger Z$ the orthogonal projection onto the row space of $Z$. One continuous optimum is

$$U_* = W+RZ^\dagger = W+CH_Z^\dagger.$$

Its residual is $R(I-P)$, orthogonal to every row of $Z$. By Pythagoras, for any candidate $U$,

$$\|Y-UZ\|_F^2=\|R(I-P)\|_F^2+\|(U_*-U)Z\|_F^2.$$

The first term is unreachable by a linear weight change. The second has the ordinary same-input form centered on $U_*$. This identity preserves the ordering of all candidates in a fixed discrete set. Refitting a grid from $U_*$ can also change the candidate set.

For $Z$ containing the first two rows of the three-dimensional identity and residual $(1,2,3)$, a correction $(1,2)$ removes $5/14$ of the inherited squared error. The last token has zero features. No weight change can fix it. Conversely, when $Z$ has full column rank, every training residual is recoverable in continuous arithmetic. That is an interpolation guarantee on the captured tokens.

### Scalar mixing and ridge regularization

Large corrections in weakly observed directions are a reason to shrink the update. QEP interpolates between $W$ and $U_*$ with a scalar $\alpha$. A second option penalizes weight movement.

$$\min_U\ \|Y-UZ\|_F^2/n+\lambda\|U-W\|_F^2.$$

Differentiation gives $U_\lambda=W+C(H_Z+\lambda I)^{-1}$ for $\lambda>0$. Along an eigenvector of $H_Z$ with eigenvalue $\gamma>0$, ridge multiplies the unregularized correction by $\gamma/(\gamma+\lambda)$. Scalar mixing applies the same factor everywhere.

[QEP, pp. 21–22, Proposition B.7](https://arxiv.org/pdf/2504.09629v3#page=21) relates the two via the mean of those spectral factors. Matching the trace is weaker than matching the correction. Consider $Z=\mathrm{diag}(1,3)$, $X=2Z$, $W=(1,1)$ and $n=2$. The full correction is $(1,1)$. At $\lambda=1.5$ the two factors are $1/4$ and $3/4$.

| Rule | Weights | Penalized loss |
| --- | --- | --- |
| Mean factor $1/2$ | $(1.5,1.5)$ | $2$ |
| Ridge | $(1.25,1.75)$ | $1.5$ |

For a discrete ridge solve, completing the square changes both the center and the metric. Minimize the distance to $U_\lambda$ under $H_Z+\lambda I$. Feeding a shifted center to a solver that uses only $H_Z$ optimizes a different criterion. In code, solve a linear system against $C^\top$ and transpose the result. The penalty above uses mean token loss, so a sum-based implementation needs $n\lambda$.

### GPTAQ distributes correction across commitments

Another place to introduce inherited error is inside a sequential solver. Suppose a current row $v$ predicts $vZ$, the teacher wants $y$ and the remaining residual is $r=y-vZ$. Commit coordinate $j$ by adding a signed amount $a$ to its current value. The uncommitted coordinates $F$ may still move.

$$\min_{\delta_F}\ \|r-aZ_{j,:}-\delta_F Z_F\|^2.$$

For independent rows of $Z_F$ the continuous optimum is

$$\delta_F=(r-aZ_{j,:})Z_F^\top(Z_FZ_F^\top)^{-1}.$$

The term proportional to $a$ compensates the rounding decision. The other term regresses the residual on the remaining inputs. [GPTAQ, p. 3, Eqs. 4–9](https://arxiv.org/pdf/2504.02692v3#page=3) derives the constrained residual update. If the current row was already optimized over all free coordinates for this fixed target, $rZ_F^\top$ vanishes. Applying the original correction again would count it twice.

Recomputing a full residual at every commitment is costly. [GPTAQ, p. 5, Eqs. 14–15](https://arxiv.org/pdf/2504.02692v3#page=5) instead assigns a component of the activation mismatch to each step. The contribution for column $j$ takes the outer-product form $V_{:,j}(X-Z)_{j,:}$ using the current weight column. This structure reduces the work of propagating that component.

In a discrete solver, when a correction arrives matters. A code chosen before the full shift is visible can stay committed after the preferred level changes. Compare schedules with identical grids, ordering and damping to isolate this effect.

### AdaRound and BRECQ move the boundary

A linear intermediate target can reward changes that disappear after a nonlinearity. For a rectifier, preactivations $-3$ and $-1$ yield exactly the same output. An error of two near zero can instead turn a channel on. This suggests evaluating a candidate after the activation or after an entire residual block.

[AdaRound, pp. 4–5, Eqs. 21–25](https://arxiv.org/pdf/2004.10568v2#page=4) learns a choice between neighboring levels. With centered code bounds $l,h$, its relaxed weight has the form

$$\tilde w=s\,\mathrm{clip}(\lfloor w/s\rfloor+f(v),l,h).$$

Here $f$ is a stretched sigmoid clipped to $[0,1]$. The optimization combines asymmetric post-activation reconstruction with a penalty encouraging $f(v)$ toward zero or one. A final hard choice produces actual codes. A good soft loss can disappear at that last step. Track the hardened loss during fitting.

[BRECQ, p. 5, Algorithm 1 and Eq. 10](https://arxiv.org/pdf/2102.05426v2#page=5) optimizes multiple layers together inside a block and weights output errors by squared loss derivatives. The larger boundary allows the last layer of the three-scalar example to compensate for an imperfect middle value. Gradient weighting adds a separate preference for outputs that affect the chosen loss.

To measure which change helped, first vary the boundary under identical unweighted reconstruction. Then change the weighting at fixed boundary. Both larger blocks and learned rounding increase calibration memory because candidate forward passes and their gradients must remain available.

### OmniQuant learns the grid inside the block

Rounding variables offer one decision per weight. [OmniQuant, p. 5, Eqs. 1–2](https://arxiv.org/pdf/2308.13137v3#page=5) instead learns clipping strengths for the lower and upper ends of a weight range. For a mixed-sign group, let $w_{\min}$ and $w_{\max}$ be the extrema. The learned fractions $\beta,\gamma$ lie in $[0,1]$.

$$s=\frac{\gamma w_{\max}-\beta w_{\min}}{2^b-1},\qquad z=-\mathrm{round}(\beta w_{\min}/s).$$

Moving one endpoint changes the step and potentially the zero point for the whole group. The block loss can favor clipping a large weight if doing so improves many downstream predictions. A block optimizer can also learn equivalent transformations that redistribute scale between activations and weights. [Appendix A4, p. 17](https://arxiv.org/pdf/2308.13137v3#page=17) specifies clipping alone for the reported LLaMA weight-only runs.

The [calibration loop, lines 207–289](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L207-L289) maintains separate original and quantized input streams. Its optional augmented loss includes an additional target from the original block on the deployed inputs. For squared error, equally weighting two targets $A,B$ is equivalent, up to a constant and factor, to fitting their midpoint.

$$\|V-A\|_F^2+\|V-B\|_F^2=2\|V-(A+B)/2\|_F^2+\|A-B\|_F^2/2.$$

This gives a direct interpretation of the extra target. It halves the desired correction in output space. For a nonlinear block it need not halve the fitted weight changes.

## Future work

### Which inherited errors transfer?

The continuous projection in QEP gives a measurable ceiling on calibration improvement. For nonzero inherited residual, define $\eta=\|RP\|_F^2/\|R\|_F^2$. Does high $\eta$ identify projections worth correcting, or mainly projections wide enough to interpolate a small calibration set?

Fit a correction on one set of documents and freeze it. On a disjoint set, measure the fraction of inherited error it removes before quantization. A negative fraction means the correction amplifies the error. Compare this transfer score with training $\eta$, effective input rank and the spectrum of the fitted update. Hold the upstream model fixed throughout. Changing earlier layers changes the residual under study.

One hypothesis predicts stable, low-dimensional errors induced by repeated upstream clipping. Another predicts accidental correlations caused by shared topics, padding or near-duplicate contexts. Increase the number of independent documents at fixed total token count. Add a control that permutes residual columns within matched position and length strata during fitting. If this control transfers as well, check for a common bias before attributing the result to channel-specific prediction.

Finally quantize the corrected and uncorrected centers on the same grids. Compare scalar mixing, ridge and a correction restricted to leading input directions at matched calibration cost. A continuous gain that vanishes on fixed grids points to representability. A gain that survives packing but worsens final logits points to the choice of boundary. Use a separate test split for that final decision so the transfer diagnostic can itself be evaluated.

### Can one channel coordinate three projections?

An alternative to learning an entire block is to search one hidden channel of a gated feed-forward layer. In this [proposed experiment](../../research_notes/method_search/channel.md), decoded gate and up rows $g,u$ generate a candidate signal $b=\mathrm{SiLU}(gZ)\odot(uZ)$. Subtract all other channel contributions from the desired output to get $C$. The corresponding down column $v$ should minimize $\|C-vb\|_F^2$.

For $bb^\top>0$ and frozen independent grids, each optimal down weight is the legal value nearest to $C_{j,:}b^\top/(bb^\top)$. Score every proposed pair after this discrete solve. A continuous fit can misrank candidates.

For target $(-1,-1)$ and levels $(-2,-1,0,1)$, the signal $(0.8,0.9)$ with down weight $-1$ costs $0.05$. Switching to $(0.5,0.5)$ alone costs $0.5$. Switching the weight alone to $-2$ costs $1$. Changing both reaches zero. The unresolved question is how frequently such combinations survive held-out evaluation.

Compare joint search with down-only refitting and alternating single-projection edits under equal proposal and time budgets. Include the incumbent in every comparison. To test whether the gain comes from changing direction, compute the best continuous fit along the old signal on held-out tokens. A new legal pair beating that bound cannot be explained by rescaling alone. Replay hard-packed edits at inference precision. If improvements vanish after replay or disappear outside the fitted block, the extra combinatorial search has failed its practical test.
