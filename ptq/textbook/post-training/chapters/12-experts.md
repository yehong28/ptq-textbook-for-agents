# Mixture-of-experts quantization

A router sends a token to two experts. In one coordinate of their output vectors, the experts return 5 and 0. After quantization they return 4 and 3. We have enough space to restore the first expert to full precision. Should we?

The router assigns the first expert a weight of 0.75. The original mixture returns $0.75\times5+0.25\times0=3.75$. The quantized mixture also returns $3.75$. Repairing the first expert alone raises the answer to $4.5$.

The errors cancel on this token. If we record only the error norm of each expert, we lose the sign of each error and the fact that the two errors occurred together. During calibration we need a way to match the experts’ outputs, such as the sequence ID and token position, so that we can reconstruct what reached the next layer.

## Core

### What reaches the next layer?

For one token, let $x$ be the input to a mixture-of-experts (MoE) block. A router assigns a score $r_e$ to each expert $e$. In the version we will use here, the router takes the indices $S$ of the $k$ largest scores and normalizes within that set,

$$g_e=\frac{\exp(r_e)}{\sum_{j\in S}\exp(r_j)}\quad(e\in S),\qquad g_e=0\quad(e\notin S).$$

The routed branch returns $y=\sum_e g_e f_e(x)$. A shared expert, when present, can add a separate contribution on every token. Keep that branch separate when applying identities that require $\sum_e g_e=1$. Some models keep the selected entries of a softmax over *all* experts, use sigmoid scores, or apply an extra multiplier. The weights that matter in an error calculation are the actual coefficients on the expert outputs.

Inside an expert, a common feed-forward network has three projections,

$$h_e(x)=\mathrm{SiLU}(G_ex)\odot(B_ex),\qquad f_e(x)=D_eh_e(x).$$

Here $G_e$ is the **gate projection** of the expert. It controls the hidden features that $B_e$, the up projection, supplies to the down projection $D_e$. The **router** chooses among experts. These two uses of “gate” are easy to confuse when choosing tensors to quantize. Keeping the router in high precision still leaves three matrices per expert to compress.

#### The cost of two errors on one token

First hold the input, selected experts and coefficients fixed. Write $\widehat f_e$ for a quantized expert and $\delta_e=f_e(x)-\widehat f_e(x)$ for its output error. The error of the routed branch is a vector sum. Squaring gives

$$\left\|\sum_e g_e\delta_e\right\|^2=\sum_e g_e^2\|\delta_e\|^2+2\sum_{e<j}g_e g_j\langle\delta_e,\delta_j\rangle.$$

A measurement made by quantizing one expert at a time gives the terms in the first sum. The second sum runs over **coactivated experts**, pairs selected for the same token. Each inner product measures whether their errors reinforce or cancel one another. In the opening example their weighted errors are $0.75$ and $-0.75$. The first sum is $1.125$. The second is $-1.125$. If the second expert had returned $-3$ instead of $3$, both individual error norms would be identical and the mixture’s squared error would rise from zero to $2.25$.

With one selected expert, the second sum vanishes. With several, even disjoint parameter tensors can produce strongly related errors. Two experts process the same hidden state and may both be unusually inaccurate on a rare input direction. Averaging over tokens eliminates the cross term only if the weighted inner products average to zero.

#### When the router changes its mind

Give the token a third expert, C. We can evaluate a dormant expert for this experiment even though its coefficient was zero.

| Expert | Original answer | Quantized answer | Original $\exp(r)$ | Perturbed $\exp(r)$ |
| --- | ---: | ---: | ---: | ---: |
| A | 5 | 4 | 3 | 3 |
| B | 0 | 3 | 1 | 2 |
| C | 7 | 6 | 0.9 | 3 |

Suppose an earlier quantized layer changes the scores. We can replay those scores on the original input to isolate the router’s effect. Force the original pair A and B to remain active for one pass, then release that constraint.

| Pass | Coefficients on A, B, C | Output | Change from previous pass |
| --- | --- | ---: | ---: |
| Original | $(0.75,0.25,0)$ | 3.75 | |
| Quantized experts, original routing | $(0.75,0.25,0)$ | 3.75 | 0 |
| Perturbed scores, original pair | $(0.6,0.4,0)$ | 3.60 | $-0.15$ |
| Perturbed scores, new pair | $(0.5,0,0.5)$ | 5.00 | $+1.40$ |

The last change includes the effect of renormalizing A’s coefficient when C takes B’s place. Keeping the same pair would still have left an error. A top-$k$ agreement statistic would have missed it.

![Figure 12.1. Rounding changes both contributions while leaving the sum unchanged. The next two rows separate the effect of changing the scores from the effect of admitting expert C.](figures/12-routing.svg)

In a real pass, earlier layers can also change what the experts receive. Let $x'$ be that perturbed input and $g'$ its final route, including the coefficients. Add and subtract two intermediate mixtures to obtain an exact accounting,

$$y-\widehat y=\sum_e g_e\delta_e+\sum_e(g_e-g'_e)\widehat f_e(x)+\sum_e g'_e\bigl(\widehat f_e(x)-\widehat f_e(x')\bigr).$$

The terms describe expert reconstruction, route change and input change in that order. Changing the order of the replay changes the attribution when the effects interact. Their vector sum stays fixed. Their squared norms need not add to the final squared error.

### QMoE and the data that belong to an expert

[QMoE, §§3–4](https://arxiv.org/abs/2310.16795) studied the Switch Transformer, where the router selects one expert per token. That makes it a particularly clean place to start. A single projection may carry an enormous number of weights, yet very few examples in the calibration batch ever reach it.

Consider a linear projection $W\in\mathbb R^{m\times d}$ reconstructed as $U$, with $E=W-U$. Stack its actual input vectors as columns of $X\in\mathbb R^{d\times n}$. Its mean squared output discrepancy is

$$\frac{1}{n}\|EX\|_F^2=\operatorname{tr}(EHE^\top),\qquad H=\frac{XX^\top}{n}.$$

For an expert with at least one visit, take the columns indexed by its visits $I_e$ and form $H_e=X_eX_e^\top/|I_e|$. If $I_e$ is empty, this conditional second moment is undefined. A zero matrix would incorrectly suggest that every choice of weights is equally good on inputs to that expert. In the down projection each column is $h_e(x)$, which must be captured inside that expert. Passing the block input directly to a down-projection quantizer can give the wrong objective even on a model whose dimensions happen to match.

Why bother with separate moments? Imagine that A only sees $(1,0)^\top$ and B only sees $(0,1)^\top$. A candidate row for A has error $(0,10)$. Its output error on every A token is zero. A moment built from an equal mix of all tokens assigns it a squared error of 50. A quantizer that can trade some error in the first coordinate for a large reduction in the second would happily make A worse.

QMoE applies data-dependent quantization based on GPTQ. The empirical second moment tells GPTQ which changes to the remaining weights can compensate for a rounding decision. Sparse routing limits what that moment can establish. With $v$ observed visits its rank is at most $\min(d,v)$. Damping can make a linear solve well defined. It supplies no observations of what an unvisited expert does.

#### How three values can cost less than a bit

QMoE also exposes a distinction between sparse **use** of an expert and sparse **weights** within it. Its row-wise ternary grid has the values $\{w_{\min},0,w_{\max}\}$. The extremes of a long row can lie far from most of its entries. In [QMoE, Table 4](https://arxiv.org/abs/2310.16795), 88.6% of the ternary weights in the c2048 experiment were zero.

For an illustrative distribution with probabilities $(0.05,0.90,0.05)$, the entropy of one symbol is

$$-0.90\log_2(0.90)-2(0.05)\log_2(0.05)\simeq0.569\ \mathrm{bits}.$$

Assigning a fixed two-bit field to each weight throws away that regularity. QMoE uses a dictionary in which one index can describe a whole sequence of ternary symbols. Sequences with many zeros can cover a great many weights. A 16-bit index representing 20 symbols would cost 0.8 bits per symbol for that sequence. The actual average depends on all the sequences and the extra information needed to reconstruct them. The entropy calculation explains the opportunity. The paper’s sub-bit average is a separate empirical result.

### QuantMoE-Bench and the price of an upgrade

Suppose all experts now use two bits and a limited subset can move to four. A shared expert receives a visit on every token. An ordinary expert might receive one in a hundred. Even a crude way of assigning the extra precision should take that distinction seriously.

[QuantMoE-Bench, §4.3](https://arxiv.org/abs/2406.08155) varies which components receive extra bits, including attention, early and late blocks, and shared and selectively routed experts. In its DeepSeek-MoE comparison, upgrading the shared experts gave better results than upgrading a randomly selected set of ordinary experts. The experiment changes the identity of the upgraded tensors. It gives a much more useful baseline for a selection rule than a comparison with the uniformly low-precision model alone.

Visits tell only part of the story. If a tensor already quantizes well, an upgrade buys little. [The same study, Eq. 6](https://arxiv.org/abs/2406.08155), scores a matrix by the most exceptional entry relative to the other entries in its column,

$$s(W)=\max_j\frac{\max_i |W_{ij}|}{m^{-1}\sum_i |W_{ij}|}.$$

Skip all-zero columns. A column of equal nonzero magnitudes scores 1. One nonzero among $m$ entries scores $m$. Multiplying the entire column by a nonzero constant leaves the score unchanged. This heuristic can detect concentration within a column even when the absolute weight scale is small. It cannot tell whether routed tokens use that column.

The authors combine usage and outlier selection. On DeepSeek-MoE-16B-base at a reported average of 2.97 bits, [Table 8](https://arxiv.org/abs/2406.08155) gives these results. The rows use the paper’s mixing parameter.

| Selection | COPA (%) | OpenBookQA (%) | Six-task mean (%) |
| --- | ---: | ---: | ---: |
| Outliers, $\alpha=0$ | 90.00 | 39.20 | 64.66 |
| Mixed, $\alpha=0.1$ | 89.00 | 41.60 | 65.21 |
| Usage, $\alpha=1$ | 87.00 | 41.60 | 64.12 |

The mixed choice improved the mean and lost a point on COPA. Taking the best mixture on the same six tasks used to report the result also gives those tasks a role in tuning. For a new domain, keep a separate set of examples for deciding how to mix the signals.

### MC-MoE turns a ranking into an allocation

An expert can be both frequently selected and assigned a very small coefficient each time. [MC-MoE, §3.2](https://arxiv.org/abs/2410.06270) keeps two statistics over $n$ tokens. Extending unselected coefficients by zero gives

$$\phi_e=\frac{|I_e|}{n},\qquad a_e=\frac{1}{n}\sum_t g_{et}.$$

An expert visited on half the tokens with mean selected coefficient $0.1$ has $a_e=0.05$. Another visited on only a tenth with coefficient $0.8$ has $a_e=0.08$. Their rankings reverse. With exactly $k$ selections per token, the visit fractions sum to $k$. With normalized routing, the mean coefficients sum to one. These are useful checks when accumulating statistics across batches.

For each precision $b$, MC-MoE also measures $\epsilon_{eb}$, the Frobenius norm of the difference from the reference output when *only* expert $e$ is compressed to $b$ bits. With one binary choice $z_{eb}$ per candidate, [Eqs. 3–4](https://arxiv.org/abs/2410.06270) give an objective of the form

$$\min_z\sum_{e,b}z_{eb}\,\phi_e^\alpha a_e^\beta\epsilon_{eb}^\gamma,\qquad \sum_b z_{eb}=1.$$

For $M$ equally sized experts in a block the paper sets $\sum_{e,b}b z_{eb}=M\bar b$ for a target mean $\bar b$. Its choices are one, two and three bits, with at least one two-bit and one three-bit expert. With unequal sizes replace $b$ by the cost of the candidate, including any auxiliary parameters, and impose a total budget.

Here is a small instance with all the weighting already included. A mean of two bits for three experts makes the permitted assignments permutations of $(1,2,3)$.

| Expert | 1 bit | 2 bits | 3 bits |
| --- | ---: | ---: | ---: |
| A | 30 | 4 | 3 |
| B | 12 | 9 | 1 |
| C | 5 | 4 | 3 |

A suffers the largest loss at one bit. Moving A to two saves 26 units. The next bit saves just one. The optimum gives A two bits, B three and C one, for $4+1+5=10$. Giving A three and B two costs $3+9+5=17$. A single ordering of experts tells us too little to choose among these possibilities. We need the *incremental* return from each upgrade.

The integer program can solve this table exactly. Its application to experts makes a modeling assumption. Each candidate retains the same price in the objective regardless of which candidates its neighbors receive. The opening token violates that assumption. Moreover, an error measured at the mixture output already includes the expert’s routing coefficient. Multiplying it by a frequency or affinity factor gives a deliberate additional preference to some experts.

### MoEQuant distinguishes coverage from influence

There are two ways to have too little information about an expert. It may have few visits. It may have many visits that reveal little about the tokens where its vote carries the most weight.

[MoEQuant, §4.2](https://arxiv.org/abs/2505.03804) addresses the first problem by having the model generate its own calibration text. During search it keeps several possible continuations. A sequence is attractive when the model considers it likely and the visits it elicits are reasonably balanced. Taking logs of the paper’s objective turns it into mean negative log probability plus an expert imbalance penalty divided by a temperature. This gives a direct trade between fluent continuations and exposure to underrepresented experts.

A balanced stream is a useful source of observations for fitting. Using the same stream to estimate $\phi_e$ for the intended workload would erase some of the traffic differences the allocator is trying to measure. Collect usage on a representative stream, keep the provenance of extra samples and evaluate on held-out text.

#### Which power of the gate belongs in the loss?

For the second problem, [MoEQuant, Eq. 18](https://arxiv.org/abs/2505.03804) weights each projection’s squared error by its token’s affinity $g_{et}$. In matrix form, using a common divisor $n$ across experts,

$$H_e^{(1)}=\frac{1}{n}\sum_{t\in I_e}g_{et}x_tx_t^\top,\qquad L_e=\operatorname{tr}(E_eH_e^{(1)}E_e^\top).$$

Each $x_t$ here is the input to the particular projection. To reuse a routine that computes a second moment, multiply each column by $\sqrt{g_{et}}$. Multiplying by $g_{et}$ instead silently squares the affinity. Dividing by the visit count instead of $n$ multiplies this expert’s score by $n/|I_e|$. That constant has no effect on an isolated undamped minimization but can completely reorder candidates across experts.

For a single batch, this implementation takes only the visited columns. Pass the number of tokens in the *whole* batch as `n`. If the expert saw no tokens, pass a matrix with zero columns and an empty vector of weights. This batch adds zero to the numerator and still contributes $n$ tokens to the denominator. To combine batches, multiply each returned moment by its batch size, sum, then divide by the total token count.

```python
import numpy as np

def weighted_moment(X, g, n, power=1):
    g = np.asarray(g, dtype=float)
    assert g.shape == (X.shape[1],) and np.all(g >= 0)
    assert n > 0 and X.shape[1] <= n and power in (1, 2)
    Z = X * (g ** (power / 2))[None, :]
    return (Z @ Z.T) / n
```

Both powers of $g$ have a rationale. For a single changed down projection with fixed inputs and gates, the exact contribution to mixture squared error is $g_e^2\|E_eh_e\|^2$. For many changed experts with nonnegative normalized coefficients, convexity gives a different useful statement,

$$\left\|\sum_e g_e\delta_e\right\|^2\leq\sum_e g_e\|\delta_e\|^2.$$

In fact the slack is $\sum_{e<j}g_e g_j\|\delta_e-\delta_j\|^2$, by expansion. Linear affinity gives a separable upper bound at the **expert outputs**. Applied to internal gate and up projections it is a surrogate, since the downstream nonlinearity and down projection change the errors.

Consider two tokens visiting one expert with coefficients $(0.8,0.2)$. Two candidate rows produce scalar errors $(0,3)$ and $(1,0)$. Omitting a common divisor, linear affinity gives losses $1.8$ and $0.8$. Squared affinity gives $0.36$ and $0.64$. The choice reverses. Before comparing two implementations of an ostensibly identical quantizer, check which of these objectives their accumulated moments actually represent.

## Methods

### How much can the checkpoint tell us?

Visit counts, a reconstructed weight matrix and a gradient of next-token loss can all produce a ranking of experts. They answer different questions. A useful way to read a proposed score is to ask which changes to the model or its inputs would leave the score invariant.

#### Curvature of what loss?

[MoPEQ, §3.3 and Algorithm 1](https://arxiv.org/abs/2509.02512) compares usage with a Hessian-trace measure in vision-language mixtures. It estimates a trace by averaging $v^\top K v$ for random probes satisfying $\mathbb E[vv^\top]=I$. The identity behind the estimator is $\mathbb E[v^\top K v]=\operatorname{tr}(K)$. The full Hessian never needs to be formed. Two gradient operations suffice to compute the Hessian-vector product.

There is an instructive shortcut for the particular proxy printed in the algorithm. Flatten a nonzero matrix into $w$ with $p$ entries. Its proxy loss is the *unsquared* Frobenius norm $\ell(w)=\|w\|_2$. Differentiating $w/\|w\|_2$ gives

$$K=\frac{I}{\|w\|_2}-\frac{ww^\top}{\|w\|_2^3},\qquad \operatorname{tr}(K)=\frac{p-1}{\|w\|_2}.$$

For equally shaped matrices, the exact trace of this proxy orders them by inverse norm. Substituting the squared norm would make every one of those traces $2p$. Neither calculation sees the image or text tokens. The distinction matters when interpreting [MoPEQ’s comparisons, §5](https://arxiv.org/abs/2509.02512), which vary the signal and whether experts compete within each layer or across the model. A difference between the allocations can come from changing the set of experts allowed to compete.

#### Two clues left by training

The row of a router associated with an expert determines which hidden states favor it. [Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees, §3.3](https://arxiv.org/abs/2604.06515) starts with the change in length of that row during training,

$$\Lambda_e=\|r_e^{\mathrm{trained}}\|_2-\|r_e^{\mathrm{initial}}\|_2.$$

Here $r_e$ denotes a vector of router weights. The rule gives higher priority to *smaller* changes, motivated by a generalization analysis under the paper’s data and training assumptions. A rotation of a row through a right angle can move many decision boundaries while leaving this statistic at zero. For a checkpoint lacking the initial rows, the authors substitute the final norm. This approximation preserves the order exactly if all initial norms were equal.

The method then promotes some experts with unusually large maximum row variance in the first expert projection. That adjustment addresses a different source of trouble. The router can indicate which expert might matter without saying how much damage a low-bit grid will do to its weights.

[AlphaQ, §§3.2–3.3](https://arxiv.org/abs/2606.04980) looks directly at each weight matrix. It fits a power-law tail to large eigenvalues of $W^\top W$. Write $\alpha$ for the fitted exponent and $\widetilde\alpha$ for a reference median. The proposed price of a $b$-bit matrix is

$$\left(\frac{\widetilde\alpha}{\alpha}\right)^\gamma\operatorname{Var}(W)\,2^{-2b}.$$

For positive $\gamma$, a smaller exponent, hence a heavier tail, raises the price. The model predicts a fourfold reduction in distortion for every additional bit. That is a strong extrapolation at one or two bits, where a change in the available codewords can have very different effects on different matrices. The benefit is that every expert receives an estimate, including those with no observed visits.

Consider a matrix with one very large column and one very small column. Swap those columns, keeping the calibration tokens fixed. The singular values and the variance of the entries are unchanged, so the price stays the same. If the inputs have almost all their energy in the first channel, the swap changes the output dramatically. The price cannot say which columns the router’s tokens will use.

### Buying the largest reduction in task loss

A unit of squared error immediately before the output head might change a prediction. The same numerical error early in the network might be suppressed by every subsequent block. Allowing bits to move freely across layers requires a way to compare the two.

[GEMQ, §4.1](https://arxiv.org/abs/2605.23078) measures the change $\Delta y_{eb}$ in the *aggregated* MoE output when expert $e$ alone is quantized to $b$ bits. Let $v=\nabla_y\ell$ be the gradient of the task loss there. Its diagonal Fisher approximation scores a candidate by

$$C_{eb}=\mathbb E\left[\sum_j v_j^2(\Delta y_{eb,j})^2\right].$$

An error in a channel with a large gradient costs more. Routing weights are already present in $\Delta y$. Using the diagonal also loses information. For $v=(1,1)$ the two errors $(1,1)$ and $(1,-1)$ both cost 2, though their squared projections onto the gradient are 4 and 0.

GEMQ uses a global binary linear program with a safeguard that each layer retains a high-precision expert. The authors then freeze the quantized experts and attention weights and tune the routers on cross-entropy. For successively tighter budgets they refresh the sensitivity estimates using the nearby, already adapted model. These steps matter when interpreting a gain over a per-layer allocation. One comparison can use identical costs with and without the layer quotas. A second can keep the allocation fixed and evaluate before and after router tuning.

#### Keeping the order and changing the winner

Imagine two equal-cost upgrades that remove 2 and 5 units of distortion. If the experts’ importance weights are in the ratio $2:1$, the weighted improvements are 4 and 5. Increase the ratio to $4:1$ and they become 8 and 5. The ranking of importance stayed the same. The purchased upgrade changed.

[NatScale in Beyond Expert Rankings, §§3.2–3.3](https://arxiv.org/abs/2610.20353) calibrates precisely this contrast. It starts from positive gradient-based sensitivity scores $s_i$ and uses weights $s_i^\beta$. To set the exponent it normalizes their squares,

$$q_i(\beta)=\frac{s_i^{2\beta}}{\sum_j s_j^{2\beta}},$$

and targets a chosen symmetric KL divergence from uniform on the positive support. As $\beta$ approaches zero, all active experts compete on nearly equal terms. As it grows, the most sensitive experts can absorb much of the budget.

NatScale also evaluates combinations of precisions for the three projections of an expert by replaying the entire expert on fixed inputs, incorporating a spectral prior alongside the observed discrepancy. To see what this buys, write one hidden feature as $ab$ with $a=\mathrm{SiLU}(G_ex)_j$ and $b=(B_ex)_j$. Suppose quantization changes the two values by $u$ and $v$. The change in the product is $bu+av+uv$. Even its linear part has two terms whose signs matter. Replaying the three projections together captures their interaction and any subsequent amplification by the down projection. It still leaves interactions *between* experts to be checked at the mixture.

#### When the worst expert dominates

[Colla-Q, Eqs. 6–10](https://arxiv.org/abs/2609.18131) gives each expert a score $\rho_e$ based on activation variability. Under a Gaussian entropy approximation it uses a ratio of within-channel variance to total variance. Subtracting each channel’s own mean in the numerator removes variation due to stable differences between channels. The denominator includes those differences. The method seeks to minimize the largest expert cost $\rho_e\|f_e-\widehat f_e\|^2$ in a block.

Suppose the costs for A and B are 10 and 7. One upgrade can take A to 8 or B to 1. An additive objective upgrades B, leaving a total of 11. Minimax upgrades A, leaving a worst cost of 8 and a total of 15. The latter can be attractive when an expert would otherwise be left in very poor condition. It gives no worst-case guarantee on a token, since the expert costs themselves summarize many different tokens.

### Checking whether the allocation signal earns its keep

A routing statistic can be highly reproducible and have little connection to the loss from removing a bit. [Task-Phase-Conditioned Expert Routing, §§3–4](https://arxiv.org/abs/2610.20826) collects separate statistics during prompt processing, reasoning and response. It combines signals including routing concentration and changes in the selected experts across phases to guide layer-level precision for routed feed-forward tensors. At its aggressive allocation tier, random reassignment performed within one standard error of the guided choice. Having to downgrade some tensors imposed a cost that the proposed ordering failed to offset in that experiment.

The random comparison is especially informative. Start with a candidate precision inventory and permute the assignments among equally sized eligible tensors. Keep any per-layer constraints intact. Compare the proposed allocation with several permutations and a uniform alternative of comparable cost. The permutations measure the value of the *assignment*. The uniform model reveals whether the inventory itself is a poor bargain.

#### Why a sum of accurate measurements can mislead

Take two upstream experts whose isolated quantization each changes the same downstream top-$k$ decision. Suppose the joint perturbation also changes it. Charging the full consequence of that replacement to each expert would charge twice for an event that occurs once.

[What to Measure When Allocating Precision in MoE Models, §§3–4](https://arxiv.org/abs/2612.20436) separates the KL distortion $D(S)$ caused by quantizing a set $S$ from $D_{\mathrm{fix}}(S)$ obtained with the original discrete choices fixed. Define the routing residual by subtraction,

$$R(S)=D(S)-D_{\mathrm{fix}}(S).$$

The residual can be negative. An alternative expert can compensate for damage introduced earlier. The paper finds substantial overlap in changed decisions across isolated interventions. Even measuring each individual $D(\{e\})$ exactly can give a poorer additive objective than using only its fixed-selection component.

The proposed initializer projects a score gradient onto a candidate parameter perturbation $\Delta\theta_e$. With a token label sampled from the reference model and $v_e$ the corresponding gradient of log probability, its quadratic approximation to fixed-selection KL is

$$\frac{1}{2}\mathbb E\left[(v_e^\top\Delta\theta_e)^2\right].$$

The first-order term disappears because the expected score of a normalized distribution is zero. The derivative follows the current selection wherever top-$k$ is locally constant. It includes changes to continuous coefficients along that path. A finite jump to a different expert lies outside this derivative. The method solves an additive allocation first, then refines joint choices with natural routing restored. This also gives the allocator a chance to discover the cross terms from the opening example.

### Preserving a route and measuring its value

Up to this point the router has mainly been an instrument for measuring experts. It is itself a consumer of quantized activations, even when every router weight stays in full precision. This creates a constraint on transformations of the shared input.

#### One rescaling must serve every consumer

Suppose channel $j$ has very large activations on the tokens sent to A and modest ones on the tokens sent to B. We would like to divide that channel by a positive scale and multiply the corresponding weight columns by the same scale. With a diagonal matrix $S$ the identity is

$$x'=S^{-1}x,\qquad (WS)x'=Wx.$$

If $x'$ comes from a single normalization layer, A and B receive the same transformed coordinates. The router reads them too. In the opening example, changing only the coefficients on A and B moved the answer even before C entered the mixture. Leaving the router matrix uncompensated can create just such a change *before quantization*.

[EAQuant, §§2.2–2.4](https://arxiv.org/abs/2506.13329) estimates how much smoothing each channel needs from activation and weight maxima. It aggregates requests across experts, takes the router’s requirement into account with a channelwise maximum and folds the inverse scale into RMSNorm gains. The direct consumers, including the router, receive the compensating column transformation. A large request from one expert can now expand the weight range for another. Equality before rounding gives a useful implementation test and leaves a real tradeoff after rounding.

EAQuant additionally fits router quantization parameters using logit squared error and a KL term concentrated on the selected experts and a neighborhood just below the cutoff. It supplements calibration for underused experts. These steps address distinct errors. More visits improve the fit of an expert that the router selects. The router objective affects which expert gets the chance to answer.

#### A stable decision can still have the wrong coefficients

Sort the original scores from largest to smallest. If the gap $m=r_{(k)}-r_{(k+1)}$ exceeds $2\|\Delta r\|_\infty$, no outsider can overtake a selected expert. In the worst case the selected score falls by $\|\Delta r\|_\infty$ and its competitor rises by the same amount. The strict inequality avoids ties. Nothing in this argument fixes the relative weights within the selected set.

[VSRAQ, §§3.3–3.4](https://arxiv.org/abs/2606.05688) makes the distinction explicit in its reconstruction loss. One part matches the selected logits and includes a sigmoid-score term for routers sensitive to that transformation. Another penalizes reordered neighboring logits and matches the reference score gaps across the cutoff. Matching gaps directly distinguishes a small score error near a decision boundary from a common shift of all scores, which changes neither the selected set nor a softmax.

Even a perfect warning of an imminent flip leaves a question. Will this substitution help? A selected expert with a severely distorted output can be worse than its replacement. A useful measurement replays the model with independently chosen computation and routes.

| Computation | Original indices and weights | Quantized run’s indices and weights |
| --- | --- | --- |
| Original | $L_{00}$ | $L_{01}$ |
| Quantized | $L_{10}$ | $L_{11}$ |

Use the same teacher-forced tokens in all four passes and record a loss such as mean negative log probability. The amount recovered by replaying original routing is $L_{11}-L_{10}$. Transplanting the altered route into otherwise original computation costs $L_{01}-L_{00}$. The difference of these contrasts measures interaction. Here replay pins both indices and weights. The fixed-selection experiment in the previous section recomputes the coefficients.

[Detecting a Route Flip Is Easier Than Knowing Whether to Fix It, §§3–5](https://arxiv.org/abs/2608.11212) uses this design with a protected router and simulated four-bit key/value states. In its OLMoE experiment a small router margin helped identify a changed selection. The tested local statistics had little ability to predict the sign of its effect on loss. A policy that repairs only selected flips must itself be run. The loss changes from pinning all routes together do not price those individual interventions independently.

[What to Protect When You Quantize a Mixture of Experts, §4](https://arxiv.org/abs/2612.13752) applies replay after expert weight quantization. Its four-bit example reports recovery of 16.6% of the damage, amounting to 0.026 perplexity on a base of 3.48. Reporting both quantities matters. A large fraction of a small degradation may justify very little extra precision. At more severe compression the study also finds cases where restoring reference routing increases loss.

### When no real tokens reach an expert

A router gives more than a count of missing observations. It gives a geometric description of which inputs would reach an expert. [No Expert Left Behind, Eqs. 4–11 and Algorithm 1](https://arxiv.org/abs/2612.29854) uses that description in FEED to supplement the real inputs available to an underrepresented expert.

Let the router have bias-free scores $r_i^\top x$ and let $p_i$ denote a full softmax probability. Differentiating gives

$$\nabla_x\log p_i=r_i-\sum_j p_jr_j=\sum_j p_j(r_i-r_j).$$

The difference $d_{ij}=r_i-r_j$ points across the decision boundary between $i$ and $j$. At $x=d_{ij}$ the score advantage of $i$ over $j$ is $\|d_{ij}\|^2$. That statement says nothing about a third expert. For instance, with rows $(1,0),(0,0),(2,1)$ the first difference $(1,0)$ gives scores $(1,0,2)$. It favors the first expert over the second and sends a top-one token to the third.

FEED passes these directions through the layer’s RMS normalization and learned gain. Dividing a vector by a positive scalar preserves the order of bias-free linear scores. The channelwise gain can change the order. FEED therefore runs the router and assigns each synthetic observation to the experts actually selected. It supplements expert sets with insufficient real visits.

This intervention can add new directions to an otherwise singular second moment. Its evidence is narrower than a visit from real text. The router checks a set of inequalities. It does not check the distribution of the hidden products $\mathrm{SiLU}(G_ex)\odot B_ex$ inside the selected expert. For a down projection, propagate the synthetic vector through those operations before fitting the matrix.

### Sharing accuracy across experts

A bit allocator that buys a complete higher-precision expert pays for every entry of its matrices. When most of the error lies in a few directions, a small correction can be a better purchase. The choice then becomes which directions to preserve and who should share them.

#### Private and shared low-rank corrections

[MiLo, §3.2](https://arxiv.org/abs/2504.02658) approximates a matrix by $U+AB$, where $U$ decodes from a low-bit representation and $AB$ has small rank. With the factors fixed, the quantizer fits $W-AB$. With $U$ fixed, a truncated singular value decomposition of $W-U$ gives the best rank-limited correction in Frobenius norm. Alternating the steps lets the low-bit grid adapt to the correction. MiLo also varies the rank across matrices.

The choice of norm can change which direction is worth keeping. Take a residual with diagonal entries $(3,2)$ and zero off-diagonals. Its best rank-one Frobenius correction removes the 3. If the routed inputs have second moment $\operatorname{diag}(0.01,1)$, the remaining mean squared output error is 4. Removing the 2 instead leaves just $9\times0.01=0.09$. The weight-only fit has the advantage that it can be computed for an unvisited expert. Reliable activation statistics would change the decision.

[TileQ, §3.1](https://arxiv.org/abs/2605.09281) allows experts to share the two sides of a low-rank term separately. Arrange them in a grid. The expert at position $(p,q)$ has a private low-bit matrix plus a term $A_p\Sigma B_q$. Neighbors along one axis share output directions. Neighbors along the other share input directions. Clustering by similarity of the two sets of factors helps decide the arrangement.

With sixteen $128\times128$ matrices and rank four, private left and right factors contain $16\times4\times256=16{,}384$ entries. A four-by-four arrangement needs $8\times128\times4=4{,}096$ entries for those factors. This count excludes the middle factor, assignments and low-bit matrices. Sharing is most restrictive for an expert whose useful correction points outside the subspace its neighbors need.

#### A budget for each spectral component

[BitsMoE, §§3.2–3.3](https://arxiv.org/abs/2606.00079) stacks corresponding expert matrices vertically and takes an SVD. The right singular vectors $\phi_j$ give a common input basis. Each expert has its own response $W_e\phi_j=\alpha_{ej}p_{ej}$, with $p_{ej}$ a unit vector for nonzero responses. Thus

$$W_e=\sum_j\alpha_{ej}p_{ej}\phi_j^\top.$$

If only $p_{ej}$ changes by $\epsilon$, the error on input $x$ has squared norm $\alpha_{ej}^2\|\epsilon\|^2(\phi_j^\top x)^2$. Averaging with affinity weights gives three factors,

$$\alpha_{ej}^2\ \bigl(\phi_j^\top H_e^{(1)}\phi_j\bigr)\ \|\epsilon\|^2.$$

The first measures the expert’s response strength. The second measures how much its tokens excite that input direction. The third measures the actual damage to the response direction at a candidate precision. An expert can now receive high precision along one direction and low precision along another.

The paper models the cost of quantizing the responses with the stored basis held fixed and uses a diagonal approximation across components. Orthogonality of $\phi_i$ and $\phi_j$ alone would not justify dropping the interaction. The cross term involves $\phi_i^\top H_e^{(1)}\phi_j$, which need not vanish. Moreover, rounding the common basis can affect several experts on the same token. Their answers still have to be added together.

### What does a zero-bit expert do?

There are three distinct operations that can sound like dropping an expert. One can remove it from the router’s choices, delete some of its internal features, or omit its vote for a particular token. They produce different functions.

[ProQuant, §§3.2–3.3](https://arxiv.org/abs/2610.30779) lets the allocator choose among zero, two and three bits, subject to a cap on pruning. A positive-bit candidate is scored by a routing-weighted output discrepancy averaged over visits. Removing an entire expert lets another take its place. In the opening example, deleting B while retaining the original scores makes the pair A and C. Their renormalized weights are $3/3.9$ and $0.9/3.9$. With quantized answers the result is about $4.46$. Merely zeroing B’s answer with coefficients fixed would give $3$.

ProQuant subsequently tunes RMSNorm gains against the reference output distribution. It compensates the router columns inversely, keeping that router’s scores unchanged for the same incoming state while allowing the expert inputs to change. This is a different use of the rescaling identity from EAQuant. Here the changed input to the experts is intentional. Later layers can still receive changed states.

[DartMoQP, §3.1](https://arxiv.org/abs/2612.18252) can remove a group of neurons within an expert, called a micro-expert. Its zero-bit candidate has one possible reconstruction, zero. The method can measure its loss with the same functional used for positive bit widths, or extrapolate a quadratic fit to log loss at one through four bits. A good fit at those four points does not guarantee a good extrapolation to deletion. Direct measurement provides a check.

For integer costs, the underlying allocation has a simple dynamic program. If $F_i(B)$ is the smallest additive loss for the first $i$ units under budget $B$, a candidate $b$ costing $c_{ib}$ gives

$$F_i(B)=\min_{b\,:\,c_{ib}\leq B}\left[L_i(b)+F_{i-1}(B-c_{ib})\right],\qquad F_0(B)=0.$$

The recurrence is exact for independent candidate costs. It cannot decide how much two deleted groups would have compensated for one another.

Finally, [MC-MoE, §3.3](https://arxiv.org/abs/2410.06270) protects tokens identified as important by attention before omitting weak expert contributions. [MC#, §III and Figure 8](https://arxiv.org/abs/2510.10962) extends the approach to multimodal mixtures. Alongside a static allocation using frequency, routing weight and reconstruction error, it learns a token-dependent mask over ranked experts. A relaxed categorical choice during fitting lets the retained count vary with the token. An expert omitted for this token can still be available at full assigned precision for the next.

To measure what the bit allocation achieved, evaluate it once with the original selection rule and every selected contribution present. Then apply the mask to the same quantized experts. The difference prices the changed use of those experts. The distinction is already visible in the opening arithmetic. Changing one answer, changing its vote and changing who gets to answer are three different interventions on the same sum.

## Negative results

### A better optimum can select a worse model

Suppose an expert can receive one, two or three bits per weight. Now let the solver also choose zero or four bits, keeping the same average budget. Every assignment it could make yesterday remains feasible today. If the objective is unchanged and minimized exactly, its best value can only improve or stay the same. Which performance measure inherits that guarantee?

[GEMQ, ICML 2026, Tables 17 and 18](https://proceedings.mlr.press/v306/deng26t.html) report the following results on Mixtral-8×7B with four-bit attention and an average expert budget of 1.5 bits. The objective estimates damage from quantizing the experts. The next two columns report perplexity. The final column averages seven zero-shot tasks.

| Allowed expert bits | Objective | C4 | WikiText-2 | Task mean |
| --- | ---: | ---: | ---: | ---: |
| 1, 2, 3 | 0.0353 | 19.42 | 8.81 | 49.80% |
| 0, 1, 2, 3 | 0.0314 | 17.34 | 9.41 | 49.28% |
| 1, 2, 3, 4 | 0.0347 | 17.86 | 9.10 | 49.48% |
| 0, 1, 2, 3, 4 | 0.0308 | 16.85 | 9.65 | 49.35% |

The widest menu reduces the objective by about 13%. If you validate only on C4, you would choose it. If you validate on WikiText-2 or the task mean, you would keep the original menu. All three expansions also lose on those two measures at 2.5 bits, though the gaps there are small. These six comparisons share a model and two baselines.

**What if we remove choices?** In a separate comparison with the original menu, requiring at least one three-bit and one two-bit expert in every layer raises the 1.5-bit task mean from 49.80% to 53.42%. At 2.5 bits the corresponding scores are 65.22% and 65.17%. A constraint that matters when precision is scarce may do little once useful assignments already satisfy it.

**The missing experiment.** Cross the original and expanded menus with the same per-layer minimum in both. Fix the router training budget and record the fraction of tokens whose selected experts all receive one bit or less. If the constraint rescues those tokens while leaving other routes unchanged, we have a reason to investigate coverage. The two published tables leave that interaction open.

The [numerical examples](examples/experts.py) reproduce the synthetic calculations and check the identities on small matrices.
