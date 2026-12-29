# Weight-only quantization

Suppose a neuron has two weights, $0.44$ and $0.42$. Each must become either zero or one. Both are closer to zero than to one. Would you round both down?

Here are two inputs the neuron receives. The last two columns show what happens under two of the four possible rounding decisions.

| Input | Original output | Both down | First up, second down |
| --- | ---: | ---: | ---: |
| $(1,1.4)$ | 1.028 | 0 | 1 |
| $(1,0.2)$ | 0.524 | 0 | 1 |
| Mean squared error | | 0.66568 | 0.11368 |

Rounding the first weight up makes that weight less accurate. It also cuts the mean squared output error by 83%. For both inputs, each weight contributes a positive term to the output. Rounding both down loses both terms. Rounding the first weight up lets its excess compensate for some of what the second weight lost.

That trade is at the heart of weight-only post-training quantization. We have a trained model, a limited choice of numbers for its weights and some idea of which inputs the model will encounter. The activations remain in their usual precision. The problem is to choose the stored weights so the computations we care about change as little as possible.

## Core

### What exactly is being rounded?

A transformer projection with $d$ input channels and $m$ output channels applies a matrix $W\in\mathbb{R}^{m\times d}$ to each token vector. Each row contains the weights of one output. A weight-only quantizer stores a compact description of that matrix. Call the matrix it reconstructs $U$. We can reason about $U$ even if an implementation never materializes all of it.

For example, a group of weights might share a positive step $s$ and an integer zero point $z$. The code $c$ takes one of $2^b$ unsigned integer values. Decoding and a common nearest encoder are

$$u=s(c-z),\qquad c=\operatorname{clip}\left(\operatorname{round}(w/s)+z,\,0,\,2^b-1\right).$$

Agree in advance on what happens at a tie. In the code below, NumPy rounds a half integer to the nearest even integer before adding $z$. Moving the addition inside the rounding operator can change ties when $z$ is odd.

A convenient symmetric three-bit baseline uses the seven centered integers $-3,\ldots,3$, leaving one bit pattern unused. Divide the largest absolute weight in each group by three to get its step. For the group $(0.24,1.50)$ the step is $0.50$. Round-to-nearest, usually abbreviated RTN, reconstructs $(0,1.50)$. Giving each weight its own step could make the error disappear. It would also require storing two steps for two weights.

The following reference takes groups along the input dimension, independently for every output row. It returns the decoded matrix so that its error can be measured immediately.

```python
import numpy as np

def symmetric_rtn(W, bits, group):
    W = np.asarray(W, dtype=np.float64)
    m, d = W.shape
    assert 2 <= bits <= 16 and group > 0 and d % group == 0
    blocks = W.reshape(m, d // group, group)
    limit = (1 << (bits - 1)) - 1
    peak = np.abs(blocks).max(axis=-1, keepdims=True)
    scale = np.where(peak == 0, 1.0, peak / limit)
    codes = np.rint(blocks / scale).clip(-limit, limit)
    return (scale * codes).reshape(m, d)
```

The group size is part of the approximation. A single large entry sets the spacing for every member. A three-bit representation with one 16-bit scale per 128 weights costs 3.125 bits per weight before padding. At groups of 32 it costs 3.5. That is a real change in the budget, even when both experiments are called three-bit.

The other choice is how to judge the error. Take $n$ input vectors as columns of $X\in\mathbb{R}^{d\times n}$. If an unchanged bias is added to both outputs, it cancels. Let $E=W-U$. Then

$$D(U)=\frac{1}{n}\|WX-UX\|_F^2=\operatorname{tr}(EHE^\top),\qquad H=\frac{XX^\top}{n}.$$

The trace adds the errors of the output rows. For one row $w$ and its reconstruction $u$ the loss is $(w-u)H(w-u)^\top$. The matrix $H$ is the uncentered second moment of the inputs. Some papers call it the Hessian. For this particular quadratic the Hessian with respect to a row is $2H$. No loss approximation was necessary to obtain the identity.

For our two tokens, the diagonal entries of $H$ are both one. The cross term is $0.8$. If the two weight errors are $e_1$ and $e_2$, the loss becomes

$$D=e_1^2+e_2^2+1.6e_1e_2.$$

That last term rewards errors with opposite signs. The complete search is small enough to inspect.

| Decoded row | Squared weight error | Squared output error per token |
| --- | ---: | ---: |
| $(0,0)$ | 0.37000 | 0.66568 |
| $(1,0)$ | 0.49000 | 0.11368 |
| $(0,1)$ | 0.53000 | 0.12168 |
| $(1,1)$ | 0.65000 | 1.16968 |

For diagonal $H$ and fixed independent grids, RTN minimizes the output loss. Each coordinate contributes its squared error times a nonnegative constant. If $H$ has off-diagonal entries, one weight’s best code can depend on the codes chosen for its neighbors. The first four papers approach this dependence in different ways.

![Figure 1.1. Each curve passes through the closest legal row in its own metric. On the right, errors with opposite signs can cancel at the output.](figures/01-contours.svg)

### AdaRound learns which way to round

In [AdaRound](https://arxiv.org/abs/2004.10568v2), Nagel and colleagues ask how much freedom remains after the levels of a quantizer have already been fixed. A weight that lies between two levels has a lower and an upper neighbor. With $d$ such weights in a row there are $2^d$ ways to round. The numbers above show why optimizing the choices together can pay.

For clarity, use a zero-centered grid and assume the two neighbors lie in range. Write the candidate value as

$$u_i=s\left(\lfloor w_i/s\rfloor+b_i\right),\qquad b_i\in\{0,1\}.$$

Substituting this into the reconstruction loss gives a quadratic function of binary variables. The cross terms encode precisely the choices that interact. Even if each pair is easy to reason about, there are many overlapping pairs. A decision that cancels the error of one neighbor may reinforce another.

AdaRound replaces each binary choice temporarily with a continuous number $h(v_i)$ between zero and one. Its [rectified sigmoid, Eq. 23](https://arxiv.org/pdf/2004.10568v2#page=4), stretches a sigmoid slightly beyond the unit interval before clipping it. The stretch makes exact zeros and ones reachable at finite values of $v_i$.

$$h(v)=\operatorname{clip}\left(1.2\,\sigma(v)-0.1,0,1\right).$$

Initialize $h(v_i)$ to the fractional part of $w_i/s$ for an in-range weight. The initial softened layer can then reproduce that weight exactly. This convenience creates a trap. Leave the objective at reconstruction alone and the optimizer may simply retain all those fractional values. No binary decisions have been made.

A second term favors endpoints. In the paper’s formulation, a penalty of the following form is summed over entries, with an exponent that changes during fitting.

$$R_\beta(h)=1-|2h-1|^\beta.$$

The endpoints have zero penalty. The middle has penalty one. With a large exponent, much of the interior is nearly flat, giving reconstruction room to influence the initial movement. As the exponent decreases, more interior values feel a pull toward the nearer endpoint. After fitting, the procedure commits to a side of each interval.

The practical measurement is the loss **after** that commitment. In our example, $h=(0.44,0.42)$ achieves zero reconstruction error on the unit grid while it remains continuous. Thresholding both components at one half gives the worst of the three plausible choices. A useful implementation records the loss with hard decisions alongside the relaxed objective throughout fitting.

AdaRound also addresses an important detail in a network. When earlier layers have already been quantized, the next layer receives a new input $Z$. Its original target was produced on $X$. Matching $UZ$ to $WX$ lets the current layer repair some inherited error. Chapter 4 examines how that changes the objective. For the rest of this chapter we normally hold the input fixed so that differences come from the weight solver.

### Optimal Brain Quantization and the cost of one decision

There is a second way to make a large discrete problem manageable. Commit one weight to a code, and ask how well the remaining weights could compensate if they were temporarily allowed to take any real values.

[Optimal Brain Compression](https://arxiv.org/abs/2208.11580v2) develops this approach in its Optimal Brain Quantizer, or OBQ. The continuous problem has an exact answer. That answer supplies both an update to the other weights and a price for committing this one.

Consider the first step in our row. Force $0.44$ to zero. If $v$ is the new value of the second weight, the residual on each token is

$$0.44x_1+(0.42-v)x_2.$$

The first channel and the second channel have cross moment $0.8$. The second channel has mean square one. Least squares therefore adds $0.44\cdot0.8=0.352$ to the second weight, giving $v=0.772$. The loss at this point is $0.44^2(1-0.8^2)=0.069696$. It is smaller than the best final discrete loss because the second weight is still free.

#### The general update

Let $F$ index the free coordinates of a row. At this step their current values $v_F$ already minimize the continuous loss conditional on past commitments. Work with column vectors for the update and let $K$ denote $H$ or a damped version of it. Define $A=(K_{FF})^{-1}$, assuming the block is positive definite. Write $p_j$ for the unit vector at the position being committed, and let $a$ be its chosen decoded value.

Because the free variables are at a conditional minimum, the linear term in a perturbation $\delta$ vanishes. The additional loss is the solution of

$$\min_{\delta}\ \delta^\top K_{FF}\delta\qquad\text{subject to}\qquad p_j^\top\delta=a-v_j.$$

At the optimum $K_{FF}\delta$ must be parallel to $p_j$. Otherwise we could move an unconstrained coordinate downhill. Multiplying by $A$ gives the direction, and the constraint fixes its length.

$$\delta=\frac{a-v_j}{A_{jj}}A_{:,j},\qquad \Delta D=\frac{(a-v_j)^2}{A_{jj}}.$$

The denominator explains why the size of the rounding error alone is a poor measure of damage. A large $A_{jj}$ means that little energy remains unexplained. The channel may be weak to begin with, or the other free features may predict it well. For an undamped second moment, $1/A_{jj}$ is the mean squared residual after the best linear prediction of that channel from the other free channels, with no intercept.

For fixed $j$, a nearest level minimizes this immediate increase. OBQ compares the increases across coordinates. In the example, committing the smaller weight first costs $0.42^2(1-0.8^2)=0.063504$. The remaining weight moves to $0.776$ and rounds to one. We obtain the better pair $(1,0)$.

It helps to distinguish two facts. The conditional least-squares update is optimal once a commitment has been made. The decision to make the cheapest next commitment is greedy. The derivation has put no price on how awkward the remaining real values will be to round later.

#### What happens to the inverse?

After withdrawing the committed coordinate $j$, denote the remaining indices by $R$. The new inverse is

$$(K_{RR})^{-1}=A_{RR}-\frac{A_{Rj}A_{jR}}{A_{jj}}.$$

Taking the trailing submatrix of the old inverse alone would allow the compensation calculation to keep using a weight that is already fixed. In our example the diagonal of the original inverse is $1/(1-0.8^2)$. Once one coordinate is fixed, the remaining inverse must be exactly one. The subtraction makes that happen.

### GPTQ reuses one sequence of least-squares problems

Rows of the same projection see the same $X$ and share the same initial $H$. They do not usually agree on the cheapest weight to commit. After a few independent OBQ decisions one row might have fixed columns 7 and 12 while another has fixed 8 and 15. Their remaining inverse problems are different.

[GPTQ](https://arxiv.org/abs/2210.17323v2) uses a common order for all rows. The immediate price of that decision is visible even in two dimensions. Starting with column one gives $(0,1)$ at cost $0.12168$. Starting with column two gives $(1,0)$ at cost $0.11368$. A shared order gives up the chance to choose separately for every row. In return the entire matrix can share one sequence of conditional inverse factors.

#### One triangular factor contains every update

Put the columns in the chosen order. Compute an upper triangular factor $T$ with positive diagonal such that $K^{-1}=T^\top T$. At the first step $A_{11}=T_{11}^2$ and $A_{1,:}=T_{11}T_{1,:}$. Substitute these identities into the inverse update. The outer product being removed is exactly the contribution of the first row of $T$. The inverse for the remaining free set is therefore $T_{RR}^\top T_{RR}$. The same reasoning applies recursively.

In a matrix implementation, $V$ is a working copy of the weights. At step $j$ the decoder picks a value for every output row in column $j$. The vector of signed normalized errors and the remaining update are

$$r=\frac{V_{:,j}-U_{:,j}}{T_{jj}},\qquad V_{:,j:}\ \leftarrow\ V_{:,j:}-r\,T_{j,j:}.$$

Here $r$ is a column and the last product is an outer product. Its first column sets $V_{:,j}$ to exactly the chosen values. Each row of $T$ supplies a coefficient for every remaining input channel. The squared length of $r$ is the increment in the total damped loss across all output rows.

```python
def gptq_reference(W, K, decode):
    V = np.array(W, dtype=np.float64, copy=True)
    U = np.empty_like(V)
    A = np.linalg.solve(K, np.eye(K.shape[0]))
    T = np.linalg.cholesky((A + A.T) / 2).T
    loss = 0.0
    for j in range(V.shape[1]):
        U[:, j] = decode(j, V[:, j])
        r = (V[:, j] - U[:, j]) / T[j, j]
        V[:, j:] -= r[:, None] * T[j, j:]
        loss += r @ r
    return U, loss
```

This reference favors clarity over efficiency. It expects $K$ to be positive definite and all grid metadata to be supplied by `decode`. On a small matrix, compare the returned loss with `np.sum(((W-U) @ K) * (W-U))`. Disagreement usually points to an orientation error in the triangular factor, a sign error in the update or an accidental comparison with an undamped objective.

The [reference GPTQ implementation](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L75-L146) batches the updates. Within a block it immediately updates every column that will be rounded next. Updates to all later blocks can wait. At the block boundary, stack the vectors $r$ and multiply by the corresponding rectangle of $T$. For a fixed order and fixed grids, this gives the same algorithm in exact arithmetic.

There is a subtle qualification. If a new group scale is estimated from a matrix that has received only some of the postponed updates, the next grid can depend on the block size. Keep the **quantization group**, which shares a scale, separate in your code from the **solver block**, which groups arithmetic. Compare block sizes with precomputed grids before debugging a version that estimates scales on the fly.

#### Fitting the moment matrix

For token-major states with shape $[B,L,d]$, select valid token positions, flatten them into rows $R$, and accumulate $R^\top R$ and the number of selected rows. Divide the sum once at the end. Averaging the means of unequal batches would give a short final batch as much influence as a full one. Padding can contribute nonzero hidden states even if other tokens cannot attend to it.

The original [GPTQ input hook](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L32-L58) uses a different global normalization. A positive scalar multiple of $H$ leaves the feedback ratios unchanged when the damping is scaled with it. Changing the relative weight of documents, tokens or positions changes the geometry itself.

If the sample excites fewer than $d$ independent directions, $H$ is singular. Even a formally invertible matrix can give very unstable feedback coefficients. A common choice is

$$K=H+\lambda I,\qquad \lambda=\alpha\,\operatorname{tr}(H)/d.$$

The reference implementation defaults to $\alpha=0.01$ after handling dead channels. This is a regularized model of the error. Its objective adds $\lambda\|W-U\|_F^2$ to the observed loss, limiting how far weights can move along poorly measured directions. If every activation is zero, this rule alone gives zero damping. Check the input capture before attempting an inverse.

#### Reading a result from the paper

[GPTQ, Table 3](https://arxiv.org/pdf/2210.17323v2#page=7) reports the following WikiText-2 perplexities for OPT-175B. Smaller values indicate better next-token prediction under that evaluation.

| Weight precision | Independent rounding | GPTQ |
| --- | ---: | ---: |
| 16-bit reference | 8.34 | 8.34 |
| 4 bits | 10.54 | 8.37 |
| 3 bits | about 7,300 | 8.68 |

At four bits a difference of 2.17 perplexity points separates the two fitting procedures. At three bits the independently rounded model in this comparison has largely lost the ability to predict the text. These numbers concern a particular model, grouping convention and evaluation protocol. They establish why the fitting procedure matters. Transferring a number from this table to a new checkpoint requires reproducing those conditions.

### AWQ changes the units in which weights are rounded

The previous algorithms ask which code to assign on a given grid. [AWQ](https://arxiv.org/abs/2306.00978v6) starts with a different observation. A large error on a seldom-used input can have little effect. A much smaller error on a consistently large input can dominate the layer. Can the important channel be given finer effective resolution while all weights keep the same nominal bit width?

For any positive diagonal $D$,

$$WX=(WD)(D^{-1}X).$$

Quantize $WD$ instead of $W$, and compensate by applying $D^{-1}$ to the inputs. If $Q$ denotes encoding followed by decoding, the effective reconstructed matrix in the old coordinates is $Q(WD)D^{-1}$. Increasing $D_{jj}$ divides a rounding error in the transformed column by a larger number when we return to the original units.

The catch is that the transformed column may set the scale of its entire group. Return to $w=(0.24,1.50)$ with seven signed levels. Suppose the first channel has mean square 100, the second has mean square one, and their cross moment is zero. Multiply the first column by $a$ before fitting the group step.

| $a$ | Step after scaling | Decoded row in original units | Output loss |
| ---: | ---: | --- | ---: |
| 1 | 0.50 | $(0,1.50)$ | 5.7600 |
| 2 | 0.50 | $(0.25,1.50)$ | 0.0100 |
| 8 | 0.64 | $(0.24,1.28)$ | 0.0484 |

At $a=2$ the second entry still determines the step. The first entry gets twice the resolution without hurting its neighbor. At $a=8$ the first entry sets the range. It reconstructs exactly, but the second entry has to live with a coarser step. That is why a channel-importance ranking alone cannot specify the best scale.

AWQ uses activation magnitudes to suggest candidate transformations. In the [released scale search](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L97-L148), the statistic is the mean absolute activation per channel. A grid of exponents gives candidate multipliers proportional to powers of that statistic. The code simulates quantization and compares module outputs with the original outputs. A separate [clipping search](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py#L30-L55) scores each group’s contribution to an output. It accounts for cancellation within a group while omitting cancellation between groups.

The diagonal identity also imposes a graph constraint. A normalization layer feeding query, key and value projections produces just one tensor. If you divide its output channels by $D$ to absorb the inverse transform, every consumer needs the matching column scaling. Verify equality with quantization disabled first. A discrepancy at this stage measures a change to the model itself.

In [AWQ, Figure 2](https://arxiv.org/pdf/2306.00978v6#page=3), a three-bit, group-128 OPT-6.7B example goes from perplexity 43.2 to 13.0 when a small activation-selected subset stays at high precision. The illustrated scaling alternative also reaches 13.0. Keeping a subset precise is an informative diagnostic even when the final representation must have uniform width. It measures what is at stake in choosing which channels to protect.

## Methods

### Changing the representation before choosing codes

Consider a group of weights with one very large entry. That description alone tells us almost nothing about the right treatment. The large entry may express a response that the layer could produce equally well using several smaller weights. It may be indispensable, but only for one output row. Or it may belong to an input channel that matters to almost every row. These possibilities lead to different algorithms.

#### Reduce a peak without changing the observed response

Suppose that on every calibration token $x_1=x_2$. The rows $(4,0)$ and $(2,2)$ then give identical outputs. If both entries share a step with a hundred other small weights, replacing the first row by the second can halve the group’s required range. We have changed the original weights before we have quantized anything.

[MagR](https://arxiv.org/abs/2406.00800v2) formalizes this freedom by penalizing large magnitudes while asking the altered row to preserve the original response. A simple form of the trade is

$$\min_v\ (w-v)H(w-v)^\top+\gamma\|v\|_\infty.$$

The first term measures how much the row’s computation changes. The second charges for its largest absolute entry. In our example the movement $(-2,2)$ lies in a direction with zero measured cost. Adding an ordinary squared weight penalty to the first term would make that movement costly even when the two input channels were identical.

[Q2N](https://arxiv.org/abs/2506.11044v3) approaches this freedom through the subspace of weakly excited directions. If the rows of $P$ are orthonormal and span a subspace of input directions with negligible activation, a perturbation $v-w=aP$ has output energy $aPHP^\top a^\top$. The small eigenvalues of $H$ tell us how much movement this subspace can tolerate. Q2N estimates an approximate null space because exact zeros may be rare or numerically ambiguous.

There is a useful adversarial check on both arguments. Give the two proposed rows the input $(1,-1)$. The original response is four and the balanced response is zero. The calibration sample gave us no way to identify the difference. When two features are almost indistinguishable in the sample, a small observed loss can coexist with considerable uncertainty about which feature the model really needs. Check the altered layer before rounding on a second sample. This separates damage caused by the preliminary change from damage caused by the grid.

#### Change the basis while preserving the full layer

An orthogonal change of coordinates preserves much more than the outputs seen during calibration. For orthogonal matrices $P$ and $R$ of sizes $m$ and $d$ respectively, one has

$$WX=P^\top(PWR^\top)(RX).$$

If we quantize the middle matrix, its input moment is $RHR^\top$. The eigenvalues of $H$ remain the same. What changes is the alignment of its eigenvectors with the coordinate axes along which rounding acts.

Take a row $(4,0,0,0)$. Multiplication by a normalized four-dimensional Hadamard matrix whose first row is positive gives $(2,2,2,2)$. Unlike the previous balancing trick, this operation has a matching input transform that preserves the response to *every* input. The peak has fallen, but a second row proportional to $(1,1,1,1)$ would become more concentrated. A single input transformation must accommodate all rows.

[QuIP](https://arxiv.org/abs/2307.13304) uses randomized orthogonal transformations to reduce this kind of concentration in both the weights and the directions of curvature. The paper calls the desired condition *incoherence*. Roughly, no individual coordinate should carry a disproportionate share of a weight matrix or a sensitive direction. The subsequent rounding step uses feedback derived from a triangular factorization. The preprocessing changes the instance of the rounding problem on which that feedback operates.

[QuIP#](https://arxiv.org/abs/2402.04396v2) combines randomized Hadamard transformations with structured eight-dimensional codewords derived from the $E_8$ lattice. For a fixed number of bits, a vector codebook can arrange reconstruction points differently from the Cartesian product of independent scalar levels. After mixing spreads the signal across coordinates, that arrangement can better fit the distribution of small vectors. An experiment that changes the rotation, codebook and subsequent fine-tuning together cannot tell us how much came from the rotation. Chapters 6 and 7 separate those questions.

A diagonal rescaling is much easier to choose when the activations are unavailable. [SINQ](https://arxiv.org/abs/2509.22944v4) estimates scales along both weight axes by alternating row and column normalization in the style of Sinkhorn–Knopp balancing. If one column contains unusually large entries across many rows, a row scale alone may leave nearly every row spending its available range on that column. A second axis can absorb much of that systematic variation. Weight statistics alone still cannot distinguish two tasks that feed very different distributions through the same matrix.

#### Isolate a few values or change the entire alphabet?

Consider a group with a single weight that sets the range and a second, smaller weight on a highly sensitive input. Removing the largest weight may improve every remaining code in the group. Removing the smaller weight may avoid a large output error at that location alone. Ranking by magnitude and ranking by the cost of rounding can produce different exception sets.

[OWQ](https://arxiv.org/abs/2306.02272v4) protects entire input columns. This is attractive when many output rows depend on a common difficult feature. [SpQR](https://arxiv.org/abs/2306.03078v1) isolates particular weights instead and compresses the group parameters as well. The latter matters at small group sizes. With a three-bit code, a 16-bit scale and a 16-bit offset per 16 entries, the two parameters alone add two bits per weight. Spending more on the group parameters than an alternative spends on its exceptions can reverse an apparent advantage.

[SqueezeLLM](https://arxiv.org/abs/2306.07629v4) changes the levels used by the ordinary entries. Suppose we have a codebook of scalar centroids $a_k$ and nonnegative sensitivities $h_i$. Given assignments $c_i$, minimizing $\sum_i h_i(w_i-a_{c_i})^2$ gives the update

$$a_k=\frac{\sum_{i:c_i=k}h_i w_i}{\sum_{i:c_i=k}h_i}.$$

For a centroid representing $0.1$ and $0.3$, equal importance gives $0.2$. Weights of one and nine move it to $0.28$. A centroid with zero total assigned importance needs a separate policy, such as retaining the previous centroid or reseeding it in a high-error region. The weighted update is exact for its diagonal objective. Our opening example shows what it can miss when errors in several coordinates interact. SqueezeLLM combines this nonuniform representation with a sparse component for hard cases.

The common experimental mistake is to remove an outlier and leave the old grid in place. That measures the direct gain of representing the exception accurately. Refit the remaining group as a second experiment. The difference between the two gains measures how much the exception had been costing its neighbors. Chapter 8 accounts for the extra information required to identify and store these exceptions.

### What a grid can learn without activation data

In the absence of $X$, average squared weight error is a natural starting point. It gives large residuals considerable influence over the chosen scale and offset. One extreme value can pull the grid away from a dense cluster of ordinary weights.

[Half-Quadratic Quantization, or HQQ](https://dropbox.tech/machine-learning/halfquadratic-quantization-of-large-machine-learning-models), uses a robust weight objective. The useful mathematical idea is to introduce an auxiliary residual. Let $r=w-Q_\theta(w)$, with $\theta$ describing a group’s scale and offset. Consider the split objective

$$\sum_i |a_i|^p+\frac{\beta}{2}\|r-a\|_2^2.$$

For a fixed grid the auxiliary values can be updated independently. For $p=1$, the minimizer is soft thresholding,

$$a_i=\operatorname{sign}(r_i)\max\left(|r_i|-1/\beta,0\right).$$

Take $\beta=10$. Residuals $0.04$ and $0.60$ give auxiliary values zero and $0.50$. The part left for the quadratic fit is now $0.04$ and $0.10$. The large residual still matters, but it has lost most of its leverage. This example uses the exact $p=1$ update to explain the split. The author report describes a shrinkage rule for a broader family of penalties, including nonconvex choices.

With the auxiliary values and integer assignments fixed, adjust the affine grid to fit $w-a$. Then recompute the assignments. Increasing the penalty on disagreement progressively ties the auxiliary values to the actual quantization residual. The step and offset must be legal for the intended decoder. In particular, a real offset in $u=sc+b$ gives more freedom than a required integer zero point in $u=s(c-z)$.

HQQ and SINQ answer two different questions about what can be learned from $W$ alone. The first limits the leverage of a difficult residual when fitting the grid. The second identifies regularities in the magnitudes along two axes. For a meaningful comparison with an activation-aware method, measure output error on the same inputs after fitting. A smaller robust weight objective and a smaller activation-weighted loss need not rank the solutions in the same order.

### Revisiting an integer after it has been rounded

GPTQ makes permanent choices in a prescribed order. If we already have a fully quantized row, why accept that order’s last word? We can ask an exact, inexpensive question about a single coordinate. Leave all other decoded values fixed. What would happen to the actual loss if this value moved by one step?

Let $e=w-u$ and $g=eH$ be row vectors. If $u_j$ increases by $\delta$, the exact change in loss is

$$D_{\text{new}}-D_{\text{old}}=-2\delta g_j+\delta^2H_{jj}.$$

When $H_{jj}>0$, the best unrestricted move is $\delta=g_j/H_{jj}$. Pick the legal level nearest to $u_j+\delta$ and include the current level among the candidates. After accepting the move, update $g$ by subtracting $\delta H_{j,:}$. A sweep can maintain this vector without multiplying a fresh error matrix by all calibration examples after each edit.

```python
def coordinate_sweep(w, u, H, levels):
    u = np.array(u, dtype=float, copy=True)
    g = (w - u) @ H
    for j, h in enumerate(np.diag(H)):
        if h <= 0:
            continue
        target = u[j] + g[j] / h
        proposed = levels[np.argmin(np.abs(levels - target))]
        step = proposed - u[j]
        if step * (step * h - 2 * g[j]) < 0:
            u[j] = proposed
            g -= step * H[j]
    return u
```

The example uses one array of shared decoded levels. For different group scales, supply each coordinate’s actual levels. A zero diagonal in a positive semidefinite second moment means that channel was always zero on this sample. No edit to that channel changes this objective.

[QuantEase](https://arxiv.org/abs/2309.01885v2) develops coordinate descent for layerwise weight quantization and also considers outliers. [CDQuant](https://arxiv.org/abs/2406.17542v3) puts a particular emphasis on choosing the coordinate that produces the largest immediate reduction. The distinction is tangible in the first example. From $(0,0)$, the best first move is to raise the first weight. A sweep that visits the second weight first will accept its smaller improvement instead.

[ReQuant](https://arxiv.org/abs/2608.07019) treats refinement as an operation that can start from an existing quantized model. It keeps the scales and zero points fixed, examines legal integer offsets and can limit the neighborhood of each search. This makes the gain attributable to changing assignments. A poor grid can still prevent an otherwise promising change.

#### Why a sweep can stop too early

Start at $(0,1)$, the result of GPTQ in one order. Lowering the second weight returns to $(0,0)$ and raises the loss to $0.66568$. Raising the first instead gives $(1,1)$ and raises it to $1.16968$. The coordinate sweep terminates. Changing *both* entries gives $(1,0)$ and reduces the loss from $0.12168$ to $0.11368$.

For a vector of simultaneous changes $v$, the exact difference is

$$\Delta D=-2gv^\top+vHv^\top.$$

The extra term when we combine two individually scored edits is $2v_i v_j H_{ij}$. For the swap, the moves have opposite signs and the cross term is $-1.6$. That is enough to turn two unattractive single edits into a good pair. A method that accepts the best independent change in many columns at once also faces the reverse problem. Several individually improving changes can be harmful together.

Repeat the sweep until a complete pass makes no changes. Later edits can make an earlier choice worth revisiting, so stopping after one pass is insufficient. The strict-decrease test in the code ensures termination on a finite fixed grid in exact arithmetic. It guarantees only that the final row has no improving single-coordinate move in the searched neighborhood. If a sweep updates scales, changes the calibration target or batches stale decisions, even that argument has to be revisited.

### Moving several codes together

One way around the coordinate trap is to let a continuous matrix and a discrete matrix disagree for a while. The first matrix follows the shape of the loss. The second respects the format. We gradually press them toward agreement.

[ADMM-Q](https://arxiv.org/abs/2605.11222v2) uses this kind of splitting for weight reconstruction. The following fixed-grid version makes the roles of the variables explicit. Work with a continuous matrix $V$, a feasible matrix $U$ in a set $\mathcal{Q}$ and a scaled dual variable $Y$. Use half the reconstruction loss to simplify the factors of two. With penalty $\rho>0$, a standard alternating direction step is

$$V\leftarrow\left(WH+\rho(U-Y)\right)(H+\rho I)^{-1},$$

$$U\leftarrow\Pi_{\mathcal{Q}}(V+Y),\qquad Y\leftarrow Y+V-U.$$

The first equation follows by differentiating the continuous objective plus $\rho\|V-U+Y\|_F^2/2$. The second finds a nearest feasible matrix in ordinary Euclidean distance. With independent fixed levels, that projection is just nearest rounding. The third carries persistent disagreement into the next step. Several codes can change during one projection.

A large penalty forces $V$ to stay close to the current discrete solution. A small one lets the reconstruction term pull $V$ more freely, including into regions whose projections are poor. The paper also considers refreshing the grid used by the projection. That changes the set of available decisions. With discrete levels, familiar convergence claims from convex optimization do not automatically apply. Track the best feasible $U$ encountered and evaluate its actual reconstruction loss.

#### Protecting a change in the final loss

There is another possible objection to the local objective. What if a set of edits is very visible at a projection’s output but almost invisible to the rest of the model?

[DiscQuant](https://arxiv.org/abs/2501.06417v1) studies coordinated rounding through the lens of discrepancy theory. To see the connection, write the vector of fractional choices between adjacent levels as $f\in[0,1]^d$. Suppose the effect of changing those choices on a collection of sample losses is locally linear. Put the gradients, multiplied by the corresponding level spacings, in a matrix $G$. A rounded vector $b$ should make the entries of $G(b-f)$ small.

In a simple exact version, the feasible set is the intersection of the unit cube with $Gb=Gf$. It contains $f$. If $G$ has rank $r$, a vertex of this intersection can have at most $r$ coordinates strictly inside the cube. Otherwise there would be a nonzero direction supported on the interior coordinates that leaves all constraints unchanged. Moving slightly in either direction would stay feasible, contradicting the definition of a vertex.

This argument explains why many choices might be made jointly while disturbing few observed quantities. It leaves two gaps. The remaining fractional choices must still be rounded, and the linear model itself changes as the weights move. The [paper’s analysis](https://arxiv.org/pdf/2501.06417v1#page=6) separates partial rounding and the assumptions on gradient structure from the empirical behavior of its practical algorithm. A small average gradient at a pretrained solution cannot settle the issue. Individual examples can have large gradients of opposite sign.

### Fitting scales and codes together

Suppose a group contains $(0.6,0.7,1.4)$. Use a nonnegative two-bit code $q_i\in\{0,1,2,3\}$ with a single scale and zero offset. Start at $s=0.5$. The nearest codes are $(1,1,3)$. At this point an ordinary alternating fit appears to be finished.

For the diagonal objective with equal importance and a nonzero code vector $q$, the optimal scale is

$$s^*(q)=\frac{wq^\top}{qq^\top}.$$

For $(1,1,3)$ the numerator is $5.5$ and the denominator is 11. The scale update returns the same $0.5$. Yet a much better solution is one code change away.

| Codes | Scale | Squared error |
| --- | ---: | ---: |
| $(1,1,3)$ | $0.5$ | $0.06000$ |
| $(1,1,2)$ | $0.5$ | $0.21000$ |
| $(1,1,2)$ | $4.1/6$ | $0.00833$ |

At the old step the new code loses by a wide margin. After refitting the step it wins by more than a factor of seven. Alternating two exact conditional minimizations can stop at a point from which neither variable can improve alone. We have met the same obstacle twice, first with a pair of codes and now with a code and a scale.

#### Multiple groups and correlated inputs

For a single group and general $H$, the numerator becomes $wHq^\top$ and the denominator $qHq^\top$. In a row with several groups, build a matrix $B$ with one column per group and one row per input coordinate. Column $g$ holds that group’s centered codes in their original positions and zeros elsewhere. The decoded row as a column is $Bs$ for the vector of scales $s$. Differentiating the row loss gives

$$(B^\top H B)s=B^\top H w^\top.$$

The sparsity of $B$ does not make this system diagonal. Two disjoint groups can still act on correlated inputs. An off-diagonal entry of $B^\top HB$ measures how the projections onto those two groups’ code vectors vary together.

Let $b_g$ be one column of $B$ and let $r_{-g}$ be the original weight column minus the contributions of the other groups. Conditional on all other scales, the best unrestricted scale of this group is

$$s_g^*=\frac{b_g^\top H r_{-g}}{b_g^\top H b_g}.$$

If the denominator vanishes, that group’s present code direction produces no signal on the sample. If the format requires positive or discretely stored scales, evaluate feasible values. In particular, rounding all the entries of a coupled continuous solution separately need not yield the best feasible vector.

[JointQ](https://arxiv.org/abs/2611.20384) evaluates a local integer change together with the corresponding refitted group scale. The rest of the row enters through the full second moment. The method also updates scales jointly across the row. Its central distinction from alternating rounding and fitting is the value used to judge a proposed integer switch. The prospective step already participates in that decision.

#### Fitting a grid to the price of an error

The compensation formula gives another way to spend the available levels. If one coordinate will be hard to repair after rounding, we might put a level close to it even when it is unusual among the weights.

[LeanQuant](https://arxiv.org/abs/2407.10032) uses inverse-curvature information in grid fitting. In the nonuniform case, a weight at coordinate $i$ can receive importance proportional to $(A_{ii})^{-p}$, where $A$ is an inverse of a damped curvature matrix. At $p=0$ this recovers equal-weight clustering. At $p=1$ the coefficient has the form of the immediate penalty in OBQ. Larger exponents emphasize unusually costly directions.

The original inverse describes what could be compensated before any column has been committed. Late in a GPTQ sweep the relevant inverse has changed. A grid fitted once uses an estimate of that later price. Recomputing the entire family of grids after every decision would solve a more expensive problem. The useful comparison is to hold the code solver fixed and change only the grid it receives.

### Small floating-point groups as a scale-selection problem

The same question arises when the levels are irregular and even the scale must be quantized. Consider a block of sixteen NVFP4 weights. Ignoring the sign, the element magnitudes are $0,0.5,1,1.5,2,3,4,6$. Each block has an E4M3 scale and the tensor has a further multiplier. Think of their product as $s$. A legal decoder multiplies one of those element values by $s$.

If the largest magnitude is $a$, it is natural to try $s=a/6$. What if most other weights lie close to three quarters of the maximum? At $a/6$ they would like the element value $4.5$, between 4 and 6. At $a/4$ they can use 3 exactly.

Take a block containing one 12 and fifteen 9s. Let the tensor multiplier be one so that both candidate scales are exactly representable.

| Intended top level | Step multiplier | Reconstruction of 12 | Reconstruction of 9 | Total squared error |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 2 | 12 | 8 | 15 |
| 4 | 3 | 12 | 9 | 0 |

[Four Over Six](https://arxiv.org/abs/2512.02010v5) compares these two kinds of candidate. Mapping the largest weight to a smaller element can improve accuracy even though it leaves a higher level unused. In an actual tensor, round the candidate scale into the stored format first and recompute the element decisions with that value. The comparison must use numbers the decoder will actually produce.

[H-Scale](https://arxiv.org/abs/2608.28113v1) considers a neighborhood of legal scales and uses the diagonal input energies to score them. For a group $g$ and a proposed multiplier $s$, it evaluates the idea behind

$$J_g(s)=\sum_{i\in g}H_{ii}\left(w_i-s\,Q_{\rm elem}(w_i/s)\right)^2,$$

where $Q_{\rm elem}$ returns an allowed signed element. The score is cheap to compute independently in each block. It ignores two sources of dependence. The entries inside the group can cancel, and the as-yet-unquantized groups can compensate for its errors.

[Micro-Rotated GPTQ](https://arxiv.org/abs/2509.23202v3) changes the distribution falling on the grid using small orthogonal transforms, then combines compensation and format-specific search. MXFP4’s power-of-two scale and NVFP4’s finer scale give the same transformation different consequences. Shrinking a peak helps little if it never moves a block across a scale boundary. In a different block, a small shift can change the scale for every entry.

[FOCUS](https://arxiv.org/abs/2608.01847v1) distinguishes the scale used to *select* an element from the scale used to *reconstruct* it. The latter must be stored. The former can have more precision or vary over smaller subgroups during fitting. This extra freedom has a precise limit. If the decoding scale is fixed and each entry has an independent positive squared-error weight, nearest assignment using that decoding scale is already optimal. A different assignment can help when a richer objective rewards interactions between errors or when it leads the joint search to a better stored scale.

#### Scoring a block after compensation

Let $B$ now denote the indices of the block being committed and $R$ the remaining free indices. Let $V$ be the current conditional optimum. For one row, write $e_B=V_B-U_B$ for the change imposed by the block and $e_R=V_R-V'_R$ for the compensating change to the remaining values. These errors are measured from $V$. Earlier commitments have already contributed to the loss. Fix $e_B$ and optimize $e_R$. The best continuous response and resulting incremental loss are

$$e_R^*=-e_B K_{BR}K_{RR}^{-1},$$

$$\Delta D=e_B\left(K_{BB}-K_{BR}K_{RR}^{-1}K_{RB}\right)e_B^\top.$$

The matrix in parentheses is the Schur complement. It subtracts the part of the block’s apparent error that the remaining coordinates can still explain. For a one-coordinate block the expression reduces to the OBQ price.

As a numerical example, let $K_{BB}=I_2$, $K_{RR}=[1]$ and $K_{BR}=(0.95,0)^\top$. Compare two proposals with block errors $(0.3,0)$ and $(0,0.2)$. The first has greater squared error within the block, $0.09$ against $0.04$. Its residual lies almost entirely in a direction the final feature can reproduce. After compensation its cost is $0.09(1-0.95^2)=0.008775$. The second still costs $0.04$.

[Schur Replay](https://arxiv.org/abs/2609.36654v1) separates two decisions. For each candidate scale, replay the within-block feedback to determine which codes the solver would actually choose. Then score the resulting block error with a metric that accounts for continuous compensation by later columns. The first operation changes the candidate. The second changes its score. The remaining columns eventually need discrete codes, so the conditional calculation is still optimistic about how much they can repair.

One of the paper’s more useful checks appears in [Table 6, the weight-only experiment](https://arxiv.org/pdf/2609.36654v1#page=17). On Qwen3.5-397B-A17B with NVFP4 weights and BF16 activations, enabling activation ordering for GPTQ lowered the reported relative reconstruction error from 0.0480 to 0.0440. Over the same 15,461 questions the number correct fell from 11,908 to 11,599. A method can improve the quantity it explicitly optimizes while losing answers.

### How much can we trust the calibration sample?

Return to the neuron at the beginning of the chapter. Keep both input energies equal to one and let their cross moment vary from $-1$ to $1$. Call it $\rho$. The advantage of raising the first weight instead of rounding both down is determined by a single line.

$$D(1,0)-D(0,0)=0.12-0.84\rho.$$

At the observed $\rho=0.8$, the line is below zero. When $\rho$ falls below $1/7$, the decision reverses. We did not change the weights, the grid or the marginal second moments. The decision depended on how often the channels moved together.

![Figure 1.2. A change in the input cross moment alone reverses the choice between the two rows. Negative values on the vertical axis favor rounding the first weight up.](figures/01-correlation.svg)

[Distributionally Robust Quantization](https://arxiv.org/abs/2610.11226v1) asks how the solution behaves over a constrained collection of possible input distributions. One tractable family replaces $H$ by $H+\Delta$ with $\Delta$ positive semidefinite and $\operatorname{tr}(C\Delta)\leq\alpha$ for positive definite $C$. This models added input energy whose cost depends on direction. Changing only $\rho$ at fixed diagonal, as above, is a different kind of shift. The example illustrates why the choice of family matters.

For $C=I$, the worst increase in the summed layer loss is $\alpha\|E\|_2^2$, where the norm is the largest singular value. To see this, diagonalize $E^\top E$. Each unit of added input energy costs most along a leading eigenvector, and the entire allowed trace can be spent there. For a single row, the squared spectral norm equals the squared row norm. For a matrix, the worst direction can damage several outputs at once. A per-row weight penalty and a layer-wide robustness penalty now lead to different decisions.

#### Comparing two fitted layers

Suppose two saved models disagree. Decode their actual weights and evaluate both on the same inputs. For each candidate compute $D$ directly and from its moment matrix. The two values should agree to numerical precision. If they differ substantially, check the selected positions, matrix orientation, normalization and whether an activation transformation has been undone in only one path.

Next hold the levels fixed and try one sweep of integer refinement. A large improvement implicates assignments. Hold the assignments fixed and refit scales. A large improvement there implicates the grid. The three-weight example explains why two small gains still leave open the possibility of a large joint gain.

Finally measure the original and reconstructed outputs on independent documents, followed by the intact model on the task of interest. The first comparison tests whether the input statistics transferred. The second tests whether the projection error represented a consequential change to the network.

Our two-weight neuron presented no ambiguity once the inputs and admissible levels were specified. The best row was $(1,0)$. In a transformer, choosing the inputs is itself part of the problem. When an earlier projection changes them, we have to decide whether a later layer should reproduce its old response or behave faithfully on the new input. Those objectives can favor different codes even if we search every possible row.


## Negative results

### Where did nineteen points go?

Suppose you have time to improve a four-bit quantizer in one place. You can choose its step size using typical activations, or you can optimize which side of each interval a weight lands on. A quick test with nearest rounding suggests that the step size deserves immediate attention.

[Nagel et al., ICML 2020, Table 6](https://proceedings.mlr.press/v119/nagel20a/nagel20a.pdf#page=7) report ImageNet top-1 accuracy for ResNet-18. They quantize the weights throughout the network and leave activations in floating point. Each row specifies the error minimized when choosing the grid. Read the first column of scores before looking at the second.

| Grid selected by | Nearest | AdaRound |
| --- | ---: | ---: |
| Weight error | 23.99% | 68.60% ± 0.09 |
| Preactivation error | 42.89% | 68.62% ± 0.08 |

With nearest rounding, using the inputs to place the grid buys 18.90 percentage points. With adaptive rounding, it buys 0.02 points, smaller than the reported variation. The interaction is almost the entire original gain. Adding 18.90 points to the 68.60% baseline would count some of the same improvement twice.

Recall the two-weight neuron. Moving the grid changes which pairs of outputs are achievable. Changing a rounding decision can also move the output toward its target while leaving the grid fixed. Either intervention can fix a bad nearest choice. The table measures how much the second intervention adds after the first. It leaves room for scale selection to matter elsewhere. Even with AdaRound, the min–max grid in the same table reaches only 61.96%.

**A second test.** Would a more faithful measure of task sensitivity settle the question? In [Table 2](https://proceedings.mlr.press/v119/nagel20a/nagel20a.pdf#page=6), rounding with a task-loss Hessian reaches 68.62%, while a local squared-error objective reaches 69.39%. Here only the first layer is quantized. The repeated number 68.62 belongs to two different experiments.

**Try it on a transformer.** Cross both grid choices with both rounding rules on the same calibration sequences. Save the four hardened checkpoints. If an expensive grid search helps only with nearest rounding, time how quickly the two adaptive runs reach a common held-out loss. An advantage at initialization could still pay for itself in fewer updates.

The [numerical companion](examples/weights.py) checks the worked examples and compares the triangular implementation with a fresh least-squares solve after every commitment.
