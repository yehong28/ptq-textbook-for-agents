# Mixed precision and sparse exceptions

A projection has two weights. We round both to the nearest integer. Then we give one of them back its original precision, leaving the other alone. The mean squared output error more than triples.

This can happen even when we have chosen the more sensitive weight correctly. The reason is worth following through the arithmetic. It affects decisions ranging from which entries to save in a sparse matrix to which transformer blocks deserve another bit.

## Core

### An error that was helping

Let a linear layer have weights $W\in\mathbb{R}^{m\times d}$ and let $X\in\mathbb{R}^{d\times n}$ contain one calibration input per column. Write $U$ for the reconstructed weights and $E=W-U$ for the error. The mean squared output error per token, summed over output coordinates, is

$$D(U)=\frac{1}{n}\|EX\|_F^2=\mathrm{tr}(EHE^\top),\qquad H=\frac{XX^\top}{n}.$$

For the opening example, take one row $W=(1.4,0.75)$. Nineteen tokens have input $(1,2)^\top$ and one has input $(1,-2)^\top$. The reference outputs are 2.9 and $-0.1$. With a unit step, both weights round to 1.

| Weights used | Error on each of 19 tokens | Error on the last token | $D$ |
| --- | ---: | ---: | ---: |
| $(1,1)$ | $-0.1$ | $0.9$ | $0.05$ |
| $(1.4,1)$ | $-0.5$ | $0.5$ | $0.25$ |
| $(1,0.75)$ | $0.4$ | $0.4$ | $0.16$ |

Saving either original weight makes the projection worse. To see where the benefit of rounding came from, compute the second moment. The diagonal entries are 1 and 4. The off-diagonal entry is $(19\times2-2)/20=1.8$. For row error $e=(e_1,e_2)$,

$$D=e_1^2+4e_2^2+3.6e_1e_2.$$

The two rounding errors, $0.4$ and $-0.25$, contribute $0.16$ and $0.25$ separately. Together they add an interaction of $-0.36$. The cancellation helps on the nineteen common inputs at the expense of the rare one.

We have measured the effect of a very particular intervention. We restored one entry from the checkpoint and held everything else fixed. A quantizer with one free real-valued weight has a better option. It can choose the value of that weight *after* rounding its neighbor. We will return to the same row when we have a rule for deciding which coordinate to leave free.

### What a layer is worth

A natural first unit for mixed precision is a whole layer. Build two versions of a layer, perhaps at three and four bits, and ask how much the extra bit reduces the model’s loss. Repeating full-model evaluations for every candidate can be expensive. A sensitivity estimate is a way to predict this reduction from quantities we can reuse.

The loss at issue matters. $H$ above measures the input to one linear layer. A task Hessian measures the curvature of an end loss, such as token negative log likelihood, with respect to model parameters. These matrices can disagree even about which of two weights matters more.

#### Average curvature in HAWQ-V2

Stack the parameters of layer $i$ into a vector $\theta_i$ of length $p_i$. For an alternative representation $q$, write $d_{iq}$ for the reconstructed parameter vector minus the original. Let $g_i$ and $K_i$ be the gradient and the diagonal block of the Hessian of the task loss with respect to this vector. Changing just this layer gives the local approximation

$$\Delta L_{iq}\approx g_i^\top d_{iq}+\frac{1}{2} d_{iq}^\top K_i d_{iq}.$$

The largest eigenvalue of $K_i$ provides a worst-direction bound on the quadratic term. A layer with a single very sharp direction can therefore look dangerous even when every available quantizer makes its mistakes elsewhere.

[HAWQ-V2, Eq. 2.11](https://arxiv.org/pdf/1911.03852#page=7) uses the mean eigenvalue and the measured size of the perturbation. One way to understand the choice is to imagine that we know the error length $r$ but have no preferred direction. If the direction is uniform on the unit sphere, symmetry gives

$$\mathbb{E}[dd^\top]=\frac{r^2}{p_i}I,\qquad \mathbb{E}[d^\top K_i d]=\frac{\mathrm{tr}(K_i)}{p_i}r^2.$$

This yields a score for a complete precision assignment, dropping the common factor of one half,

$$\Omega(q)=\sum_i \frac{\mathrm{tr}(K_i)}{p_i}\|d_{i q_i}\|_2^2.$$

For a weight matrix, the squared norm here is the sum of squared errors in all its entries. Each precision choice needs its own error norm. Two four-bit quantizers can produce very different perturbations. Placing each assignment on a plot of model size against $\Omega$ gives a practical elimination rule. Discard an assignment when another costs no more, has no higher score and strictly improves at least one of the two. The remaining assignments form the Pareto frontier for this proxy.

The trace can be estimated with Hessian-vector products. Draw independent random signs in a vector $v$ so that $\mathbb{E}[vv^\top]=I$. Then $\mathbb{E}[v^\top K_i v]=\mathrm{tr}(K_i)$. Compute $K_i v$ by differentiating $g_i^\top v$ with $v$ held fixed. Average across probes and, when estimating a population loss, across sample batches. This avoids forming a square matrix with one row per parameter.

There are several reasons to keep the original task evaluations for the frontier. The linear term can matter on a calibration distribution different from the training distribution. Systematic rounding errors need not point in random directions. With eigenvalues 1 and 99, two unit errors along the respective eigenvectors receive the same score of 50 while their quadratic forms are 1 and 99. Changes to several layers also introduce cross terms. HAWQ-V2 selected settings with subsequent quantization-aware fine-tuning in view. A frozen post-training model receives no such opportunity to adjust.

### Keep a column free

A layer can score poorly because a few input channels are difficult. Giving every parameter another bit spends most of the budget elsewhere. [OWQ, Eq. 6](https://arxiv.org/pdf/2306.02272v4#page=4) uses a trial quantization to find columns that merit special treatment.

Write $E_j$ for column $j$ of the error matrix and $X_j$ for row $j$ of the inputs. If only column $j$ is rounded, its output error is the outer product $E_j X_j$. The cost is exactly

$$S_j=\frac{\|E_j X_j\|_F^2}{n}=H_{jj}\|E_j\|_2^2.$$

This score combines the frequency and size of activity through a second moment with the error actually made by the proposed grid. A large activation carries little risk if the matching column lands exactly on the grid. A small error in each of several thousand outputs can add up to an expensive column.

In the example, $S_2=0.25$ exceeds $S_1=0.16$, so leave the second coordinate free. Round the first weight to 1. We now know $e_1=0.4$. Complete the square in the remaining variable,

$$D=4(e_2+0.45e_1)^2+0.19e_1^2.$$

The optimum is $e_2=-0.18$, which means storing $0.75+0.18=0.93$. This gives $D=0.0304$, below the $0.05$ with both entries rounded. The exact value is shown before conversion to the side array’s storage precision.

![Figure 8.1. Once the first weight is fixed at 1, the best second weight lies between the original value and its rounded value.](figures/08-restore.svg)

The sign of the update makes sense. The first weight contributes too little. Most of the time, increasing the second weight supplies what is missing. The two errors on the common and rare inputs are now $0.04$ and $0.76$. We could not have obtained that compromise by copying the second entry from the checkpoint.

For a matrix, permute the chosen columns to the end of the order used by a sequential solver such as GPTQ. Round the other columns and let their errors update all still-free columns. Store the *updated* protected columns and their original indices. If we retain the complete low-bit matrix alongside a separate array of columns, the protected positions in the low-bit matrix must contribute zero. Check the reconstruction by multiplying it by a coordinate vector for each protected index. This returns the corresponding column and reveals any double counting.

### Keep an entry free

A matrix can have a few difficult entries in almost every column. In that case purchasing entire columns is costly. [SpQR, Algorithm 1](https://arxiv.org/pdf/2306.03078v1#page=7) makes protection an entrywise decision during sequential quantization. Its sensitivity calculation answers a different question from the isolated-column score.

#### The cost after compensating

Consider one output row. Let $F$ be the coordinates still free, including the current coordinate $j$. Suppose the proposed rounding fixes the current residual at $r$, measured from the weight *after* earlier updates. Write $A=H_{FF}+\lambda I$, with damping chosen so that $A$ is positive definite. We can bound the incremental cost by allowing every other free coordinate to move continuously. For a column vector $a$ of residuals and the coordinate vector $u_j$ within $F$, solve

$$\min_a a^\top A a\qquad\mathrm{subject\ to}\qquad u_j^\top a=r.$$

At the minimum, $Aa$ is proportional to $u_j$. Substituting the constraint gives

$$a^*=\frac{rA^{-1}u_j}{u_j^\top A^{-1}u_j},\qquad D_{\min}=\frac{r^2}{(A^{-1})_{jj}}.$$

The inverse here is taken on the *remaining* coordinates. Slicing the same entries from the inverse of the original matrix generally gives a different answer.

The earlier example has $(H^{-1})_{11}=1/0.19$. The cost of forcing the first error to $0.4$ with the second still free is again $0.0304$. Once the second coordinate has also been committed, that freedom disappears.

With a fixed order, the upper triangular factor $T$ satisfying $T^\top T=(H+\lambda I)^{-1}$ lets a solver reuse this calculation. After eliminating the preceding coordinates, the first diagonal entry of the remaining inverse is $T_{jj}^2$. The cost test becomes $(r/T_{jj})^2$. This is a continuous conditional minimum for the damped objective. Further discrete rounding can raise the cost. Changing the normalization of $H$ or its damping changes the units in which a threshold must be set.

#### Two different masks

There is a problem with waiting for rounding to detect expensive entries. An extreme value may already have set the range for its neighbors. It might even round exactly as an endpoint while making the rest of its group hard to represent.

SpQR estimates likely exceptions while fitting a group. A leave-one-out calculation measures the effect of omitting a candidate from the fit. Likely exceptions can then be excluded when estimating grid parameters. Later, as the sequential pass encounters each entry, it tests the actual compensated error and keeps expensive values in higher precision. These masks serve different purposes. Count the entries in the final mask when measuring the size of the representation.

Smaller groups offer another way to contain an extreme value. They also increase the number of scales and zero points. SpQR applies a second quantization to the group statistics themselves. Errors in a stored scale affect all weights that share it, so evaluate the protected entries together with the decoded metadata.

### Change the dense codebook

A sparse exception buys two things. It protects one value and can change how the remaining dense values are represented. [SqueezeLLM, Sections 4.1–4.2](https://arxiv.org/pdf/2306.07629v4#page=4) makes this second benefit particularly visible by fitting a nonuniform dictionary.

For a collection of scalar weights $w_i$, choose assignments $c_i$ and reconstruction levels $v_k$ to minimize

$$\sum_i f_i(w_i-v_{c_i})^2.$$

SqueezeLLM estimates sensitivity using the diagonal of an empirical Fisher matrix. In a simple sample convention, if $g_{bi}$ is the derivative of example $b$’s loss with respect to weight $i$, then $f_i$ is the average of $g_{bi}^2$ over examples. Squaring the average gradient would allow opposing examples to cancel. The empirical Fisher diagonal is a proxy for task curvature. Its use here also discards all cross-weight terms.

For a positive $f_i$, multiplying all squared distances by that same number leaves the nearest-center assignment unchanged. The difference appears when a cluster $C$ votes on its center,

$$v_C=\frac{\sum_{i\in C} f_i w_i}{\sum_{i\in C} f_i}.$$

Suppose a cluster contains $0,0,3$ with sensitivities $1,1,8$. Its ordinary mean is 1. Its weighted mean is 2.4. The weighted loss falls from 34 to 14.4. Now remove the 3 into a precise side array and refit. The remaining center moves to zero and both ordinary entries become exact. On a larger dictionary, one center may become available for an entirely different part of the distribution.

SqueezeLLM separates extreme magnitudes and especially sensitive entries. The two criteria can select different weights. To reproduce a comparison, record the size of their union and whether the dense centroids were fitted again after removal. If the dense dictionary cannot represent exact zero, a side entry has to store a correction to the dense reconstruction, or the decoder has to suppress the dense contribution at that location.

### How much precision did we buy?

Consider a $1{,}024\times4{,}096$ projection. Use a four-bit dense array with one two-byte scale and one one-byte zero point per group of 128. The array remains in place even where a side value replaces a dense one. Assume no padding and an exactly representable zero.

There are 4,194,304 weights and 32,768 groups. The base needs 2,097,152 bytes for codes and 98,304 for metadata. It already costs 4.1875 bits per weight. Compare two illustrative additions to this same base.

| Addition | Value bytes | Index and pointer bytes | Total added bytes |
| --- | ---: | ---: | ---: |
| 32,768 scattered entries | 65,536 | 69,636 | 135,172 |
| 64 complete columns | 131,072 | 128 | 131,200 |

The first layout stores an FP16 value and a two-byte column index for every exception. A four-byte offset at each row boundary adds $4\times1{,}025=4{,}100$ bytes. The second layout stores one index per column. For slightly less space it protects twice as many weights.

Once the sparse row pointers have been paid for, a complete column costs 2,050 bytes and $k$ isolated entries in that column cost $4k$. The crossover is 513 entries. A clustered set of errors can favor columns even when the overall exception fraction is small.

These layouts isolate the cost of **addressing** the correction. They do not predict which gives lower loss. A column containing 512 important entries may also be a valuable degree of freedom for compensating errors elsewhere. To value that column, rerun the solver with the column protected. The answer is a property of the reconstructed matrix.

## Methods

### Which error should the allocator see?

Our one-row example treated a unit of output error on a rare token just like a unit on a common token. Consider a language model where the rare token determines a final answer and all the other tokens occur in easy boilerplate. An intervention that moves error away from the difficult position could be worth making even if average reconstruction deteriorates.

There are two places to incorporate this preference. We can change how we *fit* each low-bit candidate, or we can change how we *choose between* fitted candidates. The difference becomes important when a new method appears to need fewer high-precision layers. Sometimes the low-precision versions of those layers have simply become much better.

#### From a projection to the entire attention output

An error in a value projection gets averaged with other values. An error in a key projection can change the averaging weights themselves. Scoring both by the distance between original and reconstructed projection outputs overlooks that distinction.

[APTQ, Eqs. 5–7 and Algorithm 1](https://arxiv.org/pdf/2402.14866v2#page=3) studies reconstruction at the output of multihead attention. Write $F(\theta)$ for the vector of attention outputs on fixed calibration inputs. Let $J$ be its Jacobian with respect to the parameters under consideration, with outputs indexing the rows. For a small parameter change $d$,

$$\|F(\theta+d)-F(\theta)\|_2^2\approx d^\top J^\top Jd.$$

The Gauss–Newton curvature for this squared residual is $2J^\top J$. At the original parameters the residual is zero, so the second derivatives of $F$ multiplied by that residual vanish. Farther away, keeping only this term is an approximation. The matrix is positive semidefinite and may still require damping before inversion.

Consider one attention head, with probabilities $a_t$, values $v_t$ and output $y=\sum_t a_t v_t$. If only score $\ell_j$ changes, differentiating the softmax gives

$$\frac{\partial y}{\partial \ell_j}=a_j(v_j-y).$$

The head can attend strongly to position $j$ while being nearly insensitive to an error in its score, provided $v_j$ is close to the current weighted average. A value perturbation at the same position contributes $a_j\delta v_j$ directly. The distinction enters the Jacobian before taking any trace.

APTQ uses attention-aware derivatives in its local quantization procedure and traces to rank layers for a two- and four-bit assignment at a specified mix. There are still two approximations. Bringing the loss to the attention output accounts for the internal coupling of the projections. Taking a trace then averages directions within the parameter block. A later layer that depends particularly on one output direction remains outside this local objective.

#### Task gradients change the input moment

[GuidedQuant, Eq. 7 and Algorithm 1](https://arxiv.org/pdf/2505.07004v4#page=5) uses a backward pass to change the metric seen by a reconstruction solver. For token $t$, let $x_t$ be a layer input and $g_{rt}$ the derivative of the downstream loss with respect to output coordinate $r$ at that position. A weight error in row $r$ changes the output there by $-E_{r,:}x_t$. The squared first-order contribution is

$$g_{rt}^2(E_{r,:}x_t)^2.$$

Summing these contributions treats different output coordinates and positions separately. Squaring the whole first-order loss change would include cross terms. The approximation buys a useful form. For a group $G$ of output rows, define

$$a_{Gt}=\frac{1}{|G|}\sum_{r\in G}g_{rt}^2,\qquad H_G=\frac{1}{n}\sum_t a_{Gt}x_tx_t^\top.$$

The contribution of the group is now approximated by $\sum_{r\in G}E_{r,:}H_GE_{r,:}^\top$. A solver that already accepts an input Gram matrix can use $H_G$ for those rows. One group per layer loses distinctions between rows. One group per output row requires $m$ separate $d\times d$ matrices. Sharing a matrix across a few rows trades specificity for storage and fitting work.

Return to the twenty tokens. Suppose the rare token receives weight 19 and each common token weight 1. For readability divide by the sum of weights, 38. The two input patterns now contribute equally. Their mixed moments cancel, so the new metric has diagonal entries 1 and 4 and zero off the diagonal.

With the first entry rounded to 1, the optimal second value is back to $0.75$. Storing $0.93$ would give weighted error $0.4^2+4(0.18)^2=0.2896$, instead of $0.16$. The entire reason to compensate has disappeared, even though the diagonal scores used to select the column are unchanged. This is also why adding a task weight only to the final ranking of finished candidates cannot replicate a task-weighted solve.

#### Cheap signals and their interpretation

Computing gradients on a representative workload may be impractical. [CPTQuant, Sections 3.2–3.4](https://arxiv.org/abs/2412.03599v1) explores three different ways to rank layers. One uses canonical correlation analysis to find linear combinations of two layers’ outputs that correlate strongly. It gives higher precision to layers whose outputs have weaker correlations with others. The premise is that a distinctive representation may be harder to replace. Another probes sensitivity to pruning. A third uses Taylor approximations to sensitivity under input perturbations.

These interventions can give different rankings for good mathematical reasons. Suppose a later representation is an exact invertible transformation of an earlier one. Their canonical correlations can all equal one, yet the later transformation can amplify a rounding error in a particular direction by a large factor. Similarly, pruning moves a weight to zero, while a well-fitted quantizer may preserve it almost exactly.

A useful check costs a small number of actual replacements. Take several pairs on which the rankings disagree and build each alternative in the same otherwise quantized model. Measure the gain in the target loss. Prioritize pairs close to the budget cutoff. A bad rank among layers that will all receive the same precision has little influence on the final assignment.

### Choose the object to protect

Every rule so far assumes that someone has already decided what the allocator can buy. That decision can matter more than the sensitivity formula.

#### Change the grouping before paying for exceptions

Imagine four input columns with similar weight magnitudes except for one column containing much larger values throughout. A rowwise group spanning these four columns repeatedly lets that feature set the grid spacing for its three neighbors. A group formed down the large column gives those values their own scale. No extra codes are required when the group size divides both dimensions.

[AdaDim, Sections 3–4](https://arxiv.org/pdf/2309.15531v4#page=4) evaluates grouping along alternative axes using trial round-to-nearest reconstructions. It can then apply a stronger solver in the selected orientation. Evaluate the trial using the same input columns $X$ for both candidates. Reshaping the weight groups changes which entries share scales. It does not turn output rows into input features when evaluating $EX$.

This distinction matters for a layer with many unusually active input channels. An orientation can improve the weight norm while sacrificing the few columns that dominate the product. The inexpensive trial can also choose a different winner from the final compensated solve. When the trial scores nearly tie, retaining both alternatives makes that uncertainty explicit.

#### Trade precision between groups

[SliM-LLM, Eqs. 4–5](https://arxiv.org/pdf/2405.14917v2#page=5) gives a concrete alternative to a sparse side array. Start with equal-sized groups at $b$ bits. Promote a high-salience group to $b+1$ and demote a low-salience group to $b-1$. At a three-bit target, ten groups of 128 weights could use two four-bit groups, six three-bit groups and two two-bit groups. The codes still cost

$$128(2\times4+6\times3+2\times2)=3{,}840\ \mathrm{bits}.$$

The number of trades is a decision variable. The method orders groups by salience and searches over paired promotions and demotions using output discrepancy. It also addresses the occasional sensitive value inside a low-priority group by searching an adjustment to the shared grid, distinguishing the salient subset during calibration. To identify what produced a gain, compare the mixed and uniform assignments with the same grid-fitting procedure. Equal code budgets still require charging whatever bits identify the group precisions.

[Channel-wise Mixed-Precision Quantization, or CMPQ](https://arxiv.org/pdf/2410.13056v4#page=5), starts from the activation norm of each input channel. To reach an average above three bits it can promote the strongest channels. To go below three it can lower the precision of the weakest. For example, promoting 30 of 100 equal-sized three-bit columns to four bits gives 3.3 bits per weight in the codes.

This is a different policy from pairing every promotion with a demotion. Even around the nominal three-bit point, the paper allows a small fraction of high-priority channels to receive an extra bit. It also isolates exceptional values using activation magnitude and quantization error. Charge those separately. The acronym CMPQ also appears in CPTQuant for its canonical-correlation method. The two papers use different selection signals.

#### Protect a subspace

Sometimes no individual channel looks important because the signal lies along a dense combination of them. Suppose the two inputs usually satisfy $x_1\approx x_2$. The coordinates

$$z_1=(x_1+x_2)/\sqrt{2},\qquad z_2=(x_1-x_2)/\sqrt{2}$$

then have very different energies, even if the original channels have identical second moments. Keeping $z_1$ precise protects the common mode.

[ResQ](https://arxiv.org/pdf/2412.14363v2#page=4) uses principal directions of the activation second moment to partition the representation. Let $P$ contain the selected orthonormal directions and $R$ span their orthogonal complement. Before rounding,

$$WX=(WP)(P^\top X)+(WR)(R^\top X).$$

Use higher precision on the first term and lower precision on the second. Independent rotations within each subspace can spread peaks without moving information across the precision boundary. Using eight bits on one eighth of the coordinates and four bits elsewhere gives an average of 4.5 code bits per coordinate.

Principal components maximize retained input energy at a given rank. The contribution of an eigenvector $p$ with eigenvalue $\lambda$ to the mean squared output norm is $\lambda\|Wp\|_2^2$. Even this simple expression can reorder the directions. A low-variance difference coordinate can be exactly what the layer reads. Evaluate the partition at the output where its errors matter.

### From a distortion curve to an allocation

Suppose an extra bit would halve the error in a small projection but would remove only a tenth of the error in a much larger one. A percentage alone cannot settle the choice. We need to compare the reduction in a common loss with the number of bits it costs.

#### The marginal value of one bit

[CVXQ, Section 3.1 and Algorithm 1](https://arxiv.org/pdf/2409.02026v2#page=3) formulates a target model size in terms of the sum of parameter counts times assigned bit depths. It uses a continuous relaxation, estimates how changes in the matrices affect model outputs, and updates a shared price for memory. A useful feature of this view is that the cost of a bit depends on how many weights receive it.

A simple derivation makes the tradeoff concrete. Suppose unit $i$ contains $p_i$ weights. Model its **total** distortion at $b_i$ bits by

$$D_i(b_i)=C_i2^{-2b_i}.$$

The exponent comes from the high-resolution approximation to scalar rounding. With a fixed range of width $R$ and step approximately $R/2^b$, uniform residuals within a bin have mean square $R^2/(12\times2^{2b})$. Sensitivities and ranges for the whole unit enter $C_i$. With two or three bits, clipping, zeros and the exact grid endpoints can make this a rough approximation.

Minimize $\sum_iD_i$ under $\sum_i p_i b_i\leq B$. At an interior solution, differentiating the Lagrangian with price $\mu$ per bit gives

$$2\ln(2)\,C_i2^{-2b_i}=\mu p_i.$$

Thus the marginal benefit per additional stored bit is equal across units. In this particular exponential model, $D_i/p_i$ is also equal. Two units of different sizes need not contribute equal *total* error. Units pinned to a minimum or maximum permitted precision need not satisfy equality.

[BAQ, Eq. 3 and Algorithms 1–3](https://arxiv.org/pdf/2506.05664v1#page=3) develops this idea from a Hessian-based reconstruction proxy. The practical column rule combines squared quantizer ranges with the cost of a residual after compensation. For columns of equal size the common reference loss $D_*$ gives the continuous proposal

$$b_j=\frac{1}{2}\log_2(C_j/D_*).$$

The algorithm estimates a reference level, rounds the proposed depths, enforces a lower bound and uses the resulting assignment in the weight solver. Changing the common reference level moves many columns at once.

Take two equal-sized columns with coefficients 16 and 1 and a total of six bits per pair of weights. Equalizing their modeled losses requires two more bits on the first column. The split $(4,2)$ gives $16/256+1/16=0.125$. The uniform split $(3,3)$ gives $17/64\approx0.266$. This calculation assumes that both proposed grids are legal and that their coefficients stay fixed. Refitting the scales may change the curves. A sparse exception adds an even sharper discontinuity.

#### A menu of actual representations

[Q-Palette, Eq. 1](https://arxiv.org/pdf/2509.20214v2#page=3) treats the finite choices explicitly. A layer’s menu can include scalar and vector representations at fractional rates. The choice affects the reconstruction set and the metadata. For every option record its total cost, including scales, table entries and exceptions, and a predicted loss.

One way to reuse measurements across a large menu is to model the layer’s loss increase as

$$\widehat{\Delta L}_{iq}=a_i\frac{\|W_i-U_{iq}\|_F^2}{\|W_i\|_F^2}.$$

Estimate $a_i$ by perturbing the layer with noise of relative norm $t$ and fitting a line to the measured loss changes against $t^2$. This amortizes a sensitivity measurement over many representations. A competing approach measures each candidate by replacing the layer in a common quantized baseline.

[Q-Palette, Appendix E.1](https://arxiv.org/pdf/2509.20214v2#page=21) describes a noise-based procedure using 16 KL-divergence evaluations per layer on 128K generated tokens and a direct replacement procedure using perplexity on 256K RedPajama tokens. These procedures also differ in data, reference model and metric. To diagnose a disagreement, evaluate both rankings on the same examples with the same loss. In particular, compare two candidates with nearly equal relative weight error that concentrate it in different columns.

For a budget of extra bytes, start from the cheapest allowed choice in each menu. Write $b_{iq}$ for incremental bytes and $g_{iq}$ for predicted gain, with zero for keeping the baseline. We have arrived at a multiple-choice knapsack problem,

$$\max_{q_1,\ldots,q_L}\sum_i g_{i q_i}\qquad\mathrm{subject\ to}\qquad\sum_i b_{i q_i}\leq B.$$

Every unit supplies exactly one choice. A tied tensor must be represented once, with all its uses evaluated together. If two formats would share a dictionary only when both are selected, their joint cost needs to be represented explicitly.

### An exact allocator can select the wrong model

Suppose six MiB remain. Upgrading a projection by one bit per weight changes no metadata in this example. Projection A has $16\times2^{20}$ weights. B and C each have $24\times2^{20}$. Measure gain by additional correct answers on a hundred validation questions.

| Upgrade | Extra MiB | Individual gain | Gain per MiB |
| --- | ---: | ---: | ---: |
| A | 2 | 5 | 2.50 |
| B | 3 | 7 | 2.33 |
| C | 3 | 6 | 2.00 |

The best gain per MiB is A, followed by B. These two use five MiB and promise twelve more answers. The last MiB cannot buy C. Buying B and C instead uses all six and promises thirteen.

![Figure 8.2. Bar widths represent storage. Choosing A first leaves room for only one of the two larger upgrades. The numbers inside the bars are predicted gains.](figures/08-budget.svg)

Here is an exact solver for the additive problem. Each menu includes the option to keep the baseline. Costs are nonnegative integers in a common unit.

```python
def allocate(menus, budget):
    states = {0: (0, ())}
    for menu in menus:
        new = {}
        for used, (gain, path) in states.items():
            for name, cost, delta in menu:
                total = used + cost
                if total > budget:
                    continue
                score = gain + delta
                if total not in new or score > new[total][0]:
                    new[total] = score, path + (name,)
        states = new
    best = max(states, key=lambda t: (states[t][0], -t))
    return best, states[best]
```

After processing a menu, each dictionary entry is the best assignment at that exact cost for the layers seen so far. Starting a fresh dictionary forces the next step to choose precisely one representation for the next layer. At scale, discard a state if a cheaper one has at least as much gain. Every continuation available to the expensive state is then available to the cheaper state too.

For this example, `allocate` returns six MiB, a gain of thirteen, and the path that keeps A and upgrades B and C. Now inspect which questions the interventions recovered.

#### The overlap hidden in three scores

The baseline answers eighty questions correctly. In this constructed case all upgrades preserve those answers. A remaining question is recovered if any one of the listed upgrades is active.

| Which individual upgrades recover the question? | Count |
| --- | ---: |
| Only A | 3 |
| Only B | 1 |
| Only C | 2 |
| Either A or B | 2 |
| Either B or C | 4 |
| None | 8 |

The individual gains are exactly 5, 7 and 6. B and C recover four of the same answers, so together they reach 89. A and B reach 90. The best feasible pair is **A and C, with 91**, at five MiB.

The exact solver optimized its stated objective. The fault was in assuming the gains would add. For changes $i,j$ measured against a common baseline, define the interaction $I_{ij}=g_{ij}-g_i-g_j$. Here $I_{BC}=-4$. In a real model the interaction can also be positive. Two changes may recover an answer only when applied together. Some previously correct answers may be lost. The actual joint predictions are indispensable.

### Make the score depend on the rest of the model

#### Measure pairs or average over upstream choices

[Augmenting Hessians with Inter-Layer Dependencies](https://arxiv.org/pdf/2306.04879#page=6) measures the excess degradation of jointly quantized pairs. It aggregates pair information into a layer sensitivity, clips negative aggregate contributions and rescales the result before combining it with a Hessian-based score. A threshold search over the resulting ranking chooses precisions. This puts evidence about interactions back into a tractable ordering. Once the interactions have been reduced to one number per layer, the allocator can no longer tell *which* other layer caused the problem.

[MixQuant, Sections 4.1–4.3](https://arxiv.org/abs/2607.23047v2) considers another form of dependence. The input that layer $i$ receives depends on the precision choices $q_{<i}$ earlier in the network. Its normalized output distortion at a fixed precision can therefore vary across complete plans.

The method samples upstream configurations, evaluates each option in those contexts and averages the resulting distortions. It then produces candidate allocations across a range of budgets and calibrates quantizer parameters on the activations those plans induce. Finally, a regularized upgrade rule discounts further investment in modules already raised far above the lowest precision.

This distinguishes three choices that are easy to blur. The distribution used to estimate an average score can be broad. The distribution used to fit scales can reflect the plans the allocator tends to select. The rule for spending the last few bits can express an aversion to leaving a few layers extremely coarse. None guarantees that the average ranking will hold in the exact final plan. Re-evaluate close alternatives in that plan.

#### Search complete assignments

There is another way to avoid paying twice for the same recovered answer. Evaluate the combined model during search.

[EvoPress, Section 3](https://arxiv.org/abs/2410.14649) builds a collection of layer alternatives. Starting from one feasible assignment, it mutates the profile while respecting the compression constraint. An exchange that demotes B and promotes A in the hundred-question example would move directly from the additive winner to the actual winner.

The expensive operation is evaluating every proposed model on enough examples to distinguish close scores. EvoPress screens many offspring on a small sample, then uses progressively more data for survivors. Its objective compares the compressed model’s output distribution with the original through KL divergence. Screening reduces evaluation work but can discard a candidate whose advantage appears mostly on rare examples.

[AMQ, Sections 3–4](https://arxiv.org/abs/2509.12019v1) goes further by learning to predict quality. It prunes the search space, uses a weight-only proxy quantizer such as HQQ to evaluate assignments cheaply, and fits a radial basis function model to measured Jensen–Shannon divergence scores. A multiobjective evolutionary search proposes profiles, selected profiles receive fresh measurements and the predictor is updated.

There are two separate opportunities for a ranking error. The predictor can misrank a profile even for the proxy quantizer. The proxy quantizer can also give the wrong ordering for the final encoder. Evaluate a sample of finalists with both. Then rebuild the leading profiles with the intended solver, especially when that solver changes the statistics of later layers.

### Allocate after accounting for repair

A final source of reversals appears when the compressed model will receive a low-rank correction. A large error that points in one direction can be easy to repair. A smaller diffuse error can be more expensive.

Consider two equally sized layers with $H=I$ and residual singular values $(4,0)$ and $(2,2)$. We can keep one layer in full precision and give the other a rank-one correction. Before repair their squared errors are 16 and 8. Judging by these numbers, we would protect the first layer. But the best rank-one correction removes the largest squared singular value. It can fix the first layer exactly, while the second would retain an error of 4. Keep the second layer precise and repair the first.

More generally, write the corrected reconstruction as $U+AB$ with inner dimension $r$. If $H$ is positive definite, the local objective is

$$\|(E-AB)H^{1/2}\|_F^2.$$

Right multiplication by the invertible $H^{1/2}$ preserves rank. The best unconstrained rank-$r$ repair therefore leaves the sum of squared singular values of $EH^{1/2}$ beyond the first $r$. This is a useful reference for any practical fitting routine. Quantizing the factors, restricting their structure or changing the base codes alters the achievable minimum. Two FP16 factors alone cost $2r(m+d)$ bytes for an $m\times d$ matrix.

#### A measured reversal in where to spend the effort

[RampQ, Table 10](https://openreview.net/pdf?id=IQIVM8DEHx#page=26) compares allocating by error before and after fitting a repair. The reported Llama-2-13B results below use C4 perplexity after alternating refinement. The first two columns of results hold the greedy allocator fixed. The third adds a further search. Lower is better.

| Average bits | Score before repair | Score after repair | After repair plus search |
| ---: | ---: | ---: | ---: |
| 2.5 | 7.86 | 7.81 | 7.56 |
| 3.0 | 7.49 | 7.15 | 7.12 |
| 3.5 | 7.26 | 6.98 | 6.87 |

At three bits, changing what the allocator scored bought 0.34 perplexity points. Additional search bought 0.03. At 2.5 bits the corresponding changes were 0.05 and 0.25. The useful investment changed with the budget. These are results reported in a [rejected submission](https://openreview.net/forum?id=IQIVM8DEHx), under one repair procedure. They illustrate why an allocation experiment needs to distinguish a better score from more search.

[AutoQRA, Sections 3.2–3.3](https://arxiv.org/abs/2602.22268) takes the decision into fine-tuning. Each layer can receive both a base bit width and an adapter rank. A global evolutionary search gives promising choices progressively longer training runs. A local Bayesian search then refines strong candidates under the memory constraint. Here the quality of an assignment includes what the model learns during adaptation. The same adapter parameters may have to correct a quantization error and learn the task. A rank chosen for the first job alone can leave too little capacity for the second.

The opening example already contained the essential choice. A precise value of $0.75$ restored a checkpoint entry. A precise value of $0.93$ compensated for its neighbor. When the rare token became more important, $0.75$ was optimal again. To decide what an extra bit is worth, specify the errors it is allowed to repair, the inputs on which it will be judged and the alternatives that fit in the same space.

## Negative results

### When a larger dictionary buys fewer choices

You have roughly one bit per weight. One design stores an eight-bit index for every eight weights. A second stores a fourteen-bit index for every sixteen weights. The second dictionary contains 16,384 vectors, compared with just 256 in the first. Should the larger dictionary make it easier to spend precision where it matters?

Count the possible reconstructions of sixteen weights. The first design chooses **two** eight-weight vectors independently, giving up to $256^2=65{,}536$ ordered pairs. The second chooses one vector from 16,384. Its entries can capture relationships across the whole group, but it has a quarter as many index combinations. The larger dictionary also has to be stored.

[PV-Tuning, NeurIPS 2024, Appendix M, Table 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=32) compares these designs on Llama-2-7B. The rate includes overhead. The two middle scores are perplexities, where lower is better.

| Group / index bits | Bits per weight | WikiText-2 | C4 | Five tasks |
| --- | ---: | ---: | ---: | ---: |
| 8 / 8 | 1.00 | 7.62 | 9.73 | 53.77% |
| 16 / 14 | 1.02 | 8.28 | 10.37 | 50.21% |
| 8 / 9 | 1.13 | 7.15 | 9.20 | 55.40% |
| 16 / 16 | 1.58 | 7.32 | 9.35 | 55.22% |

The smaller dictionary wins on every individual task in the first pair. The last row spends substantially more storage and still trails the third on both corpora. Its task mean is close, and it wins two individual tasks. Group size, index width and fitting difficulty all vary here. The counting argument identifies a tradeoff without establishing its contribution to the observed gap.

**Check the reported mean.** The main results table gives 50.66% for the 1.02-bit model. The five appendix entries sum to 251.07 points. Dividing by five gives 50.214%, which rounds to the appendix value above. Either value leaves the ordering unchanged.

**Try a fairer allocation.** Match the packed file sizes first. Then compare the two dictionaries at equal fitting time and again after each has converged. A gap that disappears with longer fitting changes the decision for an offline quantizer. It leaves the cost of reading each dictionary at inference to be measured separately.

The numerical examples and the allocation solver are reproducible in [mixed_precision.py](examples/mixed_precision.py).
