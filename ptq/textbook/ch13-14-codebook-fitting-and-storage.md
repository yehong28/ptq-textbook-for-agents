# Chapters 13–14. Fitting a codebook and paying for it

An engineer has 2,228,224 bytes for a linear projection with 1,024 output rows and 4,096 input channels. Three proposals fit exactly. One stores a four-bit integer for each weight. One stores two ternary planes. One looks up pairs of weights in a learned dictionary. Which should the engineer choose?

The answer depends on the data used to place the reconstruction levels, the decisions made as weights are rounded and the cost of decoding the chosen representation. We will derive the fitting problem in Chapter 13 and construct all three storage budgets in Chapter 14. A small example shows how improving a codebook on values observed in one pass can **increase** the actual layer error on the next pass.

[Chapter 12](ch12-vector-quantization.md) introduced vector and additive codebooks. We retain its convention of output rows and token columns. The examples below are original calculations. Reported benchmark values are identified with paper links. The [primary reading notes](../research_notes/fast_methods/README.md) give the versions and limits of the evidence.

**Reproduce the examples.** From the workspace root with Python 3.10 or later, run the following command. The [seven checks](../research_notes/check_codebook_chapter.py) use the standard library and the local byte calculator. They need no checkpoints.

~~~powershell
python -B ptq/research_notes/check_codebook_chapter.py
~~~

## Chapter 13. Which values should a codebook fit?

### 13.1 Start from the deployed calculation

Let $W$ be an $m\times d$ weight matrix, $X$ a $d\times n$ matrix of calibration inputs and $H=XX^\top$. For a decoded candidate $\hat W$, set $E=W-\hat W$. The sum of squared output errors is

$$
L=\|EX\|_F^2=\operatorname{tr}(EHE^\top)
=\sum_{i=1}^m\sum_{j=1}^d\sum_{k=1}^d E_{ij}H_{jk}E_{ik}.
$$

Here $H$ is the Gram matrix. The Hessian of the row loss is $2H$. We use the full squared loss throughout. Divide by $n$ for a mean per token. Biases are held fixed.

Suppose there are two scalar tables $T_0,T_1$, each containing $K$ entries. A selection group $A$ shares a selector $\sigma_A\in\{0,1\}$. Each weight also has a positive scale $s_{ij}$ shared with a possibly larger group and an integer index $a_{ij}$ into the selected table. Its decoder is

$$\hat W_{ij}=s_{ij}T_{\sigma_{A(i,j)}}[a_{ij}].$$

There are three distinct optimization problems. For fixed scales and tables, choose selectors and indices. For fixed indices, selectors and scales, place the table entries. If the scales can also change, choose how to constrain them. With no constraints on scale and table magnitude, multiplying all scales by a positive constant and dividing all table entries by it leaves every decoded weight unchanged. Normalization or a prescribed scale rule removes that ambiguity.

### 13.2 The diagonal approximation and its first failure

Drop the off-diagonal terms in $H$ and write $I_j=H_{jj}=\sum_t X_{jt}^2$. The resulting loss is

$$L_{\mathrm{diag}}=\sum_{ij} I_j(W_{ij}-\hat W_{ij})^2.$$

The diagonal assigns importance to input channels. It does not express whether two errors cancel. A rank-one example makes the missing information visible.

Take one calibration token $X=(1,1)^\top$, a single weight row $w=(0.4,0.4)$ and a fixed scalar table $\{0,1\}$. The Gram matrix is a two-by-two matrix of ones. Its rank is one because the two input channels have identical observations. The dense output is 0.8.

| Decoded weights | Diagonal loss | Decoded output | Full loss |
|---|---:|---:|---:|
| $(0,0)$ | 0.32 | 0 | 0.64 |
| $(0,1)$ | 0.52 | 1 | **0.04** |
| $(1,0)$ | 0.52 | 1 | **0.04** |
| $(1,1)$ | 0.72 | 2 | 1.44 |

Independent nearest rounding picks the first row. The full objective prefers the middle two. The ranking reverses because the middle rows have errors of opposite sign. Their difference lies entirely in the null space of $X^\top$. A future token such as $(1,0)^\top$ distinguishes them immediately.

Now add $\lambda\|w-\hat w\|_2^2$ to the full loss, with $\lambda\ge0$. Comparing the first and second rows gives

$$0.64+0.32\lambda=0.04+0.52\lambda
\quad\Longrightarrow\quad \lambda=3.$$

For damping larger than three, the penalized objective prefers $(0,0)$. Damping can change a discrete decision even if the numerical solve itself is exact. **Check 02** enumerates the rows and verifies the crossover. [Chapter 17](ch17-calibration-data.md) treats the related issue of amplification in weakly observed directions.

### 13.3 Weighted centroids and group selection

Flatten the weights assigned to a particular entry into samples $y_i=w_i/s_i$. Denote their nonnegative importance weights by $h_i$. With assignments fixed, the normalized objective for entry $c$ is

$$F(c)=\sum_i h_i(y_i-c)^2.$$

Differentiation gives $F'(c)=2\sum_i h_i(c-y_i)$. If $\sum_i h_i>0$, the unique minimizer and its excess-loss identity are

$$c^\star=\frac{\sum_i h_i y_i}{\sum_i h_i},\qquad
F(c)-F(c^\star)=\left(\sum_i h_i\right)(c-c^\star)^2.$$

An empty cell or a cell with only zero-weight observations leaves the entry undetermined. Keeping its previous value is one defensible convention. A reseeding policy changes subsequent assignments and should be recorded.

**Worked centroid.** With observations $(1,3)$ and importance $(3,1)$, the weighted centroid is 1.5. Its normalized loss is 3. The ordinary mean 2 gives 4. The difference follows immediately from the excess-loss identity.

**Which units?** For the original decoded values,

$$\sum_i h_i(w_i-s_i c)^2=\sum_i h_i s_i^2(y_i-c)^2.$$

Thus the centroid for original-unit squared error uses weights $h_i s_i^2$. If the two observations above came from scale groups with $s=(1,2)$, the effective weights become $(3,4)$ and the centroid becomes $15/7$. Both 1.5 and $15/7$ are exact solutions to their respective problems. Normalization determines how strongly each group participates in fitting a shared dictionary.

[AAAC v2, §3.2, Eqs. 7–8](https://arxiv.org/pdf/2605.08692v2#page=3) uses activation energy and normalized weights. Its [Algorithm 1](https://arxiv.org/pdf/2605.08692v2#page=4) alternates assignments and entry updates, retaining the previous value when a weighted denominator vanishes. The original-unit variant above is a proposed control. When members of a selection group share one scale, multiplying that group's score by its common $s^2$ cannot change its selector for fixed tables. The factor still matters when multiple scale groups train a common entry.

**Worked selector.** For fixed tables, choose the selector minimizing

$$F_A(r)=\sum_{i\in A}h_i\min_{a\in\{0,\ldots,K-1\}}(y_i-T_r[a])^2.$$

Use $T_0=(0,1)$, $T_1=(0,3)$ and the same observations $(1,3)$. Under $T_0$ the second observation contributes $4h_2$. Under $T_1$ the first contributes $h_1$. At importance $(3,1)$ the second table wins 3 to 4. At $(5,1)$ the first wins 4 to 5. With independent selectors both observations could be stored exactly, at a higher selector cost. **Check 03** verifies these choices.

For fixed normalized observations and weights, exact reassignment followed by exact centroid updates cannot increase that normalized objective. Ties can produce several equally good assignments. Rounding a learned table to its storage dtype, imposing new scale constraints or changing a prefix can invalidate the monotonicity argument. Measure again after each such operation.

### 13.4 What a low-rank scale fit actually constrains

[LRQ v2, Eq. 2](https://arxiv.org/pdf/2407.11534v2#page=4) parameterizes a correction inside an exponential using a low-rank product plus row and column effects. Omitting a separate base scale, the idea can be written

$$S_{ij}=\exp\!\left((UV)_{ij}+r_i+c_j\right),\qquad
U\in\mathbb R^{m\times k},\quad V\in\mathbb R^{k\times d}.$$

An unrestricted matrix has $md$ learned entries. The displayed parameterization has $k(m+d)+m+d$ scalar parameters. That expression counts optimization variables before any removal of redundant degrees of freedom. It says nothing by itself about the representation saved at inference.

For a rank-one example use base two, equivalent to rescaling the log parameters by $\ln 2$. Set $r=c=0$ and take

$$
U=\begin{bmatrix}0\\1\end{bmatrix},\qquad
V=\begin{bmatrix}1&2\end{bmatrix},\qquad
UV=\begin{bmatrix}0&0\\1&2\end{bmatrix},\qquad
S=\begin{bmatrix}1&1\\2&4\end{bmatrix}.
$$

The log-scale product has rank one. The actual scale matrix has determinant 2 and rank two. **Check 04** verifies both determinants. A low-rank parameterization can share information during calibration without supplying a low-rank matrix multiply in a deployed kernel. Determine which quantities remain after export before adding the factors to a storage bill.

### 13.5 Why the rounder sees a different tensor

Return to one output row. Suppose the starting weights are $w=(a,b)$ and

$$H=\begin{bmatrix}1&\rho\\\rho&1\end{bmatrix},\qquad |\rho|<1.$$

The starting row may already contain a correction for earlier layers, as in [Chapter 6](ch06-cross-layer-error.md). Fix the first reconstructed value $q_1$. Completing the square in the full loss gives

$$
\begin{aligned}
L(q_1,q_2)
&=(a-q_1)^2+2\rho(a-q_1)(b-q_2)+(b-q_2)^2\\
&=(1-\rho^2)(a-q_1)^2+
\big[b+\rho(a-q_1)-q_2\big]^2.
\end{aligned}
$$

The second coordinate would optimally move to $v_2=b+\rho(a-q_1)$ if it were continuous. A sequential solver rounds that value. Its two pre-rounding values form the trajectory $v=(a,v_2)$. Its exact squared-error weights for this order are $d=(1-\rho^2,1)$. The raw diagonal of $H$ is $(1,1)$. Conditioning on the remaining freedom changes the first coefficient.

This is the two-coordinate case of the factorization in [Chapter 5, §2.5](ch05-gptq-lineage.md). If the algorithm takes nearest entries from a fixed book $G$, then

$$L(G)=\sum_j d_j\operatorname{dist}(v_j(G),G)^2,\qquad
\operatorname{dist}(x,G)=\min_{c\in G}|x-c|.$$

The dependence $v_j(G)$ matters. Changing a level can move every later value presented for rounding. A codebook fitted on the original row and a codebook fitted on the pre-rounding values solve different problems.

### 13.6 A refit that passes the frozen test and fails the replay

Use a symmetric two-entry book $G_s=\{-s,+s\}$ with $s>0$. For a nonzero fixed trajectory the optimal scale is

$$s(v)=\frac{\sum_j d_j |v_j|}{\sum_j d_j}.$$

This follows from the centroid formula applied to magnitudes. We use exact conditional weights $d$ and one tied scale to make the arithmetic transparent. The published method below permits free centroids and uses a different weighting approximation.

Set $\rho=1/2$, so $d=(3/4,1)$. For the starting row $(0.90,-0.41)$, the first scale is

$$s_1=\frac{0.75(0.90)+0.41}{1.75}=0.62.$$

The first reconstruction is $+0.62$, making the next input $-0.41+0.5(0.90-0.62)=-0.27$. The second reconstruction is $-0.62$. The complete loss is $0.75(0.28)^2+(0.35)^2=0.1813$.

Now fit the levels to $(0.90,-0.27)$. The new scale is $s_2=0.54$. On this frozen trajectory, loss falls to $0.75(0.36)^2+(0.27)^2=0.1701$. Restarting from the original weights changes the first reconstruction to $+0.54$. The compensated second input moves to $-0.23$. The actual loss is now

$$0.75(0.36)^2+(0.31)^2=0.1933.$$

The first pass should be retained for this layer objective. A second row gives the opposite outcome. **Check 05** verifies both using exact rational arithmetic and a second expression for the full quadratic.

| Starting row | First scale | Live second value | Refit scale | Replayed second value | First loss | Frozen refit loss | Replayed loss | Keep |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| $(0.90,-0.41)$ | 0.62 | −0.27 | 0.54 | −0.23 | 0.1813 | 0.1701 | 0.1933 | First |
| $(1.11,-0.20)$ | 0.59 | 0.06 | 0.51 | 0.10 | 0.4837 | 0.4725 | 0.4381 | Second |

There is a useful sufficient condition. Let $v,v'$ denote the two trajectories and let $\Phi(G_2\mid v)$ score the new grid on the old trajectory. The distance to a fixed finite set is 1-Lipschitz. Applying the triangle inequality in the weighted norm $\|x\|_d^2=\sum_j d_jx_j^2$ gives

$$\sqrt{L(G_2)}\leq\sqrt{\Phi(G_2\mid v)}+\|v'-v\|_d.$$

Consequently a drop in frozen root loss greater than the trajectory movement certifies improvement. In the first row the frozen root loss drops by about 0.013 while the movement is 0.04. The bound gives no certificate. Direct replay resolves the choice. This argument follows [2PTC v1, Proposition 1 and Eq. 7](https://arxiv.org/pdf/2612.37417v1#page=4).

### 13.7 Three meanings of a fresh grid

| Policy | Values used for fitting | When the grid becomes available |
|---|---|---|
| Static | Starting weights | Before any rounding |
| Group refresh | Current group after compensation from preceding decisions | At the group boundary |
| Trajectory refit | Pre-rounding values recorded during a complete sweep | Before restarting a second sweep |

The local [GPTQ implementation](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py), lines 106–143, updates an inner block copy while fitting dynamic ranges from the outer matrix. For several aligned groups within a block, the later fits can miss updates made inside that block. The [synthetic pilot](../research_opportunities/pilot/README.md) isolates this issue. Its grouped affine min–max comparison concerns the second row of the table. The fact that refreshing G32 changed many codes with little mean effect in that experiment is compatible with larger improvements from refitting a per-row learned book.

[2PTC v1, §4.2 and Algorithm 1](https://arxiv.org/pdf/2612.37417v1#page=5) computes the corrected starting weights once, records the first trajectory, refits and restarts. It uses the raw diagonal as a cheaper weighting rule. It compares actual layer losses after the rerun and keeps the original candidate on ties. This protects the measured layer objective. A held-out model evaluation is still required.

[Table 3](https://arxiv.org/pdf/2612.37417v1#page=8) compares three fitting targets under per-channel GPTQ. Each entry is a reported WikiText-2 perplexity mean over six models and three seeds.

| Index bits | Original weights | QEP-adjusted start | Recorded trajectory |
|---|---:|---:|---:|
| 2 | 21.646 | 17.462 | 14.645 |
| 3 | 6.264 | 6.261 | 6.210 |
| 4 | 5.630 | 5.627 | 5.607 |

For the gain attributable to moving the fit from corrected weights to the trajectory, compare the final two columns. At two bits their difference is 2.817 perplexity points. Comparing the first and last columns would also change the treatment of the starting weights in the fit.

The representation matters. [Table 19](https://arxiv.org/pdf/2612.37417v1#page=30) reports Llama-2-7B three-bit perplexity moving from 8.236 to 20.72 after the uniform-grid refit and from 6.202 to 6.178 with a learned book. The authors discuss a possible widening of uniform ranges and the instability of poor initial fits. Distinguish these by recording range changes, mass at the endpoints and per-layer acceptance for both approaches. A second pass costs fitting time even when no second book is retained.

## Chapter 14. What reaches the file?

### 14.1 Distinguish the alphabet, the slots and the complete layout

A ternary symbol takes one of three values. Its log-cardinality is $\log_2 3\approx1.585$. A fixed-width slot large enough for any trit requires two bits. Two ternary choices per scalar create nine ordered pairs, with log-cardinality $\log_2 9\approx3.170$. Storing them in two separate two-bit slots consumes four payload bits.

Log-cardinality is the maximum entropy of the alphabet. Actual entropy depends on the distribution. A variable-length code also needs a specified decoder, chunk boundaries and, where required, random-access metadata. A lower entropy estimate alone does not reduce the number of bytes read by a kernel that uses fixed slots.

Suppose the reconstruction is

$$\hat w_i=\alpha t_i+\beta u_i,\qquad
t_i,u_i\in\{-1,0,1\}.$$

The nine pairs need not produce nine distinct values. With $\alpha=\beta=1$ the possible sums are $-2,-1,0,1,2$. With $\alpha=1,\ \beta=1/4$ the three possible intervals centered on $-1,0,1$ are disjoint, and there are nine distinct values. An encoder that emits exactly the same number of bits for either choice pays for the ordered pairs even when values coincide.

[PTQTP v3, Eq. 16](https://arxiv.org/html/2509.16989v3) gives a concrete storage formula with two two-bit fields per weight and two FP16 scale values per group. Its [Table 2 reading](../research_notes/fast_methods/PTQTP.md) retains the dual-plane label used for accuracy reporting. To obtain a byte count, use the formula and an explicit packing scheme.

### 14.2 A group small enough to decode by hand

We choose eight weights, two scales and the following teaching layout. Every plane receives two bytes. The scales follow the planes, each in little-endian IEEE binary16. No header, alignment or bias field is included. This is the convention of the local [round-trip example](../research_opportunities/storage/round_trip.py) with a smaller group. It makes no assumption about a released checkpoint's byte order.

| Field | Values in scalar order | Bytes in file order |
|---|---|---|
| First plane $t$ | $-1,0,1,1,\ 0,-1,1,0$ | A4 61 |
| Second plane $u$ | $1,0,-1,1,\ 0,-1,1,-1$ | 86 21 |
| $\alpha$ | $1$ | 00 3C |
| $\beta$ | $1/4$ | 00 34 |

Encode a trit $t$ as the integer $t+1$. This uses codes 0, 1 and 2. Code 3 is reserved and the reader rejects it. Four symbols occupy a byte, with the first in the least significant pair of bits. If $z_j=t_j+1$ for $j=0,1,2,3$, then

$$B=z_0+4z_1+16z_2+64z_3,\qquad
z_j=\left\lfloor B/4^j\right\rfloor\bmod 4.$$

For the first four symbols, the integer codes are $(0,1,2,2)$. Their byte is $0+4+32+128=164$, or hexadecimal A4. The complete stream is

~~~text
A4 61 86 21 00 3C 00 34
~~~

Decoding gives

$$\hat w=(-0.75,0,0.75,1.25,0,-1.25,1.25,-0.25).$$

Its dot product with eight ones is 1. **Check 01** verifies the exact byte string, the reconstructed row, all $3^4=81$ valid four-symbol patterns and a malformed byte. A dot product alone would miss a permutation of the decoded row on that particular input.

The teaching group occupies eight bytes for eight scalars, or eight bits per weight. Half the bytes are scales. Increasing the group size reduces that share. With full groups of $G$ weights, $G$ divisible by four and the same layout,

$$B_{\text{group}}=2(G/4)+4,\qquad
b_{\text{stored}}=8B_{\text{group}}/G=4+32/G.$$

At $G=128$ the group occupies 68 bytes, giving 4.25 bits per weight. If each plane ends on a byte boundary and $G$ is not a multiple of four, replace $G/4$ by $\lceil G/4\rceil$. For a partly filled final group record whether the encoder pads it to full size.

### 14.3 The cost of sharing a dictionary

Consider $m$ rows of width $d$ with vectors of length $v$, $K$ entries in each dictionary, $B$ stored bits per vector index and $C$ resident dictionaries. Each centroid coordinate takes $p$ bits. Suppose rows of codes start on byte boundaries, dictionaries are tightly packed and $B$ is sufficient to identify any of the $K$ entries. Total bytes before scales and auxiliary fields are

$$
m\left\lceil\frac{B\lceil d/v\rceil}{8}\right\rceil
+\left\lceil\frac{CKvp}{8}\right\rceil .
$$

The inner ceiling counts a final partial vector. The outer row ceiling accounts for unused bits at row ends. A separate dictionary per table or group can require more alignment. If $d$ is divisible by $v$ and all fields are byte-aligned already, the rate simplifies to

$$b_{\text{stored}}=\frac Bv+\frac{CKvp}{md}.$$

For fixed $B$ and $v$, doubling the number of dictionaries doubles only the second term. If the number of entries grows as $K=2^B$, increasing the index by one bit adds $1/v$ bits per weight to the payload and doubles the book term. This makes sharing an important experimental variable even with a fixed vector length.

[GPTVQ v2, Algorithm 1](https://arxiv.org/pdf/2402.15319v2#page=5) distinguishes the vector dimensionality, centroid count and group size. In [Table 2](https://arxiv.org/pdf/2402.15319v2#page=8), the Llama-v2-7B row at the stated 2.125-bit rate gives WikiText-2 perplexities of 12.2, 7.77 and 7.18 for one-, two- and four-dimensional variants. The largest improvement is the first increase in dimension. For a new implementation, audit the physical grouping before attributing any difference to joint representation alone.

### 14.4 Three layouts at exactly 2,228,224 bytes

Return to the opening matrix. It contains $N=1024\cdot4096=4,194,304$ weights. The FP16 reference occupies 8,388,608 bytes. At group width 128 there are 32 groups per row and 32,768 groups in total. All three layouts below are specified examples. We count no biases, allocator rounding, framing or temporary workspace.

| Layout | Payload bytes | Other resident bytes | Total bytes | Effective bits/weight |
|---|---:|---:|---:|---:|
| Uniform scalar, four-bit codes, G128 | 2,097,152 | 131,072 | 2,228,224 | 4.25 |
| Two ternary planes, G128 | 2,097,152 | 131,072 | 2,228,224 | 4.25 |
| Two-dimensional VQ, 256 entries, 128 books | 2,097,152 | 131,072 | 2,228,224 | 4.25 |

**Uniform scalar.** Pack two unsigned codes per byte. Each group stores one FP16 step and one FP16 offset. The decoder computes $\hat w=sq+b$. There are four bytes per group beyond the codes. An implementation storing a four-bit zero point would have a different budget.

**Two planes.** Each plane occupies $N/4$ bytes and the two FP16 scales cost four bytes per group. The pair of trits creates at most nine scalar values per group. The uniform grid offers sixteen scalar positions, but the two placements and decoding operations differ.

**Two-dimensional VQ.** Each pair of adjacent weights within a row needs one byte to select a centroid. Give every eight consecutive output rows one shared dictionary. The dictionary is implicit in the row number, so no dictionary identifier is stored. Each has $256\cdot2\cdot2=1,024$ bytes of FP16 coordinates. The 128 dictionaries cost 131,072 bytes. This specific decoder has no additional per-group scale. With a different book per row, the book bill alone would reach 1 MiB.

The three methods have equal serialized size under these assumptions. A comparison using the same activation traces and error metric now asks a well-defined question about representation quality. A serving comparison additionally requires measurements of memory access, unpacking, reductions, latency and temporary buffers. A pair lookup and two small integer decodes can consume different time at the same byte count.

**Check 06** compares hand calculations to the [storage calculator](../research_opportunities/storage/account.py). Its arguments for the three payloads are shown below. The trit-pair log-cardinality is recorded separately from its physical slot.

~~~python
# Run in ptq/research_opportunities/storage with Python 3.10 or later.
from account import matrix
from math import log2

shape = (1024, 4096)
uniform = matrix(*shape, 4, group=128, scale_bits=16, zero_bits=16)
planes = matrix(*shape, log2(9), slot_bits=4, group=128, scale_bits=32)
vectors = matrix(*shape, 8, vector=2, books=128, entries=256)
for bill in (uniform, planes, vectors):
    print(bill.total_bytes, bill.report()["stored_bps"])
~~~

Here the calculator's zero-point field charges the offset bytes. The calculator counts fields without interpreting their numerical semantics. It aggregates a row of codes before alignment. For independent padding inside each plane and each group, account for any extra bytes explicitly. The [storage guide](../research_opportunities/storage/README.md) documents those conventions and a separate binary file check.

### 14.5 A selector can change the ranking and the bill

Use the same matrix with four-bit scalar indices, one FP16 scale per 128 weights, two shared tables of 16 BF16 entries and no separate offset. Table storage is just $2\cdot16\cdot2=64$ bytes. The activation-aware example in [AAAC v2, §3.2](https://arxiv.org/pdf/2605.08692v2#page=3) illustrates two selector policies.

| Selector policy | Index bytes | Scale bytes | Table bytes | Extra selector bytes | Total |
|---|---:|---:|---:|---:|---:|
| One selector per 128, using the scale sign bit | 2,097,152 | 65,536 | 64 | 0 | 2,162,752 |
| One selector per 16, separate packed stream | 2,097,152 | 65,536 | 64 | 32,768 | 2,195,520 |

The first policy requires positive scales and a decoder that extracts the sign bit before treating the remaining bits as the scale magnitude. The second policy uses $N/16$ additional bits. Any alignment per thread block or per row would need to be checked against the exported buffer. **Check 06** covers both totals.

On Llama-3.1-8B, [AAAC Table 2](https://arxiv.org/pdf/2605.08692v2#page=5) reports WikiText-2 perplexity 6.65 for AWQ, 6.68 with selection every 128 values and 6.56 with selection every 16. The ordering relative to AWQ changes with selector granularity. The byte counts above refer to the teaching shape. A full-model budget must count each actual projection, scale, dictionary and excluded tensor separately.

### 14.6 A result at actual cost versus a result at equal cost

A useful systems question is which method gives a more attractive pair of storage and error at its natural settings. A second question is which minimizes error under a common byte constraint. The first question can often be answered from published measurements. The second usually requires a sweep or a new fit.

[2PTC v1, Table 36](https://arxiv.org/pdf/2612.37417v1#page=40) compares two QEP + GPTQ recipes at their reported effective rates. The figures summarize six models and three seeds.

| Nominal index bits | Uniform G128 bits/weight | Uniform perplexity | Per-channel learned bits/weight | Learned with refit perplexity |
|---|---:|---:|---:|---:|
| 2 | 2.25 | 29.51 | 2.006–2.022 | 14.64 |
| 3 | 3.25 | 6.336 | 3.013–3.043 | 6.210 |
| 4 | 4.25 | 5.531 | 4.025–4.086 | 5.607 |

At two bits the learned recipe uses less storage and has lower mean perplexity. At four bits the smaller learned representation trades away some accuracy. The per-row dictionary formula explains the changing overhead. For one book with $2^b$ FP16 scalar entries per output row and width 4,096, its overhead is $16\cdot2^b/4096$, or 0.015625 at two bits and 0.0625 at four. A shorter row amortizes the book over fewer weights.

A ratio of mean perplexities and an average of paired relative changes answer different questions. For example, $14.64/29.51-1$ is about −50.4%. The paper reports a paired mean change of −32.2%. Averaging each pair's fractional change gives every pair equal weight. Dividing the two means gives greater weight to pairs with larger baseline perplexity. State which calculation produced the reported percentage.

### 14.7 From a single layer to a model budget

For each layer $\ell$ and candidate layout $j$, record its measured byte count $B_{\ell j}$ and an estimated cost $D_{\ell j}$ such as held-out output loss. A first model-level allocation uses

$$
\min_{z_{\ell j}\in\{0,1\}}\sum_{\ell,j} z_{\ell j}D_{\ell j}
\quad\text{subject to}\quad
\sum_j z_{\ell j}=1,\qquad
\sum_{\ell,j} z_{\ell j}B_{\ell j}\le B_{\max}.
$$

This assumes additive spending and additive error estimates. If a book is shared across layers, charge its storage once when at least one selected layer needs it. If an early quantization choice changes later inputs, the additive loss estimate may misrank complete models. Re-evaluate the selected candidates end to end.

A toy allocation shows why ranking upgrades by raw improvement can fail. After the baseline formats have been purchased, 32 KiB remain. Upgrade A costs 32 KiB and reduces the estimated loss by 7. B and C each cost 16 KiB and reduce it by 4. Picking the largest improvement first gives 7. Selecting B and C gives 8. **Check 07** enumerates all eight subsets. [Chapters 15–16](ch15-16-mixed-precision-and-sensitivity.md) develop sensitivity and the choice of allocation unit.

### 14.8 A replication exercise

1. **Fix the input.** Save a single projection, paired training and validation activations, row order and the exact starting weights. Include any inherited-error correction once. Keep a separate test split.
2. **Fit at equal storage.** Use the three layouts in §14.4. Match calibration tokens and report fitting time separately. For VQ record the centroid count, row-sharing rule and initialization seeds.
3. **Ablate compensation.** Within each compatible representation, compare a static fit and a refit on recorded pre-rounding values. Retain first-pass and replayed candidates. Log the frozen improvement, actual change and acceptance decision. Keep grouped range refresh separate.
4. **Decode the artifact.** Verify every code, scale and lookup table after reload. Compare decoded outputs with the simulated ones on several nonconstant inputs. Compute bytes from the file and the live device allocation.
5. **Evaluate the deployment question.** Report paired held-out errors and decode latency at the intended batch and context. A lower fitted loss that vanishes after reload suggests a layout or dtype issue. A benefit that survives reload but disappears on new inputs suggests poor transfer. A smaller layer loss that fails to help the final task calls for the cross-layer checks in Chapter 6.

The opening budget alone leaves the winner undetermined. We now have three feasible candidates, a decision rule for replayed fits and a way to tell whether a measured advantage survives the format that will actually be served.
