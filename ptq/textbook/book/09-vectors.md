# Vector and additive quantization

At two bits per weight a scalar quantizer has four choices for each number. For a pair of numbers the same budget buys sixteen choices. Must those sixteen points lie on a four-by-four grid?

## Core

### Which pair should the index select?

A vector quantizer stores $K$ vectors of length $g$ in a table $C$. One integer $c$ reconstructs a whole group as $C[c]$. With $K=2^B$, the index costs $B/g$ bits per weight. A learned table consumes extra space, so be explicit about how many groups share it.

Take the row $W=(1,2.5)$ and a two-entry table with vectors $(1,1)$ and $(3,3)$. The first is closer. Its squared distance is 2.25, against 4.25 for the other.

Now let the inputs be $(1,2)^\top$ and $(1,-2)^\top$. The target outputs are 6 and $-4$.

| Decoded row | Outputs | Mean squared error |
| --- | --- | ---: |
| (1, 1) | 3 and −1 | 9 |
| (3, 3) | 9 and −3 | 5 |

The best index changes. For input columns $X$, let $H=XX^\top/n$ and let $E=W-U$ be the error in a reconstructed row. The correct score for mean squared output error is

$$\|EX\|_2^2/n=EHE^\top.$$

Here $H$ is diagonal with entries 1 and 4. The second coordinate matters four times as much. Even the best table can serve the wrong objective if its lookup uses the wrong distance.

### Fit a table and check its assignments

Start with Euclidean distance and a matrix `V` containing one training vector per row. Initialize `C` from distinct training examples. One Lloyd iteration assigns the examples to centers and replaces each occupied center by its cluster mean. This PyTorch reference keeps empty centers unchanged.

```python
def step(V, C):
    V, C = V.float(), C.float()
    dist = (V[:, None] - C[None]).square().sum(-1)
    c = dist.argmin(dim=1)
    sums = torch.zeros_like(C).index_add_(0, c, V)
    count = torch.bincount(c, minlength=len(C))[:, None]
    new = sums / count.clamp_min(1)
    return c, torch.where(count > 0, new, C)
```

At fixed assignments the mean minimizes the squared error. At fixed centers choosing the nearest entry cannot increase it. Alternate until the gain stalls. Reassign once after converting centers to their exported precision. Track empty entries and try several initializations. For large tables, tile both axes of the distance calculation and keep running minima with deterministic tie breaking.

For multiple groups in a row, even a careful local distance can fail. If $e$ is its current error and replacing one entry adds a zero-padded row $\delta$ to that error, the change in loss is

$$2\delta H e^\top+\delta H\delta^\top.$$

The first term sees errors outside the group. For a small reference, compare each such update against direct evaluation of the complete output. This also detects a reversed sign when the update is stored as a change to $U$.

## Methods

### VPTQ and the direction of a vector

A matrix with $m$ outputs and $d$ inputs offers two natural ways to cut vectors. A horizontal vector spans several input features in one row. A vertical vector spans several output rows in **one input column**. VPTQ uses the second arrangement. It can replace the scalar rounding operation inside a column-by-column error compensation loop.

Consider an isolated error $v-C[c]$ in column $j$ across several outputs. Its mean squared contribution, summed over outputs, is

$$H_{jj}\|v-C[c]\|_2^2.$$

A positive multiplier leaves the nearest-center decision unchanged. It does affect how examples from different columns vote when fitting the table. Give training vector $v_i$ from column $j(i)$ weight $a_i=H_{j(i)j(i)}$. For an occupied cluster $S$ with positive total weight use

$$C_{\mathrm{new}}=\frac{\sum_{i\in S}a_i v_i}{\sum_{i\in S}a_i}.$$

Modify the previous loop by accumulating weighted vectors and total weight. Treat a zero-total cluster as empty. In a sequential pass, choose entries for the **current** column and propagate the resulting residual to columns still free. The diagonal weights are an initialization proxy for the cost after those later corrections.

VPTQ also fits a smaller table to residual vectors. A second index can refine the first reconstruction. This adds another lookup and a sum, and changes the index packing.

See [VPTQ, p. 3, Eq. 2](https://arxiv.org/pdf/2409.17066v2#page=3), [p. 4, Algorithm 1](https://arxiv.org/pdf/2409.17066v2#page=4) and [pp. 5–6, Sections 3.2.1–3.2.2](https://arxiv.org/pdf/2409.17066v2#page=5).

### AQLM and the cost of an early decision

Suppose the target is 4. One table offers 0 or 5 and another offers 0 or 4. A residual encoder chooses 5, then looks up the remaining $-1$ and gets 0. The reconstruction misses by one. Choosing 0 first allows an exact answer.

AQLM represents a horizontal group in output row $r$ as

$$u=s_r\sum_{k=1}^M C_k[c_k].$$

With two 256-entry tables, up to 65,536 sums are available from 512 stored vectors. Finding the best sum becomes a search problem. Residual clustering gives an initial solution. The additive search can revisit earlier choices while the others remain active.

For a reference beam search, start with one complete assignment for a row. Visit one group and one table at a time. For each surviving assignment try every replacement index, leaving all other indices fixed. Score the full row using the loss difference above. Keep the best $b$ distinct configurations. With $b=1$ a move that helps only after another change can be lost. Test small cases by exhaustive enumeration.

For fixed indices and fixed scales, the output is linear in the table entries. The resulting least-squares problem permits gradient updates. Alternate these with index search, then evaluate block-level tuning separately.

See [AQLM, p. 4, Eq. 3](https://arxiv.org/pdf/2401.06118v4#page=4) and [p. 6, Algorithm 1](https://arxiv.org/pdf/2401.06118v4#page=6). Compare [residual initialization, lines 339–350](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L339-L350) with [the cross-group term, lines 220–263](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L220-L263).

### QuIP# and a fixed lattice

A third approach changes the distribution of vectors so one fixed table can serve many layers. QuIP# mixes coordinates with randomized Hadamard transforms and uses a codebook derived from the eight-dimensional $E_8$ lattice. The aim is to present the same compact family of roughly spherical weight clouds to the encoder.

At the nominal two-bit rate, E8P represents eight coordinates with a 16-bit index. An explicit table of 65,536 eight-dimensional FP16 vectors takes 1 MiB. A structured decoder can exploit symmetries among vectors. When implementing one, enumerate all 65,536 indices against a reference decoder. Verify index order, signs and normalization before testing nearest-neighbor assignment.

How much does the geometry buy? [QuIP#, §6.4, Table 4](https://arxiv.org/html/2402.04396v2#S6) reports this sequence for Llama 2 7B on WikiText-2 with context length 4,096. Lower perplexity is better.

| Configuration | Two bits | Four bits |
| --- | ---: | ---: |
| Hadamard variant without E8 or tuning | 11.2 | 5.29 |
| Add lattice coding | 8.22 | 5.22 |
| Add tuning | 6.19 | 5.19 |

At two bits, substantial improvement follows the change of codebook and another substantial improvement follows tuning. Crediting the entire difference to the table overstates its effect.

[Appendix D, Algorithm 5](https://arxiv.org/html/2402.04396v2#A4) describes fitting block outputs as matrices are compressed, freezing compressed weights and fitting logits with remaining parameters. The [local reading notes](../../research_notes/discovery/QuIP-sharp.md) record the separate Hessian and tuning sample budgets.

### Refitting changes the next lookup

An encoder with feedback moves the data on which the table is fitted. Consider a one-dimensional table with entries $\pm s$ shared by two weights $(0.90,-0.41)$. Let $H$ have unit diagonal and both off-diagonals equal to $0.5$. For row errors $e_1,e_2$, complete the square.

$$EHE^\top=0.75e_1^2+(e_2+0.5e_1)^2.$$

After rounding the first weight, present $-0.41+0.5e_1$ to the second lookup. For an initial magnitude use the weighted mean of the original magnitudes, $(0.75\times0.90+0.41)/1.75=0.62$. The second lookup sees $-0.27$.

Refit on the two values actually presented to the table. The new mean is $(0.75\times0.90+0.27)/1.75=0.54$. It improves the objective on those saved values. Now restart the encoder.

| Calculation | Magnitude | Second lookup input | Loss |
| --- | ---: | ---: | ---: |
| First pass | 0.62 | −0.27 | 0.1813 |
| Rescore saved inputs | 0.54 | −0.27 | 0.1701 |
| Replay from original | 0.54 | −0.23 | 0.1933 |

The signs never change. The first residual grows, moving the second input. Keep the original table. A Lloyd update guarantees improvement or equality for fixed data. Replaying tests whether the improvement survives feedback.

[2PTC, §4, Proposition 1 and §4.2](https://arxiv.org/pdf/2612.37417v1#page=5) studies this distinction for trajectory-based refitting. The [local reading notes](../../research_notes/fast_methods/2PTC.md) describe its acceptance rule. The small calculation here also applies to a pair of coordinates embedded in a larger table.

### From index rate to a running kernel

For a matrix with $m$ rows and width $d$ divisible by $g$, assume $M$ shared FP16 tables of $2^B$ vectors of length $g$ and one FP16 scale per output row. With tightly packed indices the rate in bits per weight is

$$\frac{MB}{g}+\frac{16M2^B g+16m}{md}.$$

For $m=28{,}672$, $d=8{,}192$, $g=8$, $M=2$, $B=8$, the rate is about 2.00223. The tables together occupy 8 KiB. With two 32-bit working indices per group, the indices alone use eight bits per weight. Verify the packed artifact. See [AQLM, p. 18, Eq. 10](https://arxiv.org/pdf/2401.06118v4#page=18), [the working dtype, line 52](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L52) and [the bit estimator, lines 256–281](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L256-L281).

Check which kernel consumes the artifact. The [VPTQ dispatcher, lines 188–274](https://github.com/microsoft/VPTQ/blob/942c3151026c26a5fae62807c65c630ff19e3893/vptq/ops/quant_gemm.py#L188-L274) takes a specialized matrix-vector path when CUDA operations are installed and there are fewer than three flattened input rows. Otherwise it reconstructs the weight and calls a dense linear operation.

Benchmark one, two and three rows before measuring longer prompts. Compare peak memory and output agreement against a dense decode of the same indices. Include a nontrivial input permutation and residual entries. A discontinuity at three rows can come from dispatch. Profiling will tell you whether the table is being queried inside the multiplication or expanded in advance.

## Future work

### Which layers can share a table?

The rate formula makes sharing look especially attractive for small matrices. Yet a table entry is valuable only if it represents vectors the model actually needs. Two projections can have similar weight histograms while using different directions in their input second moments. When does sharing cost more in distortion than it saves in bytes?

Take a family of same-shaped projections across blocks. Fix vector orientation, group length and index width. Compare private tables, one pooled table and clusters of layers sharing a table. Form clusters once by normalized weight statistics and once by **transfer loss**. For the latter, give each layer another layer’s fitted table, refit only its scale and indices, and measure the increase in held-out local loss. Use a selection split for clustering.

Run two experiments. First keep the indices at the same rate to isolate the cost of sharing. Then spend the saved bytes on a small residual table for the hardest layers. Include table identifiers, padding and the precision of fitted scales. Match optimization work per training vector and report total search cost.

If pooling works after Hadamard mixing but fails before it, test whether simple row normalization closes the same gap. If transfer-based clusters generalize across domains, the relevant compatibility may be geometric even when weight histograms agree. Test on a second checkpoint before committing to a permanent grouping rule.

Finally time the exported representation. Sharing only helps cache reuse if related lookups occur close together. A smaller resident table need not reduce traffic between widely separated blocks.

### Can a refit anticipate its own feedback?

The replay example raises an optimization question. Can we account for the motion of future lookup inputs cheaply enough to improve on [2PTC’s second-pass test](https://arxiv.org/pdf/2612.37417v1#page=5)?

Separate two effects. Within a region of fixed indices, changing a table entry alters every reconstruction that uses it. Across a nearest-neighbor boundary, the encoder can also choose a different index. The example fails entirely within one region. This suggests a controlled alternative to fitting saved intermediate values.

Freeze the first pass’s indices and scales. Optimize the original output loss directly in table space, using a few gradient steps as in the continuous phase of [AQLM](https://arxiv.org/pdf/2401.06118v4#page=6). Compare with the saved-input centroid update, interpolating both proposals toward the starting table by the same candidate fractions. For each proposal score the frozen indices, then replay the sequential encoder. Keep the same replay budget and report total fitting time.

Track the fraction of changed assignments, the first column where a change occurs and the distance gap between its two best candidates. If most rejected proposals retain the original indices, investigate optimizer precision, damping and mismatched loss functions. A true decrease in original output loss with identical decoded assignments and unchanged scales must survive that replay.

If early assignment changes predict rejection, try limiting the update by the smallest gaps in an initial prefix. Compare with equally small uniform steps. Count accepted improvements on held-out documents as well as calibration data. Excessively conservative steps can make the acceptance rate look excellent while achieving almost nothing.
