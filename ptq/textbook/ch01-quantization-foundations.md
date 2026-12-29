# Chapter 1. From a floating-point row to a working quantized layer

Take four weights, $(-1,-0.4,0.25,2)$. You are allowed two bits per weight. What does the layer compute after compression, how much memory will it use, and how do you know whether it is any good?

The answers depend on three decisions. A **representation** defines which values can be stored. A **fitting rule** chooses a representation for the pretrained model. An **evaluation protocol** determines whether that choice works on the intended workload. We will follow the same row through all three decisions and then show why a better approximation of the weights can produce a worse approximation of the layer.

All small examples are constructed for this chapter. The [numerical checks](../research_notes/check_ptq_math.py) use NumPy and fixed inputs. Page references point to the local PDF versions in the [source index](../inbox/source-index.csv).

## 1. What post-training quantization changes

A pretrained network supplies the weights and the reference behavior. Post-training quantization, or PTQ, converts some of those weights or intermediate tensors to a lower-precision representation. The term covers a range of procedures in this collection.

| What the fitting procedure can see | Example | Decision being made |
|---|---|---|
| Weights alone | Direct min–max rounding | Choose a scale and code for each weight |
| Weights and representative inputs | [GPTQ](https://arxiv.org/pdf/2210.17323v2), pp.3–6 | Use input correlations to compensate for an already fixed weight |
| A small sample of intermediate activations | [AWQ](https://arxiv.org/pdf/2306.00978v6), p.5, Eq. 5 | Rescale channels to change which weights receive finer resolution |
| Dense and quantized block outputs | [OmniQuant](https://arxiv.org/pdf/2308.13137v3), p.7, lines 698–706 | Fit clipping thresholds and, in selected configurations, equivalent transformations |
| Tokens arriving during inference | [KIVI](https://arxiv.org/pdf/2402.02750v2), pp.5–6 and Appendix A | Decide when and along which axis to compress cached keys and values |

Some procedures use gradients during calibration. To characterize a method precisely, name the trainable variables, the objective, the data and the number of optimization steps. A model whose clipping bounds were fitted by gradient descent on 128 segments has a different fitting cost from one converted using a single pass over weights.

### Precision labels are shorthand

- **W4A16** usually describes four-bit weight codes and 16-bit activations. It leaves the metadata, layer exceptions, accumulator and weight dequantization path unspecified.
- **W4A4** adds four-bit activation quantization. The axis and time at which activation scales are fitted become important.
- **G128** normally means that 128 scalar weights share a set of quantization parameters. Say which axis is grouped. A group can also mean a collection of layers sharing a bit width or a collection of output channels sharing a curvature estimate.
- **KV2** refers to a two-bit payload for cached keys and values. A cache can simultaneously contain packed values, scales, minima, outlier entries and recent tokens in high precision.

A useful experiment record spells out each of these choices. Section 8 gives a compact example.

## 2. Specify the grid before rounding

Let $b$ denote the number of bits in a scalar code. A common unsigned affine grid uses integers $q\in\{0,\ldots,2^b-1\}$, positive step $\Delta$ and integer zero point $z$. We store $q$ and reconstruct

$$\hat w=\Delta(q-z).$$

The value represented by code zero is $-\Delta z$. Real zero has code $z$. These are different quantities whenever $z\ne0$.

One concrete grid uses a range enclosing zero. For a group of weights $w_j$, define

$$a=\min(0,\min_j w_j),\qquad u=\max(0,\max_j w_j),\qquad M=2^b-1.$$

For $u>a$, set

$$\Delta=\frac{u-a}{M},\qquad z=\operatorname{clip}\!\left(\operatorname{round}(-a/\Delta),0,M\right),$$

$$q_j=\operatorname{clip}\!\left(\operatorname{round}(w_j/\Delta)+z,0,M\right).$$

We use nearest rounding with ties to even. The all-zero case uses $\Delta=1$, $z=0$ and all-zero codes in our example. This convention avoids division by zero. Alternative choices of positive scale also reconstruct an all-zero group exactly.

The local [GPTQ quantizer](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py), lines 6–10 and 55–76, uses the same asymmetric min–max pattern. For an all-zero row it fits the range $[-1,1]$ instead, which at two bits gives $\Delta=2/3$ and $z=2$ while still decoding the original row exactly. It matters where an implementation rounds. With $w/\Delta=0.5$ and $z=1$, rounding the sum gives 2. Rounding first and then adding the zero point gives 1.

### A two-bit row by hand

The opening row has $a=-1$, $u=2$, $M=3$, $\Delta=1$ and $z=1$. The representable values are $-1,0,1,2$.

| Original $w$ | Rounded $w/\Delta$ | Stored code $q$ | Decoded $\hat w$ | $(w-\hat w)^2$ |
|---:|---:|---:|---:|---:|
| −1.00 | −1 | 0 | −1 | 0 |
| −0.40 | 0 | 1 | 0 | 0.1600 |
| 0.25 | 0 | 1 | 0 | 0.0625 |
| 2.00 | 2 | 3 | 2 | 0 |
| **Sum** | | | | **0.2225** |

The mean squared weight error is $0.2225/4=0.055625$. For input $(1,1,1,1)^\top$ the dense dot product is $0.85$, the decoded dot product is $1$, and the squared output error is $0.0225$. Two errors of opposite sign partially cancel. The input $(0,1,-1,0)^\top$ changes the sign of their interaction. The two outputs are $-0.65$ and $0$, giving squared output error $0.4225$. The codes have stayed fixed.

### Symmetric grids

One symmetric convention uses integers from $-M_s$ to $M_s$ with $M_s=2^{b-1}-1$ and $\Delta=\max_j |w_j|/M_s$ for a nonzero group. At eight bits this gives $-127,\ldots,127$ and leaves one signed code unused. [SmoothQuant](https://arxiv.org/pdf/2211.10438v7) p.2, Eq. 1 presents this absmax rule. Some kernels use the entire signed integer range. Record the actual endpoints when checking a reproduction.

The symmetric formula needs a special convention at one bit because $M_s=0$. A binary weight model may use $\{-s,+s\}$ with a fitted scale, leaving no exact zero unless $s=0$. A ternary format can explicitly include zero. These choices have different error behavior and packing requirements.

### Clipping and the half-step argument

Inside a nearest-rounding grid, each scalar error has magnitude at most $\Delta/2$. A value outside the outer representable interval may have much larger error. Rounding the zero point can itself shift both endpoints, so check the actual decoded interval $[-z\Delta,(M-z)\Delta]$.

A common approximation models the residual as uniform on $[-\Delta/2,\Delta/2]$. Integrating $e^2$ gives variance $\Delta^2/12$ for a zero-mean uniform residual. This approximation requires suitable residual statistics. At a small bit width, many elements can share one code, extrema determine the fitted step, and clipping creates structured bias. Compute the actual errors whenever the tensor is available.

## 3. Group size trades distortion against metadata

Split the opening row into two groups. The first has range $[-1,0]$, step $1/3$ and zero point 3. The second has range $[0,2]$, step $2/3$ and zero point 0. The decoded row becomes

$$\hat w_{\text{grouped}}=(-1,-1/3,0,2).$$

Only one decoded value changed. The squared weight error falls to approximately $0.066944$. The two groups now require two sets of parameters. Test 01 reproduces the values.

For $N$ scalar values in full groups of $g$ and a scale of $b_s$ bits plus a zero point of $b_z$ bits per group, the logical rate is

$$b_{\mathrm{eff}}=b+\frac{b_s+b_z}{g}.$$

For independent groups within each row of a $d_{\mathrm{out}}\times d_{\mathrm{in}}$ matrix, the metadata count is $d_{\mathrm{out}}\lceil d_{\mathrm{in}}/g\rceil$. If the final group is padded to a full payload, account for that padding separately.

**Worked storage comparison.** Suppose four-bit codes, one 16-bit scale and one four-bit zero point per group, tightly packed. Ignore row alignment and any model tensors outside this matrix. A $4096\times4096$ matrix has 16,777,216 weights. Its FP16 payload is 32 MiB.

| Group size | Bits per weight | Payload | Metadata | Total | FP16 bytes divided by total |
|---:|---:|---:|---:|---:|---:|
| 32 | 4.625 | 8 MiB | 1.25 MiB | 9.25 MiB | 3.46× |
| 128 | 4.15625 | 8 MiB | 0.3125 MiB | 8.3125 MiB | 3.85× |
| 4,096 | 4.0048828125 | 8 MiB | 0.009765625 MiB | 8.009765625 MiB | 4.00× rounded |

A four-bit zero point is a specification for this example. A real kernel may store 16-bit scaled offsets instead. The [AQLM storage calculation](https://arxiv.org/pdf/2401.06118v4), p.18, Eq. 10, adds dictionary entries and index bits. [Chapter 12](ch12-vector-quantization.md) develops that accounting. [Chapters 19–20](ch19-20-activation-and-kv-cache.md) apply the same reasoning to a growing KV cache.

The same model has several valid size measures. Count the bits in the mathematical representation, the bytes of the actual serialized tensors, the persistent device allocation after loading, and peak workspace during fitting or inference. A simulation can achieve good accuracy while retaining floating-point weights in memory.

## 4. The objective that changes a rounding decision

Use token columns throughout. A linear layer has weights $W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$ and calibration inputs $X\in\mathbb R^{d_{\mathrm{in}}\times n}$. Let $E=W-\hat W$ and define $H=XX^\top$. The output error on those tokens equals

$$\mathcal L=\|EX\|_F^2=\operatorname{tr}(EHE^\top)=\sum_i e_iHe_i^\top,$$

where $e_i$ is row $i$ of $E$. The first equality after $\|EX\|_F^2$ follows by expanding $\operatorname{tr}((EX)(EX)^\top)$. The last follows by summing diagonal entries. Every step is exact for a linear layer with fixed inputs. Calling this quantity a proxy refers to using it in place of the downstream task loss.

Three conventions appear in the papers. $XX^\top$ is the matrix in this quadratic. $2XX^\top$ is its row Hessian. $XX^\top/n$ is the empirical raw second moment per token. Multiplying the entire fitting objective by a positive constant leaves its minimizer unchanged. A fixed absolute regularization coefficient or a threshold measured in units of that objective also needs to be rescaled.

### Enumerate a two-weight example

[AdaRound](https://arxiv.org/pdf/2004.10568v2) p.2, Eqs. 7–8 uses a two-coordinate example to isolate the off-diagonal term. Here is a version with an explicit calibration matrix and every candidate listed. Let

$$w=(0.44,0.42),\qquad X=\begin{bmatrix}1&0\\0.8&0.6\end{bmatrix},\qquad H=\begin{bmatrix}1&0.8\\0.8&1\end{bmatrix}.$$

Use a fixed binary grid $\{0,1\}$ for each coordinate. For $e=w-\hat w$, the layer error is $e_1^2+e_2^2+1.6e_1e_2$.

| Decoded row | Squared weight error | Cross term | Squared output error |
|---|---:|---:|---:|
| $(0,0)$ | **0.3700** | +0.29568 | 0.66568 |
| $(0,1)$ | 0.5300 | −0.40832 | 0.12168 |
| $(1,0)$ | 0.4900 | −0.37632 | **0.11368** |
| $(1,1)$ | 0.6500 | +0.51968 | 1.16968 |

Nearest rounding picks the first row. The layer objective prefers the third because the off-diagonal term nearly cancels the additional weight error. For $(0.10,0.08)$ on the same inputs, nearest rounding wins both criteria. Correlations create an opportunity for a different decision. Whether that opportunity matters depends on the weight and its grid. Test 02 checks both rows.

When $H$ is diagonal, fixed independent grids yield a sum of independent weighted squares. Every positive diagonal entry preserves the corresponding nearest-rounding decision. A zero diagonal indicates that the feature is absent on these calibration samples. It says little about whether that feature will occur in production. A shared scale, a shared codebook, or a global bit budget can couple decisions even with diagonal $H$.

### One step of continuous compensation

Force the first weight to zero and temporarily allow the second to vary continuously. For the change $\delta=\hat w-w$ with $\delta_1=-0.44$, minimizing $\delta H\delta^\top$ gives $\delta_2=-0.8\delta_1=0.352$. The intermediate row is $(0,0.772)$, with squared output error $0.069696$. Rounding the remaining coordinate to 1 gives $(0,1)$ and error $0.12168$.

The exact continuous correction lowered the loss for that fixed first decision. The final discrete result still trails the best enumerated row by $0.008$. This separates the accuracy of an individual constrained update from the quality of a sequence of irreversible decisions. Test 03 verifies the intermediate correction. [Chapter 4](ch04-obs-second-order.md) derives the general constrained step, and [Chapter 5](ch05-gptq-lineage.md) explains how a shared column order permits efficient implementations.

## 5. What activation quantization adds

Suppose $\hat X$ is the input used by the deployed layer. Algebra gives two useful decompositions,

$$WX-\hat W\hat X=(W-\hat W)X+\hat W(X-\hat X)$$

$$\phantom{WX-\hat W\hat X}=(W-\hat W)\hat X+W(X-\hat X).$$

The first evaluates weight error at the original inputs. The second evaluates it at the deployed inputs. Squaring the norm requires a cross term in either form. For $w=0.6$, $\hat w=1$, $x=1.4$, $\hat x=1$, the first decomposition gives $-0.56+0.4=-0.16$. Squaring the total gives $0.0256$. Summing the component squares would give $0.4736$. Test 13 checks this example.

This distinction appears twice in practice. Quantizing an activation directly changes the operand. Quantizing an earlier block changes the input seen by later blocks even if their activation dtype remains FP16. [Chapter 6](ch06-cross-layer-error.md) separates those effects.

## 6. Why equivalent transformations matter

For any invertible diagonal matrix $D$, $WX=(WD)(D^{-1}X)$. A quantizer fitted to $WD$ often chooses different grids. Quantizing both sides makes it possible to trade activation range against weight range.

Write $a_j=\max_t|X_{jt}|$, $w_j=\max_i|W_{ij}|$ and $s_j=D_{jj}$. [SmoothQuant](https://arxiv.org/pdf/2211.10438v7) p.4, Eq. 4 chooses $s_j=a_j^\alpha/w_j^{1-\alpha}$. For positive maxima and no floors, the transformed maxima are $(a_jw_j)^{1-\alpha}$ for inputs and $(a_jw_j)^\alpha$ for weights. With $a=(2,8)$ and $w=(3,1)$, the two tensor maxima are $(8,1)$ at $\alpha=0$, $(\sqrt8,\sqrt8)$ at $\alpha=1/2$ and $(1,8)$ at $\alpha=1$. All three products are 8. Outputs can still have different errors because the distribution within each grid and the grouping axes differ.

The ability to absorb a scale into neighboring operations determines its execution cost. An activation with several downstream consumers needs consistent compensation in every affected weight matrix. [Chapters 7–8](ch07-08-outliers-and-equivalent-transforms.md) develop the transform and fusion rules. Test 07 verifies the range example.

## 7. How to read a result table

[GPTQ](https://arxiv.org/pdf/2210.17323v2) p.7, Table 3, lines 546–612 reports the following WikiText-2 perplexities. These are selected entries from one table, with lower values preferred. The setup on p.6, lines 424–443 uses asymmetric per-row min–max grids and 128 C4 calibration segments of 2,048 tokens.

| OPT size | FP16 | Four-bit nearest | Four-bit GPTQ | Reduction relative to nearest, in PPL points |
|---|---:|---:|---:|---:|
| 6.7B | 10.86 | 12.10 | 11.39 | 0.71 |
| 66B | 9.34 | 110 | 9.55 | 100.45 |
| 175B | 8.34 | 10.54 | 8.37 | 2.17 |

The 66B checkpoint dominates an arithmetic average of those improvements. Report individual checkpoints. If a single language-modeling summary is needed, first match the scored tokens and consider differences in mean negative log-likelihood, $\log(\mathrm{PPL}_1/\mathrm{PPL}_2)$. [Chapter 24](ch24-evaluation.md) explains the denominator and why two evaluations can score different targets despite sharing a benchmark name.

Several implementation choices can change the comparison. In the local [OPT evaluator](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py), lines 182–193, the nearest branch fits per-row grids even if a group size was supplied for GPTQ. A comparison of grouped GPTQ against that path tests two changes. Use matching groups to isolate the solver.

## 8. A minimal reproducible experiment record

A first experiment can be small enough to audit by hand. Here is the complete specification for Section 4.

| Field | Recorded value |
|---|---|
| Source and scope | Synthetic, one linear output row, two inputs, two calibration columns |
| Original weights and inputs | $w=(0.44,0.42)$ and the matrix printed in Section 4 |
| Feasible set | Cartesian product of $\{0,1\}$, fixed, no fitted metadata |
| Reference | Dense $wX$ on those two inputs |
| Methods | Independent nearest rounding, all four rows, continuous correction then rounding |
| Selection metric | Sum of squared output errors over both tokens, lower preferred |
| Result | 0.66568 for nearest, 0.11368 for exhaustive selection, 0.12168 for the stated sequential decision |
| Independent checks | [Tests 02 and 03](../research_notes/check_ptq_math.py) |
| Scope limit | Calibration error only. No task, held-out data, packed kernel or latency measurement |

For a real model, add the exact checkpoint and tokenizer revision, calibration sample identifiers, held-out split, sequence policy, layer exclusions, scale and zero-point dtypes, packing details, random seeds, hardware, workload and timing scope. Retain the results for every seed and the observed byte counts. The [paper and code comparison](../research_notes/paper_code_discrepancies.md) gives examples of settings whose defaults vary across entry points.

## Exercises with checks

1. **Change the input.** For the opening row, use $x=(0,1,1,0)^\top$. The common-grid error is $(-0.4+0.25)^2=0.0225$. The grouped-grid error is $(-1/15+1/4)^2\approx0.03361$. A better weight approximation can raise output error on one token.
2. **Change the metadata.** Replace the four-bit zero point in the G128 example by a 16-bit offset. The rate becomes $4+32/128=4.25$ bits and the matrix takes 8.5 MiB. This leaves the payload width unchanged.
3. **Change the correlation.** Replace $H_{12}=H_{21}=0.8$ by $\rho$. For the row $(0.44,0.42)$ the difference in loss between $(1,0)$ and $(0,0)$ is $0.12-0.84\rho$. The decision between these two rows changes at $\rho=1/7$. This is a comparison of two feasible points, so checking the remaining candidates is still necessary for a global statement.
4. **Change the measurement.** Evaluate perplexity on segments of length 2,048 with the first position omitted. Each complete segment gives 2,047 scored targets. An input-count budget and a scored-target budget are different quantities.
