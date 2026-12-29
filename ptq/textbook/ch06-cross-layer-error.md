# Chapter 6. When the input to a layer has already changed

A three-layer network maps the number 1 to 4. Each layer has a single weight and no bias or nonlinearity. The weights are $1.3,\ 2,\ 20/13$. You must replace each with one of the four numbers $0,1,2,3$.

One approach rounds each weight to the nearest value. Another chooses the weight that makes the current output as close as possible to the corresponding output in the original network. The second approach sees the actual input coming from its already compressed prefix.

| After layer | Original network | Nearest weights | Closest current output |
|---|---:|---:|---:|
| Input | 1 | 1 | 1 |
| 1 | 1.3 | 1 | 1 |
| 2 | 2.6 | 2 | 3 |
| 3 | **4** | **4** | **3** |

At layer 2, a value of 3 is closer to 2.6 than 2 is. At layer 3, however, the stream that chose 3 can only produce $0,3,6,9$. The stream that chose 2 can produce $0,2,4,6$. The earlier error made the final target reachable.

This example, reproduced by [test 22](../research_notes/check_ptq_math.py), will guide the chapter. We need to know which part of an inherited error can be corrected, what the correction costs, and when a smaller local error helps downstream.

## 1. Three targets for the same layer

Let a dense linear layer have weights $W\in\mathbb R^{m\times d}$. Collect the same $n$ tokens on two paths. Let $X\in\mathbb R^{d\times n}$ be the densely computed layer inputs and $Z\in\mathbb R^{d\times n}$ be their counterparts after the prefix has been quantized. The sampled dense target is $Y=WX$. Use $U$ for a candidate weight matrix and $\mathcal Q$ for the set of representable matrices.

| Calibration objective | What it measures | What it leaves unconstrained |
|---|---|---|
| $\lVert(W-U)X\rVert_F^2$ | Weight perturbation on the original inputs | Changed input distribution after earlier layers are quantized |
| $\lVert(W-U)Z\rVert_F^2$ | Weight perturbation on the inputs the compressed model actually receives | Difference between the original and compressed prefixes |
| $\lVert WX-UZ\rVert_F^2$ | Departure from the original layer output on paired tokens | The effect on later layers, logits or tasks |

The second objective is a natural choice when earlier layers are already compressed and a solver uses their activations. [GPTQ](https://arxiv.org/pdf/2210.17323v2) p.6, lines 433–440 describes replaying each quantized transformer block to generate the next block's inputs. Within-block sequencing is a separate choice.

The third objective is usually called **asymmetric reconstruction**. The word *asymmetric* here concerns the two activation paths. A weight quantizer with a symmetric integer grid may use this objective. [AdaRound](https://arxiv.org/pdf/2004.10568v2) p.5, Eq. 25 includes the activation function and a rounding regularizer. [GPTAQ](https://arxiv.org/pdf/2504.02692v3) p.3, Eqs. 4–9 treats a linear layer. [QEP](https://arxiv.org/pdf/2504.09629v3) p.5, Eqs. 3–5 derives a continuous weight correction followed by another quantization problem.

### Pairing is part of the objective

The two streams must see the same token order, masks, positions and model mode. For the second objective, one can accumulate $ZZ^\top$ without retaining the dense path. For the third, a permutation of only one stream can change its cross-moment while leaving $ZZ^\top$ unchanged. A pipeline combining unrelated examples from two activation caches can therefore pass every shape check and still solve the wrong problem.

## 2. The exact decomposition

Set $E=W-U$, $R=W(X-Z)$ and $H=ZZ^\top$. The residual and its squared norm are

$$WX-UZ=EZ+R,$$

$$\mathcal L(U)=\operatorname{tr}(EHE^\top)+2\langle EZ,R\rangle_F+\|R\|_F^2.$$

The first term is the same-input layer loss. The last is the inherited output mismatch at the original weights. The middle term allows cancellation. Holding $X,Z,W$ fixed, the gradient with respect to $U$ at $U=W$ is $-2RZ^\top$. If $RZ^\top=0$, every output correction expressible as a linear function of $Z$ is orthogonal to the inherited error on this sample.

### A fully enumerated example

Use $w=(0.44,0.42)$, $Z=I_2$, $X=\mathrm{diag}(1.5,0.75)$ and weight choices $\{0,1\}$ per coordinate. Here $wZ=(0.44,0.42)$ and $wX=(0.66,0.315)$. The inherited error is $(0.22,-0.105)$ with squared norm $0.059425$.

| Candidate $u$ | Same-input squared error | Cross term | Dense-target squared error |
|---|---:|---:|---:|
| $(0,0)$ | **0.3700** | +0.1054 | 0.534825 |
| $(0,1)$ | 0.5300 | +0.3154 | 0.904825 |
| $(1,0)$ | 0.4900 | −0.3346 | **0.214825** |
| $(1,1)$ | 0.6500 | −0.1246 | 0.584825 |

For $(1,0)$, $EZ=(-0.56,0.42)$. Its first component partially cancels the inherited $+0.22$, and its second partially cancels $-0.105$. A solver measuring only the same-input term rejects this candidate. [Test 05](../research_notes/check_ptq_math.py) checks all four losses.

Now change the held-out dense inputs to $X_{\mathrm{hold}}=Z_{\mathrm{hold}}=I_2$. The inherited mismatch disappears. The corrected candidate scores 0.49 and the same-input choice scores 0.37. Test 20 exhibits the reversal. A change of operating distribution can turn calibration-set cancellation into extra deployment error.

## 3. Which part of the mismatch is recoverable?

Assume first that $Z$ has full row rank. Differentiating $\|Y-UZ\|_F^2$ and setting its gradient to zero yields the normal equations

$$U^\star H=YZ^\top,\qquad U^\star=YZ^\top H^{-1}=W+RZ^\top H^{-1}.$$

The correction is a linear regression of inherited output error on compressed input. Define the sample-space projector

$$P=Z^\top(ZZ^\top)^{-1}Z.$$

It is symmetric and satisfies $P^2=P$. Therefore $U^\star Z=WZ+RP$ and the remaining residual is $R(I-P)$. Since the rows of $(U^\star-U)Z$ lie in the row space of $Z$, their inner product with $R(I-P)$ vanishes. For **every** candidate $U$,

$$\boxed{\|Y-UZ\|_F^2=\|R(I-P)\|_F^2+\operatorname{tr}\!\big((U^\star-U)H(U^\star-U)^\top\big).}$$

This identity separates the unavoidable error for a linear map of these features from the cost of representing the refit on the available grid. It also explains why regression can be useful before a standard weight solver. [OBC](https://arxiv.org/pdf/2208.11580v2) p.18, A.8, lines 1429–1440 refits a layer to restore stationarity before applying its sequential quantization method. [QEP](https://arxiv.org/pdf/2504.09629v3) p.5, Proposition 5.1 states the continuous solution explicitly.

Three details affect a reproduction.

1. **Rank.** If $Z$ is deficient, use a least-squares solve or a pseudoinverse. The fitted outputs are unique, while the fitted weights may have a null-space component. The minimum-change correction $RZ^\dagger$ preserves the original weights in directions the data cannot see.
2. **Feasible set.** The boxed identity is pointwise. It preserves the best representable $U$ when the same $\mathcal Q$ is used on both sides. Fitting a new min–max grid around $U^\star$ changes the feasible set compared with freezing grids from $W$.
3. **Solver.** A greedy quantization routine can return a suboptimal member of $\mathcal Q$ even when all its continuous corrections are exact. The two-coordinate calculation in [Chapter 1](ch01-quantization-foundations.md) gives a small example.

### A diagnostic for a calibration run

When $\|R\|_F>0$, define the fraction of inherited error energy recoverable by unrestricted linear refitting as

$$\eta=\frac{\|RP\|_F^2}{\|R\|_F^2}
=\frac{\operatorname{tr}(CH^{-1}C^\top)}{\|R\|_F^2},
\qquad C=RZ^\top.$$

The second expression avoids constructing an $n\times n$ projector. It follows by expanding $\|RP\|_F^2$ and using $P^2=P$. Mark the fraction undefined when the inherited error is zero. For rank-deficient inputs replace the inverse by a pseudoinverse. For example, let $Z=[I_2\ 0]$ and $R=(1,2,3)$. Then $RP=(1,2,0)$, so only $5/14$ of the energy can be corrected. [Test 27](../research_notes/check_ptq_math.py) checks the fraction and the effect of misaligned token order.

A high $\eta$ measures fit on these columns. If $Z$ has as many independent rows as samples, the row space can fill sample space, making $\eta=1$ almost automatic. Apply the fitted correction to held-out paired activations and measure

$$g_{\mathrm{hold}}=1-\frac{\|R_{\mathrm{hold}}-(U^\star-W)Z_{\mathrm{hold}}\|_F^2}{\|R_{\mathrm{hold}}\|_F^2}.$$

This gain can be negative. When the denominator is tiny, report absolute differences instead. Recompute the same held-out comparison after quantization. The loss of gain between the continuous and discrete steps tells you whether the available representation can retain the correction.

## 4. The price of a full refit

A small eigenvalue of $H$ makes the fitted correction sensitive to estimation noise. The full fit can exploit directions with almost no calibration energy. Two standard responses are to reduce the entire correction by a scalar or to penalize weight movement.

### Scalar interpolation

Using $0\le\alpha\le1$ gives

$$U_\alpha=W+\alpha CH^{-1}.$$

Then $Y-U_\alpha Z=R(I-P)+(1-\alpha)RP$. Orthogonality yields the exact curve

$$\|Y-U_\alpha Z\|_F^2=\|R(I-P)\|_F^2+(1-\alpha)^2\|RP\|_F^2.$$

Increasing $\alpha$ helps this continuous in-sample problem, weakly if $RP=0$. After rounding, the map from $\alpha$ to a code can jump. Changing the prefix can also change $Z$ and therefore the projector.

### Ridge toward the original weights

Define a penalized objective with $\lambda>0$,

$$J_\lambda(U)=\|Y-UZ\|_F^2+\lambda\|U-W\|_F^2.$$

Its unique continuous minimizer is

$$U_\lambda=W+C(H+\lambda I)^{-1}.$$

The exact completion of the square now reads

$$J_\lambda(U)-J_\lambda(U_\lambda)
=\operatorname{tr}\!\big((U-U_\lambda)(H+\lambda I)(U-U_\lambda)^\top\big).$$

A method using the same positive damping for refit and the downstream quadratic can be interpreted as optimizing this penalized objective. If one stage uses $H/n$ and another uses $H$, scale $\lambda$ accordingly. If a method shrinks the correction by $\alpha$ **and** damps the inverse, record both operations.

### What trace matching preserves

[QEP](https://arxiv.org/pdf/2504.09629v3) p.6, Proposition 5.3 and pp.21–22, Proposition B.7 discuss the relationship. The appendix maps $\lambda$ to the average shrinkage over eigenvalues $\gamma_i$ of $H$,

$$\alpha(\lambda)=\frac1d\sum_i\frac{\gamma_i}{\gamma_i+\lambda}.$$

In direction $i$, ridge multiplies the full correction by $\gamma_i/(\gamma_i+\lambda)$. The scalar procedure multiplies every direction by $\alpha$. Equality of average shrinkage gives the trace identity in the appendix. Equality of corrected weights also requires the same factor wherever the full correction has nonzero projection.

Take $Z=\mathrm{diag}(1,3)$, $X=2Z$, $w=(1,1)$ and $\lambda=3$. The eigenvalues are 1 and 9. The full refit is $(2,2)$. The shrinkage factors are $1/4$ and $3/4$, with mean $1/2$.

| Procedure | Continuous row | Dense-target error | Penalty | $J_3$ |
|---|---|---:|---:|---:|
| Scalar interpolation | $(1.5,1.5)$ | 2.5 | 1.5 | 4 |
| Ridge | $(1.25,1.75)$ | 1.125 | 1.875 | 3 |

[Test 06](../research_notes/check_ptq_math.py) checks both objectives and the completion of the square. The example establishes a distinction between two continuous fits. It gives no universal ranking on quantized held-out models. The [QEP reading note](../papers/QEP.md) lines 103–121 independently flags the trace issue.

## 5. Apply one correction now or distribute it over the sweep?

A full refit changes every coordinate before a discrete choice. An incremental solver can instead fix one coordinate, then fit a residual using the free coordinates. This distinction matters because code selection is discontinuous.

For a single row, let $q$ be the next coordinate, $c$ its prescribed change from the current row and $r$ the current target residual. Suppose the remaining free inputs $Z_F$ have an invertible second moment. Once coordinate $q$ has been fixed, the remaining least-squares problem is

$$\min_{\delta_F}\|r-cZ_{q,:}-\delta_FZ_F\|_2^2.$$

Thus

$$\delta_F^\star=(r-cZ_{q,:})Z_F^\top(Z_FZ_F^\top)^{-1}.$$

The part involving $-cZ_{q,:}$ compensates the current rounding decision. The part involving $r$ uses the surviving features to reduce an existing mismatch. With a zero residual this reduces to the usual single-coordinate compensation from [Chapter 4](ch04-obs-second-order.md).

[GPTAQ](https://arxiv.org/pdf/2504.02692v3) p.3, Eq. 9 gives the constrained update in inverse-matrix form. The efficient construction on pp.4–5 separates the residual into contributions from individual input neurons. In Eq. 15 the extra term is an outer product built from a weight column and a precomputable row. It avoids recomputing the full residual solve at every step. This has a different trajectory from rounding a fully refitted row. The published efficiency argument alone does not imply identical discrete outputs.

**An implementation check.** Save the target, activation pairs and grid before a single sweep. Compare exact constrained refitting from the current residual, full refit followed by the ordinary solver, and per-coordinate correction. For each column, log the pre-round value, chosen code, and residual projected onto the remaining inputs. If the free coordinates still minimize the current continuous problem, that projection is zero up to numerical precision. A nonzero projection may instead reflect damping, different residuals or a deliberate approximation.

## 6. What remains true through many layers?

Write $h_{\ell+1}=F_\ell(h_\ell)$ for the dense block and $\hat h_{\ell+1}=\hat F_\ell(\hat h_\ell)$ for its quantized counterpart. Use the sign convention $e_\ell=\hat h_\ell-h_\ell$. Adding and subtracting $\hat F_\ell(h_\ell)$ gives

$$e_{\ell+1}=
\underbrace{\hat F_\ell(h_\ell+e_\ell)-\hat F_\ell(h_\ell)}_{\text{effect of the changed input}}
+
\underbrace{\hat F_\ell(h_\ell)-F_\ell(h_\ell)}_{\text{local change on dense features}}.$$

This is exact even for nonlinear blocks. [Cross-Layer Error Compensation](https://arxiv.org/pdf/2607.14630v1) pp.3–4, Lemma 1 and Corollary 1 point out that minimizing the resulting final feature mismatch is equivalent to comparing the two forward passes. Computing the two summands separately is useful for attribution. The final objective can be computed directly.

If the first term is $a$ and the second $b$, the quantity $2\langle a,b\rangle$ tells whether their interaction reinforces or cancels the errors. A Lipschitz bound controls their possible magnitudes. It discards the sign of this interaction. A large bound by itself does not demonstrate that error grows monotonically in a particular model.

### Two separate tests of a guarantee

The opening example uses an actual discrete grid with independent minimization at each layer. It disproves a claim that the asymmetric objective, optimized greedily on the same tokens, always improves the final output for arbitrary grids and networks. The comparison uses the same quantities as the informal statement in [QEP](https://arxiv.org/pdf/2504.09629v3) p.6, Theorem 5.2. It does not impose the appendix's stronger assumption that the additive perturbations are shared across methods.

The formal [Appendix B.3](https://arxiv.org/pdf/2504.09629v3) pp.19–20, lines 1815–1873 and 1950–1999 fixes additive perturbations $E_\ell$ relative to each method's continuous center. A separate construction tests this case. Let the input be 1, both scalar weights be 1, both activations be the identity, $E_1=-1/4$ and $E_2=1/3$. Take the full correction $\alpha=1$.

- Layer 1 gives $Z=3/4$ for both methods.
- The uncorrected second weight is $1+1/3=4/3$, yielding the exact output 1.
- The corrected continuous center is $1/Z=4/3$. Adding the identical second perturbation gives $5/3$ and output $5/4$.
- Both Lipschitz constants and dense weight norms are one. The sum of preactivation residual magnitudes in the appendix is $1/4$ for the baseline and $1/2$ for the corrected method.

The projected inherited residual shrinks. The added perturbation had canceled it in the baseline. In general $\|a'\|\le\|a\|$ does not imply $\|a'-b\|\le\|a-b\|$. The triangle inequality gives an upper bound by $\|a'\|+\|b\|$, which cannot establish the claimed comparison. Test 21 reproduces this arithmetic. The [QEP note](../papers/QEP.md) lines 129–149 gives a related construction with different values.

The usable guarantee is local and conditional. On a **fixed** compressed input and the **same** feasible set, minimizing $\|WX-UZ\|_F^2$ exactly gives a value no greater than any candidate in that set, including the same-input choice. Once earlier decisions produce different $Z$ or we care about a later task, we need evidence about that new comparison.

## 7. What published ablations actually show

### Moving the target can help

[AdaRound](https://arxiv.org/pdf/2004.10568v2) p.7, Table 4 reports ResNet18 ImageNet validation accuracy of $66.56\pm0.12$ for layer-wise fitting, $68.37\pm0.07$ with asymmetric reconstruction and $68.60\pm0.09$ after also including ReLU. [OBC](https://arxiv.org/pdf/2208.11580v2) p.18, Table 10 compares OBQ plus batch-normalization tuning with sequential OBQ on ResNet18. At 4 bits both give 69.56. At 2 bits the entries are 64.04 and 64.93. These experiments have different baselines and cannot be pooled as one treatment effect.

### Activation order changes the apparent solver gain

[GPTAQ](https://arxiv.org/pdf/2504.02692v3) p.9, Table 6, lines 1640–1702 provides an especially useful comparison. All four rows use QuaRot, LLaMA3-8B and four-bit weights and activations. W→A means weights are fitted before enabling activation quantization. A→W lets fitting see activation quantization. The accuracy column is the paper's reported average across the six named tasks.

| Solver | Order | WikiText-2 PPL ↓ | Average accuracy ↑ |
|---|---|---:|---:|
| GPTQ | W→A | 7.80 | 67.1 |
| GPTAQ | W→A | 7.68 | 69.2 |
| GPTQ | A→W | 7.78 | 68.6 |
| GPTAQ | A→W | 7.36 | 69.6 |

At fixed W→A, switching to GPTAQ reduces perplexity by 0.12 and increases average accuracy by 2.1 percentage points. At fixed A→W the corresponding changes are 0.42 and 1.0. The 7.80-to-7.36 endpoint comparison changes both factors. Its 0.44-point reduction cannot be attributed to the solver alone from this table. [Test 28](../research_notes/check_ptq_math.py) checks these differences.

Page 8, Table 5 also reports a variant using only the inherited-error correction. It gives 7.97 and 69.0 against GPTQ's 7.80 and 67.1. The preferred variant depends on the metric. No sampling uncertainty for these particular differences can be obtained from the rounded means alone.

### Baseline quality governs how to read a gain

[QEP](https://arxiv.org/pdf/2504.09629v3) p.8, Table 1 gives the following selected per-channel INT4 results on WikiText-2. Section 6 on p.7 states that the default scalar correction is $1/2$, with a separate exception for Llama-2-70B MLPs.

| Model | Full precision | GPTQ | GPTQ with QEP | AWQ | AWQ with QEP |
|---|---:|---:|---:|---:|---:|
| Llama-2-7B | 5.472 | 6.083 | 5.933 | 5.831 | 5.756 |
| Llama-3-8B | 6.137 | 147.912 | 9.509 | 7.108 | 6.981 |

The second GPTQ row recovers from an unusually poor baseline, yet remains above the AWQ baseline on the same row. It is worth testing whether activation order, grouping or grid fitting explains the outlying baseline before transferring its absolute gain to another system. The paper's calibration description at lines 562–566 also distinguishes the original method's input data from the correction data. A matched-input experiment would answer a narrower question.

### Joint training changes the budget

[Cross-Layer Error Compensation](https://arxiv.org/pdf/2607.14630v1) pp.5–6, Tables 1–2 reports Qwen2.5-1.5B results over three seeds. In the binary setting, the ratio of quantized to teacher perplexity is $9.56\pm0.15$ for final accumulated error alone, $11.50\pm0.20$ when a statistics-matching term is added and $14.09\pm0.53$ for logit distillation alone. Lower is better. The combined loss improves the reported feature discrepancy from 1.41 to 0.48 while worsening perplexity relative to accumulated error alone.

For INT4, the layer-local ratio is $1.088\pm0.003$ and accumulated error gives $1.060\pm0.002$. The same paper reports 1,000 binary training steps with batch 8 and sequence length 512, and 300 INT4 steps. The nominal binary workload is 4,096,000 token positions. This is joint optimization with a distinct workload. An evaluation that budgets only the one-time extraction of layer statistics would omit much of its cost.

## 8. A controlled experiment for a new model

The following design is a proposed diagnostic. The published results above are the motivation. All hyperparameters in this section are choices for a new experiment.

**Question.** Does a continuous correction generalize, survive rounding and reduce held-out task loss? Begin with a single linear projection and fixed paired activation traces before attempting an end-to-end run.

1. Freeze a compressed prefix and collect aligned $X,Z$ on calibration, validation and untouched test documents. Store document identifiers, token positions, masks, prefix checkpoint, precision and activation-quantization order. Use disjoint documents.
2. Fit an original grid once and share it across the first comparison. Include same-input fitting, full correction, scalar interpolation and ridge toward $W$. Use an identical solver, ordering, group size and damping convention. In a separate comparison allow each method to refit its grid.
3. Compare $\alpha\in\{0,0.25,0.5,0.75,1\}$ with ridge values chosen by trace matching on the calibration $H$. For full rank, use the original weights at $\alpha=0$ and the undamped fit at $\alpha=1$. Match interior values by bisection. For rank $r<d$, the trace average for positive $\lambda$ is strictly below $r/d$ when $r>0$. Flag unattainable targets and use a pseudoinverse for the unregularized correction. Select settings on validation data, then freeze them.
4. Record inherited error, its recoverable fraction, the cross term, continuous and quantized holdout errors, clipping fraction, changed-code fraction, and bytes. Evaluate all candidates on the same targets. Repeat under domain shift.
5. For the best validated settings, unfreeze the sequence of layer decisions and rerun end to end. Report paired token losses and task-level differences by checkpoint and calibration draw. A fixed-prefix gain may disappear once each method chooses its own prefix.

**What would change the conclusion?** A large continuous gain with no surviving grid gain points to representation or scale choice. A large calibration gain with a negative validation gain points to poor transfer. A stable held-out layer gain with worse final accuracy means downstream sensitivity or interlayer cancellation deserves direct measurement. A benefit confined to one collapsed baseline should be reported as a recovery under those settings.

### Memory and computation

For each paired minibatch, accumulate $H\leftarrow H+ZZ^\top$ and $C\leftarrow C+(Y-WZ)Z^\top$. These arrays require $d^2+md$ stored numbers, apart from the model, activation buffers and solver workspace. Accumulate $\|Y-WZ\|_F^2$ in one more scalar for the recoverable fraction. A square projection of width 4,096 needs 128 MiB for the two arrays in FP32. A down projection with $d=11,008$ and $m=4,096$ needs about 634 MiB. A factorization may require additional copies. The extra reference pass and cross-moment multiplication must be included in timing.

A straightforward dense implementation uses $O(nd^2)$ work for $H$, $O(nmd)$ for the projected residual, and $O(d^3+md^2)$ for one factorization and multiple right-hand sides. A shared-prefix sweep can reuse the moments. End-to-end alternatives need new activations when the prefix changes.

## 9. Checks for the reader

- In the opening chain, compare all possible final outputs after a second-layer value of 2 and a value of 3. This directly verifies the failure of local improvement to determine global improvement.
- In Section 2, set $X=Z$ and verify that the four losses agree across the two objectives. Then make the last input row of $Z$ identically zero and identify which weight becomes unidentifiable.
- In Section 4, replace $Z$ with a scaled identity. Every ridge shrinkage factor then coincides and the trace-matched scalar update agrees with ridge. This gives a positive control for an implementation.
- In Section 7, compute the order effect separately for GPTQ and GPTAQ. Accuracy rises by 1.5 and 0.4 percentage points respectively. The difference between those effects is a reminder to report the full two-factor table.
