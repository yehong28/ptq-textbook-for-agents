# AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization

- **PDF**: `ptq/inbox/pdf/AlphaQ.pdf` (28 pages). The title on p.1 matches the paper named in the task and the filename.
- **Authors (p.1)**: Wanqi Yang (1,2,3), Yuexiao Ma (4), Alexander Conzelmann (1,2), Xiawu Zheng (4), Michael W. Mahoney (5,6,7), T. Konstantin Rusch (1,2,3,8), Shiwei Liu (1,2,3)
- **Affiliations (p.1)**: 1 Max Planck Institute for Intelligent Systems; 2 ELLIS Institute Tübingen; 3 Tübingen AI Center; 4 Key Laboratory of Multimedia Trusted Perception and Efficient Computing, Xiamen University; 5 International Computer Science Institute; 6 Lawrence Berkeley National Laboratory; 7 University of California, Berkeley; 8 Liquid AI
- **Venue / status**: no venue is printed anywhere in the PDF; arXiv preprint.
- **arXiv stamp (p.1 margin)**: arXiv:2606.04980v1 [cs.LG], 3 Jun 2026
- **Code (p.1, abstract)**: github.com/Superone77/AlphaQ
- **What it is**: a bit-allocation rule, not a quantizer. The quantizer in every experiment is GPTQ (p.8).

## Read coverage

- 28 pages, all read in full, twice: the page-marked text (`ptq/inbox/text/AlphaQ.txt`) and every rendered three-page PDF chunk (`p001-003.pdf` to `p028-028.pdf`). pp.1-12 main text (Secs. 1-5); pp.12-16 references (read, used only to identify citations); pp.17-28 Appendix A.1-A.12.
- Equations 1-27, Tables 1-12 and Figures 1-14 were checked against the rendered pages. Bold cells in Tables 1, 2, 7, 8, 9 were additionally verified from the PDF font names with pypdf, because this note reports two mis-bolded cells. The two raster figures (Fig. 2 right panel, Fig. 10) were extracted and viewed at full resolution.
- Not recoverable: plot values that are not printed. This covers the boxplots of Fig. 3, the bars of Figs. 4, 8, 9, the radar traces of Fig. 2, the points of Fig. 5(a), the scatter of Fig. 10, the curves of Fig. 11 and the heatmap cells of Figs. 1 (left), 6, 12, 13, 14. I quote only printed values: Fig. 1 bar labels, Fig. 5(b) bar labels, axis ticks, the Fig. 10 colour-bar end points. A statement about a figure's shape is marked as a visual impression.
- Other local material used, always labelled where it appears: notes in `ptq/papers/` for the Relation section, and the local copy of the PMQ source paper (`ptq/inbox/text/MC-MoE.txt` plus three rendered chunks) for one provenance cross-check of the Mixtral baseline rows. Nothing from the web.
- Tags: [FROM MEMORY] = recalled, not in the PDF. Reader, my arithmetic, my derivation = my own inference from the PDF's numbers or equations.

## Core problem

MoE LLMs route each token to a few experts, but every expert has to sit in GPU memory, so weight memory is the deployment bottleneck (p.1). Mixed-precision quantization across experts is the usual answer. The existing MoE allocators (PMQ from MC-MoE, GEMQ, MxMoE, AFG; pp.2-4) pick bit-widths from calibration statistics such as expert activation frequency and reconstruction error. The paper names two failure modes (p.2):

1. **Local budgets.** Several methods fix the same budget for every block or expert, although blocks and experts matter unequally.
2. **Calibration dependence.** The training data of frontier MoE models is not public, so any calibration set is a surrogate. A set that fails to activate some experts gives biased importance estimates and ties the quantized model to the calibration domain.

Evidence offered for (2) is Fig. 1 (p.2): PMQ on Mixtral-8x7B at a 2.5-bit budget, calibrated on C4, MATH or GitHub-Code, produces different expert-by-block allocations and different downstream accuracy (numbers under Results).

Claimed fix: decide the allocation from the weights alone. Heavy-Tailed Self-Regularization (HT-SR) theory supplies the premise that a layer whose weight spectrum has a heavier tail (smaller power-law exponent $\alpha$) is better trained and more important, so it should get more bits (p.1, p.5). The method estimates $\alpha$ per layer, uses it to weight a closed-form quantization-noise model, and solves one global integer program that gives every expert projection layer a bit-width in {1, 2, 3, 4} (Sec. 3).

Scope, stated by the authors (footnote 1, p.2; limitation 3, p.28): only the allocation is calibration-free. The quantization step still uses calibration data.

Reader's summary of what the evidence supports (details and sources in the sections below):

- Supported as printed: lower WikiText2 perplexity than Uniform and PMQ in every reported setting, with the largest gains on the fine-grained MoEs (DeepSeekV2-Lite, Qwen1.5-MoE) at 2 to 2.5 bits; a global budget beats per-block budgets and layer-wise beats expert-wise allocation in the authors' pipeline (Tables 1, 4, 5, 7-9).
- Not isolated: whether the spectral score or the global layer-level structure produces the gain. With scope or granularity matched to PMQ, AlphaQ is not better on Mixtral (Tables 4, 5).
- In doubt: the Mixtral comparison with PMQ and Hessian. Several baseline cells differ from the PMQ source paper, always to the baselines' disadvantage, while neighbouring cells are identical to it (provenance cross-check under Experimental setup).
- Not shown: a rank correlation between the score and measured layer sensitivity, any seed variance, or a pipeline that is calibration-free end to end.

## Mathematics

### Notation (Sec. 3.1, p.4; App. A.2, p.17)

$L$ layers; $W_i\in\mathbb R^{m\times n}$ is the weight matrix of layer $i$; $X_i=W_i^\top W_i$ is its correlation matrix. A block is a Transformer block. A layer is one projection matrix (up, gate or down inside an expert). Expert-wise allocation means the projections of one expert share a bit-width. A global budget is one budget shared by the whole model; a block-wise budget gives each block the same budget.

### HT-SR background as the paper uses it (Sec. 2.2, p.4)

HT-SR studies the empirical spectral density (ESD) of layer weight correlation matrices. Its claim is that heavy-tailed structure in the ESD of trained weights predicts model quality. The paper distinguishes scale metrics, said to track generalization gaps but not model quality, from shape metrics such as the fitted power-law exponent $\alpha$ or the more robust PL_Alpha_Hill, which have been used for model diagnostics and pruning and for predicting quality without training or test data. AlphaQ takes a shape metric and reuses it as a per-layer importance score for quantization. The paper offers no derivation linking $\alpha$ to quantization sensitivity; the link is an empirical premise (Sec. 3.2, p.5).

### Empirical spectral density (Eq. 1, p.5)

$$\mu_{X_i} := \frac1n\sum_{j=1}^{n}\delta_{\lambda_j(X_i)},\qquad \lambda_1(X_i)\le\dots\le\lambda_n(X_i).$$

### Tail model and Hill estimator (Eqs. 2-3, p.5; App. A.3, Eqs. 6-15, pp.17-19)

The eigenvalue axis is cut into equal-width bins. The tail is the bin with the largest count plus every eigenvalue above that bin's upper edge (p.5). The tail is modelled as a truncated power law (Eq. 2, repeated as Eq. 6):

$$p(\lambda)\propto\lambda^{-\alpha},\qquad \lambda_{\min}<\lambda<\lambda_{\max},$$

with smaller $\alpha$ meaning a heavier tail. The exponent is estimated with the Hill estimator (Eq. 3, repeated as Eq. 15):

$$\alpha = 1+\left(\frac1k\sum_{i=1}^{k}\ln\frac{\lambda_{n-i+1}}{\lambda_{n-k}}\right)^{-1},$$

where $\{\lambda_i\}_{i=1}^{n}$ are sorted ascending and $k$ is the number of tail samples. $k$ is chosen with the Fix-finger rule of Yang et al. (2023), which places $\lambda_{\min}$ at the peak of the ESD (p.5). To remove the effect of matrix aspect ratio the paper uses FARMS (Hu et al., 2025b): cut the weight matrix into submatrices of fixed aspect ratio, form each Gram matrix, pool all eigenvalues, sort, and apply Eq. 15 to the pooled list (p.5, p.19). The experiments use 256 x 256 submatrices with stride 256 in each dimension (p.8). The resulting score is called PL_Alpha_Hill. Footnote 2 (p.5) says this score is biased relative to the fitted HT-SR exponent of Martin et al. (2021) but tracks it in the range of interest and is more robust to estimate.

Derivation as printed (App. A.3.2-A.3.4):

1. Put $\beta=\alpha-1$ and write the tail as a Pareto density (Eq. 7), normalised by Eq. 8:
$$p(\lambda)=\beta\,\lambda_{\min}^{\beta}\,\lambda^{-(\beta+1)},\ \ \lambda\ge\lambda_{\min};\qquad 1=\int_{\lambda_{\min}}^{\infty}\beta\,\lambda_{\min}^{\beta}\,\lambda^{-(\beta+1)}\,d\lambda .$$
2. For $k$ independent tail samples $\lambda_1,\dots,\lambda_k\ge\lambda_{\min}$ (Eqs. 9-10):
$$L(\beta)=\prod_{i=1}^{k}\beta\,\lambda_{\min}^{\beta}\lambda_i^{-(\beta+1)}=\beta^{k}\lambda_{\min}^{k\beta}\prod_{i=1}^{k}\lambda_i^{-(\beta+1)},\qquad \ln L(\beta)=k\ln\beta+k\beta\ln\lambda_{\min}-(\beta+1)\sum_{i=1}^{k}\ln\lambda_i .$$
3. Stationarity (Eqs. 11-13):
$$\frac{\partial\ln L}{\partial\beta}=\frac{k}{\beta}+k\ln\lambda_{\min}-\sum_{i=1}^{k}\ln\lambda_i=0\ \Rightarrow\ \frac1\beta=\frac1k\sum_{i=1}^{k}\ln\frac{\lambda_i}{\lambda_{\min}},\qquad \hat\beta=\left(\frac1k\sum_{i=1}^{k}\ln\frac{\lambda_i}{\lambda_{\min}}\right)^{-1},\quad \hat\alpha=1+\hat\beta .$$
4. Sort the pooled eigenvalues $\lambda_1\le\dots\le\lambda_n$ (Eq. 14), take the top $k$ as tail samples, set $\lambda_{\min}=\lambda_{n-k}$ and substitute $\lambda_i\leftarrow\lambda_{n-i+1}$. This gives Eq. 15.

Steps the paper skips (my derivation):

- Normaliser. $\int_{\lambda_{\min}}^{\infty}C\lambda^{-\alpha}d\lambda=C\lambda_{\min}^{1-\alpha}/(\alpha-1)$, finite only for $\alpha>1$, so $C=(\alpha-1)\lambda_{\min}^{\alpha-1}=\beta\lambda_{\min}^{\beta}$, which is Eq. 7.
- The stationary point is a maximum: $\partial^2\ln L/\partial\beta^2=-k/\beta^2<0$.
- The truncation is dropped. Eqs. 2 and 6 state a law on $(\lambda_{\min},\lambda_{\max})$, but Eqs. 7-8 integrate to infinity. For the truncated law the normaliser is $\beta\lambda_{\min}^{\beta}/\big(1-(\lambda_{\min}/\lambda_{\max})^{\beta}\big)$ and the MLE has no closed form. Eq. 3 is the exact MLE only for the untruncated Pareto.
- Precision. From Eq. 10 the Fisher information for $\beta$ is $k/\beta^2$, so under the model $\mathrm{SE}(\hat\alpha)=(\hat\alpha-1)/\sqrt k$. The paper reports neither $k$ nor any uncertainty on $\alpha$.
- Independence. Eq. 9 assumes independent samples. Eigenvalues of one Gram matrix are not independent, and FARMS pools the eigenvalues of different tiles as if they shared one distribution. The score is a descriptive statistic rather than a strict MLE.
- Scale invariance. $\hat\alpha$ depends only on ratios $\lambda/\lambda_{\min}$, so multiplying $W$ by a constant leaves it unchanged. All scale information enters the method through $\mathrm{Var}(W_l)$ below.
- Notation. $n$ in Eqs. 3 and 15 counts pooled eigenvalues after FARMS (256 per tile), not the column count $n$ of Eq. 1.

### Quantization-noise model (Sec. 3.3, p.6; App. A.6, Eqs. 16-18, pp.21-22)

Uniform quantizer on layer $l$, weights assumed to lie in $[-R_l,R_l]$ with $R_l$ a clipping value, $b$ bits:

$$\Delta_{l,b}=\frac{2R_l}{2^{b}}\quad(16),\qquad \mathrm{Var}(E_{l,b})\approx\frac{\Delta_{l,b}^{2}}{12}=\frac1{12}\left(\frac{2R_l}{2^{b}}\right)^{2}=\frac{R_l^{2}}{3}\cdot2^{-2b}\quad(17).$$

Eq. 17 uses Bennett's high-resolution hypothesis (Widrow and Kollár, 2008): when the step is small relative to the signal variation, the error $E=Q(w)-w$ is treated as uniform on $[-\Delta_{l,b}/2,\Delta_{l,b}/2]$. With $c_l=R_l^2/3$ and the further statement that $R_l$ is typically proportional to the weight standard deviation, so that $c_l$ scales with $\mathrm{Var}(W_l)$:

$$\eta_{l,b}=c_l\,2^{-2b}\quad(18).$$

The main text uses $\mathrm{Var}(W_l)\,2^{-2b}$ as the layer-wise noise (p.6). Note the symbol clash: Eq. 18 uses $\eta_{l,b}$ for the unweighted noise, Eq. 4 for the importance-weighted one.

Reader's notes on the noise model:

- Bennett's hypothesis is a high-resolution statement. The method applies it at 1 to 4 bits, where a 1-bit grid has two levels and the error is not uniform.
- A $b$-bit grid has $2^b$ levels and therefore $2^b-1$ intervals across a min-max range, so $\Delta_b=\text{range}/(2^b-1)$ and $\Delta_b^2/\Delta_{b+1}^2=9,\ 5.44,\ 4.59$ for $b=1,2,3$ (my arithmetic), not the constant 4 that Eq. 16 implies.
- [FROM MEMORY] For a unit Gaussian and an MSE-optimal uniform quantizer the distortion is about 0.3634, 0.1188, 0.0374, 0.0115 at 1, 2, 3, 4 bits (Max, 1960), a ratio of about 3.1 to 3.2 per bit rather than 4.
- The proportionality constant between $R_l$ and $\sigma(W_l)$ is assumed equal for all layers and all bit-widths. The quantizer actually used is group-wise asymmetric GPTQ with group size 128 (p.8), whose range is set per group and whose error is compensated in output space, so Eq. 17 is a proxy for a different quantizer.
- $\eta_{l,b}$ is a per-weight variance. It is not multiplied by the layer's parameter count $N_l$ and contains no input-activation term.

### Importance-scaled noise (Eq. 4, p.6)

$$\eta_{l,b}=\left(\frac{\tilde\alpha}{\alpha_l}\right)^{\gamma}\cdot\mathrm{Var}(W_l)\,2^{-2b},\qquad \tilde\alpha=\mathrm{median}\{\alpha_l\}_{l=1}^{L}\ \text{(p.6)}.$$

$\gamma$ is called a data-free curvature parameter. Default (p.6; Eq. 27):

$$\gamma_{\text{default}}=\frac{\alpha_{\min}\,(\alpha_{\max}-\alpha_{\min})}{v_\alpha},$$

with $\alpha_{\min},\alpha_{\max},v_\alpha$ the minimum, maximum and variance of PL_Alpha_Hill over the target modules.

### Derivation of the default $\gamma$ (App. A.7, Eqs. 19-27, pp.22-23)

The mapping to calibrate is $w_\gamma(\alpha)=(\tilde\alpha/\alpha)^{\gamma}$. In this appendix $\tilde\alpha$ is described as the mean of $\{\alpha_l\}$, whereas p.6 defines it as the median.

1. Two Gaussian surrogates with common variance $v_\alpha$, centred on the two ends of the $\alpha$ range (Eq. 19):
$$p_{\text{high}}(\alpha)\propto\exp\!\Big(-\frac{(\alpha-\alpha_{\min})^{2}}{2v_\alpha}\Big),\qquad p_{\text{low}}(\alpha)\propto\exp\!\Big(-\frac{(\alpha-\alpha_{\max})^{2}}{2v_\alpha}\Big).$$
2. Log-discriminant (Eqs. 20-22):
$$s(\alpha)=\log\frac{p_{\text{high}}(\alpha)}{p_{\text{low}}(\alpha)}=-\frac{(\alpha-\alpha_{\min})^{2}}{2v_\alpha}+\frac{(\alpha-\alpha_{\max})^{2}}{2v_\alpha}=-\frac{\alpha_{\max}-\alpha_{\min}}{v_\alpha}\,\alpha+C .$$
3. Slopes (Eqs. 23-24): $\dfrac{d}{d\alpha}s(\alpha)=-\dfrac{\alpha_{\max}-\alpha_{\min}}{v_\alpha}$ and $\dfrac{d}{d\alpha}\log w_\gamma(\alpha)=-\dfrac{\gamma}{\alpha}$.
4. Match the two slopes at $\alpha=\alpha_{\min}$ (Eqs. 25-26): $-\dfrac{\gamma}{\alpha_{\min}}=-\dfrac{\alpha_{\max}-\alpha_{\min}}{v_\alpha}$, which gives Eq. 27.

Filled-in step (my derivation): $(\alpha-\alpha_{\max})^2-(\alpha-\alpha_{\min})^2=-2\alpha(\alpha_{\max}-\alpha_{\min})+\alpha_{\max}^2-\alpha_{\min}^2$, so $C=(\alpha_{\max}^2-\alpha_{\min}^2)/(2v_\alpha)$; the Gaussian normalisers cancel because the variances are equal.

Status: this is slope matching against a constructed two-class surrogate, not a result derived from an error model. The paper says the construction is a local proxy and assumes no global parametric form for the $\alpha$ distribution (p.23). The matching point is a choice: matching at $\alpha_{\max}$ instead would give a $\gamma$ larger by the factor $\alpha_{\max}/\alpha_{\min}$ (my arithmetic).

### Allocation as an integer linear program (Eq. 5, p.8)

With candidate set $\mathcal B$ (for example $\{1,2,3,4\}$), binary $x_{l,b}=1$ iff layer $l$ gets $b$ bits, $N_l$ parameters in layer $l$ and total budget $B_{\text{tot}}$ (p.7):

$$\min_{\{x_{l,b}\}}\ \sum_{l=1}^{L}\sum_{b\in\mathcal B}x_{l,b}\,\eta_{l,b}\quad\text{s.t.}\quad\sum_{l=1}^{L}\sum_{b\in\mathcal B}x_{l,b}\,N_l\,b\le B_{\text{tot}},\qquad\sum_{b\in\mathcal B}x_{l,b}=1\ \ \forall l\in\{1,\dots,L\},\qquad x_{l,b}\in\{0,1\}.$$

The paper identifies this as a multiple-choice knapsack problem and says modern ILP solvers such as PuLP reach the global optimum in seconds (p.8). It also asserts that minimising the total scaled noise minimises accuracy degradation (p.8). That link is assumed, not proved. $B_{\text{tot}}$ is not defined by a formula; my reading is $B_{\text{tot}}=\bar b\sum_l N_l$ for a target average $\bar b$.

There are no theorems in the paper.

### Assumptions the method rests on

1. The ESD tail is a power law and its exponent can be read from pooled FARMS eigenvalues (Eqs. 2-3).
2. Smaller $\alpha$ means a layer whose perturbation costs more accuracy (HT-SR premise, p.5). Support is empirical: Fig. 10 and Table 3.
3. Quantization error is uniform with variance $\Delta^2/12$ and a range proportional to the weight standard deviation (Eqs. 16-18).
4. Layer contributions add: the objective in Eq. 5 has no cross-layer term and no dependence on inputs.
5. Importance is a power of $1/\alpha$ with exponent given by Eq. 27.
6. $\alpha$ is comparable across layers, blocks and architectures (p.5).

### Reader's derivations (not in the paper)

Write $w_l=\alpha_l^{-\gamma}\,\mathrm{Var}(W_l)$, so $\eta_{l,b}=\tilde\alpha^{\gamma}\,w_l\,4^{-b}$.

1. **$\tilde\alpha$ cancels.** $\tilde\alpha^{\gamma}$ multiplies the whole objective and does not appear in the constraints, so the optimal allocation is the same for any $\tilde\alpha$. The median-versus-mean inconsistency between p.6 and p.22 cannot change an allocation.
2. **Closed form when all $N_l$ are equal.** The cost $w_l4^{-b}$ is convex and decreasing in $b$, with decrements $\tfrac34w_l4^{-b}$. For a separable convex integer allocation the greedy rule (always upgrade the layer with the largest decrement) is optimal [the optimality of greedy marginal allocation is a standard result, FROM MEMORY]. The upgrades taken are exactly those with decrement above a threshold, so
$$b_l=\mathrm{clip}\Big(1+\Big\lfloor\tfrac12\log_2\mathrm{Var}(W_l)-\tfrac{\gamma}{2}\log_2\alpha_l-c\Big\rfloor,\ 1,\ 4\Big),$$
with the constant $c$ fixed by the budget. One extra bit is bought by a 4-fold larger weight variance or by an $\alpha$ smaller by the factor $2^{2/\gamma}$. In the experiments the allocated layers are the up, gate and down projections of experts, which within one model have equal parameter counts [FROM MEMORY for the architectures], so the ILP reduces to this threshold rule.
3. **General $N_l$.** The Lagrangian solution takes upgrade $b\to b+1$ of layer $l$ when $\tfrac34w_l4^{-b}/N_l$ exceeds a threshold, which is the integer form of $b_l=\tfrac12\log_2(w_l/N_l)+C$. Because $\eta$ is per-weight but the cost is $N_lb$, a layer with 4 times more parameters gets one bit less at equal $w_l$.
4. **Estimator noise against the bit threshold.** One bit corresponds to a relative change in $\alpha$ of about $2\ln2/\gamma\approx1.39/\gamma$. The relative standard error of the Hill estimate is $(\alpha-1)/(\alpha\sqrt k)$. Bit assignments are driven by signal rather than estimator noise only if $\sqrt k\gg\gamma(\alpha-1)/(1.39\,\alpha)$. Neither $k$ nor $\gamma$ is printed.
5. **The default $\gamma$ standardises $\alpha$.** With $\sigma_\alpha=\sqrt{v_\alpha}$, $z_l=(\alpha_l-\tilde\alpha)/\sigma_\alpha$ and $\rho=(\alpha_{\max}-\alpha_{\min})/\sigma_\alpha$, to first order $\gamma_{\text{default}}\ln(\tilde\alpha/\alpha_l)\approx-(\alpha_{\min}/\tilde\alpha)\,\rho\,z_l$, so the $\alpha$ term moves a layer by about $-0.72\,(\alpha_{\min}/\tilde\alpha)\,\rho\,z_l$ bits before clipping. Consequences: (a) the spread of $\alpha$ drops out, which matches the paper's remark that concentrated distributions get a larger $\gamma$ (p.23); (b) what remains is the studentised range $\rho$, which is set by the two most extreme layers, so $\gamma_{\text{default}}$ is not robust to a single outlier layer; (c) $\rho\ge2$ for any sample [variance is at most range squared over 4, a standard inequality, FROM MEMORY], so the $\alpha$ term moves a layer by at least $1.44\,(\alpha_{\min}/\tilde\alpha)$ bits per standard deviation of $\alpha$, and by more when the range is many standard deviations wide; (d) the factor $\alpha_{\min}/\tilde\alpha$ makes the result depend on which layers are counted as target modules, which the paper does not define.
6. **Gauge dependence.** [FROM MEMORY for the functional form] A SwiGLU expert computes $W_{\text{down}}\big(\mathrm{act}(W_{\text{gate}}x)\odot W_{\text{up}}x\big)$. Replacing $W_{\text{up}}$ by $cW_{\text{up}}$ and $W_{\text{down}}$ by $W_{\text{down}}/c$ leaves the function unchanged and leaves both $\alpha$ values unchanged, but multiplies the two variances by $c^2$ and $c^{-2}$. By item 2 the up projection gains $\log_2c$ bits and the down projection loses as many. The allocation is not invariant under an exact symmetry of the network, because the noise term is an absolute weight-space variance.

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 3, Sec. 4.1 and App. A.3:

```
input : MoE model weights, candidate bits B = {1,2,3,4}, target average bits b_bar
        FARMS tile 256 x 256, stride 256                      (Sec 4.1)

# Step 1: importance from weights only (no data, no forward pass)
for each expert layer l (up / gate / down projection of every expert in every block):
    cut W_l into 256 x 256 tiles with stride 256              # FARMS
    for each tile T: eigenvalues of T^T T
    pool all eigenvalues and sort ascending: lam_1 <= ... <= lam_n
    histogram with equal-width bins; lam_min := peak bin (Fix-finger); k := number of eigenvalues above it
    alpha_l := 1 + k / sum_{i=1..k} ln( lam_{n-i+1} / lam_{n-k} )   # Eq 3
    v_l := Var(W_l) ;  N_l := number of parameters

# Step 2: importance-scaled noise
alpha_tilde := median_l alpha_l                               # p.6 (App A.7 says mean)
gamma := alpha_min * (alpha_max - alpha_min) / var(alpha)     # Eq 27, statistics over the target modules
eta[l][b] := (alpha_tilde / alpha_l)^gamma * v_l * 2^(-2b)    # Eq 4

# Step 3: global allocation (multiple-choice knapsack, PuLP)   # Eq 5
minimise  sum_l sum_b x[l][b] * eta[l][b]
subject to sum_l sum_b x[l][b] * N_l * b <= B_tot ;  sum_b x[l][b] = 1 ;  x binary

# Step 4: quantization (uses calibration data)
attention and router layers : uniform 4-bit
expert layer l              : GPTQ, asymmetric, group size 128, b_l bits, 128 WikiText2 samples

# Step 5: deployment (App A.11)
prefill and non-expert decode : CUDA kernel for unpack + dequant, then Tensor Core GEMM (PMQ-style HQQ backend)
expert decode                 : fused Triton kernel (unpack + dequant + GEMM in one kernel)
```

Cost, as given:

- Calibration data for the allocation: none. Calibration data for the quantizer: 128 WikiText2 samples (p.8).
- $\alpha$ pass (Table 6, p.12): 180.28 s for OLMoE-1B-7B (3152 modules, 57.19 ms each) and 549.26 s for Qwen3-30B-A3B (12448 modules, 44.12 ms each). The hardware for this timing is not stated.
- ILP: stated to solve in seconds (p.8). No solve time, variable count or solver backend is reported.
- Not given: GPTQ wall-clock, peak memory during quantization, total pipeline time.
- My derivation: a layer with $m\times n$ weights yields $mn/256^2$ tiles, each needing an $O(256^3)$ decomposition, so the $\alpha$ pass costs $O(256\,N_l)$ per layer, linear in the parameter count.

Unspecified steps: the number of histogram bins and whether binning is on a linear or log axis; how dimensions that are not multiples of 256 are tiled; which layers are the target modules for $\gamma$; how 1-bit layers are quantized; how $\alpha$ is aggregated for the expert-wise variant.

Ablation variants (Sec. 4.4): the block-wise budget fixes the average bit-width per block instead of globally (Table 4); the expert-wise variant shares one bit-width across an expert's layers (Table 5).

Design rationale given by the paper (Sec. 3.2, pp.5-6), from the $\alpha$ statistics of Figs. 3 and 4:

1. Projections inside one block, and experts inside one MoE layer, have different $\alpha$, so allocate per layer, not per expert.
2. Blocks have different $\alpha$ distributions, so use one global budget, not a fixed budget per block.
3. Architectures differ in how spread out $\alpha$ is (small for Mixtral, large for DeepSeekV2-Lite and Qwen1.5-MoE), so the map from $\alpha$ to importance must adapt to the model. This is the stated purpose of $\gamma_{\text{default}}$.

## Experimental setup

- **Models (p.8)**: DeepSeekV2-Lite, Qwen1.5-MoE (Qwen1.5-MoE-A2.7B in the Table 8 caption), Mixtral-8x7B, Qwen3-30B-A3B. OLMoE-1B-7B (introduced on p.9) is used for Tables 2, 3, 6, 10 and Fig. 10(a). Analysis-only models: Llama 3.2-3B (Fig. 10a), Llama3-1B, Llama3-3B, Qwen1.5-4B, Qwen3-4B (Fig. 9), and a model labelled Llama-MoE-3.5B in Figs. 4 and 8 that is never described or cited. [FROM MEMORY] Mixtral has 32 blocks of 8 experts, DeepSeek-V2-Lite 26 MoE blocks of 64 routed experts, Qwen1.5-MoE-A2.7B 24 blocks of 60 experts, OLMoE-1B-7B 16 blocks of 64 experts, Qwen3-30B-A3B 48 blocks of 128 experts; the paper prints none of these counts, though the axes of Figs. 8 and 12-14 are compatible with the first three.
- **Tensors quantized**: weights only (p.8; limitation 1, p.28). Activations and KV cache are not quantized. Embeddings and the output head are not mentioned.
- **Bit-widths**: expert layers take a bit-width in {1, 2, 3, 4}; attention and router layers are fixed at 4 bits (p.8). The paper does not say explicitly that the baselines use the same 4-bit non-expert setting.
- **Budget definition (p.8)**: average bits per layer, defined as the average bit-width over all layers in MoE blocks. Budgets 2.5 and 3.5 in the main text; 2.0, 2.5, 3.0, 3.5 in App. A.8 (p.23). The abstract calls this the average expert precision, so I read it as covering expert layers only; the wording does not settle it.
- **Granularity**: one bit-width per expert projection layer. The quantizer itself is group-wise with group size 128 and asymmetric (p.8).
- **Quantizer and calibration (p.8)**: GPTQ following Huang et al. (2024), calibrated with 128 samples from WikiText2. Split, sequence length, damping and block size are not stated.
- **$\alpha$ computation (p.8)**: FARMS 256 x 256, stride 256.
- **Baselines (p.8)**:
  - Uniform: same bit-width for all experts. For a budget of x.5 the first half of the MoE blocks gets x+1 bits and the second half x bits, following Huang et al. (2024).
  - PMQ (Huang et al., 2024): calibration-based; a block-wise linear program on expert activation frequency and reconstruction error (p.4). Figs. 1 and 6 draw its allocation as one bit-width per expert per block, with colour bars running from 1 to 3 (Fig. 1 is at the 2.5-bit budget; Fig. 6 does not state its budget). How the PMQ source paper itself defines the method is summarised in item 7 of the provenance cross-check below.
  - BSP (Li et al., 2024), Hessian (HAWQ-V2, Dong et al., 2020), AFG (Xie et al., 2025): only in some settings. BSP and Hessian appear only for Mixtral at 2.5 bits; AFG at 2.5 bits on three models (Table 1).
  - DynaMo (Zheng et al., 2025): numbers copied from the DynaMo paper (Table 10 caption, p.27).
- **Where baseline numbers come from**: stated in the paper only for DynaMo. PMQ was run by the authors for Fig. 1, App. A.1 and Table 2 (p.2, p.9, p.17). For Table 1 the paper does not say whether Uniform, PMQ, BSP, Hessian and AFG were re-run, nor which calibration set PMQ's allocation used. AFG has no perplexity (printed as a dash), which suggests copied numbers. Two AlphaQ authors (Yuexiao Ma, Xiawu Zheng) are also authors of AFG (p.1, p.16). The cross-check below shows that most Mixtral baseline cells coincide with the PMQ source paper.
- **Evaluation (p.8, p.23)**: WikiText2 perplexity; zero-shot accuracy with the EleutherAI LM Harness on PIQA, ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande (five tasks, main text) plus BoolQ (six tasks, appendix and Tables 3, 4). Domain tests: MMLU, HumanEval, GSM8K on Mixtral (Fig. 1); MMLU, MATH, CEval on OLMoE (Table 2). Perplexity sequence length, few-shot settings and harness version are not stated.
- **Hardware**: one NVIDIA A40 (48 GB) for the efficiency measurements (p.11). Hardware for quantization is not stated.
- **Seeds / repeats**: none reported.

### Provenance cross-check of the Mixtral baseline rows (not in the AlphaQ PDF)

Source for this subsection only: the local copy of Huang et al., the ICLR 2025 paper that defines PMQ (cited by AlphaQ as Huang et al., 2024): `ptq/inbox/text/MC-MoE.txt` and the rendered chunks `p007-009`, `p010-012`, `p016-018` under `ptq/inbox/text/2410.06270/`. Its Table 2 (its p.8), Table 4 (p.10), Table 7 (p.16), Table 9 (p.18) and its setup paragraph (p.7) were read in the text and confirmed on the rendered pages; its integer program (Eq. 4, p.6 there) was read from the text only. There is no note for that paper in this project. Everything here is my comparison; the AlphaQ paper says nothing about it.

Mixtral-8x7B, AlphaQ cells against the source's cells (source labels 2.54 and 2.05 are model-average bits):

| Row | Where | PPL | PIQA | ARC-e | ARC-c | HellaSwag | WinoG. | BoolQ |
|---|---|---|---|---|---|---|---|---|
| Full precision | AlphaQ Tables 1, 9 | 3.84 | 83.57 | 83.67 | 59.30 | 84.03 | 76.24 | 85.35 |
| Full precision | MC-MoE Tables 2, 7 | 3.84 | 85.20 | 84.01 | 57.17 | 81.48 | 75.93 | 85.35 |
| BSP, 2.5 | AlphaQ Table 1 | 13.61 | 68.23 | 54.97 | 28.38 | 55.61 | 62.19 | not shown |
| BSP, 2.54 | MC-MoE Tables 2, 7 | 13.61 | 68.23 | 54.97 | 28.38 | 55.61 | 62.19 | 68.16 |
| Hessian, 2.5 | AlphaQ Table 1 | 5.41 | 80.21 | 76.38 | 51.20 | 67.05 | 72.97 | not shown |
| Hessian, 2.54 | MC-MoE Tables 2, 7 | 5.41 | 80.21 | 76.38 | 51.20 | 78.05 | 72.97 | 81.11 |
| PMQ, 2.5 | AlphaQ Table 1 (BoolQ from Table 9) | 5.32 | 80.36 | 77.10 | 51.28 | 69.23 | 73.95 | 82.54 |
| PMQ, 2.54 | MC-MoE Tables 2, 7 | 5.09 | 80.52 | 77.10 | 51.28 | 79.03 | 73.95 | 82.54 |
| PMQ, 2 | AlphaQ Table 9 | 6.10 | 78.29 | 73.06 | 48.38 | 64.95 | 71.27 | 80.58 |
| PMQ, 2.05 | MC-MoE Tables 2, 7 | 5.91 | 79.16 | 73.06 | 48.38 | 74.95 | 71.27 | 80.58 |

What the comparison shows:

1. The BSP row is identical to the source, to two decimals, in perplexity and in all five tasks. The Hessian row is identical except HellaSwag (67.05 against 78.05). The PMQ rows are identical on ARC-e, ARC-c, WinoGrande and BoolQ at both budgets and differ on PIQA (80.36 against 80.52; 78.29 against 79.16), on HellaSwag (69.23 against 79.03; 64.95 against 74.95) and on perplexity (5.32 against 5.09; 6.10 against 5.91). The value 80.36 is the source's PIQA for PMQ at 2.42 bits.
2. The full-precision rows of the two papers differ on five of six tasks while the perplexity agrees. The natural reading is that the coinciding baseline cells were taken from the source. If so, they were produced under the source's evaluation settings and AlphaQ's own rows under different ones, and the comparison inside Table 1 is not protocol-matched for those cells.
3. Wherever a PMQ or Hessian cell differs from the source, it is less favourable to the baseline in AlphaQ's table. With the source's cells (my arithmetic), the five-task average at 2.5 bits would be 72.38 for PMQ and 71.76 for Hessian, both above AlphaQ's 70.76; PMQ's perplexity would be 5.09 against AlphaQ's 5.17, and 5.91 against 6.01 at 2 bits. Measured as a drop from each paper's own full-precision five-task average, PMQ loses 4.38 (76.76 to 72.38) and AlphaQ 6.60 (77.36 to 70.76).
4. The budget labels line up: the memory cells of AlphaQ's Table 11 for BF16, Uniform 2-bit, PMQ 2-bit and PMQ 2.5-bit equal the source's Table 4 cells for 16.00, Uni 2.00, PMQ 2.05 and PMQ 2.54 (96.80 / 26.31, 13.61 / 3.70, 13.41 / 3.73, 16.24 / 4.53 GB). The speedups differ (1.70×, 1.66×, 1.47× here against 1.72×, 1.67×, 1.63× there). The source says its parameter sizes include quantizer parameters and that its 16-bit Mixtral ran on two A100-80GB GPUs.
5. The uniform 2-bit row is not copied: AlphaQ reports perplexity 6.30 where the source reports 16.38 for the same 13.61 GB footprint. AlphaQ's uniform baseline is thus far stronger than the source's, while its PMQ perplexity is worse than the source's (5.32 against 5.09). The paper offers no explanation.
6. Fig. 1's C4-calibrated bars for HumanEval and GSM8K (29.3, 37.7) equal the source's Table 9 values for PMQ at 2.54 bits (29.34 pass@10 and 37.67) to rounding. The source's full-precision references there are 59.15 and 58.30. The MMLU bar (55.8) is close to the source's zero-shot 56.37.
7. PMQ as defined in the source: bit options 1, 2, 3 per expert; one integer program per MoE block with the block average fixed and at least one 3-bit and one 2-bit expert; allocation statistics from 128 C4 sequences of 2048 tokens; GPTQ for the rounding; non-MoE layers at 4 bits; experiments on Mixtral 8x7b and 8x22b only. The PMQ rows for DeepSeekV2-Lite, Qwen1.5-MoE, Qwen3-30B-A3B and OLMoE, and the 3-bit and 3.5-bit PMQ rows (which need a 4-bit option), must therefore be the AlphaQ authors' own adaptation. The paper does not describe it.

I cannot tell from the PDFs why the HellaSwag, PIQA and perplexity cells differ. The safe reading is that the Mixtral comparison against PMQ and Hessian in Table 1 should not be cited without checking the code.

## Results

All perplexities are WikiText2 unless noted. Accuracies in percent.

### Motivation figure (Fig. 1, p.2): Mixtral-8x7B, 2.5-bit budget, printed bar labels

| Allocation | MMLU | HumanEval | GSM8K |
|---|---|---|---|
| PMQ calibrated on C4 | 55.8 | 29.3 | 37.7 |
| PMQ calibrated on MATH | 47.4 | 13.7 | 41.0 |
| PMQ calibrated on GitHub-Code | 45.0 | 25.1 | 29.6 |
| AlphaQ | 58.6 | 29.5 | 42.6 |

No full-precision reference is shown. Spread across PMQ calibrations (my arithmetic): 10.8 on MMLU, 15.6 on HumanEval, 11.4 on GSM8K. AlphaQ's margin over the best PMQ variant: +2.8, +0.2, +1.6. Outside the AlphaQ PDF: the C4 bars for HumanEval and GSM8K equal the PMQ source paper's values to rounding, and that paper gives full-precision references of 59.15 (HumanEval pass@10) and 58.30 (GSM8K) (provenance cross-check under Experimental setup). If the protocols are the same, every allocation in this figure, AlphaQ included, loses half or more of HumanEval (29.5 against 59.15 at best) and between 15.7 and 28.7 points of GSM8K (my arithmetic).

### Table 1 (p.9): main results, five zero-shot tasks

| Model | Bits | Method | PPL | PIQA | ARC-e | ARC-c | HellaSwag | WinoG. | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral-8x7B | 16 | Original | 3.84 | 83.57 | 83.67 | 59.30 | 84.03 | 76.24 | 77.36 |
| | 2.5 | Uniform | 6.16 | 79.38 | 77.40 | 50.26 | 58.84 | 73.40 | 67.86 |
| | 2.5 | BSP | 13.61 | 68.23 | 54.97 | 28.38 | 55.61 | 62.19 | 53.88 |
| | 2.5 | Hessian | 5.41 | 80.21 | 76.38 | 51.20 | 67.05 | 72.97 | 69.56 |
| | 2.5 | AFG | - | 74.32 | 69.20 | 37.57 | 67.88 | 63.80 | 62.55 |
| | 2.5 | PMQ | 5.32 | 80.36 | 77.10 | 51.28 | 69.23 | 73.95 | 70.38 |
| | 2.5 | AlphaQ | 5.17 | 80.84 | 78.87 | 51.59 | 69.24 | 73.24 | 70.76 |
| | 3.5 | Uniform | 4.29 | 81.28 | 83.04 | 54.95 | 73.58 | 76.19 | 73.81 |
| | 3.5 | PMQ | 4.25 | 81.21 | 82.49 | 53.92 | 72.90 | 76.09 | 73.32 |
| | 3.5 | AlphaQ | 4.23 | 81.51 | 83.38 | 55.80 | 74.67 | 76.10 | 74.29 |
| DeepSeekV2-Lite | 16 | Original | 6.31 | 80.08 | 76.47 | 48.98 | 78.01 | 71.51 | 71.01 |
| | 2.5 | Uniform | 8.14 | 76.66 | 71.34 | 35.84 | 72.44 | 69.46 | 65.15 |
| | 2.5 | AFG | - | 74.32 | 69.20 | 37.57 | 67.88 | 63.80 | 62.55 |
| | 2.5 | PMQ | 6.95 | 77.86 | 71.68 | 37.37 | 72.76 | 69.06 | 65.75 |
| | 2.5 | AlphaQ | 6.64 | 78.02 | 73.77 | 39.22 | 73.38 | 69.30 | 66.74 |
| | 3.5 | Uniform | 6.83 | 79.21 | 74.56 | 44.57 | 76.27 | 70.83 | 69.09 |
| | 3.5 | PMQ | 6.57 | 79.63 | 75.26 | 45.83 | 76.97 | 71.04 | 69.75 |
| | 3.5 | AlphaQ | 6.44 | 79.89 | 75.51 | 46.51 | 77.21 | 71.21 | 70.07 |
| Qwen1.5-MoE | 16 | Original | 7.22 | 80.52 | 69.23 | 44.11 | 77.21 | 68.59 | 67.93 |
| | 2.5 | Uniform | 10.36 | 71.49 | 49.07 | 29.44 | 53.98 | 55.96 | 51.99 |
| | 2.5 | AFG | - | 77.53 | 61.07 | 31.20 | 72.77 | 62.12 | 60.94 |
| | 2.5 | PMQ | 9.01 | 77.58 | 60.56 | 36.26 | 70.69 | 65.82 | 62.18 |
| | 2.5 | AlphaQ | 8.14 | 78.21 | 66.97 | 42.72 | 71.81 | 66.12 | 65.17 |
| | 3.5 | Uniform | 8.13 | 79.31 | 66.81 | 41.51 | 74.52 | 67.54 | 65.94 |
| | 3.5 | PMQ | 7.42 | 80.31 | 69.02 | 43.81 | 77.13 | 68.50 | 67.75 |
| | 3.5 | AlphaQ | 7.38 | 80.46 | 69.15 | 44.33 | 77.70 | 68.55 | 68.04 |
| Qwen3-30B-A3B | 16 | Original | 8.71 | 80.25 | 79.29 | 55.80 | 77.75 | 71.11 | 72.84 |
| | 2.5 | Uniform | 10.29 | 78.07 | 75.93 | 50.07 | 71.72 | 68.01 | 68.76 |
| | 2.5 | PMQ | 10.94 | 76.61 | 68.43 | 45.99 | 72.13 | 66.22 | 65.88 |
| | 2.5 | AlphaQ | 9.27 | 78.34 | 75.87 | 50.35 | 74.49 | 68.71 | 69.56 |

Reading:

- As printed, AlphaQ has the best perplexity and the best five-task average in every block. For the Mixtral block this depends on baseline cells that do not match their source (provenance cross-check under Experimental setup). Cells where it is not best: Mixtral WinoG. at 2.5 (PMQ 73.95) and 3.5 (Uniform 76.19); Qwen1.5-MoE HellaSwag at 2.5 (AFG 72.77); Qwen3 ARC-e (Uniform 75.93); DeepSeekV2-Lite WinoG. at 2.5 (Uniform 69.46 against AlphaQ 69.30, yet the AlphaQ cell is the one in bold).
- The AFG row is digit-for-digit identical for Mixtral-8x7B and DeepSeekV2-Lite (74.32 / 69.20 / 37.57 / 67.88 / 63.80 / 62.55). At least one of the two rows is a copy error.
- The text (p.9) reports drops of 4.3, 2.8 and 6.6 at 2.5 bits for DeepSeekV2-Lite, Qwen1.5-MoE and Mixtral. These are absolute differences of the five-task averages (71.01 - 66.74, 67.93 - 65.17, 77.36 - 70.76), not relative percentages.
- Qwen1.5-MoE at 3.5 bits: 68.04 against 67.93 for the original, with perplexity 7.38 against 7.22.
- Mixtral at 3.5 bits is not near full precision: average 74.29 against 77.36, HellaSwag 74.67 against 84.03, perplexity 4.23 against 3.84.
- PMQ is below Uniform on Mixtral at 3.5 bits (73.32 against 73.81) and on Qwen3-30B-A3B at 2.5 bits (65.88 against 68.76, perplexity 10.94 against 10.29).
- Qwen3-30B-A3B is reported at one budget only, with no appendix table.

### Tables 7-9 (pp.24, 26): all four budgets, six zero-shot tasks

DeepSeekV2-Lite (Table 7):

| Bits | Method | PPL | PIQA | ARC-e | ARC-c | HellaSwag | WinoGrande | BoolQ | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Original | 6.31 | 80.08 | 76.47 | 48.98 | 78.01 | 71.51 | 65.00 | 70.01 |
| 2 | Uniform | 9.57 | 73.07 | 60.61 | 35.84 | 62.87 | 62.04 | 55.03 | 58.24 |
| 2 | PMQ | 7.99 | 75.14 | 61.68 | 37.37 | 66.20 | 68.11 | 57.66 | 61.03 |
| 2 | AlphaQ | 7.30 | 76.03 | 67.20 | 40.33 | 68.70 | 67.92 | 58.10 | 63.05 |
| 2.5 | Uniform | 8.14 | 76.66 | 71.34 | 35.84 | 72.44 | 69.46 | 57.58 | 63.89 |
| 2.5 | PMQ | 6.95 | 77.86 | 71.68 | 37.37 | 72.76 | 69.06 | 60.03 | 64.79 |
| 2.5 | AlphaQ | 6.64 | 78.02 | 73.77 | 39.22 | 73.38 | 69.30 | 60.45 | 65.69 |
| 3 | Uniform | 7.50 | 78.50 | 72.51 | 40.83 | 74.49 | 70.11 | 60.66 | 66.18 |
| 3 | PMQ | 6.70 | 79.16 | 73.15 | 41.44 | 75.04 | 70.23 | 61.53 | 66.76 |
| 3 | AlphaQ | 6.60 | 79.32 | 73.41 | 41.56 | 75.44 | 70.86 | 61.98 | 67.10 |
| 3.5 | Uniform | 6.83 | 79.21 | 74.56 | 44.57 | 76.27 | 70.83 | 62.50 | 67.99 |
| 3.5 | PMQ | 6.57 | 79.63 | 75.26 | 45.83 | 76.97 | 71.04 | 63.21 | 68.66 |
| 3.5 | AlphaQ | 6.44 | 79.89 | 75.51 | 46.51 | 77.21 | 71.21 | 63.85 | 69.03 |

Qwen1.5-MoE-A2.7B (Table 8):

| Bits | Method | PPL | PIQA | ARC-e | ARC-c | HellaSwag | WinoGrande | BoolQ | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Original | 7.22 | 80.52 | 69.23 | 44.11 | 77.21 | 68.59 | 79.57 | 69.87 |
| 2 | Uniform | 14.25 | 66.38 | 42.89 | 30.29 | 49.06 | 53.12 | 72.14 | 52.31 |
| 2 | PMQ | 10.47 | 74.76 | 59.05 | 34.56 | 64.34 | 64.72 | 74.52 | 61.99 |
| 2 | AlphaQ | 9.03 | 76.12 | 61.04 | 36.89 | 66.91 | 67.76 | 76.84 | 64.26 |
| 2.5 | Uniform | 10.36 | 71.49 | 49.07 | 29.44 | 53.98 | 55.96 | 68.69 | 54.77 |
| 2.5 | PMQ | 9.01 | 77.58 | 60.56 | 36.26 | 70.69 | 65.82 | 75.54 | 64.41 |
| 2.5 | AlphaQ | 8.14 | 78.21 | 66.97 | 42.72 | 71.81 | 66.12 | 78.41 | 67.37 |
| 3 | Uniform | 9.22 | 76.59 | 62.53 | 39.81 | 68.50 | 65.27 | 74.51 | 64.53 |
| 3 | PMQ | 7.85 | 79.82 | 68.19 | 42.55 | 76.15 | 68.22 | 77.89 | 68.80 |
| 3 | AlphaQ | 7.60 | 80.11 | 68.81 | 43.51 | 76.94 | 68.45 | 77.81 | 69.27 |
| 3.5 | Uniform | 8.13 | 79.31 | 66.81 | 41.51 | 74.52 | 67.54 | 76.81 | 67.75 |
| 3.5 | PMQ | 7.42 | 80.31 | 69.02 | 43.81 | 77.13 | 68.50 | 79.22 | 69.67 |
| 3.5 | AlphaQ | 7.38 | 80.46 | 69.15 | 44.33 | 77.70 | 68.55 | 79.45 | 69.86 |

Mixtral-8x7B (Table 9):

| Bits | Method | PPL | PIQA | ARC-e | ARC-c | HellaSwag | WinoGrande | BoolQ | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Original | 3.84 | 83.57 | 83.67 | 59.30 | 84.03 | 76.24 | 85.35 | 78.69 |
| 2 | Uniform | 6.30 | 74.81 | 71.09 | 40.44 | 54.04 | 65.75 | 72.57 | 63.12 |
| 2 | PMQ | 6.10 | 78.29 | 73.06 | 48.38 | 64.95 | 71.27 | 80.58 | 69.42 |
| 2 | AlphaQ | 6.01 | 78.52 | 74.62 | 46.59 | 64.76 | 71.31 | 80.39 | 69.36 |
| 2.5 | Uniform | 6.16 | 79.38 | 77.40 | 50.26 | 58.84 | 73.40 | 82.01 | 70.22 |
| 2.5 | PMQ | 5.32 | 80.36 | 78.45 | 51.58 | 69.23 | 73.95 | 82.54 | 72.35 |
| 2.5 | AlphaQ | 5.17 | 80.84 | 78.87 | 51.59 | 69.24 | 73.24 | 82.57 | 72.39 |
| 3 | Uniform | 4.91 | 80.20 | 79.55 | 49.57 | 70.23 | 74.19 | 82.01 | 72.62 |
| 3 | PMQ | 4.41 | 81.39 | 82.53 | 53.75 | 73.03 | 75.77 | 83.18 | 74.94 |
| 3 | AlphaQ | 4.37 | 81.56 | 82.32 | 54.44 | 73.47 | 77.27 | 83.64 | 75.45 |
| 3.5 | Uniform | 4.29 | 81.28 | 83.04 | 54.95 | 73.58 | 76.19 | 84.36 | 75.57 |
| 3.5 | PMQ | 4.25 | 81.21 | 82.49 | 53.92 | 72.90 | 76.09 | 83.84 | 75.08 |
| 3.5 | AlphaQ | 4.23 | 81.51 | 83.38 | 55.80 | 74.67 | 76.10 | 84.45 | 75.98 |

AlphaQ minus PMQ, from Tables 7-9 as printed (my arithmetic; perplexity difference / six-task average difference):

| Budget | Mixtral-8x7B | DeepSeekV2-Lite | Qwen1.5-MoE |
|---|---|---|---|
| 2 | -0.09 / -0.06 | -0.69 / +2.02 | -1.44 / +2.27 |
| 2.5 | -0.15 / +0.04 | -0.31 / +0.90 | -0.87 / +2.96 |
| 3 | -0.04 / +0.51 | -0.10 / +0.34 | -0.25 / +0.47 |
| 3.5 | -0.02 / +0.90 | -0.13 / +0.37 | -0.04 / +0.19 |

Reading (Reader):

- Perplexity favours AlphaQ in all 12 cells. The six-task average favours AlphaQ in 11 of 12; on Mixtral at 2 bits PMQ is ahead (69.42 against 69.36).
- The gain is large where the paper says $\alpha$ varies most (DeepSeekV2-Lite, Qwen1.5-MoE; p.6) and at the lowest budgets. On Mixtral it is at most 0.15 perplexity.
- In bits: compare AlphaQ at budget $b$ with PMQ at $b+0.5$ (nine pairs in Tables 7-9). PMQ with the extra half bit wins on both metrics in six pairs (for example DeepSeekV2-Lite, PMQ at 2.5 bits 6.95 / 64.79 against AlphaQ at 2 bits 7.30 / 63.05). One pair is about level: Qwen1.5-MoE, AlphaQ at 2 bits 9.03 / 64.26 against PMQ at 2.5 bits 9.01 / 64.41. Two pairs split: DeepSeekV2-Lite, AlphaQ at 2.5 bits has the lower perplexity (6.64 against 6.70 for PMQ at 3 bits) but the lower accuracy (65.69 against 66.76); Mixtral, AlphaQ at 3 bits has the higher accuracy (75.45 against 75.08 for PMQ at 3.5 bits) but the higher perplexity (4.37 against 4.25). So relative to PMQ the method is worth about half a bit in its best case and less elsewhere. Against Uniform it is worth more: on Qwen1.5-MoE, AlphaQ at 2 bits is level with Uniform at 3 bits (9.22 / 64.53).
- Checks on the printed averages are listed under Limitations.
- All of the above takes the PMQ rows as printed. For Mixtral they do not match the PMQ source paper (provenance cross-check under Experimental setup).

### Calibration-domain test (Table 2, p.10): OLMoE-1B-7B, 3-bit budget

| Method | MMLU | MATH | CEval | Avg. |
|---|---|---|---|---|
| BF16 | 53.40 | 21.40 | 31.06 | 35.29 |
| Uniform 3-bit | 43.56 | 11.45 | 27.19 | 27.40 |
| PMQ (C4) | 43.80 | 12.07 | 25.11 | 26.99 |
| PMQ (CEval-dev) | 44.04 | 11.15 | 22.66 | 25.95 |
| PMQ (MATH) | 44.43 | 12.82 | 22.96 | 26.74 |
| PMQ (C4+CEval-dev) | 44.79 | 11.71 | 23.03 | 26.51 |
| PMQ (C4+MATH) | 44.38 | 12.91 | 25.78 | 27.69 |
| PMQ (MATH+CEval-dev) | 44.33 | 12.37 | 21.99 | 26.23 |
| AlphaQ | 44.75 | 13.11 | 28.72 | 28.86 |

Reading (Reader): spread across the six PMQ variants is 0.99 on MMLU, 1.76 on MATH, 3.79 on CEval. AlphaQ is best on MATH, CEval and the average; PMQ (C4+CEval-dev) is best on MMLU. Five of six PMQ variants are below Uniform on the average, and all six are below Uniform on CEval. AlphaQ over Uniform: +1.46 average. Every method loses 8.6 to 9.8 points of MMLU against BF16.

### Comparison with DynaMo (Table 10, p.27): OLMoE-1B-7B, 3-bit

| Method | WikiText PPL | C4 PPL | ARC-Challenge | ARC-Easy | PIQA |
|---|---|---|---|---|---|
| DynaMo | 9.64 | 15.31 | 25.85 | 43.52 | 58.87 |
| AlphaQ | 9.19 | 14.64 | 26.91 | 46.11 | 60.08 |

DynaMo's row is copied from its paper. This is the only place a non-WikiText2 perplexity appears.

### Efficiency (Table 11, p.27; Fig. 5, p.11; Table 12, p.28; Table 6, p.12)

| Model | Method | Budget | Speedup | Params (GB) | Act. Params (GB) |
|---|---|---|---|---|---|
| Mixtral-8x7B | BF16 | 16-bit | 1.00× | 96.80 | 26.31 |
| | Uniform | 2-bit | 1.70× | 13.61 | 3.70 |
| | PMQ | 2-bit | 1.66× | 13.41 | 3.73 |
| | PMQ | 2.5-bit | 1.47× | 16.24 | 4.53 |
| | AlphaQ | 2-bit | 1.69× | 13.41 | 3.75 |
| | AlphaQ | 2.5-bit | 1.50× | 16.30 | 4.52 |
| | AlphaQ | 3-bit | 1.31× | 19.12 | 5.27 |
| | AlphaQ | 3.5-bit | 1.17× | 22.03 | 5.81 |
| Qwen1.5-MoE | BF16 | 16-bit | 1.00× | 28.94 | 5.74 |
| | AlphaQ | 2.5-bit | 1.22× | 6.37 | 1.16 |
| | AlphaQ | 3.5-bit | 1.12× | 7.60 | 1.45 |

- Fig. 5(b) prints the same footprints rounded: Mixtral 96.8, 13.4, 16.3, 19.1, 22.0; Qwen1.5-MoE 28.9, 6.4, 7.6.
- Compression ratios stated: 7.2× at 2 bits and 4.4× at 3.5 bits on Mixtral (p.27). My arithmetic agrees (96.80 / 13.41 = 7.22, 96.80 / 22.03 = 4.39). For Qwen1.5-MoE at 3.5 bits, 28.94 / 7.60 = 3.81.
- Whole-model bits per parameter implied by Table 11, assuming the BF16 figure is 16 bits per parameter (my arithmetic): Mixtral 2.22, 2.69, 3.16, 3.64 at nominal 2, 2.5, 3, 3.5; Qwen1.5-MoE 3.52 and 4.20 at nominal 2.5 and 3.5. For Mixtral the nominal 2 and 2.5 budgets are what the PMQ source paper labels 2.05 and 2.54 model-average bits (provenance cross-check); the remaining gap to 2.22 and 2.69 is storage beyond the nominal bits, such as quantizer parameters.

Decode backends on the 2-bit Mixtral model (Table 12, p.28):

| Decode backend | Token rate (token/sec) |
|---|---|
| Unpack + Dequant + GEMM | 6.43 |
| Fused Kernel | 9.84 |
| Fused Kernel + metadata caching | 10.36 |

Metadata caching raises peak GPU memory from 13418 MiB to 14259 MiB (+841 MiB) on the 2-bit Mixtral model (p.27). Profiling claims without numbers (App. A.11, p.27): prefill is compute-bound and the two-stage backend (unpack and dequantize, then GEMM) works well there; decode is memory-bound and dominated by host-to-device copies between the two stages, which the fused kernel removes.

Offline cost of PL_Alpha_Hill (Table 6, p.12):

| Model | # Modules | Total time (s) | Per-module (ms) |
|---|---|---|---|
| OLMoE-1B-7B | 3152 | 180.28 | 57.19 |
| Qwen3-30B-A3B | 12448 | 549.26 | 44.12 |

### Descriptive figures

- Fig. 3 (p.6): per-block boxplots of PL_Alpha_Hill over all up/gate/down projections for Mixtral-8x7B, DeepSeekV2-Lite and Qwen1.5-MoE; y-axis ticks 3 to 6. The paper's reading: Mixtral has small within-block variance, the two fine-grained MoEs much larger (p.6).
- Fig. 4 (p.7), Fig. 8 (p.20): layer-wise and expert-wise PL_Alpha_Hill in sampled blocks. Visual impression of Fig. 4: attention bars sit below expert bars and the router bar is the lowest in the Mixtral and Llama-MoE-3.5B panels. No values printed.
- Fig. 9 (p.21): the same for four dense models. Visual impression: Q is among the shortest bars and Up and Down the tallest in most Llama3 and Qwen1.5-4B panels.
- Figs. 12-14 (pp.24-25): AlphaQ allocations at the 2-bit budget, layer-wise and expert-wise, as expert_id against layer_id heatmaps with a 1 to 4 colour bar. The layer_id axis (tick labels 1 to 26 for DeepSeekV2-Lite, 0 to 20 for Qwen1.5-MoE, 0 to 30 for Mixtral) indexes blocks, not layers in the sense of App. A.2 (my reading). Visual impression: many 1-bit and 3-bit cells for DeepSeekV2-Lite and Qwen1.5-MoE, mostly 2-bit cells for Mixtral.
- Fig. 6 (p.17): per-expert activation frequency on Mixtral-8x7B for C4, MATH and GitHub-Code (colour scale ticks 0.1 to 0.4) and the PMQ allocation each produces. The paper's reading is that activation frequencies change markedly with the calibration set and so do the allocations. No values printed.
- Fig. 2 (p.3, right panel): radar charts for DeepSeekV2-Lite and Qwen1.5-MoE at the 2.5-bit budget with Uniform, AFG, PMQ, AlphaQ over six tasks including BoolQ. The caption does not mention this panel, and AFG's BoolQ values appear in no table.

## Ablations and sensitivity

### Components (Table 3, p.10): OLMoE-1B-7B, 3-bit budget, six zero-shot tasks

| Method | PPL | Avg. Acc. |
|---|---|---|
| BF16 | 7.95 | 70.45 |
| Uniform 3-bit | 11.78 | 64.73 |
| Noise-only | 11.22 | 63.74 |
| Alpha-only | 10.03 | 66.23 |
| Alpha+Noise (Direct) | 9.56 | 66.81 |
| Alpha+Noise (Ours) | 9.19 | 67.11 |

- $\alpha$ alone is a stronger signal than the noise term alone. Noise-only improves perplexity over Uniform but lowers accuracy (63.74 against 64.73).
- The variants are not defined by equations. The caption says Direct multiplies Alpha and Quantization Noise directly. My reading: Noise-only uses $\mathrm{Var}(W_l)2^{-2b}$, Alpha-only uses $(\tilde\alpha/\alpha_l)^{\gamma}2^{-2b}$, and Direct drops the exponent. Taken literally, multiplying by $\alpha_l$ itself would reverse the importance order, so the definition needs the code.
- One model, one budget.

### Budget scope (Table 4, p.10): global against block-wise, six zero-shot tasks

| Bits | Budget | Mixtral PPL | Mixtral Acc. | DeepSeekV2-Lite PPL | DeepSeekV2-Lite Acc. |
|---|---|---|---|---|---|
| 2.5 | Block | 5.81 | 71.68 | 6.99 | 64.61 |
| 2.5 | Global (Ours) | 5.17 | 72.39 | 6.64 | 65.69 |
| 3.5 | Block | 4.71 | 72.56 | 6.59 | 68.72 |
| 3.5 | Global (Ours) | 4.23 | 75.98 | 6.44 | 69.03 |

Reader, comparing with Tables 7 and 9: block-wise AlphaQ does not beat PMQ, which is itself block-wise, on perplexity in any of the four cells, and is ahead on accuracy in only one (by 0.06). Mixtral 2.5: 5.81 / 71.68 against PMQ 5.32 / 72.35. Mixtral 3.5: 4.71 / 72.56 against PMQ 4.25 / 75.08, and against Uniform 4.29 / 75.57. DeepSeekV2-Lite 2.5: 6.99 / 64.61 against PMQ 6.95 / 64.79. DeepSeekV2-Lite 3.5: 6.59 / 68.72 against PMQ 6.57 / 68.66.

### Granularity (Table 5, p.10): expert-wise against layer-wise, perplexity

| Model | 2-bit Expert | 2-bit Layer | 3-bit Expert | 3-bit Layer |
|---|---|---|---|---|
| Mixtral 8x7B | 6.28 | 6.11 | 4.72 | 4.37 |
| DeepSeekV2-Lite | 7.47 | 7.30 | 6.81 | 6.69 |

Reader, comparing with Tables 7 and 9: expert-wise AlphaQ is worse than PMQ in three of four cells (Mixtral 6.28 against 6.10 and 4.72 against 4.41; DeepSeekV2-Lite 6.81 against 6.70) and better in one (7.47 against 7.99). Two of the Layer cells do not match the AlphaQ rows elsewhere: Mixtral 2-bit 6.11 here against 6.01 in Table 9, DeepSeekV2-Lite 3-bit 6.69 here against 6.60 in Table 7.

### Sensitivity to $\gamma$ (Fig. 11, p.22)

Perplexity against $\gamma$ for DeepSeekV2-Lite ($\gamma$ from 0 to 40, y ticks 8 to 12), Qwen1.5-MoE (0 to 40, y ticks 10 to 20) and Mixtral 8x7B (0 to 300, y ticks 6.0 to 7.0). The caption says the two fine-grained MoEs are more sensitive than Mixtral. Visual impression: U-shaped curves, rising steeply at the high end for the first two. Not given: the curve values, the bit budget of the sweep, and the default $\gamma$ of any model; the default is not marked on the plots. The y ranges are compatible with the 2-bit rows of Tables 7-9 (my inference from axis ticks).

### Module-level check of the cost model (App. A.5, p.19; Fig. 10, p.22)

One sampled projection module at a time is quantized to 2 bits with everything else in full precision, and the perplexity increase is recorded. Panel (a): Llama 3.2-3B and OLMoE-1B-7B, quantization noise on x, PL_Alpha_Hill on y, colour scale for the perplexity increase running from 0.034 to 0.139. Panel (b): Mixtral-8x7B and DeepSeekV2-Lite, perplexity increase (axis 0.0 to 0.2) against PL_Alpha_Hill, against quantization noise, and against alpha-scaled noise. The paper's claim is that the alpha-scaled noise gives the clearest monotone trend. Not given: number of modules, how they were sampled, the quantizer used, the evaluation set, any rank-correlation statistic. Visual impression of panel (b): the trend against alpha-scaled noise is carried mostly by the Mixtral points.

### Dense models (App. A.4, p.19; Fig. 9)

Presented as supporting evidence that expert- and block-level heterogeneity matters most for MoE. No quantization result on a dense model.

## Limitations

### Stated by the authors (App. A.12, p.28)

1. Weight-only. Extending the allocation to activation bit-widths is left open.
2. Spectral heavy-tailedness is a proxy for importance. It is said to hold for the MoE language models tested and for vision models; generality to other model types and MoE designs is unvalidated.
3. Only the allocation is freed from calibration data. Data-dependent steps such as GPTQ's error compensation can still inject calibration-domain bias.
4. Not every existing MoE quantization or compression method is compared.

Also footnote 2 (p.5): the Hill-based score is biased relative to the fitted HT-SR exponent.

### Reader's limitations

**A. The comparison does not isolate the calibration-free signal.**

- AlphaQ differs from PMQ in several ways at once: the signal ($\alpha$ against activation frequency and reconstruction error), the budget scope (global against per block, p.4), the granularity (per layer against per expert, Figs. 1 and 6), and the bit menu (1 to 4 against 1 to 3: PMQ's plotted allocations have colour bars from 1 to 3 in Figs. 1 and 6, and the PMQ source paper restricts the options to 1, 2 and 3 bits, see the provenance cross-check).
- On Mixtral the PMQ, Hessian and BSP rows do not appear to be a like-for-like re-run. Most of their cells are identical to the PMQ source paper, whose full-precision row differs from AlphaQ's, and the cells that differ from the source all make the baselines look worse. With the source's cells PMQ is ahead of AlphaQ at 2.5 bits on perplexity (5.09 against 5.17) and on the five-task average (72.38 against 70.76), though that comparison is not protocol-matched either (provenance cross-check, my arithmetic). The claim that AlphaQ beats PMQ on Mixtral therefore rests on cells whose origin the paper does not document.
- The paper's own ablations show that with the scope or the granularity matched, AlphaQ is not better than PMQ on Mixtral and is mixed on DeepSeekV2-Lite (Tables 4 and 5 against Tables 7 and 9, numbers above). The gain over PMQ therefore appears to come from combining a global budget with layer-level granularity. Whether a calibration-based signal would do as well or better inside the same global layer-level program is untested.
- GEMQ, a global calibration-based allocator, is cited (p.2, p.4) but not compared.
- On Mixtral at 3.5 bits, block-wise allocation by $\alpha$ (4.71 / 72.56) is worse than Uniform (4.29 / 75.57), whose rule is simply 4 bits for the first half of the blocks and 3 bits for the second. Redistributing bits by $\alpha$ inside each block does worse there than a split by depth.

**B. Statistical support.**

- No seeds, repeats or variance anywhere. Several margins are small: Mixtral six-task average +0.04 at 2.5 bits and -0.06 at 2 bits; Qwen1.5-MoE +0.19 at 3.5 bits; cells such as 51.59 against 51.58 and 69.24 against 69.23 are bolded as wins (Table 9).
- Each model has one run per budget; Qwen3-30B-A3B has one budget.

**C. Evidence for the motivating claim.**

- Fig. 1 supports calibration sensitivity, not a clean in-domain advantage. GitHub-Code calibration is not the best PMQ variant on HumanEval (25.1 against 29.3 for C4); C4 is the best PMQ variant on MMLU and HumanEval. Only MATH calibration wins its own domain (GSM8K 41.0).
- Table 2 points the same way: CEval-dev calibration gives a lower CEval score than C4 calibration (22.66 against 25.11), and every PMQ variant is below Uniform on CEval. What the data show is variance across calibration sets, with PMQ often below Uniform, rather than overfitting to the calibration domain.
- Fig. 1 has no full-precision reference, one model and one budget.
- The split of MATH used for calibration is not stated, while MATH is also an evaluation set in Table 2.

**D. Evaluation protocol.**

- GPTQ is calibrated on WikiText2 and perplexity is reported on WikiText2 (p.8). All methods share this, so the ranking is not biased by it, but absolute perplexities are in-distribution. The only out-of-distribution perplexity is the C4 column of Table 10.
- The granularity ablation (Table 5) and the $\gamma$ sweep (Fig. 11) report perplexity only, on the distribution GPTQ was calibrated on.
- Downstream evidence is mostly multiple-choice. Generative tasks appear only in Fig. 1.
- BSP is far below Uniform (13.61 against 6.16 perplexity), and PMQ is below Uniform in several settings. Weak baselines inflate apparent gains; no tuning details are given. The BSP row coincides with the PMQ source paper, whose own uniform 2-bit perplexity is 16.38, so it comes from a weaker pipeline than the Uniform row beside it (provenance cross-check).
- The DynaMo comparison is cross-paper and unmatched. Its AlphaQ accuracies (ARC-Challenge 26.91, ARC-Easy 46.11, PIQA 60.08) cannot come from the same protocol as Table 3: if they were three of the six tasks behind the 67.11 average, the other three would need to average 89.85 (my arithmetic), far above the BF16 model's own six-task average of 70.45. This assumes the six tasks of Table 3 are those listed in App. A.8, which the Table 3 caption does not confirm. The protocol of Table 10 is not described.
- No dense-model quantization result, although Fig. 9 is used as evidence.

**E. Bit and memory accounting.**

- The budget counts expert layers only (my reading of p.8); attention and router sit at 4 bits. Table 11 implies 3.52 and 4.20 whole-model bits per parameter for Qwen1.5-MoE at nominal 2.5 and 3.5. The headline result of matching full precision at 3.5 bits is a model of about 4.2 bits per parameter overall.
- Group-wise asymmetric quantization with group size 128 carries per-group scale and zero-point metadata. The paper does not say whether its Params column counts it. The BF16, Uniform and PMQ memory cells equal those of the PMQ source paper, which states that its parameter sizes include quantizer parameters (provenance cross-check).
- Budgets are only approximately matched in bytes: Uniform 2-bit is 13.61 GB against 13.41 GB for PMQ and AlphaQ; PMQ 2.5-bit is 16.24 GB against 16.30 GB for AlphaQ (Table 11).

**F. Efficiency claims.**

- The abstract claims more than 4× memory compression on Qwen1.5-MoE at 3.5 bits. Table 11 gives 28.94 / 7.60 = 3.81×. The 4.4× figure belongs to Mixtral. The body text says about one quarter (p.3, p.11).
- The BF16 Mixtral model is 96.80 GB (Table 11) and the stated GPU has 48 GB (p.11). How the BF16 baseline was run is not stated, so the speedup denominators for Mixtral are undefined in the paper. The PMQ source paper, whose memory cells Table 11 reproduces, ran its 16-bit Mixtral on two A100-80GB GPUs and reports different speedups for the same Uniform and PMQ models (provenance cross-check).
- The speedup metric is not defined (prefill or decode, batch size, sequence length). The text says Table 12 reports end-to-end speedups (p.28); the table has only decode token rates.
- It is not stated whether Uniform and PMQ were timed on the same fused backend as AlphaQ. Fig. 5(a) draws four budget points for each of Uniform, PMQ and AlphaQ (visual count of markers), but Table 11 tabulates Uniform only at 2 bits and PMQ only at 2 and 2.5 bits, so the other baseline speedups are printed nowhere.
- The frontier claim (p.11) is not strict at 2 bits: PMQ has higher accuracy (69.42 against 69.36) at lower speedup (1.66× against 1.69×).
- Speedups are modest: 1.17× at 3.5 bits on Mixtral, 1.12× on Qwen1.5-MoE.

**G. Theory.**

- The premise that smaller $\alpha$ means more quantization-sensitive is tested only by a scatter plot without statistics (Fig. 10) and a one-model ablation (Table 3).
- The claim that $\alpha$ is globally comparable is exercised only among expert projections. The layers whose $\alpha$ differs most from the experts (attention and router, Fig. 4, visual) are excluded from the allocation and fixed at 4 bits.
- The noise model is used outside its regime (1 to 2 bits) and for a different quantizer (see Mathematics).
- The default $\gamma$ is a heuristic set by the two extreme layers, its values are not printed, and the only validation is a perplexity sweep on the test metric (Fig. 11).
- The objective is layer-additive with no input-dependent term, and it is not invariant to function-preserving rescaling (Reader's derivation 6).
- The 1-bit option is allocated often at the 2-bit budget (Figs. 12-14, visual), but how a 1-bit layer is quantized is not described.

**H. Inconsistencies and likely table errors in the PDF.**

- Table 1: AFG rows identical for Mixtral-8x7B and DeepSeekV2-Lite. The DeepSeekV2-Lite radar in Fig. 2 draws AFG inside the other methods on WinoGrande and HellaSwag, which fits the row belonging to DeepSeekV2-Lite; if so the Mixtral row is the copy (my inference from the plot's shape).
- Table 1 against Table 9, PMQ on Mixtral at 2.5 bits: ARC-e 77.10 against 78.45, ARC-c 51.28 against 51.58. With Table 9's values the five-task PMQ average would be 70.71, not 70.38, and AlphaQ's lead in Table 1 would shrink from 0.38 to 0.04 (my arithmetic). Table 1's two values are the ones that match the PMQ source paper.
- Table 9, 2.5-bit rows: the six entries average 72.69 (PMQ) and 72.73 (AlphaQ); printed 72.35 and 72.39. Both are off by the same 0.335.
- Table 8, AlphaQ at 3.5 bits: the six entries average 69.94; printed 69.86.
- Table 7: Uniform ARC-c is 35.84 at both 2 and 2.5 bits, and PMQ ARC-c is 37.37 at both. Table 9: Uniform BoolQ is 82.01 at both 2.5 and 3 bits. Possible copy errors.
- Mis-bolded cells: Table 9, 2-bit ARC-c bolds AlphaQ 46.59 although PMQ has 48.38; Tables 1 and 7, DeepSeekV2-Lite 2.5-bit WinoGrande bolds AlphaQ 69.30 although Uniform has 69.46.
- Table 5 Layer cells against Tables 7 and 9 (6.11 against 6.01; 6.69 against 6.60).
- $\tilde\alpha$ is the median on p.6 and the mean on p.22 (harmless, see Reader's derivation 1).
- Speedup at 2 bits is 1.68× in the text (p.11) and 1.69× in Table 11. Token rate is 10.3 in the text (p.28) and 10.36 in Table 12. The memory increase is printed as about 6.1%; 841 / 13418 is 6.27% (my arithmetic).
- Baseline provenance on Mixtral: several PMQ and Hessian cells differ from the PMQ source paper while the neighbouring cells are identical to it (see the provenance cross-check under Experimental setup).
- A block has two modules on p.4 and three on p.17.
- The claim of "consistently stronger results across models and budgets" (Sec. 4.2, p.8) holds for perplexity and for the averages in Table 1, but not for the Mixtral 2-bit average in Table 9.

## Relation to other work in this project

Prior MoE work as the paper itself positions it (Sec. 2.1, pp.3-4). Of these only MoEQuant has a note in this project (`MoEQuant.md`, added while this note was being written); the PMQ source paper is in the inbox without a note and was used for the provenance cross-check above:

- PMQ (MC-MoE): block-wise linear program on activation frequency and reconstruction error from calibration data.
- GEMQ: the same idea with precision allocated at a global level.
- MxMoE: activation frequency and sensitivity from calibration data, used to generate customised kernels.
- MoEQuant: expert-balanced sampling of calibration data; improves the quantizer but leaves allocation dependent on calibration.
- DynaMo: models expert dynamics across input distributions; the paper notes its experiments only move between general-purpose corpora such as WikiText2 and C4.

Comparison with notes in `ptq/papers/`. Statements about those papers come from the notes, not from the AlphaQ PDF:

- **Colla-Q (`Colla-Q.md`)**. The closest relative: the same problem (bits per expert in MoE blocks), the same pipeline shape (attention and router at 4 bits, GPTQ on WikiText2 for the rounding), and a competing answer to calibration dependence. Colla-Q keeps calibration data but scores experts by a variance ratio of their output activations, which that note records as nearly identical across calibration sets on Mixtral (similarity 98.2 to 98.9 against 72.0 to 86.0 for PMQ's metric, its Table 4). It uses per-block budgets, bits 1 to 3 and one bit-width per expert. Points of contact:
  - Support for AlphaQ's premise. Colla-Q's Table 18 has PMQ at 1.57 bits doing best with matched calibration in all six model-task columns, with a spread of up to 8.4 points. That is cleaner in-domain evidence than AlphaQ's own Fig. 1 and Table 2.
  - Disagreement on structure. Colla-Q finds per-expert allocation at least as good as per-linear-layer allocation (+0.1, +0.9, +2.7 on its eight-task average at 2.54, 2.05, 1.57 bits) and never moves bits between blocks. AlphaQ finds layer-wise better than expert-wise (Table 5, perplexity only) and needs the global budget for its gain (Table 4).
  - Baseline cells. Colla-Q's PMQ row for Mixtral at 2.54 bits (PIQA 80.5, ARC-e 77.1, ARC-c 51.3, BoolQ 82.5, HellaSwag 79.0, WinoGrande 74.0) agrees with the PMQ source paper, not with AlphaQ's PIQA and HellaSwag cells.
  - HellaSwag is the outlier task. At this budget the best rows of AlphaQ's Table 1 have HellaSwag 67 to 69 (Hessian 67.05, AFG 67.88, PMQ 69.23, AlphaQ 69.24), whereas Colla-Q's note has 78.1 to 79.0 for MxMoE, Colla-Q and PMQ, and the PMQ source paper has 78.05 and 79.03 for Hessian and PMQ. The full-precision values agree (84.03 here, 84.0 in Colla-Q's note). So quantized Mixtral scores about 9 to 10 points lower on HellaSwag in AlphaQ's tables than in the other two papers at the same nominal budget. I cannot tell whether this is the quantizer, the evaluation, or transcription.
  - There is no head-to-head comparison, and Colla-Q reports no perplexity.
- **MoEQuant (`MoEQuant.md`)**. Complementary. MoEQuant keeps uniform bit-widths and changes the calibration side of the quantizer (expert-balanced self-generated calibration text and a gate-weighted Hessian), which is exactly the part AlphaQ leaves calibration-dependent (limitation 3). That note also records that 4-bit GPTQ on MoE models can leave perplexity almost unchanged while generation tasks fall sharply (DeepSeek-MoE-16B-Chat: WikiText2 7.35 to 7.55 with HumanEval 24.39 to 13.41). AlphaQ's evidence is mostly perplexity and multiple-choice accuracy, so the same blind spot may apply; its only generative numbers are in Fig. 1. The two papers share full-precision WikiText2 references (3.84 for Mixtral, 7.22 for the Qwen MoE model).
- **EAQuant (`EAQuant.md`)**. Weight-and-activation PTQ for MoE models. It treats the router as a sensitive component and keeps it at W8A8 in its main tables. AlphaQ fixes the router at 4-bit weights for all budgets and reports no router ablation.
- **Q-Palette (`Q-Palette.md`)**. Same optimisation shape: a multiple-choice knapsack over per-layer quantizer choices, with loss $\sum_l a_l\,\mathrm{err}_l$ and a closed-form relaxed solution $b_l^*=\tfrac12\log_2(a_l/(d^{in}_ld^{out}_l))+C$. Q-Palette measures the sensitivity $a_l$ by noise injection and KL on model-generated tokens ($16\times L$ evaluations, data-free in the sense of no external corpus) and uses relative error. AlphaQ replaces the measured $a_l$ with $(\tilde\alpha/\alpha_l)^{\gamma}$ at a cost of tens of milliseconds per layer and no forward pass, and uses absolute weight variance. AlphaQ adds a much cheaper sensitivity proxy; it does not show the proxy agrees with a measured one.
- **BAQ (`BAQ.md`)**. Same $c\,2^{-2R}$ noise model from $\Delta^2/12$, there with Hessian-based sensitivities and allocation across columns inside a layer. BAQ reports that a single cross-layer reference loss degraded performance and so fixes the budget per layer. AlphaQ reports the opposite for MoE experts: a global budget beats per-block budgets (Table 4). The two differ in the signal used to compare layers, which is the point at issue.
- **AMQ (`AMQ.md`)**. Per-layer 2/3/4-bit allocation by evolutionary search on a calibration JSD, with 5 to 44 hours of search on one or two A100s. AMQ's one-shot and greedy sensitivity heuristics lose to search, which is some evidence against additive per-layer costs like Eq. 5 (that note cautions the heuristics used only 2 and 4 bits). On dense models AMQ finds Q and K the first to go to low bits, with early V and some Down projections the most sensitive. AlphaQ's Fig. 9 draws Q with the lowest $\alpha$ and Up and Down with the highest (visual), which AlphaQ's rule would read as Q most important and Down least. The two orderings disagree for dense models. AlphaQ never tests its rule there.
- **BRECQ (`BRECQ.md`)**. Criticises layer-additive mixed-precision sensitivity for ignoring cross-layer terms and stores pairwise intra-block sensitivity at 2 bits. The same criticism applies to Eq. 5.
- **SliM-LLM (`SliMLLM.md`) and AQLM (`AQLM.md`)**. Both report Mixtral-8x7B near 2 bits: SliM-LLM 7.44 perplexity (GPTQ 16.38); AQLM 4.61 at 1.98 bits and QuIP# 4.75 at 2.01 bits against a 3.46 full-precision reference. AlphaQ's 2-bit Mixtral is 6.01 with a 3.84 reference, attention and router at 4 bits. Protocols and bit accounting differ, so these are not comparable rows, but the size of the gaps suggests that at 2 bits the choice of quantizer matters more than the 0.09 perplexity AlphaQ gains over PMQ.
- **SmoothQuant (`SmoothQuant.md`), AWQ (`AWQ.md`)**. SmoothQuant's Mixtral full-precision perplexity at sequence length 2048 is 3.842, which matches AlphaQ's 3.84 and suggests the same evaluation length (my inference; AlphaQ does not state it). AWQ reports 5.94 for the same model under its protocol.
- **Calibration sensitivity notes (`CalibrationOutliers.md`, `FragCal.md`, `AWQ.md`)**. CalibrationOutliers finds calibration content barely matters for modern dense models at W4. FragCal finds it matters below 4 bits for some quantizers, with GPTQ at W3 not significant, and reports GPTQ seed standard deviations of 0.13 to 0.56 points on its ten-task average. AlphaQ's Fig. 1 claims a much larger effect (10.8 points of MMLU) for MoE bit allocation at 2.5 bits. There is no contradiction, since the mechanism (expert activation frequency) and the bit range differ, but AlphaQ's evidence is single-run, and its margins over PMQ at 3 to 3.5 bits (0.19 to 0.90 points) are of the same order as the seed noise FragCal measures. FragCal's figure is for other models and a different task set, so this is indicative only. AWQ's claim that GPTQ overfits its calibration set bears on AlphaQ's limitation 3: the quantizer stage here is GPTQ.
- **EvaluatingQuantizedLLMs (`EvaluatingQuantizedLLMs.md`), AQLM**. The first reports that keeping Mixtral's gate in FP16 brings no gain on LAMBADA; AQLM leaves the gate unquantized because quantizing it hurts. AlphaQ fixes the router at 4 bits and shows (Fig. 4, visual) that the router has the lowest $\alpha$, with no router ablation. The question stays open.
- **AdpQ (`AdpQ.md`)**. Also calibration-free and also built on the premise that weights carry the information activations would give, but for outlier selection inside a quantizer, not for bit allocation across layers.
- **ScaleSensitivity (`ScaleSensitivity.md`)**. Its optimal scales for a Gaussian (1.2240, 0.6508, 0.3534 standard deviations at 2, 3, 4 bits on a symmetric grid) imply clipping ranges of 1.22, 1.95, 2.47 standard deviations (my arithmetic). The range that minimises error therefore changes with bit-width, against the fixed proportionality assumed in App. A.6.

What AlphaQ adds to the project's picture: an allocation signal that needs no data and no forward pass (the allocation notes checked here, Colla-Q, Q-Palette, BAQ, AMQ and SliM-LLM, all need data or forward passes), evidence that a global layer-level budget helps MoE experts in the authors' own pipeline (Table 4), and a calibration-domain test for MoE allocation. What it does not settle: whether the spectral signal is better than a measured one at equal structure, and, given the provenance cross-check, whether it beats PMQ on Mixtral at all.

## Open questions and research hooks

1. **Signal against structure.** Feed PMQ's activation-frequency signal, or a Hessian trace, into the same global layer-wise program with bits 1 to 4, and compare with AlphaQ. Tables 4 and 5 predict the structure carries most of the gain.
2. **Rank-correlation audit.** For every expert layer of one model, measure the perplexity increase from quantizing that layer alone, then report Spearman correlation with $\eta_{l,2}$, with $\alpha$ alone, with variance alone, and with a noise-injection sensitivity as in Q-Palette. Do it per layer type.
3. **Low-bit noise model.** Replace $2^{-2b}$ by the measured round-to-nearest error of each layer at each bit-width on the actual group-128 asymmetric grid. This needs four passes over the weights and no data. Check whether the allocation and the accuracy change, especially for 1-bit layers.
4. **Stability of $\alpha$.** Recompute with tile sizes 128 and 512, shifted tile grids and different bin counts. Report the fraction of layers whose bit-width changes and the perplexity spread. Reader's derivation 4 gives the condition to test.
5. **$\gamma$.** Print the default per model and locate it on Fig. 11. Try robust end points (5th and 95th percentiles) in place of the minimum and maximum. Choose $\gamma$ without looking at test perplexity.
6. **Where does the domain bias live.** Hold the AlphaQ allocation fixed and calibrate GPTQ on C4, MATH and GitHub-Code; repeat Fig. 1. Then pair the allocation with a data-free quantizer. This splits the bias into an allocation part and a compensation part, which is the authors' limitation 3.
7. **Comparability across layer types.** Put attention and router layers into the program. Test on a dense model, where AMQ's measured ordering and the $\alpha$ ordering of Fig. 9 disagree.
8. **Gauge test.** Rescale up by $c$ and down by $1/c$ in every expert, confirm outputs are unchanged, and see how much the allocation and the final accuracy move. Compare with a relative-error cost.
9. **Variance.** Repeat quantization with several calibration draws and report standard deviations, then re-read the Mixtral margins.
10. **Byte-matched comparison.** Compare methods at equal total bytes including group metadata and the 4-bit non-expert layers, with identical candidate bit sets.
11. **No 1-bit option.** Restrict the set to 2, 3, 4 bits and see what the 1-bit layers were costing.
12. **Hybrid.** Use the $\alpha$ allocation as a prior and shrink calibration statistics towards it; measure the variance across calibration domains with the Table 2 protocol.
13. **Why does in-domain calibration hurt CEval in Table 2?** PMQ calibrated on CEval-dev is the second-worst CEval row (22.66), and the worst (21.99) is MATH+CEval-dev. Inspect which experts those allocations starve.
14. **Re-run the Mixtral baselines in one pipeline.** Run PMQ, Hessian, Uniform and AlphaQ with one quantizer setup and one evaluation protocol, and line the results up with the PMQ source paper's published cells. The HellaSwag gap of about 10 points and the perplexity gap (5.32 against 5.09 for PMQ) need an explanation before any ranking on Mixtral is trusted.
15. **$\alpha$ against a calibration-stable activation score.** Colla-Q's variance ratio barely changes with the calibration set but needs forward passes over one; $\alpha$ needs none. Put both into the same allocator (global program and per-block greedy), then compare rank agreement between the two scores and the resulting accuracy. If they agree, the spectral score is a free substitute; if not, the disagreement shows what a forward pass buys.

## Reproducibility

- **Code**: github.com/Superone77/AlphaQ (p.1). Not inspected.
- **Hyperparameters given**: FARMS 256 x 256 with stride 256; candidate bits {1, 2, 3, 4}; non-expert layers at 4 bits; GPTQ, asymmetric, group size 128, 128 WikiText2 samples; PuLP named as an example solver (all p.8); budgets 2.0, 2.5, 3.0, 3.5 (p.23); $\gamma$ by Eq. 27 (p.23).
- **Not given**: seeds; the numeric $\gamma$ for any model; the set of target modules for $\gamma$; histogram bin count for the tail cut; tiling of non-divisible dimensions; GPTQ damping, block size, calibration sequence length and split; perplexity sequence length; LM Harness version and few-shot settings; PMQ's calibration set in Tables 1 and 7-9; implementation details of BSP, Hessian and AFG; the 1-bit quantizer; definitions of the Table 3 variants; the solver backend and solve time; hardware and wall-clock for quantization; how the BF16 Mixtral baseline was run on a 48 GB GPU.
- **Runtime given**: $\alpha$ pass 180.28 s (OLMoE-1B-7B) and 549.26 s (Qwen3-30B-A3B) (Table 6); ILP in seconds (p.8); decode 10.36 tokens per second for 2-bit Mixtral on an A40 (Table 12).
- **Module-count check** [FROM MEMORY for the architectures]: 3152 equals 16 x (64 x 3 + 4 + 1), that is 16 OLMoE blocks with 64 experts of three projections, four attention projections and one router. 12448 equals 32 x (128 x 3 + 4 + 1), which would be 32 blocks of 128 experts, while I recall Qwen3-30B-A3B having 48 blocks. If my recollection is right, the Qwen3 timing covers two thirds of the model. Unverified.
- **Before citing**: the duplicated AFG row, the Table 1 against Table 9 PMQ discrepancy, the three inconsistent averages listed under Limitations H, and above all the Mixtral PMQ and Hessian cells that differ from the PMQ source paper (provenance cross-check) should be checked against the code or a later version.
