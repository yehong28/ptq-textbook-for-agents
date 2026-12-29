# H-Scale: Hessian-Guided Scale Refinement for NVFP4 Sub-Byte LLM Inference

- **PDF**: `ptq/inbox/pdf/H-Scale.pdf` (16 pages; the title on p.1 matches the assigned paper)
- **Authors (p.1)**: Hao Yu, Zheng Li, Dayiheng Liu, Jianwei Zhang* (* corresponding author)
- **Affiliations (p.1)**: Qwen Team, Alibaba Inc.
- **Venue / status (p.1)**: none printed. Qwen-branded report layout with the date 2026-08-31 in the page header. Treat as a preprint.
- **arXiv stamp (p.1 margin)**: arXiv:2608.28113v1 [cs.CL], 28 Aug 2026
- **Code**: none. No repository link or release statement on any of the 16 pages (the text layer has no hit for github, gitlab, huggingface, open-source, release or seed).

## Read coverage

- 16 pages, all read in full: main text pp.1-9 (Sections 1-5, Tables 1-7, Figures 1-2), references pp.10-11, appendices A-F pp.12-16 (Tables 8-12, Figures 3-4, Algorithms 1-3). Nothing skimmed.
- Read both ways. Prose from the page-marked text; every equation (Eqs. 1-13), table, algorithm box and figure from the six rendered PDF chunks.
- Table numbers were transcribed from the text layer and compared with the rendered tables. Every printed Avg equals the mean of its row to within rounding (my check; the largest difference is 0.005, Table 3 ArcQuant, printed 54.49 against a row mean of 54.495).
- Not printed: curve values in Figures 1, 3, 4 and bar heights in Figure 2. The first pass called them not recoverable, quoted only percentages that the prose or a caption states, and marked remarks on curve shape "by eye". Verification pass: the plots are vector graphics, so the values were recovered from the path coordinates stored in the chunk PDFs, with the axis scale taken from the tick labels. Numbers obtained this way are marked "recovered from the figure". The recovery reproduces all eleven printed figure statistics (12.6%, 32.5%, 40.8%, 24%, 30%, 31.2%, 47.9%, 20.9%, 0.11%, 32.8%, 58.7%).
- Text-layer quirks: underscores are dropped (gate proj for gate_proj); best-of-pair bolding in the tables shows only in the rendered pages.
- [FROM MEMORY] marks anything not in the PDF. "My arithmetic" and "my derivation" mark numbers and steps that are mine, not the paper's.

## Core problem

NVFP4 cuts every weight row into groups of 16 values. Each group holds 4-bit E2M1 codes and one 8-bit E4M3 scale, and the tensor shares one FP32 global scale (pp.1, 3). The standard rule sets the group scale from the largest |w| in the group and snaps it to the FP8 grid (p.3). What fails without the method:

- The rule only fits the range. One outlier fixes the grid for all 16 weights; the rounding error of the coarse non-uniform grid and the spread of the other weights are ignored (p.5).
- Known refinements (the paper names SignRoundV2 and MR-GPTQ) search the scale for the smallest plain weight error, which treats all 16 coordinates as equally important (p.5). On the 36 gate_proj layers of Qwen3-4B-Instruct the paper's own stand-in for that search (H-Scale's candidate window with identity weights; SignRoundV2 and MR-GPTQ themselves are not run in this layer study) reaches the lowest weight MSE yet removes only 12.6% of the layer output error, against 40.8% for scales trained by gradient descent on the output error (p.5).
- GPTQ-family methods change the weight values, but their local projection step still has to pick a scale per group (pp.1, 6).

Claimed fix: leave grouping, value grid and rounding rule alone. For each group, score 16 neighbouring E4M3 scale codes (9 below the baseline's choice, the choice itself, 6 above) by squared weight error weighted per input channel with the calibration activation energy $h_j=\sum_t X_{tj}^2$, and keep the best (Eqs. 4, 6, 9-13). Reported outcome: 32.5% lower output error than max-abs on those layers (p.5); a higher average benchmark score for each of 6 pipelines on each of 4 models (Tables 1-4); stored format and inference cost unchanged (pp.1, 4, 6).

The paper's own positioning (p.2): LSQ learns scales but needs training; SmoothQuant moves scale between activations and weights; SignRoundV2 and MR-GPTQ search scales before the weight update; FAAR is called closely related but adapts rounding, not scales. H-Scale claims two differences: an output-aware diagonal second-order objective, and placement at the last per-group step so that it stacks on reconstruction and structural methods.

## Mathematics

### Quantizer (Sec. 3.1, p.3)

$W\in\mathbb R^{m\times n}$ is the full-precision weight, $\hat W$ its quantized version. Each row is cut into contiguous groups of $g=16$ along the input-channel dimension; $\mathbf w_{r,i}\in\mathbb R^{g}$ is group $i$ of row $r$. With local scale $\ell_{r,i}$ (FP8 E4M3) and global scale $s_g$ (FP32, one per tensor):

$$s_{r,i}=s_g\,\ell_{r,i} \tag{1}$$

$$\hat{\mathbf w}_{r,i}=s_{r,i}\cdot\mathrm{Clip}\!\Big(\mathrm{Round}\!\Big(\frac{\mathbf w_{r,i}}{s_{r,i}}\Big)\Big) \tag{2}$$

Round maps to the nearest FP4 level and Clip bounds the result to $[-6.0, 6.0]$. The conventional $s_{r,i}$ comes from the largest absolute value in the group and is then snapped to a hardware-valid scale (p.3).

Not in the paper:
- [FROM MEMORY] E2M1 magnitudes are $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$. The PDF prints only the range (p.3), calls $\pm4$ and $\pm6$ the coarsest codes (p.4) and shows the code pattern $[-4,-2,4,6]$ (p.12).
- [FROM MEMORY] E4M3 has 3 mantissa bits, so 8 codes per octave, adjacent codes differing by a factor between 1.067 and 1.125 in the normal range, and 126 positive finite values. The paper leaves the count $M$ symbolic (Eq. 8; Algorithm 1, p.13).
- Storage is $4+8/16=4.5$ bits per weight plus 32 bits per tensor (my arithmetic; the paper prints no bits-per-weight figure).
- How $s_g$ is computed is never stated. Algorithm 3 line 2 only says to compute it (p.14).

### Layer objective and diagonal surrogate (Sec. 3.2, p.3)

With calibration activations $X\in\mathbb R^{N\times n}$ and $\Delta W=W-\hat W$:

$$\lVert XW^\top-X\hat W^\top\rVert_F^2=\lVert X\Delta W^\top\rVert_F^2=\mathrm{Tr}\big(\Delta W\,X^\top X\,\Delta W^\top\big) \tag{3}$$

Step (my derivation): $\lVert A\rVert_F^2=\mathrm{Tr}(A^\top A)$ with $A=X\Delta W^\top$. The paper calls $G=X^\top X$ the Hessian of this loss (p.3). Strictly, each row has Hessian $2G$, identical for all rows; the factor 2 changes no argmin.

Searching all group scales against Eq. 3 would couple scales across input-channel groups through the off-diagonal entries of $G$, a combinatorial problem (p.3). The paper therefore keeps only

$$\mathbf h=\mathrm{diag}(X^\top X)\in\mathbb R^n \tag{4}$$

$$\mathrm{Tr}\big(\Delta W\,X^\top X\,\Delta W^\top\big)\approx\sum_{r=1}^{m}\sum_{j=1}^{n}h_j\,(\Delta W_{rj})^2 \tag{5}$$

For NVFP4 the weights must follow the group partition. With $\mathbf h_i\in\mathbb R^g$ the slice of $\mathbf h$ for group $i$ (the same slice for every row), each group solves

$$\min_{s_{r,i}\in\mathcal S_{r,i}}\Big\lVert\big(\mathbf w_{r,i}-\hat{\mathbf w}_{r,i}(s_{r,i})\big)\odot\sqrt{\mathbf h_i}\Big\rVert_2^2 \tag{6}$$

over a finite set $\mathcal S_{r,i}$ of hardware-valid scales. $\mathbf h$ is computed once per layer. With $\mathbf h_i=\mathbf 1$ the objective becomes the plain weight-centric search used in the ablations (p.3).

### Candidate window on the E4M3 grid (Sec. 3.3, p.4)

Because of Eq. 1 it is enough to walk the local-scale grid and multiply back by $s_g$. With $Q_{\mathrm{fp8}}$ the FP8 E4M3 quantizer and $s^{\mathrm{init}}_{r,i}$ the baseline's scale:

$$\ell^{\mathrm{init}}_{r,i}=Q_{\mathrm{fp8}}\!\Big(\frac{s^{\mathrm{init}}_{r,i}}{s_g}\Big) \tag{7}$$

$$\mathcal L^{+}=(\lambda_1<\lambda_2<\dots<\lambda_M) \tag{8}$$

the sorted positive finite E4M3 values, with $\iota(\ell)$ the index of $\ell$ in the list. Offsets:

$$\mathcal D=\{-D,\dots,-1,0,+1,\dots,+U\},\qquad D=K-1-U,\qquad\lvert\mathcal D\rvert=K \tag{9}$$

$$\mathcal L_{r,i}=\big\{\lambda_{\mathrm{clip}(\iota(\ell^{\mathrm{init}}_{r,i})+\delta,\,1,\,M)}:\delta\in\mathcal D\big\} \tag{10}$$

$$\mathcal S_{r,i}=\{\,s_g\,\ell\mid\ell\in\mathcal L_{r,i}\,\} \tag{11}$$

$\delta>0$ is a larger scale, $\delta<0$ a smaller one, $\delta=0$ the initialization. Defaults everywhere: $U=6$, $K=16$, so $D=9$. Offsets that leave the grid are clipped to its ends, and every candidate is exactly representable in E4M3. Only $\ell$ lives on the FP8 grid; $s_g$ stays FP32 (p.4).

Each candidate is scored by ordinary FP4 group quantization and the best is kept per group:

$$\hat{\mathbf w}_{r,i}(\tilde s)=Q_{\mathrm{fp4}}\!\Big(\frac{\mathbf w_{r,i}}{\tilde s}\Big)\,\tilde s \tag{12}$$

$$\tilde s^{*}_{r,i}=\arg\min_{\tilde s\in\mathcal S_{r,i}}\Big\lVert\big(\mathbf w_{r,i}-\hat{\mathbf w}_{r,i}(\tilde s)\big)\odot\sqrt{\mathbf h_i}\Big\rVert_2^2 \tag{13}$$

Why both directions (p.4): E2M1 is non-uniform on $[-6,6]$. A smaller scale stretches $\mathbf w/s$ toward $\pm6$, so outliers may clip while the rest use more of the grid. A larger scale compresses $\mathbf w/s$ toward zero, so large weights land on denser mid-range codes. Eq. 6 decides, not range fitting.

Unnumbered quantities used later: the true layer error $L_{\mathrm{full}}=\mathrm{Tr}(\Delta W\,G\,\Delta W^\top)$ (p.9); the 4over6 anchor loss $L_{\mathrm{4over6}}(c)=\lVert\mathbf w_{r,i}-\hat{\mathbf w}_c\rVert_2^2$ (Algorithm 2, p.14); inside GPTQ, $\mathbf h=\mathrm{diag}(H)$ (p.6).

### Assumptions

Stated or directly implied: the objective is local to one linear layer with $X$ fixed (p.3); cross-channel terms are dropped (p.3); the codes follow from the scale by the unchanged nearest-rounding rule, so only scales are optimized (pp.2, 4); $s_g$ is fixed (p.4); the search is exhaustive over $K$ candidates and nothing wider (p.3).

Not stated: whether $X$ comes from the full-precision model or from the partly quantized one; the rounding mode of $Q_{\mathrm{fp8}}$; tie-breaking in Eq. 13; whether $\mathbf h$ in GPTQ pipelines is taken before or after damping.

### Theorems

None. The paper has no theorem, bound or convergence statement. All support for the surrogate is empirical: the layer studies (Figs. 1, 3) and the benchmark ablations (Tables 5, 11). Table 7 supports the window size only, not the surrogate (see the candidate-window section).

### Steps the paper skips (my derivations)

1. **Exact remainder of Eq. 5.** Expanding the trace:

   $$\mathrm{Tr}(\Delta W G\Delta W^\top)=\sum_{r}\sum_{j}h_j\,\Delta W_{rj}^2+\sum_{r}\sum_{j\neq k}G_{jk}\,\Delta W_{rj}\Delta W_{rk}.$$

   Eq. 5 is exact when $G$ is diagonal, and unbiased when the residuals are zero-mean and uncorrelated across coordinates. The paper states neither condition; it only says the cross-channel terms are dropped (p.3). The dropped sum splits into pairs inside one group (one scale) and pairs across groups (two scales). Only the across-group pairs block a separable search. The block form $\mathbf d^\top G_{ii}\,\mathbf d$ per group, with $\mathbf d=\mathbf w_{r,i}-\hat{\mathbf w}_{r,i}$ and $G_{ii}$ the $16\times16$ block, would stay separable. The paper drops both kinds.
2. **Separability.** The right side of Eq. 5 equals $\sum_{r,i}E_{r,i}(s_{r,i})$ with $E_{r,i}$ the objective of Eq. 6, and each term depends on one scale only. So the per-group exhaustive search is the exact minimizer of the surrogate over the product of the windows. It is not exact for the full E4M3 grid; Table 7 measures that gap.
3. **Only ratios inside a group matter.** For $c>0$, replacing $\mathbf h_i$ by $c\,\mathbf h_i$ leaves the argmin of Eq. 13 unchanged. So normalization of $G$ is irrelevant, the size of $\mathbf h$ relative to other groups is irrelevant, and a group whose 16 channels have equal energy gets exactly the identity-weight (scale-only) answer. The whole difference between H-Scale and the identity-weight search comes from energy differences among the 16 input channels of a group. The paper states only the $\mathbf h_i=\mathbf 1$ case (pp.3, 4).
4. **What a larger scale buys on E2M1.** Using the level set above [FROM MEMORY], level gaps in units of the max-abs scale $s$ are 0.5 up to $2s$, 1 up to $4s$, 2 up to $6s$. With $1.5s$ the group maximum lands on code 4 and the gaps become 0.75 up to $3s$ and 1.5 up to $6s$: finer for the largest third of the range, coarser near zero. On E4M3 a factor of 1.5 takes 4 to 6 code steps: $+4$ gives x1.33 to x1.50, $+5$ gives x1.45 to x1.63, $+6$ gives x1.60 to x1.75, and $-9$ gives x0.44 to x0.47 (my arithmetic, normal range). With round-to-nearest FP8, the snapped max-to-4 scale sits 4, 5 or 6 codes above the snapped max-to-6 scale for every input I tried across the normal range (my brute-force check). That is where the paper says the upward choices cluster, $\delta\in\{+4,+5,+6\}$ (p.9), it is the alternative 4over6 considers with its anchors 4 and 6 (Algorithm 2, p.14), and it is consistent with $U=6$ being the smallest budget that saturates Table 7. So RTN + H-Scale searches a window that contains 4over6's two candidates, with a different criterion (my reading).
5. **Inside GPTQ the cost of an error is not $h_j$.** If coordinate $q$ takes error $\varepsilon$ and the still-free coordinates $F$ are then optimally compensated, the loss rises by $\varepsilon^2/[(G_F)^{-1}]_{qq}$, the OBS result that GPTQ uses (Eq. 2 in this project's GPTQ note). By the Schur complement, $1/[(G_F)^{-1}]_{qq}=G_{qq}-G_{q,R}G_{R,R}^{-1}G_{R,q}\le G_{qq}=h_q$ with $R=F\setminus q$. So $\mathrm{diag}(H)$ overstates the cost of errors on channels that later channels can absorb. The matching weight is $1/U_{jj}^2$, with $U$ the Cholesky factor of $H^{-1}$ that Algorithm 3 already holds. The paper uses $\mathrm{diag}(H)$ in both settings and does not discuss the difference (p.6).

### Worked example (App. A.1, Table 8, p.12) and what it shows

Four weights $\mathbf w=[-3.750,-1.740,4.320,4.880]$, two calibration rows $X=\begin{bmatrix}0.600&1.400&1.500&2.000\\2.000&1.000&0.700&1.000\end{bmatrix}$, output error $\lVert X(\mathbf w-\hat{\mathbf w})^\top\rVert_2^2$.

| Scale choice | Objective | Scale | $\hat{\mathbf w}$ | Weight / output error |
|---|---|---|---|---|
| Min-max | preserve range | 0.813 | [-3.253, -1.627, 4.880, 4.880] | 0.573 / 3.927 |
| Weight-centric search | $\min\lVert\mathbf w-\hat{\mathbf w}\rVert_2^2$ | 0.801 | [-3.204, -1.602, 4.805, 4.805] | 0.559 / 3.448 |
| Hessian-guided search | $\min\lVert X(\mathbf w-\hat{\mathbf w})^\top\rVert_2^2$ | 0.895 | [-3.579, -1.789, 3.579, 5.368] | 0.820 / 0.079 |

The paper's reading (p.12): scoring by output error picks a different code pattern, $[-4,-2,4,6]$, accepts a larger weight error and moves the residual off the high-impact directions; H-Scale approximates this score with the diagonal proxy.

My recomputation. All six printed errors reproduce to within the rounding of the printed scales (with min-max taken as 4.88/6 = 0.8133 the largest gap is 0.005, on the weight-centric output error at s = 0.801; at the literal 0.813 the min-max output error is 3.914 against the printed 3.927). Then I apply the method's actual criterion, Eq. 6, to the same three rows, using only printed quantities: $\mathbf h=\mathrm{diag}(X^\top X)=[4.36, 2.96, 2.74, 5.00]$.

| Row of Table 8 | Weight error (printed) | Eq. 6 proxy $\sum_j h_jd_j^2$ (mine) | Output error (printed) | Off-diagonal part (mine) |
|---|---|---|---|---|
| Min-max, 0.813 | 0.573 | 1.97 | 3.927 | +1.95 |
| Weight-centric, 0.801 | 0.559 | 2.03 | 3.448 | +1.42 |
| Hessian-guided, 0.895 | 0.820 | 2.83 | 0.079 | -2.75 |

- The third row is selected by the full objective of Eq. 3, as its Objective column says. The diagonal proxy ranks that row last of the three. Its whole advantage is cross-channel cancellation, which is the term Eq. 5 throws away.
- A wider search changes the other rows too (mine; needs the E2M1 level set [FROM MEMORY]). Over continuous scales from 0.4x to 2.0x of min-max, plain weight error is smallest near $s=1.171$ (codes $[-3,-1.5,4,4]$, weight error 0.227, output error 0.343), not at 0.801. The proxy is smallest near $s=1.188$ (proxy 0.749, output error 0.456). The full objective is smallest near $s=0.904$ (output error 0.063).
- On the E4M3 grid with $s_g=1$ and the paper's window (init 0.8125, $\delta=-9..+6$), plain weight error picks $\delta=+4$ (output error 0.338), Eq. 6 picks $\delta=+5$ (output error 0.818), and the full objective picks $\delta=+1$ (output error 0.207).

So in the paper's own example the weight-centric row is a shrink-only local optimum, which is not the bidirectional weight-guided search defined on p.5, and the diagonal proxy does worse than plain weight error once both search the same window. This is a 4-dimensional case with two samples and a rank-2 $G$, the worst setting for a diagonal approximation; it says nothing about real layers, where Figs. 1 and 3 show the proxy beating weight error on output error in every one of the 108 plotted layers (recovered from the figures). But Table 8 is evidence for the full output objective, not for Eq. 6.

## Algorithm

Standalone search (Algorithm 1, p.13), in my notation:

```
HScaleGroupQuantize(W, h, s_init, s_g; g=16, U=6, K=16; lambda[1..M] = sorted positive finite E4M3 values)
for every row r and group i (all independent; batched on GPU):
    w    <- W[r, group i];   h_i <- h[group i]
    c    <- index in lambda of Qfp8(s_init[r,i] / s_g)        # the stored scale byte
    D    <- K - 1 - U                                         # 9 steps down, U = 6 steps up
    for delta = -D .. +U:
        l      <- lambda[clip(c + delta, 1, M)]
        s      <- s_g * l
        w_hat  <- Qfp4(w / s) * s                             # nearest E2M1 level, clipped to [-6, 6]
        E[delta] <- sum_j h_i[j] * (w[j] - w_hat[j])^2
    keep the delta with the smallest E; store its w_hat
return W_hat
```

After the choice, one final FP4 quantization is done with the chosen scale (p.4).

How it attaches to each pipeline:
- **RTN** (p.4): $s^{\mathrm{init}}$ is the max-abs scale after the FP8 step.
- **4over6** (Algorithm 2, p.14): for anchors $c\in\{4,6\}$ set $s_c=\lVert\mathbf w\rVert_\infty/c$, snap to FP8, quantize, and keep the anchor with the smaller plain squared error. That scale is $s^{\mathrm{init}}$; the only new line is the call to the search.
- **ArcQuant** (p.5): its structural step (residual channels) runs first; the final per-group scale choice is replaced. No pseudocode is given.
- **GPTQ, GPTAQ, MR-GPTQ** (p.6; Algorithm 3, p.14): form the damped inverse-Cholesky factor as in GPTQ; compute $s_g$; for each block of $B$ columns take the current (already compensated) weights $W_i$, the matching slice $\mathbf h_i$ of $\mathrm{diag}(H)$ and the baseline's scales, call the search on the whole block, set $e_j=(W_{i,j}-\hat W_{i,j})/H_{i,jj}$ for each column, then apply the usual lazy update $W_{:,i+B:n}\leftarrow W_{:,i+B:n}-E_iH^{-1/2}_{i:i+B-1,\,i+B:n}$. Column ordering and error propagation are said to be unchanged (pp.6, 13).

As printed, Algorithm 3 quantizes a whole block in one call and has no column-by-column update inside the block, which standard GPTQ has (see this project's GPTQ note). $B$ is not given. Whether codes are re-rounded column by column after the scale is fixed is not stated. Either way the scale of a 16-column group is chosen before its later columns receive compensation from its earlier ones (my reading).

Cost:
- Statistics: one calibration pass gives $\mathbf h$ per layer, or $\mathrm{diag}(H)$ is reused when GPTQ already built $H$ (pp.6, 13).
- Search: groups and candidates are independent and batch on GPU as FP4 projection plus element-wise weighted error (pp.4, 13). The paper gives no complexity formula. Mine: $K=16$ fake-quantizations of each weight matrix, $O(Kmn)$ time, and $n$ numbers of statistics per layer against $n^2$ for a GPTQ Hessian.
- Memory: not reported.
- Inference: unchanged by construction, since only codes and scale bytes change (pp.1, 4, 6). Not measured.

Runtime on a single NVIDIA H200 GPU with the same calibration data (Table 6 and text, p.8). The model that was timed is not named.

| Method | Runtime | Method | Runtime |
|---|---|---|---|
| 4over6 | 0.2 h | GPTQ | 9.6 h |
| 4over6 + H-Scale | 0.4 h | GPTQ + H-Scale | 9.9 h |

For GPTQ the extra 0.3 h is the scale search alone; for 4over6 the extra 0.2 h includes the one-time activation pass (p.8). RTN + H-Scale is not timed.

## Experimental setup

- **Models** (names as printed): Qwen3-30A3-Thinking (Table 1), Qwen3-30A3-Instruct (Table 2), Qwen3-4B-Instruct (Table 3), LLaMA-3.1-8B-Instruct (Table 4); pp.6-7, 14. [FROM MEMORY] Qwen3-30A3 is probably the Qwen3-30B-A3B mixture-of-experts model; the paper never expands the name and says nothing about expert layers.
- **Format and bit width**: NVFP4, E2M1 4-bit values, E4M3 8-bit scale per group of 16, FP32 global scale per tensor (pp.1, 3). One format, one group size.
- **Tensors quantized**: weights only (p.7). Activations and KV cache are not quantized and not discussed. Which modules are quantized (attention and MLP projections, embeddings, output head) is not listed.
- **Granularity**: per row, contiguous groups of $g=16$ input channels (p.3).
- **Calibration**: 4096 FineWeb samples of sequence length 8192 for all methods (p.7). That is 33,554,432 tokens (my arithmetic). App. F repeats two pipelines with 128 samples (p.16). Sample selection, FineWeb subset and seeds are not given.
- **Baselines** (p.7): RTN, GPTQ, 4over6, ArcQuant, MR-GPTQ, GPTAQ, each with and without H-Scale. The paper does not say where baseline numbers come from. All rows share one calibration set and one decoding protocol, which implies the authors ran every baseline themselves; no number is attributed to another paper. Baseline code sources and hyperparameters are not given.
- **Left out on purpose** (p.7): SmoothQuant, AWQ and Hadamard-based preprocessing, on the argument that $g=16$ is fixed by the hardware and that earlier NVFP4 work found per-group scales already absorb local outliers.
- **Benchmarks** (pp.6-7, 14): AIME (24 and 25), MMLU-Redux (MMLU-R), LiveBench, LiveCodeBench (LCBench), C-Eval, ARC-Challenge (ARC-C), BBH, GPQA, GSM8K. Five tasks for the Thinking model, eight for the two Instruct Qwen models, seven for LLaMA after dropping tasks where BF16 is near random or zero (App. C, p.14). No perplexity.
- **Decoding** (App. C, p.14): temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.0, presence penalty 1.5; beam size 10 for LiveCodeBench and 16 for AIME. Three independent decoding runs per setting, mean reported (pp.7, 14).
- **Hardware**: single NVIDIA H200 GPU for the runtimes (p.8). Evaluation hardware and whether NVFP4 was executed natively or simulated are not stated.
- **Layer-wise study** (p.5): all 36 gate_proj layers of Qwen3-4B-Instruct, same calibration set, curves normalized per layer by Min-Max. Four rules: Min-Max; Weight-Guided (same candidates as H-Scale, identity weights); H-Scale; Best Scale (continuous scales trained by backpropagation on Eq. 3). App. A.2 adds up_proj and down_proj (pp.12-13).

## Results

### Main tables (three-run means)

**Table 1 (p.6), Qwen3-30A3-Thinking:**

| Method | Avg. | AIME24 | AIME25 | MMLU-R | LiveBench | LCBench |
|---|---|---|---|---|---|---|
| BF16 Baseline | 81.06 | 89.52 | 78.10 | 90.85 | 76.23 | 70.58 |
| RTN | 80.03 | 86.76 | 77.61 | 90.54 | 75.14 | 70.12 |
| + H-Scale | 80.68 | 89.33 | 77.98 | 90.65 | 74.72 | 70.74 |
| 4over6 | 79.99 | 87.44 | 77.04 | 90.23 | 75.04 | 70.20 |
| + H-Scale | 80.49 | 87.82 | 77.84 | 90.72 | 75.53 | 70.56 |
| ArcQuant | 79.73 | 87.91 | 74.53 | 90.42 | 75.74 | 70.04 |
| + H-Scale | 80.46 | 89.03 | 77.78 | 90.89 | 74.65 | 69.97 |
| GPTQ | 80.01 | 86.67 | 78.76 | 90.77 | 74.16 | 69.71 |
| + H-Scale | 81.22 | 88.94 | 80.45 | 90.07 | 76.13 | 70.49 |
| GPTAQ | 80.21 | 87.63 | 78.32 | 90.79 | 74.33 | 69.99 |
| + H-Scale | 80.71 | 88.42 | 78.65 | 90.71 | 76.09 | 69.69 |
| MR-GPTQ | 79.67 | 85.35 | 78.00 | 90.81 | 75.25 | 68.93 |
| + H-Scale | 80.41 | 87.00 | 77.95 | 90.59 | 76.03 | 70.49 |

**Table 2 (p.6), Qwen3-30A3-Instruct:**

| Method | Avg. | C-Eval | LiveBench | MMLU-R | AIME25 | LCBench | ARC-C | BBH | GPQA |
|---|---|---|---|---|---|---|---|---|---|
| BF16 Baseline | 65.58 | 63.43 | 69.27 | 89.11 | 59.90 | 48.42 | 69.05 | 70.50 | 54.99 |
| RTN | 64.04 | 62.51 | 68.34 | 89.23 | 56.91 | 47.56 | 67.35 | 68.33 | 52.07 |
| + H-Scale | 64.78 | 62.73 | 68.23 | 89.14 | 57.69 | 47.61 | 68.10 | 67.47 | 57.24 |
| 4over6 | 64.25 | 62.44 | 68.04 | 88.47 | 57.88 | 47.63 | 68.50 | 67.96 | 53.11 |
| + H-Scale | 64.65 | 62.77 | 68.49 | 89.19 | 57.65 | 48.19 | 68.37 | 68.03 | 54.54 |
| ArcQuant | 63.45 | 62.59 | 66.82 | 89.02 | 55.03 | 46.55 | 68.16 | 67.45 | 52.00 |
| + H-Scale | 64.24 | 63.03 | 67.24 | 88.70 | 55.68 | 47.13 | 67.58 | 67.49 | 57.04 |
| GPTQ | 63.90 | 63.29 | 68.84 | 88.74 | 56.22 | 48.43 | 67.31 | 66.98 | 51.38 |
| + H-Scale | 64.50 | 62.45 | 69.29 | 88.59 | 56.37 | 47.44 | 68.40 | 68.38 | 55.11 |
| GPTAQ | 64.27 | 62.65 | 69.12 | 89.22 | 58.55 | 47.22 | 67.61 | 67.70 | 52.11 |
| + H-Scale | 64.74 | 62.62 | 69.10 | 88.82 | 58.02 | 48.68 | 68.68 | 67.38 | 54.61 |
| MR-GPTQ | 63.63 | 62.28 | 68.02 | 88.53 | 55.68 | 47.68 | 68.39 | 68.15 | 50.34 |
| + H-Scale | 64.48 | 62.66 | 67.41 | 88.75 | 59.85 | 47.82 | 68.07 | 67.29 | 54.00 |

**Table 3 (p.7), Qwen3-4B-Instruct:**

| Method | Avg. | C-Eval | LiveBench | MMLU-R | AIME25 | LCBench | ARC-C | BBH | GPQA |
|---|---|---|---|---|---|---|---|---|---|
| BF16 Baseline | 57.76 | 55.54 | 63.16 | 83.98 | 46.16 | 36.63 | 60.72 | 73.50 | 42.41 |
| RTN | 55.38 | 52.48 | 60.66 | 82.87 | 40.37 | 34.32 | 60.28 | 71.76 | 40.29 |
| + H-Scale | 56.26 | 52.43 | 61.08 | 83.13 | 43.24 | 35.65 | 60.69 | 72.39 | 41.44 |
| 4over6 | 55.38 | 52.20 | 60.43 | 82.74 | 43.35 | 36.16 | 60.10 | 70.16 | 37.91 |
| + H-Scale | 56.12 | 54.70 | 59.95 | 82.73 | 43.51 | 35.46 | 59.30 | 72.40 | 40.95 |
| ArcQuant | 54.49 | 52.42 | 58.87 | 81.27 | 40.19 | 33.80 | 58.41 | 70.58 | 40.42 |
| + H-Scale | 55.00 | 53.46 | 59.63 | 81.39 | 42.97 | 33.06 | 58.56 | 71.26 | 39.63 |
| GPTQ | 55.63 | 52.42 | 61.86 | 82.51 | 42.18 | 35.24 | 59.87 | 68.17 | 42.78 |
| + H-Scale | 56.53 | 55.11 | 60.39 | 82.87 | 42.07 | 34.70 | 60.29 | 71.23 | 45.61 |
| GPTAQ | 56.63 | 53.13 | 62.19 | 83.44 | 45.72 | 36.47 | 60.06 | 71.00 | 41.02 |
| + H-Scale | 57.52 | 54.17 | 61.68 | 83.07 | 43.77 | 36.17 | 60.68 | 73.05 | 47.54 |
| MR-GPTQ | 56.41 | 53.54 | 62.57 | 83.16 | 44.28 | 35.13 | 60.33 | 70.89 | 41.38 |
| + H-Scale | 56.74 | 54.86 | 62.84 | 82.38 | 44.50 | 34.52 | 60.84 | 71.30 | 42.71 |

**Table 4 (p.7), LLaMA-3.1-8B-Instruct:**

| Method | Avg. | C-Eval | LiveBench | MMLU-R | ARC-C | GSM8K | BBH | GPQA |
|---|---|---|---|---|---|---|---|---|
| BF16 Baseline | 53.02 | 51.05 | 19.24 | 66.91 | 51.83 | 76.89 | 68.24 | 36.97 |
| RTN | 48.79 | 45.64 | 18.17 | 63.07 | 49.08 | 70.92 | 62.41 | 32.21 |
| + H-Scale | 49.53 | 48.15 | 18.77 | 64.30 | 49.70 | 72.52 | 61.43 | 31.84 |
| 4over6 | 48.86 | 46.70 | 18.63 | 61.68 | 49.73 | 72.19 | 62.24 | 30.87 |
| + H-Scale | 50.05 | 48.21 | 19.16 | 63.16 | 50.21 | 74.28 | 64.02 | 31.31 |
| ArcQuant | 48.40 | 46.30 | 17.92 | 62.74 | 49.94 | 72.84 | 60.32 | 28.72 |
| + H-Scale | 48.64 | 49.19 | 18.23 | 62.01 | 51.06 | 71.25 | 61.09 | 27.64 |
| GPTQ | 50.61 | 48.93 | 19.20 | 65.32 | 51.73 | 70.91 | 63.57 | 34.63 |
| + H-Scale | 51.32 | 50.28 | 19.45 | 63.00 | 51.95 | 75.33 | 64.08 | 35.17 |
| GPTAQ | 49.54 | 46.02 | 17.82 | 64.49 | 50.20 | 70.29 | 64.22 | 33.74 |
| + H-Scale | 51.48 | 50.61 | 19.73 | 65.05 | 50.84 | 73.74 | 63.75 | 36.65 |
| MR-GPTQ | 49.10 | 47.94 | 16.93 | 64.23 | 51.78 | 67.31 | 63.88 | 31.60 |
| + H-Scale | 50.11 | 48.60 | 18.60 | 64.31 | 50.20 | 68.76 | 64.28 | 36.04 |

The paper's summary (p.8): higher average for every pipeline on all four models; on the Thinking model the gap to BF16 (81.06) narrows for every pipeline and GPTQ + H-Scale reaches 81.22; gains are called most consistent on AIME24 and AIME25 (Table 1), visible on GPQA, BBH and AIME25 (Table 3), and especially consistent on C-Eval and LiveBench (Table 4).

### Paired summary (my arithmetic from Tables 1-4)

Change in Avg. from adding H-Scale, with the number of tasks that improved:

| Model | RTN | 4over6 | ArcQuant | GPTQ | GPTAQ | MR-GPTQ | Tasks improved |
|---|---|---|---|---|---|---|---|
| Qwen3-30A3-Thinking | +0.65 (4/5) | +0.50 (5/5) | +0.73 (3/5) | +1.21 (4/5) | +0.50 (3/5) | +0.74 (3/5) | 22/30 |
| Qwen3-30A3-Instruct | +0.74 (5/8) | +0.40 (6/8) | +0.79 (6/8) | +0.60 (5/8) | +0.47 (3/8) | +0.85 (5/8) | 30/48 |
| Qwen3-4B-Instruct | +0.88 (7/8) | +0.74 (4/8) | +0.51 (6/8) | +0.90 (5/8) | +0.89 (4/8) | +0.33 (6/8) | 32/48 |
| LLaMA-3.1-8B-Instruct | +0.74 (5/7) | +1.19 (7/7) | +0.24 (4/7) | +0.71 (6/7) | +1.94 (6/7) | +1.01 (6/7) | 34/42 |

- All 24 average changes are positive; 118 of 168 task cells improve and 50 get worse.
- Gap to BF16 before and after: 0.85-1.39 to -0.16-0.65 (Thinking), 1.31-2.13 to 0.80-1.34 (30A3-Instruct), 1.13-3.27 to 0.24-2.76 (4B), 2.41-4.62 to 1.54-4.38 (LLaMA).
- The six baselines are nearly tied on the two 30A3 models: Avg. spans 79.67-80.21 (Table 1) and 63.45-64.27 (Table 2). On 30A3-Instruct, RTN + H-Scale (64.78) is the best quantized row, above every GPTQ-family row with H-Scale (64.50, 64.74, 64.48). On Qwen3-4B and LLaMA the best row is GPTAQ + H-Scale (57.52, 51.48).
- Single benchmarks carry several averages. In Table 2, GPQA rises by +5.17, +1.43, +5.04, +3.73, +2.50, +3.66 for the six pipelines; without GPQA the average gains shrink from +0.74, +0.40, +0.79, +0.60, +0.47, +0.85 to +0.11, +0.25, +0.18, +0.16, +0.18, +0.45. In Table 3, GPTAQ gains +0.89 with GPQA (+6.52) and +0.08 without. In Table 1, AIME24 (+2.57) supplies most of the RTN gain and AIME25 (+3.25) most of the ArcQuant gain. Table 4 is different: for five of the six LLaMA pipelines the gain barely changes or grows when GPQA is left out; MR-GPTQ is the exception (+1.01 with GPQA, +0.45 without).
- Largest single-task losses with H-Scale: GPTQ MMLU-R 65.32 to 63.00 (Table 4), GPTAQ AIME25 45.72 to 43.77 (Table 3), ArcQuant GSM8K 72.84 to 71.25 (Table 4).
- Quantized rows above BF16: GPTQ + H-Scale Avg. 81.22 against 81.06 and AIME25 80.45 against 78.10 (Table 1); GPQA 57.24 (RTN + H-Scale) and 57.04 (ArcQuant + H-Scale) against 54.99 (Table 2); GPQA 47.54 (GPTAQ + H-Scale) and 45.61 (GPTQ + H-Scale) against 42.41 (Table 3).

### Run-to-run dispersion (App. D, pp.14-15; both tables on p.15)

Sample standard deviation over the three decoding runs (n = 3, ddof = 1). The Avg. column is the deviation of the three per-run averages. Cells are baseline / + H-Scale.

**Table 9, for Table 1 (Qwen3-30A3-Thinking):**

| Method | Avg. | AIME24 | AIME25 | MMLU-R | LiveBench | LCBench |
|---|---|---|---|---|---|---|
| BF16 Baseline | 0.10 | 0.38 | 0.29 | 0.43 | 0.38 | 0.43 |
| RTN | 0.08 / 0.13 | 0.08 / 0.22 | 0.36 / 0.18 | 0.32 / 0.19 | 0.23 / 0.53 | 0.40 / 0.55 |
| 4over6 | 0.22 / 0.14 | 0.37 / 0.64 | 0.65 / 0.63 | 0.79 / 0.25 | 0.20 / 0.47 | 0.42 / 0.37 |
| ArcQuant | 0.14 / 0.19 | 0.21 / 0.80 | 0.45 / 0.43 | 0.19 / 0.57 | 0.47 / 0.22 | 0.11 / 0.33 |
| GPTQ | 0.37 / 0.10 | 0.26 / 0.14 | 0.36 / 0.46 | 0.17 / 0.28 | 0.61 / 0.16 | 0.59 / 0.44 |
| GPTAQ | 0.06 / 0.25 | 0.43 / 0.13 | 0.23 / 0.41 | 0.64 / 0.42 | 0.37 / 0.64 | 0.25 / 0.49 |
| MR-GPTQ | 0.20 / 0.08 | 0.26 / 0.41 | 0.70 / 0.35 | 0.32 / 0.51 | 0.33 / 0.40 | 0.65 / 0.71 |

**Table 10, for Table 2 (Qwen3-30A3-Instruct):**

| Method | Avg. | C-Eval | LiveBench | MMLU-R | AIME25 | LCBench | ARC-C | BBH | GPQA |
|---|---|---|---|---|---|---|---|---|---|
| BF16 Baseline | 0.10 | 0.10 | 0.47 | 0.37 | 0.63 | 0.54 | 0.38 | 0.25 | 0.49 |
| RTN | 0.10 / 0.27 | 0.39 / 0.40 | 0.51 / 0.51 | 0.20 / 0.54 | 0.41 / 0.30 | 0.57 / 0.28 | 0.53 / 0.41 | 0.35 / 1.00 | 0.46 / 0.57 |
| 4over6 | 0.13 / 0.25 | 0.34 / 0.09 | 0.22 / 0.48 | 0.43 / 0.53 | 0.24 / 0.42 | 0.47 / 0.57 | 0.29 / 0.59 | 0.31 / 0.22 | 0.41 / 0.19 |
| ArcQuant | 0.17 / 0.11 | 0.35 / 0.71 | 0.93 / 0.57 | 0.23 / 0.23 | 0.24 / 0.38 | 0.18 / 0.55 | 0.47 / 0.46 | 0.29 / 0.39 | 0.14 / 0.22 |
| GPTQ | 0.13 / 0.14 | 0.17 / 0.78 | 0.24 / 0.42 | 0.40 / 0.28 | 0.48 / 0.51 | 0.33 / 0.29 | 0.07 / 0.62 | 0.67 / 0.86 | 0.30 / 0.25 |
| GPTAQ | 0.05 / 0.16 | 0.33 / 0.47 | 0.29 / 0.31 | 0.46 / 0.18 | 0.23 / 0.17 | 0.46 / 0.42 | 0.58 / 0.27 | 0.54 / 0.34 | 0.29 / 0.42 |
| MR-GPTQ | 0.18 / 0.12 | 0.41 / 0.01 | 0.78 / 0.35 | 0.56 / 0.63 | 0.36 / 0.38 | 0.22 / 0.20 | 0.55 / 0.59 | 0.19 / 0.54 | 0.14 / 0.35 |

The paper's summary (p.15): per-task deviations range from 0.06 to 1.00 with median 0.39; the Avg. deviation never exceeds 0.37 (median 0.14); it concludes that the gains are real, that H-Scale "improves overall model performance rather than reflecting run-to-run noise" (App. D, p.15).

My check against these tables: with n = 3 per arm, all 12 average gains in Tables 1-2 exceed two standard errors of the difference (Welch t between 2.5 and 7.4, about 2 to 4 degrees of freedom; weakest is 4over6 on 30A3-Instruct, strongest RTN on Thinking). Of the 78 individual task cells in those two tables, 24 rise by more than two standard errors and 5 fall by more than two; the other 49 are inside the noise. Per-run values are not printed, so this is a rough screen. No dispersion is reported for Tables 3, 4, 5, 11 or 12.

### Layer-wise validation (Fig. 1 p.5; Figs. 3-4 pp.12-13)

Printed numbers, Qwen3-4B-Instruct, mean over 36 layers of the output error relative to Min-Max:
- gate_proj: H-Scale -32.5%, Best Scale -40.8%, Weight-Guided -12.6% (p.5). The paper calls this about 80% of the oracle gain; 32.5/40.8 = 0.80 (my arithmetic).
- up_proj: H-Scale -24%; down_proj: H-Scale -30% (Fig. 3 caption, p.12). The oracle and Weight-Guided reductions for these two are not printed.
- Weight-Guided has the lowest unweighted weight MSE (Fig. 1 caption, p.5). For down_proj, H-Scale's weight MSE can exceed Min-Max at early layers and the last layer while output error still falls (Fig. 4 caption, p.13).

Recovered from the figures (verification pass; read from the vector path coordinates, not printed in the paper). Mean over the 36 layers of the value normalized by Min-Max:

| Projection | Metric | Weight-Guided | H-Scale | Best Scale |
|---|---|---|---|---|
| gate_proj | output error (Fig. 1a) | 0.874 | 0.675 | 0.592 |
| up_proj | output error (Fig. 3a) | 0.873 | 0.757 | 0.660 |
| down_proj | output error (Fig. 3b) | 0.878 | 0.696 | 0.669 |
| gate_proj | weight MSE (Fig. 1b) | 0.864 | 0.907 | 0.960 |
| up_proj | weight MSE (Fig. 4a) | 0.864 | 0.905 | 0.959 |
| down_proj | weight MSE (Fig. 4b) | 0.866 | 0.966 | 0.987 |

- The recovered means reproduce the printed reductions: 12.6%, 32.5% and 40.8% (gate_proj), 24.3% (up_proj), 30.4% (down_proj).
- Not printed anywhere: Best Scale removes 34.0% on up_proj and 33.1% on down_proj; Weight-Guided removes 12.7% and 12.2%. H-Scale's share of the oracle gain is 0.80 (gate_proj), 0.71 (up_proj) and 0.92 (down_proj) (my arithmetic). The "about 80%" in the text is the middle case; up_proj is clearly further from the oracle.
- The ordering holds in every layer: Best Scale < H-Scale < Weight-Guided on output error in all 36 layers of all three projections, and Weight-Guided has the lowest weight MSE in all 108 cases.
- Weight-Guided lowers output error by about as much as it lowers weight MSE (12.2-12.7% against 13.4-13.6%). It is worse than Min-Max on output error at gate_proj layers 7 and 8 (1.076, 1.096) and at down_proj layer 17 (1.068). The first pass saw the gate_proj case by eye.
- Where H-Scale gains most: gate_proj layers 2-5 (0.41-0.52) and layer 36 (0.42); up_proj layers 2-4 (0.50-0.58) and layer 36 (0.57); down_proj layer 1 (0.175) and layer 36 (0.43). Layer 1 is H-Scale's weakest gate_proj layer (0.81); Best Scale reaches 0.64 there, the widest gap between the two (0.17). This corrects the first-pass by-eye remark that the largest reductions were at "the first few layers and the last".
- down_proj: H-Scale and Best Scale differ by 0.027 on average and by at most 0.057, so the curves nearly coincide, as the first pass said by eye.
- Weight MSE above Min-Max: H-Scale at down_proj layers 1-5 and 36 (up to 1.17), which matches the Fig. 4 caption; Best Scale at gate_proj layers 1-4, up_proj layers 2-4 and down_proj layers 1-5, 35 and 36 (up to 1.20). On average H-Scale still lowers weight MSE, by 9.3% (gate_proj), 9.5% (up_proj) and 3.4% (down_proj).

## Ablations and sensitivity

### Hessian weights against identity weights

**Table 5 (p.8), Qwen3-30A3-Instruct.** The middle variant runs the same search with identity weights in Eq. 6.

| Baseline | Variant | Avg. | C-Eval | LiveBench | MMLU-R | AIME25 | LCBench | ARC-C | BBH | GPQA |
|---|---|---|---|---|---|---|---|---|---|---|
| 4over6 | Baseline | 64.25 | 62.44 | 68.04 | 88.47 | 57.88 | 47.63 | 68.50 | 67.96 | 53.11 |
| | Scale-only (w/o H) | 63.55 | 64.92 | 66.65 | 87.33 | 56.58 | 46.72 | 67.15 | 66.53 | 52.52 |
| | + H-Scale | 64.53 | 62.77 | 68.49 | 89.19 | 57.65 | 48.19 | 68.37 | 68.03 | 53.54 |
| ArcQuant | Baseline | 63.45 | 62.59 | 66.82 | 89.02 | 55.03 | 46.55 | 68.16 | 67.45 | 52.00 |
| | Scale-only (w/o H) | 63.10 | 62.98 | 66.55 | 87.54 | 54.58 | 47.06 | 66.81 | 66.80 | 52.51 |
| | + H-Scale | 64.24 | 63.03 | 67.24 | 88.70 | 55.68 | 47.13 | 67.58 | 67.49 | 57.04 |
| GPTQ | Baseline | 63.90 | 63.29 | 68.84 | 88.74 | 56.22 | 48.43 | 67.31 | 66.98 | 51.38 |
| | Scale-only (w/o H) | 64.39 | 62.76 | 67.51 | 89.24 | 56.67 | 47.92 | 68.43 | 67.52 | 55.05 |
| | + H-Scale | 64.50 | 62.45 | 69.29 | 88.59 | 56.37 | 47.44 | 68.40 | 68.38 | 55.11 |

**Table 11 (App. E, p.16), Qwen3-30A3-Thinking:**

| Baseline | Variant | Avg. | AIME24 | AIME25 | MMLU-R | LiveBench | LCBench |
|---|---|---|---|---|---|---|---|
| 4over6 | Baseline | 80.32 | 87.82 | 77.04 | 90.83 | 75.34 | 70.56 |
| | Scale-only (w/o H) | 80.05 | 87.71 | 76.67 | 90.39 | 76.47 | 69.03 |
| | + H-Scale | 80.35 | 87.44 | 77.84 | 90.72 | 75.53 | 70.20 |
| ArcQuant | Baseline | 79.73 | 87.91 | 74.53 | 90.42 | 75.74 | 70.04 |
| | Scale-only (w/o H) | 79.68 | 87.08 | 75.42 | 90.78 | 75.74 | 69.39 |
| | + H-Scale | 80.46 | 89.03 | 77.78 | 90.89 | 74.65 | 69.97 |

- Paper's reading (pp.8, 16): H-Scale has the highest average in every block; identity weights are less stable and can hurt 4over6 and ArcQuant; the gain comes from the weighting, not from retuning scales as such.
- My arithmetic. Identity weights against baseline: -0.70, -0.35, +0.49 (Table 5) and -0.27, -0.05 (Table 11). H-Scale against identity weights: +0.98, +1.14, +0.11 (Table 5) and +0.30, +0.78 (Table 11). For GPTQ the weighting adds 0.11, less than one reported Avg. deviation of the GPTQ rows (0.13, 0.14, Table 10). For 4over6 on the Thinking model H-Scale adds +0.03 over the baseline in Table 11.
- In the GPTQ block of Table 5 the GPQA jump is already there with identity weights (51.38 to 55.05, then 55.11 with H-Scale).
- No RTN block: the cleanest comparison (RTN, RTN with identity-weight search, RTN + H-Scale) is missing at benchmark level. It exists only at layer level (Fig. 1).

### Candidate window (Table 7, p.9)

All 144 linear layers of Qwen3-4B-Instruct. Scales are still chosen by Eq. 6 and then scored with $L_{\mathrm{full}}$. Each entry is the share of the $L_{\mathrm{full}}$ gain from max-abs to a search over every positive E4M3 scale that the window recovers, summarized over layers.

| U / K | $\delta$ range | Median (%) | P10 (%) |
|---|---|---|---|
| 0 / 16 | [-15, 0] | 64.63 | 57.94 |
| 4 / 16 | [-11, +4] | 90.29 | 87.46 |
| 5 / 16 | [-10, +5] | 98.59 | 97.83 |
| 6 / 16 (default) | [-9, +6] | 100.00 | 99.91 |
| 7 / 16 | [-8, +7] | 100.00 | 99.89 |
| 8 / 16 | [-7, +8] | 100.00 | 99.84 |
| 10 / 16 | [-5, +10] | 100.00 | 99.63 |
| 6 / 20 (wider) | [-13, +6] | 100.00 | 99.96 |
| 6 / 24 (wider) | [-17, +6] | 100.00 | 99.96 |

- Upward moves are essential: a contraction-only window recovers 64.63% at the median. $U=6$ is the smallest value at which the median saturates; widening to $K=20$ or 24 changes little (p.9).
- The 100% reference is the full-grid search under the same diagonal criterion, so this table measures window truncation only. It says nothing about the loss from the diagonal approximation.

### Which shifts are chosen (Sec. 4.3 pp.8-9; Fig. 2 p.9)

Qwen3-4B-Instruct, three MLP projections pooled: $5.60\times10^{7}$ groups per type, $1.68\times10^{8}$ in total.
- 31.2% of groups keep the max-abs initialization, 47.9% take a larger scale, 20.9% a smaller one (p.8).
- Mean reduction of the Hessian-weighted rounding error among groups that chose a given shift, relative to $\delta=0$: 32.8% at $\delta=-1$; 58.7% on average for deep contractions, $\delta\le-4$ (p.8).
- Those deep contractions are 0.11% of groups and account for 8.3% of all the error H-Scale removes (pp.8-9).
- Over the full window H-Scale removes 50.6% of the initialization error, measured in the proxy of Eq. 6 (p.9).
- Recovered from Fig. 2(a) (verification pass; bar heights from the vector paths, % of groups): $\delta=-1$ 18.12, $-2$ 2.51, $-3$ 0.14, $\delta\le-4$ 0.107 in total; $\delta=0$ 31.23; $+1$ 8.69, $+2$ 1.03, $+3$ 4.18, $+4$ 14.40, $+5$ 16.08, $+6$ 3.52. These add up to the printed 20.9 / 31.2 / 47.9 and 0.11. So 34.0% of all groups sit in the $\{+4,+5,+6\}$ cluster, and 3.5% choose the upper window edge $+6$ itself. The first pass read the same shape by eye (most downward mass at $-1$; tallest upward bars at $+4$ and $+5$).
- Recovered from Fig. 2(b) (mean per-group reduction of the proxy, %): $-9$ to $-6$ 65.9-69.3, $-5$ 57.8, $-4$ 48.6, $-3$ 52.0, $-2$ 50.5, $-1$ 32.8; $+1$ 27.6, $+2$ 49.3, $+3$ 41.6, $+4$ 31.8, $+5$ 38.4, $+6$ 47.9. Weighting the six bars at $\delta\le-4$ by their group shares gives 58.7%, the printed value. Weighting all bars by group share gives 24.4% (my arithmetic), against the pooled 50.6% of p.9: the error H-Scale removes is concentrated in groups whose initial error is large.

### Calibration-set size (App. F, Table 12, p.16)

128 samples instead of 4096, other settings unchanged, Qwen3-30A3-Instruct:

| Method | Avg. | C-Eval | LiveBench | MMLU-R | AIME25 | LCBench | ARC-C | BBH | GPQA |
|---|---|---|---|---|---|---|---|---|---|
| BF16 Baseline | 65.58 | 63.43 | 69.27 | 89.11 | 59.90 | 48.42 | 69.05 | 70.50 | 54.99 |
| GPTQ | 62.70 | 62.08 | 66.10 | 87.87 | 56.25 | 47.74 | 67.32 | 64.75 | 49.49 |
| + H-Scale | 63.32 | 62.97 | 65.56 | 87.90 | 55.42 | 48.14 | 67.89 | 66.15 | 52.53 |
| GPTAQ | 63.44 | 62.75 | 66.31 | 87.76 | 54.33 | 48.21 | 67.41 | 66.20 | 54.55 |
| + H-Scale | 64.47 | 63.84 | 67.41 | 87.47 | 58.17 | 48.21 | 67.92 | 67.72 | 55.05 |

- H-Scale still helps: +0.62 (GPTQ) and +1.03 (GPTAQ), against +0.60 and +0.47 with 4096 samples (my arithmetic from Tables 2 and 12).
- The cut in calibration data moves the baselines by more than H-Scale does at full calibration: GPTQ 63.90 to 62.70 (-1.20) and GPTAQ 64.27 to 63.44 (-0.83), against H-Scale gains of +0.60 and +0.47 in Table 2 (my arithmetic). The paper does not comment on this.
- Only GPTQ and GPTAQ are tested. RTN + H-Scale, where $\mathbf h$ is the only calibrated quantity, is not.

### Not ablated

Group size, other formats, calibration source, calibration seed, the form of the weights (for example a power of $\mathbf h$, or damping), block-diagonal weights, the effect of $s_g$, and per-layer-type benchmark contributions.

## Limitations

### Stated by the authors

- The study covers NVFP4 with $g=16$ and text-only LLMs. Transfer to other formats, group sizes and multimodal models is left open; scale tuning for multimodal models is planned (p.9).
- No statistical significance is attached to small deltas or to quantized variants slightly above BF16 (App. C, p.14).
- Not every benchmark improves for every method (captions of Tables 1-3).
- The surrogate drops cross-channel terms (p.3). This is stated as a property, not listed as a limitation.

### Mine

1. **The variance covers evaluation runs only.** The three runs are "three independent decoding runs" (p.7), each one full evaluation of all tasks (pp.14-15); App. C names stochastic decoding and "benchmark sampling" as the sources of fluctuation (p.14). Nothing says the quantization itself was repeated, so I read them as three passes over one quantized checkpoint (my reading). There is no second calibration draw, no seed variation and no item-level paired test. Quantized rows beat BF16 by margins far outside the reported decoding noise: GPQA 57.24 against 54.99 (Table 2) where the GPQA deviations are 0.14-0.57 (Table 10), and GPQA 47.54 against 42.41 on Qwen3-4B (Table 3). Better fidelity cannot explain a model beating its own full-precision source, so checkpoint-level noise of several points exists on these benchmarks and is not measured. The paper's noise claim holds only for decoding noise and only for Tables 1-2.
2. **Averages lean on single benchmarks.** See the GPQA and AIME arithmetic above. Table 2 without GPQA shows gains of +0.11 to +0.45.
3. **What does hold.** 24 of 24 average changes are positive and 118 of 168 cells improve. That sign pattern is the strongest evidence in the paper; the individual cells mostly are not (49 of 78 inside two standard errors in Tables 1-2).
4. **No distribution-level metric.** No perplexity, no KL or logit error against BF16. Every number is a sampled generative benchmark at temperature 0.7 (p.14). This is the opposite of a perplexity-only paper, but it leaves no low-noise measurement of a small effect.
5. **Layer-level evidence appears to be in-sample.** The only data named for the layer study is the calibration set (p.5), which also produced $\mathbf h$ and trained the oracle, and Eq. 3 is defined over the calibration set (p.3). The paper does not say outright that the plotted error uses those same samples; no held-out activations are mentioned. Only MLP projections are plotted (Figs. 1, 3, 4).
6. **The oracle is not a certified optimum.** It is gradient descent on continuous scale variables (p.5); optimizer, steps and whether scales are snapped to E4M3 are not given. It is never evaluated on benchmarks, so the downstream value of the remaining gap (32.5% against 40.8%) is unknown.
7. **Missing comparisons.** No benchmark result for RTN with identity-weight search; no block-diagonal ($16\times16$) weighting; FAAR and SignRoundV2, named as closest work (p.2), are not run; AWQ, SmoothQuant and Hadamard preprocessing are excluded by citation, not by measurement (p.7). The citation is partly backed: this project's `MicroscalingFP4.md` records that the cited paper measured weight-only NVFP4 on Llama-3.1-8B-Instruct with AWQ at 98.06% recovery against 98.02% for RTN and 96.80% for RTN with a Hadamard rotation (Table 2 there), but also SmoothQuant among the best rows of its W4A4 NVFP4 table (95.90% against 94.67% for RTN, Table 1 there), a setting with quantized activations that this study does not cover. No layer-error number for GPTQ, so H-Scale's 32.5% cannot be set against what compensation achieves.
8. **Baselines are under-specified.** No damping, block size, column order or method-specific settings. MR-GPTQ, introduced as a strong baseline (p.2), is below plain GPTQ on three of four models (79.67 against 80.01, 63.63 against 63.90, 49.10 against 50.61; above on Qwen3-4B, 56.41 against 55.63), with no comment. The first pass took this as a sign of a weak baseline. That is not established: this project's `MicroscalingFP4.md` records that in the MR-GPTQ paper's own real-kernel NVFP4 results plain GPTQ has the highest average recovery (p.9 there). [FROM MEMORY] MR-GPTQ uses block-wise Hadamard rotations (the same project note records a block-diagonal Hadamard of the group size, MSE-fitted scales and a static activation ordering, pp.7-8 there), while the paper says Hadamard preprocessing is excluded (p.7); whether this baseline rotates is not stated. A related tension inside the paper: it describes MR-GPTQ as GPTQ preceded by a plain weight-error scale search (pp.2, 5). On 30A3-Instruct that baseline scores 0.27 below GPTQ (63.63 against 63.90, Table 2), while GPTQ with the paper's own identity-weight search scores 0.49 above it (64.39, Table 5). Two GPTQ variants with a weight-error scale search land 0.76 apart, and the paper does not say what separates them (my arithmetic). ArcQuant is described through residual activation channels (p.2) in a weight-only study (p.7); how it is instantiated is not explained.
9. **Pipelines are not independent tests.** RTN + H-Scale and 4over6 + H-Scale search overlapping windows with the same criterion (my derivation 4), so their agreement is weaker evidence than two separate rows suggest. Verification-pass inference, not a statement of the paper: by Algorithm 2 the only thing 4over6 hands to H-Scale is the starting scale, which is the max-abs scale or one 4 to 6 codes above it, so both windows contain every shift from $-3$ to $+6$ relative to max-abs. Fig. 2(a) puts 99.89% of the shifts selected on the Qwen3-4B MLP groups in that range (recovered from the figure), and Table 7 says candidates beyond $+6$ add nothing at the median layer. The two H-Scale rows should therefore be close to the same quantized model. Their scores still differ by 0.13 to 0.52 on the average (Tables 1-4) and by up to 2.70 on one task (GPQA 57.24 against 54.54, Table 2; BBH 61.43 against 64.02, Table 4; C-Eval 52.43 against 54.70, Table 3). If the inference holds, that is a rough size for checkpoint-level noise, and it is as large as the smaller reported average gains. The paper does not report how many groups differ between the two pipelines.
10. **Overhead is thinly reported.** Two pipelines, model unnamed, 0.1 h resolution (Table 6). The introduction says the method runs in minutes (p.2); the table shows 0.2 h and 0.3 h added, that is about 12 and 18 minutes, so the claim holds at the table's resolution (my arithmetic; the first pass set the two against each other, which was unfair). The 4over6 runtime does double. RTN + H-Scale and memory are not reported. The statistics pass runs over 33.5M tokens (my arithmetic).
11. **Inference claims are by construction.** No throughput or latency number, and no run on Blackwell hardware is reported. Runtimes are on an H200 [FROM MEMORY: a Hopper-generation GPU without NVFP4 tensor cores]. The motivation is native NVFP4 arithmetic (p.1), yet the experiments quantize weights only (p.7); accuracy with NVFP4 activations is untested.
12. **Inside GPTQ the weights do not match the algorithm** (my derivation 5), and the gain over identity weights there is +0.11 (Table 5).
13. **Calibration sensitivity is one data point.** One smaller size, two pipelines, no source or seed variation (Table 12).
14. **Leakage.** None found. Calibration is FineWeb text and the tests are separate benchmarks (p.7). $U$ and $K$ were chosen from layer-error sweeps (Table 7), not from benchmark scores. Two soft spots: the LLaMA suite was trimmed after looking at BF16 scores (App. C, p.14), and the Qwen3-4B layers used to design the window are also a test model (Table 3).

### Internal inconsistencies in the PDF

- **4over6 + H-Scale on 30A3-Instruct**: Table 2 prints GPQA 54.54 and Avg. 64.65; Table 5 prints GPQA 53.54 and Avg. 64.53. All other cells agree, and each Avg. matches its own row. The gain over 4over6 is +0.40 or +0.28.
- **4over6 on the Thinking model**: Table 1 has baseline 79.99 (87.44, 77.04, 90.23, 75.04, 70.20) and + H-Scale 80.49 (87.82, 77.84, 90.72, 75.53, 70.56). Table 11 has baseline 80.32 (87.82, 77.04, 90.83, 75.34, 70.56) and + H-Scale 80.35 (87.44, 77.84, 90.72, 75.53, 70.20). AIME24 and LCBench are swapped between the two rows, and the baseline MMLU-R and LiveBench differ. The gain is +0.50 or +0.03. The ArcQuant rows agree across the two tables.
- **App. E text against Table 11**: the text says identity-weight search can recover part of the benefit over the raw baseline; in Table 11 its average is below the baseline for both 4over6 (80.05 against 80.32) and ArcQuant (79.68 against 79.73).
- **App. D text against Table 10**: the stated per-task range starts at 0.06; Table 10 has 0.01 (MR-GPTQ + H-Scale, C-Eval). The value 0.06 appears only in the Avg. column of Table 9.
- **App. C against App. D**: App. C says no statistical significance is attached to small deltas (p.14). App. D then concludes from the same three runs that the gains are not run-to-run noise (p.15). The first statement is about small deltas and the second about suite averages, so they do not strictly contradict each other, but the paper runs no test for either.
- **Table 8**: the row labelled Hessian-guided uses the full objective, and the weight-centric row is not the unweighted optimum (see the worked example; mine).
- **Wording**: the limitations paragraph calls the method a scale-contraction strategy (p.9), while 47.9% of groups enlarge the scale and 20.9% shrink it (p.8). The text says a larger scale drops codes $\pm4$ and $\pm6$ (p.4); a factor of 1.5 drops only $\pm6$ (my arithmetic).
- **144 linear layers** (Table 7): [FROM MEMORY] Qwen3-4B has 36 blocks with 7 linear maps each, 252 in all. 144 is 4 per block. The count is not explained. The printed $5.60\times10^{7}$ groups per MLP projection type does match 36 layers of 2560 x 9728 weights in groups of 16 (my arithmetic, dimensions [FROM MEMORY]).
- **Decoding**: beam size is given next to temperature sampling (p.14) without explanation.
- **Reference list**: GPTQ is cited as ICLR 2022 (p.10); this project's GPTQ note records ICLR 2023 from that paper's own first page.

## Relation to other work in this project

- **GPTQ (`GPTQ.md`)**: that note records a min-max grid fixed before compensation and no grid optimization. H-Scale targets exactly that step. It also records calibration on 128 segments of 2048 tokens; H-Scale uses 128 times as many tokens (my arithmetic) and reports 9.6 h for GPTQ (Table 6).
- **GPTAQ (`GPTQv2.md`)**: that note found no calibration-size evidence in the GPTAQ paper. Table 12 here gives one point in NVFP4: 64.27 to 63.44 when going from 4096 to 128 samples.
- **GPTQ as Babai (`2507.18553-gptq-babai.md`)**: the note says NVFP4 with abs-max scales is effectively free of clipping, so the Babai error bound applies there, and that the bound scales with $s^2$ through the LDL pivots $D$. With H-Scale, 20.9% of groups take a scale below max-abs, so the no-clipping premise no longer holds for GPTQ + H-Scale. The pivots $D$ are the compensation-aware weights of my derivation 5, a principled alternative to $\mathrm{diag}(H)$.
- **Scale sensitivity (`ScaleSensitivity.md`)**: the closest note. Its RTNH rule scores a group with the undamped block $e^\top H_{gg}e$; Eq. 6 here is the diagonal of that. Its Proxy-static rule uses $1/U_{jj}^2$ weights inside GPTQ, which H-Scale does not. That note finds scale rules matter most at 2-3 bits and gives no 4-bit tables; H-Scale adds 4-bit FP evidence at group size 16 with average gains of 0.24 to 1.94 points. The note's warning that a few tenths of an accuracy point do not establish rankings applies to most cells here.
- **SqueezeLLM (filed as `OutlierSuppressionPlus.md`)**: same algebraic form, $\sum_iF_{ii}(w_i-Q(w_i))^2$, but with end-loss Fisher weights and applied to centroids. That note records that layer-wise squared-activation weights (which is $\mathbf h$ here) lost to Fisher weights by up to about 0.3 PPL. H-Scale uses the layer-wise version and does not test the Fisher one.
- **GuidedQuant (`GuidedQuant.md`)**: supplies a drop-in replacement Hessian, $X^\top\mathrm{Diag}(\partial\ell/\partial z_j)^2X$, that weights output errors by end-loss gradients and is specific to output-channel groups. Its diagonal could replace $\mathbf h$, which is the same for every row.
- **OWQ (`OWQ.md`)**: ranks columns by $H_{jj}\lVert\Delta W_{:,j}\rVert^2$ and keeps the worst in fp16. H-Scale uses the same $H_{jj}$ as a soft priority inside each 16-column group: a high-energy column sets the group scale at the expense of its neighbours (my reading).
- **AWQ (`AWQ.md`)**: both use a per-input-channel activation statistic and ignore cross-channel terms. AWQ rescales weights with one exponent per layer and then runs a clipping search that its paper does not specify; H-Scale leaves weights alone and picks each group's scale. The paper excludes AWQ without measuring it (p.7).
- **Shrink-only clipping (`OmniQuant.md`, `FPTQ.md` which is SignRound, `PerturbationStudy.md`)**: learned clipping strengths in those notes can only shrink the range from min-max, and the perturbation note states that a scale above the maximum wastes integer range. H-Scale contradicts that convention for the non-uniform E2M1 grid: 47.9% of groups prefer a larger scale and a contraction-only window recovers 64.63% of the gain (p.8, Table 7).
- **MSE clipping as a free win (`BF16Tradeoffs.md`)**: that note records the claim that MSE-optimal clipping consistently helps GPTQ INT4 at group size 128. Table 5 here agrees for GPTQ (+0.49 from identity-weight search) and disagrees for pipelines without compensation (-0.70 for 4over6, -0.35 for ArcQuant). The same note documents GPQA recoveries far above 100% near chance and large AIME deviations, which supports reading the GPQA jumps here as noise.
- **LLM-FP4 (`LLM-FP4.md`)**: searches format and clipping per tensor against layer output MSE, a handful of parameters per layer, and notes no hardware support for FP4 at the time. H-Scale has one scale per 16 weights ($1.68\times10^{8}$ on the MLP projections of one 4B model, p.8), hence the separable proxy, and assumes Blackwell support (p.1).
- **QLoRA (filed as `SqueezeLLM.md`)**: block-wise abs-max with 8-bit second-level scales has the same two-level scale structure, and that note makes the same observation that one outlier compresses the rest of the block.
- **llama.cpp imatrix (`BrokenOnArrival.md`)**: that note describes, from memory and unverified, a per-block weighted scale search with weights from mean squared input activations. If accurate, Eq. 6 is the same diagonal proxy moved to the NVFP4 scale grid. The paper does not cite it. [FROM MEMORY]
- **Calibration (`CalibrationOutliers.md`, `FragCal.md`)**: the first argues modern LLMs are little affected by calibration quality, content and language. Table 12 shows calibration size moving GPTQ by 1.20 average points in NVFP4, a different axis but a larger effect than H-Scale has on that pipeline (+0.60, +0.62). The second runs the SignRound V2 scale-search initialization as a method of its own (RTN-opt), the component this paper cites as its nearest scale-search precedent (p.2).
- **Rotations (`QuaRot.md`, `SpinQuant.md`)**: the paper sets Hadamard preprocessing aside (p.7). By my derivation 3, H-Scale needs unequal channel energies inside a group, which rotations tend to remove, so the two are more likely substitutes than complements. Untested.
- **AdaRound (`AdaRound.md`)**: fixes the scale and optimizes rounding. H-Scale fixes rounding and optimizes the scale. Neither does both.
- **Other NVFP4 notes in this project** (added in the verification pass; the first pass called this the first note on a method built for NVFP4, which no longer holds, because the notes below were written in the same batch):
  - **MR-GPTQ (`MicroscalingFP4.md`)** is the paper cited here as Egiazarian et al. (2025): the source of the MR-GPTQ baseline and of the argument for leaving out AWQ, SmoothQuant and rotations (p.7). That note records that MR-GPTQ fits its scales by plain weight MSE, alternating over group scales and the tensor scale (p.7 there). This is the identity-weight criterion that H-Scale replaces. It also records about 0.3 average points of variation over five seeds for NVFP4 (p.8 there; W4A4 and a different benchmark suite), the same size as the smaller average gains here, where no seed variation is reported. Its open hook 7 asks for the weight-MSE scale criterion to be replaced by a Hessian-weighted one, which is what this paper does.
  - **FOCUS (`FOCUS.md`)** learns NVFP4 and MXFP4 block scales end to end by distillation with frozen weights, in W4A4, with MR-GPTQ and 4over6 among its baselines. It is the training-based counterpart of H-Scale's search. H-Scale does not cite it, and that note records no comparison with H-Scale.
  - **Tensor scale.** `FOCUS.md` and `WhyPTQWorks.md` both record a tensor scale of $\max|W|/(6\times448)$ for their NVFP4 quantizers. H-Scale never states its $s_g$ rule (Algorithm 3 line 2), so this is the natural default to try in a rerun (my suggestion).

## Open questions and research hooks

1. **Block-diagonal H-Scale.** Score candidates with $\mathbf d^\top G_{ii}\mathbf d$ using the $16\times16$ block of each group. It stays separable and needs $16n$ statistics per layer. Test: share of the oracle's reduction recovered on the Fig. 1 layers (the diagonal gets 32.5 of 40.8 on gate_proj, and 24.3 of 34.0 on up_proj and 30.4 of 33.1 on down_proj as recovered from Fig. 3), then benchmarks. up_proj has the most room. The worked example shows the two criteria can pick different scales.
2. **Compensation-aware weights in GPTQ.** Replace $h_j$ by $1/U_{jj}^2$ in Algorithm 3. Test on the GPTQ block of Table 5, where the current weighting adds +0.11.
3. **End-loss weights.** Use the diagonal of the Fisher (SqueezeLLM) or of GuidedQuant's Hessian in Eq. 6. This also makes the weights row-specific.
4. **Scale and rounding together.** For each candidate scale, run error feedback inside the 16 columns, or adaptive rounding, and score the result. H-Scale scores nearest rounding only.
5. **Is intra-group energy spread the mechanism?** Measure the within-group max/min of $\mathbf h$ by layer type. Prediction from derivation 3: no gain where the ratio is near 1. Test H-Scale with and without a block-wise rotation.
6. **Noise-controlled evaluation.** Several calibration draws, item-level paired tests, and perplexity or KL against BF16. Explain the GPQA results above BF16.
7. **Sample complexity of $\mathbf h$.** RTN + H-Scale from 8 to 4096 samples and across calibration sources. A per-channel second moment should converge fast; the paper never tests it.
8. **The heavy tail.** 0.11% of groups give 8.3% of the removed proxy error (pp.8-9). Apply H-Scale only to the top groups by potential gain and see how much of the benchmark gain survives. Check whether these groups sit on OWQ's weak columns.
9. **Proxy against truth.** 50.6% of the proxy error is removed (pooled, p.9) while true output error falls 24-32.5% (layer means, pp.5, 12). The aggregations differ, but the gap suggests the off-diagonal terms take part of the gain back. Measure $\sum_{j\ne k}G_{jk}d_jd_k$ before and after.
10. **Why plain weight-error search hurts.** It lowers 4over6 and ArcQuant averages (Tables 5, 11) and raises GPTQ (Table 5). Is this real or noise, and if real, is it bias from systematic shrinkage?
11. **Global scale.** Search $s_g$, which sets the mantissa alignment of every group, around the inner loop.
12. **Other formats.** MXFP4 with power-of-two scales [FROM MEMORY] leaves only octave steps; uniform INT4 with fp16 scales should make upward moves useless. Both are direct tests of the claim that the gain comes from the non-uniform grid. The authors leave formats open (p.9).
13. **With activation quantization.** In full NVFP4 inference $X$ is quantized too [FROM MEMORY; the paper studies weight-only quantization, p.7]. Does $\mathbf h$ from quantized inputs change the choice?
14. **Sequential statistics.** Compute $\mathbf h$ on the partly quantized model against the full-precision model. Not stated which the paper does.

## Reproducibility

- **Given**: $g=16$; $K=16$, $U=6$, $D=9$ (p.4); 4096 FineWeb samples x 8192 tokens, 128 samples in App. F (pp.7, 16); the decoding settings and three decoding runs (pp.7, 14); single NVIDIA H200 for runtimes (p.8); Algorithms 1-3 (pp.13-14).
- **Seeds**: none reported.
- **Code**: none.
- **Runtime**: 4over6 0.2 h to 0.4 h; GPTQ 9.6 h to 9.9 h (Table 6, p.8). Model not named.
- **Missing for a faithful rerun**: the $s_g$ rule; rounding mode of $Q_{\mathrm{fp8}}$ and tie rules; the list of quantized modules and whether embeddings and head are included; handling of expert layers if the 30A3 models are mixture-of-experts; whether $\mathbf h$ uses full-precision or quantized-path inputs and whether it is damped; GPTQ damping, block size $B$, column order and the missing in-block update of Algorithm 3; settings of MR-GPTQ, ArcQuant and GPTAQ; calibration sample selection; the oracle's optimizer; how beam size combines with sampling; benchmark versions and scoring scripts.
- **What can be checked from the PDF alone**: Algorithm 1 is fully specified once $s_g$ and the grid conventions are fixed. Table 8 reproduces to within rounding (my recomputation). Every Avg. in Tables 1-5, 11 and 12 matches its row to within rounding. The plotted values of Figs. 1-4 can be read from the vector paths in the PDF, and they agree with every figure statistic quoted in the text and captions (verification pass).

## Verification log

Independent check of this note against the paper: the page-marked text and the six rendered PDF chunks, all 16 pages, read in full. No web access was used. Verdict: sound after fixes. The first pass was accurate on every equation and every table cell, and on every page reference except one that was too narrow. The corrections concern one wrong statement about the figures, one wrong by-eye remark, six criticisms that were stated too strongly, and some loose wording.

Figure values were recovered as follows. The figures are embedded as vector form objects. The curve and bar coordinates were parsed from the decompressed content streams of the chunk PDFs and mapped to data values by linear interpolation between the lowest and highest tick labels of each axis. The Min-Max curves come out at exactly 1.000, and the recovery reproduces the eleven figure statistics that the paper prints.

### What was checked

About 430 discrete statements, plus 791 table cells:

| Category | Statements | Result |
|---|---|---|
| Header metadata and read coverage | 12 | 1 corrected (figure values) |
| Eqs. 1-13 and three unnumbered quantities, symbol by symbol against the rendered pages | 16 | all match |
| Method, algorithm and cost statements (Algorithms 1-3, Table 6) | 24 | all match |
| Problem statement, positioning, assumptions, theorems | 26 | 2 corrected |
| Experimental setup (models, format, calibration, baselines, benchmarks, decoding, hardware, layer study) | 54 | all match |
| Result tables (Tables 1-5, 7, 9-12): 791 cells compared one by one with the text layer and spot-checked on the rendered pages | 10 | no cell differs |
| Printed statistics and author readings quoted from prose and captions | 38 | all match; 1 page reference widened |
| The note's own arithmetic (row means, paired summary, gaps to BF16, GPQA carve-outs, Welch screen, ablation and calibration deltas), recomputed by script | 140 | all match |
| Worked example and derivations (Table 8, E4M3 and E2M1 facts, brute-force check), recomputed by script | 39 | 2 numbers corrected in the third decimal, 1 statement qualified |
| Limitations and internal inconsistencies | 27 | 6 softened |
| Statements about other notes in this project, checked against those notes | 30 | 1 corrected; 2 bullets not reopened |
| [FROM MEMORY] tags: present where needed, none contradicts the paper | 12 | 1 tag added |
| By-eye figure remarks, checked against the recovered values | 4 | 1 corrected, 3 confirmed |

### Corrections

| # | Location | What the note said | What the paper says | Page |
|---|---|---|---|---|
| 1 | Read coverage | Curve values in Figs. 1, 3, 4 and bar heights in Fig. 2 are not recoverable. | The plots are vector graphics. All plotted values are stored as path coordinates and were recovered; they reproduce the eleven statistics printed in the text and captions. | 5, 9, 12, 13 |
| 2 | Layer-wise validation | By eye: the largest reductions for H-Scale and Best Scale are at the first few layers and the last. | Layer 1 is H-Scale's weakest gate_proj layer (0.81 of Min-Max). The largest reductions are at layers 2-5 and layer 36 (Fig. 1a, recovered values). | 5 |
| 3 | Core problem | The 12.6% output-error reduction was attributed to "that search", meaning SignRoundV2 and MR-GPTQ. | The 12.6% belongs to the paper's own Weight-Guided variant (H-Scale's candidates with identity weights). The two cited methods are not run in the layer study. | 5 |
| 4 | Theorems | Support for the surrogate is "Fig. 1, Table 7". | Table 7 picks scales by Eq. 6 in every row and varies only the window, so it does not test the surrogate (the note says so itself in the candidate-window section). The evidence is Figs. 1 and 3 and Tables 5 and 11. | 5, 8, 9, 12, 16 |
| 5 | Worked example | All six printed errors reproduce, "largest gap 0.005". | True only with the min-max scale taken as 4.88/6. The printed, rounded 0.813 gives an output error of 3.914 against the printed 3.927. Qualified. | 12 |
| 6 | Worked example | Output error 0.342 at the weight-error optimum and 0.455 at the proxy optimum. | Recomputed at the exact minimizers ($s=1.17133$ and $s=1.18842$): 0.343 and 0.456. This is the note's own arithmetic on the data of Table 8. | 12 |
| 7 | Run-to-run dispersion heading | App. D, p.15. | App. D starts on p.14; Tables 9 and 10 are on p.15. | 14-15 |
| 8 | Limitation 1 | The variance covers decoding only; three decoding passes over one checkpoint, stated as fact. | App. C names "stochastic decoding and benchmark sampling" as the sources. The paper does not say whether quantization was repeated. Now marked as a reading. | 7, 14 |
| 9 | Limitation 5 | Layer evidence is in-sample, stated as fact. | The paper names only the calibration set for the layer study and defines Eq. 3 over it, but never says the plotted error uses the same samples. Softened. | 3, 5 |
| 10 | Limitation 7 | AWQ, SmoothQuant and rotations are excluded by citation, not by measurement. | Still true of this paper. Added that the cited source did measure AWQ and rotations in weight-only NVFP4 (per `MicroscalingFP4.md`), and that its SmoothQuant result is in a W4A4 setting. Softened. | 7 |
| 11 | Limitation 8 | One baseline "looks weak": MR-GPTQ is below GPTQ on three of four models. | The numbers are right (Tables 1-4). The inference is not established: the MR-GPTQ paper's own NVFP4 results also put plain GPTQ ahead (per `MicroscalingFP4.md`). Heading and wording softened. | 6-7 |
| 12 | Limitation 10 | "Runs in minutes" was set against the 0.2 h and 0.3 h added in Table 6. | 0.2 h and 0.3 h are about 12 and 18 minutes. There is no conflict. | 2, 8 |
| 13 | Limitation 11 | "No run on Blackwell hardware." | The paper does not state the evaluation hardware at all (only an H200 for the runtimes). Changed to "none reported". | 8 |
| 14 | Relation to other work, last bullet | This is the first note on a method built for NVFP4; other notes mention the format only in passing. | Not a statement about the paper. It is false for the project as it stands: `MicroscalingFP4.md`, `FOCUS.md` and `WhyPTQWorks.md` cover NVFP4 methods. Replaced by cross-references. | - |
| 15 | Open question 13 | "In full NVFP4 inference X is quantized too", untagged. | Not in the PDF, which studies weight-only quantization. Tagged [FROM MEMORY]. | 7 |

### Added

1. A table of the 36-layer means recovered from Figs. 1, 3 and 4 (output error and weight MSE, three projections, three scale rules).
2. The Best Scale and Weight-Guided reductions for up_proj and down_proj, which the paper does not print, and H-Scale's share of the oracle gain per projection (0.80, 0.71, 0.92).
3. The ordering Best Scale < H-Scale < Weight-Guided on output error holds in all 108 layer-projection cases (layer-wise section; the worked-example paragraph now says "in every plotted layer" where it said "on average").
4. Weight-Guided is worse than Min-Max on output error at gate_proj layers 7 and 8 and at down_proj layer 17, and its output-error gain is about equal to its weight-MSE gain.
5. Where weight MSE exceeds Min-Max for H-Scale and for Best Scale, and H-Scale's mean weight-MSE change.
6. The bar values of Fig. 2(a): 34.0% of groups in the +4 to +6 cluster, 3.5% at the window edge.
7. The bar values of Fig. 2(b), a check of the printed 58.7%, and the share-weighted mean of 24.4% against the pooled 50.6%.
8. Internal inconsistencies: the tension between App. C (no significance attached) and App. D (the gains are not noise).
9. Limitation 8: GPTQ with the paper's identity-weight search (64.39, Table 5) and MR-GPTQ (63.63, Table 2) are 0.76 apart, although the paper describes both as GPTQ with a weight-error scale search.
10. Limitation 9: the inference that RTN + H-Scale and 4over6 + H-Scale are close to the same quantized model, with the size of their score differences. Marked as an inference.
11. Relation to other work: `MicroscalingFP4.md`, the note on the cited MR-GPTQ paper (weight-MSE scale fit, about 0.3 points of seed variation, and a hook asking for a Hessian-weighted scale criterion).
12. Relation to other work: `FOCUS.md` (scales learned end to end for the same format).
13. Relation to other work: the tensor-scale rule recorded in `FOCUS.md` and `WhyPTQWorks.md`, as a default for the unstated $s_g$.
14. Open question 1 and the reproducibility section: the recovered numbers for up_proj and down_proj, and the fact that the figure values can be read from the PDF.

### Could not verify

- **The 8.3% and the 50.6% (pp.8-9).** Both need per-group error magnitudes. The figures give only group shares and mean relative reductions. The two numbers are compatible with the recovered bars but cannot be reproduced.
- **Table 7 and Table 6.** There is no underlying data in the PDF.
- **Which version of two inconsistent rows is right.** 4over6 + H-Scale on 30A3-Instruct (Table 2 against Table 5) and 4over6 on the Thinking model (Table 1 against Table 11). Each version agrees with its own Avg.
- **[FROM MEMORY] items.** They cannot be checked against the PDF: the E2M1 level set, the E4M3 layout, the identity of Qwen3-30A3, the Qwen3-4B layer dimensions and the count of 252 linear maps, the H200 generation, llama.cpp imatrix behaviour, the MXFP4 scale format, and activation quantization in native NVFP4. None contradicts the paper. Supporting checks: the E4M3 count of 126 and the step ratios were recomputed from the format definition; 36 x 2560 x 9728 / 16 reproduces the printed 5.60e7 groups; the MR-GPTQ rotation is recorded in `MicroscalingFP4.md` and `FOCUS.md`.
- **The near-duplicate inference in limitation 9.** It rests on Algorithm 2 as printed, on Fig. 2(a) for the MLP layers of one model, and on Table 7 at layer level. The paper gives no group-level comparison of the two pipelines.
- **Two bullets on other project notes** (QuaRot and SpinQuant; AdaRound) were not reopened. They make only general characterisations.
- **Per-layer figure values.** The recovery is validated by the eleven printed statistics it reproduces. Individual per-layer values have no printed counterpart to check against.

### Ledger

`ptq/research_notes/ledger/H-Scale.csv` was present and well formed (8 columns, the layout of `AWQ.csv`) and agreed with the read coverage of the first pass. Its `not_read` field was updated to match the corrected read coverage: the figure values are not printed, and the verification pass recovered them from the vector paths.
