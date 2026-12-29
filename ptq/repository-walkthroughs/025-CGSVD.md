# CGSVD | How a retention budget becomes a pair of low-rank layers

**Yuli Chen, Shuhao Zhang, Jiale Han, Fanshen Meng, Haishen Jiang, Bo Cheng, Qiang Tong and Xiulei Liu.** *CGSVD: Cascaded Granular Singular Value Decomposition for Large Language Model Compression*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf)

**Source status — README only.** The [tree at commit `2aafa3f5a8f58daf8432618deeee1fba83406614`](https://github.com/ironartisan/CGSVD/tree/2aafa3f5a8f58daf8432618deeee1fba83406614) contains one file. The [saved tree listing](https://github.com/ironartisan/CGSVD/tree/2aafa3f5a8f58daf8432618deeee1fba83406614) identifies a 136-byte README. Its blob matches the local snapshot `ptq/codebases/collection/ironartisan/CGSVD/2aafa3f5a8f58daf8432618deeee1fba83406614`.

[README.md, L1–L2](https://github.com/ironartisan/CGSVD/blob/2aafa3f5a8f58daf8432618deeee1fba83406614/README.md#L1-L2) · commit `2aafa3f5a8f58daf8432618deeee1fba83406614`

```text
# CGSVD
Official Pytorch Implementation of "CGSVD: Cascaded Granular Singular Value Decomposition for Large Language Model Compression"
```

There is no entry point, configuration, implementation, checkpoint loader or inference kernel at this revision. The steps below trace the main text against [Appendix B, Algorithm 1, p. 18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=18). The algorithm is manuscript pseudocode. No step below is verified in executable source.

## 1. Express the constraint in parameters

**Main body.** [§3.1, Eq. (1), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=3) replaces each $m\times n$ projection by factors of sizes $m\times r$ and $r\times n$. One extra rank costs $m+n$ parameters. The constraint is
$$
\sum_i r_i(m_i+n_i)\ \le\ \rho_{\rm target}\sum_i m_i n_i.
$$

**Algorithm 1, lines 1–4.** A removed fraction $\gamma$ becomes retention $\rho_{\rm target}=1-\gamma$. For a square $4096\times4096$ matrix, a local retention of 0.5 allows rank 1,024. A rank of 2,048 already restores the original parameter count. The scope of actual module replacement, including any excluded projections, remains unverified.

## 2. Fit an activation-weighted spectrum before truncation

**Main body.** [§§3.2–3.3, Eqs. (2)–(4), p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=3) form an input second moment $C_X=\mathbb E[X^\top X]$, a lower triangular factor $LL^\top=C_X+10^{-6}I$ and the decomposition $WL=U\Sigma V^\top$. [§4.1.3, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=6) specifies 256 random WikiText2 sequences of length 2,048.

**Algorithm 1, lines 5–12.** These operations precede allocation, so the full spectrum describes the original module in activation-weighted coordinates. For a candidate error $E=W-AB$,
$$
\|EL\|_F^2=\operatorname{tr}(E C_X E^\top)+10^{-6}\|E\|_F^2.
$$
This explains the right multiplication by $L$ and the eventual inverse. The moment is uncentered as written. Actual sample selection, normalization across tokens, precision of the decomposition and handling of a failed Cholesky factorization cannot be checked.

## 3. Separate layer importance from module compressibility

**Main body.** [§§3.4.1–3.4.2, Eqs. (5)–(7), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=4) use two different observations.

- A layer's $S_l$ is $\arccos(\cos(x_T^{(l)},x_T^{(l+1)}))/\pi$ for the last token. A large change in direction favors more parameters across that layer.
- A module's $H_{l,j}$ is $-\sum_i p_i\ln p_i$, where $p_i=\sigma_i^2/\sum_k\sigma_k^2$. A broad spectrum has high entropy and favors more rank within the layer.

**Algorithm 1, lines 13–20.** The first statistic uses hidden states and the second uses singular values from step 2. The pseudocode leaves the aggregate across sequences, cosine clipping near the endpoints, zero norms and the all-zero spectrum unspecified. These choices can affect which modules receive rank increments.

## 4. Convert the scores to integer ranks

**Main body.** [§3.4.3, Eqs. (8)–(10), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=5) centers the layer score across the model and the module score within a layer. [§4.1.3, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=6) sets both retention clamps to $[0.05,0.95]$.

**Algorithm 1, lines 21–32.** Apply the two clamps in sequence,
$$
\rho_l=\operatorname{clip}(\rho_{\rm target}+\lambda_{\rm layer}(S_l-\bar S)),\qquad
\rho_{l,j}=\operatorname{clip}(\rho_l+\lambda_{\rm module}(H_{l,j}-\bar H_l)).
$$
The initial rank is $\lfloor\rho_{l,j}mn/(m+n)\rfloor$. The floor ensures that the two factors fit the *local* allocation. The centered adjustments use arithmetic means, so after clipping and weighting by different module sizes the sum of local budgets need not equal the global budget.

**Appendix detail.** [Appendix A, Eq. (15), p. 13](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=13) describes selecting the two multipliers by calibration perplexity. It fixes the module coefficient at its median, tests layer candidates in $[0.1,0.9]$, then fixes the chosen layer coefficient while varying the module coefficient. It stops a search on a rise in perplexity. Algorithm 1 takes the coefficients as inputs. The release supplies neither the exact candidate sets nor a runnable search.

## 5. Distribute leftover parameters and check for stalls

**Main body.** [§3.4.3, Eqs. (11)–(12), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=5) gives each unsaturated module priority $a_i=m_i n_i S_{l(i)}H_i$. With remaining capacity $\Delta P$, its proposed increase is
$$
\Delta r_i=\min\left(\left\lfloor\frac{\Delta P\,a_i}{(m_i+n_i)\sum_j a_j}\right\rfloor,\ r_{\max,i}-r_i\right).
$$

**Algorithm 1, lines 33–38.** The loop includes an iteration cap. Exact filling is not guaranteed by the printed equations. With two equally weighted $4096\times4096$ matrices and 8,192 spare parameters, either matrix could gain one rank. The proportional split offers each only 4,096 parameters, so both increments round down to zero. This is an arithmetic example of a possible stall. The revision contains no tie-breaker to inspect, no implementation of the cap or gap recomputation and no corrective path for an initially over-budget allocation.

## 6. Reconstruct the two inference operators

**Main body.** [§3.5, Eqs. (13)–(14), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=5) moves the truncated basis back to the original input coordinates and splits the singular values evenly,
$$
A=U_r\sqrt{\Sigma_r},\qquad B=\sqrt{\Sigma_r}V_r^\top L^{-1}.
$$

**Algorithm 1, lines 39–46.** For a column input $x$, apply **$B$ first**, then $A$. The resulting product is the truncated approximation to $WL$ multiplied on the right by $L^{-1}$. No additional whitening operator is required on the input. Two dense multiplies cost $r(m+n)$ multiply-accumulates per token, excluding bias. The release provides no evidence on bias handling, factor dtype, serialization or actual inference speed.

## 7. Locate the PTQ stage

**Main body.** [§4.4, p. 8 and Figure 5, p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26ge/chen26ge.pdf#page=8) combine CGSVD with GPTQ on LLaMA2-7B, comparing 16-, 8- and 4-bit settings across compression ratios of 30%–50%.

**Verification boundary.** Algorithm 1 returns the reconstructed model and contains no quantization step. Neither it nor this repository identifies the actual GPTQ target list, group size, ordering, damping, calibration passes, factor packing or runtime. The manuscript specifies the low-rank transformations and a compound experiment. An end-to-end source comparison of that experiment remains blocked by the README-only revision.
