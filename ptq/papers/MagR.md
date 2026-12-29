# MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization

- **Title on page 1:** "MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization" (matches filename).
- **Authors:** Aozhong Zhang (1), Naigang Wang (2), Yanxia Deng (1), Xin Li (1), Zi Yang (1), Penghang Yin (1).
- **Affiliations:** (1) University at Albany, SUNY; (2) IBM T. J. Watson Research Center.
- **Venue / date / id (as printed, p.1):** 38th Conference on Neural Information Processing Systems (NeurIPS 2024); arXiv:2406.00800v2 [cs.LG], 17 Oct 2024.
- **Code (p.1):** https://github.com/AozhongZhang/MagR

## Read coverage

- Source read: `ptq/inbox/text/MagR.txt` (page-marked), all 16 PDF pages; page count confirmed as 16 with pypdf.
- Main text pp.1-10, references pp.10-13, appendix A.1-A.3 pp.14-16: all read in full.
- Not readable from text: the graphics of Figure 1 (p.3) and Figure 2 (p.16). Only captions were available, so no values from the plots are reported here.
- Tables were extracted one cell per line. Values below were reassembled by column order; the row/column counts were consistent for every table, so I consider them reliable, but they were not checked against the rendered PDF.
- No NeurIPS checklist is present in this PDF.
- Paper terminology: "OPTQ" = GPTQ (ref [16], Frantar et al.).

## Core problem

Weight-transform PTQ methods (AWQ/OmniQuant/OS+ scaling, QuIP incoherence, FrameQuant) quantize $TW$ and must apply $T^{-1}$ to the features at inference, $XW=(XT^{-1})(TW)\approx (XT^{-1})Q(TW)$, which costs compute and storage (p.2). MagR asks whether weights can be made quantization-friendly by a preprocessing step that needs no inverse transform: replace $\hat W$ by a different $W$ with smaller per-channel $\ell_\infty$ norm such that $XW\approx X\hat W$. This is a non-linear change of the weights only; features are untouched and inference cost is identical to plain GPTQ/RTN (pp.1-2).

## Mathematics

**Layer-wise objective (Eq. 1, p.3).** $\min_{W^q\in\mathcal Q}\|XW^q-XW\|_F^2$, with $X\in\mathbb R^{(b\cdot l)\times m}$ ($b$ calibration samples, each $l\times m$). Weight matrix $W\in\mathbb R^{m\times n}$; a "channel" is a **column** $w_j\in\mathbb R^m$ (so $m$ is the input dimension and $H=X^\top X\in\mathbb R^{m\times m}$).

**Quantizer (p.4).** Asymmetric uniform: $\delta=\frac{\max(w)-\min(w)}{2^b-1}$, $z=\lfloor \min(w)/\delta\rceil$, $w^q=\delta\cdot(\mathrm{clamp}(\lfloor w/\delta\rceil - z,0,2^b-1)+z)$. Step $\delta$ is fixed from min/max of the channel (or group) and not updated during quantization.

**Motivating bound (p.4).**
$$\min_{w^q\in\mathcal Q}\|Xw^q-Xw\|\le\|X(Q(w)-w)\|\le\|X\|\,\|Q(w)-w\|\le\frac{\sigma_{\max}(X)\sqrt m}{2}\,\delta .$$
Last step: each coordinate's rounding error is at most $\delta/2$ (no clipping under min/max range), so $\|Q(w)-w\|\le\sqrt m\,\delta/2$. Since $\delta\propto$ range $\le 2\|w\|_\infty$, shrinking $\|w\|_\infty$ shrinks the bound.

**Rank deficiency (Sec. 4.1, pp.4-5).** If $X$ has a non-trivial kernel, any $w=\hat w+\nu$, $\nu\in\ker X$, preserves the output; MagR picks the one with smallest $\ell_\infty$ norm. "Approximate fraction rank" = fraction of singular values with $\sigma(X)>0.01\,\sigma_{\max}(X)$.

**Constrained and penalized forms (Sec. 4.2, p.5).**
$$\min_w\|w\|_\infty\ \text{s.t.}\ \|Xw-X\hat w\|\le\varepsilon\quad\longleftrightarrow\quad\min_w \tfrac12\|Xw-X\hat w\|^2+\alpha\|w\|_\infty\qquad(2)$$

**Output-drift bound (p.5).** Let $w^*$ minimize (2). Then
$$\|Xw^*-X\hat w\|\le\sqrt{\|Xw^*-X\hat w\|^2+2\alpha\|w^*\|_\infty}\le\sqrt{0+2\alpha\|\hat w\|_\infty}=\sqrt{2\alpha\|\hat w\|_\infty},$$
the second step because $w^*$ has objective value no larger than $\hat w$. So the drift is $O(\sqrt\alpha)$.

**Proximal gradient (Eq. 3, p.5).**
$$w^{k+1}=\mathrm{prox}_{\eta\alpha\|\cdot\|_\infty}\big(w^k-\eta X^\top X(w^k-\hat w)\big),\qquad \eta\le 1/\lambda_{\max}(X^\top X).$$

**Prox of $\ell_\infty$ via Moreau (Eq. 4, p.6).**
$$\mathrm{prox}_{t\|\cdot\|_\infty}(v)=v-t\cdot\mathrm{proj}_{\|\cdot\|_1\le1}(v/t).$$
Derivation: Moreau decomposition gives $v=\mathrm{prox}_{tf}(v)+t\,\mathrm{prox}_{f^*/t}(v/t)$; for $f=\|\cdot\|_\infty$ the conjugate $f^*$ is the indicator of the unit $\ell_1$ ball (dual norm), whose prox is the projection. (The paper cites [29, 32] and states the result; the conjugate step is standard and is my filling-in.)

**$\ell_1$-ball projection (App. A.1, p.14).** Lagrangian $L(x,\lambda)=\tfrac12\|x-v\|^2+\lambda(\|x\|_1-1)$. Stationarity gives soft-thresholding $x^*=\mathrm{sgn}(v)\odot\max\{|v|-\lambda^*,0\}$. If $\|v\|_1\le1$ then $\lambda^*=0$, $x^*=v$. Otherwise $\lambda^*>0$ is the root of the piecewise-linear equation $\sum_i(|v_i|-\lambda)_+=1$ (Eq. 6), found by sorting: with $\mu$ = sorted $|v|$ descending, $\rho=\max\{i:\mu_i>\frac1i(\sum_{r\le i}\mu_r-\epsilon)\}$, $\theta=\frac1\rho(\sum_{r\le\rho}\mu_r-\epsilon)$. Cost $O(m\log m)$ (Duchi et al. [14]).

**Matrix form (p.6).** $\min_W\tfrac12\|XW-X\hat W\|_F^2+\alpha\sum_{j=1}^n\|w_j\|_\infty$; same iteration with prox applied column-wise. Per-group: the $\ell_\infty$ penalty is on each group of $d$ weights; reshape $V\in\mathbb R^{m\times n}$ to $\mathbb R^{d\times(\frac md\cdot n)}$ before projection, gradient step unchanged.

**Step-size shrink (p.8).** $\delta=\beta\cdot\frac{\max(w)-\min(w)}{2^b-1}$ with $\beta<1$ at low bits.

## Algorithm (pseudocode)

Algorithm 1, p.6 (per-channel MagR, one linear layer); Algorithm 2, p.7 (column-wise projection).

```
MagR(W_hat [m x n], H = X^T X [m x m], K = 150, alpha):
    eta = 1 / lambda_max(H)
    W = W_hat
    for k in 0..K-1:
        V = W - eta * H @ (W - W_hat)                  # gradient step
        W = V - eta*alpha * ProjL1Cols(V / (eta*alpha)) # prox of l_inf
    return W

ProjL1Cols(V, eps = 1):
    M  = mask of columns with ||v_j||_1 > eps          # columns that need projecting
    U  = sort(|V|, descending, per column)
    rho_j   = max{ i : U[i,j] > (cumsum(U)[i,j] - eps) / i }
    theta_j = (cumsum(U)[rho_j, j] - eps) / rho_j
    return (1-M) * V + M * sgn(V) * max(|V| - theta, 0)

Pipeline (pp.7-8), block by block as in GPTQ:
    X = inputs propagated through already-quantized layers
    for each linear layer: W = MagR(W_hat, H); then RTN or GPTQ on W
        with delta = beta * (max - min)/(2^b - 1) computed from MagR'd W
    INT2 per-channel only: + 30 coordinate-descent iterations after GPTQ ("MagR+OPTQ†")
```

## Empirical numbers

**Table 1 (p.4) - MagR alone, no quantization, LLaMA2 PPL (Wikitext2 / C4).**

| Model | Original | MagR |
|---|---|---|
| 7B | 5.47 / 6.97 | 5.52 / 7.04 |
| 13B | 4.88 / 6.46 | 4.92 / 6.52 |
| 70B | 3.31 / 5.52 | 3.35 / 5.56 |

**Table 2 (p.5) - approximate fraction rank (%) of X over all layers.**

| Model | Min | Max | Mean | 25% | 75% |
|---|---|---|---|---|---|
| LLaMA1-7B | 0.2 | 99.07 | 70.41 | 65.09 | 81.80 |
| LLaMA1-13B | 1.42 | 99.90 | 83.85 | 75.07 | 96.71 |
| LLaMA1-30B | 0.73 | 99.85 | 84.40 | 79.76 | 99.46 |
| LLaMA1-65B | 1.17 | 99.90 | 83.11 | 82.76 | 98.71 |
| LLaMA2-7B | 0.1 | 99.95 | 76.83 | 67.71 | 91.02 |
| LLaMA2-13B | 0.44 | 99.76 | 78.30 | 66.54 | 98.58 |
| LLaMA2-70B | 0.1 | 99.71 | 81.55 | 74.90 | 99.56 |

**Figure 1 (p.3), caption only:** per-column max magnitude before vs after MagR for three random LLaMA2-7B layers; caption says maxima are "typically more than halved".

**Table 3 (p.8) - LLaMA2 PPL, context length 2048.** Columns: Wikitext2 7B / 13B / 70B, then C4 7B / 13B / 70B. FP16: 5.47 / 4.88 / 3.31, 6.97 / 6.46 / 5.52.

| Setting | Method | W2 7B | W2 13B | W2 70B | C4 7B | C4 13B | C4 70B |
|---|---|---|---|---|---|---|---|
| W2A16 | OPTQ | 7.7e3 | 2.1e3 | 77.95 | NAN | 323.12 | 48.82 |
| | OmniQuant | 37.37 | 17.21 | 7.81 | 90.64 | 26.76 | 12.28 |
| | QuIP | 27.13 | 10.09 | 6.33 | 31.33 | 13.13 | 8.94 |
| | MagR+OPTQ† | 16.73 | 11.14 | 5.95 | 23.73 | 14.45 | 8.53 |
| W2A16g128 | OPTQ | 36.77 | 28.14 | - | 33.70 | 20.97 | - |
| | OmniQuant | 11.06 | 8.26 | 6.55 | 15.02 | 11.05 | 8.52 |
| | MagR+OPTQ | 9.94 | 7.63 | 5.52 | 14.08 | 10.57 | 8.05 |
| W3A16 | RTN | 539.48 | 10.68 | 7.52 | 402.35 | 12.51 | 10.02 |
| | OPTQ | 8.37 | 6.44 | 4.82 | 9.81 | 8.02 | 6.57 |
| | AWQ | 24.00 | 10.45 | - | 23.85 | 13.07 | - |
| | OmniQuant | 6.58 | 5.58 | 3.92 | 8.65 | 7.44 | 6.06 |
| | QuIP | 6.50 | 5.34 | 3.85 | 8.74 | 7.34 | 6.14 |
| | MagR+RTN | 8.66 | 6.55 | 4.64 | 10.78 | 8.26 | 6.77 |
| | MagR+OPTQ | 6.41 | 5.41 | 3.82 | 8.23 | 7.19 | 6.03 |
| W3A16g128 | RTN | 6.66 | 5.51 | 3.97 | 8.40 | 7.18 | 6.02 |
| | OPTQ | 6.29 | 5.42 | 3.85 | 7.89 | 7.00 | 5.85 |
| | AWQ | 6.24 | 5.32 | - | 7.84 | 6.94 | - |
| | OmniQuant | 6.03 | 5.28 | 3.78 | 7.75 | 6.98 | 5.85 |
| | MagR+RTN | 6.46 | 5.45 | 3.95 | 8.22 | 7.12 | 6.00 |
| | MagR+OPTQ | 6.00 | 5.23 | 3.71 | 7.77 | 6.93 | 5.84 |
| W4A16 | RTN | 6.11 | 5.20 | 3.67 | 7.71 | 6.83 | 5.79 |
| | OPTQ | 5.83 | 5.13 | 3.58 | 7.37 | 6.70 | 5.67 |
| | AWQ | 6.15 | 5.12 | - | 7.68 | 6.74 | - |
| | OmniQuant | 5.74 | 5.02 | 3.47 | 7.35 | 6.65 | 5.65 |
| | QuIP | 5.94 | 5.01 | 3.53 | 8.01 | 6.88 | 5.87 |
| | MagR+RTN | 5.91 | 5.17 | 3.58 | 7.52 | 6.81 | 5.72 |
| | MagR+OPTQ | 5.70 | 4.97 | 3.44 | 7.28 | 6.63 | 5.63 |

**Table 4 (p.9) - zero-shot average accuracy over ARC-C, ARC-E, PIQA, Winogrande (LLaMA2, per-channel).**

| Model | FP16 | 4-bit Omni / QuIP / MagR+OPTQ | 3-bit Omni / QuIP / MagR+OPTQ | 2-bit Omni / QuIP / MagR+OPTQ† |
|---|---|---|---|---|
| 7B | 63.8 | 62.5 / (not listed) / 63.1 | 58.8 / (not listed) / 58.6 | 41.5 / 37.5 / 42.4 |
| 13B | 66.9 | 64.9 / 66.7 / 65.7 | 63.7 / 64.7 / 63.9 | 45.7 / 45.9 / 45.5 |
| 70B | 71.7 | 71.1 / 69.4 / 71.1 | 69.1 / 68.5 / 69.8 | 51.5 / 59.6 / 59.2 |

Per-task values are in Table 4, p.9 (e.g. 70B 2-bit MagR+OPTQ†: ARC-C 35.9, ARC-E 61.3, PIQA 74.7, Winogrande 64.8).

**Table 5 (p.10) - runtime, single A100 80GB.**

| Method | 7B | 13B | 70B |
|---|---|---|---|
| RTN | 5 min | 12 min | 36 min |
| MagR+RTN | 20 min | 40 min | 4 hr |
| OPTQ | 22 min | 40 min | 4 hr |
| MagR+OPTQ | 35 min | 70 min | 7.5 hr |
| MagR+OPTQ† | 2.5 hr | 5.5 hr | 31 hr |

**Table 6 (p.15) - LLaMA1 PPL.** Columns Wikitext2 7B / 13B / 30B / 65B then C4 7B / 13B / 30B / 65B. FP16: 5.68 / 5.09 / 4.10 / 3.53, 7.08 / 6.61 / 5.98 / 5.62.

| Setting | Method | W2 7B | 13B | 30B | 65B | C4 7B | 13B | 30B | 65B |
|---|---|---|---|---|---|---|---|---|---|
| W2A16 | OPTQ | 2.1e3 | 5.5e3 | 499.75 | 55.91 | 689.13 | 2.5e3 | 169.80 | 40.58 |
| | OmniQuant | 15.47 | 13.21 | 8.71 | 7.58 | 24.89 | 18.31 | 13.89 | 10.77 |
| | MagR+OPTQ† | 19.98 | 9.41 | 8.47 | 6.41 | 24.69 | 16.37 | 13.09 | 8.82 |
| W2A16g128 | OPTQ | 44.01 | 15.60 | 10.92 | 9.51 | 27.71 | 15.29 | 11.93 | 11.99 |
| | OmniQuant | 9.72 | 7.93 | 7.12 | 5.95 | 12.97 | 10.36 | 9.36 | 8.00 |
| | MagR+OPTQ | 9.89 | 9.22 | 6.72 | 6.41 | 13.14 | 10.62 | 8.05 | 9.14 |
| W3A16 | RTN | 25.73 | 11.39 | 14.95 | 10.68 | 28.26 | 13.22 | 28.66 | 12.79 |
| | OPTQ | 8.06 | 6.76 | 5.84 | 5.06 | 9.49 | 8.16 | 7.29 | 6.71 |
| | AWQ | 11.88 | 7.45 | 10.07 | 5.21 | 13.26 | 9.13 | 12.67 | 7.11 |
| | OmniQuant | 6.49 | 5.68 | 4.74 | 4.04 | 8.19 | 7.32 | 6.57 | 6.07 |
| | MagR+RTN | 7.93 | 6.71 | 5.66 | 4.79 | 9.77 | 8.46 | 7.38 | 6.87 |
| | MagR+OPTQ | 6.86 | 5.43 | 4.73 | 4.2 | 8.65 | 7.21 | 6.56 | 6.16 |
| W3A16g128 | RTN | 7.01 | 5.88 | 4.87 | 4.24 | 8.62 | 7.49 | 6.58 | 6.10 |
| | OPTQ | 6.55 | 5.62 | 4.80 | 4.17 | 7.85 | 7.10 | 6.47 | 6.00 |
| | AWQ | 6.46 | 5.51 | 4.63 | 3.99 | 7.92 | 7.07 | 6.37 | 5.94 |
| | OmniQuant | 6.15 | 5.44 | 4.56 | 3.94 | 7.75 | 7.05 | 6.37 | 5.93 |
| | MagR+RTN | 6.90 | 5.50 | 4.82 | 4.17 | 8.46 | 7.19 | 6.52 | 6.02 |
| | MagR+OPTQ | 6.29 | 5.41 | 4.52 | 3.95 | 7.78 | 7.09 | 6.38 | 5.93 |
| W4A16 | RTN | 6.43 | 5.55 | 4.57 | 3.87 | 7.93 | 6.98 | 6.34 | 5.85 |
| | OPTQ | 6.13 | 5.40 | 4.48 | 3.83 | 7.43 | 6.84 | 6.20 | 5.80 |
| | AWQ | 6.08 | 5.34 | 4.39 | 3.76 | 7.52 | 6.86 | 6.17 | 5.77 |
| | OmniQuant | 5.86 | 5.21 | 4.25 | 3.71 | 7.34 | 6.76 | 6.11 | 5.73 |
| | MagR+RTN | 6.16 | 5.42 | 4.36 | 3.80 | 7.66 | 6.87 | 6.22 | 5.82 |
| | MagR+OPTQ | 6.03 | 5.23 | 4.24 | 3.72 | 7.39 | 6.77 | 6.13 | 5.75 |

**Table 7 (p.15) - alpha ablation, LLaMA2-7B per-channel MagR+OPTQ, Wikitext2 / C4.**

| alpha | W4A16 | W3A16 |
|---|---|---|
| 0.005 | 5.84 / 7.55 | 6.64 / 8.74 |
| 0.001 | 5.70 / 7.28 | 6.41 / 8.23 |
| 0.0005 | 5.72 / 7.29 | 6.49 / 8.38 |
| 0.0001 | 5.78 / 7.35 | 6.83 / 8.79 |
| 0.00001 | 5.81 / 7.40 | 7.08 / 9.19 |

**Table 8 (p.16) - beta ablation, LLaMA2-7B per-channel, Wikitext2 / C4.**

| beta | W3A16 | W2A16 |
|---|---|---|
| 1 | 6.43 / 8.33 | 16.99 / 24.12 |
| 0.9 | 6.41 / 8.23 | 20.88 / 31.78 |
| 0.85 | 6.48 / 8.39 | 16.76 / 24.45 |
| 0.8 | 7.08 / 9.19 | 16.73 / 23.73 |

**Table 9 (p.16) - MagR+QuIP, LLaMA2, Wikitext2 7B / 13B, C4 7B / 13B.**

| Setting | QuIP | MagR+QuIP |
|---|---|---|
| W2A16 | 27.13 / 10.09, 31.33 / 13.13 | 13.31 / 9.40, 14.49 / 11.07 |
| W3A16 | 6.50 / 5.34, 8.74 / 7.34 | 6.25 / 5.29, 7.88 / 7.02 |
| W4A16 | 5.94 / 5.01, 8.01 / 6.88 | 5.74 / 4.99, 7.25 / 6.63 |

**Figure 2 (p.16), caption only:** layer-wise quantization error (root MSE) for MagR+OPTQ vs OPTQ at 4-bit on five randomly chosen LLaMA2 layers; text says error is "notably reduced across all layers". No numbers recoverable.

## Calibration setup and sensitivity

- **The PDF never states the calibration dataset, the number of calibration samples, or the calibration sequence length.** What it does say: the implementation is built on the OPTQ (GPTQ) repository (p.7); one block of 7 linear layers is loaded at a time (p.7); $X$ is obtained by propagating calibration data through the already-quantized layers (p.7); evaluation context length is 2048 (p.8).
- [FROM MEMORY] The GPTQ repository default is 128 random C4 segments of 2048 tokens; it is plausible MagR inherits this, but the paper does not confirm it.
- **No calibration-sensitivity experiment** (no sweep over sample count, dataset, or seed; no variance or error bars anywhere).
- Indirect relevance: MagR's freedom to move weights comes from the near-kernel of the calibration $X$ (Table 2). The kernel of a finite calibration sample is larger than that of the true activation distribution, so MagR is structurally exposed to calibration overfitting. The paper does not test this; Table 1's 0.04-0.07 PPL degradation with no quantization at all is the only evidence of how much out-of-sample output drift the preprocessing causes.
- Table 2 minimum fraction ranks of 0.1-1.42% show some layers have nearly degenerate inputs under the 1% singular-value threshold.

## 2 vs 3 vs 4 bits

- **4-bit:** gains are small. Per-channel MagR+OPTQ vs OPTQ on LLaMA2 Wikitext2: 5.70 vs 5.83 (7B), 4.97 vs 5.13 (13B), 3.44 vs 3.58 (70B); vs OmniQuant 5.74 / 5.02 / 3.47 (Table 3, p.8). $\beta=1$ (p.8). MagR+RTN (5.91 / 5.17 / 3.58) is roughly at GPTQ level.
- **3-bit:** largest clean effect on RTN: LLaMA2-7B Wikitext2 539.48 -> 8.66; 13B 10.68 -> 6.55; 70B 7.52 -> 4.64. MagR+OPTQ 6.41 / 5.41 / 3.82 vs OPTQ 8.37 / 6.44 / 4.82, QuIP 6.50 / 5.34 / 3.85 (Table 3). Note QuIP beats it on 13B (5.34 vs 5.41). $\beta\approx0.9$. With g128 the margin over OPTQ shrinks (6.00 vs 6.29 on 7B) and MagR+RTN is worse than plain OPTQ (6.46 vs 6.29).
- **2-bit per-channel:** plain MagR+OPTQ is not reported; the headline uses OPTQ† with 30 extra coordinate-descent iterations and $\beta\in[0.8,0.85]$. LLaMA2 Wikitext2 16.73 / 11.14 / 5.95 vs QuIP 27.13 / 10.09 / 6.33 and OmniQuant 37.37 / 17.21 / 7.81. Still far from FP16 (5.47 / 4.88 / 3.31) on 7B and 13B.
- **2-bit g128:** 9.94 / 7.63 / 5.52 vs OmniQuant 11.06 / 8.26 / 6.55 on LLaMA2 (Table 3), but on LLaMA1 MagR+OPTQ loses to OmniQuant in most cells (Table 6: 9.89 vs 9.72, 9.22 vs 7.93, 6.41 vs 5.95 on Wikitext2 7B/13B/65B; C4 65B 9.14 vs 8.00).
- **Hyperparameter sensitivity grows as bits drop:** alpha range at 4-bit spans 5.70-5.84 Wikitext2, at 3-bit 6.41-7.08 (Table 7); the paper says so explicitly (p.15). $\beta$ at 2-bit is non-monotone: 16.99, 20.88, 16.76, 16.73 for $\beta$ = 1, 0.9, 0.85, 0.8 (Table 8).
- **Zero-shot (Table 4):** at 4 and 3 bits all methods are within about 1 point of each other; at 2 bits 70B separates strongly (OmniQuant 51.5 vs QuIP 59.6 vs MagR 59.2), 7B and 13B are near chance-level for all.

## Cross-layer / cross-block error and propagation

- The method is strictly layer-wise. The only cross-layer mechanism is inherited from GPTQ: $X$ comes from the quantized prefix (p.7), so both MagR's fidelity term and GPTQ's Hessian use quantized-upstream inputs. The fidelity target is $X\hat W$ with that same $X$, not the full-precision model's activations, so there is no explicit correction for accumulated upstream error.
- MagR adds its own per-layer output perturbation of size $O(\sqrt{\alpha})$ before quantization. Its accumulated end-to-end effect is measured only by Table 1 (+0.04 to +0.07 PPL with no quantization).
- Figure 2 reports per-layer RMSE only; there is no measurement of block-output or final-logit error, and no analysis of how error grows with depth.
- The paper explicitly positions itself against block-wise reconstruction: it claims results "at least comparable" to gradient-based block-wise methods (p.2) at roughly half OmniQuant's runtime (p.10). It does not combine MagR with block-wise or cross-block tuning.
- Within a block, layers are processed as in GPTQ; nothing is said about ordering effects among the 7 linear layers.

## Compute cost

- MagR preprocessing alone: about 15 min (7B), 30 min (13B), 3.5 hr (70B) on one A100 80GB (pp.2, 10); consistent with Table 5 differences.
- Full pipelines: Table 5 above. The 2-bit per-channel variant (†) is 2.5 / 5.5 / 31 hr, i.e. the CD refinement dominates and is about 4x MagR+OPTQ.
- Per layer: $K=150$ iterations, each one $m\times m$ by $m\times n$ matmul plus a column-wise sort ($O(m\log m)$ per column); one top-eigenvalue computation for $\eta$.
- Claimed total runtime "roughly half" of OmniQuant (p.10); no OmniQuant timing is tabulated.
- Inference overhead: none (same format as GPTQ). QuIP is stated as 1.5x slower throughput than OPTQ (p.7).

## Hidden assumptions and implementation tricks

- **$\beta$ step shrink is doing separate work.** The paper says it "significantly improves" PTQ performance (p.8) and is tuned per bit-width and per granularity (INT2 0.8-0.85, INT3 0.9, INT4 1; per-group 0.95 for INT2 and INT3). Baselines are not reported with the same $\beta$, so the MagR-vs-baseline gap is confounded with clipping-range tuning. Only Table 8's $\beta=1$ rows isolate it: 3-bit 6.43 vs 6.41, 2-bit 16.99 vs 16.73, i.e. little effect at the chosen optimum on LLaMA2-7B.
- **$\beta<1$ violates the motivating bound**, which assumes no clipping (error at most $\delta/2$ per weight).
- **2-bit per-channel needs 30 extra CD iterations** (QuantEase/COMQ style, refs [4, 51]); no ablation separates MagR from the CD refinement, and baselines do not get it.
- **$\alpha$ is an absolute, unnormalized penalty** ($10^{-3}$ per-channel, $10^{-4}$ per-group). Its meaning depends on the scale of $H=X^\top X$, hence on the number of calibration tokens and any Hessian normalization. The paper does not state whether $H$ is normalized. This couples the right $\alpha$ to calibration size.
- $\alpha$ is tuned on the same Wikitext2/C4 perplexities that are reported; the text admits smaller values "sometimes" help by <1% (p.7).
- GPTQ is run on the MagR-modified weights, so its reconstruction target is $XW_{\text{MagR}}$, not $X\hat W$.
- $K=150$ fixed, no convergence criterion or convergence evidence shown.
- Fraction-rank threshold (1% of $\sigma_{\max}$) is arbitrary; "all layers rank-deficient" follows from max values of 99.07-99.95%, i.e. some layers are essentially full rank and MagR has little room there.
- Only LLaMA1/LLaMA2; weight-only quantization (A16); no activation quantization.

## Findings buried in the appendix

- LLaMA1 results (Table 6, p.15) are notably weaker than the LLaMA2 headline: MagR+OPTQ† loses to OmniQuant on LLaMA1-7B W2A16 Wikitext2 (19.98 vs 15.47); loses on most W2A16g128 cells; loses on LLaMA1-7B W3A16 (6.86 vs 6.49) and W4A16 (6.03 vs 5.86).
- LLaMA1 W2A16g128: the 65B model is worse than 30B on C4 (9.14 vs 8.05), an anomaly not discussed.
- Alpha ablation is two-sided: too large and too small both hurt, and too-small alpha at 3-bit (7.08) is much worse than the tuned value (6.41) (Table 7).
- MagR composes with QuIP and helps most at 2-bit: LLaMA2-7B 27.13 -> 13.31 Wikitext2, 31.33 -> 14.49 C4 (Table 9). MagR+QuIP beats MagR+OPTQ† at 2-bit (13.31 vs 16.73 on 7B; 9.40 vs 11.14 on 13B), so incoherence processing and magnitude reduction are complementary. 70B is not reported for MagR+QuIP although the text (p.7) says "7B-70B".
- Possible copy error: the row $\beta=0.8$, W3A16 in Table 8 (7.08 / 9.19) is identical to the row $\alpha=10^{-5}$, W3A16 in Table 7 (7.08 / 9.19).

## Contradictions and inconsistencies

Stated by the paper against other work:
- Against linear-transform methods (AWQ, OmniQuant, QuIP, AffineQuant, FrameQuant): their inference overhead "offsets the benefits provided by quantization" (p.2). [FROM MEMORY] For diagonal scaling as in AWQ/OmniQuant the scales are normally fused into adjacent layers, so this criticism applies mainly to QuIP-style rotations; the paper does not make that distinction.
- Against AWQ: MagR+RTN beats AWQ "by a significant margin" at INT3, read as magnitude reduction being a better preprocessor than channel scaling (p.9).
- Against R2 [20]: $\ell_\infty$ range regularization during training is infeasible at LLM scale; against Maly and Saab [27]: their layer-wise formulation needs an intractable $\ell_0$ problem (p.3).
- Against binary/ternary intuition: min/max step is not optimal at low bits (refs [21, 34], p.8).

Internal to the paper (my observations from its own tables):
- p.7 claims MagR+OPTQ† "is superior to both Omniquant and QuIP in terms of perplexity" and p.9 says it is "surpassing all baselines" at INT2, but Table 3 shows QuIP ahead on LLaMA2-13B W2A16 (10.09 vs 11.14 Wikitext2; 13.13 vs 14.45 C4).
- p.7 and p.8 cite "Table 9" for the main LLaMA2 perplexity results; the actual table is Table 3. Table 4's caption says perplexity results are "in the Appendix" while they are in Table 3.
- p.7 claims "state-of-the-art" for INT3 and INT4, yet QuIP is better on LLaMA2-13B W3A16 Wikitext2 (5.34 vs 5.41), OmniQuant is better on LLaMA2-7B/13B W3A16g128 C4 (7.75 vs 7.77 on 7B), and OmniQuant is better in several LLaMA1 cells.
- Table 4: MagR is below OmniQuant on 7B 3-bit (58.6 vs 58.8) and below both baselines on 13B 2-bit (45.5 vs 45.7 / 45.9).

## Limitations and open questions

- No statement of limitations in the paper.
- Calibration set size and source are unreported; no sensitivity study. Open: how do the optimal $\alpha$ and the achievable magnitude reduction change with the number of calibration tokens, given the method exploits the calibration near-kernel?
- No seeds, no variance. Many of the claimed wins are within 0.02-0.1 PPL.
- No ablation isolating MagR from $\beta$ and from the CD refinement at 2-bit; no plain MagR+OPTQ number at W2A16 per-channel.
- Layer-wise only: no evidence about error propagation with depth, and no combination with block-wise or end-to-end tuning.
- LLaMA1/2 only; no newer architectures, no activation quantization, no non-uniform or vector quantizers.
- Model-size scaling at 2-bit is uneven (7B 16.73 vs 13B 11.14 vs 70B 5.95), and the LLaMA1 picture contradicts a uniform-gain story.
- Does reducing $\ell_\infty$ change the weight distribution in ways that interact with GPTQ's error feedback (the paper says "more clustered" distribution, p.10, with no histogram)?
