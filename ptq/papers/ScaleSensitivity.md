# Scale Sensitivity in Low-Bit Post-Training Quantization: Curvature of the Quantization Error Landscape

- **PDF**: `ptq/inbox/pdf/ScaleSensitivity.pdf` (56 pages). Title on p.1 matches the filename.
- **Authors** (p.1): Jonas von Berg*, Massimiliano Datres*, Carlo Kneißl, Gitta Kutyniok (* equal contribution).
- **Affiliations** (p.1): Ludwig-Maximilians-Universität München; Munich Center for Machine Learning (MCML); Konrad Zuse School of Excellence in Reliable AI (DAAD). Footnote for Kutyniok: University of Tromso, DLR-German Aerospace Center.
- **arXiv id / date** (p.1 margin stamp): arXiv:2609.37416v1 [cs.LG], 29 Sep 2026.
- **Venue**: none printed. The layout (caps title, Ethics/Reproducibility statements, anonymous code link `https://anonymous.4open.science/r/SOQ-345F`, p.11) looks like an ICLR-style submission, but that is my inference, not stated.
- **Read coverage**: all 56 pages read from pypdf text extraction: main text pp.1-10, statements p.11, references pp.12-13, Appendix A (theory) pp.14-41, Appendix B (experiments) pp.41-56. Figures are plots: only captions, axis ticks and in-plot annotations were extractable; curve values in Figs 1, 2, 3, 5-15 were NOT readable (exceptions: Fig 4 point labels, Fig 15 annotations). Tables 1, 2, 4, 6, 7, 8, 9 extracted cleanly. Displayed equations were extracted line-broken; I reassembled them, and flag where reassembly is uncertain.

## 1. Core problem

GPTQ-family PTQ minimises a layerwise reconstruction error on a uniform grid whose scale (step size) $s$ has to be chosen by a heuristic. The paper asks: how sensitive is the layerwise objective to $s$, as a function of bit-width? Answer: for Gaussian weights and high-effective-rank activations, the normalised RTN loss converges uniformly in $s$ to the MSE of a uniform quantizer on a standard Gaussian; that scalar objective has a unique nondegenerate minimiser whose relative-scale curvature decays roughly exponentially in bits. Empirically (GPTQ on 5 LLMs) the scale rule matters a lot at 2-3 bits and negligibly from 6 bits (abstract p.1; Sec 5.1 p.6).

Existing theory (QuIP, Chen et al. 2026 Babai view, Qronos) all works on a *fixed* grid (p.1). This paper leaves the rounding/projection procedure unchanged and studies only scale (p.2).

## 2. Mathematics

### Setup (Sec 3, p.3)
- $B\ge 2$ bits, $M_B := 2^{B-1}-1$, symmetric grid $s\{-M_B,\dots,M_B\}$ with $2^B-1$ levels (so W2 is ternary $\{-s,0,s\}$, no zero-point; p.42).
- RTN projection (eq. 1): $\Pi_{s,M_B}(\vartheta) = s\,\lfloor \vartheta/s\rceil_B$, with $\lfloor t\rceil_B$ = round-half-away then clip to $[-M_B,M_B]$.
- Layer objective (eq. 2): $E^{(\ell)}(s)=\|(\vartheta^{(\ell)}-\Pi_{s,M_B}(\vartheta^{(\ell)}))X_{\ell-1}\|_F^2$, with $X_{\ell-1}$ held fixed while optimising the current layer's scale (p.4). $X_{\ell-1}$ may come from full-precision or already-quantized predecessors.
- Min-max scale: $s_e=\max_{ij}|\vartheta_{ij}|/M_B$ (p.4).
- Effective rank: $r_{\mathrm{eff}}(M)=\mathrm{Tr}(M)/\|M\|_{op}$ (p.3).

### Normalised per-row loss (Sec 4, p.4)
$$E(s)=\frac{(\vartheta-\Pi_{s,M_B}(\vartheta))^\top XX^\top(\vartheta-\Pi_{s,M_B}(\vartheta))}{\mathrm{tr}(XX^\top)},\qquad E^\infty(s):=\mathbb E_{Z\sim N(0,1)}\big[(Z-\Pi_{s,M_B}(Z))^2\big].$$
Assumptions: **(H1)** $\vartheta_i$ iid $N(0,1)$; **(H2)** $r_{\mathrm{eff}}(XX^\top)\ge C\log^8 d$.

### Theorem 1 (p.4; proof A.2 pp.17-22)
$$\mathbb P\Big(\sup_{s>0}|E(s)-E^\infty(s)|>\frac{2+12M_B}{\log d}\Big)\le C\,M_B\,d\,e^{-c\log^2 d}.$$
The sharper form actually proved (p.22):
$$\mathbb P\Big(\sup_{s>0}|E(s)-E^\infty(s)|>2\sqrt{\tfrac{\log^6 d}{r_{\mathrm{eff}}(H)}}+12M_B\tfrac{\log^2 d}{d}\Big)\le C M_B d\exp\{-c\min(\log^2 d,\ \log d\sqrt{r_{\mathrm{eff}}(H)})\}.$$
Note the bound grows linearly in $M_B$, i.e. is *looser* at high bits; rate is only $1/\log d$.

Proof sketch (pp.18-22), with $H=XX^\top$, residual $r(s,t)=t-s\lfloor t/s\rceil_B$:
1. Split $E(s)=D_B+O_B$: diagonal part $\frac{1}{\mathrm{Tr}H}\sum_i H_{ii}r(s,\vartheta_i)^2$ and off-diagonal part $\frac{1}{\mathrm{Tr}H}\sum_{i\ne j}H_{ij}r(s,\vartheta_i)r(s,\vartheta_j)$ (eq. 7). Residuals are odd, independent, centred, $|r|\le|\vartheta_i|$, sub-Gaussian with $\|r\|_{\psi_2}\le\sqrt{8/3}$ (Lemma 7, p.17). So $\mathbb E[O_B]=0$ and $\mathbb E[D_B]=E^\infty(s)$.
2. Diagonal term: Hanson-Wright on $\mathrm{diag}(H)$ with $\|\mathrm{diag}H\|_F^2\le\|H\|_{op}\mathrm{Tr}H$ gives pointwise deviation $\varepsilon_d=\sqrt{\log^6 d/r_{\mathrm{eff}}}$ (eq. 9). Uniformity in $s$: $s\mapsto r^2(s,x)$ is $2M_B|x|$-Lipschitz (Lemma 7.3), net of $d$ points on $(0,2\log d]$, and for $s>2\|\vartheta\|_\infty$ everything rounds to zero so the loss is constant (eqs. 10-13).
3. Off-diagonal term: symmetrise with Rademacher signs $\xi$; for fixed $\vartheta$ the function $p(s)=\xi^\top\mathrm{diag}(r)\tilde H\mathrm{diag}(r)\xi$ is piecewise quadratic with at most $M_B d$ breakpoints $\sigma_{i,k}=|\vartheta_i|/(k+\tfrac12)$; a quadratic on an interval is bounded by 3x its values at endpoints and midpoint (Lemma 10, p.40), so the sup reduces to at most $4M_Bd+1$ quadratic forms, each handled by Hanson-Wright plus union bound (eqs. 14-15).

Corollary 1 (p.22): with $\varepsilon_d=(2+12M_B)/\log d$, $|m-m^\infty|\le\varepsilon_d$ and any $\eta$-approximate minimiser $\hat s$ of $E$ satisfies $0\le E^\infty(\hat s)-m^\infty\le 2\varepsilon_d+\eta$. This is convergence of loss *values*, not of the argmin itself.

### Theorem 5: (H2) for random MLPs (A.4, pp.23-28)
MLP $\alpha^{(\ell)}=\sigma(d_{\ell-1}^{-1/2}\vartheta^{(\ell)}\alpha^{(\ell-1)})$, $\sigma$ Lipschitz with $\sigma(0)=0$ and **odd** (tanh ok, ReLU excluded, p.23). (H3) proportional widths $d_k=\alpha_k d$; (H4) calibration inputs iid $N(0,I_{d_0})$ with $N_c\ge C\log^8 d$. Then w.p. $\ge 1-\bar C N_c e^{-cd}$, $r_{\mathrm{eff}}(\alpha^{(\ell)}(X')\alpha^{(\ell)}(X')^\top)\ge C\log^8 d$, via $\|\cdot\|_{op}\le C(d+N_c)$ (Lemma 8) and trace $\ge a\,dN_c$ (Lemma 9), giving $r_{\mathrm{eff}}\gtrsim \tfrac12\min\{d,N_c\}$ (p.28). Only for unquantized predecessors (p.23).

### Limiting landscape (Sec 4.2 p.5; Corollary 2 p.29)
With $g(x):=\varphi(x)-x(1-\Phi(x))$:
$$E^\infty(M_B,s)=\underbrace{1-4s\sum_{j\ge0}g\big((j+\tfrac12)s\big)}_{J^\infty(s):\ \text{rounding on infinite grid}}+\underbrace{4s\sum_{j\ge0}g\big((M_B+j+\tfrac12)s\big)}_{\text{clipping, only place }B\text{ enters}}.$$
Derivation: adding one level per side changes the loss by $E^\infty(n,s)-E^\infty(n+1,s)=4s\,g((n+\tfrac12)s)$, then telescope, and $E^\infty(0,s)=1$ (p.29). For integer $m$ this is the finite sum $E^\infty(m,s)=1-4s\sum_{j=0}^{m-1}g(y_js)$, $y_j=j+\tfrac12$ (p.38).

**Proposition 1** (p.5; proof pp.29-38), for the real-$m$ extension $\bar E^\infty(m,s)$: (i) smooth; (ii) unique critical point in $s$, a nondegenerate global minimiser $s^*(m)$; (iii) $s^*$ is $C^1$, strictly decreasing, $\frac{ds^*}{dm}=-\bar E^\infty_{ms}/\bar E^\infty_{ss}<0$ and $s^*(m)>\sqrt2/(m+\tfrac12)$. Proof of (ii) rewrites $\partial_s\bar E^\infty=4s^4\int_0^\infty uP_m(u)\varphi(su)\,du$ and shows $P_m$ has a single sign change at $u_m^*\in[m+\tfrac12,\min\{m+1,\lfloor m\rfloor+\tfrac32\}]$ (p.35). (iii) uses the Fourier form $J^\infty(s)=\frac{s^2}{12}+\frac{s^2}{\pi^2}\sum_{k\ge1}\frac{(-1)^k}{k^2}e^{-2\pi^2k^2/s^2}$ (p.36), giving $J^{\infty\prime}(s)<s/6$. Extends Na & Neuhoff (2018) discrete monotonicity.

### Scale-invariant curvature (Def. 1 p.6; A.5.1 pp.38-39; A.5.2 p.39)
$$\kappa(m,s):=s^2\bar E^\infty_{ss}(m,s),\qquad \bar E^\infty(m,s^*(1+\varepsilon))-\bar E^\infty(m,s^*)=\tfrac12\kappa\varepsilon^2+o(\varepsilon^2).$$
For integer $m$:
$$\partial_sE^\infty=4\sum_{j=0}^{m-1}\big[2y_js(1-\Phi(y_js))-\varphi(y_js)\big]\ \ (\text{eq. 28}),\qquad \kappa(m,s)=4s\sum_{j=0}^{m-1}\big[2y_js(1-\Phi(y_js))-(y_js)^2\varphi(y_js)\big].$$
Why relative: for $\vartheta_\sigma=\sigma\vartheta$, $s^*_\sigma=\sigma s^*$ and $E''_\sigma=\sigma^{-2}E''_1$, but $\kappa$ is invariant (p.39-40).

**Numbers (exact):**
- $s^*(M_B)$ = 1.2240, 0.6508, 0.3534, 0.1055, 0.0309 for B = 2, 3, 4, 6, 8 ($M_B$ = 1, 3, 7, 31, 127), in units of the weight std (B.1.3, p.44).
- $\kappa(M_B,s^*(M_B))$ = 1.01, 0.456, 0.182, 0.0687, 0.00287, 0.000934 for B = 2, 3, 4, 5, 8, 9 (Fig 4, p.40). My arithmetic: per-bit ratio about 2.2 (2 to 3), 2.5 (3 to 4), 2.65 (4 to 5), about 2.9/bit (5 to 8), 3.07 (8 to 9), so "approximately exponential", steepening slightly, is only numerically observed, not proved (p.6).

## 3. Algorithms

**Analytic scale rule** (search-free; pp.6, 44): $s = s^*(M_B)\,\hat\sigma$, $\hat\sigma$ = RMS of the current *error-compensated* weights of the row/group, excluding input columns with $H_{ii}=0$.
```
E_s(m,s): t=(arange(m)+0.5)*s; return -4*sum(phi(t) - 2*t*Q(t))        # Q = 1-Phi
kappa(m,s): t=(arange(m)+0.5)*s; return 4*s*sum(2*t*Q(t) - t**2*phi(t))
s_star(m): brentq(E_s(m,.), sqrt(2)/(m+0.5), 20, xtol=1e-12)            # Algorithm 1, p.39
```
(Algorithm 1 uses Brent; p.44 says "by bisection". Minor inconsistency.)

**Proxy-static (theirs; B.1.3 pp.43-44, Algorithm 2 p.45)** - GPTQ-aware scale selection:
```
P = argsort(diag H) descending; W~ = W P^T; H~ = P H P^T + lambda*mean(diag)*I
U = upper Cholesky factor with H~^{-1} = U^T U
eta_k = linspace(eta_min, eta_max, C), snap the one closest to 0 to exactly 0
for each contiguous group g (activation order):
    V = copy(W~[:, g])                      # frozen snapshot incl. compensation from earlier groups
    for each row r:
        s0 = max_j |V_rj| / K               # min-max scale, K = 2^(B-1)-1
        s* = argmin_k  sum_{j in g} (V_rj - Q_{s0*exp(eta_k)}(V_rj))^2 / U_jj^2   # ties -> smallest |eta|
    standard GPTQ column loop on g with s*: e_j=(W~[:,j]-q_j)/U_jj; W~[:,j:] -= e_j U[j,j:]
```
Justification (p.44): fixing coordinate $q$ with residual $\epsilon_q$ and optimally compensating the free coordinates costs $\Delta L_q=\epsilon_q^2/[A^{-1}_{F_qF_q}]_{qq}=\epsilon_q^2/U_{qq}^2$. Proxy-static keeps these per-column weights but replaces sequential residuals by static rounding residuals of the snapshot, so no extra factorisation or per-candidate compensation pass.

**Scale rules compared (Table 5, p.43)**: Min-max ($s_e$); Shrink-2.4 ($p\,s_e$, $p\in\{1.00,\dots,0.21\}$, 80 candidates, $\ell_{2.4}$ error; GPTQ reference clipping search); WMSE ($s_ee^\eta$, plain squared error); Proxy-static; RTNH ($e^\top H_{gg}e$, undamped Hessian); Analytic. RTNH-cross (minimise $\|WX_{fp}-\Pi_s(W)X_q\|_F^2$) only for ResComp/Qronos at $B\le3$ (p.43).

**Local sensitivity statistic (eq. 4, p.8)**: $C_{sym}(\delta)=\frac{L(\hat s(1+\delta))+L(\hat s(1-\delta))-2L(\hat s)}{\delta^2}$ at the best searched GPTQ scale $\hat s$, $L$ = RMS-normalised Hessian-weighted loss; 32 predetermined rows per matrix, 5 models, 5 precisions, 3 calibration draws.

## 4. Experimental setup (B.1, pp.42-44)

- Models (Table 4, p.42): OPT-125M, Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct, Qwen3-8B; fp16, pinned HF revisions. All linear layers in blocks quantized (q,k,v,o, gate/up/down or fc1/fc2); embeddings and LM head stay fp16. Weight-only.
- B in {2,3,4,6,8}. Per-channel (one fp16 scale per output row) or groups g in {512,256,128,64} input columns formed after activation-order permutation. Per-channel W3 on Llama-3.1-8B = 3.003 bits/weight (p.42).
- GPTQ: sequential, block order {q,k,v} -> o -> {up,gate} -> down, calibrated on outputs of already-quantized preceding blocks ("carry"). $H=\frac{2}{N_c}\sum X_nX_n^\top$ in fp32, forward batch 4; damping $\lambda=0.01\cdot\mathrm{mean}(\mathrm{diag}H)$; activation ordering; lazy blocks of 128; dead columns zeroed. For groups, scale is picked on compensated weights at group entry (p.43).
- ResComp: GPTAQ-style paired compensation + residual correction, $\alpha_{GPTAQ}=\alpha_{ResComp}=0.25$, stability mode `org` at W2, `allw` otherwise. Qronos: re-solves full layer at first column, "reset" propagation (full-precision inputs) (p.43).
- HIP: $W\mapsto WR$, $R=\mathrm{diag}(\xi)Q$, normalised Hadamard from QuIP# code, per-matrix Rademacher signs, rotation seed 0; applied to the input dimension only; input rotated online by $R^\top$ at inference (p.43).
- Compute: single NVIDIA H100 (94 GB) or H200 (141 GB) per run (p.44). No wall-clock times or search overheads reported anywhere.

## 5. Calibration setup and calibration-sensitivity evidence

- Default: 128 random windows of 2,048 tokens from the C4 training split (p.6; p.43; p.48). Zero-shot tables: calibration seed 0 only (p.48).
- **Calibration-set size (B.2.5 p.48, Fig 9 p.49)**: 16 to 256 sequences (axis ticks 16, 32, 64, 128, 256), length fixed at 2048; Min-max / Analytic / Proxy-static on Llama-1B and OPT-125M at W2 and W3, raw and HIP. Stated finding: size affects NLL "sometimes nonmonotonically", and gaps between scale rules persist and are not consistently closed by more data. No numbers recoverable from Fig 9 (plot only; y-axis ranges roughly 8-12 NLL for W2 raw, 3.0-5.0 for W3 HIP on WikiText-2).
- Calibration seeds: local sensitivity (Figs 3, 13, 14) pools 3 calibration seeds; end-to-end perturbation study (Fig 8) and all zero-shot tables use one draw. The paper warns that differences of a few tenths of an accuracy point do not establish rankings (p.48).
- No study of calibration dataset identity (only C4) or of sequence length.
- Theory side: (H4) needs only $N_c\ge C\log^8 d$ isotropic Gaussian samples, so calibration sets asymptotically smaller than width suffice for the effective-rank condition (p.23).

## 6. Empirical numbers

### Llama-3.1-8B, W3 per-channel GPTQ (Table 1 p.7 raw; Table 2 p.7 HIP; same numbers as Table 6 p.50)
| Rule | Raw Wiki2 PPL | Raw C4 PPL | Raw mean acc | HIP Wiki2 PPL | HIP C4 PPL | HIP mean acc |
|---|---|---|---|---|---|---|
| FP16 | 7.213 | 11.388 | 75.51 | - | - | - |
| Shrink-2.4 | 14.050 | 17.177 | 63.25 | 9.095 | 14.452 | 71.84 |
| Proxy-static | 11.756 | 16.328 | 66.34 | 9.229 | 14.618 | 71.91 |
| Min-max | 41.473 | 45.506 | 47.09 | 15.396 | 22.775 | 56.94 |
| Analytic | 930,372.777 | 643,344.609 | 40.54 | 9.214 | 14.602 | 72.08 |

### W3 other models (Table 6, p.50), Wiki2 / C4 PPL / mean acc
- Llama-3.2-3B (FP16 11.048 / 16.486 / 67.65). Raw: Shrink 42.48 / 47.93 / 56.69; Proxy 21.16 / 27.55 / 59.75; Analytic 2310.17 / 1027.36 / 37.24; Min-max 120.61 / 73.61 / 43.77. HIP: Shrink 14.96 / 20.21 / 62.52; Proxy 15.01 / 20.56 / 62.79; Analytic 14.59 / 20.06 / 63.75; Min-max 30.21 / 33.48 / 48.20.
- Qwen3-8B (FP16 9.715 / 15.363 / 74.05). Raw: Shrink 37.95 / 33.39 / 53.77; Proxy 18.51 / 21.39 / 63.82; Analytic 3.13e10 / 5.99e10 / 36.43; Min-max 22.39 / 26.90 / 49.35. HIP: Shrink 10.76 / 16.78 / 70.35; Proxy 10.68 / 16.70 / 70.98; Analytic 10.87 / 16.93 / 72.36; Min-max 15.20 / 20.99 / 56.17.

### W2 ternary per-channel GPTQ (Table 7, p.51), Wiki2 / C4 PPL / mean acc
- Llama-3.1-8B raw: Shrink 158.59 / 110.10 / 42.21; Proxy 157.51 / 105.48 / 40.60; Analytic 2.18e5 / 2.37e5 / 39.40; Min-max 7.87e5 / 6.73e5 / 37.93. HIP: Shrink 39.16 / 53.99 / 48.69; Proxy 31.38 / 43.81 / 48.50; Analytic 119.45 / 75.27 / 44.68; Min-max 6.82e5 / 6.6e5 / 38.45.
- Llama-3.2-3B raw: Shrink 981.90 / 639.95 / 38.88; Proxy 442.39 / 315.76 / 39.40; Analytic 9291.88 / 3934.12 / 36.25; Min-max 2.59e5 / 2.47e5 / 38.21. HIP: Shrink 123.56 / 123.84 / 43.82; Proxy 94.12 / 95.11 / 44.10; Analytic 179.82 / 196.67 / 42.07; Min-max 3.43e5 / 2.65e5 / 37.73.
- Qwen3-8B raw: Shrink 135.89 / 85.64 / 43.51; Proxy 71.14 / 54.13 / 42.80; Analytic 2.16e11 / 3.58e11 / 36.30; Min-max 3.93e5 / 6.45e4 / 37.56. HIP: Shrink 32.46 / 36.32 / 55.22; Proxy 22.65 / 29.75 / 58.20; Analytic 46.98 / 45.13 / 52.49; Min-max 5.06e4 / 1.91e4 / 36.55.
- Proxy-static beats Shrink-2.4 on PPL in all six model x preprocessing cases at W2 but on mean accuracy in only three (p.49).

### Cross-engine, W2 + HIP (Table 8, p.55; separate campaign, 128 log-spaced candidates, $\eta\in[-1.0,0.1]$)
Wiki2 / C4 PPL / mean acc, Shrink-2.4 then Proxy-static:
- Llama-3.1-8B: GPTQ 60.17 / 60.98 / 46.10 vs 33.71 / 45.22 / 49.14; ResComp 38.59 / 43.39 / 47.77 vs 29.69 / 35.45 / 47.80; QRoNoS 61.07 / 59.03 / 51.11 vs 38.17 / 43.70 / 47.17.
- Qwen3-8B: GPTQ 34.16 / 38.39 / 55.39 vs 24.41 / 32.99 / 55.71; ResComp 105.93 / 101.35 / 43.84 vs 90.31 / 88.28 / 44.20; QRoNoS 76.01 / 57.94 / 51.61 vs 34.25 / 32.72 / 55.44.
- Raw (no HIP) cross-engine results omitted because all configurations degrade severely (p.49).

### Preprocessing vs effective rank (Table 9 p.55; Fig 10 p.52; text p.9)
Ten hardest W2 rows of Llama-3.1-8B (one per depth bin, target-local preprocessing):
| Preprocessing | Median $|\log(s_{search}/s_{an})|$ | Gap lower than HIP | Median best-loss ratio vs HIP | Loss lower than HIP |
|---|---|---|---|---|
| None | 0.445 | 0/10 | 3.46 | 0/10 |
| HIP | 0.187 | - | 1.00 | - |
| Diagonal + HIP | 0.0298 | 8/10 | 3.63 | 0/10 |
| Whitening + HIP | 0.00406 | 10/10 | 20.8 | 0/10 |

### Other figure-level statements
- Fig 1 (p.7): NLL spread across 5 rules, log axis 1e-3 to 1e1; from W6 on all rules give essentially the same NLL; group size 128 collapses the spread faster than per-channel (p.6).
- Fig 8 (p.48): 5% random-sign perturbation of WMSE scales with full sequential GPTQ rerun; W4-to-W6 reduction of mean |dNLL| is about 8-96-fold for Llama/Qwen on both corpora; OPT-125M weaker.
- Fig 15 (p.56) annotations for Llama-3.1-8B block 0 k_proj row 150 (labels partly lost in extraction; a symbol precedes each "GPTQ" value): raw W2/W3/W8 show "GPTQ=65.26 / 63.08 / 437.3" and "GPTQ = 3.72 / 0.723 / 0.0252 (h = 0.10)"; HIP shows "0.7559 / 0.02195 / 0.01019" and "0.676 / 0.104 / 0.000159 (h = 0.10)". Which quantity is which is not recoverable from the text; do not cite without checking the PDF figure.
- Fig 12 (p.54): Gaussian W3 simulation, 20 repetitions; uniform error falls with $d$ for rank $k=d$ and $\lceil\sqrt d\rceil$, not for $\lceil\log d\rceil$ or $k=8$ (supports necessity-ish of (H2), p.53).

## 7. How results differ at 2, 3 and 4 bits

- **Theory**: $\kappa$ = 1.01 (W2), 0.456 (W3), 0.182 (W4): a given relative scale error costs about 5.5x more normalised loss at W2 than W4 (my ratio from Fig 4). $s^*/\sigma$ = 1.2240, 0.6508, 0.3534.
- **W2**: everything is badly degraded. The analytic rule is clearly worse than search even after HIP (Llama-8B HIP: 119.45 vs 31.38 Wiki2 PPL; Table 7). Min-max collapses (1e4-1e5 PPL) with or without HIP. Proxy-static is best on PPL. PPL and zero-shot rankings disagree.
- **W3**: the threshold where HIP + analytic rule becomes competitive without search (9.214 vs 9.095 best on Llama-8B; best mean accuracy on all three models, Table 6b). Raw analytic still catastrophic (9.3e5). Raw Proxy-static is best everywhere (e.g. Llama-3B 21.16 vs Shrink 42.48).
- **W4**: no tables. Figures only: analytic matches best heuristic after HIP (Fig 2). Non-monotonicities: without Min-max, raw spread is nonmonotonic between W2 and W4 (Fig 7, p.47); Llama-3.1-8B is *more* sensitive to 5% perturbation at W4 than W3 on WikiText-2, and "several W4 baselines perform worse than their W3 counterparts" (p.48) - an unexplained and notable admission.
- **W6-W8**: scale rule irrelevant (Fig 1).
- Largest drop in spread with HIP is between W2 and W3 (p.47).

## 8. Cross-layer / cross-block error and propagation

- The theory is strictly single-layer, single-row, with $X$ fixed; it says nothing about propagation. Theorem 5 covers only unquantized predecessors (p.23).
- Experiments use "carry" propagation for GPTQ (inputs from the partially quantized network), while Qronos uses "reset" (full-precision inputs) and ResComp uses paired fp/quantized inputs (p.43). RTNH-cross explicitly targets the asymmetric objective $\|WX_{fp}-\Pi_s(W)X_q\|_F^2$, run for $B\le3$ only; no separate results for it are reported in the tables.
- Within-layer compensation interaction: for grouped quantization, scales are chosen on compensated weights at group entry, so earlier groups' errors shift later groups' scales; Proxy-static ignores candidate-dependent feedback inside the group (p.44).
- Fig 8 is the only genuinely end-to-end propagation experiment: each perturbed scale set triggers a fresh sequential GPTQ run recomputing downstream activations and Grams. Local reconstruction sensitivity is regular in bits, but the end-to-end response is not monotone (p.48).
- Depth: the effective-rank study bins the 32 blocks into ten depth bins (selected blocks 0, 4, 9, 10, 15, 17, 20, 24, 26, 30; Fig 10 axis), but gives no per-depth analysis.
- Rotation preserves $r_{\mathrm{eff}}(H)$ for fixed $X$, but upstream quantization can still change it by changing $X$ (p.50).
- Key mechanism claim (pp.9-10): raising effective rank (diagonal scaling, whitening) makes the analytic scale accurate but removes the low-eigenvalue directions GPTQ uses for error compensation, so the best achievable loss gets worse (x3.63, x20.8).

## 9. Hidden assumptions and implementation tricks

- Symmetric grid with $2^B-1$ levels (one code wasted) and no zero-point; W2 is ternary. Not directly comparable to asymmetric $2^B$-level baselines in other papers.
- All models are Instruct variants for Llama; fp16 loading; Hessian in fp32.
- $\hat\sigma$ is computed on compensated weights and skips dead columns; "Analytic" is therefore not purely data-free under GPTQ.
- Search windows for $\eta$ differ by experiment ($[-1,1]$ main; $[-1.0,0.1]$ with 128 log-spaced candidates in the cross-engine campaign), and the $\eta$ closest to 0 is snapped to 0 so min-max is always a candidate.
- Proof of Theorem 1 uses "$M_B\ge2$" (p.20) although $M_2=1$; a small gap for the 2-bit case.
- Theorem 1 is for RTN on iid Gaussian weights; GPTQ coincides with it only when $XX^\top$ is diagonal (p.6).
- $C_{sym}$ depends on the window $\delta$, so it is not a single local curvature (Fig 3 caption); agreement with $\kappa$ in magnitude is claimed only at $\delta=0.05$.
- NLL spread across rules conflates landscape curvature with how far apart the rules' scales are (Remark 3, p.6).

## 10. Findings buried in appendices

- Proxy-static derivation and algorithm exist only in B.1.3 (pp.44-45), though it is a headline contribution.
- HIP does *not* flatten the local landscape: median $C_{sym}$ after HIP follows the same bit dependence (Fig 13), paired HIP/no-HIP ratio axis spans 0.8-1.4 (Fig 14). The smaller spread after HIP is attributed to the rules agreeing more (p.8, p.45).
- W4 baselines sometimes worse than W3, and W4 more perturbation-sensitive than W3 on Llama-8B (p.48).
- Calibration-size effects are nonmonotonic (p.48).
- Raw cross-engine W2 results were dropped for being uniformly broken (p.49).
- Whitening moves anisotropy into the weights and changes the representable lattice (p.51).
- AI use statement: AI discussion supplied the idea for proving positivity/monotonicity in Prop. 1 (ii)-(iii) (p.11).

## 11. Contradictions / tensions the paper states

- ACIQ (Banner et al., 2018) found no benefit of Gaussian clipping thresholds for weights; here the Gaussian-optimal scale works for weights, but only after HIP and at 3+ bits (p.3, Sec 5.2).
- PiSO (Amboage et al., 2026) reports collapse at 3 bits in the data-free setting (p.3); consistent with, not contradicting, their trend that data-aware scale optimisation pays off more at low bits (p.6).
- Dettmers & Zettlemoyer (2023) cited for unavoidable degradation below 4 bits (p.2).
- Internal: better scale predictability (higher effective rank) vs worse reconstruction (Table 9). PPL vs zero-shot accuracy rankings diverge at W2 (pp.49, 55).
- Internal inconsistencies I noticed: (a) GPTQ W2 HIP Llama-3.1-8B Shrink-2.4 is 39.16/53.99 in Table 7 but 60.17/60.98 in Table 8; the text attributes cross-campaign differences to proxy search settings, which should not affect Shrink-2.4; Qwen3-8B likewise 32.46 vs 34.16. (b) B.2.2 text says ResComp/Qronos were run at W2, W4, W8, while Fig 6's axis shows W2, W3, W4, W8. (c) Fig 2 legend lists four models (no Qwen3-8B) while the text says "across the tested models". (d) Brent vs bisection for $s^*$. (e) Table 1/2 report accuracies as fractions, Table 6 as percentages (values agree).

## 12. Limitations and open questions

Stated (pp.9-10): theory only at random init, RTN only; no guarantee that (H1)/(H2) hold after training; GPTQ compensation not covered; need preprocessing that improves Gaussianity and effective rank jointly without killing compensation; goal of lower low-bit sensitivity under matched normalisation.

Mine:
- The $1/\log d$ rate with a $12M_B$ constant is vacuous at practical widths (e.g. $d=4096$, $\log d\approx8.3$, bound $(2+12)/8.3>1$ already at W2 while $E^\infty\le1$) [my arithmetic]; the theorem is qualitative.
- Exponential decay of $\kappa$ is numerical only; no asymptotic formula is proved.
- No explanation of why the analytic rule fails at W2 even with HIP; ternary quantization may be where compensation and non-Gaussian tails matter most.
- No per-layer-type or per-depth breakdown of scale sensitivity; no activation quantization; one calibration dataset.
- Does a GPTQ-aware analytic rule exist (Gaussian limit of the compensated loss $\sum\epsilon_q^2/U_{qq}^2$)?
- Connection to MSE-optimal step tables for Gaussian uniform quantizers (Max 1960) is implied; whether $s^*$ values match those classical tables for $2^B-1$ levels is not checked in the paper.
