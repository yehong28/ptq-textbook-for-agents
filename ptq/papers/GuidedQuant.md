# GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance

- **Source file:** `ptq/inbox/pdf/GuidedQuant.pdf`, read via page-marked text `ptq/inbox/text/GuidedQuant.txt`
- **Title on page 1:** "GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance" (matches filename)
- **Authors (p.1):** Jinuk Kim (1,2, dagger), Marwa El Halabi (3), Wonpyo Park (4), Clemens JS Schaefer (4), Deokjae Lee (1,2), Yeonhong Park (1), Jae W. Lee (1), Hyun Oh Song (1,2; corresponding)
- **Affiliations (p.1):** 1 Dept. of Computer Science and Engineering, Seoul National University; 2 Neural Processing Research Center; 3 Samsung AI Lab, Montreal; 4 Google. Dagger: work partly done during an internship at Google.
- **Venue/date (p.1):** Proceedings of the 42nd ICML, Vancouver, PMLR 267, 2025. arXiv:2505.07004v4 [cs.LG], 22 Sep 2025.
- **Code:** https://github.com/snu-mllab/GuidedQuant (p.1)

## Read coverage

- 27 PDF pages total. Read all: main text pp.1-10, references pp.11-13, appendices A-D pp.14-27.
- Read from extracted text only. Figures 1-4 are images: I read the captions and the surrounding prose, not the pictures. Figure 2 (p.4) is a plot whose data come from Table 3. Figures 3-4 (pp.26-27) are Fisher-matrix heatmaps; only their captions and the D.11 description were readable.
- Tables extracted as one cell per line; all numbers below were reconstructed by column order and cross-checked where a table is repeated (Table 3 vs Tables 11, 13, 14; Table 4 vs Table 18; Table 2 vs Table 7). No garbled table found, but Table 8 and Table 9 are long, so treat single cells there with a little more care.

## Core problem

Two families of PTQ surrogate objectives, each with one flaw (pp.1-2):

1. Layer-wise output reconstruction, $\|XW - X\hat W\|_F^2$ (GPTQ, QuIP, AQLM, QTIP, SpinQuant...): treats every hidden output feature as equally important to the end loss.
2. Diagonal-Fisher saliency (SqueezeLLM, Choi et al. 2017): uses end-loss gradients but drops all cross-weight interactions.

GuidedQuant weights each layer output error by the end-loss gradient with respect to that output, which is equivalent to a block-diagonal empirical Fisher with one $d_{in}\times d_{in}$ block per output channel. It is a plug-in: it only replaces the Hessian $H = X^\top X$ fed to any layer-wise solver. Second contribution: LNQ, a non-uniform scalar (per-output-channel codebook) quantizer with closed-form codebook update plus cyclic coordinate descent for assignments.

## Mathematics

Notation (Sec.2, p.3): layer $l$ weight $W^{(l)}\in\mathbb R^{d_{in}\times d_{out}}$, columns $w_j^{(l)}$ are output channels; $X^{(l)}\in\mathbb R^{n\times d_{in}}$; $Z^{(l)} = X^{(l)}W^{(l)}$.

Baseline objectives:

$$\|X^{(l)}W^{(l)} - X^{(l)}\hat W^{(l)}\|_F^2 = \sum_{i,j}\big(Z_{ij}^{(l)}-\hat Z_{ij}^{(l)}\big)^2 \quad (1)$$

$$\ell(\hat w)-\ell(w)\approx \tfrac12(\hat w-w)^\top\nabla^2\ell(w)(\hat w-w) \quad (2)$$

with $\nabla^2\ell \approx F = \frac1n\sum_i \nabla\ell_i\nabla\ell_i^\top$ (empirical Fisher; assumes converged model so gradient term vanishes). SqueezeLLM: $(\hat w-w)^\top \mathrm{diag}(F)(\hat w-w)=\sum_k F_{kk}(\hat w_k-w_k)^2$ (3), a weighted 1D k-means.

GuidedQuant objective (Sec.3.1, p.4). First-order expansion per output feature, "assuming independence of output features":

$$\ell(\hat Z_{ij})-\ell(Z_{ij})\approx \frac{\partial\ell}{\partial Z_{ij}}(\hat Z_{ij}-Z_{ij})$$

then square and sum:

$$\Big\|\frac{\partial \ell}{\partial Z^{(l)}}\odot\big(X^{(l)}W^{(l)}-X^{(l)}\hat W^{(l)}\big)\Big\|_F^2=\sum_{i=1}^n\sum_{j=1}^{d_{out}}\Big(\frac{\partial\ell}{\partial Z_{ij}^{(l)}}(Z_{ij}^{(l)}-\hat Z_{ij}^{(l)})\Big)^2 \quad (4)$$

Derivation of equivalence to block-diagonal Fisher (Remark 3.1, proof App.A p.14). Chain rule: $\partial\ell_i/\partial w_j^{(l)} = \frac{\partial \ell_i}{\partial Z_{ij}^{(l)}}(X_{i,:}^{(l)})^\top$, and $\partial\ell/\partial Z_{ij} = \partial\ell_i/\partial Z_{ij}$. So

$$(4)=\sum_j\sum_i\Big(\frac{\partial\ell_i}{\partial Z_{ij}}X_{i,:}(w_j-\hat w_j)\Big)^2=\sum_j\sum_i\Big(\big(\tfrac{\partial \ell_i}{\partial w_j}\big)^\top(w_j-\hat w_j)\Big)^2 = n\sum_j (w_j-\hat w_j)^\top F_j^{(l)}(w_j-\hat w_j)$$

with $F_j^{(l)}=\frac1n\sum_i \big(\frac{\partial\ell_i}{\partial w_j^{(l)}}\big)\big(\frac{\partial\ell_i}{\partial w_j^{(l)}}\big)^\top$. Summing over layers gives Eq.(5). With a grid separable over layers this decouples into per-layer

$$\sum_{j}(w_j-\hat w_j)^\top H_j^{(l)}(w_j-\hat w_j),\quad H_j^{(l)}=nF_j^{(l)}=X^{(l)\top}\mathrm{Diag}\Big(\frac{\partial \ell}{\partial z_j^{(l)}}\Big)^2X^{(l)} \quad (6)$$

So objective (1) is the special case $\partial\ell/\partial Z\propto I$, and (3) is the special case that drops the off-diagonals inside each block (p.4).

Averaging approximation (Sec.3.2, pp.4-5). Exact $H_j$ for all $j$ costs $\Theta(d_{in}^2 d_{out})$ memory and $\Theta(n d_{in}^2 d_{out})$ time per layer. Partition output channels into $g$ groups $J_1,\dots,J_g$ ($g\ll d_{out}$) of consecutive channels and share

$$\bar H_k^{(l)}=\frac{1}{|J_k|}\sum_{j\in J_k}H_j^{(l)}=X^{(l)\top}\mathrm{Diag}\Big(\frac1{|J_k|}\sum_{j\in J_k}\big(\tfrac{\partial\ell}{\partial z_j^{(l)}}\big)^2\Big)X^{(l)}$$

$$\sum_{k=1}^g\sum_{j\in J_k}(w_j-\hat w_j)^\top\bar H_k^{(l)}(w_j-\hat w_j) \quad (7)$$

Cost drops to $\Theta(d_{in}^2 g)$ memory, $\Theta(n d_{in}^2 g)$ time per layer. Whole method (excluding backprop): memory $O(Lg(d_{in}^2+n))$, time $O(Lg(nd_{in}^2+T_Q(d_{in},d_{out}/g)))$ (p.5). Reading of mine: with $g=1$ the objective is a per-token-importance-reweighted GPTQ Hessian, $X^\top \mathrm{Diag}(s)X$, where $s_i$ is the mean squared output gradient of token $i$.

LNQ (Sec.4, pp.5-7). Per output channel $j$, $\hat w_j = P^{(j)}c^{(j)}$, $c^{(j)}\in\mathbb R^m$, $m=2^b$, $P^{(j)}\in\{0,1\}^{d_{in}\times m}$, $P^{(j)}\mathbf 1_m=\mathbf 1$:

$$\min_{P^{(j)},c^{(j)}}\sum_j\|Xw_j-XP^{(j)}c^{(j)}\|_2^2 \quad (8)$$

Codebook step, closed form: $c^{(j)*}=(P^{(j)\top}HP^{(j)})^{-1}P^{(j)\top}Hw_j$ (9). Assignment step (10) is a box-constrained closest vector problem, NP-hard to approximate within any constant factor for $m\ge2$ (Arora et al. 1997, cited p.6); solved by cyclic CD with coordinate update

$$\hat W_{ij}\leftarrow \mathrm{Round}_j\Big(W_{ij}-\frac{H_{i,[d_{in}]\setminus i}}{H_{ii}}\big(\hat W_{[d_{in}]\setminus i,j}-W_{[d_{in}]\setminus i,j}\big)\Big) \quad (11)$$

Proposition 4.1 (p.7, proof p.14): $f_j(c_t,P_t)\ge f_j(c_{t+1},P_t)\ge f_j(c_{t+1},P_{t+1})$, sequence converges (monotone, bounded below by 0). This is convergence of the objective value only, not to a global or even characterised local optimum.

LNQ time: $O(d_{in}^3+d_{in}^2 d_{out}T(m+K))$ (p.7, derivation B.2 p.15).

## Algorithms (pseudocode)

Algorithm 1, GuidedQuant (p.5):

```
input: layer-wise quantizer Q, groups g, L linear layers
1  J_k^(l) <- consecutive block k of d_out/g output channels, all l, k
2  s_k^(l) <- (1/|J_k|) sum_{j in J_k} (dl/dz_j^(l))^2       # one backprop pass over calib set; store O(n g L)
3  for all l, k (parallelisable):
4      Hbar_k^(l) <- X^(l)T Diag(s_k^(l)) X^(l)
5      What^(l)[:, J_k] <- Q(Hbar_k^(l), W^(l)[:, J_k])
output What^(1..L)
```

Algorithm 2, LNQ (p.6):

```
input: H, W, initial assignments P^(j)   # initialised from SqueezeLLM assignments (p.7)
1  H = L L^T
2  for each output channel j (parallel):
3    for t = 1..T:
4      c <- (P^T L L^T P)^-1 P^T L L^T w_j          # lstsq on (L^T P, L^T w_j)
5      what_j <- P c
6      for k = 1..K:                                 # cyclic CD sweeps
7        for i = 1..d_in:
8-10       what_ij <- best codebook entry via Eq.(11); update P
14   c <- closed-form update once more
output What = [P^(j) c^(j)]
```

Algorithms 3-4 (pp.15-16): GPU CD with precomputation $B\leftarrow \mathrm{StrictUpper}(\mathrm{diag}(H)^{-1}H)(\hat W-W)$, then incremental updates of $B$, plus GPTQ-style lazy batch updates.

## Empirical numbers

Perplexity, Llama-2, context 4096 unless noted. Format 7B / 13B / 70B, each Wiki2, C4.

**Table 1 (p.1), headline, Llama-2-7B:** Wiki2-4K: original 5.12; SqueezeLLM 2.01b 39.58; LNQ 23.31; LNQ+GQuant 8.83; QTIP 2.00b 6.82; QTIP+GQuant 6.11. Wiki2-2K: original 5.47; SpinQuant W4A4KV4 5.95; +GQuant 5.89.

**Table 3 (p.8), weight-only scalar, no fine-tuning.** Original 5.12/6.63, 4.57/6.05, 3.12/4.97.

| Method | 7B bits, W2, C4 | 13B bits, W2, C4 | 70B bits, W2, C4 |
|---|---|---|---|
| QuIP | - | 2.00, 13.48, 16.16 | 2.01, 5.90, 8.17 |
| SqueezeLLM | 2.01, 39.58, 44.05 | 2.01, 16.24, 19.20 | 2.01, 9.17, 13.03 |
| GPTVQ 1D | 2.03, 51.87, 47.33 | 2.03, 9.53, 12.62 | 2.03, 6.03, 8.44 |
| LNQ | 2.01, 23.31, 26.71 | 2.01, 8.78, 11.80 | 2.01, 5.23, 7.31 |
| LNQ+GQ | 2.01, 8.83, 11.15 | 2.01, 7.26, 9.17 | 2.01, 5.04, 7.04 |
| GPTQ | 3.00, 8.06, 10.61 | 3.00, 5.85, 7.86 | 3.00, 4.40, 6.26 |
| QuIP | - | 3.00, 5.12, 6.79 | 3.01, 3.87, 5.67 |
| SqueezeLLM | 3.03, 5.74, 7.44 | 3.02, 4.99, 6.60 | 3.01, 3.53, 5.31 |
| GPTVQ 1D | 3.03, 6.17, 8.02 | 3.03, 5.13, 6.76 | 3.03, 3.55, 5.35 |
| LNQ | 3.03, 5.89, 7.74 | 3.02, 5.02, 6.68 | 3.01, 3.50, 5.31 |
| LNQ+GQ | 3.03, 5.57, 7.22 | 3.02, 4.91, 6.49 | 3.01, 3.47, 5.27 |
| GPTQ | 4.00, 5.49, 7.20 | 4.00, 4.78, 6.34 | 4.00, 3.35, 5.15 |
| QuIP | - | 4.00, 4.76, 6.29 | 4.00, 3.58, 5.38 |
| SqueezeLLM | 4.05, 5.23, 6.78 | 4.04, 4.67, 6.15 | 4.03, 3.20, 5.04 |
| GPTVQ 1D | 4.06, 5.27, 6.83 | 4.06, 4.67, 6.17 | 4.03, 3.20, 5.04 |
| LNQ | 4.05, 5.26, 6.82 | 4.04, 4.67, 6.17 | 4.03, 3.20, 5.04 |
| LNQ+GQ | 4.05, 5.21, 6.75 | 4.04, 4.65, 6.14 | 4.03, 3.20, 5.03 |

No GPTQ row at 2 bits; no QuIP for 7B. GPTQ and QuIP numbers are copied from the AQLM paper (p.8).

**Table 4 (p.9), weight-only vector.**

| Method | 7B | 13B | 70B |
|---|---|---|---|
| GPTVQ 2D | 2.13, 10.66, 12.81 | 2.13, 7.55, 9.82 | 2.13, 5.06, 7.09 |
| GPTVQ 4D | 2.25, 7.89, 10.25 | 2.25, 6.36, 8.43 | 2.25, 4.44, 6.28 |
| QuIP# | 2.00, 8.22, 11.01 | 2.00, 6.06, 8.07 | 2.00, 4.16, 6.01 |
| AQLM | 2.02, 6.59, 8.54 | 2.19, 5.37, 7.16 | 2.07, 3.94, 5.72 |
| QTIP | 2.00, 6.82, 8.96 | 2.00, 5.52, 7.39 | 2.00, 3.87, 5.69 |
| QTIP+GQ | 2.00, 6.11, 7.99 | 2.00, 5.33, 7.05 | 2.00, 3.80, 5.61 |
| GPTVQ 2D | 3.13, 5.63, 7.32 | 3.13, 4.87, 6.45 | 3.13, 3.38, 5.18 |
| QuIP# | 3.00, 5.60, 7.34 | 3.00, 4.90, 6.50 | 3.00, 3.41, 5.20 |
| AQLM | 3.04, 5.46, 7.08 | 3.03, 4.82, 6.37 | 3.01, 3.36, 5.17 |
| QTIP | 3.00, 5.38, 6.99 | 3.00, 4.74, 6.28 | 3.00, 3.27, 5.09 |
| QTIP+GQ | 3.00, 5.28, 6.87 | 3.00, 4.71, 6.22 | 3.00, 3.25, 5.08 |
| GPTVQ 2D | 4.13, 5.24, 6.77 | 4.13, 4.65, 6.13 | 4.13, 3.18, 5.01 |
| QuIP# | 4.00, 5.22, 6.79 | 4.00, 4.65, 6.15 | 4.00, 3.18, 5.02 |
| AQLM | 4.04, 5.21, 6.75 | 3.94, 4.65, 6.14 | 4.14, 3.19, 5.03 |
| QTIP | 4.00, 5.17, 6.71 | 4.00, 4.62, 6.10 | 4.00, 3.16, 5.00 |
| QTIP+GQ | 4.00, 5.16, 6.68 | 4.00, 4.61, 6.09 | 4.00, 3.15, 5.00 |

QTIP rows are the better of 1MAD/3INST; full per-variant numbers incl. HYB in Table 18 (p.25). HYB 2-bit 7B: QTIP 6.84/9.03, +GQ 6.19/8.06.

**Table 5 (p.9), weight-and-activation, Wiki2 ctx 2048, 7B/13B/70B.** Original 5.47/4.88/3.32. W4A4KV4: QuaRot 6.08/5.39/3.80; SpinQuant 5.95/5.24/3.71; SpinQuant+GQ 5.89/5.19/3.71. W4A4KV16: QuaRot 6.02/5.34/3.77; SpinQuant 5.90/5.22/3.68; +GQ 5.84/5.17/3.68. No gain on 70B.

**Table 16 (p.23), Llama-2-7B, lower weight bits with A4KV4:** W2A4KV4 SpinQuant 100.22, +GQ 36.05; W3A4KV4 6.61 vs 6.29.

**Table 2 (p.7) / Table 7 (p.18), throughput tok/s on RTX 4090, 7B/13B/70B.** FP16 67/OOM/OOM. 2-bit: uniform 334/200/47, non-uniform 347/203/47, vector 200/121/38, vector fused 248/153/42. 3-bit: 260/150/OOM, 264/148/OOM, 176/103/OOM, fused 209/123/OOM. 4-bit: 214/121/OOM, 209/116/OOM, 151/89/OOM, fused 176/103/OOM. Fused QTIP numbers use dummy values (p.18).

**Table 10 (p.20), Llama-3, ctx 8192, g=1.** 8B original 5.54/7.10; 70B original 2.59/5.78.
- 2.01b: SqueezeLLM 16322/1501 (8B), 38.53/38.15 (70B); LNQ 133.00/72.75, 24.22/19.71; LNQ+GQ 30.80/20.41, 10.21/11.06.
- 3-bit: SqueezeLLM 7.39/8.84, 4.12/6.44; LNQ 7.28/8.46, 4.57/6.61; LNQ+GQ 6.99/8.10, 3.90/6.27.
- 4-bit: SqueezeLLM 5.91/7.43, 2.91/5.91; LNQ 5.90/7.40, 3.05/5.94; LNQ+GQ 5.80/7.32, 2.89/5.89.

**Table 12 (p.21), zero-shot avg (8 tasks) / MMLU 5-shot, lm-eval 0.4.3, standard errors about 0.4.**
- 7B: FP 59.88/45.97. 2-bit: SqueezeLLM 41.80/24.75, GPTVQ1D 37.35/26.56, LNQ 40.30/26.76, LNQ+GQ 50.39/31.53. 3-bit: 57.55/40.59, 54.92/41.08, 56.85/42.18, 58.16/43.38. 4-bit: 59.41/44.79, 59.23/45.06, 59.14/44.51, 59.41/45.16.
- 13B: FP 62.80/54.93. 2-bit: 42.44/24.47, 46.34/29.63, 49.51/32.51, 53.98/40.15. 3-bit: 61.16/49.94, 60.38/52.06, 60.61/51.62, 61.00/52.67. 4-bit: 62.32/54.52, 62.37/54.95, 62.40/54.79, 62.17/54.39.

**Table 15 (p.23), 7B after PV-Tuning end-to-end fine-tuning.** GPTQ 2.14b 8.43/10.82 (from PV-Tuning paper); SqueezeLLM 2.01b 6.78/8.82; LNQ+GQ 2.01b 6.53/8.53; SqueezeLLM 3.03b 5.53/7.23; LNQ+GQ 3.03b 5.50/7.14. Fine-tuning: RedPajama, ctx 4096, batch 128, 128 steps (2-bit) or 32 steps (3-bit).

**Table 17 (p.24), 7B dense-and-sparse, 0.45% weights kept at 16 bit.** 2.22b: SqueezeLLM 10.64/14.10, LNQ 8.26/10.34, LNQ+GQ 8.00/10.18. 3.24b: 5.58/7.23, 5.49/7.15, 5.48/7.12. 4.27b: 5.22/6.75, 5.20/6.74, 5.20/6.73.

## Calibration setup and sensitivity

- Weight-only (Tables 3, 4, 10, 13-15, 17, 18): RedPajama, 1024 sequences x 4096 tokens (p.8, p.20).
- Weight-and-activation (Tables 5, 16): WikiText2, 128 sequences x 2048 tokens, following QuaRot/SpinQuant (p.9). Evaluation is also WikiText2, so calibration and test are the same corpus family in this setting.
- GPTVQ was originally 128 x 2048 WikiText2; reproduced here with 1024 x 4096 RedPajama (B.4, p.17).
- GPTQ/QuIP/QuIP#/AQLM/QTIP baselines are copied from other papers that used "the same or larger calibration datasets" (pp.8-9). Not a controlled comparison.
- **No calibration-sensitivity experiment anywhere**: no sweep over number of samples, sequence length, dataset, or seed. No error bars on perplexity. The only variance reported is throughput std (Table 11) and task standard errors (Table 12).
- Indirect evidence relevant to sensitivity: the gradient signal $s_k$ is a per-token quantity ($O(ngL)$ storage), so with $n$ = about 4.2M tokens it is estimated from one backward pass over the same set used for $X$. Whether the gain survives at 128 x 2048 for weight-only is untested; the W&A setting does use 128 x 2048 and gains there are small at 4 bits (0.05-0.06 ppl) but large at W2 (Table 16).

## 2 vs 3 vs 4 bits

- Gains are concentrated at 2 bits and shrink sharply with bit-width. 7B scalar Wiki2, LNQ to LNQ+GQ: 23.31 to 8.83 (2b), 5.89 to 5.57 (3b), 5.26 to 5.21 (4b) (Table 3). 70B at 4b: 3.20 to 3.20, C4 5.04 to 5.03.
- Vector (QTIP) 7B Wiki2: 6.82 to 6.11 (2b), 5.38 to 5.28 (3b), 5.17 to 5.16 (4b) (Table 4).
- Gains also shrink with model size: 70B 2-bit scalar 5.23 to 5.04.
- Scalar non-uniform at 2 bits remains far behind vector at 2 bits: LNQ+GQ 8.83 vs QTIP+GQ 6.11 on 7B. At 3-4 bits the formats are close (5.57 vs 5.28; 5.21 vs 5.16).
- Downstream (Table 12): at 4 bits all four scalar methods are within standard error on 7B; on 13B LNQ+GQ is nominally the lowest (62.17 zero-shot, 54.39 MMLU). Clear separation only at 2 bits.
- W&A: W4 gain 0.05-0.06 ppl; W3 6.61 to 6.29; W2 100.22 to 36.05 (still unusable).
- After end-to-end fine-tuning the advantage mostly disappears at 3 bits (5.53 vs 5.50) and narrows at 2 bits (6.78 vs 6.53) (Table 15). Authors' own hypothesis: surrogate inaccuracy matters less at higher bits, so fine-tuning closes the gap (p.23).
- Number of groups matters only at 2 bits (Table 13, p.22).

## Cross-layer / cross-block error interaction and propagation

- The paper explicitly ignores it: "cross-layer and cross-output channel interactions are still ignored" (p.2); the Fisher is block-diagonal with blocks per output channel per layer (p.4).
- Each layer is quantized independently; Hessians are cached once and reused across bit-widths and configurations (pp.5, 19). [INFERENCE, not stated] This implies $X^{(l)}$ and the gradients are taken from the full-precision model, so there is no sequential error propagation or compensation for upstream quantization error in the GuidedQuant/LNQ pipeline. For QTIP and SpinQuant they say they changed the original codebases minimally (B.1 p.15), and do not say whether those pipelines' own input handling is kept.
- End-loss gradients give a form of downstream awareness (how sensitive the loss is to each output), but only to first order and evaluated at the unquantized point. The first-order term is then squared, i.e. this is the Fisher/Gauss-Newton style proxy, not a model of how errors from different layers add or cancel.
- BRECQ is discussed as the block-level alternative (cross-layer within a residual block) in D.11 (p.24); not compared empirically.
- Visual evidence for within-channel structure only: Figures 3-4 (pp.26-27) show the Fisher for the first two output channels of the 7 linear layers in the first block of Llama-2-7B; prose claims strong off-diagonals and prominent $d_{in}\times d_{in}$ block structure, i.e. weaker cross-channel than within-channel interaction (p.25). Only block 0, only two channels.

## Compute cost

- Exact per-channel blocks for Llama-2-7B would need over 110 TB and more than 13,000 GPU hours on RTX 6000 Ada (D.11, p.24).
- **Table 9 (p.19), caching.** Gradient caching (one backprop): 7B 0.3 h on 1xA100; 13B 0.6 h on 2xA100; 70B 2.7 h on 6xA100. Gradient disk for GQ g=1/2/4: 7B 2/4/7 GiB; 13B 3/7/13 GiB; 70B 5/9 GiB (g=1/2). SqueezeLLM gradient disk: 13/25/129 GiB. Hessian caching on 4xR6A: 7B 0.3 h, 27 GiB (layer-wise and g=1), 0.4 h, 53 GiB (g=2), 0.8 h, 106 GiB (g=4); 13B 0.5 h/52 GiB, 0.9 h/104 GiB, 1.5 h/208 GiB; 70B 3.5 h/366 GiB, 5.8 h/731 GiB (g=2).
- **Table 8 (p.19), quantization time, 1xR6A.** LNQ 7B: 0.5/0.6/0.9 h at 2/3/4 bits (same for g=1); g=4: 0.7/0.7/0.9 h. LNQ 13B: 0.9/1.1/1.6 h; g=4 1.2/1.3/1.7 h. LNQ 70B: 2.6/3.3/5.1 h; g=2 3.7/4.7/6.8 h. QTIP 7B: 1.3/1.2/1.2 h; g=4 1.9/1.9/1.9 h. QTIP 13B: 3.0/2.7/2.7 h; g=2 2.4/2.2/2.3 h; g=4 3.0/3.0/3.0 h. QTIP 70B: 12.0/10.8/11.0 h; g=2 13.0/11.9/12.0 h.
- Claim: cost increase stays under 50% for g=2 or 4 (p.19). 70B with LNQ takes under three hours on 8 R6A (p.20).
- CD speedups on 7B 4-bit, 1xR6A: naive 3.9 h; closed-form coordinate update 2.7 h; plus precomputation 1.2 h; plus lazy batch 0.9 h (B.3, p.17).
- Inference throughput unchanged versus SqueezeLLM with the same kernel (Table 11, p.20; RTX 3090; e.g. 7B 2-bit 245.1 vs 244.4 tok/s).

## Hidden assumptions and implementation tricks

- Gradients scaled by $10^3$ when forming averaged Hessians to avoid underflow (p.5).
- Grouping is by consecutive output-channel index, not by clustering (p.5). Authors note clustering might help.
- g chosen "as large as possible within compute and memory limits": g=4 for 7B/13B, g=2 for 70B (weight-only); g=1 for weight-and-activation and for Llama-3 (B.1 p.14, D.2 p.20).
- LNQ hyperparameters: T=2, K=4 for 7B/13B; T=1, K=4 for 70B (B.2, p.15). Very few alternations.
- LNQ is initialised from SqueezeLLM assignments (p.7), so LNQ needs the SqueezeLLM gradient pass too.
- $\lambda=10^{-7}$ added to diagonal of $P^\top HP$; small constant added to $H$ for Cholesky; least squares via `torch.linalg.lstsq` on $(L^\top P, L^\top w_j)$ (p.6).
- Lazy batch size b=128 (p.17).
- One codebook per output channel; bit overhead visible as 2.01/3.03/4.05 for 7B (smaller for 70B).
- GPTVQ group/block sizes retuned to match average bits (Table 6, p.18).
- SqueezeLLM baseline is the version without mixed precision in Table 3; dense-and-sparse variant handled separately in Table 17.
- The "empirical Fisher equals Hessian" and "gradient is zero at the trained point" assumptions are inherited from OBS (p.3). The derivation of (4) additionally assumes independence of output features (p.4).
- Loss $\ell$ used for the gradients is not spelled out beyond "end loss"; presumably next-token cross-entropy on the calibration text [INFERENCE].

## Findings buried in appendices

- **Table 14 (p.22) undercuts the CD-over-GPTQ claim at 70B, 2 bits:** GPTQ assignments give 4.92/6.93, CD gives 5.04/7.04. The text says CD "consistently outperforms or matches GPTQ" and that results are "on Llama-2-7B", while the table covers all three sizes. On 13B 2-bit CD wins clearly (7.26/9.17 vs 7.96/11.65); on 7B 8.83/11.15 vs 9.65/11.83. At 3-4 bits the two are tied.
- **Table 13 (p.22):** g=1 already captures almost all of the gain: 7B 2-bit 9.00 (g=1), 8.82 (g=2), 8.83 (g=4), versus 23.31 without. 13B 2-bit Wiki2 is non-monotone: 7.32, 7.18, 7.26. At 3-4 bits g is irrelevant (differences of 0.01-0.02). So the per-channel block structure contributes little beyond a per-token loss-sensitivity reweighting of $X^\top X$.
- **LNQ alone is not uniformly better than SqueezeLLM.** Llama-2-7B 3-bit 5.89 vs 5.74, 4-bit 5.26 vs 5.23 (Table 3). Llama-3-70B 3-bit 4.57 vs 4.12, 4-bit 3.05 vs 2.91 (Table 10). The main text says LNQ "matches or surpasses SqueezeLLM" (p.3). So at 3-4 bits the diagonal-Fisher objective can beat the pure layer-wise objective even with a better layer-wise solver.
- Llama-3-8B is much more fragile at 2 bits: SqueezeLLM 16322, LNQ 133.00, LNQ+GQ 30.80 Wiki2 (Table 10).
- Table 8 oddity: QTIP+GQ g=2 on 13B is reported as faster than plain QTIP (2.4 vs 3.0 h); unexplained.
- Fused q/k/v and up/gate layers are used for throughput of scalar formats but not for QTIP in Table 2; Table 7 gives the fused QTIP numbers.
- Fair-storage comparison with WoodFisher-style blocks uses B = ceil(g d_out / d_in): B=4 for attention layers, 2 for gate/up, 11 for down (p.25).

## Internal inconsistencies noted

- Table 16 (p.23) lists Original as 5.12 while its caption says context 2048; Table 5 gives 5.47 for 7B at context 2048 (5.12 is the 4096 number).
- C.2 (p.18) refers to "Line 8 in Algorithm 1" for Q; Algorithm 1 has Q at Line 5.
- p.6 text says "provide $L^\top P^{(j)}$ and $Lw_j$ to the solver"; B.2 (p.15) and the algebra require $L^\top w_j$.
- Sec.3.1 calls (4) a first-order Taylor result, then presents it as a simplification of the second-order approximation (2) via the Fisher. Both are stated; the bridge is the empirical-Fisher substitution.

## Contradictions with other work stated by the paper

- Against layer-wise output methods (GPTQ, QuIP, AQLM, QTIP, SpinQuant): equal weighting of output features is wrong (p.2).
- Against SqueezeLLM: the diagonal Fisher approximation is "highly inaccurate" because the Fisher is strongly non-diagonal (p.3, Figs 3-4).
- Against GPTVQ 1D: its optimiser is suboptimal (gradient descent on codebook where a closed form exists; GPTQ for assignments where CD is better) (pp.3, 5).
- Agrees with CDQuant and QuantEase that CD beats GPTQ for assignments (p.7), but its own Table 14 shows the reverse on 70B at 2 bits.
- Against WoodFisher / Optimal BERT Surgeon: arbitrary B x B diagonal blocks miss the per-output-channel structure (p.25).
- Molchanov et al. 2019 already proposed criterion (4) for pruning; the claimed novelty is the averaging approximation making it feasible for LLMs (pp.4, 10).

## Limitations and open questions

- No calibration ablation of any kind; the weight-only setting uses a large set (1024 x 4096). Open: how noisy is $s_k$ at 128 x 2048, and does GuidedQuant overfit the calibration distribution more than plain $X^\top X$ (it uses labels/loss as well as activations)?
- Cross-layer and cross-channel terms dropped; no propagation of quantized activations. Open: combine with sequential or block-wise error correction; recompute gradients after quantizing earlier layers.
- Gradients evaluated once at the full-precision point; at 2 bits the perturbation is large, so the local approximation is weakest exactly where the method is credited with the biggest gains.
- g=1 nearly matches g=4, which questions how much of the block-diagonal story is doing the work versus token-level reweighting. Grouping by channel index is arbitrary.
- Only Llama-2 (7B/13B/70B) and Llama-3 (8B/70B). Perplexity on WikiText2 and C4; downstream tasks only for 7B/13B scalar.
- Baselines partly copied from other papers with different calibration budgets.
- No uniform scalar weight-only result with GuidedQuant (only via SpinQuant+GPTQ at W4/W3/W2 with A4), so no direct "GPTQ + GuidedQuant" weight-only row.
- Storage is heavy: up to 731 GiB of cached Hessians for 70B at g=2.
- Convergence result is monotone descent only.
- Advantage largely vanishes after PV-Tuning at 3 bits.
- Impact statement (p.10) notes quantization can hurt fairness; not studied.
