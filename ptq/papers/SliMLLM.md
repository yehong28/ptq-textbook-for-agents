# SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models

- **PDF**: `ptq/inbox/pdf/SliMLLM.pdf` (read via page-marked text `ptq/inbox/text/SliMLLM.txt`)
- **Title on page 1**: "SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models" - matches the filename.
- **Authors (p.1)**: Wei Huang, Haotong Qin, Yangdong Liu, Yawei Li, Qinshuo Liu, Xianglong Liu, Luca Benini, Michele Magno, Shiming Zhang, Xiaojuan Qi
- **Affiliations (p.1)**: The University of Hong Kong; ETH Zurich; Beihang University
- **Venue (p.1)**: Proceedings of the 42nd International Conference on Machine Learning (ICML), Vancouver, PMLR 267, 2025
- **arXiv (p.1 footer)**: 2405.14917v2 [cs.LG], 25 May 2025
- **Code (p.1)**: https://github.com/Aaronhuang-778/SliM-LLM

## Read coverage

- 21 of 21 pages read from the text extraction: main text pp.1-8, acknowledgments/impact/references pp.9-11, Appendices A-K pp.12-21.
- Text only. Plot content of Fig. 1, 3, 4, 5, 7, 8, 9, 10 (curves, heatmaps) is not in the extraction; only captions, axis labels and the numbers printed in the text were read. Statements about those figures below are the paper's own prose, not my reading of the plots.
- Tables extracted as one cell per line; all were reconstructable by column count. Rows with ambiguous column alignment are flagged where they occur (APTQ and LLM-MQ rows of Tables 1 and 9).

## Core problem

Uniform-precision PTQ collapses at <=3 bits. Existing fixes are either element-wise mixed precision (SpQR, PB-LLM, LLM-MQ, BiLLM), which needs bitmaps, or vector/codebook quantization (QuIP#, AQLM), which needs code indices; the paper calls both hardware-unfriendly (p.1). SliM-LLM assigns mixed bit-widths at the level of the existing quantization *group* (128 consecutive columns), so the storage format stays structured, and keeps the average at N bits by pairing every (N+1)-bit group with an (N-1)-bit group.

Two components (p.2): Salience-Determined Bit Allocation (SBA, across groups) and Salience-Weighted Quantizer Calibration (SQC, within a group). SliM-LLM = GPTQ + SBA + SQC. SliM-LLM+ = OmniQuant + SBA only (no SQC; keeps OmniQuant's learnable weight clipping) (App. B.1, p.12).

## Mathematics

Notation: $w_f \in \mathbb{R}^{n\times m}$, calibration input $x \in \mathbb{R}^{t\times m}$, target average bits $N$.

**Quantizer (Eq. 1, p.3)**

$$\hat w_q = \mathrm{clamp}\!\left(\left\lfloor \tfrac{w_f}{s}\right\rceil + z,\,0,\,2^N-1\right),\quad s=\frac{w_{\max}-w_{\min}}{2^N-1},\quad z=-\left\lfloor\tfrac{w_{\min}}{s}\right\rceil$$

**1-bit groups (Eq. 2, p.4)**: $\hat w_b=\mathrm{sign}(w_f)$, $\alpha=\tfrac1l\lVert w_f\rVert_{\ell_1}$, dequantized as $\alpha\hat w_b$. The scope of $\alpha$ (per row within a group, or per group) is not stated.

**Layer loss (Eq. 3, p.4)**

$$\mathcal L(\hat w_f)=\lVert x w_f^\top - x\hat w_f^\top\rVert^2 \approx \mathrm{tr}\big((\hat w_f-w)H(\hat w_f-w)^\top\big),\qquad H=\tfrac1P\sum_{k=1}^P x^{[k]\top}x^{[k]}$$

**Salience (Definition 3.1, p.4)**, taken from SparseGPT:

$$\delta_{i,j}=\frac{w_{i,j}^2}{[H^{-1}]_{j,j}^2}$$

**Theorem 1 (p.4; proof App. G.1, pp.15-16)**: an outlier activation channel $p$ ($x^*_{:,p}\gg x_{:,j}$) gives $H_{p,p}=\sum_i x^{*2}_{i,p}\gg H_{j,j}$, hence $\delta_{:,p}>\delta_{:,k}$. Derivation steps in the proof:

1. Dampened form (Eq. 7): $\delta_{i,j}=w_{i,j}^2 / [\mathrm{diag}((x^\top x+\lambda I)^{-1})]^2$.
2. Drop $\lambda$ ("extremely small", printed as $\lambda\le e^{-1}$) and drop off-diagonal terms, citing Wanda (Sun et al., 2023), so $(x^\top x)^{-1}\approx \mathrm{diag}(x^\top x)^{-1}$.
3. Eq. 8: $\delta_{i,j}\approx (w_{i,j}\cdot\lVert x_j\rVert_2^2)^2$.
4. Since activation outliers differ by "more than two orders of magnitude" (App. G.2, p.17) and weight magnitudes vary much less, column $p$ is salient.

This is a heuristic argument, not a theorem: step 2 assumes a diagonal Hessian, and the conclusion needs the unstated assumption that $w_{:,p}$ is not correspondingly small. The statement has index typos ("$\forall k\in[0,t]$" for a column index).

Salience *clustering* in neighbouring columns is attributed to the "token sink" phenomenon and to Nrusimha et al. (2024) (p.5; App. G.3, p.17), not derived.

**SBA objective (Eq. 4, p.5)**

$$\arg\min\; D_{\mathrm{KL}}\big(x w_f^\top \,\Vert\, x\hat w_{sba}^\top\big),\quad \hat w_{sba}=[\hat w_{0,b_0},\dots,\hat w_{k,b_k}],\quad \text{s.t. } |G_{N-1}|=|G_{N+1}|$$

with $b_i\in\{N-1,N,N+1\}$. Groups are ranked by mean salience; the $p$ least salient get $N-1$ bits, the $p$ most salient get $N+1$ bits, the rest $N$. The only free variable is the scalar $p\in[0,k/2]$, $k=m/128$, so the "double-pointer search" is a 1-D sweep ("only 16 iterations are needed in LLaMA-7B", p.5). KL is taken after applying softmax to the layer outputs (App. D, p.14).

**SQC objective (Eq. 5, p.6)**. Mask salient weights in group $i$ by the 3-sigma rule, $w<\mu-3\sigma$ or $w>\mu+3\sigma$ (about 1% of elements), giving $w_i=w_i^s\cup w_i^{us}$:

$$\arg\min_\tau\;\big\lVert w_i^s-\tau s\,(Q(w_i^s,\tau s,\tau z)-\tau z)\big\rVert_2^2+\big\lVert w_i^{us}-\tau s\,(Q(w_i^{us},\tau s,\tau z)-\tau z)\big\rVert_2^2$$

$\tau$ is searched over $2n$ points in $[1-\lambda,1+\lambda]$, $\lambda=0.1$, $n=50$ (100 candidates). Both parts share one $(\tau^*s,\tau^*z)$, so nothing extra is stored.

Reader's observation (not in the paper): as written in Eq. 5 and in Algorithm 2 (`if Ls + Lus < e`), the two terms are summed with equal weight over a disjoint partition of the group, so the objective equals the plain squared error of the whole group. No salience weight appears in the formula. As printed, SQC is a +-10% clipping-range search under ordinary L2; the "3-sigma" mask selects by weight *magnitude*, not by the Hessian salience of Definition 3.1. Whether the released code applies a weight is something to check in the repository.

## Algorithm (Algorithms 1 and 2, p.13)

```
SliM-LLM(w, x_F, beta=128, lambda, N):
  H   = (1/P) sum_k x[k] x[k]^T
  Hin = Cholesky((H + lambda I)^-1)
  G   = SBA(w, x_F, Hin, beta, N)            # bit-width per group
  for b = 0, beta, 2*beta, ...:
      w_b        = w[:, b:b+beta]
      g_b        = G[b]
      w_s, w_us  = sal_mask(w_b)             # 3-sigma mask
      w_q_b      = SQC(w_s, w_us, g_b)
      E          = (w[:, b:b+beta] - w_q_b) / Hin[b:b+beta, b:b+beta]   # GPTQ compensation
      w[:, b+beta:] -= E * Hin[b:b+beta, b+beta:]
  return w_q

SBA(w, x_F, Hin, beta, N):
  S = groupwise mean of  w^2 / diag(Hin)^2
  best = inf; p* = 0
  for p = 1 .. m/(2*beta):
      quantize p lowest-salience groups at N-1 bits, p highest at N+1, rest at N   (plain fakequant)
      e = KL(x w^T || x w_q^T)
      if e < best: best = e; p* = p
  return bit-widths for p*

SQC(w_s, w_us, g_b):
  for tau in linspace(0.9, 1.1, 100):
      Delta = tau (w_max - w_min) / (2^g_b - 1);  z = -round(tau w_min / Delta)
      e = ||w_s - fq(w_s)||^2 + ||w_us - fq(w_us)||^2
      keep (Delta, z) with smallest e
  return fakequant(w_b, g_b, Delta*, z*)      # per-row scale and zero point
```

Printed typos in Algorithm 2: SBA line 11 reads `w_q := w_l U w_l U w_h` (the N-bit part is missing); SQC line 9 uses `2^{gs}`; SBA line 19 uses `[m/2] - 2p*`. The loop starts at p=1, so p=0 (uniform precision) is only reachable through the initial `p* = 0`.

## Experimental setup (Sec. 4, p.6)

- Weight-only quantization, focus on 2 and 3 bits, group size 128, "per-channel group quantization".
- Hardware: single NVIDIA A800 for both SliM-LLM and SliM-LLM+ (AdamW, OmniQuant settings).
- **Calibration: 128 random samples from WikiText2, 2048 tokens each.**
- Models: OPT, LLaMA-1, LLaMA-2, LLaMA-3; also Gemma2-9B, Mixtral 8x7B (Table 11), LLaVA-Next-8B (Table 15).
- Metrics: perplexity on WikiText2 and C4; zero-shot PIQA, ARC-e, ARC-c, BoolQ, HellaSwag, Winogrande; MMLU and MathQA.

## Empirical numbers

### Table 1 (p.7): WikiText2 PPL, statistic quantizers

| #W | Method | 1-7B | 1-13B | 1-30B | 1-65B | 2-7B | 2-13B | 2-70B | 3-8B | 3-70B |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | - | 5.68 | 5.09 | 4.10 | 3.53 | 5.47 | 4.88 | 3.31 | 5.75 | 2.9 |
| 3 | RTN | 7.01 | 5.88 | 4.87 | 4.24 | 6.66 | 5.51 | 3.97 | 27.91 | 11.84 |
| 3 | AWQ | 6.46 | 5.51 | 4.63 | 3.99 | 6.24 | 5.32 | - | 8.22 | 4.81 |
| 3 | GPTQ | 6.55 | 5.62 | 4.80 | 4.17 | 6.29 | 5.42 | 3.85 | 8.19 | 5.22 |
| 3 | SliM-LLM | 6.40 | 5.48 | 4.61 | 3.99 | 6.24 | 5.26 | 3.67 | 7.16 | 4.08 |
| 2 | RTN | 1.9e3 | 781.20 | 68.04 | 15.08 | 4.2e3 | 122.08 | 27.27 | 1.9e3 | 4.6e5 |
| 2 | AWQ | 2.6e5 | 2.8e5 | 2.4e5 | 7.4e4 | 2.2e5 | 1.2e5 | - | 1.7e6 | 1.7e6 |
| 2 | GPTQ | 152.31 | 20.44 | 13.01 | 9.51 | 60.45 | 28.14 | 8.78 | 210.00 | 11.90 |
| 2 | QuIP | 29.74 | 12.48 | 11.57 | 7.83 | 39.73 | 13.48 | 6.64 | 84.97 | 13.03 |
| 2 | PB-LLM | 24.61 | 17.73 | 12.65 | 7.85 | 25.37 | 49.81 | NAN | 44.12 | 11.68 |
| 2 | SliM-LLM | 14.58 | 8.87 | 7.33 | 5.90 | 16.01 | 9.41 | 6.28 | 39.66 | 9.46 |

APTQ 3-bit: 6.76 (first column, LLaMA-1-7B; the row has 9 cells in the extraction, one short of a full row). LLM-MQ: 8.54 at 3-bit and 12.17 at 2-bit, sitting in the sixth model column (LLaMA-2-13B) by cell count.

### Table 2 (p.7): WikiText2 PPL, learnable quantizers

| #W | Method | 1-7B | 1-13B | 1-30B | 1-65B | 2-7B | 2-13B | 2-70B |
|---|---|---|---|---|---|---|---|---|
| 3 | OmniQuant | 6.15 | 5.44 | 4.56 | 3.94 | 6.03 | 5.28 | 3.78 |
| 3 | AffineQuant | 6.14 | 5.45 | 4.59 | - | 6.08 | 5.28 | - |
| 3 | SliM-LLM+ | 6.07 | 5.37 | 4.34 | 3.72 | 5.94 | 5.11 | 3.35 |
| 2 | OmniQuant | 9.72 | 7.93 | 7.12 | 5.95 | 11.06 | 8.26 | 6.55 |
| 2 | AffineQuant | 13.51 | 7.22 | 6.49 | - | 10.87 | 7.64 | - |
| 2 | SliM-LLM+ | 9.68 | 7.17 | 6.41 | 5.74 | 10.87 | 7.59 | 6.44 |

### Table 3 (p.8): zero-shot average accuracy, 2-bit

| Model | FP16 | GPTQ | AWQ | SliM-LLM | OmniQuant | SliM-LLM+ |
|---|---|---|---|---|---|---|
| LLaMA-7B | 64.09 | 39.65 | 32.26 | 43.84 | 49.11 | 51.02 |
| LLaMA-13B | 66.33 | 54.63 | 35.44 | 56.36 | 57.64 | 58.74 |
| LLaMA-30B | 67.44 | 57.76 | 35.07 | 59.71 | 60.22 | 60.91 |
| LLaMA-65B | 71.04 | 64.70 | (not reported) | 65.26 | 65.64 | 66.18 |

Per-task columns are in the table on p.8.

### Table 4 (p.8): SBA vs ILP (HAWQ-V2 style), 2-bit WikiText2

| | 7B | 13B | 30B | 65B |
|---|---|---|---|---|
| ILP | 17.55 | 9.51 | 9.27 | 7.46 |
| SBA | 14.58 | 8.87 | 7.33 | 5.90 |

### Table 5 (p.8): GPU deployment, group size 128 (WM = weight memory, RM = running memory)

| #W | Method | 7B WM | 7B RM | 7B PPL | 7B tok/s | 13B WM | 13B RM | 13B PPL | 13B tok/s |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | - | 12.6G | 14.4G | 5.68 | 69.2 | 24.3G | 27.1G | 5.09 | 52.5 |
| 3 | GPTQ | 3.2G | 5.1G | 6.55 | 83.4 | 5.8G | 8.7G | 5.62 | 57.6 |
| 3 | SliM-LLM | 3.2G | 5.2G | 6.40 | 79.1 | 5.8G | 8.8G | 5.48 | 48.5 |
| 2 | GPTQ | 2.2G | 4.4G | 152.31 | 83.9 | 4.0G | 7.6G | 20.44 | 92.6 |
| 2 | SliM-LLM | 2.3G | 4.4G | 14.58 | 61.2 | 4.1G | 7.8G | 8.87 | 73.7 |

Table 14 (p.20), LLaMA-2-70B: 3-bit GPTQ 28.0G / 34.9G / 3.85 / 6.5 tok/s vs SliM-LLM 28.0G / 35.2G / 3.67 / 6.2; 2-bit GPTQ 16.4G / 23.3G / 8.78 / 9.7 vs SliM-LLM "23.5G / 4.4G" / 6.28 / 8.4. The SliM-LLM 2-bit memory cells are printed as WM 23.5G, RM 4.4G, which looks like a typo in the paper.

### Appendix tables

- **Table 6 (p.15)**, SBA objective at 2-bit: MSE 32.50 / 27.58 / 15.14 / 13.28 / 21.94 / 16.86 vs KL 30.71 / 13.26 / 11.27 / 10.12 / 14.58 / 16.01 for OPT-1.3B / 2.7B / 6.7B / 13B / LLaMA-7B / LLaMA2-7B.
- **Table 7 (p.15)**, group size:

| Bits | #g | OPT-6.7B | LLaMA-7B | LLaMA-2-7B | LLaMA-3-8B |
|---|---|---|---|---|---|
| 3 | 512 | 11.65 | 6.96 | 6.69 | 8.87 |
| 3 | 256 | 11.33 | 6.92 | 6.94 | 8.14 |
| 3 | 128 | 11.27 | 6.40 | 6.24 | 7.62 |
| 2 | 128 | 14.41 | 14.58 | 16.01 | 39.66 |
| 2 | 64 | 13.95 | 13.41 | 15.02 | 29.84 |
| 2 | 32 | 12.47 | 11.91 | 11.95 | 16.93 |

- **Table 8 (p.19)**, OPT WikiText2. 3-bit SliM-LLM 15.91 / 13.26 / 11.27 / 10.26 / 9.70 / 9.48 vs GPTQ 16.47 / 13.69 / 11.65 / 10.35 / 9.73 / 10.96 (1.3B..66B; FP16 14.63 / 12.47 / 10.86 / 10.12 / 9.56 / 9.34). 2-bit SliM-LLM 30.71 / 24.08 / 14.41 / 13.68 / 11.34 / 10.94 vs GPTQ 1.1e2 / 61.59 / 20.18 / 21.36 / 12.71 / 82.10, QuIP 41.64 / 28.98 / 18.57 / 16.02 / 11.48 / 10.76, AWQ 47.97 / 28.50 / 16.20 / 14.32 / 12.31 / 14.54. 2-bit OmniQuant 23.95 / 18.13 / 14.43 / 12.94 / 11.39 / 30.84 vs SliM-LLM+ 24.57 / 17.98 / 14.22 / 12.16 / 11.27 / 14.98.
- **Table 9 (p.19)**, C4, statistic quantizers. 3-bit SliM-LLM 6.14 / 6.05 / 6.33 / 5.94 / 7.74 / 5.26 / 5.09 / 13.10 / 8.64; GPTQ 7.85 / 7.10 / 6.47 / 6.00 / 7.89 / 7.00 / 5.85 / 13.67 / 10.52; AWQ 7.92 / 7.07 / 6.37 / 5.94 / 7.84 / 6.94 / - / 11.62 / 8.03; FP16 7.08 / 6.61 / 5.98 / 5.62 / 6.97 / 6.46 / 5.52 / 9.22 / 6.85. 2-bit SliM-LLM 32.91 / 13.85 / 11.27 / 10.95 / 16.00 / 9.41 / 7.01 / 1.1e2 / 15.92; GPTQ 34.63 / 15.29 / 11.93 / 11.99 / 33.70 / 20.97 / NAN / 4.1e4 / 21.82; QuIP 33.74 / 21.94 / 10.95 / 13.99 / 31.94 / 16.16 / 8.17 / 1.3e2 / 22.24; PB-LLM 49.73 / 26.93 / 17.93 / 11.85 / 29.84 / 19.82 / 8.95 / 79.21 / 33.91. See the anomalies section: several 3-bit SliM-LLM cells are below FP16.
- **Table 10 (p.19)**, C4, learnable. 3-bit SliM-LLM+ 7.75 / 6.91 / 6.36 / 5.96 / 7.71 / 6.90 / 5.85 vs OmniQuant 7.75 / 7.05 / 6.37 / 5.93 / 7.75 / 6.98 / 5.85. 2-bit SliM-LLM+ 14.99 / 10.22 / 9.33 / 7.52 / 18.18 / 10.24 / 8.40 vs OmniQuant 12.97 / 10.36 / 9.36 / 8.00 / 15.02 / 11.05 / 8.52.
- **Table 11 (p.19)**, 2-bit WikiText2: Gemma2-9B GPTQ 186.77, AWQ 217.83, SliM-LLM 26.30; Mixtral 8x7B GPTQ 16.38, AWQ 3.2e5, SliM-LLM 7.44.
- **Table 12 (p.20)**, 4-bit: see next section.
- **Table 13 (p.20)**, 2-bit MMLU / MathQA: LLaMA-7B GPTQ 23.32 / 21.11, AWQ 22.95 / 22.21, SliM-LLM 25.10 / 23.74; LLaMA-13B 23.85 / 21.68, 26.89 / 21.98, 27.05 / 23.17; LLaMA2-7B 23.44 / 21.07, 24.51 / 19.06, 25.81 / 22.55; LLaMA2-13B 25.53 / 20.87, 26.89 / 19.53, 27.34 / 23.48.
- **Table 15 (p.20)**, LLaVA-Next-8B (AI2D / ChartQA / DocVQA / MMBench): 3-bit GPTQ 66.2 / 65.1 / 75.6 / 67.4, AWQ 67.7 / 65.4 / 74.4 / 68.0, SliM-LLM 68.2 / 67.5 / 74.8 / 68.9; 2-bit GPTQ and AWQ "N" on all four, SliM-LLM 57.2 / 49.3 / 60.6 / 60.9.
- **App. E, Fig. 8 (pp.14, 16)**: mean absolute weight error on channel 794 of OPT-1.3B is 0.0055 with the vanilla quantizer and 0.0039 with SQC. One channel, one model.
- **Fig. 5 (p.7)**: ablations on OPT only, plots without printed numbers. Prose: random and head-tail allocation are "ineffective and even result in performance degradation"; SBA and SQC each help.

## 2 vs 3 vs 4 bits

- **4-bit (Table 12, p.20)**: essentially no separation. LLaMA-7B: AWQ 5.81, GPTQ 5.85, SliM-LLM 5.83, OmniQuant 5.77, SliM-LLM+ 5.75 (FP16 5.68). LLaMA-13B 5.30 / 5.20 / 5.16; LLaMA2-7B 5.62 / 5.61 / 5.59 (OmniQuant 5.58, SliM-LLM+ 5.57); LLaMA2-13B 4.97 / 4.98 / 4.95; LLaMA3-8B 6.63 / 6.50 / 6.42. Gains over GPTQ are 0.02 to 0.08 PPL, and AWQ beats SliM-LLM on LLaMA-7B. The text nonetheless claims "smallest quantization errors" (p.17).
- **3-bit (Table 1)**: modest gains on LLaMA-1/2 (6.55 -> 6.40 on 1-7B; ties AWQ at 6.24 on 2-7B and at 3.99 on 1-65B), larger on LLaMA-3 (8.19 -> 7.16 on 3-8B; 5.22 -> 4.08 on 3-70B).
- **2-bit (Table 1)**: large gains over GPTQ (152.31 -> 14.58 on 1-7B, stated as 90%; 210.00 -> 39.66 on 3-8B, stated as 81%); 41% to 51% lower than PB-LLM and QuIP (p.7). LLaMA-3-8B remains poor at 39.66 against FP16 5.75.
- The benefit of mixed {N-1, N, N+1} allocation grows as N falls. At N=2 the low groups are 1-bit (binarized, Eq. 2), which is a different quantizer and lacks hardware support (Sec. 4.3, p.8).
- Group size interacts with bit-width (Table 7): at 2-bit, shrinking groups from 128 to 32 takes LLaMA-3-8B from 39.66 to 16.93; at 3-bit, growing to 512 costs about 0.5 PPL on LLaMA-7B.
- With a gradient-based base (Table 2), the 2-bit margin over OmniQuant is small on 7B models (9.72 -> 9.68; 11.06 -> 10.87) and larger at 3-bit on big models (3.78 -> 3.35 on 2-70B).

## Calibration setup and sensitivity

- 128 samples x 2048 tokens from WikiText2 (p.6). Headline perplexity is on WikiText2, so calibration and test are the same distribution; C4 is the only out-of-distribution perplexity check (Tables 9, 10).
- **No calibration-sensitivity experiment anywhere**: no variation of sample count, sequence length, calibration dataset or seed, and no variance reported.
- Indirect evidence that it matters: with WikiText2 calibration, SliM-LLM+ at 2-bit is *worse* than OmniQuant on C4 for LLaMA-1-7B (14.99 vs 12.97) and LLaMA-2-7B (18.18 vs 15.02) (Table 10) while slightly better on WikiText2 (Table 2). The paper does not comment on this.
- Calibration data enters three places: $H$ for GPTQ compensation, the salience ranking, and the KL objective of SBA. The bit allocation is therefore calibration-dependent, and its stability across calibration sets is untested.
- Baseline numbers appear to be under the same setting, but the paper does not say which were re-run and which copied.

## Cross-layer / cross-block error

- Nothing. The objective is strictly per-layer (Eq. 3, Eq. 4 on $xw^\top$); bit allocation is searched independently for each linear layer with the same average N for every layer and every block.
- No analysis of error accumulation through depth, and no statement on whether layer inputs come from the quantized or full-precision prefix (presumably inherited from GPTQ).
- Sec. 3.2.2 (p.5) says SBA uses "the KL divergence of block outputs" while Eq. 4 and Algorithm 2 use the single layer's output. Unresolved in the text.
- Related-work claim (p.3): block-wise or layer-wise mixed precision (APTQ style) "at 2-bit fail to maintain performance"; no experiment backs it here beyond the ILP comparison in Table 4, which is also group-wise.
- Within a layer, error is propagated across groups by GPTQ's compensation; SBA's search uses plain `fakequant` without compensation (Algorithm 2), so allocation is chosen under RTN-style error and then executed with GPTQ.
- SliM-LLM+ inherits OmniQuant's block-wise reconstruction; no detail on how SBA's per-layer allocation is combined with block-wise training.

## Compute cost

- Single A800 GPU; no quantization wall-clock times or GPU-hours are reported for any model.
- SBA adds up to $m/(2\beta)$ full fake-quantize-plus-forward-plus-KL evaluations per linear layer (16 for a 4096-wide layer); SQC adds 100 candidate evaluations per group.
- Inference (Table 5): SliM-LLM is slower than uniform GPTQ in every cell: 79.1 vs 83.4 and 61.2 vs 83.9 tok/s on 7B; 48.5 vs 57.6 and 73.7 vs 92.6 on 13B. 3-bit SliM-LLM on 13B (48.5) is slower than FP16 (52.5). Memory is 0 to 0.2G higher.

## Hidden assumptions and implementation details

- Groups are 128 *consecutive* columns in original order; the method depends on salient columns being spatially adjacent. No permutation is used.
- Each row within a group has its own scale and zero point (`Delta* in R^{n x 1}`, Algorithm 2), stored in floating point (App. B.2, p.12). This side information is not counted in the quoted "2-bit"/"3-bit". Reader's arithmetic: a 16-bit scale per 128 weights alone is 0.125 bit/weight, more at group sizes 64 and 32, so the Table 7 gains at small groups come with higher true bit-rate.
- Bit-width map: 2 bits per group packed into integers (App. B.2). Starting offsets are computed cumulatively.
- Deployment is a modified AutoGPTQ CUDA kernel, described as experimental; 1-bit groups need extra storage and compute (p.8).
- Salience uses $\mathrm{diag}(\mathrm{Cholesky}((H+\lambda I)^{-1}))$ in Algorithm 1/2 rather than $[H^{-1}]_{jj}$ of Definition 3.1.
- $\lambda$ denotes both the Hessian dampening and the SQC search half-width (0.1).
- SBA allows only N-1/N/N+1 and a symmetric count; ILP has a wider choice but loses (Table 4). The ILP baseline's cost model and sensitivity metric are not specified.

## Appendix-only findings

- KL vs MSE for allocation (Table 6): on LLaMA-7B 14.58 vs 21.94, but on LLaMA2-7B only 16.01 vs 16.86.
- Multiple low-error allocations exist per layer; the search curve is not sharply peaked (App. C, p.14, describing Fig. 7).
- Salience structure is column-wise from activations and row-wise from weights; the column effect dominates (App. G.2, p.17).
- SliM-LLM+ drops SQC entirely (App. B.1).
- 2-bit GPTQ and AWQ produce no usable output on LLaVA-Next-8B (Table 15).
- Limitations (App. A, p.12): deployment tools do not support mixed precision well; 1/2/3-bit GPU inference support is limited.

## Anomalies and internal inconsistencies (verified against the extracted text)

1. **Table 9 (C4), 3-bit SliM-LLM below FP16**: 6.14 vs 7.08 (1-7B), 6.05 vs 6.61 (1-13B), 5.26 vs 6.46 (2-13B), 5.09 vs 5.52 (2-70B). The 2-13B cell 5.26 equals the WikiText2 value in Table 1. The 2-bit cells 16.00 (2-7B) and 9.41 (2-13B) also coincide with the WikiText2 values 16.01 and 9.41. APTQ 6.24 is also below FP16. Treat Table 9's SliM-LLM row as unreliable.
2. **Table 6**: KL entries for OPT-2.7B (13.26) and OPT-6.7B (11.27) equal the *3-bit* SliM-LLM values in Table 8 (2-bit there: 24.08 and 14.41); OPT-13B 10.12 equals the FP16 value. Only the LLaMA columns match Table 1.
3. **Table 7 vs Table 1**: LLaMA-3-8B 3-bit at group 128 is 7.62 in Table 7 and 7.16 in Table 1.
4. **Table 13**: AWQ 2-bit rows for LLaMA-13B and LLaMA2-13B are identical in five columns (24.17 / 31.07 / 28.61 / 25.14 / 26.89). All 2-bit MMLU values are 23 to 27%, i.e. near four-way chance, and AWQ (PPL above 1e5 in Table 1) scores above GPTQ.
5. **Table 14**: SliM-LLM 2-bit memory printed as WM 23.5G / RM 4.4G.
6. **Speed claim**: abstract says "maintains GPU inference speed" and App. B.2 says no additional overhead; Table 5 shows 5% to 27% fewer tokens/s than GPTQ.
7. **SliM-LLM+ not uniformly ahead**: loses to OmniQuant on OPT-1.3B 2-bit (24.57 vs 23.95, Table 8), on C4 2-bit 1-7B and 2-7B (Table 10), on C4 3-bit 1-65B (5.96 vs 5.93); ties AffineQuant on 2-7B 2-bit (10.87). SliM-LLM loses to QuIP on OPT-66B 2-bit (10.94 vs 10.76) and to AWQ on LLaMA-3-8B C4 3-bit (13.10 vs 11.62) and 3-70B (8.64 vs 8.03).
8. Text on p.7 cites "Tab. 1" for SliM-LLM+ (should be Table 2). Sec. 4.3 says LLaMA-2-7B is in Table 5; it is not. Fig. 4 is captioned "10th MHA output layer" but titled "layer-15-Out". App. C says layers 2, 10, 15 while Fig. 7's caption says 5, 10, 15.
9. Abstract figures: "nearly 6x" memory (Table 5: 12.6G -> 2.3G); "48%" lower PPL than gradient-free SOTA; SliM-LLM+ "further reduces perplexity by 35.1%". The body quotes 41% to 51%.

## Contradictions with other work stated by the paper

- Claims prior work (GPTQ) "largely overlooked" the structured, channel-clustered distribution of salient weights (p.1).
- Claims element-wise mixed precision and codebook methods are hardware-unfriendly, and that SliM-LLM beats PB-LLM, APTQ and LLM-MQ while being deployable (p.2).
- Claims KL on outputs is a better allocation criterion than the MSE proxy of Eq. 3 (p.5, Table 6), and that its 1-D search beats HAWQ-V2's ILP at fixed integer averages (Table 4).
- No direct comparison with QuIP#, AQLM or DB-LLM in the tables, though they are classified in Fig. 1(c).

## Limitations and open questions

- No calibration ablation; calibration and headline evaluation share WikiText2.
- No runtime numbers for quantization; no seeds or variance.
- True bits per weight including per-row scales, zero points and 1-bit scaling factors are never reported.
- SQC as printed is unweighted; its isolated contribution is shown only as an OPT plot (Fig. 5b) and one channel (Fig. 8).
- Same average N in every layer; cross-layer allocation and depth-wise error interaction are untouched.
- Does the allocation $p^*$ vary by layer type or depth? Fig. 7 shows curves but no table of chosen ratios.
- Would a column permutation (grouping by salience instead of position) beat contiguous groups? Not tested.
- 2-bit results on LLaMA-3-8B (39.66) and Gemma2-9B (26.30) are still far from usable.
- Several appendix tables contain values that conflict with the main tables (see anomalies 1 to 5), so appendix numbers should be re-checked against the code before citing.
