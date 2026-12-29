# LLM-FP4: 4-Bit Floating-Point Quantized Transformers

- **Title on page 1:** "LLM-FP4: 4-Bit Floating-Point Quantized Transformers" (matches filename `LLM-FP4.pdf`).
- **Authors:** Shih-yang Liu*1, Zechun Liu*2, Xijie Huang1, Pingcheng Dong1, Kwang-Ting Cheng1 (* equal contribution).
- **Affiliations:** 1 Hong Kong University of Science and Technology; 2 Meta Reality Labs.
- **arXiv id / date as printed:** arXiv:2310.16836v1 [cs.CL], 25 Oct 2023 (p.1 margin stamp).
- **Venue:** not printed in the PDF. [FROM MEMORY] EMNLP 2023 main conference.
- **Code:** https://github.com/nbasyl/LLM-FP4 (p.1).

## Read coverage

Source read: `ptq/inbox/text/LLM-FP4.txt` (page-marked text extraction), all 14 PDF pages, in full: main text pp.1-9, Limitations and references pp.10-11, Appendices A-F pp.12-13, appendix figures pp.13-14.

Not read / not recoverable from text extraction:
- Figures are images; only captions and scattered label text were extracted. Fig. 1 (p.3), Fig. 2 (p.5), Fig. 3 (p.6), Fig. 4-5 (p.13), Fig. 6-7 (p.14) were read by caption only. No numeric values could be taken from Fig. 2, 4, 5, 6 (activation magnitude plots and quantization-error plots).
- Equations were extracted with broken super/subscripts; the LaTeX below is my reconstruction from the garbled text plus surrounding prose. Where the reconstruction is uncertain I say so.
- Tables 1-6 extracted cleanly as one value per line; all numbers below were re-aligned to column headers by position and cross-checked against the row averages and the prose.

## Core problem

W+A PTQ of transformers below 8 bits. Integer PTQ collapses at 4-bit activations. The paper argues that floating-point (FP) formats with few bits fit long-tail/bell-shaped tensors better, but FP quantization is sensitive to (a) the exponent/mantissa split and (b) the clipping range, and (c) per-tensor activation quantization is destroyed by high inter-channel / low intra-channel activation variance (Fig. 2 p.5; Appendix C, Fig. 5-6 pp.13-14). Two contributions:

1. **FPQ baseline**: layer-wise search over FP format and clipping value (Sec. 4.1, Alg. 1 p.5).
2. **Pre-shifted exponent bias**: per-channel activation scaling restricted to integer powers of two, folded into the weights' exponent bias, so inference is unchanged (Sec. 4.2, Fig. 3 p.6).

"FPQ" = FPQ baseline + pre-shifted exponent bias. "LLM-FP4" is the paper/repo name.

## Mathematics

### FP number and format (Sec. 3.1, Eq. 1, p.2)

$$X_{FP} = (-1)^s\, 2^{p-b}\left(1 + \frac{d_1}{2} + \frac{d_2}{2^2} + \dots + \frac{d_m}{2^m}\right)$$

$s\in\{0,1\}$ sign, $d_i\in\{0,1\}$ mantissa bits, $m$ mantissa bits, $p\in[0, 2^e-1]$ integer exponent, $e$ exponent bits, $b$ integer exponent bias. Format with $j$ exponent bits and $k$ mantissa bits is written EjMk. Bit count = 1 + e + m (so FP4 = E3M0, E2M1, E1M2; this identity is implied by the format lists, not stated as a formula).

### Integer baseline (Eq. 2, p.3)

$$X_{INT} = \alpha\left\lfloor \mathrm{Clip}\left(\frac{X_R}{\alpha}, Q_{min}, Q_{max}\right)\right\rceil$$

### FP quantization, step 1: scale and clip (Eq. 3-7, p.3)

$$X'_R = \mathrm{Clip}(X_R, Q_{min}, Q_{max}), \qquad Q_{max} = -Q_{min} = (2-2^{-m})\,2^{2^e-b-1}$$

(Eq. 4; follows from Eq. 1 with $p = 2^e-1$ and all mantissa bits set.)

The integer bias $b$ and a real scale $\alpha$ both only move the range, so they are merged:

$$\tilde Q_{max} = \alpha Q_{max} = \alpha\,2^{-b}(2-2^{-m})2^{2^e-0-1} = 2^{-\tilde b}(2-2^{-m})2^{2^e-1}$$

with $\tilde\alpha = 2^{-\tilde b} = 2^{-b}\alpha$, $\tilde b\in\mathbb{R}$ a relaxed real-valued tensor-wise exponent bias (Eq. 6). Solving for $\tilde b$:

$$\tilde b = 2^e - \log_2 \tilde Q_{max} + \log_2(2-2^{-m}) - 1 \quad\text{(Eq. 7)}$$

So the single searchable real parameter per tensor per format is $\tilde b$ (equivalently the clipping max).

### Step 2: compare and quantize (Eq. 8-9, p.3)

$$X_{FP} = \tilde\alpha\, v \left\lfloor \frac{X''_R}{\tilde\alpha\, v}\right\rceil$$

$$v = \begin{cases} 2^{\lfloor \log_2|X''_R| + \tilde b\rfloor - m} & \text{if } \lfloor \log_2|X''_R| + \tilde b\rfloor \ge 1\\ 2^{1-m} & \text{otherwise}\end{cases}$$

$v$ is the step size of the binade $[2^p, 2^{p+1})$ that $X''_R/\tilde\alpha = X''_R 2^{\tilde b}$ falls in. The "otherwise" branch is the lowest (subnormal-like) binade. Illustrated for FP5 (E2M2) in Fig. 1 (p.3).

### Matrix multiplication (Eq. 10, p.3)

Per-tensor activation, per-(output-)channel weight:

$$O^{i,k}_{out} = X^{i,:}_{FP} W^{:,k}_{FP} = \tilde\alpha_X\,\tilde\alpha^k_W\; \tilde X^{i,:}_{FP}\,\tilde W^{:,k}_{FP}$$

Scales must be constant along the summation index to be pulled out; this is why per-(input-)channel activation scales are not directly usable. Admissible granularities are drawn in Fig. 7 (p.14, Appendix D): per-tensor or per-token for X, per-tensor or per-channel for W.

### Objective (Eq. 11-12, p.4)

$$\min \mathbb{E}[L(X_R+\delta X) - L(X_R)] \;\Rightarrow\; \min (\hat O - O)^2$$

Layer-output MSE proxy, justified only by citation (Choukroun et al. 2019; Wu et al. 2020) as "assumes a positive correlation". Used for LLaMA.

### Hessian-based metric for BERT and ViT (Appendix A, Eq. 20-24, p.12)

Taylor expansion with $\bar g\approx 0$ (converged model):

$$\mathbb{E}[\Delta L] \approx \tfrac12\,\delta X^T \bar H(X)\,\delta X,\qquad \bar H(X) = J_O(X)^T \bar H(O) J_O(X)$$

$$\delta X^T\bar H(X)\delta X = (J_O\delta X)^T\bar H(O)(J_O\delta X) \approx (\hat O - O)^T \bar H(O)(\hat O-O)$$

(first-order: $\hat O - O \approx J_O(X)\delta X$, valid for small $\delta X$). $\bar H(O)$ replaced by diagonal Fisher:

$$\mathbb{E}\left[(\hat O-O)^T \mathrm{diag}\left(\left(\tfrac{\partial L}{\partial O_1}\right)^2,\dots,\left(\tfrac{\partial L}{\partial O_n}\right)^2\right)(\hat O - O)\right] \quad\text{(Eq. 24)}$$

This needs task-loss gradients, so it is used only for the fine-tuned BERT and ViT models (Sec. 5.1 p.6); LLaMA uses plain Eq. 12.

### Pre-shifted exponent bias (Sec. 4.2, Eq. 13-19, pp.5-6)

After absorbing the bias into $\tilde\alpha$, the bias slot inside the FP number is free (always 0):

$$X_{FP} = 2^{-\tilde b}(-1)^s 2^{p-0}\left(1+\tfrac{d_1}{2}+\dots+\tfrac{d_m}{2^m}\right)\quad\text{(Eq. 13)}$$

Reuse that slot as a per-channel integer vector $b^{ori}\in\mathbb{Z}^c$. Per-channel real bias from per-channel max (Eq. 14):

$$\tilde b_j = 2^e - \log_2\left(\max|X^{:,j}_R|\right) + \log_2(2-2^{-m}) - 1$$

Split into tensor-wise real part plus channel-wise integer part (Eq. 15):

$$\tilde b = \tilde\rho + b^{ori} = \tilde\rho + \mathrm{clip}\left(\lfloor \tilde b - \tilde\rho\rceil,\, 0,\, 2^e-1\right),\quad \tilde\rho\in\mathbb{R}^1,\ b^{ori}\in\mathbb{Z}^c$$

So for an entry in channel $j$ (Eq. 16):

$$X_{FP} = 2^{-\tilde b_j}(-1)^s 2^{p}(1+\dots) = 2^{-\tilde\rho}(-1)^s 2^{p-b^{ori}_j}(1+\dots)$$

Reparameterization: move $2^{-b^{ori}_j}$ from activation channel $j$ to weight row $j$:

$$X_{FP} = 2^{-\tilde\rho}(-1)^s 2^{p-0}(1+\dots)\ \text{(Eq. 17)},\qquad W_{FP} = 2^{-\tilde b_W}(-1)^s 2^{p-b^{ori}_j}(1+\dots)\ \text{(Eq. 18)}$$

$$O^{i,k}_{out} = \tilde\alpha_X\,\tilde\alpha^k_W\,\tilde X^{i,:}_{FP}\left(\beta\odot\tilde W^{:,k}_{FP}\right),\qquad \beta = 2^{-b^{ori}}\quad\text{(Eq. 19)}$$

$\beta\odot\tilde W$ is precomputed once and "stored in low-bit FP format" (p.6). Net effect: per-input-channel power-of-two activation scaling with dynamic range limited to $2^{2^e-1}$ (e.g. factor 8 for E2M1, 128 for E3M0), at zero inference cost. Search: initialise $\tilde\rho_X = \min_j \tilde b_j$, fix $\tilde b_X$ from Eq. 14, search $\tilde\rho_X\in[\gamma_1\tilde\rho^{init}_X, \gamma_2\tilde\rho^{init}_X]$ (p.6). Applies to all fully-connected layers.

Reader's remark (not in the paper): this is SmoothQuant-style X/W channel equalisation with (i) scales restricted to integer powers of two within the exponent range and (ii) the weight-side cost expressed as an exponent shift, i.e. the weight stored in the same bit budget must absorb the shift within its own exponent field. The paper does not quantify how often the shifted weight exponent saturates or how the weight format interacts with $b^{ori}$; Eq. 18 writes the weight with the bias slot occupied but does not discuss overflow of $p-b^{ori}_j$.

## Algorithm (Alg. 1, p.5, plus Sec. 4.1 p.4 and Sec. 4.2 p.6)

```
Input: calibration set, FP model M, bit-width q,
       format space R (all EjMk with 1+j+k=q, j>=1; e.g. FP4: {E3M0, E2M1, E1M2}),
       rounds n = 3, gamma1 = 0.01, gamma2 = 1.2, k = 100 grid points
# Phase 1: one full-precision forward pass
for each matmul layer l (O_l = X_l Y_l; Y is a weight or another activation):
    store raw FP output O_l (and raw FP input X_l)        # "parallel" calibration
# Phase 2: per layer, independently
for each layer l:
    for each candidate format r_i for X and for Y:
        b_init = Eq.7 with Q_max = max|X_R| (resp. max|Y_R|)
        grid_i = linspace(gamma1*b_init, gamma2*b_init, k)
    repeat n times:                                       # coordinate descent
        for each r_i in R_X: b_X^i = argmin over grid of ||O_hat - O||^2   (Eq.12)
        r_X = argmin over formats of Eq.12
        for each r_i in R_Y: b_Y^i = argmin over grid of Eq.12
        r_Y = argmin over formats of Eq.12
# FPQ (pre-shifted exponent bias), fully-connected layers only:
    b_j     = Eq.14 from per-channel max of X (fixed)
    rho     = searched in [gamma1*rho_init, gamma2*rho_init], rho_init = min_j b_j
    b_ori_j = clip(round(b_j - rho), 0, 2^e - 1)
    W      <- 2^{-b_ori} (row-wise) * W, then FP-quantize W (precomputed)
```

Notes: the format with exponent bits = 0 is excluded; the text says the 1-exponent-bit format "already degenerates to INT quantization" (p.4). The loop is printed as "for 0 to n" with n = 3. For BERT/ViT replace Eq. 12 by Eq. 24. The search grid is on $\tilde b$ (log domain), not on the clipping value itself.

## Calibration setup

| Model | Calibration data | #samples | Length | Source |
|---|---|---|---|---|
| LLaMA-7B / 13B | C4, random segments, "following the setting of GPTQ" | 32 | 2048 tokens | Sec. 5.2.1 pp.6-7; Table 1 "# Calib" column p.7 |
| BERT-base (GLUE, textattack checkpoints) | random samples from each task's training set | 128 | not stated | Sec. 5.2.2 p.8 |
| ViT / DeiT | not stated in the PDF | not stated | - | Sec. 5.2.3 pp.8-9 |

Baselines in Table 1 use different budgets: SmoothQuant 512, GPTQ 128, LLM-QAT is QAT, MinMax 32. Table 2: MREM-S/P, BRECQ, QDrop use 4096.

### Calibration-sensitivity evidence (Table 4, p.9; BERT only, FPQ)

| E/W/A | #Calib | MNLI-m | QQP | CoLA |
|---|---|---|---|---|
| 4/4/4 | 32 | 81.5 | 89.4 | 44.4 |
| 4/4/4 | 64 | 81.8 | 89.4 | 47.9 |
| 4/4/4 | 128 | 82.3 | 89.2 | 52.6 |
| 4/4/4 | 256 | 81.9 | 89.0 | 52.9 |
| 6/6/6 | 32 | 84.8 | 90.8 | 55.0 |
| 6/6/6 | 64 | 84.7 | 90.9 | 58.2 |
| 6/6/6 | 128 | 84.5 | 90.8 | 57.3 |
| 6/6/6 | 256 | 84.6 | 90.8 | 57.6 |

Reading: MNLI/QQP are flat (within about 0.8 points); CoLA at 4/4/4 moves 44.4 to 52.9 (8.5 points) from 32 to 256 samples and saturates at 128. At 6/6/6 the CoLA spread is 3.2 points and non-monotonic. The paper's wording is that FPQ "remains robust" with 32 samples (p.9); the CoLA 4-bit row is the counter-evidence inside the same table. Sensitivity to calibration size grows as bits drop.

Gaps: no calibration-size ablation for LLaMA (only 32 x 2048 is ever used), no calibration-dataset (domain) ablation, no seed variance, no sequence-length ablation.

### Search-range sensitivity (Table 5, p.9; BERT, FPQ)

| E/W/A | (gamma1, gamma2) | MNLI-m | QQP | CoLA |
|---|---|---|---|---|
| 4/4/4 | 0.01, 1.2 | 82.3 | 89.2 | 52.6 |
| 4/4/4 | 0.1, 1.2 | 82.2 | 89.1 | 53.6 |
| 4/4/4 | 0.5, 1.5 | 82.3 | 88.4 | 52.8 |
| 6/6/6 | 0.01, 1.2 | 84.5 | 90.8 | 57.3 |
| 6/6/6 | 0.1, 1.2 | 84.7 | 90.8 | 57.5 |
| 6/6/6 | 0.5, 1.5 | 84.7 | 90.8 | 57.8 |

## Empirical numbers

### Table 1 (p.7): LLaMA zero-shot common-sense reasoning, accuracy. Columns: BoolQ / PIQA / HellaSwag / WinoGrande / ARC-e / ARC-c / Avg. E/W/A = embedding/weight/activation bits.

**LLaMA-7B**

| Method | E/W/A | #Calib | BoolQ | PIQA | HellaS | WinoG | ARC-e | ARC-c | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Full precision | 16/16/16 | - | 75.1 | 78.7 | 56.9 | 69.9 | 75.3 | 41.9 | 66.3 |
| MinMax INT | 8/8/8 | 32 | 64.3 | 66.8 | 40.5 | 57.4 | 59.0 | 29.6 | 52.9 |
| MinMax FP (E4M3) | 8/8/8 | 32 | 74.9 | 78.6 | 56.8 | 69.5 | 75.5 | 41.6 | 66.1 |
| SmoothQuant | 16/8/8 | 512 | 74.0 | 77.5 | 55.0 | 69.6 | 74.4 | 37.4 | 64.6 |
| FPQ baseline | 8/8/8 | 32 | 75.8 | 78.3 | 55.9 | 69.5 | 75.6 | 41.3 | 66.1 |
| FPQ | 8/8/8 | 32 | 75.6 | 78.2 | 56.6 | 70.2 | 74.6 | 40.7 | 66.0 |
| MinMax INT | 4/4/16 | 32 | 64.1 | 76.1 | 51.6 | 66.3 | 72.4 | 40.0 | 61.7 |
| MinMax FP (E2M1) | 4/4/16 | 32 | 73.0 | 77.9 | 55.2 | 69.1 | 73.6 | 40.9 | 64.9 |
| GPTQ | 4/4/16 | 128 | 73.3 | 77.9 | 54.9 | 67.9 | 72.7 | 37.4 | 64.0 |
| FPQ baseline | 4/4/16 | 32 | 74.8 | 77.9 | 55.6 | 69.5 | 75.2 | 41.0 | 65.7 |
| FPQ | 4/4/16 | 32 | 74.2 | 77.8 | 55.8 | 69.9 | 74.9 | 40.4 | 65.5 |
| MinMax INT | 4/4/8 | 32 | 50.4 | 56.5 | 27.9 | 46.5 | 36.1 | 21.2 | 39.7 |
| MinMax FP (E2M1/E4M3) | 4/4/8 | 32 | 73.0 | 77.5 | 55.0 | 69.3 | 73.6 | 40.9 | 64.9 |
| FPQ baseline | 4/4/8 | 32 | 75.0 | 77.6 | 55.9 | 69.9 | 74.3 | 39.4 | 65.3 |
| FPQ | 4/4/8 | 32 | 75.0 | 77.7 | 55.5 | 69.8 | 74.5 | 39.9 | 65.4 |
| MinMax INT | 4/4/4 | 32 | 54.1 | 51.7 | 25.6 | 49.8 | 24.7 | 22.9 | 38.1 |
| MinMax FP (E2M1) | 4/4/4 | 32 | 47.3 | 53.1 | 25.7 | 50.7 | 25.1 | 22.4 | 37.4 |
| SmoothQuant | 16/4/4 | 512 | 54.1 | 62.8 | 41.5 | 52.6 | 50.6 | 32.9 | 49.1 |
| LLM-QAT | 16/4/4 | (QAT) | 63.5 | 64.3 | 55.6 | 52.9 | 50.3 | 30.2 | 52.8 |
| FPQ baseline | 4/4/4 | 32 | 57.4 | 56.6 | 30.2 | 51.1 | 37.7 | 23.2 | 42.7 |
| FPQ | 4/4/4 | 32 | 64.2 | 73.5 | 47.8 | 63.7 | 65.9 | 33.6 | 58.1 |

**LLaMA-13B**

| Method | E/W/A | #Calib | BoolQ | PIQA | HellaS | WinoG | ARC-e | ARC-c | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Full precision | 16/16/16 | - | 77.9 | 79.2 | 59.9 | 72.6 | 77.4 | 46.4 | 68.9 |
| MinMax INT | 8/8/8 | 32 | 60.6 | 69.6 | 46.0 | 61.5 | 63.3 | 32.8 | 55.6 |
| MinMax FP (E4M3) | 8/8/8 | 32 | 78.0 | 79.1 | 60.0 | 72.3 | 77.2 | 47.1 | 68.9 |
| SmoothQuant | 16/8/8 | 512 | 76.5 | 78.0 | 58.0 | 72.1 | 76.3 | 45.5 | 68.2 |
| FPQ baseline | 8/8/8 | 32 | 78.0 | 79.1 | 59.9 | 72.3 | 77.2 | 47.1 | 68.9 |
| FPQ | 8/8/8 | 32 | 78.1 | 78.5 | 59.1 | 72.4 | 76.4 | 46.1 | 68.4 |
| MinMax INT | 4/4/8 | 32 | 52.1 | 65.0 | 36.4 | 53.9 | 52.3 | 29.0 | 48.1 |
| MinMax FP (E2M1/E4M3) | 4/4/8 | 32 | 78.0 | 78.9 | 58.0 | 71.6 | 76.0 | 44.8 | 67.9 |
| FPQ baseline | 4/4/8 | 32 | 76.2 | 78.2 | 57.9 | 71.9 | 75.1 | 43.9 | 67.2 |
| FPQ | 4/4/8 | 32 | 76.4 | 78.5 | 58.2 | 72.1 | 75.2 | 44.7 | 67.5 |
| MinMax INT | 4/4/4 | 32 | 54.5 | 52.7 | 25.5 | 51.1 | 25.3 | 22.1 | 38.5 |
| MinMax FP (E2M1) | 4/4/4 | 32 | 45.8 | 51.7 | 25.5 | 49.5 | 25.0 | 22.8 | 36.7 |
| SmoothQuant | 16/4/4 | 512 | 57.6 | 61.3 | 56.0 | 52.6 | 49.9 | 25.1 | 50.4 |
| FPQ baseline | 4/4/4 | 32 | 54.3 | 57.7 | 35.7 | 52.2 | 41.1 | 25.7 | 44.5 |
| FPQ | 4/4/4 | 32 | 71.9 | 74.8 | 53.3 | 66.7 | 71.7 | 39.9 | 63.1 |

Headline: LLaMA-13B 4/4/4 avg 63.1, 5.8 below FP 68.9, 12.7 above SmoothQuant 50.4 (abstract p.1, Table 1 p.7). No 4/4/16 block and no GPTQ/LLM-QAT rows for 13B.

Things the table shows that the prose plays down:
- 13B at 4/4/8: naive MinMax FP (67.9) beats FPQ baseline (67.2) and FPQ (67.5). 13B at 8/8/8: MinMax FP = FPQ baseline = 68.9 > FPQ 68.4. So the search and the pre-shift are neutral-to-slightly-negative whenever activations are at 8 bits.
- 7B W4A16: FPQ baseline 65.7 >= FPQ 65.5; the pre-shifted bias gives nothing for weight-only quantization (expected: it targets activations).
- All the gain of the pre-shifted bias is at A4: 7B 42.7 to 58.1 (+15.4), 13B 44.5 to 63.1 (+18.6).
- No perplexity (WikiText2/PTB/C4) is reported anywhere; only zero-shot multiple-choice accuracy. Limitations (p.10) concede generative tasks are untested.

### Table 2 (p.8): BERT-base on GLUE dev. Columns: MNLI-m / QQP / QNLI / SST-2 / CoLA / STS-B / MRPC / RTE / Avg.

| Method | E/W/A | #Calib | MNLI-m | QQP | QNLI | SST-2 | CoLA | STS-B | MRPC | RTE | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Full precision | 32-32-32 | - | 84.9 | 91.4 | 92.1 | 93.2 | 59.7 | 90.1 | 86.3 | 72.2 | 83.7 |
| MinMax INT | 8/8/8 | 128 | 77.0 | 89.9 | 88.9 | 92.9 | 51.8 | 88.2 | 83.8 | 71.5 | 80.5 |
| MinMax FP (E2M5) | 8/8/8 | 128 | 78.9 | 90.8 | 88.6 | 92.9 | 52.7 | 88.4 | 84.3 | 69.0 | 80.7 |
| MinMax FP (E3M4) | 8/8/8 | 128 | 84.5 | 90.9 | 91.5 | 93.2 | 58.3 | 89.3 | 87.7 | 71.8 | 83.4 |
| MinMax FP (E4M3) | 8/8/8 | 128 | 84.7 | 90.9 | 91.7 | 93.0 | 58.6 | 89.3 | 86.5 | 72.2 | 83.4 |
| MinMax FP (E5M2) | 8/8/8 | 128 | 84.1 | 90.9 | 91.4 | 93.6 | 58.1 | 89.2 | 87.5 | 71.8 | 83.3 |
| FPQ baseline | 8/8/8 | 128 | 84.6 | 90.9 | 91.7 | 93.1 | 58.6 | 89.3 | 88.0 | 72.2 | 83.5 |
| FPQ | 8/8/8 | 128 | 84.6 | 91.0 | 91.6 | 93.3 | 58.8 | 89.3 | 88.0 | 72.2 | 83.6 |
| MinMax INT | 6/6/6 | 128 | 31.9 | 62.0 | 52.8 | 58.8 | 0.0 | 12.7 | 32.1 | 52.7 | 37.9 |
| MinMax FP (E2M3) | 6/6/6 | 128 | 43.5 | 85.4 | 79.4 | 90.5 | 45.2 | 86.0 | 66.9 | 59.9 | 69.6 |
| MinMax FP (E3M2) | 6/6/6 | 128 | 83.9 | 90.8 | 90.8 | 92.2 | 58.2 | 88.6 | 87.0 | 72.2 | 83.0 |
| MinMax FP (E4M1) | 6/6/6 | 128 | 84.4 | 90.2 | 90.1 | 92.2 | 58.2 | 89.2 | 85.3 | 69.7 | 82.4 |
| FPQ baseline | 6/6/6 | 128 | 84.6 | 90.9 | 91.2 | 93.2 | 58.8 | 88.7 | 87.5 | 70.8 | 83.2 |
| FPQ | 6/6/6 | 128 | 84.5 | 90.8 | 91.6 | 93.1 | 57.3 | 89.3 | 88.7 | 71.8 | 83.2 |
| MinMax INT | 4/4/8 | 128 | 33.1 | 63.8 | 60.1 | 49.3 | 0.0 | 44.0 | 50.2 | 49.1 | 43.7 |
| MinMax FP (E2M1) | 4/4/8 | 128 | 60.6 | 70.9 | 77.4 | 79.9 | 5.5 | 78.6 | 46.8 | 56.6 | 59.5 |
| MREM-S | 4/4/8 | 4096 | 83.5 | 90.2 | 91.2 | 91.4 | 55.1 | 89.1 | 84.8 | 71.8 | 82.1 |
| MREM-P | 4/4/8 | 4096 | 83.4 | 90.2 | 91.0 | 91.5 | 54.7 | 89.1 | 86.3 | 71.1 | 82.2 |
| FPQ baseline | 4/4/8 | 128 | 84.4 | 90.6 | 91.4 | 92.9 | 58.6 | 83.7 | 88.2 | 73.3 | 82.9 |
| FPQ | 4/4/8 | 128 | 84.5 | 90.6 | 91.1 | 92.7 | 58.8 | 89.3 | 88.7 | 73.3 | 83.6 |
| MinMax INT | 4/4/4 | 128 | 31.8 | 39.7 | 50.5 | 49.1 | 0.0 | 6.7 | 31.6 | 54.5 | 32.9 |
| MinMax FP (E2M1) | 4/4/4 | 128 | 33.6 | 54.0 | 50.6 | 50.8 | 0.0 | 0.0 | 31.6 | 52.0 | 34.1 |
| BRECQ | 8/4/4 | 4096 | 31.9 | 62.3 | 50.7 | 50.9 | 0.9 | 6.4 | 31.7 | 52.3 | 35.8 |
| QDrop | 8/4/4 | 4096 | 71.4 | 79.0 | 76.8 | 88.1 | 40.9 | 81.9 | 79.2 | 60.7 | 72.3 |
| FPQ baseline | 4/4/4 | 128 | 38.9 | 68.3 | 55.3 | 83.6 | 10.6 | 0.0 | 43.8 | 55.2 | 44.5 |
| FPQ | 4/4/4 | 128 | 82.3 | 89.2 | 86.6 | 91.5 | 52.6 | 85.5 | 83.8 | 69.0 | 80.1 |

Format sensitivity is visible here: at 6 bits E2M3 = 69.6 vs E3M2 = 83.0 (13.4 points from the exponent/mantissa split alone); at 8 bits E2M5 = 80.7 vs others about 83.4.

### Table 3 (p.9): ImageNet top-1, W/A. Columns DeiT-S / DeiT-B / ViT-S.

| W/A | Method | DeiT-S | DeiT-B | ViT-S |
|---|---|---|---|---|
| FP | - | 79.9 | 81.8 | 81.4 |
| 6/6 | PTQ4ViT | 76.3 | 80.3 | 78.6 |
| 6/6 | APQ-ViT | 77.8 | 80.4 | 79.2 |
| 6/6 | MinMax FP (E3M2) | 79.3 | 81.7 | 80.7 |
| 6/6 | FPQ baseline | 79.43 | 81.7 | 80.9 |
| 6/6 | FPQ | 79.5 | 81.8 | 81.1 |
| 4/4 | PTQ4ViT | 34.1 | 64.4 | 42.6 |
| 4/4 | APQ-ViT | 43.6 | 67.5 | 48.0 |
| 4/4 | MinMax FP (E2M1) | 0.4 | 0.1 | 0.1 |
| 4/4 | FPQ baseline | 6.57 | 0.71 | 0.3 |
| 4/4 | FPQ | 75.0 | 79.4 | 73.2 |

### Table 6 (p.9): synthesized area, TSMC 40nm, 0.5 GHz, Cadence Genus, Verilog MAC

| Format | Adder (um^2) | Multiplier (um^2) | MAC (um^2) |
|---|---|---|---|
| INT4 | 93 | 182 | 410 |
| INT6 | 132 | 340 | 529 |
| E2M1 | 111 | 92 | 443 |
| E3M2 | 223 | 138 | 498 |
| E2M1 * E1M2 | 105 | 107 | 432 |

FP4 MAC is 8% larger than INT4 (443 vs 410); FP6 MAC is smaller than INT6 (498 vs 529). Area only; no power, latency, or accumulator-width discussion.

### Appendix E number (p.12)

Gradient-learned format and max (Kuzmin et al. 2022 style) on DeiT-S, 8-bit: 74.38% ImageNet vs FPQ 79.88% (FP is 79.9). Cause given: gradient w.r.t. exponent bits changes exponentially whenever $e$ changes.

## 2 / 3 / 4-bit behaviour

- **No 2-bit or 3-bit results exist in this paper.** The lowest setting is 4-bit (FP4). Tested bit-widths: 8, 6 (BERT, ViT only), 4, plus mixed W4A8 and W4A16.
- Structural reason it does not go lower (reader's inference from Sec. 3.1 and Alg. 1, not stated): an FP format needs 1 sign bit and at least 1 exponent bit to differ from INT, so FP3 would have only E2M0 and E1M1 and FP2 only E1M0; the format search space collapses.
- At 4 bits the picture is split by what is quantized:
  - W4 with A16 or A8: nearly lossless for LLaMA (7B W4A16 65.5-65.7 vs 66.3; W4A8 65.3-65.4; 13B W4A8 67.2-67.9 vs 68.9). Even naive MinMax FP E2M1 gets 64.9 at 7B W4A16, above GPTQ INT4's 64.0 as reported in Table 1.
  - A4: everything without per-channel activation handling collapses to near chance (7B MinMax FP 37.4, FPQ baseline 42.7; ViT 0.1-6.57). Pre-shifted bias restores 58.1 (7B) / 63.1 (13B) / 80.1 (BERT) / 73.2-79.4 (ViT).
  - Residual gap at W4A4 is still large on LLMs: 8.2 points (7B), 5.8 points (13B). Larger model degrades less.
- 6 bits (BERT, ViT): search and pre-shift add little over the best single MinMax FP format (BERT 83.2 vs E3M2 83.0; DeiT-S 79.5 vs 79.3).
- 8 bits: paper itself recommends plain MinMax FP, no search (p.8).

## Cross-layer / cross-block error interaction and propagation

This paper is explicitly on the "ignore it" side, and says so (Appendix F, pp.12-13):

- **Layer-wise reconstruction, not block-wise.** Acknowledges that BRECQ/MREM/Q-HyViT enlarge the reconstruction unit "to prevent the propagation of reconstruction errors among the layers", then reports that enlarging the granularity "does not improve the accuracy of FPQ baseline or sometimes even lead to worse results". No numbers, no table.
- **Parallel, not sequential, calibration.** Each layer is calibrated on raw full-precision inputs and matched to raw full-precision outputs, independently of all other layers (Alg. 1 lines 3-5; Sec. 4.1 p.4; App. F p.13). States that parallel "yields better results than its sequential counterparts". Again no numbers.
- Consequence: no quantized-input statistics are ever seen during calibration; accumulated upstream error is not compensated. The per-channel max in Eq. 14 is also taken on full-precision activations.
- The Hessian/Fisher metric (App. A) is the only cross-layer signal (it weights each layer's output error by downstream loss sensitivity), and it is used only for BERT/ViT, with a diagonal-independence assumption on $O$.
- No per-layer error curves, no error-accumulation-with-depth plot, no layer-sensitivity analysis. Fig. 4 (p.13) shows per-module quantization error for BERT layers 1, 5 and last under INT8/E2M5/E3M4/E4M3/E5M2, used only to argue the optimal format is module-dependent (values not extractable).

For a cross-layer-error chapter: this is a data point that for a search-only (no weight update) method with roughly two scalar degrees of freedom per tensor plus a format choice, sequential/block calibration did not help. Plausible reading (mine): with so few free parameters there is little capacity to compensate upstream error and sequential input adds calibration noise/overfitting with 32 samples. The claim is unquantified in the paper.

## Compute cost

- Search-time cost is **not reported**: no GPU hours, no wall-clock, no memory. Only qualitative: all layers searched in parallel from one FP forward pass; grid k = 100 points, per format (up to q-1 formats), for X and Y, 3 rounds. Rough count (mine): about 100 x 3 formats x 2 tensors x 3 rounds = 1800 layer-output evaluations per layer at FP4, no backprop for LLaMA.
- BERT/ViT need one backward pass for Fisher diagonals (App. A).
- Inference overhead of pre-shifted bias: claimed negligible; shift is baked into weights (Fig. 3 p.6). Hardware area in Table 6.
- Storing raw FP outputs of every layer for 32 x 2048 tokens is implied (Alg. 1 line 4); memory footprint not discussed.

## Hidden assumptions and implementation tricks

1. Layer-output MSE is assumed positively correlated with task loss (p.4), by citation only.
2. Only **fully-connected layers** of LLaMA are quantized (weights and their input activations), "for a fair comparison" with SmoothQuant and LLM-QAT (Sec. 5.1 p.6). Activation-activation matmuls in attention are quantized only for BERT/ViT. So LLaMA "4/4/4" is not a fully quantized graph.
3. Embedding bit-width differs between methods in the same block: FPQ 4/4/4 vs SmoothQuant and LLM-QAT 16/4/4, BRECQ/QDrop 8/4/4 (Tables 1-2). Favors baselines, noted as "less bit-width".
4. Calibration budgets differ per method (32 vs 128 vs 512 vs 4096 vs QAT).
5. Mixed formats: X and W in the same layer can have different formats (e.g. E2M1 x E1M2), and each layer may pick its own. Hardware must support mixed-format FP MAC (Table 6 last row). The actual per-layer formats chosen are never reported.
6. The W4A8 FP row uses E2M1 weights with E4M3 activations ("E2M1/E4M3").
7. $\tilde b$ is real-valued: the tensor scale is not a power of two, so the format is "FP with a real-valued scale", not a standard IEEE-style FP4 with integer bias. Only the per-channel part is integer.
8. Per-channel pre-shift dynamic range is capped at $2^{2^e-1}$ and depends on the activation's chosen exponent width $e$; with E1M2 the per-channel shift can only be 0 or 1. The interaction between format choice and usable shift range is not analysed.
9. Search range is multiplicative on $\tilde b$ in log domain ($[0.01, 1.2]\times\tilde b^{init}$), which is not scale-invariant: its meaning depends on the sign and magnitude of $\tilde b^{init}$. Not discussed.
10. Per-channel max (Eq. 14) rather than a percentile or MSE-optimal per-channel clip; outlier tokens within a channel set the channel shift.
11. Weight is per-channel (output) quantized; activation per-tensor; per-token rejected as not worth the overhead (App. D p.12, no numbers).
12. BERT checkpoints: `textattack/bert-base-uncased-{TASK}` (footnote 2, p.8). Evaluation via EleutherAI lm-evaluation-harness (footnote 1, p.7).
13. Eq. 9's "otherwise" branch gives a subnormal-style lowest binade with step $2^{1-m}$; there is no explicit zero/denormal encoding discussion.

## Findings buried in appendices

- App. A (p.12): BERT/ViT results use a Fisher-weighted objective, LLaMA results use plain MSE. The two halves of the paper do not use the same method.
- App. B (p.12, Fig. 4 p.13): optimal FP format differs by module and depth in BERT; motivates per-layer format search.
- App. D (p.12): per-token activation quantization gives "minimal" gains; rejected.
- App. E (p.12): gradient-based format learning underperforms even MinMax in PTQ (74.38 vs 79.88 on DeiT-S 8-bit); exponent-bit gradients are unstable.
- App. F (pp.12-13): block reconstruction does not help or hurts; parallel calibration beats sequential. Both unquantified.

## Contradictions with other work stated by the paper

- Against Kuzmin et al. 2022 (FP8 quantization): learning format and max by gradient overfits in PTQ and is worse than naive MinMax (Sec. 4.1 p.4, App. E p.12).
- Against BRECQ (Li et al. 2021), MREM (Bai et al. 2022), Q-HyViT (Lee et al. 2023): larger reconstruction granularity does not help FP PTQ (App. F p.13).
- Against the sequential-calibration convention (EasyQuant, AdaRound, BRECQ): parallel calibration from FP inputs is better (App. F p.13).
- Against SmoothQuant/LLM.int8 framing: the inter-channel variance pattern is claimed to be inherent to transformer architectures across LLM, BERT, ViT, not task-specific (p.2).
- Against integer SOTA: naive MinMax FP8 beats SmoothQuant INT8 on LLaMA (66.1 vs 64.6 on 7B; 68.9 vs 68.2 on 13B; Table 1 p.7, prose p.7).
- Claims GPTQ at W4A16 is beaten by 1.5 points on LLaMA-7B (65.5 vs 64.0), with 32 vs 128 calibration samples.

## Internal inconsistencies noticed

- p.7 prose says MinMax FP and FPQ baseline lose "28.9% and 23.8%" on LLaMA-7B 4/4/4; Table 1 gives 66.3 - 37.4 = 28.9 and 66.3 - 42.7 = 23.6.
- BERT gain over QDrop: "7.8 points" in the contributions (p.2) vs "7.9%" in Sec. 5.2.2 (p.8); Table 2 gives 80.1 - 72.3 = 7.8.
- DeiT-S gain over APQ-ViT: "31.4 points" (p.2) vs "31.5%" (p.8); Table 3 gives 75.0 - 43.6 = 31.4.
- "Reducing the gap by about 70%" (p.2): from Table 1, (68.9-50.4) = 18.5 to 5.8 is a 68.6% reduction.
- Abstract and Sec. 4.1 call the baseline SOTA at 8 and 6 bits; Table 1 shows it tied with or below MinMax FP at 8/8/8 and 4/4/8 on 13B.
- p.5 says "the floating-point quantization formula in Eq. 13 becomes:" immediately before Eq. 13 (self-reference; presumably Eq. 1).
- Table 3 mixes precision (79.43, 6.57, 0.71 vs one decimal elsewhere).
- Alg. 1 input line says search space "R_X = {E3M0, E2M1, E1M2} for FP4" while the text says the 0-exponent format is excluded "as the ... exponent bit equal to 1 already degenerates to INT" (consistent, but E3M0 with zero mantissa bits is a pure power-of-two/log quantizer and is included).
- Accuracy differences are written as "%" where they are absolute points.

## Limitations and open questions

Stated (p.10): finite-length public datasets only; long sequences/streaming unverified; other modalities (audio) untested; generative tasks untested.

Not stated but apparent:
- No perplexity or generation metrics for LLaMA; only six multiple-choice tasks. W4A4 "usable" is supported only by zero-shot accuracy.
- No sub-4-bit results; nothing at 2 or 3 bits.
- No calibration ablation on LLaMA (size, dataset, sequence length, seed); the only ablation is BERT, where CoLA at 4-bit swings 8.5 points with calibration size.
- No ablation separating format search from max-value search, nor the number of rounds n, nor k.
- No report of which formats are selected per layer/tensor, nor the distribution of $b^{ori}$ or how often it clips at 0 or $2^e-1$.
- No analysis of how pre-shifting weight rows by $2^{-b^{ori}_j}$ changes weight quantization error (weights are quantized after the shift; each output-channel column now mixes rows with different shifts under one per-channel scale).
- Cross-layer claims in App. F have no numbers.
- No comparison against per-channel activation equalisation done in the integer domain with the same budget (SmoothQuant is run at 512 samples, 16-bit embeddings, and presumably its own default alpha; setup not described).
- GPTQ baseline provenance not stated (re-run or copied; which eval harness version).
- Only LLaMA-1 7B/13B; no larger models, no OPT/Llama-2.
- Hardware: area only at 40nm for a single MAC; no end-to-end accelerator, no existing hardware supports FP4 or mixed-format FP4. [FROM MEMORY] FP8 (E4M3/E5M2) is the format supported on H100-class hardware, as the paper's own reference to Micikevicius et al. 2022 suggests.
