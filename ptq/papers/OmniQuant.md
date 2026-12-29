# OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models

- **PDF**: `ptq/inbox/pdf/OmniQuant.pdf` (title on p.1 matches the filename)
- **Authors (p.1)**: Wenqi Shao†, Mengzhao Chen†, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, Ping Luo* († equal contribution, * corresponding)
- **Affiliations (p.1)**: OpenGVLab, Shanghai AI Laboratory; The University of Hong Kong; The Chinese University of Hong Kong
- **Venue / id (p.1)**: "Published as a conference paper at ICLR 2024"; arXiv:2308.13137v3 [cs.LG], 18 Mar 2024
- **Code (p.1)**: https://github.com/OpenGVLab/OmniQuant

## Read coverage

- 25 pages total, all read from pypdf text extraction: main text pp.1-9, acknowledgments/references pp.10-13, appendix A1-A8 pp.13-25.
- Not readable from text extraction: the plotted content of Figures 1(b,c), 3, 4 (only bar labels came through), A1-A6. For these I report only captions and what the body text says about them. All tables extracted legibly; row labels for multi-row cells (e.g. Table A4, A23, A24) were flattened onto one line but values are unambiguous.

## Core problem

PTQ methods for LLMs (GPTQ, AWQ, SmoothQuant, OS+) rely on hand-crafted or grid-searched quantization parameters (migration strength, scaling, clipping) and collapse at very low bits (W2A16, W4A4). QAT (LLM-QAT) works but needs 100k samples and hundreds of GPU hours (p.2). Question posed (p.2): can QAT-level accuracy be reached with PTQ-level data and time? Answer proposed: freeze the FP weights, learn only a small set of quantization parameters (clipping strengths and equivalent-transformation factors) by SGD on a block-wise reconstruction loss.

## Mathematics

### Block-wise objective (Eq. 1, p.5)

$$\arg\min_{\Theta_1,\Theta_2}\ \big\| \mathcal F(W,X) - \mathcal F\big(Q_w(W;\Theta_1,\Theta_2),\,Q_a(X,\Theta_2)\big)\big\|$$

$\mathcal F$ is one transformer block, $\Theta_1$ = LWC parameters, $\Theta_2$ = LET parameters. Blocks are processed sequentially. Algorithm 1 (p.13) makes the norm a squared L2 (`loss = ||x_fp - x'_q||^2`).

### Learnable Weight Clipping, LWC (Eq. 2, p.5)

$$W_q=\mathrm{clamp}\Big(\Big\lfloor \tfrac{W}{h}\Big\rceil+z,\ 0,\ 2^N-1\Big),\qquad h=\frac{\gamma\max(W)-\beta\min(W)}{2^N-1},\qquad z=-\Big\lfloor\frac{\beta\min(W)}{h}\Big\rceil$$

- $\gamma,\beta\in[0,1]$ are learnable clipping *strengths* on the upper/lower bound, instantiated through a sigmoid (footnote p.5). $\Theta_1=\{\gamma,\beta\}$.
- $\gamma=\beta=1$ recovers plain MinMax, so LWC is a relative re-parameterisation of the MinMax range rather than an absolute threshold (PACT) or absolute step/zero-point (LSQ).
- Why the relative form matters (Sec. A6, p.20): LET changes the weight distribution $\tilde W=s\odot W$ at every iteration; since $\max(\tilde W)$, $\min(\tilde W)$ are recomputed, the LWC range tracks it automatically, whereas absolute thresholds go stale. Evidence: Table A14 and Figure A5 (p.20).
- The paper does not state the gradient estimator for the rounding; STE is implied. [FROM MEMORY: the released code uses a straight-through round.]
- Granularity of $\gamma,\beta$ is not stated in the equation; Figure A1 text (p.18) speaks of clipping per "quantized group", i.e. one pair per output channel or per group.

### Learnable Equivalent Transformation, LET

Linear layer (Eq. 3, p.6), $X\in\mathbb R^{T\times C_{in}}$, $W\in\mathbb R^{C_{in}\times C_{out}}$:

$$Y=XW+B=\underbrace{[(X-\delta)\oslash s]}_{\tilde X}\cdot\underbrace{[s\odot W]}_{\tilde W}+\underbrace{[B+\delta W]}_{\tilde B}$$

Derivation: $(X-\delta)\oslash s\cdot(s\odot W)=(X-\delta)W=XW-\delta W$; adding $\tilde B=B+\delta W$ restores $XW+B$. Quantized form (Eq. 4): $Y=Q_a(\tilde X)\,Q_w(\tilde W)+\tilde B$ with $Q_a$ = plain MinMax, $Q_w$ = MinMax + LWC.

Attention affinity (Eq. 5, p.6):

$$P=\mathrm{Softmax}(QK^\top)=\mathrm{Softmax}\big((Q\oslash s_a)(s_a\odot K^\top)\big)$$

quantized as $\mathrm{Softmax}(Q_a(\tilde Q)Q_a(\tilde K^\top))$. $\Theta_2=\{\delta,s,s_a\}$.

- $s,\delta$ on the activation side are absorbed into the preceding normalization/linear layer; $s$ on the weight side and $s_a$ are fused into the linear / q_proj / k_proj weights. No extra parameters or ops at inference (p.6).
- LET is applied to all linear layers except the second FFN linear (fc2); the authors conjecture that sparse post-nonlinearity features give unstable gradients (p.6, p.15).
- No explicit transform for V: it is already reshaped by the inverse transform of out_proj (p.6).
- Four LET pairs (p.15): [ln1,(q_proj,k_proj,v_proj)], [v_proj,out_proj], [Q,K], [ln2,fc1].

## Algorithm (Algorithm 1, p.13)

```
X_fp = X_q = X                       # calibration inputs to first block
for block B_i in model:
    X_fp = B_i(X_fp)                 # FP target: FP block on FP-stream input
    init Theta1 (LWC), Theta2 (LET)  # s from SmoothQuant, delta from OS+
    for epoch in epochs:
        for (x_q, x_fp) in (X_q, X_fp):
            B' = LET(B_i, Theta2)                # Eq. 3, 5
            B' = Quantize_with_LWC(B', Theta1)   # Eq. 2
            x_q' = B'(x_q)                       # quantized block on quantized-stream input
            loss = || x_fp - x_q' ||^2           # Eq. 1
            backward; update Theta1, Theta2
    B_i = Quantize_with_LWC(LET(B_i, Theta2), Theta1)
    X_q = B_i(X_q)                   # propagate quantized stream
return model
```

## Calibration and training setup (Sec. 4.1, p.7)

- Calibration: 128 randomly selected 2048-token segments from WikiText2.
- AdamW, zero weight decay; lr 5e-3 for LWC, 1e-2 for LET; batch size 1; 20 epochs, 40 epochs for W2A16.
- Init: scaling from SmoothQuant, shifting from Outlier Suppression+.
- Weight-only: per-channel INT4/3/2, optional group size (g128, g64). Weight-activation: per-channel weights, per-token activations, W6A6 and W4A4. All intermediate activations quantized except Softmax output (kept 16-bit).
- Weight-activation uses LWC+LET. Weight-only uses both for OPT but **LWC only for LLaMA** (Table A3 shows negligible LET benefit).
- SmoothQuant and OS+ baselines were re-run by the authors with per-channel weight / per-token activation quantization (p.8).
- Evaluation: perplexity on WikiText2, PTB, C4 with GPTQ settings; zero-shot via lm-eval-harness.

## Calibration sensitivity evidence

**Table A10 (p.17), calibration dataset, LLaMA-7B PPL** (columns: eval on WikiText2 / C4)

| Calib set | W3A16 Wiki | W3A16 C4 | W4A4 Wiki | W4A4 C4 |
|---|---|---|---|---|
| WikiText2 | 6.47 | 8.19 | 11.23 | 14.61 |
| C4 | 6.67 | 8.13 | 12.17 | 14.24 |
| Pile | 6.69 | 8.17 | 12.04 | 14.22 |
| "Varience" | 0.009 | 0.0006 | 0.17 | 0.03 |

Authors call this marginal (p.17). My reading: in-distribution calibration is always best on its own test set; the W4A4 WikiText2 gap is 0.94 PPL (11.23 vs 12.17), about 8%, and W3A16 0.20-0.22. Reporting variance rather than range understates it. Only three datasets, one seed, one model.

**Table A11 (p.17), number of samples, LLaMA-7B PPL**

| Samples | W3A16 Wiki | W3A16 C4 | W4A4 Wiki | W4A4 C4 |
|---|---|---|---|---|
| 16 | 6.47 | 8.18 | 11.56 | 14.84 |
| 32 | 6.47 | 8.18 | 11.48 | 14.80 |
| 64 | 6.48 | 8.19 | 11.40 | 14.57 |
| 128 | 6.47 | 8.19 | 11.23 | 14.61 |
| 256 | 6.46 | 8.19 | 11.41 | 14.90 |

"OmniQuant converges with as few as 16 samples" (p.17). W3A16 is flat. W4A4 is non-monotone: 256 samples is worse than 128 on both test sets (11.41 vs 11.23; 14.90 vs 14.61). Not discussed by the authors. No seed variance reported anywhere in the paper; sequence-length sensitivity is not studied.

Note: the 128-sample / WikiText2 entries (6.47, 11.23) equal the **40-epoch** row of Table A9, not the 20-epoch default (6.49, 11.26 in Tables 1, A23). The paper does not say how many epochs the calibration ablations used; this is my inference from matching numbers.

**Table A9 (p.16), epochs, LLaMA-7B WikiText2 PPL**

| Epochs | W4A16 | W3A16 | W2A16 | W6A6 | W4A4 |
|---|---|---|---|---|---|
| 0 (init only) | 6.29 | 24.04 | 1.1e5 | 6.16 | 33.93 |
| 10 | 5.87 | 6.51 | 27.49 | 5.96 | 12.04 |
| 20 | 5.85 | 6.49 | 17.46 | 5.95 | 11.26 |
| 40 | 5.86 | 6.47 | 15.47 | 5.95 | 11.23 |
| 80 | - | - | 14.77 | - | - |

W2A16 has not converged at 40 epochs (15.47 -> 14.77 at 80); the 40-epoch choice is a training-time compromise (pp.16-17).

## Main results

### Weight-only, WikiText2 PPL (Table 1, p.7)

| Setting | Method | 1-7B | 1-13B | 1-30B | 1-65B | 2-7B | 2-13B | 2-70B |
|---|---|---|---|---|---|---|---|---|
| FP16 | - | 5.68 | 5.09 | 4.10 | 3.53 | 5.47 | 4.88 | 3.31 |
| W2A16 | RTN | 1.1e5 | 6.8e4 | 2.4e4 | 2.2e4 | 3.8e4 | 5.6e4 | 2.0e4 |
| | GPTQ | 2.1e3 | 5.5e3 | 499.75 | 55.91 | 7.7e3 | 2.1e3 | 77.95 |
| | OmniQuant | 15.47 | 13.21 | 8.71 | 7.58 | 37.37 | 17.21 | 7.81 |
| W2A16g128 | RTN | 1.9e3 | 781.20 | 68.04 | 15.08 | 4.2e3 | 122.08 | 27.27 |
| | GPTQ | 44.01 | 15.60 | 10.92 | 9.51 | 36.77 | 28.14 | NAN |
| | AWQ | 2.6e5 | 2.8e5 | 2.4e5 | 7.4e4 | 2.2e5 | 1.2e5 | - |
| | OmniQuant | 9.72 | 7.93 | 7.12 | 5.95 | 11.06 | 8.26 | 6.55 |
| W2A16g64 | RTN | 188.32 | 101.87 | 19.20 | 9.39 | 431.97 | 26.22 | 10.31 |
| | GPTQ | 22.10 | 10.06 | 8.54 | 8.31 | 20.85 | 22.44 | NAN |
| | AWQ | 2.5e5 | 2.7e5 | 2.3e5 | 7.4e4 | 2.1e5 | 1.2e5 | - |
| | OmniQuant | 8.90 | 7.34 | 6.59 | 5.65 | 9.62 | 7.56 | 6.11 |
| W3A16 | RTN | 25.73 | 11.39 | 14.95 | 10.68 | 539.48 | 10.68 | 7.52 |
| | GPTQ | 8.06 | 6.76 | 5.84 | 5.06 | 8.37 | 6.44 | 4.82 |
| | AWQ | 11.88 | 7.45 | 10.07 | 5.21 | 24.00 | 10.45 | - |
| | OmniQuant | 6.49 | 5.68 | 4.74 | 4.04 | 6.58 | 5.58 | 3.92 |
| W3A16g128 | RTN | 7.01 | 5.88 | 4.87 | 4.24 | 6.66 | 5.51 | 3.97 |
| | GPTQ | 6.55 | 5.62 | 4.80 | 4.17 | 6.29 | 5.42 | 3.85 |
| | AWQ | 6.46 | 5.51 | 4.63 | 3.99 | 6.24 | 5.32 | - |
| | OmniQuant | 6.15 | 5.44 | 4.56 | 3.94 | 6.03 | 5.28 | 3.78 |
| W4A16 | RTN | 6.43 | 5.55 | 4.57 | 3.87 | 6.11 | 5.20 | 3.67 |
| | GPTQ | 6.13 | 5.40 | 4.48 | 3.83 | 5.83 | 5.13 | 3.58 |
| | AWQ | 6.08 | 5.34 | 4.39 | 3.76 | 6.15 | 5.12 | - |
| | OmniQuant | 5.86 | 5.21 | 4.25 | 3.71 | 5.74 | 5.02 | 3.47 |
| W4A16g128 | RTN | 5.96 | 5.25 | 4.23 | 3.67 | 5.72 | 4.98 | 3.46 |
| | GPTQ | 5.85 | 5.20 | 4.23 | 3.65 | 5.61 | 4.98 | 3.42 |
| | AWQ | 5.81 | 5.20 | 4.21 | 3.62 | 5.62 | 4.97 | - |
| | OmniQuant | 5.77 | 5.17 | 4.19 | 3.62 | 5.58 | 4.95 | 3.40 |

C4 counterpart: Table A19 (p.23). Selected C4 values for OmniQuant on 1-7B / 2-7B: W2A16 24.89 / 90.64; W2A16g128 12.97 / 15.02; W3A16 8.19 / 8.65; W3A16g128 7.75 / 7.75; W4A16 7.34 / 7.35; W4A16g128 7.21 / 7.12. On C4 W4A16g128 OmniQuant ties GPTQ exactly on 1-7B, 1-13B, 1-30B, 2-7B, 2-13B, 2-70B (7.21, 6.69, 6.06, 7.12, 6.56, 5.58) and RTN is within 0.16.

### Weight-activation (Table 2, p.8; Tables A23/A24, p.25)

Average accuracy over 6 zero-shot tasks (PIQA, ARC-e, ARC-c, BoolQ, HellaSwag, Winogrande):

| Model | FP16 | W6A6 SQ | W6A6 OS+ | W6A6 Omni | W4A4 SQ | W4A4 OS+ | W4A4 Omni |
|---|---|---|---|---|---|---|---|
| LLaMA-1-7B | 64.09 | 62.81 | 61.13 (see note) | 63.17 | 38.41 | 48.43 | 52.65 |
| LLaMA-1-13B | 66.33 | 64.43 | 64.92 | 64.95 | 49.36 | 49.86 | 54.37 |
| LLaMA-1-30B | 67.44 | 65.20 | 67.01 | 67.23 | 44.83 | 52.62 | 56.63 |
| LLaMA-1-65B | 71.04 | 69.80 | 68.76 | 70.28 | 47.71 | 52.52 | 59.22 |

LLaMA-1-7B W4A4 also: LLM-QAT 41.27, LLM-QAT+SQ 46.43.

Note: the 7B W6A6 OS+ average printed as 61.13 does not equal the mean of its own row (76.82, 51.35, 41.13, 72.08, 71.42, 65.98 -> 63.13 by my arithmetic); likely a typo in the paper.

WikiText2 PPL (Table A23): W6A6 OmniQuant 5.96 / 5.28 / 4.38 / 3.75 / 5.87 / 5.14 vs SmoothQuant 6.03 / 5.42 / 4.55 / 3.88 / 6.20 / 5.18 (1-7B, 1-13B, 1-30B, 1-65B, 2-7B, 2-13B). W4A4 OmniQuant 11.26 / 10.87 / 10.33 / 9.17 / 14.26 / 12.30 vs SmoothQuant 25.25 / 40.05 / 192.40 / 275.53 / 83.12 / 35.88. C4 (Table A24): W4A4 OmniQuant 14.51 / 13.78 / 12.49 / 11.28 / 18.02 / 14.55.

Claims in text (p.8): "+4.99% ~ +11.80%" average-accuracy gain at W4A4 and +6.22% over LLM-QAT on LLaMA-7B. The +6.22 matches 52.65 - 46.43 (LLM-QAT+SQ). The 4.99-11.80 range is not exactly reproducible from Table 2: gains vs OS+ are 4.22, 4.51, 4.01, 6.70 and vs SmoothQuant 14.24, 5.01, 11.80, 11.51 (my arithmetic).

OPT weight-activation (Table A25, p.25): W4A4 OmniQuant Wiki PPL 12.24 / 11.65 / 10.60 / 10.29 for OPT-6.7b/13b/30b/66b; SmoothQuant 1.8e4 / 7.4e3 / 1.2e4 / 2.2e5; RPTQ (paper numbers, 8-bit LN and Softmax outputs) 12.00 / 12.74 / 11.15 / 12.23; RPTQ* (re-run under OmniQuant's setting) 17.83 / 16.45 / 11.50 / 11.16.

### Other

- Figure 1(a) (p.2), LLaMA-7B W4A4: LLM-QAT 46.43%, 100k data, 90 h; SmoothQuant 38.41%, 128 samples, 10 min; OmniQuant 52.65%, 128 samples, 1.6 h.
- Instruction-tuned (Figure 4, p.9): LLaMA-2-chat, W3A16g128, Vicuna-Bench 80 questions x 2 orders = 160 GPT-4 judged trials. 7b-chat: OmniQuant vs AWQ 50.0% win rate; OmniQuant vs RTN 80.3% vs AWQ vs RTN 69.4%. 13b-chat: win rates 46.6%, 54.4%, 56.2% printed; pairing to bars is not recoverable from text, but p.9 says AWQ lags RTN there.
- Falcon-180B W3A16g512 (Table A18, p.23): FP Wiki/PTB/C4 3.29 / 6.64 / 6.31 (335GB, 5xA100-80G); RTN 5.33 / 8.08 / 8.34; OmniQuant 3.71 / 6.95 / 6.71 (65GB, 1xA100-80G).
- MMLU LLaMA-1-7B (Table A16, p.22), FP 38.41%: OmniQuant W4A16g128 37.50%, W3A16g128 35.60%, W2A16g128 26.03%, W4A4 26.93; AWQ 37.71 / 35.43 / 22.58; GPTQ 35.39 / 30.53 / 23.83; RTN 37.37 / 33.43 / 22.55 / 23.31; OS+ W4A4 25.72. AWQ beats OmniQuant at W4A16g128. W2 and W4A4 are near 4-way chance.
- Asymmetric bits, LLaMA-1-7B (Table A17, p.22): W4A8 Wiki 5.87, avg acc 62.40; W4A6 6.09, 61.64; W8A4 10.27, 53.46. Activation bits dominate: W8A4 (10.27) is barely better than W4A4 (11.26).
- Versus mixed-precision / non-uniform (Table A15, p.21), LLaMA-1-7B Wiki/C4: OmniQuant 4.16 bits 5.77 / 7.21 vs SqueezeLLM 4.27 bits 5.77 / 7.18 and 4.07 bits 5.79 / 7.20, SpQR 3.94 bits 5.87 / 7.28; OmniQuant 3.15 bits 6.15 / 7.75 vs SqueezeLLM 3.24 bits 6.13 / 7.56. The authors concede OmniQuant is "slightly worse than SqueezeLLM" (p.21).
- Deployment via MLC-LLM on A100-80G (Table 3, p.9), LLaMA-7B: FP 12.6G weights / 14.4G running / 69.2 tok/s; W4A16g128 3.8G / 5.7G / 134.2; W3A16g128 3.2G / 5.1G / 83.4; W2A16g128 2.2G / 4.1G / 83.9. 65B FP is OOM; W4 33.0G / 41.0G / 24.3 tok/s. INT3/INT2 kernels are suboptimal; W4A4/W6A6 not deployed for lack of hardware support.

## 2 vs 3 vs 4 bits

- **4-bit**: gains are small. W4A16g128 OmniQuant vs GPTQ on WikiText2 differ by 0.00-0.08 PPL across LLaMA models (Table 1); on C4 they tie on six of seven models (Table A19). RTN is within 0.06-0.19 of OmniQuant at g128 on WikiText2. Per-channel W4A16 shows larger gaps (1-7B: RTN 6.43, GPTQ 6.13, AWQ 6.08, Omni 5.86).
- **3-bit**: per-channel W3A16 is where the method separates: 1-7B GPTQ 8.06, AWQ 11.88, Omni 6.49; 2-7B RTN 539.48, AWQ 24.00, GPTQ 8.37, Omni 6.58. With g128 the spread narrows again (1-7B 6.55 / 6.46 / 6.15).
- **2-bit**: baselines collapse without grouping (GPTQ 2.1e3 on 1-7B, 7.7e3 on 2-7B); OmniQuant gives 15.47 / 37.37, i.e. usable-looking but 2.7x / 6.8x FP perplexity. Grouping matters a lot: 1-7B 15.47 -> 9.72 (g128) -> 8.90 (g64). AWQ fails at W2 on LLaMA (1e5 range). GPTQ returns NAN on LLaMA-2-70B at W2 with groups. LLaMA-2-7B is much harder than LLaMA-1-7B at W2A16 (37.37 vs 15.47; C4 90.64 vs 24.89).
- The paper's stated trend: benefits grow as bit-width drops (p.8). Scale helps at 2 bits: 1-65B W2A16 7.58, 2-70B 7.81.
- Scaling-law claim (Sec. A5, pp.19-20, Figure A4): with OmniQuant, 3-bit matches 4-bit in the model-bits vs perplexity trade-off, contradicting the "4-bit is universally optimal" result of Dettmers & Zettlemoyer (2023). Figure A6 (p.22): 0.81 lower PPL at equal size, same PPL at 0.33x size (W3/W4 g128 curves; plot not readable in text).
- Learned clipping gets stronger at lower bits (Sec. A5, p.18): for W2A16g128, 50% of clipping scales are above 0.95; for W3A16g128, 70%. Per-channel W3A16 shows a roughly normal distribution of clipping scales (text says "approximately half of the outliers are being clipped"), group-wise is long-tailed with minimal clipping for most groups.
- 2-bit training needs more epochs: W2A16 at 0/10/20/40/80 epochs = 1.1e5 / 27.49 / 17.46 / 15.47 / 14.77 (Table A9); 3- and 4-bit are done by 10-20 epochs.
- **OPT counter-examples at 2 bits** (appendix only): OPT-66B W2A16g128 OmniQuant Wiki 30.84 vs AWQ 14.54 (Table A20, p.24), PTB 139.17 vs 19.33 (Table A21), C4 73.83 vs 15.42 (Table A22, p.25). On C4, AWQ beats OmniQuant at W2A16g128 for OPT-6.7B/13B/30B (16.48/14.73/12.98 vs 16.67/14.92/13.12) and at W2A16g64 for 6.7B/13B/30B (15.20/13.90/12.43 vs 15.44/14.16/12.80). OPT-66B W4A16: OmniQuant 9.65 vs GPTQ 9.55 (Wiki), 11.86 vs 11.58 (PTB), 10.63 vs 10.50 (C4). None of this is discussed in the text, which says OmniQuant "consistently outperforms" (p.8).

## Cross-layer / cross-block error

- Optimisation is strictly local per block and sequential; there is no end-to-end or multi-block objective.
- Algorithm 1 uses two streams: the target is the FP block on **FP-stream** input ($X_{fp}$), the student is the quantized block on **quantized-stream** input ($X_q$, output of already-quantized preceding blocks). So each block is trained to absorb the accumulated upstream error and pull the hidden state back to the FP trajectory. The paper states this only in the pseudocode and does not ablate it against same-input reconstruction.
- Within a block, all layers (and both LWC and LET) are optimised jointly, so intra-block cross-layer interactions are covered. Joint beats alternating (Table A8, p.16, LLaMA-7B W4A4 avg PPL / acc): simultaneous 12.87 / 52.65; alternate each iteration 13.56 / 50.91; alternate each epoch 13.51 / 52.06; alternate each epoch with doubled epochs 12.80 / 52.50.
- Accumulated error at the last block (Table A13, p.18, LLaMA-7B, l1 distance without / with LWC): weights $\|W-W_q\|$ W2A16g128 0.0089 / 0.0082, W3A16 0.0062 / 0.0044, W4A16 0.0028 / 0.0024; last-block output $\|X-X_q\|$ W2A16g128 3.24 / 1.36, W2A16g64 3.51 / 1.44, W3A16 2.80 / 1.05, W3A16g128 1.37 / 0.79, W4A16 0.98 / 0.61, W4A16g128 0.68 / 0.47. Weight error drops only 5-30% while output error drops 30-60%: the reconstruction objective buys output fidelity largely independently of weight-space error.
- Figure A3 (p.19): per-block quantization error for LLaMA-7B W3A16 and W4A4; caption says grid-search methods (AWQ, OS+) give larger block error than OmniQuant. Curve values and depth trend not recoverable from text.
- "Block-wise calibration can compensate" for 8-bit and 6-bit Softmax quantization but not 4-bit (Table A7, p.16): Softmax 16/8/6/4-bit avg PPL 12.87 / 12.91 / 13.20 / 18.80.
- No analysis of error growth with depth, no measurement of how local loss correlates with final perplexity.

## Compute cost

- LLaMA-2 7B-70B: 1-16 hours on one A100-40G with 128 samples (abstract, p.1; p.3).
- Table A12 (p.17), one A100-80G, 20 epochs, batch 1: weight-only 1.1h / 2.2h / 4.5h / 8.9h and weight-activation 1.6h / 3.3h / 7.3h / 14.4h for LLaMA-7B / 13B / 30B / 65B.
- About 5x slower than GPTQ (p.17). GPTQ quoted as about 1 hour for LLaMA-13B (p.2).
- W2A16 uses 40 epochs, so roughly double the weight-only times (my inference).
- LLM-QAT reference: 100k samples, 90 h (Figure 1) / "hundreds of GPU hours" (p.2).

## Ablations (appendix A3)

- Combination (Table A2, p.14, LLaMA-7B W4A4 avg PPL / acc): SmoothQuant 28.78 / 38.41; LET 16.97 / 48.83; LET + grid-searched clipping 15.82 / 49.59; SmoothQuant + LWC 15.80 / 50.15; LET + LWC 12.87 / 52.65.
- Components (Table A3, p.15, WikiText2 PPL):

| | LLaMA-13B W4A4 | LLaMA-13B W3A16 | OPT-13B W4A4 | OPT-13B W3A16 |
|---|---|---|---|---|
| LWC+LET | 10.87 | 5.65 | 11.65 | 10.87 |
| -LWC | 20.75 | 7.65 | 15.23 | 12.98 |
| -LET | 5.4e3 | 5.68 | 7.8e3 | 11.29 |
| -LWC-LET | 1.8e3 | 10.68 | 7.8e5 | 4.6e3 |

  LLaMA weight-only: LET adds 0.03 PPL (5.68 -> 5.65), hence disabled. For LLaMA-13B W4A4, LWC alone (5.4e3) is worse than neither (1.8e3); not commented on.
- LET design (Table A4, p.15): removing shifting 10.87 -> 11.47 (LLaMA-13B W4A4), 11.65 -> 13.64 (OPT-13B W4A4); removing attention LET 11.34 / 11.79; no effect at W3A16.
- LET position (Table A5, p.15, LLaMA-7B W4A4 avg PPL / acc): full 12.87 / 52.65; without [ln1,(q,k,v)] 19.87 / 46.79; without [v,out] 13.03 / 51.68; without [Q,K] 13.34 / 51.47; without [ln2,fc1] 14.47 / 51.04. Outliers are worst right after LayerNorm.
- LET init (Table A6, p.15): scaling init 1 -> 13.64 / 51.37; shifting init 0 -> 12.95 / 52.22.
- Clipping method (Table A14, p.20, LLaMA-7B Wiki PPL, W3A16 / W4A4): MinMax 25.73 / 14.49; PACT 6.95 / 18.25; LSQ 6.63 / 15.03; LWC 6.47 / 11.26. PACT and LSQ are worse than MinMax at W4A4 because LET keeps moving the weight distribution.

## Hidden assumptions and implementation tricks

- Softmax output stays at 16 bits in all "W4A4/W6A6" results; so those are not fully 4/6-bit activations.
- LET is skipped for fc2; LET is off entirely for LLaMA weight-only, so the LLaMA columns of Table 1 are LWC-only results.
- Initialisation depends on SmoothQuant and OS+ statistics; random/identity init costs up to 0.77 avg PPL (Table A6).
- Separate learning rates for LWC (5e-3) and LET (1e-2); no lr or optimizer ablation.
- Default calibration data is WikiText2 train and the headline metric is WikiText2 test perplexity, so headline numbers are in-distribution (Table A10 quantifies the shift).
- Asymmetric uniform quantization with MinMax-derived range per channel or group; group size adds range parameters (the effective bits in Table A15 are 4.16 / 3.15 for g128).
- Baselines SmoothQuant/OS+ were re-implemented under a per-channel/per-token setting; RPTQ numbers differ markedly between the original paper and the re-run (Table A25).
- Epoch counts appear inconsistent between tables: Table 1 reports 5.86 (W4A16) and 6.49 (W3A16) for LLaMA-1-7B, which in Table A9 correspond to the 40-epoch and 20-epoch rows respectively; Tables A10/A11/A14 use 6.47 (40-epoch value) for W3A16.
- Only the block output is matched; nothing constrains intermediate activations, and gradient-based fitting of about 128 x 2048 tokens for 20-40 epochs per block invites overfitting, which the authors address only via Tables A10/A11.

## Stated disagreements with other work

- Against Dettmers & Zettlemoyer (2023): 4-bit is not uniquely optimal; with OmniQuant 3-bit reaches a comparable bits-vs-perplexity trade-off (p.20, Figure A4).
- Against AdaRound/BRECQ: weight-rounding optimisation does not scale to billions of parameters; learn a few quantization parameters instead (pp.3-5).
- Against SmoothQuant/OS+/AWQ: hand-crafted or grid-searched transforms are suboptimal; after SmoothQuant outlier channels remain larger than regular ones (Figure A2, p.18-19; outlier magnitude "from 70 to 2").
- Against PACT/LSQ: directly learning thresholds or steps is unsatisfactory in this pipeline (Table A14).
- Against LLM-QAT: learning a few extra parameters is "more beneficial than the global weight tuning utilized by QAT" (p.8).
- AWQ behind RTN on LLaMA-2-13b-chat in GPT-4 judged comparison (p.9).

## Apparent errors in the paper (flagged, not corrected)

- Table 2: LLaMA-1-7B W6A6 OS+ average 61.13 vs row mean 63.13.
- Table A21 (p.24): AWQ W3A16g128 for OPT-30B/66B reads 66.68 / 3.4e3, identical to the AWQ W3A16 row; RTN W4A16g128 for 1.3B-30B (33.63, 22.23, 16.05, 15.40, 14.17) duplicates the RTN W4A16 row. Likely copy-paste.
- Table A22 (p.25): GPTQ W2A16g128 OPT-125M C4 = 597.66, identical to the WikiText2 value in Table A20.
- Table A20: stray characters ("136.89w", "19.3e4", "6.1 e3").
- Table A16: FP MMLU 38.41% coincides with the SmoothQuant W4A4 average accuracy in Table 2; W4A4 column lacks % signs.
- Appendix contents list (p.13) omits Sec. A7; the results list (pp.21-22) omits Table A20 and labels Table A25 as LLaMA although it is OPT.
- Section 3 refers to "LCT" for LET and "SqQR" for SpQR; Table A1 and Sec. A2 write "OP+" for OS+.

## Limitations and open questions

- Stated by authors: 4-bit Softmax quantization fails (needs e.g. log2 quantization, p.16); INT3/INT2 inference kernels in MLC-LLM are slow; W4A4/W6A6 lack hardware support so no real-device numbers; about 5x GPTQ cost; slightly worse than SqueezeLLM at matched bits.
- Not addressed: seed variance; sequence-length sensitivity; why 256 samples hurts W4A4; why OPT-66B fails at 2 bits; why LLaMA-2-7B is so much harder at W2A16; whether quantized-stream input vs FP-stream input matters; depth-wise error accumulation; whether local block loss predicts final PPL; weights themselves are never adjusted, so no error compensation of the GPTQ kind (combining the two is not explored).
- W4A4 remains far from FP (LLaMA-1-7B 52.65 vs 64.09 avg acc; PPL 11.26 vs 5.68) and MMLU at W2/W4A4 is near chance, so "QAT-level" should be read relative to LLM-QAT's weak W4A4 numbers.
