# Q-Palette: Fractional-Bit Quantizers Toward Optimal Bit Allocation for Efficient LLM Deployment

- **Authors:** Deokjae Lee, Hyun Oh Song (corresponding)
- **Affiliations:** Seoul National University; Neural Processing Research Center
- **Venue / date:** 39th Conference on Neural Information Processing Systems (NeurIPS 2025); arXiv:2509.20214v2 [cs.LG], 22 Oct 2025 (p.1)
- **Code:** https://github.com/snu-mllab/Q-Palette (p.1)
- **Title check:** title on page 1 matches the filename `Q-Palette.pdf`.

## Read coverage

Read from the page-marked text `ptq/inbox/text/Q-Palette.txt`, PDF pages 1-27, in full: main text pp.1-10, references pp.11-13, appendices A-H pp.14-27. No NeurIPS checklist is present in the extracted text. Figures 2, 3, 4, 5 are plots; only axis ticks and legends survive extraction, so curve values are not available except where the prose quotes them. Tables 1-10 extracted cleanly, with one exception noted under Table 2 / Table 7 (a missing dash in the NUQ-CC batch-8 row makes the column of the last value ambiguous).

## Core problem

Weight-only PTQ for LLMs with little or no calibration data, targeting memory-bound, small-batch (edge) inference. After incoherence processing (random Hadamard-type rotations) weights are approximately Gaussian, so quantization is a Gaussian source-coding problem. The questions: (1) given ideal Gaussian quantizers at arbitrary fractional rates, what is the optimal per-layer bit allocation under a memory budget; (2) how to build practical quantizers plus CUDA kernels that get close to this, since existing TCQ kernels (QTIP) only cover 2/3/4 bits and batch size 1; (3) how to pick quantizer and layer-fusion decisions jointly under a latency budget.

## Mathematics

### Linearized surrogate (Sec 2.1, p.3; from HIGGS linearity theorem [35])

$$\mathcal{L}(\{Q(W_l)\}) - \mathcal{L}(\{W_l\}) \approx \sum_{l=1}^{L} a_l \,\underbrace{\frac{\|Q(W_l)-W_l\|^2}{\|W_l\|^2}}_{\mathrm{err}(Q;W_l)}$$

$\mathcal{L}$ is perplexity loss, $a_l$ an empirically estimated per-layer sensitivity.

### Memory-constrained MSQ as multiple-choice knapsack (Eq. 1, p.3)

$$\min_{P_{lq}\in\{0,1\}} \sum_l a_l \sum_q P_{lq}\,\mathrm{err}(Q_q;W_l)\quad \text{s.t.}\ \sum_q P_{lq}=1\ \forall l,\quad \sum_l\sum_q P_{lq}\,\mathrm{bit}(Q_q;W_l)\,d^{in}_l d^{out}_l \le M$$

### Continuous relaxation with ideal Gaussian quantizers (Eq. 2, p.3)

Rate-distortion bound for a Gaussian source: $\mathbb{E}[\mathrm{err}(Q)] \ge 2^{-2\,\mathrm{bit}(Q)}$. Assuming the bound is achieved at any $b_l \ge \eta$:

$$\min_{b_l\ge\eta}\ \sum_l a_l 2^{-2b_l}\quad\text{s.t.}\ \sum_l b_l d^{in}_l d^{out}_l \le M$$

### Theorem 3.1 (p.4; proof App. A, pp.14-15)

If $M \ge \eta\sum_l d^{in}_l d^{out}_l$,

$$b_l^* = \max\!\left(\eta,\ \frac{1}{2\ln 2}\ln\frac{a_l}{d^{in}_l d^{out}_l} + C\right),\qquad C \text{ s.t. } \sum_l b_l^* d^{in}_l d^{out}_l = M.$$

Derivation (KKT, p.14-15). Lagrangian with $\lambda\ge0$, $\mu_l\ge0$:

$$\mathcal{L} = \sum_l a_l 2^{-2b_l} + \lambda\Big(\sum_l b_l d^{in}_l d^{out}_l - M\Big) - \sum_l \mu_l (b_l-\eta)$$

Stationarity: $-2\ln(2)\,a_l 2^{-2b_l} + \lambda d^{in}_l d^{out}_l - \mu_l = 0$. Complementary slackness $\mu_l(b_l^*-\eta)=0$.
- If $b_l^*>\eta$: $\mu_l=0$, so $2^{-2b_l^*} = \dfrac{\lambda d^{in}_l d^{out}_l}{2\ln(2)\,a_l}$, giving $b_l^* = \frac{1}{2\ln 2}\ln\frac{a_l}{d^{in}_l d^{out}_l} + C(\lambda)$ with $C(\lambda)=\frac{1}{2\ln 2}(\ln(2\ln 2)-\ln\lambda)$.
- Else $b_l^*=\eta$.
The budget is tight because the objective is non-increasing in $b_l$ given $a_l\ge0$.

This is reverse water-filling: bits grow with $\tfrac12\log_2$ of sensitivity per parameter. [FROM MEMORY: the "reverse water-filling" label is mine, the paper does not use it.]

Note: as printed, the first term of the Case 1 expression has prefactor $1/(2\ln 2)$ on a natural log, i.e. $\tfrac12\log_2(a_l/(d^{in}_ld^{out}_l))$; consistent with the stationarity condition.

### Optimality gap decomposition (App. B, Eq. 5, p.16)

$$\underbrace{\sum_l a_l\big(\mathrm{err}(Q_l^*) - 2^{-2b_l^*}\big)}_{\text{total gap}} = \underbrace{\sum_l a_l\big(\mathrm{err}(Q_l^*) - 2^{-2\mathrm{bit}(Q_l^*)}\big)}_{\text{distortion gap}} + \underbrace{\sum_l a_l\big(2^{-2\mathrm{bit}(Q_l^*)} - 2^{-2b_l^*}\big)}_{\text{bit allocation gap}}$$

The paper states each term is non-negative (rate-distortion bound; optimality of $b^*$). Caveat (mine): the bit-allocation term is guaranteed non-negative only as a sum, not per layer.

### General resource-constrained MSQ (Eq. 3, p.6) and fusion-aware MSQ (Eq. 4, p.7)

Eq. 3: $\min \sum_l\sum_q P_{lq}\ell_{lq}$ s.t. one quantizer per layer, $\sum P_{lq}c_{lq}\le C$, with $c_{lq}$ a profiled cost (memory or latency).

Fusible groups per block $b$ (p.7):
$\mathcal{G}_b=\{\{q\},\{k\},\{v\},\{q,k\},\{q,v\},\{k,v\},\{q,k,v\},\{o\},\{u\},\{g\},\{u,g\},\{d\}\}$.

Eq. 4: $\min_{P_{gq}} \sum_{g\in\mathcal G}\sum_q P_{gq}\sum_{l\in g}\ell_{lq}$ s.t. (C1) every layer is in exactly one active (group, quantizer) pair, (C2) $\sum_{g,q}P_{gq}c_{gq}\le C$. ILP; 1.71x more variables than Eq. 3 (12 groups vs 7 layers per block), same number of constraints (p.7).

### TCQ bitshift encoding (p.5; App. C.3 p.18)

$\hat v[iV:(i+1)V] = \mathrm{LUT}(r[i s : i s + L])$, rate $= s/V$ bits/weight. $V=2$, $L=16$, trellis size $T=256$, tail-biting, $s=2b$. QTIP: $s=4,6,8$ (2,3,4 bits). Q-Palette adds $s=3,5,7,9,10$ (1.5, 2.5, 3.5, 4.5, 5.0 bits). Encoding by Viterbi.

### Sensitivity estimation (App. E.1, p.21; HIGGS protocol)

Inject Gaussian noise into layer $l$ only, with relative norms $n_{li}=\sqrt{i}/16$ for $i=1..16$ [extraction shows "√i 16"; I read it as $\sqrt{i}/16$, could also be $\sqrt{i/16}$ - check the PDF]:

$$\Delta\mathcal L_{li} = \mathcal L\big(\{W_{l'} + \delta_{l'l}\, n_{li}\,\|W_l\|_2\,\epsilon_l/\|\epsilon_l\|_2\}\big) - \mathcal L(\{W_{l'}\}),\quad \epsilon_l\sim\mathcal N(0,I)$$

then fit $\Delta\mathcal L_{li}\simeq n_{li}^2 a_l$ linearly. Cost: $16\times L$ KL-loss evaluations, embarrassingly parallel, reusable across budgets.

## Algorithm (pseudocode, assembled from Sec 3-4, App. C, E)

```
# Offline, once per quantizer q in palette
LUT_q   <- k-means on Gaussian samples (NUQ: 1D, 1e8 samples, k=2^b;
           VQ: 2D, 1e8 samples (b<=5) or 1e7 (b>5), k=2^(2b);
           TCQ: QTIP hybrid LUT, 2^20 2D samples, L=16, tlut_bits=9 (b<=4), 10 (4.5), 11 (5.0))
err_q   <- distortion of q on a random standard Gaussian matrix   # cached
cost_lq <- bits * d_in * d_out  (memory)  or profiled kernel latency (+ shared overhead)

# Once per model
a_l <- HIGGS sensitivity: 16 noise levels per layer, KL on 128K model-generated tokens (data-free)
       or perplexity on 1M RedPajama tokens (data-aware "linearity")
loss_lq <- a_l * err_q                                   # data-free / linearity
        or PPL(default model with layer l -> Q_q) - PPL(default model)   # data-aware "actual", 256K RedPajama tokens

# Allocation
solve MCKP (Eq. 3) or fusion-aware ILP (Eq. 4) with OR-Tools SCIP, 60 s time limit

# Quantize each layer with its chosen quantizer
W <- R W            # input-side rotation only, R shared across layers with the same input
scale per output channel so columns ~ N(0,1)
data-free : RTN per scalar / 2D vector / trellis (Viterbi)
data-aware: block LDLQ with proxy Hessian, block size 1 (NUQ), 2 (VQ), 16 (TCQ)
half-TCQ  : W[:d_in/2] at b bits, W[d_in/2:] at b+0.5 bits, single fused kernel
```

## Quantizer palette (Table 1, p.4)

| Scheme | Kernels | Bitwidths |
|---|---|---|
| NUQ | Tensor Core, CUDA Core | 2, 3, 4, 5, 6, 7, 8 |
| VQ (2D) | Tensor Core, CUDA Core | 1.5 to 6.0 in 0.5 steps |
| TCQ | Tensor Core | 1.5 to 5.0 in 0.5 steps |
| Half-TCQ | Tensor Core | 1.75, 2.25, ..., 4.75 |

Gaussian distortion at 2 bits, 4096x4096, 32 trials (Table 5, p.15): TCQ-2 mean 0.07101 (std 8.36e-06), NUQ-2 0.11747 (4.24e-05), VQ-2 0.10857 (2.93e-05). Ideal bound $2^{-4}=0.0625$ (my arithmetic). Figure 2 (p.4) plots RMSE vs bitwidth for Unif/NUQ/VQ/TCQ/Optimal; values not extractable.

## Empirical numbers

### Data-free, LLaMA 3 (Table 3, p.8). Wiki2 PPL / avg zero-shot acc

| Method | Bits | 3.1-8B | 3.2-1B | 3.2-3B |
|---|---|---|---|---|
| FP16 | 16 | 5.61 / 69.3 | 8.64 / 55.9 | 6.98 / 63.7 |
| Data-free QTIP | 3.00 | 6.81 / 66.9 | 13.35 / 49.0 | 8.89 / 58.2 |
| Ours-TCQ-3 | 3.00 | 6.78 / 66.0 | 12.59 / 50.7 | 8.67 / 60.3 |
| Ours-MSQ-Mem | 3.00 | 6.28 / 67.5 | 10.51 / 53.2 | 7.81 / 61.7 |
| NF | 3.25 | 7.70 / 64.3 | 17.73 / 46.8 | 10.06 / 59.3 |
| HQQ | 3.25 | 8.29 / 63.2 | 26.42 / 42.9 | 11.68 / 54.2 |
| HIGGS | 3.25 | 6.64 / 66.4 | 12.19 / 51.1 | 8.67 / 60.1 |
| Ours-TCQ-3.25 | 3.25 | 6.48 / 66.4 | 11.30 / 51.8 | 8.15 / 61.0 |
| HIGGS-MSQ | 3.25 | 6.39 / 66.7 | 11.08 / 52.5 | 8.01 / 61.1 |
| Ours-MSQ-Mem | 3.25 | 6.10 / 67.6 | 10.00 / 53.7 | 7.60 / 61.9 |
| NF | 4.02 | 6.22 / 67.8 | 10.70 / 52.9 | 7.82 / 62.1 |
| HQQ | 4.02 | 6.52 / 67.5 | 13.47 / 51.4 | 8.67 / 60.2 |
| HIGGS | 4.02 | 5.98 / 68.7 | 9.64 / 53.6 | 7.46 / 62.3 |
| Data-free QTIP | 4.00 | 5.94 / 68.4 | 9.53 / 54.9 | 7.41 / 62.8 |
| Ours-TCQ-4 | 4.00 | 5.92 / 68.2 | 9.45 / 54.3 | 7.37 / 63.4 |
| HIGGS-MSQ | 4.00 | 5.91 / 68.3 | 9.52 / 55.0 | 7.40 / 62.2 |
| Ours-MSQ-Mem | 4.00 | 5.81 / 69.0 | 9.14 / 55.2 | 7.22 / 63.2 |

Text claim (p.9, Fig. 4a): the 2.875-bit MSQ model has Wiki2 PPL comparable to 3.25-bit HIGGS-MSQ, 1.13x higher compression. Fig. 4a covers 2.25-4.25 bits.

Note Ours-TCQ-3 has lower accuracy than data-free QTIP at 3 bits on 8B (66.0 vs 66.9) and Ours-TCQ-4 lower than QTIP at 4 bits on 8B and 1B (68.2 vs 68.4; 54.3 vs 54.9); the paper says "competitive zero-shot accuracy" (p.9).

### Data-aware, LLaMA 2 (Table 4, p.9). RTX 4090 throughput tok/s

| Model | Method | Bits | Wiki2 | Acc | B=1 | B=8 |
|---|---|---|---|---|---|---|
| 7B | FP16 | 16 | 5.12 | 64.9 | 71 | 527 |
| 7B | QTIP | 2.00 | 6.84 | 58.9 | 209 | 386 |
| 7B | Ours-MSQ-Mem | 2.00 | 6.47 | 60.3 | 272 | 1684 |
| 7B | QTIP | 3.00 | 5.39 | 63.3 | 184 | 304 |
| 7B | Ours-MSQ-Mem | 3.00 | 5.34 | 63.9 | 224 | 1489 |
| 13B | FP16 | 16 | 4.57 | 67.9 | OOM | OOM |
| 13B | QTIP | 2.00 | 5.62 | 63.6 | 131 | 154 |
| 13B | Ours-MSQ-Mem | 2.00 | 5.35 | 64.2 | 152 | 928 |
| 13B | QTIP | 3.00 | 4.76 | 67.0 | 110 | 153 |
| 13B | Ours-MSQ-Mem | 3.00 | 4.74 | 67.0 | 126 | 738 |

QTIP is without fine-tuning here. QTIP batch-8 throughput is simulated by repeated kernel invocation (p.8).

### Loss-term ablation, LLaMA 2-7B (Table 9, p.25)

| Method | Bits | Wiki2 | Acc | B=1 | B=8 |
|---|---|---|---|---|---|
| MSQ-Mem (linearity) | 2.00 | 6.69 | 60.3 | 270 | 1690 |
| MSQ-Mem (actual) | 2.00 | 6.47 | 60.3 | 272 | 1684 |
| MSQ-Mem (linearity) | 3.00 | 5.38 | 64.3 | 225 | 1501 |
| MSQ-Mem (actual) | 3.00 | 5.34 | 63.9 | 224 | 1489 |

### Optimality gap, LLaMA 3.1-8B (Table 6, p.16)

| Pool | Bits | Distortion gap | Bit-alloc gap | Total gap | Surrogate obj. |
|---|---|---|---|---|---|
| VQ-2,3,4 | 3.25 | 0.0586 | 0.0130 | 0.0716 | 0.1219 |
| TCQ-2,3,4 | 3.25 | 0.0198 | 0.0129 | 0.0327 | 0.0830 |
| TCQ-ALL | 3.25 | 0.0145 | 0.0023 | 0.0168 | 0.0671 |
| Ideal | 3.25 | 0 | 0 | 0 | 0.0503 |
| VQ-2,3,4 | 2.50 | 0.1282 | 0.0178 | 0.1460 | 0.2883 |
| TCQ-2,3,4 | 2.50 | 0.0306 | 0.0178 | 0.0484 | 0.1907 |
| TCQ-ALL | 2.50 | 0.0260 | 0.0034 | 0.0294 | 0.1717 |
| Ideal | 2.50 | 0 | 0 | 0 | 0.1423 |

Figure 3 (p.6) is the matching PPL plot (VQ-2,3,4 vs TCQ-2,3,4 vs TCQ-ALL, 2.5-3.5 bits); values not extractable.

### Latency ablation: fusion and kernels, LLaMA 3.1-8B, B=1, RTX 4090 (Table 8, p.25)

| Method | Tok/s | Wiki2 |
|---|---|---|
| FP16 | 62 | 5.61 |
| Ours-VQ-2 single | 231 | 5905.08 |
| MSQ-Lat, no fusion, TC only | 228 | 119.72 |
| MSQ-Lat, fusion-aware, TC only | 232 | 8.93 |
| MSQ-Lat, fusion-aware, TC+CC | 231 | 8.71 |
| Ours-TCQ-2 single | 223 | 37.95 |
| MSQ-Lat, no fusion, TC only | 223 | 20.33 |
| MSQ-Lat, fusion-aware, TC only | 224 | 7.79 |
| MSQ-Lat, fusion-aware, TC+CC | 223 | 7.69 |
| Ours-TCQ-3 single | 185 | 6.78 |
| MSQ-Lat, no fusion, TC only | 187 | 6.47 |
| MSQ-Lat, fusion-aware, TC only | 186 | 6.06 |
| MSQ-Lat, fusion-aware, TC+CC | 185 | 6.03 |

### No incoherence processing, per-group NUQ, group 64, LLaMA 3.1-8B (Table 10, p.26)

| Method | Bits | Allocation | Wiki2 |
|---|---|---|---|
| G64-NUQ-3 | 3.25 | uniform | 8063.91 |
| G64-MSQ-Mem | 3.25 | MSQ, Gaussian-assumed error | 7.34 |
| G64-MSQ-Mem | 3.25 | MSQ, true error | 7.33 |
| G64-NUQ-4 | 4.25 | uniform | 6.10 |
| G64-MSQ-Mem | 4.25 | MSQ, Gaussian-assumed error | 5.89 |
| G64-MSQ-Mem | 4.25 | MSQ, true error | 5.90 |

### Decoding speedup vs FP16, LLaMA 3.1-8B, RTX 4090 (Table 2, p.5)

Batch 1:

| Quantizer | 2.0 | 2.25 | 2.5 | 2.75 | 3.0 | 3.25 | 3.5 | 3.75 | 4.0 | 4.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| NF w/ FLUTE | - | - | - | - | - | 2.33 | - | - | - | 2.20 |
| QTIP | 2.91 | - | - | - | 2.49 | - | - | - | 2.23 | - |
| NUQ-TC | 3.64 | - | - | - | 2.97 | - | - | - | 2.57 | - |
| NUQ-CC | 3.70 | - | - | - | 3.07 | - | - | - | 2.61 | - |
| VQ-TC | 3.63 | - | 3.24 | - | 2.97 | - | 2.69 | - | 2.57 | - |
| VQ-CC | 3.69 | - | 3.36 | - | 3.07 | - | 2.82 | - | 2.60 | - |
| TCQ-TC | 3.57 | 3.23 | 3.13 | 2.95 | 2.96 | 2.72 | 2.70 | 2.61 | 2.59 | 2.37 |

Batch 8:

| Quantizer | 2.0 | 2.25 | 2.5 | 2.75 | 3.0 | 3.25 | 3.5 | 3.75 | 4.0 | 4.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| NF w/ FLUTE | - | - | - | - | - | 2.28 | - | - | - | 2.13 |
| QTIP | 0.74 | - | - | - | 0.55 | - | - | - | 0.47 | - |
| NUQ-TC | 3.28 | - | - | - | 2.78 | - | - | - | 2.46 | - |
| NUQ-CC | 2.80 | - | - | - | 2.56 | - | - | - | 2.11 (*) | |
| VQ-TC | 3.28 | - | 2.87 | - | 2.74 | - | 2.34 | - | 2.47 | - |
| VQ-CC | 2.94 | - | 2.72 | - | 2.66 | - | 2.46 | - | 2.37 | - |
| TCQ-TC | 3.16 | 2.92 | 2.80 | 2.75 | 2.74 | 2.56 | 2.47 | 2.49 | 2.46 | 2.27 |

(*) The extracted row is one cell short; 2.11 is placed at 4.0 by position, which is the only sensible column for NUQ, but verify against the PDF.

RTX 3090 (Table 7, p.19), batch 1: NF 1.63 (3.25), 1.63 (4.25); QTIP 2.17 / 2.02 / 1.92 at 2/3/4; NUQ-TC 2.82 / 2.53 / 2.28; NUQ-CC 3.07 / 2.75 / 2.38; VQ-TC 2.83, 2.54, 2.54, 2.10, 2.28 at 2.0/2.5/3.0/3.5/4.0; VQ-CC 3.11, 2.94, 2.74, 2.52, 2.36; TCQ-TC 2.56, 2.32, 2.29, 2.24, 2.36, 2.13, 2.14, 2.16, 2.25, 1.94 (2.0 to 4.25). Batch 8: NF 1.55, 1.55; QTIP 0.43 / 0.39 / 0.36; NUQ-TC 2.20 / 2.00 / 1.85; NUQ-CC 1.75 / 1.70 / 1.49 (same missing-cell caveat for 1.49); VQ-TC 2.20, 1.99, 1.97, 1.65, 1.84; VQ-CC 1.88, 1.81, 1.78, 1.69, 1.69; TCQ-TC 2.04, 1.89, 1.84, 1.88, 1.93, 1.79, 1.72, 1.83, 1.89, 1.67.

### Figure 1 (p.2), LLaMA 3.1-8B, RTX 4090, B=1, Wiki2 at seq len 8192

(a) NF3 G64 with FLUTE: PPL 7.70, 2.33x. (b) TCQ-3.25: 6.48, 2.72x. (c) MSQ with Q-Palette: 6.46, 2.99x. (d) Fusion-aware MSQ: 6.39, 3.17x. Caption: 17%, 28%, 36% speedup over (a).

### Other models (Figure 5, p.24; numbers from prose pp.24-25)

- Qwen 2.5-7B: ours at 3.5 bits matches HIGGS-MSQ at 4.00; ours at 3.75 slightly better than HIGGS-MSQ at 4.25; up to 12.5% memory saving.
- LLaMA 3.1-70B: ours at 3.40 and 3.63 bits slightly better than HIGGS-MSQ at 4.00 and 4.25; up to 15% memory saving. Quantizer pool extended with NUQ 7/8 and VQ 5.5/6 bits.
- No PPL values are given in text for these.

## Calibration setup and calibration sensitivity

- **Data-free path:** no calibration set for quantization itself. Sensitivities $a_l$ use KL divergence on 128K tokens randomly generated from the model itself (App. E.1, p.21); 64K tokens for LLaMA 3.1-70B (App. G.2.1, p.24). Sequence length of these generated tokens is not stated. Per-layer error is taken from a cached Gaussian distortion table, not from the real weights.
- **Data-aware path:** QTIP's published proxy Hessians from the relax-ml HuggingFace repo, "computed using 6144 x 4096 tokens" (p.24), i.e. 6144 sequences of 4096 tokens [FROM MEMORY: this is RedPajama-based in QuIP#/QTIP; the PDF does not name the Hessian dataset]. MSQ loss terms: "linearity" uses perplexity on 1M RedPajama tokens; "actual" uses 256K RedPajama tokens (p.22).
- **Evaluation:** WikiText2 PPL at sequence length 4096 (LLaMA 2) and 8192 (LLaMA 3); zero-shot ARC-e, ARC-c, HellaSwag, PiQA, WinoGrande via lm_eval 0.4.4 (p.23).
- **Calibration-sensitivity evidence:** none as such. No sweep over number of samples, dataset, sequence length or seed. The nearest items: (i) halving sensitivity tokens to 64K for 70B "while keeping the rest unchanged" with no comparison (p.24); (ii) Table 9, linearity (1M tokens) vs actual (256K tokens) loss terms, where the gap is larger at 2 bits (6.69 vs 6.47) than 3 bits (5.38 vs 5.34); (iii) Table 5, quantizer distortion std over 32 Gaussian draws around 1e-5, which justifies using expectation but says nothing about data. The "actual" loss term is called "validation perplexity degradation" (p.9) while App. E says RedPajama tokens (p.22); no leak onto WikiText2 is indicated, but the wording is loose.

## 2 vs 3 vs 4 bits

- **4 bits:** everything is close. On 8B data-free, TCQ-4 5.92 vs QTIP 5.94 vs HIGGS-MSQ 5.91; MSQ-Mem 5.81 vs FP16 5.61 (Table 3). The benefit of fractional allocation is small.
- **3 to 3.25 bits:** allocation matters most in the reported data-free tables. 8B at 3.00: 6.78 (TCQ-3) to 6.28 (MSQ-Mem); 1B at 3.00: 12.59 to 10.51; at 3.25, 6.48 to 6.10 on 8B (Table 3). Data-aware at 3 bits the gain nearly vanishes: 5.39 to 5.34 (7B), 4.76 to 4.74 (13B) (Table 4).
- **2 bits:** no data-free 2-bit rows in Table 3. Data-free single-scheme 2-bit collapses on 8B: TCQ-2 PPL 37.95, VQ-2 5905.08 (Table 8). Fusion-aware latency-constrained MSQ at matching throughput recovers to 7.69 / 8.71 (Table 8), because it trades kernel speed from fused low-cost layers for more bits elsewhere. Data-aware at 2 bits MSQ gives the largest data-aware gain: 6.84 to 6.47 (7B), 5.62 to 5.35 (13B) (Table 4).
- Surrogate optimality gap is larger at 2.5 than 3.25 bits for every pool (Table 6): TCQ-ALL total gap 0.0294 vs 0.0168; relative to the ideal objective that is about 21% vs 33% (my arithmetic from 0.0294/0.1423 and 0.0168/0.0503), so the relative gap is actually larger at 3.25.
- Fractional step results: 2.875-bit MSQ about equal to 3.25-bit HIGGS-MSQ on 8B (p.9).

## Cross-layer / cross-block error interaction, error propagation

- The whole framework rests on the linearity theorem: loss increase is a weighted sum of independent per-layer relative errors (p.3). No cross-layer interaction terms; App. H calls these "layer-wise second-order approximations of end-to-end loss" and lists the one-shot objective as a limitation (p.26).
- The "actual" loss term (p.22) measures each layer's swap relative to a default-quantized model (TCQ-2 or TCQ-3 everywhere else), so it captures first-order interaction with a quantized background but is still additive across layers. It beats the linearity term most at 2 bits (Table 9), which is indirect evidence that additivity degrades at low rate. The paper does not draw this conclusion.
- Data-aware quantization uses block LDLQ within a layer (intra-layer error feedback, block 16 for TCQ); the PDF does not say whether Hessians are computed on quantized or full-precision upstream activations (it reuses QTIP's precomputed Hessians, so they are fixed).
- No experiment on error propagation across blocks, no per-block error curves. Figure 1 (c)/(d) visualizes per-layer, per-block bit choices, but as a colour map only.
- Fusion forces q/k/v (or up/gate) in a block to share one quantizer, which couples their bit allocation.

## Compute cost

- Sensitivities: $16\times L$ KL evaluations on 128K tokens, one-time, parallelizable (p.21). Listed as a bottleneck for large models (p.27).
- "Actual" loss term: one perplexity evaluation on 256K tokens per (layer, quantizer) pair, with the layer actually quantized (p.22). Cost not reported.
- Solver: OR-Tools SCIP, 60 s time limit (p.22). No optimality-gap report for the ILP.
- No wall-clock or GPU-hour numbers for quantization. TCQ encoding uses Viterbi as in QTIP; no timing given.
- Hardware: RTX 4090 on RunPod, EPYC 7B13, CUDA 12.4; RTX 3090 local, EPYC 7402 (p.23).

## Hidden assumptions and implementation tricks

- Gaussianity after rotation is assumed, yet rotation is one-sided: $W\to RW$ on the input side only, with per-output-channel scaling, rotation shared among layers with the same input; online rotations per block drop from 14 to 4 (p.5). No ablation of the accuracy cost of one-sided vs two-sided incoherence. Ours-TCQ-x vs data-free QTIP in Table 3 is the only indirect comparison (PPL slightly better, accuracy mixed).
- $a_l\ge0$ is assumed (p.14), justified by "pretrained weights typically represent local optima".
- Data-free err is from a Gaussian matrix, never measured on the real weights. Table 10 suggests this still works without incoherence processing in the per-group setting.
- Half-TCQ uses the b+0.5 codebook construction for both halves' LUT (p.18) and splits rows in halves with no sensitivity-aware choice of which half gets more bits.
- TCQ LUT: `quantlut_sym` from QTIP, L=16, tlut_bits 9 for b<=4, 10 at 4.5, 11 at 5.0 (p.18).
- Latency model: per-kernel latency plus a common overhead estimated from a few end-to-end `torch.compile` runs, distributed uniformly; an adjusted bias per fusion pattern (p.22). Additivity of latency is assumed.
- Bit accounting: Bits columns for Q-Palette appear to be code bits; per-channel scale overhead is not discussed. Baselines NF/HQQ at 3.25/4.02/4.25 include group-scale overhead (p.23-24).
- HIGGS numbers are copied from the HIGGS paper since no code is public; the HIGGS single-scheme entries are the best-PPL configurations and may use non-power-of-two codebooks (p.24).
- NF baseline at 4.02 has no latency number because FLUTE lacks a group-1024 kernel (p.24).
- Fig. 1 MSQ configurations are hand-picked points from the trade-off curve "that clearly improve" on the baseline (p.23).

## Findings buried in appendices

- Table 8 (p.25): data-free uniform 2-bit on LLaMA 3.1-8B is unusable (TCQ-2 PPL 37.95, VQ-2 5905.08); non-fusion latency-constrained MSQ is still 20.33 / 119.72 at the same throughput; fusion-aware reaches 7.79 / 8.93. The main text only shows the favourable curves.
- Table 10 (p.26): without incoherence processing, uniform per-group NUQ-3 gives PPL 8063.91, while MSQ over NUQ 2-8 bits at the same 3.25-bit budget gives 7.34. Mixed allocation alone rescues the no-rotation case, and Gaussian-assumed error is as good as true error (7.34 vs 7.33; 5.89 vs 5.90).
- Table 9 (p.25): the cheap linearity loss is close to the actual loss at 3 bits and gives higher accuracy there (64.3 vs 63.9), but is worse in PPL at 2 bits (6.69 vs 6.47).
- Table 6 (p.16): at integer-only pools, bit-allocation gap is identical for VQ and TCQ (0.0130 vs 0.0129; 0.0178 vs 0.0178); going to fractional TCQ cuts it about 5x (0.0023; 0.0034). After that, the remaining gap is dominated by quantizer distortion.
- Table 7 (p.19): QTIP at batch 8 is slower than FP16 (0.36-0.43x on 3090, 0.47-0.74x on 4090, simulated). CC vs TC ranking depends on GPU.
- 70B needed higher-bit quantizers (NUQ 7/8, VQ 5.5/6) because of a "broader sensitivity range" (Fig. 5 caption, p.24).

## Contradictions with other work stated in the paper

- Against HIGGS [35]: the Impact statement (p.10) says the results "challenge the misconception" that TCQ is computationally prohibitive beyond batch size 1, citing [35], and shows TCQ kernels efficient up to batch 8.
- Against QTIP's kernel practicality: QTIP supports only batch 1 and integer bitwidths (pp.2, 5, 8).
- Against learned-rotation methods (SpinQuant, DuQuant, OSTQuant, FlatQuant): characterized as weight-activation focused and calibration-dependent, hence out of scope (p.9). No numerical comparison.
- No comparison to GPTQ/GPTQ-family in experiments; GPTQ [17] is cited only as the LDLQ ancestor (p.17).

## Limitations and open questions

Stated (App. H, pp.26-27): one-shot layer-wise objective, no retraining/QAT evaluation; $O(L)$ sensitivity cost; weight-only, no activation quantization (proposed two-stage INT8-grid extension, cf. QServe [31]).

Not stated, from my reading:
- No fine-tuned or data-aware comparison beyond QTIP without fine-tuning on LLaMA 2; no data-aware LLaMA 3 numbers.
- No data-free 2-bit memory-constrained table; Fig. 4a starts at 2.25 bits.
- No seeds or variance on any PPL number.
- Accuracy cost of one-sided rotation is not isolated.
- Validity of the linearity theorem at 2 bits is not tested directly; Table 9 hints it weakens.
- ILP solved with a 60 s limit, optimality not reported.
- Whether the "validation perplexity" used for the actual loss term is disjoint from evaluation data is not spelled out beyond "RedPajama".
- $n_{li}$ noise-scale formula is ambiguous in extraction (see above).
