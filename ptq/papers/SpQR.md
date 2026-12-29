# SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression

Source file: `ptq/inbox/pdf/SpQR.pdf` (title on p.1 matches the filename).

## Bibliographic data (as printed in the PDF)

- **Title (p.1):** "SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression"
- **Authors and affiliations (p.1):** Tim Dettmers* (University of Washington, corresponding), Ruslan Svirschevski* (HSE University & Yandex), Vage Egiazarian* (HSE University & Yandex), Denis Kuznedelev* (Yandex & Skoltech), Elias Frantar (IST Austria), Saleh Ashkboos (ETH Zurich), Alexander Borzunov (HSE University & Yandex), Torsten Hoefler (ETH Zurich), Dan Alistarh (IST Austria & NeuralMagic). * = equal contribution.
- **arXiv id / date (p.1 margin stamp):** arXiv:2306.03078v1 [cs.CL], 5 Jun 2023.
- **Venue:** none printed. Appendix K (p.26) refers to "this year's call for papers", i.e. a conference submission, but no venue is named. [FROM MEMORY] published at NeurIPS 2023.
- **Code (p.1 footnote 3):** github.com/Vahe1994/SpQR; "to be integrated into" bitsandbytes.

## Read coverage

- 26 pages total; all 26 read from a pypdf text extraction (no page-marked text file existed in `inbox/text/`).
- Main text pp.1-11, references pp.11-14, table of contents p.15, Appendices A-K pp.15-26: all read.
- Figures were NOT viewed as images. Only captions, axis labels and legends came through. Anything that exists only as a plotted curve (Figures 1, 4, 6, 7, 8 and the heatmaps in Figures 2, 5, 10, 11) is reported from the surrounding prose, not from the plot.
- Extraction problems are listed under "Extraction caveats" at the end.

## Core problem

3-4 bit weight PTQ (RTN, GPTQ) still loses noticeable accuracy, most of all on 1-10B models that are the edge-deployment targets (abstract, p.1; Sec. 2, p.3). The paper quotes roughly 5.5% relative LM-loss increase for RTN-style methods and 4% for GPTQ on LLaMA-7B at 4 bits (Sec. 2, p.3). The stated goal is "near-lossless" in the MLCommons sense: at most 1% error relative to the uncompressed model (Sec. 5, p.9).

Two ideas (Sec. 1, p.2):
1. Isolate a small set (under 1%) of unstructured, high-sensitivity weights and keep them in 16-bit, stored in a CSR-like sparse matrix.
2. Use very small quantization groups (8-32 weights) and make that affordable by quantizing the per-group scales and zero-points themselves to 3 bits ("bilevel quantization").

## Mathematics

### Sensitivity definition (Sec. 3.1, p.4)

For a layer weight $W$ and calibration inputs $X$ (collected "by running them through the model up to the particular layer"), the sensitivity of weight $w_{ij}$ is

$$ s_{ij} = \min_{W'} \lVert WX - W'X \rVert_2^2 \quad \text{s.t.}\quad w'_{ij} = \mathrm{quant}(w_{ij}) \tag{1} $$

All other entries of $W'$ are free and continuous, so the measure accounts for correlated weights that can absorb the rounding error. Closed form, via the generalized Optimal Brain Surgeon framework [FSA22], with $(XX^\top)^{-1}$ the inverse Hessian:

$$ s_{ij} = \frac{\left(w_{ij} - \mathrm{quant}(w_{ij})\right)^2}{2\,(XX^\top)^{-1}_{jj}} \tag{2} $$

(The fraction bar and the $jj$ subscript were lost in extraction; the printed line reads "sij = (wij − quant(wij))2 2(XX⊤)−1". The form above is the standard OBS result [FROM MEMORY for the subscript].)

### Derivation of Eq. (2) (my reconstruction, not printed in the paper)

The objective separates over rows. For row $i$, let $\delta = w'_{i,:} - w_{i,:}$ and $H = XX^\top$. Then

$$ \min_\delta\ \tfrac12\,\delta^\top H \delta \quad \text{s.t.}\quad e_j^\top \delta = \mathrm{quant}(w_{ij}) - w_{ij}. $$

Lagrangian: $\tfrac12 \delta^\top H\delta + \lambda\,(e_j^\top\delta - c)$ with $c = \mathrm{quant}(w_{ij}) - w_{ij}$. Stationarity gives $\delta = -\lambda H^{-1} e_j$; the constraint gives $\lambda = -c / [H^{-1}]_{jj}$. Hence

$$ \delta^\star = -\frac{w_{ij} - \mathrm{quant}(w_{ij})}{[H^{-1}]_{jj}}\, H^{-1} e_j, \qquad \tfrac12\,\delta^{\star\top} H \delta^\star = \frac{(w_{ij}-\mathrm{quant}(w_{ij}))^2}{2\,[H^{-1}]_{jj}}. $$

The factor 2 in Eq. (2) corresponds to the $\tfrac12$ convention; Algorithm 1 instead sets $H := 2XX^\top$ (p.7, line 2).

### Dynamic sensitivity (Sec. 3.1, p.4)

GPTQ quantizes column by column and updates the not-yet-quantized columns. SpQR evaluates $s_{ij}$ on the fly using the inverse of the Hessian sub-block for the remaining columns, which GPTQ already computes, so sensitivity reflects the current (already-compensated) value of $w_{ij}$ at no extra cost.

### Outlier criterion (Sec. 4.1, p.6; Alg. 1 `outliers`, p.7)

A weight is an outlier if keeping it in 16-bit reduces the Eq. (2) error by at least $\tau$. In Alg. 1 this is a leave-one-out test inside a block of $\beta_1$ columns: compute the block error with all columns, then with column $i$ removed (quantizer refit without it), and select entries where $E_\text{base} - E_\text{ol} > \tau$.

### Size model (Appendix D, Eq. 3-4, pp.18-19)

$$ \bar b \simeq b_w + \frac{b_s + b_z}{\beta_1} + \frac{64}{\beta_1\beta_2} + 32\,r_o \tag{4} $$

- $b_w$ bits per weight, $b_s$/$b_z$ bits per first-level scale/zero, $\beta_1$ weight group size, $\beta_2$ statistics group size, $r_o$ outlier rate.
- $64 = 2\times(16+16)$: four 16-bit second-level scalars per $\beta_1\beta_2$ block.
- Each outlier costs about 32 bits (16-bit value + 16-bit column index; 32.03 to 32.1 bits with row pointers, Sec. 4.2, p.8).
- Worked example (p.19): $b_w=b_s=b_z=3$, $\beta_1=16$, $\beta_2=32$, 0.4% outliers gives about 3.63 bits.

## Algorithm (Alg. 1, p.7; pseudocode restated)

```
SPQR_QUANTIZE(W in R^{m x n}, X in R^{n x d}, b, beta1, beta2, tau, lambda):
    H    = 2 X X^T
    Hic  = Cholesky((H + lambda I)^{-1})
    Q = int matrix; O = {} (outliers); S = {} (statistics)
    for i in 0, beta1, 2*beta1, ..., n:                    # block of beta1 columns
        O    += outliers(W[:, i:i+beta1], Hic[block, block], tau)   # leave-one-out test
        s,z,S = fit_statistics(W[:, i:i+beta1], S, O)      # scales/zeros fit WITHOUT outliers,
                                                           # then themselves quantized (bilevel)
                                                           # and dequantized to s_hat, z_hat
        for j in i .. i+beta1:
            Q[:, j] = quantize(W[:, j], s_hat, z_hat)      # floor(M/s + z + 0.5)
            wq      = dequantize(Q[:, j], s_hat, z_hat)    # s * (Q - z)
            E[:, j] = (W[:, j] - wq) / Hic[j, j] * (1 - is_outlier(W[:, j], O))
            W[:, j:i+beta1] -= E[:, j] * Hic[j, j:i+beta1]             # in-block update
        W[:, i+beta1:] -= E[:, block] * Hic[block, i+beta1:]           # lazy update of the rest
    return Q, quantized stats (Sq,Zq,Ss,Zs,Sz,Zz), Wsparse = gather_outliers(W, O)

fit_quantizer(M, beta):  per group of beta: s = (max - min)/(2^b - 1); z = -min/s
fit_statistics:          zero out outliers; (s,z) = fit_quantizer(W, beta1);
                         quantize s and z with fit_quantizer(., beta2); return dequantized s_hat, z_hat
```

Notes on the printed algorithm:
- Lines 8 and 15 are garbled in extraction (subscripts collapsed). Line 15 as extracted reads `W:,(i+β1):n := W:,(i+β1):n − E · Hic i:(i+β1),i:(i+β1)`; the column range of `Hic` in the trailing update above is my reading of the standard GPTQ lazy update [FROM MEMORY], not the printed indices.
- Outlier positions get zero error (line 13), so their value is never rounded; they keep absorbing compensation from other columns. The stored 16-bit value is therefore "not the original weight, but a weight that was adjusted to minimize the output error" (Sec. 4.1, p.6).
- Because of that, a weight can be chosen as an outlier not because it is itself badly quantized but because GPTQ can use it to compensate for many others; the paper contrasts this with [DLBZ22] (p.6).
- Second-level quantization is done inside the loop, so GPTQ compensates for the error of quantizing the statistics as well (Sec. 4.1, p.6).

### Storage format (Sec. 4.2, pp.7-8; Figure 3, p.7)

- Example: $b_w=b_q=3$, $B_w=B_q=16$: blocks of 256 weights, a 3-bit scale and zero per 16 weights, four 16-bit scalars per block.
- Outliers sorted by row then column; 16-bit value + 16-bit column index each; one 32-bit running count per row.
- On GPU the quantized value of an outlier is kept in place and the 16-bit sparse entry is adjusted to compensate (stores the residual). Removing the in-place code would save memory on other hardware; left as future work (p.8).

## Empirical numbers

### Setup (Sec. 5, pp.8-9)

- Models: LLaMA 7/13/30/65B, Falcon 7/40B; OPT in Appendix F.
- Baselines: RTN and GPTQ, both at 4 bits only.
- Size-matched SpQR (the "under 4 bits" rows): 3-bit base, group size 8 with 3-bit first-level statistics, second-level group size 64, and as many outliers as fit under 4 bits average (p.9).
- $\tau$ chosen so the outlier share is under 1% in all evaluations (p.9).
- Near-lossless LLaMA-30B config (Appendix B, p.18): $b_w=4$, $b_s=b_z=3$, $\beta_1=\beta_2=16$, $\tau=0.1$, flags `--perchannel --fit_quantizer_without_outliers --permutation_order act_order`.
- Metrics: perplexity on WikiText2, PTB, C4; zero-shot on WinoGrande, PiQA, HellaSwag, ARC-easy, ARC-challenge via LM Evaluation Harness.

### Table 1 (p.9): LLaMA perplexity (Wiki2 / C4 / PTB)

| Size | Method | Avg bits | Wiki2 | C4 | PTB |
|---|---|---|---|---|---|
| 7B | fp16 | 16.00 | 5.68 | 7.08 | 8.80 |
| 7B | SpQR | 4.63 | 5.73 | 7.13 | 8.88 |
| 7B | RTN | 4 | 6.43 | 7.93 | 10.30 |
| 7B | GPTQ | 4 | 6.13 | 7.43 | 9.27 |
| 7B | SpQR | 3.94 | 5.87 | 7.28 | 9.07 |
| 13B | fp16 | 16.00 | 5.09 | 6.61 | 8.07 |
| 13B | SpQR | 4.63 | 5.13 | 6.64 | 8.13 |
| 13B | RTN | 4 | 5.55 | 6.98 | 8.65 |
| 13B | GPTQ | 4 | 5.40 | 6.84 | 8.44 |
| 13B | SpQR | 3.96 | 5.22 | 6.72 | 8.22 |
| 30B | fp16 | 16.00 | 4.10 | 5.98 | 7.30 |
| 30B | SpQR | 4.69 | 4.14 | 6.01 | 7.33 |
| 30B | RTN | 4 | 4.57 | 6.34 | 7.75 |
| 30B | GPTQ | 4 | 4.48 | 6.20 | 7.54 |
| 30B | SpQR | 3.89 | 4.25 | 6.08 | 7.38 |
| 65B | fp16 | 16.00 | 3.53 | 5.62 | 6.91 |
| 65B | SpQR | 4.71 | 3.57 | 5.64 | 6.93 |
| 65B | RTN | 4 | 3.87 | 5.85 | 7.17 |
| 65B | GPTQ | 4 | 3.83 | 5.80 | 7.07 |
| 65B | SpQR | 3.90 | 3.68 | 5.70 | 6.99 |

Relative Wiki2 increases computed by me from the rounded table values (not printed):
- 7B: SpQR 4.63b +0.9%, SpQR 3.94b +3.3%, GPTQ 4b +7.9%, RTN 4b +13.2%.
- 65B: SpQR 4.71b +1.1%, SpQR 3.90b +4.2%, GPTQ 4b +8.5%.
- The 65B near-lossless row is slightly over 1% on Wiki2 when computed from the two-decimal figures (3.57 vs 3.53), although the caption claims "within 1%". Could be rounding.

### Table 2 (p.10): Falcon perplexity

| Size | Method | Avg bits | Wiki2 | C4 | PTB |
|---|---|---|---|---|---|
| 7B | fp16 | 16.00 | 6.59 | 9.50 | 9.90 |
| 7B | SpQR | 4.44 | 6.64 | 9.58 | 9.97 |
| 7B | RTN | 4 | 8.73 | 12.56 | 13.76 |
| 7B | GPTQ | 4 | 6.91 | 9.93 | 10.33 |
| 7B | SpQR | 3.92 | 6.74 | 9.70 | "19.114" (see caveat) |
| 40B | fp16 | 16.00 | 5.23 | 7.76 | 7.83 |
| 40B | SpQR | 4.46 | 5.26 | 7.79 | 7.86 |
| 40B | RTN | 4 | 6.52 | 9.76 | 10.63 |
| 40B | GPTQ | 4 | 5.36 | 7.95 | 8.01 |
| 40B | SpQR | 3.90 | 5.29 | 7.85 | 7.91 |

Caveat: the Falcon-7B SpQR 3.92-bit PTB cell extracts as "19.114". Every other cell has two decimals, so this is probably a value followed by a footnote marker "4", or a typo; no footnote 4 text was extracted. Do not cite this cell without checking the PDF visually.

### Table 3 (p.10): ablations, LLaMA-65B (Wiki2 / C4 / PTB / avg bits)

| Name | Wiki2 | C4 | PTB | Avg bits |
|---|---|---|---|---|
| Uncompressed | 3.53 | 5.62 | 6.91 | 16 |
| GPTQ (4 bit) | 3.83 | 5.80 | 7.07 | 4 |
| 3-bit statistics | 3.74 | 5.73 | 7.02 | 3.63 |
| 16-bit statistics | 3.84 | 5.83 | 7.12 | 3.67 |
| Round zero | 3.75 | 5.76 | 7.01 | 3.63 |
| w/o act order | 3.74 | 5.76 | 7.05 | 3.63 |

- No outliers in the first two SpQR rows (p.9).
- Bilevel 3-bit SpQR with no outliers at 3.63 bits already beats 4-bit GPTQ (3.74 vs 3.83 on Wiki2).
- "Round zero" = integer 3-bit zero-point; "w/o act order" = without GPTQ's activation-order column permutation.

### Figure 4 (p.10): outlier types, LLaMA-65B, Wiki2

Three curves versus outlier rate (0-4%): unstructured (SpQR), whole rows chosen by MSE, and the column criterion of Dettmers et al. Prose (p.10): unstructured outliers reduce perplexity "significantly faster" than the other two even after accounting for memory. No numbers extractable from the plot.

### Table 4 (p.11): inference speed, tokens/s, batch 1, single A100

| Setting | fp16 7B/13B/30B/65B | SpQR (PyTorch sparse) | SpQR (optimized) |
|---|---|---|---|
| from scratch | 47±2.3 / 37±0.8 / 19±1.1 / OOM | 30±2.2 / 24±1.2 / 8.8±0.4 / OOM | 57±2.4 / 44±0.5 / 22±0.9 / 12±0.6 |
| 1024-token prefix | 46±2.4 / 31±0.9 / 17±0.8 / OOM | 27±1.6 / 21±1.1 / 6.5±0.7 / OOM | 55±2.1 / 37±0.8 / 22±1.3 / 11±0.6 |

Generating 100 tokens in both settings (p.10).

### Table 5 (p.19, Appendix C): group-size grid, LLaMA-65B, 3-bit weights and statistics

Rows are $\beta_1$, columns are $\beta_2$ (verified against Eq. 4: $\beta_1=\beta_2=4$ gives 8.5 bits, $\beta_1=\beta_2=16$ gives 3.625).

Average bits:

| β1 \ β2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| 4 | 8.5 | 6.5 | 5.5 | 5 | 4.75 | 4.625 |
| 8 | 5.75 | 4.75 | 4.25 | 4 | 3.875 | 3.813 |
| 16 | 4.375 | 3.875 | 3.625 | 3.5 | 3.438 | 3.406 |
| 32 | 3.688 | 3.438 | 3.313 | 3.25 | 3.219 | 3.203 |
| 64 | 3.344 | 3.219 | 3.156 | 3.125 | 3.109 | 3.102 |
| 128 | 3.172 | 3.109 | 3.078 | 3.063 | 3.055 | 3.051 |

WikiText2 perplexity (fp16 3.53):

| β1 \ β2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| 4 | 3.581 | 3.628 | 3.715 | 3.822 | 4.003 | 4.23 |
| 8 | 3.625 | 3.64 | 3.649 | 3.666 | 3.688 | 3.713 |
| 16 | 3.701 | 3.71 | 3.728 | 3.726 | 3.739 | 3.741 |
| 32 | 3.803 | 3.797 | 3.812 | 3.812 | 3.815 | 3.85 |
| 64 | 3.884 | 3.901 | 3.907 | 3.899 | 3.928 | 3.926 |
| 128 | 3.982 | 3.994 | 4.005 | 3.992 | 4.017 | 4.013 |

C4 perplexity (fp16 5.62):

| β1 \ β2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| 4 | 5.652 | 5.674 | 5.718 | 5.796 | 5.919 | 6.119 |
| 8 | 5.683 | 5.688 | 5.696 | 5.703 | 5.709 | 5.718 |
| 16 | 5.735 | 5.735 | 5.735 | 5.738 | 5.741 | 5.749 |
| 32 | 5.793 | 5.789 | 5.792 | 5.796 | 5.794 | 5.802 |
| 64 | 5.857 | 5.859 | 5.858 | 5.866 | 5.863 | 5.866 |
| 128 | 5.932 | 5.931 | 5.935 | 5.939 | 5.944 | 5.936 |

PTB perplexity (fp16 6.91):

| β1 \ β2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| 4 | 6.934 | 6.965 | 7.001 | 7.054 | 7.194 | 7.395 |
| 8 | 6.962 | 6.98 | 6.991 | 6.99 | 6.979 | 7.029 |
| 16 | 7.018 | 7.013 | 7.015 | 7.016 | 7.012 | 7.03 |
| 32 | 7.042 | 7.053 | 7.083 | 7.043 | 7.069 | 7.083 |
| 64 | 7.084 | 7.129 | 7.137 | 7.118 | 7.137 | 7.12 |
| 128 | 7.185 | 7.197 | 7.232 | 7.234 | 7.217 | 7.199 |

Reading (mine): $\beta_1$ dominates; perplexity is nearly flat in $\beta_2$ for $\beta_1 \ge 8$. The exception is $\beta_1=4$, where large $\beta_2$ hurts badly (3.581 at $\beta_2=4$ to 4.23 at $\beta_2=128$ on Wiki2), i.e. the 3-bit second-level quantizer breaks down when it has to cover many very small groups. No outliers appear to be used in this grid (the bit counts match Eq. 4 with $r_o=0$).

### Table 6 (p.20, Appendix F): OPT perplexity (Wiki2 / C4 / PTB)

| Size | Method | Avg bits | Wiki2 | C4 | PTB |
|---|---|---|---|---|---|
| 6.7B | fp16 | 16.00 | 10.86 | 11.74 | 13.09 |
| 6.7B | SpQR | 4.27 | 10.81 | 11.88 | 13.17 |
| 6.7B | RTN | 4 | 12.10 | 13.38 | 16.09 |
| 6.7B | GPTQ | 4 | 11.39 | 12.15 | 13.80 |
| 6.7B | SpQR | 3.94 | 11.04 | 11.98 | 13.33 |
| 13B | fp16 | 16.00 | 10.12 | 11.20 | 12.34 |
| 13B | SpQR | 4.27 | 10.22 | 11.27 | 12.41 |
| 13B | RTN | 4 | 11.32 | 12.35 | 15.4 |
| 13B | GPTQ | 4 | 10.31 | 11.36 | 12.58 |
| 13B | SpQR | 3.93 | 10.28 | 11.34 | 12.52 |
| 30B | fp16 | 16.00 | 9.56 | 10.69 | 11.84 |
| 30B | SpQR | 4.26 | 9.50 | 10.73 | 11.88 |
| 30B | RTN | 4 | 10.97 | 11.90 | 14.17 |
| 30B | GPTQ | 4 | 9.63 | 10.80 | 11.98 |
| 30B | SpQR | 3.94 | 9.54 | 10.78 | 11.93 |
| 66B | fp16 | 16.00 | 9.33 | 10.28 | 11.36 |
| 66B | SpQR | 4.23 | 9.37 | 10.32 | 11.40 |
| 66B | RTN | 4 | 110 | 249 | 274 |
| 66B | GPTQ | 4 | 9.55 | 10.50 | 11.58 |
| 66B | SpQR | 3.91 | 9.32 | 10.35 | 11.43 |

Notes (mine): on OPT the gap between GPTQ and SpQR is much smaller than on LLaMA (e.g. 13B Wiki2 10.31 vs 10.28). OPT-6.7B SpQR 4.27b on C4 is +1.2% from the rounded values (11.88 vs 11.74), above the "within 1%" claim in the caption. RTN collapses on OPT-66B.

### Table 7 (p.21, Appendix F): LLaMA zero-shot (WinoGrande / PiQA / HellaSwag / ARC-e / ARC-c / Avg)

| Size | Method | Avg bits | Wino | PiQA | Hella | ARC-e | ARC-c | Avg |
|---|---|---|---|---|---|---|---|---|
| 7B | fp16 | 16.00 | 67.09 | 78.32 | 56.41 | 67.38 | 38.23 | 61.492 |
| 7B | SpQR | 4.63 | 67.48 | 78.45 | 56.01 | 67.13 | 38.23 | 61.460 |
| 7B | RTN | 4 | 64.72 | 76.44 | 53.49 | 63.51 | 36.60 | 58.952 |
| 7B | GPTQ | 4 | 65.35 | 77.58 | 54.99 | 63.55 | 36.35 | 59.564 |
| 7B | SpQR | 3.45 | 67.48 | 78.13 | 55.27 | 65.87 | 38.05 | 60.960 |
| 13B | fp16 | 16.00 | 70.09 | 78.89 | 59.11 | 74.54 | 43.94 | 65.314 |
| 13B | SpQR | 4.63 | 69.77 | 78.94 | 59.02 | 74.37 | 43.17 | 65.054 |
| 13B | RTN | 4 | 69.61 | 78.24 | 57.34 | 72.56 | 42.58 | 64.066 |
| 13B | GPTQ | 4 | 69.06 | 78.40 | 58.04 | 73.23 | 43.26 | 64.398 |
| 13B | SpQR | 3.45 | 68.90 | 78.73 | 58.22 | 73.27 | 42.75 | 64.374 |
| 30B | fp16 | 16.00 | 72.93 | 80.96 | 62.66 | 75.34 | 46.76 | 67.730 |
| 30B | SpQR | 4.69 | 72.93 | 81.01 | 62.50 | 76.05 | 47.18 | 67.934 |
| 30B | RTN | 4 | 72.06 | 79.05 | 60.61 | 70.66 | 42.24 | 64.924 |
| 30B | GPTQ | 4 | 72.61 | 79.92 | 61.07 | 71.8 | 44.28 | 65.936 |
| 30B | SpQR | 3.49 | 73.32 | 80.47 | 61.96 | 74.75 | 46.93 | 67.486 |
| 65B | fp16 | 16.00 | 77.43 | 81.50 | 63.95 | 75.17 | 47.10 | 69.030 |
| 65B | SpQR | 4.71 | 76.95 | 81.56 | 63.76 | 75.25 | 46.93 | 68.890 |
| 65B | RTN | 4 | 75.14 | 81.45 | 62.79 | 72.64 | 44.97 | 67.398 |
| 65B | GPTQ | 4 | 75.85 | 80.79 | 62.91 | 74.20 | 46.59 | 68.068 |
| 65B | SpQR | 3.52 | 76.09 | 81.18 | 63.54 | 74.37 | 45.05 | 68.046 |

The low-bit SpQR rows here use 3.45-3.52 bits, NOT the 3.89-3.96-bit configurations of Table 1. The zero-shot and perplexity "under 4-bit" SpQR rows are therefore different configurations; the paper does not comment on this.

### Table 8 (p.21, Appendix F): Falcon zero-shot

| Size | Method | Avg bits | Wino | PiQA | Hella | ARC-e | ARC-c | Avg |
|---|---|---|---|---|---|---|---|---|
| 7B | fp16 | 16.00 | 67.32 | 79.49 | 57.77 | 74.71 | 40.10 (extracted as "40.1 0") | 63.878 |
| 7B | SpQR | 4.44 | 67.09 | 79.16 | 57.21 | 73.86 | 38.99 | 63.262 |
| 7B | RTN | 4.00 | 65.51 | 77.37 | 51.86 | 68.69 | 33.7 | 59.426 |
| 7B | GPTQ | 4.00 | 66.38 | 79.11 | 56.68 | 73.15 | 38.48 | 62.760 |
| 7B | SpQR | 3.49 | 67.88 | 79.54 | 57.08 | 74.03 | 39.08 | 63.522 |
| 40B | fp16 | 16.00 | 76.62 | 82.32 | 64.06 | 82.03 | 50.26 | 71.058 |
| 40B | SpQR | 4.46 | 76.48 | 82.1 | 63.8 | 81.78 | 50.77 | 70.986 |
| 40B | RTN | 4.00 | 75.69 | 80.30 | 60.52 | 79.92 | 49.83 | 69.252 |
| 40B | GPTQ | 4.00 | 75.93 | 81.23 | 63.05 | 80.85 | 50.00 | 70.212 |
| 40B | SpQR | 3.45 | 76.32 | 81.77 | 63.70 | 81.10 | 49.83 | 70.544 |

Oddity: on Falcon-7B the 3.49-bit SpQR average (63.522) is higher than the 4.44-bit SpQR average (63.262), which suggests these zero-shot differences are within noise.

### Table 9 (p.22, Appendix G): model choice per memory budget

iPhone13 4 GiB: 7B at ≤3.5 bits; iPhone14 6 GiB: 7B at about 4.5 or 13B at ≤3.5; laptop 8 GiB: 13B ≤4; RTX4070 10-12 GiB: "14B" (sic, presumably 13B) about 4.5; RTX4080 16 GiB: 30B ≤4; RTX4090 24 GiB: 30B about 4.5; V100 32 GiB: 65B ≤3.5; A6000 48 GiB: 65B about 4.5.

## Calibration setup and calibration sensitivity

- **Sensitivity analysis (Sec. 3.2, p.4):** GPTQ 3-bit without grouping on LLaMA-65B, calibration on C4, error estimated on "128 sequences of 2048 tokens each".
- **Main experiments (Sec. 5, p.8):** LLaMA calibrated on RedPajama, Falcon on RefinedWeb, described as public replicas of the respective training data. The number of calibration samples and sequence length for the main experiments are NOT stated anywhere in the PDF. [FROM MEMORY] the released code uses 128 sequences of 2048 tokens.
- **OPT (Appendix F):** calibration data not stated.
- **Calibration-sensitivity evidence:** none. No ablation over calibration dataset, sample count or sequence length.
- The switch from C4 (GPTQ's default) to training-distribution replicas is not ablated. It is unclear whether the GPTQ baselines in Tables 1/2/6 were re-run with the same RedPajama/RefinedWeb calibration data; the paper only says the same act-order heuristic was used in the GPTQ baseline "to ensure a fair comparison" (p.10). Worth checking: C4 perplexity is no longer an in-distribution-calibration metric for SpQR here in the way it is for stock GPTQ.
- **Seed sensitivity (Appendix H, p.22):** LLaMA-65B, $b_w=b_z=b_s=3$, $\beta_1=\beta_2=16$ (3.625 bits), "5 random seeds (0-5)" (sic): 3.75 ± 0.003 (Wiki2), 7.03 ± 0.01 (PTB), 5.75 ± 0.00086 (C4). Main results use a single fixed seed. The seed presumably controls calibration sampling, so this is the only (indirect) evidence on calibration-sample variance, and only for the 65B model.

## 2 vs 3 vs 4 bits

- **4-bit base (near-lossless rows, 4.23-4.71 avg bits):** about 1% or less perplexity increase across LLaMA, Falcon, OPT (Tables 1, 2, 6).
- **3-bit base (3.89-3.96 avg bits):** clearly not lossless (LLaMA-7B Wiki2 5.87 vs 5.68; 65B 3.68 vs 3.53), but beats 4-bit GPTQ at equal or lower size on every LLaMA/Falcon row. The paper's phrasing: at about 4 bits SpQR "halves the error relative to the 16-bit baseline compared to GPTQ" and the SpQR-GPTQ gap is as large as the GPTQ-RTN gap (p.9).
- **3-bit base, no outliers (3.63 bits):** 3.74 Wiki2 on 65B, still better than 4-bit GPTQ at 3.83 (Table 3).
- **2-bit:** appears only as the `wb=2` marker series in Figure 8 (p.20, perplexity vs average bits for LLaMA-65B presumably; model not stated in the caption). No 2-bit numbers in any table, and the values are not recoverable from extracted text. The y-axis of Figure 8 tops out at 5.25.
- **Design guidance across bit-widths (Appendix E, p.19):** small groups and a small outlier share help a lot but with diminishing returns once the extra budget reaches roughly 0.1-0.5 bits per parameter; beyond that it is "better to store weights in higher precision" than to keep low precision with tiny groups or many outliers. Optimal outlier fraction 0.2-0.5% depending on model and group size.
- **Baselines exist only at 4 bits.** There is no 3-bit or 2-bit GPTQ/RTN comparison in the perplexity tables, so the paper gives no like-for-like evidence about how the SpQR advantage scales as bits go down.
- Sec. 6 (p.11) mentions a "3.36 bits" operating point with "even better quality-size-tradeoff"; no table reports a 3.36-bit configuration.

## Cross-layer / cross-block error and error propagation

The paper is strictly layer-wise (L2 output error per linear layer) and does not model cross-layer interaction. What it does say:

- Motivation: generation is sequential, so "small relative errors can accumulate and lead to severely corrupted outputs" (Sec. 1, p.2). This is about token-level accumulation, not layer-level, and is not measured.
- Calibration inputs for a layer are "collected by running them through the model up to the particular layer" (Sec. 3.1, p.4). The paper does not say whether the preceding layers are already quantized when inputs are collected. [FROM MEMORY] GPTQ-style code propagates through already-quantized blocks.
- **Within-layer error accumulation (Sec. 3.2 p.5; Appendix A p.17; Figure 6 p.17):** unstructured outliers are more frequent in columns with the largest input index. Attributed to GPTQ's left-to-right column order: the rightmost columns absorb accumulated compensation error and have the least room to compensate their own. The effect disappears when the quantization order is shuffled, and is "most pronounced in the earlier layers, where the quantization error is smaller overall". Figure 6 histogram compares the first 100 and last 100 columns of layer 79 `mlp.up`.
- **Depth dependence (Sec. 3.2 p.4; Appendix A pp.17-18; Figure 7 p.17):** more sensitive outliers in deeper layers; first layers have lower OBC error; the first and last few layers behave qualitatively differently. The paper cautions that absolute error "means little by itself" because input/output variance differs per layer (p.18).
- **Cross-layer link in outlier structure (Sec. 2, p.3):** input-feature outliers of the current layer are correlated with hidden-unit (row) outliers in the previous layer's weights, but "there is not a strict correspondence". This is the paper's argument for an unstructured format over column-structured ones.
- Group-size interaction (Appendix A pp.15-16, Figure 5): with group size 128 a high-variance input feature inflates sensitivity for an 8192 × 128 group; with per-row statistics the error spreads across entire rows.

## Sensitivity-structure findings (Sec. 3.2, pp.4-5; Figure 2, p.5)

Observed on LLaMA-65B, 3-bit GPTQ:
- Row outliers (full or partial rows; some partial rows align with subsets of attention heads).
- Column outliers, tied to the "outlier feature" phenomenon of LLM.int8().
- Sensitive attention heads: stripes of width 128; horizontal in Q/K, vertical in O, absent in V and MLP.
- Rotary-embedding pattern with period 64; low-frequency dimensions are more sensitive. Appendix A (p.17) explicitly labels the explanation "an educated guess".
- Unstructured outliers.
- "In some cases, 1% of the weights account for over 75% of the total quantization error" (Sec. 4.1, p.6).

## Compute cost

- Quantization: about 4.5 hours for LLaMA-65B on an "NVIDIA A100", about 6 hours on an A6000 (Sec. 5, p.9).
- Sensitivity computation reuses GPTQ's inverse-Hessian Cholesky and is claimed to add no overhead (Sec. 3.1, p.4). The leave-one-out outlier search inside each block is extra work whose cost is not quantified.
- Inference: Table 4 above. Custom sparse kernel gives 20-30% speedup over fp16 (p.10); PyTorch/cuSPARSE sparse is slower than fp16.

## Hidden assumptions and implementation tricks

- Quantizer statistics are fit with outliers excluded (`--fit_quantizer_without_outliers`), which shrinks min-max ranges (Sec. 4.1, p.6).
- The min-max quantizer does not force the range to include zero (standard GPTQ/OBQ quantizers require max ≥ 0 ≥ min); helps with small groups (p.6).
- Zero-points are non-integer as a by-product of quantizing statistics; forcing integer 3-bit zero-points costs a little (Table 3 "Round zero").
- GPTQ `act_order` permutation is used (Table 3: small gain).
- $\tau$ tuned by binary search in [0.1, 1.0] with minimum step 0.05; most configurations use $\tau$ between 0.1 and 0.45 (Appendix B, p.18). The realised outlier count depends on all other hyperparameters.
- Hessian damping $\lambda$ is an input in Alg. 1; its value is not stated.
- Equal average bits is the fairness criterion, but SpQR's bit accounting covers only linear projections (Appendix D) and the format needs custom kernels.
- GPU storage keeps the quantized code for outlier positions, so the outlier cost is slightly higher than strictly necessary.
- All quantization is weight-only; activations stay 16-bit.

## Findings buried in appendices

- Table 5: $\beta_1$ matters far more than $\beta_2$, except at $\beta_1=4$ (Appendix C).
- Outlier fraction optimum is 0.2-0.5%, well under the 1% cap mentioned in the main text (Appendix E).
- Zero-shot tables use lower-bit SpQR configs (3.45-3.52) than the perplexity tables (Appendix F).
- Seed variance is tiny for 65B (Appendix H).
- Generative samples (Appendix I, Figure 9, p.23): four prompts, greedy decoding, LLaMA-65B; SpQR continuations match fp16 for longer prefixes than RTN 4-bit. Qualitative only.
- Appendix K: ChatGPT and Claude+ were used for LaTeX/TikZ, table design, some prompts in Appendix I, and "to produce possible formulations for the outlier criterion in Alg. 1".
- Rightmost-column error accumulation disappears under shuffled order (Appendix A).

## Contradictions with other work that the paper states

- Small groups: Yao et al. [YLW+23] "explicitly recommends against small groups" because statistics overhead outweighs the precision gain; SpQR argues the opposite once the statistics are themselves quantized (Sec. 4.1, p.6).
- Outlier structure: prior work (LLM.int8() [DLBZ22], SmoothQuant [XLS+22]) exploits column-structured input-feature outliers; SpQR claims weight-sensitivity outliers are only partially structured, so column-only schemes are insufficient (Sec. 2, p.3; Figure 4).
- Outlier definition: unlike [DLBZ22], an outlier here need not be individually error-prone; it can be chosen because it is useful as a compensation sink (Sec. 4.1, p.6).
- "4-bit is optimal" [DZ22] is restated as holding for RTN-based methods; data-aware methods can go lower (Sec. 2, p.3).

## Internal inconsistencies (my observations)

- Speedup: abstract says 15% for a 33B model on a 24 GB GPU; Sec. 1 says 20-30%; Sec. 5 says about 20-30%.
- Compression: abstract says memory gains "more than 4x"; Sec. 1 says "about 3.4x or more".
- Table 3 description (p.9): the "16-bit statistics" row is first described as group size 48 with 16-bit statistics, then as "group size 16 with 16-bit statistics".
- Sec. 6 cites "less than 4.75 bits" and "3.36 bits"; tables show a maximum of 4.71 and no 3.36 configuration.
- Ablation criterion for column outliers is cited as [DZ22] (p.9-10), while Figure 4's legend says "Dettmers et.al" and the related-work discussion attributes column outliers to [DLBZ22].
- PiQA is cited as [TP03] "an algebra for querying protein data sets", a wrong reference.
- "NVIDIA A100" and Table 9 "14B" look like typos.
- "within 1%" captions vs LLaMA-65B Wiki2 (+1.1%) and OPT-6.7B C4 (+1.2%) computed from rounded values.

## Limitations and open questions

Stated by the paper (Sec. 6, p.11):
- Generative quality is not evaluated, only perplexity and zero-shot accuracy.
- Sparse and dense quantized matmuls are not fused.
- Outlier storage could be reduced by grouping outliers; in-place quantized copies of outliers could be removed on other hardware (Sec. 4.2, p.8).

Mine:
- No calibration ablation of any kind; main-experiment sample count not stated; unclear whether baselines share the calibration data.
- No baselines below 4 bits; 2-bit evidence is a single unlabelled scatter.
- Layer-wise objective only; no treatment of how layer errors compose across blocks.
- Sensitivity analysis is on LLaMA-65B only; whether the structure holds for small models (the stated target) is not shown.
- Outlier selection is greedy and order-dependent (the paper itself notes order-induced artefacts in sensitivity).
- No activation quantization.

## Extraction caveats

- Eq. (2), Eq. (3), Eq. (4) and several lines of Alg. 1 lost fraction bars and subscripts; reconstructed as noted.
- Table 2, Falcon-7B SpQR 3.92b PTB cell reads "19.114" (ambiguous).
- Table 8, Falcon-7B fp16 ARC-challenge reads "40.1 0".
- Table 7 rows are transcribed in printed order; row labels inferred from the repeating fp16 / SpQR / RTN / GPTQ / SpQR pattern, which the extraction preserves.
- All figures: captions and axis text only.
