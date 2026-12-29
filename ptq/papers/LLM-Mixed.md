# QUIK: Towards End-to-End 4-Bit Inference on Generative Large Language Models

**File:** `ptq/inbox/pdf/LLM-Mixed.pdf`

**Filename check:** the PDF is NOT titled "LLM-Mixed". Page 1 title is "QUIK: Towards End-to-End 4-Bit Inference on Generative Large Language Models". The filename looks like a nickname for the content (a mixed-precision INT4 / INT8 / FP16 weight+activation scheme), so it is plausibly the intended paper, but the ledger should index it as QUIK.

- **Authors (p1):** Saleh Ashkboos*, Ilia Markov*, Elias Frantar, Tingxuan Zhong, Xingchen Wang, Jie Ren, Torsten Hoefler, Dan Alistarh (* equal contribution)
- **Affiliations (p1):** ETH Zurich; Institute of Science and Technology Austria; Xidian University; KAUST; Neural Magic, Inc.
- **Venue/date (p1):** "Accepted to the 3rd NeurIPS Workshop on Efficient Natural Language and Speech Processing (ENLSP), 2023."
- **arXiv (p1 margin):** arXiv:2310.09259v2 [cs.LG], 2 Nov 2023
- **Code (p1):** https://github.com/IST-DASLab/QUIK

## Read coverage

16 pages total, all read from a pypdf text extraction: main text pp1-10, references pp11-12, appendices A-I pp13-16. Figures were read only through captions and whatever axis/annotation text the extraction kept; no plot values were read off curves. Tables 3, 9, 10 and 14 extracted with rows run together; the numbers below are as printed but row/column assignment in those tables was reconstructed from order (flagged where it matters).

## Core problem

Weight-only quantization (GPTQ, AWQ, etc.) reduces memory traffic and so helps the memory-bound one-token-at-a-time case, but does not reduce compute; it does nothing for compute-bound cases (prompt prefill, batched inference) and even adds dequantization overhead (p2, Sec. 2). To use GPU INT4/INT8 tensor cores, both weights and activations must be in the same low-precision type (p3). Prior joint W+A work is either 8-bit only (SmoothQuant, LLM.int8()) or loses a lot of accuracy at 4 bits (RPTQ, OmniQuant) (p1). QUIK aims at W4A4 for most linear-layer compute with real GPU kernels and real end-to-end speedup.

Motivating measurements:
- Roofline (Fig. 2, p2): for one LLM-size MatMul, 1 and 16 tokens are memory-bound; 128 to 1024 tokens are compute-bound. (The caption says an 8K x 8K matrix in FP32; the body text says an 11K x 4K layer, the LLaMA-7B MLP. The paper is inconsistent here.)
- Ideal MatMul throughput on RTX 3090 (Fig. 3, p3): INT8 slightly more than 2x FP16; INT4 almost 2x INT8.

## Method

### Outlier-aware GPTQ (Sec. 3.2, Fig. 4, pp3-4)

Linear layer is $Y = XW^\top + b$. Observation: an outlier feature (column of $X$ with large magnitude, up to 100x larger, p3) always multiplies the same column of $W$. The outlier feature set is taken to be fixed per layer across datasets (cited to SmoothQuant), so it is found offline.

1. Pick outlier feature indices per layer: columns of $X$ with largest $\ell_\infty$ norm over a calibration set (p4).
2. Permute those columns of $W$ (and the matching input features, and the Hessian) to the end.
3. Run GPTQ over the non-outlier columns only; outlier columns stay FP16. GPTQ pushes its compensation updates rightwards, so the accumulated error lands in the FP16 columns, which absorb it without being rounded.
4. Weight clipping: linear search over clipping thresholds on squared error (p4, p5).

Claimed benefits (p4): (1) quantization error is aggregated into columns that are never quantized; (2) potential weight outliers are removed from the 4-bit scale range.

[FROM MEMORY] The GPTQ layer objective is not printed in this paper. It is $\min_{\hat W}\lVert XW^\top - X\hat W^\top\rVert_F^2$ with $H = 2X^\top X$; after quantizing column $q$, remaining columns are updated by $\delta = -\frac{w_q - \hat w_q}{[H^{-1}]_{qq}}\,[H^{-1}]_{q,:}$. Under QUIK the column order is forced so that the FP16 outlier columns are last and receive every update but are never rounded.

### Sensitivity-based partial quantization (p4, p10)

LLaMA-2 MLP: Down-Proj input is the Hadamard product of Up-Proj output and SiLU(Gate-Proj output), giving much larger input variance (Fig. 10, p9). So Down-Proj (LLaMA-2) and FC2 (Falcon) are run at W8A8 with proportionally more outliers (896 for Down-Proj vs 256 elsewhere on LLaMA2-70B, Fig. 11 caption p9; "more than 600" p8; "3.5x times more" p10). The paper notes Li et al. 2023 (FPTQ) reached a similar observation.

### Quantizers (Sec. 3.3, p4)

- Weights: symmetric, scale only, per output channel, offline.
- Activations: asymmetric (scale and zero point), per token, dynamic at runtime from per-token min/max.

### Dequantization math (Eq. 1, p4, plus Algorithm 1, p5)

The paper prints only Eq. 1:

$$y = \sum_i w_i (x_i + z) = \sum_i w_i x_i + z\sum_i w_i .$$

Filling in the steps from Algorithm 1 (the scale formula itself is not printed; this is my reconstruction of what lines 15 and 24-27 imply). Let $h$ = halfRange $= 2^{b-1}$, $s_x$ the per-token scale, $z$ the per-token zero (the min). Quantization stores

$$q_i = \frac{x_i - z}{s_x} - h \quad\Rightarrow\quad x_i \approx s_x q_i + (z + h s_x).$$

With $w_i \approx s_w \hat w_i$ (per output row):

$$y = \sum_i w_i x_i \approx s_x s_w \sum_i \hat w_i q_i \;+\; (z + h s_x)\cdot \underbrace{s_w\sum_i \hat w_i}_{\text{wReduced}} .$$

The first term is the INT MatMul result (accumulated in INT32) times both scales (line 24); the second is the precomputed row sum times a per-token shift (lines 25-26). The final output adds the FP16 outlier MatMul:

$$Y = \mathrm{deq}\big(X_Q^{\text{int}} \hat W_Q^\top\big) + X_{FP} W_{FP}^\top .$$

Note: line numbers quoted in the body text (p4: "line 12", "line 14", "line 22", "lines 23-24") are off by one or two relative to the printed Algorithm 1.

### Algorithm (offline part reconstructed from Sec. 3.2 and Sec. 4; runtime part is Algorithm 1, p5)

```
# offline, per linear layer
idx      = top-k features of X by l_inf norm on 512 Pile sentences   # k=256 typ.
perm     = [non-outlier cols..., idx]
W, H     = W[:, perm], H[perm][:, perm]          # H from 128 x 2048-token C4 samples
clip     = linear search over thresholds minimising squared error
W_int    = GPTQ(W[:, :-k], H, bits=4 or 8, symmetric per-row scale, clip)
           # error compensation flows into W[:, -k:], kept FP16
wReduced = row sums of quantized weights (with scale)

# runtime (Algorithm 1)
QUIK_Matmul(wInt, wFP, x, FPindices, scaleWeight, wReduced):
    xFP, xQ                   = split(x, FPindices)
    xInt, zeroAct, scaleAct   = Quantization(xQ)       # per-token min/max
    resultFP                  = FPmatmul(xFP, wFP)
    resultInt                 = INTmatmul(xInt, wInt)  # CUTLASS, INT32 accum
    return Dequantization(resultInt, zeroAct, scaleAct, scaleWeight, wReduced) + resultFP

Quantization(dataFP):   out = pack((elem - zeroAct)/scaleAct - halfRange)
Dequantization(...):    x = elem*scaleAct*scaleWeight
                        shift = (zeroAct + halfRange*scaleAct) * wReduced
                        out = x + shift
```

### Kernel optimisations (Sec. 3.4, p5; Fig. 6, p6)

- Quantization fusion: one CUDA block per group of input rows doing reduction (min/max over non-outliers), quantization, and outlier move; removes two read passes and one write pass.
- Rows per CUDA block tuned per matrix size (usually 8 to 32): up to 30% faster quantization.
- Dequantization in a custom CUTLASS epilogue before the global-memory commit, accumulated straight into the outlier MatMul result.
- Effect: fused quantization up to 40% throughput gain; epilogue a further 10%; almost 2x end-to-end on small matrices (p5).

## Calibration setup (p5, Sec. 4 "General setup")

- Outlier index extraction: 512 random sentences from the Pile (following SmoothQuant).
- GPTQ weight quantization: 128 random samples, sequence length 2048, from C4.
- Up to 5% of input features as outliers "based on the model size"; in practice 256 per layer.
- Evaluation: WikiText2 perplexity (also PTB and C4 in Table 10), and five zero-shot tasks through LM Evaluation Harness.

**Calibration sensitivity evidence: essentially none.** No ablation on number of calibration samples, sequence length, calibration dataset, or seed. No error bars or repeated runs anywhere. The only related statement is the borrowed assumption that outlier features are fixed per layer across datasets (p3, p4), which is not tested here. Outlier indices come from Pile while Hessians come from C4, so two different calibration sources are mixed without comment. Table 10 reports C4 perplexity for models whose Hessians were calibrated on C4 (in-distribution for calibration), next to WikiText2 and PTB, but the paper draws no calibration conclusion from it.

## Results: exact numbers

### W4A4 perplexity, OPT, WikiText2 (Table 1, p6)

| | 6.7B | 13B | 30B | 66B |
|---|---|---|---|---|
| Baseline | 10.86 | 10.13 | 9.56 | 9.34 |
| SmoothQuant | 1.8e4 | 7.4e3 | 1.2e4 | 2.2e5 |
| RPTQ | 17.83 | 17.83 | 11.50 | 11.16 |
| OmniQuant | 12.24 | 11.65 | 10.60 | 10.29 |
| QUIK | 11.18 | 10.78 | 10.08 | 9.66 |

Baselines for other methods are copied from the OmniQuant paper, not rerun. For 66B, prior schemes keep 0.71% of linear-layer operations in FP16 (the head); QUIK keeps 2.78%. All backbone linear layers are 4-bit here. (RPTQ at 6.7B and 13B are both printed as 17.83.)

### LLaMA-2 and Falcon, WikiText2 (Table 2, p6)

| | L2-7B | L2-13B | L2-70B | F-7B | F-40B | F-180B |
|---|---|---|---|---|---|---|
| Baseline | 5.47 | 4.88 | 3.20 | 6.59 | 5.23 | 3.30 |
| SmoothQuant | 83.12 | 35.88 | - | - | - | - |
| OmniQuant | 14.26 | 12.30 | - | - | - | - |
| QUIK-4B | 5.84 | 5.28 | 3.74 | 6.90 | 5.46 | 3.61 |

"QUIK-4B" here is not pure W4A4: Down-Proj / FC2 are W8A8 with more FP16 outliers. The caption admits this is not true of the compared schemes.

### Zero-shot (Table 3, p7; average of ARC-Challenge, ARC-Easy, HellaSwag, PIQA, WinoGrande)

| Model | FP16 avg | QUIK-4B avg |
|---|---|---|
| OPT-30B | 64.45 | 63.34 |
| OPT-66B | 66.16 | 65.10 |
| LLaMA2-13B | 71.70 | 70.49 |
| LLaMA2-70B | 76.57 | 74.97 |

Text claims at most 1.5% drop on LLaMA-2 and 1.1% on OPT (p7). The table gives 1.60 for LLaMA2-70B (76.57 to 74.97), slightly more than the stated 1.5. Per-task numbers are in the table (rows extracted run together but readable).

### 8-bit (Table 4, p7; full version Table 12, p14)

| | OPT-30B | OPT-66B | L2-13B | L2-70B | F-40B | F-180B |
|---|---|---|---|---|---|---|
| FP16 | 9.56 | 9.34 | 4.88 | 3.20 | 5.23 | 3.30 |
| SmoothQuant | 9.59 | 9.80 | 4.94 | 3.48 | 5.26 | 3.30 |
| QUIK-8B | 9.51 | 9.29 | 4.89 | 3.33 | 5.23 | 3.31 |

Table 12 adds OPT-1.3b (14.63 / 14.70 / 14.62), OPT-6.7B (10.84 / 10.89 / 10.84), OPT-13B (10.13 / 10.37 / 10.13), LLaMA2-7B (5.47 / 5.58 / 5.48). SmoothQuant alpha = 0.8 for LLaMA-2, 0.5 for OPT and Falcon. Falcon-7B is excluded because its parallel attention shares one layer norm between MLP and attention, blocking scale fusion (p7, App. C p13).

### Outlier count

OPT, QUIK-4B, WikiText2 / PTB / C4 (Table 10, p13; rows extracted run together, values assigned in order):

| | 1.3b | 6.7b | 13b | 30b | 66b |
|---|---|---|---|---|---|
| Baseline | 14.63 / 16.96 / 14.72 | 10.86 / 13.09 / 11.74 | 10.13 / 12.34 / 11.20 | 9.56 / 11.84 / 10.69 | 9.34 / 11.36 / 10.28 |
| GPTQ-4B (W4A16) | 15.89 / 18.83 / 15.90 | 11.43 / 13.81 / 12.21 | 10.38 / 12.65 / 11.41 | 9.60 / 12.02 / 10.83 | 9.65 / 11.63 / 10.56 |
| 0 outliers | 15k / 9k / 10k | 10k / 9k / 9k | 9k / 12k / 9k | 12k / 13k / 17k | 12k / 13k / 10k |
| 64 | 26.259 / 27.143 / 22.981 | 11.473 / 13.888 / 12.348 | 11.031 / 13.305 / 11.971 | 10.283 / 12.557 / 11.267 | 9.851 / 11.965 / 10.742 |
| 128 | 17.638 / 19.709 / 16.799 | 11.671 / 13.809 / 12.314 | 10.964 / 13.241 / 11.894 | 10.339 / 12.564 / 11.279 | 9.805 / 11.842 / 10.653 |
| 256 | 17.358 / 19.525 / 16.607 | 11.184 / 13.811 / 12.262 | 10.779 / 13.175 / 11.847 | 10.078 / 12.465 / 11.226 | 9.662 / 11.793 / 10.635 |

Things worth noticing in Table 10:
- With 0 outliers W4A4 collapses completely (perplexity in the thousands) at every size; 64 outliers already recover it.
- 256 outliers is 12.5% of the OPT-1.3b hidden size and 2.77% of OPT-66b's (p13).
- Not monotone: 128 outliers is worse than 64 on OPT-6.7b WikiText2 (11.671 vs 11.473) and OPT-30b (10.339 vs 10.283). No noise estimate is given.
- W4A4 with 256 outliers on OPT-6.7b (11.184) beats weight-only GPTQ-4B with FP16 activations (11.43); on OPT-66b they are tied (9.662 vs 9.65). So FP16 outlier columns as an error sink more than pay for activation quantization there. The paper does not comment on this.

LLaMA2-70B, WikiText2 (Table 8, p10): outliers (Down-Proj outliers) 128 (448) 3.80; 256 (896) 3.74; 512 (1792) 3.67; 1024 (3584) 3.62. Baseline 3.20. Going 128 to 1024 gains about 0.2.

### Zero-outlier layers (Table 5, p7; full Table 13, p14)

Layers whose maximum scale is below threshold T get zero outliers. Perplexity (number of zero-outlier linear layers):

| T | L2-7B | L2-13B | L2-70B | F-7B | F-40B | F-180B |
|---|---|---|---|---|---|---|
| 0 | 5.84 (0) | 5.28 (0) | 3.74 (0) | 6.90 (0) | 5.46 (0) | 3.61 (0) |
| 2.0 | 5.91 (5) | 5.33 (3) | 3.75 (10) | 6.90 (3) | 5.46 (1) | 3.61 (3) |
| 3.0 | 6.09 (11) | 5.34 (8) | 3.85 (30) | 6.91 (14) | 5.46 (2) | 3.61 (4) |
| 4.0 | 6.13 (21) | 5.36 (17) | 5.15 (58) | 6.93 (27) | 10.56 (8) | 3.72 (14) |
| 8.0 | 12.93 (55) | 21.85 (66) | 5.92 (219) | 6.94 (57) | 10.61 (33) | 3.73 (115) |

No universal threshold (p7). Falcon-180B tolerates 115 of 480 linear layers (24%) with zero outliers; LLaMA2-70B only about 30 of 560 (5%). Falcon-40B jumps from 5.46 to 10.56 when just 8 layers lose their outliers, so a handful of layers carry most of the sensitivity. (The text calls LLaMA2-70B a "smaller model" relative to Falcon-180B.)

### Down-Proj and the component ablation (Table 7, p10; Table 11, p13)

Table 7, WikiText2: Baseline 5.47 / 4.88 / 3.20; QUIK-4B 5.84 / 5.28 / 3.74; 4-bit Down-Proj 8.87 / 7.78 / 6.91 (7B / 13B / 70B).

Table 11, LLaMA-2 WikiText2, 256 outliers. The second column is the Down-Proj precision:

| Method | Down-Proj | Clipping | 7B | 13B | 70B |
|---|---|---|---|---|---|
| FP16 | W16A16 | - | 5.47 | 4.88 | 3.2 |
| GPTQ-4B | W4A16 | - | 6.24 | 5.25 | 3.68 |
| QUIK-4B | W4A4 | - | 8.78 | 7.78 | 6.91 |
| QUIK-4B | W4A16 | - | 6.09 | 5.49 | 3.98 |
| QUIK-4B | W4A8 | - | 6.11 | 5.5 | 4.0 |
| QUIK-4B | W8A8 | - | 5.98 | 5.37 | 3.87 |
| QUIK-4B | W8A8 | yes | 5.84 | 5.28 | 3.74 |

Readings:
- The damage is in Down-Proj **activations**, not weights: A4 to A8 with W4 fixed takes 70B from 6.91 to 4.0, and A8 is as good as A16 (4.0 vs 3.98). W4 to W8 at A8 adds only about 0.13.
- Clipping is worth 0.09 to 0.14 perplexity.
- QUIK-4B final (5.84) beats weight-only GPTQ-4B (6.24) on 7B, but is slightly worse on 13B (5.28 vs 5.25) and 70B (3.74 vs 3.68).
- Internal inconsistency: Table 7 prints 8.87 for the 7B 4-bit Down-Proj case, Table 11 prints 8.78 for what should be the same configuration (13B and 70B agree). One is a typo, or clipping status differs between the two; the paper does not say.
- Text says 8-bit Down-Proj improves perplexity by "> 2 points" (p10) and "about 3 points" (App. B, p13).

### FLOP split (Fig. 11, p9; p10)

LLaMA2-70B with 256 outliers (896 on Down-Proj), 3.125% outliers, sequence length 2048: about 70% of linear-layer operations in INT4, about 27% in INT8, remainder FP16.

### 2:4 sparsity + quantization (Table 9, p10; Table 14, p14)

Falcon-180B, WikiText2, QUIK extension of SparseGPT with dense FP16 outliers (Table 9; the FP16 rows extracted merged):

| Precision | Sparsity | Dense layers | PPL | Peak mem (rel. FP16) |
|---|---|---|---|---|
| FP16 | 0% | All | 3.30 | 100% |
| FP16 | 2:4 | None | 6.13 | - |
| QUIK-4B | 0% | All | 3.61 | 38% |
| QUIK-4B | 2:4 | None | 6.62 | 25% |
| QUIK-4B | 2:4 | Attn. blocks | 6.34 | 26% |
| QUIK-4B | 2:4 | MLP blocks | 3.93 | 36% |

So pruning attention only (MLP kept dense) costs 0.32 perplexity over QUIK-4B for a 2-point memory gain; pruning MLP is what destroys accuracy. The caption says memory peak is "in GB" but the column is a percentage.

Table 14 (QUIK-8B + 2:4, all models; row for QUIK-8B extracted merged). FP16: OPT 14.63 / 10.84 / 10.13 / 9.56 / 9.34; LLaMA-2 5.47 / 4.88 / 3.20; Falcon 6.59 / 5.23 / 3.30. SparseGPT 2:4: 24.08 / 14.15 / 12.93 / 10.93 / 10.08; 10.97 / 8.78 / 5.70; 12.33 / 12.33 / 6.13. QUIK-8B 2:4: 22.69 / 14.59 / 12.87 / 11.06 / 10.24; 11.07 / 8.66 / 5.89; 11.07 / 8.09 / 6.19. Suspicious repeats as printed: SparseGPT Falcon-7B and Falcon-40B are both 12.33, and QUIK-8B 2:4 gives 11.07 for both LLaMA2-7B and Falcon-7B. Conclusion stated: the drop comes from the 2:4 sparsity, not the 8-bit quantization.

### Memory (Table 6, p8; peak GB, end-to-end)

| | OPT-13B | OPT-30B | OPT-66B | L2-7B | L2-13B | L2-70B |
|---|---|---|---|---|---|---|
| Baseline | 30.5 | 67.4 | 162.1 | 14.9 | 28.0 | 147.1 |
| QUIK-8B | 16.1 | 39.3 | 81.2 | 14.6 | 25.2 | 99.3 |
| QUIK-4B | 10.7 | 24.6 | 45.1 | 7.1 | 12.1 | 49.1 |

Outliers take 2.71 GB (OPT-66B) and 4.06 GB (LLaMA2-70B). OPT-66B: about 47% (8B) and 74% (4B) reduction; LLaMA2-70B: 32% and 67% (p7). Oddity not explained: LLaMA2-7B QUIK-8B is 14.6 vs 14.9 baseline, almost no saving.

### Speed (Sec. 4.2, pp7-9; RTX 3090, PyTorch 1.13, CUDA 11.8, Transformers 4.34)

- Layer-wise (Fig. 7, p8): QUIK-4B with 256 outliers slightly above 4x on large layers, above 2x on small ones, vs FP16.
- End-to-end prefill, batch 1 x 2048 tokens (Fig. 9, p9): up to 3.4x (LLaMA2-70B), 3.1x for OPT-66B and Falcon-180B (p2). OPT-66B: 439 tokens/s FP16 to 1343 tokens/s QUIK-4B (p8). FP16 baselines annotated in Fig. 9: OPT 3491 / 2065 / 956 / 439 tokens/s for 6.7B / 13B / 30B / 66B; LLaMA-2 4039 / 2409 / 480 for 7B / 13B / 70B; Falcon 2995 / 633 for 7B / 40B.
- Falcon-180B: FP16 needs about 365 GB (p10; "more than 360GB" p8) and does not fit on 8x RTX 3090 (192 GB, p10; "around 190GB", App. F). QUIK-4B runs it at 542 tokens/s; the FP16 speedup in Fig. 9(c) is **estimated** from a single Transformer block, not measured end-to-end.
- LLaMA2-70B on 8x RTX 3090 (Fig. 8, p8; p9): 8-bit goes from 7 GPUs to 5; QUIK-4B to 3 GPUs, under 50 GB, about 15% faster than QUIK-8B, and within 15% of "Ideal 4-bit" (kernels with no outliers and no 8-bit layers, accuracy not preserved). Fig. 8 annotations 0.5k / 1.4k / 1.4k / 1.7k / 1.9k t/s and breakdown 7% / 6% / 61% / 7% / 19% were extracted without a reliable bar-to-label mapping; do not quote per-bar.
- Fig. 1 (p2) shows 2.61x, 3.4x, 2.48x speedups on LLaMA sizes; mapping of the three numbers to sizes not recoverable from the extraction beyond 3.4x being 70B.
- Sequence length (App. H, Fig. 13, p15): at small input sizes QUIK is noticeably slower than FP16 for small layers and models; for large layers and models up to 2x even at a single token; gains shrink again at very long sequences (up to 8k).
- Outlier count vs time (App. I, Fig. 14, pp15-16): MatMul time is flat across all non-zero outlier counts (32 to 1024); only the zero-outlier case is faster.
- RTX 3080 (App. G, Fig. 12, p15): still more than 4x layer-wise.
- LLaMA runs use FlashAttention for all models including FP16 (p8).

### Quantization compute cost

"Our scheme quantizes a 70B model in less than 2 hours on a single NVIDIA A100 GPU" (p5).

## 2 vs 3 vs 4 bits

**Nothing below 4 bits.** The paper only covers 4-bit and 8-bit, because those are the integer types with native NVIDIA tensor-core MatMul support (p1, p3). There are no 2-bit or 3-bit results, and no W3 or W2 weight-only rows. What it does give for the bit-width story:
- W4A4 without outliers is unusable (Table 10, perplexity around 10^4); SmoothQuant W4A4 is likewise 10^3 to 10^5 (Table 1).
- At 8 bits everything is near lossless and the method choice barely matters (Tables 4, 12).
- The 4-bit failure is concentrated in activations of specific layers (Down-Proj), per Table 11.
- The paper states that it is "currently not known how a model with weights and activations in 4 bits could recover accuracy" without outliers and 8-bit layers (p9).

## Cross-layer / cross-block error interaction

Little direct treatment; the method is strictly layer-wise GPTQ. Relevant pieces:
- **Within a layer:** error is deliberately steered across columns into FP16 outlier columns (Fig. 4, p3; p4). This is intra-layer error redistribution, not cross-layer.
- **Across layers inside a block:** the Down-Proj sensitivity is explained structurally. Its input is the product of two upstream linear outputs, which inflates input variance (Fig. 10, p9; p10). The explanation is about the dynamic range of FP inputs, not about quantization error from Up/Gate-Proj compounding into Down-Proj; the two are not separated experimentally.
- **Across the network:** Table 13 shows a few layers dominate (Falcon-40B: 8 zero-outlier layers double perplexity), but there is no per-layer or per-depth error-propagation measurement, and no statement on whether calibration inputs to layer l come from the quantized or FP prefix. [FROM MEMORY] GPTQ-style pipelines normally feed each block the outputs of the already-quantized preceding blocks; this paper does not state which it does, and does not say whether activation quantization is simulated during Hessian collection.
- Fig. 10's body reference (p4) calls it an "$\ell_\infty$ norm analysis" while the caption and p10 call it input variance.

## Hidden assumptions and implementation tricks

- Outlier feature indices are static per layer and dataset-independent (borrowed, untested here).
- "4-bit" headline numbers on LLaMA-2 and Falcon include W8A8 Down-Proj/FC2 layers (about 27% of FLOPs on 70B) and 3.125% FP16 columns. Only the OPT results are 4-bit throughout the backbone.
- Only linear layers are quantized; attention MatMuls, softmax, layer norm stay FP16. With QUIK-4B these become a significant share of runtime (Fig. 8 right, p8).
- Activation scale/zero is per token and computed online, which is friendlier to accuracy than a static per-tensor range and is part of why the kernel needs the min/max pass.
- Baseline numbers for SmoothQuant/RPTQ/OmniQuant are taken from the OmniQuant paper with different FP16 fractions and no Down-Proj exemption.
- Uniform 256 outliers per layer rather than a percentage (p6), scaled only for Down-Proj/FC2.
- Speedups are for prefill at 2048 tokens, batch 1; the generation (single-token) regime is explicitly not the target and can be slower (App. H).

## Appendix-only findings

- Table 10: zero-outlier collapse; non-monotone outlier count; W4A4+outliers matching or beating W4A16 GPTQ on OPT (App. A, p13).
- Table 11: Down-Proj activation precision is what matters; clipping contribution; QUIK-4B vs GPTQ-4B crossover on 13B/70B (App. B, p13).
- Table 13: sharp cliffs for Falcon-40B and LLaMA2-13B under thresholding (App. D, p14).
- Table 14: 2:4 sparsity dominates the loss at 8 bits (App. E, p14).
- App. H: QUIK slower than FP16 at small sequence sizes for small layers.
- App. I: outlier count is free in runtime once non-zero.
- App. F is a two-sentence stub with no data.

## Contradictions with other work stated by the paper

- Weight-only quantization "does not transfer" to the compute-bound setting and slightly increases compute (p2, p3), against the usual framing of GPTQ/AWQ as inference accelerators.
- Existing joint W+A methods "break down" at 4 bits (p3, Table 1).
- LLM.int8() dynamic outlier detection is too slow at runtime; static indices suffice (p3).
- SmoothQuant may not be applicable to parallel-attention models such as Falcon-7B (p7, App. C).
- Agreement, not contradiction: FPTQ (Li et al. 2023) also found Down-Proj sensitive (p4).

## Limitations and open questions

- No sub-4-bit results, no calibration-size/dataset/seed ablation, no variance estimates.
- Does the "outliers are dataset-independent" assumption hold for the Pile-selected indices under a different deployment distribution? Not tested.
- How much of the gain is GPTQ error sinking into FP16 columns versus simply not quantizing high-magnitude activations? Table 10 hints the sink matters (beats W4A16 GPTQ) but there is no ablation with RTN weights plus outliers.
- Is Down-Proj sensitivity an input-range problem or an accumulated-error problem? Table 11 points to range (A8 is enough), but upstream-FP controls are missing.
- Table 7 vs Table 11 discrepancy (8.87 vs 8.78); 1.5% vs 1.60 zero-shot drop; Fig. 2 matrix-size mismatch; repeated values in Table 14.
- Falcon-180B FP16 speedup is extrapolated from one block.
- Future work named by the authors (p10): a unified implementation for single-token and multi-token inference, speculative decoding integration, more models.
