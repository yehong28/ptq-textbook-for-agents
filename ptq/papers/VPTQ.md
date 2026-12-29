# VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models

- **Authors (p.1):** Yifei Liu, Jicheng Wen, Yang Wang (corresponding), Shengyu Ye, Li Lyna Zhang, Ting Cao, Cheng Li, Mao Yang
- **Affiliations (p.1):** University of Science and Technology of China; Microsoft (first author's contribution during internship at Microsoft Research)
- **arXiv id / date (p.1 stamp):** arXiv:2409.17066v2 [cs.AI], 22 Oct 2024. Footnote p.1: "majority work ... accomplished in April 2024".
- **Venue:** not printed in the PDF. [FROM MEMORY] EMNLP 2024 main conference.
- **Code:** https://github.com/microsoft/VPTQ (p.1)
- **Source file:** `ptq/inbox/pdf/VPTQ.pdf`, read via page-marked text `ptq/inbox/text/VPTQ.txt`.
- **Title check:** title on page 1 matches the filename.

## Read coverage

All 16 PDF pages read from the page-marked text: main text pp.1-10 (Sections 1-7, acknowledgement), references pp.10-11, Appendices A-D pp.11-16 (Tables 4-11). Figures were not viewed as images: Figure 1 (p.3) is only available as garbled label text. All tables are extracted one cell per line; values below were re-assembled by column order and are flagged where the paper itself looks inconsistent. No equations beyond those reproduced here. The PDF contains no instructions addressed to a reader/agent.

## Core problem

Scalar PTQ (GPTQ, AWQ) collapses at 2 bits (four levels per weight). Vector quantization (VQ) reaches lower effective bit-widths, but existing LLM VQ methods each have a cost (Table 1, p.1; Sec. 2.3, p.4):

- GPTVQ: quantizes `v` columns at once, so error can only be propagated after all `v` columns are done; error accumulates with vector length, which restricts it to short vectors.
- AQLM: beam search + backprop on codebooks; very high quantization cost (GPU hours, memory).
- QuIP#: randomized Hadamard incoherence processing must be undone at inference, lowering throughput.

VPTQ aims for 2-bit accuracy comparable to AQLM/QuIP# with low quantization cost and a pure lookup-table decode.

## Mathematics

### Second-order objective (Sec. 2.1, p.3)

$$\arg\min\; \mathbb{E}[L(X, W+\Delta W) - L(X, W)] \approx \Delta W^T g(W) + \tfrac12 \Delta W^T H(W)\, \Delta W$$

Assuming a local optimum (first-order term about zero), ignoring higher-order terms and "interactions among weights between different layers" (p.3):

$$\arg\min_{\Delta W} \Delta W^T H(W) \Delta W \quad \text{s.t. } \Delta W = 0 \qquad (1)$$

The constraint is written as `ΔW = 0` in the paper; read literally it is degenerate. It is the usual OBS/GPTQ constraint that the column being quantized takes its quantized value (my reading, not stated).

### VQ assignment (Eq. 2, p.3)

$$\arg\min_{i \in k} \lVert v - C_i \rVert^2,\quad \forall v \in W'$$

Effective bit-width (Sec. 2.2, p.4): compression ratio = original bits / (codebook bits + index bits). Worked example: 4096x4096 FP16, `v=8`, 256 centroids gives ratio 15.97, i.e. 1.002 bit.

### Channel-independent second-order optimization (Sec. 3.1, pp.4-5)

`W ∈ R^{M×N}`, `H ∈ R^{N×N}` (layer input Hessian). The key design choice: vectors of length `v` are taken **along a single column** (one input channel, `v` consecutive output rows), so a quantized column is a stack of centroids, `Ŵ_{:,q} = (C_0, C_1, ..., C_{M/v})^T`. One column is quantized at a time, exactly as in GPTQ; GPTVQ instead takes vectors spanning `v` columns.

Lagrangian as printed (p.5):

$$L(\Delta W) = \Delta W^T H(W) \Delta W + \lambda \Delta W$$

Dual and stationarity as printed:

$$g(\lambda) = -H^{-1}_{qq}\lambda\lambda^T - \lambda(\hat W_{:,q} - W_{:,q}),\qquad g'(\lambda) = -H^{-1}_{qq}\lambda - (\hat W_{:,q} - W_{:,q})^T = 0$$

$$\lambda^T = -\frac{\hat W_{:,q} - W_{:,q}}{H^{-1}_{qq}}$$

Substituting back, the loss increase from quantizing column `q` is

$$\Delta L(\Delta \hat W) = \frac{\sum \lVert v - C \rVert^2}{2 H^{-1}_{qq}}$$

Consequence: within one column `H^{-1}_{qq}` is a constant scalar, so the optimal assignment is plain Euclidean nearest-centroid; the Hessian is not needed during assignment. This is the standard OBS result `δL = (w_q - ŵ_q)^2 / (2[H^{-1}]_{qq})` summed over the rows of the column. (The printed derivation is loose: factors of 2 and the missing `e_q` selector are not carried consistently. The end result matches OBS/GPTQ.)

Error feedback to unquantized columns (p.5), as printed:

$$\Delta W = \frac{\hat W_{:,q} - W_{:,q}}{H^{-1}_{qq}}\, H_{q,:}$$

Note the body text writes `H_{q,:}` while Algorithm 1 (p.4) uses `H^{-1}_{n,n:s+B}`; the algorithm form is the GPTQ one and is presumably what is implemented.

### Hessian-weighted centroid initialization (Sec. 3.2.1, pp.5-6)

Proxy error split (p.6):

$$\Delta W^T \Delta W \odot H = \sum_{i=0}^{n-1} h_{i,i}\lVert \Delta W_{:,i}\rVert^2 + \sum_{i=0}^{n-1}\sum_{j\ne i} h_{i,j}\,(\Delta W_{:,i}\Delta W_{:,j})$$

Assuming the Hessian is "predominantly diagonal" (cites HAWQ-V2), only the first term is optimised at init: a weighted k-means with column weights `h_{i,i}`. Plain k-means on weights (Eq. 2) is stated to give a significant accuracy drop.

### Residual VQ (Sec. 3.2.2, p.6)

$$Q(v_{res}) = \arg\min_i \lVert (v - Q(v)) - C^{res}_i \rVert^2$$

Second codebook quantizes the residual of the first; decode is sum of two lookups.

### Outlier elimination (Sec. 3.2.3, p.6)

About 1% of columns (large Hessian diagonal) get a separate codebook with shorter vectors, i.e. higher bit-rate: `Q(v_outlier) = argmin_i ||v_outlier - C^{outlier}_i||^2`.

### Bit-width accounting (App. C.2, p.12)

Average index bits `= log2(k1)/v1 + log2(k2)/v1`.
Codebook bits `= (v0·k0 + v1·(k1+k2))·16`.
Index bits `= M·N%·log2(k0)/v0 + M·(100−N)%·(log2(k1)/v1 + log2(k2)/v1)`.
Total bit-width computed per transformer block (LLaMA-2: 4 attention linears + 3 FFN linears).

## Algorithm

Algorithm 1, VPTQ (p.4), cleaned up:

```
Input: W (M x N), H (N x N); codebook C; block size B; vector length V
E <- 0 (M x N)
for s = 0, B, 2B, ...:                     # column blocks (lazy batch, as GPTQ)
  for n = s .. s+B-1:                      # ONE column at a time
    for m = 0, V, 2V, ..., M:              # in parallel over the column
      What[m:m+V, n] <- Q_V(W[m:m+V, n])   # nearest centroid (optionally residual VQ)
    E[:, n] <- (W[:, n] - What[:, n]) / Hinv[n, n]
    W[:, n:s+B] <- W[:, n:s+B] - E[:, n] * Hinv[n, n:s+B]
  W[:, s+B:] <- W[:, s+B:] - E[:, s:s+B] * Hinv[s:s+B, s+B:]
```

Algorithm 2, end-to-end (p.6):

```
for each layer l:                          # layers fully parallel across GPUs
  for each Linear op:
    if outlier:  init C_outlier; W'_outlier <- VPTQ(W_outlier, C_outlier)
    init C (Hessian-weighted k-means); W' <- VPTQ(W, C)
    if residual: init C_res; W'' <- VPTQ(W - W', C_res)
  if layer finetune: train centroids + norm (RMSNorm) with MSE vs FP layer output
optionally: end-to-end fine-tune of whole model
```

Large matrices can be split into groups, each with its own codebook (p.5).

## Calibration setup

- Calibration: "128 random segments of the C4 dataset", following GPTQ (Sec. 5.1, p.7). **Segment/sequence length is not stated.** [FROM MEMORY] GPTQ uses 2048 tokens.
- Layer-wise fine-tuning: input/output of each layer when the 128 C4 samples are fed through the **full-precision** model; 100 iterations per layer; updates only centroids and layer norm (App. B, p.12; Sec. 4, p.7).
- Layer-wise fine-tune hyperparameters, Table 9 (p.15): lr / batch = 1e-4 / 32 (LLaMA-2 7B, 13B); 1e-5 / 16 (LLaMA-2 70B, LLaMA-3 8B); 5e-6 / 8 (LLaMA-3 70B); 5e-6 / 16 (Mistral-7B). Caption says "8xH100" (sic).
- End-to-end fine-tuning: used, but data, token count, steps and lr are **not given anywhere in the PDF**.
- **Calibration sensitivity: no evidence at all.** No ablation over sample count, dataset or sequence length; no seeds, no variance.
- Evaluation: WikiText-2 and C4 perplexity; zero-shot QA via lm-eval-harness (PIQA, HellaSwag, WinoGrande, ARC-easy, ARC-challenge). Context length 4096 for LLaMA-2 (Table 5 also 2048), 2048 for LLaMA-3, 8192 for Mistral (Table 3 caption p.8; Table 7 p.15). Table 2 does not print its context length; values match the 4k setting of Table 10.

## Empirical numbers

### LLaMA-2 at 2 bits, Table 2 (p.8); per-task detail Table 4 (p.13)

Columns: bit / W2 / C4 / AvgQA / tok/s / mem(GB) / cost(h).

7B (FP16: 5.12 / 6.63 / 62.2 / 38.32 / 27.22):

| Method | bit | W2 | C4 | AvgQA | tok/s | mem | cost(h) |
|---|---|---|---|---|---|---|---|
| GPTQ | 2.125 | 50.75 | 36.76 | 39.16 | 19.59 | 4.42 | 0.2 |
| GPTVQ | 2.25 | 6.71 | 9.9 | 56.14 | N/A | N/A | 1.5 |
| DB-LLM | 2.01 | 7.23 | 9.62 | 55.1 | N/A | N/A | N/A |
| QuIP# | 2 | 6.19 | 8.16 | 58.2 | 4.4 | 2.25 | N/A |
| AQLM | 2.02 | 6.64 | 8.56 | 56.5 | 19.4 | 2.16 | N/A |
| AQLM | 2.29 | 6.29 | 8.11 | 58.6 | 19.6 | 2.4 | 11.07 |
| VPTQ | 2.02 | 6.13 | 8.07 | 58.2 | 39.9 | 2.28 | 2 |
| VPTQ | 2.26 | 5.95 | 7.87 | 59.4 | 35.7 | 2.48 | 2.2 |

13B (FP16: 4.57 / 6.05 / 65.4 / 30.03 / 63.63):

| Method | bit | W2 | C4 | AvgQA | tok/s | mem | cost(h) |
|---|---|---|---|---|---|---|---|
| GPTQ | 2.125 | 43.84 | 23.07 | 43.72 | 11.56 | 7.92 | 0.3 |
| GPTVQ | 2.25 | 5.72 | 8.43 | 61.56 | N/A | N/A | 3.7 |
| DB-LLM | 2.01 | 6.19 | 8.38 | 59.4 | N/A | N/A | N/A |
| QuIP# | 2 | 5.35 | 7.2 | 62.0 | 3.5 | 3.94 | N/A |
| AQLM | 1.97 | 5.65 | 7.51 | 60.6 | N/A | N/A | N/A |
| AQLM | 2.18 | 5.41 | 7.2 | 61.6 | 16.5 | 4.14 | 22.7 |
| VPTQ | 2.02 | 5.32 | 7.15 | 62.4 | 26.9 | 4.03 | 3.2 |
| VPTQ | 2.18 | 5.28 | 7.04 | 63.1 | 18.5 | 4.31 | 4 |

70B (FP16: 3.12 / 4.97 / 70.2):

| Method | bit | W2 | C4 | AvgQA | tok/s | mem | cost(h) |
|---|---|---|---|---|---|---|---|
| GPTQ | 2.125 | NaN | NaN | 59.18 | 2.38 | 37.63 | 2.83 |
| GPTVQ | 2.25 | 4.25 | 6.9 | 68.5 | N/A | N/A | 12 |
| DB-LLM | 2.01 | 4.64 | 6.77 | 65.8 | N/A | N/A | N/A |
| QuIP# | 2 | 3.91 | 5.71 | 69.0 | 1.9 | 18.36 | 25 |
| AQLM | 2.07 | 3.94 | 5.72 | 68.8 | 6.9 | 18.81 | 183 |
| VPTQ | 2.07 | 3.93 | 5.72 | 68.6 | 9.7 | 19.54 | 19 |
| VPTQ | 2.11 | 3.92 | 5.71 | 68.7 | 9.7 | 20.01 | 19 |

At 70B VPTQ is at parity with QuIP#/AQLM, not ahead (AvgQA 68.6-68.7 vs 69.0 / 68.8).

### LLaMA-2 at 3 and 4 bits, Table 5 (p.14), no end-to-end fine-tuning for VPTQ (p.9)

W2(4k) / C4(4k):

| Model | bits | GPTQ | GPTVQ | QuIP# | AQLM | VPTQ |
|---|---|---|---|---|---|---|
| 7B | 4 | 5.49 / 7.2 | 5.27 / 6.88 (4.125) | 5.19 / 6.75 | 5.21 / 6.75 (4.04) | 5.26 / 6.8 (4.01) |
| 7B | 3 | 8.06 / 10.61 | 5.44 / 7.24 (3.125) | 5.41 / 7.04 | 5.46 / 7.08 (3.04) | 5.43 / 7.04 (3.02) |
| 13B | 4 | 4.78 / 6.34 | see caveat | 4.63 / 6.13 | 4.65 / 6.14 (3.94) | 4.64 / 6.13 (4.02) |
| 13B | 3 | 5.85 / 7.86 | 4.8 / 6.47 (3.125) | 4.78 / 6.35 | 4.82 / 6.37 (3.03) | 4.79 / 6.32 (3.03) |
| 70B | 4 | 3.35 / 5.15 | not reported | 3.18 / 5.02 | 3.19 / 5.03 (4.14) | 3.19 / 5.02 (4.01) |
| 70B | 3 | 4.4 / 6.26 | not reported | 3.35 / 5.15 | 3.36 / 5.17 (3.01) | 3.34 / 5.15 (3.01) |

Caveat: the 13B GPTVQ 4.125-bit row in Table 5 is digit-for-digit identical to the 7B GPTVQ 4.125-bit row (5.68 / 7.25 / 5.27 / 6.88 and all five QA scores). This looks like a copy error in the paper; do not cite it. The 70B GPTVQ rows contain a single number each (5.32 at 4.125, 5.51 at 3.125) in an unclear column.

### LLaMA-3 and Mistral-7B, Table 3 (p.8); detail Tables 6 (p.14) and 7 (p.15)

LLaMA-3 baselines are taken from Huang et al. 2024, not re-run (p.7). W2 (ctx 2048) / AvgQA:

| | 8B (FP16 6.14 / 68.6) | 70B (FP16 2.9 / 75.3) |
|---|---|---|
| QuIP 4b | 6.5 / 67.1 | 3.4 / 74.5 |
| GPTQ 4b | 6.5 / 67.3 | 3.3 / 74.9 |
| VPTQ 4b | 6.42 / 68.1 (4.03) | 3.15 / 74.7 (4.05) |
| QuIP 3b | 7.5 / 63.7 | 4.7 / 72.6 |
| GPTQ 3b | 8.2 / 61.7 | 5.2 / 70.6 |
| VPTQ 3b | 6.97 / 66.7 (3.03) | 3.81 / 73.7 (3.01) |
| QuIP 2b | 85.1 / 36.8 | 13 / 48.7 |
| DB-LLM 2b | 13.6 / 51.7 | N/A |
| GPTQ 2b | 2.10E+02 / 36.2 | 11.9 / 45.4 |
| VPTQ 2b | 9.29 / 60.2 (2.08); 9.19 / 62.7 (2.24) | 5.6 / 70.9 (2.02); 5.66 / 70.7 (2.07) |

Mistral-7B-v0.1, W2(8k) / C4(8k) / AvgQA (FP16 4.77 / 5.71 / 68.6):

| bits | QuIP# | AQLM | GPTQ | GPTVQ | VPTQ |
|---|---|---|---|---|---|
| 4 | 4.85 / 5.79 / 68.7 | 4.85 / 5.79 / 68.0 (4.02) | 4.83 / 5.74 / 68.4 (4.125) | 4.87 / 6.13 (4.125, Table 7) | 4.81 / 5.72 / 68.2 (4.03) |
| 3 | n/a | 5.07 / 5.97 / 67.3 | 5.88 / 6.86 (3.125, Table 7) | 6.8 / 13.28 (3.125, Table 7) | 4.96 / 5.84 / 67.3 (3.03) |
| 2 | 6.02 / 6.84 / 62.2 | 6.32 / 6.93 / 62.2 (2.01) | 1535 / 164 / 44.5 (2.125) | 8.99 / 18.6 / 57.7 (2.25) | 5.64 / 6.43 / 63.2 (2.04) |

Minor table inconsistencies: Table 3 lists AQLM 3-bit at "3.0" and QuIP# at 4.01 / 2.01; Table 7 lists 3.04, 4 and 2.

### Ablation on LLaMA-2 13B, Table 10 (p.16), seq len 4096 (App. C, p.12)

| # | bit | chan-indep | layer FT | e2e FT | outlier N% (v0,k0) | v1 | k1 | k2 | groups | W2 | C4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | FP16 | | | | | | | | | 4.57 | 6.05 |
| 2 | 2 | Y | N | N | 0 | 2 | 16 | - | 1 | 14800 | 13337 |
| 3 | 2.01 | Y | N | N | 0 | 4 | 256 | - | 1 | 7.21 | 9.78 |
| 4 | 2.02 | Y | N | N | 0 | 6 | 4096 | - | 1 | 6.29 | 8.29 |
| 5 | 2.02 | **N** | N | N | 0 | 6 | 4096 | - | 1 | 7.25 | 9.8 |
| 6 | 2.19 | Y | N | N | 0 | 8 | 65536 | - | 1 | 5.8 | 7.68 |
| 7 | 2.04 | Y | N | N | 0 | 12 | 4096 | 4096 | 1 | 6.32 | 8.29 |
| 8 | 2.03 | Y | N | N | 1 (4, 4096) | 6 | 4096 | - | 1 | 6.16 | 8.08 |
| 9 | 2.04 | Y | N | N | 2 (4, 4096) | 6 | 4096 | - | 1 | 6.08 | 8.12 |
| 10 | 2.07 | Y | N | N | 5 (4, 4096) | 6 | 4096 | - | 1 | 6.02 | 7.96 |
| 11 | 2.02 | Y | Y | N | 0 | 6 | 4096 | - | 1 | 6.07 | 7.64 |
| 12 | 2.02 | Y | Y | Y | 0 | 6 | 4096 | - | 1 | 5.32 | 7.15 |
| 13 | 2.04 | Y | Y | N | 0 | 12 | 4096 | 4096 | 1 | 5.71 | 7.52 |
| 14 | 2.06 | Y | Y | N | 1 (4, 4096) | 12 | 4096 | 4096 | 1 | 5.63 | 7.45 |
| 15 | 2.09 | Y | Y | N | 1 (4, 4096) | 12 | 4096 | 4096 | 2 | 5.63 | 7.41 |
| 16 | 2.17 | Y | Y | N | 1 (4, 4096) | 12 | 4096 | 4096 | 4 | 5.63 | 7.38 |
| 17 | 2.3 | Y | Y | N | 1 (4, 4096) | 12 | 4096 | 4096 | 8 | 5.55 | 7.38 |
| 18 | 3.01 | Y | Y | N | 0 | 4 | 4096 | - | 1 | 4.82 | 6.37 |
| 19 | 4.02 | Y | Y | N | 0 | 6 | 4096 | 4096 | 1 | 4.64 | 6.13 |

Readings:

- Vector length (#2, #3, #4, #6): v=2 at 2 bits diverges (14800); v=4 gives 7.21; v=6 gives 6.29; v=8 gives 5.8 but adds 0.19 bit of codebook (p.12).
- Channel independence (#4 vs #5): 6.29 vs 7.25 W2, 8.29 vs 9.8 C4.
- Fine-tuning (#4, #11, #12): 6.29 to 6.07 (layer-wise) to 5.32 (end-to-end). **End-to-end fine-tuning alone is worth 0.75 W2 ppl**, more than every other component. Row #12 equals the headline Table 2 13B 2.02-bit result (5.32 / 7.15), so the headline 2-bit numbers include e2e fine-tuning.
- RVQ (#4 vs #7 without FT: 6.29 vs 6.32, no gain; #11 vs #13 with layer FT: 6.07 vs 5.71): RVQ helps only because it adds trainable centroids (p.13).
- Outliers (#4, #8, #9, #10): 6.29, 6.16, 6.08, 6.02 at 2.02 to 2.07 bits. C4 is non-monotone (8.08 at 1%, 8.12 at 2%).
- Groups (#14 to #17): 1, 2, 4 groups identical W2 5.63; 8 groups 5.55 at 2.3 bits.

### Throughput, Table 11 (p.16), LLaMA-2 13B

| bit | v1 | k1 | k2 | tok/s | mem(GB) |
|---|---|---|---|---|---|
| FP16 | | | | 30.03 | 63.63 |
| 2 | 2 | 16 | - | 18.85 | 4.17 |
| 2.01 | 4 | 256 | - | 17.06 | 4 |
| 2.02 | 6 | 4096 | - | 32.09 | 4.02 |
| 2.19 | 8 | 65536 | - | 30.64 | 4.46 |
| 2.04 | 12 | 4096 | 4096 | 21.34 | 4.06 |

Explanation given (pp.12-13): longer vectors match the GPU L1 cache line (128 bytes); too large a codebook no longer fits L1.

## 2 vs 3 vs 4 bits

- **2 bits:** the only regime where VPTQ clearly beats scalar methods, and where it edges AQLM/QuIP# on 7B/13B (Table 2). Gap to FP16 is still large: LLaMA-2 7B 6.13 vs 5.12, LLaMA-3 8B 9.29 vs 6.14 (AvgQA 60.2 vs 68.6).
- **3 bits:** VPTQ ties QuIP#/AQLM on LLaMA-2 (Table 5: 7B 5.43 vs 5.41 / 5.46). On LLaMA-3 the margin over GPTQ/QuIP is large (8B 6.97 vs 8.2 / 7.5; 70B 3.81 vs 5.2 / 4.7), but those baselines are scalar and copied from another paper.
- **4 bits:** all methods converge. Paper states: "As bit width increases, the advantage of vector quantization diminishes, with GPTQ showing a similar WikiText-2 perplexity at 4-bit" (p.9). Mistral 4-bit: VPTQ 4.81 vs GPTQ 4.83. LLaMA-2 7B 4-bit VPTQ (5.26) is slightly worse than QuIP# (5.19) and AQLM (5.21). Ablation #19: 13B 4.02-bit 4.64 vs FP16 4.57.
- Bit-rate is set by `log2(k)/v` plus codebook overhead, so 3 bits uses v=4, k=4096 and 4 bits uses v=6 with two 4096 codebooks (Table 10 #18, #19). Table 8 (p.15) gives 2-bit configs only; 3/4-bit configs for other models are not listed.
- LLaMA-3 is much more fragile than LLaMA-2 at 2 bits for every method (GPTQ 8B 2.10E+02, QuIP 85.1).

## Cross-layer / cross-block error

- Explicitly ignored in the objective: "we typically disregard interactions among weights between different layers" (p.3).
- Layers are quantized **independently and in parallel**: "each layer's quantization only relates to the current layer and the Hessian matrix" (p.6). So Hessians are collected once (presumably from the full-precision model; collection procedure is not described), and there is no sequential propagation of upstream quantization error into downstream calibration statistics, unlike GPTQ's sequential pipeline (App. A.1 notes GPTQ "quantizes each layer in sequential order").
- Layer-wise fine-tuning also uses FP inputs and FP outputs (App. B), so it does not correct accumulated error either.
- The only cross-layer correction is end-to-end fine-tuning, which is where most of the gain comes from (Table 10 #11 to #12: 6.07 to 5.32).
- Within a layer: error propagation across columns is the GPTQ update; the paper's central claim is that GPTVQ's v-column vectors delay this propagation and accumulate error (pp.2, 5, 7), supported by Table 10 #4 vs #5 only. The "No" setting is not specified precisely (whether it is GPTVQ-style multi-column vectors or no error feedback).
- "Hessian predominantly diagonal" is used to drop the off-diagonal term at init (p.6); no measurement is given.

## Compute cost

- Table 2 `cost(h)` on "4x 80GB A100" (p.9): VPTQ 2 / 2.2 h (7B), 3.2 / 4 h (13B), 19 h (70B) vs AQLM 11.07, 22.7, 183 h. Claimed 10.4 to 18.6% of AQLM's time.
- Not like-for-like (App. A.1, pp.11-12): GPTQ and GPTVQ costs are on a single A100; QuIP# cost is not measured and the 70B figure (25 h) is "estimated based on their original paper". Table 9 caption mentions 8xH100 for layer-wise fine-tuning. Whether VPTQ's cost includes end-to-end fine-tuning is not stated.
- Hessian collection cost is not reported.
- Inference: naive Torch and Triton kernels, no CUDA graphs / FlashAttention / torch.compile; the paper says QuIP# and AQLM numbers "do not represent their performance with all optimizations enabled" (Table 2 footnote, p.8). Throughput protocol: 1 prompt token, generate 256 tokens (App. D.1, p.15).

## Hidden assumptions and implementation tricks

- Vectors lie along the output dimension inside a single input column; this is what makes the Hessian drop out of the assignment step.
- Layer-parallel quantization with fixed Hessians (no sequential recalibration).
- Hessian-diagonal weighted k-means for codebook init; off-diagonal interaction ignored at init.
- Codebooks stored in FP16 and counted in the bit budget; large k (65536) costs 0.19 bit on 13B.
- Outlier columns: 1 to 2% at v0=4, k0=4096 or 8192 (3 to 3.25 index bits), Table 8.
- Layer-wise FT trains centroids + RMSNorm only, MSE loss, 100 iterations.
- Dequantization (App. D.2, p.16): prompt phase restores FP16 weights and calls `torch.matmul`; decode phase uses a fused `QGemv`.
- 2-bit configs differ per model (Table 8, p.15): e.g. LLaMA2-7B 2.02 = v6/k4096, no outliers; 2.26 = 1% outliers (v4, k8192) + v12, k1=k2=4096, 4 groups; LLaMA3-8B 2.24 = 1% outliers (v4, k8192) + v6/k4096 with 16 groups. Configs look tuned per model.

## Findings buried in appendices

- Without fine-tuning, RVQ gives nothing (Table 10 #4 vs #7); its benefit is extra trainable parameters.
- Group count 1 to 4 has no effect on W2 (Table 10 #14 to #16).
- v=2 at 2 bits fails completely (ppl 14800), i.e. short-vector VQ with GPTQ-style feedback is no better than scalar at 2 bits.
- DB-LLM AvgQA numbers are copied from that paper and "do not align with our FP16 results" (App. A.1, p.11).
- GPTVQ numbers are the authors' own reproduction with released code; no released 2-bit models.
- AQLM 1.97-bit 13B model not released; QuIP# quantization cost not measured.
- LLaMA-3 C4 results omitted "due to alignment issues with the C4 dataset" (p.7); no QuIP#/AQLM baselines on LLaMA-3.

## Contradictions and inconsistencies

Stated against other work:

- Against GPTVQ: multi-column vectors accumulate error and limit vector length (pp.2, 4, 5, 7).
- Against QuIP#: incoherence processing hurts inference throughput (p.2, p.4, p.9).
- Against AQLM: training-based codebook learning is too expensive (p.2, p.4).

Internal:

- Mistral perplexity gain: abstract/conclusion say 0.38 to 0.68, contribution list (p.2) says 0.38 to 0.5. Table 3 supports 0.38 (vs QuIP# 6.02) and 0.68 (vs AQLM 6.32).
- Text p.7 says LLaMA-2 7B W2 improves "by 0.5 and 0.3 compared to the previous best results" at 2 to 2.02 bits; against QuIP# at 2 bits the gap is 6.19 vs 6.13 = 0.06. The 0.5 is against AQLM 2.02 (6.64).
- Throughput "1.6 to 1.8x" over AQLM: Table 2 ratios are 39.9/19.4 (about 2.06), 35.7/19.6 (about 1.82), 26.9/16.5 (about 1.63), 18.5/16.5 (about 1.12).
- Error-feedback formula: `H_{q,:}` in text vs `H^{-1}` in Algorithm 1.
- Hardware: "4x 80GB A100" (p.9) vs "8xH100" (Table 9).
- Table 5 13B GPTVQ row duplicated from 7B.
- Citation "OPTQ" for GPTQ in references; method called GPTQ throughout.

## Limitations and open questions

Stated (Sec. 7, p.9): 70B models could not be fine-tuned long enough, so only parity with baselines; few LLaMA-3 baselines.

Not addressed:

- No calibration-sensitivity study; sequence length unstated; single calibration set (C4) which is also an evaluation set.
- No seeds or variance; many headline margins are 0.01 to 0.06 ppl.
- End-to-end fine-tuning setup undisclosed, yet it supplies the largest single gain; the PTQ-only 2-bit result on 13B is 6.07 to 6.29, which is worse than QuIP# (5.35) and AQLM (5.41 to 5.65) in Table 2, whose numbers also include fine-tuning.
- Independent-layer quantization leaves cross-layer error entirely to fine-tuning; no experiment with sequential (quantized-input) Hessians.
- "Hessian predominantly diagonal" and "local optimum" assumptions untested for LLM layers.
- Only weight-only quantization; no activation quantization; QA tasks only, no generation benchmarks.
- No results below 2 bits despite the "extreme low-bit" framing and the 1.002-bit worked example.
