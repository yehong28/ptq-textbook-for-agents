# BiLLM: Pushing the Limit of Post-Training Quantization for LLMs

- **Title on page 1:** "BiLLM: Pushing the Limit of Post-Training Quantization for LLMs" (matches filename).
- **Authors (p.1):** Wei Huang (1), Yangdong Liu (2), Haotong Qin (3, corresponding), Ying Li (2), Shiming Zhang (1), Xianglong Liu (2), Michele Magno (3), Xiaojuan Qi (1).
- **Affiliations (p.1):** (1) The University of Hong Kong; (2) Beihang University; (3) ETH Zurich.
- **Venue/date (p.1):** Proceedings of the 41st ICML, Vienna, PMLR 235, 2024. arXiv:2402.04291v2 [cs.LG], 15 May 2024.
- **Code (p.1):** https://github.com/Aaronhuang-778/BiLLM
- **Source read:** `ptq/inbox/text/BiLLM.txt` (page-marked extraction); page count (20) and page-1 title cross-checked against `ptq/inbox/pdf/BiLLM.pdf` with pypdf.

## Read coverage

- Pages 1-20 of 20 read in full (main text pp.1-9, impact statement + references pp.10-11, Appendices A-G pp.12-20).
- Appendices read: A (Algorithm 2), B (quantization error), C (search curves), D (PTB/C4 + zero-shot), E (block-size ablation), F (dialog examples), G (weight/Hessian distributions).
- Not readable from text extraction: the plotted content of Figures 2, 5, 6, 8, 9, 10, 13, 14, 15 (only captions and axis labels extracted; Figure 8 ablation has no numeric values in the text). Bar-chart numbers of Figures 1, 7, 11 were extracted as loose number lists; my method/dataset assignment for them is inferred from order and cross-checked against tables where possible (flagged below).

## Core problem

Existing LLM PTQ (RTN, GPTQ) collapses at <= 3 bits and PB-LLM needs a large share of INT8 weights (average 1.7 bits at 10% INT8) (p.2). BiLLM targets weight-only PTQ binarization at about 1.07-1.11 average "weight bits", no fine-tuning, on top of the GPTQ/OBC block-wise error-compensation framework (pp.2, 6).

Two empirical premises (p.2, Appendix G pp.16, 18-20):
1. Hessian-based sensitivity is long-tailed; salient elements concentrate in particular columns/rows (strongly in attention Out Projection; more dispersed in FC layers; Figure 15 p.20).
2. Weight magnitudes are bell-shaped (Gaussian/Laplace-like); after removing salient columns the remainder is closer to symmetric (Figure 5 p.5).

## Mathematics

**Binarization (Eqs. 1-2, p.3).** $W_b = \alpha\cdot\mathrm{sign}(W_f)$, row-wise (per output channel) scale $\alpha\in\mathbb{R}^n$.

**Sensitivity (Eq. 3, p.4).** $s_i = \dfrac{w_i^2}{[H^{-1}]_{ii}^2}$, with $H = 2XX^\top$ (Algorithm 1 line 1, p.6). In Algorithm 2 (p.12) the denominator is the Cholesky factor block: $S = W^2/[H^c_{b:b+\beta,\,b:b+\beta}]^2$, column score = `sum(abs(S))` over dim 0, then top-k.

**Optimal scale (Eq. 4, p.4).** $\arg\min_{\alpha,B}\|W-\alpha B\|^2$ has $B=\mathrm{sign}(W)$, $\alpha = \|W\|_{\ell_1}/(n\times k)$ as printed (Algorithm 2 `binary` uses $\alpha=\|W\|_{\ell_1}/m$, i.e. per row).

[DERIVED, not in PDF] For one row $w\in\mathbb{R}^m$: $\|w-\alpha b\|^2 = \|w\|^2 - 2\alpha\, b^\top w + \alpha^2 m$. Maximising $b^\top w$ gives $b=\mathrm{sign}(w)$, $b^\top w=\|w\|_1$; setting $\partial/\partial\alpha=0$ gives $\alpha^*=\|w\|_1/m$ and residual error $E_1=\|w\|^2-\|w\|_1^2/m$.

**Salient column count search (Eq. 5, p.4).**
$$\arg\min_{W_{uns}} \|W-(\alpha_{sal}\,\mathrm{sign}(W_{sal})\cup\alpha_{uns}\,\mathrm{sign}(W_{uns}))\|^2$$
Columns sorted by salience; the only free variable is how many go to the salient group (the text says "number of rows in $W_{sal}$" although selection is per column; the paper uses "rows" and "columns" interchangeably here and in Algorithms 1-2). Note the search objective uses plain single binarization of both groups, not the residual binarization actually applied afterwards (Algorithm 2 `salient`, lines 6-8, p.12).

**Binary residual approximation (Eqs. 6-8, pp.4-5).**
$$\alpha_o^*,B_o^*=\arg\min\|W-\alpha_oB_o\|^2,\quad \alpha_r^*,B_r^*=\arg\min\|(W-\alpha_o^*B_o^*)-\alpha_rB_r\|^2,\quad W\approx\alpha_o^*B_o^*+\alpha_r^*B_r^*$$
Paper's argument: $E_{rb}=\|W-\alpha_o^*B_o^*-\alpha_r^*B_r^*\|^2\le\|W-\alpha_o^*B_o^*\|^2$ because $\alpha_r=0$ is feasible in the second problem (p.5).
[DERIVED, not in PDF] With $r=w-\alpha_o^*b_o^*$: $E_{rb}=\|r\|^2-\|r\|_1^2/m$, so the reduction is exactly $\|r\|_1^2/m>0$ unless $r=0$. This is greedy, not the jointly optimal 2-term binary expansion. Salient columns cost 2 bits each.

**Bell-shaped splitting (Eqs. 9-13, p.5).** Assume symmetric PDF $g$ on $[-m,m]$: $\theta_q^2 = 2\int_0^m(\alpha-x)^2g(x)\,dx$. Split non-salient weights at break-point $p$ into concentrated $A_c=[-p,p]$ and sparse $A_s=[-m,-p]\cup[p,m]$, each with its own scale:
$$\theta_{q,p}^2=\|W_s-\alpha_sB_s\|^2+\|W_c-\alpha_cB_c\|^2,\quad \alpha_s=\tfrac{1}{n_s}\|W_s\|_{\ell_1},\ \alpha_c=\tfrac{1}{n_c}\|W_c\|_{\ell_1},\quad p^*=\arg\min_p\theta_{q,p}^2$$
Claimed convex with a global minimum for ideal Gaussian (cites Fang et al. 2020; You 2010); for real weights a percentile grid search is used and the empirical curve is said to stay convex (Figure 10, p.14).
[DERIVED, not in PDF] Effectively the non-salient weights use a 4-level symmetric non-uniform codebook $\{\pm\alpha_c,\pm\alpha_s\}$ (2 bits of information per weight: sign + group), which the paper accounts as 1 "weight bit" + 1 "storing/flag bit".

**Bit accounting (Eq. 14, p.6).** $N_{param}=2r_{salient}+1(1-r_{salient})$; $N_{storing}=1+1/b_{size}$. Example given: 10% salient, block 128 -> 1.1 parameter bits **and** 1.008 flag bits. Paper's position: flag bits "do not participate in the computation" so they do not count toward the headline bit-width.

**Appendix B (pp.12-13).** Generic uniform-quantizer MSQE (Eqs. 15-21) specialised to binarization, reproducing Eq. 9. No new result; Eqs. 19-20 have notation slips ($f$ vs $g$, $dx$ vs $dy$, a stray square).

## Algorithm (Algorithms 1-2, pp.6, 12)

```
BinaryLLM(W in R^{n x m}, X calibration, beta block size, lambda damping):
  H  = 2 X X^T
  Hc = Cholesky((H + lambda I)^{-1})
  B  = 0
  for b = 0, beta, 2beta, ...:
      Wb   = W[:, b:b+beta]
      cols = salient(Wb, Hc)                 # top-k columns by sum |w^2 / Hc_diag^2|, k searched
      B1   = res_approximation(Wb[:, cols])   # binary(W) + binary(W - binary(W))
      p*   = seg_search(Wb[:, not cols])      # p = i * max|W|, i = 0.1,0.2,... grid
      B2   = binary(Wb[|w| <= p*, not cols])
      B3   = binary(Wb[|w| >  p*, not cols])
      B[:, b:b+beta] = B1 + B2 + B3
      E = (W[:, b:b+beta] - B[:, b:b+beta]) / Hc[b:b+beta, b:b+beta]
      W[:, b+beta:] -= E * Hc[b:b+beta, b+beta:]      # block-wise OBC only
  return B

salient(W, Hc): for i in 1..len(cols): e_i = ||W - (binary(W[:, top-i]) U binary(W[:, rest]))||^2 ; return top-argmin_i
binary(W): alpha = ||W||_1 / m (row-wise); return alpha * sign(W)
```

Key deviation from GPTQ: **column-wise (within-block) error compensation is removed; only block-to-remaining-columns compensation is kept** (p.6: "By retaining only block-wise compensation ... and eliminating column-wise quantization error compensation"), justified by efficiency and "effectiveness of distribution exploration" (the binarization scales and break-point are computed on the whole block at once, which would be invalidated by column-by-column weight updates).

## Empirical numbers

All perplexities, block size 128 unless noted.

**Table 1 (p.6), average bits after structural search + residual:** OPT 1.10 / 1.12 / 1.12 / 1.13 (7B, 13B, 30B, 66B); LLaMA 1.09 / 1.09 / 1.10 / 1.10 (7B, 13B, 30B, 65B); LLaMA2 1.07 / 1.08 / N/A / 1.09 (7B, 13B, -, 70B).

**Table 2 (p.7), OPT, WikiText2 PPL (1.3B / 2.7B / 6.7B / 13B / 30B / 66B):**

| Method | Bits | 1.3B | 2.7B | 6.7B | 13B | 30B | 66B |
|---|---|---|---|---|---|---|---|
| FP | 16 | 14.62 | 12.47 | 10.86 | 10.13 | 9.56 | 9.34 |
| RTN | 3 | 13337.38 | 15594.72 | 5797.32 | 3357.01 | 1566.00 | 6126.09 |
| GPTQ | 3 | 20.97 | 16.88 | 14.86 | 11.61 | 10.27 | 10.51 |
| RTN | 2 | 11272.65 | 9505.76 | 28363.14 | 194086.78 | 169616.47 | 1165864.25 |
| GPTQ | 2 | 115.17 | 61.59 | 50.19 | 21.36 | 15.71 | 82.10 |
| RTN | 1 | 17165.72 | 36516.69 | 11550.91 | 6986.35 | 6485.99 | 184796.30 |
| GPTQ | 1 | 14884.73 | 14144.58 | 10622.81 | 15196.96 | 12478.37 | 13106.45 |
| PB-LLM | 1.70 | 265.52 | 124.35 | 105.16 | 81.92 | 25.14 | 29.09 |
| BiLLM | 1.11 | 69.97 | 49.55 | 35.36 | 18.82 | 12.71 | 12.06 |

**Table 3 (p.8), LLaMA / LLaMA2, WikiText2 PPL:**

| Family | Method | Bits | 7B | 13B | 30B | 65B/70B |
|---|---|---|---|---|---|---|
| LLaMA | FP | 16 | 5.68 | 5.09 | 4.10 | 3.53 |
| LLaMA | RTN | 2 | 106767.34 | 57409.93 | 26704.36 | 19832.87 |
| LLaMA | GPTQ | 2 | 152.31 | 20.44 | 13.01 | 8.78 |
| LLaMA | RTN | 1 | 168388.00 | 1412020.25 | 14681.76 | 65253.24 |
| LLaMA | GPTQ | 1 | 267001.72 | 113894.12 | 67093.73 | 25082.88 |
| LLaMA | PB-LLM | 1.70 | 102.36 | 36.60 | 33.67 | 12.53 |
| LLaMA | BiLLM | 1.09 | 35.04 | 15.14 | 10.52 | 8.49 |
| LLaMA2 | FP | 16 | 5.47 | 4.88 | N/A | 3.32 |
| LLaMA2 | RTN | 2 | 17788.93 | 51145.61 | N/A | 26066.13 |
| LLaMA2 | GPTQ | 2 | 60.45 | 19.70 | N/A | 9.12 |
| LLaMA2 | RTN | 1 | 157058.34 | 47902.32 | N/A | 160389.91 |
| LLaMA2 | GPTQ | 1 | 115905.67 | 9387.80 | N/A | 74395.42 |
| LLaMA2 | PB-LLM | 1.70 | 69.20 | 151.09 | N/A | 28.37 |
| LLaMA2 | BiLLM | 1.08 | 32.48 | 16.77 | N/A | 8.41 |

**Table 4 (p.8), Vicuna (WikiText2 / PTB / C4):** Vicuna-7B: GPTQ-2bit 109.56 / 6227.73 / 64.28; PB-LLM-1.7 68.01 / 477.52 / 67.23; BiLLM-1.08 33.00 / 332.17 / 36.24. Vicuna-13B: GPTQ-2bit 41.75 / 465.94 / 40.57; PB-LLM-1.7 362.17 / 772.44 / 346.16; BiLLM-1.08 36.57 / 300.31 / 28.76.

**Figure 7 (p.8), PTB / C4 [assignment inferred from extraction order; BiLLM values confirmed against Table 9]:**
- LLaMA-7B: GPTQ-2bit 2020.51 / 101.3; PB-LLM-1.7 891.15 / 100.38; BiLLM 421.27 / 39.59.
- LLaMA2-7B: GPTQ-2bit 9564.53 / 43.24; PB-LLM-1.7 5361.30 / 80.15; BiLLM 3877.38 / 40.52.
- OPT-6.7B: GPTQ-2bit 80.43 / 40.47; PB-LLM-1.7 193.95 / 89.85; BiLLM 73.63 / 43.16.

**Figure 11 (p.15), PTB / C4 [assignment inferred from extraction order, not cross-checkable]:**
- LLaMA-13B: GPTQ 196.7 / 21.2; PB-LLM 213.17 / 39.51; BiLLM 85.32 / 16.93.
- LLaMA-30B: GPTQ 83.23 / 15.38; PB-LLM 141.09 / 35.85; BiLLM 47.54 / 12.26.
- LLaMA-65B: GPTQ 63.9 / 11.56; PB-LLM 66.8 / 16.92; BiLLM 46.99 / 11.12.
- LLaMA2-13B: GPTQ 470.34 / 29.47; PB-LLM 719.25 / 144.59; BiLLM 332.09 / 27.54.
- OPT-1.3B: GPTQ 163.72 / 69.07; PB-LLM 278.52 / 180.05; BiLLM 103.82 / 66.51.
- OPT-2.7B: GPTQ 87.22 / 57.75; PB-LLM 143.93 / 96.13; BiLLM 76.99 / 45.82.
- OPT-13B: GPTQ 27.16 / 18.83; PB-LLM 110.47 / 53.26; BiLLM 26.98 / 19.89.
- OPT-30B: GPTQ 20.86 / 15.13; PB-LLM 35.05 / 25.29; BiLLM 21.24 / 16.15.
- OPT-66B: GPTQ 109.49 / 61.01; PB-LLM 45.24 / 34.98; BiLLM 18.57 / 14.13.
- Under this reading, **2-bit GPTQ beats 1.1-bit BiLLM on C4 for OPT-6.7B, OPT-13B, OPT-30B and on PTB for OPT-30B** — the paper's text only says BiLLM is "generally still relatively better" (p.14).

**Table 8 (p.15), zero-shot accuracy (PIQA / BoolQ / OBQA / Winogrande / ARC-e / ARC-c / Hellaswag):**
- LLaMA-7B: GPTQ-2 52.8 / 50.0 / 28.2 / 49.3 / 26.6 / 29.5 / 26.3; PB-LLM-1.7 54.6 / 59.7 / 30.4 / 50.6 / 28.2 / 24.6 / 28.7; BiLLM-1.09 61.2 / 62.7 / 31.8 / 51.1 / 36.0 / 25.7 / 36.8.
- LLaMA2-7B: GPTQ-2 51.1 / 43.9 / 29.0 / 50.8 / 26.6 / 28.5 / 26.3; PB-LLM-1.7 53.8 / 62.3 / 30.2 / 49.3 / 28.0 / 25.0 / 27.7; BiLLM-1.08 60.6 / 61.8 / 33.2 / 52.4 / 36.2 / 24.4 / 34.8.
- OPT-6.7B: GPTQ-2 56.6 / 51.1 / 25.6 / 51.2 / 31.3 / 22.9 / 30.4; PB-LLM-1.7 57.6 / 55.5 / 24.2 / 47.7 / 33.2 / 21.0 / 31.0; BiLLM-1.11 58.6 / 62.2 / 29.0 / 51.5 / 34.1 / 23.9 / 31.9.
- No FP16 row is given. Winogrande ~50 and ARC-c ~25 are at chance level for all three methods; GPTQ-2bit wins ARC-c on both LLaMA models.

**Table 5 (p.9), model size FP16 -> BiLLM:** LLaMA-7B 13.5 -> 1.5 GB; LLaMA2-7B 13.5 -> 1.6; LLaMA-13B 24.2 -> 2.7; LLaMA2-13B 25.0 -> 2.8; LLaMA-30B 60.5 -> 6.1; LLaMA-65B 121.0 -> 14.8; "LLaMA-70B" 129.3 -> 15.4 (presumably LLaMA2-70B).

**Table 6 (p.9), OPT-30B:** BiLLM 1.11 bits, 9.70% of FP16 memory, PPL 12.71; PB-LLM (10%) 1.7 bits, 16.50%, 25.14; GPTQ 2 bits, 13.30%, 15.71. Memory formula in footnote: (binary non-salient + residual binary salient + CSR-compressed bitmap + scaling factors) / FP weight size.

**Table 7 (p.9), memory vs FP16 OPT:** BiLLM 9.40% (1.3B), 9.50% (2.7B), 9.30% (6.7B), 9.70% (13B), 9.70% (30B); GPTQ-2bit 13.30% throughout. Text: BiLLM is "about 69.9%" of 2-bit memory.

**Table 9 (p.16), block-size ablation (WikiText2 / PTB / C4):**

| Model | 512 | 256 | 128 | 64 | 32 |
|---|---|---|---|---|---|
| LLaMA-7B | 74.14 / 1078.90 / 81.76 | 48.91 / 574.34 / 57.60 | 35.04 / 421.27 / 39.59 | 27.23 / 399.81 / 27.74 | 17.56 / 263.39 / 19.85 |
| LLaMA2-7B | 52.90 / 267.82 / 43.86 | 43.69 / 232.34 / 43.21 | 32.48 / 3877.38 / 40.52 | 20.12 / 830.36 / 24.46 | 13.58 / 440.40 / 17.34 |
| OPT-6.7B | 151.81 / 257.22 / 101.96 | 84.42 / 116.44 / 77.25 | 35.36 / 73.63 / 43.16 | 33.36 / 48.16 / 31.94 | 20.48 / 31.02 / 21.47 |

**Figure 8 (p.8), ablation:** qualitative only in extraction (log-scale plot). Stated finding (p.9): OPT-6.7B is more sensitive to non-salient splitting, LLaMA-7B to salient residual approximation; both components help over the RTN baseline.

## Calibration setup and sensitivity

- **Not stated in the PDF.** The paper only says $X\in\mathbb{R}^{r\times d}$ is "calibration data" (Algorithm 1, p.6) and that evaluation uses WikiText2, PTB and "a part of the C4" (p.7). No calibration dataset, sample count or sequence length appears anywhere in the 20 pages.
- [FROM MEMORY] The released code follows the GPTQ/PB-LLM pipeline (128 calibration segments of 2048 tokens; C4 or WikiText2 selectable). Verify against the repo before citing.
- **No calibration-sensitivity experiment** (no variation of calibration set, sample count, or seed; no error bars).
- Indirect evidence of fragility: PTB perplexities are very large and erratic (LLaMA2-7B PTB = 3877.38 at block 128 vs 232.34 at block 256 and 830.36 at block 64, Table 9 p.16; Vicuna-7B GPTQ-2bit PTB 6227.73, Table 4 p.8), which suggests strong dependence on calibration/eval distribution match, but the paper does not analyse it.

## 2 / 3 / 4-bit behaviour

- The paper is a 1-bit paper; BiLLM itself is only run at ~1.07-1.13 bits. 2/3-bit numbers exist only for RTN/GPTQ baselines.
- **3-bit (OPT only, Table 2 p.7):** GPTQ stays near FP (e.g. 30B 10.27 vs 9.56); RTN already collapsed (thousands). Paper claims BiLLM at >= 30B is "nearly equivalent" to 3-bit GPTQ (12.71 vs 10.27 on 30B; 12.06 vs 10.51 on 66B).
- **2-bit:** GPTQ degrades sharply and size-dependently (OPT 115.17 at 1.3B -> 15.71 at 30B, but 82.10 at 66B; LLaMA-7B 152.31, LLaMA2-7B 60.45, LLaMA-65B 8.78). BiLLM at ~1.1 bits beats 2-bit GPTQ on WikiText2 everywhere in Tables 2-3, but the margin shrinks with size (LLaMA-65B 8.49 vs 8.78; LLaMA2-70B 8.41 vs 9.12).
- **4-bit:** only in Figure 1 (p.1), as loose numbers. Reading the two series as RTN and GPTQ at 16/8/4/3/2/1 bits: RTN 5.68 / 5.68 / 6.28 / 25.53 / 106767.33 / 168388; GPTQ 5.68 / 5.68 / 6.19 / 11.1 / 152.31 / 267001.71 [assignment inferred]. So 4-bit is near-lossless for both, 3-bit separates RTN (25.53) from GPTQ (11.1), 2-bit is the cliff.
- **1-bit:** GPTQ with plain 1-bit grid is as bad as or worse than RTN (LLaMA-7B GPTQ 267001.72 vs RTN 168388.00, Table 3) — second-order compensation does not rescue a bad quantizer.

## Cross-layer / cross-block error interaction

- Nothing on cross-layer or cross-transformer-block error propagation. The objective is strictly layer-wise ($H=2XX^\top$ per linear layer); no block reconstruction, no discussion of accumulated error with depth or of whether layer inputs come from the quantized or FP prefix. [FROM MEMORY] The GPTQ pipeline it inherits feeds each block the outputs of the already-quantized preceding blocks.
- "Block" in this paper means a **group of beta columns inside one weight matrix** (OBC lazy-batch block), not a transformer block.
- Within-matrix interaction that is discussed: (a) only block-wise compensation is kept, column-wise is dropped (p.6); (b) OBC updates "could change the distribution of weights" in later blocks, which is the stated reason for searching $p^*$ per block instead of using a closed form (p.5); (c) OBC updates "introduce fluctuations in the search curve" for salient columns (p.14).
- Table 9 (p.16) shows strong dependence on beta: smaller blocks = more frequent compensation + more scales + (probably) more salient columns, large PPL gains (LLaMA-7B 74.14 at 512 -> 17.56 at 32).

## Compute cost

- Single 80 GB NVIDIA A100 for everything (pp.6-7).
- 7B model binarized "within 0.5 hours" / "merely 30 minutes" (abstract p.1, p.5). No timing table, no timings for larger models, no comparison with GPTQ/PB-LLM runtime.
- No inference speed or latency measurement. The paper concedes "binarized GEMM is hard to implement directly due to fine-grained grouping" (p.9); benefits claimed are storage and GPU memory only.

## Hidden assumptions and implementation tricks

1. **Headline bit-width excludes the group-membership bit.** Eq. 14 (p.6) gives $N_{storing}=1+1/b_{size}\approx1.008$ flag bits per weight in addition to ~1.1 parameter bits. The non-salient mask is unstructured (element-wise $|w|\le p^*$), so it needs a per-element bitmap.
2. [DERIVED, not in PDF] Table 6's own memory figure contradicts a pure 1.11-bit reading: 9.70% of FP16 = 1.55 bits/weight (with a "CSR compressed bitmap"), versus 13.30% = 2.13 bits for GPTQ-2bit and 16.50% = 2.64 bits for PB-LLM. On the paper's own memory accounting BiLLM is ~0.73x the size of 2-bit GPTQ, not ~0.55x. Table 5 gives 1.5 GB / 13.5 GB = 11.1% for LLaMA-7B (~1.78 bits/weight equivalent over the whole checkpoint). How a bitmap of near-0.5 density compresses under CSR is not explained.
3. Row-wise scales: each row of each beta-column block carries up to 4 scales ($\alpha_c,\alpha_s$ for non-salient, $\alpha_o,\alpha_r$ for salient); the scale overhead grows as beta shrinks. Table 9 reports no bit-width or memory per block size, so the block-32 gains are confounded with extra storage (the appendix text admits "more scale is used ... also increases the weighting overhead", p.16).
4. Salient-column search is restricted to **3 to 30 columns per block** (Appendix C, p.13), although Algorithm 2 loops over `1..len(rows)`. With beta = 128 that bounds the salient ratio to roughly 2.3%-23% per block.
5. Salient count is chosen by a search that scores single (non-residual) binarization (Algorithm 2 lines 6-8), while the salient group is then residual-binarized; the search objective is unweighted Frobenius error, the Hessian is used only for ranking.
6. Break-point grid: Algorithm 2 prints `for i = 0.1, 0.2, 0.3, ..., 9` with $p=i\cdot\max|W|$ (p.12) — presumably 0.9; main text calls it a "percentile search" but it is a fraction-of-max grid. One $p^*$ per block shared by all rows.
7. $\mathrm{sign}(0)=+1$ (Eq. 2).
8. Baseline PB-LLM is run at 10% INT8 salient weights (1.7 bits) only; GPTQ baselines use block 128.
9. Symmetric zero-centred PDF assumed for non-salient weights (Eq. 9), no mean subtraction before binarization.

## Findings buried in appendices

- Table 9 (p.16): block size is the single most powerful knob reported (2-4x PPL change), larger than the method-vs-baseline gaps at large model sizes; default 128 is chosen as a "balance" without a bits/memory column.
- Table 9: LLaMA2-7B PTB is non-monotonic in block size (267.82 / 232.34 / 3877.38 / 830.36 / 440.40) — the default setting is the worst.
- Appendix C (p.14): FC (feed-forward) layers have scattered salient weights and the search pushes them toward more salient columns; Out Projection has the most column-concentrated salience (p.16, Figure 15).
- Appendix C (p.13): salient search bounded to 3-30 columns (not in main text).
- Figure 11 (p.15): several cases where 2-bit GPTQ matches or beats BiLLM on C4/PTB for OPT (see above).
- Table 8 (p.15): no FP baseline; several tasks at chance.
- Figure 12 (p.17): qualitative dialog examples (LLaMA-13B, Vicuna-13B) where BiLLM-1.1bit gives coherent answers and PB-LLM-1.7bit does not.

## Contradictions and inconsistencies stated or visible in the paper

- Versus prior work, as stated by the paper: PB-LLM is said to need "over 30%" of weights at 8 bits for reasonable answers (p.3) whereas BiLLM uses none; methods designed for 8/4-bit (AWQ, OWQ, SmoothQuant etc.) are declared "unsuitable for binarization" and excluded without being run (p.7); high-order residual quantization (Li et al. 2017) is applied to the whole matrix whereas BiLLM applies it only to salient columns (p.4); GPTQ's column-wise compensation is deliberately removed (p.6).
- Internal: Figure 1 (p.1) is captioned LLaMA-13B, but its RTN/GPTQ values (5.68 FP; 106767.33 / 168388; 152.31 / 267001.71) equal the **LLaMA-7B** rows of Table 3, while the BiLLM point 15.14 is the LLaMA-13B value. Figure 1 also shows PB-LLM at 838.13 and p.2 says PB-LLM "only maintains a perplexity metric of around 800" at 1.7 bits, but Table 3 gives PB-LLM 102.36 (7B) and 36.60 (13B).
- Intro says 1.07-1.11 average bits (p.2); Table 1 shows OPT up to 1.13; Table 2 labels OPT as 1.11.
- p.9 text cites "Table A.1", which does not exist (apparently Table 6); Table 6 footnote contains a leftover "[R6]" rebuttal tag.
- p.9 claims 41.57% memory improvement vs PB-LLM; from Table 6, (16.50-9.70)/16.50 = 41.2% [DERIVED]. The other three percentages (27.07%, 49.44%, 19.10%) reproduce.
- Anomalies not commented on: PB-LLM LLaMA2-13B 151.09 > 7B 69.20 (Table 3); PB-LLM Vicuna-13B 362.17 > 7B 68.01 (Table 4); GPTQ-2bit OPT-66B 82.10 vs 15.71 at 30B (Table 2).

## Limitations and open questions

- No calibration details or sensitivity; no seeds/variance.
- True storage is ~1.5-2.1 bits/weight depending on how the group bitmap is counted; a fair comparison would be against 2-bit methods with non-uniform/4-level codebooks at equal memory. BiLLM's non-salient quantizer is effectively a 4-level symmetric codebook per row-block.
- No actual inference kernel or speed result; weights only, activations FP.
- WikiText2 PPL 8.4-35 vs FP 3.3-5.7 for LLaMA is still a large gap; zero-shot accuracy near chance on several tasks.
- Layer-wise objective only; no study of error accumulation across depth, and no ablation isolating the removal of column-wise compensation.
- Block-size ablation is confounded with storage overhead; does block 32 at honest bit accounting still beat block 128?
- Is the convexity of the break-point curve (Figure 10) robust beyond the first transformer block of OPT-6.7B, the only case shown?
- Greedy residual binarization vs jointly optimised two-term (or alternating) expansion not compared.
