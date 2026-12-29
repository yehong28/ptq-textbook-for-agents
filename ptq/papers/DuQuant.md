# DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs

## Bibliographic (as printed, p.1)
- **Title**: DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs (matches filename `DuQuant.pdf`).
- **Authors**: Haokun Lin*, Haobo Xu*, Yichen Wu*, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun (corr.), Ying Wei (corr.). (* equal contribution)
- **Affiliations**: School of AI, University of Chinese Academy of Sciences; Tsinghua University; NLPR & MAIS, Institute of Automation, CAS; City University of Hong Kong; Zhejiang University.
- **Venue / date / id**: NeurIPS 2024 (38th); arXiv:2406.01721v3 [cs.CL], 1 Nov 2024. Code: https://github.com/Hsu1023/DuQuant

## Read coverage
- Source read: `ptq/inbox/text/DuQuant.txt` (page-marked), all 29 PDF pages (page count confirmed against the PDF with pypdf).
- pp.1-10 main text; p.11 acknowledgements; pp.11-15 references (skimmed); pp.16-29 Appendices A-I, all read.
- Figures are images: only captions and embedded tick labels were available. Fig. 5 bar values were read from the extracted labels; assignment to bars is inferred (see below). No NeurIPS checklist is present in this PDF.
- Extraction caveats: checkmark columns in Table 6 and Table 7 lost their column positions (see those sections). Eq. (1), (2), (5) were reconstructed from fragmented glyphs.

## Core problem
W4A4 (weight + activation) PTQ of LLMs collapses with existing methods because of activation outliers. The paper separates two kinds (Sec. 2, pp.2-3, Fig. 1 p.2):
- **Normal outliers**: a few channels with large magnitude across all tokens.
- **Massive outliers**: extremely large values (approx. 1400 in LLaMA2-7B layer 1) at very few tokens; "approximately 1000 times greater than the median" (cited from [49]). The claimed new observation: they sit at the **input of the FFN down-projection** (not only at block outputs, as in [49, 36]).

Why existing methods fail (p.3): SmoothQuant's per-channel factor becomes huge for a massive outlier and creates new weight outliers in down_proj (Fig. 1c,d); OmniQuant and AffineQuant disable their learnable parameters on down_proj because of unstable gradients; QUIK keeps down_proj at INT8; Atom keeps 128 outlier channels at INT8.

## Mathematics

Linear layer $Y = XW$, $X\in\mathbb{R}^{T\times C_{in}}$, $W\in\mathbb{R}^{C_{in}\times C_{out}}$ (Sec. 3.1, p.3).

Uniform quantizer, Eq. (1) p.3:
$$X_q=\mathrm{clamp}\!\left(\left\lfloor \tfrac{X}{\Delta}\right\rceil+z,\,0,\,2^b-1\right),\quad \Delta=\frac{\max(X)-\min(X)}{2^b-1},\quad z=-\left\lfloor\tfrac{\min(X)}{\Delta}\right\rceil .$$
Per-token step for activations ($\Delta_X\in\mathbb{R}^{T\times 1}$), per-output-channel for weights ($\Delta_W\in\mathbb{R}^{1\times C_{out}}$).

Smoothing (p.4): $Y=(X\Lambda)(\Lambda^{-1}W)$, $\Lambda_j=\max|X_j|^{\alpha}/\max|W_j|^{1-\alpha}$.

**Rotation** (pp.4-5). Want orthogonal $R$ with $Y=(XR)(R^\top W)$ that targets the outlier channel. Greedy construction:
1. $d^{(1)}=\arg\max_j \max_i |X_{ij}|$.
2. Eq. (2): $R^1 = E_{d^{(1)}}\,\tilde R\,Q\,E_{d^{(1)}}$, $Q=\begin{pmatrix}1&0\\0&Q'\end{pmatrix}$. $E_{d}$ swaps column 1 and column $d$; $\tilde R$ is an orthogonal matrix whose **first row is uniform** (entries $1/\sqrt{2^n}$ per the proof, p.17); $Q'$ is a random orthogonal matrix that re-randomises the remaining columns.
   Derivation of the effect: after $E_d$ the outlier is in column 1; right-multiplying by $\tilde R$ sends a row vector $(o, x_2,\dots)$ to columns whose entry $k$ is $o\,\tilde R_{1k}+\sum_{m\ge2}x_m\tilde R_{mk}$, so the outlier $o$ contributes $o/\sqrt{2^n}$ to every column of the block instead of $o$ to one.
3. $\hat R = R^1R^2\cdots R^n$, $n=\arg\min_{k\in[1:N]}\max_{i,j}|(XR^1\cdots R^k)_{ij}|$ (best prefix over $N$ greedy steps).

Block-diagonal approximation, Eq. (3) p.5: $\hat R=\mathrm{BlockDiag}(\hat R_{b_1},\dots,\hat R_{b_K})$, $\hat R_{b_i}\in\mathbb{R}^{2^n\times 2^n}$, $K=C_{in}/2^n$.

**Zigzag permutation** (p.5). $O_j$ = largest outlier of channel $j$; $M_{b_i}$ = mean of $O_j$ in block $i$; objective Eq. (4): minimise $\mathrm{Var}([M_{b_1},\dots,M_{b_K}])$. Sort channels by $O_j$ descending and deal them to blocks $1\to K$, then $K\to 1$, and so on (serpentine dealing). $P$ is a permutation matrix, so orthogonal.

**Full transform**, Eq. (5) p.5:
$$Y=\underbrace{[(X\Lambda)\hat R_{(1)}P\hat R_{(2)}]}_{XG}\cdot\underbrace{[\hat R_{(2)}^\top P^\top\hat R_{(1)}^\top\Lambda^{-1}W]}_{G^{-1}W}$$
then $Y\approx\Delta_{\hat X}\Delta_{\hat W}(\hat X_q-z_{\hat X})(\hat W_q-z_{\hat W})$ (Remark 2, p.6).

**Theorem 1** (Eq. 6, p.6; proof p.17): $\max_j O_j(X_{b_i}\hat R_{b_i})\le\max_j O_j(X_{b_i})$.
Proof sketch as printed: worst case is all column maxima in the same row; then the new max is $O_1/\sqrt{2^n}+\sum_{m\ge2}O_m\delta_m$ with orthonormality constraint on the coefficients; bound each $O_m\le O_1$ (true after the swap $E_{d^{(1)}}$).
- [MY READING, not in the PDF] The printed chain ends with $O_1\cdot\frac{1}{\sqrt{2^n}}+O_1\cdot\frac{\sqrt{2^n-1}}{\sqrt{2^n}}=O_1$, but $\frac{1+\sqrt{M-1}}{\sqrt M}>1$ for $M>2$, so that equality does not hold as written; the proof also bounds a sum by $(\cdot)\delta_m$ with a single coefficient and a norm notation that looks typo-ridden. The theorem is in any case guaranteed operationally by Algorithm 1, which only accepts a prefix that lowers the max (lines 16-19, p.26).

**Theorem 2** (Eq. 7, p.6; proof p.17): with $\delta=\max_i|O^{(i+1)}-O^{(i)}|$ over the sorted outliers,
$$M_{b_i}\le O^{(1)}+\frac{(2^nK-1)(2^{n-1}-1)}{2^n}\delta,\quad i=1,\dots,K.$$
It is a common upper bound for all blocks, not a variance bound. Proof indices on p.17 are partly garbled in extraction.

## Algorithm (pseudocode)

Algorithm 1 (p.26), per block, as printed:
```
get_rotation_matrix(X [T,C], R_tilde, N):
  R = I_C ; a = max|X|
  for k in 1..N:
    c = argmax_j max_i |X_ij|                 # outlier channel
    Q' = random orthogonal (C-1)x(C-1); Q = diag(1, Q')
    R' = R_tilde @ Q
    swap columns c and 0 of R'; swap rows c and 0 of R'   # = E_c R_tilde Q E_c
    R = R @ R' ; X = X @ R'
    if max|X| < a:  R_hat = R ; a = max|X|
  return R_hat
```
Whole method (Sec. 3.2, Remarks 1-2, App. C):
```
for each linear layer input (calibration statistics = mean activations over samples):
  Lambda <- SmoothQuant scaling (alpha = 0.6; 0.5 with LWC)
  find block b_k holding the largest outlier; R_b <- get_rotation_matrix on that block (N=256, 2^n=128)
  R(1) = BlockDiag(R_b, ..., R_b)             # ONE block matrix shared by all K blocks (Remark 2)
  P <- zigzag permutation from per-channel max after R(1)
  R(2) <- same construction on X Lambda R(1) P
  W <- R(2)^T P^T R(1)^T Lambda^-1 W ; apply G to activations online
  quantize: RTN, asymmetric, act clip 0.9, weight clip 0.8   (or LWC for weights)
Q/K and attention-output/V activation products: fixed Hadamard rotation instead
```

## Experimental setup
- Models: LLaMA1 7/13/30/65B, LLaMA2 7/13/70B, LLaMA3 8B/70B, Mistral-7B, Phi2-2.8B, Vicuna-v1.5 7B/13B (p.6).
- Quantizer: per-channel asymmetric weights, per-token asymmetric activations, all intermediate activations quantized except SoftMax output; query state also quantized (Table F20, p.25).
- Two variants: **DuQuant** (RTN) and **DuQuant+LWC** (OmniQuant learnable weight clipping, 20 epochs, batch 1, lr 5e-3, no weight decay; App. C p.18).
- Hardware: RTX 3090 (small), A100 (large) (p.18).

## Calibration setup and calibration-sensitivity evidence
- **Setup** (App. C, p.18): 128 random sequences from **WikiText2**, sequence length **2048**; evaluation sequence length 2048.
- **Calibration data is used only to locate outlier channels**, via the *mean* activation over samples ("mean activation values", p.24; "mean embeddings", p.27). No gradient learning in the RTN variant.
- **Dataset swap**, Table E17 (p.24), LLaMA2-7B W4A4, eval WikiText2 / C4: calib WikiText2 6.28 / 7.90; calib C4 6.25 / 7.87.
- **Calibration-free** (random token ids within vocab, 256 samples), Table E18 (p.24): LLaMA2-7B random 6.25 / 7.86 vs WikiText2 6.25 / 7.87; LLaMA2-13B random 5.45 / 7.05 vs WikiText2 5.44 / 7.05.
  - Inconsistency inside the paper: the "WikiText2" rows of E18 (6.25 / 7.87; 5.44 / 7.05) do not match the WikiText2-calibrated numbers elsewhere (6.28 / 7.90 in Tables 1, E17, E19; 5.42 / 7.05 in Table 1). The 7B value equals the *C4-calibrated* row of E17. Not explained in the text.
- **Sample count**, Table E19 (p.24), LLaMA2-7B, WikiText2 / C4 PPL: 16: 6.29 / 7.88; 32: 6.31 / 7.99; 64: 6.29 / 7.88; 128: 6.28 / 7.90; 256: 6.23 / 7.88. Non-monotonic, spread about 0.08 (Wiki) and 0.11 (C4). Runtime independent of sample count because means are used.
- Authors' interpretation (p.24): outliers are a property of the weights/modules, not of calibration data; they cite [67] (activation spikes in GLU-based LLMs) and [43] (calibration sets have diminishing effect on modern LLMs; OPT is sensitive, newer models are not).
- No seed variance, no error bars, no multi-seed calibration draws reported. All calibration ablations are on LLaMA2-7B/13B at W4A4 with the RTN variant; none for the LWC variant, which does learn from calibration data.
- Stated limitation (App. H, p.27): no specialised calibration-data selection strategy.

## Results by bit-width
The paper evaluates **only W4A4 and W6A6** (W8A8 treated as lossless per SmoothQuant, p.6). **There are no 2-bit or 3-bit results, and no weight-only settings.**

### W4A4 perplexity, Table 1 (p.7), WikiText2 / C4
| Model | FP16 | SmoothQuant | OmniQuant | AffineQuant | QLLM | Atom | DuQuant | DuQuant+LWC |
|---|---|---|---|---|---|---|---|---|
| 1-7B | 5.68 / 7.08 | 25.25 / 32.32 | 11.26 / 14.51 | 10.28 / 13.64 | 9.65 / 12.29 | 8.15 / 10.34 | 6.40 / 7.84 | 6.18 / 7.73 |
| 1-13B | 5.09 / 6.61 | 40.05 / 47.18 | 10.87 / 13.78 | 10.32 / 13.44 | 8.41 / 10.58 | 7.43 / 9.57 | 5.65 / 7.16 | 5.47 / 7.07 |
| 1-30B | 4.10 / 5.98 | 192.40 / 122.38 | 10.33 / 12.49 | 9.35 / 11.58 | 8.37 / 11.51 | 6.52 / 8.56 | 4.72 / 6.45 | 4.55 / 6.37 |
| 1-65B | 3.53 / 5.62 | 275.53 / 244.35 | 9.17 / 11.28 | - | 6.87 / 8.98 | 5.14 / 8.17 | 4.13 / 6.03 | 3.93 / 5.93 |
| 2-7B | 5.47 / 6.97 | 83.12 / 77.27 | 14.26 / 18.02 | 12.69 / 15.76 | 11.75 / 13.26 | 8.40 / 10.96 | 6.28 / 7.90 | 6.08 / 7.79 |
| 2-13B | 4.88 / 6.46 | 35.88 / 43.19 | 12.30 / 14.55 | 11.45 / 13.97 | 9.09 / 11.13 | 6.96 / 9.12 | 5.42 / 7.05 | 5.33 / 7.02 |
| 2-70B | 3.31 / 5.52 | 26.01 / 34.61 | NaN | - | 7.00 / 8.89 | NaN | 3.79 / 5.87 | 3.76 / 5.85 |

Atom reproduced without group-wise asymmetric quantization; Atom and OmniQuant did not handle grouped-query attention for 2-70B (caption, p.7).

### W4A4 zero-shot QA average (6 tasks)
- Table 2 (p.7), LLaMA1: 7B FP 64.09, Atom 56.88, DuQuant 61.76, +LWC 61.18; 13B FP 66.33, Atom 58.04, DuQuant 64.12, +LWC 63.84; 30B FP 67.44, Atom 59.50, DuQuant 65.15, +LWC 65.96; 65B FP 71.04, Atom 62.73, DuQuant 68.91, +LWC 68.73.
- Table D1 (p.18), LLaMA2: 7B FP 63.72, Atom 55.58, DuQuant 60.57, +LWC 61.01; 13B FP 66.08, Atom 58.29, DuQuant 63.47, +LWC 63.42; 70B FP 70.39, QLLM 58.62, DuQuant 67.89, +LWC 68.83.
- LWC does not consistently help accuracy at W4A4 (worse on 1-7B, 1-13B, 1-65B, 2-13B) even though it always lowers PPL.

### Other W4A4 results
- LLaMA3-8B, Table 5 (p.8): FP 6.14 / 8.88 / 9.91 (Wiki/C4/PTB), QA avg 74.22. W4A4: SmoothQuant 210.19 / 187.93 / 278.02, 40.97; OmniQuant 3.64e3 / 2.80e3 / 3.09e3, 36.08; AffineQuant 21.21e3 / 34.60e3 / 16.72e3, 36.29; Atom 22.14 / 31.83 / 40.04, 52.10; DuQuant 8.56 / 11.98 / 13.66, 66.21; +LWC 8.06 / 11.29 / 13.19, 67.72.
- LLaMA3-70B, Table D7 (p.20): FP 2.9 / 6.9 / 8.2, avg 80.1; SmoothQuant 9.6 / 16.9 / 17.7, 63.7; DuQuant 4.9 / 8.3 / 8.7, 76.6 (no LWC "due to time constraints").
- Mistral-7B / Phi2-2.8B, Table D6 (p.20), Wiki / C4: Mistral FP 5.25 / 7.75, RTN 306.26 / 300.07, SmoothQuant 100.59 / 158.02, OmniQuant 5490.31 / 6094.82, Atom 8.65 / 12.43, DuQuant 5.86 / 8.48. Phi2 FP 9.71 / 12.76, RTN 230.59 / 253.79, SmoothQuant 63.84 / 83.24, OmniQuant NaN, Atom 35.72 / 41.26, DuQuant 20.65 / 22.49 (still far from FP; text blames overflow in query/value products).
- MMLU Vicuna-13B, Table 3 (p.8), avg 0-shot / 5-shot: FP 54.54 / 55.78; SmoothQuant 22.82 / 25.84; OmniQuant 28.12 / 29.05; Atom 41.07 / 45.01; DuQuant 50.94 / 51.96; +LWC 51.08 / 51.61. Vicuna-7B, Table D2 (p.19): FP 49.07 / 50.22; Atom 36.14 / 37.15; DuQuant 45.44 / 46.13; +LWC 44.72 / 46.10.
- LongBench (max seq len 3500), Table 4 (p.8) avg over 8 tasks: Vicuna-7B FP 41.83, SmoothQuant 7.56, OmniQuant 3.43, Atom 34.34, DuQuant 40.37; Vicuna-13B FP 42.45, SmoothQuant 3.83, OmniQuant 4.77, Atom 37.36, DuQuant 40.32. 13-task averages in Tables D3/D4 (p.19): 7B FP 35.88, Atom 29.21, DuQuant 33.86; 13B FP 40.64, Atom 33.58, DuQuant 38.13.
- MT-Bench (GPT-4 judge), Fig. 3 (p.9): Vicuna-7B DuQuant vs Atom 68 wins / 16 losses, vs OmniQuant 155 wins / 1 loss (text p.8). Vs FP16, Table D5 (p.19): 7B 36 win / 56 tie / 68 loss; 13B 43 / 53 / 64. The text calls this "comparable", but DuQuant loses about twice as often as it wins against FP16 on 7B.

### W6A6 (near lossless)
- Table D8 (p.20), WikiText2: FP 5.68/5.09/4.10/3.53/5.47/4.88/3.31; DuQuant 5.73/5.13/4.14/3.57/5.53/4.92/3.35; +LWC 5.74/5.13/4.15/3.60/5.53/4.92/3.35; QLLM 5.89/5.28/4.30/3.73/5.91/5.08/3.55; OmniQuant 5.96/5.28/4.38/3.75/5.87/5.14/3.71; SmoothQuant 6.03/5.42/4.55/3.88/6.20/5.18/3.69. C4: FP 7.08/6.61/5.98/5.62/6.97/6.46/5.52; DuQuant 7.12/6.64/6.00/5.64/7.03/6.50/5.54.
- QA averages, Tables D9/D10 (p.21): DuQuant within about 0.6 of FP16 everywhere (e.g. 1-7B 63.73 vs 64.09; 2-13B 65.46 vs 66.08; 2-70B 70.34 vs 70.39; 1-65B 71.16 vs 71.04).
- LLaMA3-8B W6A6, Table 5 (p.8): DuQuant 6.27 / 8.38 / 10.77, avg 73.59; +LWC 6.27 / 8.38 / 10.78, 73.69. Note the printed W6A6 C4 PPL (8.38) is *below* FP16 (8.88) — suspicious, not commented on.

### Difference between bit-widths (what the paper supports)
- At 6 bits every method is near FP16, differences are a few tenths of PPL; LWC gives no gain (p.20: rotation + permutation alone are sufficient).
- At 4 bits the baselines separate by large factors and smoothing-only diverges (NaN / 1379 PPL in Table 6); LWC gives a consistent 0.03-0.5 PPL gain (larger on LLaMA3-8B: 8.56 -> 8.06).
- Nothing below 4 bits. Whether rotation + RTN survives at W3 or W2 is an open question the paper does not address.

## Ablations
- **Components**, Table 6 (p.9), LLaMA2-7B Wiki / C4 and LLaMA2-13B Wiki / C4. Checkmark column positions were lost in extraction; rows in printed order by number of checks:
  - 1 check: NaN / 1379.46; 160.30 / 203.87 (smooth only, per text)
  - 1 check: 8.48 / 10.63; 14.32 / 21.73
  - 2 checks: 7.92 / 10.64; 5.96 / 7.94 (identified as smooth + rotation 1, since it equals "w.o. Permutation" in Table E16 and Table F23)
  - 3 checks: 6.79 / 8.51; 6.06 / 8.03 (per text, rotation-permutation-rotation without smoothing)
  - 4 checks: 6.28 / 7.90; 5.42 / 7.05
  - The text lists only four configurations but the table has five rows; which single module the 8.48 row uses cannot be recovered from the extracted text (needs the PDF image). On 13B, the 2-check row (5.96) beats the 3-check row (6.06).
- **Outlier type**, Table 7 (p.9): one-check rows 18.16 / 26.42; 10.51 / 16.01 and 10.88 / 13.89; 7.87 / 10.52; both: 6.28 / 7.90; 5.42 / 7.05. Column positions lost; from the text (p.9) the worse row should be the one where down-projection inputs (massive) get smoothing only.
- **Block size**, Table E14 (p.23), 7B Wiki / C4 / time(s): 4: 18.69 / 26.48 / 64.4; 8: 10.77 / 15.04 / 53.8; 16: 8.69 / 11.46 / 48.2; 32: 6.96 / 8.85 / 48.3; 64: 6.38 / 8.07 / 50.1; 128: 6.28 / 7.90 / 48.6. 13B: 8.81 / 13.03 / 97.7; 7.02 / 9.68 / 80.8; 6.12 / 8.12 / 75.2; 5.61 / 7.35 / 76.2; 5.45 / 7.13 / 74.0; 5.42 / 7.05 / 74.0. Block sizes above 128 are not tested.
- **Greedy steps N**, Table E15 (p.23), 7B: 1: 6.60 / 8.41 / 22.9s; 4: 6.34 / 8.04 / 22.6s; 16: 6.32 / 7.98 / 28.8s; 64: 6.34 / 7.98 / 29.0s; 256: 6.28 / 7.90 / 48.6s; 1024: 6.31 / 8.01 / 129.7s. 13B: 5.48 / 7.12; 5.41 / 7.06; 5.43 / 7.05; 5.43 / 7.06; 5.42 / 7.05; 5.46 / 7.12. The authors say N=1024 "begins to overfit" (p.22). Gains beyond N=4 are within about 0.06 PPL.
- **Permutation algorithm**, Table E16 (p.23), 7B Wiki / C4 / variance / time: none 7.92 / 10.64 / 3.9e-2 / 27.5s; random 6.40 / 8.08 / 4.9e-3 / 89.5s; simulated annealing 6.26 / 7.89 / 1.7e-4 / 769.6s; zigzag 6.28 / 7.90 / 3.0e-4 / 48.6s. 13B: none 5.96 / 7.94 / 3.1e-2 / 44.7s; random 5.43 / 7.07 / 3.9e-3 / 148.6s; SA 5.42 / 7.06 / 1.5e-4 / 1257.8s; zigzag 5.42 / 7.05 / 2.5e-4 / 74.0s. Variance measured on layer-1 query-projection activations. **A random permutation recovers most of the gain** (6.40 vs 6.28; 5.43 vs 5.42).
- **Permutation count**, Fig. 5 (p.10) and text pp.9-10: one permutation is best; Perm 1 costs an extra 8.9% (7B) / 9.3% (13B) compute vs plain W4A4; Perm 2 gives no PPL gain. Fig. 5 speedup labels (inferred order W4A4, Perm 0, Perm 1, Perm 2): 7B 2.138x, 2.105x, 1.946x, 1.792x; 13B 2.366x, 2.324x, 2.146x, 1.955x.

## Comparison with QuaRot
- Table 8 (p.9), WikiText2 W4A4 under DuQuant's settings: QuaRot-RTN 7.08 / 6.57 / 5.44 / 9.66 / 6.73 (1-7B, 1-13B, 1-30B, 2-7B, 2-13B); QuaRot-GPTQ 6.44 / 5.63 / 4.73 / 6.39 / 5.75; DuQuant 6.40 / 5.65 / 4.72 / 6.28 / 5.42; +LWC 6.18 / 5.47 / 4.55 / 6.08 / 5.33. DuQuant-RTN is roughly tied with QuaRot-GPTQ on LLaMA1 and ahead on LLaMA2.
- Setting difference, Table F20 (p.25): QuaRot uses per-channel symmetric weights, per-token symmetric activations, FP16 query; DuQuant asymmetric for all and quantizes the query.
- Table F21 (p.25) under DuQuant settings, LLaMA3-8B: QuaRot-RTN 13.89 / 17.59, avg 59.13; QuaRot-GPTQ 8.69 / 12.40, 64.76; DuQuant 8.53 / 12.01, 67.79; +LWC 8.06 / 11.29, 67.72.
- Table F22 (p.25) under QuaRot's own settings: LLaMA2-7B QuaRot-RTN 8.37, QuaRot-GPTQ 6.1, DuQuant 6.23 / 7.91, +LWC 6.01 / 7.67 (Wiki / C4); avg acc 58.26, 65.64, 66.05, 66.69. LLaMA2-13B: 6.09, 5.4, 5.39 / 7.05, 5.27 / 6.93; avg 67.16, 69.79, 70.49, 70.35. **Under QuaRot's settings QuaRot-GPTQ has better WikiText2 PPL than DuQuant-RTN on 7B (6.1 vs 6.23)**; the text's "surpasses QuaRot by a large margin" (p.26) only holds vs QuaRot-RTN.
- Rotation only vs Hadamard, Table F23 (p.25): QuaRot 9.66 / 11.98; 6.73 / 8.69 vs DuQuant without permutation 7.92 / 10.64; 5.96 / 7.94.
- Argument that Hadamard cannot be searched greedily: a Hadamard matrix is symmetric orthogonal so $H H = I$ (p.26).

## Cross-layer / cross-block error interaction and error propagation
- **Nothing.** The method is a per-layer function-preserving reparameterisation; it contains no reconstruction objective, no error compensation and no analysis of how quantization error accumulates across layers. The paper explicitly positions avoiding GPTQ as an advantage (Remark 1 p.6, p.26).
- Note the word "block" in this paper means a block of channels inside the block-diagonal rotation, not a transformer block; "cross-block" variance (Eq. 4) is about channel groups.
- Indirectly relevant: massive outliers are reported in down_proj of early layers (layers 1, 2, 3, 6 in Figs. I1-I8, pp.27-29) and also layer 30 of Mistral-7B (Fig. I9, p.29); Table 7 shows leaving them to smoothing alone costs far more than leaving normal outliers. Only the LWC variant (OmniQuant-style block-wise training) involves any block-output objective, and its details are not analysed.

## Compute cost
- Quantization runtime, Table 12 (p.10), one A100: LLaMA2-7B OmniQuant 2.0h, AffineQuant 9.1h, QLLM 1.1h, Atom 20min, DuQuant 50s; 13B 3.2h, 16.0h, 1.7h, 36min, 71s; 70B 14.6h, 18.6h, 9.3h, 3.5h, 270s. Table F24 (p.25): QuaRot 20min / 36min / 5.1h. These are for the RTN variant; LWC runtime is not reported.
- Inference: layer-wise prefill speedup, Table 9 (p.10): 7B 1.95x / 2.03x / 2.08x (batch 1/4/16), 13B 2.15x / 2.30x / 2.34x. End-to-end prefill, Table E11 (p.22): 568ms -> 294ms (1.93x), 1003 -> 509 (1.97x), 1449 -> 720 (2.01x).
- Decoding, Table 10 (p.10) / E13 (p.22), one layer, batch 64: SmoothQuant 437ms 1.508x, QuaRot 457ms 1.442x, **DuQuant 499ms 1.321x**, QLLM OOM. DuQuant is the slowest of the three; the text calls it "comparable".
- Memory, Table 11 (p.10), LLaMA2-7B batch 1: FP16 15.282 / 13.638 GB (prefill / decode); DuQuant 4.786 (3.193x) / 3.893 (3.503x); SmoothQuant 4.782 / 3.890; QuaRot 4.784 / 3.891; QLLM 5.349 / 3.894. Table E12 (p.22): saving 3.20x / 3.02x / 2.90x at batch 1/2/3.
- Abstract/intro headline (p.2): up to 2.08x prefill speedup, 3.50x decoding memory reduction, +0.61 PPL, -2.71% accuracy on LLaMA2-7B (consistent with 6.08 vs 5.47 and 61.01 vs 63.72, i.e. the +LWC variant).

## Hidden assumptions and implementation tricks
- Smoothing is still required: smoothing alone gives NaN, but the full method is built on top of it (Table 6); alpha 0.6 (RTN) / 0.5 (LWC).
- A **single** block rotation (from the block holding the largest outlier) is reused for all K blocks (Remark 2, p.6). So the "prior knowledge" is from one block only.
- Rotations are applied **online** to activations at every linear layer input (not merged away as in QuaRot's residual-stream fusion); that is the source of the 8.9-9.3% overhead and the slower decoding.
- Activation clipping 0.9 and weight clipping 0.8 are fixed hand-set ratios (p.6, p.18); no ablation of them.
- Hadamard, not the learned rotation, is used for Q-K and attention-V activation products (p.18).
- Statistics come from the mean activation over calibration samples (pp.24, 27), which is why sample count does not matter — and also means token-rare massive outliers are located via an averaged tensor.
- Asymmetric quantization and a quantized query state; QuaRot baselines were re-implemented under these settings (Table F20). Atom was reproduced without group-wise asymmetric quantization (p.6) and with 128 INT8 channels (p.18).
- Algorithm 1 never assigns $\hat R$ if no step lowers the max (p.26) [MY READING].
- Random $Q'$ per greedy step makes the result seed-dependent; no seed study.

## Findings buried in appendices
- Random-token calibration matches WikiText2 calibration (Table E18, p.24).
- Random channel permutation is almost as good as zigzag (Table E16, p.23).
- N=4 greedy steps already gives most of the benefit; N=1024 is worse (Table E15, p.23).
- Phi2-2.8B remains badly degraded at W4A4 (20.65 vs 9.71 PPL; Table D6, p.20).
- DuQuant loses to FP16 in MT-Bench pairwise judgement 68 vs 36 (7B) (Table D5, p.19).
- QuaRot-GPTQ beats DuQuant-RTN on LLaMA2-7B PPL under QuaRot's original settings (Table F22, p.25).
- Footnote p.26: Q/K/V "per-tensor" quantization is effectively per-head.

## Internal inconsistencies noticed (numbers as printed)
- Table F21 (p.25) QuaRot-RTN averages 46.03 (LLaMA1-7B) and 44.04 (LLaMA2-7B) are far below the mean of the six printed task scores (my arithmetic: about 58.7 and 55.1).
- LLaMA3-8B DuQuant: Table 5 (p.8) 8.56 / 11.98, avg 66.21 with per-task 75.68, 68.48, 41.81, 71.99, 73.07, 66.22; Table F21 (p.25) 8.53 / 12.01, avg 67.79 with different per-task numbers. Two different runs reported as the same configuration.
- Table D9 (p.21) OS+ LLaMA1-7B avg 61.13 does not match its components (my arithmetic: about 63.1).
- Table 12 (p.10) "Atom" column equals the QuaRot row of Table F24 for 7B/13B (20min, 36min) but 3.5h vs 5.1h for 70B; the Runtime paragraph points to Table F24.
- Main text refers to "Figure 10" for the QuaRot activation comparison (pp.9, 25); the only matching figure is Fig. 4 (p.9); no Figure 10 exists in the PDF.
- Table 3 has a typo "41..42"; Table E13 lists FP16 memory as "3.550x".
- Text claims +6.95% five-shot over Atom for "DuQuant+LWC" (p.8); 6.95 is the gap for plain DuQuant (51.96 - 45.01); +LWC is 51.61.
- E18 vs E17/Table 1 WikiText2-calibrated numbers (see calibration section).

## Contradictions with other work stated by the paper
- Against [49, 36] (Massive Activations; IntactKV): massive outliers are found at the FFN down-projection input, not only at block outputs (p.3).
- Against SmoothQuant: scaling migrates massive outliers into weights and creates new weight outliers (Fig. 1, p.2).
- Against OmniQuant / AffineQuant: learnable transforms are unstable on down_proj and had to be disabled there (p.3, p.16).
- Against QuaRot: a random Hadamard is not outlier-aware; greedy data-informed rotation + permutation with RTN matches or beats Hadamard + GPTQ (Tables 8, F21-F23).
- Against RPTQ / SKVQ: those permute to *cluster* similar channels; DuQuant permutes to *spread* outliers evenly (p.16).
- Agrees with [43] and [67] that modern LLMs are insensitive to the calibration set and that outliers are structural (p.24).

## Limitations and open questions
- Stated (p.27): no calibration-data selection strategy.
- Not stated but evident from the text: no sub-4-bit results; no weight-only results; no combination with GPTQ-style error compensation (would it add on top, as in QuaRot?); no seed variance; online rotation cost; Theorem 1 proof is loose; Theorem 2 bounds block means, not the variance in Eq. (4); block size capped at 128 without testing larger; only one shared block rotation; LWC runtime and calibration sensitivity unreported; Phi2 remains poor.
- Open for the sprint: (1) does the calibration-insensitivity survive at W3/W2 where outlier location is no longer the only thing that matters; (2) since error is never propagated or compensated across layers, how much of the remaining W4A4 gap is cross-layer accumulation; (3) is zigzag needed at all given random permutation is within 0.12 PPL.
