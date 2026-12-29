# ResQ: Mixed-Precision Quantization of Large Language Models with Low-Rank Residuals

- **Authors (p.1):** Utkarsh Saxena (1), Sayeh Sharify (2), Kaushik Roy (1), Xin Wang (2)
- **Affiliations (p.1):** (1) Dept. of Electrical and Computer Engineering, Purdue University, West Lafayette; (2) d-Matrix, Santa Clara
- **arXiv:** 2412.14363v2 [cs.LG], 3 Feb 2025 (stamp on p.1). No venue printed in the PDF.
- **Code (p.1 footnote):** https://github.com/utkarsh-dmx/project-resq
- **Title check:** matches filename `ResQ.pdf`.

## Read coverage

- Source read: `ptq/inbox/text/ResQ.txt` (page-marked text of all 18 PDF pages), read in full.
- Main text pp.1-9, references pp.9-12, Appendices A-G pp.13-18: all read.
- Not readable from text extraction: the plotted values of Figures 1(d,e), 3, 5, 6, 7 (only captions/axis labels survive). Any statement about those figures below comes from the surrounding prose, not from the curves.
- Tables 1-10 extracted one cell per line; I re-assembled rows by column order. Numbers quoted below were checked against the main-text table and the appendix table where both exist. Two inconsistencies found, see "Internal inconsistencies".

## Core problem

W/A/KV all at 4 bits is hard because of activation outliers (~20x larger than other values, citing Dettmers et al. 2022, p.1). Two existing families: (a) keep outlier channels in high precision (LLM.int8, QUIK, Atom), (b) rotate to spread outliers and use uniform precision (QuaRot, SpinQuant). Paper claims SpinQuant at 4-bit on Llama-3-8B is still ~20% worse in perplexity than 16-bit (p.1). ResQ combines both: choose the high-precision part as a *subspace* (PCA of activations, rank r = d/8) rather than a set of channels, keep its coefficients in 8-bit, quantize the complement to 4-bit, and apply random rotations inside each subspace.

## Mathematics

Quantizer (Eq.1, p.3): $Q_N(X) = \lfloor (X - z_X)/s_X \rceil \cdot s_X + z_X$; symmetric: $z_X=0$, $s_X=\max|X|/(2^{N-1}-1)$; asymmetric: $z_X=\min X$, $s_X=(\max X-\min X)/(2^N-1)$.

Setup (Sec 4.1, p.3): $X\in\mathbb{R}^{n\times d}$, $W\in\mathbb{R}^{d\times d}$, orthogonal $U=[U_l\; U_h]$, $U_h\in\mathbb{R}^{d\times r}$, $U_l\in\mathbb{R}^{d\times(d-r)}$, $U_hU_h^\top+U_lU_l^\top=I$.

$$X_q = Q_L(XU_l) + Q_H(XU_h) \quad (2),\qquad W_q = Q_L(U_l^\top W) + Q_H(U_h^\top W) \quad (3)$$
$$X_qW_q = Q_L(XU_l)Q_L(U_l^\top W) + Q_H(XU_h)Q_H(U_h^\top W) \quad (4)$$

Two consequences stated on p.4: (i) without Q the output is unchanged ($XUU^\top W = XW$); (ii) cross terms low x high vanish by block structure, so only same-precision GEMM kernels are needed (Figure 2, p.4).

Basis construction (Eq.5, p.4): $U = PR = [P_l\; P_h]\,\mathrm{diag}(R_l, R_h)$, with $R_l,R_h$ random orthogonal (Gaussianising, Lemma 4.1 citing QuIP#), $P$ from PCA.

Error decomposition as printed (Eq.6, p.4):
$$\|X-X_q\|_F = \|XU_l - Q_L(XU_l)\|_F + \|XU_h - Q_H(XU_h)\|_F$$

Theorem 4.2 (Eq.7, p.4), under "values to be quantized are normally distributed":
$$\mathbb{E}\|X-X_q\|_F \le \frac{\sqrt{\pi\log(d-r)}}{2^{L-1}-1}\mathbb{E}\|X\|_F - \left[\frac{\sqrt{\pi\log(d-r)}}{2^{L-1}-1} - \frac{\sqrt{\pi\log r}}{2^{H-1}-1}\right]\mathbb{E}\|XP_h\|_F$$

Proof sketch (Appendix A, p.13):
1. Lemma A.1 (taken from SVDQuant, Li et al. 2024, not proved here): $\mathbb{E}\|R-Q(R)\|_F \le \frac{\sqrt{\pi\log[\mathrm{size}(R)]}}{2^{n-1}-1}\mathbb{E}\|R\|_F$.
2. Apply to each term of Eq.10; use $\|XU_i\|_F=\|XP_i\|_F$ since $R_i$ orthogonal (Eq.11).
3. Set size$(XP_l)=d-r$, size$(XP_h)=r$, and replace $\mathbb{E}\|XP_l\|_F$ by $\mathbb{E}\|X\|_F-\mathbb{E}\|XP_h\|_F$ "with $P_lP_l^\top+P_hP_h^\top=I$" (Eq.12).
4. The bracket coefficient is positive, so the bound is minimised by maximising $\|XP_h\|_F$, i.e. $P_h$ = top-r eigenvectors of the activation covariance (paper writes $XX^\top$). $P$ is the eigenvector matrix ordered by increasing eigenvalue; the last r columns are $P_h$ (p.4).

Reader's remarks on the proof (my analysis, not claims made by the paper):
- Eq.6 is written as an equality of Frobenius norms; orthogonal blocks add in *squares* ($\|X-X_q\|_F^2 = \|\cdot\|_F^2+\|\cdot\|_F^2$), so the sum of norms is an upper bound, not an equality. Harmless for an upper bound.
- Step 3 uses $\|XP_l\|_F = \|X\|_F-\|XP_h\|_F$. The true identity is $\|XP_l\|_F^2=\|X\|_F^2-\|XP_h\|_F^2$, and $\sqrt{a^2-b^2}\ge a-b$, so the substitution goes in the wrong direction for an upper bound. Eq.7 as printed therefore does not follow from the lemma; the qualitative conclusion (maximise energy in $P_h$) survives with the squared form.
- size$(XP_l)=d-r$ ignores the n (tokens) dimension; consistent only with per-token quantization.
- $X\in\mathbb{R}^{n\times d}$ implies the $d\times d$ covariance is $X^\top X$, not $XX^\top$ as printed.
- "Optimal" is optimal for an upper bound on *activation* error at a single layer; nothing is proved for weight error or for end-to-end output error.

## Where projections go (Sec 4.3, Figure 4, p.5)

| Projection | Size | Shared? | Fused? | Role |
|---|---|---|---|---|
| $U_A$ | $d_h\times d_h$ | one, shared across all layers (p.7) | yes: right-multiplied into `o_proj`, `down_proj`, embedding; $U_A^\top$ into `q/k/v_proj`, `up/gate_proj`, head | residual stream / block inputs |
| $U_B$ | $d_{head}\times d_{head}$ | per layer | yes: into `v_proj` out and $U_B^\top$ into `o_proj` in | value cache |
| $U_C$ | $d_{head}\times d_{head}$ | per layer | no (RoPE in the way), applied at runtime; $U_C$ and its inputs quantized to 8-bit (p.7) | key cache; $(qU_C)(U_C^\top K^\top)=qK^\top$ (Eq.8) |
| $U_D$ | $d_{FFN}\times d_{FFN}$ | per layer | $U_D^\top$ into `down_proj`; online Hadamard on activation | `down_proj` input; **uniform** 4-bit, no high-precision subspace |

## Algorithm (pseudocode, reconstructed from Sec 4, Sec 5.1, App. C)

```
Input: FP model, 512 Wikitext samples (projections), 128 Wikitext samples (GPTQ), r = d/8, L=4, H=8
1. Run calibration; collect activations at: block inputs (residual stream), value outputs, post-RoPE keys.
2. For U_A (one for whole model), U_B and U_C (per layer):
     C = covariance of collected activations
     P = eigenvectors of C sorted by increasing eigenvalue; P_l = first d-r cols, P_h = last r cols
     R_l, R_h = random orthogonal matrices
     U = [P_l R_l, P_h R_h]
   U_D = Hadamard (random orthogonal if no Hadamard of that size exists, Table 8 footnote)
3. Fuse U_A, U_B, U_D into adjacent weights (Figure 4); keep U_C and U_D as runtime ops.
4. Weight quantization with GPTQ, per-channel symmetric; last r input coefficients at 8-bit, rest 4-bit
   (down_proj: all 4-bit).
5. Runtime: activations per-token asymmetric (4-bit / 8-bit split by coefficient index);
   KV cache per-head asymmetric; query kept 16-bit; U_C and its input 8-bit.
```
The paper does not state how eigen-decomposition is pooled over layers for the shared $U_A$, nor how per-group GPTQ handles the two precisions; these are not in the PDF.

## Calibration setup and sensitivity

- Projections: 512 randomly chosen Wikitext samples. GPTQ: 128 randomly chosen Wikitext samples (App. C, p.14). **Sequence length is not stated anywhere in the PDF.**
- Sensitivity (Sec 5.4 "Calibration dataset", Figure 6b, p.8): number of Wikitext samples for projections is varied, metric is avg MMLU accuracy. Llama-3-8B: accuracy rises with samples and saturates beyond 128. Llama-3.2-3B: "the trend is unclear", 512 best. Curve values not extractable.
- No experiment on calibration *source* (only Wikitext), sequence length, or seed variance. Wikitext is both calibration source and the perplexity test set family.
- Table 6 note: no error bars or multiple seeds reported anywhere despite random $R_l,R_h$ and random sample selection.

## Empirical numbers

### Table 1 (p.6), W/A/KV = 4/4/4, ResQ and QUIK keep 1/8 channels 8-bit; all but RTN use GPTQ. Columns: Wiki PPL / avg 0-shot (8 tasks) / MMLU

| Method | Llama-3-8B | Llama-3-70B | Llama-3.2-1B | Llama-3.2-3B | Qwen2.5-3B | Qwen2.5-72B |
|---|---|---|---|---|---|---|
| 16-bit | 6.1 / 67.1 / 63.1 | 2.9 / 73.1 / 75.9 | 9.8 / 54.9 / 36.9 | 7.8 / 62.7 / 54.8 | 8.0 / 63.8 / 66.1 | 3.9 / 73.4 / 84.3 |
| RTN | 218.9 / 39.3 / 23.6 | 452.7 / 45.5 / 23.2 | 329.1 / 38.1 / 23.8 | 268.8 / 38.7 / 25.7 | 39033.0 / 35.1 / 23.4 | 45412.7 / 34.3 / 24.0 |
| GPTQ | 166.3 / 39.8 / 23.3 | 11.6e3 / 34.9 / 25.5 | 108.9 / 38.0 / 24.9 | 178.3 / 40.3 / 24.8 | 9977.8 / 35.1 / 23.2 | 37967.2 / 34.5 / 23.3 |
| SmoothQuant+ | 78.2 / 42.5 / 24.7 | - | 228.9 / 38.0 / 24.1 | 96.1 / 39.0 / 25.9 | 73306.7 / 34.8 / 23.9 | - |
| QUIK | 14.2 / 51.6 / 32.7 | 8.0 / 58.2 / 51.1 | 21.8 / 44.3 / 25.1 | 15.8 / 48.8 / 31.1 | 15.5 / 51.2 / 39.4 | 8.3 / 61.9 / 69.3 |
| QuaRot | 7.8 / 62.1 / 53.2 | 5.7 / 67.6 / 65.3 | 14.3 / 49.0 / 25.5 | 10.1 / 56.1 / 42.0 | 68.8 / 47.7 / 28.9 | 4.9 / 70.3 / 80.1 |
| SpinQuant (trained) | 7.4 / 63.8 / 56.2 | 6.2 / 65.7 / 59.4 | 13.6 / 48.8 / 25.6 | 9.2 / 57.9 / 44.2 | not reported | not reported |
| ResQ | 7.1 / 63.9 / 57.2 | 4.1 / 71.1 / 73.9 | 12.4 / 50.1 / 29.4 | 8.8 / 59.0 / 49.8 | 9.0 / 61.1 / 61.2 | 4.6 / 72.0 / 81.5 |

Headline claims (p.7): vs SpinQuant on Llama 3/3.2, 4-33% lower Wiki PPL, 0.1-5.4% better 0-shot, 1-14.5% better MMLU; vs QUIK, 42-50% better PPL, 5.8-12.3% better 0-shot, 4.3-24.5% better MMLU.

Notable: SpinQuant on Llama-3-70B (6.2) is *worse* than untrained QuaRot (5.7) in the authors' reproduction (Table 1, p.6).

### Table 7 (App. D, p.15), 4/4/4, Llama-2 (not in Table 1): Wiki / avg 0-shot / MMLU avg
- Llama-2-7b: 16-bit 5.5/64.1/41.1; QUIK 7.5/57.0/27.8; QuaRot 6.1/60.7/32.3; SpinQuant 6.0/61.0/34.8; ResQ 5.8/62.0/37.7. RTN 1766.2, GPTQ 9600.0, SmoothQuant+ 15.4 PPL.
- Llama-2-13b: 16-bit 4.9/66.5/52.7; QUIK 6.8/60.2/36.7; QuaRot 5.4/63.8/47.7; SpinQuant 5.2/64.8/47.8; ResQ 5.1/65.2/50.1.

### Table 8 (App. D, p.16), Qwen2.5 full family, 4/4/4, Wiki PPL (16-bit / QUIK / QuaRot / ResQ)
- 0.5B: 13.1 / 38.6 / 219.9* / 29.6
- 1.5B: 9.3 / 6613.5 / 6599.9 / 12.5
- 3B: 8.0 / 15.5 / 68.8 / 9.0
- 7B: 6.8 / 260.3 / 4035.9* / 8.2
- 14B: 5.3 / 10.5 / 6.8 / 6.2
- 32B: 5.0 / 9.6 / 6.1 / 5.6
- 72B: 3.9 / 8.3 / 4.9 / 4.6
- (*) random orthogonal used where no Hadamard exists at the MLP dimension. No SpinQuant rows for Qwen. ResQ on 0.5B is still far from baseline (29.6 vs 13.1; MMLU 26.2 vs 48.1).

### Table 2 (p.6), generative tasks, 4/4/4: GSM8K 5-shot flexible/strict, LongBench qmsum/samsum/repobench-p
- Llama-3-8B: 16-bit 51.0/50.6, 23.9/44.8/66.4; QUIK 2.3/0.0, 10.5/25.2/37.6; QuaRot 27.6/27.1, 22.0/43.8/60.6; SpinQuant 29.8/29.6, 23.0/43.9/62.6; ResQ 33.6/33.2, 23.1/44.1/62.3.
- Llama-3.2-3B: 16-bit 25.1/24.9, 23.1/43.0/64.4; QUIK 2.5/0.0, 15.9/31.7/30.9; QuaRot 10.1/9.1, 20.6/39.5/56.8; SpinQuant 11.6/11.4, 21.7/41.9/59.1; ResQ 17.1/16.7, 21.7/43.0/61.5.
- GSM8K remains far below 16-bit (33.6 vs 51.0) even where PPL looks close. SpinQuant beats ResQ on repobench-p for 8B (62.6 vs 62.3).

### Table 3 (p.7) / Table 10 (App. F, p.18), MMMU avg, Qwen2-VL (only LM quantized, vision encoder 16-bit)
- 2B: baseline 39.6; 4/4/4: RTN 25.0, GPTQ 27.7, QUIK 26.3, QuaRot 24.0, ResQ 29.7; 4/8/4: RTN 24.9, GPTQ 23.4, QUIK 28.4, QuaRot 26.5, ResQ 34.0.
- 7B: baseline 51.6; 4/4/4: RTN 26.7, GPTQ 24.9, QUIK 28.9, QuaRot 24.5, ResQ 47.0; 4/8/4: RTN 25.2, GPTQ 24.3, QUIK 26.4, QuaRot 24.5, ResQ 48.8.
- All baselines sit near chance even at A8 on Qwen2-VL; the paper offers no explanation.

### Table 9 (App. E, p.17), W/A/KV = 4/8/4, Wiki PPL / avg 0-shot / MMLU
- Llama-2-7b: QUIK 5.7/63.1/36.4; QuaRot 5.7/62.6/38.1; SpinQuant 5.7/62.6/38.5; ResQ 5.6/63.6/42.0 (16-bit 5.5/64.1/41.1).
- Llama-2-13b: QUIK 5.0/65.5/50.3; QuaRot 5.0/65.7/50.4; SpinQuant 5.0/65.6/50.5; ResQ 5.0/66.3/51.9.
- Llama-3-8B: RTN 8.5; GPTQ 7.5; QUIK 6.7/66.1/58.9; QuaRot 6.7/66.5/58.9; SpinQuant 6.6/66.2/59.3; ResQ 6.5/66.4/61.0. QuaRot beats ResQ on avg 0-shot here (acknowledged in App. E, p.14).
- Llama-3-70B: RTN 16499; GPTQ 8586.4; QUIK 3.7/70.4/73.4; QuaRot 3.6/71.8/74.2; SpinQuant not run; ResQ 3.3/72.5/75.4.
- Llama-3.2-1B: QUIK 11.6/52.6/29.1; QuaRot 11.1/51.7/28.7; SpinQuant 11.1/52.1/26.3; ResQ 10.4/53.1/33.6.
- Llama-3.2-3B: QUIK 8.6/59.8/50.2; QuaRot 8.4/60.5/49.3; SpinQuant 8.4/60.7/49.8; ResQ 8.1/61.3/53.4.
- Llama-3-70B RTN/GPTQ collapse even at A8 (16499 / 8586.4) while 8B does not (8.5 / 7.5).

## 2 / 3 / 4 bits

Only Table 4 (p.7) and Figure 6a (p.8) go below 4 bits, and only ResQ vs the authors' own "outlier+rot" baseline (l-inf outlier channels at 8-bit + rotations in both groups). No QuaRot/SpinQuant/QUIK numbers below 4 bits. Wiki PPL, Llama-3-8B / Llama-3.2-3B:

| W/A/KV | outlier+rot | ResQ |
|---|---|---|
| 4/4/4 | 7.2 / 9.0 | 7.1 / 8.8 |
| 4/8/4 | 6.6 / 8.3 | 6.5 / 8.2 |
| 3/8/3 | 7.7 / 9.9 | 7.5 / 9.8 |
| 2/8/8 | 12.6 / 16.0 | 12.1 / 15.7 |
| 3/3/3 | 14.7 / 18.7 | 14.6 / 17.5 |

Observations from these numbers:
- The PCA-vs-l-inf gain is small everywhere (0.1-0.2 PPL at 4-bit; largest is 1.2 PPL on 3.2-3B at 3/3/3). Most of ResQ's margin over QuaRot/SpinQuant therefore comes from having 1/8 of coefficients at 8-bit plus rotation, not from PCA specifically. The paper's Table 4 is the only evidence for the "provably optimal" selection and it is weak.
- 2-bit is weight-only (2/8/8) and already doubles PPL (6.1 -> 12.1 on 8B). No 2-bit activation or KV result.
- 3/3/3 roughly doubles PPL vs 4/4/4 (7.1 -> 14.6; 8.8 -> 17.5); 3/8/3 is mild (7.5; 9.8), so at 3 bits the damage is mostly from activations.
- "3-bit" still means 1/8 of coefficients at 8-bit. Average bits are never reported; by my arithmetic 4/8 mix at r=d/8 is 4.5 bits average and 3/8 is 3.625 [reader's computation, not in PDF]. Comparisons against uniform 4-bit QuaRot/SpinQuant are therefore not iso-bit.
- Figure 6a (p.8): PPL vs rank/channel_dim for Llama-3.2-3B with series "4/4/4 down_proj INT4", "4/4/4 down_proj INT8", "3/3/3 down_proj INT8", "16-bit"; prose says increasing rank improves PPL. Values not extractable.

## Cross-layer / cross-block error and propagation

- No explicit treatment. The theory is single-layer activation error; no analysis of how error accumulates through depth.
- Implicit cross-layer coupling: a **single** $U_A$ is shared across all layers because the residual stream forces one basis (p.7). So the PCA subspace is a compromise across depth; per-layer optimality of Theorem 4.2 does not hold for $U_A$. Not discussed.
- Ablation Table 5 (p.8), Wiki PPL when a projection is removed (ResQ / no $U_D$ / no $U_A$ / no $U_B$ / no $U_C$ / no $U_B,U_C$):
  - Llama-2-7b: 5.8 / 1550 / 2500 / 5.8 / 5.9 / 5.9
  - Llama-3-8B: 7.1 / 1607 / 37.4 / 7.2 / 7.3 / 7.4
  - Llama-3.2-3B: 8.8 / 279.2 / 39.0 / 9.0 / 9.2 / 9.4
  - The `down_proj` input (the only place with uniform 4-bit and Hadamard only) is the most fragile point on Llama-3: removing $U_D$ is worse than removing the whole residual-stream projection. Removing $U_B$+$U_C$ matters more for GQA models (p.8).
- GPTQ is applied after fusion with its usual sequential layer-wise calibration; whether GPTQ sees quantized upstream activations is not stated.
- Figure 1(d,e) (p.2): per-layer quantization SNR for attention and FFN inputs across ~30 layers, ordering claimed in prose ResQ > Outlier+Rot > others; values not extractable.

## Compute cost

- Table 6 (App. C, p.14), A100 GPU time, QuaRot / ResQ / SpinQuant: Llama-3.2-1B 4m / 7m / 13m; 3.2-3B 8m / 16m / 38m; Llama-3-8B 17m / 35m / 1h41m; Llama-2-7b 15m / 33m / 1h37m; Llama-2-13b 23m / 1h / 3h42m. SpinQuant uses 4 GPUs. ResQ is about 2x QuaRot.
- Single A100 80GB for everything except Llama-3-70B evaluation (4 GPUs) (p.14).
- Inference (Sec 5.3, Figure 5, p.8): CUTLASS INT4/INT8 GEMM, CUDA 11.8, RTX 3090, **single decoder block, batch 1**: 1.61x-3.03x over 16-bit; 14% slower on average than a pure INT4 kernel. Larger speedup for larger models and shorter sequences. No end-to-end tokens/s, no memory numbers.

## Hidden assumptions and implementation tricks

- Query vector kept at 16-bit (App. C, p.14), following QuaRot/SpinQuant. So "A4" is not literally all activations.
- `down_proj` weights and activations are uniform 4-bit (no 8-bit subspace) (p.5, p.14); Figure 6a has a "down_proj: INT8" variant, implying this layer is a known bottleneck.
- $U_C$ and its input activations run at 8-bit at runtime (p.7); this online matmul per layer is extra cost counted only in the kernel benchmark.
- Activations per-token asymmetric, weights per-channel symmetric, KV per-head asymmetric (p.7). Per-token dynamic ranges are a strong helper for A4.
- Gaussianity assumption for Theorem 4.2 justified only by a CLT appeal (Lemma 4.1).
- Hadamard for $U_D$ requires a Hadamard matrix at $d_{FFN}$; falls back to random orthogonal otherwise (Table 8 footnote, applied to QuaRot rows for Qwen2.5-0.5B and 7B).
- acc_norm reported for ARC-c/e, HellaSwag, OBQA, PIQA; acc for BoolQ, SIQA, WinoGrande; lm-eval 0.4.5 (p.14).
- SmoothQuant+ = SmoothQuant + GPTQ following Sharify et al. 2024 (p.6); missing for 70B/32B/72B models.
- Baselines "obtained using their official codebase" (Table 1 caption), i.e. re-run by the authors, not copied.

## Findings buried in appendices

- QuaRot beats ResQ on Llama-3-8B avg 0-shot at 4/8/4 (66.5 vs 66.4), admitted in App. E (p.14).
- QuaRot collapses on small Qwen2.5 (1.5B: 6599.9; 7B: 4035.9; 3B: 68.8) and QUIK collapses on 1.5B (6613.5) and 7B (260.3) (Table 8, p.16). ResQ does not, which is the strongest robustness evidence in the paper, but no explanation is offered.
- On ResQ Llama-3-8B 4/4/4, BoolQ is 72.5 vs SpinQuant 75.8 and QuaRot 73.8 (Table 7), i.e. not uniformly better per task.
- Llama-3-70B: RTN and GPTQ at 4/8/4 give PPL 16499 and 8586.4 (Table 9), far worse than at 8B.

## Internal inconsistencies (found while cross-checking)

- Llama-3-70B MMLU: Table 1 prints 16-bit 75.9 and ResQ 73.9; Table 7 "Avg." prints 76.1 and 74.0 for the same rows.
- Table 9, Llama-3-70B ResQ MMLU row: Other 86.0, SocialS 80.8, whereas every other 70B row has SocialS > Other (16-bit 81.5 / 86.8). The two cells look swapped in the PDF (or extraction order); flag before citing.
- App. F says ResQ 48.8 vs QUIK 26.4 is "~85% relative improvement"; 48.8/26.4 - 1 = 84.8%, consistent.

## Contradictions with other work stated by the paper

- SpinQuant (learned rotations) does not always beat random-rotation QuaRot in the authors' runs: Llama-3-70B 4/4/4 PPL 6.2 vs 5.7, 0-shot 65.7 vs 67.6, MMLU 59.4 vs 65.3 (Table 1). The paper does not comment on it.
- Claims QUIK-style l-inf outlier selection, even when combined with rotation, is inferior to PCA-subspace selection (Table 4, Figure 1d,e), positioning against QUIK/Atom-style channel selection.
- States that "quantizing activations below 8-bit precision remains an open challenge" (p.1), despite QuaRot/SpinQuant.

## Limitations and open questions

- No iso-bit comparison: ResQ and QUIK use 1/8 at 8-bit; QuaRot/SpinQuant are uniform 4-bit. No average-bit accounting or memory figures.
- No comparison to other methods below 4 bits; 2-bit only for weights.
- Calibration: Wikitext only; sequence length unreported; no seed variance; sample-count trend unclear on Llama-3.2-3B.
- Shared $U_A$ across layers vs per-layer optimality not analysed; no depth-wise error-propagation study.
- Theorem 4.2 derivation has the issues listed above; optimality is for a bound on activation error only.
- Speed benchmark is one decoder block at batch 1 on a 3090.
- No instruction-tuned/chat models for the text LLMs; Qwen2-VL results show all baselines near chance without diagnosis.
- Paper has no limitations section; the Impact Statement (p.9) is generic.
