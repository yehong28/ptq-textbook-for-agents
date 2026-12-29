# BAQ: Efficient Bit Allocation Quantization for Large Language Models

- **Authors (p.1):** Chao Zhang (Central South University, China; Khalifa University, UAE), Li Wang (Central South University), Samson Lasaulce (Khalifa University; CNRS, France), Merouane Debbah (Khalifa University)
- **Venue/date (p.1):** "Preprint. Under review." arXiv:2506.05664v1 [cs.LG], 6 Jun 2025
- **Code (p.1):** https://github.com/CSU-ModelCompression/BAQ
- **PDF file:** `ptq/inbox/pdf/BAQ.pdf` (17 pages; title on page 1 matches filename)
- **Read coverage:** all 17 pages from the page-marked text `ptq/inbox/text/BAQ.txt` (main text pp.1-10, references pp.11-12, Appendices A-C pp.13-17). Figures 1-4 were read only as extracted axis labels/captions; curve values were NOT readable. Tables 1-4 extracted cleanly (one cell per line) and are transcribed below.
- Everything below is from the PDF text unless marked [FROM MEMORY] or [READER NOTE] (my own inference/arithmetic).

## 1. Core problem

GPTQ/QuIP-style PTQ uses one bitwidth for all weights. The paper asks: given a per-layer bit budget, how should bits be distributed across weights (in practice: across columns of W) to minimise the Hessian-weighted layer-wise quantization loss? Answer: classical reverse-water-filling / high-resolution bit allocation from source coding (cites Gersho & Gray [21]), with the OBS/GPTQ sensitivity $1/[H_F^{-1}]_{nn}$ as the weight. Weight-only, GPTQ pipeline as the quantizer, evaluated only at ~2 bits average.

## 2. Mathematics

**Setup (Sec. 3, pp.2-3).** $W\in\mathbb{R}^{M\times N}$, scalar uniform quantizer $Q_{ij}$ with bitwidth $R_{ij}$. Per-weight loss (Eq. 1, OBS/GPTQ form):

$$L_{ij}=\frac{(w_{ij}-Q_{ij}(w_{ij}))^2}{[H_F^{-1}]_{n_{ij}n_{ij}}},\qquad H_F = 2X_FX_F^\top$$

$X\in\mathbb{R}^{N\times P}$, $P$ = number of calibration samples, $F$ = set of not-yet-quantized weights, $n_{ij}$ = index of $w_{ij}$ among them.

**Key approximation (Eq. 2, p.3).** Replace the loss by its mean and use the high-resolution uniform-quantizer distortion $\Delta^2/12$, $\Delta_{ij}=(w^{max}_{ij}-w^{min}_{ij})/2^{R_{ij}}$:

$$L_{ij}(R_{ij})\approx c_{ij}\,2^{-2R_{ij}},\qquad c_{ij}=\frac{(w^{max}_{ij}-w^{min}_{ij})^2}{12\,[H_F^{-1}]_{n_{ij}n_{ij}}}$$

The paper asserts (p.3) the approximation "remains relevant even when the bitwidth is intermediate or low", justified only by "all our simulations have shown"; no plot or number is given.

**Problem OP-A (Eqs. 3-4, p.3).** $\min \sum_{ij} c_{ij}2^{-2R_{ij}}$ s.t. $\sum_{ij}R_{ij}\le R_{sum}$, $R_{ij}\ge 0$, with $R_{ij}$ relaxed to reals. Convex, strong duality.

**Derivation (Appendix A, pp.13-14).** Lagrangian $\mathcal{L}=\sum c_{ij}2^{-2R_{ij}}+\lambda(\sum R_{ij}-R_{sum})$ (Eq. 14). Stationarity (Eq. 15):

$$-2\ln 2\; c_{ij}2^{-2R_{ij}}+\lambda=0\;\Rightarrow\; R^*_{ij}=\max\!\Big(0,\tfrac12\log_2\frac{c_{ij}}{\lambda'}\Big),\quad \lambda'=\frac{\lambda}{2\ln2}\quad(\text{Eq. 5/16})$$

Interior case (all $R^*_{ij}>0$): summing the constraint gives $\lambda'=G\,2^{-2R_{sum}/MN}$ with $G=(\prod c_{ij})^{1/MN}$ (Eq. 17), hence

$$R^*_{ij}=\tfrac12\log_2\frac{c_{ij}}{G}+\frac{R_{sum}}{MN}\quad(\text{Eq. 6/18})$$

valid when $R_{sum}/MN \ge \max_{ij}\tfrac12(-\log_2(c_{ij}/G))$ (p.4).

**Equal-loss principle (Eq. 7/19-20).** $c_{ij}2^{-2R^*_{ij}}=\lambda'$ for all $(i,j)$.

**Gain (Eqs. 8-9 / 21-23).** $\text{Loss}_{opt}=MN\,G\,2^{-2R_{sum}/MN}$, $\text{Loss}_{uni}=MN\,A\,2^{-2R_{sum}/MN}$ with $A$ the arithmetic mean, so

$$\frac{\text{Loss}_{opt}}{\text{Loss}_{uni}}=\frac{G}{A}\le 1 .$$

This GM/AM ratio of the sensitivities is the paper's diagnostic "Ratio_C".

**Column-wise version (Sec. 4.2, p.5, Eqs. 10-11).** $C_j=\sum_{i=1}^M c_{ij}$, shared bitwidth per column: $R_j=\tfrac12\log_2(C_j/L_{ref})$, rounded to nearest integer and clipped at 0.

**Budget matching (Sec. 4.3, p.5, Eq. 12).** Since loss scales as $2^{-2\bar R}$: $L_{ref}=L_{init}\,2^{2(R_{init}-R_{ref})}$, one correction step, per layer.

[READER NOTE] Notation inconsistency: Eq. 2 uses per-weight ranges $w^{max}_{ij},w^{min}_{ij}$ while Eq. 10 uses per-row ranges $w^{max}_i,w^{min}_i$ and index $q_{ij}$ instead of $n_{ij}$. With per-row ranges (GPTQ default per-output-channel grid [FROM MEMORY]) and a column-only dependence of $[H_F^{-1}]$, $C_j \propto 1/[H_F^{-1}]_{jj}$ times a constant, i.e. the allocation is essentially driven by the Cholesky diagonal of $H^{-1}$ (the paper says so on p.8: "$C_j$ can be computed from the diagonal entries of the Cholesky decomposition of the inverse Hessian").

## 3. Algorithm (Algs. 1-3, pp.5-6)

```
BAQ(W [M x N], diag of H_F^{-1} (GPTQ Cholesky diagonal), R_ref, L_init):
  # sensitivity
  for j in 1..N:  C_j = sum_i (wmax_i - wmin_i)^2 / (12 * [H_F^{-1}]_{q_ij q_ij})
  # Alg. 2: one-shot reference-loss calibration, per layer
  R_j   = max(0, round(0.5*log2(C_j / L_init)))  for all j      # Alg. 1
  R_init = mean_j R_j
  L_ref  = L_init * 2^(2*(R_init - R_ref))
  # Alg. 1 again
  R_j   = max(0, round(0.5*log2(C_j / L_ref)))   for all j
  # Alg. 3
  for j in 1..N:  quantize column W[:, j] with GPTQ at R_j bits (with usual error feedback)
  return W_hat
```

Notes: no iteration on $L_{ref}$, so the realised average differs from target (Table 1 "Avg. Bits" 1.92-2.08). Columns can get 0 bits (i.e. are pruned) - Fig. 2 x-axis spans 0 to 8. Storage side info: 4-bit header per column (bitwidths 0-15), "approximately 1000" weights per column, so 0.004 bit/weight (Sec. 4.5, p.6).

## 4. Empirical numbers

**Setup (p.7):** OPT 125M-30B, HuggingFace, GPTQ pipeline, single A100 80GB. Only 2-bit target. Baseline: GPTQ only (plus GPTQ-3bit and "RTN-16bit" curves in Fig. 1, no numbers tabulated).

**Table 1 (p.7), 2-bit, OPT. PPL lower better / accuracy higher better.**

| Method | Model | Avg bits | C4 | Wiki2 | PTB | LAMB | PIQA | ARC-e |
|---|---|---|---|---|---|---|---|---|
| BAQ | 125M | 2.05 | 207.66 | 460.76 | 518.59 | 3.41 | 56.2 | 30.18 |
| GPTQ | 125M | 2.00 | 2260 | 4563 | 4410 | 0 | 52.23 | 28.62 |
| BAQ | 350M | 2.08 | 301.69 | 915.45 | 816.51 | 1.29 | 54.46 | 31.23 |
| GPTQ | 350M | 2.00 | 8418 | 18687 | 18161 | 0 | 51.25 | 26.3 |
| BAQ | 1.3B | 2.08 | 121.31 | 253.64 | 236.46 | 5.23 | 56.2 | 33.86 |
| GPTQ | 1.3B | 2.00 | 4028 | 7856 | 6858 | 0 | 49.73 | 25.46 |
| BAQ | 2.7B | 1.92 | 126.50 | 282.47 | 326.53 | 5.76 | 55.17 | 32.11 |
| GPTQ | 2.7B | 2.00 | 4388 | 8949 | 8281 | 0 | 48.42 | 26.94 |
| BAQ | 6.7B | 2.07 | 33.64 | 52.71 | 70.84 | 26.17 | 63.87 | 43.16 |
| GPTQ | 6.7B | 2.00 | 500.7 | 2958 | 2521 | 1.07 | 55.11 | 31.86 |
| BAQ | 13B | 2.00 | 29.98 | 40.18 | 59.35 | 23.11 | 65.07 | 43.86 |
| GPTQ | 13B | 2.00 | 135.48 | 372.68 | 344.44 | 25.77 | 66.05 | 42.47 |
| BAQ | 30B | 1.95 | 24.21 | 31.05 | 47.98 | 30.42 | 66.97 | 48.6 |
| GPTQ | 30B | 2.00 | 29.59 | 71.7 | 88.19 | 25.77 | 66.05 | 42.47 |

[READER NOTE] on Table 1:
- The abstract's "up to 56x lower perplexity" matches OPT-6.7B WikiText2: 2958 / 52.71 = 56.1.
- GPTQ accuracy cells for OPT-13B and OPT-30B are identical (25.77 / 66.05 / 42.47). Almost certainly a copy-paste error in one of the two rows; do not cite either row's accuracies without checking the code/repo.
- Taking the 13B row at face value, GPTQ beats BAQ on LAMBADA (25.77 vs 23.11) and PIQA (66.05 vs 65.07), contradicting the text's "consistently outperforms ... on both perplexity and accuracy" (p.7).
- Average bits are not matched: BAQ is above 2.00 in 4 of 7 rows (2.05, 2.08, 2.08, 2.07). At 2 bits, +0.08 bit is not negligible, though far too small to explain 10-50x PPL gaps. It is not stated whether "Avg. Bits" includes the 0.004-bit column header.
- PPLs for BAQ at <=2.7B (121-915) are still unusable models; only 6.7B+ are in a usable range.

**Fig. 1 (p.7):** WikiText2 PPL (log) and ARC-easy accuracy vs model size for GPTQ-2bit, BAQ-2bit, GPTQ-3bit, RTN-16bit. Values not extractable. No statement in text on whether BAQ-2bit reaches GPTQ-3bit.

**Fig. 2 (p.8):** histogram of per-weight bitwidth for OPT-2.7B; x from 0 to 8, y up to ~2e8; "majority of weights" at 2 bits, non-negligible mass below and above. Exact bin counts not extractable.

**Fig. 3 (p.9):** per-layer Ratio_L (BAQ loss / GPTQ loss, proxy $\sum_j C_j2^{-2R_j}$) vs Ratio_C (GM/AM of $C_j$) on OPT-2.7B. Claim: layers with low Ratio_C get lower Ratio_L. No numbers; note Ratio_L is computed with the model proxy, not measured output error.

**Table 2 (p.9), running time in seconds:**

| Method | OPT-2.7B | OPT-6.7B | OPT-13B | OPT-30B |
|---|---|---|---|---|
| GPTQ | 517.08 | 1194.45 | 2423.57 | 6220.92 |
| BAQ | 797.07 | 1734.22 | 3336.18 | 8211.75 |

Paper says "approximately 1.5x". [READER NOTE] ratios: 1.54, 1.45, 1.38, 1.32. This conflicts with Sec. 4.5 / conclusion claims of "minimal"/"negligible computational overhead".

**Table 3 (p.14, Appendix B), LLaMA2-13B, 2-bit, calibration on WikiText2:**

| Method | Avg bits | C4 | Wiki2 | PTB | PIQA | ARC-e |
|---|---|---|---|---|---|---|
| BAQ | 2.01 | 253 | 54.44 | 1806.89 | 52.77 | 27.19 |
| GPTQ | 2.00 | 1172.16 | 254.44 | 3264.04 | 51.41 | 26.67 |

Text says "over 4x" on WikiText2 (254.44 -> 54.44). [READER NOTE] Calibrating on WikiText2 and reporting WikiText2 PPL is in-distribution; C4 (253) and PTB (1806.89) stay catastrophic, and accuracies are near chance (PIQA ~52, ARC ~27). So the LLaMA2 result is weak evidence, and the Wiki2 vs C4 gap is itself calibration-overfitting evidence.

**Table 4 (p.15, Appendix C), OPT-125M, 2-bit average, QuIP vs QuIP+BAQ:**

| Transformation | Dataset | QuIP | QuIP+BAQ |
|---|---|---|---|
| Mild ($\sigma=10^{-2}$) | C4 | 1760.70 | 253.49 |
| | WikiText2 | 3032.47 | 647.92 |
| | PTB | 3067.05 | 590.97 |
| Moderate ($\sigma=10^{-1}$) | C4 | 348.15 | 326.76 |
| | WikiText2 | 638.39 | 530.00 |
| | PTB | 1686.45 | 644.29 |
| Highly randomized (Haar) | C4 | 48.79 | 47.91 |
| | WikiText2 | 81.09 | 79.14 |
| | PTB | 214.09 | 223.14 |

With full incoherence BAQ gives ~2% on C4/Wiki2 and is worse on PTB (223.14 vs 214.09). Compare with Table 1: plain BAQ on OPT-125M gets 207.66 / 460.76 / 518.59, i.e. real QuIP (Haar) at 48.79 / 81.09 / 214.09 is 4-6x better than BAQ alone on the same model [READER NOTE].

**Fig. 4 (p.17):** histograms of Ratio_C under the three transformations; mild/moderate spread over 0-0.8/1.0, Haar concentrated near 1 (axis 0.3-1.0).

## 5. Calibration setup and sensitivity

- OPT: 128 random 2048-token segments from C4 (p.7), as in GPTQ.
- LLaMA2-13B: "WikiText2 dataset as the calibration set" (p.14); sample count / length not stated.
- **No calibration-sensitivity study**: no variation in number of samples, dataset, seed, or sequence length; no error bars; single run.
- Indirect evidence only: Table 3 shows large in-domain (Wiki2 54.44) vs out-of-domain (C4 253, PTB 1806.89) gap at 2 bits. [READER NOTE] Since bit allocation depends on $\mathrm{diag}$ of the Cholesky factor of $H^{-1}$ estimated from 128 samples, allocation adds a second route for calibration overfitting (columns can be given 0 bits based on calibration statistics); the paper does not examine this. Damping value not stated.

## 6. 2 / 3 / 4-bit differences

- Experiments are "exclusively" 2-bit (p.7). No BAQ results at 3 or 4 bits anywhere.
- Only statement: GPTQ is "known to perform well in the 4-bit setting, but often degrade significantly at 2 bits" (p.7). GPTQ-3bit appears only as a curve in Fig. 1.
- Theory: GM/AM ratio (Eq. 9) is independent of the average rate in the interior regime, so the model predicts the same relative proxy-loss gain at any bitwidth; the paper does not test whether this translates to PPL at 3-4 bits. [READER NOTE] At 2 bits the interior assumption is violated (clipping at 0 and integer rounding are active, see Fig. 2), and the $\Delta^2/12$ model is least accurate, so the paper's only regime is the one where its theory is least justified.

## 7. Cross-layer / cross-block error

- Nothing. Objective is strictly layer-wise; bit budget is enforced per layer (same $R_{ref}$ for every layer, Sec. 4.3). No cross-layer allocation, no propagation analysis, no block-wise objective.
- One relevant empirical remark (p.5): using a single global $L_{ref}$ (which would be the cross-layer equal-loss solution) produces very different per-layer average bitwidths and "notable degradation in model performance"; no numbers. [READER NOTE] This is an implicit admission that layer-wise proxy losses are not comparable across layers, i.e. the proxy does not rank layers by true end-to-end sensitivity.
- Within a layer, GPTQ's error feedback changes the effective weights of later columns after earlier columns are quantized; the allocation is computed once up front from pre-quantization ranges and ignores this interaction (not discussed).

## 8. Compute cost

Table 2 above: 1.3-1.5x GPTQ wall time on one A100 80GB; 30B in 8211.75 s. Source of the overhead is attributed to "layer-wise bit allocation" without breakdown. No inference-speed or kernel discussion: per-column mixed bitwidths (0-15 bits) have no stated hardware path; only storage is counted.

## 9. Hidden assumptions and implementation tricks

- High-resolution $\Delta^2/12$ model applied at 0-2 bits; no clipping/overload term.
- Loss replaced by its expectation; uniform error distribution assumed.
- Rates relaxed to reals then rounded to nearest integer; rounding breaks the budget, compensated by a single $L_{ref}$ correction, leaving 1.92-2.08 average.
- Zero-bit columns allowed (pruning) - contributes to gains at 2 bits.
- Column-wise sharing motivated by (a) averaging makes the mean approximation better, (b) header overhead.
- Per-layer equal average bitwidth is imposed by hand (global equal-loss does not work).
- For QuIP integration (App. C), $C_j$ is not computed from the formula but estimated from the measured per-column loss under uniform bits ($C_j 2^{-2R}$ inverted) - i.e. a two-pass procedure.
- The App. C "QuIP" is a home-made block-diagonal QR-of-$(I+\sigma G)$ transform, not the published QuIP; block size $p$ not given. "Mild/moderate" settings are deliberately weak incoherence.
- Sensitivity uses $H_F$ (remaining-weights Hessian), so $C_j$ depends on GPTQ's column order.

## 10. Findings buried in appendices

- BAQ gain vanishes under proper incoherence processing (Table 4 Haar rows; Fig. 4c Ratio_C near 1) and even hurts PTB.
- LLaMA2-13B results are poor in absolute terms and use in-domain calibration (Table 3).
- Appendix intro (p.13) says combining QuIP with BAQ "yields further improvements", while main text (p.9) says "only marginal gains" - internal inconsistency.

## 11. Contradictions with other work stated by the paper

- Positions against GPTQ/QuIP/AWQ as "fixed-bit", and OWQ/SqueezeLLM/SpQR as "heuristic" allocation (p.2); no experimental comparison to any of these mixed-precision/outlier methods.
- Claims QuIP-type methods "depend heavily on accurate construction of transformation matrices" and can "degrade sharply" if mismatched at inference (p.9); no evidence given beyond their own weak-transform ablation.
- No explicit contradiction of a published number is claimed.

## 12. Limitations and open questions

- Only baseline is GPTQ at 2 bits, the regime where GPTQ on OPT is known to collapse; no comparison to QuIP# / AQLM / OWQ / SpQR / SqueezeLLM / any mixed-precision method [list of names beyond those cited is FROM MEMORY].
- No 3/4-bit results, no modern models beyond one LLaMA2-13B row, no calibration ablation, no seeds.
- Table 1 duplication error (13B/30B GPTQ accuracies).
- Reference issues: GPTQ cited as "OPTQ" [3]; PIQA citation [27] points to an unrelated 2003 protein-database paper.
- No validation plot of the proxy $c\,2^{-2R}$ against measured loss at low bits.
- Open: cross-layer budget allocation (their global-$L_{ref}$ failure is unexplained); joint transform + allocation (stated as future work, p.10); whether allocation is stable across calibration sets; deployability of per-column 0-15 bit formats.
- Takeaway for our chapter: BAQ is a clean statement of the GM/AM (reverse water-filling) argument and of the fact that incoherence processing equalises $C_j$ and removes mixed-precision gains; its empirical evidence is thin.
