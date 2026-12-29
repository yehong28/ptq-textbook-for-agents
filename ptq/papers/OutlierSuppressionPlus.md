# MISFILED PDF: `OutlierSuppressionPlus.pdf` is SqueezeLLM, not Outlier Suppression+

> **Filename/title mismatch.** `ptq/inbox/pdf/OutlierSuppressionPlus.pdf` (and its page-marked text `ptq/inbox/text/OutlierSuppressionPlus.txt`) contain **"SqueezeLLM: Dense-and-Sparse Quantization"** (arXiv:2306.07629v4), verified on page 1 both in the text file and by opening the PDF directly with pypdf (23 pages).
> Nothing in this note is about Outlier Suppression+ (Wei et al., arXiv:2304.09145), which appears in this PDF only as a reference (p.12) and a one-line related-work mention (p.3).
> - The inbox also holds `OutlierSuppressionPlus-Corrected.pdf` / `-Corrected.txt`, presumably the real OS+ paper. **I did not open it** (not my assignment); it needs its own reader.
> - The inbox also holds `SqueezeLLM.pdf`, and `ptq/papers/SqueezeLLM.md` already exists. This note is therefore probably a duplicate reading of the same paper; I did not compare the two PDFs or the two notes.
> - Do not cite this note as OS+ in the ledger or chapter.

Everything below is from the PDF text unless marked [FROM MEMORY].

## Bibliographic data (as printed)

- **Title:** SqueezeLLM: Dense-and-Sparse Quantization
- **Authors:** Sehoon Kim*, Coleman Hooper*, Amir Gholami*, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, Kurt Keutzer (*equal contribution)
- **Affiliations:** UC Berkeley; ICSI; LBNL
- **Venue:** Proceedings of the 41st International Conference on Machine Learning (ICML), Vienna, PMLR 235, 2024
- **arXiv:** 2306.07629v4 [cs.CL], 5 Jun 2024
- **Code:** https://github.com/SqueezeAILab/SqueezeLLM

## Read coverage

- Read in full from the page-marked text: pages 1-23 of 23. Main text p.1-9, references p.9-12, Appendices A-I p.13-23.
- Figures are only available as extracted axis labels/captions; curve values in Fig. 6, D.2, D.3, D.4 were **not** readable and are not quoted beyond what the prose states. Fig. C.1 has caption only.
- Tables extracted one cell per line; all were legible. Two places where the extraction or the paper itself looks odd are flagged below (Tab. G.11 PPL columns; Tab. H.15 OPT-2.7B AWQ row).

## Core problem

Weight-only PTQ of LLMs to 3-4 bits for single-batch generative inference, which the paper argues is memory-bandwidth-bound rather than compute-bound (Sec. 3, p.3-4; Fig. 2 p.3 from a roofline model on an A5000: 222 TFLOP/s peak compute vs 768 GB/s peak bandwidth, footnote 2 p.3). Consequence: integer arithmetic from uniform quantization buys nothing, so non-uniform (LUT) quantization is free to use. Two obstacles: non-uniform weight distributions (Fig. 3 p.4) and weight outliers (Fig. 5 p.5: ~99.9% of weights lie in ~10% of the range).

## Mathematics

**Plain k-means (Eq. 1, p.4).** For a channel's weights $W$ with $k=2^b$ centroids:
$$Q^* = \arg\min_Q \lVert W - W_Q\rVert_2^2 .$$

**Loss-aware objective (Eq. 2-4, p.4).** Second-order Taylor expansion of the final loss around $W$:
$$\mathcal L(W_Q) \simeq \mathcal L(W) - g^\top (W - W_Q) + \tfrac12 (W-W_Q)^\top H (W-W_Q),\qquad H=\mathbb E\!\left[\tfrac{\partial^2}{\partial W^2}\mathcal L(W)\right].$$
Assuming convergence, $g\approx 0$, so
$$Q^* = \arg\min_Q\,(W-W_Q)^\top H (W-W_Q).$$

**Fisher approximation (p.4-5).** $H \simeq F = \frac{1}{|D|}\sum_{d\in D} g_d g_d^\top$ over a calibration set $D$.

**Diagonal approximation (Eq. 5-6, p.5).** Assuming cross-weight interactions are negligible:
$$Q^* \simeq \arg\min_Q (W-W_Q)^\top \mathrm{diag}(F)(W-W_Q) = \arg\min_Q \sum_{i=1}^N F_{ii}\,\big(w_i - Q(w_i)\big)^2 .$$
This is 1-D weighted k-means with weights $F_{ii}$. Derivation step the paper leaves implicit: for a fixed assignment, setting $\partial/\partial q_j$ to zero gives the centroid $q_j = \sum_{i\in C_j} F_{ii} w_i / \sum_{i\in C_j} F_{ii}$, so centroids are pulled toward high-Fisher weights (stated qualitatively p.5; the closed form is my derivation, not printed).

**Dense-and-Sparse decomposition (Sec. 4.2, p.5-6).** $W = D + S$, $D = W[T_{\min}\le w\le T_{\max}]$, $S = W[w<T_{\min}\ \text{or}\ w>T_{\max}]$, thresholds by percentile. $S$ additionally receives the top-Fisher ("sensitive") weights. $S$ stays FP16 in CSR; inference $WX = DX + SX$.

**Layer-wise alternative (App. D.4, p.16).** $\arg\min_Q \lVert WX - W_QX\rVert_2^2$ approximates to weighted k-means with weight = squared input-activation magnitude, i.e. the AWQ-style importance metric. The Fig. D.4 caption labels final-loss as "OBD framework" and layer-wise as "OBS framework" (p.17).

## Algorithm (pseudocode, reconstructed from Sec. 4.1-4.2, 5.1, App. E)

```
input: FP16 model, calibration set D (100 samples), bits b, outlier% p_o (0.4), sensitive% p_s (0.05)
1. for d in D: backprop final LM loss, accumulate g_d^2 per weight   -> diag(F)
2. for each linear layer W:
     S_out  <- weights outside percentile thresholds [T_min, T_max]   (p_o of entries)
     S_sens <- top p_s of entries by F_ii
     S <- S_out U S_sens  (FP16, CSR);  D <- W with S entries removed
     for each output channel c:                      # per-channel LUT
        centroids_c <- weighted 1-D k-means(D[c,:], weights=F[c,:], k=2^b)
        idx[c,:]    <- nearest centroid index (b bits)
3. inference: y = LUT_dequant(idx) x + S x   (dense LUT kernel + balanced CSR kernel, one launch)
```
Dense-only variant: skip S (sparsity 0%).

## Calibration setup and sensitivity

- 100 random samples from the C4 training set (Vicuna training set for Vicuna models) for the Fisher/gradient pass (Sec. 5.1, p.6). **Calibration sequence length is not stated** in the PDF. Evaluation chunk size is 2048 (App. B, p.13); 4096 for the QuIP comparison only (Tab. F.8 caption, p.19).
- **Sample-count sensitivity, Tab. E.7 (p.19)**, LLaMA2-7B 4-bit, PPL C4 / WikiText2:

| # examples | C4 | Wiki2 |
|---|---|---|
| 1 | 7.89 | 6.41 |
| 2 | 7.81 | 6.22 |
| 5 | 7.73 | 6.20 |
| 10 | 7.72 | 6.17 |
| 20 | 7.72 | 6.16 |
| 100 | 7.72 | 6.18 |

  The paper's claim: ~10 examples suffice; GPTQ and AWQ need 100-200 per the AWQ paper (p.19).
  **Internal inconsistency to note:** Tab. E.7 gives 7.72 / 6.18 at 100 samples for "LLaMA2 7B 4-bit", but Tab. H.14 (p.22) gives 4-bit LLaMA2-7B SqueezeLLM as 7.12 / 5.62, and 7.72 / 6.18 is exactly the **3-bit** row there. So Tab. E.7 is very likely a 3-bit experiment mislabelled as 4-bit (my inference from the two tables; the paper does not say so).
- No experiment on calibration-set domain/distribution shift, seed variance, or sequence length. Only sample count is varied, on one model.

## 2 / 3 / 4-bit behaviour

**LLaMA-7B, Tab. 1 (p.7), PPL C4 / Wiki2** (FP16 7.08 / 5.68):

| Method | 3-bit avg bits | 3-bit PPL | 4-bit avg bits | 4-bit PPL |
|---|---|---|---|---|
| RTN | 3 | 28.26 / 25.61 | 4 | 7.73 / 6.29 |
| GPTQ | 3 | 9.55 / 7.55 | 4 | 7.43 / 5.94 |
| SpQR | - | - | 3.94 | 7.28 / 5.87 |
| SqueezeLLM | 3.02 | 7.75 / 6.32 | 4.05 | 7.21 / 5.79 |
| GPTQ g128, no reorder | 3.24 | 10.09 / 8.85 | 4.24 | 7.80 / 6.07 |
| GPTQ g128 | 3.24 | 7.89 / 6.27 | 4.24 | 7.21 / 5.78 |
| AWQ g128 | 3.24 | 7.90 / 6.44 | 4.24 | 7.22 / 5.82 |
| SqueezeLLM 0.45% | 3.24 | 7.56 / 6.13 | 4.27 | 7.18 / 5.77 |

**LLaMA-13B, Tab. 1 (p.7)** (FP16 6.61 / 5.09): 3-bit RTN 13.24/11.78, GPTQ 8.22/6.22, SqueezeLLM 7.08/5.60, GPTQ g128 7.12/5.47, AWQ g128 7.08/5.52, SqueezeLLM 0.45% 6.92/5.45. 4-bit: RTN 6.99/5.53, GPTQ 6.84/5.29, SpQR(3.96b) 6.72/5.22, SqueezeLLM 6.71/5.18, GPTQ g128 6.70/5.17, AWQ g128 6.70/5.21, SqueezeLLM 0.45% 6.68/5.17.

**LLaMA-30B / 65B, Tab. H.13 (p.21)**: 30B 3-bit C4/Wiki: GPTQ 7.31/5.76, SqueezeLLM 6.37/4.66, GPTQ g128 6.47/4.83, AWQ g128 6.38/4.63, SqueezeLLM 0.45% 6.23/4.44 (FP16 5.98/4.10). 65B 3-bit: GPTQ 6.70/5.58, SqueezeLLM 5.99/4.05, GPTQ g128 6.01/4.55, AWQ g128 5.94/4.00, SqueezeLLM 0.45% 5.84/3.88 (FP16 5.62/3.53). 4-bit differences are in the second decimal (e.g. 65B: 5.69/3.76 vs AWQ 5.68/3.67 vs 0.45% 5.67/3.63).

**LLaMA2, Tab. H.14 (p.22)**: 7B 3-bit RTN 404.45/542.86, GPTQ 10.45/8.97, SqueezeLLM 7.72/6.18, GPTQ g128 7.97/6.25, AWQ g128 7.84/6.24, 0.45% 7.51/5.96 (FP16 6.97/5.47). 4-bit: SqueezeLLM 7.12/5.62, AWQ g128 7.13/5.72, 0.45% 7.08/5.57. 70B 3-bit: GPTQ 6.69/4.86, SqueezeLLM 5.83/3.77, AWQ g128 5.81/3.74, 0.45% 5.73/3.63 (FP16 5.52/3.32).

**Pattern.** At 4 bits everything grouped/sparse is within ~0.05 PPL of each other and within ~0.1 of FP16; method choice barely matters. At 3 bits the gap opens (SqueezeLLM vs ungrouped GPTQ on LLaMA-7B: 1.80 / 1.22 PPL, p.7), and gaps are larger for smaller models (Fig. 6 caption, p.8). The paper claims up to 2.1x reduction of the gap to FP16 at 3 bits (abstract p.1, p.8).

**2 bits (appendix only).** Dense-only SqueezeLLM breaks down; a tiny sparse component rescues it.
- Tab. F.8 (p.19), Wiki2, seq len 4096, LLaMA2-13B / 70B: QuIP 2-bit (reproduced) 20.54 / 6.20, QuIP (original paper) - / 6.33; SqueezeLLM 2.01b 61.25 / 10.86; +0.1% (2.05b) 7.91 / 5.04; +0.45% (2.22b) 7.43 / 4.71. At 4-bit: QuIP repr 4.81 / 3.65 vs SqueezeLLM 4.67 / 3.21; 3-bit: 5.25 / 3.84 vs 5.01 / 3.55. LLaMA2-7B omitted because QuIP could not be made to work (p.19).
- Tab. F.10 (p.20), Wiki2, LLaMA2-7B / 13B / 70B: OmniQuant 2-bit 37.37 / 17.21 / 7.81; SqueezeLLM 2.01b 35.49 / 41.02 / 9.44; SqueezeLLM 0.1% (2.05b) 13.64 / 8.56 / 5.38; OmniQuant g128 (2.24b) 11.06 / 8.26 / 6.55; SqueezeLLM 0.45% (2.22b) 10.79 / 7.91 / 4.99. Note the non-monotonic dense-only result: 13B (41.02) is worse than 7B (35.49).
- Paper's explanation (p.20): with only four values per channel, outliers dominate; OmniQuant's learned clipping handles them, sensitivity-weighted k-means alone does not.
- Tab. F.9 (p.20), 3/4-bit vs OmniQuant across LLaMA 7/13/30/65B and LLaMA2 7/13/70B: SqueezeLLM generally equal or better, with exceptions the prose glosses as "generally outperforms": e.g. 65B 4-bit 3.76 vs OmniQuant 3.71; 65B 3-bit 4.05 vs 4.04; 13B 3-bit g128-class 5.45 vs 5.44; 65B 4-bit grouped 3.63 vs 3.62; 2-13B 4-bit grouped 4.96 vs 4.95.

**Bits vs sparsity (App. D.5-D.6).** Tab. D.3 (p.17), LLaMA-2 7B Wiki2, uniform RTN vs non-uniform: 4-bit at sparsity 0 / 0.05 / 0.45 / 2 / 4.5% -> uniform 6.12 / 5.95 / 5.95 / 5.95 / 5.94, non-uniform 5.62 / 5.59 / 5.57 / 5.55 / 5.53. 3-bit at 0 / 0.05 / 0.45 / 1.5 / 4.5% -> uniform 542.00 / 27.38 / 26.58 / 25.97 / 23.58, non-uniform 6.18 / 6.05 / 5.96 / 5.81 / 5.73. (Avg bit widths 3.02 / 3.07 / 3.24 / 3.98 / 5.18 at 3-bit.) Tab. D.4 (p.18): 4-bit dense-only (4.04b) 7.12 / 5.62 beats 3-bit + 1.5% (3.98b) 7.35 / 5.81 and 3-bit + 2.5% (4.22b) 7.32 / 5.80. So raising dense precision beats adding sparsity at equal size.

## Ablations

- Tab. D.2 (p.15), LLaMA-7B 3-bit C4: sensitivity-agnostic vs sensitivity-based k-means: 0% 18.08 vs 7.75; 0.05% 8.10 vs 7.67; 0.45% 7.61 vs 7.56. RTN uniform is 28.26. The Fisher weighting is worth far more than non-uniformity alone, and its advantage nearly vanishes once outliers/sensitive values are extracted (0.05 PPL at 0.45%).
- Fig. D.2 left (p.15): gain from sensitive-value extraction saturates above 0.05%; hence fixed at 0.05%. Right: sensitive + outlier beats outlier-only at all sizes (values not extractable).
- Fig. D.3 (p.16): grouping (g1024, g512) and grouping+0.05% sparsity are both worse than pure Dense-and-Sparse; a LUT per group is expensive.
- Fig. D.4 (p.17) / App. D.4 (p.16): final-loss objective beats layer-wise objective by up to ~0.3 PPL (C4, LLaMA-7B 3-bit) at all sparsity levels.

## Cross-layer error / error propagation

- The paper's position: optimise perturbation of the **final loss**, not per-layer output reconstruction; it contrasts itself with GPTQ, AWQ, SpQR on exactly this (Related Work p.2; App. D.4 p.16). Evidence is the single Fig. D.4 comparison (up to ~0.3 PPL).
- But the Hessian is approximated as a **diagonal** Fisher (p.5), so all cross-weight and cross-layer interaction terms are dropped by assumption. The final-loss gradient carries end-to-end sensitivity to each weight individually, but there is no sequential/propagated calibration (later layers are not calibrated on quantized inputs of earlier layers) and no error compensation between weights (unlike GPTQ's OBS update). The paper does not analyse error accumulation with depth.
- Fig. 5 (p.5) shows outlier structure in o_proj / down_proj weights across all layers of LLaMA-7B, i.e. the outlier problem is not confined to particular depths.
- Not addressed: whether the diagonal-Fisher gap vs layer-wise methods grows at 2 bits, where the quadratic approximation itself is suspect.

## Compute cost

- Tab. E.6 (p.18): Fisher computation on A100: 0.3 / 0.6 / 1.3 / 2.5 min for LLaMA-7B / 13B / 30B / 65B; k-means on 48-core Xeon Gold 6126: 11 / 17 / 45 / 80 min; GPTQ end-to-end as reported in its paper: 10 / 21 / 45 / 96 min.
- Tab. E.5 (p.18): peak memory when quantizing: 33 / 61 / 149 / 292 GB. Higher than GPTQ because full-model backprop is needed (p.18). Whether this is GPU or host memory is not stated.
- Inference, Tab. 3 (p.9), 3-bit, 128 tokens, A6000, latency s / mem GB for 7B: FP16 3.2 / 12.7; GPTQ 1.4 / 2.9; SqueezeLLM 1.5 / 2.9; GPTQ g128 (with reorder) 13.7 / 3.0; SqueezeLLM 0.45% 1.7 / 3.1. 65B: GPTQ 6.7 / 24.0; SqueezeLLM 7.6 / 24.5; GPTQ g128 117.8 / 25.1; 0.45% 8.8 / 28.0. FP16 30B/65B OOM.
- Tab. C.1 (p.14): standard CSR kernel at 0.45% costs 3.9 / 6.2 / 12.5 / 14.4 s vs balanced kernel 1.7 / 2.6 / 4.4 / 8.8 s (dense-only 1.5 / 2.4 / 4.0 / 7.6).
- Tab. G.12 (p.21), A100 matvec kernel time, 128 tokens: 3-bit SqueezeLLM 0.56 / 0.97 / 2.26 s vs FP16 1.21 / 2.32 / 5.56 (7B / 13B / 30B); with 0.45% 0.83 / 1.32 / 2.86; 4-bit 0.83 / 1.52 / 3.66, 0.45% 1.09 / 1.87 / 4.25.
- Speedup headline: up to 2.3x (abstract) / 2.4x (p.2, p.8) vs FP16.

## Downstream tasks

- Tab. 2 (p.8), zero-shot MMLU on Vicuna: 3-bit SqueezeLLM 0.45% vs AWQ g128: v1.1-7B 37.7 vs 36.5; v1.1-13B 39.4 vs 37.6; v1.3-7B 37.6 vs 37.4; v1.3-13B 40.8 vs 40.7; v1.3-33B 47.7 vs 46.4. Dense-only 3-bit (3.02b) is below AWQ in all five columns (36.0, 37.2, 35.1, 40.5, 46.2), so the text's "3-bit SqueezeLLM achieves higher accuracy for all models" holds only for the 0.45% variant.
- Tab. H.16 (p.23), 5-shot MMLU: same pattern; 3-bit 0.45% 42.2 / 48.2 / 43.2 / 48.8 / 58.2 vs AWQ 41.4 / 46.3 / 42.5 / 48.4 / 56.3; FP16 45.3 / 50.0 / 45.6 / 51.6 / 60.1.
- Fig. 7 (p.9): GPT-4 pairwise judging vs FP16, 80 questions x 2 orders = 160 (App. B p.13). Bar values are extracted but not reliably attributable to bars; not quoted.
- OPT, Tab. H.15 (p.23): RTN 3-bit diverges on all OPT sizes. OPT-13B 3-bit C4/Wiki: SqueezeLLM 12.69 / 11.76, AWQ g128 12.61 / 10.67, SqueezeLLM 0.5% 11.57 / 10.54. OPT uses 0.5% sparsity rather than 0.45%. No GPTQ rows for OPT.

## Hidden assumptions and implementation tricks

- $g\approx 0$ at the pretrained weights (p.4), yet $F$ is built from those same gradients; the empirical Fisher stands in for the Hessian.
- Diagonal Fisher; one LUT per **output channel** (p.6). LUT storage is why avg bits are 3.02 / 4.05 for "3-bit" / "4-bit" dense-only.
- Sparse nonzeros are heavily skewed across rows (Fig. C.1, p.14); balanced kernel assigns 10 nonzeros per thread (p.6); dense and sparse kernels launched in one call.
- GPTQ baselines use activation ordering "to ensure a fair comparison" (p.6); with grouping this makes GPTQ inference 0.2-0.4x of FP16 speed (Tab. 1 footnote, p.7). AWQ latency is measured with the GPTQ no-reorder kernel, not AWQ's own (p.14). SpQR speedup is taken from SpQR's paper (p.7 footnote, p.14).
- SpQR "3-bit" configs average ~4 bits, so they are compared against SqueezeLLM 4-bit (App. B, p.13).
- AWQ LLaMA-65B g256 could not be run (OOM on A100-80G) (p.13).
- Latency speedups in Fig. 2 come from a roofline simulation, acknowledged as simplified (App. I, p.22).

## Buried in appendices

- 2-bit dense-only collapse and rescue with 0.1% sparsity (Tab. F.8, F.10).
- Likely mislabelled bit width in Tab. E.7 (see calibration section).
- Fisher weighting matters much less once sparsity is used (Tab. D.2).
- Standard CSR kernel more than doubles latency (Tab. C.1).
- Quantization-time memory 292 GB for 65B (Tab. E.5).
- Tab. G.11 (p.20) is captioned as PPL on C4, but its PPL columns hold Wiki2 values (e.g. GPTQ 7.55, SqueezeLLM 6.32 for 7B, matching Tab. 1 Wiki columns), unlike Tab. 3. Mislabelled column in the paper, as far as the extraction shows.
- Tab. H.15 OPT-2.7B AWQ g128 3-bit row reads 16.28 / 16.32, identical to the OPT-1.3B row; looks like a copy-paste error in the paper (my inference).
- Tab. F.9 / F.10 captions cite OmniQuant as "(Chee et al., 2024)", which is the QuIP reference; citation slip.

## Contradictions with other work stated by the paper

- vs GPTQ / AWQ / SpQR: layer-wise output reconstruction is the wrong objective; final-loss perturbation is better (p.2, App. D.4).
- vs uniform quantization in general: integer arithmetic gives no end-to-end latency gain in memory-bound inference (p.2, p.4, App. A).
- vs GPTQ/AWQ grouping: grouping is an indirect outlier fix and is dominated by sparse extraction (p.3, App. D.3).
- vs SpQR: comparable or better accuracy at far lower sparsity, without bi-level quantization (p.3).
- vs QLoRA's NF datatype: static, assumes normal weights (p.3).
- vs QuIP: could not get reasonable LLaMA2-7B results with QuIP, citing the same report in AQLM (Egiazarian et al., 2024) (p.19).
- vs Outlier Suppression / OS+ / SmoothQuant: these target activation outliers, "not a concern" here because activations stay FP (p.3). This is the only place OS+ appears.

## Limitations and open questions

- Stated (App. I, p.21-22): decoder-only models only; roofline model is simplified.
- Weight-only; activations and KV cache stay FP16. Single-batch setting only (footnote 1, p.3).
- Calibration sensitivity is tested by sample count only, one model, one (ambiguous) bit width; no domain shift, no seeds, no sequence length.
- No depth-wise error analysis; the diagonal approximation is never tested against a block-diagonal or K-FAC alternative.
- 2-bit results exist only for LLaMA2 and only on Wiki2 perplexity; no 2-bit task accuracy.
- Why dense-only 2-bit LLaMA2-13B (41.02) is worse than 7B (35.49) is not discussed.
- Open: does the Fisher-weighted objective overfit the calibration loss when $|D|$ is tiny, given 1 sample already gives 7.89 vs 7.72 C4?
