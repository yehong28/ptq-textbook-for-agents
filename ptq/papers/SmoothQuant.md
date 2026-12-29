# SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models

- **Source file:** `ptq/inbox/pdf/SmoothQuant.pdf` (read via `ptq/inbox/text/SmoothQuant.txt`, page-marked; page count 13 confirmed against the PDF with pypdf).
- **Title on page 1:** "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models" - matches the filename.
- **Authors (p.1):** Guangxuan Xiao*, Ji Lin*, Mickael Seznec, Hao Wu, Julien Demouth, Song Han (* equal contribution).
- **Affiliations (p.1):** 1 Massachusetts Institute of Technology (Xiao, Lin, Han); 2 NVIDIA (Seznec, Wu, Demouth).
- **Venue / date (p.1):** Proceedings of the 40th International Conference on Machine Learning (ICML), Honolulu, PMLR 202, 2023.
- **arXiv id (p.1 margin):** arXiv:2211.10438v7 [cs.CL], 29 Mar 2024.
- **Code:** https://github.com/mit-han-lab/smoothquant (p.1).

## Read coverage

- Pages 1-13 of 13 read in full: main text pp.1-10, references pp.10-12 (skimmed as a reference list), Appendix A p.13 (the only appendix).
- Figures are not readable from extracted text. Figure 8 and Figure 9 bar labels were extracted as bare number sequences; I mapped them to series by cross-checking against Table 11 (see caveats below). Figures 1, 2, 4, 5, 6, 7, 10 gave captions only - no numeric values recovered (Figure 7 per-size accuracies and the Figure 10 alpha curve are NOT available in this note).
- Note: the text file header says "Three-page excerpts: text/2211.10438/index.md", but the file itself contains all 13 pages.

## Core problem

W8A8 (INT8 weights and INT8 activations) quantization of LLMs for all compute-heavy ops (linear GEMM, attention BMM), training-free and hardware-friendly. Weights are easy (flat distribution); activations are hard because of outliers ~100x larger than typical values (Sec. 3, p.3), which appear once models exceed 6.7B parameters (p.1, citing Dettmers et al.). Three observations (Sec. 3, p.3):

1. Activations are harder to quantize than weights; INT8 or even INT4 weights reportedly do not degrade accuracy (cited from prior work, not shown here).
2. Outliers stretch the per-tensor range: effective levels of channel i are $2^8 \cdot m_i/m$, which is only 2-3 levels for non-outlier channels.
3. Outliers persist in fixed channels: across-channel variance within a token is large, across-token variance within a channel is small.

Hence per-channel activation quantization would work (Table 1, p.3) but cannot be mapped to INT8 GEMM kernels: scale factors can only sit on outer dimensions (token dim $T$ and output-channel dim $C_o$), not the inner dim $C_i$ (Fig. 3, Eq. 2, p.3).

Table 1 (p.3), average accuracy on WinoGrande, HellaSwag, PIQA, LAMBADA, simulated activation quantization:

| OPT- | 6.7B | 13B | 30B | 66B | 175B |
|---|---|---|---|---|---|
| FP16 | 64.9 | 65.6 | 67.9 | 69.5 | 71.6 |
| INT8 per-tensor | 39.9 | 33.0 | 32.8 | 33.1 | 32.3 |
| INT8 per-token | 42.5 | 33.0 | 33.1 | 32.9 | 31.7 |
| INT8 per-channel | 64.8 | 65.6 | 68.0 | 69.4 | 71.4 |

## Mathematics

Quantizer (Eq. 1, p.2), symmetric uniform, max-abs range (no clipping, to preserve outliers):

$$\bar X^{\mathrm{INT8}} = \left\lceil \frac{X^{\mathrm{FP16}}}{\Delta} \right\rfloor, \qquad \Delta = \frac{\max(|X|)}{2^{N-1}-1}, \quad N = 8.$$

Static = $\Delta$ computed offline from calibration samples; dynamic = $\Delta$ from runtime statistics.

Linear layer (p.2): $Y = XW$, $X \in \mathbb{R}^{T\times C_i}$, $W \in \mathbb{R}^{C_i\times C_o}$, $Y \in \mathbb{R}^{T\times C_o}$.

Hardware constraint (Eq. 2, p.3):

$$Y = \mathrm{diag}(\Delta_X^{\mathrm{FP16}}) \cdot (\bar X^{\mathrm{INT8}} \bar W^{\mathrm{INT8}}) \cdot \mathrm{diag}(\Delta_W^{\mathrm{FP16}})$$

so $\Delta_X$ may vary per token and $\Delta_W$ per output channel, never per input channel.

Smoothing transform (Eq. 3, p.4), with $s \in \mathbb{R}^{C_i}$:

$$Y = (X\,\mathrm{diag}(s)^{-1}) \cdot (\mathrm{diag}(s)\,W) = \hat X \hat W.$$

This is exact in full precision; a per-input-channel scale is moved out of the activation (where the kernel cannot express it) into the weight rows (where it is free).

Choice of $s$ (Eq. 4, p.4), migration strength $\alpha$:

$$s_j = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}}, \qquad j = 1,\dots,C_i.$$

Derivation of the balance property (my algebra from Eq. 4, consistent with the paper's statement on p.4 that weights and activations then "share a similar maximum value"):

$$\max|\hat X_j| = \frac{\max|X_j|}{s_j} = \max|X_j|^{1-\alpha}\,\max|W_j|^{1-\alpha}, \qquad
\max|\hat W_j| = s_j \max|W_j| = \max|X_j|^{\alpha}\,\max|W_j|^{\alpha}.$$

At $\alpha = 0.5$: $\max|\hat X_j| = \max|\hat W_j| = \sqrt{\max|X_j|\,\max|W_j|}$ for every input channel $j$.
Extremes discussed on p.4: $\alpha=1$ gives $s_j = \max|X_j|$ (all activation channels equal max, all difficulty pushed to weights, large accuracy drop, Fig. 10); $\alpha=0$ gives $s_j = 1/\max|W_j|$ (all difficulty on activations, also bad).

Here $W_j$ is the $j$-th input-channel slice of $W$ (max over output channels) and $\max|X_j|$ is estimated on calibration data. [FROM MEMORY] In the released code, when several linear layers consume the same input (q/k/v projections), the weight max is taken across all of them; the PDF does not spell this out.

## Algorithm (pseudocode, reconstructed from Sec. 4-5.1, pp.3-5)

```
Input: FP16 model, calibration set D (512 random Pile sentences), migration strength alpha
1. Run D through the FP model; for each smoothed input X (inputs of self-attention and
   feed-forward linear layers) record a_j = max over tokens/samples of |X_j| per channel j.
2. For each such layer (or group of layers sharing X):
     w_j = max |W_j|  (per input channel)
     s_j = a_j^alpha / w_j^(1-alpha)
     W  <- diag(s) W                         # offline
     fold diag(s)^-1 into the producer of X  # previous linear / LayerNorm params;
                                             # if X comes from a residual add, add an extra
                                             # scaling on the residual branch (as Wei et al. 2022)
3. Quantize: weights INT8 per-tensor; activations INT8 with scheme O1/O2/O3 (Table 2).
   For static (O3), calibrate step sizes once on the same 512 samples.
   Linear layers and attention BMMs run INT8; ReLU, Softmax, LayerNorm stay FP16 (Fig. 6).
4. alpha chosen by a quick grid search on a subset of the Pile validation set.
```

Table 2 (p.5) quantization settings (all INT8 unless noted):

| Method | Weight | Activation |
|---|---|---|
| W8A8 (naive) | per-tensor | per-tensor dynamic |
| ZeroQuant | group-wise | per-token dynamic |
| LLM.int8() | per-channel | per-token dynamic + FP16 |
| Outlier Suppression | per-tensor | per-tensor static |
| SmoothQuant-O1 | per-tensor | per-token dynamic |
| SmoothQuant-O2 | per-tensor | per-tensor dynamic |
| SmoothQuant-O3 | per-tensor | per-tensor static |

## Empirical numbers

**Table 3 (p.6), OPT-175B**, 7 zero-shot tasks + WikiText perplexity:

| Method | LAMBADA | HellaSwag | PIQA | WinoGrande | OpenBookQA | RTE | COPA | Avg | WikiText PPL |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 74.7 | 59.3 | 79.7 | 72.6 | 34.0 | 59.9 | 88.0 | 66.9 | 10.99 |
| W8A8 | 0.0 | 25.6 | 53.4 | 50.3 | 14.0 | 49.5 | 56.0 | 35.5 | 93080 |
| ZeroQuant | 0.0* | 26.0 | 51.7 | 49.3 | 17.8 | 50.9 | 55.0 | 35.8 | 84648 |
| LLM.int8() | 74.7 | 59.2 | 79.7 | 72.1 | 34.2 | 60.3 | 87.0 | 66.7 | 11.10 |
| Outlier Suppression | 0.00 | 25.8 | 52.5 | 48.6 | 16.6 | 53.4 | 55.0 | 36.0 | 96151 |
| SmoothQuant-O1 | 74.7 | 59.2 | 79.7 | 71.2 | 33.4 | 58.1 | 89.0 | 66.5 | 11.11 |
| SmoothQuant-O2 | 75.0 | 59.0 | 79.2 | 71.2 | 33.0 | 59.6 | 88.0 | 66.4 | 11.14 |
| SmoothQuant-O3 | 74.6 | 58.9 | 79.7 | 71.2 | 33.4 | 59.9 | 90.0 | 66.8 | 11.17 |

*ZeroQuant footnote: leaving self-attention input activations in FP16 (their GPT-NeoX-20B recipe) was also tried and did not fix OPT-175B.

**Table 4 (p.6)**, average accuracy (OPT/BLOOM: WinoGrande, HellaSwag, PIQA, LAMBADA; GLM-130B: LAMBADA, MMLU, MNLI, QNLI; columns not comparable):

| Method | OPT-175B | BLOOM-176B | GLM-130B |
|---|---|---|---|
| FP16 | 71.6 | 68.2 | 73.8 |
| W8A8 | 32.3 | 64.2 | 26.9 |
| ZeroQuant | 31.7 | 67.4 | 26.7 |
| LLM.int8() | 71.4 | 68.0 | 73.8 |
| Outlier Suppression | 31.7 | 54.1 | 63.5 |
| SmoothQuant-O1 | 71.2 | 68.3 | 73.7 |
| SmoothQuant-O2 | 71.1 | 68.4 | 72.5 |
| SmoothQuant-O3 | 71.1 | 67.4 | 72.8 |

Text p.6: BLOOM-176B is easier (naive W8A8 loses only 4%); O3 loses 0.8% on BLOOM; GLM-130B is harder, O3 loses 1%, and the top 2% tokens are clipped when calibrating static step sizes for GLM-130B (following Wei et al. 2022).

**Table 5 (p.7), OPT-IML-30B**: FP16 69.12% LAMBADA / 14.26 WikiText PPL; W8A8 4.21% / 576.53; ZeroQuant 5.12% / 455.12; LLM.int8() 69.14% / 14.27; Outlier Suppression 0.00% / 9485.62; SmoothQuant-O3 69.77% / 14.37.

**Table 6 (p.7), LLaMA**, WikiText-2 PPL, sequence length 512, per-token activation quantization, alpha = 0.8:

| | 7B | 13B | 30B | 65B |
|---|---|---|---|---|
| FP16 | 11.51 | 10.05 | 7.53 | 6.17 |
| W8A8 SmoothQuant | 11.56 | 10.08 | 7.56 | 6.20 |

**Table 7 (p.7)**, WikiText-2 PPL, sequence length 2048, per-token activation + per-channel weight quantization:

| Model | FP16 | W8A8 SQ | alpha |
|---|---|---|---|
| Llama-2-7B | 5.474 | 5.515 | 0.85 |
| Llama-2-13B | 4.950 | 4.929 | 0.85 |
| Llama-2-70B | 3.320 | 3.359 | 0.9 |
| Falcon-7B | 6.590 | 6.629 | 0.6 |
| Falcon-40B | 5.228 | 5.255 | 0.7 |
| Mistral-7B | 5.253 | 5.277 | 0.8 |
| Mixtral-8x7B | 3.842 | 3.893 | 0.8 |

(Llama-2-13B quantized PPL is lower than FP16 as printed.)

**Table 9 (p.8), MT-NLG 530B**: FP16 LAMBADA 76.6 / HellaSwag 62.1 / PIQA 81.0 / WinoGrande 72.9 / Avg 73.1; INT8 77.2 / 60.4 / 80.7 / 74.1 / Avg 73.1.

**Figure 7 (p.6)**: SmoothQuant-O3 preserves accuracy across OPT sizes; numbers not extractable.
**Figure 10 (p.10)**: alpha ablation on OPT-175B with LAMBADA; sweet spot 0.4-0.6 (text p.8); alpha < 0.4 activations hard, alpha > 0.6 weights hard. Curve values not extractable.

## Compute cost / speed / memory

Calibration/search cost is NOT reported (only "quick grid search", p.5). Inference numbers, all on NVIDIA A100 80GB:

**Table 11 (p.9)**, PyTorch latency in ms, batch size 4:

| | OPT-13B, len 256 | OPT-13B, len 512 | OPT-30B, len 256 | OPT-30B, len 512 |
|---|---|---|---|---|
| FP16 | 152.6 | 296.3 | 343.0 | 659.9 |
| LLM.int8() | 237.1 | 371.5 | 387.9 | 654.9 |
| SmoothQuant-O1 | 124.5 | 243.3 | 246.7 | 490.7 |
| SmoothQuant-O2 | 120.5 | 235.1 | 240.2 | 478.3 |
| SmoothQuant-O3 | 112.1 | 223.1 | 227.6 | 458.4 |

**Figure 8 (p.8)**, PyTorch, single GPU, SmoothQuant-O3; up to 1.51x speedup (OPT-30B, seq 256, p.7) and 1.96x memory saving. Bar labels extracted as raw sequences; series assignment inferred by matching Table 11, sequence-length order inferred as 512/256/128:
- OPT-13B latency (ms): SQ 223/112/63; LLM.int8() 371/237/190; FP16 296/153/84. Memory (GB): SQ 13.6/12.9/12.6; LLM.int8() 14.3/13.3/12.8; FP16 25.9/24.9/24.4.
- OPT-30B latency (ms): SQ 458/228/136; LLM.int8() 655/388/276; FP16 660/343/190. Memory (GB): SQ 30.4/29.3/28.9; LLM.int8() 31.6/30.0/29.1; FP16 59.0/57.3/56.6.

**Figure 9 (p.9)**, FasterTransformer, up to 1.56x; raw extracted sequences, series/order inferred (seq len 1024/512/256/128, SQ first then FP16) and NOT verified against a table:
- Latency (ms): OPT-13B SQ 125/63/33/22 vs FP16 181/87/44/28; OPT-30B SQ 249/119/65/43 vs FP16 380/186/98/59; OPT-66B SQ (1 GPU) 490/229/131/75 vs FP16 (2 GPUs) 489/236/122/79; OPT-175B SQ (4 GPUs) 720/366/194/122 vs FP16 (8 GPUs) 848/432/228/139.
- Memory (GB): OPT-13B 19/17/16/15 vs 30/27/27/27; OPT-30B 37/34/32/32 vs 64/61/60/59; OPT-66B 74/69/67/66 vs 139/134/131/130; OPT-175B 200/189/184/182 vs 389/378/372/369.
- Text p.8: FasterTransformer FP16 is already >3x faster than PyTorch for OPT-30B.

**Table 8 (p.8)**, decoding stage (per-token), FP16 vs SmoothQuant:

| Model | BS | SeqLen | Latency FP16 (ms) | Ours | Speedup | Mem FP16 (GB) | Ours | Saving |
|---|---|---|---|---|---|---|---|---|
| OPT-30B (1 GPU) | 1 | 512 | 422 | 314 | 1.35x | 57 | 30 | 1.91x |
| | 1 | 1024 | 559 | 440 | 1.27x | 58 | 31 | 1.87x |
| | 16 | 512 | 2488 | 1753 | 1.42x | 69 | 44 | 1.59x |
| | 16 | 1024 | OOM | 3947 | - | OOM | 61 | - |
| OPT-175B (8 GPUs) | 1 | 512 | 426 | 359 | 1.19x | 44 | 23 | 1.87x |
| | 1 | 1024 | 571 | 475 | 1.20x | 44 | 24 | 1.85x |
| | 16 | 512 | 2212 | 1628 | 1.36x | 50 | 30 | 1.67x |
| | 16 | 1024 | 4133 | 3231 | 1.28x | 56 | 37 | 1.52x |

**Table 10 (p.9)**, MT-NLG 530B, FP16 on 16 GPUs vs INT8 on 8 GPUs (latency / memory): seq 128: 232 ms / 1040 GB vs 253 ms / 527 GB; 256: 451 / 1054 vs 434 / 533; 512: 838 / 1068 vs 839 / 545; 1024: 1707 / 1095 vs 1689 / 570. Enables serving within one 8xA100-80GB node.

## Calibration setup and sensitivity

- Dataset: 512 random sentences from the pre-training dataset Pile (Sec. 5.1, p.5). Used once for both smoothing factors and static step sizes; the same quantized model is used for all downstream tasks.
- Sequence length of calibration samples: NOT stated in the PDF.
- alpha: grid search on a subset of the Pile validation set (size not stated). 0.5 for all OPT and BLOOM, 0.75 for GLM-130B (~30% outliers per p.4), 0.8 for LLaMA (Table 6), 0.6-0.9 for Llama-2/Falcon/Mistral/Mixtral (Table 7).
- No calibration-sensitivity ablation (no sweep over sample count, dataset or seed). The only related evidence: BLOOM-176B O3 (static) loses 0.8% vs O1/O2 (dynamic) matching FP16, which the authors attribute to "the discrepancy between the statically collected statistics and the real evaluation samples' activation statistics" (p.6). So static range calibration, not the smoothing factor, is the identified distribution-shift weak point. GLM-130B additionally needs top-2% token clipping for static calibration (p.6).
- Calibration data is the model's pre-training data (Pile for OPT); what was used for BLOOM, GLM, LLaMA, MT-NLG is not separately stated.

## 2 / 3 / 4-bit behaviour

None. Every experiment is W8A8. The only low-bit statements: (a) cited claim that INT8 "or even INT4" weights do not degrade accuracy (p.3); (b) Appendix A item 4 (p.13): combining with GPTQ for weights could "potentially achieve W4A4", left to future work, with INT4 instructions said to be supported on NVIDIA Hopper. No 2- or 3-bit results or discussion. The effective-levels argument $2^N m_i/m$ (p.3) implies the outlier problem worsens rapidly at lower N, but the paper does not test it.

## Cross-layer / cross-block error and propagation

Not analysed. The method is layer-local and data-driven only through per-channel max statistics; there is no reconstruction objective, no block-wise loss, and no measurement of error accumulation with depth. The only cross-layer element is structural: $\mathrm{diag}(s)^{-1}$ is folded into the preceding layer's parameters (linear, LayerNorm) or added as a scale on the residual branch (p.4). Statistics are collected on the FP model, so smoothing factors and static ranges do not account for upstream quantization error. [my reading; the paper does not say whether static step sizes are calibrated on the smoothed FP model or sequentially on the quantized one.]

## Hidden assumptions and implementation tricks

- Outlier channels are fixed across tokens and inputs (observation 3); calibration max on 512 samples is assumed representative.
- Max-abs range with no clipping by default (outliers considered important); exception: GLM-130B top-2% token clipping.
- Symmetric quantizer assumed; asymmetric handled by zero-point (p.2).
- Smoothing is applied only to inputs of self-attention and feed-forward linear layers "by default"; BMM inputs are quantized but the PDF does not describe smoothing them (p.4-5).
- ReLU, Softmax, LayerNorm stay FP16 (Fig. 6) - not a fully integer pipeline.
- alpha is per-model, not per-layer, and needs a (small) search; the "0.5 sweet spot" holds for OPT/BLOOM only. Later-added models need 0.6-0.9.
- The later-added results are in weaker settings than the headline O3: Table 6 uses per-token (dynamic) activations; Table 7 uses per-token activations AND per-channel weights, i.e. not the per-tensor static O3 scheme.
- Kernels: CUTLASS INT8 GEMM in both PyTorch/HF and FasterTransformer (p.5).
- "Focus on relative performance change, not absolute value" (p.5).

## Appendix findings (Appendix A, p.13)

- No direct comparison with GPTQ: its low-bit kernel supports only generation with batch size 1 and targets OPT-175B only; comparing against FasterTransformer-based SmoothQuant would be unfair.
- Authors concede GPTQ (weight-only) may be better for few input tokens (memory-bound regime); SmoothQuant better for batched/context-stage workloads.
- KV-cache argument for activation quantization: citing Pope et al. 2022, KV cache is 3TB at batch 512, context 2048, 3x the model weights.
- Weight-only and W8A8 are "somewhat orthogonal"; GPTQ + SmoothQuant toward W4A4 proposed as future work.

## Contradictions with other work stated in the paper

- ZeroQuant: works for GPT-3-350M and GPT-J-6B, but fails on OPT-175B even with its FP16 self-attention-input variant (p.2, Table 3 footnote).
- Outlier Suppression: succeeds on BERT/BART, fails on LLMs (Table 4, p.9).
- Per-token activation quantization (used by LLM.int8() and ZeroQuant) is "only slightly better than per-tensor" and does not address the difficulty (p.3, Table 1).
- LLM.int8() preserves accuracy but is usually slower than FP16 (Table 11, Fig. 8).
- Weight equalization (Nagel et al. 2019) and channel splitting address weight outliers, not activation outliers (p.9).
- Agreement, not contradiction: per-channel activation quantization result echoes Bondarenko et al. 2021; GLM-130B difficulty echoes Zeng et al. 2022.

## Limitations and open questions

- 8-bit only; no evidence at W4A4 or below, and no weight-only low-bit regime.
- No calibration-size/dataset/seed sensitivity study; calibration sequence length unstated.
- alpha drifts from 0.5 to 0.9 across model families with no explanation beyond "outliers more significant"; LLaMA is described as having less severe outliers (p.7) yet needs alpha = 0.8, which sits outside the 0.4-0.6 sweet spot of Fig. 10 - unexplained in the paper. (Possibly related to the per-channel weight scheme in Table 7 tolerating more migration; my conjecture.)
- Static calibration mismatch (BLOOM O3 -0.8%, GLM O3 -1%) is noted but not studied.
- No per-layer alpha, no learned scaling, no error-propagation analysis.
- Calibration/quantization wall-clock cost not reported.
- Latency comparison with weight-only methods is absent by design (Appendix A).
