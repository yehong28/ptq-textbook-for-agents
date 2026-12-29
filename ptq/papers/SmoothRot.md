# SmoothRot: Combining Channel-Wise Scaling and Rotation for Quantization-Friendly LLMs

- **PDF**: `ptq/inbox/pdf/SmoothRot.pdf` (read via page-marked text `ptq/inbox/text/SmoothRot.txt`)
- **Title on p.1**: "SmoothRot: Combining Channel-Wise Scaling and Rotation for Quantization-Friendly LLMs" - matches filename.
- **Authors**: Patrik Czako, Gabor Kertesz, Sandor Szenasi (p.1)
- **Affiliations**: Doctoral School of Applied Informatics and Applied Mathematics, Obuda University (Czako); John von Neumann Faculty of Informatics, Obuda University, Budapest, Hungary (Kertesz, Szenasi) (p.1)
- **arXiv**: 2506.05413v2 [cs.CL], 29 Jul 2025 (p.1 margin stamp). No venue is printed in the PDF; IEEE-style layout ("Index Terms").
- **Code**: https://github.com/czakop/smoothrot (p.1)

## Read coverage

All 6 pages read in full: main text pp.1-5, references pp.5-6. **The paper has no appendix.** Figures 1-3 were read only through captions and axis labels in the extracted text (the plots themselves are not readable from text; Fig. 3 curve values are not recoverable). Tables I-V extracted cleanly (one cell per line, column order unambiguous).

## Core problem

W4A4KV4 quantization of GLU/SwiGLU LLMs. "Massive" activation outliers (magnitude > 100 and ~1000x the hidden-state median, def. from Sun et al. [16], p.2 Sec. II-A) appear as spikes in the **input of FFN down-projection layers**, in a few channels and a few low-semantic tokens (periods, newlines). Elsewhere (K/V/Q projection inputs) they are largely suppressed by the input normalization (p.2). QuaRot's Hadamard rotation spreads them over channels but, per the authors' earlier paper [10], rotation alone can *amplify* 4-bit quantization error when outliers are extremely large (p.2 Sec. II-B). SmoothRot: SmoothQuant-style channel scaling first, then Hadamard, applied only at the down-projection input.

## Mathematics

Quantizer (Eq. 1, p.1):

$$X_{INT} = \mathrm{clamp}\!\left(\left\lfloor \tfrac{X}{\Delta} \right\rceil + z,\, 0,\, 2^b-1\right),\qquad Q(X) = (X_{INT}-z)\,\Delta$$

Symmetric: $\Delta = \max(X)/(2^{b-1}-1)$, $z=0$. Asymmetric: $\Delta = (\max X - \min X)/(2^b-1)$, $z = -\lfloor \min X/\Delta\rceil$. (As printed; the symmetric case with clamp to $[0, 2^b-1]$ and $z=0$ is inconsistent as written - a paper-level sloppiness, not an extraction error as far as I can tell.)

Equivalent transformation (Eq. 2, p.2), $A \in \mathbb{R}^{c_{in}\times c_{in}}$ invertible:

$$Y = XW = X(AA^{-1})W = \underbrace{(XA)}_{\hat X}\,\underbrace{(A^{-1}W)}_{\hat W}$$

- SmoothQuant: $A^{-1} = \mathrm{diag}(s)$.
- QuaRot: $A$ orthogonal (Hadamard).
- SmoothRot at the down-projection: $A = (H\Lambda)^{-1}$, $\Lambda = \mathrm{diag}(s)$ (p.3).

Scaling factor (p.2, Sec. III), per input channel $j$ of the down-projection:

$$s_j = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}}$$

with $\alpha$ the migration strength.

Derivation of why it is free at inference (from Fig. 2 and Sec. III, p.3). LLaMA-style FFN with RMSNorm scale $\Gamma$ fused and residual rotation $Q$:

$$\mathrm{FFN}(x) = \big[\sigma(x\,W_{gate}) \odot (x\,W_{up})\big]\,W_{down}$$

The elementwise (Hadamard) product is channel-independent, so a diagonal scaling on one branch commutes through it:

$$\sigma(xW_{gate}) \odot (xW_{up}\Lambda^{-1}) = \big[\sigma(xW_{gate}) \odot (xW_{up})\big]\Lambda^{-1}$$

Hence fused weights (Fig. 2, p.3):

- gate: $Q^{\top}\Gamma W_{gate}$ (unchanged from QuaRot)
- up: $Q^{\top}\Gamma W_{up}\Lambda^{-1}$
- online Hadamard on the smoothed down-proj input, then quantize
- down: $H\Lambda W_{down} Q$

So $\hat X = X\Lambda^{-1}H^{\top}$-type input and $\hat W = H\Lambda W_{down}$ (up to the paper's row/column convention), product unchanged. RMSNorm invariance used: $\mathrm{RMSNorm}(X) = \mathrm{RMSNorm}(XQ^{\top})Q$ (p.3).

Why only down-proj: [10] found limited gains elsewhere, and smoothing at module inputs would require fusing $s$ into the preceding normalization layer (the SmoothQuant way), which is incompatible with QuaRot's RMSNorm modification (p.3).

## Algorithm (pseudocode, reconstructed from Sec. III and IV-A)

```
input: FP model, calib set C (512 seqs x 512 tokens, WikiText-2), alpha
1. run C through FP model; for each block record max|X_j| per channel of down-proj input
2. for each block:
     s_j = max|X_j|^alpha / max|W_down,j|^(1-alpha)
     W_up   <- W_up   * diag(s)^-1      (output channels)
     W_down <- diag(s) * W_down         (input channels)
3. QuaRot pipeline: fuse RMSNorm scale Gamma into adjacent weights,
   rotate weights offline with random Hadamard Q,
   insert online exact Hadamard before down-proj (and the other QuaRot online one)
4. weight quant: RTN (per-channel symmetric, clip ratio by linear search on squared error)
   or GPTQ (128 x 2048 WikiText-2 train)
5. online activation quant (per-token symmetric, clip 0.9) and KV-cache quant
   (asymmetric, group size 128, clip 0.95)
```

Order of step 2 vs. 3 is "scaling then rotation" per the text; smoothing stats are collected on the unrotated FP model (implied, not stated explicitly).

## Empirical numbers

All W4A4KV4, all baselines reproduced by the authors (p.3).

**Table I (p.3), perplexity, RTN weights**

| Method | L2-7B Wiki | L2-7B C4 | L3.1-8B Wiki | L3.1-8B C4 | MistralV3-7B Wiki | MistralV3-7B C4 |
|---|---|---|---|---|---|---|
| FP16 | 5.47 | 7.26 | 6.24 | 9.54 | 5.32 | 8.47 |
| QuaRot | 8.33 | 11.69 | 9.83 | 15.78 | 6.41 | 10.01 |
| SmoothRot | 7.51 | 10.47 | 9.48 | 15.02 | 6.19 | 9.78 |

Text claim (p.4): -0.82 PPL on LLaMA2-7B Wiki, "nearly 30%" of the gap to FP16 (my check: 0.82/2.86 = 28.7%).

**Table II (p.4), zero-shot accuracy %, RTN weights** (ARC-C / ARC-E / HellaSwag / LAMBADA / PIQA [printed "PICA"] / WinoGrande / Avg)

| Model | Method | ARC-C | ARC-E | HS | LAMB | PIQA | WG | Avg |
|---|---|---|---|---|---|---|---|---|
| LLaMA2 7B | FP16 | 46.33 | 74.62 | 75.99 | 73.92 | 79.00 | 69.14 | 69.61 |
| | QuaRot | 35.41 | 59.43 | 65.14 | 58.22 | 73.23 | 59.91 | 55.94 |
| | SmoothRot | 38.57 | 65.32 | 67.82 | 62.72 | 74.97 | 61.80 | 59.83 |
| LLaMA3.1 8B | FP16 | 53.58 | 81.23 | 78.90 | 75.82 | 81.28 | 73.64 | 73.12 |
| | QuaRot | 40.96 | 67.34 | 68.75 | 58.24 | 74.81 | 66.38 | 60.69 |
| | SmoothRot | 41.98 | 67.85 | 70.59 | 64.51 | 74.86 | 65.27 | 62.88 |
| MistralV3 7B | FP16 | 52.30 | 78.20 | 80.42 | 75.33 | 82.26 | 73.88 | 73.08 |
| | QuaRot | 45.22 | 72.26 | 75.14 | 69.40 | 79.22 | 68.82 | 66.86 |
| | SmoothRot | 46.59 | 73.19 | 75.97 | 70.33 | 79.11 | 68.11 | 67.47 |

Avg gains stated p.4: +3.89 (L2), +2.19 (L3.1), +0.61 (Mistral). SmoothRot is worse on WinoGrande for L3.1 and Mistral and on PIQA for Mistral ("nearly all tasks").

**Table IV (p.4), GPTQ weights**

| Model | Method | Wiki | C4 | 0-shot Avg |
|---|---|---|---|---|
| LLaMA2 7B | FP16 | 5.47 | 7.26 | 69.61 |
| | QuaRot | 6.11 | 8.31 | 65.32 |
| | SmoothRot | 6.11 | 8.42 | 65.64 |
| LLaMA3.1 8B | FP16 | 6.24 | 9.54 | 73.12 |
| | QuaRot | 8.12 | 13.16 | 65.65 |
| | SmoothRot | 8.24 | 13.33 | 65.43 |
| MistralV3 7B | FP16 | 5.32 | 8.47 | 73.08 |
| | QuaRot | 5.79 | 9.19 | 69.51 |
| | SmoothRot | 5.81 | 9.24 | 69.45 |

**The gain disappears with GPTQ**: equal or slightly worse on every PPL cell; only LLaMA2 0-shot is marginally better (pp.4-5).

**Table V (p.5), LLaMA2 7B with SpinQuant's published learned rotations, alpha = 0.5**

| Method | Wiki | C4 | 0-shot Avg |
|---|---|---|---|
| FP16 | 5.47 | 7.26 | 69.61 |
| SpinQuant | 6.32 | 9.47 | 61.68 |
| SmoothRot (on SpinQuant R) | 6.47 | 9.56 | 61.13 |

Slightly worse than SpinQuant alone. Weight quantizer for this table is not stated.

**Fig. 1 (p.2)**: input activation magnitude of the "second down-projection layer" of LLaMA2-7B. Colorbar ranges: original up to ~1600, QuaRot up to ~15, SmoothRot up to ~0.40. Conclusion (p.5) phrases this as >1000 -> below 0.5, "over a 30-fold improvement compared to QuaRot".

**Fig. 3 (p.3)**: Wiki PPL vs alpha in 0.2-0.8 for three models, QuaRot as dashed lines. Text (p.4): optimum around alpha = 0.5; LLaMA models beat QuaRot only for alpha in 0.35-0.7; Mistral beats QuaRot even at alpha = 0.15. Exact curve values not extractable.

## Calibration setup and sensitivity

- Smoothing factors: **512 sequences x 512 tokens**, random from WikiText-2 (pp.3-4). (The text says "sentences (512 tokens each)".)
- GPTQ ablation: **128 samples x 2048 tokens**, WikiText-2 train (p.4).
- alpha by per-model linear search: 0.6 (LLaMA2-7B), 0.5 (LLaMA3.1-8B), 0.45 (Mistral-7B) (p.4). The search criterion/data is not stated; Fig. 3 plots Wiki *test* PPL, so alpha may be tuned on the eval set - not clarified.

**Table III (p.4), LLaMA2-7B W4A4KV4 RTN, calibration set for smoothing factors**

| Calib set | Wiki PPL | C4 PPL | PTB PPL |
|---|---|---|---|
| Wiki | 7.51 | 10.47 | 63.96 |
| C4 | 7.49 | 10.45 | 64.32 |
| PTB | 7.53 | 10.50 | 62.68 |
| Random tokens | 7.75 | 10.78 | 64.06 |
| none (QuaRot) | 8.33 | 11.69 | 76.61 |

Reading: spread across real datasets is <= 0.04 PPL on Wiki, <= 0.05 on C4; PTB shows a mild in-domain effect (62.68 vs 63.96/64.32). **Random-token calibration keeps most of the gain** (7.75 vs 8.33) - the statistic needed (per-channel max at down-proj input) is largely data-independent, consistent with outliers being tied to fixed channels/low-semantic tokens. No study of number of samples, sequence length, or seed variance. Single run per cell; no error bars.

## 2 / 3 / 4-bit behaviour

**4-bit only.** Every experiment is W4A4KV4. No 2-bit or 3-bit results, no W-only results, no mixed settings (e.g. W4A8). The intro only mentions that weight-only quantization can reach 1-2 bits [7],[8] (p.1). Nothing to compare across bit-widths.

## Cross-layer / cross-block error, error propagation

Not analysed. The method is a purely local, closed-form per-FFN transform with no reconstruction objective; no layer-wise or block-wise error curves in this paper (those are in the authors' earlier SACI paper [10], which this paper says it "extends ... to end-to-end model performance", p.1). The only indirect evidence: the benefit seen with RTN vanishes once GPTQ compensates weight error (Table IV), which the authors leave unexplained (pp.4-5).

## Compute cost

- Smoothing calibration: "a few seconds on a single NVIDIA A100 GPU" (p.4).
- Inference: no added latency over QuaRot, scaling is fused into W_up / W_down (pp.3-4). QuaRot's online Hadamards remain.
- No wall-clock for GPTQ or full pipeline; no memory numbers.

## Hidden assumptions and implementation tricks

- Depends on a GLU/SwiGLU FFN: the scaling is absorbed into the up-projection only because the elementwise product is channel-independent (p.3). The gate branch is left unscaled.
- Scaling moves difficulty into W_up (columns scaled by 1/s) and W_down (rows scaled by s); with RTN the weight clip ratio is searched per channel on squared error, which may absorb some of the induced weight range growth.
- Offline rotation uses random Hadamard, online uses exact Hadamard (p.4).
- Activation clip 0.9, KV clip 0.95, KV asymmetric with group size 128, all inherited from QuaRot settings (p.4).
- LLaMA3.1-8B QuaRot numbers are much worse than LLaMA2 (Wiki 9.83 RTN / 8.12 GPTQ), all reproduced by the authors rather than copied.
- Built on SmoothQuant and QuaRot codebases (p.3).

## Appendix findings

None - the paper has no appendix.

## Contradictions / tensions the paper itself states

- Versus QuaRot's "outlier-free" framing: rotation alone "can amplify quantization errors in 4-bit scenarios involving extremely large outliers" (p.2, citing own work [10]).
- Negative results reported honestly: no gain with GPTQ (Table IV) and slightly worse with SpinQuant learned rotations (Table V). Authors suggest re-optimizing rotations *after* smoothing might help (p.5) - untested.
- Abstract says "consistently" improves; the consistency holds only for the RTN setting, as the conclusion's qualifier "under the W4A4KV4 RTN quantization setting" (p.5) admits.

## Limitations and open questions

- Gains are confined to RTN weights + random Hadamard; state-of-the-art pipelines (GPTQ, learned rotations) see none. Why GPTQ cancels the benefit is open - a candidate for a cross-layer/compensation explanation.
- 4-bit only; 7-8B models only; three models; no seeds or variance.
- alpha selection protocol unclear (possible tuning on test PPL).
- No comparison with FlatQuant, DuQuant, DFRot, OSTQuant, which are cited but not benchmarked.
- No layer-wise error measurement in this paper to tie the Fig. 1 magnitude reduction to the end-to-end gain.
- Weight-side cost of the scaling (range growth in W_up/W_down) is not measured.
