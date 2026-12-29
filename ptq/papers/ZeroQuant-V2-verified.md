# ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation

- **Authors (p.1):** Zhewei Yao*, Xiaoxia Wu*, Cheng Li, Stephen Youn, Yuxiong He (*equal contribution)
- **Affiliation (p.1):** Microsoft
- **arXiv id / date (p.1 margin stamp):** arXiv:2303.08302v3 [cs.LG], 26 May 2023. No venue is printed in the PDF.
- **Code (p.1 footnote):** "will be released as a part of" github.com/microsoft/DeepSpeed
- **File:** `ptq/inbox/pdf/ZeroQuant-V2-verified.pdf`; title and authors on page 1 match the filename.

## Read coverage

- Read in full from the page-marked text `ptq/inbox/text/ZeroQuant-V2-verified.txt`: all 24 pages. Main text pp.1-10, references pp.11-13, Appendices A-E pp.14-24.
- I did not open the PDF itself, so the page count (24) comes from the page markers in the text file.
- Figures 1, 2 and D.1 were read only as captions, legends and axis ticks. The curves themselves were not inspected, so nothing below is read off a plot.
- All tables extracted cleanly as one cell per line. Mean-PPL cells in Tables E.15-E.18 and E.20-E.21 sit on a second row under the wikitext/ptb/c4 triple.

## Core problem

There was no systematic study of PTQ for LLMs across quantization scheme (symmetric vs asymmetric), method (RTN, GPTQ, ZeroQuant variants), model family (OPT, BLOOM) and size (125M to 176B), or coverage (weight-only, activation-only, weight-and-activation). The paper asks two questions (p.2): (1) do LLMs of different sizes and families behave alike under quantization, and (2) are existing PTQ methods reaching their potential? It then proposes Low-Rank Compensation (LoRC) to close the remaining gap.

The metric throughout is the average zero-shot perplexity over WikiText-2, PTB and C4. Sensitivity classes (Table 1, p.4): Class-1 is a PPL degradation of at most 0.1, Class-2 is above 0.1 and at most 0.5, Class-3 is above 0.5. The 0.5 threshold is chosen because doubling model size (13B to 30B, 30B to 66B) improves PPL by about 0.5 (p.4).

## Mathematics

### Uniform quantizer (Appendix A, p.14, Eq. 1)

As printed: $Q(x) = \mathrm{INT}\big((x - Z)/S\big) - Z$, with $S$ a real scale and $Z$ an integer zero point. The trailing "$-Z$" is as extracted and looks like a typo in the paper or the extraction; I did not correct it.

RTN settings (Section 4, p.5):
- Symmetric: $S = \max(|x|)$, $Z = 0$.
- Asymmetric: $S = \max(x) - \min(x)$, $Z = \min(x)$.

Granularity: "per-row" (one weight row, or one token for activations) is the coarsest scheme used. "Block-k" gives every k elements their own scale and/or zero point (Appendix A, p.14; Section 4.1, p.7).

### Objectives of the compared methods (Section 4, p.5)

- **GPTQ:** $\min_{\hat W} \lVert Wx - \hat W x \rVert_2^2$ per linear layer, closed-form second-order solution, column-wise with error passed to not-yet-quantized columns. The paper calls this a "non-linear least square problem".
- **ZQ-Global:** $\min_{\hat\theta} \lvert f_\theta(x) - f_{\hat\theta}(x) \rvert_2^2$, where $f_\theta$ is one whole transformer layer; the FP16 layer is the teacher, a few hundred iterations.
- **ZQ-Local:** the same distillation with each linear layer as the subnetwork, i.e. first-order (SGD-like) optimisation of the GPTQ objective.

### LoRC (Section 5, pp.8-9)

Error matrix $E := W - \hat W$.

- Step I: SVD $E = U \Sigma V$, with $U \in \mathbb{R}^{d_{in} \times d_{in}}$, $V \in \mathbb{R}^{d_{out} \times d_{out}}$ unitary and $\Sigma$ diagonal with descending entries.
- Step II: $\hat E = \hat U \hat V$, with $\hat U = U_m \Sigma_m^{1/2}$, $\hat V = \Sigma_m^{1/2} V_m$, $U_m = U_{:,1:m}$, $V_m = V_{1:m,:}$, $\Sigma_m = \Sigma_{1:m,1:m}$.
- Result: $\hat W_{lorc} = \hat W + \hat E$, and $\lVert W - \hat W \rVert \ge \lVert W - \hat W_{lorc} \rVert$.

Derivation of the inequality: $W - \hat W_{lorc} = E - \hat E = \sum_{i>m} \sigma_i u_i v_i^\top$, so $\lVert E - \hat E \rVert_F^2 = \sum_{i>m} \sigma_i^2 \le \sum_i \sigma_i^2 = \lVert E \rVert_F^2$. [FROM MEMORY: this is the Eckart-Young argument; the paper states the inequality without proof and does not name the norm.]

Parameter overhead (pp.8-9, footnote 4):
- Base model: $12 l h^2$ parameters ($4h^2$ for MHA, $8h^2$ for MLP per layer).
- LoRC adds $18 h m l$: $2hm$ for each of key, query, value, projection ($8hm$), plus the two MLP matrices ($10hm$ together).
- Ratio: $18hml / 12lh^2 = 3m / 2h$. With $m \le 8$ and $h \ge 768$ this is at most 0.016.
- Footnote 4 attributes $8hm$ and $2hm$ to the $h \times 4h$ and $4h \times h$ matrices. A rank-m factorisation of either costs $5hm$, so the split looks wrong, but the total of $10hm$ is right.

## Algorithm (pseudocode)

```
# Calibration: 128 random C4 segments, 2048 tokens each (Appendix B, p.14)
for each linear weight W in the model:
    W_hat = PTQ(W)            # GPTQ in Table 7; per-row or block-k grid; asymmetric
    E     = W - W_hat
    U, S, V = SVD(E)          # singular values descending
    U_hat = U[:, :m] @ sqrt(S[:m, :m])
    V_hat = sqrt(S[:m, :m]) @ V[:m, :]
    U_hat, V_hat = quantize_INT8(U_hat), quantize_INT8(V_hat)   # Table 8: no loss vs FP16
    store W_hat, U_hat, V_hat        # inference weight: W_hat + U_hat @ V_hat
# m = 8 is used for Table 7
```

Not specified in the PDF: whether LoRC for layer k is applied before calibration activations are propagated to layer k+1, and how the INT8 grid for $\hat U, \hat V$ is chosen.

## Calibration setup and sensitivity evidence

- Dataset, samples, length (Appendix B, p.14): C4, 128 randomly selected sentences, 2048 tokens each, "same as" GPTQ, for all methods.
- **No calibration-set ablation.** The paper never varies the calibration dataset, the number of samples or the sequence length. C4 is also one of the three evaluation sets, and this overlap is not discussed.
- Seed sensitivity is the only related evidence (Table B.1, p.15, GPTQ):
  - W4A16 mean / std over seeds 123, 234, 456: OPT-1.3b 16.39 / 0.019; OPT-13b 11.42 / 0.027; OPT-30b 10.77 / 0.010.
  - W4A8 mean / std: OPT-1.3b 16.76 / 0.048; OPT-13b 17.16 / 0.048; OPT-30b 21.64 / 1.277.
  - The text (p.14) calls seed effects "minimal" and cites the 0.01 std for OPT-30b. It does not mention the 1.277 std for OPT-30b W4A8, which is larger than the Class-3 threshold.
  - Seeds are then fixed "at 123 or 0" (p.14).
- GPTQ dampening factor: stated as not sensitive, no numbers given (p.14).
- ZeroQuant learning-rate sensitivity is large (Tables E.4, E.5, E.10, E.11, pp.17-18). Example, ZQ-Global W4A16 on OPT-13b (Table E.5): LR 1e-5 gives 10.80/13.16/11.66, LR 5e-5 gives 909.99/316.82/370.84. The best LR shrinks with model size, and LRs of 5e-7 and below give NaN (PPL above 1e6) for models up to 6.7b.

## Empirical numbers

All values are average PPL over WikiText-2/PTB/C4 unless a triple is shown.

### Sensitivity, RTN per-row (Table 2, p.4; full in Tables E.1-E.2, p.16)

| Precision | OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | BLM-1.7b | BLM-3b | BLM-7.1b | BLM-176b |
|---|---|---|---|---|---|---|---|---|
| W16-A16 | 11.90 | 11.22 | 10.70 | 10.33 | 20.43 | 17.58 | 14.96 | 10.90 |
| W4sym-A16 | 14.36 | 12.73 | 11.77 | 97.05 | 23.18 | 19.36 | 16.27 | 11.28 |
| W4asym-A16 | 13.44 | 12.09 | 11.52 | 31.52 | 22.47 | 19.01 | 15.90 | 11.20 |
| W16-A8sym | 26.04 | 3171.49 | 2048.21 | 2638.09 | 20.68 | 17.73 | 15.28 | 12.10 |
| W16-A8asym | 12.62 | 15.36 | 23.57 | 561.35 | 20.52 | 17.65 | 15.14 | 11.62 |

INT8 weights (either scheme) change PPL by less than 0.05 everywhere.

### Method comparison, per-row asymmetric (Table 3, p.6)

| Precision | Method | OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | BLM-1.7b | BLM-3b | BLM-7.1b | BLM-176b |
|---|---|---|---|---|---|---|---|---|---|
| W4A16 | RTN | 13.44 | 12.09 | 11.52 | 31.52 | 22.47 | 19.01 | 15.90 | 11.20 |
| W4A16 | GPTQ | 12.28 | 11.42 | 10.78 | 10.52 | 21.58 | 18.33 | 15.50 | 11.02 |
| W4A16 | ZQ-Local* | 12.46 | 11.64 | 11.05 | 10.79 | 21.70 | 18.50 | 15.55 | 11.11 |
| W4A16 | ZQ-Global* | 12.38 | 11.62 | 11.04 | 10.68 | 21.38 | 18.33 | 15.52 | 11.05 |
| W4A8 | RTN | 14.80 | 26.36 | 86.26 | 815.00 | 22.75 | 19.17 | 16.19 | 12.22 |
| W4A8 | GPTQ | 13.88 | 17.28 | 20.71 | 648.69 | 21.71 | 18.44 | 15.75 | 11.86 |
| W4A8 | ZQ-Local* | 13.24 | 14.23 | 18.53 | 16.32 | 21.86 | 18.66 | 15.75 | 11.19 |
| W4A8 | ZQ-Global* | 13.17 | 13.07 | 14.65 | 37.82 | 21.43 | 18.39 | 15.58 | 11.49 |

Best method per size is tabulated in Tables C.1-C.2 (p.15): GPTQ wins INT4 weight-only from OPT-1.3b upward; ZQ-Global wins W4A8 for most sizes; ZQ-Local wins W4A8 on OPT-66b and BLOOM-176b.

### Fine-grained quantization, W4asym-A16, best of the optimisation methods (Table 4, p.7)

| Block | OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | BLM-1.7b | BLM-3b | BLM-7.1b | BLM-176b |
|---|---|---|---|---|---|---|---|---|
| Per-row | 12.28 | 11.42 | 10.78 | 10.52 | 21.38 | 18.33 | 15.50 | 11.02 |
| 1024 | 12.16 | 11.36 | 10.75 | 10.52 | 31.03 | N/A | 15.24 | 10.96 |
| 512 | 12.08 | 11.32 | 10.73 | 10.52 | 20.93 | 17.99 | 15.20 | 10.95 |
| 256 | 12.05 | 11.28 | 10.74 | 10.50 | 20.95 | 17.97 | 15.18 | 10.95 |
| 128 | 12.10 | 11.28 | 10.74 | 10.44 | 20.92 | 17.90 | 15.17 | 10.94 |
| 32 | 12.03 | 11.28 | 10.72 | 10.41 | 20.82 | 17.88 | 15.16 | 10.95 |

The 31.03 for BLM-1.7b at block 1024 conflicts with Table E.16 (p.20), which gives 21.29 (GPTQ) and 21.03 (ZQ-Global) for that cell. It is probably a typo for 21.03.

### W4A8 with fine-grained activations (Table 5, p.7; full in Tables E.20-E.21, p.23)

| Case (W block, A block) | OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | BLM-1.7b | BLM-3b | BLM-7.1b | BLM-176b |
|---|---|---|---|---|---|---|---|---|
| W4A16, 128, NA | 12.10 | 11.28 | 10.74 | 10.44 | 20.92 | 17.90 | 15.17 | 10.94 |
| Case-1: per-row, per-row | 13.17 | 13.07 | 14.65 | 16.32 | 21.43 | 18.39 | 15.58 | 11.19 |
| Case-2: per-row, 128 | 12.29 | 11.45 | 10.80 | 10.61 | 21.59 | 18.31 | 15.52 | 11.03 |
| Case-3: 128, 128 | 12.04 | 11.31 | 10.75 | 10.45 | 21.27 | 17.86 | 15.19 | 10.96 |

Activation block size on BLOOM-176B with W4 block 128 (Table 6, p.8): 1024 gives 10.98, 512 gives 10.97, 256/128/32 give 10.95. Gains saturate at block 256.

### LoRC ablations

- $\hat U, \hat V$ in FP16 vs INT8, W4asym-A16, OPT (Table 8, p.9). Coarse: FP16 12.08 / 11.35 / 10.76 / 10.31 and INT8 12.10 / 11.36 / 10.76 / 10.34 for 6.7b / 13b / 30b / 66b. Fine-grained: FP16 11.993 / 11.290 / 10.703 and INT8 11.987 / 11.290 / 10.700 for 6.7b / 13b / 30b.
- Rank m, W4A16 GPTQ (Table 9, p.10):

| m | OPT-1.3b | OPT-6.7b | OPT-30b |
|---|---|---|---|
| 0 | 15.95 | 12.06 | 10.73 |
| 1 | 15.93 | 12.01 | 10.73 |
| 4 | 15.73 | 12.00 | 10.72 |
| 8 | 15.76 | 11.99 | 10.70 |
| 16 | 15.74 | 12.00 | 10.69 |
| 32 | 15.71 | 12.01 | 10.69 |

The gain plateaus beyond m = 4. Figure 2 (p.10) is cited as showing the spectrum of $E$ flattening after index 8, from 20 randomly chosen MHA and MLP matrices.

## 2, 3 and 4 bits

### Table 7 (p.9): W#asym-A16, LoRC with m = 8 and INT8 factors

| Bits | LoRC | Per-row: OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | BLM-176b | Block 256: OPT-6.7b | OPT-13b | OPT-30b | OPT-66b | BLM-176b |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W8A16 | - | 11.90 | 11.22 | 10.70 | 10.33 | 10.90 | 11.90 | 11.22 | 10.70 | 10.33 | 10.90 |
| W4A16 | no | 12.28 | 11.42 | 10.78 | 10.78 | 11.02 | 12.05 | 11.28 | 10.74 | 10.50 | 10.95 |
| W4A16 | yes | 12.10 | 11.36 | 10.76 | 10.34 | 10.98 | 11.99 | 11.29 | 10.70 | 10.29 | 10.93 |
| W3A16 | no | 14.18 | 12.43 | 11.28 | 17.77 | 49.46 | 12.79 | 11.63 | 10.9 | 11.34 | 11.13 |
| W3A16 | yes | 13.00 | 11.90 | 11.14 | 10.63 | 11.30 | 12.40 | 11.57 | 10.83 | 10.42 | 11.08 |
| W2A16 | no | 120.56 | 40.17 | 25.74 | 225.45 | Explode | 23.13 | 15.55 | 12.68 | 308.49 | 12.64 |
| W2A16 | yes | 24.17 | 18.53 | 14.39 | 13.01 | 14.15 | 16.27 | 14.30 | 12.37 | 11.54 | 12.21 |

How the three bit-widths differ:
- **4-bit:** LoRC moves results by a few hundredths of a PPL. With block 256 it reaches or beats FP16 on OPT-30b (10.70 vs 10.70) and OPT-66b (10.29 vs 10.33). On OPT-13b block 256 it is 0.01 worse than no LoRC (11.29 vs 11.28).
- **3-bit:** per-row quantization is unstable on the largest models (OPT-66b 17.77, BLOOM-176b 49.46). LoRC brings these to 10.63 and 11.30. With block 256 plus LoRC the gap to FP16 is 0.09 to 0.50 PPL.
- **2-bit:** per-row without LoRC is unusable (25.74 to 225.45, BLOOM "Explode"). LoRC plus block 256 gives 11.54 to 16.27, still 1.2 to 4.4 PPL above FP16. OPT-66b at block 256 without LoRC is 308.49, worse than the per-row 225.45.
- The benefit of LoRC grows as bits shrink (p.9), and the benefit of fine-grained blocks grows the same way.

### 3-bit detail from the appendix

- OPT per-row 3-bit (Table E.17, p.21, mean PPL): RTN is 523.09 to 5810.40 for 1.3b and above; GPTQ gives 14.18 (6.7b), 12.43 (13b), 11.28 (30b), 17.77 (66b); ZQ-Global* gives 25.83, 50.55, 15.71, 44.04 on the same models.
- ZQ-Global* beats GPTQ at 3 bits only on OPT-125m per-row (46.82 vs 647.22) and at small blocks on small models.
- OPT-66b: GPTQ is "Diverge" at block 32 for both 4-bit (Table E.15, p.19) and 3-bit (Table E.17, p.21), while ZQ-Global* gives 10.41 and 10.95.
- BLOOM per-row 3-bit (Table E.18, p.22): GPTQ gives 47687.32 on BLM-7.1b and "Diverge" on BLM-176b; ZQ-Global gives 271.31 and 49.46. At block 1024 GPTQ recovers to 16.58 and 11.15.
- BLOOM-176B bit sweep (Table E.19, p.22), wikitext/ptb/c4: per-row 3-bit 27.19/75.74/45.45, 4-bit 8.16/13.70/11.02, 5-bit 8.13/13.67/10.99, 8-bit 8.10/13.62/10.98; block 64 at 3-bit 8.26/13.93/11.11. The table does not name the method.

### LoRC with INT8 activations (Table E.23, p.24): ZQ-Global, best over learning rates

| Model | Precision | m = 0 | m = 8 | m = 16 |
|---|---|---|---|---|
| 125m | W4A8 | 30.40 | 30.24 | 30.20 |
| 125m | W3A8 | 40.93 | 36.65 | 36.55 |
| 125m | W2A8 | 583.72 | 144.85 | 135.25 |
| 350m | W4A8 | 24.34 | 24.24 | 24.21 |
| 350m | W3A8 | 28.45 | 28.22 | 28.02 |
| 350m | W2A8 | 97.4 | 95.79 | 106.51 |

The table does not state the model family (presumably OPT, since those are OPT sizes). Only two small models were tested, although footnote 5 (p.9) says the FP16 observations hold "similarly" for INT8 activations.

## Cross-layer / cross-block error and propagation

The paper has no explicit analysis of error propagation across layers. Relevant evidence is indirect:

- **Optimisation scope.** GPTQ and ZQ-Local optimise one linear layer; ZQ-Global optimises a whole transformer layer. The authors call it "unexpected" that ZQ-Global loses to GPTQ on larger models at W4A16, and suggest larger models are "more sensitive to weight updates" (p.6). No experiment tests this.
- **Scope helps with activation quantization.** At W4A8 per-row, ZQ-Global beats GPTQ on OPT-13b (13.07 vs 17.28) and OPT-30b (14.65 vs 20.71) (Table 3, p.6). The stated reason is only that GPTQ was designed for weight-only quantization.
- **Largest models reverse again.** ZQ-Local beats ZQ-Global on OPT-66b (16.32 vs 37.82) and BLOOM-176b (11.19 vs 11.49) at W4A8 (Table 3, p.6).
- **Activation error grows with size in OPT.** W16-A8asym goes 12.62, 15.36, 23.57, 561.35 from 6.7b to 66b (Table 2, p.4). The paper attributes this to hidden dimension, dynamic range and untrained LayerNorm, not to depth.
- **LoRC is weight-space only.** It minimises $\lVert W - \hat W \rVert$ per matrix with no activation statistics and no cross-layer term.

## Compute cost

- All three methods run on a single GPU, V100-32GB or A100-80GB (Appendix B, p.14).
- BLOOM-176B: every method costs less than one GPU-day on an A100-80G (p.14).
- No per-method timings, no cost for the SVD step, and no inference latency numbers. The authors state the fine-grained scheme has no real implementation (p.10).
- The study is described as "over 10,000 experiments" (p.10).

## Hidden assumptions and implementation tricks

- Asymmetric weight quantization everywhere after Section 3; the zero point is assumed fusable into the previous activation kernel (footnote 3, p.5).
- ZQ-Local* and ZQ-Global* are best-of-LR-sweep results per model (LR range 1e-3 to 5e-8, linear decay, Adam, batch size 1; Appendix B, p.14). They are selected on the same three evaluation sets, so they are optimistic.
- For fine-grained runs, ZQ hyperparameters are the top three from Section 4, and only the top one for BLOOM-176B (p.7).
- Block-k size overhead: extra scales and zero points per k elements are not counted in the LoRC overhead formula. Figure 1 plots total bits, but the accounting is not spelled out in the text.
- "PTQ" in Figure 1 means the best of GPTQ/ZeroQuant with fine-grained quantization.
- Table 7 is described as using GPTQ (p.9), but several "no LoRC" cells match ZQ-Global* values in the appendix: OPT-66b block 256 3-bit 11.34 (Table E.17: ZQ-Global* 11.34, GPTQ 12.50) and BLOOM-176b per-row 3-bit 49.46 (Table E.18: ZQ-Global 49.46, GPTQ Diverge). The no-LoRC baseline is therefore a best-of-methods number in at least those cells.

## Findings buried in footnotes and appendices

- OPT LayerNorm is "not well trained" except OPT-350M: weights all 1 and biases all 0. Offered as a reason for OPT's poor INT8-activation and OPT-66B behaviour, alongside GPTQ's dead-neuron observation (footnote 1, p.4).
- SmoothQuant was tested and was not better than the others for INT4 weights (footnote 2, p.5). No numbers.
- QAT reverses the rank conclusion: with GPT2-125M/350M fine-tuned on WikiText (Adam, LR 1e-4, dropout 0.05), larger LoRC dimension gives better W4A8 PPL when $\hat U, \hat V$ are trained (Appendix D, p.15; Figure D.1, p.16; footnote 6, p.10). Numbers are only in the figure legend, which I did not read.
- Quantized models overfit quickly in that QAT setup, and dropout 0.1 does not help much (p.15).
- RTN with fine-grained blocks can be catastrophic on BLOOM: BLM-7.1b W4 RTN is 990.77 at block 1024, 185.52 at 512, 163.78 at 256 and 32.62 at 128, against 15.90 per-row (Tables E.16, p.20 and 3, p.6). BLM-176b RTN is 85.70 at block 1024. GPTQ on the same grids is fine (15.24, 10.96).
- BLM-1.1b is an outlier: GPTQ W4 per-row gives 24.34/68.10/26.58, worse than RTN on wikitext and c4, while ZQ gives about 19.2/52/21.6 (Table E.6, p.17).

## Contradictions with other work stated in the paper

- ZeroQuant's original hyperparameters are "sub-optimal"; a linear-decay LR schedule and retuned LR are needed (p.5-6, p.14).
- SmoothQuant "can only work for W8A8" because INT4 weights alone already cost more than 0.1 PPL (p.3).
- LLM.int8() inference is "generally even slower than FP16" due to mixed precision within a tensor (p.3).
- Dettmers and Zettlemoyer's k-bit scaling laws use RTN only; PTQ optimisation changes the size/quality frontier (p.3, Figure 1).
- GPTQ's 3-bit packing is called sub-optimal for dequantization (p.10).
- Abstract claim: no existing method reaches original quality at INT4 weights or W4A8. The one exception is GPTQ on OPT-30B weight-only (Finding 2, p.6).

## Internal inconsistencies I noticed

- Table 7 per-row W4A16 without LoRC lists OPT-66b as 10.78; Tables 3 and 4 give 10.52 for the same setting.
- Table 4 BLM-1.7b block 1024 is 31.03 against 21.03-21.29 in Table E.16 (see above).
- Table E.15 (p.19), OPT-1.3b block 1024 ZQ-Global*: triple 12.93/15.90/13.64 with mean 16.18. The triple averages to 14.16, so one of them is wrong.
- Section 4.1 text (p.8) swaps the case labels: it calls fine-grained activation "Case-1" and per-row activation "Case-2", opposite to Table 5.
- Table E.21 is captioned "full results of Table 6" but holds the BLOOM half of Table 5. Tables E.3 to E.14 captions say "wikitext/opt/c4" where PTB is meant.
- Table E.19 per-row 4-bit (8.16/13.70/11.02) equals the block-1024 GPTQ row of Table E.16, not the per-row GPTQ row of Table E.6 (8.22/13.78/11.07).
- Table 9 baselines (12.06, 10.73) are 0.01 off the block-256 values in Table 4 (12.05, 10.74); the grid used for Table 9 is not stated.

## Limitations and open questions

Stated by the authors (p.10): only WikiText, PTB and C4 perplexity; only OPT and BLOOM; no real implementation of fine-grained quantization; odd bit-widths are hard to implement (they suggest INT4 plus INT1 matrices for 5 bits); combining PTQ with pruning is future work.

My own open questions:
- LoRC ignores the calibration Hessian. An activation-weighted low-rank fit, $\min \lVert (E - \hat E) X \rVert$, is the obvious comparison and is not run.
- The spectrum of $E$ is said to be flat after index 8, which implies quantization error is nearly full-rank. Why rank 8 then recovers so much at 2 bits is not explained.
- No downstream task accuracy, and no model outside OPT/BLOOM (no LLaMA-family results).
- No calibration-size or calibration-domain study, and the W4A8 seed variance on OPT-30b (std 1.277) is left unexamined.
- The effective bits per weight after adding block-k metadata and LoRC factors are never tabulated; Figure 1 is the only size accounting.
