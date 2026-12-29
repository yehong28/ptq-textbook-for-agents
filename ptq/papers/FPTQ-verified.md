# FPTQ: Fine-grained Post-Training Quantization for Large Language Models

- **Source file:** `ptq/inbox/pdf/FPTQ-verified.pdf`, read through the page-marked text `ptq/inbox/text/FPTQ-verified.txt`
- **Title on page 1:** "FPTQ: Fine-grained Post-Training Quantization for Large Language Models". Matches the filename.
- **Authors (p.1):** Qingyuan Li (†), Yifan Zhang (†, *), Liang Li, Peng Yao, Bo Zhang, Xiangxiang Chu, Yerui Sun, Li Du, Yuchen Xie. († equal contribution; * work done as an intern at Meituan.)
- **Affiliations (p.1):** 1 Meituan; 2 Nanjing University.
- **Venue/date/arXiv id as printed:** arXiv:2308.15987v1 [cs.CL], 30 Aug 2023. No conference venue is printed.

## Read coverage

- 17 PDF pages according to the page markers in the text file. All 17 read: main text pp.1-9, references pp.10-12, appendix A.1-A.3 pp.13-17.
- I read the extracted text only, not the rendered PDF. Figures 1, 3, 5-10 are plots; only their axis labels and captions survive extraction, so nothing quantitative is taken from them beyond what the prose says. Figure 2 and Figure 4 are diagrams, known only from captions and labels.
- Tables 3-7 extracted cleanly enough to read row by row. Oddities in them are listed under "Internal inconsistencies".

## Core problem

Two deployment recipes dominate LLM quantization: W8A8 (SmoothQuant) and W4A16 (GPTQ, AWQ). The paper argues (Sec. 3.1, p.3-4; Figure 2; Table 1 p.3) that inference has two stages: context decoding (prompt processing, compute-bound) and self-decoding (token-by-token generation, memory-bound). W8A8 speeds up only the first, W4A16 only the second. W4A8 would speed up both, but naive W4A8 PTQ degrades badly. FPTQ is a W4A8 PTQ recipe with no fine-tuning.

Stated reason naive W4A8 fails (Sec. 3.2, p.4; Figure 3): input activation ranges differ by layer type from tens to thousands (o_proj compact, down_proj very wide on LLaMA-7B). Per-tensor static quantization gives large error on the wide ones; per-token dynamic everywhere loses hardware acceleration.

## Mathematics

**Quantizer (App. A.1, p.13, Eq. 3-4).** Symmetric uniform, $b$ bits:

$$\text{scale} = \frac{\max(|x|)}{2^{b-1}-1}, \qquad x' = \left\lfloor \frac{x}{\text{scale}} \right\rceil$$

**Effective bits under outliers (Sec. 3.3.1, p.4, attributed to SmoothQuant).** With per-tensor 8-bit quantization, channel $i$ with maximum amplitude $m_i$ in a tensor with global maximum $m$ gets only $2^8 \cdot m_i/m$ effective levels. Outliers stay in fixed channels, so per-channel scaling of activations is possible.

**Prior scales the paper contrasts with (p.4-5).** SmoothQuant as the paper writes it: $s_i = \max(|x_i|)/\max(|w_i|)$. AWQ: grid-searched exponents $\alpha,\beta$ on activation and weight. The paper's claim: weights are unnecessary for the activation smoothing scale.

**Logarithmic Activation Equalization, LAE (Eq. 1, p.5).**

$$s_i = \frac{\max(|x_i|)}{\log_2\!\big(2+\max(|x_i|)\big)}, \qquad x_i \leftarrow x_i / s_i$$

**Equivalent transform (Eq. 2, p.5).**

$$W' = \mathrm{diag}(s)\,W, \qquad X' = X\,\mathrm{diag}(s)^{-1}, \qquad X'W' = XW$$

Derivation of what Eq. 1 does (my working, follows directly from Eq. 1): let $m_i=\max(|x_i|)$. After scaling, the channel maximum is

$$\max(|x_i'|) = \frac{m_i}{s_i} = \log_2(2+m_i).$$

So every channel's range is replaced by its log. Examples: $m_i=15 \to 4.09$; $m_i=150 \to 7.25$; $m_i=1000 \to 9.97$. A 67x spread in channel maxima (15 to 1000) becomes about 2.4x. The "+2" gives $\log_2(2+m_i)\ge 1$, so a near-zero channel is never scaled up beyond range 1 (the paper says the shift is "to have a minimum of scale 1", p.5). The per-tensor effective-level count for channel $i$ changes from $2^8 m_i/m$ to $2^8 \log_2(2+m_i)/\log_2(2+m)$. The cost moves to the weights: column/row $i$ of $W$ is multiplied by $s_i = m_i/\log_2(2+m_i)$, which grows almost linearly in $m_i$, so weight ranges become more uneven across input channels. The paper does not analyse this; it is presumably why group-wise weight scales are used.

**Generalized LAE (App. A.2, p.13, Eq. 5).** Printed as

$$\text{scale} = \big(\log_2(2+\text{scale})\big)^{\alpha}$$

with $\alpha=1$ "for the majority of LLMs". The equation is ambiguous as printed (same symbol on both sides). The natural reading is that the denominator of Eq. 1 is raised to $\alpha$; that is my interpretation, not the paper's wording. Which models use $\alpha\ne1$ is not stated.

**Folding.** $s$ is fused into the preceding LayerNorm for QKV and for FC1 (Up/Gate in LLaMA) (p.5, p.6). One LayerNorm feeds Q, K and V, so they must share one $s$ (implied by the folding; not spelled out).

## Algorithm (Algorithm 1, p.5; thresholds from Sec. 4.2 "Implementation", p.7)

```
input: pretrained LLM; calibration set (512 random samples from Pile)
v0 = 15, v1 = 150                      # "typically", p.7
run calibration, record input activation range v for each linear op
for each layer l:
    if v <= v0:                        # e.g. "Dense" (attention output proj)
        act policy = static per-tensor
    elif v0 < v < v1:                  # QKV, FC1 (Up/Gate)
        s_i = max|x_i| / log2(2 + max|x_i|)        # Eq. 1
        fold diag(s)^-1 into preceding LayerNorm; W <- diag(s) W   # Eq. 2
        act policy = static per-tensor
    else:                              # v >= v1: FC2 (down_proj)
        act policy = dynamic per-token
    weight policy = fine-grained (group-wise scales within each channel), 4-bit
quantize weights and activations with the chosen policies; KV cache is quantized
```

Table 2 (p.5) gives the same mapping with "Hardware Efficiency": High / High / Medium.

## Empirical numbers

**Table 3 (p.6), LAMBADA accuracy, FP16 / SmoothQuant W8A8 / FPTQ W4A8:**

| Model | FP16 | SQ W8A8 | FPTQ W4A8 |
|---|---|---|---|
| BLOOM-7B1 | 57.9080 | 59.6352 | 58.2185 |
| LLaMA-7B | 73.7435 | 73.7823 | 73.8017 |
| LLaMA-13B | 76.1886 | 76.3633 | 75.7423 |
| LLaMA-65B | 79.1966 | 78.6920 | 79.1384 |
| LLaMA-2-7B | 73.7046 | 74.1510 | 72.4820 |
| LLaMA-2-13B | 76.6350 | 75.5288 | 75.3154 |
| LLaMA-2-70B | 79.5653 | 78.7891 | 78.7114 |

Largest FPTQ drop vs FP16: LLaMA-2-13B, 1.32 points; LLaMA-2-7B, 1.22 points.

**Table 4 (p.7), MMLU average / Common Sense QA average (WG, PIQA, HS, ARCe):**

| Model | FP16 | SQ W8A8 | GPTQ W4A16 | FPTQ W4A8 |
|---|---|---|---|---|
| BLOOM-7B1 | 25.90 / 62.96 | 26.03 / 62.14 | 26.08 / 62.16 | 25.74 / 62.33 |
| LLaMA-7B | 35.20 / 74.48 | 35.14 / 74.12 | 33.40 / 72.02 | 32.02 / 73.42 |
| LLaMA-13B | 47.10 / 76.66 | 46.64 / 76.00 | 47.96 / 76.59 | 43.46 / 75.41 |
| LLaMA-65B | 63.50 / 80.90 | 62.56 / 78.92 | 62.60 / 80.80 | 61.52 / 79.78 |
| LLaMA-2-7B | 46.00 / 74.68 | 45.06 / 74.58 | 45.13 / 73.45 | 44.02 / 73.77 |
| LLaMA-2-13B | 55.70 / 77.39 | 54.69 / 77.05 | 54.56 / 76.98 | 53.92 / 75.95 |
| LLaMA-2-70B | 69.10 / 81.38 | 67.40 / 80.96 | 68.04 / 81.31 | 66.81 / 80.47 |

MMLU drops for FPTQ vs FP16: LLaMA-7B 3.18, LLaMA-13B 3.64, LLaMA-2-70B 2.29, LLaMA-65B 1.98, LLaMA-2-7B 1.98, LLaMA-2-13B 1.78. The paper's text (p.7) says the gap is "within 1% for most models compared to SmoothQuant" and calls LLaMA-7B and 13B outliers, attributing this to MMLU's multiple-choice format when the model is weak. FPTQ is below GPTQ W4A16 on MMLU for every LLaMA model in this table.

**Table 5 (p.8), vs LLM-QAT W4A8, Common Sense QA average:** LLaMA-7B: LLM-QAT 71.90, FPTQ 73.38. LLaMA-13B: LLM-QAT 75.05, FPTQ 76.81. See inconsistencies below before citing.

**Table 7 (p.9), GPTQ applied on top (FPTQ_GPTQ), MMLU avg / CSQA avg:**

| Model | FPTQ W4A8 | FPTQ+GPTQ W4A8 |
|---|---|---|
| LLaMA-7B | 32.02 / 73.42 | 30.03 / 71.70 |
| LLaMA-2-7B | 44.02 / 73.77 | 43.13 / 73.44 |
| BLOOM-7B1 | 25.74 / 62.14 | 26.47 / 61.97 |

Adding GPTQ hurts in five of six cells (p.8-9). Largest: LLaMA-7B ARCe 70.79 to 66.96.

No perplexity (WikiText2/C4) numbers anywhere in the paper.

## Calibration setup and calibration sensitivity

- Dataset: Pile, 512 randomly sampled samples (Sec. 4.1, p.6). Sequence length: not stated. Seed and variance: not stated.
- **Table 6 (p.8), Pile vs random-token calibration**, MMLU avg / CSQA avg:

| Model | BW | Pile | Random |
|---|---|---|---|
| LLaMA-7B | W8A8 | 35.14 / 74.12 | 34.07 / 74.20 |
| LLaMA-7B | W4A8 | 32.02 / 73.42 | 33.64 / 73.28 |
| LLaMA-2-7B | W8A8 | 45.06 / 74.58 | 45.24 / 74.32 |
| LLaMA-2-7B | W4A8 | 44.02 / 73.77 | 43.56 / 73.63 |
| BLOOM-7B1 | W8A8 | 26.03 / 62.96 | 26.29 / 62.67 |
| BLOOM-7B1 | W4A8 | 25.74 / 62.14 | 25.99 / 61.85 |

- The paper's reading (p.8): random tokens "often resulted in superior results in most cases", so the method works data-free. From the averages above: random wins 4 of 6 on MMLU and 1 of 6 on CSQA. The largest swing is LLaMA-7B W4A8 MMLU, +1.62 for random (Social 32.76 to 36.37). That is half the size of the quantization drop itself (3.18), with no repeat runs, so it reads as calibration noise of that order rather than a robust win.
- Not tested: number of samples, sequence length, other datasets, seeds.
- The W8A8 Pile rows for LLaMA-7B and LLaMA-2-7B are identical to the SmoothQuant W8A8 rows of Table 4. Whether "W8A8" in Table 6 is SmoothQuant or FPTQ at 8-bit weights is not stated.

## 2, 3 and 4 bits

No 2-bit or 3-bit weight results. Weight widths covered: 4 (FPTQ, GPTQ baseline) and 8 (SmoothQuant; Table 6 W8A8 rows). Activation width is 8 everywhere for quantized activations; no A4 or A6. The only bit-width comparison is W8A8 vs W4A8: LLaMA-7B MMLU 35.14 to 32.02, LLaMA-2-7B 45.06 to 44.02, BLOOM-7B1 26.03 to 25.74 (Table 6, Pile rows).

## Cross-layer / cross-block error

Nothing explicit. The method is purely local: per-operation range statistics, no reconstruction objective, no block-wise or end-to-end error minimisation, no error-propagation analysis. Two indirect points:
- The GPTQ ablation (Table 7, p.9) is the only interaction evidence: Hessian-based layer-wise weight compensation after LAE makes results worse in most cells. The paper offers no explanation. It is not stated whether GPTQ's calibration inputs came from the quantized-activation or the full-precision path.
- Layer-depth plots (Figure 3 p.4; Figures 5-10 pp.14-17) show range vs layer index for q_proj, o_proj, up_proj, down_proj. down_proj reaches 10^3 (10^4 axis on LLaMA-2-70B, Figure 7 p.15). The prose claim is that the same per-operation pattern holds across all LLaMA sizes (App. A.3, p.13). Which layers carry the peaks cannot be read from the extracted text.

## Compute cost

No quantization wall-clock time, GPU, or memory is reported. The only cost claim is that it "incurs a negligible cost" compared to QAT (p.6). No inference latency or throughput is measured: Figure 2(b) is a schematic and Table 1 is yes/no. Sec. 6 (p.9) says W4A16 runs through an FP16-INT4 GEMM kernel that converts INT4 to FP16 and can be slower than plain FP16 for long inputs and large batches, and proposes that one "can design" an INT8-INT4 kernel. That kernel is not shown to exist in this paper.

## Hidden assumptions and implementation tricks

- Thresholds $v_0=15$, $v_1=150$ are hand-set ("typically", p.7); no sensitivity study.
- The policy is assigned per operation type in practice (Table 2, Figure 4c/d), not really per layer: Dense/o_proj static per-tensor; QKV and Up/Gate LAE plus static per-tensor; Down/FC2 dynamic per-token.
- The widest-range layer (down_proj) is not solved statically; it falls back to per-token dynamic quantization, which the paper itself rates "Medium" hardware efficiency. This is the same kind of fine-grained activation scheme the paper criticises in ZeroQuant-V2 as "not feasible in practice" (p.4).
- Group-wise weight quantization: group size is never stated. The paper argues it costs the same engineering effort as per-channel (p.6). The effective bits per weight including scale storage are not reported.
- Symmetric quantization (App. A.1). No mention of clipping search, bias correction, or weight rounding beyond round-to-nearest.
- KV cache is quantized (p.6); bit width and scheme not stated.
- LAE scale uses the calibration maximum only, so it is sensitive to a single extreme calibration token.
- Q, K, V share one scale through the shared LayerNorm.

## Appendix-only findings

- A.2 (p.13): the exponent $\alpha$ hyper-parameter. The main text presents LAE as free of grid search; the appendix adds a tunable knob with unspecified per-model values.
- A.1 (p.13): definitions of per-token (one scale per token over all channels) and group-wise (each channel split into groups, each with its own scale).
- A.3 (pp.13-17): activation plots for LLaMA-2-7B/13B/70B and LLaMA-7B/13B/65B. No BLOOM plots, although BLOOM-7B1 is used for Figure 1.

## Contradictions with other work stated by the paper

- Against SmoothQuant and AWQ: weights are unnecessary in the activation smoothing scale (p.5; Sec. 6 p.9 says this "echoes" AWQ's finding that weight contribution is marginal).
- Against SmoothQuant: it is "merely a W8A8 solution" and performs poorly at W4A8 (p.3). No SmoothQuant W4A8 number is given to support this.
- Against GPTQ: said to be orthogonal, but combining it lowers accuracy (Table 7).
- Against RPTQ and ZeroQuant-V2: reordering, asymmetric and group-wise activation quantization complicate engineering (p.3).
- Against ZeroQuant-FP: depends on FP8 hardware such as H100 (p.4).
- Against LLM-QAT: PTQ beats QAT at W4A8 on Common Sense QA (Table 5).

## Internal inconsistencies (check the PDF before citing these cells)

- BLOOM-7B1 CSQA: Table 4 (p.7) FPTQ W4A8 = 63.22/72.80/55.98/57.32, avg 62.33. Tables 6 and 7 (pp.8-9) give FPTQ W4A8 Pile = 61.96/72.52/56.66/57.41, avg 62.14, which is exactly the SmoothQuant W8A8 row of Table 4. Table 6's BLOOM W8A8 Pile CSQA row equals the FP16 row of Table 4.
- Table 5 (p.8): LLaMA-7B FP16 HS printed as 44.40 while the average 74.51 implies about 76.21 (Table 7 prints 76.21; Table 4 prints 76.10 and avg 74.48). The LLaMA-13B "Original" row (72.22/80.52/79.38/77.44/77.39) equals the LLaMA-2-13B FP16 row of Table 4, not LLaMA-13B (72.77/80.09/79.07/74.71/76.66). FPTQ rows in Table 5 differ from Table 4 for the same models (LLaMA-7B 73.38 vs 73.42; LLaMA-13B 76.81 vs 75.41). The caption says "on LLaMA-7B" but two models are shown. The LLaMA-13B comparison with LLM-QAT is therefore unreliable.
- Table 4 LLaMA-2-7B SmoothQuant CSQA row: 69.06/77.97/75.91/75.98 with avg 74.58; the four values average 74.73, and 75.98 and 74.58 are the FP16 row's HS and ARCe. Looks like a column shift in the source.
- Table 4 LLaMA-2-7B GPTQ HS printed "0.75.96"; LLaMA-65B SmoothQuant ARCe printed "77.4".
- Reference list duplicates LLM-QAT (2023a, 2023b). PIQA is cited to Tata & Patel 2003, a protein-query paper; ARCe has no citation.
- Sec. 3.3.2 (p.6) calls GPT-3 a "smaller" LLM handled by ZeroQuant.

## Limitations and open questions

- No perplexity, no generation quality, no latency. The speed argument for W4A8 is entirely schematic.
- MMLU loss at W4A8 is 2-3.6 points on four of six LLaMA models and FPTQ trails GPTQ W4A16 there; the abstract's "maintaining the accuracy of the original model" is stronger than Table 4 supports.
- No ablation isolating LAE from fine-grained weights from per-token down_proj. No LAE vs SmoothQuant-scale comparison at W4A8.
- Why does GPTQ hurt after LAE? Possibly because LAE inflates weight columns by $s_i$; untested.
- No results below 4-bit weights or below 8-bit activations.
- Calibration: one size, one real dataset, no seeds; random tokens swing MMLU by up to 1.6 points.
- $v_0$, $v_1$, $\alpha$, group size are all untuned or unreported.
- Code release is not mentioned.
