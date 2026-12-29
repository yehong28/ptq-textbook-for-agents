# AQLM — Extreme Compression of Large Language Models via Additive Quantization

## Bibliographic data (as printed in the PDF)

- **Title (p.1):** "Extreme Compression of Large Language Models via Additive Quantization". Running header on pp.2-20: "Extreme LLM Compression via Additive Quantization". Matches the filename `AQLM.pdf`.
- **Authors (p.1):** Vage Egiazarian*, Andrei Panferov*, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh (* equal contribution).
- **Affiliations (p.1 footnote):** 1 HSE University, 2 Yandex Research, 3 Skoltech, 4 IST Austria, 5 NeuralMagic. Correspondence: dan.alistarh@ist.ac.at.
- **arXiv id / date (p.1 margin):** arXiv:2401.06118v4 [cs.LG], 11 Sep 2024.
- **Venue:** not printed in the extracted text. The paper has an "Impact Statement" section (p.10) and a "camera_ready" code branch (p.13). [FROM MEMORY] ICML 2024.
- **Code:** https://github.com/Vahe1994/AQLM (p.2 fn 2); branch `AQLM_camera_ready` (App. B, p.13).

## Read coverage

- Source: `ptq/inbox/pdf/AQLM.pdf`, 20 pages. No page-marked text existed in `inbox/text/`, so text was extracted with pypdf into the session scratchpad.
- Read in full: pp.1-20. Main text pp.1-9, acknowledgements/impact/references pp.10-12, Appendices A-L pp.13-20 (all read).
- Extraction caveat: pypdf printed "Exceeded 5000 form XObject invocations while extracting text; further form content is skipped." All numbered tables (1-16) and all body text came through and are internally plausible, but figure content (Figs. 1-7) is only available as axis ticks/legend labels; no figure data points were readable. Figure values are therefore not quoted below.
- Equations were extracted as broken lines; the LaTeX below is my reconstruction from those lines plus the surrounding prose.

## Core problem

Data-aware PTQ at 2-3 bits/weight. Paper's framing (p.1): existing 2-bit methods are not Pareto-optimal, i.e. a smaller model at 3-4 bits beats a larger one at 2 bits for the same bytes. The proposal replaces "direct" scalar/grid quantization with a learned multi-codebook vector quantizer (Additive Quantization from ANN search), made input-aware through the layer Hessian proxy $XX^\top$, followed by block-level fine-tuning of the continuous parameters. Format is homogeneous (no sparse outlier matrix as in SpQR/SqueezeLLM) (p.2).

## Mathematics

### Representation (Sec. 3.1, p.4, Eq. 1-3)

Layer objective, $W\in\mathbb{R}^{d_{out}\times d_{in}}$, calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$:

$$\arg\min_{\hat W}\ \lVert WX-\hat WX\rVert_2^2 \tag{1}$$

Rows are cut into groups of $g$ consecutive weights; each group is a sum of $M$ codewords, one from each codebook $C_m\in\mathbb{R}^{g\times 2^B}$, selected by one-hot $b_{i,j,m}\in\mathbb{R}^{2^B}$:

$$\hat W_i=\sum_{m=1}^{M}C_m b_{i,1,m}\ \oplus\ \dots\ \oplus\ \sum_{m=1}^{M}C_m b_{i,d_{in}/g,m} \tag{2}$$

$$\arg\min_{C,b}\ \Big\lVert WX-\Big(\mathrm{Concat}_{i,j}\sum_{m=1}^{M}C_m b_{i,j,m}\Big)X\Big\rVert_2^2 \tag{3}$$

Cost: $M\cdot B$ bits per group of $g$ weights plus codebooks in FP16. A per-output-unit scale $s\in\mathbb{R}^{d_{out}}$, initialised $s_i=\lVert W_i\rVert_2$, multiplies each row (Sec. 3.3 p.5; Fig. 3 p.6). Codebooks are per layer (one set per weight matrix), not shared across layers.

### Code update as MAP-MRF (Sec. 3.2, pp.4-5, Eq. 4-7)

Special case $d_{out}=1$, $g=d_{in}$. Expand the square:

$$\Big\lVert WX-\sum_m C_m b_m X\Big\rVert_2^2=\lVert WX\rVert_2^2-2\Big\langle WX,\sum_m C_m b_m X\Big\rangle_F+\Big\lVert\sum_m C_m b_m X\Big\rVert_2^2 \tag{4}$$

$$\Big\lVert\sum_m C_m b_m X\Big\rVert_2^2=\sum_{i=1}^{M}\sum_{j=1}^{M}\langle C_i b_i X,\ C_j b_j X\rangle_F \tag{5}$$

Remove dependence on $n$ by moving $X$ across the inner product (trace cyclicity):

$$\langle C_i b_i X,\ C_j b_j X\rangle_F=\langle C_i b_i XX^\top,\ C_j b_j\rangle_F,\qquad \langle A,B\rangle_{XX^\top}\overset{\mathrm{def}}{=}\langle AXX^\top,B\rangle_F \tag{6}$$

$$\Big\lVert WX-\sum_m C_m b_m X\Big\rVert_2^2=\lVert WX\rVert_2^2-2\sum_{m}\langle W,C_m b_m\rangle_{XX^\top}+\sum_{i}\sum_{j}\langle C_i b_i,C_j b_j\rangle_{XX^\top} \tag{7}$$

First term is constant in $b$. So the problem is MAP inference in a fully connected discrete MRF with unary potentials $\langle W,C_m b_m\rangle_{XX^\top}$ and pairwise potentials $\langle C_i b_i,C_j b_j\rangle_{XX^\top}$.

Generalisation (p.5): the objective is additive over output units, so (7) is applied per row and summed (rows are independent, beam search runs over all $d_{out}$ rows in parallel). For $g\neq d_{in}$, each group is treated as its own codebook, zero-padded outside the active group, i.e. the MRF for one row has $M\cdot d_{in}/g$ variables, and groups within a row are coupled through the off-diagonal blocks of $XX^\top$. This is the key difference from classic AQ: there the metric is identity and groups decouple.

Solver: beam search adapted from Babenko & Lempitsky (2014). Keeps $k$ best code configurations starting from the previous solution; each step replaces one code by trying all $2^B k$ alternatives, keeps the best $k$ by (7). Loss is updated incrementally (only terms touching the changed code). Authors state beam search is not necessarily the best solver; they chose it over randomized ICM for ease of implementation in PyTorch/JAX (p.5).

### Codebook update (Sec. 3.3, p.5, Eq. 8)

With $b$ fixed this is linear least squares in $C$, but $XX^\top$ couples coordinates, so the closed form of classic AQ no longer separates per dimension. They do not solve it exactly; they run full-batch Adam on

$$\lVert WX-\hat WX\rVert_2^2=\big\langle (W-\hat W)XX^\top,\ (W-\hat W)\big\rangle_F \tag{8}$$

100 Adam steps, lr $10^{-4}$ per update phase; scales $s$ are trained by the same optimizer. Claimed insensitive to step count and lr (p.5).

### Block fine-tuning (Sec. 3.4, pp.5-6)

After all linear layers of a block are quantized, minimise $\lVert \mathrm{block}(X_{block})-Y_{block}\rVert_2^2$ with Adam over codebooks $C_m$, scales $s$ and non-quantized parameters (RMSNorm scales, biases); codes $b$ are frozen. $Y_{block}$ is the output of the *unquantized* block on $X_{block}$ recorded before quantization. Same calibration data as the layer step.

### End-to-end fine-tuning (Sec. 4.2 p.8, App. A p.13, Eq. 9)

Adopted from QuIP# (described as subsequent work that improved on AQLM's block-wise protocol):

$$L=\frac1N\sum_{i=0}^{N-1}D_{KL}\big(p_s(x_i),\,p_t(x_i)\big) \tag{9}$$

Trainable: codebooks, scales, non-quantized params. Codes stay discrete/frozen. Models with this step are marked ⋆.

### Size accounting (App. H, p.18, Eq. 10)

$$\bar b=\frac{16\,g\,M\,2^B+d_{out}(d_{in}/g)\,B\,M+16\,d_{out}}{d_{out}d_{in}} \tag{10}$$

Worked example in the PDF: LLaMA-2 70B `mlp.gate_proj`, $d_{in}=8192$, $d_{out}=28672$, $g=8$, two 8-bit codebooks gives 2.002 bits. (I re-derived this: codes 2.000, codebooks 65,536 bits, scales 458,752 bits over 234,881,024 weights = +0.0022. Consistent.) Reported average bits count quantized weights only; FP parameters are excluded (p.7).

## Algorithm (Alg. 1, p.6)

```
X_block = model.input_embeddings(data)
for i in 1..num_layers:
    block   = model.get_block(i)
    Y_block = block(X_block)                 # FP target from current inputs
    for layer in linear_layers(block):
        W = layer.weight
        X = layer_inputs(layer, X_block)
        C, b, s = initialize(W)              # residual k-means, data-free
        while loss improves by >= tau:
            C, s = train_Cs_adam(XX^T, W, C, b, s)   # Eq. 8, 100 Adam steps
            b    = beam_search(XX^T, W, C, b, s)     # Eq. 7
        layer.weight = AQLMFormat(C, b, s)
    theta = trainable_parameters(block)      # C, s, RMSNorm, biases; b frozen
    while loss improves by >= tau:
        L = || block(X_block) - Y_block ||^2
        theta = adam(theta, dL/dtheta)
    X_block = block(X_block)                 # propagate through the QUANTIZED block
```

Initialisation (p.4, App. E p.14): residual K-means on weight groups (K-means, subtract nearest centroid, K-means on residual, M times). Note this init is unweighted (no $XX^\top$).

## Configurations (App. C, p.14)

| target | codebooks M x bits B | group g |
|---|---|---|
| 2 bit | 1 x 15 or 1 x 16 | 8 |
| 3 bit | 2 x 12 | 8 |
| 4 bit | 2 x 15 or 2 x 16 | 8 |

Hardware-friendly variants: 2x8 g8, 4x8 g16, 8x8 g32, 15x8 g64 (Table 9, p.16). Sec. 4.4 (p.9): the 16-bit-codebook models are 2.07 bits (70B), 2.19 (13B), 2.29 (7B); the non-integer averages come from codebook overhead being a larger fraction of smaller models.

Optimiser: Adam, lr $10^{-4}$, $\beta_1=0.90$, $\beta_2=0.95$ for both codebook update and block fine-tune; early stopping threshold between $10^{-2}$ and $10^{-3}$ (p.14).

## Calibration setup

- Dataset: slice of RedPajama-v1 for all methods and all model families (p.7; App. C p.13).
- Sequence length: model training context, 4096 for LLaMA 2, 8192 for Mistral/Mixtral (p.13).
- Size: 8M tokens for SpQR, GPTQ, AQLM on LLaMA 2 (p.13). QuIP used 4M tokens because of OOM; elsewhere stated as 1024 samples x 4096 context (p.14), which is the same quantity. QuIP# numbers come from the authors' released checkpoints; "to the best of our knowledge" 6k samples at 4096/8192 (p.13). Mixtral: both AQLM and QuIP# on 8M tokens, context 8192 (p.13).
- End-to-end FT: 4-16M tokens; 1-4k sequences of length 4k for LLaMA 2, 512 sequences of length 8k for Mixtral; same RedPajama data as calibration; Adam, constant lr $10^{-5}$, no weight decay, batch 8-16 sequences, one epoch (App. A, p.13).
- Evaluation: WikiText-2 and C4 validation perplexity, five zero-shot tasks via LM Eval Harness, following the GPTQ setup (p.6).

### Calibration sensitivity evidence

Table 8 (p.16): LLaMA-2 7B at 2.3 bits, WikiText-2 PPL, mean over 3 runs, SD = adjusted standard deviation.

| # sequences | PPL | SD |
|---|---|---|
| 128 | 6.994 | 0.127 |
| 256 | 6.584 | 0.031 |
| 512 | 6.455 | 0.005 |
| 1024 | 6.353 | 0.008 |
| 2048 | 6.297 | 0.018 |
| 4096 | 6.267 | 0.005 |

- Monotone improvement with diminishing returns; authors say larger sets might still help (App. E, p.15).
- 128 to 4096 sequences is a 0.727 PPL gap at 2.3 bits; the 128-sample run-to-run SD (0.127) is about 25x the 4096-sample SD. So at the standard GPTQ budget of 128 sequences the method is both worse and noisier.
- Stated motivation for large calibration sets: avoiding overfitting when fine-tuning whole blocks (p.15).
- Sec. 4.3 (p.8): the trend holds "for both initial AQLM calibration and fine-tuning"; AQLM "benefits more from larger calibration sets (similarly to QuIP#), as opposed to direct methods like GPTQ which saturate accuracy at around 256 input sequences". No table is given for the GPTQ saturation claim.
- App. C (p.13): "after 2M tokens improvement of methods results is fairly small", used to justify comparing QuIP at 4M against others at 8M.
- Not tested: calibration dataset identity (only RedPajama), sequence length at fixed token count, calibration/eval domain mismatch, sensitivity at 3 or 4 bits. Table 8 is a single model at a single bit-width.

## Results by bit-width

All numbers are Wiki2 PPL / C4 PPL / average zero-shot accuracy unless noted. FP16 baselines: 7B 5.12 / 6.63 / 62.35; 13B 4.57 / 6.05 / 65.38; 70B 3.12 / 4.97 / 70.17.

### 2 bits (Table 1, p.7; block-wise FT only)

| model | method | bits | Wiki2 | C4 | avg acc |
|---|---|---|---|---|---|
| 7B | AQLM | 2.02 | 6.59 | 8.54 | 57.28 |
| 7B | QuIP# | 2.02 | 8.22 | 11.01 | 52.23 |
| 7B | AQLM | 2.29 | 6.29 | 8.11 | 58.57 |
| 13B | AQLM | 1.97 | 5.60 | 7.49 | 61.32 |
| 13B | QuIP | 2.00 | 13.48 | 16.16 | 43.86 |
| 13B | QuIP# | 2.01 | 6.06 | 8.07 | 57.55 |
| 13B | AQLM | 2.19 | 5.37 | 7.16 | 61.80 |
| 13B | AQLM | 2.53 | 5.13 | 6.82 | 62.48 |
| 13B | AQLM | 2.76 | 4.94 | 6.54 | 64.15 |
| 70B | AQLM | 2.07 | 3.94 | 5.72 | 68.75 |
| 70B | QuIP | 2.01 | 5.90 | 8.17 | 57.76 |
| 70B | QuIP# | 2.01 | 4.16 | 6.01 | 67.67 |

Gap to QuIP# shrinks with model size: 1.63 PPL at 7B, 0.46 at 13B, 0.22 at 70B.

### 2 bits with end-to-end KL fine-tuning (Table 4, p.9)

| model | method | bits | Wiki2 | C4 | avg acc |
|---|---|---|---|---|---|
| 7B | AQLM⋆ | 2.02 | 6.14 | 8.09 | 58.27 |
| 7B | QuIP#⋆ | 2.02 | 6.19 | 8.16 | 58.48 |
| 7B | AQLM⋆ | 2.29 | 5.92 | 7.86 | 59.33 |
| 13B | AQLM⋆ | 1.97 | 5.33 | 7.19 | 62.43 |
| 13B | QuIP#⋆ | 2.01 | 5.35 | 7.20 | 61.96 |
| 13B | AQLM⋆ | 2.19 | 5.22 | 6.98 | 62.67 |
| 70B | AQLM⋆ | 2.07 | 3.83 | 5.62 | 68.20 |
| 70B | QuIP#⋆ | 2.01 | 3.91 | 5.71 | 68.28 |

With global fine-tuning the two methods are within 0.08 PPL everywhere and QuIP#⋆ has the higher average accuracy at 7B and 70B. The paper's own wording: "reaching comparable accuracy for both methods" (p.8). On 70B, AQLM average accuracy drops from 68.75 (Table 1) to 68.20 (Table 4) after end-to-end FT while PPL improves 3.94 to 3.83.

### 3 bits (Table 2, p.7)

| model | method | bits | Wiki2 | C4 | avg acc |
|---|---|---|---|---|---|
| 7B | AQLM | 3.04 | 5.46 | 7.08 | 60.88 |
| 7B | GPTQ | 3.00 | 8.06 | 10.61 | 53.08 |
| 7B | SpQR | 2.98 | 6.20 | 8.20 | 59.07 |
| 13B | AQLM | 3.03 | 4.82 | 6.37 | 64.49 |
| 13B | GPTQ | 3.00 | 5.85 | 7.86 | 59.61 |
| 13B | SpQR | 2.98 | 5.28 | 7.06 | 61.99 |
| 13B | QuIP | 3.00 | 5.12 | 6.79 | 63.15 |
| 70B | AQLM | 3.01 | 3.36 | 5.17 | 69.86 |
| 70B | GPTQ | 3.00 | 4.40 | 6.26 | 65.41 |
| 70B | SpQR | 2.98 | 3.85 | 5.63 | 68.22 |
| 70B | QuIP | 3.01 | 3.87 | 5.67 | 66.96 |

No QuIP# at 3 bits in the block-wise table. With end-to-end FT (Table 6, p.14): 7B AQLM⋆ 3.04 bits 5.38 / 7.01 / 60.68 vs QuIP#⋆ 3.04 bits 5.41 / 7.04 / 61.38; 13B AQLM⋆ 3.03 bits 4.78 / 6.33 / 64.29 vs QuIP#⋆ 3.01 bits 4.78 / 6.35 / 63.40; 70B AQLM⋆ 3.01 bits 3.36 / 5.17 / 69.54 vs QuIP#⋆ 3.00 bits 3.35 / 5.15 / 69.94. End-to-end FT gives 70B AQLM no PPL change at 3 bits (3.36 both).

### 4 bits (Table 10, p.16)

| model | method | bits | Wiki2 | C4 | avg acc |
|---|---|---|---|---|---|
| 7B | AQLM | 4.04 | 5.21 | 6.75 | 62.55 |
| 7B | GPTQ | 4.00 | 5.49 | 7.20 | 60.64 |
| 7B | SpQR | 3.98 | 5.28 | 6.87 | 62.17 |
| 7B | QuIP# | 4.02 | 5.29 | 6.86 | 61.66 |
| 7B | AQLM | 5.02 | 5.16 | 6.68 | 62.22 |
| 13B | AQLM | 3.94 | 4.65 | 6.14 | 65.12 |
| 13B | GPTQ | 4 | 4.78 | 6.34 | 63.87 |
| 13B | SpQR | 3.98 | 4.69 | 6.20 | 64.42 |
| 13B | QuIP | 4.00 | 4.76 | 6.29 | 65.15 |
| 13B | QuIP# | 4.01 | 4.68 | 6.20 | 64.90 |
| 70B | AQLM | 4.14 | 3.19 | 5.03 | 69.93 |
| 70B | GPTQ | 4.00 | 3.35 | 5.15 | 69.25 |
| 70B | SpQR | 3.97 | 3.25 | 5.07 | 69.50 |
| 70B | QuIP | 4.00 | 3.58 | 5.38 | 67.90 |
| 70B | QuIP# | 4.01 | 3.22 | 5.05 | 70.20 |
| 70B | AQLM | 3.82 | 3.21 | 5.03 | 69.77 |

### How 2 / 3 / 4 bits differ

- AQLM's lead over the best baseline in Wiki2 PPL, block-wise setting: 7B 1.63 (2 bit, vs QuIP#), 0.74 (3 bit, vs SpQR), 0.07 (4 bit, vs SpQR); 70B 0.22 / 0.49 (vs SpQR) / 0.03 (vs QuIP#). The advantage is a low-bit phenomenon; at 4 bits all strong methods are within about 0.1 PPL and QuIP# has the best 70B accuracy (70.20 vs 69.93, AQLM also using more bits, 4.14 vs 4.01).
- AQLM's own degradation vs FP16 on 7B Wiki2: +1.47 at 2.02 bits, +0.34 at 3.04, +0.09 at 4.04, +0.04 at 5.02.
- End-to-end FT gain for AQLM, 7B Wiki2: 6.59 to 6.14 at 2 bits; 5.46 to 5.38 at 3 bits. Paper: the boost "is more profound on 2-bit quantized models with diminishing returns for 3 bits and above" (p.8).
- Pareto analysis (p.8, App. G p.18): strictly 2-bit 13B (AQLM 5.60; text says 5.59) loses to 4-bit 7B (5.21). Crossover is claimed at about 2.5 bits on 13B, about 3.7 GiB of quantized weights (Fig. 6, p.18): 13B at 2.53 bits gives 5.13, comparable to 5-bit 7B at 5.16. 13B at 2.76 bits (4.94) beats FP16 7B (5.12). With end-to-end FT, 2.19-bit 13B (avg acc 62.67) is "comparable" to FP16 7B (62.35) on zero-shot tasks (p.8).

### Other models

- Mixtral 8x7B, 2 bits (Table 3, p.8): FP16 3.46 / 5.02 / 72.33; AQLM 1.98 bits 4.61 / 5.75 / 67.68; QuIP# 2.01 bits 4.75 / 5.89 / 66.34. ArcC 48.63 vs 45.73. Gate (router) linear layer left unquantized for both methods because it is small and hurts a lot (p.14).
- Mixtral 3 and 4 bits (Table 11, p.17): AQLM 3.02 bits 3.79 / 5.17 / 71.23; AQLM 3.915 bits 3.57 / 5.07 / 71.75; QuIP# 4.000 bits 3.60 / 5.08 / 71.97.
- Mistral 7B (Table 13, p.17): FP16 4.77 / 5.71 / 68.67. 2 bit: AQLM 2.01 6.32 / 6.93 / 62.17; QuIP# 2.01 6.02 / 6.84 / 62.20; AQLM⋆ 2.01 5.76 / 6.60 / 63.75. 3 bit: AQLM 3.04 5.02 / 5.93 / 67.36; AQLM⋆ 3.04 5.12 / 6.09 / 67.50. 4 bit: AQLM 4.02 4.89 / 5.81 / 67.97; QuIP# 4.01 4.85 / 5.79 / 68.67. **QuIP# beats block-wise AQLM here at 2 bits**, which the paper acknowledges (F.3, p.18), and **end-to-end FT makes 3-bit Mistral perplexity worse** (5.02 to 5.12, 5.93 to 6.09), which the paper does not comment on.
- MMLU 5-shot / GSM8k 8-shot at 2 bits, end-to-end FT (Table 15, p.20): 7B FP16 45.9 / 14.6, QuIP#⋆ 36.8 / 6.2, AQLM⋆ 38.5 / 5.3; 13B FP16 55.2 / 24.3, QuIP#⋆ 50.0 / 14.0, AQLM⋆ 48.8 / 13.8; 70B FP16 68.8 / 56.3, QuIP#⋆ 65.3 / 46.4, AQLM⋆ 65.3 / 47.9. Relative drop on these tasks is larger than on PPL/zero-shot (App. K, p.19): GSM8k on 7B falls by roughly 60% relative while Wiki2 PPL moves 5.12 to 6.14.

## Cross-layer / cross-block error interaction and propagation

- Motivation stated directly (Sec. 3.4, p.5): layer-wise compression ignores that "quantization errors interact differently between matrices", "especially relevant in the case of extreme (2-bit) compression, where quantization errors are larger".
- Mechanism 1, intra-block: the block MSE fine-tune couples the 4-8 linear layers of a block through their shared continuous parameters. Codes are frozen, so discrete assignments chosen under the layer-wise objective are never revisited.
- Mechanism 2, inter-block propagation: Alg. 1 line 21 sets `X_block := block(X_block)` after quantization, and line 4 computes `Y_block := block(X_block)` with the FP block on those already-perturbed inputs. So each block is trained to reproduce the FP block's response to quantized-prefix activations; it is not asked to pull activations back towards the FP trajectory. Accumulated upstream error is taken as given, not corrected. The paper does not discuss this choice or measure error accumulation across depth.
- Within a block, `layer_inputs(layer, X_block)` (line 7) is not specified as to whether earlier layers of the same block are already quantized when a later layer's $XX^\top$ is collected. Not resolvable from the PDF.
- Mechanism 3, global: end-to-end KL distillation (App. A) "allows to search for globally optimal parameters, as opposed to sequentially selected ones". App. A explicitly calls block-wise FT "agnostic of the actual task".
- Evidence on how much each stage matters (Table 7, p.15; LLaMA-2 7B, 2.02 bits; Wiki2 / C4):

| fine-tuning | Wiki2 | C4 |
|---|---|---|
| none | 8.18 | 10.59 |
| RMSNorm only | 8.31 | 10.46 |
| AQ params only | 6.92 | 8.85 |
| Full | 6.93 | 8.84 |

  Block FT is worth 1.25 PPL at 2 bits and essentially all of it comes from codebooks/scales. RMSNorm-only is slightly worse than none on Wiki2. Authors' explanation: over 99% of trainable parameters are in the codebooks. Layer-wise-only AQLM (8.18) is level with QuIP# without global FT (8.22, Table 1), so the Table 1 margin over QuIP# at 7B comes from block FT, not from the additive codebook representation per se. The paper says only that AQLM without FT is "competitive to previous state-of-the-art".
- Block tuning applied to scalar quantization (App. L, Table 16, p.20): GPTQ scales are tunable the same way. 7B: GPTQ + block tuning at 2.14 bits gives 16.77 / 17.53; AQLM at 2.02 bits gives 6.64 / 8.56. Tuning "significantly improves" GPTQ but the untuned GPTQ number is not given.
- No per-layer or per-block error curves, no sensitivity ranking of layers, no analysis of which sublayers dominate the error.

## Compute cost

- Quantization (App. D, p.14): 7B about 1 day on one A100; 14 h on 2 GPUs. 70B 10-14 days on one GPU; 3-4 days on 8 GPUs. Reducing beam size gives 2-4x speedup at an accuracy cost. Beam size value itself is not stated anywhere in the PDF.
- Block FT is "10-30% or less" of calibration time (p.6). Codebook update is "a small fraction" (p.5). So beam search dominates.
- End-to-end FT (p.14): 7B 3-6 h on four A100; 13B 10-16 h on four A100; 70B 1-2 days on 8 A100.
- Hardware: A100 or H100, 1-8 GPUs, activation offloading (p.13).
- Inference, layer level (Table 5, p.9; `gate_proj` matvec): FP16 on RTX 3090 129 / 190 / 578 µs (7B / 13B / 70B); AQLM 1x16 x1.31 / x1.20 / x1.20; AQLM 2x8 x1.57 / x1.82 / x3.05. CPU (i9, 8 cores) FP32 1.83 / 3.12 / 11.31 ms; 2x8 x2.75 / x3.54 / x3.69; 4x8 x2.55 / x3.02 / x4.07; 8x8 x2.29 / x2.68 / x4.03.
- Inference, end-to-end tok/s (Table 14, p.19; 128 tokens, batch 1, compiled graph): GPU FP16 54.2 / 29.5 / 5.8; 1x16 65.3 / 34.1 / 6.7; 2x8 114.1 / 68.1 / 14.3. CPU FP32 3.106 / 1.596 / 0.297; 2x8 6.961 / 4.180 / 0.966; 4x8 6.837 / 4.004 / 0.948; 8x8 5.319 / 3.193 / 0.775. A 70B FP16 model does not fit a 24 GB 3090, so how the 5.8 tok/s FP16 baseline was run is not explained.

## Accuracy cost of the fast formats (Tables 9 and 12)

Table 9 (p.16), LLaMA-2 7B, about 2 bits, Wiki2 PPL: block-wise 2x8 g8 7.6107; 4x8 g16 8.1394; 8x8 g32 7.3755; 15x8 g64 7.8459. With end-to-end FT: 2x8 g8 6.5746; 8x8 g32 6.6126; 15x8 g64 6.6602. Non-monotone in the block-wise rows, and the ordering changes after global FT.

Table 12 (p.17), 2x8 g8, exactly 2 bits: 7B AQLM 7.61 / 9.68 / 54.32, AQLM⋆ 6.57 / 8.60 / 56.19; 13B AQLM 6.54 / 8.77 / 53.84, AQLM⋆ 5.63 / 7.55 / 60.03; 70B AQLM⋆ 4.21 / 5.99 / 67.13. So the configuration that gives the headline 3x GPU speedup costs about 1.0 PPL on 7B relative to 1x16 (7.61 vs 6.59) before global FT and 0.43 after (6.57 vs 6.14). 13B 2x8 block-wise (6.54) is worse than QuIP# 2-bit (6.06, Table 1).

## Hidden assumptions and implementation tricks

- $XX^\top$ is the only data statistic used in the layer step; same sufficient statistic as GPTQ/OBC.
- Group size 8 with a 16-bit codebook: 65,536 codewords of dimension 8 per layer in FP16; negligible for 70B, a visible overhead for 7B (hence 2.29 vs 2.07 average bits for the same config).
- Codebook update is inexact (100 Adam steps), not a least-squares solve; the alternation is therefore not guaranteed monotone, and termination is by a tolerance $\tau$ between $10^{-2}$ and $10^{-3}$ that "varies" across experiments.
- Beam search starts from the previous solution; quality depends on K-means init. Fig. 4 (p.15, `q_proj` of block 10, 70B, 3 bits, 2x12): random init needs far more steps; curve values not readable from extraction.
- No incoherence processing/rotation; argued unnecessary because codebooks are learned (p.3).
- Comparison fairness issues the paper itself discloses: QuIP uses half the calibration tokens; QuIP# uses released checkpoints calibrated on a guessed 6k samples; QuIP is an adapted reimplementation that "performs poorly for the 7B model" and is omitted there (p.7).
- Bit-widths are not matched exactly (1.97 to 2.29 labelled "2 bit"; 3.82 to 4.14 labelled "4 bit").
- Learned code usage is near uniform: entropy 15.91 of 16 bits for `layers.5.self_attn.q_proj` (App. J, p.19), so no entropy-coding gain is available. Codebook vectors "concentrated in some ball" (Fig. 7).

## Findings buried in appendices

1. Block FT, not additive coding, accounts for the block-wise margin over QuIP# at 7B 2 bits (Table 7 vs Table 1).
2. 128 calibration sequences cost 0.73 PPL and 25x the run variance vs 4096 (Table 8).
3. QuIP# beats block-wise AQLM on Mistral 7B at 2 bits; end-to-end FT hurts Mistral 3-bit PPL (Table 13).
4. On GSM8k, 2-bit 7B models lose more than half the FP score (Table 15); PPL understates reasoning damage.
5. 5-bit AQLM on 7B (5.16) is only 0.05 better than 4-bit (5.21) and has lower average accuracy (62.22 vs 62.55) (Table 10).
6. On 70B, AQLM at 3.82 bits (3.21) is nearly identical to 4.14 bits (3.19) (Table 10).
7. Block tuning of GPTQ scales still leaves 16.77 PPL at 2.14 bits (Table 16).

## Internal inconsistencies noticed in the PDF

- Same configuration, three different numbers for 7B at 2.02 bits: Table 1 6.59 / 8.54; Table 7 "Full" 6.93 / 8.84; Table 16 6.64 / 8.56. Not explained (possibly different calibration sizes or seeds).
- p.8 text says 2-bit 13B AQLM is 5.59; Table 1 says 5.60.
- Sec. 3.1 gives codebook cost as $g\cdot 2^B\cdot 16$ (no $M$); App. H gives $g\cdot M\cdot 2^B\cdot 16$. App. H bullet for codes omits $M$ while Eq. 10 includes it.
- Sec. 3.4 title says "intra-layer cohesion"; the contribution list says "intra-block tuning".
- Table 12's 7B FP16 row has slightly different zero-shot numbers (78.40, 56.67, 69.36, 39.51, avg 62.24) from every other table (78.45, 56.69, 69.32, 40.02, avg 62.35). Table 12 13B AQLM⋆ WinoGrande is printed "6385" (presumably 63.85).
- F.3 text says Mistral is evaluated "for 3 and 4 bits"; Table 13 covers 2, 3, 4 and has QuIP# only at 2 and 4.
- p.8 says Mixtral ArcC gain is "+3 points"; table gives 2.90.
- Table 8 caption says 2.3 bits; the matching Table 1 entry is 2.29 bits at 6.29, between the 2048 and 4096 rows.

## Contradictions with other work stated by the paper

- Against Dettmers & Zettlemoyer (2022) "case for 4-bit": that work found about 4 bits optimal for RTN and data-aware methods Pareto-optimal below 4; AQLM claims to push the frontier below 3 bits "for the first time" (p.2).
- Against QuIP/QuIP#: those minimise worst-case error via rotation plus a fixed lattice (E8P); AQLM argues learned per-layer codebooks optimised on calibration data are better without rotation (p.3). Qualified by the paper's own Table 4: after global fine-tuning the two are equivalent.
- Against prior look-up/PQ approaches for layers (Blalock & Guttag; McCarter & Dronen; Fernández-Marqués et al.): those "introduce significant prediction error" and cannot compress deep models; AQLM claims to be first to scale MCQ to LLMs (p.3).
- GPTQ/SpQR "technically support 2-bit" but "perform poorly in the 2-3 bit range" and are not reported at 2 bits (p.7).
- GPTQ saturates at about 256 calibration sequences while AQLM and QuIP# keep improving (p.8), an assertion without a supporting table here.

## Limitations and open questions

Stated by authors (p.9): much more expensive than RTN/GPTQ; fine-tuning strategy not systematically explored (points to QuIP# and PV-Tuning, Malinovskii et al. 2024); other settings (vision, KV cache) untested.

My reading:
- Codes are never updated after the layer-wise phase, in either block or end-to-end FT. The discrete assignment is optimised only for the local $XX^\top$ objective. PV-Tuning is cited as the follow-up direction.
- No ablation separating M, B, g at fixed bits beyond the 8-bit family in Table 9; no ablation of beam size; beam size not reported.
- Calibration sensitivity measured for one model at one bit-width, one dataset.
- The representation's intrinsic advantage over lattice VQ is not isolated: without block FT it matches QuIP#; with global FT on both it matches QuIP#.
- No weight+activation quantization; weights only.
- No analysis of error accumulation with depth although the sequential pipeline feeds quantized activations forward.
- Decoding with a 2^16-entry codebook is cache-unfriendly; the fast 2x8 path costs accuracy.
