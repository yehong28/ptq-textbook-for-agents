# PrefixQuant: Eliminating Outliers by Prefixed Tokens for Large Language Models Quantization

- **Source file:** `ptq/inbox/pdf/PrefixQuant.pdf`, read through the page-marked text `ptq/inbox/text/PrefixQuant.txt`
- **Title on page 1:** "PrefixQuant: Eliminating Outliers by Prefixed Tokens for Large Language Models Quantization" (matches the filename)
- **Authors (p.1):** Mengzhao Chen (1), Yi Liu (no affiliation superscript printed), Jiahao Wang (1), Yi Bin (2), Wenqi Shao (3), Ping Luo (1)
- **Affiliations (p.1):** 1 The University of Hong Kong; 2 Tongji University; 3 Shanghai AI Laboratory. Correspondence: Wenqi Shao, Ping Luo.
- **Venue/date as printed:** no venue printed. Margin stamp: `arXiv:2410.05265v2 [cs.LG] 27 Jan 2025` (p.1). The paper has an "Impact Statement" section (p.9), which suggests an ICML-style submission template; that is an inference, not printed.
- **Code:** https://github.com/ChenMnZ/PrefixQuant (p.1)

## Read coverage

- 23 PDF pages in the text extraction; all 23 read in full: main text pp.1-9, references pp.9-10, appendices A-H pp.11-23.
- Read from extracted text only. Figures were not viewed as images: for Figures 1-4 and 8-20 I have captions, axis labels and the numeric annotations that survived extraction (e.g. the max(top-1/median) values), not the curves.
- Tables extracted one cell per line. They are readable, but two rows have missing cells (noted below), and I cannot tell whether those are blank in the PDF or lost in extraction.
- Numbering in the PDF is inconsistent and this note follows the printed labels: the prefixed-token table on p.6 is captioned "Figure 5" but cited as "Table 5"; the speed table on p.8 is captioned "Figure 6" but cited as "Table 6". There is also a real Table 5 (ablation, p.8) and a real Table 6 (quantization time, p.12).

## Core problem

Weight-activation quantization methods for LLMs (SmoothQuant, OmniQuant, QuaRot, SpinQuant, etc.) handle channel-wise outliers. They do not handle token-wise outliers: a few tokens (the initial token plus some low-semantic tokens near the start, such as "." or "\n") carry massive activations.

- Figure 1 (p.1): in Llama-2-7B with 2048 tokens, 2 outlier tokens account for 51.7 of 54.6 total MSE (94.7%) under 4-bit per-token dynamic quantization, measured at the output of the 2nd transformer block. The other 2046 tokens contribute 2.9 (5.3% in the figure; the caption says 5.4%).
- Figure 2 (p.2): input of the 2nd down_proj layer in Llama-2-7B. Original: outliers above 1,500 and 4-bit error 54.63. With Hadamard rotation: outliers near 15 and error 7.88. With PrefixQuant: maximum near 0.07 and error 0.04.

Because token outliers are still hundreds of times larger than normal tokens after rotation, per-tensor static quantization is unusable and per-token dynamic quantization is the norm. PrefixQuant aims to make static per-tensor activation quantization competitive.

## Mathematics

**Quantizer (Eq. 1-2, p.3).**

$$X_{INT} = \mathrm{clamp}\left(\left\lfloor \frac{X}{s} \right\rceil + z,\ 0,\ 2^N - 1\right)$$

$$s = \frac{\gamma \max(X) - \beta \min(X)}{2^N - 1}, \qquad z = -\left\lfloor \frac{\beta \min(X)}{s} \right\rceil$$

with clipping factors $\gamma, \beta \in [0,1]$. Dynamic quantization computes $s, z$ online; static quantization precomputes them from calibration data.

Why token outliers break this (my derivation from Eq. 1-2, not printed): with a per-tensor range, $s \propto \max(X) - \min(X)$. If one token has magnitude $M_{out}$ and normal tokens have magnitude $M_{med}$, the step is set by $M_{out}$ and normal tokens use only about $(2^N - 1) \cdot M_{med} / M_{out}$ levels. With the post-rotation ratio 461 (p.5) and $N = 4$, that is 15/461, well below one level, so normal tokens round to zero. Clipping instead destroys the outlier token. Per-token dynamic scaling avoids the range sharing but still quantizes the outlier token coarsely, which is where the 94.7% of error in Figure 1 comes from.

**Outlier-token definition (Eq. 3, p.4).** For $X \in \mathbb{R}^{T \times C}$ (absolute values), $M_i = \max_c X_{i,c}$ and

$$R_i = \frac{M_i}{\mathrm{median}(M)}$$

Token $i$ is an upper outlier if $R_i > \eta_1$ and a lower outlier if $R_i^{-1} > \eta_2$, with $\eta_1 = 64$, $\eta_2 = 8$ (p.4).

**Number of prefix tokens (p.5).** $O \in \mathbb{R}^b$ is the average upper-outlier count per transformer block over a small calibration set; $o = \lceil \max(O) \rceil$.

**Attention with a prefixed KV cache (Eq. 4, p.5).**

$$\mathrm{Attention}(Q, K, V; k', v') = \mathrm{Softmax}\left(\frac{Q\,[\,k'^{T}\ K^{T}\,]}{\sqrt{d}}\right)\begin{bmatrix} v' \\ V \end{bmatrix}$$

(The extracted equation is garbled; this is my reconstruction of the concatenation of prefix keys and values with the input's.) $k', v' \in \mathbb{R}^{o \times C}$ are computed once by the full-precision model and stay in full precision at inference (p.5).

**Block-wise fine-tuning objective (Sec. 4.3, p.6; Sec. 5.1, p.7).** Block-output MSE, block by block. No equation is printed; in the obvious form it is $\min_{\theta_q, W} \lVert B_l(X; W) - B_l^{q}(X; W, \theta_q) \rVert_2^2$. The paper does not state whether the block input for the quantized branch is the full-precision or the quantized-stream output of the previous block.

Trainable parameters:
- O1 (dynamic): tensor-wise clipping factors $\gamma, \beta$, shared across all tokens in a layer. Token-wise factors are rejected for storage cost in long contexts (p.6).
- O2 (static): step size $s$ and zero-point $z$ directly.
- Weights: all weights plus weight quantization parameters, following EfficientQAT (p.6).

## Algorithm (pseudocode, assembled from Sec. 3, 4.2, 4.3, 5.1 and App. B)

```
Input: FP model, calibration data (Pile), eta1 = 64
1. Find prefix:
   run FP model on a small calibration set
   for each block: count tokens with R_i > eta1 (Eq. 3) at down_proj input / block output
   o = ceil(max over blocks of the average count)
   prefix = top-o most frequent outlier token texts (frequency excludes position 0)
   if outliers only occur at position 0 (Llama-3-8B, Qwen-2-7B): prefix = [BOS]
   always append [BOS] as the last prefix token
2. Prefill prefix with the FP model; store its K,V per layer (full precision); reuse for every input
3. Apply Hadamard rotations R1,R2 (absorbed) and R3,R4 (online), as in SpinQuant (App. B)
4. Grid-search init (8 Pile samples x 1024 tokens):
   weights and fine-grained quantizers (per-channel / per-head): minimise layer-output MSE
   per-tensor quantizers: minimise block-output MSE
   O1: search gamma, beta shared across tokens per layer
   O2: search s, z directly
5. Block-wise fine-tuning (512 Pile samples x 1024 tokens, batch 4):
   for each block in order: minimise block-output MSE over
   weights + weight quant params + activation clipping (O1) or s,z (O2)
   epochs: 10 for W4A8KV4, 20 for W4A4KV4
```

Prefixes actually used ("Figure 5", p.6): Llama-2-7B 3 tokens `.\n[BOS]`; Llama-2-13B 3 `the.[BOS]`; Llama-2-70B 4 `\n"[BOS]` (as extracted; 4 tokens are claimed but fewer are visible, probably a space token); Llama-3-8B(-Instruct) 1 `[BOS]`; Llama-3-70B(-Instruct) 3 `, [BOS]`; Mistral-v0.3-7B 4 `\n.to[BOS]`; Qwen-2-7B 1 `[BOS]`.

Quantization granularity (Table 1, p.3):

| Method | Weight | Activation | KV cache |
|---|---|---|---|
| SmoothQuant | per-channel | per-token dynamic | per-token dynamic |
| Atom | group-wise | group-wise dynamic | group-wise dynamic |
| QoQ, QuaRot, SpinQuant | per-channel | per-token dynamic | group-wise dynamic |
| PrefixQuant-O1 | per-channel | per-token dynamic | group-wise dynamic |
| PrefixQuant-O2 | per-channel | per-tensor static | per-head static |

Group size is 128 for all group-wise settings.

## Outlier-token observations (Sec. 4.1, pp.4-6)

- Upper outliers appear at down_proj inputs and block outputs. Llama-2-7B down_proj max(top-1/median) = 4161 originally and 461 after rotation (p.5); with the prefix it falls to 2.4 (p.6). The appendix Figure 9 (p.16) prints slightly different values for the same quantity: 4127, 476 and 2.7.
- Lower outliers appear in Q and K: max(top-1/median) about 1.5 but max(median/min-1) above 9. Rotation does not change them; with the prefix the ratio falls below 3.5 (p.5-6). Figure 10 (p.18): Llama-2-7B K is 9.4 originally, 9.4 after rotation, 3.3 with the prefix; Q is 9.0, 9.0, 2.2.
- Upper and lower outliers sit at the same token positions (p.5).
- Llama-2-7B statistics (Figure 4, p.6): 96.8% of sequences have 2 outlier tokens (1.6% have 1, 1.6% have 3). Excluding position 0, the outlier text is "." in 71.4% and "\n" in 28.6% of cases. Positions: 50.0% at index 0, 30.5% at 1-20, 10.2% at 21-40, 9.3% elsewhere. With the prefix, outliers occur only at positions 0 and 1 (50.0% each).
- Positions depend on the input, so offline mixed-precision assignment per token is not possible (p.5).
- o_proj is not fixed by the prefix. Lower-outlier ratios at o_proj inputs remain large in appendix figures: Llama-2-7B 7.9 (Fig. 9c, p.16), Llama-2-13B 8.5 (Fig. 11c, p.19), Llama-3-8B 11.1 (Fig. 13c, p.20), Llama-3-70B 12.3 (Fig. 15c, p.21), Mistral 9.8 (Fig. 19c, p.23). After rotation alone, Llama-3-70B o_proj reaches 70.2 (Fig. 15b). The paper does not discuss this.
- Qwen-2-7B is different: down_proj max(top-1/median) is only 142 originally and 137 after rotation (Fig. 17, p.22), and K has a lower-outlier ratio of 17.7 that the prefix reduces to 1.9 (Fig. 18, p.22).

## Empirical results

Metrics: WikiText2 perplexity at context 2048; average zero-shot accuracy over 5 tasks (WinoGrande, HellaSwag, ARC-Challenge, ARC-Easy, PIQA) with lm_eval v0.4.2 (p.7).

**W4A4KV4 (Table 2, p.7), PPL / Acc.**

| Model | FP16 | Atom | QuaRot | DuQuant | SpinQuant | PQ-O1 | PQ-O2 |
|---|---|---|---|---|---|---|---|
| Llama-2-7B | 5.47 / 69.04 | 6.12 / 59.73 | 6.19 / 64.69 | 6.20 / 66.25 | 5.95 / 65.35 | 5.93 / 66.74 | 6.01 / 66.37 |
| Llama-2-13B | 4.88 / 71.73 | 5.31 / 63.51 | 5.45 / 69.01 | 5.39 / 69.13 | 5.24 / 69.24 | 5.24 / 70.05 | 5.32 / 70.36 |
| Llama-2-70B | 3.32 / 76.72 | 3.73 / 67.52 | 3.83 / 75.43 | 3.77 / 74.75 | 3.70 / 75.19 | 3.62 / 76.23 | 3.81 / 75.48 |
| Llama-3-8B | 6.14 / 72.71 | 7.76 / (blank) | 8.41 / 65.15 | 8.14 / 67.13 | 7.36 / 68.23 | 7.26 / 71.31 | 7.43 / 71.08 |
| Llama-3-70B | 2.85 / 80.03 | - | 6.82 / 68.39 | 5.67 / 74.89 | - | 4.16 / 77.08 | 4.41 / 77.18 |

SpinQuant rows are greyed in the PDF because SpinQuant is calibrated on WikiText2, the evaluation set (Table 2 caption; App. A, p.11).

**W4A8KV4 (Table 3, p.7), PPL / Acc.**

| Model | FP16 | QoQ | QuaRot | PQ-O1 | PQ-O2 |
|---|---|---|---|---|---|
| Llama-2-7B | 5.47 / 69.04 | 5.75 / 67.22 | 5.73 / 67.11 | 5.67 / 68.04 | 5.68 / 68.09 |
| Llama-2-13B | 4.88 / 71.73 | 5.12 / 70.56 | 5.07 / 69.96 | 5.05 / 71.25 | 5.07 / 71.25 |
| Llama-2-70B | 3.32 / 76.72 | 3.52 / 75.91 | 3.46 / 76.31 | 3.44 / 76.82 | 3.50 / 76.50 |
| Llama-3-8B | 6.14 / 72.71 | 6.89 / 71.35 | 6.80 / 71.68 | 6.59 / 72.57 | 6.62 / 72.46 |
| Llama-3-70B | 2.85 / 80.03 | 4.36 / 78.12 | 3.73 / 78.52 | 3.37 / 78.50 | 3.43 / 78.70 |

**MMLU zero-shot, Llama-3-8B (Table 4, p.7).** FP16 62.07.
- W4A4KV4: QuaRot 34.25, DuQuant 50.77, SpinQuant 51.93, PQ-O1 56.00, PQ-O2 54.65.
- W4A8KV4: QuaRot 38.37, DuQuant 58.01, SpinQuant 58.25, PQ-O1 60.49, PQ-O2 59.20.

**Ablation, Llama-3-8B WikiText2 PPL (Table 5, p.8).**

| Step | Act. quant | W4A8KV4 | W4A4KV4 |
|---|---|---|---|
| QuaRot | dynamic | 6.75 | 8.33 |
| RTN | dynamic | 12.66 | 1282.34 |
| + rotation | dynamic | 10.88 | 24.98 |
| + grid-search init | dynamic | 9.08 | 11.70 |
| O1: + prefixed outliers | dynamic | 6.81 | 7.53 |
| O1: + block-wise FT | dynamic | 6.59 | 7.23 |
| O2: + static quantization | static | 29.07 | 141.02 |
| O2: + prefixed outliers | static | 6.90 | 7.93 |
| O2: + block-wise FT | static | 6.62 | 7.41 |

The prefix is the dominant step. The authors attribute part of the gain to better grid-search initialisation once values above 1e3 are removed (p.8).

**Long context, Llama-3-8B WikiText2 PPL at context 8192 (Table 11, p.14).** FP16 5.54.
- W4A8KV4: QuaRot 6.79, DuQuant 6.19, PQ-O1 5.94, PQ-O2 6.04.
- W4A4KV4: QuaRot 8.41, DuQuant 7.27, PQ-O1 6.58, PQ-O2 6.82.

**W8A8 against other prefix methods, WikiText2 PPL (Table 13, p.15).**
- Llama-2-7B: QFeP (per-tensor dynamic) 5.75, CushionCache (per-tensor static) 5.87, PQ-O2 5.48.
- Llama-2-13B: QFeP 6.00, PQ-O2 4.89. Llama-2-70B: QFeP 6.01, PQ-O2 3.39.
- Llama-3-8B: CushionCache 7.37, PQ-O2 6.17.

**Other models (Table 15, p.18), PPL / Avg. Acc.**

| Model | FP16 | W4A8KV4-O1 | W4A8KV4-O2 | W4A4KV4-O1 | W4A4KV4-O2 |
|---|---|---|---|---|---|
| Mistral-v0.3-7B | 5.32 / 73.43 | 5.49 / 73.07 | 5.51 / 73.19 | 5.76 / 71.48 | 5.79 / 71.45 |
| Qwen-2-7B | 7.14 / 72.72 | 7.36 / 71.65 | 8.04 / 71.65 | 7.76 / 70.38 | 8.37 / 69.22 |
| Llama-3-8B-Instruct | 8.29 / 72.55 | 8.73 / 71.00 | 8.74 / 70.97 | (row blank) | 8.96 / 69.97 |
| Llama-3-70B-Instruct | 5.33 / 77.96 | 5.82 / 78.49 | 5.96 / 78.41 | 6.49 / 77.66 | 6.80 / 77.29 |

Qwen-2-7B shows the largest O1-to-O2 gap (7.36 to 8.04 at W4A8KV4).

**Inference speed, W4A4 Llama-2-7B on RTX 3090 ("Figure 6", p.8).** FP16: 489 ms prefill of 2048 tokens, 43 token/s decoding. PQ-O1: 183 ms (2.67x), 91 token/s (2.11x). PQ-O2: 178 ms (2.74x), 93 token/s (2.16x). KV quantization is excluded from the speed test (p.8).

## Calibration setup and sensitivity

- **Outlier detection:** "a small calibration dataset" (p.5). Dataset, sample count and sequence length are not stated.
- **Grid-search initialisation:** 8 Pile samples, sequence length 1024 (p.7).
- **Fine-tuning:** 512 Pile samples, context 1024, batch size 4. Learning rates 5e-5 (quantization parameters) and 5e-6 (weights); 2e-5 and 2e-6 for Llama-3-70B(-Instruct). Epochs: 10 for W4A8KV4, 20 for W4A4KV4 (p.7).
- **Baselines:** reproduced on Pile "to avoid over-fitting", following QoQ; SpinQuant is the exception and uses WikiText2 (p.6, App. A p.11). DuQuant was re-evaluated with lm_eval v0.4.2 (p.11).

Sensitivity evidence, all on Llama-3-8B W4A4KV4 PrefixQuant-O2, WikiText2 PPL (Table 7, p.13):
- Dataset: C4 7.60, RedPajama 7.49, Pile 7.42.
- Sequence length at fixed token budget: 256x2048 gives 7.65, 512x1024 gives 7.42, 1024x512 gives 7.65.
- Total tokens: 256x1024 gives 7.46, 512x1024 gives 7.42, 1024x1024 gives 7.41.
- Epochs (Table 8, p.13), W4A8KV4 / W4A4KV4: 0 epochs 6.90 / 7.93; 5 epochs 6.66 / 7.53; 10 epochs 6.63 / 7.47; 20 epochs 6.63 / 7.42; 30 epochs 6.63 / 7.41.
- Prefix count (Table 9, p.13), W4A4KV4 O2 PPL for 0/1/2/3/4 prefix tokens:
  - Llama-2-7B without FT: 333.52 / 74.37 / 6.21 / 6.22 / -. With FT: 17.63 / 10.71 / 6.01 / 6.01.
  - Mistral-7B-v0.3 without FT: 90.02 / 6.12 / 5.84 / 6.43 / 5.89. With FT: 15.97 / 7.08 / 5.83 / 5.95 / 5.79.
  - Non-monotonic for Mistral: 3 tokens is worse than 2 without FT, and 1 token with FT (7.08) is worse than 1 token without FT (6.12).
- Prefix content (Table 10, p.13), W4A4KV4 O2 without FT: Llama-2-7B default 6.22, highest-frequency token repeated 12.07, random (mean of 10) 66.51. Mistral default 5.89, highest-frequency repeated 6.23, random 80.05.

No variance across calibration seeds or sample draws is reported anywhere. The paper states the needed token count depends on precision: "lower precision requires more training data", citing EfficientQAT's 4096x2048 tokens for W2A16 against 512x1024 here for W4A4 (p.12).

## 2, 3 and 4 bits

- Weight-activation experiments cover only W4A4KV4, W4A8KV4 and W8A8. There are no 2-bit or 3-bit activation results.
- 2-bit and 3-bit appear only for weight-only quantization (App. F, Table 12, p.14), comparing against EfficientQAT Block-AP, with rotations R1 and R2 only (App. B, p.12). Setup: 4096 RedPajama samples, context 2048, 2 epochs; learning rates 5e-5 and 5e-6, except W2A16g128 Llama-3-8B which uses 1e-4 and 2e-5.

| Model | Precision | EfficientQAT PPL / Acc | PrefixQuant PPL / Acc |
|---|---|---|---|
| Llama-3-8B (FP16 6.14 / 72.71) | W3A16g128 | 7.34 / 70.80 | 7.17 / 72.10 |
| Llama-3-8B | W2A16g128 | 13.55 / 58.95 | 11.97 / 64.00 |
| Llama-3-70B (FP16 2.85 / 80.03) | W3A16g128 | 4.89 / 75.65 | 4.79 / 77.75 |
| Llama-3-70B | W2A16g128 | 16.79 / 67.88 | 11.01 / 72.61 |

- The gain grows as bits fall: +1.30 and +2.10 accuracy at 3 bits against +5.05 and +4.73 at 2 bits. At 2 bits Llama-3-70B (11.01) is barely better than Llama-3-8B (11.97) in PPL, and worse than 8B under EfficientQAT (16.79 against 13.55).
- For activations, the 4-bit to 8-bit gap is where the prefix matters most: in Table 5 static quantization without the prefix is 141.02 at W4A4 and 29.07 at W4A8.
- The weight-only comparison confounds the prefix with rotation; no row isolates the prefix alone at 2 or 3 bits.

## Cross-layer and cross-block error

- No explicit analysis of error propagation or accumulation across blocks. Error is always measured locally (output of the 2nd block in Figures 1-2).
- Block-wise fine-tuning is motivated by "accounting for inter-layer interactions" with a citation to BRECQ (p.6).
- Grid search uses two scopes: layer-output MSE for per-channel and per-head quantizers, block-output MSE for per-tensor quantizers (p.7). No ablation of that choice.
- Claim without a dedicated experiment: token outliers cause instability during block-wise fine-tuning (p.5), and the prefix improves training stability (App. F, p.14, citing TernaryLLM).
- Indirect evidence in Table 9: with 0 prefix tokens, fine-tuning only recovers Llama-2-7B from 333.52 to 17.63, so block-wise reconstruction cannot absorb token outliers.
- Outlier tokens are "nearly consistent across layers that contain them" (p.5), which is why one prefix serves all layers.
- Fine-tuning helps PPL but not always accuracy (Table 14, p.17). At W4A4KV4, the version without FT has higher average accuracy for Llama-2-7B O1 (67.06 against 66.74), Llama-2-7B O2 (66.84 against 66.37) and Llama-2-13B O1 (70.45 against 70.05). FT helps clearly on Llama-3-8B (68.72 to 71.52 for O1) and Llama-2-70B (74.95 to 76.23 for O1). The paper does not comment on this.

## Compute cost

Single NVIDIA A100-80GB (Table 6, p.12):

| Model | Find prefix | Grid-search init | Fine-tuning (20 epochs, W4A4KV4) |
|---|---|---|---|
| Llama-3-8B | 0.2 min | 0.7 min | 2.2 h |
| Llama-3-70B | 1 min | 12 min | 17 h |

Also stated: 12 seconds to find the prefix for Llama-2-7B (p.2); CushionCache needs 12 hours for Llama-3-8B (p.3, p.12).

## Hidden assumptions and implementation tricks

- The prefix KV cache is kept in full precision, so the reported KV4 does not apply to the prefix entries (p.5).
- Each sequence loses $o$ positions of context to the prefix (1 to 4 tokens). The paper does not say whether evaluation at 2048 counts the prefix inside or outside the window.
- The FP model's behaviour changes slightly because every input now has extra leading tokens. No FP-with-prefix baseline is reported.
- All rotations R1-R4 follow SpinQuant; R3 (Q/K after RoPE) and R4 (down_proj input) run online via Walsh-Hadamard transform (App. B, p.12).
- [BOS] is always appended as the last prefix token "for consistency"; Table 9 shows Llama-2-7B is as good with 2 tokens and no [BOS] (6.21 against 6.22 without FT).
- Thresholds $\eta_1 = 64$ and $\eta_2 = 8$ are fixed with no sensitivity study. Only upper outliers are used for detection.
- Fine-tuning trains all weights, so this is closer to block-wise QAT (EfficientQAT Block-AP) than to classical PTQ. The paper calls the prefix step training-free; the headline numbers include fine-tuning.
- The frequency count for prefix selection excludes the initial token (footnote 1, p.5).

## Inconsistencies inside the PDF

- Abstract says "1 minutes for Llama-3-70B"; body says 12 seconds for Llama-2-7B. Both agree with Table 6.
- Sec. 5.2 (p.7-8) claims a 1.12 PPL improvement of PQ-O1 over DuQuant on Llama-3-8B W4A4KV4. Table 2 gives 8.14 - 7.26 = 0.88. The accuracy claim (+4.18) and both O2 claims (0.71, +3.95) do match Table 2.
- Sec. 5.2 claims 0.31 and 0.28 PPL improvement over QoQ at W4A8; Table 3 gives 0.30 and 0.27.
- The section heading and Table 14 rows say "W4A8KV8" for PrefixQuant-O1 while Table 3 and the setup say W4A8KV4. Whether O1 was run with KV8 or this is a typo cannot be told from the PDF.
- Table 2 and Table 14 disagree on average accuracy. The Table 14 values equal the mean of its five task columns (my arithmetic):
  - Llama-3-8B PQ-O1 W4A4KV4: 71.31 in Table 2, 71.52 in Table 14. The abstract's +3.08 over SpinQuant uses 71.31; with 71.52 it would be +3.29.
  - Llama-2-7B QuaRot W4A4KV4: 64.69 in Table 2, 64.48 in Table 14.
  - Llama-2-13B QuaRot W4A4KV4: 69.01 in Table 2, 67.73 in Table 14.
  - Llama-3-70B QuaRot W4A8KV4: 78.52 in Table 3, 78.92 in Table 14.
  - Llama-2-70B FP16: 76.72 in Table 2, 76.71 in Table 14.
- Table 14 has a SpinQuant row for Llama-3-70B W4A4KV4 (74.28) that is absent from Table 2.
- Table 5 gives QuaRot 6.75 / 8.33 and PQ 7.23 / 7.41 on Llama-3-8B; Tables 2-3 give QuaRot 6.80 / 8.41 and PQ 7.26 / 7.43; Tables 7-8 give 7.42.
- p.5 cites "Figure 3(II.a)" for K lower outliers; the figure panel for K is (III).

## Appendix-only findings

- Weight-only 2-bit and 3-bit results (App. F), the only sub-4-bit data.
- Long-context check at 8192 (App. E): shared clipping and scale factors do not break down.
- W8A8 comparison with QFeP and CushionCache (App. G.1).
- Fine-tuning does not consistently improve zero-shot accuracy (Table 14).
- o_proj lower outliers persist with the prefix (Figures 9-19).
- Random prefixes are far worse than no rotation-level baseline would suggest: 66.51 and 80.05 PPL (Table 10).
- Outlier token content per model (Figure 8, p.16): Llama-2-13B "the" 47.62%, "." 24.65%, "," 16.25%, "\n" 7.28%; Llama-2-70B "\n" 57.55%; Llama-3-70B "," 39.82%, " " 16.29%, " the" 11.31%, " a" 10.86%; Mistral-7B-v0.3 "\n" 64.34%.

## Contradictions with other work stated by the paper

- Against QuaRot/SpinQuant: Hadamard rotation is said to leave token outliers hundreds of times larger than normal tokens and to leave Q/K lower outliers untouched (p.1, p.5).
- Against Massive Activations (Sun et al.) and CushionCache: these focus on large-value outliers only; PrefixQuant also reports extremely small-value outliers in Q/K (p.3).
- Against CushionCache and QFeP: they need costly search (12 hours for Llama-3-8B) and still degrade at W8A8 (p.3, p.15).
- Against SpinQuant: it trains directly on WikiText2, so its WikiText2 PPL is treated as overfit and excluded from the long-context table (p.11, p.14).
- Claimed first: per-tensor static quantization surpassing prior per-token dynamic methods (p.2).

## Limitations and open questions

- No limitations section. No seeds, error bars or repeated calibration draws.
- No activation precision below 4 bits; no W3A3 or W2A4.
- The effect of the prefix alone at 2-3 bit weights is not isolated from rotation and fine-tuning.
- No FP-with-prefix baseline, and no test with chat templates or system prompts that already place tokens at the start.
- Qwen-2-7B degrades more under static quantization, and its outlier structure differs; not explained.
- o_proj lower outliers remain.
- Speed numbers exclude KV quantization and cover one model on one GPU.
- Block input source during fine-tuning (FP or quantized stream) is not stated, so the degree of cross-block error compensation is unknown from the PDF.
- How the fine-tuning token budget should scale with bit-width is asserted from EfficientQAT, not measured here.
