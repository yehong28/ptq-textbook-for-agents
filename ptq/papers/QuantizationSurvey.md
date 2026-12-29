# A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier

- **PDF file:** `ptq/inbox/pdf/QuantizationSurvey.pdf` (read via page-marked text `ptq/inbox/text/QuantizationSurvey.txt`)
- **Title on page 1:** "A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier". Matches the filename (it is a survey, not a method paper).
- **Authors (p.1):** Haotian Gao*, Feng Zhang*, Changya Li* (equal contribution), Guanghua Yu, Yutong Tian, Xiaotong Zhang, Hong Yu, Han Liu (corresponding).
- **Affiliation (p.1):** all Dalian University of Technology, China.
- **arXiv id / date (p.1 footer):** arXiv:2612.04985v1 [stat.ML], 3 Dec 2026. No venue printed (running head only "A Survey of Large Language Model Quantization").
- **Repository (p.1):** https://github.com/DUT-General-AI-Lab/Awesome-LLM-Quantization

## Read coverage

- 81 PDF pages. Main text pp.1-64 read in full (Sections 1-9, Tables 1-5, all figure captions).
- References pp.64-81 ([1]-[310]): only skimmed (first and last page, plus spot lookups of [38], [52], [97]-[100], [120], [124], [128], [138], [142], [197], [244], [249]). Not read line by line.
- **There is no appendix.** The paper ends with the reference list.
- Extraction caveats: figure bodies (Figs. 1-20) are extracted as loose text fragments; Fig. 4 and Fig. 18 contain garbled glyphs, and the extraction tool reports a NUL byte on p.9 (Fig. 4). Bar/plot values in Figs. 5 and 20 were not recoverable as data series. Tables 1, 3, 4 are linearised one cell per line; I checked that the rows I quote have 9 cells, but column alignment should be re-verified against the PDF before quoting in a paper.
- No instructions addressed to a reader/agent were found in the PDF.

## Core problem

Existing taxonomies (PTQ vs QAT, weight-only vs weight-activation, uniform vs non-uniform) answer different questions about a method and do not make methods comparable (Sec. 2.1, p.5). The survey proposes a "design-oriented" framework that describes every method along three perspectives (Sec. 2.2-2.5, pp.5-8; Fig. 3, p.4):

1. **Representation** (what low-bit form): targets (W / A / KV), transformations, granularity, mapping, bit width.
2. **Optimization** (how the configuration is determined): data, objective (by evaluation scope), variables and methods.
3. **System** (how it runs): deployment integration, operator optimization, kernel implementation, hardware support.

Table 1 (pp.46-48) maps roughly 115 methods onto these dimensions. Sec. 6 covers evaluation, Sec. 7 applications, Sec. 8 open problems.

It contributes no new method and no new experiments. All numbers are collected from other papers.

## Mathematics (as printed; equation numbers are the paper's)

Generic quantise/dequantise (Eq. 1, p.6) and optimisation (Eq. 2, p.7):

$$(c, m) = \mathrm{Quant}(Z), \quad \hat Z = \mathrm{Dequant}(c, m); \qquad \min_{\psi} \mathcal{L}(\psi)$$

Linear layer convention is **row-vector**: $Y = XW$, $X \in \mathbb{R}^{N \times d_\text{in}}$, $W \in \mathbb{R}^{d_\text{in} \times d_\text{out}}$ (Eq. 3, p.11). Note this is the transpose of the GPTQ convention.

**Equivalent transformations (Sec. 3.2, pp.14-17).**

- Scaling + shifting (Eq. 7): $\tilde X = (X - \mathbf{1}c^\top)S$, $\tilde W = S^{-1}W$, $\tilde b = b + W^\top c$. Check: $\tilde X \tilde W + \mathbf{1}\tilde b^\top = (X - \mathbf{1}c^\top)W + \mathbf{1}b^\top + \mathbf{1}c^\top W = XW + \mathbf{1}b^\top$.
- Scaling only (Eq. 8): $XW = (XS)(S^{-1}W)$.
- Rotation (Eqs. 9-10): $R^\top R = I$, $\|x\|_2 = \|xR\|_2$, $XW = (XR)(R^\top W)$. Block-wise rotation with block size $b$ costs $O(db)$ per vector instead of $O(d^2)$ (p.15).
- Branch compensation (Eqs. 11-12): $W = (W - AB^\top) + AB^\top$, $\hat W = \mathcal{Q}(W - AB^\top) + AB^\top$, output $X\hat W = X\mathcal{Q}(W - AB^\top) + (XA)B^\top$.
- Channel splitting (Eqs. 13-14): $\tilde X_{:i_j} = \alpha_j X_{:i}$, $\tilde W_{i_j:} = W_{i:}$, $\sum_j \alpha_j = 1$, so $\sum_j \tilde X_{:i_j}\tilde W_{i_j:} = X_{:i}W_{i:}$.

**Mappings (Sec. 3.4, pp.21-30).**

- Integer (Eqs. 15-16): $q = \mathrm{clip}(\lfloor v/s \rceil + z, q_\min, q_\max)$, $\hat v = s(q - z)$, $s = (\beta - \alpha)/(2^b - 1)$, $z = q_\min - \lfloor \alpha/s \rceil$.
- Floating point with block scale (Eq. 17): $\hat v_i = s_B(-1)^{\sigma_i}2^{e_i - \beta}(1 + m_i/2^p)$.
- Logarithmic (Eq. 18): $\hat v = \mathrm{sign}(v)\, s\, 2^k$, $k = \mathrm{clip}(\lfloor \log_2(|v|/s) \rceil, k_\min, k_\max)$.
- Binary/ternary (Eq. 19): $\hat W = \alpha C$, $C_{ij} \in \{-1,+1\}$ or $\{-1,0,+1\}$.
- Complex phase (Eqs. 20-21), scalar codebook (Eq. 22), vector codebook (Eq. 23; rate $\lceil \log_2 K \rceil / d$ bits per scalar, naive codebook size $2^{bd}$), bit-plane (Eqs. 24-25): $\hat W = \sum_{j=0}^{K-1}\alpha_j B_j$, $B_j \in \{0,1\}^{m \times n}$.

**Bit-width policies (Sec. 3.5).** Static mixed precision $b_u = \pi_u(\mathbf{s}; B_\text{budget})$ (Eq. 26, p.31); runtime adaptive $b_{u,t} = \pi_u(\mathbf{c}_t; B_t)$ (Eq. 27, p.32).

**Objectives by scope (Sec. 4.2, pp.35-38; Fig. 19, p.35).**

- Weight (Eq. 28): $\min_\psi \|W - \hat W_\psi\|_F^2$.
- Linear layer (Eq. 29): $\mathcal{L}_\text{lin} = \|XW - X\hat W_\psi\|_F^2 = \mathrm{tr}(\Delta W^\top X^\top X \Delta W)$, $\Delta W = W - \hat W_\psi$. Derivation: $\|X\Delta W\|_F^2 = \mathrm{tr}((X\Delta W)^\top X\Delta W)$; so the layer Hessian proxy is $X^\top X$ (the GPTQ $H$ up to a factor 2).
- Second-order link (Eq. 30): $\Delta\mathcal{L} \approx \tfrac12 \mathrm{vec}(\Delta W)^\top H\, \mathrm{vec}(\Delta W)$ when the first-order term is negligible; $H$ may be a Fisher approximation.
- Module, attention (Eqs. 31-32): $F^\text{fp}_\text{attn}(X) = \mathrm{Concat}_h[\mathrm{softmax}(Q_hK_h^\top/\sqrt{d_h})V_h]W_O$; $\min_{\psi_\text{attn}} \sum_X \|F^\text{fp}_\text{attn}(X) - \hat F_\text{attn}(X;\psi_\text{attn})\|_F^2$.
- Transformer block (Eq. 33): $\min_{\psi_\ell}\sum_{X \in \mathcal{X}_\ell}\|B^\text{fp}_\ell(X) - \hat B_\ell(X;\psi_\ell)\|_F^2$.
- Model level (Eqs. 34-35): output distillation $\sum_x \mathcal{L}_\text{distill}(f^\text{fp}(x), \hat f_\psi(x))$ or task loss $\mathcal{L}_\text{task}(\hat f_\psi; \mathcal{D})$.

**Evaluation.** Perplexity (Eq. 36, p.49); compression ratio $S_\text{FP}/S_Q$ and effective bits/weight $8S_Q/N_W$ (Eq. 37, p.56). KV cache size $O(2LBHTd_h)$ (p.12).

## Algorithm (pseudocode)

The survey has no algorithm of its own. Its implicit procedure for classifying or designing a method (Secs. 2-5, Table 1 legend p.48):

```
describe_method(M):
  # Representation
  targets       <- subset of {W, A, KV}
  transform     <- subset of {scaling, affine(shift+scale), rotation, branch, splitting}
  granularity   <- subset of {tensor, channel, token, group}
  mapping       <- subset of {INT, FP, Log, BIN, TER, Cplx, SCB, VCB, BP}
  bits          <- one of {Fixed, S-mix, U-mix, Adaptive}
  # Optimization
  data          <- one of {None, Calib, Train}
  objective     <- subset of {Wgt, Lin, Mod, Blk, Model}
  variables     <- subset of {E (encoding), T (transform/compensation), M (model/adapter)}
  procedure     <- subset of {rule, search, upd (iterative/sequential)}
  # System
  focus         <- subset of {DI, OO, KI, HS}
```

Its description of GPTQ-style sequential second-order optimisation (p.41), which is the only algorithmic sketch relevant to PTQ work:

```
H <- X^T X from calibration inputs (+ damping; factorised for stability)
for each weight column (processed in batches/blocks):
    quantise the column
    distribute the resulting error onto the remaining unquantised columns using H^{-1}
```

## Empirical numbers (all collected from other papers; none measured by the authors unless stated)

### Table 3 (p.51): WikiText-2 PPL, weight-only, Llama models

Columns: Llama-1 7B / 13B / 30B / 65B, Llama-2 7B / 13B / 70B, Llama-3 8B / 70B. "-" = not reported.

| Method | Avg bits | 1-7B | 1-13B | 1-30B | 1-65B | 2-7B | 2-13B | 2-70B | 3-8B | 3-70B |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | - | 5.68 | 5.09 | 4.1 | 3.53 | 5.47 | 4.88 | 3.32 | 6.14 | 2.9 |
| GPTQ | 4 | 6.13 | 5.4 | 4.48 | 3.83 | 5.83 | 5.13 | 3.58 | 7.96 | - |
| GPTQ | 4.25 | 5.85 | 5.17 | 4.24 | 3.76 | 5.61 | 4.96 | 3.42 | - | - |
| AWQ | 4.25 | 5.78 | 5.21 | 4.21 | 3.67 | 5.6 | 4.97 | 3.41 | 6.54 | - |
| OmniQuant | 4.25 | 5.77 | 5.17 | 4.19 | 3.62 | 5.58 | 4.95 | 3.4 | - | - |
| QuIP# | 4 | 5.76 | 5.17 | 4.18 | 3.6 | 5.56 | 4.95 | 3.38 | - | - |
| GPTAQ | 4 | - | - | - | - | 5.54 | 4.96 | 3.4 | 6.46 | 3.35 |
| VPTQ | 4.01-4.05 | - | - | - | - | 5.64 | 4.96 | 3.39 | 6.42 | 3.15 |
| GPTVQ | 4.125 | 5.94 | 5.2 | 4.18 | 3.64 | 5.59 | 4.94 | 3.38 | 6.41 | - |
| OSTQuant | 4 | 5.81 | 5.21 | 4.19 | - | 5.64 | 4.94 | 3.41 | 6.53 | 3.19 |
| GPTQ | 3 | 8.06 | 6.76 | 5.84 | 5.06 | 8.37 | 6.44 | 4.82 | - | - |
| GPTQ | 3.25 | 6.55 | 5.47 | 4.83 | 4.55 | 6.29 | 5.31 | 3.88 | 9.58 | 5.25 |
| AWQ | 3.25 | 6.46 | 5.52 | 4.63 | 4.00 | 6.24 | 5.32 | 3.74 | 8.16 | 4.69 |
| OmniQuant | 3.25 | 6.15 | 5.44 | 4.56 | 3.94 | 6.03 | 5.28 | 3.78 | 8.27 | 4.99 |
| QuIP# | 3 | 5.98 | 5.31 | 4.36 | 3.78 | 5.79 | 5.1 | 3.56 | - | - |
| GPTAQ | 3 | - | - | - | - | 5.86 | 5.2 | 3.66 | 7.25 | 4.7 |
| VPTQ | 3.01-3.03 | - | - | - | - | 5.82 | 5.12 | 3.55 | 6.97 | 3.81 |
| GPTVQ | 3.125 | 6.32 | 5.31 | 4.38 | 3.79 | 5.83 | 5.12 | 3.58 | 7 | 4.04 |
| SliM-LLM | 3 | 6.4 | 5.48 | 4.61 | 3.99 | 6.24 | 5.26 | 3.67 | 7.16 | 4.08 |
| EfficientQAT | 3.15 | - | - | - | - | 5.72 | 5.12 | 3.61 | 7.09 | 4.21 |
| GPTQ | 2.25 | 44.01 | 15.6 | 10.92 | 9.51 | 36.77 | 28.14 | - | - | - |
| OmniQuant | 2 | 15.47 | 13.20 | 8.71 | 7.58 | 37.37 | 17.20 | 7.81 | - | - |
| QuIP | 2 | 29.74 | 12.48 | 11.57 | 7.83 | 27.12 | 10.09 | 6.33 | 84.97 | 13.03 |
| QuIP# | 2 | 6.86 | 5.97 | 5.02 | 4.36 | 6.66 | 5.74 | 4.16 | 9.40 | - |
| PB-LLM | 2 | 24.61 | 17.73 | 12.65 | 7.85 | 25.37 | 49.81 | - | 44.12 | 11.68 |
| GPTAQ | 2 | - | - | - | - | 9.02 | 7.72 | 5.18 | 13.4 | 10.7 |
| EfficientQAT | 2.15 | - | - | - | - | 7.19 | 6.08 | 4.61 | 9.80 | 6.38 |
| GPTVQ | 2.125 | 9.64 | 6.58 | 5.63 | 4.91 | 7.18 | 6.07 | 4.44 | 9.94 | 6.59 |
| SliM-LLM | 2 | 14.58 | 8.87 | 7.33 | 5.9 | 16.01 | 9.41 | 6.28 | 39.66 | 9.46 |
| LeanQuant | 2.01 | 15.65 | 9.64 | 7.34 | 6.80 | 15.51 | 10.06 | 6.35 | - | - |
| AffineQuant | 2.25 | 13.51 | 7.22 | 6.49 | - | 10.87 | 7.64 | - | - | - |

Rows in Table 3 that I did not copy above (present in the PDF, p.51): QuIP 4-bit and 3-bit, SqueezeLLM (4.05, 3.02), SpQR (4.63-4.71, 3.89-3.96), LeanQuant (4.04-4.05, 3.02), AffineQuant (4.25, 3.25), CMPQ (4, 3), LQER (4.25).

### Table 4 (p.52): WikiText-2 PPL, joint weight-activation, Llama models (same columns)

| Method | Bits | 1-7B | 1-13B | 1-30B | 1-65B | 2-7B | 2-13B | 2-70B | 3-8B | 3-70B |
|---|---|---|---|---|---|---|---|---|---|---|
| FP16/BF16 | - | 5.68 | 5.09 | 4.10 | 3.53 | 5.47 | 4.88 | 3.31 | 6.14 | 2.86 |
| SmoothQuant | W4A4 | 22.62 | 33.98 | 109.85 | 88.89 | 83.12 | 29.82 | 26.01 | 2.0e2 | 9.60 |
| OmniQuant | W4A4 | 11.26 | 10.87 | 10.33 | 9.17 | 14.26 | 12.30 | 11.54 | 1.5e2 | - |
| AffineQuant | W4A4 | 10.28 | 10.32 | 9.35 | - | 12.69 | 11.45 | - | 2.1e3 | - |
| QLLM | W4A4 | 9.65 | 8.41 | 8.37 | 6.87 | 11.75 | 9.09 | 7.00 | - | - |
| Atom | W4A4 | 6.16 | 5.46 | 4.54 | 3.89 | 6.03 | 5.27 | 3.68 | 7.57 | - |
| DuQuant | W4A4 | 6.40 | 5.65 | 4.72 | 4.13 | 6.28 | 5.42 | 3.79 | 8.56 | 4.9 |
| QuaRot | W4A4 | 6.06 | 5.40 | 4.44 | - | 6.10 | 5.40 | 3.79 | 8.16 | 6.66 |
| PrefixQuant-O1 | W4A4(KV4) | - | - | - | - | 5.93 | 5.24 | 3.62 | 7.26 | 4.16 |
| BASE-Q | W4A4(KV4) | - | - | - | - | 5.85 | 5.19 | 3.59 | 7.12 | 4.06 |
| FlatQuant | W4A4 | - | - | - | - | 5.78 | 5.11 | 3.54 | 6.90 | 3.77 |
| SpinQuant | W4A4 | 6.12 | 5.39 | 4.55 | - | 5.9 | 5.3 | 3.8 | 7.3 | 5.11 |
| OSTQuant | W4A4 | 6.04 | 5.40 | 4.43 | - | 5.60 | 5.14 | 3.57 | 7.24 | 3.97 |
| DuQuant | W6A6 | 5.73 | 5.13 | 4.14 | 3.57 | 5.53 | 4.92 | 3.35 | 6.27 | - |
| SmoothQuant | W6A6 | 6.03 | 5.42 | 4.55 | 3.88 | 6.20 | 5.18 | 3.69 | 7.07 | - |

Other Table 4 rows not copied: RUQuant, OS+, QUIK-4B, DFRot, LRQuant, SliderQuant, I-LLM, ZeroQAT at W4A4; OmniQuant, QLLM, RUQuant, OS+, I-LLM, ZeroQAT at W6A6.

### Other numbers

- Fig. 1 (p.2): DeepSeek-V3 weights about 1.34 TB at 16-bit (16 x H200) vs about 367 GB at "MoE W4A8 + Dense W8A8 + KV8" (4 x H200); KV memory at 128K, BS=64: 549.12 GiB vs 274.56 GiB; output throughput at BS=64: 777.91 vs 1213.24 token/s. Kimi K2 16-bit weights about 2.08 TB (p.2 text).
- p.2: for a >500B-parameter model the KV cache can reach about 3 TB at batch 512, context 2,048, about 3x the 16-bit weights (cites [185]).
- Fig. 6 (p.11), Llama-3.1-8B distributions: weights std 0.0153, p99|x| 0.0498, max|x| 0.225, kurtosis 7.7; activations std 0.92, p99 2.09, max 324, kurtosis 79840.2; K (post-RoPE) std 1.88, p99 6.75, max 28.9, kurt 12.4; V std 0.329, p99 1.08, max 5.75, kurt 11.0. Which layer/tensor is not stated.
- Fig. 5 (p.10): Llama-3.1-8B, prefill 4K tokens batch 8, decode 4K cached context batch 32, BF16 vs W4/A8/KV4. Bar values not recoverable from text.
- Fig. 20 (p.42): A100 vs H100: FP16 312 vs 989.5 TFLOPS, INT8 624 vs 1,979 TOPS, memory bandwidth 2.039 vs 3.35 TB/s; KV space holding actual tokens: Orca(Max) 20.4%, Orca(Pow2) 26.8%, Orca(Oracle) 38.2%, vLLM 96.3%.
- Sec. 7.1.1 (pp.56-57): Apple on-device ~3B model, QAT to average 2 bits/weight; Meta Llama 3.2 1B/3B with QAT + SpinQuant, W4 group-wise + A8 dynamic: file size about -56%, runtime memory about -41%, decode 2.5x, prefill 4.2x on OnePlus 12; Gemma 3 27B 54 GB BF16 -> 14.1 GB INT4; bitnet.cpp up to 6.25x over full precision, 2.32x over low-bit baselines; Nemotron 3 Ultra NVFP4 1,121 GB -> 352.3 GB (about 3.2x); Cloudflare Kimi K2.6 FP8 KV cache: 2,192 tok/s at concurrency 64 vs BF16 1,558 tok/s at concurrency 32 (OOM at 64), about +41% peak throughput, -30% cost/token, BF16 slightly faster at matched lower concurrency; GLM 5.2 705 GB FP8 -> 421 GB INT4, INT4 for decode but FP8 for prefill.
- Sec. 7.2 (pp.59-60): DeepSeek-V3 FP8 training, 14.8T tokens, 2.788M H800 GPU hours; NVFP4 training throughput 1.59x BF16 (Llama 3 8B, GB200) and 1.31x-1.73x FP8; QLoRA fine-tunes 65B on one 48 GB GPU; NeMo RL GRPO on Llama 3.1 8B Instruct: end-to-end FP8 0.613 vs BF16 0.616 validation accuracy, FP8 only for generation 0.586, throughput +15%.

## Calibration setup and calibration sensitivity

- **The survey states no calibration dataset, sample count or sequence length for any number in Tables 3 and 4.** Results are "collected from the original papers or subsequent studies" (p.49). Calibration setups therefore differ across rows and are not normalised. This is the main weakness for anyone using these tables as a comparison.
- Sec. 4.1.2 (p.34): calibration data are used for activation ranges, clipping thresholds, input second-moment matrices / Hessians, saliency scores, reconstruction targets and KV statistics. "relatively few sequences can already reveal important activation statistics" (p.34). Effectiveness depends on coverage of the deployment distribution: sequence length, prompt domain, modality, rare outlier behaviour (p.34).
- Sec. 8.4 (pp.63-64) is the calibration-sensitivity discussion. Claims, all by citation and without numbers: benchmarks examine generalisation across datasets and domains [142, Liu et al. 2024, arXiv 2406.12928]; studies of reasoning [138, Liu et al. 2025, arXiv 2504.04823] and multilingual models [38, Chimoto et al., EACL 2026] show that the benefit of changing calibration data depends on the quantization algorithm. The survey proposes distinguishing content diversity (domain, language, task) from coverage of the numerical statistics the algorithm actually uses (activation ranges, outlier patterns, second-order statistics), and proposes fixed-token-budget controlled comparisons varying domain mix, sequence length and statistical diversity, with repeated calibration draws.
- Related calibration-data methods named: RECAP [197] puts historical context into calibration for reasoning models (p.61); OnQ [301] distils on trajectories generated by the quantized model itself (p.60); LLM-QAT uses teacher-generated sequences (p.34); DartQuant reduces calibration and memory cost of learned rotations (p.15); ZeroQ synthetic inputs (p.34).
- No-input methods (HQQ, RTN, TurboQuant, NF4) are presented as avoiding calibration-set dependence at the cost of not observing activation statistics (pp.33-34).

## Differences at 2, 3 and 4 bits

- Text (pp.49-50): at about 4 bits many methods are close to FP, W4A16 is "a practical deployment option"; 3 bits retains "relatively low perplexity with suitable methods"; at about 2 bits degradation is pronounced and "the gap between methods widens substantially". Fixed 4-bit is said to be a favourable trade-off per the k-bit scaling-law study [52] (p.30).
- Numbers from Table 3 (p.51), Llama-2-7B, FP 5.47: 4-bit spread across listed methods is 5.54 (GPTAQ) to 5.83 (GPTQ, 4 bits no groups); 3-bit spread 5.72 (EfficientQAT 3.15) / 5.79 (QuIP# 3) to 8.37 (GPTQ 3); 2-bit spread 6.66 (QuIP# 2) to 37.37 (OmniQuant 2).
- Llama-3-8B (FP 6.14) is harder than Llama-2-7B at every width: GPTQ 4-bit 7.96, AWQ 4.25-bit 6.54; GPTQ 3.25-bit 9.58, VPTQ 6.97; at 2 bits QuIP 84.97, SliM-LLM 39.66, PB-LLM 44.12, versus QuIP# 9.40, EfficientQAT 9.80, GPTVQ 9.94.
- At 2 bits the best scalar PTQ entry in the table that is a GPTQ-family method is GPTAQ: 9.02 / 7.72 / 5.18 (Llama-2 7B/13B/70B), 13.4 (3-8B), 10.7 (3-70B). Vector-codebook methods (QuIP# 6.66, GPTVQ 7.18 at 2.125) and QAT (EfficientQAT 7.19 at 2.15) beat it on Llama-2-7B. The survey reads this as "richer encodings" and "parameter optimization" being complementary (p.50).
- Group-size effect visible in GPTQ rows: 4 bits 5.83 vs 4.25 bits 5.61 (Llama-2-7B); 3 bits 8.37 vs 3.25 bits 6.29. The 0.25-bit overhead entries are presumably group-wise with per-group metadata; the survey does not say so explicitly [FROM MEMORY: 0.25 bit corresponds to group size 128 in common GPTQ/AWQ setups].
- Joint W/A (Table 4, p.52): W6A6 is near FP for several methods; at W4A4 rotation and learned-transform methods (QuaRot, SpinQuant, OSTQuant, FlatQuant, BASE-Q) are close to FP on Llama-2 while scaling-only methods (SmoothQuant, OmniQuant, AffineQuant) collapse, e.g. Llama-3-8B: 2.0e2, 1.5e2, 2.1e3 versus FlatQuant 6.90.
- The tables have no 2-bit or 3-bit joint W/A rows.

## Cross-layer / cross-block error interaction and propagation

The survey treats this only qualitatively, via the "evaluation scope" axis (Sec. 4.2, Fig. 19 p.35):

- Weight-only objective ignores how perturbations interact with activations (p.36).
- Linear-layer objective uses $X^\top X$ but treats each matrix product independently (p.36).
- Module scope: Q and K perturbations jointly change attention probabilities, which determine how V errors reach the module output (p.37). APTQ, BoA and TurboBoA are placed here. **TurboBoA is described as adding "compensation for errors propagated from preceding quantized layers"** together with joint quantization of several output channels and attention-aware grid refinement (p.37). This is the only explicit statement on inter-layer error propagation for GPTQ-family methods.
- Block scope: captures interactions among projections, nonlinearities, normalisation and residual paths; BRECQ is cited as balancing cross-layer dependency modelling against generalisation under limited calibration data (p.37). OmniQuant, ZeroQuant LKD, EfficientQAT block stage placed here.
- Model scope: output distillation or task loss; the evaluation scope is distinct from which variables are trainable (p.38, p.40).
- Table 1 lists GPTAQ [124] ("Efficient Finetuning-Free Quantization for Asymmetric Calibration", ICML 2025) as W/A, rot., Wgt./Lin. objective (p.48) and ResComp [120] ("Rethinking Residual Errors in Compensation-based LLM Quantization", ICLR 2026) as W/A/KV, rot., Wgt./Lin. (p.48); Fig. 2 (p.3) labels ResComp "Compensation-aware". Neither is discussed in the text beyond a citation of [124] among integer-grid improvements (p.22). The survey does not explain asymmetric calibration (quantized-input vs FP-input mismatch).
- Temporal propagation: KV-cache quantization errors persist and are reused across decoding steps (p.13); in autoregressive reasoning, earlier perturbed outputs become context, and quantized models may emit more reasoning tokens even at preserved accuracy [128, 138] (p.60). Sec. 8.1 poses the open question of which perturbations are corrected by later computation and which persistently redirect generation, and says the answer decides "when local reconstruction objectives are sufficient and when sequence-level optimization is needed" (p.61).
- No equation or experiment in the survey quantifies cross-layer error accumulation.

## Compute cost

- No preparation-time or memory numbers for any PTQ method are reported. Sec. 6.3 (p.56) only says preparation time, peak memory, calibration-data size and hardware should be reported separately; Table 2 (p.50) lists "Quantization time" and "Peak preparation memory" as metrics.
- Qualitative: second-order methods need extra memory and compute to collect, store and process curvature (p.41); candidate-search cost scales with candidates times evaluation cost (p.41); gradient methods scale with trainable parameters, steps and backprop scope (p.41).

## Hidden assumptions and implementation details worth noting

- Row-vector convention $Y = XW$ throughout; "output channel" and "input channel" statements must be transposed when comparing with GPTQ-style code.
- "Avg bits" in Table 3 is "effective bits per weight when reported" (caption, p.51); definitions vary by source (group metadata, sparse outliers, codebooks). SpQR entries are 4.63-4.71 and 3.89-3.96 bits but sit in the "4-bit" and "3-bit" blocks.
- Table 1 labels are the authors' judgement ("A dash denotes no assigned label"). Some are debatable: GPTQ's system focus is "KI"; RPTQ's transformation is "rot." (it is a channel permutation, which the survey classes under rotation, p.15); QuIP is "sc./rot.".
- GPTQ is described as using "uniform asymmetric quantization with separate parameters for each output channel in its standard experimental setting" (p.19).
- Storage precision is distinct from arithmetic precision (W4A16 decodes to FP16 before MMA; pp.42, 45). KV storage precision does not determine the arithmetic used to consume it (p.44).
- Shifting is harder to deploy than scaling because the additive term must be absorbed by the surrounding graph (p.14). Weight-side rotations fold offline; activation/KV-side ones may need online execution (p.16).

## Findings buried late in the paper (no appendix exists)

- Safety: quantization can weaken safety alignment [27], even when perplexity stays low [249] (p.54).
- Mixed stage precision in production: Cloudflare uses INT4 for decode but FP8 for prefill on GLM 5.2 (p.57). BF16 is slightly faster than FP8-KV at matched low concurrency; the gain is capacity, not speed (p.57).
- RL: FP8 only at rollout gives 0.586 vs 0.613 end-to-end FP8 (p.60), i.e. train/generate precision mismatch hurts more than low precision itself.
- Meta's 2.5x/4.2x and Gemma 3n's 13x figures are attributed to combined effects, not quantization alone (pp.57-58).

## Contradictions / inconsistencies stated or visible in the paper

- The paper itself states few contradictions with other work. It positions itself against prior surveys [68, 69, 109, 137, 245, 308] as complementary rather than contradicting (pp.3, 5).
- Internal inconsistency: FP baselines differ between Table 3 (Llama-2-70B 3.32, Llama-3-70B 2.9; p.51) and Table 4 (3.31, 2.86; p.52).
- Fig. 1 caption says "4-bit quantization theoretically reduces weight storage ... by 4x compared with FP16", while the figure's case study (1.34 TB -> 367 GB) is about 3.65x because dense layers stay W8.
- p.2 says DeepSeek-V3 is "approximately 3.8x" GPT-3 (671/175 = 3.83, fine) and Kimi K2 5.9x (1040/175 = 5.94, fine).
- Fig. 1 and Sec. 7 cite 2026 models (DeepSeek-V4-Pro 1.6T, Kimi K2.6, GLM 5.2, Nemotron 3 Ultra, Gemma 4) from vendor posts; unverified here.
- The claim that vector quantization shows "clear advantages over several scalar baselines" at 2 bits (p.50) mixes PTQ-with-finetuning methods (QuIP# uses block and model-level objectives per Table 1) with pure layer-wise PTQ, which the survey does not flag.

## Limitations and open questions

Limitations of the survey (my reading):
- Tables 3-4 are uncontrolled collations: differing calibration sets, sample counts, sequence lengths, group sizes, fine-tuning stages and evaluation context lengths. Only WikiText-2 PPL is tabulated; no C4, no task accuracy, no runtime.
- No treatment of calibration sample count or sequence length as a variable, and no quantitative treatment of error accumulation across layers.
- GPTQ-family follow-ups (GPTAQ, ResComp, BoA, TurboBoA, Two-Stage GO, GuidedQuant) appear mostly as Table 1 rows and one-line mentions.
- No appendix, no reproduction, no code for the collated tables beyond the awesome-list repository.

Open questions the authors pose (Sec. 8, pp.60-64, bold in the PDF):
1. Which quantization perturbations are tolerated or corrected by later reasoning, and which cause persistent changes in reasoning paths that raise errors or generation cost? (8.1)
2. How can KV-cache quantization preserve information rarely used in intermediate steps but critical later? (8.2)
3. Which accuracy gains depend on representational complexity (fine groups, codebooks, outlier retention, branches), and which survive in execution-friendly forms? (8.3)
4. Under a limited calibration budget, what information can calibration data capture to preserve capabilities on inputs not represented in that data? Should the next unit of budget go to more samples, longer sequences, or under-represented input types? (8.4)

## Usefulness for the PTQ chapter

- Good source for a taxonomy figure and for the "evaluation scope" framing (weight / layer / module / block / model).
- Table 3 is a convenient cross-check of 2/3/4-bit WikiText-2 numbers but must be traced to primary sources before use.
- Sec. 8.4 gives citations for calibration sensitivity ([38], [138], [142], [197]) but no evidence of its own.
