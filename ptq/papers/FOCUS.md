# FOCUS: FP4 Optimization via Coupled-Relaxation and Dual-Granularity Scaling

- **PDF**: `ptq/inbox/pdf/FOCUS.pdf` (9 pages; the title on p.1 matches the paper named in the task)
- **Authors (p.1)**: Xianglong Yan (1; equal contribution; work done during an internship at Tencent), Hong Liu (2; equal contribution), Chengzhu Bao (1), Tianao Zhang (1), Guanghua Yu (2), Jianchen Zhu (2), Yulun Zhang (1; corresponding author)
- **Affiliations (p.1)**: 1 Shanghai Jiao Tong University; 2 Tencent. A Tencent Hy logo is printed above the title (visible only in the rendered page).
- **Venue / status**: no venue is printed; arXiv preprint. The two-column layout and author-year reference style resemble the AAAI author kit; that is my inference from the rendered pages, not a statement in the PDF.
- **arXiv stamp (p.1 margin)**: arXiv:2608.01847v1 [cs.AI], 3 Aug 2026
- **Code (p.1, abstract)**: https://github.com/tencent/AngelSlim, announced in the future tense (code and quantized models to be released there). Not checked.

## Read coverage

- 9 pages total (page count confirmed on `ptq/inbox/pdf/FOCUS.pdf` with pypdf).
- pp.1-7 (all main text, Eq. 1-8, Tables 1-6, Figures 1-4) read in full, both from the page-marked text `ptq/inbox/text/FOCUS.txt` and from the rendered chunks `p001-003.pdf`, `p004-006.pdf`, `p007-009.pdf`. Every equation, table and figure was checked on the rendered page.
- pp.8-9 are references; skimmed, used only to identify cited works.
- **The PDF has no appendix.** It ends with the reference list on p.9, yet the main text sends the reader to an appendix four times, each time as "(see Appendix)" (FOCUS, p.4 once and p.5 three times). Four claims therefore have no evidence in this PDF; they are listed under Limitations.
- Nothing was lost from plots. Figure 1 is the only data figure and its ten bar values are printed on the bars; all ten equal (method Avg.) / (FP16 Avg.) from Table 1 to one decimal (my check). Figures 2-4 are schematics.
- Table numbers were cross-checked three ways: text extraction, rendered page, and my recomputation of every Avg. cell from the five task columns (all 55 rows of Tables 1-2 agree to rounding). The tables as typed in this note were then compared by script, cell by cell, with the text extraction (Figure 1 and Tables 1-6 all match). Bold (best) marks in Tables 1, 2, 4, 5 were verified from font names in the PDF content stream, underlines (second best) in Tables 1-2 from rule positions.
- [FROM MEMORY] marks anything not in the PDF. (mine) marks my own derivation, arithmetic or reading.
- [verifier] marks a passage added or changed by the independent verification pass. That pass read all 9 pages in full, pp.8-9 included, from the page-marked text and the three rendered chunks, and rebuilt the bold and underline marks of Tables 1-5 from the PDF content stream. See the Verification log at the end.

## Core problem

FP4 microscaling formats store each value as a 4-bit E2M1 float and share one low-precision scale per small block: 32 values with an E8M0 (power-of-two) scale in MXFP4, 16 values with an E4M3 scale in NVFP4 (p.1, p.3). They have native accelerator support and are aimed at W4A4 inference (p.1), but accuracy drops: on Qwen3-4B, RTN keeps 96.1% (NVFP4) and 91.4% (MXFP4) of the FP16 zero-shot average (Figure 1, p.1).

What the authors say goes wrong (pp.1-2, p.4):

- The block scale is the critical parameter, but it must be stored in a low-precision format, so its search space is discrete (p.2).
- Existing scale methods are rule-based and layer-local: absmax, MSE search in MR-GPTQ, or modified max-mapping rules in Four Over Six and Chhugani et al.; none uses the task loss (p.4). Transform-based methods are stronger but need online Hadamard operations that inference frameworks must be adapted for (p.1).
- All of them use one value twice: to divide before rounding to FP4 codes (quantization scale $S^q$) and to multiply back (dequantization scale $S^{dq}$). Only $S^{dq}$ is stored and used at inference. $S^q$ is used offline and thrown away, so it need not obey the stored format or the block size (p.2, Figure 2).

Claimed fix (pp.2-5): freeze the weights and learn the block scales end to end by distillation from the FP16 model, with a straight-through estimator through the scale rounding (the baseline). Then give $S^q$ an extra continuous multiplier per block (CRS) and per 8-element sub-block (DGS). The multipliers are discarded after training, so the shipped model is ordinary MXFP4/NVFP4 with no added inference cost (p.5, Figure 3d).

## Mathematics

The paper has eight numbered equations and no theorem, lemma or bound. The training loss is named but never written out.

### Formats and default scales (Preliminaries, p.3)

A tensor $X$ is split into blocks $X_i$ of size $B$. Quantize and dequantize (Eq. 1):

$$\bar X_i = Q_{\mathrm{E2M1}}(X_i / S_i), \qquad \hat X_i = \bar X_i \cdot S_i$$

$Q_{\mathrm{E2M1}}$ rounds each element to the nearest E2M1 value; $S_i$ is the effective per-block scale. [FROM MEMORY] The E2M1 magnitudes are $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$; the paper prints only the maximum, $M_{\mathrm{FP4}} = 6$. [verifier: the same set is printed in the MR-GPTQ paper, its p.3, per `MicroscalingFP4.md` and its text dump.]

NVFP4, $B = 16$, a tensor-wide FP32 scale $\alpha$ and a per-block E4M3 scale $\Delta_i$ (Eq. 2; the third relation below is not inside the numbered equation, it is in the sentence after it [verifier]):

$$\alpha = \frac{\max(|X|)}{M_{\mathrm{FP4}}\cdot M_{\mathrm{FP8}}}, \qquad \Delta_i = Q_{\mathrm{E4M3}}\!\left(\frac{\max(|X_i|)}{\alpha\cdot M_{\mathrm{FP4}}}\right), \qquad S_i = \alpha\cdot\Delta_i$$

with $M_{\mathrm{FP4}} = 6$ and $M_{\mathrm{FP8}} = 448$.

MXFP4, $B = 32$, one E8M0 scale per block, a pure power of two (Eq. 3):

$$S_i = Q_{\mathrm{E8M0}}\big(\max(|X_i|)/M_{\mathrm{FP4}}\big)$$

$Q_{\mathrm{E8M0}}$ is described as rounding to the nearest power of two, with ceiling noted as the usual practice (p.3). Which of the two the experiments use is not stated.

### End-to-end scale-learning baseline (pp.3-4)

Weights are frozen. Each learnable block scale has a full-precision latent copy $S_i^{\mathrm{fp}}$ (the paper says FP16), initialized by absmax and rounded to the stored format in every forward pass (Eq. 4; the numbered equation is the first relation, the two formats are named in the sentence after it [verifier]):

$$S_i = Q_{\mathrm{fmt}}\big(S_i^{\mathrm{fp}}\big), \qquad \mathrm{fmt}\in\{\mathrm{E4M3},\ \mathrm{E8M0}\}$$

For NVFP4, $\alpha$ is frozen and only $\Delta_i$ is learned; for MXFP4, $S_i$ is the only scale. STE is applied to every non-differentiable operation. Activation quantization stays dynamic, with no learned parameters. The loss is a knowledge-distillation loss following OSTQuant (p.4).

Rewriting Eq. 1 to separate the two roles of the scale (Eq. 5):

$$\bar W_i = Q_{\mathrm{E2M1}}\big(W_i / S_i^{q}\big), \qquad \hat W_i = \bar W_i\cdot S_i^{dq}$$

The baseline enforces $S_i^{q} = S_i^{dq} = Q_{\mathrm{fmt}}(S_i^{\mathrm{fp}})$. The paper's point: $S^{q}$ is restricted in precision (same discrete format) and in granularity (same block size) for no hardware reason (p.4).

### Coupled-Relaxation Scaling, CRS (p.4)

A learnable full-precision coefficient $c_i$ per block, initialized to 1 (Eq. 6, Eq. 7):

$$S_i^{q} = S_i^{dq}\cdot c_i, \quad S_i^{dq} = Q_{\mathrm{fmt}}\big(S_i^{\mathrm{fp}}\big); \qquad \bar W_i = Q_{\mathrm{E2M1}}\big(W_i / S_i^{q}\big), \quad \hat W_i = \bar W_i\cdot S_i^{dq}$$

$c_i = 1$ reproduces the baseline. The authors report that making $S^q$ a fully independent parameter trains unstably because the two scales get conflicting gradients and oscillate; the evidence is in the missing appendix (p.4). They accept that quantization and dequantization are no longer inverse scalings, arguing that end-to-end accuracy is the goal (p.4).

### Dual-Granularity Scaling, DGS (pp.4-5)

Each hardware block is cut into $K$ equal sub-blocks $W_i^k$, each with its own coefficient $c_i^k$ (initialized to 1); the stored scale stays shared by the whole block (Eq. 8, p.5):

$$\bar W_i^{k} = Q_{\mathrm{E2M1}}\!\left(\frac{W_i^{k}}{S_i^{dq}\cdot c_i^{k}}\right), \qquad \hat W_i^{k} = \bar W_i^{k}\cdot S_i^{dq}$$

Sub-block size is 8 for both formats, so $K = 4$ (MXFP4) and $K = 2$ (NVFP4); $K = 1$ is CRS (p.5, Figure 4).

### Training objective

Not written as an equation. The text gives: a frozen FP16 teacher, an FP4 student with weight and activation quantizers, a KL loss between them (Figure 3a, p.3), specifically the KL-Top loss of OSTQuant with $k = 1000$ (p.5). My formalization:

$$\min_{\{S_i^{\mathrm{fp}}\},\{c_i^{k}\}}\ \mathbb{E}_{x\sim\mathcal{D}_{\mathrm{cal}}}\ \mathcal{L}_{\mathrm{KL\text{-}Top}}\Big(f_{\mathrm{FP16}}(x),\ f_{\mathrm{FP4}}\big(x;\ \{Q_{\mathrm{fmt}}(S_i^{\mathrm{fp}})\},\{c_i^{k}\}\big)\Big)$$

[FROM MEMORY] KL-Top restricts the KL divergence to the teacher's top-$k$ logits at each position, $\mathrm{KL}\big(\mathrm{softmax}(z^{\mathrm{fp}}_t[\mathcal{I}_t])\,\|\,\mathrm{softmax}(z^{q}_t[\mathcal{I}_t])\big)$ with $\mathcal{I}_t$ the top-$k$ indices of $z^{\mathrm{fp}}_t$. To be checked against OSTQuant and the released code.

### Steps the paper skips (all mine)

**1. What the default scales do to a block.** Substituting $\alpha$ into Eq. 2 gives $\Delta_i = Q_{\mathrm{E4M3}}(M_{\mathrm{FP8}}\,\rho_i)$ with $\rho_i = \max|X_i| / \max|X| \in (0, 1]$. Before rounding, $S_i = \max|X_i| / 6$: each block's largest element maps to the top code 6, and the block holding the tensor maximum gets $\Delta_i = 448$ exactly. E4M3 rounding moves $S_i$ by at most about 1/16 relative for normal values [FROM MEMORY: 3 mantissa bits, 8 steps per binade], so the block maximum lands in about $[5.67, 6.38]$ grid units [verifier: was $[5.65, 6.4]$; nearest rounding between adjacent values $g$ and $1.125g$ gives $6\cdot1.0625/1.125$ and $6\cdot1.0625$]. For MXFP4, $S_i = 2^{k}$. With ceiling, $k = \lceil\log_2(\max|X_i|/6)\rceil$ and the block maximum lands in $(3, 6]$: no clipping, but up to half of the code range is idle. With nearest rounding it lands in $(6/\sqrt2,\ 6\sqrt2] \approx (4.24, 8.49]$ if nearest is taken in the log domain, or in $(4.5, 9]$ if taken in the linear domain, and anything above 6 is clipped. The stored scale can thus be off from absmax by a factor of up to 2 (ceiling) or about 1.4 to 1.5 (nearest), against about 6% for E4M3. That is the arithmetic behind the paper's remark that the MXFP4 scale is coarser (p.3), and it is consistent with the RTN gap between formats (Qwen3-4B Wiki2 18.60 vs 13.88, Table 1).

**2. What $c$ does: it scales rounding thresholds, and it cannot lower weight error.** Let $u = w / S_i^{dq}$ and let $G$ be the E2M1 value set. Eq. 8 gives $\hat w / S_i^{dq} = Q_{\mathrm{E2M1}}(u / c)$. The output levels are still $G$; only the decision boundaries move. The boundary between adjacent levels $g_j < g_{j+1}$ sits at $u = c\,(g_j + g_{j+1})/2$ instead of $(g_j + g_{j+1})/2$. So $c > 1$ pushes every boundary outward (more weights round toward zero) and $c < 1$ pulls them inward (more round away from zero, more reach the top code). CRS has one such knob per block, DGS one per 8 weights; this matches the paper's description of DGS as adjusting rounding boundaries per sub-block (p.5).

Since $Q_{\mathrm{E2M1}}(u)$ is the element of $G$ nearest to $u$ (p.3) and $Q_{\mathrm{E2M1}}(u/c) \in G$,

$$\big|u - Q_{\mathrm{E2M1}}(u/c)\big| \ \ge\ \big|u - Q_{\mathrm{E2M1}}(u)\big| \qquad \text{for every } u \text{ and every } c > 0 .$$

For a fixed stored scale, $c = 1$ therefore minimizes $\lVert W_i - \hat W_i\rVert$ elementwise, and any $c \ne 1$ keeps or raises weight-space error. CRS/DGS cannot work by reconstructing weights better; whatever they gain comes from loss-aware rounding, the AdaRound mechanism, with one multiplicative degree of freedom per (sub-)block instead of one bit per weight. They also cannot recover range or resolution lost to a badly placed $S^{dq}$, because the reconstruction levels $S^{dq}\cdot G$ do not depend on $c$.

**3. STE gradients, and why the multiplicative tie matters.** Assume the STE sets the derivative of $Q_{\mathrm{E2M1}}$ and $Q_{\mathrm{fmt}}$ to 1 (the paper does not say how saturated elements are treated). For one element, with $v = w / (S^{dq} c)$ and $\hat w = S^{dq} Q(v)$, the product rule with $\partial v/\partial S^{dq} = -v/S^{dq}$ and $\partial v/\partial c = -v/c$ gives

$$\frac{\partial \hat w}{\partial S^{dq}} = Q(v) - v, \qquad \frac{\partial \hat w}{\partial c} = -\frac{w}{c^{2}} = -\frac{S^{dq}\,v}{c}.$$

- The stored scale sees the rounding residual $Q(v) - v$, at most half a grid step for unsaturated elements, the same form as in the coupled baseline ($c \equiv 1$). [FROM MEMORY: this is the LSQ step-size gradient.]
- The coefficient sees $-w/c^{2}$. Summed over a sub-block, $\partial\mathcal{L}/\partial c_i^{k} = -(c_i^{k})^{-2}\,\langle \nabla_{\hat W_i^{k}}\mathcal{L},\ W_i^{k}\rangle$. In the STE surrogate $\hat W_i^{k} \approx W_i^{k}/c_i^{k}$, so $c$ acts like a learnable gain $1/c$ on the sub-block, realized only through rounding decisions.
- Full decoupling ($S^{q}$ a free parameter): $\partial\hat w/\partial S^{dq} = Q(v)$ and $\partial\hat w/\partial S^{q} = -(S^{dq}/S^{q})\,v$. At $S^{q} = S^{dq}$ these are two large, nearly cancelling terms (each up to 6 in magnitude) whose sum is the small residual $Q(v) - v$. To first order the reconstruction depends only on the ratio $S^{dq}/S^{q}$, so the common-mode direction is nearly flat (only the small residual acts along it), while an optimizer with per-parameter normalization moves both scales at full step size. CRS's coordinates $(S^{dq}, c)$ are exactly common mode and ratio, which separates the small signal from the large one.
- $S^{dq} = Q_{\mathrm{fmt}}(\cdot)$ is discrete. When its latent crosses a rounding boundary, $S^{dq}$ jumps by a factor of 2 under E8M0 (roughly 7-13% under E4M3 [FROM MEMORY: 8 mantissa steps per binade]). Decoupled, the codes $Q(w/S^{q})$ stay put, so every reconstructed weight in the block jumps by that factor. Under Eq. 6, $S^{q}$ jumps with it, the codes are recomputed, and $\hat w \approx w/c$ before and after.

These two points are my explanation for the instability reported on p.4. They predict that full decoupling is much less stable on MXFP4 than on NVFP4. The paper's own evidence is not in the PDF.

**4. Counts.** For a weight tensor with $N$ elements the learnable scalars are $N/32 + N/8 = 5N/32 \approx 0.156N$ (MXFP4) and $N/16 + N/8 = 3N/16 \approx 0.188N$ (NVFP4); CRS alone needs $N/16$ and $N/8$, the baseline $N/32$ and $N/16$. That is one learnable scalar per 5 to 6 weights: far more than OmniQuant-style clipping parameters (a pair per channel or group), and about a sixth of AdaRound's one per weight [not in this PDF; per `OmniQuant.md` and `AdaRound.md`] [verifier]. Storage is unchanged by FOCUS: $4 + 8/32 = 4.25$ bits per weight for MXFP4 and $4 + 8/16 = 4.5$ for NVFP4 plus one FP32 per tensor, from the block sizes and 8-bit scales on pp.1-3. The paper never states effective bits.

## Algorithm

There is no algorithm box. Reconstructed from pp.3-5 and Figure 3 (p.3):

```
input: frozen FP16 model, format fmt (MXFP4: B=32, scale E8M0 | NVFP4: B=16, scale E4M3, FP32 alpha),
       sub-block size 8 (K = B/8), calibration set of 1,248 sequences x 2,048 tokens (WikiText2 train)

init, for every linear-layer weight tensor W:
    MXFP4: S_fp[i] <- max|W_i| / 6                         # absmax, Eq. 3 before rounding
    NVFP4: alpha <- max|W| / (6 * 448), frozen;  D_fp[i] <- max|W_i| / (alpha * 6)    # Eq. 2
    c[i][k] <- 1 for every sub-block k of every block i

student forward (every step):
    S_dq[i]    <- Q_fmt(S_fp[i])        (NVFP4: alpha * Q_E4M3(D_fp[i]))     # STE, Eq. 4 / 6
    S_q[i][k]  <- S_dq[i] * c[i][k]                                           # Eq. 6 / 8
    Wbar[i][k] <- Q_E2M1(W[i][k] / S_q[i][k])                                 # STE, Eq. 8
    What[i][k] <- Wbar[i][k] * S_dq[i]
    activations of the linear layers: FP4, quantized dynamically, nothing learned   # p.4, p.5, Fig. 3a

loss: KL-Top (k = 1000) between FP16 teacher and FP4 student outputs          # p.5
optimizer: AdamW, constant lr, 1 epoch, global batch size 32                  # p.5
    MXFP4: lr 2e-2 for scales, 5e-2 for c;   NVFP4: lr 5e-3 for scales, 1e-3 for c

export: keep Wbar (FP4 codes) and S_dq (plus alpha for NVFP4);
        discard S_fp, c, S_q and the FP16 weights                             # Fig. 3d, p.5
```

Reconstruction caveats (mine): the NVFP4 latent is written here as the pre-rounding $\Delta_i$ because the paper says only $\Delta_i$ is learned; the paper does not say whether latents are in raw, log or normalized units.

Cost as reported (Table 6, p.7, one NVIDIA H20):

- Qwen3-4B: 19 min, 77 GB peak GPU memory. Qwen3-8B: 29 min, 85 GB.
- MR-GPTQ for comparison: 29 min / 45 GB and 40 min / 62 GB.
- Per step: ordinary forward-backward passes through the whole student, with no iterative layer-wise processing (p.7). The teacher forward pass that distillation needs is implied (mine).

Cost not reported: which format Table 6 was measured on; a CRS vs DGS breakdown (the paper calls the extra DGS cost negligible, with the evidence in the missing appendix, p.5); cost of RTN, GPTQ, 4over6, RaZeR; anything above 8B parameters.

Derived (mine): 1,248 x 2,048 = 2,555,904 calibration tokens; 1,248 / 32 = 39 optimizer steps if a step consumes 32 sequences.

## Experimental setup

- **Models (p.5)**: LLaMA-3.2-1B-Instruct, LLaMA-3.2-3B-Instruct, LLaMA-3.1-8B-Instruct, Qwen3-4B, Qwen3-8B.
- **Bit width and tensors (p.5, p.4)**: weights and activations of all linear layers in FP4 (E2M1), i.e. W4A4. Weight scales are learned; activation quantization is dynamic. KV cache is not mentioned. Whether the LM head and embeddings count among the linear layers, and which activations (layer inputs or outputs) are quantized, is not stated.
- **Granularity (p.3)**: MXFP4 blocks of 32 with an E8M0 scale; NVFP4 blocks of 16 with an E4M3 scale and one FP32 scale per tensor. The axis along which blocks are formed is not stated. Sub-blocks of 8 for the quantization-side coefficients (p.5).
- **Calibration (p.5)**: 1,248 samples from the WikiText2 training set, sequence length 2,048, 1 epoch, global batch size 32.
- **Optimization (p.5)**: AdamW, constant learning rate; MXFP4 $2\times10^{-2}$ (block scale) and $5\times10^{-2}$ (coefficient); NVFP4 $5\times10^{-3}$ and $1\times10^{-3}$; KL-Top loss, $k = 1000$.
- **Baselines (p.6)**: RTN, GPTQ and MR-GPTQ under both formats; 4over6 and RaZeR under NVFP4 only. The paper's remark about the current state of the art under that format follows both names and can be read as covering RaZeR alone or both; p.6 later names RaZeR as the best competing method for Qwen3-8B NVFP4 [verifier]. The paper does not say whether baseline numbers were re-run or copied, nor what calibration data, sample count or settings they used. Per p.7, MR-GPTQ includes an online Hadamard transform, activation reordering and MSE scale search, so it is not a transform-free method.
- **Evaluation (pp.5-6)**: perplexity on WikiText2 and C4 at sequence length 2,048 (splits not named); zero-shot accuracy on ARC-Challenge, ARC-Easy, HellaSwag, PIQA, Winogrande; chain-of-thought accuracy on GSM8K and MMLU. No evaluation harness, prompt format, shot count or decoding setting is given.
- **Hardware and software (p.5)**: one NVIDIA H20 GPU, PyTorch, HuggingFace Transformers.

## Results

Bold = best within a model and format as printed (FP16 excluded). The paper also underlines the second best; not reproduced here.

**Figure 1 (p.1), Qwen3-4B, recovery rate = zero-shot Avg. / FP16 Avg., in %:**

| Format | RTN | GPTQ | MR-GPTQ | 4over6 | RaZeR | FOCUS |
|---|---|---|---|---|---|---|
| NVFP4 | 96.1 | 96.9 | 95.9 | 94.9 | 96.3 | 98.2 |
| MXFP4 | 91.4 | 93.3 | 94.9 | - | - | 96.2 |

The y-axis starts at 90.

**Table 1 (p.5), Qwen3. Perplexity (lower is better) and zero-shot accuracy in %:**

| Model | Format | Method | Wiki2 | C4 | ARC-C | ARC-E | Hella. | PiQA | Winog. | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | FP16 | FP16 | 13.66 | 16.63 | 54.18 | 78.07 | 68.50 | 74.81 | 65.67 | 68.25 |
| | MXFP4 | RTN | 18.60 | 20.62 | 46.08 | 70.41 | 62.91 | 71.60 | 60.77 | 62.35 |
| | MXFP4 | GPTQ | 16.85 | 19.37 | 47.95 | 72.81 | 63.09 | 72.91 | 61.48 | 63.65 |
| | MXFP4 | MR-GPTQ | 15.48 | 18.38 | 48.89 | 74.37 | 63.39 | 73.23 | 64.09 | 64.79 |
| | MXFP4 | FOCUS | **12.85** | **17.77** | **49.15** | **74.83** | **66.42** | **73.61** | **64.25** | **65.65** |
| | NVFP4 | RTN | 13.88 | 17.29 | 51.54 | 74.33 | 65.72 | 74.27 | 62.04 | 65.58 |
| | NVFP4 | GPTQ | 13.91 | 17.30 | 51.28 | 75.46 | 66.59 | 74.59 | 62.83 | 66.15 |
| | NVFP4 | MR-GPTQ | 14.64 | 17.60 | 49.57 | 75.34 | 65.86 | 72.91 | 63.61 | 65.46 |
| | NVFP4 | 4over6 | 14.17 | 17.28 | 48.63 | 74.58 | 66.39 | 71.93 | 62.19 | 64.74 |
| | NVFP4 | RaZeR | 14.11 | 17.26 | 50.34 | 74.75 | 67.10 | 73.29 | 63.06 | 65.71 |
| | NVFP4 | FOCUS | **12.57** | **16.97** | **52.56** | **76.01** | **67.26** | **75.03** | **64.40** | **67.05** |
| Qwen3-8B | FP16 | FP16 | 9.73 | 13.30 | 56.14 | 80.72 | 74.98 | 77.91 | 67.96 | 71.54 |
| | MXFP4 | RTN | 11.77 | 15.77 | 50.34 | 71.13 | 69.63 | 73.29 | 63.06 | 65.49 |
| | MXFP4 | GPTQ | 11.64 | 15.48 | 50.77 | 74.92 | 69.79 | 75.14 | 66.61 | 67.45 |
| | MXFP4 | MR-GPTQ | 11.45 | 15.41 | 53.24 | **76.68** | 69.66 | 75.35 | 67.01 | 68.39 |
| | MXFP4 | FOCUS | **9.76** | **14.28** | **53.58** | 75.76 | **73.47** | **76.50** | **67.64** | **69.39** |
| | NVFP4 | RTN | 10.04 | 13.77 | 54.78 | 79.29 | 73.14 | 77.31 | 66.46 | 70.20 |
| | NVFP4 | GPTQ | 10.12 | 13.71 | 54.01 | 79.42 | 72.90 | 76.33 | 68.67 | 70.27 |
| | NVFP4 | MR-GPTQ | 10.28 | 13.87 | 53.75 | 79.25 | 72.95 | **77.64** | 67.01 | 70.12 |
| | NVFP4 | 4over6 | 10.00 | 13.72 | 54.78 | 78.28 | 73.13 | 75.52 | 66.93 | 69.73 |
| | NVFP4 | RaZeR | 9.99 | 13.64 | 54.69 | 79.21 | 73.51 | 76.39 | 68.90 | 70.54 |
| | NVFP4 | FOCUS | **9.47** | **13.62** | **56.14** | **80.05** | **73.67** | 77.31 | **69.69** | **71.37** |

**Table 2 (p.6), LLaMA3 (all three are Instruct checkpoints):**

| Model | Format | Method | Wiki2 | C4 | ARC-C | ARC-E | Hella. | PiQA | Winog. | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| LLaMA-3.2-1B | FP16 | FP16 | 13.16 | 18.52 | 37.54 | 63.68 | 61.56 | 75.14 | 61.72 | 59.93 |
| | MXFP4 | RTN | 21.06 | 28.10 | 32.34 | 57.62 | 52.37 | 69.59 | 57.38 | 53.86 |
| | MXFP4 | GPTQ | 20.75 | 26.70 | 33.02 | 56.44 | 53.89 | 69.91 | 56.83 | 54.02 |
| | MXFP4 | MR-GPTQ | 17.00 | 22.96 | 34.47 | 59.85 | 55.13 | **71.65** | **58.33** | 55.89 |
| | MXFP4 | FOCUS | **16.46** | **22.87** | **36.60** | **60.60** | **56.12** | 71.55 | 57.14 | **56.40** |
| | NVFP4 | RTN | 15.52 | 21.50 | 35.24 | 60.40 | 57.81 | 72.52 | **60.85** | 57.36 |
| | NVFP4 | GPTQ | 15.15 | 20.84 | 36.43 | 60.86 | 58.51 | 72.80 | 60.30 | 57.78 |
| | NVFP4 | MR-GPTQ | 15.19 | **20.59** | 34.98 | 60.82 | 57.82 | 72.69 | 59.98 | 57.26 |
| | NVFP4 | 4over6 | 15.34 | 21.53 | 35.92 | 59.72 | 57.91 | 72.52 | **60.85** | 57.38 |
| | NVFP4 | RaZeR | **14.79** | 20.79 | 35.75 | 60.35 | 58.87 | 72.25 | 59.04 | 57.25 |
| | NVFP4 | FOCUS | 14.83 | 20.69 | **36.52** | **61.15** | **59.47** | **73.12** | 60.06 | **58.06** |
| LLaMA-3.2-3B | FP16 | FP16 | 11.04 | 14.48 | 45.99 | 71.30 | 71.59 | 76.99 | 68.90 | 66.95 |
| | MXFP4 | RTN | 15.15 | 18.98 | 42.49 | 65.99 | 65.90 | 73.61 | 64.72 | 62.54 |
| | MXFP4 | GPTQ | 14.72 | 18.08 | 43.34 | 66.71 | 66.23 | 74.86 | **66.61** | 63.55 |
| | MXFP4 | MR-GPTQ | 13.29 | **16.56** | 43.43 | **70.66** | 67.72 | 76.06 | 65.19 | 64.61 |
| | MXFP4 | FOCUS | **12.30** | 16.64 | **45.14** | 69.44 | **69.21** | **76.12** | 65.11 | **65.00** |
| | NVFP4 | RTN | 11.91 | 15.49 | 44.97 | **70.58** | 70.04 | 75.79 | 66.06 | 65.49 |
| | NVFP4 | GPTQ | 12.16 | 15.54 | 43.43 | 68.39 | 70.37 | 75.95 | 66.85 | 65.00 |
| | NVFP4 | MR-GPTQ | 12.09 | 15.63 | **45.31** | 70.03 | 69.53 | **77.09** | 67.96 | 65.98 |
| | NVFP4 | 4over6 | 11.95 | 15.51 | 44.37 | 69.57 | 70.00 | 75.90 | 67.40 | 65.45 |
| | NVFP4 | RaZeR | 11.65 | **15.28** | 44.88 | 68.14 | 70.82 | 76.12 | 67.40 | 65.47 |
| | NVFP4 | FOCUS | **11.48** | 15.59 | 44.54 | 70.29 | **70.91** | 76.39 | **68.75** | **66.18** |
| LLaMA-3.1-8B | FP16 | FP16 | 7.22 | 10.39 | 55.63 | 79.84 | 79.54 | 81.50 | 73.48 | 74.00 |
| | MXFP4 | RTN | 9.59 | 13.49 | 47.87 | 74.79 | 74.99 | 77.31 | 68.35 | 68.66 |
| | MXFP4 | GPTQ | 8.99 | 12.75 | 49.66 | 74.62 | 76.05 | 79.05 | 71.35 | 70.15 |
| | MXFP4 | MR-GPTQ | **8.37** | **12.13** | 51.71 | 76.89 | 75.53 | 79.05 | 72.22 | 71.08 |
| | MXFP4 | FOCUS | 8.40 | 12.17 | **52.30** | **78.93** | **76.75** | **79.11** | **72.30** | **71.88** |
| | NVFP4 | RTN | 7.89 | 11.37 | 52.65 | 77.02 | 77.95 | 80.14 | 72.22 | 72.00 |
| | NVFP4 | GPTQ | 7.90 | 11.39 | **54.10** | 78.16 | 77.72 | 78.56 | 72.22 | 72.15 |
| | NVFP4 | MR-GPTQ | 7.97 | 11.41 | 53.33 | **78.66** | 77.50 | 80.09 | 71.43 | 72.20 |
| | NVFP4 | 4over6 | 7.92 | 11.36 | 53.58 | 76.68 | 78.01 | 79.05 | 72.30 | 71.92 |
| | NVFP4 | RaZeR | 7.98 | **11.32** | 53.24 | 77.23 | 78.15 | 79.54 | 71.98 | 72.03 |
| | NVFP4 | FOCUS | **7.89** | **11.32** | 52.73 | 77.74 | **78.90** | **80.36** | **72.53** | **72.45** |

**Table 3 (p.6), chain-of-thought accuracy in %, MXFP4 only (4over6 and RaZeR are NVFP4-only baselines, p.6, so they are absent):**

| Model | Method | GSM8K-CoT | MMLU-CoT |
|---|---|---|---|
| LLaMA-3.2-3B-Instruct | FP16 | 77.86 | 64.57 |
| | RTN | 55.42 | 53.96 |
| | GPTQ | 51.10 | 51.60 |
| | MR-GPTQ | 60.20 | 55.16 |
| | FOCUS | **64.14** | **59.09** |
| LLaMA-3.1-8B-Instruct | FP16 | 85.67 | 72.71 |
| | RTN | 59.29 | 57.90 |
| | GPTQ | 63.84 | 61.81 |
| | MR-GPTQ | 72.40 | 63.39 |
| | FOCUS | **73.31** | **65.53** |

**Table 6 (p.7), quantization cost on one NVIDIA H20:**

| Model | Method | GPU memory | Time |
|---|---|---|---|
| Qwen3-4B | MR-GPTQ | 45 GB | 29 min |
| | FOCUS | 77 GB | 19 min |
| Qwen3-8B | MR-GPTQ | 62 GB | 40 min |
| | FOCUS | 85 GB | 29 min |

There are no appendix results: the PDF has no appendix.

### My summary of Tables 1-2 (all arithmetic mine)

| Model | Format | FOCUS Avg. | Best baseline Avg. | Margin | FOCUS / FP16 | FOCUS - RTN |
|---|---|---|---|---|---|---|
| Qwen3-4B | MXFP4 | 65.65 | MR-GPTQ 64.79 | +0.86 | 96.2% | +3.30 |
| Qwen3-4B | NVFP4 | 67.05 | GPTQ 66.15 | +0.90 | 98.2% | +1.47 |
| Qwen3-8B | MXFP4 | 69.39 | MR-GPTQ 68.39 | +1.00 | 97.0% | +3.90 |
| Qwen3-8B | NVFP4 | 71.37 | RaZeR 70.54 | +0.83 | 99.8% | +1.17 |
| LLaMA-3.2-1B | MXFP4 | 56.40 | MR-GPTQ 55.89 | +0.51 | 94.1% | +2.54 |
| LLaMA-3.2-1B | NVFP4 | 58.06 | GPTQ 57.78 | +0.28 | 96.9% | +0.70 |
| LLaMA-3.2-3B | MXFP4 | 65.00 | MR-GPTQ 64.61 | +0.39 | 97.1% | +2.46 |
| LLaMA-3.2-3B | NVFP4 | 66.18 | MR-GPTQ 65.98 | +0.20 | 98.8% | +0.69 |
| LLaMA-3.1-8B | MXFP4 | 71.88 | MR-GPTQ 71.08 | +0.80 | 97.1% | +3.22 |
| LLaMA-3.1-8B | NVFP4 | 72.45 | MR-GPTQ 72.20 | +0.25 | 97.9% | +0.45 |

- Zero-shot average: FOCUS is best in all 10 model-format pairs, by 0.20 to 1.00 points.
- Individual tasks: FOCUS is best in 38 of 50 cells. It is below plain RTN in four (LLaMA-3.2-1B Winogrande under both formats; LLaMA-3.2-3B NVFP4 ARC-C and ARC-E). It ties RTN on Qwen3-8B NVFP4 PiQA (77.31 each) and is fifth of six on LLaMA-3.1-8B NVFP4 ARC-C (52.73; only RTN, at 52.65, is lower) [verifier].
- Perplexity (20 cells): FOCUS is strictly best in 12, tied in 2 (LLaMA-3.1-8B NVFP4: Wiki2 with RTN at 7.89, C4 with RaZeR at 11.32), not best in 6, all on LLaMA. On LLaMA-3.2-3B NVFP4 C4 it is fifth of six (15.59) and behind RTN (15.49).
- Wiki2 perplexity below the FP16 teacher: Qwen3-4B 12.85 (MXFP4) and 12.57 (NVFP4) vs 13.66; Qwen3-8B NVFP4 9.47 vs 9.73. C4 stays above FP16 in the same rows (17.77, 16.97 vs 16.63; 13.62 vs 13.30). The prose mentions only that Qwen3-8B nearly matches FP16 (p.6). No LLaMA row goes below FP16.
- Under NVFP4, RTN is hard to beat for the published baselines: on Wiki2, GPTQ is no better than RTN on 4 of 5 models and MR-GPTQ is worse on 4 of 5. NVFP4 RTN already recovers 95.7% to 98.1% of the FP16 average. On the zero-shot average, 10 of the 20 NVFP4 baseline entries (4 methods x 5 models) are below RTN: 4over6 on 4 models, MR-GPTQ on 3, RaZeR on 2, GPTQ on 1. Under MXFP4, GPTQ and MR-GPTQ beat RTN in every perplexity and average cell [verifier].
- Reasoning tasks expose a much larger gap than the five-task average. Under MXFP4, FOCUS recovers 82.4% (3B) and 85.6% (8B) of FP16 on GSM8K-CoT and 91.5% and 90.1% on MMLU-CoT, against 97.1% on the zero-shot average for the same two models. GPTQ is below RTN on the 3B model in both columns of Table 3.
- Share of the RTN-to-FP16 gap on the zero-shot average that FOCUS closes (mine) [verifier]: MXFP4 55.9%, 64.5%, 41.8%, 55.8%, 60.3%; NVFP4 55.1%, 87.3%, 27.2%, 47.3%, 22.5% (model order as in the table above). The conclusion says the gap to full precision is substantially closed (p.7); under NVFP4 on LLaMA, FOCUS closes between a fifth and a half of what RTN leaves.

### Prose claims checked against the tables (mine)

- Recovery of 98.2% and 96.2% on Qwen3-4B and 99.8% on Qwen3-8B NVFP4 (p.6): reproduced.
- Lowest perplexity in nearly every setting (p.6): 12 strict wins and 2 ties out of 20.
- A 1.5 to 2.5 point perplexity reduction over MR-GPTQ on Qwen under MXFP4 (p.6): holds for Wiki2 only (2.63 on 4B, 1.69 on 8B). The C4 gaps are 0.61 and 1.13. On LLaMA the gaps are 0.54, 0.99, -0.03 (Wiki2) and 0.09, -0.08, -0.04 (C4).
- Clear margins over RaZeR and 4over6 under NVFP4 (p.6): true for Qwen3 Wiki2 (1.54 and 1.60 on 4B; 0.52 and 0.53 on 8B). On Qwen3-8B C4 the margin over RaZeR is 0.02. On LLaMA, RaZeR is ahead or level in 3 of 6 perplexity cells (1B Wiki2 14.79 vs 14.83; 3B C4 15.28 vs 15.59; 8B C4 11.32 each).
- Highest average in nearly all model-format pairs (p.6): it is all ten, an understatement.
- A 1.0 gain over MR-GPTQ in average accuracy under MXFP4 (p.6): that is the Qwen3-8B value; across the five models the gain is 0.39 to 1.00, mean 0.71.
- Table 3 statements (p.7): 0.9 and 2.1 points on the 8B model and about 4 on the 3B model: reproduced (0.91, 2.14; 3.94, 3.93).
- Time reductions of 34% and 28% (p.7): 10/29 = 34.5%, 11/40 = 27.5%. The 19-minute figure in the introduction (p.2) matches Table 6.
- Ablation prose (p.7) [verifier]: the full method is 1.13 and 0.96 points above the baseline on the average: reproduced (67.05 - 65.92; 65.65 - 64.69). That the full method is best in all settings holds inside Table 4; in Table 5 other rows beat the chosen size 8 on single columns (NVFP4 on C4: 16.91 at size 4, 16.92 at size 2, 16.96 for CRS only; MXFP4 on Wiki2: 12.83 at size 4).
- Differences are written with a percent sign where they are absolute points (pp.6-7).

## Ablations and sensitivity

Both ablations use Qwen3-4B only.

**Table 4 (p.7), components added in sequence:**

| Format | Method | Wiki2 | C4 | Avg. |
|---|---|---|---|---|
| NVFP4 | RTN | 13.88 | 17.29 | 65.58 |
| | Baseline | 12.63 | 17.02 | 65.92 |
| | + CRS | 12.61 | 16.98 | 66.91 |
| | + CRS + DGS | **12.57** | **16.97** | **67.05** |
| MXFP4 | RTN | 18.60 | 20.62 | 62.35 |
| | Baseline | 12.96 | 17.98 | 64.69 |
| | + CRS | 12.99 | 17.95 | 64.81 |
| | + CRS + DGS | **12.85** | **17.77** | **65.65** |

Increments (mine), as Wiki2 / C4 / Avg.:

| Step | NVFP4 | MXFP4 |
|---|---|---|
| RTN to Baseline | -1.25 / -0.27 / +0.34 | -5.64 / -2.64 / +2.34 |
| Baseline to + CRS | -0.02 / -0.04 / +0.99 | +0.03 / -0.03 / +0.12 |
| + CRS to + DGS | -0.04 / -0.01 / +0.14 | -0.14 / -0.18 / +0.84 |

Reading (mine):

- Almost all of the perplexity gain is the end-to-end baseline: 1.25 of 1.31 Wiki2 points under NVFP4 and 5.64 of 5.75 under MXFP4. CRS and DGS together move Wiki2 by 0.06 and 0.11.
- The baseline alone is already below the FP16 Wiki2 perplexity of 13.66 (12.63 and 12.96).
- On the zero-shot average the baseline does not beat the best published baseline in Table 1: 65.92 vs GPTQ 66.15 (NVFP4), 64.69 vs MR-GPTQ 64.79 (MXFP4). On this model, FOCUS's lead on accuracy therefore rests on CRS under NVFP4 (+0.99) and on DGS under MXFP4 (+0.84), each a single-run effect of at most one point.
- The two components swap roles across formats: CRS gives +0.99 under NVFP4 but +0.12 under MXFP4 (and Wiki2 gets 0.03 worse); DGS gives +0.14 and +0.84. The paper reports the CRS gain for NVFP4 and says DGS helps under both formats (p.7); it does not mention the asymmetry.

**Table 5 (p.7), sub-block size:**

| Format | Sub-block size | Wiki2 | C4 | Avg. |
|---|---|---|---|---|
| NVFP4 | 16 (CRS) | 12.61 | 16.96 | 66.91 |
| | 8 | **12.57** | 16.97 | **67.05** |
| | 4 | **12.57** | **16.91** | **67.05** |
| | 2 | 12.62 | 16.92 | 66.94 |
| MXFP4 | 32 (CRS) | 12.99 | 17.95 | 64.81 |
| | 16 | 12.98 | 17.79 | **65.65** |
| | 8 | 12.85 | **17.77** | **65.65** |
| | 4 | **12.83** | 17.78 | 64.94 |

- Authors' reading (p.7): 32 to 16 is the notable step for MXFP4, 8 is comparable; 8 and 4 are similar for NVFP4; size 8 is chosen for both to balance accuracy and cost.
- Not monotone (mine): the finest setting is worse on the average in both formats (66.94 at size 2; 64.94 at size 4, a 0.71 drop from size 8) while Wiki2 keeps improving for MXFP4 (12.83). A swing of 0.71 from one configuration step is comparable to the margins in Tables 1-2 (0.20 to 1.00).
- Two pairs of configurations have identical averages to two decimals (NVFP4 sizes 8 and 4 at 67.05; MXFP4 sizes 16 and 8 at 65.65). The MXFP4 pair differs on both perplexities; the NVFP4 pair also shares Wiki2 (12.57) and differs only on C4 (16.97 vs 16.91) [verifier].
- Inconsistent with Table 4 (mine): the NVFP4 CRS-only configuration has C4 16.98 in Table 4 and 16.96 in Table 5. With 16.96, DGS at size 8 does not improve C4 under NVFP4.

Not ablated anywhere: calibration set size or source, number of epochs or steps, learning rates, loss ($k$, plain KL, cross-entropy), learning $\alpha$ for NVFP4, the rounding mode of $Q_{\mathrm{E8M0}}$, weight-only vs activation-only FP4, any model other than Qwen3-4B, and seeds.

## Limitations

### Stated by the authors

There is no limitations section. Concessions scattered in the text:

- FOCUS needs more peak GPU memory than MR-GPTQ, attributed to the learnable coefficients and optimizer state, and described as moderate (p.7, Table 6).
- FP4 quantization hurts multi-step reasoning more than perplexity or zero-shot accuracy (p.7, Table 3).
- Making $S^{q}$ fully independent of $S^{dq}$ is unstable (p.4).
- CRS makes quantization and dequantization scales unequal, which they consider acceptable (p.4).
- Finer sub-blocks add trainable parameters during calibration (p.7).
- The result claims are themselves hedged: lowest perplexity in nearly all settings, highest average in nearly all model-format pairs, and best or competitive under NVFP4 (p.6) [verifier].

### Mine

**Evidence missing from the PDF.** Four claims rest on an appendix that is not there:

1. Full decoupling of the two scales oscillates (p.4).
2. The extra training cost of DGS is negligible (p.5).
3. Fusing the Hadamard transform into adjacent layers and re-quantizing loses accuracy relative to online transforms (p.5) [verifier: was "into weights"].
4. FOCUS combines with transform-based methods (p.5).

**Calibration and evaluation share a domain.** Calibration is 2.56M tokens of WikiText2 train (p.5) and the headline perplexity is WikiText2. [FROM MEMORY] The WikiText-2 training split is about 2.1M words, so 1,248 x 2,048 tokens is plausibly the entire split. It is about ten times the 128 x 2,048 calibration budget that is customary in this project's notes (OmniQuant; the GPTQ stage of SpinQuant). FOCUS's largest wins are on Wiki2; on Qwen3 the student goes below its FP16 teacher on Wiki2 while staying above it on C4. That pattern is what fitting the calibration domain looks like, so Wiki2 perplexity is not a clean fidelity metric here. The evaluation split is not named, so strict train/test separation is assumed, not verified. There is no calibration-source ablation.

[verifier] That pattern is confined to Qwen3. As the share of the RTN-to-FP16 perplexity gap that FOCUS closes (mine), Qwen3 gives 116%, 595%, 98.5% and 184% on Wiki2 against 71%, 48%, 60% and 32% on C4 (4B MXFP4, 4B NVFP4, 8B MXFP4, 8B NVFP4). On LLaMA the two shares are close: 58 / 55, 69 / 52 and 50 / 43 under MXFP4, and 29 / 27, 49 / -10 and 0 / 5 under NVFP4 (1B, 3B, 8B; Wiki2 / C4, in %). C4, the zero-shot tasks and the CoT tasks are out of domain and also improve, so domain fitting bears on the size of the Qwen3 Wiki2 numbers, not on whether the method helps. Calibrating on WikiText2 train is itself common practice (`OmniQuant.md` records the same for OmniQuant).

**Unmatched baselines.**

- Provenance, calibration data and settings of every baseline are unstated. If they used the customary 128 samples, FOCUS has both a larger budget and an end-to-end objective. The MR-GPTQ paper's own protocol is 1,024 FineWeb sequences for GPTQ (`MicroscalingFP4.md`), so neither that setting nor 128 WikiText2 segments can be assumed here [verifier].
- No external baseline is trained end to end, so Tables 1-3 cannot separate the value of CRS/DGS from the value of end-to-end distillation. The paper's own Table 4 does separate them through its Baseline row, on Qwen3-4B only, and there the latter dominates on perplexity [verifier: the earlier wording said the tables cannot separate them at all].
- The closest related methods named in the related work are not compared: SOAR (Bao et al. 2026, overlapping authors, NVFP4 scale optimization), FAAR (format-aware rounding for NVFP4), Chhugani et al. (MXFP4 overflow-aware scaling), the block-rotation and affine methods (Shao et al., DuQuant++, BATQuant) and ARCQuant (p.3). FAAR matters most, since by derivation 2 above CRS/DGS is a rounding method. The paper's stated reason for setting transform methods aside is inference overhead (p.5); it still compares with MR-GPTQ, which keeps an online Hadamard (p.7) [verifier].
- The state-of-the-art claim (abstract, p.1) is relative to RTN, GPTQ, MR-GPTQ, 4over6 and RaZeR only.
- The paper says existing methods tie the two scales together (abstract, p.1; p.2 names Four Over Six and Chhugani et al.) and also describes SOAR as using a decoupled scale search (p.3). What is decoupled there cannot be resolved from this PDF.

**Baseline levels against the MR-GPTQ paper.** [verifier] On the two models and two tasks that both papers report, the baselines in Table 3 are far below the same methods in the MR-GPTQ paper. The MR-GPTQ figures come from `MicroscalingFP4.md`, checked against `ptq/inbox/text/MicroscalingFP4.txt`; they are not in this PDF. FP16 agrees within 0.61 points (GSM8K 77.86 vs 78.01 and 85.67 vs 85.06; MMLU-CoT 64.57 vs 64.43 and 72.71 vs 72.76). Under MXFP4, as GSM8K / MMLU-CoT:

| Model | Method | FOCUS, Table 3 | MR-GPTQ paper | Difference |
|---|---|---|---|---|
| LLaMA-3.2-3B-Instruct | RTN | 55.42 / 53.96 | 60.80 / 56.81 | -5.38 / -2.85 |
| | GPTQ | 51.10 / 51.60 | 62.32 / 57.68 | -11.22 / -6.08 |
| | MR-GPTQ | 60.20 / 55.16 | 68.92 / 59.79 | -8.72 / -4.63 |
| LLaMA-3.1-8B-Instruct | RTN | 59.29 / 57.90 | 67.85 / 62.21 | -8.56 / -4.31 |
| | GPTQ | 63.84 / 61.81 | 68.46 / 63.49 | -4.62 / -1.68 |
| | MR-GPTQ | 72.40 / 63.39 | 75.70 / 67.19 | -3.30 / -3.80 |

- Source rows in the MR-GPTQ paper: its Table 4 (p.18, real kernels; the column is headed MMLU there) for the 3B model, its Table 1 (p.9, simulated) for the 8B model. Its real-kernel Table 5 (p.19) puts the 8B baselines higher still on GSM8K (69.50, 70.20, 77.50). That paper heads the columns GSM8k and MMLU-CoT; that these are the same tasks as FOCUS's GSM8K-CoT and MMLU-CoT is inferred from the FP16 agreement, not stated in either PDF.
- FOCUS's own scores (64.14 / 59.09 and 73.31 / 65.53) are below the MR-GPTQ scores printed in that paper in all four cells, by 4.78 / 0.70 and 2.39 / 1.66.
- RTN uses no calibration data, so the difference is not a calibration effect alone. What differs between the two pipelines (which activations are quantized, the E8M0 rounding rule, prompts, harness version) cannot be told from either PDF.
- The ranking inside Table 3 is unaffected. The claim to beat MR-GPTQ on reasoning rests on FOCUS's own re-run of it.

**No variance.** No seeds, repeats or confidence intervals. Margins on the average are 0.20 to 1.00 points. [FROM MEMORY] ARC-C has about 1.2k test questions, Winogrande about 1.3k, PIQA about 1.8k, ARC-E about 2.4k and HellaSwag about 10k, giving a binomial standard error of roughly 0.5 points on a five-task mean for independent draws. Paired comparisons on the same items are tighter, but the LLaMA NVFP4 margins (0.20, 0.25, 0.28) are not clearly outside noise, and Table 5 shows 0.71-point swings between adjacent settings. [verifier] The MR-GPTQ paper reports a five-seed spread of about 0.3 average points for NVFP4 on LLaMA-3.1-8B-Instruct, on a four-task mean (its p.8; `MicroscalingFP4.md`), the same size as those three margins. Table 3 has the same weakness on the 8B model: [FROM MEMORY] GSM8K has 1,319 test problems, so one binomial standard error at 73% is about 1.2 points, and the 0.91-point GSM8K margin over MR-GPTQ is inside it. The 3B margins (3.94, 3.93) are well outside.

**Evaluation scope.** Perplexity and five multiple-choice tasks for all ten model-format pairs; chain-of-thought only for MXFP4 and only two LLaMA models. Nothing on NVFP4 reasoning, Qwen3 reasoning, generation quality or long context. The headline figure uses Qwen3-4B, where margins are among the largest.

**Scaling and overhead.** 77 GB and 85 GB peak for 4B and 8B models, with full-model backpropagation. That is 32 GB and 23 GB more than MR-GPTQ in Table 6 (1.71x and 1.37x, my division), which the paper calls moderate (p.7) [verifier]. [FROM MEMORY] The H20 has 96 GB, so there is little headroom; nothing above 8B is shown and no block-wise variant is offered. No inference is measured: zero overhead holds by construction, but there is no run on FP4 hardware, no latency or memory figure, and no statement that accuracy numbers come from anything other than simulated quantization.

**Mechanism is asserted, not shown.** No statistics on learned $c$, no count of weights whose code changes, no clipping rate, no weight-space or layer-output error. The claim that DGS captures intra-block weight variation (p.5) is not tested.

**Apparent errors and inconsistencies in the tables and figures.**

- Table 2, LLaMA-3.1-8B NVFP4, ARC-E: FOCUS's 77.74 is underlined as second best, but GPTQ's 78.16 is higher (best is MR-GPTQ 78.66).
- Same block, Wiki2: RTN and FOCUS both print 7.89; only FOCUS is bold, and GPTQ's 7.90 is underlined as second best. In the same block the C4 tie with RaZeR (11.32) is bolded for both. Unrounded values may differ; the printed ones do not.
- Table 4 vs Table 5: C4 16.98 vs 16.96 for the same NVFP4 CRS configuration.
- Qwen3-4B NVFP4 RaZeR and Qwen3-8B MXFP4 RTN share three of five task accuracies exactly (ARC-C 50.34, PiQA 73.29, Winogrande 63.06; Table 1). Both row averages are consistent with their own cells. This may be coincidence or a transcription slip; it cannot be resolved from the PDF.
- Figure 3 labels the scale path as FP8 throughout, which fits NVFP4's E4M3; MXFP4's E8M0 scale is exponent-only. This is loose labelling rather than an error: E8M0 is also 8 bits wide, though the paper's own text uses FP8 for E4M3 only (p.3) [verifier].

## Relation to other work in this project

The paper's own positioning:

- Learnable-parameter PTQ methods (OmniQuant, LRQuant, AffineQuant, SpinQuant, OSTQuant, FlatQuant, AdaRound, BRECQ) are described as built for uniform integer grids with full-precision scales, and so not directly transferable to FP4 formats with non-uniform grids and low-precision scales (p.2).
- FP4-specific work is grouped into rotation or affine methods, scale methods, and others (ARCQuant, RaZeR, FAAR). The stated gap: these either add inference overhead or optimize scales without end-to-end supervision, and the authors claim to be the first to learn FP4 scales by gradient descent (p.3).
- On Hadamard transforms (p.5): the authors say the transform could in theory be fused into adjacent layers but that MR-GPTQ's implementation does not fuse it [verifier: was "into the weights"; the MR-GPTQ paper does fuse the weight-side rotation into the weights, see below], that their own fusion experiments lost accuracy (missing appendix), and that an unfused transform adds work to every linear layer at inference and breaks compatibility with mainstream frameworks. No number is given.

Against the notes in `ptq/papers/`:

- **MR-GPTQ (`MicroscalingFP4.md`)** [verifier]: the paper behind FOCUS's main baseline. Its figures here are from that note, checked against its text dump, not from this PDF.
  - Protocol (its p.8): GPTQ there is calibrated on 1,024 FineWeb sequences and activations are quantized by RTN. That paper reports no perplexity. FOCUS does not say what its MR-GPTQ runs used.
  - Level: on GSM8K and MMLU-CoT its baselines score 1.7 to 11.2 points above the same baselines in FOCUS's Table 3, at matching FP16 (table under Limitations).
  - NVFP4 (its p.9): adding a Hadamard rotation hurts NVFP4 RTN, and plain GPTQ has the highest NVFP4 recovery on average, with RTN and MR-GPTQ competitive. FOCUS's Tables 1-2 agree: MR-GPTQ is below RTN on the NVFP4 average for 3 of 5 models and on Wiki2 for 4 of 5.
  - Overhead (its pp.1, 8, 16): the weight-side rotation is fused into the weights, the activation-side rotation runs online in a kernel fused with quantization, the overhead is described as negligible, and the real-kernel results come from a vLLM integration. FOCUS's statement that unfused transforms break compatibility with mainstream frameworks (p.5) is about framework support; neither paper measures the cost of the online rotation against a transform-free model.
  - Format facts (its pp.2-3): the E2M1 value set and the 4.25 and 4.5 bits per element are printed there.
- **H-Scale (`H-Scale.md`)** [verifier]: a later NVFP4 paper, weights only, that keeps one coupled E4M3 scale and picks it per group by an activation-weighted error. Its layer-wise study supports derivation 2 from outside: a plain weight-error scale search reaches the lowest weight MSE but removes 12.6% of layer output error, against 32.5% for the weighted search and 40.8% for continuous scales trained by gradient descent, which that paper uses only as an oracle and calls much more expensive than search (its p.5). FOCUS runs the gradient route end to end. H-Scale's text does not mention FOCUS.
- **LLM-FP4 (`LLM-FP4.md`)**: same E2M1 elements, but per-tensor and per-channel real-valued scales found by search. Its LLaMA-7B W4A4 result is 58.1 vs 66.3 FP on six tasks (88% recovery, my division), far from the 94% to 99.8% here; the settings differ in models, tasks and above all in block-level scaling, which already gives RTN 90% to 98% of FP16 in Tables 1-2 (my division). LLM-FP4's Appendix E found gradient-learned FP format and range worse than its search (74.38 vs 79.88 on DeiT-S, 8-bit) and its Appendix F found larger reconstruction units unhelpful. FOCUS reports the opposite direction for block scales under end-to-end distillation. Not a direct contradiction: different parameters (exponent bits vs scales) and a much larger data budget.
- **OmniQuant (`OmniQuant.md`)**: the same recipe at heart (freeze weights, learn a few quantizer parameters by gradient). OmniQuant learns clipping strengths per channel or group with a block-wise reconstruction loss on 128 x 2,048 WikiText2 tokens for 20 epochs. FOCUS adds three things: the scale itself must pass through a format quantizer; the quantization side gets its own multiplier with no counterpart on the dequantization side; the loss is end to end. OmniQuant's Table A10 measured the in-domain calibration effect (W4A4 Wiki2 11.23 with WikiText2 calibration vs 12.17 with C4); FOCUS has no such control.
- **SpinQuant (`SpinQuant.md`)**: FOCUS takes the end-to-end, frozen-weight idea from SpinQuant and OSTQuant (p.4). SpinQuant learns rotations with cross-entropy on 800 WikiText-2 samples and reports seed spread on its zero-shot average: 0.3 to 0.8 points for learned rotations and 1.0 for random Hadamard (its Table 4). FOCUS reports no spread and its margins are of that size. SpinQuant also measured what online Hadamards cost (about 8% CPU latency, its Table 6); FOCUS argues against online transforms without measuring anything.
- **AdaRound and BRECQ (`AdaRound.md`, `BRECQ.md`)**: by derivation 2, CRS/DGS is rounding optimization with a coarse parameterization. AdaRound fixed the scale before optimizing rounding and called the joint problem non-trivial; FOCUS optimizes both jointly with STE. AdaRound's Table 5 found STE-based optimization weaker than its relaxation (66.63 vs 68.60 on ResNet18, 4-bit), which raises the question of whether a relaxation would beat STE here. BRECQ found network-wise reconstruction the worst granularity with 1,024 samples because of overfitting; FOCUS's network-wise objective works with about 0.16 to 0.19 learnable scalars per weight and 39 steps (my counts). The difference in regime (fewer steps, fewer parameters per weight, more tokens) is a candidate explanation, untested.
- **GPTQ and its Babai reading (`GPTQ.md`, `2507.18553-gptq-babai.md`)**: the latter notes that absmax-scaled MXFP4/NVFP4 is effectively clipping-free, so its error bound applies. Learned scales and $c < 1$ can reintroduce clipping (mine), so that guarantee no longer covers a FOCUS model. Tables 1-2 also show GPTQ failing to beat RTN on Wiki2 for 4 of 5 models under NVFP4.
- **ScaleSensitivity (`ScaleSensitivity.md`)**: that paper shows scale choice matters most at low bits on a uniform grid with a real-valued scale. Table 4 here extends the picture to a non-uniform grid with a quantized scale: learning the scale is the dominant lever, most of all under the power-of-two E8M0 scale (Wiki2 18.60 to 12.96).
- **LLM-QAT (`LLM-QAT-verified.md`)**: logit distillation from the FP model gave its best perplexity among distillation targets (its Table 5); FOCUS uses the same kind of signal but trains only scales.
- **Calibration studies (`CalibrationOutliers.md`, `FragCal.md`, `ZipCal.md`)**: FOCUS contributes no data on calibration sensitivity while using an unusually large, single-domain calibration set.

What the paper adds: the observation that in stored-scale formats only the dequantization scale is format-constrained; a working gradient-based scale learner for MXFP4/NVFP4 that ships a standard-format model; and evidence that end-to-end scale learning alone removes most of the MXFP4 perplexity loss on Qwen3-4B.

## Open questions and research hooks

1. **Is the Wiki2 gain domain fitting?** Calibrate on C4 or a mixed corpus and report Wiki2, C4 and a held-out domain, plus KL to the teacher on held-out text. Repeat at 128 samples to separate budget from method.
2. **Why does the student beat the teacher on Wiki2 for Qwen3 only?** Candidates: top-$k$ truncation in the loss lets the student drop tail mass; or plain fitting of WikiText2. Test by varying $k$, using full-vocabulary KL, and comparing student and teacher calibration on held-out text.
3. **Give the baselines the same budget.** Run GPTQ and MR-GPTQ with 1,248 sequences, and add an end-to-end learned-clipping or learned-rounding baseline, to isolate what CRS/DGS contributes.
4. **Seeds.** Three or more runs per cell for Table 4 and Table 5. Is the NVFP4 CRS gain of +0.99 reproducible? With lr $10^{-3}$ and 39 steps, an Adam-type optimizer moves $c$ by only a few percent (my estimate, assuming $c$ is the raw parameter), so only weights within a few percent of a rounding threshold can change code.
5. **What changes?** Per layer, measure the fraction of weights whose E2M1 code differs from the baseline, the histogram of $c$, the clipping rate, weight MSE and layer-output MSE. Derivation 2 predicts weight MSE rises while the loss falls.
6. **CRS/DGS vs free rounding.** Compare against AdaRound-style per-weight rounding on the E2M1 grid, trained with the same loss and data, and run DGS down to sub-block size 1. Does the multiplicative-threshold parameterization regularize, or is it just fewer parameters?
7. **Relaxation instead of STE** for the code changes induced by $c$, following AdaRound's result that STE is the weaker estimator.
8. **Reproduce the decoupling instability.** Test the two mechanisms in derivation 3: compare MXFP4 against NVFP4, and try a decoupled variant in which $S^{q}$ is rescaled whenever $S^{dq}$ changes representable value.
9. **Explain the format asymmetry.** Why does CRS help NVFP4 and DGS help MXFP4? Sweep the coefficient learning rate per format and correlate DGS gains with intra-block magnitude spread.
10. **Block-wise FOCUS.** Replace the end-to-end loss with sequential block reconstruction to cut the 77 to 85 GB footprint and reach 70B-class models. BRECQ's and LLM-FP4's differing findings on reconstruction granularity make the outcome non-obvious.
11. **Where does the reasoning gap come from?** Run W4A16 and W16A4 in both formats on GSM8K-CoT. The 12 to 14 point loss under MXFP4 may be mostly activation quantization, which FOCUS does not touch.
12. **Combination with rotations**, which the paper claims in the missing appendix: FOCUS on top of block-Hadamard methods, with and without fusion.
13. **Reconcile the baseline levels with the MR-GPTQ paper** [verifier]. Run plain RTN from both pipelines on LLaMA-3.1-8B-Instruct under MXFP4 and find what accounts for the 8.56-point GSM8K difference at near-equal FP16 (59.29 here, 67.85 there). RTN has no calibration, so the candidates are which activations are quantized, the E8M0 rounding rule and the prompt setup. Then rerun FOCUS inside the MR-GPTQ pipeline.

## Reproducibility

- **Given (p.5)**: AdamW, constant learning rate; MXFP4 lr $2\times10^{-2}$ (scale) and $5\times10^{-2}$ (coefficient); NVFP4 $5\times10^{-3}$ and $1\times10^{-3}$; 1 epoch; global batch size 32; 1,248 WikiText2-train sequences of 2,048 tokens; KL-Top with $k = 1000$; sub-block size 8; coefficients initialized to 1, scales by absmax; $\alpha$ frozen for NVFP4 (p.4).
- **Seeds**: none reported. **Variance**: none reported.
- **Code**: promised at https://github.com/tencent/AngelSlim (p.1); nothing in the PDF pins a commit, script or config.
- **Runtime (Table 6, p.7)**: 19 min and 77 GB for Qwen3-4B, 29 min and 85 GB for Qwen3-8B, on one NVIDIA H20; format not stated.
- **Missing, needed to reproduce**:
  - AdamW weight decay, betas and epsilon; gradient clipping; precision of the training pass.
  - The latent parameterization. The paper says the latent scale is an FP16 copy (p.4). Taken literally with raw units this is implausible (mine): an NVFP4 $\Delta_i$ ranges up to 448, and half-precision spacing is 1/64 at 16 and 0.25 at 448 [FROM MEMORY: 10 mantissa bits], so updates of order $5\times10^{-3}$ would be rounded away whenever $\Delta_i \ge 16$, i.e. for every block whose maximum exceeds about 3.6% of the tensor maximum. An MXFP4 raw scale is $\max|W_i|/6$, which is far below its own learning rate of $2\times10^{-2}$ [FROM MEMORY: LLM weight entries are typically well below 1 in magnitude]. A log-domain or normalized parameter, or an FP32 latent, is more likely.
  - Rounding mode of $Q_{\mathrm{E8M0}}$ (nearest or ceiling), for training and for the RTN baseline; STE treatment of saturated elements.
  - Activation quantizer details: which activations, block axis, how dynamic scales are computed; whether LM head and embeddings are quantized; KV cache.
  - Exact checkpoints for Qwen3-4B and Qwen3-8B; the meaning of global batch size (sequences per step or accumulated).
  - Evaluation harness and versions, perplexity splits, chain-of-thought prompts, shots and decoding.
  - Every baseline's implementation, calibration data and settings.
  - The appendix.

## Verification log

Independent check of this note against the paper. Sources: the page-marked text `ptq/inbox/text/FOCUS.txt` (all 9 pages) and the three chunks under `ptq/inbox/text/2608.01847/`, with every PDF chunk read as rendered pages. Table highlighting was rebuilt from the content stream of `ptq/inbox/pdf/FOCUS.pdf` with pypdf: the font of each text run for bold, the positions of the short rules for underlines. All arithmetic was redone by script from the text dump. Other papers were checked against this project's notes, and the MR-GPTQ and H-Scale figures also against their local text dumps. No web access. Every passage the pass added or changed carries the tag [verifier].

### Claims checked

About 1,010, all of the note; nothing was sampled. Table and figure cells are counted one by one; for prose the count is a tally of distinct checkable statements.

| Group | Count | Result |
|---|---|---|
| Cells copied from the paper (Figure 1: 10; Table 1: 176; Table 2: 264; Table 3: 20; Table 4: 24; Table 5: 32; Table 6: 8) | 534 | all match the text layer and the rendered pages |
| Header and read coverage | 24 | all confirmed |
| Core problem | 18 | all confirmed |
| Mathematics: Eq. 1-8 symbol by symbol, definitions, training objective | 40 | equations match; 2 displays annotated |
| Steps the paper skips (derivations 1-4, redone by hand) | 32 | 1 bound corrected, 1 source tag added |
| Algorithm restatement and cost | 26 | 1 page reference completed |
| Experimental setup | 34 | 1 softened |
| Results: summary table, bullets, prose claims | 118 | all arithmetic reproduced |
| Ablations: increments, readings of Tables 4-5 | 48 | 1 corrected |
| Limitations | 62 | 3 corrected or softened |
| Relation to other work (the paper's positioning; other papers against the project notes) | 39 | 1 paraphrase corrected |
| Open questions and reproducibility | 38 | all confirmed |

Two further checks on highlighting, outside the count:

- The bold marks typed in this note agree with the bold font runs of the PDF on all 508 cells of Tables 1-5.
- Among the 400 quantized cells of Tables 1-2, the paper's own bold and underline marks disagree with its printed values in three cells, all in the LLaMA-3.1-8B NVFP4 block: RTN Wiki2 (tied best, not bold), GPTQ ARC-E (second, not underlined), FOCUS ARC-E (third, underlined). These are the two slips the note already lists; there is no other.

No error was found in any copied cell, in the eight equations, in the author and affiliation list, in the setup (models, formats, calibration set and size, learning rates, baselines) or in the arithmetic of the results and ablation sections. No page, table or equation reference was wrong; two were incomplete.

### Corrections

| # | Location in the note | The note said | The paper says | Page |
|---|---|---|---|---|
| 1 | Mathematics, Eq. 2 and Eq. 4 displays | $S_i=\alpha\cdot\Delta_i$ shown inside the Eq. 2 display; $\mathrm{fmt}\in\{\mathrm{E4M3},\mathrm{E8M0}\}$ inside the Eq. 4 display | Eq. 2 holds only $\alpha$ and $\Delta_i$; the effective scale is given in the sentence after it. Eq. 4 is $S_i=Q_{\mathrm{fmt}}(S_i^{\mathrm{fp}})$; the two formats are named in the sentence after it. Content unchanged, displays annotated. | p.3, p.4 |
| 2 | Heading of the baseline subsection; Algorithm box, activation line | "(p.4)"; "# p.4, Fig. 3a" | The baseline paragraph starts at the foot of p.3. That activations are quantized to FP4 is stated on p.5; p.4 and Figure 3a say only that activation quantization is dynamic. | pp.3-5 |
| 3 | Steps the paper skips, derivation 1 | Under E4M3 rounding the block maximum lands in about [5.65, 6.4] grid units | Not a paper statement. With nearest rounding between adjacent E4M3 values $g$ and $1.125g$ the bounds are $6\cdot1.0625/1.125=5.67$ and $6\cdot1.0625=6.375$. | p.3 for the format |
| 4 | Steps the paper skips, derivation 4 | Parameter counts of OmniQuant and AdaRound used without a tag | Not in this PDF. Now tagged with its source, the project notes. | none |
| 5 | Experimental setup, baselines | "RaZeR is called the current best for that format" | The remark follows both 4over6 and RaZeR and can be read either way. RaZeR alone is named the best competing method only for Qwen3-8B NVFP4. | p.6 |
| 6 | Ablations, Table 5 | The two pairs with identical averages have "different perplexities" | True of the MXFP4 pair. The NVFP4 pair (sizes 8 and 4) also shares Wiki2, 12.57; only C4 differs, 16.97 vs 16.91. | p.7 |
| 7 | Limitations, unmatched baselines | "the tables cannot separate the value of CRS/DGS from the value of end-to-end distillation" | Table 4 separates them through its Baseline row, on Qwen3-4B only. The limit holds for Tables 1-3 and for the other four models. | p.7 |
| 8 | Limitations, apparent errors | Figure 3's FP8 label listed among errors "in the tables" | It is a figure, and loose labelling rather than an error: E8M0 is also 8 bits wide, though the text uses FP8 for E4M3 only. | p.3 |
| 9 | Limitations, evidence missing, item 3; Relation to other work, the paper's positioning on Hadamard transforms | Fusing Hadamard transforms "into weights"; MR-GPTQ's implementation "does not fuse the transform into the weights" | The paper speaks of fusing the transform into adjacent layers, says existing implementations do not fuse it, and says fusing and re-quantizing lost accuracy. The difference matters: the MR-GPTQ paper does fuse the weight-side rotation into the weights and keeps only the activation-side rotation online (`MicroscalingFP4.md`). | p.5 |

### Added

1. Individual tasks: the tie with RTN on Qwen3-8B NVFP4 PiQA and the fifth-of-six rank on LLaMA-3.1-8B NVFP4 ARC-C.
2. NVFP4 baselines against RTN on the zero-shot average: 10 of 20 entries are below RTN; none under MXFP4.
3. Share of the RTN-to-FP16 gap that FOCUS closes on the average, 22.5% to 87.3%, set against the conclusion's wording.
4. Two ablation prose claims checked: the 1.13 and 0.96 gains (reproduced) and best in all settings (true in Table 4, not across Table 5).
5. The authors' own hedges, under stated limitations.
6. Calibration domain: perplexity gap shares on Wiki2 and C4, which show the below-teacher pattern on Qwen3 only; the out-of-domain gains; WikiText2 calibration as common practice.
7. The MR-GPTQ paper's own calibration protocol (1,024 FineWeb sequences), next to the note's 128-sample conjecture.
8. The paper's reason for leaving transform methods out, and that MR-GPTQ, which it does compare with, is one.
9. Baseline levels against the MR-GPTQ paper: at matching FP16, the Table 3 baselines are 1.68 to 11.22 points below the same methods there, and FOCUS's own scores are below the MR-GPTQ scores printed there in all four cells.
10. Variance: the MR-GPTQ paper's five-seed spread for NVFP4, and the standard error of the 8B GSM8K margin.
11. Memory overhead in numbers: 32 GB and 23 GB, 1.71x and 1.37x.
12. Relation to other work: an entry for `MicroscalingFP4.md`, the note on the main baseline's paper.
13. Relation to other work: an entry for `H-Scale.md`.
14. The E2M1 value set, tagged [FROM MEMORY], is now backed by a local source.
15. Open question 13, on reconciling the baseline levels.

### Not verified

- [FROM MEMORY] items with no local source: the definition of KL-Top (no OSTQuant note or PDF in this project), the size of the WikiText-2 training split, the test-set sizes of the five zero-shot tasks and of GSM8K, the 96 GB of the H20, the mantissa widths of E4M3 and half precision, typical weight magnitudes, and the LSQ gradient form. None contradicts the paper.
- Statements about other papers. They were compared with this project's notes (LLM-FP4, OmniQuant, SpinQuant, AdaRound, BRECQ, the GPTQ-Babai note, ScaleSensitivity, LLM-QAT-verified, MicroscalingFP4, H-Scale), and every quoted figure matches those notes. For MicroscalingFP4 and H-Scale the figures were also found in the local text dumps. The other PDFs were not opened.
- The cause of the gap to the MR-GPTQ paper's numbers. The comparison shows that the levels differ at matching FP16; why they differ is not in either PDF. That the two papers' GSM8K and MMLU-CoT columns are the same tasks is itself inferred from the FP16 agreement.
- The four claims that rest on the appendix. It is cited four times and is not in the PDF.
- The code repository. The URL is as printed; it was not visited.
- Points the paper leaves open, so that the note's readings of them stay inferences: the E8M0 rounding mode, the format behind Table 6, the evaluation splits and harness, whether accuracy is simulated, the units of the latent scale, the meaning of global batch size, whether 1,248 sequences are the whole training split, and whether baseline numbers were re-run or copied.
- The note's own explanations (the venue guess from the layout, the mechanism behind the decoupling instability) were checked for internal consistency only.

### Ledger

`ptq/research_notes/ledger/FOCUS.csv` was present, well formed (eight columns, header identical to `AWQ.csv`) and in agreement with the read coverage: 9 pages, pp.1-7 in full, references skimmed, no appendix in the PDF. Two fields were updated to record the verification pass: read_level, and pages_read, since the reference pages were read in full in this pass.
