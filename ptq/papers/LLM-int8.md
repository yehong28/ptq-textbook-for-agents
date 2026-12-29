# LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale

- **Source file:** `ptq/inbox/pdf/LLM-int8.pdf` (read via page-marked `ptq/inbox/text/LLM-int8.txt`)
- **Title on page 1:** "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" -- matches filename.
- **Authors (p.1):** Tim Dettmers (University of Washington; majority of work as visiting researcher at Facebook AI Research), Mike Lewis (Facebook AI Research), Younes Belkada (Hugging Face; ENS Paris-Saclay), Luke Zettlemoyer (Facebook AI Research; University of Washington).
- **Venue/date (p.1):** 36th Conference on Neural Information Processing Systems (NeurIPS 2022). arXiv:2208.07339v2 [cs.LG], 10 Nov 2022.
- **Code (p.2 footnote 3):** https://github.com/TimDettmers/bitsandbytes ; Hugging Face Transformers integration.

## Read coverage

- 20 PDF pages total; all 20 read from the extracted text. Main text pp.1-10, references pp.11-14, NeurIPS checklist pp.14-15, Appendices A-F pp.16-20 (all read).
- Figures 1-4 are plots; only captions, axis labels and the numbers quoted in prose are available in text. No values were read off curves.
- Figure 2 (schematic, p.3) is garbled in extraction (matrix cells scattered); the caption is intact.
- Table 7 (p.19): numbers are intact but the check-mark columns (FFN / Linear / Attention) lost their column positions in extraction; row-to-setting mapping below is partly inferred and flagged.
- Eq. (2) (p.3) as extracted reads oddly (see Mathematics); reported as printed.

## Core problem

8-bit quantization of transformers had only been studied below 350M parameters, degrades performance, and usually needs post-quantization tuning (p.1). FFN and attention-projection matmuls hold 95% of parameters and 65-85% of computation for models at and beyond 6.7B (p.1). Goal: load a 16/32-bit checkpoint, convert FFN and attention projection layers to Int8, and use it immediately with no degradation, up to 175B parameters (pp.1-2). Two obstacles (p.2): (i) need for higher quantization precision beyond 1B parameters; (ii) sparse but systematic large-magnitude outlier feature dimensions that emerge in all layers from about 6.7B parameters.

This is a calibration-free, data-free, round-to-nearest scheme with dynamic (per-input) activation quantization. It is not a reconstruction-based PTQ method.

## Mathematics

Notation: hidden states $X_{f16} \in \mathbb{R}^{s \times h}$ ($s$ sequence, $h$ feature), weights $W_{f16} \in \mathbb{R}^{h \times o}$.

**Absmax (symmetric) quantization (Sec. 2.1, p.3):**

$$X_{i8} = \left\lfloor \frac{127 \cdot X_{f16}}{\max_{ij} |X_{f16,ij}|} \right\rceil = \left\lfloor \frac{127}{\lVert X_{f16} \rVert_\infty} X_{f16} \right\rceil = \lfloor s_{x_{f16}} X_{f16} \rceil$$

**Zeropoint (asymmetric) quantization (Eqs. 1-3, p.3):**

$$nd_{x_{f16}} = \frac{2 \cdot 127}{\max_{ij} X^{ij}_{f16} - \min_{ij} X^{ij}_{f16}} \quad (1)$$

$$zp_{x_{i16}} = \lfloor X_{f16} \cdot \min_{ij}(X^{ij}_{f16}) \rceil \quad (2)$$

$$X_{i8} = \lfloor nd_{x_{f16}} X_{f16} \rceil \quad (3)$$

Eq. (2) is reproduced as extracted. It looks like a typo for $nd_x \cdot \min(X)$ (possibly with an offset), since a zeropoint is a scalar; the paper text does not correct it. [FROM MEMORY: that reading is my interpretation, not stated in the PDF.]

Zeropoint multiplication (Eqs. 4-5, p.4):

$$C_{i32} = (A_{i8} + zp_{a_{i16}})(B_{i8} + zp_{b_{i16}}) = A_{i8}B_{i8} + A_{i8}zp_{b_{i16}} + B_{i8}zp_{a_{i16}} + zp_{a_{i16}}zp_{b_{i16}}$$

Only $A_{i8}B_{i8}$ is Int8; the other three terms are Int16/32. On GPUs/TPUs the fused instruction is unavailable, so the unrolled form is needed and zeropoint "can be slow" (p.4).

**Int8 matmul with FP16 in/out (Eq. 6, p.4):**

$$X_{f16} W_{f16} = C_{f16} \approx \frac{1}{c_{x_{f16}} c_{w_{f16}}} C_{i32} = S_{f16} \cdot C_{i32} \approx S_{f16} \cdot Q(A_{f16})\,Q(B_{f16})$$

with tensor-wise constants ($s_x, s_w$ for absmax; $nd_x, nd_w$ for zeropoint).

**Vector-wise quantization (Sec. 3.1, Eq. 7, p.4).** View $XW$ as independent inner products of rows of $X$ and columns of $W$. Give each row of $X$ its own constant $c_x \in \mathbb{R}^s$ and each column of $W$ its own $c_w \in \mathbb{R}^o$. Derivation: for output entry $(i,j)$,

$$C_{ij} = \sum_h X_{ih} W_{hj} \approx \frac{1}{c_{x,i}\, c_{w,j}} \sum_h \lfloor c_{x,i} X_{ih} \rceil \lfloor c_{w,j} W_{hj} \rceil$$

so the whole product is denormalised elementwise by the outer product:

$$C_{f16} \approx \frac{1}{c_{x_{f16}} \otimes c_{w_{f16}}} C_{i32} = S \cdot A_{i8} B_{i8}$$

Key structural point: the scale must be constant along the summed index $h$, so one may scale rows of $X$ and columns of $W$ but NOT columns of $X$ (feature dimensions). Hence an outlier in feature dimension $h$ destroys precision for every row it appears in, and no row/vector-wise constant can fix it (Sec. 4.3, p.9).

**Mixed-precision decomposition (Sec. 3.2, Eq. 8, p.5).** Outlier set $O = \{ i \mid i \in \mathbb{Z}, 0 \le i \le h \}$: all feature dimensions with at least one entry of magnitude above threshold $\alpha$; $\alpha = 6.0$ is found sufficient.

$$C_{f16} \approx \sum_{h \in O} X^h_{f16} W^h_{f16} + S_{f16} \cdot \sum_{h \notin O} X^h_{i8} W^h_{i8}$$

Exact because matmul is a sum over $h$; the split is a partition of that sum. $|O| \le 7$ for transformers up to 13B, about 0.1% extra memory (p.5). More than 99.9% of values multiplied in 8-bit (pp.1, 5).

## Algorithm (pseudocode, reconstructed from Sec. 3.1-3.2 and Fig. 2 caption, p.3-5)

```
# one linear layer, inference; W stored in Int8 except outlier rows
input: X_f16 (s x h), W_f16 (h x o), alpha = 6.0
O      <- { h : max_s |X[:, h]| > alpha }              # outlier feature dims, found per input
out_hi <- X[:, O] @ W[O, :]                            # FP16 matmul
Xr, Wr <- X[:, not O], W[not O, :]
c_x    <- max_h |Xr| per row        (length s)         # absmax; or zeropoint variant
c_w    <- max_h |Wr| per column     (length o)
X_i8   <- round(127 * Xr / c_x[:, None])
W_i8   <- round(127 * Wr / c_w[None, :])
out_i32<- X_i8 @ W_i8                                  # Int8 matmul, Int32 accumulate
out_lo <- out_i32 * (c_x outer c_w) / (127 * 127)      # dequantize
return out_hi + out_lo                                 # FP16
```

Applied to attention projections (key/query/value/output) and FFN layers; the attention function itself stays in 16-bit (p.10).

## Empirical numbers

**Table 1 (p.6): C4 validation perplexity, fairseq dense autoregressive LMs.**

| Method | 125M | 1.3B | 2.7B | 6.7B | 13B |
|---|---|---|---|---|---|
| 32-bit Float | 25.65 | 15.91 | 14.43 | 13.30 | 12.45 |
| Int8 absmax | 87.76 | 16.55 | 15.11 | 14.59 | 19.08 |
| Int8 zeropoint | 56.66 | 16.24 | 14.76 | 13.49 | 13.94 |
| Int8 absmax row-wise | 30.93 | 17.08 | 15.24 | 14.13 | 16.49 |
| Int8 absmax vector-wise | 35.84 | 16.82 | 14.98 | 14.13 | 16.48 |
| Int8 zeropoint vector-wise | 25.72 | 15.94 | 14.36 | 13.38 | 13.47 |
| Int8 absmax row-wise + decomposition | 30.76 | 16.19 | 14.65 | 13.25 | 12.46 |
| Absmax LLM.int8() (vector-wise + decomp) | 25.83 | 15.93 | 14.44 | 13.24 | 12.45 |
| Zeropoint LLM.int8() (vector-wise + decomp) | 25.69 | 15.92 | 14.43 | 13.24 | 12.45 |

Observations from the table: 8-bit 13B is worse than 8-bit 6.7B for every method without decomposition; with decomposition the zeropoint advantage vanishes; vector-wise still beats row-wise under decomposition (Sec. 4.3, p.9). Note the 6.7B LLM.int8() value (13.24) is below the 32-bit baseline (13.30) as printed.

**Figure 1 (p.2):** OPT mean zeroshot accuracy (WinoGrande, HellaSwag, PIQA, LAMBADA), 125M to 175B. LLM.int8() tracks the 16-bit baseline; the 8-bit absmax vector-wise baseline "degenerates into random performance" after 6.7B (p.6). No per-task numbers are tabulated anywhere in the paper.

**Outlier analysis (Sec. 4, pp.6-8; Table 4, p.17).**

- Outlier definition (p.6): magnitude at least 6.0, in the same feature dim in at least 25% of layers, and at least 6% of sequence dimensions. Thresholds chosen so that exactly one outlier is detected in the 125M model (p.7).
- Between 6B and 6.7B: layers affected 65% to 100%; sequence dims affected 35% to 75% (p.8, Fig. 3a).
- Against perplexity the emergence is smooth/exponential (Fig. 3b, p.7-8); outlier count is strictly monotonic in decreasing C4 perplexity but non-monotonic in size (Fig. 4b, p.8).
- 6.7B model, sequence length 2048: about 150k outliers per sequence, concentrated in 6 hidden dimensions (p.8). Page 6 says "up to 150k outliers ... for a 13B model ... at most 7 unique feature dimensions".
- Removing outlier dims: mean top-1 softmax probability about 40% to about 20%; validation perplexity +600-1000%. Removing 7 random dims: top-1 drops 0.02-0.3%, perplexity +0.1% (p.8).
- Outlier magnitudes up to 20x other dims (p.2); non-outlier dims usually in [-3.5, 3.5] (Table 4 caption, p.17).

Table 4 (p.17):

| Model | PPL | Params | Count | 1-sided | Layers | SDims | Quartiles | Top-1 w/ outlier | Top-1 no outlier |
|---|---|---|---|---|---|---|---|---|---|
| GPT2 | 33.5 | 117M | 1 | 1 | 25% | 6% | (-8, -7, -6) | 45% | 19% |
| GPT2 | 26.0 | 345M | 2 | 1 | 29% | 18% | (6, 7, 8) | 45% | 19% |
| FSEQ | 25.7 | 125M | 2 | 2 | 25% | 22% | (-40, -23, -11) | 32% | 24% |
| GPT2 | 22.6 | 762M | 2 | 0 | 31% | 16% | (-9, -6, 9) | 41% | 18% |
| GPT2 | 21.0 | 1.5B | 2 | 1 | 41% | 35% | (-11, -9, -7) | 41% | 25% |
| FSEQ | 15.9 | 1.3B | 4 | 3 | 64% | 47% | (-33, -21, -11) | 39% | 15% |
| FSEQ | 14.4 | 2.7B | 5 | 5 | 52% | 18% | (-25, -16, -9) | 45% | 13% |
| GPT-J | 13.8 | 6.0B | 6 | 6 | 62% | 28% | (-21, -17, -14) | 55% | 10% |
| FSEQ | 13.3 | 6.7B | 6 | 6 | 100% | 75% | (-44, -40, -35) | 35% | 13% |
| FSEQ | 12.5 | 13B | 7 | 6 | 100% | 73% | (-63, -58, -45) | 37% | 16% |

**Memory.** About 50% reduction vs 16-bit; BLOOM-176B footprint reduced 1.96x (p.4). Table 2 (p.10), duplicated as Table 3 (p.16): largest model runnable 8-bit vs 16-bit -- 8x A100 80GB: OPT-175B/BLOOM vs same; 8x A100 40GB: OPT-175B/BLOOM vs OPT-66B; 8x RTX 3090 24GB: OPT-175B/BLOOM vs OPT-66B; 4x RTX 3090: OPT-66B vs OPT-30B; Colab Pro 15GB: OPT-13B vs GPT-J-6B; Colab 12GB: T0/T5-11B vs GPT-2 1.3B.

## Calibration setup and calibration sensitivity

None. There is no calibration set, no sample count, no calibration sequence length. Weight constants come from the weights; activation constants and the outlier set $O$ are computed dynamically from the actual input at inference. The paper contrasts itself with methods needing "quantization-aware finetuning or post-training quantization" (App. B, p.16) and says it does "not require post-training quantization". Consequently there is no calibration-sensitivity evidence. The only data-dependent quantities are:

- $\alpha = 6.0$, chosen empirically because perplexity degradation stops at that threshold (p.5, p.7). No sweep over $\alpha$ is reported.
- Evaluation data: C4 validation (perplexity); EleutherAI harness (zeroshot). Outlier statistics use sequences of 2048 tokens (p.6, p.8). Number of evaluation sequences is not stated.
- Checklist (p.15): no error bars; experiments are deterministic per model.

Relevance for a calibration-sensitivity section: this paper is the zero-calibration reference point, and its outlier-dimension finding is the mechanism later calibration-based methods have to cope with.

## 2 / 3 / 4-bit results

None. The paper is strictly Int8. The only statement on lower bit-widths is App. B (p.16): the authors "believe that lower than 8-bit width with some performance degradation is possible for billion-scale transformers" but restrict themselves to 8-bit, zero-degradation, GPU-supported Int8. Low-bit prior work cited there is CNN-only (1-bit, 2-3-bit, 4-bit).

## Cross-layer error / error propagation

- Sec. 4.3 (p.9): at 13B "even zeropoint quantization fails due to accumulated quantization errors and the quick growth of outlier magnitudes" -- an asserted cause, not measured layer by layer.
- Sec. 4.2 (p.7): the attention-ablation experiment is deliberately done per layer with clean inputs: they "forward the regular softmax probabilities values to avoid cascading errors and isolate the effects". The perplexity ablation, by contrast, propagates the altered hidden states through the network.
- The same outlier feature dimension recurs across layers (100% of layers at 6.7B and 13B, Table 4), so the error source is correlated across depth rather than independent per layer. The paper does not draw this conclusion explicitly. [FROM MEMORY: this reading is mine.]
- No per-layer error curves, no block-wise reconstruction, no analysis of error growth with depth.

## Compute cost

- Quantization itself: no optimisation; load-and-convert. No wall-clock numbers given. Perplexity evaluation on NVIDIA A40 GPUs (p.5).
- Table 5 (p.18): speedup vs FP16 matmul, first FFN hidden layer, hidden dim = 4x model dim.

| | Small 768 | Medium 1024 | Large 1536 | XL 2048 | 2.7B 2560 | 6.7B 4096 | 13B 5140 | 175B 12288 |
|---|---|---|---|---|---|---|---|---|
| Int8 without overhead | 0.99x | 1.08x | 1.43x | 1.61x | 1.63x | 1.67x | 2.13x | 2.29x |
| Absmax PyTorch+NVIDIA | 0.25x | 0.24x | 0.36x | 0.45x | 0.53x | 0.70x | 0.96x | 1.50x |
| Vector-wise PyTorch+NVIDIA | 0.21x | 0.22x | 0.33x | 0.41x | 0.50x | 0.65x | 0.91x | 1.50x |
| Vector-wise | 0.43x | 0.49x | 0.74x | 0.91x | 0.94x | 1.18x | 1.59x | 2.00x |
| LLM.int8() | 0.14x | 0.20x | 0.36x | 0.51x | 0.64x | 0.86x | 1.22x | 1.81x |

- Table 6 (p.18): BLOOM-176B end-to-end, ms per token at batch size 1 / 8 / 32. bfloat16 baseline 8xA100 80GB: 239 / 32 / 9.94. LLM.int8() 8xA100: 253 / 34 / 10.44. LLM.int8() 4xA100: 246 / 33 / 9.40. LLM.int8() 3xA100: 247 / 33 / 9.11.
- App. D.1 (p.17): Int8 only helps when the GPU is saturated, i.e. model dimension 4096 or larger; with decomposition only the 13B and 175B sizes are faster than FP16.

## Hidden assumptions and implementation tricks

- Outlier dimensions are detected from the input activations at run time, per matmul; weights for those dimensions must therefore be available in 16-bit. The paper does not spell out how $W$ rows for a data-dependent $O$ are stored while keeping an 8-bit footprint. [FROM MEMORY: the released implementation keeps enough information to recover them; not stated in the PDF.]
- Activations are quantised dynamically per row (per token); nothing is static.
- Range is $[-127, 127]$, not $[-128, 127]$.
- Outliers occur only in attention projections and the FFN expansion (first) sub-layer inputs; the FFN contraction layer and the attention function are ignored in the analysis (pp.6-7).
- Embeddings, norms and biases are not quantised (p.1 footnote 2 identifies them as the remaining 5%).
- Zeropoint needs unrolled Int16/32 terms on GPU (p.4); absmax LLM.int8() is the practical variant since the zeropoint advantage disappears after decomposition.
- Custom CUDA kernels matter: default PyTorch + NVIDIA kernels slow everything except the 175B size (p.17).
- "175B" claims rest on zeroshot accuracy for OPT (Fig. 1). Perplexity (Table 1) and the outlier analysis stop at 13B (p.7).

## Findings buried in appendices

- App. E, Table 7 (p.19), Int8 training, LM perplexity. Extraction dropped the column alignment of check marks; mapping inferred from the order FFN / Linear / Attention and the prose. 209M: baseline 16.74; 8-bit FFN 16.77; FFN+Linear 0% decomp 16.83; FFN+Linear 2% / 5% / 10% decomp 16.78 / 16.77 / 16.80; FFN+Linear+Attention 2% / 5% / 10% decomp 24.33 / 20.00 / 19.00. 1.1B: baseline 9.99; 8-bit FFN 9.93; FFN+Linear 0% 10.52; FFN+Linear 1% decomp 10.41.
- Table 8 (p.19), NMT WMT14+16 BLEU, median of 3 seeds: baseline 28.9; 8-bit FFN 28.8; FFN+Linear 0% decomp "unstable"; 2% 28.0; 5% 27.6; 10% 27.5. BLEU falls as decomposition percentage rises.
- App. F, Table 9 (p.20), RoBERTa-large GLUE with 8-bit FFN only, mean: 32-bit baseline 88.61; 32-bit replication 88.83; Q-BERT 86.91; Q8BERT 86.75; PSQ 88.65; vector-wise 88.81.
- Table 10 (p.20), GLUE mean, median of 5 seeds: baseline 88.6; 8-bit FFN 88.8; FFN+Linear 0% 87.7; 1% 87.9; 2% 88.7; 3% 88.7. CoLA is the sensitive task: 67.4 / 68.6 / 63.6 / 65.8 / 68.0 / 68.3. Fine-tuning needs a much larger decomposition share (at least top 2% of dimensions) than inference (about 0.1%).
- Table 4 caption (p.17): outliers robust to rotary embeddings, embedding norm, residual scaling, different initialisations, three training frameworks and two inference frameworks.
- p.8 hypothesis: FP16 training may become unstable beyond 6.7B because of these outliers. The text gives "maximum 16-bit value 65535" as printed.
- App. D.1 (p.17): "model size of 5140 (hidden size 20560)" for the 13B configuration.

## Contradictions and positioning stated by the paper

- Against prior 8-bit transformer work (Chen et al. 2020; Lin et al. 2020; Zafrir et al. 2019; Shen et al. 2020): those degrade, need tuning, and were only tested below 350M parameters (p.1).
- Against the common view that zeropoint is strictly better: its advantage is entirely due to one-sided outliers and disappears once outliers are decomposed (Table 1, Sec. 4.3).
- Phase shift vs smooth emergence: sudden in parameter count (Fig. 3a) but smooth and exponential in perplexity (Fig. 3b); the paper argues perplexity, not size, is the driver (p.8).
- Parallel work (p.9): nuQmm (Park et al. 2022) and ZeroQuant (Yao et al. 2022) use group-wise quantisation with finer granularity and custom CUDA kernels, evaluated up to 2.7B and 20B respectively; described as complementary. GLM-130B (Zeng et al. 2022) uses 8-bit weight storage with full 16-bit matmul, using insights from this work.
- Internal inconsistency: p.6 attributes "up to 150k outliers per 2048 token sequence" to a 13B model; pp.2 and 8 attribute about 150k to the 6.7B model.
- Table 1 caption lists vector-wise among the degrading methods, while the Sec. 3.4 prose lists absmax, row-wise and zeropoint and then says zeropoint fails beyond 6.7B.

## Limitations (Sec. 6, p.10) and open questions

- Int8 only; FP8 not studied (no GPU/TPU support). Authors believe FP8 would be superior (p.9).
- Only up to 175B; further emergent properties could break the method at larger scale.
- Attention function not in Int8; initial exploration indicated additional methods are needed.
- Inference only; training/fine-tuning at scale left open (Apps. E, F).
- Slower than FP16 below 6.7B (p.6, Table 5).
- Open, not addressed by the paper: sensitivity to $\alpha$; whether a fixed, input-independent outlier set suffices; what happens below 8 bits when outlier dims are isolated; quantitative layer-wise accumulation of error; perplexity at 30B-175B; why the outlier dimensions arise (only related work cited, p.9: LayerNorm and token frequency).
