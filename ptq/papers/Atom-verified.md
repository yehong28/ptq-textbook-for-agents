# Atom: Low-bit Quantization for Efficient and Accurate LLM Serving

- **PDF file:** `ptq/inbox/pdf/Atom-verified.pdf` (read via page-marked text `ptq/inbox/text/Atom-verified.txt`)
- **Title on page 1:** "ATOM: LOW-BIT QUANTIZATION FOR EFFICIENT AND ACCURATE LLM SERVING". Matches the filename.
- **Authors (p.1):** Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy, Tianqi Chen, Baris Kasikci
- **Affiliations (p.1):** Shanghai Jiao Tong University; University of Washington; Peking University; OctoAI; Carnegie Mellon University. Work done at UW.
- **Venue/date (p.1):** Proceedings of the 7th MLSys Conference, Santa Clara, CA, 2024. arXiv:2310.19102v3 [cs.LG], 16 Apr 2024.

## Read coverage

- 14 PDF pages in the text file; all read. Main text pp.1-11, references pp.12-14.
- **The paper has no appendix.** Nothing was skipped.
- Figures were read only through captions and axis labels that survived extraction. Curve values in Figs. 2, 3, 10, 11 are not recoverable from text; only numbers quoted in prose are reported below.
- The text file header mentions "Three-page excerpts: text/2310.19102/index.md"; the file nevertheless contains all 14 page markers with continuous text. I did not open the PDF itself to compare.
- Tables 1 and 2 were extracted one cell per line. Row/column assignment below was reconstructed from the column order and cross-checked against the prose (see "Consistency checks"). Treat individual cells as reliable but verify against the PDF before quoting in a paper.

## Core problem

Serving-oriented, not compression-oriented. With large batches the dense layers become compute-bound GEMM, so weight-only quantization (W4A16) gives no speedup there: weights are dequantized and multiplied in FP16 (Sec. 3, Fig. 4, p.4). Self-attention in decode stays memory-bound on the KV-cache, which weight-only methods do not shrink. Dense plus self-attention is over 90% of runtime for Llama-7B at batch 8-64 (Fig. 3, p.3). Hence the goal: W4A4 that actually uses INT4 tensor cores (A100: 1248 TOPS INT4, 624 TOPS INT8, 312 TFLOPS FP16; p.2) at near-FP16 accuracy. Prior W4A4 (OmniQuant, QLLM) still loses a lot of perplexity (Fig. 2, p.2).

## Mathematics

Uniform asymmetric quantizer (Eq. 1, p.3), bit-width $n$, clipping factor $c$:

$$ s = \frac{\max(X)-\min(X)}{2^n-1}\cdot c,\qquad z=\left\lfloor \frac{-\min(X)}{s}\right\rceil,\qquad \bar X=\mathrm{clamp}\!\left(\left\lfloor \frac{X}{s}\right\rceil+z,\,0,\,2^n-1\right) $$

Symmetric (used for weights and activations):

$$ s=\frac{2\max(|X|)}{2^n-1}\cdot c,\qquad \bar X=\mathrm{clamp}\!\left(\left\lfloor \frac{X}{s}\right\rceil,\,-2^{n-1},\,2^{n-1}-1\right) $$

Why symmetric for W and A (p.3): with zero points,

$$ W X = s_W(\bar W - z_W)\cdot s_X(\bar X - z_X) = s_W s_X\left(\bar W\bar X - z_X\bar W - z_W\bar X + z_W z_X\right) $$

so three cross terms are needed in addition to the low-bit product $\bar W\bar X$. (The expansion is mine; the paper only states "three additional cross-terms".) With $z_W=z_X=0$ only the integer GEMM remains.

Mixed precision by channel permutation (Sec. 4.1, Fig. 7, p.5). For a permutation $P$ of input channels, $Y = XW^\top = (XP)(WP)^\top$ [my notation; the paper states it in words and by picture]. $P$ moves the 128 outlier channels to the end; $WP$ is computed once offline, $XP$ is produced online by the preceding fused operator. The block structure then gives

$$ Y = \underbrace{X_{\text{norm}}W_{\text{norm}}^\top}_{\text{INT4, grouped}} + \underbrace{X_{\text{out}}W_{\text{out}}^\top}_{\text{INT8}} $$

Group quantization and fused GEMM (Sec. 4.2, Fig. 8, p.6). With groups $g$ of 128 contiguous channels, each having its own scales:

$$ Y \approx \sum_{g} s_{X,g}\, s_{W,g}\,\big(\bar X_g \bar W_g^\top\big) $$

Integer partial products on tensor cores (step 1), dequantize each partial to FP16 on CUDA cores (step 2), accumulate in FP16 (step 3). The partial sums cannot be accumulated in integer because the scales differ per group. [Scale indexing per token/row is my reading of "dynamic" plus "group"; the paper does not write this formula.]

Effective bits (footnote 1, p.6), Llama-7B hidden size 4096, 128 outlier channels at 8 bit, 16-bit scale per group of 128:

$$ \frac{(4096-128)\cdot 4 + 128\cdot 8}{4096} + \frac{16}{128} = 4.125 + 0.125 = 4.25 $$

The paper then declines to use this metric, arguing the benefit of W-A quantization in serving is compute, not memory (p.6).

Outlier selection (Sec. 5.1, p.7): the 128 channels with the largest square-sum of activation over the calibration set, i.e. top-128 of $\sum_t x_{t,j}^2$ over channels $j$.

KV-cache (Sec. 4.4, pp.6-7): asymmetric, per attention head, INT4; dequantized to FP16 before the attention computation. Argument: softmax normalization damps K-cache error; V-cache has a small dynamic range and few outlier channels (Fig. 9, p.6).

## Algorithm (pseudocode, assembled from Secs. 4.1-4.5 and 5.1)

```
OFFLINE (per layer, layer-by-layer, single GPU):
  run 128 calibration sentences (WikiText2) through the model
  for each linear input site:
      e_j   = sum over samples/tokens of x_j^2
      idx   = argsort(e) ascending          # 128 largest go last
      store idx as the reorder index for this site
      W     = W[:, idx]                     # static reorder
      W_out = W[:, -128:]  -> INT8 symmetric
      W_nrm = W[:, :-128]  -> INT4 symmetric, group size 128,
                              clip c_W = 0.85, rounding by GPTQ
ONLINE (per forward pass):
  preceding op (layer norm / previous dequant) emits activation already
      reordered by idx and quantized:        # fused, <0.5% runtime
      x_nrm -> INT4 symmetric, per group of 128, scale from this
               input's own max (dynamic), clip c_A = 0.9
      x_out -> INT8
  fused GEMM:
      for each group g: P_g = INT4 tensor-core product
      INT8 product for the outlier block
      dequantize each partial to FP16, sum in FP16
  KV-cache: store K, V in INT4 asymmetric per head;
            FlashInfer kernel dequantizes on load, attention in FP16
```

Not specified in the paper: whether the GPTQ Hessian is built from FP or quantized-input activations, GPTQ damping/block size, whether GPTQ also treats the INT8 outlier columns, how the activation group scale is shared across tokens, and the exact sites that get reorder indices (Fig. 6 shows reorder+requant after each layer norm and requant-only elsewhere).

## Empirical numbers

### Table 3 (p.10): ablation, Llama-7B, WikiText2 PPL

| Step (cumulative) | PPL |
|---|---|
| FP16 | 5.68 |
| W4A4 RTN (per-channel W, per-token A) | 2315.52 |
| + keep 128 outlier channels in FP16 | 11.34 |
| + outliers to INT8 | 11.39 |
| + group size 128 | 6.22 |
| + clipping | 6.13 |
| + GPTQ | 6.04 |
| + KV-cache INT4 | 6.16 |

Reading: mixed precision and group quantization do almost all the work. GPTQ contributes 0.09 PPL, clipping 0.09. This is the single most useful table for a calibration-focused reader: the only calibration-dependent pieces with a measurable effect are outlier-channel identity and GPTQ, and GPTQ is nearly irrelevant here.

### Table 2 (p.8): perplexity, Llama-1 (WikiText2 / PTB / C4)

| Size | Bits | Method | Wiki2 | PTB | C4 |
|---|---|---|---|---|---|
| 7B | - | FP16 | 5.68 | 8.80 | 7.08 |
| 7B | W4A4 | SmoothQuant | 22.62 | 40.69 | 31.21 |
| 7B | W4A4 | OmniQuant | 11.59 | 20.65 | 14.96 |
| 7B | W4A4 | QLLM | 9.65 | - | 12.29 |
| 7B | W4A4 | Atom | 6.16 | 9.62 | 7.70 |
| 7B | W3A3 | SmoothQuant | 2.7e4 | 3.5e4 | 2.6e4 |
| 7B | W3A3 | OmniQuant | 3.4e3 | 7.5e3 | 6.3e3 |
| 7B | W3A3 | Atom | 11.77 | 20.84 | 15.43 |
| 13B | - | FP16 | 5.09 | 8.07 | 6.61 |
| 13B | W4A4 | SmoothQuant | 33.98 | 73.83 | 41.53 |
| 13B | W4A4 | OmniQuant | 10.90 | 18.03 | 13.78 |
| 13B | W4A4 | QLLM | 8.41 | - | 10.58 |
| 13B | W4A4 | Atom | 5.46 | 8.60 | 7.03 |
| 13B | W3A3 | SmoothQuant | 1.3e4 | 1.6e4 | 1.5e4 |
| 13B | W3A3 | OmniQuant | 7.2e3 | 1.6e4 | 1.3e4 |
| 13B | W3A3 | Atom | 8.40 | 15.84 | 10.81 |
| 30B | - | FP16 | 4.10 | 7.30 | 5.98 |
| 30B | W4A4 | SmoothQuant | 109.85 | 142.34 | 87.06 |
| 30B | W4A4 | OmniQuant | 10.34 | 14.91 | 12.49 |
| 30B | W4A4 | QLLM | 8.37 | - | 11.51 |
| 30B | W4A4 | Atom | 4.54 | 7.69 | 6.35 |
| 30B | W3A3 | SmoothQuant | 1.5e4 | 1.6e4 | 1.5e4 |
| 30B | W3A3 | Atom | 6.94 | 12.12 | 9.14 |
| 65B | - | FP16 | 3.53 | 6.91 | 5.62 |
| 65B | W4A4 | SmoothQuant | 88.89 | 278.76 | 283.80 |
| 65B | W4A4 | OmniQuant | 9.18 | 16.18 | 11.31 |
| 65B | W4A4 | QLLM | 6.87 | - | 8.98 |
| 65B | W4A4 | Atom | 3.89 | 7.22 | 5.92 |
| 65B | W3A3 | SmoothQuant | 6.6e8 | 3.7e8 | 4.4e8 |
| 65B | W3A3 | Atom | 5.89 | 9.71 | 7.94 |

### Table 1 (p.8): zero-shot accuracy, average of six tasks (PIQA, ARC-e, ARC-c, BoolQ, HellaSwag, Winogrande)

| Size | FP16 | W4A4 SQ | W4A4 OmniQ | W4A4 QLLM | W4A4 Atom | W3A3 SQ | W3A3 OmniQ | W3A3 Atom |
|---|---|---|---|---|---|---|---|---|
| 7B | 64.04 | 48.23 | 52.65 | 51.84 | 61.78 | 37.28 | 36.28 | 51.37 |
| 13B | 66.39 | 49.63 | 54.63 | 55.28 | 64.66 | 37.36 | 36.58 | 55.81 |
| 30B | 67.46 | 44.90 | 57.38 | 57.87 | 67.07 | 37.00 | - | 58.78 |
| 65B | 70.97 | 46.28 | 59.22 | 59.83 | 69.57 | 37.58 | - | 63.20 |

Per-task cells are in the PDF table; QLLM has no BoolQ entry, so its "Avg." is over five tasks and is not strictly comparable. Per-task Atom W4A4 7B: PIQA 76.28, ARC-e 52.10, ARC-c 38.99, BoolQ 69.79, HellaSwag 69.81, Winogrande 63.69.

### Table 4 (p.11): WikiText2 PPL, W4A4, Llama-2 and Mixtral

| Method | L2-7B | L2-13B | L2-70B | Mixtral 8x7B |
|---|---|---|---|---|
| FP16 | 5.47 | 4.88 | 3.32 | 3.84 |
| SmoothQuant | 83.12 | 35.88 | - | - |
| OmniQuant | 14.61 | 12.3 | - | - |
| Atom (INT4) | 6.03 | 5.27 | 3.68 | 4.41 |
| Atom (FP4) | 6.14 | 5.35 | 3.78 | 4.50 |

### Efficiency (RTX 4090 24 GB, CUDA 11.3; Sec. 5.3, pp.9-10)

- Fused GEMM at batch 512: 3.4x over FP16, 1.9x over INT8 (Fig. 11(a), text p.9).
- Self-attention at batch 128: 1.8x over INT8, 3.5x over FP16 (Fig. 11(b), text p.9).
- End to end, fixed GPU memory: 7.73x over FP16, 2.53x over W8A8; Fig. 10(c) also labels 5.5x over W4A16 (pp.2, 9, 10).
- Latency below 100 ms per token even at batch 256 (p.10). Large-batch points in Fig. 10 are **simulated** (dashed lines) by reusing KV-caches from a smaller batch because 24 GB is not enough (p.9).
- Kernel ablation (Sec. 5.4.2, p.10, batch 4096, Llama-7B config): pure INT4 GEMM about 980 TOPS; with mixed precision 900 TOPS (8% overhead); with group dequantization 770 TOPS, "nearly 18%" above the theoretical INT8 limit.
- Reordering fused into prior operators costs less than 0.5% of runtime (p.5). Versus an LLM.int8-style matrix-decomposition baseline, layer norm + GEMM latency is 25% to 35% better for batch 16-256 (p.10).

## Calibration setup and sensitivity

- **Data:** 128 randomly sampled "sentences" from WikiText2 (Sec. 5.1, p.7), "following prior works" (OWQ, OmniQuant, QLLM).
- **Sequence length: not stated.** [FROM MEMORY: the GPTQ-lineage convention is 128 segments of 2048 tokens; the paper does not confirm this.]
- **What calibration is used for:** (a) picking the 128 outlier channels and hence the reorder indices; (b) the GPTQ Hessian for weights. Activation scales are **not** calibrated: they are computed per input at run time (Sec. 4.3, p.6).
- **Clipping factors** 0.9 (activations) and 0.85 (weights) found by grid search (p.7). The search objective and the data it was run on are not stated; if it was WikiText2 perplexity, this is tuning on the evaluation distribution.
- **Calibration-sensitivity evidence: none.** No sweep over number of samples, calibration dataset, seed, or sequence length. No variance or error bars anywhere.
- **Indirect evidence relevant to sensitivity:**
  - Calibration set is WikiText2 and the headline metric is WikiText2 PPL, yet PTB and C4 degrade proportionally (Table 2), e.g. 7B W4A4: +0.48 / +0.82 / +0.62. So no obvious in-domain overfit at 4 bits.
  - The design argument for dynamic activation quantization is itself a sensitivity claim: static calibrated scales lose the benefit of fine groups because "the actual input might have a different local distribution" (p.6). No number is given to back it; Table 3 has no static-vs-dynamic row.
  - Mixtral footnote 4 (p.11): sharing one reorder index across all experts gives "similar" accuracy to per-expert indices. Suggests outlier-channel identity is a stable property of the residual stream rather than of the particular layer inputs or data. No numbers.
  - GPTQ, the only data-hungry component, is worth 0.09 PPL (Table 3), so the method's exposure to calibration quality is small by construction.

## 2 vs 3 vs 4 bits

- **No 2-bit results at all.** Only W4A4 and W3A3. QuIP's 2-bit is mentioned only in related work (p.11).
- W4A4: near lossless, improving with size. WikiText2 gap to FP16: 7B +0.48, 13B +0.37, 30B +0.44, 65B +0.36 (Table 2). Zero-shot average gap: 2.3 / 1.7 / 0.4 / 1.4 points for 7B / 13B / 30B / 65B (p.7, Table 1).
- W3A3: usable but clearly degraded, and strongly size-dependent. WikiText2: 7B 11.77 (about 2.1x FP16), 13B 8.40, 30B 6.94, 65B 5.89. Zero-shot average drops 12.7 (7B), 10.6 (13B), 8.7 (30B), 7.8 (65B) points [differences computed by me from Table 1].
- Baselines collapse at W3A3: SmoothQuant 1e4 or worse, 6.6e8 on 65B; OmniQuant 3.4e3 to 1.6e4 on 7B/13B even after the authors' hyperparameter search (lr = 1e-4, alpha = 0.75; p.7). Zero-shot for both sits near 36-37%, i.e. roughly chance-level averages.
- The 3-to-4-bit cliff for Atom on 7B is 6.16 -> 11.77, far larger than the FP16-to-4-bit step. No ablation at 3 bits, so it is unknown which component (weights, activations, KV-cache) breaks first.
- W3A3 has no hardware story: all efficiency results are W4A4 only (p.9). It is not stated whether the outliers stay INT8 and the KV-cache INT4 or INT3 in the W3A3 runs.

## Cross-layer / cross-block error and propagation

- The paper contains **no analysis** of error accumulation across layers, no per-layer error plots, and no block-wise objective. Quantization is "layer-by-layer" (p.7) with GPTQ; whether later layers see quantized upstream activations during calibration is not stated.
- Implicit positions worth noting:
  - Atom is a purely local method (per-layer reconstruction via GPTQ at most) and beats OmniQuant, which uses block-wise learned error minimization, by a wide margin at W4A4 and W3A3. The paper does not frame this as a statement about cross-block optimization, but the data say that at W4A4 the representation format (outlier channels at 8 bit, groups of 128, dynamic scales) matters far more than cross-layer error compensation.
  - Dynamic activation scales mean every layer re-fits its quantizer to whatever (already perturbed) input arrives, which absorbs upstream scale drift. This is my inference, not a claim in the paper.
  - KV-cache error: argued to be damped by softmax for K (p.6). Measured cost 0.12 PPL (Table 3).

## Compute cost

- Quantization: single RTX Ada 6000, layer by layer, about 4 hours for Llama-65B (p.7). No numbers for other sizes.
- OmniQuant W3A3 on 30B/65B was skipped "due to the large resource requirement" (p.7).

## Hidden assumptions and implementation tricks

- **Not a pure 4-bit scheme.** 128 of 4096 channels (3.1% on 7B) are INT8 for both weights and activations, plus a 16-bit scale per group of 128: 4.25 effective bits on 7B (p.6). The fraction of INT8 channels shrinks on wider models because 128 is fixed, yet larger models still do better. Baselines are compared as "W4A4" without this overhead.
- **Dynamic, per-group activation quantization** is finer than the per-tensor/per-channel static activation quantization of SmoothQuant/OmniQuant/QLLM. The comparison mixes method and granularity. Table 3's RTN baseline already uses per-token activation scales and still gives 2315.52.
- **Symmetric quantization** for W and A is a hardware choice, not an accuracy choice; asymmetric is used where it is free (KV-cache).
- Outlier channel count (128) and group size (128) are fixed with no sweep.
- SmoothQuant baseline is a re-implementation with alpha grid-searched and "best numbers for each benchmark" reported (p.7), i.e. per-benchmark tuning in favor of the baseline.
- OmniQuant W4A4 uses released checkpoints; QLLM numbers are copied from the QLLM paper.
- The fused GEMM needs custom CUDA kernels in the CUTLASS MMA pipeline; group dequantization costs about 14% of kernel throughput (900 -> 770 TOPS).
- Throughput at large batch is simulated, not measured.
- Throughput workload uses ShareGPT length distributions, multi-round conversations flattened into independent requests, FCFS with continuous batching (p.9).

## Buried findings

No appendix. Items that are easy to miss in the main text:

- Footnote 1 (p.6): the 4.25 effective-bit computation.
- Footnote 2 (p.9): justification of batch 256 as practical, citing a 180B model deployment claim from Splitwise.
- Footnote 3 (p.10): kernel ablation uses batch 4096.
- Footnote 4 (p.11): shared reorder indices across MoE experts work as well as per-expert indices.
- Table 4: FP4 is slightly worse than INT4 everywhere (e.g. 6.14 vs 6.03 on Llama-2-7B); the paper concludes the two formats have "similar" representation capability.
- p.5: FP8 and INT8 are both said to be sufficient for outliers, citing Table 3, but Table 3 only has an INT8 row.

## Contradictions with other work stated by the paper

- Against weight-only quantization (GPTQ, AWQ, SqueezeLLM, QuIP): in batched serving the weight-loading cost is amortized, dense layers are compute-bound, so W4A16 does not deliver throughput (pp.1, 4, 11). Effective-bit/compression-ratio is called the wrong metric for this setting (p.6).
- Against LLM.int8-style mixed precision: irregular memory access; Atom's reordering is 25-35% faster on layer norm + GEMM (p.10).
- RPTQ's reordering is reused but for a different purpose (regular memory layout for mixed precision, not variance reduction within clusters) (p.5).
- Against OmniQuant/QLLM/SmoothQuant: "significant accuracy loss at extremely low-bit precision or lack practical hardware support" (p.11).

## Consistency checks I ran on the extracted numbers

- Table 3 deltas are self-consistent (2315.52 - 11.34 = 2304.18; 11.39 - 6.22 = 5.17).
- Prose "2.3%, 1.7%, 0.4%, 1.4%" zero-shot loss matches Table 1 averages (2.26, 1.73, 0.39, 1.40). These are percentage points, not relative percent.
- Prose "less than 0.4 perplexity increase on all three datasets with Llama-65b" matches Table 2 (0.36, 0.31, 0.30).
- Prose "average 2.3 perplexity increase for Llama-65B" at W3A3 does **not** match my reading of Table 2: (2.36 + 2.80 + 2.32)/3 = 2.49. Either a rounding/reporting slip in the paper or a cell misassignment in extraction; check the PDF table before citing.
- Abstract and intro quote "0.3 WikiText2 perplexity increase for Llama-65B" at W4A4; Table 2 gives 0.36.

## Limitations and open questions

- No calibration ablation of any kind; no seeds or variance.
- No 2-bit; no component ablation at 3 bits.
- Only Llama-family and Mixtral; only perplexity and six multiple-choice tasks. No generation-quality or long-context evaluation, which is where INT4 KV-cache error would be expected to show.
- Outlier channels are fixed offline. What happens under distribution shift where a different set of channels becomes large is untested; dynamic scales would cover magnitude shift but not identity shift.
- Group size and outlier count are untuned; the accuracy/overhead trade-off (group dequant is the dominant kernel overhead) is not mapped.
- Static-vs-dynamic activation quantization is asserted, not measured.
- Fairness of "W4A4" label versus baselines given 8-bit outliers, per-group scales and dynamic quantization.
- The authors expect NVIDIA Blackwell MX-format support to remove the group-quantization overhead (p.11); untested.
- For a cross-layer-error study: Atom is a strong local-only baseline at W4A4/W3A3. An open question is whether block-wise or global error compensation adds anything on top of Atom's format, especially at 3 bits where 7B still loses 6 PPL.
