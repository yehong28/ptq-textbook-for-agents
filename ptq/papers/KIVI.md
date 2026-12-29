# KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache

- **Title on page 1:** "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache" (matches the filename).
- **Authors (p.1):** Zirui Liu*, Jiayi Yuan*, Hongye Jin, Shaochen (Henry) Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu (* equal contribution, order by coin flip).
- **Affiliations (p.1):** Rice University (Liu, Yuan, Zhong, Braverman, Hu); Texas A&M University (Jin); Stevens Institute of Technology (Xu); Carnegie Mellon University (Chen).
- **Venue / date (p.1):** Proceedings of the 41st International Conference on Machine Learning (ICML), Vienna, PMLR 235, 2024. arXiv:2402.02750v2 [cs.CL], 25 Jul 2024.
- **Code (p.1):** https://github.com/jy-yuan/KIVI
- **Source read:** `ptq/inbox/text/KIVI.txt` (page-marked text of `ptq/inbox/pdf/KIVI.pdf`).

## Read coverage

All 15 PDF pages read in full from the page-marked text: main text pp.1-9, acknowledgments/impact statement/references pp.10-11, Appendix A (p.12), B and C (p.13), D (pp.13-15). Figures were read as captions and axis labels only (text extraction): the heatmaps of Figure 2, the NIAH grids of Figure 4 and the memory/throughput plot of Figure 5 carry no numeric values in the text, so no figure-derived numbers are reported below beyond what the prose states. Tables 1-10 extracted cleanly (one cell per line); no garbled table found.

## Relevance caveat for a weight-PTQ survey

This is **not a weight-quantization paper**. It quantizes the **KV cache (activations stored at inference time)** with data-free round-to-nearest. There is **no calibration set at all**, no 3-bit results, and no layer-wise reconstruction objective. It is relevant to the sprint as (a) evidence on 2-bit vs 4-bit activation quantization, (b) an error-propagation argument through the attention mixer, and (c) a claim of orthogonality to weight-only PTQ.

## Core problem

In batched / long-context serving, the KV cache of shape $b \times (l_{prompt}+l_{gen}) \times d$ per layer becomes the memory and speed bottleneck (p.1, p.3). Examples the paper cites: 540B PaLM, batch 512, context 2048: KV cache 3 TB, 3x the parameter size (p.1, citing Pope et al. 2023); OPT-175B, batch 512, prompt 512, output 32: 1.2 TB, 3.8x the weights (p.3, citing Sheng et al. 2023). Prior KV-cache quantization was vanilla 4-bit per-token RTN (FlexGen, H2O, Atom). The paper asks how the cache elements are distributed and along which dimension each of K and V should be grouped to reach 2 bits without tuning.

## Mathematics

**Attention workflow (Sec. 2, pp.2-3).** Prefill: $X_K = XW_K$, $X_V = XW_V$ with $X \in \mathbb{R}^{b\times l_{prompt}\times d}$. Decoding for a new token $t$: $t_K = tW_K$, $t_V = tW_V$, $X_K \leftarrow \mathrm{Concat}(X_K,t_K)$, $X_V \leftarrow \mathrm{Concat}(X_V,t_V)$, then (Eq. 1, p.3)

$$t_Q = tW_Q,\qquad A = \mathrm{Softmax}(t_Q X_K^\top),\qquad t_O = A X_V .$$

**Quantizer (Sec. 3.1, p.3).** $B$-bit asymmetric min-max RTN, applied group-wise:

$$Q(X) = \left\lfloor \frac{X - z_X}{s_X} \right\rceil,\qquad X' = Q(X)\cdot s_X + z_X,\qquad z_X = \min X,\quad s_X = \frac{\max X - \min X}{2^B-1}.$$

Per-token: min/max taken within a token row, over groups of $G$ channels. Per-channel: min/max taken within a channel column, over groups of $G$ tokens (Figure 1, p.2; Algorithm 1, p.12).

**Why K per-channel (Sec. 3.2, p.4).** Key cache has a few fixed channels of very large magnitude (Figure 2, p.4, Llama-2-13B layers 16 and 31, Falcon-7B layers 16 and 20, head 0). With per-token grouping, an outlier channel inflates $s_X$ for every group that contains it, so all normal channels in that group share a coarse step. Per-channel grouping confines the large step to the outlier channel. Measured error metrics: $\|(X_K - X_K')/X_K\|_F$ and $\|(A-A')/A\|_F$ with $A' = \mathrm{Softmax}(t_Q X_K'^\top)$.

**Why V per-token (Sec. 3.2, pp.4-5).** V has no outlier pattern, and its raw reconstruction error is actually slightly lower per-channel (Table 2). The relevant quantity is the attention output. Row-wise (Eq. 2, p.5):

$$[AX_V]_{i*} = \sum_{j=1}^{l_{prompt}} A_{ij}\,[X_V]_{j*} .$$

Derivation of the argument: the output error is $[A(X_V - X_V')]_{i*} = \sum_j A_{ij}\,[E]_{j*}$ with $E = X_V - X_V'$. Because $A$ is highly sparse (84.3% attention sparsity, Table 2), only a few rows $j$ carry weight. Under per-token quantization, $[E]_{j*}$ depends only on token $j$'s own range, so the error of the few attended tokens is not inflated by other tokens. Under per-channel quantization, the step for every token in a group is set by the max-min over $G$ tokens in that channel, so an important token inherits a step size set by other tokens. The paper measures $\Delta = \|(AX_V - AX_V')/AX_V\|_F$. This sparsity argument is stated as intuition, not proved.

**Streaming split (Sec. 3.3, p.5).** $X_{K_g} = X_K[:l-r]$, $X_{K_r} = X_K[l-r:]$; only $Q(X_{K_g})$ is stored quantized, $X_{K_r}$ stays full precision. Attention logits by tiled matmul (Eq. 3, p.5):

$$A_g = t_Q\,Q(X_{K_g}^\top),\quad X_{K_r} = \mathrm{Concat}([X_{K_r}, t_K]),\quad A_r = t_Q X_{K_r}^\top,\quad A = \mathrm{Concat}([A_g, A_r]).$$

Expected full-precision window: $R/2$ tokens for K (flushed in blocks of $R$), $R$ tokens for V (queue) (p.6).

## Algorithm (Algorithm 1, Appendix A, p.12)

```
params: group size G, residual length R

Prefill(X in R^{l_prompt x d}):
    X_K = X W_K ; X_V = X W_V
    X_Vg = X_V[: l_prompt - R] ; X_Vr = X_V[l_prompt - R :]
    Q(X_Vg) = GroupQuant(X_Vg, dim=token, numGroup = d // G)
    Q(X_Kg), X_Kr = KeyQuant(X_K)
    cache = Q(X_Kg), X_Kr, Q(X_Vg), X_Vr
    return X_K, X_V              # exact tensors go to the next layer

Decoding(cache, t in R^{1 x d}):
    t_Q = t W_Q ; t_K = t W_K ; t_V = t W_V
    X_Kr = Concat(X_Kr, t_K) ; X_Vr = Concat(X_Vr, t_V)
    if len(X_Kr) == R:
        Q(X_Kr), _ = KeyQuant(X_Kr)
        Q(X_Kg) = Concat(Q(X_Kg), Q(X_Kr)) ; X_Kr = empty
    if len(X_Vr) > R:
        Q(X_Vr') = GroupQuant(X_Vr[:-R], dim=token, numGroup = d // G)
        Q(X_Vg) = Concat(Q(X_Vg), Q(X_Vr')) ; X_Vr = X_Vr[-R:]
    A = Concat(t_Q Q(X_Kg)^T, t_Q X_Kr^T)
    A_g = Softmax(A)[:-R] ; A_r = Softmax(A)[-R:]
    t_O = A_g Q(X_Vg) + A_r X_Vr
    return t_O

KeyQuant(X_K in R^{l x d}):
    r = l % R
    X_Kg = X_K[: l - r] ; X_Kr = X_K[l - r :]
    Q(X_Kg) = GroupQuant(X_Kg, dim=channel, numGroup = l // G)
    return Q(X_Kg), X_Kr
```

Notes on the pseudocode as printed: (i) `KeyQuant` uses `r = l % R`, while Sec. 3.3 (p.5) says $l-r$ must be divisible by $G$; consistent only because $R$ is required to be divisible by $G$. (ii) The split `Softmax(A)[:-R]` / `[-R:]` assumes the K residual and V residual have the same length, which is not true in general (K residual is between 0 and R-1 tokens, V residual is R); the paper does not comment on this. (iii) `numGroup = l // G` is written with $l$, not $l-r$.

## Empirical numbers

**Setup (Sec. 4.1, p.6).** Models: Llama-2-7B/13B (+Chat), Falcon-7B (multi-query attention), Mistral-7B; appendix adds Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.2, LongChat-7B-v1.5-32K. Hugging Face Transformers. $G=32$ in all experiments, $R=128$ unless stated. LM-Eval generation tasks: CoQA (EM), TruthfulQA (BLEU), GSM8K (EM), default dataset parameters. LongBench: max sequence length 8192 for Mistral, 4096 for others. Footnote 1 (p.6): closed-end tasks such as MMLU are excluded because they use one decoding step and so do not exercise a compressed cache.

**Table 1 (p.3), Llama-2-13B, fake quantization, G=32, CoQA / TruthfulQA:**

| Config | CoQA | TruthfulQA |
|---|---|---|
| 16bit | 66.37 | 29.53 |
| 4bit (K-T, V-T) | 66.48 | 29.51 |
| 2bit (K-T, V-T) | 52.93 | 24.98 |
| 2bit (K-C, V-C) | 2.88 | 0.74 |
| 2bit (K-T, V-C) | 2.80 | 0.26 |
| 2bit (K-C, V-T) | 63.53 | 28.60 |

**Table 2 (p.4), Llama-2-13B, relative error averaged over all layers and heads** (units not stated in the table; the bit-width used is not stated either):

| Metric | Per-token | Per-channel |
|---|---|---|
| K: avg $\|(X_K-X_K')/X_K\|_F$ | 13.67 | 4.55 |
| K: avg $\|(A-A')/A\|_F$ | 47.00 | 9.60 |
| V: avg $\|(X_V-X_V')/X_V\|_F$ | 4.57 | 3.73 |
| V: avg $\Delta$ (attention output) | 3.55 | 49.89 |

Attention sparsity: 84.3%. Text (p.4): per-token K gives "almost 5x" larger attention score error; per-token V gives "almost 15x" smaller $\Delta$ than per-channel (49.89/3.55 = 14.05).

**Table 3 (p.8), CoQA / TruthfulQA / GSM8K.** Fake-quant rows quantize every token; KIVI rows keep the residual window in full precision.

| Model | Config | CoQA | TruthfulQA | GSM8K |
|---|---|---|---|---|
| Llama-2-7B | 16bit | 63.88 | 30.76 | 13.50 |
| | 4bit (K-T, V-T) | 64.82 | 29.85 | 12.28 |
| | 2bit (K-C, V-T) | 59.08 | 33.10 | 5.76 |
| | 2bit (K-T, V-T) | 39.88 | 18.29 | 0.83 |
| | 2bit (K-C, V-C) | 3.60 | 0.27 | 0.00 |
| | 2bit (K-T, V-C) | 1.30 | 0.49 | 0.08 |
| | KIVI-4 | 63.78 | 30.80 | 13.80 |
| | KIVI-2 | 63.05 | 33.95 | 12.74 |
| Llama-2-13B | 16bit | 66.37 | 29.53 | 22.67 |
| | 4bit (K-T, V-T) | 66.73 | 29.14 | 20.92 |
| | 2bit (K-C, V-T) | 63.53 | 28.60 | 12.21 |
| | 2bit (K-T, V-T) | 52.93 | 24.98 | 4.55 |
| | 2bit (K-C, V-C) | 2.88 | 0.74 | 0.00 |
| | 2bit (K-T, V-C) | 2.80 | 0.26 | 0.08 |
| | KIVI-4 | 66.38 | 29.49 | 23.65 |
| | KIVI-2 | 66.23 | 29.84 | 20.77 |
| Falcon-7B | 16bit | 59.83 | 23.20 | 4.55 |
| | 4bit (K-T, V-T) | 58.53 | 22.94 | 3.26 |
| | 2bit (K-C, V-T) | 43.93 | 20.82 | 1.29 |
| | 2bit (K-T, V-T) | 25.72 | 0.91 | 0.53 |
| | 2bit (K-C, V-C) | 41.95 | 17.11 | 1.52 |
| | 2bit (K-T, V-C) | 19.53 | 0.94 | 0.15 |
| | KIVI-4 | 59.67 | 22.58 | 4.47 |
| | KIVI-2 | 57.48 | 24.98 | 3.41 |
| Mistral-7B | 16bit | 67.40 | 30.45 | 38.36 |
| | 4bit (K-T, V-T) | 67.80 | 29.83 | 36.85 |
| | 2bit (K-C, V-T) | 61.65 | 29.64 | 26.46 |
| | 2bit (K-T, V-T) | 54.55 | 25.86 | 5.00 |
| | 2bit (K-C, V-C) | 24.40 | 24.86 | 2.27 |
| | 2bit (K-T, V-C) | 10.73 | 19.12 | 0.99 |
| | KIVI-4 | 66.95 | 30.49 | 37.30 |
| | KIVI-2 | 66.35 | 32.17 | 36.01 |

**Table 4 (p.9), LongBench averages over 8 tasks (16bit / KIVI-4 / KIVI-2):** Llama2-7B 44.52 / 44.59 / 44.27; Llama2-13B 44.85 / 44.48 / 44.69; Llama2-7B-Chat 45.95 / 45.83 / 45.67; Llama2-13B-Chat 45.96 / 46.44 / 45.52; Falcon-7B 8.71 / 8.78 / 7.95; Mistral-7B 46.58 / 46.56 / 45.85. Notable per-task cells: Llama2-7B MultiNews 3.51 -> 1.14 at KIVI-2; Llama2-13B MultiNews 3.71 -> 6.19 at KIVI-2; Falcon-7B MultiNews 11.09 -> 6.78 and TREC 13.00 -> 10.00 at KIVI-2; Mistral-7B MultiNews 19.99 -> 17.92 at KIVI-2.

**Table 5 (p.9), ablation on Llama2-13B GSM8K (KIVI-2):** group size 32 / 64 / 128 at R=128: 20.77 / 21.00 / 17.29. Residual length 32 / 64 / 96 / 128 at G=32: 20.62 / 19.86 / 20.55 / 20.77.

**Table 6 (p.13), R=128 vs R=32, CoQA / TruthfulQA / GSM8K:** Llama-2-7B KIVI-2: 63.05 / 33.95 / 12.74 (R128) vs 62.85 / 33.01 / 13.57 (R32). Llama-2-13B KIVI-2: 66.23 / 29.84 / 20.77 vs 66.57 / 29.35 / 20.62. Falcon-7B KIVI-4: 59.67 / 22.58 / 4.47 vs 59.73 / 22.96 / 3.94; KIVI-2: 57.48 / 24.98 / 3.41 vs 57.50 / 25.70 / 2.20. Mistral-7B KIVI-2: 66.35 / 32.17 / 36.01 vs 65.90 / 31.21 / 34.34.

**Table 7 (p.14), LongBench averages R128 vs R32 (KIVI-2 unless noted):** Llama2-7B 44.27 / 44.08; Llama2-13B 44.69 / 44.75; Llama2-7B-Chat 45.67 / 45.33; Llama2-13B-Chat 45.52 / 45.49; Falcon-7B KIVI-4 8.78 / 8.88, KIVI-2 7.95 / 8.07; Mistral-7B 45.85 / 45.74.

**Table 8 (p.14), Llama-3-8B-Instruct, LongBench 15 tasks, avg:** baseline 45.21, KIVI-2 44.37, KIVI-4 45.31. Largest KIVI-2 drops: LCC 57.00 -> 50.84, RepoBench-P 51.22 -> 46.65 (KIVI-4: 57.36, 52.03).

**Table 9 (p.14), Mistral-7B-Instruct-v0.2, avg:** baseline 43.54, KIVI-2 42.43, KIVI-4 43.53. Largest KIVI-2 drop: PR (passage retrieval) 89.33 -> 80.83 (KIVI-4: 89.42); MultiFieldQA 47.13 -> 44.88.

**Table 10 (p.15), LongChat-7B-v1.5-32K, avg:** baseline 38.72, KIVI-2 38.30, KIVI-4 38.79. MultiFieldQA 43.15 -> 41.02 at KIVI-2.

**Figure 4 (p.7), needle-in-a-haystack:** Llama-3-8B-Instruct (20K words, 27K tokens) and Mistral-7B-Instruct-v0.2 (20K words, 30K tokens), baseline vs KIVI-2 vs KIVI-4. Prose claim: retrieval ability is maintained at 2 bits. No numeric scores in the text. Setup in Appendix B (p.13): passkey template of Mohtashami and Jaggi (2023), 7-digit passkey, Paul Graham essays as filler.

**Efficiency (Sec. 4.2.4, pp.7-8; Figure 5, p.8).** ShareGPT-synthesised workload following vLLM, average prompt length 161 and output length 338; Llama-2-7B; single NVIDIA A100 80GB; batch size increased until OOM; KIVI with R=32 and R=128 vs FP16. Claims: up to 4x larger batch size, 2.35x to 3.47x throughput, 2.6x lower peak memory including weights (abstract p.1, p.2). Per-batch-size values exist only in the Figure 5 plot and were not extractable.

## Calibration setup and calibration sensitivity

**None.** The method is tuning-free and data-free: scale and zero-point are the min/max of each group of the live cache at inference time (Sec. 3.1, p.3). There is no calibration dataset, sample count or calibration sequence length to report, and therefore no calibration-sensitivity evidence. The paper explicitly rules out optimization-based methods such as GPTQ for the KV cache "due to the overhead" of the streaming setting (p.3). The closest thing to a sensitivity study is the hyperparameter ablation in Table 5 (group size and residual length) on a single model and task.

## 2-bit vs 3-bit vs 4-bit

- **3-bit: not evaluated anywhere in the paper.**
- **4-bit:** naive per-token RTN on both K and V is already near lossless on CoQA and TruthfulQA (Table 1, Table 3; OB 1, p.3), though it loses on GSM8K: 13.50 -> 12.28 (Llama-2-7B), 22.67 -> 20.92 (Llama-2-13B), 4.55 -> 3.26 (Falcon-7B), 38.36 -> 36.85 (Mistral-7B) (Table 3, p.8). KIVI-4 recovers these (13.80, 23.65, 4.47, 37.30).
- **2-bit:** the grouping dimension becomes decisive. Per-token on both collapses (GSM8K 0.83 / 4.55 / 0.53 / 5.00). Any V per-channel configuration is near zero on Llama. K-C/V-T is the best fake-quant setting but still far from full precision on GSM8K (5.76 / 12.21 / 1.29 / 26.46). KIVI-2, which adds the full-precision window, gets 12.74 / 20.77 / 3.41 / 36.01 (Table 3).
- **The 2-bit gap is closed mostly by the full-precision residual window, not by the asymmetric grouping alone** (Sec. 4.2.1, p.6). Compare fake 2bit (K-C, V-T) with KIVI-2 in Table 3.
- **Falcon-7B (multi-query attention, one KV head) needs 4 bits**; the paper says 2-bit "may have a large accuracy drop" (p.6). LongBench average 8.71 -> 7.95 at KIVI-2 vs 8.78 at KIVI-4 (Table 4).
- With grouped-query attention models (8 KV heads instead of 32; Table 8 and 9 captions, p.14), KIVI-2 shows visible task-level drops (Llama-3 LCC -6.16, Mistral-v0.2 PR -8.50) while KIVI-4 does not. The paper does not discuss this in the text, but it fits the Falcon remark that an already head-compressed cache is harder to quantize to 2 bits.

## Cross-layer error interaction and error propagation

- **Within a layer:** the central analytic claim is that quantization error in V propagates through the attention mixer $A$, so the right error metric is $\Delta$ on $AX_V$, not the reconstruction error of $X_V$. Table 2 is a direct counter-example to using local reconstruction error as a proxy: V per-channel has lower reconstruction error (3.73 vs 4.57) but 14x higher output error (49.89 vs 3.55). This is the most transferable finding for a cross-layer-error discussion.
- K error propagates through the softmax: K reconstruction error ratio is about 3x (13.67 vs 4.55) but attention-score error ratio is about 4.9x (47.00 vs 9.60) (Table 2).
- **Across layers:** during prefill, "the exact key and value tensors are passed to the next layers, although only the quantized KV cache is retained in memory" (p.5; Algorithm 1 returns $X_K, X_V$). So prompt-token hidden states carry no quantization error across layers at prefill time; error enters only during decoding, when later tokens attend to quantized cache entries, and it then accumulates over generated tokens and through layers. The paper does not quantify this accumulation per layer or per decoding step.
- Table 2 statistics are averaged over all layers and heads; no per-layer breakdown of error is given. Figure 2 shows two layers per model, head 0 only.
- Task-level evidence of accumulation: multi-step generation (GSM8K) degrades far more than CoQA under fake 2-bit quantization (Table 3), and the fix is keeping recent tokens exact.

## Compute cost

- No calibration or optimization cost. Runtime cost is group-wise min/max quantization of flushed blocks plus dequantization fused into matmul (`Q_MatMul`, CUDA) and a group-wise quantization kernel in Triton (p.6).
- Memory overhead: at most $R$ full-precision tokens each for K and V per layer; $R \le 128$ (p.5). Scale/zero-point storage per group of 32 is not accounted for in the text; effective bits per element are not reported.
- Throughput gain comes from fitting a larger batch, not from faster per-token compute (Figure 5 caption, p.8). The paper states the speed-up "can be greatly increased" by fusing quantization with preceding ops and that reducing quantization overhead in prefill and decoding is future work (p.8, p.9), which implies the current implementation has nontrivial per-step overhead.

## Hidden assumptions and implementation tricks

- Fake-quant per-channel baselines use zero-padding so token counts divide evenly into groups (p.3). Zero-padding changes the min/max of the last group; not analysed.
- Min-max range with no clipping; at 2 bits there are only 4 levels per group, so results depend heavily on the outlier structure being fixed per channel.
- $R$ must be divisible by $G$ (p.5).
- KIVI numbers are not directly comparable with the fake-quant rows: fake rows quantize all tokens, KIVI keeps up to 128 recent tokens exact. For short-context tasks (CoQA, GSM8K prompts) a large share of the context may be inside the full-precision window; the paper does not report what fraction of tokens is actually quantized per task.
- "2bit" is nominal; scale and zero-point overhead per 32-element group and the FP16 residual are extra.
- Evaluation deliberately excludes single-step logit tasks (footnote 1, p.6) and reports no perplexity.
- The V-per-token argument relies on attention sparsity (84.3% measured on Llama-2-13B only).

## Findings buried in appendices

- R=32 performs comparably to R=128 on most cells (Tables 6, 7, pp.13-14) and gives a "significantly higher memory compression rate" and throughput (Appendix C, p.13). Exceptions: Mistral-7B GSM8K 36.01 -> 34.34 and Falcon-7B KIVI-2 GSM8K 3.41 -> 2.20 at R=32 (Table 6).
- KIVI-2 on GQA models has task-level regressions not mentioned in the main text: Llama-3-8B LCC 57.00 -> 50.84, RepoBench-P 51.22 -> 46.65 (Table 8); Mistral-7B-Instruct-v0.2 PR 89.33 -> 80.83 (Table 9).
- Algorithm 1 details (see pseudocode notes above), including the residual-length mismatch between K and V in the softmax split.

## Internal inconsistencies noticed

- Llama-2-13B "4bit (K-T, V-T)" is 66.48 / 29.51 in Table 1 (p.3) but 66.73 / 29.14 in Table 3 (p.8), although Table 1 says "check the whole evaluation in Table 3" and Sec. 4.2.1 says the fake quantization "is exactly the same as in Table 1". All other shared rows match.
- Text says Llama and Mistral have "only up to 2% accuracy drop" at 2 bits (p.6); Mistral-7B GSM8K drops 38.36 -> 36.01 (2.35 points) (Table 3).
- Residual-length ablation is non-monotonic (64 is worst at 19.86, Table 5) and the paper says there is "no consistent pattern", yet concludes a reasonably large residual length is important; the evidence for importance is the fake-vs-KIVI gap in Table 3 (effectively R=0 vs R=128), not Table 5.
- Table 4 caption points to "Mistral-7B-v0.2 and LongChat-7b-v1.5" in "Table 10 and Table 9", order swapped relative to the actual tables (Table 9 is Mistral-v0.2, Table 10 is LongChat).
- Several TruthfulQA BLEU scores improve under 2-bit quantization (Llama-2-7B 30.76 -> 33.95, Mistral 30.45 -> 32.17, Falcon 23.20 -> 24.98), unexplained; suggests metric noise of a few points. No seeds or variance reported anywhere.

## Contradictions / positioning against other work stated in the paper

- SmoothQuant can compress the KV cache to 8 bits with minor loss but "faces a significant accuracy drop when scaled down to 4bit or less" (p.8, attributed to Zhao et al. 2024 / Atom).
- GPTQ-style optimization-based methods are declared unsuitable for KV cache because of streaming overhead (p.3).
- FlexGen uses 4-bit group-wise quantization for both K and V per-token (p.3, p.8); KIVI's OB 1 says this is fine at 4 bits but fails at 2 bits.
- Atom also reports that keys have more outliers than values; KVQuant (Hooper et al. 2024) is cited as concurrent work with a similar observation and approach (p.9).
- The key-channel outlier finding is said to be consistent with AWQ, SmoothQuant and LLM.int8() on activation outliers (p.2, p.4).
- Weight-only quantization (AWQ, GPTQ, SqueezeLLM), token eviction (H2O, Scissorhands, StreamingLLM) and system methods (vLLM, S3) are called orthogonal and combinable (pp.8-9), but **no combined experiment with weight quantization is reported**.

## Limitations and open questions

- No 3-bit point; no bit-width sweep on Table 2 metrics; Table 2 bit-width unstated.
- No interaction study with weight PTQ: does KV-cache error compound with 2/3/4-bit weight error? Claimed compatible (p.6) without data.
- No per-layer or per-step error accumulation analysis; no perplexity.
- No variance / seeds; small-magnitude differences (e.g. Table 5) are within plausible noise.
- Largest model is 13B; Table 2 analysis only on Llama-2-13B.
- 2-bit weakness on MQA/GQA models is acknowledged only for Falcon.
- Fraction of the cache actually quantized per benchmark is not reported, so the effective compression on the short LM-Eval tasks is unknown.
- Quantization overhead in prefill/decoding is acknowledged as future work (p.9).
- Mixed-precision or learned/clipped ranges are not explored. [FROM MEMORY] Later KV-cache work (e.g. KVQuant's non-uniform, pre-RoPE, offline-calibrated quantizers) takes the calibrated route that KIVI avoids; details not verified against any PDF in this sprint.
