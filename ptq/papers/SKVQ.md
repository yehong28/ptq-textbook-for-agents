# SKVQ: Sliding-window Key and Value Cache Quantization for Large Language Models

- **Title check (p.1)**: the title printed on page 1 is "SKVQ: Sliding-window Key and Value Cache Quantization for Large Language Models". It matches the assigned paper and the filename.
- **PDF**: `ptq/inbox/pdf/SKVQ.pdf` (16 pages; page count confirmed by a byte scan of the page tree)
- **Authors (p.1)**: Haojie Duanmu*, Zhihang Yuan*, Xiuhong Li†, Jiangfei Duan, Xingcheng Zhang, Dahua Lin (* equal contribution, † corresponding author)
- **Affiliations (p.1)**: Shanghai AI Laboratory (Duanmu, Duan, Zhang, Lin); Shanghai Jiao Tong University (Duanmu); Houmo AI (Yuan); Peking University (Li); CUHK (Duan, Lin)
- **Venue (running header on every page; acknowledgments p.10)**: conference paper at COLM 2024
- **arXiv stamp (p.1 margin)**: arXiv:2405.06219v3 [cs.LG], 12 Nov 2024
- **Code**: no code link is printed anywhere in the 16 pages. The only GitHub URL is the Needle-in-a-Haystack benchmark in the references (p.11). [FROM MEMORY] the official repository is github.com/cat538/SKVQ; not verified in this pass.
- **Funding (p.10)**: National Key R&D Program of China, grant 2022ZD0160202

## Read coverage

- 16 pages, all read in full: main text pp.1-10 (Sections 1-5), references pp.10-12, appendix pp.13-16. The appendix is numbered as Sections 6-10, not lettered. No page was skimmed.
- Read both ways: the page-marked text `ptq/inbox/text/SKVQ.txt`, and all six rendered chunks under `ptq/inbox/text/2405.06219/` (p001-003 through p016-016). Every equation, table, the algorithm box and every figure was seen as typeset.
- Not printed: plotted values in Figure 1 (line plot, p.2), Figure 4 (bars, p.7) and Figure 6 (bars, p.9). The first pass gave axis ticks and qualitative order only. The needle heatmaps (Figures 5 and 7) carry colours per cell; only the overall scores in the panel titles are printed. Figure 2 (p.3) is an illustration with no model or layer named.
- [verifier] Those values are not lost: they sit in the PDF chunks, and the verification pass recovered them. Figures 1, 4 and 6 are embedded as vector drawings, so every marker and bar top has exact coordinates, which the tick-mark coordinates of the same drawing turn into data values. The method reproduces every number that can be cross-checked against a table: the FP16 bars of Figure 4 come out at 48.66 and 38.50 (Table 1 averages), the FP16 line of Figure 1 at 36.96 (mean of the two Table 1 cells), and two SKVQ markers of Figure 1 at 35.805 and 36.51 (Table 4). The heatmaps are raster images; each cell colour was matched to the colour bar drawn in Figure 5, and the 300 cell scores of each panel add up to the printed panel title to within 0.05 for all seven distinct panels (for the one panel that carries two titles, the KIVI K2V2-g128 heatmap, the sum matches the Figure 7 title and not the Figure 5 one). Such values are labelled "recovered" below. They are read from the figures; the authors do not print them.
- Tags: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic or criticism. [verifier] = added or changed by the independent verification pass (see the Verification log at the end). Statements about other papers come from the notes in `ptq/papers/`, not from re-reading those PDFs.

## Core problem

Scope first: this paper quantizes only the KV cache (activations stored between decode steps). Weights stay FP16 and no other activation is quantized. Its use for a weight-PTQ project is a 2/3/4-bit KV table, a calibrated-clipping recipe for dynamic ranges, a permutation (reorder) argument, and a quantified case for keeping a few tokens exact.

Long-context and large-batch decoding is memory-bound: the KV cache takes a significant amount of memory and of the bytes read per decode step (p.1), and dominates both once batch size and sequence length are large (p.15). Earlier KV-cache quantizers (KVQuant, WKVQuant, KIVI) lose accuracy at very low bit-widths (p.2, Figure 1; of the three, the figure plots only KIVI). The paper gives two diagnoses.

1. Channel ranges differ strongly, and being an outlier is relative: the largest channels are outliers to the medium ones, and the medium ones to the small ones (p.4). A group that shares one scale and zero-point is dominated by its largest channel, and at low bit-widths nearly every other element lands on the same level (pp.3-4). Per-channel smoothing factors do not fix this because magnitudes also vary along the token axis, by several-fold to tens-fold for some non-outlier channels (p.4).
2. Quantization error accumulates along the sequence, while attention is local, so recent tokens matter most (p.5). Locality is cited from prior work (Kovaleva et al. 2019; Beltagy et al. 2020; Ge et al. 2023); accumulation is stated without a citation. The paper measures neither directly; the window ablation (Figure 6) is the only indirect evidence.

The fix has three parts: (a) permute channels offline so that each quantization group holds channels with similar statistics; (b) quantize each token dynamically per group, asymmetric, with a clipping scale per group calibrated offline; (c) keep the most recent w tokens, plus tokens picked by filter rules (the first few tokens, as attention sinks), in full precision. Claimed outcome: 2-bit keys and 1.5-bit values with small loss (abstract, p.1); 1M-token context for a 7B model on one 80 GB GPU and up to 7x faster decoding, both from an analytical roofline model (p.2; Appendix 9, p.15).

## Mathematics

The paper has three numbered equations and no theorem or bound.

**Uniform quantizer (unnumbered, Sec. 3.1, p.3).** Float tensor $\mathbf X$, step $h$, zero-point $z$, $N$ bits:

$$Q(\mathbf X)=\mathrm{clamp}\!\left(\left\lfloor\frac{\mathbf X-z}{h}\right\rceil,\;0,\;2^N-1\right)$$

**Dynamic per-token parameters (unnumbered, p.4).** Recomputed for every token from that token's own minimum and maximum:

$$h=\frac{\max(\mathbf X)-\min(\mathbf X)}{2^N-1},\qquad z=\frac{\min(\mathbf X)}{h}$$

**Clipped dynamic quantization (Eq. 2, p.4).** Clipping scale $\alpha\in(0,1]$, one per group:

$$f(\alpha,\mathbf X)=\mathrm{clamp}\!\left(\left\lfloor\frac{\mathbf X-z}{h}\right\rceil,0,2^N-1\right),\qquad h=\frac{\alpha\,(\max(\mathbf X)-\min(\mathbf X))}{2^N-1},\qquad z=\frac{\alpha\,\min(\mathbf X)}{h}$$

[mine] As printed these are dimensionally inconsistent: $z$ is defined in units of steps ($\min/h$) but subtracted from $\mathbf X$ before dividing by $h$. The reading that agrees with Algorithm 1 (p.13), which multiplies both the group minimum and the group maximum by the clipping value, is, with $m=\min\mathbf X$ and $M=\max\mathbf X$:

$$q=\mathrm{clamp}\!\left(\left\lfloor\frac{\mathbf X-\alpha m}{h}\right\rceil,0,2^N-1\right),\qquad \hat{\mathbf X}=h\,q+\alpha m,\qquad h=\frac{\alpha\,(M-m)}{2^N-1}.$$

Check: $x=\alpha m\mapsto0$ and $x=\alpha M\mapsto2^N-1$, so the representable interval is $[\alpha m,\alpha M]$. The dequantization formula is not printed in the paper.

Consequences [mine]:
- One $\alpha$ pulls both ends toward zero, not toward the middle of the range. It is a two-sided clip only when $m<0<M$. For a single-signed group ($0<m$) and $\alpha<1$ the lower end moves away from the data to $\alpha m<m$, so part of the grid covers $[\alpha m,m)$ where nothing lies while the top is clipped. OmniQuant's weight clipping learns separate factors for the two ends (OmniQuant note); SKVQ does not.
- Local trade-off for one group and one token, assuming rounding error uniform within a step:

$$\mathrm{MSE}(\alpha)\approx\Pr[\alpha m\le x\le\alpha M]\cdot\frac{\alpha^2(M-m)^2}{12\,(2^N-1)^2}+\mathbb E\big[(x-\alpha M)^2\,\mathbb 1_{x>\alpha M}\big]+\mathbb E\big[(\alpha m-x)^2\,\mathbb 1_{x<\alpha m}\big]$$

  The rounding term is $\alpha^2(M-m)^2/108$ at $N=2$, $/588$ at $N=3$, $/2700$ at $N=4$, which is why clipping pays most at 2 bits. The paper does not minimise this local error; it minimises Eq. 3.
- $N=1.5$ is used in the experiments, but Eq. 2 has no meaning for non-integer $N$ (the top code $2^{1.5}-1\approx1.83$ is not an integer; $2^{1.5}\approx2.83$ levels). The 1.5-bit quantizer is never defined in the paper. [FROM MEMORY] the released code treats 1.5 bits as three levels, i.e. $\log_2 3\approx1.585$ bits of entropy per element; unverified.

**Clip objective (Eq. 3, p.4).** For each transformer block, with $O$ the attention-module output and $O^q$ the same output with the KV cache quantized:

$$\alpha^*=\arg\min_\alpha\mathcal L(\alpha),\qquad\mathcal L(\alpha)=\mathrm{MSE}(O^q,O)$$

Because the cache only exists at run time, the problem is solved offline on calibration data, giving $\hat\alpha^*$ per group, shared by all tokens (p.5). Not stated: the search method (grid or gradient), whether block inputs during calibration come from the full-precision or the quantized prefix, whether the window is active while calibrating, and whether key and value clips are searched jointly.

**Channel reorder (Eq. 1, p.4).** Attention is written single-head, without scaling or mask, as $O=\mathrm{Softmax}(QK^\top)\cdot V\cdot W_o$ and transformed to

$$O=\mathrm{Softmax}\big(P_kQ\cdot(K^\top P_k^\top)\big)\cdot P_vV\cdot W_oP_v^\top,\qquad P_k,P_v\in\mathbb R^{C_{in}\times C_{in}}$$

with $P_k$, $P_v$ the reorder matrices for keys and values. The index comes from extracting a distribution feature per channel and clustering channels with K-means (p.4). Which feature, how many iterations and what initialisation are not given. Groups end up with unequal sizes; the number of clusters is chosen so that the average group size equals the target (p.7).

[mine] Eq. 1 as printed does not type-check with tokens as rows ($Q,K,V\in\mathbb R^{l\times d}$, the convention of Algorithm 1): $P_kQ$ would need $l=d$. The intended identity, using $P^\top P=I$:

$$(QP_k^\top)(KP_k^\top)^\top=QP_k^\top P_kK^\top=QK^\top,\qquad(VP_v^\top)(P_vW_o)=VW_o$$

So the cache holds $KP_k^\top$ and $VP_v^\top$ (columns permuted), produced by permuting the output channels of $W_k$ and $W_v$; the query projection takes the same $P_k$, and the input side of $W_o$ takes $P_v$. The paper states this fusion in words (p.4 and footnote 2). Two constraints it does not discuss:
- Multi-head attention. $QK^\top$ and $AV$ are computed per head, so a fused permutation has to be block-diagonal over heads. RPTQ, which SKVQ follows, clusters per head (RPTQ note). SKVQ does not say whether its K-means runs per head or over the full width; Algorithm 1 uses $d\times d$ matrices.
- RoPE. Llama and Mistral rotate fixed pairs of query and key channels by position-dependent angles after the projection (see the KVQuant note). Permuting the outputs of $W_k$ does not commute with that rotation unless the rotary pairing and frequencies are permuted as well. The paper never mentions RoPE or whether keys are cached before or after it. Algorithm 1 applies an explicit `reorder` to the cache at attention time, which would make the fusion question moot but contradicts the statement that no explicit reorder is needed; it does not show where RoPE is applied. [FROM MEMORY] the released code exposes a `pre_rope` switch in its quantizer configuration; low confidence, unverified.

**Storage accounting (p.9).** Per-token, per-group scale and zero-point are metadata. For 2-bit codes at group size 32 the paper computes $2+16\cdot2/32=3$ average bits with FP16 parameters and 2.5 with FP8, a 16.7% reduction. The FP8 expression is printed as "2 + 82/32", a typo for $2+8\cdot2/32$. General form [mine], with $p$ bits per stored parameter and average group size $G$:

$$\bar b=N+\frac{2p}{G}$$

This reproduces Table 4 (2.125, 2.25, 2.5 for $G$ = 128, 64, 32 at $p=8$) and Table 2 (4.25, 3.25, 2.25 at $G=64$, $p=8$). The reorder index and clip scales are static per layer and do not grow with context.

[mine] None of the printed average-bit figures includes the full-precision window or the sink tokens. With $W$ window tokens and $s$ sink tokens in FP16 over a context of $L$ tokens:

$$b_{\mathrm{eff}}(L)=\bar b+\frac{(W+s)(16-\bar b)}{L}$$

For $W=128$, $s=5$, $\bar b=2.125$: 2.58 bits at $L=4096$, 2.18 at $L=32{,}000$, 2.13 at $L=200{,}000$. The paper's own remark is limited in the same way: it calls the overhead of a window of about 128 tokens negligible in long-context scenarios (p.9). It prints no figure for that overhead; the formula above supplies one.

**Why a window and sinks help** [mine; the paper gives only the locality argument in words, p.5]. For a query token with attention weights $a_i$ over cached tokens, let $P$ be the protected set (window plus sinks) and $m_{out}=\sum_{i\notin P}a_i$ the attention mass on quantized tokens.
- Value error, attention weights held fixed: $\big\|\sum_ia_i(\hat v_i-v_i)\big\|\le m_{out}\cdot\max_{i\notin P}\|\hat v_i-v_i\|$.
- Key error enters through the logits, $\delta_i=q^\top(\hat k_i-k_i)$, which is zero for $i\in P$. To first order $\Delta a_i=a_i\big(\delta_i-\sum_ja_j\delta_j\big)$, hence $\sum_i|\Delta a_i|\le2\sum_ja_j|\delta_j|\le2\,m_{out}\max_{j\notin P}|\delta_j|$.

Both terms scale with $m_{out}$. Keeping exact the tokens that hold most of the attention mass cuts the output error roughly in proportion, whatever the quantizer is. The paper measures neither $m_{out}$ nor error growth with sequence length.

**Assumptions the method rests on.**
- Locality: recent tokens receive most of the attention, so a small exact set matters more than the large quantized remainder (p.5, cited from prior work, not measured here).
- Stationarity: per-channel statistics and good clip scales found on 256 Wikitext-2 sequences carry over to other inputs, lengths and languages, so the reorder index and $\hat\alpha^*$ can be fixed offline (p.5).
- One clip scale per group is adequate for every token (p.5).
- Exactness of the permutation, argued in single-head form only (Eq. 1).

## Algorithm

Appendix 6, Algorithm 1 (p.13), restated. The steps follow the printed box; comments are my reading.

```
Hyper-parameters: window W, group size G, filter rules F = {f1, f2, ...}; counter processed = 0

OFFLINE prologue, once per model (p.13); calibration set: 256 x 4096 tokens, wikitext2 train (p.7)
  Pk, Pv, group_indices <- K-means over per-channel statistics of K and V        # Sec. 3.1
  clipping[g]           <- argmin_alpha MSE(O_q, O), per transformer block       # Eq. 3
  Wk <- Pk . Wk ;  Wv <- Pv . Wv                                                 # fuse the reorder

ONLINE, every attention module, input X in R^{l x d}
  (prefill: cache empty, l = len(prompt);  decode: l = 1)
  Q = X Wq ; K = X Wk ; V = X Wv
  K_cache <- concat(dequant(K_cache), K) ;  V_cache <- concat(dequant(V_cache), V)
  S <- Q . reorder(K_cache)^T ;  O <- S . reorder(V_cache) . Wo        # softmax not shown in the box
  idx <- [processed : len(V_cache) - W]                                 # tokens that just left the window
  if idx not empty:
      kmask, vmask <- tokens in idx that a filter in F keeps            # e.g. the first 5 tokens
      K_cache[idx] <- clipping_quant(K_cache[idx], kmask)
      V_cache[idx] <- clipping_quant(V_cache[idx], vmask)
      processed += len(idx)
  return O

clipping_quant(X, mask):
  for each channel group g of X (split by group_indices), per token:
      lo, hi <- min(g), max(g)
      lo, hi <- clipping[g] * lo, clipping[g] * hi
      g_q    <- asymmetric N-bit uniform quantization of g on [lo, hi]
      g_q[mask] <- g[mask]                                              # masked tokens stay full precision
  return the concatenated groups
```

Behaviour:
- Prefill. Each block computes attention with the full-precision K and V of the whole prompt, then quantizes everything except the last W tokens and the filtered tokens (pp.5-6). Prompt hidden states therefore carry no quantization error; error first enters at the first decoded token.
- Decode. One token per step slides out of the window and is quantized (p.6).
- Filter rules. Only the attention-sink rule is used: the first few tokens stay in full precision, 5 in the experiments (pp.8-9). A heavy-hitter rule based on accumulated attention scores was tried and dropped, because the gain was not significant and attention scores are hard to obtain under FlashAttention (p.6). No numbers are given for it. The filter is kept as an interface for future rules (p.6).

Cost, as far as the paper gives it:
- Calibration takes a few minutes (p.7); hardware not stated. The prologue runs once before deployment and adds nothing at inference (p.13).
- Finer groups raise quantize/dequantize compute and metadata storage (p.9). There is no measured latency, throughput or kernel; the conclusion lists the kernel implementation as future work (p.10).
- [mine] Quantizing the one evicted token is O(d) per layer and step (a min/max and a rounding per group). Algorithm 1 as printed dequantizes the whole cache each step, O(h d), the same order as the attention itself, and writes back in place. It describes simulated quantization, not a packed-integer kernel.

Discrepancies in the printed box [mine]:
1. The masks start as False and are combined with a logical AND, so they can never become True; an OR, or a True start, is needed for any token to be retained.
2. The restore line indexes the quantized group by `mask` and the source by `indices`.
3. `Wv` is used but absent from the parameter list, and the softmax is absent from the attention lines.
4. The reorder is fused into `Wk` and `Wv` and then undone by an explicit `reorder(...)` on the cache, whereas Sec. 3.1 and footnote 2 (p.4) say the query projection and `Wo` absorb it.
5. `P . W` together with the row-vector form `X . W` permutes the input side; it is right only in the [out, in] storage convention.
6. `get_group_clipping` takes an undefined `P`; one variable is misspelt (`gruop`).

## Experimental setup

- **Models (p.6).** Llama2-13b (perplexity only, Table 2). Llama2-7b-chat, Llama2-13b-chat, Mistral-7b-v0.1, Mistral-7b-instruct-v0.2 (LongBench, Table 1; the table labels the last two "Mistral-7B" and "Mistral-7B-Instruct", and mapping "Mistral-7B" to v0.1 is my inference). Vicuna-v1.5-7b-16k and LongChat-v1.5-7b-32k (LongBench, Table 5). Llama2-7b-80k (needle test, p.8). The paper calls the Llama models multi-head, Mistral-7b-instruct-v0.2 multi-query, and Mistral-7b-v0.1 multi-query with sliding-window attention (p.6). [mine] The KIVI note in this project records 8 KV heads for Mistral-7B-Instruct-v0.2, i.e. grouped-query attention, so "multi-query" is loose.
- **Quantized tensors.** Key cache and value cache only. Weights and all other activations are FP16 throughout.
- **Bit-widths.** K2/V2 (Tables 1, 3, 4, 5, 7; Figure 6; the KIVI panel of Figure 5; four of the six panels of Figure 7); K2/V1.5 (Figure 4; the SKVQ panel of Figure 5; the two K2V1.5 panels of Figure 7); 4, 3 and 2 bits (Table 2). Figure 1 sweeps the average from 1.75 to 2.5 bits without naming the key and value bit-widths or the group size behind each marker.
- **Granularity.** Asymmetric uniform in all experiments (p.7); per token; per group of reordered channels; dynamic min/max per token and group; static clip scale per group. Average group size 128 in the main tables, 64 for Table 2 and Figure 4, 32 for Table 3. Scale and zero-point stored in FP16 or FP8 (E4M3) (p.7, p.9).
- **Full-precision exceptions.** The 128 most recent tokens (p.7). The first 5 tokens as attention sinks: stated for the needle test (p.8), Table 3 (p.8) and Table 2 (p.9). The sink rule is said to be enabled in the experiments (p.6), but Table 1's caption does not list it.
- **Calibration (p.7).** 256 sequences of length 4096 from the wikitext2-v1 training set, used for both the reorder and the clip scales.
- **Tasks (p.6).** LongBench: LCC and RepoBench-P (code completion, similarity score), TREC (few-shot, classification score), 2WikiMultihopQA (multi-document QA), GovReport (summarisation, ROUGE), MultiFieldQA-zh (single-document QA, F1). PassageRetrieval-en (PR-en) appears in the tables but not in the task paragraph. Needle-in-a-Haystack: context from 1k to 32k in 20 steps, 15 needle depths per length, recall computed as in Fu et al. 2024 (p.8). Wikitext-2 perplexity at sequence length 4096 (Table 2). The LongBench truncation length per model is not stated.
- **Baselines (p.7).** All at group size 128 and applied to the KV cache only: plain asymmetric per-token RTN; SmoothQuant with migration strength 1.0, the setting most favourable to the cache; RPTQ; KIVI with residual length 128. The paper does not say whether official code was used. It does not say whether RTN, SmoothQuant and RPTQ get a full-precision window; the text assigns the window to SKVQ and the residual to KIVI only. Table 2 baselines: symmetric per-token RTN at group size 64, and KVQuant in its best setting, non-uniform with 1% outliers kept in full precision (p.9). Whether those were re-run or copied is not stated (see Relation to other work).
- **Hardware.** Not stated for any accuracy experiment. A100 80GB appears only as the platform assumed in the roofline analysis (Table 6, p.15).
- **Seeds, variance.** None reported.

## Results

### Table 1 (p.7): LongBench, K2/V2, average group size 128, window 128

| Model | Method | LCC | RepoBench-P | PR-en | TREC | 2wikimqa | GovReport | MQA-zh | Average |
|---|---|---|---|---|---|---|---|---|---|
| Llama-2-7B-chat | FP16 | 52.33 | 44.05 | 10.25 | 63 | 32.09 | 27.29 | 11.39 | 38.50 |
| | RTN | 15.44 | 8.76 | 0.79 | 4.00 | 0.30 | 1.93 | 0.07 | 6.76 |
| | SmoothQuant | 35.31 | 32.18 | 0.79 | 28.75 | 7.45 | 11.83 | 1.68 | 21.92 |
| | RPTQ | 22.37 | 19.08 | 5 | 47.5 | 15.57 | 20.07 | 3.24 | 19.50 |
| | KIVI | 49.32 | 43.71 | 4.50 | 63 | 24.07 | 24.73 | 10.24 | 35.91 |
| | SKVQ | 50.69 | 45.4 | 5.5 | 63 | 28.5 | 27.07 | 10.7 | 37.50 |
| Llama-2-13B-chat | FP16 | 50.54 | 52.1 | 15.25 | 68.5 | 13.21 | 27.52 | 7.23 | 38.83 |
| | RTN | 20.89 | 18.62 | 0.33 | 0 | 0.52 | 1.68 | 0.16 | 10.15 |
| | SmoothQuant | 32.17 | 33.86 | 2.65 | 48 | 3.53 | 12.47 | 0.47 | 23.22 |
| | RPTQ | 49.18 | 47.63 | 5.25 | 63.5 | 10.92 | 23.83 | 4.54 | 35.01 |
| | KIVI | 48.6 | 48.81 | 13.5 | 68 | 14.32 | 25.7 | 7.01 | 37.21 |
| | SKVQ | 49.53 | 49.76 | 12.25 | 67.5 | 14.03 | 26.68 | 6.63 | 37.53 |
| Mistral-7B | FP16 | 68.06 | 60.46 | 17.71 | 68 | 10.87 | 20.09 | 17.1 | 45.51 |
| | RTN | 27.98 | 26.18 | 3.34 | 13 | 1.11 | 2.49 | 0.45 | 15.58 |
| | SmoothQuant | 40.63 | 35.14 | 3.40 | 30.5 | 6.03 | 5 | 4.12 | 23.85 |
| | RPTQ | 55.29 | 47.12 | 5.11 | 59.5 | 9.71 | 7.81 | 12.36 | 35.05 |
| | KIVI | 65.16 | 58.33 | 12.43 | 65 | 11.03 | 13.22 | 13.87 | 42.43 |
| | SKVQ | 67.81 | 60.54 | 13.21 | 67 | 10.91 | 17.72 | 15.9 | 43.47 |
| Mistral-7B-Instruct | FP16 | 55.07 | 48.96 | 60 | 70 | 22.63 | 31.18 | 42.74 | 48.66 |
| | RTN | 32.36 | 33.23 | 0.67 | 1 | 2.25 | 10.03 | 2.3 | 18.02 |
| | SmoothQuant | 43.84 | 38.63 | 4.79 | 39.5 | 10.34 | 23.61 | 8.33 | 29.27 |
| | RPTQ | 46.85 | 44.07 | 27.67 | 64.5 | 16.99 | 28 | 24.68 | 38.91 |
| | KIVI | 53.13 | 48.6 | 47.5 | 69 | 20.68 | 29.37 | 33.88 | 45.48 |
| | SKVQ | 54.86 | 49.05 | 56.42 | 70 | 20.94 | 30.82 | 42.4 | 46.23 |

### Table 5 (Appendix 8, p.14): same setting, two more long-context models

| Model | Method | LCC | RepoBench-P | PR-en | TREC | 2wikimqa | GovReport | MQA-zh | Average |
|---|---|---|---|---|---|---|---|---|---|
| Vicuna-v1.5-7b-16k | FP16 | 51.38 | 46.18 | 4.5 | 69 | 21.3 | 27.79 | 43.74 | 41.02 |
| | RTN | 13.22 | 17.78 | 1.2 | 0 | 0.59 | 2.39 | 0.61 | 8.23 |
| | SmoothQuant | 40 | 29.27 | 1.94 | 18.25 | 8.33 | 14.86 | 7.19 | 22.37 |
| | RPTQ | 40.64 | 41.4 | 3.75 | 59.5 | 15.92 | 23.16 | 19.41 | 32.68 |
| | KIVI | 49.32 | 43.35 | 5.56 | 68 | 23.3 | 24.47 | 38.86 | 39.19 |
| | SKVQ | 50.98 | 44.07 | 6 | 69 | 22.04 | 26.55 | 40.82 | 40.20 |
| LongChat-v1.5-7b-32k | FP16 | 54.89 | 59.05 | 30.5 | 66.5 | 24.58 | 30.89 | 35.33 | 47.27 |
| | RTN | 5.11 | 3.73 | 1.5 | 0 | 0.42 | 0.51 | 0.08 | 2.461 |
| | SmoothQuant | 36.21 | 31.91 | 2.45 | 36.5 | 13.94 | 17.21 | 6.59 | 24.70 |
| | RPTQ | 40.4 | 43.2 | 8 | 61 | 17.31 | 24.79 | 20.01 | 34.01 |
| | KIVI | 49.86 | 54.77 | 20.5 | 66 | 23.79 | 28.75 | 31.58 | 43.22 |
| | SKVQ | 55.01 | 57.24 | 22 | 67 | 22.4 | 30.03 | 31.68 | 45.37 |

Reading Tables 1 and 5 [mine, arithmetic on the printed cells]:
- Average column, SKVQ minus FP16: -1.00, -1.30, -2.04, -2.43 (Table 1) and -0.82, -1.90 (Table 5). In relative terms 2.6%, 3.3%, 4.5%, 5.0% (4.99%), 2.0%, 4.0%. The paper's statement that the drop is under 5% for all models (p.7) holds on the Average column, narrowly for Mistral-7B-Instruct.
- Average column, SKVQ minus KIVI: +1.59, +0.32, +1.04, +0.75, +1.01, +2.15.
- Per task, SKVQ beats KIVI in 34 of 42 cells, ties in 1 (Llama-2-7B-chat TREC) and loses in 7: Llama-2-13B-chat PR-en, TREC, 2wikimqa and MQA-zh; 2wikimqa on Mistral-7B, Vicuna and LongChat. [verifier] Table 1 sets the best quantized score of each column in bold with an underline, and it does so for KIVI in the five cells KIVI wins there and in the tied TREC cell. Table 5 only shades the SKVQ row, so its two KIVI wins carry no mark.
- Largest SKVQ losses against FP16 are on passage retrieval: LongChat 30.5 to 22, Llama-2-7B-chat 10.25 to 5.5, Mistral-7B 17.71 to 13.21. Others: Llama-2-7B-chat 2wikimqa 32.09 to 28.5; LongChat MQA-zh 35.33 to 31.68; Mistral-7B GovReport 20.09 to 17.72. [verifier] PR-en falls on five of the six models (Vicuna rises, 4.5 to 6). In relative terms the three largest losses are 46% (Llama-2-7B-chat), 28% (LongChat) and 25% (Mistral-7B); the under-5% statement of p.7 holds for the Average column only.
- SKVQ scores above FP16 in 9 cells (for example Llama-2-7B-chat RepoBench-P 45.4 vs 44.05, Vicuna PR-en 6 vs 4.5, Llama-2-13B-chat 2wikimqa 14.03 vs 13.21). With no variance reported, this puts the noise floor at roughly a point or more per cell.
- RPTQ is worse than SmoothQuant on Llama-2-7B-chat (19.50 vs 21.92) and far better on every other model.

**The Average column is not the mean of the seven printed task columns** [mine]. It is higher than the seven-column mean in 39 of the 40 distinct rows of Tables 1, 5 and 7, by 0.52 to 8.38 points; the exception is Mistral-7B-Instruct SKVQ (printed 46.23, seven-column mean 46.36). One omitted task cannot explain it: Mistral-7B FP16 would need a score of 101.79 on it. The paper does not say which datasets enter the average. [verifier] The likeliest reading is that the column averages a larger LongBench subset than the seven tasks shown: Table 3 presents 48.66, the Mistral-7B-Instruct value, as the LongBench average (p.8). The paper does not say so, and its Tasks paragraph (p.6) names six datasets.

| Model | FP16 printed / 7-col mean | KIVI printed / 7-col mean | SKVQ printed / 7-col mean |
|---|---|---|---|
| Llama-2-7B-chat | 38.50 / 34.34 | 35.91 / 31.37 | 37.50 / 32.98 |
| Llama-2-13B-chat | 38.83 / 33.48 | 37.21 / 32.28 | 37.53 / 32.34 |
| Mistral-7B | 45.51 / 37.47 | 42.43 / 34.15 | 43.47 / 36.16 |
| Mistral-7B-Instruct | 48.66 / 47.23 | 45.48 / 43.17 | 46.23 / 46.36 |
| Vicuna-v1.5-7b-16k | 41.02 / 37.70 | 39.19 / 36.12 | 40.20 / 37.07 |
| LongChat-v1.5-7b-32k | 47.27 / 43.11 | 43.22 / 39.32 | 45.37 / 40.77 |

The ordering FP16 > SKVQ > KIVI survives under both averages, but the SKVQ-KIVI margin on Llama-2-13B-chat shrinks to 0.06 on the printed columns.

### Score against average bits (Figure 1, p.2)

GovReport and MultiFieldQA-zh on Mistral-7b-Instruct-V0.2, score against average bits per cache element with metadata (quantization parameters and reorder index) counted. X ticks 1.8 to 2.5, y ticks 5 to 35; series SKVQ, KIVI, SmoothQuant, RTN and an FP16 line. SKVQ lies above the other three at every plotted bit-width, and its curve is the flattest and the nearest to the FP16 line. All four series have markers left of the 2.0 tick. No values are printed.

[verifier] Values recovered from the vector drawing (method under Read coverage). The score is the mean of GovReport and MultiFieldQA-zh, so the recovered values fall on multiples of 0.005.

| Average bits | SKVQ | KIVI | SmoothQuant | RTN |
|---|---|---|---|---|
| 1.75 | 32.465 | 25.335 | no marker | no marker |
| 1.875 | 34.435 | no marker | 12.135 | 2.985 |
| 2.0 | 35.22 | 29.77 | 15.94 | 10.78 |
| 2.25 | 35.805 | 31.625 | 17.915 | 15.445 |
| 2.5 | 36.51 | 33.68 | 25.32 | 22.36 |

FP16 line: 36.96.

Reading [verifier]:
- SKVQ is below FP16 by 0.45 at 2.5 bits, 1.155 at 2.25, 1.74 at 2.0, 2.525 at 1.875 and 4.495 at 1.75 (1.2%, 3.1%, 4.7%, 6.8%, 12.2%). The curve is flat above 2 bits and bends below.
- SKVQ leads KIVI by 2.83, 4.18, 5.45 and 7.13 points at 2.5, 2.25, 2.0 and 1.75 bits, and SKVQ at 2.0 bits (35.22) is above KIVI at 2.5 bits (33.68). This is the paper's only comparison at matched storage: one model, two datasets.
- The configuration behind each marker is not stated. Three can be identified. SKVQ at 2.25 and 2.5 bits equals the group-64 and group-32 rows of Table 4 (35.805 and 36.51, FP8 metadata). KIVI at 2.25 bits equals the mean of KIVI's two Table 1 cells for this model (29.37 and 33.88, mean 31.625), i.e. the K2/V2 group-128 run, which is 2.25 bits only if its metadata is FP16 ($2+2\cdot16/128$). If so, at equal storage the figure sets SKVQ at group 64 against KIVI at group 128: FP8 metadata buys SKVQ twice as many groups, and KIVI with FP8 metadata is not tried. For the SKVQ markers below 2.25 bits my guess is K2/V1.5 at group 64 (2.0), K2/V1.5 at group 128 (1.875) and K1.5/V1.5 at group 64 (1.75), all with FP8 metadata. Other combinations give the same averages, and the paper confirms none of these.
- The SKVQ row of Table 1 is not on this curve: the mean of its two cells (30.82 and 42.4) is 36.61, above every SKVQ marker here, the 2.5-bit one included. See the Table 4 entry under internal inconsistencies.

### K2/V1.5 (Figure 4, p.7)

Bar chart of LongBench average for Mistral-7b-Instruct-V0.2 and Llama2-7b-chat at key 2 bits, value 1.5 bits, group size 64: FP16, SKVQ, RTN. No values are printed. The SKVQ bars sit slightly below the FP16 bars and the RTN bars far below. This figure and the sub-2-bit points of Figure 1 are the only LongBench evidence for the headline 1.5-bit claim, and neither prints a number.

[verifier] Bar heights recovered from the vector drawing:

| Model | FP16 | SKVQ | RTN |
|---|---|---|---|
| Mistral-7b-Instruct-V0.2 | 48.66 | 47.07 | 21.39 |
| Llama2-7b-chat | 38.50 | 37.56 | 12.71 |

SKVQ at K2/V1.5 and group size 64 is 1.59 points (3.3%) and 0.94 points (2.4%) below FP16 on the LongBench average. Both SKVQ bars are slightly above the K2/V2 group-128 rows of Table 1 (46.23 and 37.50).

[mine] At group size 64 the metadata is $2p/64$, so K2/V1.5 averages $1.75+0.25=2.0$ bits with FP8 parameters and 2.25 with FP16. That is at most 0.125 bits below the Table 1 configuration (K2/V2 at group size 128: 2.125 with FP8, 2.25 with FP16). The 1.5-bit LongBench point is not a materially smaller cache than Table 1. [verifier] The recovered bars agree: the 2.0-bit run scores a little above the 2.125-bit run of Table 1, so half a value bit was exchanged for finer groups. The setting that would be smaller, K2/V1.5 at group size 128 (1.875 bits with FP8), has no LongBench-average number anywhere in the paper. The nearest evidence is the needle score (272.2) and, if my reading of the markers is right, the 1.875-bit point of Figure 1, which is 6.8% below FP16 on two datasets.

### Needle-in-a-Haystack, Llama2-7b-80k (Figure 5, p.8; Figure 7, Appendix 7, p.14)

Overall scores printed in the panel titles; FP16 baseline 268.5.

| Config | KIVI | SKVQ |
|---|---|---|
| K2V2-g64 | 264.2 | 270.5 |
| K2V2-g128 | 245.0 (Figure 7); 244.5 (Figure 5 and text p.8) | 271.2 |
| K2V1.5-g128 | 235.1 | 272.2 |

SKVQ uses window 128 and 5 sink tokens; KIVI uses residual length 128 (p.8).

[mine] Three cautions. (i) The text says the scores of all test cases are averaged, yet the colour bar runs from 0 to 1 and the totals are in the hundreds; 20 lengths times 15 depths is 300 cases, so the printed number looks like a sum (268.5/300 = 0.895). (ii) All three SKVQ settings score above FP16, and the score rises as the cache gets smaller (270.5, 271.2, 272.2). That is noise of a few points, not an improvement. (iii) The KIVI K2V2-g128 score differs between the two figures.

[verifier] The heatmaps settle all three (cell scores recovered from the colours, method under Read coverage):
- (i) is right. Summing the 300 cells of each panel gives 268.50 for FP16; 264.25, 245.00 and 235.08 for KIVI (in the order of the table); and 270.50, 271.17 and 272.17 for SKVQ. These are the printed titles (with Figure 7's 245.0 for KIVI K2V2-g128), so the overall score is a sum, not an average. Cell scores fall on twelfths. The commonest and the highest value in every panel is 11/12 and no cell reaches 1.0, so the ceiling seen in practice is 275, not 300.
- (ii) FP16 has 8 cells below 11/12. SKVQ has 6 (K2V2-g64), 5 (K2V2-g128) and 4 (K2V1.5-g128). The whole margin of SKVQ over FP16 is two to four cells out of 300.
- (iii) The KIVI panel of Figure 5 is, cell for cell, the K2V2-g128 KIVI panel of Figure 7, and both sum to 245.0. The 244.5 in the Figure 5 title and in the text of p.8 is the slip.
- KIVI depends strongly on group size here: 245.0 at group size 128 but 264.2 at group size 64, which is 4.3 below FP16 (1.6%). Cells below 11/12: 73 at K2V2-g128 (55 of them at 7/12, partial recall and not misses), 20 at K2V2-g64, 89 at K2V1.5-g128. The appendix reads Figure 7 as SKVQ being clearly better than KIVI (p.14). The gap is 26.2 points at K2V2-g128 and 6.3 at K2V2-g64, and KIVI's own default of group size 32 (KIVI note) is not run.

### Memory and latency, analytical only (Table 6, Appendix 9, p.15)

LLaMA-7B, LLM-Viewer roofline model, A100 80G assumed, FlashAttention assumed, decoding phase. Cells are FP16 / KV4 / KV2. The column header gives units as latency in ms and memory in GB; the memory-access row has no separate unit.

| Batch | Seq length | Inference time | Memory access | Memory consumption |
|---|---|---|---|---|
| 1 | 32k | 10.6 / 7.5 / 7 | 21.6 / 15.3 / 14.3 | 29.7 / 17.2 / 15.1 |
| 1 | 128k | 23.1 / 10.8 / 8.7 | 47.2 / 22 / 17.8 | 80.1 / 29.7 / 21.4 |
| 1 | 200k | 32.5 / 13.3 / 10 | 66.3 / 27 / 20.5 | 118 / 39.2 / 26.1 |
| 64 | 32k | 274.1 / 76.6 / 43.7 | 559 / 156 / 89.1 | 1100 / 282 / 147 |
| 64 | 128k | 1100 / 286.4 / 154.8 | 2200 / 584 / 316 | 4300 / 1100 / 551 |
| 64 | 200k | 1700 / 443 / 238.1 | 3400 / 905 / 485 | 6700 / 1700 / 853 |
| 128 | 32k | 541.8 / 146.8 / 81 | 1100 / 299 / 165 | 2200 / 550 / 282 |
| 128 | 128k | 2100 / 566.4 / 303.1 | 4400 / 1200 / 618 | 8600 / 2200 / 1100 |
| 128 | 200k | 3300 / 881.1 / 469.7 | 6800 / 1800 / 958 | 13400 / 3400 / 1700 |

[mine] What the table does and does not show:
- The 7x figure is 3300 / 469.7 = 7.03 at batch 128 and 200k tokens. That row needs 1700 GB even at KV2, so it cannot run on the stated 80 GB device. At batch 1 the ratio is 1.51 (32k), 2.66 (128k), 3.25 (200k). [verifier] No row with batch 64 or 128 fits in 80 GB at any precision (the smallest is 147 GB: batch 64, 32k, KV2), so every ratio above 3.25 in the table belongs to a configuration the stated device cannot hold.
- Inference time is memory access divided by about 2.04 GB per ms in every row I checked (21.6/10.6, 14.3/7, 584/286.4, 958/469.7). The latency model is bytes moved over bandwidth; quantize and dequantize compute is not in it.
- The batch-1 memory slope is 0.0655 GB per 1k tokens for KV2 and 0.525 for FP16. For 32 layers x 2 tensors x 4096 channels ([FROM MEMORY] LLaMA-7B dimensions; not printed in the paper) that works out to 2.00 and 16.0 bits per element. So "KV2" carries no metadata, no window and no sinks.
- There is no 1M-token row. Extrapolating the KV2 column linearly gives about 78.5 GB at 1M tokens (intercept about 13 GB). At the 2.125 average bits of the Table 1 configuration with FP8 metadata the same extrapolation gives about 82.6 GB, over the 80 GB budget; at 1.875 bits (K2/V1.5, g128, FP8) about 74.4 GB. The 1M claim holds for the idealised 2.00-bit accounting or for the 1.5-bit value setting, not for the main-table setting.
- Nothing in this table is measured, and the columns are generic bit-widths, not SKVQ runs. The abstract's wording about faster decoding omits the qualifier "theoretical" that pp.2 and 15 carry.

## Ablations and sensitivity

### Table 2 (p.8): reorder plus clipped dynamic quantization without the window. Llama-2-13b, Wikitext-2 PPL, sequence length 4096

| Method | 4bit PPL | avg-bits | 3bit PPL | avg-bits | 2bit PPL | avg-bits |
|---|---|---|---|---|---|---|
| RTN-sym | 4.66 | 4.25 | 4.98 | 3.25 | 26.83 | 2.25 |
| KVQuant | 4.59 | 4.32-4.35 | 4.64 | 3.32-3.35 | 4.92 | 2.32-2.35 |
| Ours | 4.60 | 4.25 | 4.63 | 3.25 | 4.87 | 2.25 |

Setting (p.9): group size 64, FP8 parameters, first 5 tokens kept in FP16, no sliding window. No FP16 row is printed; this project's KVQuant note gives 4.57 for Llama-2-13B at 4K context.

2 vs 3 vs 4 bits (this is the only accuracy table with 3- and 4-bit data; Table 6 has an analytical KV4 column): SKVQ loses 0.03 PPL going from 4 to 3 bits and 0.24 from 3 to 2. Symmetric RTN at the same group size is fine at 4 bits (4.66), slips at 3 (4.98) and collapses at 2 (26.83). Against KVQuant, SKVQ is 0.01 worse at 4 bits, 0.01 better at 3 and 0.05 better at 2, with 0.07 to 0.10 fewer average bits. [verifier] The table's own bold marks give the 4-bit column to KVQuant and the 3- and 2-bit columns to SKVQ.

### Table 3 (p.8): cumulative components. K2/V2, group size 32, LongBench average

| Step | Avg score |
|---|---|
| FP16 | 48.66 |
| RTN | 35.55 |
| + Window-128 | 45.73 (10.18 up) |
| + Group Clipping | 46.44 (0.71 up) |
| + Channel Reorder | 47.99 (1.55 up) |
| + Attention Sink | 48.14 (0.15 up) |
| + FP8 (E4M3) | 48.04 (0.1 down) |

The model is not named in the caption; the FP16 score equals the Mistral-7B-Instruct average in Table 1. Sink size 5 (p.8). The window supplies 10.18 of the 12.49 points recovered; reorder is the next largest. [verifier] The path ends 0.62 points (1.3%) below FP16 at group size 32 with FP8 metadata, which is 2.5 average bits by the paper's own sum (p.9). The same model at group size 128 is 46.23 in Table 1, so the finer groups are worth about 1.8 points on the average. This is the support for the remark that finer groups make the compression almost lossless (pp.7-8).

[mine] The table is one cumulative path, so each increment depends on the order. The window is added first, where it has the most to fix. Figure 6 gives a bound from its printed axis: for the same model at group size 128, every bar from window 0 (presumably reorder and clipping without a window; the caption does not list the settings) to window 128 lies between the 43.0 and 46.5 ticks, so the window is worth at most 3.5 points there, against 10.18 in Table 3. [verifier] The recovered bar heights (next section) put it at 2.06 points, 43.97 to 46.03. Once reorder and clipping are in place the window matters far less.

### Figure 6 (p.9): window size. K2/V2, group size 128, LongBench average

Bars for window sizes 0, 1, 8, 32, 64, 128. Mistral-7b-Instruct-v0.2 panel: y ticks 43.0 to 46.5, bars rise monotonically. Llama2-7b-chat panel: y ticks 34.00 to 36.00, and the bar at 64 is lower than the bar at 32. No values printed. The text says the average score rises with window size (p.9); the Llama panel is not monotone, and its whole range is under two points.

[verifier] Bar heights recovered from the vector drawing:

| Window | 0 | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| Mistral-7b-Instruct-v0.2 | 43.97 | 44.66 | 45.23 | 45.42 | 45.63 | 46.03 |
| Llama2-7b-chat | 34.75 | 35.08 | 35.58 | 35.90 | 35.59 | 35.97 |

Reading [verifier]:
- The whole window is worth 2.06 points on Mistral-7b-Instruct-v0.2 and 1.22 on Llama2-7b-chat, and more than half of that comes from the first 8 tokens (1.26 and 0.83). The dip on Llama2-7b-chat from window 32 to 64 is 0.30.
- At window 0 SKVQ already stands at 43.97 and 34.75, against 48.66 and 38.50 for FP16 (9.6% and 9.7% below). That is the size of the serious degradation the authors ascribe to reorder plus clipping without a window (p.5). It is still far above the three Table 1 baselines that appear to have no window, at the same K2/V2 group-128 setting: RTN 18.02 and 6.76, SmoothQuant 29.27 and 21.92, RPTQ 38.91 and 19.50. It is below KIVI with its 128-token residual (45.48 and 35.91). If the window-0 run follows Algorithm 1, attention is still computed before the new tokens are quantized, so prefill stays exact; the paper does not say whether the three baselines get that order.
- The window-128 bars do not match Table 1 for nominally the same setting: 46.03 against 46.23 (Mistral-7B-Instruct) and 35.97 against 37.50 (Llama-2-7B-chat). On the Figure 6 value, SKVQ's lead over KIVI on Llama-2-7B-chat would be 0.06, not 1.59. The paper does not say what differs between the two runs; sink tokens and FP8 or FP16 metadata are the settings neither caption lists.

### Table 4 (p.9): group size. Mistral-7b-Instruct-v0.2, K2/V2, window 128; average of GovReport and MultiFieldQA-zh

| Group size | Avg score | Avg bits |
|---|---|---|
| 128 | 35.365 | 2.125 |
| 64 | 35.805 | 2.25 |
| 32 | 36.51 | 2.5 |

The average-bit column matches FP8 metadata ($2+16/G$). From Table 1 the FP16 mean on these two datasets is 36.96 [mine].

### Table 7 (Appendix 10, p.16): smoothing vs reorder, both with the sliding window. K2/V2, average group size 128, window 128

| Model | Method | LCC | RepoBench-P | PR-en | TREC | 2wikimqa | GovReport | MQA-zh | Average |
|---|---|---|---|---|---|---|---|---|---|
| LLaMA-2-7B-chat | FP16 | 52.33 | 44.05 | 10.25 | 63 | 32.09 | 27.29 | 11.39 | 38.50 |
| | SKVQ-reorder | 50.69 | 45.4 | 5.5 | 63 | 28.5 | 27.07 | 10.7 | 37.50 |
| | SKVQ-smooth | 48.93 | 40.12 | 4.75 | 62.5 | 26.75 | 23.19 | 7.93 | 34.77 |
| LLaMA-2-13B-chat | FP16 | 50.54 | 52.1 | 15.25 | 68.5 | 13.21 | 27.52 | 7.23 | 38.83 |
| | SKVQ-reorder | 49.53 | 49.76 | 12.25 | 67.5 | 14.03 | 26.68 | 6.63 | 37.53 |
| | SKVQ-smooth | 47.78 | 47.28 | 7.5 | 67 | 11.61 | 24.07 | 5.55 | 35.34 |
| Mistral-7B | FP16 | 68.06 | 60.46 | 17.71 | 68 | 10.87 | 20.09 | 17.1 | 45.51 |
| | SKVQ-reorder | 67.81 | 60.54 | 13.21 | 67 | 10.91 | 17.72 | 15.9 | 43.47 |
| | SKVQ-smooth | 64.18 | 57.95 | 9.49 | 63.5 | 10.11 | 13.99 | 12.77 | 41.52 |
| Mistral-7B-Instruct | FP16 | 55.07 | 48.96 | 60 | 70 | 22.63 | 31.18 | 42.74 | 48.66 |
| | SKVQ-reorder | 54.86 | 49.05 | 56.42 | 70 | 20.94 | 30.82 | 42.4 | 46.23 |
| | SKVQ-smooth | 49.83 | 45.74 | 40.42 | 66 | 17.11 | 28.32 | 30.32 | 42.11 |

Reorder beats smoothing by 2.73, 2.19, 1.95 and 4.12 average points. The paper's explanation is that smoothing ignores token-wise variation (p.16).

[mine] Read against Table 1, this table isolates the window. Adding the window to smoothing lifts the Table 1 SmoothQuant rows by 12.85, 12.12, 17.67 and 12.84 points (21.92 to 34.77, 23.22 to 35.34, 23.85 to 41.52, 29.27 to 42.11), assuming nothing else differs. That supports the reading that the RTN, SmoothQuant and RPTQ rows of Table 1 have no window, so those rows are not a like-for-like comparison with SKVQ and KIVI. Smoothing plus window lands 0.91 to 3.37 points below KIVI.

[verifier] The first pass went on to conclude that most of SKVQ's margin over those three rows is the window rather than the quantizer. Figure 6 does not allow that. At window 0 SKVQ is already 14.70 points (Mistral-7B-Instruct) and 12.83 points (Llama-2-7B-chat) above the SmoothQuant rows, and the window then adds 2.06 and 1.22. Window and quantizer are substitutes: either one alone closes most of the gap to FP16, so the split depends on the order. For Mistral-7B-Instruct, starting from the SmoothQuant row (29.27): window first gives +12.84 and then +4.12 for reorder and clipping (Tables 1 and 7); quantizer first gives +14.70 and then +2.06 for the window (Figure 6). The second path also brings in Algorithm 1's exact prefill, which the baselines may or may not have, so the margin cannot be divided cleanly between window, exact prefill and quantizer.

### Not ablated

Calibration set (size, domain, sequence length); K-means features and seed (the cluster count is varied only through the average group size: Table 4, and group size 64 against 128 in Figure 7); per-head vs full-width grouping; per-channel vs per-token keys; the clip search; sink count; key vs value bit allocation (only K2/V2 and K2/V1.5 are named; Figure 1 has a 1.75-bit point whose allocation is not stated); any combination with weight quantization or with eviction, both of which the related-work section calls compatible (p.3).

## Limitations

### Stated by the authors

There is no limitations section. Caveats in the text:
- Heavy-hitter retention is not used: gain not significant, and attention scores are hard to get under FlashAttention (p.6).
- Finer groups cost more quantize/dequantize compute and more metadata (p.9).
- FP8 metadata gives a small accuracy decrease relative to FP16 (p.9).
- The speedup is theoretical, from a roofline model (p.2, p.15).
- Filter rules and the kernel implementation are left to future work (p.10).
- [verifier] Reorder plus clipping alone still degrades seriously at extremely low bit-widths, more so as the sequence grows; this is the authors' stated reason for the window (p.5). Figure 6 puts a number on it (window 0: 9.6% and 9.7% below FP16, recovered).
- [verifier] The authors note that the main results are at group size 128 and that it takes finer groups to get close to lossless (pp.7-8).

### Mine: evaluation design

- **Unmatched baselines.** In Tables 1 and 5 KIVI is run at group size 128 only; its own paper uses 32 throughout and shows a loss at 128 (KIVI note, Table 5: GSM8K 20.77, 21.00, 17.29 for group sizes 32, 64, 128). [verifier] The paper does run KIVI at finer settings in two places, neither with printed LongBench numbers: Figure 7 has KIVI at group size 64 on the needle test (264.2, against 245.0 at group size 128 and 268.5 for FP16), and Figure 1 carries KIVI out to 2.5 average bits, where it still trails SKVQ's 2.0-bit point (33.68 against 35.22, recovered). Group size 32 is never run. For scale, KIVI's own paper reports LongBench average drops at group size 32 of 0.28 (Llama-2-7B-chat), 0.44 (Llama-2-13B-chat), 0.42 (LongChat-7B-v1.5-32K) and 1.11 (Mistral-7B-Instruct-v0.2) on its own task subsets (KIVI note, Tables 4, 9, 10), against 2.59, 1.62, 4.05 and 3.18 for KIVI at group size 128 here. The two papers' setups are not the same (FP16 passage retrieval on Mistral-7B-Instruct-v0.2 is 89.33 there and 60 here), so only the rough size of the drops carries over. Group size 32 is also 3.0 average bits in SKVQ's accounting with FP16 metadata, so it is not the same storage point either. Group size also means different things: KIVI groups keys along tokens, SKVQ along channels. Table 1 reports no average bits. [verifier] The one matched-storage comparison is Figure 1 (one model, two datasets); there SKVQ leads at every bit-width, though at 2.25 bits it appears to have group size 64 against KIVI's 128 because its metadata is FP8 (see the Figure 1 reading). RTN, SmoothQuant and RPTQ appear to run without a window (see Table 7 reading). KVQuant is absent from LongBench and the needle test. WKVQuant, from an overlapping author group, is cited (pp.2-4, 16) but not compared; the nearest thing is the SKVQ-smooth row of Table 7, which pairs the window with the channel smoothing that the paper attributes to SmoothQuant, OmniQuant and WKVQuant (p.16).
- **Table 2 baselines may be copied, and from an older source.** See Relation to other work: the RTN-sym row equals KVQuant's FlexGen row, and the KVQuant row matches an older KVQuant version rather than the current one. Table 2 also uses symmetric RTN where Table 1 uses asymmetric RTN.
- **No seeds or variance** anywhere, with K-means in the pipeline and several results inside the visible noise (SKVQ above FP16 on the needle test and in 9 LongBench cells).
- **Short outputs.** Prefill is lossless, and by task type most outputs here are short (class label, passage index, short answer, one line of code); only summarisation produces long text. [FROM MEMORY] LongBench caps generation at 64 tokens or fewer for six of the seven tasks and at 512 for GovReport. If so, with a 128-token window no generated token is ever quantized in those six tasks, and the benchmark tests reading a quantized prompt rather than writing through a quantized cache. The claimed accumulation of error along the sequence (p.5) is never measured, and output lengths are not reported.
- **Calibration and test.** Table 2 calibrates on the Wikitext-2 training split and tests on Wikitext-2. The evaluated split is not named; if it is the test split, as is usual, the setting is in-domain without leakage. LongBench and the needle test are out of domain, including Chinese and code, which is mild evidence that the offline indices and clips transfer. No ablation backs this.
- **Overhead not reported.** No measured latency, throughput, kernel, or peak memory; window and sink storage is left out of every average-bit number; hardware for the accuracy runs is not given.
- **Scope.** Models are 7B and 13B Llama-2 derivatives and Mistral-7B. No Llama-3, where the KIVI note records larger 2-bit drops, and no model above 13B.
- **The 1.5-bit quantizer is undefined**, and its real packed size is not discussed.
- **Reorder equivalence** under multi-head attention and RoPE is not addressed (see Mathematics).

### Mine: claims the tables do not support

- Outperforming previous methods across tasks (p.7): KIVI wins 7 of 42 task cells, four of them on Llama-2-13B-chat. [verifier] That is 5 of the 28 cells of Table 1, which the table's own bold marks concede, and 2 of the 14 cells of Table 5. The prose overstates; the table does not hide it.
- Outperforming KVQuant with reorder and clipping alone (p.9): at 4 bits KVQuant is better (4.59 vs 4.60), as the table's own bold mark shows; margins at 3 and 2 bits are 0.01 and 0.05 PPL without variance; and the SKVQ row also keeps 5 sink tokens in FP16.
- Finer groups always help (p.9): true in Table 4 on two datasets; on the needle test SKVQ at group size 64 scores below group size 128 (270.5 vs 271.2). [verifier] That difference is less than one cell out of 300, so it shows that "always" is unproven, not that finer groups hurt.
- Score rises with window size (p.9): not monotone in the Llama2-7b-chat panel of Figure 6 (35.90 at window 32, 35.59 at window 64, recovered).
- Almost no loss at K2/V1.5: LongBench support is a bar chart without printed numbers at group size 64; per-task losses at K2/V2 already reach 8.5 points on passage retrieval. [verifier] Recovered, the bars are 3.3% and 2.4% below FP16 at about 2.0 average bits, and Figure 1 has the 1.875-bit point 6.8% and the 1.75-bit point 12.2% below FP16 on two datasets.
- 1M tokens on 80 GB and 7x decoding: see the Table 6 reading.
- [verifier] Comparison with the weight-activation methods of Section 2 (p.3 says the experiments compare with these works): only SmoothQuant and RPTQ are run. LLM.int8() and ATOM are not baselines; ATOM appears only as the reference for Table 2's bit accounting (p.9).
- [verifier] Best among KV-cache quantizers on long-context tasks (p.3): of KVQuant, WKVQuant and KIVI, only KIVI is run on LongBench or the needle test.

### Mine: internal inconsistencies and errata

- Average column vs the seven printed columns (Tables 1, 5, 7), above.
- Table 4: the text describes it as the LongBench average, the caption as two datasets. Its group-128 value, 35.365, differs from the mean of the same two cells in Table 1's SKVQ row (30.82 and 42.4, mean 36.61), and even its group-32 value (36.51) is lower. FP8 vs FP16 metadata might explain it, but Table 3 prices FP8 at 0.1 points. [verifier] Figure 1 sharpens this. Its KIVI marker at 2.25 bits is exactly KIVI's Table 1 mean on the two datasets (31.625), while SKVQ's Table 1 mean (36.61) lies above every SKVQ marker in the figure. So the SKVQ row of Table 1 comes from a setting about 1.2 points better on these two datasets than the SKVQ runs of Table 4 and Figure 1, and the KIVI row is the same in table and figure.
- Figure 6: the caption names one model, the figure has two panels. The Llama2-7b-chat axis tops out at the 36.00 tick and no bar passes it, while Table 1 reports 37.50 for nominally the same setting (K2/V2, group 128, window 128). [verifier] Recovered window-128 bars: 35.97 (Llama2-7b-chat, 1.53 below Table 1) and 46.03 (Mistral-7b-Instruct-v0.2, 0.20 below Table 1).
- Figure 5 vs Figure 7 KIVI score (244.5 vs 245.0); needle "average" vs printed magnitudes. [verifier] Both resolved from the heatmaps: 245.0 is the value the cells add up to, and the scores are sums over 300 cells (see the needle section).
- p.7: the sentence after the K2/V1.5 group-size-64 experiment says results are at group size 128. [verifier] Read in context it most likely points back to Table 1 and leads into the remark on finer groups, so this is loose wording and not a contradiction with Figure 4.
- Eq. 1 and Eq. 2 notation, and six slips in Algorithm 1 (above). Figure 3 labels the projection that produces the new key as W_q.
- KIVI's LCC score is 49.32 for both Llama-2-7B-chat (Table 1) and Vicuna (Table 5); possibly coincidence.
- Naming: LongChat-v1.5-32k (p.6) vs LongChat-v1.5-7b-32k (pp.7, 14); footnote 1 (p.2) points to "Appendix 9", which is Section 9.

## Relation to other work in this project

- **KIVI** (`KIVI.md`). Data-free; keys per channel, values per token; group size 32; residual window 128. SKVQ contradicts KIVI's rule that keys must be grouped per channel: it quantizes both keys and values per token and relies on reordered channel groups instead. There is no head-to-head at KIVI's own group size, and no per-channel-key ablation inside SKVQ. Both keep recent tokens exact and both compute prefill attention with exact tensors. KIVI introduced the residual for streaming reasons; SKVQ adds the measurement that the window is the single largest contributor (Table 3, +10.18), which agrees with the KIVI note's reading that the residual window, not the grouping, closes most of the 2-bit gap. [verifier] Figure 6 qualifies this: the +10.18 is the window added to plain RTN at group size 32, and with reorder and clipping already on at group size 128 the same window adds 2.06 points (Mistral-7B-Instruct) and 1.22 (Llama-2-7B-chat), recovered values. SKVQ adds calibration (256 x 4096 tokens) where KIVI has none.
- **KVQuant** (`KVQuant.md`). Per-channel pre-RoPE keys, Fisher-weighted non-uniform codebooks, 1% sparse outliers, first token exact, 16 x 2K calibration with gradients. Three points from that note bear on SKVQ's Table 2. (i) The KVQuant row (4.59, 4.64, 4.92) does not match the note's arXiv v6 values for Llama-2-13B with 1% outliers (4.58, 4.61, 4.78); the 4- and 2-bit values do match the older KVQuant numbers that the CQ paper copied (`CoupledQuantization.md`: 4.59 and 4.92). Against v6, SKVQ (4.60, 4.63, 4.87) is behind at all three widths, though with 0.07 to 0.10 fewer bits and no sparse outlier storage. (ii) The RTN-sym row (4.66, 4.98, 26.83) is identical to KVQuant's FlexGen baseline for Llama-2-13B, which is per-token uniform at group size 64. (iii) KVQuant's dense-only 2-bit result on that model is 9.59 (v6), so SKVQ's 4.87 at 2.25 bits shows that reorder plus clipping plus five exact tokens reaches near-outlier quality without a sparse kernel. KVQuant's ablation on LLaMA-7B also finds that pre-RoPE caching does not help per-token keys (3 bits, group 128: 6.28 pre vs 6.17 post; 4 bits, group 128: 5.76 vs 5.77), which is relevant because SKVQ's keys are per token and the paper does not say which side of RoPE it caches.
- **RPTQ** (`RPTQ.md`). Same reorder idea and a shared author: K-means on per-channel (min, max), per head for Q/K and V, static calibrated ranges per cluster, OPT models only. SKVQ keeps the permutation and replaces static ranges with per-token dynamic ranges, adds clipping and the window. As a KV-only baseline in SKVQ's Table 1, RPTQ trails SKVQ by 2.52 to 18.00 average points. The RPTQ note flags K-means on small per-head point sets as unstable; SKVQ reports nothing about K-means stability.
- **SmoothQuant** (`SmoothQuant.md`) and **OmniQuant** (`OmniQuant.md`). SKVQ argues that per-channel scaling cannot handle token-wise variation, and Table 7 shows reorder ahead of smoothing by 1.95 to 4.12 points with the window in place. SKVQ's clip is a relative scale on the min-max range like OmniQuant's learnable clipping, but with one factor for both ends, learned for dynamic activation ranges rather than weights, and with an attention-output objective per block rather than a block-output objective.
- [verifier] **WKVQuant** (`WKVQuant.md`). Same group: Zhihang Yuan and Haojie Duanmu are on both papers (reference list, p.12). Per that note it quantizes weights and cache to 4 bits, its cache quantizer combines a static per-channel part with a dynamic per-token part, and it quantizes the cache after use, which that note identifies with SKVQ's window of length 0. SKVQ's argument against smoothing (p.4, p.16) is aimed at this family, and the SKVQ-smooth row of Table 7 is the only empirical stand-in; WKVQuant itself is not run.
- **Atom** (`Atom-verified.md`). Atom quantizes the KV cache to INT4, asymmetric per head, and uses dynamic group-128 activation quantization with fixed clip factors. SKVQ sets its Table 2 bit budget to match the Atom/FlexGen style of accounting (p.9) and replaces the fixed clip with a calibrated one per group.
- **KVSink** (`KVSink.md`), **PrefixQuant** (`PrefixQuant.md`), **IntactKV** (`IntactKV.md`). All three concern the few tokens that must stay exact. KVSink criticises first-N preservation as used by SKVQ and KVQuant because sinks also occur at later positions (tokens 0 and 14 in one LLaMA2-7B prompt). PrefixQuant's statistics agree: on Llama-2-7B, outlier tokens fall at index 0 in 50.0% of cases and at 1-20 in 30.5%. IntactKV keeps pivot-token KV lossless to help weight-quantized models. SKVQ's own ablation prices its first-5 rule at +0.15 average points (Table 3), small next to the window.
- **CommVQ** (`CommVQ.md`) and **Coupled Quantization** (`CoupledQuantization.md`). Vector and coupled-channel codes for 1 to 2 bits. SKVQ's 1.5-bit values are the scalar route into the same regime; neither note lists SKVQ as a baseline, and SKVQ compares against no vector method.
- **DuQuant** (`DuQuant.md`). Uses permutation for the opposite purpose: spreading outliers evenly across blocks before rotation, where RPTQ and SKVQ cluster similar channels together.
- **Weight-only PTQ (GPTQ, AWQ, SqueezeLLM)**. Declared orthogonal and combinable (pp.2-3); no combined experiment. Joint weight-plus-KV numbers in this project come from other papers: KVQuant with SqueezeLLM weights, RPTQ's W4A4KV to W3A3KV rows, and PrefixQuant's W4A4KV4.

## Open questions and research hooks

1. **Per-channel vs reordered per-token keys at matched storage.** Run KIVI-style per-channel keys and SKVQ-style reordered per-token keys on the same models with average bits counted the same way (metadata, window, sinks). SKVQ never tests the alternative it rejects.
2. **RoPE and head structure.** Verify numerically whether a fused permutation reproduces FP16 logits on a RoPE model; compare within-head against full-width clustering, and pre-RoPE against post-RoPE caching for per-token keys.
3. **Two-sided clipping.** Replace the single scale with separate upper and lower factors, or a centre-preserving clip, and check groups whose values do not straddle zero. The single-scale form wastes grid on single-signed groups.
4. **Predict the window gain from attention mass.** Measure $m_{out}$ per layer and head as a function of window size and test the first-order bound above. If it holds, window size can be set per layer or adapted online.
5. **Order-free component attribution.** Table 3 is one path. Run the full factorial (window, clip, reorder, sink) at group sizes 32 and 128 to get marginal effects.
6. **Sink rule.** Swap first-5 for KVSink-style detection on prompts with chat templates and system prompts, where sinks sit away from position 0.
7. **Long generation.** Decode 1k to 4k tokens so that most of the cache consists of quantized generated tokens, and track error or task score against step count. This tests the accumulation claim directly.
8. **Variance.** Repeat with different K-means seeds and calibration draws; report the spread on LongBench cells and the needle score, which currently exceeds FP16.
9. **Calibration sensitivity.** Vary the 256 x 4096 set in size and domain (code, Chinese) and check whether reorder indices and clip scales are stable. The Atom note records that one reorder index shared across Mixtral experts works about as well as per-expert indices; nothing comparable exists for KV groups.
10. **Key vs value bit allocation.** Only K2/V2 and K2/V1.5 are named (the allocation behind the 1.75-bit markers of Figure 1 is not stated). Test K1.5/V2 and per-layer allocations; the KIVI note's observation that key error is amplified through the softmax predicts that keys need more bits.
11. **What 1.5 bits costs in practice.** Define the quantizer, pack it (five ternary symbols in 8 bits is 1.6 bits), and report real storage.
12. **Joint weight and KV quantization.** W4 or W3 weights with a K2/V2 cache: do the errors add, as in KVQuant's joint table, or compound?
13. **Measured kernels.** Implement packed storage with per-token, per-group FP8 parameters and measure decode latency against the roofline 7x, at group sizes 32 to 128.
14. **Heavy hitters without attention scores.** The dismissal on p.6 has no numbers. Test a score-free proxy such as key norm.

## Reproducibility

- **Stated hyper-parameters.** Calibration: 256 sequences x 4096 tokens, wikitext2-v1 training set, a few minutes (p.7). Asymmetric quantization (p.7). Average group size 128 (main tables), 64 (Table 2, Figure 4), 32 (Table 3). Window 128 (p.7). Sink tokens 5 (pp.8-9). Scale and zero-point in FP16 or FP8 E4M3 (p.7, p.9). SmoothQuant migration strength 1.0; KIVI residual length 128 (p.7). Needle test: 1k to 32k, 20 lengths, 15 depths (p.8). Perplexity at sequence length 4096 (Table 2).
- **Missing.** K-means features, cluster initialisation, iterations and seed; per-head or full-width grouping; the clip search procedure and its calibration inputs; pre- or post-RoPE caching; definition of the 1.5-bit quantizer; LongBench truncation lengths, prompt templates and the dataset set behind the Average column; which settings in Tables 1 and 5 use FP8 or FP16 metadata; baseline implementations and code versions; whether Table 2 baselines were re-run; hardware; all seeds. [verifier] Also missing: the configuration behind each marker of Figure 1, whether the baselines compute prefill attention on exact tensors, and what separates the Table 1 runs from the Figure 6 and Table 4 runs of the same nominal setting.
- **Code.** No link in the PDF. [FROM MEMORY] github.com/cat538/SKVQ.
- **Runtime.** Only the calibration time is given. All latency and memory figures are analytical (LLM-Viewer roofline, Table 6).

## Verification log

Independent check of this note against the paper. Sources: the page-marked text `ptq/inbox/text/SKVQ.txt` (all 16 pages) and all six chunks under `ptq/inbox/text/2405.06219/`, with every PDF chunk read as rendered pages. Table highlighting was checked in the PDF text layer (bold font runs). Figure data were read from the embedded drawings and images as described under Read coverage. Other papers were checked against this project's notes only. No web access. Every passage the pass added or changed carries the tag [verifier].

### Claims checked

About 880, all of the note; nothing was sampled. Table cells are counted one by one; for prose the count is a tally of distinct checkable statements.

| Group | Count | Result |
|---|---|---|
| Table cells copied from the paper (Tables 1, 5, 7: 384; Table 6: 81; Tables 2, 3, 4: 39) | 504 | all match the paper |
| Header and read coverage | 12 | 1 corrected |
| Core problem | 11 | 2 corrected |
| Mathematics: Eqs. 1-3, the two unnumbered formulas, storage arithmetic, [mine] derivations | 36 | equations match symbol by symbol; 2 corrected |
| Algorithm 1 restatement, behaviour, cost, the six printed slips | 32 | all confirmed |
| Experimental setup | 36 | 1 corrected |
| Derived readings of tables and figures ([mine] arithmetic, figure descriptions, needle scores) | 141 | all arithmetic reproduced by script; 6 corrected |
| Limitations (stated, evaluation design, unsupported claims, errata) | 47 | 8 corrected or softened |
| Relation to other work (against the project notes) | 46 | every quoted figure matches the notes; 1 qualified |
| Open questions and reproducibility | 15 | all confirmed |

No error was found in any copied table cell, in the three numbered equations, in the Algorithm 1 restatement, in the author and affiliation list, or in any [mine] arithmetic.

### Corrections

| # | Location in the note | The note said | The paper says | Page |
|---|---|---|---|---|
| 1 | Read coverage | Plotted values of Figures 1, 4 and 6 are "not recoverable"; heatmap cells are colours only | The values are not printed, but Figures 1, 4 and 6 are vector drawings inside the PDF and the heatmaps come with a colour bar. Markers, bar tops and cell scores can be read from them, and were. | pp.2, 7, 8, 9, 14 |
| 2 | Core problem, first paragraph | The KV cache "dominates" memory and bytes read, cited to p.1 | p.1 says the cache consumes a significant amount of memory and brings a large amount of memory access. "Dominates almost all the memory consumption" is said in Appendix 9, of large batch size and sequence length. | p.1, p.15 |
| 3 | Core problem, diagnosis 2 | Both halves "asserted from prior work" | Locality is cited to three papers. Error accumulation along the sequence is stated with no citation. | p.5 |
| 4 | Mathematics, 1.5-bit bullet | "$2^{1.5}-1\approx1.83$ levels" | In Eq. 2, $2^N-1$ is the upper clamp code, one less than the number of levels; 1.5 bits would be about 2.83 levels. | p.4 |
| 5 | Mathematics, effective-bits paragraph | Offered "holds for long contexts only" as a correction of the paper's "negligible" remark | The paper already limits that remark to long-context scenarios. | p.9 |
| 6 | Experimental setup, bit-widths | "K2/V1.5 (Figures 4, 5, 7)"; Figure 1 not listed | Figure 5 pairs a K2V2 KIVI panel with a K2V1.5 SKVQ panel; Figure 7 has four K2V2 panels and two K2V1.5 panels; Figure 1 sweeps 1.75 to 2.5 average bits. | pp.2, 8, 14 |
| 7 | Figure 1 description | SKVQ's curve "extends left of the 2.0 tick", as if alone | All four series have markers below 2.0 bits: SKVQ and KIVI at 1.75, SmoothQuant and RTN at 1.875. | p.2 |
| 8 | Table 6 reading | LLaMA-7B dimensions (32 layers, 4096 channels) used without a tag | Not printed in the paper; now tagged [FROM MEMORY]. | p.15 |
| 9 | Table 2 reading | "the only table with 3- and 4-bit data" | Table 6 also has a KV4 column, analytical. Table 2 is the only accuracy table. | p.8, p.15 |
| 10 | Table 3 reading | Window 0 of Figure 6 stated to be "reorder and clipping, no window"; the window bounded at 3.5 points | The caption gives only "KV cache 2bits with group size 128". The bars are 43.97 at window 0 and 46.03 at window 128 (recovered), so the window is worth 2.06 points. | p.9 |
| 11 | Table 7 reading | "most of SKVQ's margin over them [RTN, SmoothQuant, RPTQ] is the window rather than the quantizer" | Figure 6: at window 0 SKVQ scores 43.97 (Mistral-7B-Instruct) and 34.75 (Llama-2-7B-chat), 14.70 and 12.83 above the SmoothQuant rows of Table 1; the window adds 2.06 and 1.22. | p.9, with pp.7, 16 |
| 12 | Not ablated | "cluster count" listed as not ablated | The number of clusters is set through the average group size (p.7), which is varied in Table 4 (128, 64, 32) and in Figure 7 (64, 128). | pp.7, 9, 14 |
| 13 | Evaluation design, unmatched baselines | "KIVI is run at group size 128", without limit | True of Tables 1 and 5. Figure 7 runs KIVI at group size 64, and Figure 1 plots KIVI up to 2.5 average bits. | pp.2, 7, 14 |
| 14 | Evaluation design, unmatched baselines | "storage is not shown to be matched" | Figure 1 compares the methods at equal average bits, on one model and two datasets. | p.2 |
| 15 | Evaluation design, unmatched baselines | WKVQuant "cited (pp.2-3)", nothing more | Also cited on p.4 and p.16 as a smoothing method; the SKVQ-smooth row of Table 7 tests that idea with the window. | pp.2, 3, 4, 16 |
| 16 | Evaluation design, short outputs | "accumulation of error over long generations (p.5)" | The paper says errors accumulate along the sequence dimension and that degradation grows with sequence length. It does not speak of long generations. | p.5 |
| 17 | Evaluation design, calibration and test | "no leakage of the test split", as fact | The paper says only that perplexity is tested on Wikitext-2; the split is not named. | p.8 (Table 2 caption), p.9 |
| 18 | Unsupported claims, first bullet | KIVI's 7 wins in 42 cells set against the p.7 claim | The p.7 claim rests on Table 1, where KIVI wins 5 of 28 cells and the table marks them in bold. The other 2 are in Table 5. | p.7, p.14 |
| 19 | Unsupported claims, finer groups | Needle scores 270.5 vs 271.2 offered as a counter-example | The two heatmaps differ by less than one cell's worth. Softened to "always is unproven". | p.14 |
| 20 | Errata, p.7 sentence | Listed as an inconsistency with the group-size-64 experiment | The sentence follows the Figure 4 result but most plausibly refers to the main results of Table 1 and introduces the remark on finer groups. | p.7 |
| 21 | Relation to other work, KIVI | The window is "the single largest contributor", without qualification | That is the Table 3 path (plain RTN, group size 32, +10.18). Figure 6 gives +2.06 and +1.22 when reorder and clipping are already on at group size 128. | pp.8, 9 |

### Added

1. Recovered values of Figure 1 (17 markers and the FP16 line), with their reading: SKVQ 6.8% and 12.2% below FP16 at 1.875 and 1.75 bits; SKVQ against KIVI at matched bits; three markers tied to Tables 1 and 4; the FP8-against-FP16 metadata asymmetry at 2.25 bits.
2. Recovered bars of Figure 4 (K2/V1.5, group size 64): 47.07 and 37.56 against 48.66 and 38.50 for FP16.
3. Recovered bars of Figure 6 (12 values), with their reading: the window is worth 2.06 and 1.22 points; more than half comes from the first 8 tokens; window 0 against the Table 1 baselines and KIVI; the exact-prefill confound; the mismatch with Table 1 (46.03 vs 46.23, 35.97 vs 37.50).
4. Needle heatmaps: the titles are sums over 300 cells; cells lie on twelfths with 11/12 as the top value; cells below the top in each panel; the 244.5 of Figure 5 identified as the slip; KIVI at group size 64 within 1.6% of FP16.
5. The bold marks of Table 1 (the paper marks KIVI's wins) and of Table 2 (KVQuant marked best at 4 bits).
6. The likeliest explanation of the Average column: a larger LongBench subset, from the wording around Table 3.
7. PR-en falls on five of six models; relative losses of 46%, 28% and 25%.
8. Table 6: no row with batch 64 or 128 fits in 80 GB at any precision.
9. Table 3 end point: 0.62 below FP16 at 2.5 average bits; going from group size 128 to 32 is worth about 1.8 points.
10. Two caveats stated by the authors: degradation without the window (p.5); main results at group size 128 (pp.7-8).
11. KIVI's own LongBench drops at group size 32, from the KIVI note, next to the drops this paper reports for KIVI at group size 128.
12. Two more claims the experiments do not carry (both p.3): a comparison with LLM.int8() and ATOM; best among KV-cache quantizers on long-context tasks.
13. Cross-check of Table 4, Figure 1 and Table 1: the SKVQ row of Table 1 is off the Figure 1 curve, the KIVI row is on it.
14. A WKVQuant entry under Relation to other work.
15. Three more missing items under Reproducibility.
16. Figure 1 plots only KIVI of the three KV-cache quantizers the introduction names.

### Not verified

- The five [FROM MEMORY] items: the repository URL, the three-level reading of 1.5 bits and the `pre_rope` switch in the released code, the LongBench generation caps, and the LLaMA-7B dimensions. None is in the PDF and no web source was consulted. None contradicts the paper.
- Statements about other papers. They were compared with this project's notes (KIVI, KVQuant, CoupledQuantization, RPTQ, OmniQuant, Atom-verified, KVSink, PrefixQuant, IntactKV, CommVQ, DuQuant, WKVQuant), and every quoted figure matches those notes. The other PDFs were not opened.
- Whether the RTN-sym and KVQuant rows of Table 2 were copied. The RTN-sym row is identical to the FlexGen row recorded in the KVQuant note, and the 4-bit and 2-bit KVQuant values are those recorded in the CoupledQuantization note; the 3-bit value (4.64) has no counterpart in either note. The copying itself is an inference.
- Points the paper leaves open, so that the note's readings of them stay inferences: which datasets enter the Average column; which checkpoint "Mistral-7B" is; whether RTN, SmoothQuant and RPTQ ran with a window or with exact prefill; the configuration of the Figure 1 markers other than the three identified; why the SKVQ row of Table 1 differs from Figure 6 and Table 4.
- Recovered figure values. They come from drawing coordinates and cell colours, not from printed numbers. Every value with a printed counterpart is reproduced (FP16 in Figures 1 and 4, two rows of Table 4, KIVI's Table 1 mean, all needle totals). Values with no printed counterpart rest on the same linear maps, and individual needle cells rest on colour matching alone.

### Ledger

`ptq/research_notes/ledger/SKVQ.csv` was present, well formed (eight columns, as in `AWQ.csv`) and in agreement with the read coverage: 16 pages, all read, appendix Sections 6-10. Two fields were updated to record the verification pass and the fact that the figure values, though not printed, have been recovered.
