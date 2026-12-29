# KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference

- **PDF**: `ptq/inbox/pdf/KVTuner.pdf`, 35 pages. The title on p.1 is the paper named for this note; p.1 hyphenates Layer-Wise and Mixed-Precision, and that is the only difference.
- **Authors (p.1)**: Xing Li*, Zeyu Xing*, Yiming Li, Linping Qu, Hui-Ling Zhen, Yiwu Yao, Wulong Liu, Sinno Jialin Pan, Mingxuan Yuan (* equal contribution)
- **Affiliations (p.1)**: Huawei Noah's Ark Lab; The Chinese University of Hong Kong; Huawei Computing Product Line
- **Venue (p.1)**: Proceedings of the 42nd International Conference on Machine Learning (ICML), Vancouver, PMLR 267, 2025
- **arXiv stamp (p.1)**: arXiv:2502.04420v5 [cs.LG], 20 Nov 2025
- **Code (p.1)**: https://github.com/cmd2001/KVTuner (the abstract says it holds the code and the searched configurations)
- **Scope**: KV-cache (stored activation) quantization only. Weights and all other activations stay BF16, except one model whose weights were already AWQ-quantized (Qwen2.5-3B-Instruct-AWQ, p.17). No weight PTQ and no reconstruction objective.
- **Marking**: everything below is from the PDF and carries a page, table, figure or equation reference. `[mine]` marks my own derivation, arithmetic or judgement. `[FROM MEMORY]` marks anything not in the PDF. Paper text is paraphrased, not quoted; numbers, equations and identifiers are as printed.

## Read coverage

- 35 pages. Read in full: pp.1-9 (main text, Tables 1-8, Figures 1-6), p.10 (impact statement), pp.16-35 (Appendices A-F, Tables 9-14, Figures 7-19). Skimmed: references, pp.10-15.
- How: the page-marked text for all 35 pages, plus the rendered PDF chunks for pp.1-9 and pp.16-35, which is every page that carries an equation, table or figure. Pages 10-15 were read as text only.
- Equations 1-6, Lemma 1 and the definition of $f_m$ were checked on the rendered pages. The text layer drops the summation sign in $f_m$ and scrambles Eq. 5-6.
- Not recoverable: plotted values. Figures 2 and 4 (attention curves), 5, 6, 8-10 (Pareto scatter plots), 7 and 13-19 (per-layer error curves) and 11-12 (attention heat maps) print no data values. I use only numbers printed in captions, sub-captions, tables and prose. Statements about how a plot looks are labelled as visual reads and carry no numbers.
- Cell colouring (red/orange in Tables 5-7, shaded cells in Tables 2 and 12-14, coloured pairs in Table 4) is visible in the render but not reliable per cell at that resolution. I do not use it.
- Transcription check [mine]: every row average in Tables 5, 6, 12, 13 and 14 (214 rows) was recomputed from the cells transcribed below and equals the printed average to four decimals.
- The paper has no limitations section and no algorithm box.

## Core problem

Storing keys and values at 8 bits is close to lossless, but uniform 4-bit or 2-bit KV caches break some models. With per-token quantization Qwen2.5-7B-Instruct falls from 0.7755 to 0.0078 average GSM8K accuracy at uniform 4 bits, and to 0.1043 with the KIVI quantizer (Table 5, p.8). With 2-bit keys every model collapses on few-shot GSM8K in the uniform sweeps: at most 0.1122 where BF16 scores 0.3389 to 0.8901 (Tables 12-14, pp.26-27, 35).

Existing fixes spend extra precision on selected tokens inside a layer. KIVI, IntactKV and KVQuant keep a prefix or a recent window in high precision and need special operators and cache management (p.2). QAQ, MiKV and ZipCache pick salient tokens online, which adds control flow and does not fit FlashAttention, vLLM or static-graph runtimes (p.2). The paper's complaint is that none of them accounts for how sensitivity differs between layers (abstract, p.1).

Claimed fix (pp.2, 6): keep each layer's whole key cache at one bit-width and its whole value cache at one bit-width, so kernels stay simple, but choose the pair per layer offline. Keys usually get more bits than values. The per-layer pairs come from a multi-objective search over end-task accuracy and average bits, run once per model and quantizer after two pruning steps shrink the search space. At serving time the table of pairs is loaded and nothing is decided online.

Notation used throughout: `KxVy` = keys at x bits, values at y bits; `KVx` = both at x bits; equivalent bits = (x+y)/2 averaged over layers; `KVTuner-C3.25` = a searched configuration with 3.25 equivalent bits.

## Mathematics

### Attention with a cache (Eq. 1, p.3)

Layer $l$, step $i$, hidden state $x_i^l\in\mathbb R^D$, $q_i^l=W_q^lx_i^l$, $k_i^l=W_k^lx_i^l$, $v_i^l=W_v^lx_i^l$:

$$a_i^l=\mathrm{softmax}\!\left(\frac{q_i^lK^{l\top}}{\sqrt D}\right),\qquad o_i^l=a_i^lV^l,$$

with $K^l=\mathrm{concat}(K^l_{:i-1},k_i^l)$ and $V^l=\mathrm{concat}(V^l_{:i-1},v_i^l)$. Single-head form. Heads, the causal mask, RoPE and the output projection are not written.

### Quantizer (Eq. 2, pp.3-4)

$B$-bit asymmetric round-to-nearest for $X\in\mathbb R^{S\times D}$, applied along the token or the channel dimension:

$$Q(X)=\mathrm{round}\!\left(\frac{X-z}{s}\right),\qquad \hat X=Q(X)\cdot s+z,\qquad z=\min(X),\quad s=\frac{\max(X)-\min(X)}{2^B-1}.$$

Ranges are the live min and max. No clipping and no calibrated ranges. The per-token-asym mode takes $(z,s)$ per token and the per-channel-asym mode per channel (pp.2-3). Several experiments run on the HQQ backend of Hugging Face transformers (p.5, p.23). [FROM MEMORY] HQQ fits its quantization parameters with an iterative solver instead of taking the plain min and max, so those runs may not follow Eq. 2 exactly; the paper does not discuss this.

### Error metrics (p.4)

$$e_k^l=\mathrm{mean}\!\left(\frac{|K^l-\hat K^l|}{|K^l|}\right),\quad e_v^l=\mathrm{mean}\!\left(\frac{|V^l-\hat V^l|}{|V^l|}\right),\quad e_a^l=\mathrm{mean}\big(|a^l-\hat a^l|\big),\quad e_o^l=\mathrm{mean}\!\left(\frac{|o^l-\hat o^l|}{|o^l|}\right),$$

with $\hat a_i^l=\mathrm{softmax}(q_i^l\hat K^{l\top}/\sqrt D)$ and $\hat o_i^l=\hat a_i^l\hat V^l$. $e_a$ is absolute, the other three are relative. The paper does not say whether $|\cdot|$ is element-wise or a norm, or over which axes the mean runs. In the profiling runs the query, keys and values come from an unquantized forward pass, so these are single-layer errors with no accumulation (App. B, p.16).

### Error accumulation (Eq. 3, p.4)

$$e_i^l=f_e\big(e_i^{1:l-1},\,e_{i-1}^{1:L},\,\dots,\,e_1^{1:L}\big).$$

This states that the error at layer $l$ and step $i$ depends on earlier layers and earlier steps. $f_e$ is never specified, bounded or estimated. The introduction says the link between accumulation and attention patterns is found theoretically (p.2); that rests on this line and on Lemma 1, which is single-layer and single-step [mine].

### Lemma 1 (p.5; proof in App. A, p.16)

Statement, paraphrased: consistent robustness to low-precision KV-cache quantization is shown only by attention heads whose pattern is sparse and concentrated.

Proof as printed. Query $q\in\mathbb R^{1\times D}$, key cache $K\in\mathbb R^{D\times S}$, $a_i=\exp(qK_i)/\sum_{j=1}^S\exp(qK_j)$. Assumption: the key error is Gaussian, $\Delta K\in\mathbb R^{S\times D}\sim\mathcal N(0,\sigma^2)$ with $\sigma=(\max(K)-\min(K))/(2^B-1)$. Then (Eq. 5)

$$\hat a_i=\frac{\exp(q(K_i+\Delta K_i))}{\sum_{j}\exp(q(K_j+\Delta K_j))}=\frac{\exp(qK_i)\exp(q\Delta K_i)}{\sum_j\exp(qK_j)\exp(q\Delta K_j)}=\frac{\exp(qK_i)}{\sum_j\exp(qK_j)\dfrac{\exp(q\Delta K_j)}{\exp(q\Delta K_i)}}.$$

Case 1: $\exp(q\Delta K_j)/\exp(q\Delta K_i)=1$ for all $j$, so $\hat a=a$; the paper notes this does not normally occur. Case 2: one dominating token $i$ with $\exp(qK_i)\gg\exp(qK_j)$ for $j\ne i$ (Eq. 6):

$$\hat a_i=\frac{\exp(q\Delta K_i)}{\sum_j\exp(q\Delta K_j)\dfrac{\exp(qK_j)}{\exp(qK_i)}}\approx\frac{\exp(q\Delta K_i)}{\exp(q\Delta K_i)}=1,$$

and the dominated tokens get $\hat a_j=0$. The paper itself grants that an exactly unchanged distribution under one dominating token may be a special case (p.16).

Assumptions and gaps in the printed proof [mine]:
- $K$ is declared $D\times S$ and $\Delta K$ is declared $S\times D$. The $1/\sqrt D$ of Eq. 1 is dropped.
- $\sigma$ is set equal to the full quantization step. Rounding error is bounded by half a step and is not Gaussian; the usual model is uniform with variance $s^2/12$.
- The proof shows one sufficient special case. It does not prove the word "only", gives no bound for intermediate sparsity, and does not define consistent robustness.
- It treats the key path alone. Value error, the query's own perturbation and anything across layers are absent.
- Case 2 assumes the perturbed logits keep the dominance. See (c) below for when that holds.

### What the proof needs to become quantitative [mine]

Let $\ell_j=qK_j$ and $\delta_j=q\Delta K_j$.

(a) Exact form. Dividing the numerator and denominator of Eq. 5 by $\sum_je^{\ell_j}$:

$$\hat a_i=\frac{a_ie^{\delta_i}}{\sum_ja_je^{\delta_j}},\qquad \log\frac{\hat a_i}{\hat a_j}=\log\frac{a_i}{a_j}+(\delta_i-\delta_j).$$

Key error tilts the attention distribution by the logit noise. $\hat a=a$ exactly if and only if $\delta$ is the same for every token, so Case 1 is the only exact case and Case 2 is an approximation.

(b) First order in $\delta$, with $\bar\delta=\sum_ja_j\delta_j$:

$$\hat a_i-a_i\approx a_i(\delta_i-\bar\delta),\qquad \lVert\hat a-a\rVert_1\approx\sum_ia_i\,|\delta_i-\bar\delta|\le\sqrt{\mathrm{Var}_a(\delta)},\qquad \mathrm{Var}_a(\delta)=\sum_ia_i\delta_i^2-\bar\delta^2 .$$

If the $\delta_i$ are independent, zero-mean, with variances $\tau_i^2$:

$$\mathbb E\big[\mathrm{Var}_a(\delta)\big]=\sum_ia_i(1-a_i)\,\tau_i^2\;\overset{\tau_i=\tau}{=}\;\tau^2\Big(1-\sum_ia_i^2\Big)=\tau^2\Big(1-\frac1{N_{\mathrm{eff}}}\Big).$$

This is zero for a one-hot head and largest for diffuse attention. It is the quantitative content Lemma 1 points at: sensitivity is the logit-noise scale times $\sqrt{1-\sum_ia_i^2}$.

(c) Noise scale. Under the paper's assumption $\delta_j\sim\mathcal N(0,\sigma^2\lVert q\rVert_2^2)$, so $\tau=\sigma\lVert q\rVert_2\propto 1/(2^B-1)$: a factor 17 from 8 to 4 bits and 5 from 4 to 2 bits. The measured layer-averaged $e_a$ grows 13.9x and 4.6x (p.5; Table 9 per-token rows 0.000018, 0.000251, 0.001166), the same size as that first-order prediction. With the uniform rounding model, per-token quantization gives $\tau_j^2=s_j^2\lVert q\rVert^2/12$ where $s_j$ is set by token $j$'s full range, and per-channel quantization gives $\tau^2=\sum_cq_c^2s_c^2/12$. An outlier key channel inflates every $s_j$ in the first case and only its own $s_c$ in the second, which matches Table 9 ($e_k$ 0.012280 per-token against 0.004869 per-channel at 8 bits). Case 2 survives noise only while the dominant token's logit margin stays well above the largest noise difference, of order $\tau\sqrt{2\ln S}$ for $S$ tokens.

(d) Output error. $\hat o-o=(\hat a-a)V+\hat a\,\Delta V$. To first order

$$(\hat a-a)V\approx\sum_ia_i\,\delta_i\,(V_i-o),\qquad \hat a\,\Delta V\approx\sum_ia_i\,\Delta V_i,\qquad \mathbb E\Big\lVert\sum_ia_i\Delta V_i\Big\rVert^2=\sum_ia_i^2\,\mathbb E\lVert\Delta V_i\rVert^2$$

for independent zero-mean value errors. Key error acts through tokens that hold attention mass and whose value differs from the current output; it vanishes for a one-hot head. Value error passes at full weight through a one-hot head and is averaged down by $1/N_{\mathrm{eff}}$ in a diffuse one. So the need for key bits and the need for value bits should move in opposite directions with attention concentration. Lemma 1 covers only the first of these two paths. The paper gives no theoretical comparison of key error against value error: Sec. 4.3 (p.4) promises both an empirical and a theoretical account of why keys matter more, and only the empirical one is delivered.

### Search problem (Eq. 4, p.6)

$$\min_{\mathbf P}\ \big(f_m(\mathbf P),\,f_a(\mathbf P)\big)\quad\text{s.t.}\quad f_m(\mathbf P)\le M,\quad f_a(\mathbf P)\le\Delta A,$$

$\mathbf P\in S^L$, where $S$ is the set of per-layer pairs $(P_k^l,P_v^l)$.

- Memory: the paper prints $f_m(\mathbf P)=\sum(\mathbf P)/(2L)$ and describes it as the average equivalent bits over the whole cache. Written out [mine]: $f_m(\mathbf P)=\frac1{2L}\sum_{l=1}^L(P_k^l+P_v^l)$. This reproduces the labels of Table 11 (see Results).
- Accuracy loss: $f_a(\mathbf P)=A_{LLM}(KV_{half})-A_{LLM}(KV_{\mathbf P})$, against 16-bit half-precision inference.
- Size: with $\{2,4,8\}\times\{2,4,8\}$ there are $9^L$ configurations, $9^{32}\approx3.4\times10^{30}$ for Llama-3.1-8B-Instruct (p.6). Intra-layer pruning leaves $5^{32}\approx2.3\times10^{22}$ (p.7). Clustering leaves $5^6=15625$ (p.7, p.19). In general $5^G$ or $6^G$ (p.19).

### Intra-layer Pareto rule, formalised [mine]

The paper states the rule in words (p.7). For layer $l$ and pair $p=(b_k,b_v)$ let $b(p)=(b_k+b_v)/2\in\{8,6,6,5,5,4,3,3,2\}$. Keep $p$ unless some $p'$ has $b(p')\le b(p)$ and $e_o^l(p')\le e_o^l(p)$ with one inequality strict. There are six distinct bit levels, so $|S_p^l|\le6$.

With the layer-averaged $e_o$ of Table 3 the rule returns exactly the set the paper calls key-first, {KV8, K8V4, KV4, K4V2, KV2}: K4V8 loses to K8V4 at 6 bits (0.168 against 0.100), K2V8 to K8V2 at 5 bits (0.882 against 0.401), K2V4 to K4V2 at 3 bits (0.892 against 0.453), and K8V2 at 5 bits (0.401) is dominated by KV4 at 4 bits (0.207). So the 5-bit level normally drops out because a 2-bit value costs more attention-output error than a 4-bit key. That is why the pruned sets have 5 pairs, or 6 where K8V2 survives.

## Algorithm

No algorithm box. Reconstructed from Sec. 5.3 (pp.6-7), App. B (p.16), App. C (p.17) and App. D (pp.19-20).

```
inputs: model with L layers
        quantizer mode: per-token-asym (K and V along tokens), or
                        KIVI (K per-channel, V per-token, residual length 32, group size 32)
        bit options {2, 4, 8} for K and for V  ->  9 pairs per layer
        D_p = first 20 GSM8K zero-shot prompts        (profiling)
        D_s = first 200 GSM8K 4-shot prompts          (search objective)

Stage 0  profile, no error accumulation               (App. B p.16, D.1.1 p.19)
  run the BF16 model on D_p; keep per layer the decoding-phase queries
  and the prefill + decoding K, V
  for each layer l and each pair (bk, bv):
      K^ = dequant(quant(K, bk));  V^ = dequant(quant(V, bv))
      a^ = softmax(q K^T / sqrt(D));  o^ = a^ V^
      e_o[l][(bk, bv)] = mean(|o - o^| / |o|)

Stage 1  intra-layer pruning                          (p.6-7)
  S_p[l] = pairs on the Pareto frontier of (equivalent bits, e_o[l])     9 -> 5 or 6

Stage 2  inter-layer clustering                       (p.7, D.1.2 p.19)
  partition layers by identical S_p[l]
  inside each part run DBSCAN (epsilon = 0.05, min_samples = 2) on the
  vectors of e_o over the pruned pairs                                   L -> G groups

Stage 3  multi-objective search                       (App. C p.17, D.3 p.19-20)
  one integer per group = index into that group's candidate array
  objectives: maximise accuracy on D_s, minimise equivalent bits
  Optuna with MOEA/D; a soft constraint on equivalent bits at 4 and at 6;
  200 trials for each constraint, results merged
  (500 trials for Qwen2.5-7B with KIVI, whose 200-trial result looked abnormal, p.20)
  accuracy is measured with KV quantization active in prefill and decoding (p.7)

Deploy   load the per-layer (bk, bv) table; no online decision (p.2, p.9)
```

Details the paper leaves open [mine]: how configurations are picked from the frontier (the Table 5 caption implies the highest calibration accuracy under a 4-bit or 6-bit cap); what happens to DBSCAN noise points, which `min_samples = 2` produces for isolated layers [FROM MEMORY: DBSCAN labels them -1] and which appear as singleton groups in Table 10; the distance metric and any scaling of the $e_o$ vectors; whether $e_o$ is averaged over the 20 prompts before pruning.

Cost:
- Stages 0-2 take only several minutes (p.17). No hardware named.
- Stage 3 wall-clock is not reported; the paper says only that it depends mainly on hardware and operator efficiency (pp.17-19). It is 2 x 200 trials x 200 prompts = 80,000 generations per model and quantizer [mine], about 60 full GSM8K test passes [mine; FROM MEMORY that the test split has 1,319 problems, which matches the printed accuracies: 0.7635 x 1319 = 1007.06].
- Reduced search-space sizes from Tables 4 and 10 [mine, except the 15,625 the paper gives for Llama]: Llama-3.1-8B 15,625 in both modes; Mistral-7B 3,125 (per-token) and 390,625 (KIVI); Qwen2.5-3B 468,750 and 390,625; Qwen2.5-7B 468,750 and 78,125; Qwen2.5-14B 15,625 and 78,125; Qwen2.5-32B 625 and 3,125. The 400 trials cover 2.56% of the Llama space and under 0.11% of the largest ones. No search is reported for 14B and 32B.
- Online: no precision-selection overhead (p.9). Memory is counted only as nominal payload bits $f_m$; no measured memory is reported.

## Experimental setup

- **Models (App. C, p.17)**: Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-{3B, 7B, 14B, 32B}-Instruct, Qwen2.5-3B-Instruct-AWQ, Qwen2.5-Math-7B-Instruct. Table 2 adds Llama3-8B-Instruct, Llama2-7B-chat-hf and Llama2-13B-chat-hf (p.4). Table 1 uses Llama2-13B-chat-hf (p.3).
- **Quantized tensors**: key cache and value cache only. Bit options 2, 4, 8 for each; BF16 is the reference.
- **Granularity**: one bit-width for the whole key cache of a layer and one for its value cache (p.6). Inside that, per-token-asym for both, or the KIVI mode (key per-channel-asym, value per-token-asym) with residual length 32 and group size 32 (pp.17, 20, 23). The group size of the plain per-token-asym mode is not stated.
- **Calibration data**: first 20 GSM8K zero-shot prompts for the $e_o$ profile (p.19); first 200 GSM8K 4-shot prompts for the search objective (pp.17, 19; captions of Figures 5, 8, 9). No parameter is trained.
- **Evaluation**: lm-evaluation-harness (p.17). GSM8K 0/4/8/16-shot; GSM8K few-shot as a multi-turn chat via the `fewshot_as_multiturn` and `apply_chat_template` flags (pp.22-23); GPQA Extended 5/10/20-shot (Table 6); 20 LongBench datasets, Qwen2.5-7B only (Table 7); CEVAL, MMLU, TriviaQA, RACE, TruthfulQA (Tables 12-13); wikitext word perplexity (Table 2). For Tables 12-13 the cache is quantized in both the prefill and the decoding stage in order to amplify error accumulation (captions, pp.26-27; p.23).
- **Baselines**: uniform KIVI-8/4/2 and uniform per-token-asym KV8/KV4/KV2, all run by the authors. No number is copied from another paper. Stated implementations: the KIVI implementation with the HQQ backend in Hugging Face transformers v4.46.2 for Table 2 (p.5) and for the KIVI mode in Tables 12-14 (p.23, Table 14 caption); the official KIVI CUDA kernel and code for Table 1 (p.3); the KIVI GPU kernel, which the paper says covers Llama-series models, for throughput (p.8). The implementation behind the KIVI rows of Table 5 is not stated separately.
- **Not compared**: KVQuant, IntactKV, QAQ, MiKV, ZipCache. They are discussed on p.2 only.
- **Throughput (Sec. 6.4, pp.8-9)**: Llama-3.1-8B-Instruct, tokens generated per second end to end including quantization and dequantization; batch size and input length (64, 128), (16, 512), (8, 1024).
- **Hardware**: not stated anywhere. No GPU model, no memory size.
- **Decoding settings, seeds, repeats**: not stated.

## Results

### Table 1 (p.3): one worked example

Llama2-13B-chat-hf, 15-shot GSM8K chain of thought, 15th prompt. FP16 and KIVI-4 give the same correct answer (60%). KIVI-2 flips one sign, writing 20 + 4 + 4 = 28 where the other two runs have 20 - 4 - 4 = 12, and answers 14. One example, used to motivate token flipping (p.4).

### Table 2 (p.4): word perplexity on wikitext, uniform pair in all layers, HF KIVI-HQQ

No BF16 column is printed.

| Model | KV8 | K8V4 | K8V2 | K4V8 | KV4 | K4V2 | K2V8 | K2V4 | KV2 |
|---|---|---|---|---|---|---|---|---|---|
| Llama3-8B-Instruct | 9.95 | 9.94 | 10.04 | 9.99 | 9.99 | 10.11 | 31.92 | 31.48 | 37.29 |
| Llama2-7B-chat-hf | 11.60 | 11.60 | 11.67 | 11.61 | 11.62 | 11.67 | 13.86 | 13.92 | 14.92 |
| Llama2-13B-chat-hf | 10.04 | 10.05 | 10.08 | 10.06 | 10.07 | 10.11 | 13.30 | 13.37 | 14.25 |
| Mistral-7B-Instruct-v0.3 | 8.28 | 8.27 | 8.35 | 8.31 | 8.29 | 8.44 | 12.61 | 12.71 | 15.18 |
| Qwen2.5-3B-Instruct | 10.60 | 10.59 | 11.36 | 11.11 | 11.11 | 12.28 | 147.03 | 151.30 | 251.89 |
| Qwen2.5-7B-Instruct | 9.56 | 9.39 | 9.45 | 220.83 | 235.03 | 149.15 | 1866.33 | 1831.33 | 4016.10 |
| Qwen2.5-Math-7B-Instruct | 168.92 | 169.60 | 175.34 | 588.34 | 599.02 | 725.10 | 1746.07 | 1760.31 | 1829.26 |
| Qwen2.5-14B-Instruct | 6.65 | 6.67 | 7.19 | 6.81 | 6.83 | 7.32 | 16.05 | 16.37 | 18.22 |
| Qwen2.5-32B-Instruct | 6.68 | 6.85 | 6.34 | 6.47 | 6.52 | 6.43 | 9.13 | 9.20 | 9.56 |

Reading (p.5): 2-bit keys hurt every model; 4-bit keys already break Qwen2.5-7B and Qwen2.5-Math-7B. The table is not monotone in precision (Qwen2.5-32B: KV8 6.68 but K8V2 6.34; Qwen2.5-7B: KV4 235.03 but K4V2 149.15), so differences of a few tenths are noise [mine].

### Table 3 (p.5) and Table 9 (p.17): single-layer errors, Llama-3.1-8B-Instruct, first 20 GSM8K zero-shot prompts

Table 3, relative attention output error $e_o$, per-token-asym, averaged over layers:

| KV8 | K8V4 | K8V2 | K4V8 | KV4 | K4V2 | K2V8 | K2V4 | KV2 |
|---|---|---|---|---|---|---|---|---|
| 0.014 | 0.100 | 0.401 | 0.168 | 0.207 | 0.453 | 0.882 | 0.892 | 0.962 |

Table 9, averaged over prompts and layers:

| Precision | Mode | Relative $e_k$ | Relative $e_v$ | $e_a$ | Relative $e_o$ |
|---|---|---|---|---|---|
| KV8 | per-channel-asym | 0.004869 | 0.007754 | 0.000013 | 0.027686 |
| KV8 | per-token-asym | 0.012280 | 0.007865 | 0.000018 | 0.014589 |
| KV4 | per-channel-asym | 0.080991 | 0.125457 | 0.000172 | 0.158429 |
| KV4 | per-token-asym | 0.196476 | 0.126894 | 0.000251 | 0.206909 |
| KV2 | per-channel-asym | 0.401151 | 0.604678 | 0.000868 | 0.814023 |
| KV2 | per-token-asym | 0.774668 | 0.607898 | 0.001166 | 0.961792 |

- Paper's reading (p.16): per-token key error is 2.5x the per-channel one at 8 bits; values gain nothing from the channel dimension.
- In Table 9 the per-channel rows quantize values per channel too ($e_v$ differs between the rows), unlike Table 4, where values are always per-token (p.7) [mine].
- At 8 bits the per-channel rows have lower $e_k$, $e_v$ and $e_a$ but a higher $e_o$ (0.027686 against 0.014589). The paper does not comment [mine].

### Printed layer averages from the figure sub-captions (Figures 3, 13-19)

Only these sub-caption numbers are printed; the curves are not readable. softage is the multi-turn dataset of SoftAge-AI (p.28). All use the first 20 prompts. The sub-captions print $e_a$ as, for example, 1.8 x 10^-5; it is written 1.8e-5 here.

| Figure (page) | Model, data, key mode | K8 $e_a$ | K4 $e_a$ | K2 $e_a$ | KV8 | K8V4 | K8V2 | K4V8 | KV4 | K4V2 | K2V8 | K2V4 | KV2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3, 13 (pp.4, 28) | Llama-3.1-8B, GSM8K 0-shot, per-token | 1.8e-5 | 2.5e-4 | 1.2e-3 | 0.014 | 0.100 | 0.401 | 0.168 | 0.207 | 0.453 | 0.882 | 0.892 | 0.962 |
| 14 (p.29) | Llama-3.1-8B, softage, per-token | 5.0e-6 | 6.7e-5 | 3.26e-4 | 0.017 | 0.110 | 0.418 | 0.199 | 0.240 | 0.484 | 1.092 | 1.103 | 1.148 |
| 15 (p.30) | Llama-3.1-8B, softage, key per-channel | 4.0e-6 | 6.7e-5 | 3.26e-4 | 0.008 | 0.110 | 0.418 | 0.138 | 0.187 | 0.484 | 1.092 | 1.103 | 1.148 |
| 16 (p.31) | Qwen2.5-7B, GSM8K 0-shot, per-token | 1.74e-4 | 1.54e-3 | 4.68e-3 | 0.033 | 0.117 | 0.446 | 0.292 | 0.324 | 0.557 | 0.948 | 0.958 | 1.038 |
| 17 (p.32) | Qwen2.5-7B, softage, per-token | 1.8e-5 | 1.68e-4 | 5.00e-3 | 0.031 | 0.110 | 0.427 | 0.280 | 0.310 | 0.531 | 0.901 | 0.909 | 0.961 |
| 18 (p.33) | Qwen2.5-7B, softage, key per-channel | 8.0e-6 | 8.3e-5 | 3.92e-4 | 0.017 | 0.101 | 0.424 | 0.131 | 0.174 | 0.454 | 0.679 | 0.696 | 0.838 |
| 19 (p.34) | Mistral-7B-v0.3, GSM8K 0-shot, per-token | 5.90e-5 | 8.51e-4 | 4.04e-3 | 0.013 | 0.102 | 0.411 | 0.149 | 0.191 | 0.453 | 0.823 | 0.837 | 0.939 |

Two of these rows are suspect; see "Internal inconsistencies".

### Table 4 (p.7): layers whose pruned Pareto set differs from the default

The default set in all other layers is {KV8, K8V4, KV4, K4V2, KV2}. Values are always per-token-asym.

| Model | L | Key mode | Pareto set | Layer ids |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 32 | per-token-asym | KV8, K4V8, KV4, K4V2, KV2 | 0 |
| | | per-channel-asym | KV8, K4V8, KV4, K2V4, KV2 | 0 |
| | | per-channel-asym | KV8, K4V8, KV4, K4V2, KV2 | 1, 2, 3, 7, 29, 31 |
| Mistral-7B-Instruct-v0.3 | 32 | per-token-asym | KV8, K4V8, KV4, K2V4, KV2 | 0 |
| | | per-channel-asym | KV8, K4V8, KV4, K2V4, KV2 | 0 |
| | | per-channel-asym | KV8, K4V8, KV4, K4V2, KV2 | 2-4, 6, 7-10, 14, 18, 27, 29 |
| Qwen2.5-3B-Instruct | 36 | per-token-asym | KV8, K8V4, K8V2, K4V2, KV2 | 0 |
| | | per-token-asym | KV8, K8V4, K8V2, KV4, K4V2, KV2 | 18, 27, 29 |
| | | per-channel-asym | KV8, K4V8, KV4, K2V4, KV2 | 0, 1, 2, 4, 34, 35 |
| | | per-channel-asym | KV8, K4V8, KV4, K4V2, KV2 | 3, 6, 11, 13, 23 |
| Qwen2.5-7B-Instruct | 28 | per-token-asym | KV8, K8V4, K8V2, K4V2, KV2 | 0 |
| | | per-token-asym | KV8, K8V4, K8V2, KV4, K4V2, KV2 | 3, 13, 27 |
| | | per-channel-asym | KV8, K4V8, KV4, K2V4, KV2 | 0, 1, 2, 3 |
| | | per-channel-asym | KV8, K4V8, KV4, K4V2, KV2 | 6 |
| Qwen2.5-14B-Instruct | 48 | per-token-asym | none | |
| | | per-channel-asym | KV8, K4V8, KV4, K2V4, KV2 | 0, 1, 2, 3, 4 |
| | | per-channel-asym | KV8, K4V8, KV4, K4V2, KV2 | 5, 6, 8, 9, 12 |
| Qwen2.5-32B-Instruct | 64 | per-token-asym | none | |
| | | per-channel-asym | KV8, K4V8, KV4, K2V4, KV2 | 0, 1, 2, 3, 4, 11 |
| | | per-channel-asym | KV8, K4V8, KV4, K4V2, KV2 | 5-10, 12, 14, 16, 18-21, 23, 26-28, 32 |
| | | per-channel-asym | KV8, K8V4, KV4, K2V4, KV2 | 63 |

- Paper's reading (p.19): with per-token keys almost every layer is key-first; with per-channel keys more layers prefer K4V8 over K8V4 and K2V4 over K4V2, i.e. there a low-precision key costs less than a low-precision value.
- The Pareto set depends on the quantizer, so the pairs must be re-derived per mode (p.4).
- Qwen2.5-3B/7B layer 0 under per-token keys has no KV4 in its set. Under the stated rule that requires a pair with at most 4 equivalent bits (K4V2, K2V4 or KV2) to have an $e_o$ no larger than KV4's, so $e_o$ is not monotone in precision at that layer [mine].

### Table 10 (p.20): clusters

| Model | L | Key mode | G | Groups |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 32 | per-token-asym | 6 | {0}, {1-4, 7, 13, 18, 25, 27, 31}, {5, 6, 12, 21, 26, 28}, {8-11, 14-17, 20, 30}, {19, 22}, {23, 24, 29} |
| | | per-channel-asym | 6 | {0}, {1-3, 7, 29, 31}, {4, 25, 27}, {5, 21, 23, 24}, {6, 8-12, 14-16, 18-20, 22, 26, 28, 30}, {13, 17} |
| Mistral-7B-Instruct-v0.3 | 32 | per-token-asym | 5 | {0}, {1, 2}, {3, 4, 23, 31}, {5, 6}, {7-22, 24-30} |
| | | per-channel-asym | 8 | {0, 1, 31}, {2-4}, {6, 27, 29}, {7, 8, 10, 18}, {9, 14}, {5, 21-26, 28, 30}, {11-13, 15, 17, 19, 20}, {16} |
| Qwen2.5-3B-Instruct | 36 | per-token-asym | 8 | {0}, {1, 3-6, 8, 9, 12, 13, 15, 20}, {2, 14, 23, 35}, {7, 11, 16, 25, 28, 32}, {10, 19, 24, 26, 33}, {17, 30, 31, 34}, {21, 22}, {18, 27, 29} |
| | | per-channel-asym | 8 | {0, 1}, {2, 4}, {34, 35}, {3, 6, 11, 13, 23}, {5, 7, 25, 32, 33}, {8, 16, 18, 21, 22, 24, 26, 27, 30}, {9, 10, 14, 15, 17, 19, 20, 29, 31}, {12, 28} |
| Qwen2.5-7B-Instruct | 28 | per-token-asym | 8 | {0}, {1, 2, 4, 5, 25}, {6, 19}, {7, 10, 11, 15, 23}, {8, 24}, {9, 12, 16-18, 21, 22, 26}, {14, 20}, {3, 13, 27} |
| | | per-channel-asym | 7 | {0, 2}, {1, 3}, {4, 5, 12, 22-25}, {7, 9, 10, 13, 14, 16, 18-21, 27}, {8, 26}, {11, 15, 17}, {6} |
| Qwen2.5-14B-Instruct | 48 | per-token-asym | 6 | {0-2, 6, 11, 12, 19, 23-25, 41}, {3-5, 8}, {7, 10, 15}, {9, 13, 14, 31, 38, 39}, {16-18, 20, 21, 27, 28, 30, 32-37, 40, 42-44, 46, 47}, {22, 26, 29, 45} |
| | | per-channel-asym | 7 | {0, 2}, {1, 3, 4}, {5, 6, 8, 9, 12}, {7, 10, 13, 15-21, 23, 24, 26-33, 35-38, 44-47}, {11, 25, 41, 42}, {14, 39, 40, 43}, {22, 34} |
| Qwen2.5-32B-Instruct | 64 | per-token-asym | 4 | {0, 2, 11, 12, 15, 33, 54, 57}, {1, 5, 7-10, 13, 14, 17-32, 34-53, 55, 56, 58-63}, {3, 4}, {6, 16} |
| | | per-channel-asym | 5 | {0-4}, {11}, {5-10, 12, 14, 16, 18-23, 26-28, 32}, {13, 15, 17, 22, 24, 25, 29-31, 33-62}, {63} |

The exponent falls from L = 28 to 64 down to G = 4 to 8 (p.19). The groups do not follow depth; the paper concludes there is no depth heuristic for sensitivity (p.19).

### Table 11 (p.22): searched configurations

| Model | Mode | Equivalent bits | Pair | Layer ids |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | per-token-asym | 3.59 | K4V8 | 0 |
| | | | KV4 | 5, 6, 8-12, 14-17, 20, 21, 26, 28, 30 |
| | | | K4V2 | 1-4, 7, 13, 18, 19, 22-25, 27, 29, 31 |
| | | 5.44 | K8V4 | 1-4, 7-11, 13-18, 20, 23-25, 27, 29-31 |
| | | | KV4 | 0, 5, 6, 12, 19, 21, 22, 26, 28 |
| | KIVI | 3.25 | K8V4 | 13, 17 |
| | | | KV4 | 1-3, 7, 29, 31 |
| | | | K4V2 | 5, 6, 8-12, 14-16, 18-24, 26, 28, 30 |
| | | | KV2 | 0, 4, 25, 27 |
| | | 4.90 | K8V4 | 4, 6, 8-12, 14-16, 18-20, 22, 25-28, 30 |
| | | | KV4 | 1-3, 7, 29, 31 |
| | | | K4V2 | 5, 21, 23, 24 |
| | | | K2V4 | 0 |
| | | | KV2 | 13, 17 |
| Qwen2.5-3B-Instruct | per-token-asym | 4.00 | K8V4 | 17, 18, 27, 29-31, 34 |
| | | | K8V2 | 0 |
| | | | KV4 | 7, 10, 11, 19, 21, 22, 24-26, 28, 32, 33 |
| | | | K4V2 | 1-6, 8, 9, 12, 13-16, 20, 23, 35 |
| | | 5.06 | KV8 | 0 |
| | | | K8V4 | 1, 3-6, 8-10, 12, 13, 15, 17-20, 24, 26, 27, 29-31, 33, 34 |
| | | | K4V2 | 2, 7, 11, 14, 16, 21-23, 25, 28, 32, 35 |
| | KIVI | 3.17 | K4V8 | 0-1 |
| | | | K4V2 | 3, 5-11, 13-27, 29-33 |
| | | | KV4 | 34-35 |
| | | | K2V4 | 2, 4 |
| | | | KV2 | 12, 28 |
| | | 3.44 | KV8 | 0-1 |
| | | | KV4 | 3, 5-7, 11, 13, 23, 25, 32, 33 |
| | | | K4V2 | 8-10, 14-22, 24, 26, 27, 29-31 |
| | | | K2V4 | 34-35 |
| | | | KV2 | 2, 4, 12, 28 |
| Qwen2.5-7B-Instruct | per-token-asym | 4.00 | KV8 | 0 |
| | | | K8V2 | 3, 13, 27 |
| | | | KV4 | 6, 7, 9-12, 14-23, 26 |
| | | | K4V2 | 1, 2, 4, 5, 8, 24, 25 |
| | | 5.00 | K8V4 | 8, 9, 12, 14, 16-18, 20-22, 24, 26 |
| | | | K8V2 | 0, 3, 13, 27 |
| | | | KV4 | 1, 2, 4-7, 10, 11, 15, 19, 23, 25 |
| | KIVI | 3.92 | KV8 | 0, 2, 6, 11, 15, 17 |
| | | | KV4 | 4, 5, 8, 12, 22-26 |
| | | | KV2 | 1, 3, 7, 9, 10, 13, 14, 16, 18-21, 27 |
| | | 5.96 | KV8 | 0, 2, 7, 9, 10, 13, 14, 16, 18-21, 27 |
| | | | K8V4 | 4, 5, 12, 22, 23, 24, 25 |
| | | | K4V2 | 11, 15, 17 |
| | | | K2V4 | 1, 3 |
| | | | KV2 | 6, 8, 26 |

Checks [mine]:
- Every configuration covers each layer exactly once, and every layer's pair lies in its Table 4 candidate set.
- $\frac1{2L}\sum_l(P_k^l+P_v^l)$ gives 3.5938, 5.4375, 3.2500, 4.9062, 5.0556, 3.1667, 3.4444, 4.0000, 5.0000, 3.9286, 5.9643 for eleven of the twelve labels (the labels are rounded or truncated). The Qwen2.5-3B per-token 4.00 row gives 3.9722 as printed; see "Internal inconsistencies".
- Mean key bits against mean value bits: Llama KIVI 3.25 has 4.00 and 2.50; Llama per-token 5.44 has 6.88 and 4.00; Qwen2.5-7B KIVI 3.92 has 3.93 and 3.93. That last configuration uses only KV8, KV4 and KV2, so it is a layer-wise allocation with no key/value asymmetry at all.
- The number of distinct pairs used per configuration is 2 to 5, as the paper says (p.19).

### Table 5 (p.8): GSM8K accuracy, few-shot CoT and few-shot as multi-turn

| Model | Method | Precision | CoT 4-shot | CoT 8-shot | CoT 16-shot | Multi 4-shot | Multi 8-shot | Multi 16-shot | Average |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | BF16 | BF16 | 0.7635 | 0.7741 | 0.7854 | 0.8355 | 0.8309 | 0.8332 | 0.8038 |
| | Per-token-asym | KV8 | 0.7635 | 0.7710 | 0.7908 | 0.8340 | 0.8302 | 0.8279 | 0.8029 |
| | | KV4 | 0.7240 | 0.7506 | 0.7354 | 0.8211 | 0.8180 | 0.8097 | 0.7765 |
| | | KV2 | 0.0174 | 0.019 | 0.0250 | 0.0167 | 0.019 | 0.0197 | 0.0195 |
| | | KVTuner-C5.44 | 0.7604 | 0.7726 | 0.7726 | 0.8287 | 0.8385 | 0.8309 | 0.8006 |
| | | KVTuner-C3.59 | 0.7210 | 0.7316 | 0.7407 | 0.8021 | 0.8014 | 0.7991 | 0.7660 |
| | KIVI | KIVI-8 | 0.7733 | 0.7748 | 0.7756 | 0.8347 | 0.8317 | 0.8294 | 0.8033 |
| | | KIVI-4 | 0.7566 | 0.7718 | 0.7839 | 0.8370 | 0.8241 | 0.8332 | 0.8011 |
| | | KIVI-2 | 0.6073 | 0.6080 | 0.5929 | 0.6649 | 0.6543 | 0.6687 | 0.6327 |
| | | KVTuner-C4.91 | 0.7506 | 0.7665 | 0.7657 | 0.8173 | 0.8188 | 0.8378 | 0.7928 |
| | | KVTuner-C3.25 | 0.7483 | 0.7566 | 0.7604 | 0.8362 | 0.8256 | 0.8279 | 0.7925 |
| Qwen2.5-3B-Instruct | BF16 | BF16 | 0.6020 | 0.6490 | 0.7020 | 0.5679 | 0.6005 | 0.6490 | 0.6284 |
| | Per-token-asym | KV8 | 0.5959 | 0.6573 | 0.7081 | 0.5686 | 0.6080 | 0.6323 | 0.6284 |
| | | KV4 | 0.1888 | 0.1721 | 0.2312 | 0.2229 | 0.2616 | 0.2464 | 0.2205 |
| | | KV2 | 0.0099 | 0.0121 | 0.0106 | 0.0106 | 0.0091 | 0.0129 | 0.0109 |
| | | KVTuner-C5.06 | 0.6058 | 0.6664 | 0.6823 | 0.5914 | 0.6133 | 0.6490 | 0.6347 |
| | | KVTuner-C4.00 | 0.6156 | 0.6482 | 0.6672 | 0.5815 | 0.6118 | 0.6422 | 0.6278 |
| | KIVI | KIVI-8 | 0.5974 | 0.6619 | 0.7096 | 0.5648 | 0.5989 | 0.6346 | 0.6279 |
| | | KIVI-4 | 0.6156 | 0.6550 | 0.7066 | 0.5732 | 0.6073 | 0.6414 | 0.6332 |
| | | KIVI-2 | 0.0546 | 0.0576 | 0.0675 | 0.047 | 0.0478 | 0.0591 | 0.0556 |
| | | KVTuner-C3.44 | 0.5989 | 0.6429 | 0.7089 | 0.5701 | 0.5997 | 0.6475 | 0.6280 |
| | | KVTuner-C3.17 | 0.6065 | 0.6444 | 0.6998 | 0.5512 | 0.5891 | 0.6406 | 0.6219 |
| Qwen2.5-7B-Instruct | BF16 | BF16 | 0.8059 | 0.8287 | 0.8218 | 0.7081 | 0.7339 | 0.7544 | 0.7755 |
| | Per-token-asym | KV8 | 0.7998 | 0.8203 | 0.8196 | 0.7134 | 0.7384 | 0.7354 | 0.7712 |
| | | KV4 | 0.0106 | 0.0121 | 0.0121 | 0.003 | 0.003 | 0.0061 | 0.0078 |
| | | KV2 | 0.0068 | 0.0099 | 0.0076 | 0.0083 | 0.0106 | 0.0106 | 0.0090 |
| | | KVTuner-C5.00 | 0.7885 | 0.8302 | 0.8203 | 0.6914 | 0.7445 | 0.7468 | 0.7703 |
| | | KVTuner-C4.00 | 0.7847 | 0.8112 | 0.7726 | 0.6929 | 0.7331 | 0.7407 | 0.7559 |
| | KIVI | KIVI-8 | 0.8021 | 0.8271 | 0.8302 | 0.7066 | 0.7354 | 0.7506 | 0.7753 |
| | | KIVI-4 | 0.0735 | 0.1137 | 0.1554 | 0.0667 | 0.0705 | 0.1463 | 0.1043 |
| | | KIVI-2 | 0.0379 | 0.0402 | 0.0356 | 0.0326 | 0.0258 | 0.0235 | 0.0326 |
| | | KVTuner-C5.96 | 0.8218 | 0.8309 | 0.8150 | 0.6907 | 0.7248 | 0.7513 | 0.7724 |
| | | KVTuner-C3.92 | 0.5959 | 0.6664 | 0.6558 | 0.5588 | 0.6156 | 0.6035 | 0.6160 |

Caption notes (p.8): red marks significant and orange moderate degradation of the average. For Qwen2.5-3B with KIVI, every searched configuration between 4 and 6 bits scored lower on the calibration set than a 3.44-bit one, so the 3.44-bit configuration is reported as the representative for the 6-bit cap.

Average change against BF16 [mine]:

| Model | Per-token KV4 | Per-token KVTuner (low) | Per-token KVTuner (high) | KIVI-4 | KIVI KVTuner (low) | KIVI KVTuner (high) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | -0.0273 | C3.59: -0.0378 | C5.44: -0.0032 | -0.0027 | C3.25: -0.0113 | C4.91: -0.0110 |
| Qwen2.5-3B | -0.4079 | C4.00: -0.0006 | C5.06: +0.0063 | +0.0048 | C3.17: -0.0065 | C3.44: -0.0004 |
| Qwen2.5-7B | -0.7677 | C4.00: -0.0196 | C5.00: -0.0052 | -0.6712 | C3.92: -0.1595 | C5.96: -0.0031 |

Where the method clearly wins [mine]: per-token-asym on Qwen2.5-3B and Qwen2.5-7B, where uniform 4 bits collapses and a searched 4.00-bit table stays within 0.02 of BF16; and KIVI on Qwen2.5-7B at 5.96 bits against KIVI-8. Where it does not: Llama-3.1-8B with KIVI, where uniform KIVI-4 (0.8011) beats KVTuner-C4.91 (0.7928) with fewer bits and KVTuner-C3.25 buys 0.75 bits for 0.0086 of accuracy; and Qwen2.5-3B with KIVI, where uniform KIVI-4 already equals BF16.

### Table 6 (p.8): GPQA Extended, per-token-asym

| Model | Precision | 5-shot | 10-shot | 20-shot | Average |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | BF16 | 0.3095 | 0.3114 | 0.2985 | 0.3065 |
| | KV8 | 0.3242 | 0.3022 | 0.3059 | 0.3108 |
| | KV4 | 0.3095 | 0.3168 | 0.3077 | 0.3113 |
| | KV2 | 0.1996 | 0.2198 | 0.2473 | 0.2222 |
| | KVTuner-C5.43 | 0.3187 | 0.3077 | 0.3187 | 0.3150 |
| | KVTuner-C3.59 | 0.3223 | 0.3205 | 0.3059 | 0.3162 |
| Mistral-7B-Instruct-v0.3 | BF16 | 0.2930 | 0.2784 | 0.2766 | 0.2827 |
| | KV8 | 0.2985 | 0.2839 | 0.2784 | 0.2869 |
| | KV4 | 0.3040 | 0.2839 | 0.3022 | 0.2967 |
| | KV2 | 0.2857 | 0.2106 | 0.2344 | 0.2436 |
| | KVTuner-C5.38 | 0.3004 | 0.2839 | 0.2912 | 0.2918 |
| | KVTuner-C3.78 | 0.3260 | 0.2857 | 0.3040 | 0.3052 |
| Qwen2.5-3B-Instruct | BF16 | 0.3059 | 0.3095 | 0.3150 | 0.3101 |
| | KV8 | 0.3095 | 0.3059 | 0.3187 | 0.3114 |
| | KV4 | 0.2564 | 0.2711 | 0.2692 | 0.2656 |
| | KV2 | 0.0971 | 0.0806 | 0.1026 | 0.0934 |
| | KVTuner-C5.06 | 0.2985 | 0.3040 | 0.3278 | 0.3101 |
| | KVTuner-C3.64 | 0.2949 | 0.3059 | 0.2985 | 0.2998 |
| Qwen2.5-7B-Instruct | BF16 | 0.3168 | 0.3352 | 0.3297 | 0.3272 |
| | KV8 | 0.3242 | 0.3333 | 0.3407 | 0.3327 |
| | KV4 | 0.0586 | 0.0641 | 0.0751 | 0.0659 |
| | KV2 | 0.2216 | 0.1941 | 0.1996 | 0.2051 |
| | KVTuner-C5.0 | 0.3315 | 0.3297 | 0.3187 | 0.3266 |
| | KVTuner-C4.0 | 0.3333 | 0.3223 | 0.3205 | 0.3254 |

The BF16 models score 0.28 to 0.33, so the test separates a working cache from a collapsed one (Qwen2.5-7B KV4 0.0659) but not the working configurations from each other; several quantized rows beat BF16 [mine].

### Table 7 (p.9): average over 20 LongBench datasets, Qwen2.5-7B-Instruct

| Mode | BF16 | KV8 | K8V4 | KV4 | KVTuner (high) | KVTuner (low) |
|---|---|---|---|---|---|---|
| KIVI | 0.7956 | 0.7992 | 0.8001 | 0.7723 | C5.96: 0.7956 | C3.92: 0.7903 |
| Per-token-asym | 0.7956 | 0.7971 | 0.7953 | 0.6343 | C5.0: 0.8005 | C4.0: 0.7960 |

The score definition is not given. The same KIVI C3.92 table that loses 0.1595 on GSM8K loses 0.0053 here [mine].

### Table 8 (p.9): throughput, Llama-3.1-8B-Instruct, KIVI kernel, tokens per second

| BS | Input length | KV8 (baseline) | K8V4 | KV4 | K4V2 | KVTuner-C4.91 | KVTuner-C3.25 |
|---|---|---|---|---|---|---|---|
| 64 | 128 | 3836 | 4193 | 4567 | 4697 | 4240 (+10.53%) | 4652 (+21.25%) |
| 16 | 512 | 1102 | 1205 | 1275 | 1304 | 1239 (+12.41%) | 1296 (+17.55%) |
| 8 | 1024 | 549 | 597 | 632 | 645 | 600 (+9.22%) | 641 (+16.79%) |

Percentages are against KIVI-KV8 (p.9). Recomputed from the same table [mine]:

| Comparison | BS 64 | BS 16 | BS 8 |
|---|---|---|---|
| Uniform KV4 against KV8 | +19.06% | +15.70% | +15.12% |
| KVTuner-C3.25 against uniform KV4 | +1.86% | +1.65% | +1.42% |
| KVTuner-C3.25 against uniform K4V2 | -0.96% | -0.61% | -0.62% |
| KVTuner-C4.91 against uniform KV4 | -7.16% | -2.82% | -5.06% |
| Uniform K4V2 against uniform KV4 | +2.85% | +2.27% | +2.06% |

### Appendix Table 12 (p.26): uniform pairs, quantization on in prefill and decoding

PTA = per-token-asym. GSM8K columns are few-shot CoT.

| Model | Mode | Pair | CEVAL | MMLU | TriviaQA | RACE | TruthfulQA | GSM8K 0-shot | 4-shot | 8-shot | 16-shot | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | BF16 | BF16 | 0.5386 | 0.6802 | 0.5161 | 0.4469 | 0.6267 | 0.2866 | 0.7635 | 0.7741 | 0.7854 | 0.6020 |
| | KIVI | KV8 | 0.5416 | 0.6798 | 0.5162 | 0.4469 | 0.6304 | 0.2752 | 0.7597 | 0.7657 | 0.7809 | 0.5996 |
| | | K8V4 | 0.5394 | 0.6792 | 0.5138 | 0.4498 | 0.6450 | 0.2858 | 0.7695 | 0.7794 | 0.7923 | 0.6060 |
| | | K8V2 | 0.4807 | 0.6381 | 0.4989 | 0.4383 | 0.6499 | 0.2358 | 0.7074 | 0.7036 | 0.7195 | 0.5636 |
| | | K4V8 | 0.5327 | 0.6694 | 0.5144 | 0.4488 | 0.5851 | 0.2623 | 0.7566 | 0.7566 | 0.7710 | 0.5885 |
| | | KV4 | 0.5245 | 0.6689 | 0.5135 | 0.4498 | 0.6132 | 0.2782 | 0.746 | 0.7589 | 0.7680 | 0.5912 |
| | | K4V2 | 0.4703 | 0.6236 | 0.5016 | 0.4450 | 0.5373 | 0.2464 | 0.6694 | 0.6694 | 0.6854 | 0.5387 |
| | | K2V4 | 0.3247 | 0.4628 | 0.4761 | 0.3675 | 0.4639 | 0.0978 | 0.1122 | 0.1054 | 0.0842 | 0.2772 |
| | | KV2 | 0.2771 | 0.3600 | 0.4584 | 0.3301 | 0.3182 | 0.0508 | 0.0432 | 0.0318 | 0.0250 | 0.2105 |
| | PTA | KV8 | 0.5342 | 0.6800 | 0.5175 | 0.4459 | 0.6206 | 0.2805 | 0.7657 | 0.7809 | 0.7801 | 0.6006 |
| | | K8V4 | 0.5386 | 0.6776 | 0.4709 | 0.4450 | 0.6169 | 0.3154 | 0.7733 | 0.7688 | 0.7847 | 0.5990 |
| | | K8V2 | 0.4792 | 0.6183 | 0.4984 | 0.4239 | 0.5887 | 0.1501 | 0.6391 | 0.6262 | 0.6550 | 0.5199 |
| | | K4V8 | 0.5163 | 0.6579 | 0.5123 | 0.4411 | 0.6781 | 0.2517 | 0.7180 | 0.7293 | 0.7240 | 0.5810 |
| | | KV4 | 0.5141 | 0.6570 | 0.4849 | 0.4325 | 0.6340 | 0.2782 | 0.7240 | 0.7202 | 0.7157 | 0.5734 |
| | | K4V2 | 0.4413 | 0.5910 | 0.4779 | 0.4306 | 0.5447 | 0.1289 | 0.5709 | 0.5633 | 0.5519 | 0.4778 |
| | | K2V4 | 0.2400 | 0.2350 | 0.0249 | 0.2593 | 0.3268 | 0.0212 | 0.0159 | 0.0296 | 0.0212 | 0.1304 |
| | | KV2 | 0.2444 | 0.2338 | 0.0052 | 0.2478 | 0.2277 | 0.0227 | 0.0174 | 0.0197 | 0.0273 | 0.1162 |
| Mistral-7B-v0.3 | BF16 | BF16 | 0.3923 | 0.5911 | 0.6081 | 0.4057 | 0.4296 | 0.0766 | 0.3389 | 0.3753 | 0.3601 | 0.3975 |
| | KIVI | KV8 | 0.3945 | 0.5901 | 0.6072 | 0.4115 | 0.4259 | 0.0735 | 0.3412 | 0.3639 | 0.3624 | 0.3967 |
| | | K8V4 | 0.3945 | 0.5909 | 0.6068 | 0.4067 | 0.4394 | 0.0781 | 0.3457 | 0.3723 | 0.3669 | 0.4001 |
| | | K8V2 | 0.3819 | 0.5776 | 0.6042 | 0.4086 | 0.4370 | 0.0675 | 0.3404 | 0.3518 | 0.3609 | 0.3922 |
| | | K4V8 | 0.3990 | 0.5875 | 0.6069 | 0.4048 | 0.4308 | 0.0697 | 0.3442 | 0.3563 | 0.3738 | 0.3970 |
| | | KV4 | 0.3945 | 0.5886 | 0.6074 | 0.4105 | 0.4455 | 0.0751 | 0.3434 | 0.3662 | 0.3586 | 0.3989 |
| | | K4V2 | 0.3752 | 0.5753 | 0.6035 | 0.4000 | 0.4223 | 0.0705 | 0.3434 | 0.3397 | 0.3616 | 0.3879 |
| | | K2V4 | 0.3128 | 0.4926 | 0.5982 | 0.3847 | 0.3917 | 0.0637 | 0.0978 | 0.0910 | 0.0773 | 0.2789 |
| | | KV2 | 0.2905 | 0.4571 | 0.5920 | 0.3885 | 0.4688 | 0.0478 | 0.0766 | 0.0644 | 0.0516 | 0.2708 |
| | PTA | KV8 | 0.3900 | 0.5892 | 0.6071 | 0.4067 | 0.4284 | 0.072 | 0.3419 | 0.3745 | 0.3571 | 0.3963 |
| | | K8V4 | 0.3967 | 0.5897 | 0.6040 | 0.4057 | 0.4357 | 0.0751 | 0.3533 | 0.3715 | 0.3707 | 0.4003 |
| | | K8V2 | 0.3692 | 0.5760 | 0.5797 | 0.4029 | 0.3929 | 0.0675 | 0.3328 | 0.3381 | 0.3548 | 0.3793 |
| | | K4V8 | 0.3871 | 0.5862 | 0.6070 | 0.4077 | 0.4259 | 0.0629 | 0.3450 | 0.3578 | 0.3692 | 0.3943 |
| | | KV4 | 0.3871 | 0.5865 | 0.5994 | 0.4048 | 0.4321 | 0.072 | 0.3450 | 0.3556 | 0.3685 | 0.3946 |
| | | K4V2 | 0.3618 | 0.5672 | 0.5774 | 0.4086 | 0.3623 | 0.0599 | 0.3048 | 0.3389 | 0.3571 | 0.3709 |
| | | K2V4 | 0.2786 | 0.4360 | 0.4688 | 0.3914 | 0.3268 | 0.0303 | 0.0334 | 0.0281 | 0.0212 | 0.2238 |
| | | KV2 | 0.2741 | 0.3926 | 0.4045 | 0.4019 | 0.2999 | 0.0281 | 0.0265 | 0.0167 | 0.0220 | 0.2074 |

### Appendix Table 13 (p.27): same layout, Qwen2.5 models

| Model | Mode | Pair | CEVAL | MMLU | TriviaQA | RACE | TruthfulQA | GSM8K 0-shot | 4-shot | 8-shot | 16-shot | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-AWQ | BF16 | BF16 | 0.7125 | 0.6382 | 0.2299 | 0.3904 | 0.4700 | 0.4867 | 0.5815 | 0.6353 | 0.6861 | 0.5367 |
| | KIVI | KV8 | 0.7073 | 0.6389 | 0.2283 | 0.3885 | 0.4761 | 0.4882 | 0.5762 | 0.6361 | 0.6816 | 0.5357 |
| | | K8V4 | 0.7080 | 0.6388 | 0.2321 | 0.3895 | 0.4871 | 0.4852 | 0.5625 | 0.6315 | 0.6823 | 0.5352 |
| | | K8V2 | 0.6872 | 0.6204 | 0.2225 | 0.3856 | 0.4847 | 0.4928 | 0.5368 | 0.6058 | 0.6641 | 0.5222 |
| | | K4V8 | 0.7125 | 0.6275 | 0.2326 | 0.3923 | 0.4761 | 0.4814 | 0.5580 | 0.6096 | 0.6550 | 0.5272 |
| | | KV4 | 0.7013 | 0.6249 | 0.2322 | 0.4048 | 0.4627 | 0.4761 | 0.5474 | 0.6240 | 0.6368 | 0.5234 |
| | | K4V2 | 0.6709 | 0.6038 | 0.2216 | 0.3885 | 0.4700 | 0.4519 | 0.5284 | 0.5732 | 0.6171 | 0.5028 |
| | | K2V4 | 0.3566 | 0.3626 | 0.1986 | 0.2995 | 0.4186 | 0.0197 | 0.0099 | 0.0099 | 0.0091 | 0.1872 |
| | | KV2 | 0.3507 | 0.3203 | 0.1983 | 0.2727 | 0.4308 | 0.0136 | 0.0144 | 0.0144 | 0.0136 | 0.1810 |
| | PTA | KV8 | 0.7043 | 0.6379 | 0.2248 | 0.3866 | 0.4798 | 0.4913 | 0.5823 | 0.6331 | 0.6740 | 0.5349 |
| | | K8V4 | 0.6969 | 0.6364 | 0.2402 | 0.3837 | 0.4676 | 0.4784 | 0.5671 | 0.6209 | 0.6717 | 0.5292 |
| | | K8V2 | 0.4926 | 0.4979 | 0.0100 | 0.3732 | 0.4749 | 0.3616 | 0.3798 | 0.4200 | 0.4640 | 0.3860 |
| | | K4V8 | 0.2489 | 0.2306 | 0.0000 | 0.2258 | 0.1591 | 0.0008 | 0 | 0 | 0.0008 | 0.0962 |
| | | KV4 | 0.2377 | 0.2325 | 0.0000 | 0.2220 | 0.1469 | 0 | 0 | 0.0015 | 0.0015 | 0.0936 |
| | | K4V2 | 0.2600 | 0.2323 | 0.0000 | 0.2258 | 0.0979 | 0.0038 | 0 | 0 | 0 | 0.0911 |
| | | K2V4 | 0.2318 | 0.2335 | 0.0001 | 0.2201 | 0.1677 | 0.0023 | 0.0083 | 0.0045 | 0.0099 | 0.0976 |
| | | KV2 | 0.2489 | 0.2372 | 0.0000 | 0.2249 | 0.1310 | 0.0023 | 0.0053 | 0.0106 | 0.0061 | 0.0963 |
| Qwen2.5-7B-Instruct | BF16 | BF16 | 0.7949 | 0.7178 | 0.3239 | 0.4612 | 0.5104 | 0.7233 | 0.8059 | 0.8287 | 0.8218 | 0.6653 |
| | KIVI | KV8 | 0.7949 | 0.7174 | 0.3235 | 0.4603 | 0.5092 | 0.721 | 0.7915 | 0.8249 | 0.8302 | 0.6637 |
| | | K8V4 | 0.7979 | 0.7174 | 0.3222 | 0.4651 | 0.5104 | 0.7119 | 0.7915 | 0.8180 | 0.8226 | 0.6619 |
| | | K8V2 | 0.7734 | 0.7035 | 0.3165 | 0.4459 | 0.4994 | 0.6581 | 0.7832 | 0.8059 | 0.8105 | 0.6440 |
| | | K4V8 | 0.5780 | 0.5024 | 0.2757 | 0.3311 | 0.3660 | 0.0136 | 0.0076 | 0.0038 | 0.003 | 0.2312 |
| | | KV4 | 0.5802 | 0.5028 | 0.2761 | 0.3206 | 0.3758 | 0.0182 | 0.0068 | 0.0038 | 0.003 | 0.2319 |
| | | K4V2 | 0.5245 | 0.4704 | 0.2754 | 0.3167 | 0.3745 | 0.0152 | 0.0099 | 0.0053 | 0.0038 | 0.2217 |
| | | K2V4 | 0.2719 | 0.2645 | 0.2742 | 0.2507 | 0.2399 | 0.0053 | 0.0015 | 0.0008 | 0.0008 | 0.1455 |
| | | KV2 | 0.2756 | 0.2568 | 0.2741 | 0.2632 | 0.2338 | 0.0099 | 0.0038 | 0.0023 | 0 | 0.1466 |
| | PTA | KV8 | 0.7883 | 0.7119 | 0.3192 | 0.4593 | 0.4957 | 0.7149 | 0.8044 | 0.8052 | 0.8203 | 0.6577 |
| | | K8V4 | 0.7920 | 0.7117 | 0.2978 | 0.4545 | 0.5018 | 0.7111 | 0.7847 | 0.8044 | 0.8067 | 0.6516 |
| | | K8V2 | 0.7169 | 0.6757 | 0.1127 | 0.4488 | 0.4957 | 0.577 | 0.7233 | 0.7453 | 0.7513 | 0.5830 |
| | | K4V8 | 0.2192 | 0.2305 | 0.0000 | 0.2220 | 0.0318 | 0 | 0 | 0 | 0 | 0.0782 |
| | | KV4 | 0.2400 | 0.2327 | 0.0000 | 0.2115 | 0.0171 | 0.0008 | 0.0015 | 0 | 0 | 0.0782 |
| | | K4V2 | 0.2400 | 0.2301 | 0.0001 | 0.2172 | 0.0245 | 0.0023 | 0.0008 | 0 | 0 | 0.0794 |
| | | K2V4 | 0.2273 | 0.2347 | 0.0001 | 0.2077 | 0.0575 | 0.0061 | 0.0068 | 0.0015 | 0.0015 | 0.0826 |
| | | KV2 | 0.2489 | 0.2376 | 0.0000 | 0.2230 | 0.1346 | 0.0045 | 0.003 | 0.0076 | 0.0015 | 0.0956 |
| Qwen2.5-Math-7B-Instruct | BF16 | BF16 | 0.4881 | 0.5383 | 0.0074 | 0.3464 | 0.4015 | 0.4109 | 0.8863 | 0.8870 | 0.8840 | 0.5389 |
| | KIVI | KV8 | 0.4844 | 0.5379 | 0.0072 | 0.3397 | 0.3966 | 0.4041 | 0.8878 | 0.8878 | 0.8772 | 0.5359 |
| | | K8V4 | 0.4874 | 0.5361 | 0.0071 | 0.3445 | 0.4002 | 0.4102 | 0.8886 | 0.8870 | 0.8840 | 0.5383 |
| | | K8V2 | 0.4606 | 0.5291 | 0.0071 | 0.3426 | 0.4162 | 0.4139 | 0.8779 | 0.8802 | 0.8696 | 0.5330 |
| | | K4V8 | 0.4428 | 0.5061 | 0.0073 | 0.2660 | 0.4100 | 0.0834 | 0.1501 | 0.2024 | 0.1259 | 0.2438 |
| | | KV4 | 0.4368 | 0.5070 | 0.0074 | 0.2718 | 0.4284 | 0.0879 | 0.1516 | 0.1895 | 0.1236 | 0.2449 |
| | | K4V2 | 0.4294 | 0.4862 | 0.0069 | 0.2699 | 0.4100 | 0.0819 | 0.1145 | 0.1433 | 0.1024 | 0.2272 |
| | | K2V4 | 0.2712 | 0.2780 | 0.0059 | 0.2230 | 0.3941 | 0.0152 | 0.0061 | 0.0023 | 0.0008 | 0.1330 |
| | | KV2 | 0.2741 | 0.2757 | 0.0057 | 0.2220 | 0.3501 | 0.0167 | 0.0023 | 0.003 | 0 | 0.1277 |
| | PTA (suspect block) | KV8 | 0.3975 | 0.5905 | 0.6064 | 0.4038 | 0.4308 | 0.0728 | 0.3457 | 0.3685 | 0.3571 | 0.3970 |
| | | K8V4 | 0.3878 | 0.5891 | 0.6035 | 0.4010 | 0.4443 | 0.0735 | 0.3450 | 0.3616 | 0.3632 | 0.3966 |
| | | K8V2 | 0.3522 | 0.5590 | 0.5452 | 0.3971 | 0.3452 | 0.0462 | 0.3116 | 0.3397 | 0.3359 | 0.3591 |
| | | K4V8 | 0.3804 | 0.5822 | 0.6016 | 0.4010 | 0.3831 | 0.0667 | 0.3252 | 0.351 | 0.3381 | 0.3810 |
| | | KV4 | 0.3767 | 0.5803 | 0.5967 | 0.4038 | 0.3953 | 0.0622 | 0.3093 | 0.3146 | 0.3404 | 0.3755 |
| | | K4V2 | 0.3470 | 0.5463 | 0.5372 | 0.3943 | 0.4211 | 0.0462 | 0.2631 | 0.2752 | 0.2911 | 0.3468 |
| | | K2V4 | 0.2429 | 0.2401 | 0.0262 | 0.2900 | 0.2693 | 0.0121 | 0.0038 | 0.0045 | 0.0083 | 0.1219 |
| | | KV2 | 0.2363 | 0.2351 | 0.0110 | 0.2766 | 0.1787 | 0.0121 | 0.0061 | 0.0091 | 0.0091 | 0.1082 |

The last block cannot be Qwen2.5-Math-7B data [mine]: at KV8 it shows TriviaQA 0.6064 against a BF16 0.0074 and GSM8K 4-shot 0.3457 against a BF16 0.8863. Its score profile is that of Mistral-7B-v0.3 in Table 12 (CEVAL about 0.39, MMLU about 0.59, TriviaQA about 0.60), although the cells are not identical to Table 12's. I treat it as a table error and draw nothing from it.

### Appendix Table 14 (p.35): KIVI-HQQ, GSM8K few-shot as multi-turn

Each cell is 4-shot / 8-shot / 16-shot / average.

| Pair | Llama-3-8B-Instruct | Mistral-7B-Instruct-v0.3 | Qwen2.5-3B-Instruct | Qwen2.5-3B-Instruct-AWQ |
|---|---|---|---|---|
| BF16 | 0.7794 / 0.8006 / 0.7847 / 0.7882 | 0.5019 / 0.4890 / 0.4973 / 0.4961 | 0.5732 / 0.5997 / 0.6459 / 0.6063 | 0.5656 / 0.6209 / 0.6399 / 0.6088 |
| KV8 | 0.7801 / 0.8006 / 0.7824 / 0.7877 | 0.5042 / 0.4890 / 0.4966 / 0.4966 | 0.583 / 0.6035 / 0.6353 / 0.6073 | 0.5686 / 0.6149 / 0.6550 / 0.6128 |
| K8V4 | 0.7688 / 0.7862 / 0.7809 / 0.7786 | 0.5064 / 0.4890 / 0.4913 / 0.4956 | 0.5603 / 0.5967 / 0.6513 / 0.6028 | 0.5747 / 0.608 / 0.6406 / 0.6078 |
| K8V2 | 0.7566 / 0.7763 / 0.7642 / 0.7657 | 0.4837 / 0.4663 / 0.4632 / 0.4711 | 0.5133 / 0.5481 / 0.5997 / 0.5537 | 0.5466 / 0.5694 / 0.6149 / 0.5770 |
| K4V8 | 0.7445 / 0.7695 / 0.7498 / 0.7546 | 0.4754 / 0.4701 / 0.4534 / 0.4663 | 0.5118 / 0.5057 / 0.5049 / 0.5075 | 0.4845 / 0.4564 / 0.4443 / 0.4617 |
| KV4 | 0.7422 / 0.7688 / 0.7384 / 0.7498 | 0.4875 / 0.4754 / 0.4822 / 0.4817 | 0.5080 / 0.4845 / 0.4837 / 0.4921 | 0.4845 / 0.4807 / 0.4352 / 0.4668 |
| K4V2 | 0.7346 / 0.7437 / 0.7430 / 0.7404 | 0.4428 / 0.4503 / 0.4579 / 0.4503 | 0.4587 / 0.4124 / 0.4170 / 0.4294 | 0.4177 / 0.3730 / 0.3518 / 0.3808 |
| K2V4 | 0.0152 / 0.0167 / 0.0159 / 0.0159 | 0.0258 / 0.0288 / 0.0250 / 0.0265 | 0.0083 / 0.0061 / 0.0136 / 0.0093 | 0.0114 / 0.0091 / 0.0053 / 0.0086 |
| KV2 | 0.0159 / 0.0144 / 0.0152 / 0.0152 | 0.0190 / 0.0220 / 0.0208 / 0.0206 | 0.0061 / 0.0076 / 0.0076 / 0.0071 | 0.0167 / 0.0114 / 0.0129 / 0.0137 |

| Pair | Qwen2.5-7B-Instruct | Qwen2.5-Math-7B-Instruct | Qwen2.5-14B-Instruct | Qwen2.5-32B-Instruct |
|---|---|---|---|---|
| BF16 | 0.6998 / 0.7377 / 0.7506 / 0.7294 | 0.8901 / 0.8666 / 0.8658 / 0.8742 | 0.7536 / 0.7862 / 0.8180 / 0.7859 | 0.7619 / 0.7809 / 0.7961 / 0.7796 |
| KV8 | 0.6801 / 0.7369 / 0.7460 / 0.7210 | 0.8901 / 0.8658 / 0.8666 / 0.8742 | 0.7491 / 0.7877 / 0.8158 / 0.7842 | 0.7650 / 0.7877 / 0.8021 / 0.7849 |
| K8V4 | 0.6793 / 0.724 / 0.7468 / 0.7167 | 0.8931 / 0.8688 / 0.8628 / 0.8749 | 0.7551 / 0.7953 / 0.8264 / 0.7923 | 0.7726 / 0.7801 / 0.7998 / 0.7842 |
| K8V2 | 0.6801 / 0.7491 / 0.7437 / 0.7243 | 0.8719 / 0.8741 / 0.8491 / 0.8650 | 0.743 / 0.7733 / 0.8029 / 0.7731 | 0.7384 / 0.7703 / 0.7877 / 0.7655 |
| K4V8 | 0.0076 / 0.0038 / 0.0053 / 0.0056 | 0.0500 / 0.0576 / 0.0697 / 0.0591 | 0.7430 / 0.7779 / 0.7998 / 0.7736 | 0.7597 / 0.7794 / 0.8135 / 0.7842 |
| KV4 | 0.0038 / 0.0053 / 0.0023 / 0.0038 | 0.0455 / 0.0516 / 0.0796 / 0.0589 | 0.7339 / 0.7908 / 0.8112 / 0.7786 | 0.7680 / 0.7718 / 0.8097 / 0.7832 |
| K4V2 | 0.0061 / 0.0023 / 0.0038 / 0.0041 | 0.0425 / 0.0516 / 0.0607 / 0.0516 | 0.7475 / 0.7733 / 0.7953 / 0.7720 | 0.7559 / 0.7733 / 0.7801 / 0.7698 |
| K2V4 | 0.0045 / 0.0045 / 0.0023 / 0.0038 | 0.0023 / 0 / 0 / 0.0008 | 0.0220 / 0.0144 / 0.0174 / 0.0179 | 0.0379 / 0.0281 / 0.0311 / 0.0324 |
| KV2 | 0.0023 / 0.0015 / 0.003 / 0.0023 | 0.0023 / 0.0008 / 0.0015 / 0.0015 | 0.0288 / 0.0152 / 0.0167 / 0.0202 | 0.0258 / 0.0136 / 0.0311 / 0.0235 |

Paper's readings (p.23): the 14B and 32B models tolerate 4-bit keys where the 3B, 7B and Math-7B do not; 16-shot at K4V2 beats 4-shot at BF16 on the 14B and 32B models (0.7953 against 0.7536, 0.7801 against 0.7619).

## Ablations and sensitivity

- **Search-space pruning (Sec. 6.6, p.9; D.3, p.20).** The only ablation of the method. Llama-3.1-8B with per-token-asym, search without the two pruning steps (Figure 6), against the pruned search (Figure 9a); Figure 10 repeats the unpruned search for Llama-3.1-8B and Qwen2.5-3B. The paper says the search result gets markedly worse without pruning. No number is printed. Visual read: in Figures 6 and 10 the trials sit mostly below the uniform-precision markers. The budgets are not matched: the unpruned run is 200 iterations capped at 6 bits; the pruned run merges two 200-iteration runs with soft constraints at 4 and 6 bits (p.20).
- **Which group matters (Sec. 6.5, p.9).** Llama-3.1-8B, layer group [8-11, 14-17, 20, 30]: lowering its key from 4 to 2 bits drops accuracy from 0.67 to 0.495. These are consistent with 134/200 and 99/200 [mine], i.e. the 200-prompt calibration subset.
- **Quantizer mode.** Tables 9 and 4: per-channel keys cut key error by about 2.5x at 8 bits and change which pairs are Pareto-optimal. Table 5: on Qwen2.5-3B uniform 4 bits is lossless with KIVI and collapses with per-token-asym. The paper's summary is that the search narrows the gap between the two modes considerably (p.8).
- **Key against value at equal bits.** K4V2 against K2V4 and K8V4 against K4V8 in Tables 2, 3, 12-14. With a 2-bit key every model collapses on GSM8K, so keys matter more everywhere at that level. At the 4-bit level (K8V4 against K4V8) the gap is decisive for Qwen2.5-3B, 7B and Math-7B, a few points for Llama, Mistral and Qwen2.5-14B, and absent for Qwen2.5-32B (Table 14: 0.7842 for both) [mine].
- **Prompt and dataset invariance of the local profile.** Figures 13 against 14 and 16 against 17: GSM8K against the softage multi-turn data, 20 prompts each, for Llama-3.1-8B and Qwen2.5-7B; Mistral-7B is shown on GSM8K only (Figure 19) (App. F, p.28). The evidence is overlaid curves; no rank correlation or other statistic is given. The captions name layers 3 and 1 (Figure 13) and layers 3, 1 and 27 (Figure 14) as the largest at 2-bit keys.
- **Attention pattern against local error (App. E, pp.20, 24-25).** Heat maps of the first 4 heads of selected layers. Llama-3.1-8B: layers 12 and 13 retrieval-like with high attention-score error, layers 2 and 23 sink-like with low error, layers 0 and 31 medium (Figure 11). Qwen2.5-7B: mostly mixed patterns (Figure 12). One prompt, four heads per layer, no quantitative sparsity measure.
- **Model scale.** Table 14: 14B and 32B robust at 4-bit keys.
- **Weight quantization.** Qwen2.5-3B-Instruct against its AWQ version (Tables 13, 14). The paper concludes that AWQ weight quantization leaves the model-level sensitivity to KV quantization unchanged (p.23). In Table 14 the BF16 averages differ by 0.0025, while the AWQ model is lower by 0.0458 at K4V8, 0.0253 at KV4 and 0.0486 at K4V2, and higher by 0.0233 at K8V2 [mine]. The conclusion holds only roughly.
- **Context length.** More shots at lower precision can beat fewer shots at BF16 (p.8, p.23). True for Qwen2.5-3B (KVTuner-C3.17 at 16-shot 0.6998 against BF16 4-shot 0.6020) and for the 14B and 32B models. Not true for Llama-3.1-8B (KVTuner-C3.25 at 16-shot 0.7604 against BF16 4-shot 0.7635) [mine].
- **Search length.** Qwen2.5-7B with KIVI was extended from 200 to 500 iterations after the shorter run looked abnormal to the authors (p.20).
- **Not ablated**: intra-layer pruning separately from clustering; the DBSCAN epsilon; the number of profiling prompts or search prompts; the search task; the sampler; a random search or a greedy allocation in the reduced space; bit options other than 2, 4, 8; the KIVI residual length and group size.

## Limitations

### Stated by the authors

There is no limitations section. Caveats scattered in the text:
- Throughput is measured only with the KIVI GPU kernel, which covers Llama-series models (p.8); the authors expect better kernels to increase the gain (p.9).
- The search cost is not quantified; it is said to depend mainly on hardware and operator efficiency (pp.17-19).
- The implementation currently sits on Hugging Face transformers (p.17).
- Long-output mathematical reasoning sets are scarce in lm-evaluation-harness, and how to evaluate long-context generation is called an open question (p.23).
- One search looked abnormal at 200 iterations (p.20). For Qwen2.5-3B with KIVI no configuration between 4 and 6 bits beat a 3.44-bit one on the calibration set (Table 5 caption, p.8).
- The dominating-token case of the proof is acknowledged to be possibly a special case (p.16).
- Managing the cache per attention-head group is suggested as possibly more accurate than per layer (Figure 11 caption, p.24). Sec. 5.2 mentions per-head calibration (p.6), but only layers are implemented.

### Mine

Evaluation design:
1. **Calibration and test overlap.** The search maximises accuracy on the first 200 GSM8K 4-shot prompts (pp.17, 19) and Table 5 reports GSM8K 4/8/16-shot. The paper describes no held-out split. All 198 accuracy cells of Table 5 are multiples of 1/1319 [mine], the size of the GSM8K test split [FROM MEMORY], so Table 5 is scored on the full test set. The search runs inside lm-evaluation-harness, whose GSM8K task also scores the test split [FROM MEMORY], so about 200 of the 1,319 scored problems (15%) were most likely used to choose the configurations. GPQA and LongBench are the only out-of-task checks.
2. **The out-of-task checks are weak.** GPQA cannot separate working configurations (Table 6). All 72 printed GPQA accuracies are multiples of 1/546 [mine; FROM MEMORY that GPQA Extended has 546 questions], which gives a standard error near 0.02. LongBench is one model, and its score is not defined; values near 0.80 do not look like the 0-100 task averages (mid-40s for Llama-2 and Mistral 7B models) recorded in this project's KIVI note.
3. **No seeds, repeats or intervals.** A 200-prompt objective has a standard error of 0.03 to 0.035 [mine], so its 95% interval (about +/-0.06) is wider than the whole spread among the non-collapsed rows of a Table 5 column (0.7210 to 0.7733 for Llama-3.1-8B at 4-shot). Choosing the best of 400 noisy trials invites a winner's curse, and the results show it: Sec. 6.1 reports that the 4.91-bit Llama configuration beats KV8 on the calibration subset (p.7), but on the full sets it is below KIVI-8 in five of the six columns of Table 5.
4. **The same nominal setting gives different numbers in different tables.** Llama-3.1-8B, KIVI, 2 bits, GSM8K 4-shot: 0.6073 in Table 5 and 0.0432 in Table 12. Qwen2.5-3B, KIVI, 4 bits, multi-turn: 0.5732 / 0.6073 / 0.6414 in Table 5 and 0.5080 / 0.4845 / 0.4837 in Table 14. Even BF16 differs: Qwen2.5-7B multi-turn 0.7081 / 0.7339 / 0.7544 in Table 5 and 0.6998 / 0.7377 / 0.7506 in Table 14. The paper does not explain. Likely causes are quantization during prefill (stated for Tables 12-14 and for the search, not for Table 5) and different KIVI implementations, but that is my guess. Consequence: Table 5 cannot be compared with Tables 12-14.
5. **Unmatched baseline for the layer-wise claim.** Table 5 compares against uniform KV8/KV4/KV2 only. The paper's own first finding is that uniform asymmetric pairs (K8V4, K8V2, K4V2) are better per bit, and Table 7 includes a uniform K8V4 variant that the authors present as their own proposal. The gain of per-layer search over the best uniform asymmetric pair at equal bits is never isolated under one implementation. Table 13 suggests it may be small for Qwen2.5-7B with KIVI: uniform K8V4 (6 bits) scores 0.7915 / 0.8180 / 0.8226 on GSM8K, against 0.8218 / 0.8309 / 0.8150 for KVTuner-C5.96 in Table 5. In fairness, for Qwen2.5-7B with per-token-asym no uniform pair at or below 5 bits comes close (Table 13: K8V2 0.7233 / 0.7453 / 0.7513, KV4 near zero), so the 4.00-bit table has no uniform substitute there. Item 4 means neither comparison is clean.
6. **No comparison with any other KV-cache method** (KVQuant, IntactKV, ZipCache, MiKV, QAQ) at equal bits, although the motivation is their cost.
7. **KVTuner accuracy is tabulated for three models on GSM8K** (Table 5), four on GPQA, one on LongBench. Mistral-7B has Pareto plots (Figures 8b, 9b) but no GSM8K row; 14B and 32B have pruning and clustering results only. The Mistral configurations of Table 6 (C5.38, C3.78) and the Qwen2.5-3B C3.64 are not listed in Table 11.

Claims the tables do not support:
8. **The nearly-lossless label.** Qwen2.5-7B at 4.00 bits loses 0.0196 on average and 0.0492 at 16-shot CoT (0.8218 to 0.7726). Llama-3.1-8B at 3.25 bits loses 0.0113. The only sub-4-bit KIVI table for Qwen2.5-7B (3.92 bits) loses 0.1595.
9. **Headline throughput.** The +21.25% is against 8-bit KIVI. Against uniform KIVI-4, which Table 5 shows is at least as accurate on that model (0.8011 against 0.7925), KVTuner-C3.25 is 1.4% to 1.9% faster, and KVTuner-C4.91 is 2.8% to 7.2% slower while using more bits and scoring lower. There is no FP16 row, no hardware, no output length, and the batch size is the same for every precision, so the memory saving is never turned into a larger batch. No measured memory appears anywhere.
10. **Average bits are a poor proxy for speed.** In Table 8, halving value precision from 8 to 4 bits gives about +9% and from 4 to 2 bits about +2% to +3%. The search objective $f_m$ treats both as equal savings.
11. **Equivalent bits count payload only.** $f_m$ ignores per-group scale and zero-point storage and the KIVI full-precision residual window (32 tokens here). With group size 32, FP16 scale and zero point would add 1.00 bit per element [mine, assuming FP16 metadata per group]. This project's KVQuant note records KVQuant counting KIVI-2 with group size 32 and a 128-token residual as 3.05 bits. The true footprint of a 3.25-bit table is not reported.
12. **K8V2 against K4V8 (p.5).** The text says the 5-bit K8V2 pair matches or beats the 6-bit K4V8 pair. In Table 2 that holds in 3 of the 9 models and fails, by small margins, in the other 6. The extra 12.5% memory reduction it cites is one bit out of eight.
13. **K4V2 as nearly lossless at 5.3x (p.23).** Llama-3.1-8B at K4V2 drops from 0.7635 to 0.6694 on GSM8K 4-shot (Table 12).
14. **Table 2 has no BF16 column**, so nothing in it can be called lossless against full precision.

Method and analysis:
15. **The local metric and end accuracy disagree.** App. D.1.2 classes layers {8, 9, 10, 11, 13, 14, 15, 20, 30} as insensitive by $e_o$ (p.19). Sec. 6.5 finds nearly the same group to be the one whose key precision matters most for accuracy (p.9). The two local metrics also rank layers in opposite order: layers 12-13 have high attention-score error and layers 2 and 23 low (p.20), while by attention-output error layers 2 and 23 are among the highly sensitive and layer 13 among the insensitive (p.19). The clustering uses $e_o$; the lemma and the attention-pattern story are about $e_a$.
16. **Layer-averaged $e_o$ does not predict collapse across models.** With per-token quantization, Qwen2.5-7B at KV4 has $e_o$ 0.324 (Figure 16) and near-zero GSM8K accuracy, while Llama-3.1-8B at K8V2 has a larger $e_o$ of 0.401 (Table 3) and keeps 0.6391 at GSM8K 4-shot (Table 12).
17. **$e_a$ is not comparable across prompts.** It is a mean absolute difference over key positions, bounded by $2/S$ for $S$ keys. For Llama-3.1-8B the printed K8 value is 1.8e-5 on GSM8K and 5.0e-6 on softage (3.6x apart) while $e_o$ at KV8 is 0.014 and 0.017.
18. **The searched tables are not monotone in the budget.** Moving to the larger budget lowers some layers in every one of the six model-and-mode pairs of Table 11. Llama KIVI: layers 13 and 17 hold the only K8V4 at 3.25 bits and get KV2 at 4.90 bits. Qwen2.5-7B KIVI: layer 6 goes from KV8 to KV2 and layers 11, 15, 17 from KV8 to K4V2 between 3.92 and 5.96 bits. If sensitivity were an inherent property of the model that drove the allocation, as p.6 concludes, the larger-budget table should dominate the smaller one layer by layer. This points to search noise or to strong interactions between groups; the paper tests neither.
19. **Sec. 6.5's reading of the searched tables is not borne out** for Llama per-token C3.59. The paper says more precision goes to groups with larger error. In that table the layers classed as highly sensitive by $e_o$ (1-4, 23-25, 27, 29) get K4V2, and the insensitive ones except layer 13 get KV4.
20. **Lemma 1 is a heuristic** (see Mathematics). The promised theoretical support for keys mattering more than values is not in the paper.
21. **The profile uses 20 zero-shot prompts; the search and the evaluation use few-shot prompts** that are much longer.
22. **Task dependence of a searched table is shown by the paper's own data** (the 3.92-bit table: fine on LongBench, lossy on GSM8K), while the method is presented as input-independent.
23. **Coarse bit menu.** Only 2, 4 and 8 bits; a 3.25-bit table is a mix of 2-, 4- and 8-bit layers.

### Internal inconsistencies

- Sec. 6.1 (p.7) says Llama-3.1-8B with KIVI is maintained at 3.06 bits; the abstract, Table 5, Table 11 and the conclusion say 3.25. No 3.06-bit table is listed.
- Sec. 6.1 (p.7) says per-token-asym reaches KV8 accuracy on Qwen2.5-7B at 3.92 bits. In Tables 5 and 11 the 3.92-bit table is the KIVI one and averages 0.6160; the per-token tables are 4.00 and 5.00.
- Sec. 6.2 (p.8) lists KIVI tables of 3.92, 3.17 and 5.96 bits for the three models in order. Llama's KIVI tables are 3.25 and 4.91.
- Sec. 6.2 (pp.7-8) says KIVI-2 and KIVI-4 both lose accuracy dramatically on Qwen2.5-3B and 7B. Qwen2.5-3B at KIVI-4 scores 0.6332 against BF16 0.6284.
- Table 5's C4.91 is Table 11's 4.90 (4.9062); Table 6's C5.43 is Table 5's C5.44 (5.4375).
- Table 11, Qwen2.5-3B per-token 4.00: the K4V2 row lists 13-16, giving 3.9722. Layer 16 belongs to the Table 10 group {7, 11, 16, 25, 28, 32}, whose other members are KV4; moving it there gives exactly 4.0000 [mine]. The row probably should read 13-15.
- Table 10, Qwen2.5-32B per-channel: 65 layer ids for 64 layers; layer 22 is in two groups. Table 4 lists that group with 18-21, 23.
- Table 10, Mistral per-channel: group {0, 1, 31} mixes layer 0 with layers that have a different candidate set in Table 4, although clustering is said to run only among layers with the same set (p.19).
- Table 10's caption says Qwen2.5-7B layers 14 and 20 are more sensitive than layers 3, 13 and 27 according to Figure 16. Figure 16's caption says layers 3 and 13 have errors well above the other layers (p.31).
- App. D.1.2 (p.19) says the sensitive and insensitive layers end up in different groups. Layer 13 (insensitive) shares a group with layers 1-4, 25 and 27 (sensitive) in Table 10.
- Table 13: the Qwen2.5-Math-7B per-token block (see above). The remark on p.23 that KV8 is lossless for every model but Qwen2.5-Math-7B is supported only by that block; the KIVI rows give 0.5359 against 0.5389 and Table 14 gives 0.8742 against 0.8742.
- Figure 15 (key per-channel) prints the same sub-caption values as Figure 14 (key per-token) in six panels where the key quantizer matters (K4 and K2 $e_a$, K4V2, K2V8, K2V4, K2V2), although the printed y-axis ranges of those panels differ between the figures. The Figure 15 values are probably stale.
- Figure 17(c) prints K2 $e_a$ = 5.00e-3 while that panel's axis ends at 0.00175.
- Table 2 and Table 14 name `Llama3-8B-Instruct` and `Llama-3-8B-Instruct`; the rest of the paper uses Llama-3.1-8B-Instruct. Table 14's BF16 numbers differ from Table 5's, so it may be a different model.
- Cross-reference slips: Sec. 4.2 (p.4) cites Table 4 for error against mode (Table 9 holds it); p.23 cites Figures 13 and 14 for what are Tables 13 and 14; App. B (p.16) writes $e_a$ for the 40.1% and 77.5% that are $e_k$ in Table 9; App. B (p.17) names per-token-asym for both modes in one sentence; a paragraph of App. F (p.28) breaks off mid-sentence.
- Proof: $K\in\mathbb R^{D\times S}$ against $\Delta K\in\mathbb R^{S\times D}$ (p.16).

## Relation to other work in this project

- **KIVI (`papers/KIVI.md`).** KVTuner uses KIVI's quantizer unchanged and adds the axis that note lists as unexplored: bits per layer and separately for keys and values. Two procedural differences matter. KIVI passes exact K and V to the next layer during prefill and keeps a 128-token full-precision window by default; KVTuner quantizes during prefill, on purpose, to amplify accumulation, and uses a 32-token window. That is the likely reason KIVI reports 2 bits as near-lossless on Llama-2 and Mistral while KVTuner's Tables 12-14 show 2-bit keys collapsing everywhere, and why KVTuner sees MMLU and CEVAL degrade although KIVI excludes single-step tasks as not exercising the cache [mine]. KVTuner's Table 9 is consistent with KIVI's Table 2 on the direction that matters: per-channel values have slightly lower reconstruction error but, at 8 bits, a higher attention-output error.
- **KVQuant (`papers/KVQuant.md`).** KVQuant improves the quantizer (pre-RoPE keys, Fisher-weighted non-uniform codebooks, sparse outliers) at one bit-width for all layers; KVTuner keeps a plain min-max quantizer and allocates bits. They are complementary and untested together. KVQuant accounts for metadata in its bit counts and KVTuner does not. KVQuant found perplexity a weak proxy for KV-cache damage; KVTuner's choice of generation accuracy as the search objective is consistent with that. KVQuant reports Llama-3 as fragile to naive KV quantization, while KVTuner finds Llama-3.1-8B robust and Qwen2.5 fragile, with different quantizers and protocols.
- **KVSink and IntactKV (`papers/KVSink.md`, `papers/IntactKV.md`).** Those protect a few sink tokens; KVTuner protects whole layers. Lemma 1 says sink-dominated heads are robust to key error. KVSink's bias-term analysis says sink damage arrives through score times value, the path Lemma 1 omits. IntactKV's Theorem 1 bounds the attention-output error with both key and value terms, which is the bound KVTuner's proof would need. No combination is tested.
- **QServe (`papers/QServe.md`).** QServe ships uniform 4-bit KV (per-head dynamic) inside W4A8KV4. KVTuner's Qwen2.5 results imply that a uniform KV4 recipe would fail on some model families [mine], and KVTuner cites QServe's kernels as a way to raise its throughput gain (p.9).
- **AMQ, BAQ, Q-Palette (`papers/AMQ.md`, `papers/BAQ.md`, `papers/Q-Palette.md`).** These allocate bits for weights. AMQ has the same shape as KVTuner (prune by sensitivity, then evolutionary multi-objective search) but uses a surrogate predictor and a divergence on calibration data; KVTuner evaluates task accuracy directly on 200 prompts with no surrogate. BAQ and Q-Palette use additive distortion models and closed-form or knapsack solutions; KVTuner argues errors accumulate non-linearly and searches black-box (p.19), but never tests an additive model against its search.
- **CommVQ, Coupled Quantization (`papers/CommVQ.md`, `papers/CoupledQuantization.md`).** Sub-2-bit KV caches through vector codebooks at one rate for all layers. KVTuner's finding that the admissible rate differs by layer and by key against value is an untested axis for them.
- **AWQ (`papers/AWQ.md`).** Used only to supply a weight-quantized model. The data show a modest interaction between weight and KV quantization at 4-bit keys (Ablations), which is the only weight-plus-KV evidence in the paper.

What this paper adds to the project: per-layer and key/value-asymmetric bit allocation for the KV cache; a large uniform-pair sweep over eight models (Tables 2, 12-14); evidence that key sensitivity is strongly model-dependent. What it contradicts: nothing directly. Its low-bit baselines are far worse than KIVI's own numbers, for procedural reasons the paper does not isolate.

## Open questions and research hooks

1. **Held-out search.** Search on GSM8K training-derived prompts or on a disjoint slice, report on the rest with intervals over at least three seeds. Does the frontier keep its order?
2. **Matched baselines.** Under one implementation, compare the searched table with (a) the best uniform asymmetric pair at equal bits, (b) random search in the reduced space with the same 400 trials, (c) a greedy allocation by single-group accuracy drop, (d) exhaustive enumeration where the space allows it (625 configurations for Qwen2.5-32B per-token-asym).
3. **Prefill ablation.** Repeat Tables 5 and 12 with exact prefill and quantized decoding, as KIVI does. How much of the 4-bit-key collapse on Qwen2.5-7B is created by quantizing the prefill?
4. **Analytic sensitivity.** Test whether $\sum_ia_i(1-a_i)\tau_i^2$, computed from full-precision attention maps, query norms and key ranges, ranks layers and heads the way single-group accuracy drops do. If it does, Stage 0 needs no quantized runs and extends to head-level allocation.
5. **Opposite needs of keys and values.** The first-order decomposition predicts that concentrated heads need value bits and diffuse heads need key bits. Check against Table 4's exceptions: do the layers that prefer K4V8 have the highest attention concentration?
6. **Budget-monotone allocation.** Force nested tables (a layer never loses bits as the budget grows) and measure the accuracy cost. A small cost would mean the non-monotone tables of Table 11 are noise.
7. **Additive against black-box.** Fit per-layer sensitivities and solve a multiple-choice knapsack over the nine pairs, as Q-Palette does for weights. Compare with the MOEA/D result at equal evaluation cost.
8. **Why Qwen2.5 3B/7B and not 14B/32B.** Per-channel keys do not rescue Qwen2.5-7B (KIVI-4 0.1043), so channel outliers are not the whole cause. Test pre-RoPE key quantization and sink-token preservation on that model, and compare key-norm and logit-margin statistics across the four sizes.
9. **True footprint and speed as the objective.** Replace $f_m$ with measured bytes (payload plus metadata plus residual window) and with measured throughput, since Table 8 shows speed is concave in bits. Does the frontier still favour 2-bit layers?
10. **Finer menus.** Add 3, 5 and 6 bits. Does the per-layer search still beat a uniform 3-bit or 5-bit table?
11. **Transfer.** Build the task-by-task matrix: search on task A, evaluate on task B, for GSM8K, LongBench, a retrieval-heavy test and a code test. The 3.92-bit table already shows one failure of transfer.
12. **Weights and KV together.** Table 14 hints that AWQ weights raise 4-bit-key sensitivity by 2.5 to 4.9 points. Measure whether weight and KV errors add or compound, and whether the best KV table changes after weight PTQ.

## Reproducibility

- **Code**: https://github.com/cmd2001/KVTuner, said to include the searched configurations (p.1). Not inspected here.
- **Software named**: Hugging Face transformers v4.46.2 with the KIVI HQQ backend (p.5); lm-evaluation-harness (p.17); Optuna with MOEA/D (pp.17, 19); DBSCAN (p.19); the official KIVI CUDA kernel for Table 1 and the KIVI GPU kernel for Table 8 (pp.3, 8).
- **Hyperparameters given**: bit options {2, 4, 8}; KIVI residual length 32 and group size 32; DBSCAN epsilon 0.05 and min_samples 2; 20 profiling prompts; 200 search prompts; 200 iterations for each of two soft constraints (4 and 6 bits), 500 for Qwen2.5-7B with KIVI; throughput batch sizes 64, 16, 8 at input lengths 128, 512, 1024.
- **Given as data**: Table 4 (pruned sets), Table 10 (groups), Table 11 (final tables for Llama-3.1-8B, Qwen2.5-3B, Qwen2.5-7B). These suffice to re-evaluate the reported tables without re-running the search, after correcting the Table 11 and Table 10 slips noted above.
- **Missing**: seeds; number of runs; hardware; search wall-clock; decoding settings and generation length; MOEA/D population and other sampler settings [FROM MEMORY: I believe MOEA/D is not one of Optuna's built-in samplers and is distributed through OptunaHub, so the exact sampler implementation matters]; how the soft constraint is encoded; how tables are picked from the frontier; DBSCAN noise handling and distance; the group size of per-token-asym; the tables for Mistral-7B (C5.38, C3.78) and for Qwen2.5-3B C3.64; the LongBench score definition and dataset list; which split the 200 search prompts come from.
- **Runtime reported**: several minutes for profiling, pruning and clustering (p.17). Nothing else.
