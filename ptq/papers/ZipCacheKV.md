# ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification

- **Title check (p.1)**: page 1 carries exactly the title used as the heading of this note. It matches the paper named for this note and the file name `ZipCacheKV.pdf`.
- **PDF**: `ptq/inbox/pdf/ZipCacheKV.pdf` (15 pages)
- **Authors (p.1)**: Yefei He (1), Luoming Zhang (1), Weijia Wu (2), Jing Liu (3), Hong Zhou (1, corresponding), Bohan Zhuang (1, 3, corresponding)
- **Affiliations (p.1)**: (1) Zhejiang University, China; (2) National University of Singapore, Singapore; (3) ZIP Lab, Monash University, Australia
- **Venue / status (p.1 footer)**: marked as a preprint under review; no venue printed. [FROM MEMORY] Later published at NeurIPS 2024; this PDF does not say so.
- **arXiv stamp (p.1 margin)**: arXiv:2405.14256v1 [cs.LG], 23 May 2024
- **Code**: none. No repository link appears anywhere in pp.1-15. [FROM MEMORY] A public repository exists at https://github.com/ThisisBillhe/ZipCache; not checked against this PDF.
- **Scope note for this project**: this is KV-cache (cached activation) quantization, not weight PTQ. Weights are not quantized (the PDF never states their precision; FP16 is its label for the uncompressed cache). There is no calibration set, no reconstruction objective and no perplexity result. It matters here for (a) honest accounting of quantization-parameter overhead, (b) token-level mixed precision at 4 and 2 bits, (c) an attention-based saliency statistic that can be read as a first-order error weight.

## Read coverage

- 15 pages, all read in full: main text pp.1-10 (Sections 1-6 and the Limitations paragraph), references pp.10-12 (46 entries, read to resolve which method each citation number is), Appendix A-C pp.13-15 (Eqs. A-C, Algorithms 1-3, Tables A and B). Nothing skimmed.
- Read from both sources: the page-marked text for prose, and the rendered PDF chunks for all five page ranges (p001-003 to p013-015) for every equation (1-9, A-C), table (1-3, A, B), algorithm box (1-3) and figure (1-6). Equations and tables below were transcribed from the rendered pages; the text layer garbles Eqs. 5, 6, 8 and the Appendix A fractions.
- Figures 1, 2(a), 3(c) and 6 are raster images inside the PDF. I extracted them at native resolution to read their printed labels. The percentage labels on the Figure 6 bars are printed in the figure and are quoted below.
- Not recovered, by rule or by necessity:
  - Figure 5 (line-retrieval curves, p.9) prints no data values, so none are reported; the description below is qualitative. As a private check I decoded the plot's embedded drawing coordinates: the 200-line LLaMA3-8B points coincide with the accuracies printed in Table A, and the ZipCache to MiKV gap at 200 lines on Mistral-7B equals the 42% printed in the text (p.9). The decoded values are left out of this note because the paper does not print them.
  - Figure 6 absolute bar heights (only percentage reductions are printed); Figure 1 marker coordinates (the same runs are printed in Table A); heat-map values in Figure 2(a); scatter values in Figure 3(c).
- [FROM MEMORY] marks anything that is not in the PDF. Text labelled as mine is my own arithmetic, derivation or criticism, not the paper's.

## Core problem

The KV cache grows with batch size and context length and becomes the memory bottleneck of serving. The paper's example: a 175B-parameter model at batch size 64 and context 4096 needs 1.2TB of KV cache against 350GB of weights (p.2).

What fails without the method, as the paper tells it (pp.2-4):

1. **Uniform compression wastes bits or protects the wrong tokens.** GEAR quantizes everything to 4 bits; KIVI goes to 2 bits but keeps the most recent tokens in full precision. If the important tokens are not the recent ones (retrieval), accuracy drops, and the full-precision window lowers the real compression ratio (pp.2, 8).
2. **Fine-grained groupwise quantization hides a large overhead.** One scale and one zero point per small channel group per token, stored in full precision, is a substantial share of the stored bits (pp.2, 4; Eq. A, p.13).
3. **Adaptive methods pick the wrong salient tokens.** H2O and MiKV rank tokens by accumulated attention, a column sum of the attention matrix. Under a causal mask early tokens have more terms in the sum and larger softmax entries, so recent tokens can never outrank the first one. In a GSM8k chain-of-thought prompt the final question, the part the model must answer, is ranked low and is evicted or pushed to very few bits (pp.2, 6; Fig. 3). The paper adds that earlier work such as H2O copes by always keeping the most recent tokens, and calls that suboptimal because recent tokens need not be the important ones (p.6).
4. **Adaptive methods are slow.** Accumulated scores need the full $l\times l$ attention matrix, $O(l^2)$ memory, which FlashAttention-style kernels never materialise ($O(l)$ memory) (p.2; Fig. 4, p.7).

The paper's own taxonomy (p.3): token dropping (H2O, Ge et al., Scissorhands) against cache quantization (MiKV, GEAR, KIVI). It places itself in the second group and quantizes post-training, with no fine-tuning (p.3).

Claimed fix, three parts (pp.2-3):

- a cheaper quantizer layout: channelwise for keys, channel-separable tokenwise for values, $3hd+2bl$ parameters instead of $4bhld/n$ (Table 1, p.5);
- a normalized attention score as saliency, with every token quantized, 4 bits if salient and 2 bits otherwise, and no full-precision tokens (p.2, p.8);
- saliency estimated from a 10% sample of probe tokens so that attention itself runs through FlashAttention (pp.6-7).

## Mathematics

The paper has no theorem, error bound or optimisation objective. The method is a quantizer layout, a parameter-count argument and a saliency statistic.

**Notation (p.4).** Batch $b$, attention heads $h$, sequence length $l$, head dimension $d$. A layer's key or value tensor is $X\in\mathbb{R}^{b\times h\times l\times d}$, drawn per sequence as $l\times hd$ (Fig. 2, p.5). $d_k$ is the key dimension.

**Attention with a cache (Eqs. 1-4, p.4).** Prefill (Eqs. 1, 2):

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V,\qquad A = \mathrm{Softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right),\quad O = AV$$

Decoding, for the current token embedding $x$ (Eqs. 3, 4):

$$q = xW_Q,\quad K = \mathrm{Concat}(K, xW_K),\quad V = \mathrm{Concat}(V, xW_V),\qquad a = \mathrm{Softmax}\!\left(\frac{qK^{\top}}{\sqrt{d_k}}\right),\quad o = aV$$

The output projection is omitted (p.4). The causal mask is not written in Eq. 2; Sec. 4.2 assumes it (lower-triangular $A$, p.6).

**Uniform quantizer (Eq. 5, p.4).** For a floating-point vector $\mathbf{x}$ and $k$ bits, as printed:

$$\hat{\mathbf{x}} = \mathcal{Q}_U(\mathbf{x},k) = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{x}}{s}\right\rceil + z,\ 0,\ 2^k-1\right)\cdot s,\qquad s=\frac{\max(\mathbf{x})-\min(\mathbf{x})}{2^k-1},\quad z=-\left\lfloor\frac{\min(\mathbf{x})}{s}\right\rceil$$

Asymmetric min-max, no clipping search. $s$ and $z$ are stored in full precision (p.4).

Mine: the printed reconstruction omits the zero point. With integer code $q=\mathrm{clip}(\lfloor \mathbf{x}/s\rceil+z,0,2^k-1)$ the inverse is $\hat{\mathbf{x}}=(q-z)\,s$; as printed, $\hat{\mathbf{x}}=q\,s\approx \mathbf{x}-\min(\mathbf{x})$. I read it as a typo.

**Granularity and parameter counts (Sec. 4.1, pp.4-5; Fig. 2; Table 1).** The schemes differ in which elements share one $(s,z)$.

| Scheme | One $(s,z)$ per | Parameters for one of K or V |
|---|---|---|
| Tokenwise | token (all $hd$ channels) | $2bl$ |
| Groupwise, group size $n$ | $n$ channels inside a token | $2bhld/n$ |
| Channelwise | channel (all tokens) | $2hd$ (implied by the Table 1 row $2hd+2bl$) |
| Channel-separable tokenwise | token, after a per-channel rescale | $hd+2bl$ |

Table 1 sums K and V: groupwise for both $4bhld/n$; tokenwise for both $4bl$; channelwise K with tokenwise V $2hd+2bl$; channelwise K with channel-separable V $3hd+2bl$ (p.5).

**Channel-separable tokenwise quantization, CST below (Eq. 6, p.5; Algorithm 1, p.13).** Motivated by depthwise separable convolution (p.4). For channel $i$ of $X$:

$$X_i \leftarrow \frac{X_i}{c_i},\qquad c_i=\sqrt{\max(|X_i|)}$$

then tokenwise quantization with Eq. 5, then multiply channel $i$ back by $c_i$. Keys use plain channelwise quantization because token-to-token differences in keys are small; values use CST because values have both outlier channels and distinct tokens (Fig. 2 caption and p.5).

Mine, the step-size view. Write $X'=X\,\mathrm{diag}(c)^{-1}$ and let $s_t$ be the tokenwise step of row $t$ of $X'$. Then $\hat X_{t,i}=c_i\,(q_{t,i}-z_t)\,s_t$, and without clipping $|\hat X_{t,i}-X_{t,i}|\le c_i s_t/2$. The effective step of element $(t,i)$ is

$$\Delta_{t,i}=s_t\,c_i ,$$

a rank-one (token times channel) step field with $l+hd$ free numbers, against a step that is constant along channels (tokenwise), constant along tokens (channelwise), or piecewise constant in blocks of $n$ channels with $l\cdot hd/n$ free numbers (groupwise). That factorisation is what the channel-separable scheme buys.

Mine, on the square root. With $M_i=\max_t|X_{t,i}|$, channel $i$ has maximum $\sqrt{M_i}$ after normalization, so a channel that is 100 times larger than its neighbours is still 10 times larger: outliers are damped, not equalised. In general $c_i=M_i^{\alpha}$ gives plain tokenwise at $\alpha=0$ and full per-channel normalization at $\alpha=1$; the paper fixes $\alpha=1/2$ with no argument for the square root and no ablation (p.5). The relative error of channel $i$ scales as $s_t/(2\sqrt{M_i})$, so small channels are still served worse than large ones.

**Compression ratio with parameter overhead (Appendix A, Eqs. A-C, p.13).** With $b=8$, $hd=l=4096$, 4-bit codes, 16-bit parameters and group size $n=32$:

$$R_{group}=\frac{2\,bhld\cdot 16}{2\,bhld\cdot 4+\frac{4bhld}{n}\cdot 16}=3.200$$

$$R_{token}=\frac{2\,bhld\cdot 16}{2\,bhld\cdot 4+4\,bl\cdot 16}=3.992$$

$$R_{baseline}=\frac{2\,bhld\cdot 16}{2\,bhld\cdot 4+3\,hd\cdot 16+2\,bl\cdot 16}=3.995$$

Mine, closed forms. With $N=2bhld$ stored elements, $k$-bit codes and $P$ sixteen-bit parameters, $R=16/(k+16P/N)$:

$$R_{group}=\frac{16}{k+32/n},\qquad R_{token}=\frac{16}{k+32/(hd)},\qquad R_{baseline}=\frac{16}{k+24/(bl)+16/(hd)}$$

I recomputed the three printed values: 3.2000, 3.9922, 3.9954. The Table 1 row with channelwise K and tokenwise V is $16/(4+16/(bl)+16/(hd))=3.9956$, printed as 4.00×. Consequences:

- Groupwise overhead is $32/n$ bits per element at any bit-width: 1 bit at $n=32$. A nominal 4-bit groupwise cache costs 5 bits (3.2×) and a nominal 2-bit one costs 3 bits (5.33×).
- The channel term is $24/(bl)$. It is negligible at $l=4096$ but not for short inputs: 0.2 bits per element at $b=1$, $l=120$.
- The count is $hd$, not $b\cdot hd$ (Sec. 4.1; Table 1), i.e. channel parameters are counted once for the whole batch. If each sequence keeps its own channel statistics the term is $24/l$ whatever $b$ is. The paper does not say which is implemented; Algorithm 1 has no batch dimension.

**Accumulated attention score (Eq. 7, p.5).** Given $A\in\mathbb{R}^{l\times l}$, the saliency used by prior work for token $i$:

$$p_i=\sum_{k=1}^{l}A_{k,i}$$

**Normalized attention score (Eq. 8, p.6).**

$$\tilde p_i=\frac{\sum_{k=1}^{l}A_{k,i}}{\mathrm{nnz}(A_{:,i})}$$

$\mathrm{nnz}(A_{:,i})$ is the number of non-zero entries in column $i$. The paper's argument (p.6): (1) above-diagonal entries are zero, so the first token sums $l$ positive values and the last token one; (2) early rows spread the softmax over fewer entries and so hold larger values. Hence the last token's accumulated score is always below the first token's, which exceeds 1.

Mine, filling in the steps:

- Under a causal mask $\mathrm{nnz}(A_{:,i})=l-i+1$, so $\tilde p_i=\frac{1}{l-i+1}\sum_{k\ge i}A_{k,i}$: the mean attention token $i$ receives from the queries that can see it, and $p_i=(l-i+1)\,\tilde p_i$. (If an unmasked softmax entry underflows to exactly zero in half precision, a literal non-zero count is smaller. Not discussed.)
- Row 1 has a single unmasked entry, so $A_{1,1}=1$ and $p_1=1+\sum_{k\ge2}A_{k,1}>1$, while $p_l=A_{l,l}<1$ for $l\ge2$. That proves the paper's claim.
- Toy example (Fig. 3(a), p.6), five tokens (So, there, are, five, eggs). Column sums of the printed matrix are $p$ = (1.74, 1.05, 0.53, 0.82, 0.86); dividing by the column counts (5, 4, 3, 2, 1) gives $\tilde p$ = (0.35, 0.26, 0.18, 0.41, 0.86). Both rows are as printed; I re-added the printed matrix and its rows sum to 1.00. With 40% of tokens salient, Eq. 7 picks the first two tokens and Eq. 8 the last two.

Mine, how much positional bias is left. Under perfectly uniform attention, $A_{k,i}=1/k$ for $i\le k$, and with $H_n$ the harmonic number,

$$p_i=H_l-H_{i-1},\qquad \tilde p_i=\frac{H_l-H_{i-1}}{l-i+1},\qquad \frac{p_1}{p_l}=l\,H_l,\qquad \frac{\tilde p_1}{\tilde p_l}=H_l .$$

At $l=840$ (the GSM8k average, Table 3) the first-to-last ratio is about 6141 for Eq. 7 and 7.31 for Eq. 8. Normalization removes the count effect (issue 1) but not the row-size effect (issue 2): with no preference at all, the first token still scores about seven times the last. A statistic that is flat under uniform attention would weight row $k$ by its number of unmasked entries, $\bar p_i=\frac{1}{l-i+1}\sum_{k\ge i}k\,A_{k,i}$. The paper says only that normalization mitigates the large early-row values (p.6).

**Why the mean rather than the sum: a first-order argument (mine, not in the paper).** Take one future query with attention weights $a_i$ over the cached tokens and output $o=\sum_i a_iv_i$. Quantization perturbs the cache, $v_i\to v_i+\varepsilon_i$ and $k_i\to k_i+\kappa_i$; write $\delta_i=q\kappa_i^{\top}/\sqrt{d_k}$ for the logit error. With the softmax Jacobian $\partial a_i/\partial z_j=a_i(\mathbb{1}[i=j]-a_j)$,

$$\Delta a_i\approx a_i\Big(\delta_i-\sum_j a_j\delta_j\Big),\qquad \Delta o\approx\sum_i a_i\,\varepsilon_i+\sum_i a_i\,\delta_i\,(v_i-o).$$

Both the value error and the key error of token $i$ reach the output multiplied by the attention weight $a_i$ that the query gives it. The right quantity to rank by is the attention a future query is expected to pay to token $i$. If future queries behave like the past queries that could see token $i$, the plug-in estimate is the average of $A_{k,i}$ over $k\ge i$, which is Eq. 8. Eq. 7 multiplies that estimate by the token's age $l-i+1$, which says nothing about a future query. The same formula shows what Eq. 8 leaves out: the error sizes $\lVert\varepsilon_i\rVert$ (set by each token's own range under tokenwise quantization) and $\lvert\delta_i\rvert$, and the distance $\lVert v_i-o\rVert$. Under independent zero-mean errors

$$\mathbb{E}\lVert\Delta o\rVert^2\approx\sum_i a_i^2\Big(\mathbb{E}\lVert\varepsilon_i\rVert^2+\mathbb{E}\,\delta_i^2\,\lVert v_i-o\rVert^2\Big),$$

so an MSE-minded allocation would rank by squared attention times error variance, not by attention alone. Going from 4 to 2 bits multiplies the step by $(2^4-1)/(2^2-1)=5$ at equal range, i.e. the error variance by 25.

**Probe approximation (Eq. 9, p.7).** Sample a small set of probe tokens and compute only their attention rows:

$$A_{probe}=\mathrm{Softmax}\!\left(\frac{Q_{probe}K^{\top}}{\sqrt{d_k}}\right)$$

and substitute $A_{probe}$ for $A$ in Eq. 8 (p.7). Four sampling strategies are compared (p.7): random positions, special and punctuation tokens, most recent tokens, and a split between recent tokens and random ones from the rest. The default is 5% recent plus 5% random (p.7). The paper separates this from Ge et al. [16]: special or recent tokens are not taken to be the salient tokens themselves; a sample of tokens serves as probes that find the salient ones (p.7).

Mine, what the estimator is. With probe set $P$,

$$\hat p_i=\frac{\sum_{k\in P,\,k\ge i}A_{k,i}}{\lvert\{k\in P:\ k\ge i\}\rvert}.$$

- Random probes at rate $\rho$: given at least one probe at or after $i$, those probes are uniform on $\{i,\dots,l\}$, so $\hat p_i$ is an unbiased sample mean of Eq. 8 with about $\rho\,(l-i+1)$ samples. It is accurate for early tokens, noisy for late ones, and undefined when no probe lies at or after $i$, which has probability $(1-\rho)^{l-i+1}$: 0.90 for the last token and 0.35 for the tenth from last at $\rho=0.1$.
- Recent probes: for tokens before the window, $\hat p_i$ is the mean attention from the last $\rho\,l$ queries. That is biased relative to Eq. 8 but defined for every token.
- This is consistent with the order in Table 2 (random 47.46, recent 51.10, hybrid 52.08, all tokens 52.54): random-only leaves the most recent tokens unscored, and that is where the GSM8k question sits. The paper reports the order but gives no explanation, and this argument does not explain why special-token probes are worst (46.78).

**Mixed-precision compression ratios (my reconstruction; the paper gives no formula).** With a fraction $r$ of tokens at 4 bits and the rest at 2 bits the payload is $4r+2(1-r)$ bits per element, so the overhead-free ratios are 5.00×, 4.71× and 4.44× for $r$ = 0.6, 0.7, 0.8. The printed values are 4.98× and 4.69× (Table 3, $l=840$), 4.43× (Table A, $l=3072$), 4.94× and 4.39× (Table B, $l=120$). All five are reproduced, with ordinary rounding, by

$$R=\frac{16}{4r+2(1-r)+\dfrac{4}{l}+\dfrac{32}{hd}},\qquad hd=4096,$$

which is what $4hd+4bl$ sixteen-bit parameters would cost at $b=8$ (values 4.980, 4.689, 4.433, 4.937, 4.394). Eq. (C)'s own count, $3hd+2bl$ at $b=8$, gives 4.96× and 4.41× for the two Table B entries, and a literal two-subset count, $6hd+2bl$, gives 4.92× and 4.38×, so neither matches. The fit is not unique (any count with the same ratio of channel parameters to batch size works), so it shows only that the printed ratios are consistent with Appendix-A-style accounting at $hd=4096$. In every case the overhead terms move the ratio by only 0.01 to 0.06; the payload term decides it.

**Memory claims (p.2; Fig. 4, p.7).** Standard attention stores the score matrix, $O(l^2)$; FlashAttention computes outputs in blocks, $O(l)$. Mine: the probe scores are $\rho\,l$ rows of length $l$, i.e. $\rho\,l^2$ per head, still quadratic with a factor 0.1. For $b=8$, $l=4096$, half precision and 32 heads [FROM MEMORY: LLaMA3-8B head count], a full score tensor is 8 GiB per layer and the 10% probe tensor 0.8 GiB.

## Algorithm

Restated from Algorithms 1-3 (pp.13-14) in my own notation.

```
CSTQuant(X in R^{l x hd}, bits k):                       # Algorithm 1, p.13
    for each channel i:  c[i] = sqrt(max_t |X[t, i]|);  X[:, i] /= c[i]
    Xq = TokenQuant(X, k)            # Eq. 5, one (s, z) per token row
    for each channel i:  Xq[:, i] *= c[i]
    return Xq

Prefill(Q, K, V, saliency ratio r, bits k_h, k_l):        # Algorithm 2, p.14
    choose probe tokens              # default: last 5% of positions + 5% random positions (p.7)
    A_probe = Softmax(Q[probe] K^T / sqrt(d_k))           # Eq. 9, explicit scores for probe rows only
    p~      = Eq. 8 applied to A_probe                    # column sum / column non-zero count
    O       = FlashAttention(Q, K, V)                     # all tokens, full-precision K and V
    salient = top r% of tokens by p~ ;  regular = the rest
    K_s = ChannelQuant(K[salient], k_h);   V_s = CSTQuant(V[salient], k_h)
    K_r = ChannelQuant(K[regular], k_l);   V_r = CSTQuant(V[regular], k_l)
    return O, (Concat(K_s, K_r), Concat(V_s, V_r))

DecodeStep(q, k, v, cache (K^, V^), counter i, A_probe):  # Algorithm 3, p.14
    K = Concat(k, K^);  V = Concat(v, V^)                 # the new token enters in full precision
    o = FlashAttention(q, K, V)
    i = i + 1
    if i == 100:                                          # re-compress every 100 tokens
        compress K[:-100], V[:-100] adaptively with A_probe   # slice as printed
        i = 0;  A_probe = None
    elif i > 95 or randint(0, 100) < 5:                   # probe rule: recent tokens or a 5% random draw
        a = Softmax(q K^T / sqrt(d_k))                    # Eq. 4, explicit row for this token
        A_probe = Concat(a, A_probe)
    return o, (K, V), A_probe
```

`ChannelQuant` and `TokenQuant` are not defined in the paper. From the Table 1 parameter counts they are Eq. 5 with one $(s,z)$ per channel and per token respectively.

What the appendix adds (Appendix B, p.13): probe and regular tokens are not routed through separate attention paths and merged, as Fig. 4(a) draws it. FlashAttention computes the output for all tokens, and the probe rows are scored in addition. The stated reason is to avoid the memory traffic of splitting and merging matrices.

Where the error enters (mine, from Algorithm 2): the prefill output $O$ is computed from the exact $K$, $V$ before compression, so prompt-token hidden states are exact in every layer. Quantization error appears only when decoding steps attend to the compressed cache.

Notes on the pseudocode as printed (mine):

- **Which tokens are recompressed is ambiguous.** The recompression line slices `K[:-100]` and `V[:-100]`. With the append order of Eq. 3 that is everything except the newest 100 tokens: the old cache would be re-partitioned and re-quantized with fresh probe scores, and the newest 100 tokens would stay in full precision for another window. Algorithm 3 itself concatenates the new token first (`Concat(k, K^)`), under which the slice means something else. The prose (p.8) says only that compression is repeated every 100 generated tokens, following GEAR. I cannot tell from the PDF whether the newest 100 tokens are the ones compressed or the ones left out.
- **A full-precision buffer exists during decoding.** Under either reading, generated tokens sit in the cache in FP16 for up to 100 steps (100 to 199 under the first reading). This sits awkwardly with the statement on p.2 that every token is quantized, and the printed compression ratios, computed from the input length only (captions of Tables 3, A, B), do not count it.
- **Requantization.** If old tokens are re-partitioned every 100 steps, a token promoted from 2 to 4 bits gains nothing (the 2-bit reconstruction is all that is left) and a token demoted from 4 to 2 bits is quantized a second time. The paper does not discuss error build-up over many windows.
- **Probe count in decoding.** `i > 95` fires for $i$ = 96 to 99 only, because $i=100$ takes the recompression branch: 4 deterministic probes, plus a 5% chance on each of the other 95 steps, about 8.75 probe rows per 100 tokens rather than 10.
- **Probe scores are not carried over.** Algorithm 2 does not return $A_{probe}$ and Algorithm 3 resets it after each compression. During decoding, saliency is therefore re-estimated from those few rows only.
- **Token order.** Algorithm 2 concatenates the salient block and the regular block, which permutes the cache unless indices are tracked. Not specified.
- **Heads and layers.** Algorithm 2 works inside one attention block, so saliency is per layer. $A$ is written as one $l\times l$ matrix; how scores are combined over heads is not stated.

Cost:

- **Calibration**: none. No offline stage and no data. Ranges, $c_i$ and saliency are computed online from the sequence being served.
- **Stored parameters**: $2hd$ for keys and $hd+2bl$ for values per layer (Table 1), per precision subset, at 16 bits (Appendix A).
- **Attention memory**: $O(l)$ for the FlashAttention path (p.2) plus the $\rho\,l^2$ probe scores (mine, above).
- **Time**: prefill is FlashAttention over all tokens, plus explicit scores for the probe rows (so probe rows are computed twice, Appendix B), plus min/max passes. Decoding is FlashAttention or FlashDecoding every step (p.9), an explicit row on about 9% of steps, and a recompression every 100 steps. Measured numbers are in Table A and Figure 6 below.
- **Not given**: the cost of dequantizing the cache at each decoding step, and whether the cache is held in packed low-bit form at all. Algorithm 3 hands $\hat K$, $\hat V$ to FlashAttention as ordinary tensors.

## Experimental setup

- **Models** (p.7; tables): Mistral-7B, LLaMA2-7B, LLaMA2-13B, LLaMA3-8B. The text counts three model families (Mistral, LLaMA2, LLaMA3; p.7); the tables use these four checkpoints. Checkpoint variants (base, chat or instruct; version) are not stated.
- **Tasks** (pp.7-8): GSM8k with chain-of-thought prompts (math), HumanEval (code generation), Line Retrieval from LongEval (retrieval by line index). Results come from the Language Model Evaluation Harness and LongEval (p.8). Every table reports accuracy in percent; for HumanEval the paper does not say whether this is pass@1.
- **Average input lengths used for the compression ratios**: 840 tokens for GSM8k (Table 3 caption), 3072 tokens for 200-line retrieval (Table A caption), 120 tokens for HumanEval (Table B caption; the text on p.14 says 119).
- **What is quantized**: the KV cache only. No weight or activation quantization appears anywhere in the paper. The precision of the weights and of the other activations is never stated: FP16 is the label of the uncompressed cache row (16/16) and Eqs. A-C count 16 bits per uncompressed element, so half precision throughout is my inference.
- **Bit widths**: 4 bits for salient tokens, 2 bits for the rest (p.8). Share of 4-bit tokens (the paper's saliency ratio): 60% for Mistral-7B, LLaMA2-7B and LLaMA2-13B on GSM8k and for Mistral-7B on HumanEval; 70% for LLaMA3-8B on GSM8k; 80% for LLaMA2-7B and LLaMA3-8B on HumanEval and for LLaMA3-8B on 200-line retrieval; 40% in the probe ablation (Tables 2, 3, A, B). The ratio used for the three models in Figure 5 is not stated.
- **Granularity**: keys channelwise, values channel-separable tokenwise, applied separately to the salient and the regular subset (p.8).
- **Quantizer**: Eq. 5, asymmetric min-max, parameters in full precision (p.4).
- **Calibration data**: none.
- **Saliency**: Eq. 8 estimated from 10% probe tokens, 5% most recent plus 5% random (p.7).
- **Streaming**: compression repeated every 100 generated tokens (p.8).
- **Baselines** (Tables 3, A, B): H2O (16/0, keeps 40% of tokens: 20% heavy hitters and 20% recent, p.3), GEAR (4/4), KIVI (16/2, called KIVI-2 in Fig. 5 and on p.14), MiKV (4/2 at ZipCache's saliency ratio). The paper does not say where the baseline numbers come from. They look like the authors' own runs: all methods share one FP16 reference and one input length per table, and the KIVI rows differ from the KIVI paper's own GSM8k numbers recorded in this project's KIVI note (for example Llama-2-7B 13.50 FP16 and 12.74 KIVI-2 there, against 14.18 and 13.19 here). Baseline hyper-parameters are not given, except that KIVI keeps the 32 most recent tokens in full precision on HumanEval (p.14).
- **Hardware**: one Nvidia A100 (pp.9, 13); memory variant not stated. (Mine: in Fig. 6(c) the MiKV bar at input length 4096 rises above the 50000 MB tick, which fits only the 80 GB card [FROM MEMORY: the A100 is sold with 40 GB or 80 GB].) Efficiency runs use batch size 8 and input lengths 1024 to 4096 (Fig. 6; p.13). Batch size for the accuracy runs is not stated.

## Results

**Table 1 (p.5), quantization granularity. 4-bit KV cache, LLaMA3-8B, GSM8k. Compression ratio computed with $b=8$, $hd=l=4096$, $n=32$.**

| Key cache granularity | Value cache granularity | Quantization parameters | Compression ratio | Acc. (%) |
|---|---|---|---|---|
| / | / | 0 | 1× | 55.88 |
| Groupwise | Groupwise | $4bhld/n$ | 3.2× | 54.51 |
| Tokenwise | Tokenwise | $4bl$ | 3.99× | 49.81 |
| Channelwise | Tokenwise | $2hd+2bl$ | 4.00× | 52.77 |
| Channelwise | Channel-separable tokenwise | $3hd+2bl$ | 4.00× | 54.74 |

**Table 2 (p.7), probe strategies. LLaMA3-8B, GSM8k, 40% of tokens at 4 bits and 60% at 2 bits, 10% probe tokens.**

| Probe strategy | Acc. (%) |
|---|---|
| All tokens | 52.54 |
| Random tokens | 47.46 |
| Special tokens | 46.78 |
| Recent tokens | 51.10 |
| Random + recent tokens | 52.08 |

**Table 3 (p.8), GSM8k with CoT prompts. H/L = bits for salient / regular tokens. Compression ratio computed at average input length $l=840$.**

| Model | Method | Bits (H/L) | Saliency ratio | Compression ratio | Acc. (%) |
|---|---|---|---|---|---|
| Mistral-7B | FP16 | 16/16 | 100% | 1× | 41.62 |
| | H2O | 16/0 | 40.0% | 2.50× | 1.67 |
| | GEAR | 4/4 | 100% | 3.00× | 39.42 |
| | KIVI | 16/2 | 15.2% | 3.46× | 39.04 |
| | MiKV | 4/2 | 60.0% | 4.98× | 36.32 |
| | ZipCache | 4/2 | 60.0% | 4.98× | 41.24 |
| LLaMA2-7B | FP16 | 16/16 | 100% | 1× | 14.18 |
| | H2O | 16/0 | 40.0% | 2.50× | 13.50 |
| | GEAR | 4/4 | 100% | 3.00× | 12.96 |
| | KIVI | 16/2 | 15.2% | 3.46× | 13.19 |
| | MiKV | 4/2 | 60.0% | 4.98× | 9.02 |
| | ZipCache | 4/2 | 60.0% | 4.98× | 13.50 |
| LLaMA2-13B | FP16 | 16/16 | 100% | 1× | 28.05 |
| | H2O | 16/0 | 40.0% | 2.50× | 26.00 |
| | GEAR | 4/4 | 100% | 3.00× | 25.40 |
| | KIVI | 16/2 | 15.2% | 3.46× | 27.29 |
| | MiKV | 4/2 | 60.0% | 4.98× | 23.65 |
| | ZipCache | 4/2 | 60.0% | 4.98× | 27.85 |
| LLaMA3-8B | FP16 | 16/16 | 100% | 1× | 55.88 |
| | H2O | 16/0 | 40.0% | 2.50× | 27.82 |
| | GEAR | 4/4 | 100% | 3.00× | 49.43 |
| | KIVI | 16/2 | 15.2% | 3.46× | 47.99 |
| | MiKV | 4/2 | 70.0% | 4.69× | 35.48 |
| | ZipCache | 4/2 | 70.0% | 4.69× | 53.75 |

**Table A (Appendix C.1, p.15), LLaMA3-8B, 200-line retrieval, A100, batch size 8, average input length 3072. 0 bits means evicted.** Figure 1 (p.2) plots the five compression methods of this table as accuracy against latency; FP16 is not in the figure. Its latency axis is in seconds (ticks 2 to 6.5) and the markers lie within about 0.1 s of this table's prefill-phase latencies and at its accuracies (my measurement on the embedded image), so the speed shown in Figure 1 is prefill speed. Its accuracy axis is broken (0, then 88 to 100).

| Method | Bits (H/L) | Saliency ratio | Compression ratio | Acc. (%) | Prefill latency (ms) |
|---|---|---|---|---|---|
| FP16 | 16/16 | 100% | 1× | 100 | 2340.11 |
| H2O | 16/0 | 40.0% | 2.50× | 0 | 4335.01 |
| GEAR | 4/4 | 100% | 3.00× | 100 | 5957.76 |
| KIVI | 16/2 | 8.33% | 4.36× | 96 | 4010.14 |
| MiKV | 4/2 | 80.0% | 4.43× | 90 | 4170.61 |
| ZipCache | 4/2 | 80.0% | 4.43× | 100 | 2584.01 |

**Table B (Appendix C.2, p.15), HumanEval. Compression ratio computed at average input length $l=120$.**

| Model | Method | Bits (H/L) | Saliency ratio | Compression ratio | Acc. (%) |
|---|---|---|---|---|---|
| Mistral-7B | FP16 | 16/16 | 100% | 1× | 29.27 |
| | H2O | 16/0 | 40.0% | 2.50× | 14.63 |
| | GEAR | 4/4 | 100% | 3.00× | 28.05 |
| | KIVI | 16/2 | 26.7% | 2.55× | 28.05 |
| | MiKV | 4/2 | 60.0% | 4.94× | 27.44 |
| | ZipCache | 4/2 | 60.0% | 4.94× | 29.27 |
| LLaMA2-7B | FP16 | 16/16 | 100% | 1× | 14.02 |
| | H2O | 16/0 | 40.0% | 2.50× | 11.59 |
| | GEAR | 4/4 | 100% | 3.00× | 13.02 |
| | KIVI | 16/2 | 26.7% | 2.55× | 11.59 |
| | MiKV | 4/2 | 80.0% | 4.39× | 10.37 |
| | ZipCache | 4/2 | 80.0% | 4.39× | 12.80 |
| LLaMA3-8B | FP16 | 16/16 | 100% | 1× | 33.54 |
| | H2O | 16/0 | 40.0% | 2.50× | 15.85 |
| | GEAR | 4/4 | 100% | 3.00× | 28.66 |
| | KIVI | 16/2 | 26.7% | 2.55× | 25.61 |
| | MiKV | 4/2 | 80.0% | 4.39× | 29.88 |
| | ZipCache | 4/2 | 80.0% | 4.39× | 32.93 |

In the LLaMA2-7B block of Table B the paper bolds GEAR's 13.02 as the best accuracy and ZipCache's 4.39× as the best ratio.

**Figure 6 (p.9), ZipCache against MiKV, LLaMA3-8B on an A100, batch size 8. Printed labels are the change of ZipCache relative to MiKV.**

| Input length | 1024 | 2048 | 3072 | 4096 |
|---|---|---|---|---|
| Prefill-phase latency | -14.1% | -27.9% | -38.0% | -37.3% |
| Decoding-phase latency | -42.4% | -58.1% | -58.4% | -56.9% |
| Max GPU memory | -0.02% | -0.05% | -4.05% | -19.8% |

Absolute values are not printed. Axes as printed: prefill-phase latency in ms (ticks to 6000), decoding-phase latency in ms (ticks to 100), max GPU memory in MB (ticks to 50000). The paper does not say what one decoding-phase measurement covers (one generated token or more). Reason given (p.9): MiKV needs standard attention in both phases, while ZipCache needs explicit scores for 10% of tokens only.

**Figure 5 (p.9), Line Retrieval accuracy against number of lines, qualitative only.** Three panels with Full Cache, ZipCache, KIVI-2, MiKV and H2O; GEAR is not plotted. In every panel the first plotted point lies to the left of the first labelled tick.

- LLaMA2-13B (axis ticks 50 to 200 lines): Full Cache and ZipCache lie almost on top of each other at all four plotted points. KIVI-2 and MiKV run below them at the two middle points, MiKV lowest of the quantization methods. H2O is far below everything wherever accuracy is non-zero. Every curve, Full Cache included, ends on the zero gridline at 200 lines, so that point does not separate the methods (the paper does not comment; presumably the input no longer fits what this model can use).
- LLaMA3-8B (axis ticks 100 to 400 lines): Full Cache and ZipCache stay at or next to the top gridline throughout, ZipCache slightly under Full Cache only at the last point. KIVI-2 is slightly lower at most points. MiKV is visibly lower at every point and lowest at 400 lines. H2O starts well below the others and sits on the zero gridline from the second plotted point on.
- Mistral-7B (axis ticks 50 to 200 lines): Full Cache stays near the top. ZipCache separates from it at the two largest line counts and is clearly below it at 200 lines. KIVI-2 is below ZipCache from the second point on. MiKV falls the most of the quantization methods at 200 lines. H2O stays near the bottom throughout.

Printed claims for this figure (p.9): quantization methods beat eviction; ZipCache is consistently more accurate than KIVI; ZipCache is 42% above MiKV at 200 lines on Mistral-7B. On the second claim, the plotted ZipCache curve is never below KIVI-2, but the two coincide at the smallest line count in every panel, at one further point of the LLaMA3-8B panel, and at the last LLaMA2-13B point, where every curve is at zero. The first claim also fails to separate anything at that last LLaMA2-13B point.

**Figures 2(a) and 3(c), qualitative only.**

- Fig. 2(a) (p.5): heat maps of key and value states, token index (ticks 0 to 2000) against channel index (ticks 0, 500, 1000), colour bar ticked 0.5 to 2.0. Both maps show vertical stripes, i.e. outlier channels. The caption adds that keys differ little from token to token while values differ along both channels and tokens. Model, layer and prompt are not stated.
- Fig. 3(c) (p.6): one GSM8k CoT prompt on LLaMA3-8B, token index ticked 0 to 800, vertical axis the chance of a token being selected as salient. Under Eq. 7 the cloud trends downward with token index and the last tokens sit at the bottom. Under Eq. 8 it trends upward and the last tokens sit at the top. Some of the very first indices are near the top under both. How that chance is computed (over which layers, heads or ratios) is not stated.

**Headline claims checked against the tables (mine).**

- 4.98× with a 0.38-point drop for Mistral-7B on GSM8k (abstract): 41.62 - 41.24 = 0.38. Holds.
- KIVI loses 7.89 and MiKV 20.4 on LLaMA3-8B; ZipCache is 18.27 above MiKV (p.8): 55.88 - 47.99, 55.88 - 35.48, 53.75 - 35.48. All hold.
- 10.0 points above MiKV and 38.0% lower prefill latency than MiKV on 200-line retrieval (p.13): 100 - 90, and 1 - 2584.01/4170.61 = 38.0%. Both hold, and match the Figure 6 label at 3072.
- 7.32 points above KIVI on LLaMA3-8B HumanEval (p.14): 32.93 - 25.61. Holds.
- 4.94× with no loss for Mistral-7B on HumanEval (p.14): 29.27 against 29.27. Holds.
- Above GEAR on Mistral-7B GSM8k although 40% of tokens are at 2 bits (p.8): 41.24 against 39.42. Holds. The paper claims this for Mistral-7B only; ZipCache is also above GEAR on the other three models of Table 3 (by 0.54, 2.45 and 4.32).
- 37.3% / 56.9% / 19.8% reductions at input length 4096 (abstract, p.9): these are the Figure 6 labels, relative to MiKV.
- ZipCache drop from FP16: GSM8k 0.38 (Mistral-7B), 0.68 (LLaMA2-7B), 0.20 (LLaMA2-13B), 2.13 (LLaMA3-8B); HumanEval 0.00, 1.22, 0.61 (Tables 3, B).
- ZipCache minus MiKV at equal ratio: GSM8k 4.92, 4.48, 4.20, 18.27; HumanEval 1.83, 2.43, 3.05; retrieval 10 (Tables 3, B, A).
- ZipCache prefill against FP16 in Table A: 2584.01 against 2340.11 ms, 10.4% slower. The other methods are 71.4% (KIVI), 78.2% (MiKV), 85.2% (H2O) and 154.6% (GEAR) slower than FP16.

## Ablations and sensitivity

- **Granularity (Table 1).** From tokenwise for both K and V (49.81), making keys channelwise adds 2.96 (52.77) and adding the channel rescale on values adds 1.97 more (54.74). The result is 0.23 above groupwise (54.51) at 4.00× instead of 3.2×, and 1.14 below FP16.
- **Probe strategy (Table 2).** The hybrid loses 0.46 against scoring with all tokens (52.08 against 52.54). Random-only loses 5.08, special-token-only 5.76, recent-only 1.44.
- **Saliency ratio, assembled across tables (mine).** LLaMA3-8B on GSM8k: all tokens at 4 bits 54.74 (Table 1), 70% at 4 bits 53.75 (Table 3), 40% at 4 bits 52.08 (Table 2), FP16 55.88. Drops of 1.14, 2.13 and 3.80. There is no single table that sweeps the ratio, and no all-2-bit row.
- **What the adaptive part buys (mine).** On LLaMA3-8B the non-adaptive 4-bit baseline already scores 54.74 at 4.00×, above GEAR's 49.43 at 3.00× and KIVI's 47.99 at 3.46× (Tables 1, 3). Going adaptive moves it to 53.75 at 4.69×: 0.99 points paid for 0.69× more compression. Most of the lead over GEAR and KIVI on this model comes from the quantizer layout, not from saliency. (Caveat: Table 1's ratio is computed at $l=4096$, Table 3's at $l=840$.)
- **Saliency metric.** The only evidence is the MiKV rows against the ZipCache rows at equal ratio (Tables 3, A, B), the MiKV curves of Figure 5 and the single-prompt illustration of Fig. 3(c). The paper never says how MiKV was implemented, so this is not a clean ablation of Eq. 7 against Eq. 8 inside one quantizer.
- **Input length.** Figure 6: the memory saving over MiKV is nil at 1024 and 2048 tokens (-0.02%, -0.05%) and appears only at 3072 and 4096. Figure 5: accuracy against number of lines, qualitative.
- **Not ablated**: the exponent in $c_i$; the probe budget (10% only) and the 5%/5% split; the bit pair (4/2 only); the recompression interval (100 only); saliency ratio per layer; group size of the groupwise baseline (32 only).

## Limitations

**Stated by the authors (p.10).** The saliency ratio is set by hand before evaluation and cannot adapt to the task. A generic remark that, like other generative models, the method could be used to produce malicious content.

**Mine.**

Unmatched or under-specified baselines:

- In Tables 3 and B every baseline except MiKV runs at a lower compression ratio than ZipCache (2.50× to 3.46× against 4.98×, or 4.69× for LLaMA3-8B, in Table 3; 2.50× to 3.00× against 4.94× or 4.39× in Table B), so there is no matched-rate comparison apart from MiKV. Table A's KIVI row (4.36× against 4.43×) is the only near-matched one.
- MiKV has exactly ZipCache's ratio in every table, which suggests it was run inside ZipCache's quantizer with Eq. 7 as saliency, but the paper does not say. The 18.27-point gap on LLaMA3-8B is attributed to the saliency metric alone (p.8) without that being established.
- GEAR at 4/4 scores 49.43 on LLaMA3-8B GSM8k (Table 3), below the paper's own plain tokenwise 4-bit row, 49.81 (Table 1). [FROM MEMORY] GEAR adds low-rank and sparse error correction on top of quantization, so this is surprising (this project's GEAR note records the same decomposition; see Relation below). No GEAR configuration is given.
- Baseline ratios cannot be re-derived. Under Eq. (A)'s accounting a 2-bit code in groups of 32 costs 3 bits per element; with the printed full-precision shares that gives about 3.22× (15.2%), 3.92× (8.33%) and 2.47× (26.7%) for KIVI, against the printed 3.46×, 4.36× and 2.55×. The printed values are kinder to KIVI than this estimate, so the direction is not unfair, but neither KIVI's group size nor the formula is stated. The printed shares imply about 128, 256 and 32 full-precision tokens; only the 32 is stated (p.14). Back-solved from the printed ratios and shares, KIVI's quantized tokens are charged about 2.5 to 2.7 bits per element (mine). GEAR's 3.00× is not derived either: it means 5.33 bits per element for a 4-bit code, it is printed unchanged for inputs of 840, 3072 and 120 tokens (Tables 3, A, B), and Eq. (A)'s groupwise count would give 3.2×. Only H2O's 2.50× is transparent (40% of tokens kept at 16 bits).
- KIVI's full-precision window is charged against its ratio, while ZipCache's own full-precision buffer of up to 100 newly generated tokens is not charged (see Algorithm notes). The comparison is right for a prefill snapshot and optimistic for ZipCache during decoding.
- Latency: KIVI and GEAR need no attention scores, yet their prefill is 71% and 155% slower than FP16 in Table A. The paper does not say which attention kernel each baseline used. If the baselines ran with standard attention and only FP16 and ZipCache with FlashAttention, the latency ranking reflects the kernel more than the method.

Statistics:

- No seeds, no repeats, no variance, although the default probe set is partly random.
- [FROM MEMORY] GSM8k's test set has 1,319 problems and HumanEval has 164. 33 of the 34 printed GSM8k accuracies and 17 of the 18 HumanEval ones are multiples of 1/1319 and 1/164 to the printed two decimals, which fits. One problem is 0.076 points on GSM8k and 0.61 on HumanEval; the binomial standard error of a single accuracy is about 1.0 to 1.4 points on GSM8k and 2.7 to 3.7 on HumanEval, depending on the accuracy level. Differences such as ZipCache against FP16 on Mistral-7B (0.38), CST against groupwise (0.23), hybrid against all-token probes (0.46), or anything on HumanEval smaller than several problems, are inside that noise. (The runs share test items, so a paired analysis would be tighter, but none is reported.) The MiKV and H2O collapses are far outside it.
- Two printed cells are not on those grids: ZipCache on LLaMA2-13B GSM8k, 27.85 (367/1319 = 27.82, 368/1319 = 27.90), and GEAR on LLaMA2-7B HumanEval, 13.02 (21/164 = 12.80, 22/164 = 13.41), which is the bolded best cell. Possible typos.
- LLaMA2-7B on GSM8k does not separate the methods (mine). FP16 14.18, ZipCache 13.50, H2O 13.50, KIVI 13.19 and GEAR 12.96 span 1.22 points, which is 16 problems on the 1,319-problem grid above, against a standard error near 0.95 for each cell; only MiKV (9.02) stands apart. ZipCache's margins over KIVI on LLaMA2-13B GSM8k (0.56) and over KIVI and GEAR on Mistral-7B HumanEval (1.22, two problems) are inside one standard error as well.
- [FROM MEMORY] LongEval uses 50 test cases per setting by default, which would make one case worth 2 points. Table A's accuracies are all even integers, consistent with that. The 10-point lead over MiKV would then be five cases.

Evaluation breadth:

- Three tasks, task accuracy only. No perplexity, no LongBench, RULER or needle-style test, no model above 13B. Inputs are a few thousand tokens at most: efficiency is measured up to 4096 tokens (Fig. 6) and retrieval up to 400 lines (Fig. 5), where 200 lines average 3072 tokens (Table A). HumanEval prompts average 120 tokens, where cache memory is not a problem.
- No experiment combines the method with weight quantization.

Selection on test data:

- There is no calibration set, so no calibration-to-test leakage in the usual sense. But the granularity (Table 1) and the probe strategy (Table 2) were chosen on GSM8k with LLaMA3-8B, the same benchmark and model as the main table, and the saliency ratio differs by model and task (60%, 70%, 80%) with no stated selection rule.

Unreported overhead:

- Compression ratios are calculated, never measured (captions of Tables 1, 3, A, B). The paper reports no memory footprint of the compressed cache and no FP16 memory reference; Figure 6(c) compares only against MiKV, which has the same ratio. For scale (mine): with 8 KV heads of dimension 128 and 32 layers [FROM MEMORY], the FP16 cache of LLaMA3-8B at batch 8 and 4096 tokens is 4.0 GiB (16 GiB under the paper's own hd = 4096), while both 4096-token bars of Fig. 6(c) stand above the 40000 MB tick. Peak GPU memory in that figure is therefore dominated by something other than the stored cache, and its 19.8% gap is not a cache-size effect.
- No FP16 reference for decoding latency. Only prefill has one (Table A), and there ZipCache is 10.4% slower than FP16. Decoding latency is reported for MiKV and ZipCache only (Fig. 6(b)); H2O, GEAR and KIVI have prefill latency only, so the speed ranking of Figure 1 and Table A is a prefill ranking.
- No statement on bit-packing, on dequantization cost per decoding step, or on kernels for a cache whose tokens have two different bit-widths.
- The probe scores keep a quadratic term, $0.1\,l^2$ per head, so the $O(l)$ memory claim holds for the FlashAttention path only. At 10% probes and $l$ = 131072, $b=1$, 32 heads [FROM MEMORY, as in the Mathematics section], half precision, the probe scores alone would be about 102 GiB per layer (mine).
- Table 1 and Appendix A assume $hd=4096$ and $b=8$; the other tables state only $l$. [FROM MEMORY] LLaMA3-8B and Mistral-7B use grouped-query attention with 8 KV heads, so their per-layer K/V width is 1024, and LLaMA2-13B's is 5120. Fig. 2(a)'s channel axis is ticked 0, 500, 1000, consistent with a 1024-wide tensor (the figure does not name its model or layer). The effect on Eqs. B and C is small: 3.969 and 3.984 instead of 3.992 and 3.995 at $hd=1024$ (mine).

Claims the tables do not fully support:

- The new layout is described as cutting overhead "without compromising performance" (p.2). The paper itself restricts this to a comparison with groupwise quantization in its contribution list (p.3) and in the conclusion (p.10), and in that sense Table 1 supports it (54.74 against 54.51, a 0.23-point difference inside sampling noise). Only the unqualified sentence on p.2 can be read as a comparison with FP16, against which the 4-bit baseline loses 1.14 points (Table 1).
- The conclusion says compression improves with no sacrifice in model performance (p.10). ZipCache loses 2.13 points on LLaMA3-8B GSM8k and 1.22 on LLaMA2-7B HumanEval (Tables 3, B), and is clearly below the full cache at 200 lines on Mistral-7B (Fig. 5). The abstract's wording, minimal performance losses (p.1), is the one the tables support.
- On line retrieval ZipCache is said to have the highest accuracy, speed and ratio among the compared methods (Fig. 1 caption; p.13). Among the five compression methods of Table A this holds, with the top accuracy shared with GEAR (both 100) and speed measured on prefill only; the uncompressed FP16 run, which is not one of the compared methods, is faster. Outside that table it is not always the most accurate compressed method: GEAR is higher on LLaMA2-7B HumanEval (13.02 against 12.80, Table B) and H2O ties it on LLaMA2-7B GSM8k (13.50, Table 3), both at lower compression ratios.
- The abstract gives the latency and memory reductions without naming the reference. Sec. 5.3 shows it is MiKV, a method that must materialise full attention scores.

Method:

- Eq. 8 still carries a positional bias (factor $H_l$ under uniform attention, derived above).
- Saliency is past attention. A token that was not attended so far is cut to 2 bits and cannot be restored if a later step needs it.
- Attention-sink tokens get no special treatment; the highest precision any token keeps is 4 bits.
- Saliency ignores the size of each token's quantization error (first-order formula above).
- Sharing channel statistics across tokens of a subset, and possibly across the batch, lets one sequence's or one token's outlier set the range for the rest.

Inconsistencies inside the PDF:

- Eq. 5 lacks the zero-point subtraction on dequantization (p.4).
- Algorithm 3 prepends the new token while Eq. 3 appends it; the `[:-100]` slice is ambiguous (p.14 against p.4).
- Algorithm 3's recent-probe rule fires on 4 steps per 100, not 5 (p.14).
- Fig. 4(a) and Sec. 5.3 describe probe tokens and regular tokens on separate attention paths; Appendix B says all tokens go through FlashAttention and the probe rows are scored in addition (pp.7, 9, 13).
- HumanEval average input length is 119 in the text (p.14) and 120 in the Table B caption (p.15).
- Table 1's ratio column assumes $l=4096$ while its accuracy column is GSM8k, whose average input is 840 tokens (Table 3 caption).
- The two off-grid accuracy cells noted above.
- Fig. 6(b) at input length 4096 (mine, measured on the embedded image, about ±0.2 points): the ZipCache bar is about 56.1% lower than the MiKV bar, while the label on the bar, the text (p.9) and the abstract say 56.9%. The other eleven bar pairs of Figure 6 agree with their printed labels to within 0.2 point, and the two prefill bars at 3072 agree with Table A's latencies to within one image pixel.

## Relation to other work in this project

- **KIVI** (`KIVI.md`). Same asymmetry (keys along channels, values along tokens). KIVI groups 32 elements per $(s,z)$ and keeps a full-precision window of recent tokens; that note records that the window, not the grouping, closes most of KIVI's 2-bit gap, and that KIVI never accounts for scale and zero-point storage. ZipCache supplies exactly that accounting (Eqs. A-C: $32/n$ bits per element), drops the grouping (one $(s,z)$ per channel for keys, a rank-one step for values) and, instead of keeping recent tokens in FP16, gives salient tokens 4 bits. KIVI's per-token 4-bit rows use groups of 32, so they correspond to ZipCache's groupwise row (54.51), not to its tokenwise row (49.81). The two papers' GSM8k numbers are not comparable: FP16 for Llama-2-13B is 22.67 in the KIVI note and 28.05 here (different protocol: CoT prompts here, the harness default there).
- **GEAR** (`GEAR.md`). A direct baseline here and the source of the streaming strategy (p.8). The GEAR note is written from a later revision of that paper (arXiv v4, 30 Sep 2024) than this ZipCache version (23 May 2024) can have cited, so nothing below bears on priority. It records that GEAR adds a low-rank term and a sparse outlier term to a quantized backbone and keeps new tokens in a full-precision buffer; that its 4-bit backbone, called KCVT, quantizes keys per channel and values per token with no small groups, chosen to cut scale and zero-point storage, which is the layout of ZipCache's Table 1 row with channelwise keys and tokenwise values (52.77); and that GEAR's own 4-bit GSM8k results under 8-shot CoT prompts are within -0.91 and +0.55 of FP16 at a KV size of 31.0% (3.23×, mine), while plain KCVT loses 8.62 on LLaMA3-8B there (45.59 against 54.21). In ZipCache's Table 3 the GEAR rows lose 1.22 to 6.45 at a printed 3.00×, and in its Table 1 the same nominal layout as KCVT loses 3.11. The FP16 references differ (54.21 / 30.34 / 42.84 there against 55.88 / 28.05 / 41.62 here for LLaMA3-8B / LLaMA2-13B / Mistral-7B), so these are not the same experiment; the GEAR baseline as run here is nonetheless much weaker than GEAR's own report. The GEAR note also points out that ZipCache's 49.43 for GEAR on LLaMA3-8B has the same digits as GEAR's own 4-bit cell for GSM8k with 5-shot prompts, where FP16 is 49.89, and says it cannot tell whether that is a coincidence. Neither can I.
- **KVQuant** (`KVQuant.md`). KVQuant uses offline calibration (16 samples of 2K tokens), per-channel pre-RoPE keys, a non-uniform Fisher-weighted codebook, 1% outliers in FP16 and the first token in FP16. ZipCache is data-free, uniform, and keeps no prompt token in FP16. KVQuant amortises its per-channel metadata over a 128K sequence; ZipCache's Eq. (C) makes the same kind of term explicit, $24/(bl)$. KVQuant's RULER table shows that a 2-bit cache can look fine on perplexity and fail on retrieval; ZipCache evaluates retrieval directly but only up to a few thousand tokens.
- **KVSink, IntactKV, PrefixQuant** (`KVSink.md`, `IntactKV.md`, `PrefixQuant.md`). These argue that attention-sink or pivot tokens need lossless keys and values, and keep them in full precision. ZipCache is in tension with that: it reports 100% on 200-line retrieval and near-FP16 GSM8k on three of four models with no prompt token kept in full precision (Tables A, 3). It never tests the question directly. In its own toy example the normalized score demotes the first token out of the salient set (Fig. 3(a)); in Fig. 3(c) the earliest indices still appear near the top of the lower panel. KVSink's objection to attention-score saliency (cost, and scores unavailable under FlashAttention) is the problem ZipCache's probes address, at a measured 10.4% prefill cost over FP16 (Table A). IntactKV's Theorem 1 bounds the attention-output error by norms of the key and value errors uniformly over tokens; the first-order formula in this note is the per-token, attention-weighted version of the same idea.
- **Coupled Quantization, CommVQ** (`CoupledQuantization.md`, `CommVQ.md`). Learned vector codebooks, aimed at 1 to 2 bits per element and trained offline. ZipCache stays scalar and data-free and sits at 3.2 to 3.6 payload bits (60% to 80% of tokens at 4 bits). Different regime; the saliency idea is orthogonal and could set the code width per token.
- **QServe, Atom, QuaRot** (`QServe.md`, `Atom-verified.md`, `QuaRot.md`). These use a uniform 4-bit cache with asymmetric per-head ranges (QuaRot: group size 128, the head dimension). For a per-token, per-head layout Eq. (A)'s accounting gives $n=128$, 0.25 bits of overhead, 3.76× (mine). The QuaRot note records a 4-bit cache that is slower than FP16 at batch size 8 and below, which is why ZipCache's missing FP16 decoding reference matters.
- **LLM-QAT, Evaluating Quantized LLMs** (`LLM-QAT-verified.md`, `EvaluatingQuantizedLLMs.md`). LLM-QAT reports that post-training 4-bit KV quantization collapses; the evaluation study finds KV4 mostly safe except on long context. ZipCache's Table 1 locates the weak spot: per-token min-max with no channel handling loses 6.07 points at 4 bits, and channel-aware layouts recover all but 1.14.
- **SmoothQuant, AWQ** (`SmoothQuant.md`, `AWQ.md`). $c_i=\sqrt{\max|X_i|}$ is the activation half of SmoothQuant's scale at migration strength 0.5, applied to a cached tensor and stored rather than folded into weights. AWQ's remark that mixed precision is hardware-unfriendly applies here: ZipCache mixes 4-bit and 2-bit tokens and describes no kernel.
- **Survey** (`QuantizationSurvey.md`). Its open question on keeping cache information that is rarely used at first but critical later is the failure mode of any past-attention saliency, including this one.

## Open questions and research hooks

1. **Clean test of the metric.** Run Eq. 7 and Eq. 8 inside the same quantizer at the same ratio, with seeds, on GSM8k and line retrieval. Add the flat-under-uniform variant $\bar p_i$ (row $k$ weighted by $k$) and a squared-attention variant suggested by the MSE formula. Prediction: Eq. 8 beats Eq. 7 mainly through the last few dozen tokens; $\bar p_i$ should matter most for long prompts where $H_l$ is largest.
2. **Automatic saliency ratio** (the authors' stated gap). Choose the 4-bit set per layer by a fixed share of normalized attention mass instead of a fixed share of tokens, and check whether one threshold reproduces the hand-set 60%, 70% and 80%.
3. **Error-aware allocation.** Rank by $\tilde p_i^{\,2}$ times each token's own step size squared (its range is known at compression time) rather than by $\tilde p_i$. Test at equal average bits.
4. **Probe budget.** Sweep the probe share (1% to 20%) and the recent/random split, and replace the fixed 10% share by a fixed number of probes (for example 64 to 256) so that memory is truly $O(l)$. Report variance over probe seeds.
5. **Sinks.** Add KVSink-style detection (no attention scores needed) and keep at most five sink tokens in FP16 on top of 4/2. If accuracy does not move, 4 bits are enough for sinks under channelwise and CST layouts, which would contradict the sink-preservation papers for this quantizer.
6. **Late-needed tokens.** Build prompts where a fact receives little attention during early generation and is required later (multi-key retrieval). Measure how often it has been cut to 2 bits and what that costs.
7. **Requantization drift.** Generate 1k to 4k tokens and compare re-partitioning and re-quantizing the old cache every 100 steps against quantizing each token once and never revisiting it. This also settles the ambiguity in Algorithm 3.
8. **Exponent of the channel scale.** Sweep $c_i=M_i^{\alpha}$ for $\alpha$ in {0, 0.25, 0.5, 0.75, 1} at 2 and 4 bits, with percentile ranges as an alternative to the maximum, and try CST on keys.
9. **Per-layer budgets.** Keep the average bits fixed and let the saliency ratio vary by layer using a sensitivity score (for example the Fisher weights of KVQuant).
10. **With weight PTQ.** Combine with W4 or W3 weights (AWQ or GPTQ) and test whether the losses add or compound.
11. **Real footprint.** Implement packed 2-bit and 4-bit storage, then measure peak memory and decoding latency against FP16 with FlashAttention, at batch sizes 1 and 8.
12. **Longer contexts and standard suites.** LongBench, RULER and 16K to 128K inputs, to compare with KIVI and KVQuant on their own ground.

## Reproducibility

- **Hyper-parameters given**: 4-bit salient and 2-bit regular tokens (p.8); saliency ratio per table (40%, 60%, 70%, 80%); probes 10% = 5% recent + 5% random (p.7); recompression every 100 generated tokens (p.8); keys channelwise, values CST with $c_i=\sqrt{\max|X_i|}$ (pp.5, 8); min-max asymmetric quantizer (Eq. 5); groupwise baseline with $n=32$ (Table 1); efficiency runs at batch size 8 on an A100 (pp.9, 13).
- **Not given**: checkpoint variants; the few-shot CoT prompt and generation settings; batch size and maximum new tokens for the accuracy runs; how saliency is combined over heads; whether channel statistics are shared across the batch; configurations of H2O, GEAR, KIVI and MiKV (except KIVI's 32-token window on HumanEval); the formula behind the mixed-precision and baseline compression ratios; the saliency ratio used in Figure 5; what one decoding-phase latency measurement in Figure 6(b) covers; FlashAttention version; whether the cache is physically packed.
- **Seeds**: none reported. The random half of the probes makes runs non-deterministic.
- **Code**: none in this version. [FROM MEMORY] https://github.com/ThisisBillhe/ZipCache.
- **Runtime**: no offline cost. Online cost only as in Table A (prefill 2584.01 ms at batch 8, 3072 tokens, against 2340.11 ms for FP16) and the relative labels of Figure 6.
- **What I could verify from the PDF alone**: Eqs. A-C (recomputed), the toy example of Fig. 3(a), every accuracy difference quoted in the text, and the 38.0% latency figure from Table A. The five mixed-precision ratios are reproducible only through the reconstructed formula in the Mathematics section.
