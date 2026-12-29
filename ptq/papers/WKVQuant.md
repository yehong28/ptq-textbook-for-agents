# WKVQuant: Quantizing Weight and Key/Value Cache for Large Language Models Gains More

- **Title check (p.1)**: page 1 prints exactly the title above. It matches the assigned paper and the filename.
- **PDF**: `ptq/inbox/pdf/WKVQuant.pdf` (13 pages; page count, p.1 title and arXiv stamp confirmed with pypdf on the local file)
- **Authors (p.1)**: Yuxuan Yue*, Zhihang Yuan*, Haojie Duanmu, Sifan Zhou, Jianlong Wu, Liqiang Nie (* equal contribution)
- **Affiliations (p.1)**: Harbin Institute of Technology (Shenzhen) (Yue, Wu, Nie); Houmo AI (Yuan, Zhou); Shanghai Artificial Intelligence Laboratory and Shanghai Jiao Tong University (Duanmu)
- **Venue / status**: none printed on any page; there is no conference line and no under-review line. On the evidence of the PDF it is an arXiv preprint. [mine] The layout is ACL-style: an unnumbered Limitations section follows the conclusion (p.9).
- **arXiv stamp (p.1 margin)**: arXiv:2402.12065v2 [cs.LG], 20 Feb 2024
- **Code**: no repository for the method is printed anywhere in the 13 pages. The only URL is the memory-analysis tool in the reference list: LLMViewer, https://github.com/hahnyuan/LLMViewer, accessed 14 February 2024 (p.11).
- **Scope**: 4-bit weights plus a 4-bit KV cache (W4KV4); every other activation stays FP16. One bit-width only. Of use to a weight-PTQ project for (a) a multi-block lookahead loss for learned weight clipping, (b) a cache quantizer with a static per-channel part and a dynamic per-token part, (c) the rule of quantizing the cache after use instead of before, and (d) a worked case of how that rule changes what perplexity measures.

## Read coverage

- 13 pages, all read in full: main text pp.1-8 (Sections 1-5), Limitations p.9, references pp.9-11, appendix A.1-A.5 pp.12-13. No page was skimmed.
- Read both ways: the page-marked text `ptq/inbox/text/WKVQuant.txt` and all five rendered chunks under `ptq/inbox/text/2402.12065/` (p001-003 through p013-013). Equations 1-5, Tables 1-11 and Figures 1-6 were all seen as typeset.
- Extra check on p.5: the exponents in Eq. 3 and Eq. 4 were confirmed from the font sizes in the PDF text layer. In Eq. 4 the characters N, minus and 1 are all set in the superscript font, both in the clamp bound and in the definition of h. This matters for a discrepancy noted under Mathematics.
- Not recoverable: bar heights in Figure 2 (p.2) and Figure 3 (p.3). No values are printed, so I give axis ticks and visual order only. Figure 1 (p.1) is a schematic with no ticks. Figures 4-6 are diagrams and were read from the render.
- Paper prose is paraphrased, not quoted. Numbers, equations, table cells and identifiers are as printed.
- Tags: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic or criticism. Statements about other papers come from the notes in `ptq/papers/`, not from re-reading those PDFs.

## Core problem

An LLM at inference holds three kinds of memory (Sec. 3.1, p.3): the weights; the KV cache, which must survive the whole generation and grows with batch size and sequence length; and temporary activations, which can be freed once consumed. The paper's example is LLaMA-13b at about 26 GB of FP16 weights (p.1, p.3). The two standard recipes each leave a gap (pp.1, 3-4):

- Weight-only quantization (W4, activations FP16) costs little accuracy but leaves the cache in FP16, so memory stays high at long context or large batch.
- Weight-activation quantization (W4A4) shrinks the cache too, but it quantizes every temporary activation and loses a lot of accuracy.

The paper argues that temporary activations are the wrong place to spend accuracy, for three reasons (p.2):

1. They are a small share of memory (Figure 2, p.2, an LLMViewer analysis of LLaMA-2-13b; Sec. 3.1, p.3).
2. They are by far the most sensitive tensor class (Table 1).
3. Decoding is bound by memory access to weights and cache, so low-precision arithmetic on temporaries buys little latency (p.2; Figure 3, p.3; p.4).

**Table 1 (p.3)**: WikiText2 perplexity of LLaMA-2-13b when one tensor class at a time is quantized. FP16 is 4.88. Weights by GPTQ; activations by dynamic per-token quantization.

| | Weight | KV Cache | Temporary Act |
|---|---|---|---|
| INT8 | 4.89 | 4.88 | 4.92 |
| INT4 | 4.99 | 5.27 | 785.56 |

Claimed fix (pp.2, 4): quantize weights and the KV cache only, with three parts.

- **Past Only Quantization (POQ)**: attention uses the current token's key and value in full precision; only entries read back from the cache are quantized (Sec. 3.3).
- **Two-dimensional Quantization (2D-Quantization)**: a learned static per-channel shift and scale of K and V, followed by dynamic per-token quantization (Sec. 3.4).
- **Cross-block Reconstruction Regularization (CRR)**: the quantization parameters of block i are learned against the output of block i+k-1, with mean absolute error (Sec. 3.5).

Claimed outcome (abstract p.1; p.2): memory about equal to W4A4, accuracy near W4. The paper also claims to be the first method aimed at weight plus KV-cache quantization (p.3, p.4).

In plain terms [mine]: a simulated-quantization pipeline normally fake-quantizes K and V before they are used, so even one forward pass over a prompt sees cache error. POQ quantizes after use. A prompt is then processed with no cache error at all, and cache error first affects the prediction of the second generated token. That is why the W4KV4 perplexity and zero-shot numbers are, by the paper's own statement (p.7), W4 numbers, and why only the LongBench columns say anything about the cache quantizer.

## Mathematics

Five numbered equations (pp.5-6). No theorem, bound or derivation beyond the algebra of Eq. 1-2. POQ has no equation in the paper; I formalise it. Everything tagged [mine] is my derivation.

### Notation (Sec. 3.4, p.5)

One key or value projection: input $\mathbf X\in\mathbb R^{T\times C_{in}}$ ($T$ tokens), weight $\mathbf W\in\mathbb R^{C_{in}\times C_{out}}$, bias $\mathbf B\in\mathbb R^{1\times C_{out}}$, output $\mathbf Y=\mathbf X\mathbf W+\mathbf B$. $\mathbf Y$ is the tensor that goes into the KV cache. $N$ is the target bit-width, $\oslash$ and $\odot$ are element-wise division and multiplication, $\lfloor\cdot\rceil$ is rounding.

### 2D-Quantization, static part: channel smoothing (Eq. 1-2, p.5)

Learnable per-channel shift $\delta\in\mathbb R^{1\times C_{out}}$ (aligns channel centres) and scale $s\in\mathbb R^{1\times C_{out}}$ (aligns channel ranges). Eq. 1:

$$\mathbf Y=\underbrace{(\mathbf Y-\delta)\oslash s}_{\tilde{\mathbf Y}}\odot s+\delta$$

Eq. 2, absorbing the forward half into the projection:

$$\tilde{\mathbf Y}=(\mathbf X\mathbf W+\mathbf B-\delta)\oslash s=\mathbf X\underbrace{(\mathbf W\oslash s)}_{\tilde{\mathbf W}}+\underbrace{(\mathbf B-\delta)\oslash s}_{\tilde{\mathbf B}}$$

Skipped step [mine]: $[\mathbf X\mathbf W]_{t,c}/s_c=\sum_iX_{t,i}\,W_{i,c}/s_c$, so $\tilde{\mathbf W}$ is $\mathbf W$ with column $c$ (everything feeding output channel $c$) divided by $s_c$.

Stated beside Eq. 2 (p.5): quantization is then applied to the smoothed weight and bias, which I read as the weight quantizer of Eq. 4 acting on $\tilde{\mathbf W}$ instead of $\mathbf W$; and only part of the parameters can be absorbed this way. The un-smoothing half of Eq. 1, $\odot s+\delta$, is not discussed anywhere in the paper. The idea is credited to SmoothQuant and Outlier Suppression+ (p.5).

### 2D-Quantization, dynamic part: token-wise quantizer (Eq. 3, p.5)

$$Q_t(\tilde{\mathbf Y})=\mathrm{clamp}\!\left(\left\lfloor\frac{\tilde{\mathbf Y}-m}{n}\right\rceil,\;-2^{N-1},\;2^{N-1}-1\right),\qquad n=\frac{\max(\mathrm{abs}(\tilde{\mathbf Y}-m))}{2^{N-1}},\qquad m=\mathrm{mean}(\tilde{\mathbf Y})$$

max, abs and mean are computed dynamically in the token dimension (p.5); my reading is one $(m,n)$ per token, taken over that token's channels. The paper adds that they can be computed within finer groups, with 128 values per group as its example (p.5), and 128 is the KV group size used in the experiments (p.6). Stated purpose of subtracting the per-token mean: outliers affect the per-token range less (p.5).

### What the two parts amount to [mine]

Stored objects: integer codes $q_{t,c}$; two numbers $(m_{t,g},n_{t,g})$ per token $t$ and group $g$; the static $(s_c,\delta_c)$. The dequantizer is not printed. The one consistent with Eq. 1 and Eq. 3 is

$$\hat y_{t,c}=s_c\,\big(n_{t,g(c)}\,q_{t,c}+m_{t,g(c)}\big)+\delta_c .$$

So the step size of element $(t,c)$ is a product of a static per-channel factor and a dynamic per-token factor, $\Delta_{t,c}=s_c\,n_{t,g(c)}$, and its offset is $s_c\,m_{t,g(c)}+\delta_c$. That rank-one step-size model is what the name describes. Consequences:

- **Error model.** Away from the clamp the rounding error is at most $s_cn_{t,g}/2$, with variance about $s_c^2n_{t,g}^2/12$ under a uniform-rounding assumption. A channel with a large learned $s_c$ gets proportionally coarse absolute resolution.
- **Gauge freedom.** Multiplying every $s_c$ of a group by $a>0$ divides $\tilde y$, $m$ and $n$ by $a$, leaves the codes unchanged, and leaves $s_cn$ and $s_cm$ unchanged. Replacing $\delta_c$ by $\delta_c+b\,s_c$ for every channel of a group shifts $\tilde y$ and $m$ by $-b$ and again changes nothing. A group of $G$ channels therefore has $2G-2$ effective static parameters, not $2G$: only the ratios of $s$ inside a group matter, and $\delta$ matters only up to a multiple of $s$.
- **Top-of-range clipping.** With $n=\max|\tilde y-m|/2^{N-1}$, an element with the largest positive deviation maps to $+2^{N-1}$ and is clamped to $2^{N-1}-1$, one full step short. The most negative code is reachable. At $N=4$ a positive extreme is stored as 7/8 of its deviation. There is no learned or fixed clip on the cache range.
- **Metadata.** Two numbers per token per group of $G$ values: $\bar b=N+2p/G$ bits per element with $p$ bits each. At $N=4$, $G=128$ that is 4.25 bits with FP16 parameters and 4.125 with 8-bit. The paper gives neither the precision of $m,n$ nor this overhead, and Table 7 does not count it (see the memory model below).
- **Group = head.** The head dimension is 128 for LLaMA-2 (QuaRot and EvaluatingQuantizedLLMs notes) and, [FROM MEMORY], for LLaMA-7B and 13B as well, so a contiguous group of 128 is one attention head: the dynamic part is per-token, per-head quantization. The paper does not say whether its groups are aligned to heads.

### Where the inverse transform goes [mine]

Eq. 1 needs $\odot s+\delta$ applied to the dequantized cache before use. The paper is silent on where. Three cases:

- **Values.** Attention weights $a_{tj}$ with $\sum_ja_{tj}=1$, output projection $W_o$:

$$o_t=\Big(\sum_ja_{tj}v_j\Big)W_o=\Big(\sum_ja_{tj}\tilde v_j\Big)\big(\mathrm{diag}(s)\,W_o\big)+\delta W_o .$$

  The scale folds into the input side of $W_o$ and the shift becomes a constant bias; this holds head by head. Two costs: input-side scaling changes what the weight quantizer of $W_o$ sees (a SmoothQuant-type trade), and LLaMA projections have no bias to hold $\delta W_o$ or the $\tilde{\mathbf B}$ of Eq. 2 (the OS+ note records that a bias-free model has nowhere free to put a migrated shift).
- **Keys, no positional rotation.** Logit $\ell_{tj}=q_tk_j^\top$ with $k_j=\tilde k_j\odot s+\delta$:

$$\ell_{tj}=(q_t\odot s)\,\tilde k_j^\top+q_t\delta^\top .$$

  The second term does not depend on $j$ and cancels in the softmax. The scale folds into the output channels of the query projection; the shift is free.
- **Keys with RoPE.** The models used here rotate fixed pairs of query and key channels by position-dependent angles after the projection ([FROM MEMORY] for LLaMA and LLaMA-2; the KVQuant note describes the rotation). With $R_j$ the rotation at position $j$, $R_j(\tilde k_j\odot s+\delta)=R_j\,\mathrm{diag}(s)\,\tilde k_j+R_j\delta$. $R_j$ commutes with $\mathrm{diag}(s)$ only if $s$ is equal on the two channels of every rotated pair, and $R_j\delta$ depends on $j$, so the shift no longer cancels in the softmax. The key-side inverse therefore cannot be folded exactly unless $s$ is tied within pairs and $\delta=0$; otherwise it is an explicit multiply-add on the dequantized keys before rotation, at every decode step. If the smoothing is instead applied to post-rotation keys, Eq. 2 does not hold, because the map from $\mathbf X$ to a rotated key is not one fixed linear layer. The paper never mentions RoPE or which side of it is cached. QuaRot meets the same obstacle and resolves it explicitly: by that note, RoPE sits between the weights and the product, so its key transform cannot be fused and is applied online after RoPE.

### Producer-side scaling is free for the weight quantizer [mine]

For the quantizer of Eq. 4, dividing every weight that feeds output channel $c$ by $s_c>0$ divides $\max$, $\min$ and $h$ by $s_c$ and leaves $\lfloor\mathbf W/h\rceil$ and $z$ unchanged. If quantization groups do not mix output channels (true for the usual g128 layout of 128 input weights per output channel; the grouping axis is not stated in the paper), $Q(\mathbf W\oslash s)$ dequantizes to exactly $\hat{\mathbf W}\oslash s$. So $s$ costs the producing projections $W_k$, $W_v$ nothing, and $\delta$ only adds a bias. Two consequences:

1. Full normalisation of every K/V channel is free on the producer side, which fits the initialisation of $s$ at the channel maximum absolute value (p.6). Any cost sits on the consumer side ($W_o$) or in an explicit rescale.
2. In a prefill-only evaluation, where POQ removes the cache quantizer, $s$ and $\delta$ drop out of the network function if the inverse is applied explicitly; if the value-side inverse is folded they act only through the changed quantization of $W_o$. What is left of WKVQuant there is learned weight clipping, trained with the lookahead loss while cache noise was switched on.

### Weight quantizer (Eq. 4, p.5)

Adopted from OmniQuant (learnable weight clipping, LWC):

$$\mathbf W_q=\mathrm{clamp}\!\left(\left\lfloor\frac{\mathbf W}{h}\right\rceil+z,\;0,\;2^{N-1}\right),\qquad h=\frac{\gamma\max(\mathbf W)-\beta\min(\mathbf W)}{2^{N-1}},\qquad z=-\left\lfloor\frac{\beta\min(\mathbf W)}{h}\right\rceil$$

with $\gamma,\beta$ trainable clipping parameters. As printed, the clamp bound and the denominator of $h$ are both $2^{N-1}$. [mine] OmniQuant's equation, per that note, has $2^N-1$ in both places. With $2^{N-1}$ a 4-bit quantizer would have 9 levels (0 to 8), so I read this as a typesetting slip and not a different quantizer; the equation above is as printed. The parameterisation of $\gamma,\beta$ (OmniQuant uses a sigmoid) and their granularity are not stated; the paper only says they are initialised as in OmniQuant (p.6).

### Past Only Quantization (Sec. 3.3, pp.4-5; Figure 5, p.4)

No equation in the paper. In words: the conventional order quantizes and dequantizes the current key and value before the forward pass uses them (Figure 5a: quantize, concat, dequantize, cache, forward). POQ keeps the current token's key and value in raw FP16, concatenates them with the dequantized past cache for the forward pass, and writes the quantized current token to the cache for later steps (Figure 5b: quantize, concat, dequantize, concat, cache, forward). In prefill all keys and values used by attention are full precision, so the network matches weight-only quantization; in decode the exact current token is combined with the quantized past (p.5).

Formalisation [mine]. One layer, decode step $t$, with $D(\cdot)$ meaning dequantize then un-smooth:

$$\hat K_t=\big[D(Q_t(\tilde k_1)),\dots,D(Q_t(\tilde k_{t-1})),\,k_t\big],\qquad \hat V_t=\big[D(Q_t(\tilde v_1)),\dots,D(Q_t(\tilde v_{t-1})),\,v_t\big],\qquad o_t=\mathrm{softmax}\big(q_t\hat K_t^\top\big)\hat V_t .$$

Holding the layer input fixed, the output error is

$$\hat o_t-o_t=\sum_{j<t}\hat a_{tj}\,(\hat v_j-v_j)+\sum_{j\le t}(\hat a_{tj}-a_{tj})\,v_j,\qquad \hat\ell_{tj}-\ell_{tj}=q_t(\hat k_j-k_j)^\top\ (j<t),\qquad \hat\ell_{tt}=\ell_{tt}.$$

Consequences [mine]:

1. Any evaluation that is a single forward pass (perplexity, log-likelihood scoring of multiple-choice answers) runs with no cache error: the model is exactly the W4 model. The paper says so itself (p.7).
2. In generation the first new token is still predicted by the W4 model. Cache error enters from the second new token on.
3. At decode POQ removes exactly the $j=t$ terms, so its worth there scales with the attention a token pays to itself (to first order a logit error $\epsilon$ on the self term moves $2a_{tt}(1-a_{tt})|\epsilon|$ of attention mass, and the value term carries weight $a_{tt}$). Exact prefill removes all terms for all prompt tokens at every layer. The large POQ effect in Table 5 is therefore most plausibly the lossless prefill of a prompt thousands of tokens long, not the one exact token at decode. The paper does not separate the two.
4. No extra persistent memory: the current token's FP16 key and value exist anyway before they are quantized.
5. POQ is an inference-order rule, independent of the quantizer. It can be applied to any cache quantizer, including the baselines.

### Cross-block Reconstruction Regularization (Eq. 5, p.6)

Motivation as stated (pp.5-6): OmniQuant-style training minimises a local reconstruction loss between the quantized and FP block outputs; such a loss is biased against the final task loss because activations differ in their effect on the network output (citing PTQ4ViT, PD-Quant and LiDAR-PTQ), and a squared loss is dominated by activation outliers. Eq. 5:

$$\arg\min_{\gamma,\beta,s,\delta}\ \mathrm{MAE}\big(\hat y_{i+k-1},\;y_{i+k-1}\big)$$

where $k$ is the number of blocks used, $\hat y_{i+k-1}$ and $y_{i+k-1}$ are the quantized and full-precision outputs after block $i+k-1$, and $x_i$ is described as the raw input of the original $i$-th decoder block (p.6).

Explicit form [mine], with $F_j$ the FP16 block $j$ and $\hat F_i$ block $i$ with quantized weights and, during calibration, quantized K and V:

$$y_{i+k-1}=F_{i+k-1}\circ\cdots\circ F_{i+1}\circ F_i(x_i),\qquad \hat y_{i+k-1}=F_{i+k-1}\circ\cdots\circ F_{i+1}\circ\hat F_i(x_i;\gamma,\beta,s,\delta),$$

$$\mathrm{MAE}(\hat y,y)=\frac1{TC}\sum_{t,c}\big|\hat y_{t,c}-y_{t,c}\big| .$$

The paper does not write MAE out; this is the standard definition. Figure 4 (p.4) labels blocks $i+1,\dots,i+k-1$ as FP16 layers, and Figure 6b (p.6) draws them in the FP16 colour in both branches with one $x_i$ feeding both. Only block $i$'s parameters are trained. $k=1$ is block-wise reconstruction with an L1 loss.

First-order reading [mine]. Let $e_i=\hat y_i-y_i$ and $G_i=F_{i+k-1}\circ\cdots\circ F_{i+1}$. Then $\hat y_{i+k-1}-y_{i+k-1}=G_i(y_i+e_i)-G_i(y_i)\approx J_{G_i}(y_i)\,e_i$. The block-wise loss measures $\|e_i\|_2^2$; CRR measures $\|J_{G_i}e_i\|_1$; a network-output loss would use the Jacobian of all remaining blocks ($k=L-i+1$). The claim that CRR is closer to the final-output error (p.6) is the claim that the Jacobian of $k-1$ successors is a better metric than the identity. It is not measured: no correlation between either loss and final logits or perplexity is shown. Two caveats: the successors are FP16 during calibration but quantized at deployment, so the Jacobian is not the deployed one; and the cost per step grows linearly in $k$.

MAE against MSE [mine]: $\partial\mathrm{MAE}/\partial\hat y=\mathrm{sign}(\hat y-y)/(TC)$ and $\partial\mathrm{MSE}/\partial\hat y=2(\hat y-y)/(TC)$. Under L1 every element pushes with equal magnitude, so a few massive residual entries cannot dominate the update. This is the paper's outlier argument (p.6) in gradient form.

### Memory model behind Table 7 [mine]

Table 7 (p.8) is reproduced to the printed decimal in all 24 cells by

$$M=\frac{b_W}{8}\,P_{lin}+\frac{b_{KV}}{8}\cdot2\,L\,d\cdot B\cdot T\quad\text{bytes},\qquad 1\ \mathrm{GB}=10^9\ \text{bytes},$$

with $P_{lin}$ the weights of the seven linear layers per block only ($6.476\times10^9$ for 7B, $12.688\times10^9$ for 13B), $L,d$ = 32, 4096 and 40, 5120, feed-forward widths 11008 and 13824 ([FROM MEMORY] for all LLaMA-2 dimensions; none are printed), $b_W,b_{KV}\in\{16,4\}$, and the row labelled len=9012 computed with $T=8192$. Examples: LLaMA-2-7b, bs=16, len=2048: FP 12.95+17.18 = 30.13, W4 3.24+17.18 = 20.42, W4KV4 3.24+4.29 = 7.53 (printed 30.1, 20.4, 7.5). LLaMA-2-13b, bs=1, len=2048: 25.376+1.678 = 27.053, 6.344+1.678 = 8.022, 6.344+0.419 = 6.763 (printed 27.1, 8.0, 6.8).

What this shows:

- The table is an analytic bit count, not a measurement. Weights are counted at exactly 4.00 bits and the cache at exactly 4.00 bits: no group-128 scale and zero-point for weights (the OmniQuant note records 4.16 effective bits at g128), no per-token $(m,n)$ for the cache (4.25 bits with FP16 parameters), no embedding or output-head weights.
- Temporaries contribute less than the rounding of 0.1 GB in the decode phase, so W4KV4 and W4A4 are identical by construction of the model.
- The row label len=9012 does not fit its numbers. With 9012 tokens the six cells would be 17.7 / 8.0 / 4.4 (7b) and 32.8 / 13.7 / 8.2 (13b); the printed 17.2 / 7.5 / 4.3 and 32.1 / 13.1 / 8.0 are the values for 8192, the length used in Figure 2. A second sign: W4 at len=2048 equals W4KV4 in this row for both models (4.3 and 8.0), which requires a length close to four times 2048.

### Assumptions the method rests on

- Decoding is bound by memory access, so FP16 temporaries cost little time (p.2, p.4). Supported only by Figure 3 at batch size 1, whose source is not stated.
- Temporary activations are a negligible share of memory (Figure 2; analytic).
- Stationarity: per-channel $s,\delta$ learned on 128 segments of 2048 WikiText2 tokens carry over to other inputs, domains and positions beyond 2048 (implicit; not tested).
- A k-block lookahead loss tracks the final-output error better than a one-block loss (p.6; asserted with citations, not measured).
- The KV cache is not exercised by the calibration data, so POQ is switched off during training and on afterwards (p.6; A.3, p.12). Training therefore sees K and V quantized at every position, which is not the inference condition.

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 3.3-3.5, Sec. 4.1, A.3 and Figures 4-6; comments mark what is not stated.

```
CALIBRATION (offline, once)
inputs: FP16 model with L decoder blocks; 128 segments x 2048 tokens of WikiText2 (p.6); N = 4; k = 5 (p.6)
for i = 1 .. L:                                  # handling of the last k-1 blocks: not stated
    x_i <- input of block i                      # from the FP or the already-quantized prefix: not stated;
                                                 # p.6 calls it the raw input of the original block; Fig. 6 feeds one x_i to both branches
    init delta <- per-channel mean of K (and of V) on the calibration data        (p.6)
         s     <- per-channel maximum absolute value                              (p.6)
         gamma, beta <- as in OmniQuant                                           (p.6)
    for 5 epochs, batch size 1, AdamW, weight decay 0,
        lr 5e-4 for (s, delta), lr 1e-2 for (gamma, beta):                        (p.6; A.3 p.12)
        y     <- F_{i+k-1}( ... F_{i+1}( F_i(x_i) ) )                 # all FP16
        B_i'  <- block i with
                   K, V projections: W~ = W / s, B~ = (B - delta) / s             (Eq. 2)
                   all linear weights quantized with LWC, group size 128          (Eq. 4; p.6)
                   K and V of every token quantized with Q_t, group 128, then dequantized   (Eq. 3; POQ off, p.6)
        y_hat <- F_{i+k-1}( ... F_{i+1}( B_i'(x_i) ) )                # successors FP16 (Fig. 4, Fig. 6b)
        loss  <- MAE(y_hat, y)                                                    (Eq. 5)
        update gamma, beta, s, delta of block i
    fix block i                                                       # implied, not stated

INFERENCE with POQ (Sec. 3.3, Fig. 5b)
prefill, each layer:
    K, V <- projections with quantized weights, FP16 activations
    attention over K, V in full precision                             # no cache error
    cache <- Q_t(K~), Q_t(V~)                                         # INT4 codes plus per-token, per-group (m, n)
decode step t, each layer:
    k_t, v_t (FP16)
    K_past, V_past <- dequantize(cache)                               # step (3)
    attention over concat(K_past, k_t), concat(V_past, v_t)           # steps (4), (6)
    cache <- concat(cache, Q_t(k~_t), Q_t(v~_t))                      # steps (1), (2), (5)
```

Cost:

- Calibration data: 128 x 2048 tokens (p.6). 5 epochs at batch size 1 is 640 optimizer steps per block [mine].
- Each step runs k = 5 blocks forward for the target and 5 forward plus backward for the student, roughly k times a one-block reconstruction step, and has to hold the activations of k blocks for backpropagation [mine]. The paper claims no significant increase in compute or memory (p.6), then lists the longer optimisation as a limitation: about 3 hours for a 7b model and about 4 hours for a 13b model (p.9), on a single Nvidia A100 (p.6). Calibration memory is not reported.
- Inference cost is not measured anywhere. Per decode step and layer the scheme needs a mean and a max per group for the new token, a dequantization of the whole past cache, and the un-smoothing if it is not folded [mine]. Figure 3 gives relative time only, without values.
- Figure 4 (p.4) marks the Q, K, V, Out, Up, Gate and Down projections as INT4 weights, the K and V caches as INT4, and Norm, Matmul and Softmax, SiLU and Multiply as FP16 operations.

## Experimental setup

- **Models (p.6)**: LLaMA-2-7B, LLaMA-2-13B, LLaMA-7B, LLaMA-13B. Base models; no chat variants are named.
- **Bit-widths**: WKVQuant at W4KV4 only. Baselines: GPTQ at W4, OmniQuant at W4A4, OmniQuant† at W4KV4 (p.6). Table 1 alone has INT8 and INT4 for one tensor class at a time (p.3). No 2-bit or 3-bit result anywhere.
- **Quantized tensors**: all block linear weights and the K and V caches; temporary activations FP16 (Figure 4, p.4). Whether embeddings and the output head are quantized is not stated.
- **Granularity**: weights at group size 128 for all methods (p.6), asymmetric with learned clipping (Eq. 4). KV cache: static per-channel $s,\delta$; dynamic per-token mean-centred symmetric quantizer at group size 128 (Eq. 3; p.6).
- **OmniQuant† (p.6)**: built by the authors because no weight plus KV-cache method existed. It combines the weight scaling parameter of W4 OmniQuant with the query/key scaling parameter of W4A4 OmniQuant. Not stated: its K/V quantizer and group size, whether it runs with POQ, its epochs.
- **Calibration (p.6)**: 128 randomly selected 2048-token segments from WikiText2 (split not stated). AdamW, zero weight decay, lr 5e-4 for 2D-Quantization and 1e-2 for LWC, batch size 1, 5 epochs, k = 5, POQ off during training. A.3 (p.12) repeats this.
- **Baselines and their sources**: not stated for any baseline. [mine] The GPTQ values are within 0.02 of both the AWQ note's GPTQ-R row and the OmniQuant note's GPTQ row without matching either in all four cells, and the OmniQuant W4A4 values differ from the OmniQuant paper's, so they look re-run. The GPTQ calibration set is not stated (the GPTQ note records C4 as that method's default).
- **Tasks (p.7)**: LongBench framework on six datasets (Table 9); zero-shot accuracy on PIQA, ARC-Challenge, HellaSwag and WinoGrande (the text says five tasks and names four); perplexity on WikiText2, PTB and C4.

**Table 9 (Appendix A.2, p.12)**, with sample counts from the A.2 text:

| Dataset | Task type | Metric | Length | Samples |
|---|---|---|---|---|
| Qasper | Single-doc QA | F1 | 3619 | 200 |
| 2WikiMultihopQA | Multi-doc QA | F1 | 4887 | 200 |
| HotpotQA | Multi-doc QA | F1 | 9151 | 200 |
| TriviaQA | Few-Shot QA | F1 | 8209 | 200 |
| LCC | Code | Edit Sim | 1235 | 500 |
| MultiFieldQA-en | Single-doc | F1 | 4559 | 150 |

The unit of Length is not printed. [FROM MEMORY] These equal LongBench's own average-length column, which counts words for English and code.

- **Not stated**: LongBench truncation length, maximum new tokens, prompt templates and decoding rule; perplexity sequence length and the C4 subset; the zero-shot harness and its version. [FROM MEMORY] LLaMA has a 2048-token context and LLaMA-2 a 4096-token context, so prompts of the lengths in Table 9 must be truncated; LongBench caps generation at 32 tokens for 2WikiMultihopQA, HotpotQA and TriviaQA, 64 for LCC and MultiFieldQA-en, and 128 for Qasper. Unverified against the paper.
- **Memory and time analysis**: LLMViewer for memory (Sec. 3.1 p.3; Sec. 4.4 p.8). The paper does not describe the tool; my reconstruction of Table 7 shows an analytic bit count, and the SKVQ note describes the same tool as a roofline model. Figure 3 names V100, A6000, A100 and H100; the paper does not say whether it is measured or modelled.
- **Hardware**: optimisation on one Nvidia A100, memory size not given (p.6; A.3 p.12). Evaluation hardware not stated.
- **Seeds, variance**: none reported.

## Results

### Table 2 (p.7): overall results

Longtext avg and Zero-shot avg higher is better; perplexities lower is better.

| Model | Method | Setting | Longtext avg | Zero-shot avg | WikiText2 ppl | PTB ppl | C4 ppl |
|---|---|---|---|---|---|---|---|
| LLaMA-2-7B | - | FP16 | 34.69 | 58.30% | 5.47 | 37.91 | 7.26 |
| | GPTQ | W4 | 34.71 | 57.74% | 5.62 | 241.52 | 7.46 |
| | OmniQuant | W4A4 | 11.16 | 45.44% | 14.34 | 10304.68 | 20.18 |
| | OmniQuant† | W4KV4 | 31.34 | 56.75% | 6.09 | 64.39 | 8.98 |
| | WKVQuant | W4KV4 | 34.48 | 58.38% | 5.64 | 38.85 | 7.49 |
| LLaMA-2-13B | - | FP16 | 34.12 | 61.32% | 4.88 | 50.93 | 6.72 |
| | GPTQ | W4 | 34.06 | 60.55% | 4.99 | 50.25 | 6.84 |
| | OmniQuant | W4A4 | 16.35 | 47.46% | 12.39 | 263.60 | 17.51 |
| | OmniQuant† | W4KV4 | 31.72 | 59.82% | 5.18 | 55.95 | 7.30 |
| | WKVQuant | W4KV4 | 32.52 | 60.34% | 5.00 | 52.36 | 6.89 |
| LLaMA-7B | - | FP16 | 34.80 | 57.68% | 5.67 | 41.15 | 7.34 |
| | GPTQ | W4 | 33.54 | 57.30% | 5.83 | 43.70 | 7.51 |
| | OmniQuant | W4A4 | 7.83 | 46.53% | 11.58 | 231.46 | 16.19 |
| | OmniQuant† | W4KV4 | 28.80 | 56.84% | 6.25 | 51.96 | 8.17 |
| | WKVQuant | W4KV4 | 33.86 | 57.91% | 5.80 | 44.02 | 7.54 |
| LLaMA-13B | - | FP16 | 36.02 | 60.60% | 5.09 | 28.09 | 6.79 |
| | GPTQ | W4 | 35.14 | 60.10% | 5.19 | 29.25 | 6.90 |
| | OmniQuant | W4A4 | 11.55 | 43.56% | 11.18 | 115.38 | 16.37 |
| | OmniQuant† | W4KV4 | 28.79 | 58.92% | 5.64 | 32.78 | 7.86 |
| | WKVQuant | W4KV4 | 35.50 | 60.44% | 5.21 | 27.74 | 6.93 |

The paper's own caveat (p.7): perplexity and zero-shot evaluation do not use the KV cache, so the WKVQuant numbers in those four columns are effectively W4 results because of POQ. Only the Longtext column exercises the quantized cache.

Reading [mine, arithmetic on printed cells; order LLaMA-2-7B, 2-13B, 7B, 13B]:

- Longtext avg, WKVQuant minus FP16: -0.21, -1.60, -0.94, -0.52. Minus GPTQ W4: -0.23, -1.54, +0.32, +0.36. Minus OmniQuant†: +3.14, +0.80, +5.06, +6.71.
- Longtext avg, OmniQuant W4A4 minus FP16: -23.53, -17.77, -26.97, -24.47.
- WikiText2, WKVQuant minus GPTQ: +0.02, +0.01, -0.03, +0.02. C4: +0.03, +0.05, +0.03, +0.03, so GPTQ is ahead on C4 for all four models.
- WikiText2, WKVQuant minus FP16: +0.17, +0.12, +0.13, +0.12.
- PTB is erratic: GPTQ W4 on LLaMA-2-7B is 241.52 against FP16 37.91; OmniQuant W4A4 is 10304.68; FP16 PTB is worse for LLaMA-2-13B (50.93) than for LLaMA-2-7B (37.91); GPTQ beats FP16 on LLaMA-2-13B (50.25) and WKVQuant beats FP16 on LLaMA-13B (27.74 vs 28.09).

### Table 3 (p.7): LongBench scores, 7B models

| Model | Method | Setting | Qasper | 2WikiMultihopQA | HotpotQA | TriviaQA | LCC | Longtext avg |
|---|---|---|---|---|---|---|---|---|
| LLaMA-2-7B | - | FP16 | 7.81 | 7.53 | 8.44 | 84.21 | 65.49 | 34.69 |
| | GPTQ | W4 | 7.68 | 9.35 | 8.55 | 84.88 | 63.12 | 34.71 |
| | OmniQuant | W4A4 | 4.47 | 5.51 | 3.94 | 18.55 | 23.35 | 11.16 |
| | OmniQuant† | W4KV4 | 6.18 | 8.69 | 7.07 | 77.81 | 56.96 | 31.34 |
| | WKVQuant | W4KV4 | 7.57 | 9.64 | 8.31 | 84.11 | 62.79 | 34.48 |
| LLaMA-7B | - | FP16 | 7.19 | 9.60 | 9.70 | 83.49 | 64.04 | 34.80 |
| | GPTQ | W4 | 6.31 | 9.91 | 9.36 | 79.51 | 62.61 | 33.54 |
| | OmniQuant | W4A4 | 2.77 | 4.57 | 3.54 | 13.19 | 15.11 | 7.83 |
| | OmniQuant† | W4KV4 | 4.53 | 8.01 | 7.51 | 66.23 | 57.74 | 28.80 |
| | WKVQuant | W4KV4 | 6.75 | 10.23 | 9.18 | 81.21 | 61.93 | 33.86 |

### Table 11 (Appendix A.5, p.13): LongBench scores, 13B models

| Model | Method | Setting | Qasper | 2WikiMultihopQA | HotpotQA | TriviaQA | LCC | Longtext avg |
|---|---|---|---|---|---|---|---|---|
| LLaMA-2-13B | - | FP16 | 6.55 | 8.32 | 8.86 | 84.97 | 61.92 | 34.12 |
| | GPTQ | W4 | 7.02 | 8.72 | 8.66 | 85.64 | 60.28 | 34.06 |
| | OmniQuant | W4A4 | 4.71 | 5.41 | 4.70 | 28.96 | 37.98 | 16.35 |
| | OmniQuant† | W4KV4 | 6.45 | 8.79 | 8.09 | 81.58 | 53.69 | 31.72 |
| | WKVQuant | W4KV4 | 6.00 | 7.73 | 8.26 | 82.15 | 58.5 | 32.52 |
| LLaMA-13B | - | FP16 | 8.16 | 9.88 | 9.69 | 85.50 | 66.87 | 36.02 |
| | GPTQ | W4 | 6.97 | 10.00 | 9.54 | 84.05 | 65.16 | 35.14 |
| | OmniQuant | W4A4 | 3.75 | 4.84 | 4.44 | 21.09 | 23.66 | 11.55 |
| | OmniQuant† | W4KV4 | 5.35 | 8.31 | 8.33 | 66.14 | 55.84 | 28.79 |
| | WKVQuant | W4KV4 | 6.71 | 9.47 | 9.04 | 86.60 | 65.69 | 35.50 |

Reading of Tables 3 and 11 [mine]:

- The Longtext avg is the unweighted mean of the five printed datasets; all 20 rows reproduce to within one unit of the last digit (five rows look truncated, not rounded: for example 34.696 printed as 34.69). MultiFieldQA-en, the sixth dataset in Sec. 4.1 and Table 9, is not in the average and appears only in Tables 4-5.
- The average is carried by two datasets. For LLaMA-2-7B FP16, TriviaQA and LCC supply 149.70 of the 173.48 total (86%). Qasper, 2WikiMultihopQA and HotpotQA score 6 to 10 F1 at FP16 on these base models and say little.
- WKVQuant against OmniQuant†: higher in 18 of 20 cells. The two losses are on LLaMA-2-13B (Qasper 6.00 vs 6.45, 2WikiMultihopQA 7.73 vs 8.79). On that model the whole average margin comes from LCC: +4.81 on LCC, -0.77 summed over the other four.
- WKVQuant (W4KV4) against GPTQ (W4): higher in 6 of 20 cells; in 0 of 5 on LLaMA-2-13B. On LLaMA-13B the average lead of 0.36 comes from TriviaQA (+2.55) and LCC (+0.53).
- WKVQuant above FP16 in 3 of 20 cells: 2WikiMultihopQA on LLaMA-2-7B (9.64 vs 7.53) and LLaMA-7B (10.23 vs 9.60), TriviaQA on LLaMA-13B (86.60 vs 85.50). GPTQ W4 is above FP16 in 8 of 20 cells. With no variance reported, this puts the noise floor at a point or two per cell.
- LCC is the consistent loser: WKVQuant minus FP16 is -2.70, -3.42, -2.11, -1.18.

### Table 10 (Appendix A.4, p.13): zero-shot accuracy

| Model | Method | Setting | PIQA | ARC-Challenge | HellaSwag | WinoGrande | Zero-shot avg |
|---|---|---|---|---|---|---|---|
| LLaMA-2-7B | - | FP16 | 78.40% | 39.84% | 56.67% | 67.24% | 58.30% |
| | GPTQ | W4 | 78.34% | 38.82% | 56.06% | 66.92% | 57.74% |
| | OmniQuant | W4A4 | 66.15% | 28.15% | 42.04% | 53.67% | 45.45% |
| | OmniQuant† | W4KV4 | 77.09% | 38.99% | 54.17% | 65.43% | 56.75% |
| | WKVQuant | W4KV4 | 78.23% | 40.78% | 56.14% | 67.48% | 58.38% |
| LLaMA-2-13B | - | FP16 | 78.72% | 45.56% | 59.69% | 69.69% | 61.32% |
| | GPTQ | W4 | 78.83% | 43.60% | 59.24% | 68.58% | 60.55% |
| | OmniQuant | W4A4 | 67.02% | 30.54% | 44.83% | 53.90% | 47.46% |
| | OmniQuant† | W4KV4 | 78.07% | 43.17% | 58.22% | 68.74% | 59.82% |
| | WKVQuant | W4KV4 | 78.12% | 43.94% | 58.98% | 68.75% | 60.34% |
| LLaMA-7B | - | FP16 | 78.40% | 38.22% | 56.42% | 66.92% | 57.68% |
| | GPTQ | W4 | 78.18% | 37.62% | 56.11% | 65.98% | 57.30% |
| | OmniQuant | W4A4 | 66.97% | 29.01% | 43.63% | 53.35% | 46.53% |
| | OmniQuant† | W4KV4 | 77.63% | 37.88% | 55.02% | 65.35% | 56.84% |
| | WKVQuant | W4KV4 | 78.23% | 39.76% | 55.75% | 65.58% | 57.91% |
| LLaMA-13B | - | FP16 | 78.78% | 43.94% | 59.10% | 70.08% | 60.61% |
| | GPTQ | W4 | 78.29% | 43.51% | 58.50% | 69.13% | 60.10% |
| | OmniQuant | W4A4 | 64.25% | 24.57% | 41.88% | 52.09% | 43.56% |
| | OmniQuant† | W4KV4 | 78.45% | 40.95% | 57.37% | 70.32% | 58.92% |
| | WKVQuant | W4KV4 | 79.71% | 43.00% | 58.62% | 71.19% | 60.44% |

**The Zero-shot avg is not the mean of the four printed columns** [mine]. It is lower than the four-column mean in all 20 rows, by 1.61 to 2.85 points.

| Model | FP16 printed / 4-col mean | GPTQ printed / 4-col mean | WKVQuant printed / 4-col mean |
|---|---|---|---|
| LLaMA-2-7B | 58.30 / 60.54 | 57.74 / 60.04 | 58.38 / 60.66 |
| LLaMA-2-13B | 61.32 / 63.42 | 60.55 / 62.56 | 60.34 / 62.45 |
| LLaMA-7B | 57.68 / 59.99 | 57.30 / 59.47 | 57.91 / 59.83 |
| LLaMA-13B | 60.61 / 62.98 | 60.10 / 62.36 | 60.44 / 63.13 |

The text announces five zero-shot tasks and names four (p.7). If the average is over five, the missing score would be 48.44 to 52.94 in the FP16 rows and 35.01 to 41.01 in the W4A4 rows, a plausible pattern for a real task, so the likeliest reading is a fifth task that the paper neither names nor prints. The ordering of the four quantized methods is the same under both averages. The order of WKVQuant and FP16 is not: on LLaMA-7B the printed average has WKVQuant ahead (57.91 vs 57.68 for FP16) while the four-column mean has it behind (59.83 vs 59.99); on LLaMA-13B the printed average has it behind (60.44 vs 60.61) while the four-column mean has it ahead (63.13 vs 62.98). Two printed averages also differ between Table 2 and Table 10: LLaMA-2-7B OmniQuant W4A4 is 45.44% in Table 2 and 45.45% in Table 10; LLaMA-13B FP16 is 60.60% and 60.61%.

WKVQuant is above FP16 in 5 of 16 task cells (for example LLaMA-13B PIQA 79.71% vs 78.78% and WinoGrande 71.19% vs 70.08%), which again marks the noise level; by the paper's own account these are W4 results.

### Table 7 (p.8): memory consumption of decoding, GB (LLMViewer)

| Setting | Model | FP | W4 | W4KV4 | W4A4 |
|---|---|---|---|---|---|
| bs=1 len=2048 | LLaMA-2-7b | 14.0 | 4.3 | 3.5 | 3.5 |
| | LLaMA-2-13b | 27.1 | 8.0 | 6.8 | 6.8 |
| bs=1 len=9012 | LLaMA-2-7b | 17.2 | 7.5 | 4.3 | 4.3 |
| | LLaMA-2-13b | 32.1 | 13.1 | 8.0 | 8.0 |
| bs=16 len=2048 | LLaMA-2-7b | 30.1 | 20.4 | 7.5 | 7.5 |
| | LLaMA-2-13b | 52.2 | 33.2 | 13.1 | 13.1 |

W4KV4 equals W4A4 in all six rows at the printed precision. See the memory model under Mathematics: the table is an analytic count, the row label 9012 fits 8192, and metadata is not included. With FP16 $(m,n)$ per token and group the cache would be 4.25 bits, which adds 0.27 GB to the 7.5 GB cell (bs=16, LLaMA-2-7b) [mine].

### Figures with no printed values

- **Figure 2 (p.2)**: share of memory for weights, KV cache and temporaries on LLaMA-2-13b (the plot title says LLaMA-13b), y axis in percent with ticks 0 to 80, six groups: bs=1 len=2048, bs=1 len=8192, bs=16 len=2048, each for decode and prefill. Visual read, no numbers: the weight bar dominates both bs=1 groups; at bs=16, len=2048 the KV bar is level with or slightly above the weight bar; the temporary bar is invisible in the decode groups and thin in the prefill groups, most visible at bs=16. [mine] This agrees with Table 7: at bs=16 the difference W4 minus W4KV4 implies an FP16 cache of about 26.8 GB for the 13b model, half of the 52.2 GB total.
- **Figure 3 (p.3)**: relative time to generate 2048 tokens from a 2048-token prompt, LLaMA-2-13b, batch size 1, on V100, A6000, A100 and H100; y ticks 0.0 to 1.0. Visual read: the weight-only bar is the tallest in every group; the weight-KV and weight-activation bars are slightly lower and about equal to each other. Whether measured or modelled is not stated.
- **Figure 1 (p.1)**: schematic of performance against memory with three markers (W4, W4A4, WKVQuant); no ticks.

## Ablations and sensitivity

Tables 4-5 are on LLaMA-2-7B and MultiFieldQA-en (150 samples) at W4KV4, a setting chosen because without a cache POQ turns W4KV4 into W4 (p.8). Table 6 names no model but its numbers match LLaMA-2-7B. Table 8 names no model.

### Table 4 (p.8): each technique added to RTN on its own

| Quantization method | Evaluation score |
|---|---|
| FP16 | 24.42 |
| RTN | 2.3 |
| + LWC | 3.88 (1.58 up) |
| + 2D-Quant-channel | 19.03 (16.73 up) |
| + 2D-Quant-token | 19.37 (17.07 up) |
| + POQ | 16.11 (13.81 up) |

Each row is RTN plus one technique, not a cumulative path (p.8; every increment is measured from 2.3). RTN means plain round-to-nearest; how RTN quantizes the cache (granularity, static or dynamic) is not stated.

### Table 5 (p.8): each technique removed from the full method

| Quantization method | Evaluation score |
|---|---|
| FP16 | 24.42 |
| WKVQuant | 25.29 |
| - LWC | 24.08 (1.21 down) |
| - 2D-Quant-channel | 22.74 (2.55 down) |
| - 2D-Quant-token | 23.14 (2.15 down) |
| - POQ | 19.95 (5.34 down) |

The paper's conclusion: POQ matters most, then 2D-Quantization (p.8). [mine] The full method scores 0.87 above FP16, so differences of one or two points on this 150-sample set are within visible noise; only the POQ effect clearly exceeds it. What replaces the token-wise quantizer when it is removed is not stated. The weight side is not the problem in the RTN row: adding LWC lifts it only to 3.88, while each cache-side technique alone (channel smoothing, token-wise quantizer, POQ) reaches 16 to 19.

### Table 6 (p.8): CRR against block-wise MSE

| Longtext dataset | Block-wise MSE | CRR |
|---|---|---|
| Qasper | 7.13 | 7.57 |
| 2WikiMultihopQA | 9.41 | 9.64 |
| HotpotQA | 7.99 | 8.31 |
| TriviaQA | 84.60 | 84.11 |
| LCC | 61.24 | 62.79 |
| Longtext avg | 34.07 | 34.48 |

The model is not named in the caption or text; the CRR column equals the LLaMA-2-7B WKVQuant row of Table 3. [mine] The gain is 0.41 average points, with TriviaQA worse under CRR; no variance. The comparison changes two things at once, the loss (MSE to MAE) and the depth (1 block to 5).

### Table 8 (Appendix A.1, p.12): number of blocks k in CRR

| k | WikiText2 ppl | PTB ppl | C4 ppl |
|---|---|---|---|
| 1 | 5.7094 | 42.9600 | 7.5700 |
| 2 | 5.6758 | 43.7015 | 7.5517 |
| 3 | 5.6677 | 46.0000 | 7.5498 |
| 4 | 5.6668 | 41.9152 | 7.5417 |
| 5 | 5.6622 | 39.7035 | 7.5413 |
| 6 | 5.6642 | 40.7976 | 7.5437 |

The paper concludes k = 5 is best and fixes it for all experiments (p.12). [mine]:

- From k=1 to k=5 the gain is 0.0472 on WikiText2 and 0.0287 on C4. Among k = 4, 5, 6 the spread is 0.0046 and 0.0024. The choice is effectively made by PTB (3.2565 better at k=5 than at k=1), which is non-monotone (42.96, 43.70, 46.00, 41.92, 39.70, 40.80) and erratic elsewhere in the paper.
- The metric is perplexity, which under POQ contains no cache error. The depth was therefore tuned on a W4-only signal and never on a cache-active one.
- k was selected on the test sets that Table 2 reports.
- The model is not named. The k=5 row (5.6622 / 39.7035 / 7.5413) does not reproduce any WKVQuant row of Table 2; the nearest, LLaMA-2-7B, is 5.64 / 38.85 / 7.49. So this ablation ran under a configuration different from the main results, or is a different run.
- Rows here use MAE at every k, while Table 6's baseline is MSE at one block. MAE against MSE is never isolated on one metric: there is no MSE perplexity row and no one-block MAE LongBench row.

### Bit-width

Only W4KV4. Table 1's INT8 column is the only other width, and only for one tensor class at a time. Nothing at 2 or 3 bits for weights or cache.

### Not ablated

Calibration set, size, sequence length or seed; epochs and learning rates; KV group size; key against value sensitivity or separate bit-widths; FP16 against quantized successors in CRR; FP against quantized block input; shift $\delta$ against scale $s$ separately; POQ applied to a baseline; any cache-active perplexity; larger models; chat or grouped-query models.

## Limitations

### Stated by the authors (Limitations section, p.9)

1. Temporary activations stay in full precision, which means more memory, especially in the prefill stage and at large batch size or sequence length. The authors accept this because temporaries take little space in most cases.
2. The method cannot use faster integer arithmetic units such as Nvidia's INT8 units, which weight-activation methods can. The authors expect a time difference but claim it is minimal because inference is bound by memory access.
3. CRR lengthens the optimisation: about 3 hours for a 7b model and about 4 hours for a 13b model. Argued acceptable because it runs once before deployment.

### Mine: evaluation design

- **Four of the five headline columns do not test the cache.** Zero-shot accuracy and the three perplexities are W4 results for WKVQuant (p.7). The evidence for the cache quantizer is five LongBench datasets, three of which sit at 6 to 10 F1 for FP16.
- **No row isolates the cache.** There is no WKVQuant-weights-with-FP16-cache result on LongBench, so the cost of KV4 under this method cannot be read off; the comparison with GPTQ W4 mixes a different weight quantizer in (on LLaMA-7B and LLaMA-13B the W4KV4 row beats the W4 row).
- **No cache-active perplexity.** Table 1 motivates the work with 5.27 for an INT4 cache on LLaMA-2-13b. The paper never reports the corresponding number for its own quantizer with every position quantized, nor a decode-style perplexity with POQ.
- **Short generation, long prompt.** With POQ the prompt is processed without cache error and the first new token is free. [FROM MEMORY] LongBench generates at most 32 to 128 tokens on these tasks. The experiments therefore test reading a quantized prompt cache for a few dozen steps, not error accumulation over long generation, although the paper speaks of long sequence generation (p.2).
- **Context length.** [FROM MEMORY] The models have 2048- and 4096-token contexts, so the cache in these runs holds at most a few thousand tokens. The memory argument is made at len=8192 and bs=16 (Figure 2, Table 7).
- **No seeds or variance**, while quantized models beat FP16 in many cells (3 of 20 LongBench cells and 5 of 16 zero-shot cells for WKVQuant, 8 of 20 LongBench cells for GPTQ, and Table 5).
- **Calibration and test.** Calibration is WikiText2 and WikiText2 perplexity is a headline metric; the split is not stated, so the result is in-domain at best. k was chosen on the WikiText2, PTB and C4 test perplexities (Table 8).
- **Scope.** Two model sizes of two closely related families; no chat models, no grouped-query attention, nothing above 13B, one bit-width.

### Mine: unmatched or unexplained baselines

- **OmniQuant† and POQ.** The paper does not say whether OmniQuant† runs with POQ. Its WikiText2 perplexities (6.09 / 5.18 / 6.25 / 5.64) are 0.23 to 0.51 above OmniQuant's own W4A16g128 results on the same models as recorded in the OmniQuant note (5.58 / 4.95 / 5.77 / 5.17). A baseline with exact prefill would be expected near the weight-only figure, so OmniQuant† appears to be evaluated with K and V quantized before use. If so, the perplexity and zero-shot columns compare a W4 model against a W4KV4 model, and an unknown share of the LongBench margin is POQ, which Table 5 prices at 5.34 points on MultiFieldQA-en and which any cache quantizer could adopt.
- **OmniQuant† differs in more than one thing**: no shift, no value smoothing, an unstated cache quantizer and granularity, a one-block MSE loss, unstated epochs. The margin cannot be attributed to 2D-Quantization or CRR.
- **OmniQuant W4A4 is weaker here than in its own paper.** WikiText2 14.34 / 12.39 / 11.58 / 11.18 here against 14.26 / 12.30 / 11.26 / 10.87 in the OmniQuant note, 0.08 to 0.32 worse, although this paper adds group-128 weights. Not explained.
- **The W4A4 baseline was not the best available.** The Atom note records 6.16 WikiText2 on Llama-7B for W4A4 with an INT4 KV cache (Atom keeps 128 outlier channels at INT8 and uses group-128 activation quantization, so it is not a uniform 4-bit scheme); this paper's W4A4 row for LLaMA-7B is 11.58. Atom is not in the reference list (pp.9-11). The claim that weight-activation quantization must lose a lot of accuracy rests on one method.
- **No KV-cache-only baseline.** KVQuant and KIVI are not cited (pp.9-11) and no per-token or per-channel cache quantizer from the literature is compared. Both are roughly concurrent, so this is a gap in coverage more than an omission.
- **OmniQuant W4 is missing** although it is the closest weight-only relative; GPTQ is the only W4 row, and its calibration set is not stated.
- **C4 protocol.** FP16 C4 perplexity for LLaMA-7B is 7.34 here against 7.08 in the KVQuant note, so C4 numbers are not comparable across notes.

### Mine: claims the tables do not support

- Equal performance to W4 on short sequences (p.2): true by construction, since POQ makes those evaluations W4. Within that, WKVQuant is behind GPTQ on C4 for all four models and on WikiText2 for three.
- Close to W4 on long sequences (p.2): holds for three models (-0.23, +0.32, +0.36) and not for LLaMA-2-13B (-1.54, behind GPTQ on all five datasets).
- Better than OmniQuant† on LongBench (p.7): true on average; on LLaMA-2-13B the margin is 0.80 and comes entirely from LCC.
- Memory nearly identical to W4A4 (p.2, p.8): an analytic model in which temporaries are below rounding and metadata is absent; decode phase only. The Limitations section itself concedes more memory in prefill (p.9), and no prefill table is given.
- Time nearly the same as weight-activation quantization (p.4): Figure 3 has no values, no stated source, batch size 1 only, and no dequantization or dynamic-range cost.
- CRR better than block-wise MSE (p.8): 0.41 points on one model, one dataset worse, no variance.
- k = 5 is best (p.12): differences in the third decimal on two of three metrics, decided by PTB.
- No significant extra compute or memory for CRR (p.6): contradicted in spirit by the limitation on p.9; memory not reported.
- First method for weight plus KV-cache quantization (pp.3-4): the paper itself says weight-activation methods already quantize the cache (p.3). The narrower claim, the first to target weights and cache while leaving other activations alone, is plausible but not checked against concurrent work.

### Mine: method

- **Train and inference conditions differ.** Calibration quantizes K and V at every position (POQ off, p.6); inference never does so in prefill and never for the current token. The clipping parameters are tuned against cache noise that is absent from the perplexity and zero-shot evaluations reported for them, which may be why WKVQuant trails GPTQ and OmniQuant slightly as a W4 method.
- **CRR looks ahead through the wrong network.** The k-1 successors are FP16 during calibration (Figure 4, Figure 6b) but quantized at deployment.
- **The inverse transform is unspecified**: where $\odot s+\delta$ is applied, how it interacts with RoPE, and where the shift goes in a bias-free model (see Mathematics). An exact fold is not available for keys on these models.
- **Redundant parameters**: two directions per group in $(s,\delta)$ have no effect on the output, and the cache quantizer cannot represent the largest positive deviation (see Mathematics).
- **POQ is not specific to this method.** It is the natural order of a real kernel (compute, use, then store compressed) and the same behaviour as exact prefill in KIVI and KVQuant; the comparison that would show what the rest of WKVQuant adds on top of it is not run.

### Mine: unreported overhead

- No measured latency, throughput, peak memory or packed-integer kernel; quantization appears to be simulated.
- Per-token $(m,n)$ metadata (0.25 bits per element at FP16) and weight-group metadata are left out of every memory figure.
- The un-smoothing of dequantized keys under RoPE may have to be an explicit operation at every decode step (see Mathematics).
- Calibration memory for a 5-block backward pass is not given.

### Mine: internal inconsistencies and errata

- Table 7 row label len=9012; the numbers fit 8192.
- Five zero-shot tasks announced, four named and printed; the average is not the mean of the four.
- Table 2 against Table 10: 45.44% vs 45.45%, 60.60% vs 60.61%.
- Table 8's k=5 row does not match Table 2; model unnamed. Table 6's model unnamed.
- Sec. 4.1 lists six LongBench datasets as the Longtext score; the average uses five.
- Eq. 4 prints $2^{N-1}$ where OmniQuant has $2^N-1$.
- Figures 2 and 3 are titled LLaMA-13b; their captions say LLaMA-2-13b.
- Table 11 prints LCC for WKVQuant on LLaMA-2-13B as 58.5, one decimal; Table 4 prints RTN as 2.3.
- Reference slips: PIQA is cited to a 2003 database paper by Tata and Patel (p.7, p.10); ASVD, a singular-value-decomposition method by its title, is listed among weight-activation quantization methods (p.3, p.11).
- Minor: Tabel 11 (p.12); Loingtext in Table 6; the task paragraph on p.7 says the experiments are meant to eliminate, presumably evaluate, effectiveness.

## Relation to other work in this project

- **OmniQuant** (`OmniQuant.md`). The direct parent. Shared: LWC (Eq. 4 is OmniQuant's Eq. 2 apart from the printed exponent), 128 x 2048 WikiText2 calibration, AdamW with zero weight decay, batch size 1, block-by-block training of a few parameters with weights frozen. Changed: the loss (L1 at block i+k-1 instead of squared L2 at block i); 5 epochs instead of 20; learning rates of 1e-2 for LWC and 5e-4 for smoothing against 5e-3 for LWC and 1e-2 for LET there; the transform sits on the outputs of the K and V projections, where OmniQuant's LET shifts and scales linear-layer inputs and scales the Q/K pair. The note records that OmniQuant's algorithm feeds the quantized stream to the student and the FP stream to the teacher; Figure 6 here feeds one input to both. OmniQuant uses LWC only for LLaMA weight-only runs, and under POQ WKVQuant's perplexity is also an LWC-only quantity [mine, see Mathematics], yet it is 0.03 to 0.06 worse than OmniQuant's W4A16g128 numbers.
- **W4 g128 in this project**, WikiText2:

| Method | LLaMA-2-7B | LLaMA-2-13B | LLaMA-7B | LLaMA-13B | Source |
|---|---|---|---|---|---|
| RTN | 5.73 | 4.98 | 5.96 | 5.25 | AWQ note, Table 4 |
| GPTQ-R | 5.63 | 4.99 | 5.83 | 5.20 | AWQ note, Table 4 |
| AWQ | 5.60 | 4.97 | 5.78 | 5.19 | AWQ note, Table 4 |
| OmniQuant | 5.58 | 4.95 | 5.77 | 5.17 | OmniQuant note, Table 1 |
| GPTQ | 5.62 | 4.99 | 5.83 | 5.19 | this paper, Table 2 |
| WKVQuant | 5.64 | 5.00 | 5.80 | 5.21 | this paper, Table 2 |

  Everything is within 0.1 PPL except RTN on the 7B models. WKVQuant is last among the non-RTN rows on three of the four models (on LLaMA-7B it is ahead of both GPTQ rows) and behind plain RTN on LLaMA-2-13B (5.00 vs 4.98). Cross-paper, so indicative only; FP16 WikiText2 values agree to 0.01 (5.67 here, 5.68 in those notes, for LLaMA-7B). The point: at W4 g128 the weight quantizer is not what separates methods, so the paper's contribution has to be judged on the cache.
- **BRECQ** (`BRECQ.md`). BRECQ argues that inter-block terms are small and finds network-wide reconstruction the worst unit, attributed to overfitting 1024 samples. CRR goes part of the way toward a network-wide loss (5 of 32 or 40 blocks) but trains only block i's parameters, and Table 8 turns at k=6. That is compatible with BRECQ's overfitting story or with noise; the paper offers no train-versus-held-out evidence either way and does not cite BRECQ.
- **QLLM** (`QLLM.md`). Trains low-rank corrections over windows of 4 consecutive blocks against the output of the last one, with a measured window-size trade (on 4-bit LLaMA-1-7B, going from 1 to 4 blocks moves its average perplexity from 14.85 to 12.83 while memory rises from 7.95 to 18.91 GB). CRR uses the window for the loss only, with frozen FP16 successors, and finds a far smaller effect at W4 (Table 8). Together they suggest lookahead matters where the per-block error is large (A4) and little where it is small (W4).
- **CrossLayerCompensation** (`CrossLayerCompensation.md`). Optimises all layers against the final hidden state. CRR is the cheap, truncated, one-block-at-a-time version of the same idea, with an L1 loss.
- **SKVQ** (`SKVQ.md`). Same group, cache only, three months later by arXiv number. It generalises POQ to a sliding window: by that note's restatement of its algorithm, attention is computed before tokens that leave the window are quantized, so window 0 is POQ, and its ablation prices a 128-token window at +10.18 average points at K2/V2. It replaces static channel smoothing with channel reordering and reports reorder ahead of smoothing by 1.95 to 4.12 average points with the window on; its argument is that a per-channel factor cannot follow token-wise variation, which is the gap the dynamic token part of 2D-Quantization is meant to fill. SKVQ cites WKVQuant but does not compare against it.
- **KIVI** (`KIVI.md`). Data-free; keys per channel, values per token, group 32, a full-precision residual of recent tokens. Its prefill also passes exact tensors to the next layer, and it excludes single-step tasks such as MMLU because one decoding step does not exercise a compressed cache. That is the same effect that makes this paper's perplexity and zero-shot columns W4-only; KIVI drops such tasks, WKVQuant reports them. KIVI finds plain 4-bit per-token cache quantization near lossless on CoQA and TruthfulQA but not on GSM8K.
- **KVQuant** (`KVQuant.md`). Per-channel pre-RoPE keys, non-uniform codebooks, sparse outliers, first token exact. Its prefill also uses FP16 keys and values, yet it reports teacher-forced perplexity with the cache quantized, which is the number missing here. Its Llama-2-13B rows at 4 bits (4K context, FP16 4.57): ungrouped per-token int4 5.01, group-128 4.71, group-64 4.66, KVQuant 4.60. The +0.39 that motivates WKVQuant in Table 1 (4.88 to 5.27, dynamic per-token) is the size of KVQuant's ungrouped row (+0.44); grouping alone removes most of it there. KVQuant's joint test with SqueezeLLM weights finds that weight and cache errors roughly add. KVQuant also finds that pre-RoPE caching helps per-channel keys and does not help per-token keys; WKVQuant mixes a per-channel static part with a per-token dynamic part and does not say which side of RoPE it caches.
- **QuaRot** (`QuaRot.md`), **Atom** (`Atom-verified.md`). Both quantize the cache to 4 bits with asymmetric per-head (group 128) quantization and no learned smoothing; QuaRot adds a fixed online Hadamard rotation of keys and a constant clipping ratio. QuaRot's cache-only table gives 5.51 against 5.47 (Llama-2-7B) and 4.91 against 4.88 (Llama-2-13B) at K4/V4; Atom prices its INT4 cache at 0.12 PPL on Llama-7B. Against these, a learned static smoothing at 4 bits has little left to gain on perplexity, and WKVQuant shows no number that would say otherwise. QuaRot also finds keys more sensitive than values; WKVQuant treats them alike.
- **QServe** (`QServe.md`), and Atom again. These contradict the latency premise in scope. Atom's and QServe's argument is that at serving batch sizes the dense layers are compute-bound, where FP16 activations forgo the integer tensor-core gain; QServe's roofline puts the crossover near batch 78 and settles on W4A8KV4. WKVQuant's Figure 3 is batch size 1, while its memory case is strongest at large batch, exactly where the memory-bound premise is weakest. QServe also reports that a naive 4-bit cache kernel was slower than its 8-bit kernel on A100 (0.86x to 0.90x) until the dequantization was optimised, so the cache-side time is not free. WKVQuant's own Table 1 prices INT8 temporaries at +0.04 PPL, which is QServe's design point; the paper frames the choice as A4 against A16 only. In the other direction, QServe supports the claim that A4 buys no speed on current GPUs.
- **EvaluatingQuantizedLLMs** (`EvaluatingQuantizedLLMs.md`). Concurrent evaluation with RTN, cache quantized asymmetrically per head: W4KV4 is within 2% on LAMBADA and MT-Bench in most cases, while at 16K context a 4-bit cache loses heavily (Vicuna-7B LongEval 57.80 to 37.00 at W8KV4). W4KV4 at short context is not hard; long context is where it breaks, and this paper's contexts are short.
- **Outlier Suppression+** (`OutlierSuppressionPlus-Corrected.md`), **SmoothQuant** (`SmoothQuant.md`). Source of shift-and-scale. OS+ migrates the shift into the next layer's bias and notes that bias-free LLaMA has no place for it; WKVQuant applies shift and scale to projection outputs, where the producer side is free [mine] and the open question moves to the consumer side and RoPE.
- **IntactKV** (`IntactKV.md`), **KVSink** (`KVSink.md`), **PrefixQuant** (`PrefixQuant.md`). These keep a few early tokens' keys and values exact (pivot tokens, attention sinks, a prefix). POQ keeps the current token exact and has no handling of sinks. The two ideas are independent and combinable.
- **KVTuner** (`KVTuner.md`). Chooses key and value bit-widths per layer and reports that uniform 4-bit caches break some newer models. WKVQuant uses one width for both tensors in every layer, on LLaMA-1/2 only.
- **QJL** (`QJL.md`). That note records a citation mix-up in the QJL paper, where the reference number for this paper is used for KVQuant.

What this paper adds: an explicit weights-plus-cache design point with a memory argument; the quantize-after-use rule stated as a method, with an ablation (Table 5) showing it is the largest single factor; a separable static-channel, dynamic-token step-size model for the cache; an L1 lookahead loss for learned clipping. What it contradicts: BRECQ's preference for the single block as reconstruction unit (weakly, on a 0.41-point and third-decimal basis); Atom's and QServe's position that activations should be quantized for speed. Where it departs without testing the alternative: KIVI's and KVQuant's per-channel treatment of keys.

## Open questions and research hooks

1. **Decode-phase perplexity.** Teacher-forced perplexity with POQ implemented as a mask (quantized K/V for j < t, exact for j = t) gives the per-token cost of the cache at decode. Report it next to W4-only and all-positions-quantized. This is the missing counterpart of Table 1's 5.27 and separates exact prefill from the exact current token.
2. **POQ on the baselines.** Run OmniQuant† and RTN with POQ, and WKVQuant without it, on all five LongBench sets. Prediction from Table 5: most of the WKVQuant to OmniQuant† gap closes.
3. **Window size.** POQ is the zero-length end of the KIVI and SKVQ window. Sweep 0, 1, 8, 32, 128 exact recent tokens under the 2D quantizer at KV4, KV3 and KV2, and test whether the gain tracks the attention mass that falls outside the window.
4. **Is learned smoothing needed when the group is one head?** Compare learned $(s,\delta)$ against plain per-head asymmetric min-max with a clip at 4, 3 and 2 bits on a cache-active metric. QuaRot's K4/V4 costs 0.03 to 0.04 PPL with no learned parameters.
5. **Exactness under RoPE.** Check numerically whether folded key smoothing reproduces FP16 logits on LLaMA. Compare $s$ tied within rotary pairs with $\delta=0$ against explicit un-smoothing before rotation.
6. **CRR factorial.** MAE against MSE at k = 1 and k = 5; k from 1 to L-i+1; FP16 against already-quantized successors (reverse block order); FP against quantized block input. Score on a cache-active metric and log train against held-out reconstruction loss to test the overfitting explanation.
7. **Does lookahead predict the final error?** Across blocks, correlate one-block L2, one-block L1 and k-block L1 with the KL of final logits. This tests the bias claim of p.6 directly.
8. **Joint or composed.** WKVQuant against GPTQ or AWQ weights plus an independently set cache quantizer. The C4 deficit to GPTQ (0.03 to 0.05 on all four models) hints that joint training costs a little on the weight side; test whether weight and cache errors add, as in KVQuant's joint table.
9. **Top-of-range clamp.** Replace the divisor $2^{N-1}$ by $2^{N-1}-1$, or use asymmetric min-max, and measure at 2 to 3 bits, where one step is a large share of the range.
10. **Gauge-fixed parameters.** Remove the two redundant directions per group and see whether training of $s,\delta$ conditions better and whether the learned values become reproducible across seeds.
11. **W4A8KV4.** Measure W4A16KV4 against W4A8KV4 in accuracy and real throughput at batch 1 and batch 64. Table 1 predicts almost no accuracy cost for A8; Atom and QServe predict a speed gain at large batch.
12. **Long generation.** Decode 1k to 4k tokens and multi-step tasks such as GSM8K so that most of the cache is generated tokens; track score against step count.
13. **Lower bits and other models.** KV3 and KV2, W3, grouped-query models, larger and newer families where the KVQuant and KVTuner notes record fragile 4-bit caches.
14. **Calibration.** Do $s,\delta$ learned at 2048 tokens of WikiText2 hold at 8k positions, on code and on other languages? Repeat over seeds and calibration draws and report the spread on LongBench cells.
15. **Real accounting.** Pack codes with per-token, per-head $(m,n)$ at 8 or 16 bits, measure memory including prefill temporaries, and time the dequantize and un-smooth path.
16. **Sinks.** Add exact first tokens (IntactKV, KVSink) to POQ and check whether the LCC and LLaMA-2-13B losses shrink.

## Reproducibility

- **Stated hyper-parameters**: W4KV4; weight group size 128; KV group size 128; calibration 128 x 2048 tokens from WikiText2; AdamW, weight decay 0; lr 5e-4 for $s,\delta$ and 1e-2 for $\gamma,\beta$; batch size 1; 5 epochs; k = 5; $s$ initialised at the channel maximum absolute value and $\delta$ at the channel mean over the calibration set; $\gamma,\beta$ initialised as in OmniQuant; POQ off during training, on afterwards (p.6; A.3 p.12).
- **Missing**: calibration split and sampling seed; block input source (FP or quantized prefix); treatment of the last k-1 blocks; whether targets are cached; parameterisation and granularity of $\gamma,\beta$; weight grouping axis; whether the bias is quantized; precision of $m,n$; where the inverse transform is applied and which side of RoPE is cached; whether embeddings and head are quantized; all baseline configurations (GPTQ calibration set and settings, OmniQuant epochs, OmniQuant† quantizer and POQ); perplexity protocol; zero-shot harness and the fifth task; LongBench truncation, generation length, templates and decoding; evaluation hardware; A100 memory size; all seeds.
- **Seeds**: none stated, for calibration sampling or for training; no repeated runs and no variance on any number.
- **Code**: none linked in the PDF. Only LLMViewer, the memory-analysis tool, has a URL (p.11).
- **Runtime**: about 3 hours for a 7b model and about 4 hours for a 13b model (p.9) on one Nvidia A100 (p.6). No inference timing; Figure 3 is relative and Table 7 is analytic.
