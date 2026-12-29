# MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance

- **PDF**: `ptq/inbox/pdf/MoEQuant.pdf` (13 pages; the title on p.1 matches the paper named in the task and the filename)
- **Authors (p.1)**: Xing Hu*, Zhixuan Chen*, Dawei Yang* (corresponding), Zukang Xu, Chen Xu, Zhihang Yuan, Sifan Zhou, Jiangyong Yu (* equal contribution)
- **Affiliations (p.1)**: Houmo AI (all eight authors); Southeast University (second affiliation of Sifan Zhou)
- **Venue (p.1 footnote, as printed)**: "Proceedings of the 41 st International Conference on Machine Learning, Vancouver, Canada. PMLR 267, 2025." The ordinal looks like a template slip: the notes on other ICML 2025 papers in this project record "42nd ... Vancouver, PMLR 267, 2025" (`GPTQv2.md`, `GuidedQuant.md`, `SliMLLM.md`) and `EvaluatingQuantizedLLMs.md` records the 41st as Vienna, PMLR 235, 2024. Read as ICML 2025. Pages 2-13 still carry the template running head "Submission and Formatting Instructions for ICML 2025".
- **arXiv stamp (p.1 margin)**: arXiv:2505.03804v1 [cs.LG], 2 May 2025
- **Code (pp.2-3)**: "we will release the code". No URL is printed. The word "code" on p.3 is a hyperlink; the only non-reference link target embedded in the PDF is `https://anonymous.4open.science/r/MoEQuant-DDFD/README.md` (an anonymised review repository; not opened).

## Read coverage

- 13 pages total. Read in full: pp.1-9 (abstract, Sec. 1-6, Impact Statement, Tables 1-4, Figures 1-5) and pp.12-13 (Appendix A.1 and A.2, Tables 5-9). Skimmed: pp.10-11 (references), read as a list; single entries were checked only where this note cites them.
- How: both the page-marked text (`ptq/inbox/text/MoEQuant.txt`) and the rendered PDF. All five chunks `p001-003` to `p013-013` were opened as PDFs. Every equation (1)-(19) and every table (1-9) was re-read from a high-resolution render of its page, because the text extraction flattens the math and prints tables one cell per line. Figures 1, 2 and 4 were viewed as the embedded images, Figures 3 and 5 from the page render.
- Not recoverable: the point values of Figure 2 (none are printed, so none are quoted) and the marker heights of Figure 1 (only the percentage labels are printed; I quote the labels, never the heights). Figure 4 prints its bar values, which are quoted.
- No text addressed to a reader or agent was found in the PDF.
- Tags: **[MINE]** = my own derivation, arithmetic or judgement, not a statement of the paper. **[FROM MEMORY]** = recalled, not in the PDF.

## Core problem

MoE LLMs keep every expert in memory although a token uses only a few. In Qwen-MoE-A2.7B-14B, 2.7 billion parameters are active per token but all 14 billion must be loaded; MoE layers hold about 80% of the transformer-block parameters counting activated experts and up to 97% counting all experts (p.1). Weight PTQ is the obvious remedy, but the paper claims that AWQ and GPTQ applied directly "often lead to overfitting and significant performance degradation, particularly in terms of generalization" (p.1).

Two causes are named (abstract p.1; p.2):

1. **Inter-expert imbalance.** The router spreads a domain-specific calibration set (WikiText2, C4) unevenly over experts, so rarely used experts are calibrated on few tokens ("insufficient and biased calibration"). Evidence offered: Figure 2 (p.2), the routing histogram of the first MoE layer of Qwen-MoE for C4, WikiText2 and EBSS.
2. **Intra-expert imbalance.** An expert's output is multiplied by the token's gate score before aggregation, yet layer-wise PTQ treats every routed token equally when it forms the reconstruction loss or the GPTQ Hessian (p.2, p.6).

What the failure looks like in the paper's own baselines (4-bit weights, per-channel): perplexity moves little while generation tasks fall hard. DeepSeek-MoE-16B-Chat under GPTQ: WikiText2 PPL 7.35 to 7.55, HumanEval 24.39 to 13.41 (Table 8, p.13). Qwen-MoE-14B under RTN: GSM8K 62.55 to 16.07 (Table 1, p.7).

Claimed fix, two "plug-and-play" components (Sec. 4.1, p.4) applied on top of AWQ ("MoEQuant+") or GPTQ ("MoEQuant++") (naming from the Table 1 caption, p.7):

- **EBSS, Expert-Balanced Self-Sampling**: generate the calibration set from the model itself with a width-$w$ beam-style search whose score combines sequence perplexity and the standard deviation of expert usage (Sec. 4.2). The paper calls this a "data-free approach" that "relies solely on the model's vocabulary" (p.5).
- **AGQ, Affinity-Guided Quantization**: weight each token's term of the layer-wise loss by its gate score; for GPTQ this is a gate-weighted Hessian (Sec. 4.3).

The authors describe the work as "one of the first studies in this area" (p.2) and compare against no other MoE-specific quantizer.

## Mathematics

The paper has no theorem, lemma or proof. Everything below is definitions plus two heuristics.

### Preliminaries (Sec. 3, pp.3-4)

MoE layer with $m$ shared experts $E^s$, $n$ routing experts $E^r$ and gate weights $g$ (Eq. 1, p.3):

$$y=\underbrace{\sum_{i=1}^{m}E^{s}_{i}(x)\,g_i(x)}_{\text{shared experts}}+\underbrace{\sum_{j\in\mathcal K}E^{r}_{j}(x)\,g_j(x)}_{\text{top }k\text{ routing experts}},\qquad \mathcal K=\mathrm{topk}\big(\{g_i(x)\mid i\in\{1,\dots,m\}\}\big)$$

As printed, $\mathcal K$ ranges over $1..m$ (the shared count); it has to be the $n$ routing experts. The sentence before Eq. 1 says "Only the top k shared experts ... are utilized" and the Figure 3 caption says the router "selects all non-shared experts and k shared experts"; both swap shared and routing relative to the equation's own underbraces. I follow the equation.

Perplexity of $\mathcal D=(d_1,\dots,d_n)$ (Eq. 2, p.4; $n$ in the text, $N$ in the formula):

$$\mathrm{PPL}(\mathcal D\mid\mathcal M)=\exp\Big(-\frac{1}{N}\sum_{i=1}^{N}\log P_{\mathcal M}(d_i\mid d_1,\dots,d_{i-1})\Big)$$

Expert balance (Eq. 3-4, p.4), with $L$ MoE layers, $E$ experts per layer, usage frequency $u_l^e$ and mean frequency $\hat u_l$:

$$\sigma=\frac{\sum_{l=1}^{L}\sigma_l}{L},\qquad \sigma_l=\sqrt{\frac{1}{E-1}\sum_{e=1}^{E}\big(u_l^{e}-\hat u_l\big)^2}$$

Not stated: whether $u$ is a raw count or a normalised share, whether it counts hard top-$k$ selections or sums gate weights, and whether always-on shared experts are included in $E$.

Quantizer, per-channel symmetric uniform (Eq. 5-6, p.4), $W\in\mathbb R^{o\times c}$, one step per output channel $s\in\mathbb R^{o}$:

$$\mathcal Q(W)=\mathrm{clamp}\Big(\Big\lfloor\frac{W}{s}\Big\rceil,\,q_{\min},\,q_{\max}\Big),\qquad \hat W=\mathcal Q(W)\cdot s$$

How $s$ is chosen (min-max or a clipping search) is not stated.

Layer-wise loss and Hessian (Eq. 7-8, p.4):

$$\mathcal L(\hat W)=\big\|WX-\hat WX\big\|_F^2,\qquad H=XX^{\top}$$

The paper writes $X\in\mathbb R^{b\times c}$; for $WX$ and a $c\times c$ Hessian the tokens must be columns, $X\in\mathbb R^{c\times b}$ [MINE]. The factor 2 of the true Hessian is dropped (`GPTQ.md` has $H_F=2X_FX_F^\top$).

### EBSS objective and search (Sec. 4.2, pp.4-6)

Target: a calibration set with low perplexity under the model and balanced expert usage (p.4). Joint objective (Eq. 9, p.5), $\tau$ a hyper-parameter "controlling the impact of expert imbalance":

$$\mathcal D^{*}=\arg\min_{\mathcal D}\Big\{\mathrm{PPL}(\mathcal M,\mathcal D)\cdot\exp\Big(\frac{\sigma(\mathcal M,\mathcal D)}{\tau}\Big)\Big\}$$

The paper calls the exponential factor "the reciprocal of normalized imbalance" (p.5); as written it is simply a multiplicative penalty that grows with $\sigma$ [MINE]. Reformulated "in combination with Equation 2" (Eq. 10, p.5), over sequences of $n$ tokens from a vocabulary $\mathcal V$ of $m$ tokens:

$$\mathcal D^{*}=\arg\min_{\mathcal D}\Big\{-\frac{1}{N}\sum_{i=1}^{n}\log P(\mathcal D_i\mid\mathcal D_{1:i-1})+\frac{\sigma(\mathcal M,\mathcal D)}{\tau}\Big\}\quad\text{s.t. }\mathcal D\in\underbrace{\mathcal V\otimes\cdots\otimes\mathcal V}_{n\text{ times}}$$

**D1 [MINE], the skipped step.** The logarithm is strictly increasing, so $\arg\min\,\mathrm{PPL}\cdot e^{\sigma/\tau}=\arg\min\,[\log\mathrm{PPL}+\sigma/\tau]$, and by Eq. 2 $\log\mathrm{PPL}=-\frac1N\sum_i\log P(\mathcal D_i\mid\mathcal D_{1:i-1})$. That is Eq. 10.

The paper asserts that perplexity minimisation "corresponds to an optimal subset selection problem", that balancing "is analogous to a load-balancing problem", and that "Both are NP-hard" (p.5). No proof or citation. Brute force is $m^n$ sequences (p.5).

Cached cumulative log-probability of a branch $S$ of length $n$ (Eq. 11, p.5), and the incremental perplexity as printed (Eq. 12, p.5):

$$R_S=\sum_{i=1}^{n}\log P(S_i\mid S_{1:i-1}),\qquad \mathrm{PPL}(\mathcal M,S\Vert v)=\exp\Big(\frac{-1}{n+1}\big(R_s+P(v\mid S)\big)\Big)$$

**D2 [MINE].** From Eq. 2 and Eq. 11 the correct update is $\log\mathrm{PPL}(S\Vert v)=-\frac{1}{n+1}\big(R_S+\log P(v\mid S)\big)$. Eq. 12 as printed drops the log on $P(v|S)$; Eq. 13 has it.

Pruning score for extending branch $S$ (length $l$) by token $v$ (Eq. 13, p.5), and the selection of the next $w$ branches (Eq. 14, p.5):

$$\mathrm{score}(S\Vert v)=\frac{-1}{l+1}\big(R_S+\log P(v\mid S)\big)+\frac{\sigma(\mathcal M,S)}{\tau},\qquad v\in V$$

$$\hat{\mathcal S}=\underset{S\Vert v}{\arg\mathrm{topk}}\big(w,\ \mathrm{score}(S\Vert v)\big),\qquad v\in V,\ S\in\{S^{1},S^{2},\dots,S^{w}\}$$

with "arg topk" defined as "the set of $w$ values of $x$ that maximize $f(x)$" (p.5). The branch set of Eq. 14 is printed $\{S^{i},S^{2},\dots,S^{w}\}$; I read $S^{i}$ as $S^{1}$. $\sigma$ is evaluated on $S$, not on $S\Vert v$: the "Deferred Expert Imbalance Calculation" (p.6), justified by (a) the cost of computing routing for every candidate token, (b) next-token choice should follow the model's probabilities, not balance, to avoid incoherent text, (c) the result is branch-level pruning.

**Direction of Eq. 14 [MINE].** Eq. 9 and 10 are minimisations and Eq. 13 is their per-step value (lower = more probable and more balanced), but Eq. 14 keeps the candidates that *maximise* the score. Taken literally that retains the least probable continuations of the least balanced branches, the opposite of "ignore low-probability branches" (p.5) and of Figure 5. The consistent reading is the $w$ lowest scores.

**D3 [MINE], structure of the score.** Split Eq. 13:

$$\mathrm{score}(S\Vert v)=\underbrace{-\frac{R_S}{l+1}+\frac{\sigma(\mathcal M,S)}{\tau}}_{a_S,\ \text{branch term}}+\underbrace{\frac{-\log P(v\mid S)}{l+1}}_{\text{token term}}$$

- Within one branch, candidates are ordered by $P(v|S)$ alone, independent of $\sigma$ and $\tau$.
- The balance term only moves whole branches against each other. This is what the paper calls branch-level pruning (p.6).
- With $w=1$ the procedure is greedy decoding and the balance term has no effect at all. Expert balance can only come from competition among the $w$ beams. Table 7 starts at $w=2$.
- A gap $\Delta\sigma$ between two branches trades against $(l+1)\,\Delta\sigma/\tau$ nats of total log-likelihood, so balance weighs more, relative to likelihood, as the sequence grows.
- The effective strength of the balance term depends on the units of $u_l^e$ as much as on $\tau$, and those units are not given.

In short, EBSS is beam search of width $w$ on length-normalised log-likelihood with an additive per-beam imbalance penalty.

Complexity claim: search cost falls "from $O(m^n)$ to $O(wn)$, and the risk of local optima is effectively mitigated" (p.6). The second half is asserted, not shown.

### AGQ (Sec. 4.3, pp.6-7)

For one expert $E$, the $b$ tokens routed to it $X=\{x_1,\dots,x_b\}$ and their gate scores $c=\{c_1,\dots,c_b\}$ (Eq. 15-16, p.6; row-vector convention, gated FFN):

$$y_i=c_iE(x_i),\qquad y_i=c_i\big\{\big((xW^{up})\odot f(xW^{gate})\big)W^{down}\big\}$$

"Because of the predominantly linear nature of the FFN and the quasi-linear property of $f$" (Eq. 17, p.6):

$$\begin{aligned}y_i&=\big((c_i\,xW^{up})\odot f(xW^{gate})\big)W^{down}\\ y_i&=\big((xW^{up})\odot f(xW^{gate})\big)(c_iW^{down})\\ y_i&\approx\big((xW^{up})\odot f(c_i\,xW^{gate})\big)W^{down}\end{aligned}$$

The paper's reading: $c_i$ acts as "a scaling factor that modulates the contribution of each token's input features to the linear layer" (p.6).

**D4 [MINE], status of the three lines.** Lines 1 and 2 are exact (a scalar commutes with linear maps and with $\odot$). Line 3 needs $f(cz)=c\,f(z)$, exact for ReLU with $c\ge 0$ and only approximate for smooth activations. The paper names "ReLU" as its example activation (p.6); the three evaluated models use SiLU-gated FFNs [FROM MEMORY]. Line 3 is an alternative placement of $c_i$, not an extra factor.

Affinity-aware loss (Eq. 18, p.6; printed with $i=0..n$ although the tokens are $1..b$) and gate-aware Hessian (Eq. 19, p.7):

$$\mathcal L(\hat W)=\sum_{i=0}^{n}c_i\cdot\big\|Wx_i-\hat Wx_i\big\|_F^2,\qquad H=(X\cdot\sqrt{c})(X\cdot\sqrt{c})^{\top}=(X\cdot c)X^{\top}$$

AWQ uses Eq. 18 as its search loss; GPTQ uses Eq. 19 as its Hessian (p.6-7).

**D5 [MINE], Eq. 18 to Eq. 19 (weighted least squares).** With tokens as columns, $X=[x_1,\dots,x_b]\in\mathbb R^{c\times b}$, and $C=\mathrm{diag}(c_1,\dots,c_b)$, $c_i\ge 0$:

$$\mathcal L(\hat W)=\sum_i c_i\big\|(W-\hat W)x_i\big\|^2=\big\|(W-\hat W)XC^{1/2}\big\|_F^2=\mathrm{tr}\big((W-\hat W)\,XCX^{\top}(W-\hat W)^{\top}\big)$$

The loss separates over rows of $W$; a row perturbation $\delta$ contributes $\delta\,XCX^{\top}\delta^{\top}$, so the per-row Hessian is $2XCX^{\top}$, and with the factor 2 dropped as in Eq. 8, $H=XCX^{\top}=(XC^{1/2})(XC^{1/2})^{\top}$. In a GPTQ implementation this is one line: scale each token's input by $\sqrt{c_i}$ before it enters the Hessian accumulator.

**D6 [MINE], which power of $c$.** If the target is the squared error of the MoE-layer output, Eq. 15 gives $y_i-\hat y_i=c_i\big(E(x_i)-\hat E(x_i)\big)$, hence $\|y_i-\hat y_i\|^2=c_i^{2}\,\|E(x_i)-\hat E(x_i)\|^2$. The same holds to first order for any single linear layer inside the expert: the output error is $c_iJ_i(W-\hat W)x_i$ with $J_i$ the Jacobian of the rest of the expert. Eq. 17's own reading (scale the layer input by $c_i$) also gives $c_i^2$ in a squared loss. The output-consistent Hessian is therefore $XC^{2}X^{\top}=(X\cdot c)(X\cdot c)^{\top}$, whereas Eq. 18-19 use the first power. The paper gives no argument for $c^{1}$ over $c^{2}$. It can be read as a tempered weight $c^{p}$ with $p=1$, between the unweighted baseline ($p=0$, Eq. 7-8) and the output-consistent choice ($p=2$). There is no ablation over $p$.

**D7 [MINE], scale invariance.** GPTQ's updates depend on $H$ only through ratios of entries of $H^{-1}$ and its damping is a fraction of the mean diagonal (`GPTQ.md`, Eq. 2 and the dampening note), so $H\to\alpha H$ changes nothing. AWQ's grid search is likewise unchanged by a constant factor on the loss. AGQ therefore acts only through the spread of $c_i$ among the tokens routed to the same expert. For an always-on shared expert with a constant weight it is a no-op. Eq. 1 writes $g_i(x)$ on the shared-expert term, but the paper never says what the affinity of a shared expert is.

### Assumptions the method rests on

The paper states the first two; the rest are implicit [MINE].

- The FFN is "predominantly linear" and $f$ is "quasi-linear", so a per-token scalar can be moved onto the input of any layer of the expert (p.6).
- Low perplexity under the model means the text is aligned with "the model's inherent distribution" (p.4).
- Gate scores are non-negative, so $\sqrt{c}$ in Eq. 19 exists.
- Expert balance is adequately summarised by one standard deviation of usage per layer, averaged over layers (Eq. 3-4), and a balanced calibration set is what rarely used experts need (p.2, p.4).
- One more token changes a branch's balance little, so $\sigma$ can be taken from the parent branch (p.6).
- Layer-wise independence, inherited from AWQ and GPTQ: each linear layer of each expert is fitted against its own output. No term couples experts that are active on the same token, and the router's decisions are treated as fixed.

## Algorithm

There is no algorithm box. Reconstructed from Eq. 11-14, Figure 5 and Sec. 4.2-4.3:

```
# EBSS (pp.5-6)
inputs : FP model M, vocabulary V (|V| = m), branches w (= 4), temperature tau (= 1.2), target length n
state  : per branch S^t: tokens, R_{S^t} (Eq. 11), per-layer expert-usage statistics -> sigma(M, S^t) (Eq. 3-4),
         cached probabilities and expert distributions (p.5)
init   : w branches                                   # seeding (start token, prompt, random token) NOT stated
for l = len(S) .. n-1:
    for t = 1..w:
        logp_t[v] = log P(v | S^t) for all v in V     # one forward step per branch
        score_t[v] = -(R_{S^t} + logp_t[v]) / (l+1) + sigma(M, S^t) / tau        # Eq. 13, sigma excludes v
    keep w of the w*m candidates (S^t, v)             # Eq. 14 prints "maximize"; consistent reading: lowest scores [MINE]
    for each kept pair: S' = S^t || v ;  R_{S'} = R_{S^t} + logp_t[v] ;  update usage statistics
output : generated sequences as the calibration set   # number of sequences, length n, and which branches are kept: NOT stated

# AGQ (pp.6-7), applied per MoE layer and per expert E
X = inputs of the b calibration tokens routed to E ;  c = their gate scores for E
MoEQuant+  (AWQ) : search loss = sum_i c_i * || W x_i - W_hat x_i ||^2            # Eq. 18
MoEQuant++ (GPTQ): H = (X sqrt(c)) (X sqrt(c))^T , then the usual GPTQ update     # Eq. 19
# GPTQ runs only: weights are first rotated with QuaRot's fused Hadamard transform, no online transforms (p.7)
# non-expert linears (attention etc.): presumably the unmodified base method; not stated
```

Figure 5 (p.6) illustrates the search with $w=2$: both branches see the same next-token probabilities (0.1, 0.5, 0.4, 0.0); the branch with the uneven expert histogram has all four children pruned, and the branch with the flat histogram supplies both survivors (0.5 and 0.4).

Cost, as far as given:

- Search complexity $O(m^n)\to O(wn)$ (p.6). [MINE] This counts retained branches times steps. Each step is $w$ forward passes plus a top-$w$ over $w\cdot m$ scores plus per-layer usage bookkeeping for $w$ branches.
- Larger $w$ is said to be "significantly increasing generation time" (p.12). No timings.
- AGQ adds one multiply per token when the Hessian or loss is accumulated [MINE]; the gate scores come for free from the forward pass.
- Not reported: wall-clock or GPU-hours for EBSS or for quantization, peak memory, number of generated tokens.

## Experimental setup

- **Models (p.7-8)**: Qwen-MoE-14B (reference "Qwen1.5-moe-a2.7b", p.11; called "Qwen-MoE-A2.7B-14B" on p.1-2 and "Qwen1.5-MoE-A2.7B-16B" on p.3), DeepSeek-MoE-16B, Mixtral-8x7B; instruction-tuned Qwen-MoE-14B-Chat and DeepSeek-MoE-16B-Chat. Figure 1 also plots "Mixtral-I"; no table contains it.
- **Architecture facts given (p.3)**: Qwen-MoE uses four shared experts plus four routed experts chosen from a pool of 60; Mixtral is described as "utilizing two experts per layer"; DeepSeekMoE uses fine-grained experts plus always-on shared experts. Expert pool sizes for DeepSeek and Mixtral are not printed.
- **Bit widths**: 4-bit weights (Tables 1, 2, 4, 5, 8). 3-bit weights for DeepSeek-MoE-16B and Mixtral-8x7B only (Tables 3, 9). No 2-bit. No 3-bit for Qwen or the chat models.
- **Tensors quantized**: weights only (p.7). Activations stay floating point (Table 4 compares against "FP16"). KV cache is never mentioned. Not stated: whether the router/gating linear, attention projections, embeddings and LM head are quantized.
- **Granularity**: per output channel, symmetric, uniform (p.4, p.7). No group size.
- **Calibration, baselines**: "128 segments from the Wikitext2 dataset" (p.7). Segment length and split are not stated in Sec. 5.1. The only length printed anywhere is in the Figure 2 caption, "128 × 512 tokens" for the C4 and WikiText2 routing histograms (p.2). [MINE] QuaRot's own GPTQ setup is 128 samples of 2048 tokens from the WikiText-2 training set (`QuaRot.md`), which the GPTQ baseline may inherit; the paper does not say.
- **Calibration, MoEQuant**: EBSS self-generated text with $\tau=1.2$, $w=4$ (p.8, p.12). Number of sequences, sequence length, seeding and total tokens are not stated.
- **Baselines and where the numbers come from (p.7)**: RTN; AWQ, "we adapt its official repository to support the three MoE models"; GPTQ, preceded by "an equivalent Hadamard transformation, consistent with the implementation in QuaRot ... while avoiding any online transformations". So the row labelled GPTQ is QuaRot-rotated weights plus GPTQ; no rotation is mentioned for the AWQ rows, so they presumably have none [MINE]. All baseline and FP numbers are presented as the authors' own runs; nothing is said to be copied from another paper.
- **Evaluation (p.7)**: perplexity on WikiText2 and C4 (context length not stated); MMLU, GSM8K and HumanEval "based on their official repository"; BoolQ, HellaSwag, OpenBookQA and MathQA zero-shot with lm-evaluation-harness 0.4.4. Shot counts, prompts and decoding settings are not given. "Avg." is the plain mean of the seven accuracy columns [MINE: recomputed for every row of Tables 1, 5, 8, 9].
- **Hardware (p.7, p.9)**: NVIDIA A6000 GPUs; count not stated.

## Results

Bold face of the original tables is not reproduced. "+" = MoEQuant on AWQ, "++" = MoEQuant on GPTQ.

### Table 1 (p.7): 4-bit weights, base models

| Model | Method | Wiki2 PPL | C4 PPL | MMLU | HumanEval | GSM8K | BoolQ | HellaSwag | OpenBookQA | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-MoE-14B | FP | 7.22 | 9.30 | 59.60 | 32.32 | 62.55 | 79.82 | 57.96 | 30.40 | 35.77 | 51.20 |
| | RTN | 10.83 | 12.49 | 48.10 | 14.63 | 16.07 | 72.11 | 51.42 | 25.80 | 30.08 | 36.89 |
| | AWQ | 8.59 | 10.93 | 51.63 | 20.73 | 36.77 | 71.96 | 54.78 | 30.40 | 31.39 | 42.52 |
| | MoEQuant+ | 8.77 | 10.67 | 52.33 | 22.10 | 42.22 | 74.52 | 54.92 | 30.40 | 33.44 | 44.27 |
| | GPTQ | 7.43 | 10.11 | 57.90 | 28.05 | 56.25 | 78.77 | 56.54 | 29.00 | 36.48 | 49.00 |
| | MoEQuant++ | 7.55 | 9.62 | 58.30 | 29.87 | 58.38 | 78.04 | 56.87 | 30.20 | 35.50 | 49.59 |
| DeepSeek-MoE-16B | FP | 6.51 | 9.04 | 44.60 | 26.83 | 20.16 | 72.72 | 58.06 | 32.20 | 31.49 | 40.86 |
| | RTN | 7.47 | 10.01 | 36.10 | 18.90 | 10.54 | 70.21 | 55.76 | 30.60 | 28.87 | 35.85 |
| | AWQ | 6.80 | 9.50 | 40.57 | 25.00 | 17.06 | 71.65 | 56.42 | 32.20 | 31.76 | 39.23 |
| | MoEQuant+ | 6.94 | 9.32 | 41.20 | 25.00 | 18.90 | 71.98 | 56.79 | 32.12 | 31.82 | 39.68 |
| | GPTQ | 6.66 | 9.39 | 40.60 | 22.56 | 19.18 | 72.17 | 57.03 | 30.60 | 30.95 | 39.01 |
| | MoEQuant++ | 6.78 | 9.22 | 42.20 | 25.00 | 19.18 | 73.49 | 57.20 | 31.40 | 31.66 | 40.01 |
| Mixtral-8x7B | FP | 3.84 | 6.87 | 70.50 | 32.93 | 65.88 | 85.23 | 64.88 | 35.80 | 42.41 | 56.80 |
| | RTN | 5.41 | 8.13 | 62.20 | 28.05 | 27.90 | 80.85 | 61.73 | 32.20 | 37.35 | 47.18 |
| | AWQ | 5.01 | 7.98 | 62.75 | 25.00 | 38.67 | 79.97 | 62.11 | 33.60 | 38.43 | 48.64 |
| | MoEQuant+ | 5.15 | 7.84 | 64.66 | 25.45 | 50.66 | 81.03 | 62.73 | 34.00 | 39.77 | 51.19 |
| | GPTQ | 4.03 | 7.67 | 68.50 | 27.60 | 57.92 | 84.22 | 64.08 | 30.60 | 41.07 | 53.42 |
| | MoEQuant++ | 4.12 | 7.34 | 69.60 | 32.15 | 61.79 | 84.98 | 64.05 | 33.60 | 42.95 | 55.58 |

Reading of Table 1 [MINE, arithmetic on the printed cells]:

- Average gain over the base method: AWQ to "+" is +1.75 / +0.45 / +2.55 (Qwen / DeepSeek / Mixtral); GPTQ to "++" is +0.59 / +1.00 / +2.16. Remaining gap to FP for "++": 1.61 / 0.85 / 1.22.
- Cell tally over 7 tasks x 3 models: "++" beats GPTQ in 17 cells, ties 1, loses 3 (Qwen BoolQ and MathQA, Mixtral HellaSwag); "+" beats AWQ in 18, ties 2, loses 1 (DeepSeek OpenBookQA).
- The gains sit mostly in GSM8K and HumanEval: Mixtral AWQ to "+" GSM8K 38.67 to 50.66; Mixtral GPTQ to "++" HumanEval 27.60 to 32.15.
- WikiText2 PPL is worse than the base method in all six pairs (e.g. 7.43 to 7.55), C4 PPL better in all six (e.g. 10.11 to 9.62). The caption attributes this to the baselines being calibrated on WikiText2.
- Calibrated baselines fall below RTN in places: Mixtral HumanEval AWQ 25.00 and GPTQ 27.60 against RTN 28.05; Mixtral OpenBookQA GPTQ 30.60 against RTN 32.20.
- The AWQ-based variant stays far from FP on generation: Qwen GSM8K 42.22 against 62.55; Mixtral 50.66 against 65.88.
- Text claim (p.8): on HumanEval and GSM8K MoEQuant achieves "results comparable to full-precision models". For "++" the shortfall to FP is 2.45 / 1.83 / 0.78 points on HumanEval and 4.17 / 0.98 / 4.09 on GSM8K (Qwen / DeepSeek / Mixtral); for "+" it is 10.22 / 1.83 / 7.48 and 20.33 / 1.26 / 15.22. The claim fits "++" and DeepSeek, not "+" on Qwen or Mixtral.
- Text claim (p.8): "On average, MoEQuant exceeds the original performance by 1% across all three models, as measured by the average score over seven tasks." "Original" is not defined. Read as the relative gain over the base method it holds for all six pairs (AWQ to "+": +4.12% / +1.15% / +5.24%; GPTQ to "++": +1.20% / +2.56% / +4.04%); in points two of the six gains are below 1 (+0.45, +0.59). Read as full precision it is false: every MoEQuant row is below FP, by 0.85 to 6.93 points.

### Table 2 (p.8): 4-bit weights, instruction-tuned models, three tasks

| Model | Method | MMLU | HumanEval | GSM8K |
|---|---|---|---|---|
| Qwen-MoE-14B-Chat | FP | 59.00 | 21.34 | 30.71 |
| | RTN | 43.00 | 7.32 | 9.70 |
| | AWQ | 52.06 | 12.20 | 17.74 |
| | MoEQuant+ | 53.22 | 18.92 | 22.34 |
| | GPTQ | 57.30 | 15.24 | 26.08 |
| | MoEQuant++ | 58.00 | 21.95 | 29.11 |
| DeepSeek-MoE-16B-Chat | FP | 48.90 | 24.39 | 54.28 |
| | RTN | 41.40 | 10.41 | 28.88 |
| | AWQ | 46.33 | 18.90 | 39.88 |
| | MoEQuant+ | 46.80 | 19.20 | 47.42 |
| | GPTQ | 46.60 | 13.41 | 47.08 |
| | MoEQuant++ | 47.60 | 21.95 | 48.97 |

The caption names "Qwen, DeepSeek and Mixtral" instruction-tuned models; only the first two appear (the Table 8 caption has the same wording, and Figure 1 plots a "Mixtral-I" pair that no table reports). The two MoEQuant+ rows disagree with Table 8 (see consistency checks). Text claims that check out against this table [MINE]: GPTQ "experienced a 29% accuracy drop in HumanEval for Qwen-MoE-14B-Chat" (21.34 to 15.24 is 28.6%); "++" keeps "more than 94%" of FP on all three Qwen-chat tasks (98.3%, 102.9%, 94.8%); "++" HumanEval "even surpasses the full-precision model" (21.95 against 21.34) (p.8).

### Table 8 (p.13, appendix A.2): 4-bit weights, instruction-tuned models, all nine metrics

| Model | Method | Wiki2 PPL | C4 PPL | MMLU | HumanEval | GSM8K | BoolQ | HellaSwag | OpenBookQA | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-MoE-14B-Chat | FP | 8.07 | 9.74 | 59.0 | 21.34 | 30.71 | 81.31 | 59.33 | 31.00 | 34.91 | 45.37 |
| | RTN | 12.81 | 14.03 | 43.00 | 7.32 | 9.70 | 71.13 | 51.41 | 24.40 | 28.81 | 33.68 |
| | AWQ | 9.97 | 11.90 | 52.06 | 12.20 | 17.74 | 74.74 | 55.37 | 30.40 | 31.46 | 39.14 |
| | MoEQuant+ | 10.12 | 11.55 | 55.34 | 13.60 | 20.87 | 76.22 | 56.64 | 30.60 | 32.50 | 40.82 |
| | GPTQ | 8.38 | 10.78 | 57.30 | 15.24 | 26.08 | 78.92 | 58.72 | 31.40 | 34.17 | 43.19 |
| | MoEQuant++ | 8.65 | 10.21 | 58.00 | 21.95 | 29.11 | 79.11 | 58.53 | 33.20 | 34.77 | 44.95 |
| DeepSeek-MoE-16B-Chat | FP | 7.35 | 9.96 | 48.90 | 24.39 | 54.28 | 79.81 | 60.69 | 33.40 | 34.27 | 47.96 |
| | RTN | 8.63 | 11.06 | 41.40 | 10.41 | 28.88 | 75.84 | 57.59 | 31.40 | 29.04 | 39.22 |
| | AWQ | 7.72 | 10.49 | 46.33 | 18.90 | 39.88 | 78.20 | 58.97 | 33.80 | 32.86 | 44.13 |
| | MoEQuant+ | 7.85 | 10.23 | 46.40 | 18.90 | 45.41 | 78.20 | 59.03 | 33.60 | 33.14 | 44.95 |
| | GPTQ | 7.55 | 10.24 | 46.60 | 13.41 | 47.08 | 78.87 | 59.64 | 33.20 | 32.76 | 44.50 |
| | MoEQuant++ | 7.70 | 10.08 | 47.60 | 21.95 | 48.97 | 79.20 | 59.30 | 33.80 | 32.60 | 46.20 |

[MINE] Average gains: AWQ to "+" +1.68 (Qwen-chat) and +0.82 (DeepSeek-chat); GPTQ to "++" +1.76 and +1.70 on the printed averages (+1.83 for Qwen-chat if the GPTQ average is recomputed from its cells as 43.12, consistency check 5). Same PPL pattern as Table 1: WikiText2 worse (8.38 to 8.65; 7.55 to 7.70), C4 better (10.78 to 10.21; 10.24 to 10.08). Cell tally over 7 tasks x 2 models: "++" beats GPTQ in 11 cells and loses 3 (HellaSwag on both models, 58.72 to 58.53 and 59.64 to 59.30; DeepSeek-chat MathQA, 32.76 to 32.60); "+" beats AWQ in 11, ties 2 (DeepSeek-chat HumanEval and BoolQ) and loses 1 (DeepSeek-chat OpenBookQA, 33.80 to 33.60).

[MINE] Two further text claims checked on the 7-task averages of Tables 1 and 8. (a) Instruction-tuned models are "often more challenging" to quantize than base models (p.8): true for DeepSeek (GPTQ costs 3.46 points on the chat model against 1.85 on the base model; RTN 8.74 against 5.01), not for Qwen (GPTQ 2.25 with the recomputed average against 2.20; RTN 11.69 against 14.31). (b) MoEQuant "significantly improves generalizability, particularly in instruction-finetuned models" (p.9): holds for "++" (+1.83 and +1.70 on the chat models against +0.59 and +1.00 on the base models), mixed for "+" (+1.68 and +0.82 against +1.75 and +0.45).

### Tables 3 (p.8) and 9 (p.13): 3-bit weights

Table 3 is the Avg. column of Table 9, except that Mixtral GPTQ is printed 45.03 in Table 3 and 45.04 in Table 9.

| Model | Bits | Method | Wiki2 PPL | C4 PPL | MMLU | HumanEval | GSM8K | BoolQ | HellaSwag | OpenBookQA | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-MoE-16B | FP | | 6.51 | 9.04 | 44.60 | 26.83 | 20.16 | 72.72 | 58.06 | 32.20 | 31.49 | 40.86 |
| | 3 | RTN | 26352 | 32357 | 24.8 | 0.00 | 1.59 | 51.62 | 26.18 | 15.60 | 21.44 | 20.17 |
| | 3 | AWQ | 4622 | 5505 | 27.80 | 1.90 | 2.88 | 53.20 | 27.97 | 17.80 | 23.86 | 22.20 |
| | 3 | MoEQuant+ | 5100 | 4924 | 33.20 | 8.72 | 10.44 | 59.24 | 29.22 | 20.60 | 25.14 | 26.65 |
| | 3 | GPTQ | 7.17 | 11.66 | 37.30 | 17.68 | 11.60 | 72.31 | 53.68 | 27.80 | 29.72 | 35.85 |
| | 3 | MoEQuant++ | 7.55 | 10.88 | 40.00 | 20.12 | 12.81 | 69.72 | 54.09 | 29.00 | 29.61 | 36.47 |
| Mixtral-8x7B | FP | | 3.84 | 6.87 | 70.50 | 32.93 | 65.88 | 85.23 | 64.88 | 35.80 | 42.41 | 56.80 |
| | 3 | RTN | 44944 | 51241 | 25.30 | 0.00 | 0.00 | 41.52 | 25.61 | 18.40 | 19.66 | 18.64 |
| | 3 | AWQ | 7.38 | 13.13 | 45.80 | 10.37 | 10.39 | 75.23 | 53.04 | 28.00 | 29.55 | 36.05 |
| | 3 | MoEQuant+ | 8.77 | 11.44 | 49.40 | 14.44 | 17.29 | 77.22 | 54.29 | 30.10 | 32.34 | 39.30 |
| | 3 | GPTQ | 4.64 | 9.12 | 57.80 | 22.56 | 22.59 | 79.82 | 61.30 | 30.40 | 40.80 | 45.04 |
| | 3 | MoEQuant++ | 4.90 | 8.24 | 64.10 | 28.05 | 43.21 | 82.81 | 60.07 | 31.20 | 38.82 | 49.75 |

Reading [MINE]:

- RTN collapses on both models. AWQ collapses on DeepSeek (PPL 4622 / 5505) but not on Mixtral (7.38 / 13.13). MoEQuant+ on DeepSeek is still collapsed by perplexity (5100 / 4924) although its average rises from 22.20 to 26.65.
- GPTQ to "++": DeepSeek +0.62 on the printed averages (+0.74 if the GPTQ average is recomputed from its cells as 35.73, consistency check 5), Mixtral +4.71. The Mixtral gain is carried by GSM8K, 22.59 to 43.21. "++" loses to GPTQ on DeepSeek BoolQ (72.31 to 69.72) and MathQA, and on Mixtral HellaSwag (61.30 to 60.07) and MathQA (40.80 to 38.82).
- Gap to FP at 3 bits for "++": 4.39 (DeepSeek) and 7.05 (Mixtral).

### Table 4 (p.9): inference speed and memory, 4-bit against FP16, A6000

| Model | Speed FP (tokens/s) | Speed quantized | Speed-up | Memory FP (GB) | Memory quantized | Saving |
|---|---|---|---|---|---|---|
| Qwen-MoE-14B | 8.35 | 10.60 | 1.27 | 27.88 | 8.51 | 3.28 |
| DeepSeek-MoE-16B | 20.81 | 24.45 | 1.17 | 32.23 | 9.87 | 3.27 |
| Mixtral-8x7B | 10.24 | 21.25 | 2.08 | 89.64 | 23.97 | 3.74 |

Text: "an average inference speedup of over 1.2× and memory savings exceeding 3.2×", enabling deployment on "consumer-level devices, such as the Nvidia 4090 GPU" (p.9); the Impact Statement repeats both factors (p.9). [MINE] The mean of the three speed-ups is 1.51; DeepSeek alone is 1.17. The memory saving is at least 3.27 on every model. These numbers describe 4-bit weights with some unspecified inference kernel and would be the same for RTN or GPTQ; they are not a property of EBSS or AGQ. The FP Mixtral footprint (89.64 GB) exceeds one A6000 (48 GB per `GPTQ.md` Table 6), so that baseline spans several GPUs and part of the 2.08x may be a multi-GPU effect. Quantized Mixtral at 23.97 GB is 0.03 GB under a 24 GB RTX 4090 (`Atom-verified.md` gives 24 GB).

### Figures

**Figure 1 (p.2)**: GPTQ against MoEQuant(GPTQ) on GSM8K and HumanEval for six models ("I" = instruction-tuned). Printed relative-gain labels, checked against the tables [MINE arithmetic]:

| Figure 1 model | Task | Printed label | Same quantity from the tables (GPTQ to "++") | Agrees |
|---|---|---|---|---|
| QwenMoE-I | GSM8K | +11.62% | 26.08 to 29.11 = +11.62% (Table 2) | yes |
| QwenMoE-I | HumanEval | +99.91% | 15.24 to 21.95 = +44.03% (Table 2) | no |
| Deepseek-I | GSM8K | +5.90% | 47.08 to 48.97 = +4.01% (Table 2) | no |
| Deepseek-I | HumanEval | +113.72% | 13.41 to 21.95 = +63.68% (Table 2) | no |
| Deepseek | GSM8K | +5.85% | 19.18 to 19.18 = 0.00% (Table 1) | no |
| Deepseek | HumanEval | +10.82% | 22.56 to 25.00 = +10.82% (Table 1) | yes |
| QwenMoE | GSM8K | +3.79% | 56.25 to 58.38 = +3.79% (Table 1) | yes |
| QwenMoE | HumanEval | +6.49% | 28.05 to 29.87 = +6.49% (Table 1) | yes |
| Mixtral | GSM8K | +46.60% | 57.92 to 61.79 = +6.68% (Table 1) | no |
| Mixtral | HumanEval | +62.48% | 27.60 to 32.15 = +16.49% (Table 1) | no |
| Mixtral-I | GSM8K | +4.19% | no table | n/a |
| Mixtral-I | HumanEval | +11.77% | no table | n/a |

Marker heights are not used as data. Qualitatively they follow the labels, not the tables (the Mixtral GPTQ GSM8K marker sits far below Table 1's 57.92), so the mismatch is in the plotted data and not only in the label text.

- **Figure 2 (p.2)**: share of tokens per routing expert in the first MoE layer of Qwen-MoE, for C4 and WikiText2 ("128 × 512 tokens") and EBSS. No values printed. Qualitatively one WikiText2 expert stands far above all others, C4 has several smaller spikes, and the EBSS curve stays in a narrow band. A uniform share over 60 experts would be 1/60 = 0.017 [MINE].
- **Figure 3 (p.3)**: architecture schematic (Norm, Attn, Norm, MoE; gating over shared and routing experts).
- **Figure 4 (p.5)**: perplexity of DeepSeek-MoE-16B on different texts: WikiText2 6.51, HumanEval 3.05, GSM8k 2.88, CEval 5.13, MMLU 7.10, EBSS 1.20. Used to argue that natural datasets are misaligned with "the model's inherent distribution" (p.4). [MINE] PPL 1.20 means a geometric-mean token probability of 1/1.20 = 0.83: near-deterministic, mode-seeking text.
- **Figure 5 (p.6)**: the EBSS illustration described under Algorithm.

### Consistency checks on the printed numbers [MINE]

1. **Figure 1 against Tables 1-2**: 6 of the 10 checkable labels disagree (table above); the Mixtral-I pair has no table.
2. **Abstract against tables**: the abstract claims "more than 10 points accuracy gain in the HumanEval for DeepSeekMoE-16B under 4-bit quantization" (p.1). The tables give 22.56 to 25.00 (+2.44) for the base model (Table 1) and 13.41 to 21.95 (+8.54) for the chat model against GPTQ (Tables 2, 8); against AWQ the gain is 0.00 to 0.30. Only RTN to "++" on the chat model exceeds 10 (10.41 to 21.95). Figure 1's +113.72% applied to Table 2's 13.41 would give 28.66, a gain of 15.25 points, which would fit the abstract, but 28.66 is in no table and would exceed the FP score 24.39.
3. **Table 2 against Table 8, MoEQuant+ rows**: Qwen-chat 53.22 / 18.92 / 22.34 (Table 2) against 55.34 / 13.60 / 20.87 (Table 8); DeepSeek-chat 46.80 / 19.20 / 47.42 against 46.40 / 18.90 / 45.41. All other rows agree. Table 8's averages (40.82, 44.95) match Table 8's own cells; with Table 2's cells they would be 41.49 and 45.34.
4. **Table 1 against Table 5, C4 PPL of "++"**: 9.62 / 9.22 / 7.34 in Table 1 against 9.68 / 9.25 / 7.38 in Table 5. In Table 5 the EBSS-only rows read 9.62 / 9.22 / 7.38.
5. **Averages that do not match their rows**: Qwen-chat GPTQ in Table 8 is printed 43.19, the seven cells average 43.12; DeepSeek 3-bit GPTQ in Tables 3 and 9 is printed 35.85, the cells average 35.73 (35.85 is also the 4-bit RTN average of the same model in Table 1). Every other average agrees with its cells to within 0.01.
6. **Appendix text against Table 5**: see Ablations.
7. **Entries off the benchmark grid**: HumanEval has 164 problems [FROM MEMORY; `BrokenOnArrival.md` also records HumanEval+ as /164], so single-run pass@1 values are multiples of 0.61. Thirteen distinct printed HumanEval values are not (allowing 0.01 for rounding or truncation): 22.10, 25.45, 27.60, 32.15 (Table 1), 29.54, 31.19 (Table 5), 18.92, 19.20 (Table 2), 10.41 (Tables 2 and 8), 13.60 (Table 8), 1.90, 8.72, 14.44 (Table 9). Seven of the nine MoEQuant+ HumanEval cells are off the grid, and so are all four Mixtral 4-bit GPTQ-family cells (GPTQ, AGQ only, EBSS only, "++"); the remaining two are the DeepSeek-chat RTN cell (10.41, nearest grid value 10.37) and the DeepSeek 3-bit AWQ cell (1.90, nearest 1.83). Likewise OpenBookQA 32.12 (Table 1) and 30.10 (Table 9), both MoEQuant+ rows, are not multiples of 0.2 while every other OpenBookQA entry is [FROM MEMORY: 500 test items]. GSM8K shows the same pattern: with 1,319 test problems (the size recorded in `GEAR.md` and `InstructionEvaluation405B.md`; the paper does not print it), six of the nine MoEQuant+ GSM8K cells are not multiples of 1/1319 at the same 0.01 tolerance (18.90 and 50.66 in Table 1, 22.34 and 47.42 in Table 2, 20.87 in Table 8, 10.44 in Table 9; each is 0.016 to 0.036 from the nearest grid value), while all 39 other distinct GSM8K cells are. So the MoEQuant+ rows are off-grid on three benchmarks, and they are also the only rows that differ between Table 2 and Table 8 (check 3). Either some runs used a different protocol (several samples per problem, or an average over runs) or values were mistranscribed; the paper does not say.
8. **Smaller slips**: "GAQ" for AGQ and "Appendix 3" for A.2 (p.8); "Equation 1" cited as the layer-wise loss, which is Eq. 7 (p.6); AWQ described as using Eq. 7 for "weight pruning" and OBQ attributed to LeCun et al. 1989 (p.4); DeepSeek-V3 cited as (Lu, 2025), whose reference entry is an unrelated scaling-laws paper (p.3, p.11); the reference list keeps the ICML template entry Langley (2000) (p.10). Notation: Eq. 10 prints "$\mathcal D\in=$" and mixes $N$ with $n$, Eq. 11 has an unbalanced parenthesis, and $m$, $n$ are the expert counts in Eq. 1 but the vocabulary size and sequence length in Eq. 10 (pp.3, 5). The sentence "we conduct decomposition experiments" is printed twice in a row (p.8).
9. **Bold face is not always the best quantized entry** (bold cells identified from the font names in the PDF): Table 1 bolds DeepSeek MoEQuant+ OpenBookQA 32.12 although the AWQ row has 32.20 (p.7); Table 5 bolds DeepSeek EBSS-only HellaSwag 57.21 although the AGQ-only row has 57.30 (p.12); Table 8 bolds DeepSeek-chat GPTQ MathQA 32.76 although AWQ has 32.86 and MoEQuant+ 33.14 (p.13). Two of the three involve a MoEQuant+ cell, one of them the off-grid 32.12 of check 7.

## Ablations and sensitivity

### Table 5 (p.12): EBSS and AGQ on GPTQ, 4-bit

The captions of Tables 5, 6 and 7 do not print a bit width. "4-bit" is inferred: the off/off and on/on rows equal the 4-bit GPTQ and "++" rows of Table 1 (apart from the C4 perplexities of consistency check 4), and Tables 6-7 contain the same 40.01.

| Model | EBSS | AGQ | Wiki2 PPL | C4 PPL | MMLU | HumanEval | GSM8K | BoolQ | HellaSwag | OpenBookQA | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen-MoE-14B | FP | | 7.22 | 9.30 | 59.60 | 32.32 | 62.55 | 79.82 | 57.96 | 30.40 | 35.77 | 51.20 |
| | off | off | 7.43 | 10.11 | 57.90 | 28.05 | 56.25 | 78.77 | 56.54 | 29.00 | 36.48 | 49.00 |
| | off | on | 7.44 | 10.09 | 57.30 | 29.27 | 56.41 | 76.45 | 56.86 | 31.00 | 35.87 | 49.02 |
| | on | off | 7.56 | 9.62 | 58.80 | 27.44 | 56.71 | 78.77 | 56.73 | 30.80 | 35.27 | 49.21 |
| | on | on | 7.55 | 9.68 | 58.30 | 29.87 | 58.38 | 78.04 | 56.87 | 30.20 | 35.50 | 49.59 |
| DeepSeek-MoE-16B | FP | | 6.51 | 9.04 | 44.60 | 26.83 | 20.16 | 72.72 | 58.06 | 32.20 | 31.49 | 40.86 |
| | off | off | 6.66 | 9.39 | 40.60 | 22.56 | 19.18 | 72.17 | 57.03 | 30.60 | 30.95 | 39.01 |
| | off | on | 6.66 | 9.38 | 41.60 | 23.17 | 17.89 | 74.52 | 57.30 | 31.20 | 30.88 | 39.50 |
| | on | off | 6.77 | 9.22 | 44.00 | 23.78 | 18.19 | 73.24 | 57.21 | 31.80 | 30.92 | 39.87 |
| | on | on | 6.78 | 9.25 | 42.20 | 25.00 | 19.18 | 73.49 | 57.20 | 31.40 | 31.66 | 40.01 |
| Mixtral-8x7B | FP | | 3.84 | 6.87 | 70.50 | 32.93 | 65.88 | 85.23 | 64.88 | 35.80 | 42.41 | 56.80 |
| | off | off | 4.03 | 7.67 | 68.50 | 27.60 | 57.92 | 84.22 | 64.08 | 30.60 | 41.07 | 53.42 |
| | off | on | 4.04 | 7.64 | 68.30 | 29.54 | 60.12 | 83.36 | 64.04 | 32.80 | 41.54 | 54.24 |
| | on | off | 4.10 | 7.38 | 69.10 | 31.19 | 60.50 | 84.83 | 64.21 | 34.20 | 42.01 | 55.15 |
| | on | on | 4.12 | 7.38 | 69.60 | 32.15 | 61.79 | 84.98 | 64.05 | 33.60 | 42.95 | 55.58 |

Derived from Table 5 [MINE]:

| Model | GPTQ gap to FP | AGQ only | EBSS only | Both | Share of gap closed: AGQ / EBSS / both |
|---|---|---|---|---|---|
| Qwen-MoE-14B | 2.20 | +0.02 | +0.21 | +0.59 | 0.9% / 9.5% / 26.8% |
| DeepSeek-MoE-16B | 1.85 | +0.49 | +0.86 | +1.00 | 26.5% / 46.5% / 54.1% |
| Mixtral-8x7B | 3.38 | +0.82 | +1.73 | +2.16 | 24.3% / 51.2% / 63.9% |

- EBSS alone beats AGQ alone on all three models. The two are sub-additive on DeepSeek and Mixtral (0.49 + 0.86 > 1.00; 0.82 + 1.73 > 2.16) and super-additive on Qwen.
- AGQ leaves perplexity where GPTQ left it (changes of at most 0.03). The whole WikiText2-up, C4-down shift comes with EBSS (Qwen 7.43 to 7.56 and 10.11 to 9.62), which is what a change of calibration domain alone would do.
- Per-task effects are not monotone. Adding AGQ on top of EBSS lowers MMLU on Qwen (58.80 to 58.30) and DeepSeek (44.00 to 42.20) and OpenBookQA on all three (30.80 to 30.20; 31.80 to 31.40; 34.20 to 33.60). AGQ alone lowers DeepSeek GSM8K (19.18 to 17.89) and BoolQ on Qwen (78.77 to 76.45) and Mixtral (84.22 to 83.36).
- The ablation exists only for the GPTQ variant. There is no EBSS-only or AGQ-only row for AWQ, and none at 3 bits.
- Appendix text (p.12) against the table: "EBSS brings a nearly 1.3% improvement, while AGQ brings about 2%", combined 2.6%, for DeepSeek. The relative gains from Table 5 are AGQ-only +1.26%, EBSS-only +2.20%, both +2.56%, so the two names are swapped in the text. The combined gain is said to be "similar on the Qwen-MoE-14B"; Qwen's combined relative gain is +1.20%. The text also says that "for Mixtral 8x7b, the result of AGQ is not better than that of convential GPTQ"; Table 5 has AGQ-only at 54.24 against 53.42.

### Table 6 (p.12): $\tau$, DeepSeek-MoE-16B, MoEQuant++, average of 7 tasks

| $\tau$ | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 |
|---|---|---|---|---|---|---|
| Avg. | 39.82 | 39.89 | 40.01 | 39.98 | 39.69 | 39.71 |

### Table 7 (p.12): branch number $w$, same setting

| $w$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Avg. | 39.77 | 39.80 | 40.01 | 39.98 | 40.01 | 40.00 | 40.00 | 40.01 | 40.00 | 40.10 | 40.07 | 40.08 | 40.11 |

- The paper: $\tau=1.2$ maximises the average; "setting $w$ to 4 yields optimal results", larger $w$ gives "only marginal" gains at much higher generation time (p.12). The bold cell is $w=4$ (40.01); the table maximum is 40.11 at $w=50$. The main text is more careful than the appendix: there $w$ is set to 4 "to balance effectiveness and efficiency" (p.8), which the table supports; only the appendix word "optimal" is contradicted.
- The appendix states that $\tau$ "controls the significance of expert balance in the sentence probability distribution" and that $w$ "determines the diversity of the generated sentences", with larger $w$ improving diversity (p.12). Neither the balance $\sigma$ nor any diversity statistic is reported for any setting.
- [MINE] The whole $\tau$ range moves the average by 0.32 and the whole $w$ range by 0.34. For scale, the AGQ-only row of Table 5 (WikiText2 calibration) is 39.50, so swapping in EBSS adds between +0.19 ($\tau=1.4$) and +0.61 ($w=50$). No setting removes the balance term ($\tau\to\infty$) or tests $w=1$, so the tables cannot show that expert balance, as opposed to self-generation, is what helps.
- [MINE] $\tau$ and $w$ are picked on the average of the seven evaluation tasks for one of the evaluated models, then used for all models. The value of $w$ behind Table 6 and of $\tau$ behind Table 7 is not stated; both tables contain the 40.01 of Table 1, so presumably $w=4$ and $\tau=1.2$.
- Not ablated: calibration set size or length, the definition of $u$, the power of $c$ in AGQ, rotation on/off, any second seed.

## Limitations

**Stated by the authors.** There is no limitations section and the conclusion lists none (p.9). The nearest statements:

- AGQ alone is "not better than" plain GPTQ on Mixtral-8x7B, called "inevitable" (p.12; Table 5 does not actually show this, see above).
- Larger $w$ brings marginal gains while "significantly increasing generation time" (p.12).
- The objective is not solved exactly: both sub-problems are called NP-hard, the search is pruned (p.5), and the candidate token's own routing is left out of the score for cost (p.6).
- MoEQuant has higher WikiText2 perplexity than the base methods; the authors attribute the baselines' advantage to overfitting on their WikiText2 calibration set (Table 1 caption, p.7; p.8).

**Mine.**

1. **The main comparison confounds method and data.** Baselines calibrate on 128 WikiText2 segments; MoEQuant calibrates on EBSS text of unstated size. No baseline uses C4, a mixed-domain set, more tokens, or plain self-generated text. The paper argues against a multi-domain set in one sentence (true domain balance is "both complex and impractical", p.4) but does not try one. Table 5 isolates EBSS from AGQ but not "balanced" from "self-generated" or from "not WikiText2".
2. **The cross-model pattern runs against the stated mechanism.** If under-loaded experts were the problem, models with many small experts should gain most from balancing. Qwen routes 4 of 60 experts (p.3) and gains least from EBSS (+0.21, 9.5% of the gap); Mixtral activates two experts (p.3) out of 8 [FROM MEMORY], so each expert already sees about a quarter of the tokens, and it gains most (+1.73, 51.2%). A calibration-domain effect explains this ordering at least as well as an expert-balance effect does. Caveat on my own argument: it rests on three single-run models that also differ in expert width, in always-on shared experts (four in Qwen, p.3; balancing cannot change their load) and in base accuracy, so it is suggestive, not a test.
3. **Imbalance is never measured.** $\sigma$ (Eq. 3-4) is not reported for WikiText2, C4 or EBSS on any model. Figure 2 shows one layer of one model. No per-expert token counts, Hessian conditioning or per-expert reconstruction error are given, so the chain load to error to accuracy is untested. With 128 x 512 = 65,536 tokens and 4-of-60 routing, even a perfectly balanced set gives about 4,369 tokens per routed expert per layer; whether simply using more tokens fixes the problem is not tried.
4. **No seeds, no variance, small effects.** Nothing is repeated. Average gains of the full method at 4 bits range from +0.45 to +2.55 points (Tables 1 and 8); a single component can be worth as little as +0.02 (AGQ alone on Qwen, Table 5). For scale, other notes in this project record seed standard deviations for GPTQ on dense models of 0.63 to 0.86 points on a multi-task mean at W4A16 (`ZipCal.md`, Table 3 there, subject to that note's data-integrity caveats) and 0.13 to 0.56 pp at W3 (`FragCal.md`, Table 24 there). Several of MoEQuant's gains are of that order. The HumanEval result that "even surpasses the full-precision model" (p.8) is 21.95 against 21.34, one problem out of 164 [FROM MEMORY]. QuaRot's random sign vector (`QuaRot.md`) and the WikiText2 segment draw are unreported sources of variance.
5. **Headline claims that the tables do not support, or support only in part.** (a) The abstract's "more than 10 points" on HumanEval (consistency check 2). (b) The claim of "substantial improvements in both perplexity and task-specific scores" (p.8) is supported for C4 only: C4 PPL is better than the base method in all 14 base-versus-MoEQuant pairs of Tables 1, 8 and 9, and WikiText2 PPL is worse in all 14. The paper does not hide this. The sentence before the claim and the Table 1 caption concede the WikiText2 direction and attribute it to the baselines overfitting their WikiText2 calibration set. That attribution is plausible (Table 5: the shift appears as soon as EBSS replaces WikiText2) but not tested directly, because no baseline is calibrated on anything else. (c) The conclusion's "near-floating-point accuracy even with low-bit quantization" (p.9): the 3-bit gaps are 4.39 and 7.05 average points. At 4 bits the phrase fits "++" (gaps 0.85 to 1.61) but not "+" on Qwen and Mixtral (6.93 and 5.61). (d) At 3 bits, "MoEQuant+ and MoEQuant++ consistently achieve the highest average scores" (p.8): MoEQuant+ is below plain GPTQ on both models (26.65 against 35.85; 39.30 against 45.03); each variant only beats its own base method.
6. **Internal inconsistencies** between Figure 1, the abstract, Table 2 and the full tables (consistency checks 1-7) mean several numbers exist in two versions. I treat Tables 1, 5, 8 and 9 as the record and Figure 1 as unreliable.
7. **Baselines are not matched to each other or to their source papers.** "GPTQ" includes QuaRot's rotation and "AWQ" apparently does not (none is mentioned, p.7), so the AWQ-versus-GPTQ gap is not a method comparison. AWQ is run per-channel on WikiText2 (p.7), not with group size 128 on Pile as in its own paper (`AWQ.md`). No other MoE-aware quantizer is compared. No rotation-off ablation.
8. **AGQ's weighting is not derived.** The loss uses $c_i$ where the output error scales as $c_i^2$ (D6); the linearisation is exact only for ReLU (D4); shared experts are not discussed (D7). AGQ alone is worth +0.02 on Qwen.
9. **EBSS text is probably degenerate.** PPL 1.20 (Figure 4) is what a likelihood-maximising search produces, not what sampling from the model produces. The claim that EBSS data are "consistent with the pretraining data distribution" (p.2) is untested; no diversity or repetition statistics are shown, and no sampled self-generation baseline is run.
10. **Test-set tuning and in-domain evaluation.** $\tau$ and $w$ are chosen on the reported evaluation tasks. The baselines' WikiText2 perplexity is in-domain to their calibration data (split unstated), which the caption of Table 1 itself concedes.
11. **Unreported overhead.** No time or memory for EBSS generation or for quantization; no calibration token count. The efficiency table measures 4-bit inference generally, with an undescribed kernel.
12. **Scope.** Weight-only; no activation or KV-cache quantization; no 2-bit; 3-bit on two of five models; no dense-model control; which modules are quantized (router included or not) is not stated.
13. **3-bit AWQ rows are hard to interpret.** DeepSeek MoEQuant+ has WikiText2 PPL 5100 yet GSM8K 10.44 (FP 20.16) and MMLU 33.20. A model that broken on perplexity solving a tenth of GSM8K is not explained.
14. **Evaluation protocol is underspecified and possibly not uniform** (consistency check 7).
15. **Not a perplexity-only evaluation, to its credit.** Seven accuracy tasks are reported, two of them generative (HumanEval, GSM8K). But those two carry the headline gains and are the least documented (shots, prompts, decoding, number of samples).

## Relation to other work in this project

- **`GPTQ.md`, `AWQ.md`.** MoEQuant changes neither solver. For GPTQ it replaces $H=XX^\top$ by $X\,\mathrm{diag}(c)\,X^\top$; for AWQ it reweights the search loss. Its GPTQ baseline differs from the GPTQ paper's setup (128 x 2048 tokens of C4, asymmetric min-max grid) and its AWQ baseline from the AWQ paper's (Pile, group size 128). AWQ's own Mixtral numbers (FP16 5.94, INT4-g128 6.05, INT3-g128 6.52; Table 5 there) are on a different perplexity protocol from MoEQuant's (FP 3.84) and show no INT3 collapse with grouping, whereas MoEQuant's per-channel AWQ baseline reaches 7.38 at 3 bits on Mixtral and collapses on DeepSeek.
- **`QuaRot.md`.** QuaRot lists mixture-of-experts as not covered (p.10 there). MoEQuant uses QuaRot's fused Hadamard rotation inside its GPTQ pipeline on three MoE models but reports no rotation ablation, so it adds usage, not evidence, about rotations for MoE. Like QuaRot it uses WikiText2 for GPTQ calibration; unlike QuaRot it reports that the resulting WikiText2 perplexity overstates quality.
- **`SmoothQuant.md`, `Atom-verified.md`.** SmoothQuant reports Mixtral-8x7B FP16 WikiText2 perplexity 3.842 at sequence length 2048 (Table 7 there) and Atom reports 3.84 (Table 4 there, length not stated). MoEQuant's FP value is 3.84, which suggests the usual 2048-token protocol although the paper does not state it [MINE]. Atom's footnote that one outlier-channel index set shared across Mixtral experts works as well as per-expert sets suggests that experts in a layer share input statistics; that supports pooling Hessians across experts as an alternative fix for under-loaded experts [MINE].
- **`LLM-QAT-verified.md`.** Same idea of model-generated data, there for QAT on dense LLaMA. Two points of contact. (a) Agreement: training on WikiText drives Wiki2 perplexity down while C4 perplexity and zero-shot accuracy get worse (Table 3 there), the same WikiText2-versus-C4 pattern MoEQuant sees in its baselines. (b) Tension: there, always-top-1 generation was the worst generated variant (zero-shot average 60.6 against 62.9 sampled and 63.1 hybrid). EBSS is a likelihood-maximising beam search (PPL 1.20), closer to top-1 than to sampling, and MoEQuant runs no sampled-generation baseline although it cites LLM-QAT for self-sampling (p.5).
- **`CalibrationOutliers.md`.** That paper concludes that calibration-set quality and content have little effect on modern dense LLMs at W4 (GPTQ and AWQ, group size 128). MoEQuant claims the opposite for MoE models at W4 per-channel: changing only the calibration set moves the 7-task average by +0.21 to +1.73 and C4 perplexity by 0.17 to 0.49 (Table 5). Different architectures, granularity and tasks, and neither side has matched variance, so this is a tension, not a refutation.
- **`ZipCal.md`, `FragCal.md`.** ZipCal argues for lexical diversity and tail coverage in calibration text, finds the selection effect within seed noise at W4, and lists MoE as untested; it also shows GSM8K under GPTQ swinging by 8-9 points across calibration categories, which fits MoEQuant's large GSM8K movements. EBSS goes the other way and minimises perplexity. FragCal finds the calibration-composition effect concentrated at 2 bits for iterative quantizers: for GPTQ at W3G128 its panel mean is +0.23 pp with a confidence interval spanning zero, and at W4 all method means are within 0.08 pp. Its one Mixtral-8x7B-Instruct W3G128 probe (ARC-C) has GPTQ at -1.39 pp under task-informed calibration. MoEQuant reports larger calibration effects for GPTQ at W4 on MoE models (EBSS alone +0.21 to +1.73 points, Table 5) and +4.71 at 3 bits on Mixtral for EBSS and AGQ together (Table 9; no 3-bit ablation separates the two), from a different intervention, a different granularity and without seeds, so the two are in tension but not directly comparable.
- **`GuidedQuant.md`.** GuidedQuant's Hessian is $X^\top\mathrm{Diag}(s)X$ with $s$ from squared end-loss gradients. AGQ is the same template with a forward-only weight $s_i=c_i$. [MINE] By the chain rule the gradient with respect to an expert's output carries the factor $c_i$, so GuidedQuant's squared-gradient weight for an expert layer already contains $c_i^2$, consistent with D6. AGQ is the cheap special case; GuidedQuant is the principled reference that MoEQuant does not compare against.
- **`GPTQv2.md` (GPTAQ).** Asymmetric calibration corrects for input drift from earlier quantized layers. In an MoE model that drift can also flip routing decisions, a discrete propagation channel. MoEQuant does not measure or address it.
- **`AQLM.md` against `EvaluatingQuantizedLLMs.md`.** AQLM leaves Mixtral's gate (router) layer unquantized because quantizing it "hurts a lot" (p.14 there); the evaluation study finds no gain from keeping Mixtral's gate in FP16 on LAMBADA (p.19 there). MoEQuant does not say whether it quantizes the router.
- **`EAQuant.md`, `MC-MoE.md`, `MCSharp.md`** (MoE-specific notes added to this project after this note was drafted; what follows is what those notes record, not re-checked against their PDFs). EAQuant lists MoEQuant among weight-only MoE work that leaves the channel structure of activation outliers and router sensitivity unexplored (A.3, p.11 there), reuses MoEQuant's Table 1 and Table 9 perplexities as baseline rows of its own Table 7, and prints different FP C4 perplexities for the same models (9.10 and 6.98 against 9.04 and 6.87 here) while the WikiText2 values agree (6.51, 3.84); MoEQuant does not state its C4 protocol. EAQuant addresses the same under-loaded-expert premise by adding calibration batches until every expert has enough routed tokens, and it calibrates the router explicitly. MC-MoE quantizes the router at 4 bits and uses routing statistics only to choose per-expert bit-widths before unweighted GPTQ; `MCSharp.md` identifies that as the load-aware allocation asked for in open question 10 below.
- **`SliMLLM.md`.** Mixtral at 2 bits: GPTQ 16.38, AWQ 3.2e5 (Table 11 there). AWQ collapsing on an MoE model at low bits matches MoEQuant's 3-bit DeepSeek AWQ row.
- **`TaskStratifiedScaling.md`.** Also leaves MoE to future work. MoEQuant supplies MoE numbers on knowledge tasks (MMLU) and generation tasks at W4 and W3, with the caveats above (`MC-MoE.md` records Mixtral generation numbers at lower bit-widths; that note calls the two sets not comparable).
- **What it adds overall**: a concrete case that W4 weight-only PTQ on MoE models can look harmless on perplexity and still lose much of HumanEval and GSM8K; a zero-cost token-weighted Hessian; and beam-style self-generated calibration for PTQ. What it does not settle is whether any of the gain is specific to expert balance.

## Open questions and research hooks

1. **Separate balance from data source.** Fixed quantizer (rotated GPTQ, W4 and W3, per-channel), equal token budget, at least 3 seeds, calibration sets: WikiText2-train, C4, a mixed-domain set, greedy self-generation ($w=1$), beam $w=4$ with the $\sigma$ term removed, sampled self-generation (LLM-QAT hybrid), EBSS. Report $\sigma$ for every set next to accuracy. If the paper's mechanism holds, accuracy tracks $\sigma$ within the self-generated family and the benefit is larger for Qwen and DeepSeek than for Mixtral. Table 5 currently shows the reverse ordering.
2. **Balanced selection of real text.** Greedily pick real sequences from a pool to minimise $\sigma$ (a ZipCal-style coverage loop over expert-usage counts). This gives balance without model-generated, PPL-1.2 text.
3. **Token budget against balance.** Grow WikiText2 or C4 calibration from 128 x 512 upward and plot per-expert reconstruction error against tokens routed to that expert. If error flattens once an expert has a few multiples of its input dimension in tokens, imbalance is a small-sample problem and more data is the cheaper fix.
4. **Exponent of the gate weight.** $H=X\,\mathrm{diag}(c^{p})X^\top$ for $p\in\{0,\tfrac12,1,2\}$; $p=2$ matches the MoE-output error (D6). Use GuidedQuant weights as the reference.
5. **Shrunk Hessians for low-load experts.** $H_e\leftarrow(1-\lambda_e)H_e+\lambda_eH_{\text{pooled}}$ with $\lambda_e$ growing as the token count of expert $e$ falls. All experts of a layer read the same residual stream, so the pooled second moment is a natural prior.
6. **Routing drift.** Per layer, measure top-$k$ routing agreement between FP and quantized models on held-out text at W4 and W3, with the router kept FP and with it quantized. This would settle the AQLM / EvaluatingQuantizedLLMs disagreement and show whether router flips are a real error-propagation path.
7. **MoE-layer objective.** Reconstruct the mixed output $\sum_e c_eE_e(x)$ of all experts active on a token jointly, instead of each expert alone. Cross-terms between co-active experts are dropped by GPTQ and by AGQ alike.
8. **Is the effect MoE-specific?** Run the WikiText2-versus-self-generated comparison on a dense model of similar size with the same rotated GPTQ. Similar HumanEval and GSM8K gains would mean a calibration-domain effect.
9. **Quality of EBSS text.** Report repetition and distinct-n statistics, and the distance between EBSS Hessians and natural-text Hessians (relative Frobenius change, leading-eigenvector cosine, as in FragCal's Hessian spot check) for $w\in\{2,4,50\}$.
10. **Load-aware bit allocation.** Experts hold "up to 97%" of block parameters (p.1) and are used unevenly (Figure 2). Allocate bits per expert by usage times sensitivity at a fixed average budget. `MC-MoE.md` and `MCSharp.md` record a method of this kind (per-expert bit-widths chosen from routing statistics), without MoEQuant's calibration changes.
11. **3-bit AWQ on DeepSeek.** Test group size 128 and an asymmetric grid, and reconcile perplexity in the thousands with non-trivial GSM8K.
12. **AWQ variant.** Is AWQ's activation statistic (mean $|x|$ per channel, `AWQ.md`) also gate-weighted, or only the search loss? Ablate both.

## Reproducibility

- **Given**: $\tau=1.2$, $w=4$ (p.8, p.12); 4-bit and 3-bit weights, per-channel symmetric uniform (p.7); baselines on 128 WikiText2 segments (p.7); QuaRot-style Hadamard on weights before GPTQ, no online transforms (p.7); AWQ from its official repository, adapted (p.7); lm-evaluation-harness 0.4.4 and the official MMLU, GSM8K and HumanEval repositories (p.7); A6000 GPUs (p.7).
- **Missing**: EBSS set size, sequence length, seeding and which branches are kept; the definition of $u_l^e$ and whether shared experts count; the selection direction in Eq. 14; the affinity of shared experts; which modules are quantized (router, attention, embeddings, head); step-size or clipping rule; GPTQ damping and block size; AWQ grid; calibration segment length and split; perplexity context length; few-shot counts, prompts and decoding for MMLU, GSM8K and HumanEval; the 4-bit inference kernel behind Table 4.
- **Seeds**: none reported. No repeated runs, no error bars.
- **Code**: promised ("we will release the code", pp.2-3); the embedded link points to an anonymised review repository, not verified here.
- **Runtime**: none for EBSS or quantization. Inference speed and memory only (Table 4).
- **Bottom line**: the tables cannot be reproduced from the PDF alone; the calibration set, the central object of the method, is not specified beyond two hyper-parameters.

## Verification log

Independent check by a second reader who did not write this note (2026-12-25). Sources: the page-marked text `ptq/inbox/text/MoEQuant.txt` (all 13 pages, appendix included), the five PDF chunks under `ptq/inbox/text/2505.03804/` viewed as rendered pages, and `ptq/inbox/pdf/MoEQuant.pdf` read with pypdf for its link annotations, its three embedded figure images (Figures 1, 2, 4, viewed at full resolution) and the font names of the table cells (bold face). Nothing was fetched from the web.

### Claims checked: 463

| Part of the note | Claims | Outcome |
|---|---|---|
| Header: authors, affiliations, venue line, running head, arXiv stamp, code statement, embedded link | 11 | all confirmed |
| Core problem | 14 | all confirmed |
| Equations 1-19, symbol by symbol against the rendered pages | 19 | 18 as printed; Eq. 14 had one silently normalised symbol (correction 7) |
| Statements and quotations attached to the method text | 33 | all confirmed |
| Algorithm reconstruction, Figure 5 | 10 | all confirmed |
| Experimental setup | 30 | 1 inference stated as fact (correction 6) |
| Table rows of Tables 1, 2, 4, 5, 6, 7, 8, 9 (74 rows, 662 cells; compared by script with the text layer and by eye with the rendered pages) | 74 | identical, before and after the edits |
| Arithmetic and text claims derived from the tables | 44 | all confirmed |
| Figures 1-4: 12 printed labels, 10 recomputed gains, 6 bar values, descriptions | 38 | all confirmed |
| Consistency checks | 43 | 1 incomplete (correction 1) |
| Ablations and sensitivity | 54 | 1 softened (correction 5) |
| Limitations | 36 | 4 changed (corrections 2, 3, 4, 11) |
| Statements about other notes of this project, checked against those notes | 39 | 2 changed (corrections 8, 9) |
| Reproducibility | 12 | all confirmed |
| [FROM MEMORY] tags and untagged outside facts | 6 | 2 sources added (correction 10) |

No number in a results table, no equation other than the set in Eq. 14, and no page, table or equation reference had to be changed. All 57 row averages of Tables 1, 5, 8 and 9 were recomputed: 55 agree with their cells within 0.01, and the two that do not are the two already listed in consistency check 5. Every string the note sets in quotation marks was searched in the text layer: of 92 distinct strings (those added in this pass included), 82 occur verbatim; 3 were confirmed by eye (the code sentence that spans the page 2-3 break, the "Mixtral-I" axis label of Figure 1, the Eq. 10 misprint); 4 are not quotations of the paper (two are quoted from other project notes and were confirmed there, two are the note's own scare quotes); 3 are the labels "+", "++" and "I". One paraphrase that stood in quotation marks was replaced by the paper's wording (correction 11).

### Corrections

| # | Location | The note said | The paper says | Page |
|---|---|---|---|---|
| 1 | Consistency check 7 | "At least 11 printed HumanEval values" are off the 1/164 grid, and they "cluster in MoEQuant+ rows and in the Mixtral 4-bit GPTQ-family rows" | 13 distinct values are off the grid. The two that were missing are 18.92 (Table 2, Qwen-chat MoEQuant+) and 10.41 (Tables 2 and 8, DeepSeek-chat RTN). 10.41 and 1.90 (3-bit AWQ) lie outside the two named clusters | pp.7, 8, 12, 13 |
| 2 | Limitation 4 | "Average gains at 4 bits range from +0.02 to +2.55 points" | The full method gains +0.45 to +2.55 over its base method (Tables 1, 8). +0.02 is the AGQ-only ablation row for Qwen (Table 5), not a result of the method | pp.7, 12, 13 |
| 3 | Limitation 5(b) | Listed "improvements in both perplexity and task-specific scores" as a claim the tables do not support | Half supported: C4 PPL improves in 14 of 14 pairs. The paper concedes the WikiText2 direction itself and explains it by baseline overfitting (Table 1 caption; Sec. 5.2). Softened to "supported for C4 only; the explanation is not tested directly" | pp.7, 8 |
| 4 | Limitation 2 | The cross-model pattern "runs against the stated mechanism", with no qualification | The paper offers nothing either way. The argument rests on three single-run models that differ in expert width and in always-on shared experts (four in Qwen). Caveat added | pp.3, 12 |
| 5 | Ablations, Tables 6-7 | Set the appendix phrase "setting w to 4 yields optimal results" against the table maximum at w = 50 | The main text says w = 4 is chosen "to balance effectiveness and efficiency", which the table supports. Only the appendix wording is contradicted | pp.8, 12 |
| 6 | Experimental setup (baselines); Limitation 7 | "the AWQ row has no rotation"; "'AWQ' does not" | The Hadamard step is stated for GPTQ only; nothing is said about AWQ. Reworded as an inference | p.7 |
| 7 | Mathematics, Eq. 14 | Branch set transcribed as {S^1, S^2, ..., S^w} | Printed {S^i, S^2, ..., S^w}. The reading is now flagged | p.5 |
| 8 | Relation to other work, FragCal bullet | "+4.71 at 3 bits on Mixtral" given as a calibration effect | +4.71 is GPTQ to MoEQuant++ (EBSS and AGQ together); there is no 3-bit ablation. The EBSS-only effect is +0.21 to +1.73 at 4 bits | pp.12, 13 |
| 9 | Relation to other work, AQLM and TaskStratifiedScaling bullets | "MoEQuant, the one MoE-specific paper here"; MoEQuant "supplies first MoE numbers" | Not statements of the paper, and out of date for this project: `EAQuant.md`, `MC-MoE.md` and `MCSharp.md` exist. Removed; a bullet on those notes was added | n/a |
| 10 | Limitation 4; open question 12 | "QuaRot's random sign vector" and "AWQ's activation statistic (mean \|x\| per channel)" with no source or tag | Neither is in the PDF. Both are recorded in `QuaRot.md` and `AWQ.md`; those sources are now cited | n/a |
| 11 | Limitation 4 | The "surpasses full precision" HumanEval result, set in quotation marks | The paper's words are "the accuracy even surpasses the full-precision model". Replaced by the exact wording | p.8 |

### Added

1. Core problem: the paper's "data-free" label for EBSS (p.5) and its "one of the first studies in this area" claim (p.2).
2. Table 1 reading: two text claims of p.8 checked against the cells ("results comparable to full-precision models"; "exceeds the original performance by 1%").
3. Table 8: cell tally including the cells where MoEQuant loses to its base method; gains with the two mis-printed GPTQ averages recomputed (+1.83 for Qwen-chat, +0.74 for 3-bit DeepSeek).
4. Table 2: the Table 8 caption also names Mixtral, and Figure 1 plots a Mixtral-I pair that no table reports.
5. Table 4: the Impact Statement repeats the two factors; the smallest memory saving is 3.27.
6. Consistency check 7: six of the nine MoEQuant+ GSM8K cells are off the 1/1319 grid while all 39 others are on it; the MoEQuant+ rows are off-grid on three benchmarks and are the same rows that differ between Tables 2 and 8.
7. Consistency check 8: notation slips in Eq. 10 and Eq. 11, the reuse of m and n, and a duplicated sentence on p.8.
8. Consistency check 9 (new): three bold-face cells that are not the best quantized entry (Tables 1, 5, 8).
9. Table 5: the captions of Tables 5-7 print no bit width; "4-bit" is an inference.
10. Tables 6-7: the appendix's claims about what tau and w control (balance, diversity) are not backed by any reported statistic.
11. Limitation 1: the paper's one-sentence argument against multi-domain calibration (p.4).
12. Limitation 5(c): "near-floating-point" fits "++" at 4 bits (gaps 0.85 to 1.61) but not "+" on Qwen and Mixtral (6.93, 5.61).
13. Relation to other work: a bullet on `EAQuant.md`, `MC-MoE.md` and `MCSharp.md`, and a pointer from open question 10.
14. Table 8: two more text claims checked on the averages (instruction-tuned models "often more challenging" to quantize, p.8; gains "particularly in instruction-finetuned models", p.9).

### Not verified, and why

- **Code repository.** The link target on p.3 was confirmed in the PDF's annotations but not opened; this check used local sources only.
- **Figure 1 marker heights, Figure 2 point values.** Not printed. The embedded images were viewed and agree with the note's qualitative statements; only printed labels count as data.
- **[FROM MEMORY] facts.** That the three models use SiLU-gated FFNs and that OpenBookQA has 500 test items could not be confirmed from any local source; both stay tagged. HumanEval's 164 problems (`BrokenOnArrival.md`, `ReasoningPTQ.md`), GSM8K's 1,319 (`GEAR.md`, `InstructionEvaluation405B.md`) and Mixtral's 8 experts with top-2 routing (`MC-MoE.md`) are corroborated by other project notes. None of the tagged facts contradicts the paper.
- **Other papers.** The 39 statements about other project notes were checked against those notes, not against the PDFs behind them.
- **Which side of the A.1 mismatch is wrong.** The note concludes that the appendix sentence swaps EBSS and AGQ. The C4 perplexity pattern supports this (the row labelled EBSS-only is the one whose C4 PPL drops), but the PDF cannot settle whether the text or the column labels are at fault.
- **Cause of the off-grid entries.** Whether they come from a different protocol, an average over runs or transcription cannot be determined from the PDF.
- **The note's account of its own reading procedure** (which renders were opened) cannot be checked.

### Ledger

`ptq/research_notes/ledger/MoEQuant.csv` parses as one data row with the eight columns of `AWQ.csv`. Its coverage (13 pages; 1-9 and 12-13 in full, references 10-11 skimmed; A.1 and A.2 read; Figure 1 marker heights and Figure 2 point values not taken; code repository not opened) agrees with the "Read coverage" section above. Left unchanged.
