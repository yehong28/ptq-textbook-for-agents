# MoQAE: Mixed-Precision Quantization for Long-Context LLM Inference via Mixture of Quantization-Aware Experts

- **Title check (p.1)**: the title printed on page 1 is the heading of this note, word for word. It matches the assigned paper and the filename.
- **PDF**: `ptq/inbox/pdf/MoQAE.pdf` (11 pages; count confirmed by a byte scan of the page tree and by the page markers in the extracted text)
- **Authors (p.1)**: Wei Tao, Haocheng Lu, Xiaoyang Qu*, Bin Zhang, Kai Lu*, Jiguang Wan, Jianzong Wang (* corresponding authors, footnote p.1)
- **Affiliations (p.1)**: Huazhong University of Science and Technology (Tao, H. Lu, Zhang, K. Lu, Wan); Ping An Technology (Shenzhen) Co., Ltd. (Tao, H. Lu, Qu, Zhang, Wang)
- **Venue / status**: none printed. No conference header, footer or footnote on any page. The layout is the ACL two-column style with a numbered Limitations section (p.9). [FROM MEMORY] published at ACL 2025; not verifiable from this PDF.
- **arXiv stamp (p.1 margin)**: arXiv:2506.07533v1 [cs.CV], 9 Jun 2025
- **Code**: no code or project link is printed anywhere in the 11 pages.
- **Funding (p.9)**: Key R&D Program of Guangdong Province 2021B0101400003; National Key R&D Program of China 2023YFB4502701; NSFC 62172175; China Postdoctoral Science Foundation 2024M751011; Postdoctor Project of Hubei Province 2024HBBHCXA027.

## Read coverage

- 11 pages, all read. Main text pp.1-9: Sections 1-5, Section 6 Limitations, Section 7 Acknowledgements. References pp.9-11, read through to identify the cited baselines. There is no appendix in this version.
- Read both ways: the page-marked text `ptq/inbox/text/MoQAE.txt`, and all four rendered chunks under `ptq/inbox/text/2506.07533/` (p001-003, p004-006, p007-009, p010-011). All five equations, five tables and seven figures were seen as typeset. The text layer scatters Eqs. 2-4 over many lines and drops the last two legend entries of Figures 5 and 6 (MoQAE-λ0.5 and MoQAE-λ0.1); both were recovered from the rendered pages.
- Not recoverable: plotted values. Figure 1 (memory lines), Figure 3 (attention heat maps), Figures 5 and 6 (bars) and Figure 7 (two curves) print no data labels. I give axis ticks, legends and visual order only, and no number read off a plot.
- Tags: [FROM MEMORY] = not in the PDF. [mine] = my own derivation, arithmetic, inference or criticism. Statements about other papers come from the notes in `ptq/papers/`. For the CQ perplexity tables I also opened `ptq/inbox/text/CoupledQuantization.txt` (its pp.8-9) and compared cell by cell. No other PDF was re-read.
- Wording: apart from one caption sentence under Results, the paper's statements are paraphrased, with the page given.

## Core problem

Scope first: the paper quantizes only the KV cache. The LLM parameters are frozen (p.2, p.4), the reference model is the FP16 model (p.7), and no weight or other activation quantization is proposed. Its use for a weight-PTQ project is (a) a learned bit-allocation rule at token-chunk granularity, (b) a worked example of what a surrogate loss for a non-differentiable bit choice can and cannot learn, and (c) a cautionary case of baseline handling.

What fails without the method, as the paper tells it:

1. KV-cache memory grows linearly with context while weight memory is fixed. For Llama2-13B on an 80GB A100 the cache overtakes the weights as the context grows and reaches about 100GB at 128k tokens (p.1, Figure 1; the part above the device limit is the authors' estimate). Moving large caches between CPU and GPU adds latency (pp.1-2).
2. Uniform low-bit quantization saves the most memory but degrades accuracy sharply (p.2).
3. Mixed-precision methods keep important tokens at high precision but need a slow, complicated search for the bit-width configuration (p.2, p.3). No search time is measured or quoted for any method [mine].

Claimed fix (p.2), three parts:

1. Quantization-aware experts: each bit-width configuration is one expert of a mixture-of-experts router. Tokens go through the router chunk by chunk and each chunk gets one bit-width.
2. Router-only fine-tuning on a calibration subset, with a loss that weighs model accuracy against memory.
3. Routing freezing (RF): the first chunk is fixed to FP16. Routing sharing (RS): the blocks of a group reuse the strategy of the group's first block.

Headline claims: better than state-of-the-art KV-cache quantizers in both efficiency and effectiveness (abstract, p.1); WikiText2 perplexity 0.08 above FP16 on average at 4.13 average bits (Table 1, p.6; p.8); 0.79GB less memory and 0.44ms less decoding latency than prior state of the art on average (p.8).

Reader warning [mine]. Three things undercut the headline; details are under Results and Limitations. (i) Baseline rows (1)-(4) of Table 1 carry C4 perplexities under a WikiText2 caption. (ii) The memory and latency wins belong to λ=0.1, while the accuracy tables use λ=0.5. (iii) The only table that prints latencies next to FP16 (Table 5) has FP16 at 9.7 ms and MoQAE at 20.7 ms.

## Mathematics

Five numbered equations. No theorem, bound or convergence statement. The quantizer applied to the cache is never written down.

**Router (Eq. 1, p.4).** For one chunk $C\in\mathbb{R}^{N\times D}$:

$$\mathcal{P} = f\big(CW_1\cdot CW_2\big)\,W_3$$

$N$ is the chunk size in tokens, $D$ the embedding dimension inside one attention head, $M$ the number of experts, $f$ the activation (SiLU, p.7), $W_1,W_2\in\mathbb{R}^{D\times M}$ and, as printed, $W_3\in\mathbb{R}^{D\times M}$. The output $\mathcal{P}\in\mathbb{R}^{N\times M}$ is described as the probability of each expert for each token of the chunk. Sec. 4.1 (p.7) calls the router a 2-layer MLP whose hidden width equals the number of experts, with top-1 selection.

Problems with Eq. 1 as printed [mine]:

- The shapes do not compose. $CW_1$ and $CW_2$ are both $N\times M$, so the dot can only be an element-wise product and the result is $N\times M$. Multiplying that by a $D\times M$ matrix is undefined unless $D=M$. A hidden width of $M$ (p.7) implies $W_3\in\mathbb{R}^{M\times M}$.
- Three weight matrices and a product of two projections of the same input is the gated form of the Llama feed-forward block, $\big(\mathrm{SiLU}(CW_1)\odot CW_2\big)W_3$ [FROM MEMORY for the Llama block]. The printed formula puts $f$ around the whole product instead. Which one was implemented is unknown.
- No softmax appears, although $\mathcal{P}$ is called a probability and Eqs. 3-4 use its entries as probabilities.
- What $C$ holds is not said: keys, values, queries, or the block input split per head. Defining $D$ as the per-head dimension suggests per-head key or value vectors.

**Chunk strategy (Eq. 2, p.4).** Each token votes for its top-1 expert and the chunk takes the most frequent vote:

$$\mathcal{R} = \arg\max_{1\le k\le M}\left(\sum_{i=1}^{N}\mathbb{I}\Big(\arg\max_{1\le j\le M}p^i_j = k\Big)\right),\qquad \mathcal{R}\in\{1,\dots,M\}$$

$p^i_j$ is the probability of expert $j$ for token $i$ of the chunk (the paper's text says chunk $i$, but $i$ runs over the $N$ tokens). Tie-breaking is not specified. The router still computes an output row for every token, so chunking changes the decision unit and the batching, not the amount of router arithmetic [mine].

**Loss (Eqs. 3-5, p.5).** The paper says the language-model loss $L_{nll}$ cannot train the router directly, because nothing in it is connected to the router weights. It therefore multiplies $L_{nll}$ by the mean selected probability, with a per-expert penalty $1/B_j$, where $B_j$ is the bit-width of expert $j$; the stated reason is that lower bit-widths cost more accuracy:

$$L_{model} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\Big(\arg\max_{1\le k\le M}p^i_k = j\Big)\cdot\frac{p^i_j\cdot L_{nll}}{B_j}$$

The memory term is described as the same weighted sum with the penalty inverted, meant to make the router prefer low-bit experts. It is printed as

$$L_{mem} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\Big(\arg\max_{1\le k\le M}p^i_k = j\Big)\cdot\frac{16\,p^i_j}{B_j}$$

and the total is

$$L = \lambda L_{model} + (1-\lambda)L_{mem}$$

with λ a fixed hyperparameter (default 0.5, p.7).

**Filling in the steps the paper skips [mine].** Everything from here to the end of this section is my own derivation.

1. *Free index.* In Eqs. 3 and 4, $j$ is neither summed nor fixed. The reading that makes the indicator meaningful is a sum over $j$. Writing $j_i=\arg\max_k p^i_k$ for the expert that token $i$ selects:

$$L_{model}=\frac{L_{nll}}{N}\sum_{i=1}^{N}\frac{p^i_{j_i}}{B_{j_i}},\qquad L_{mem}=\frac{16}{N}\sum_{i=1}^{N}\frac{p^i_{j_i}}{B_{j_i}}$$

2. *As printed, the two terms are the same function up to a constant:*

$$L=\big[\lambda L_{nll}+16(1-\lambda)\big]\cdot\frac{1}{N}\sum_{i=1}^{N}\frac{p^i_{j_i}}{B_{j_i}}$$

λ then only rescales the loss. The winning probability is at least $1/M$, so each summand is at least $1/(M B_{j_i})$, smallest for the largest bit-width. The printed loss drives every token to FP16 for every λ. That contradicts the stated purpose of $L_{mem}$ (p.5) and Table 4, where λ=0.1 yields 3.45 average bits.

3. *Likely intended memory term.* The text justifies the penalty by saying that higher bit-widths use more memory (p.5). A penalty that grows with bit-width is $B_j/16$, not $16/B_j$:

$$L_{mem}^{\ast}=\frac{1}{N}\sum_{i=1}^{N}\frac{B_{j_i}\,p^i_{j_i}}{16}$$

This is my correction, not an equation of the paper. With it

$$L=\frac{1}{N}\sum_{i=1}^{N}p^i_{j_i}\,c_\lambda(B_{j_i}),\qquad c_\lambda(B)=\frac{\lambda L_{nll}}{B}+\frac{(1-\lambda)B}{16}$$

4. *What the gradient sees.* No straight-through, Gumbel-softmax or policy-gradient estimator is described, and the paper itself says $L_{nll}$ has no path to the router. Taken literally, $L_{nll}$ is a constant in the backward pass, and for router weights $\theta$

$$\nabla_\theta L=\frac{1}{N}\sum_{i=1}^{N}c_\lambda(B_{j_i})\,\nabla_\theta\,p^i_{j_i}$$

Every coefficient is positive: each step lowers the probability of whichever expert currently wins, faster when $c_\lambda$ is larger. The model's error enters only as the scalar $L_{nll}$, shared by all tokens it is averaged over. There is no per-chunk credit assignment, so the loss cannot tell the router which chunk's low precision caused the damage.

5. *Minimiser of the corrected loss.* Per token $p_{j}\,c_\lambda(B_j)\ge c_\lambda(B_j)/M$, so the infimum is reached by selecting $\arg\min_j c_\lambda(B_j)$ with a nearly flat distribution, for every token regardless of its content. For two bit-widths $a<b$,

$$c_\lambda(a)-c_\lambda(b)=(b-a)\left[\frac{\lambda L_{nll}}{ab}-\frac{1-\lambda}{16}\right]\quad\Longrightarrow\quad c_\lambda(a)<c_\lambda(b)\iff L_{nll}<\frac{1-\lambda}{\lambda}\cdot\frac{ab}{16}$$

and for continuous $B$ the optimum is $B^\star=4\sqrt{\lambda L_{nll}/(1-\lambda)}$. For an expert set {2, 4, 16} (assumed, see Algorithm) the rule is INT2 below $\frac{1-\lambda}{2\lambda}$, FP16 above $\frac{4(1-\lambda)}{\lambda}$, INT4 in between:

| λ | INT2 / INT4 boundary on $L_{nll}$ | INT4 / FP16 boundary on $L_{nll}$ |
|---|---|---|
| 0.1 | 4.50 | 36.0 |
| 0.3 | 1.17 | 9.33 |
| 0.5 | 0.50 | 4.00 |
| 0.7 | 0.21 | 1.71 |
| 0.9 | 0.06 | 0.44 |

If $L_{nll}$ is the mean per-token loss in nats, the FP16 perplexities of Table 1 (4.57 to 5.68) correspond to 1.52 to 1.74. The rule then gives INT4 everywhere at λ=0.5 and puts λ=0.7 right on the INT4/FP16 boundary. That agrees with the plateau near 4 bits at λ=0.5 and the jump to 10.40 bits at λ=0.7 in Table 4. It also predicts about 2 bits at λ=0.1 and 16 bits at λ=0.9, where Table 4 reports 3.45 and 12.12. So either the trained routers are not at this minimiser or the implemented loss differs from my reading. What survives either way: under the loss as described a content-blind allocation is optimal, and the paper shows no evidence that the learned allocation depends on content.

Assumptions behind item 5: my correction of Eq. 4; three experts at 2, 4 and 16 bits; $L_{nll}$ in nats and constant in the backward pass; training run to the minimiser. Table 4 is measured on a LongBench F1 task whose loss scale is not reported, so the comparison is suggestive only.

6. *Average bits of a trivial policy.* With chunk size $N$, the first chunk at FP16 and every other token at $b$ bits, a sequence of $T$ tokens ($T$ a multiple of $N$) averages $b+(16-b)N/T$ bits. For $N=32$, $b=4$: 4.19 bits at $T=2048$, 4.09 at 4096, 4.05 at 8192. The paper reports 4.13 for λ=0.5 over models whose contexts are 2048, 4096 and 8192 (Table 1) and 4.2 in Table 4. The reported averages are what first-chunk-FP16 plus INT4-everywhere gives. How the average-bits figure is computed (per model, per dataset, with or without scales and zero-points) is not stated.

7. *Sanity check of the motivating number.* Llama-2-13B has 40 layers and hidden size 5120 [FROM MEMORY], so an FP16 cache costs $2\times40\times5120\times2$ = 819,200 bytes per token, about 105 GB at 128,000 tokens and batch size 1. That agrees with the 100GB statement on p.1.

## Algorithm

The paper has no algorithm box. Reconstructed from Secs. 3.1-3.4 (pp.3-6), Sec. 4.1 (p.7) and Sec. 6 (p.9):

```
settings (p.7): chunk size N = 32, lambda = 0.5, routing-sharing group size g = 3
                router = 2-layer MLP, hidden width M, SiLU, top-1; about 1.6KB of parameters
experts (p.4):  bit-width configurations; examples given are FP16, INT4, INT2; M is not stated

router fine-tuning (Sec. 3.3, pp.4-5; Sec. 4.1, p.7)
  freeze every LLM parameter; only router weights are trainable
  data: 5% of the full training set (which dataset is not stated)
  optimizer: AdamW, lr 3e-4, batch size 8                                # steps/epochs not stated
  for each batch:
      split the input into chunks of N tokens
      chunk 1                     -> FP16, never enters a router         # routing freezing (p.5)
      tail shorter than N tokens  -> FP16                                # residual (p.4)
      for each block l:
          if l is the first block of its group of g blocks:              # routing sharing (p.6, Fig. 4)
              for each remaining chunk C (N x D):
                  P    = router_l(C)                                     # Eq. 1
                  vote = top-1 expert of each of the N tokens
                  R[C] = most frequent vote                              # Eq. 2
          else:
              R = strategy of the group's first block; this block has no router
          quantize each chunk at bit-width B[R[C]], then run attention and FFN   # Sec. 3.1, Fig. 2
      L_nll = language-model loss of this forward pass
      L     = lambda * L_model + (1 - lambda) * L_mem                    # Eqs. 3-5
      update router weights                                              # gradient path: see Mathematics

inference
  same routing with hard top-1 decisions
  cached keys are dequantized to FP16 before the product with the FP16 query (Sec. 6, p.9)
```

Not specified anywhere:

- The quantizer: uniform or not, symmetric or asymmetric, how scale and zero-point are grouped (per token, per channel, per head), whether keys are quantized before or after RoPE.
- Whether keys and values share one router decision, and whether one router serves all heads of a block.
- Whether the block's own attention during prefill uses the quantized or the exact K/V. Figure 2 (p.4) draws Quantize before Block Calculation, which suggests the quantized tensors are used.
- When the router runs during decoding. New tokens that do not yet fill a chunk fall under the FP16 residual rule of p.4, so a decision would be needed once per 32 generated tokens [mine].
- How the loss is aggregated over chunks, routed blocks and the batch.

Cost, as far as reported:

- Router parameters: about 1.6KB (p.7). [mine] With $D=128$ (the head dimension of all six models [FROM MEMORY]) and FP16 storage, $2DM+M^2$ parameters occupy 1,554 bytes at $M=3$, 1,032 at $M=2$ and 2,080 at $M=4$. The printed figure fits $M=3$, the three experts drawn in Figure 2. With g=3 a 32-block model carries 11 routers, about 17KB in total, which is negligible.
- Router arithmetic [mine]: $2DM+M^2$ multiply-adds per token per routed block, 777 at $D=128$, $M=3$.
- Calibration cost: the data fraction (5%) and optimizer settings are given (p.7). Training time appears only as a curve in Figure 7 (p.8), on an axis in seconds whose top tick is 600. No value is printed.
- Inference cost: Tables 3 and 5 print decoding latencies (see Ablations). There is no breakdown into router, quantize and dequantize time.
- Memory: totals in Figure 5 (no values printed) and Table 4.

## Experimental setup

- **Models (p.6)**: Llama-7B, Llama-13B, Llama2-7B, Llama2-13B, Llama3-8B, Mistral-7B. Checkpoint variants (base or chat, Mistral version) are not stated. Table 1 has five model columns and no Llama3-8B. Table 2, Figures 5-7 and Tables 3-5 do not name their model.
- **Maximum context (pp.6-7)**: 2048 for Llama, 4096 for Llama-2 and Llama-3, 8192 for Mistral.
- **Tensors quantized**: the KV cache only (abstract p.1, p.2). Weights are frozen; their precision is given only through the FP16 baseline (p.7). Queries stay FP16 and keys are dequantized to FP16 for the attention product (p.9). Nothing is said about values at attention time.
- **Bit widths**: experts are bit-width configurations, with FP16, INT4 and INT2 named as examples (p.4, Figure 2 legend). The full list and $M$ are not stated. Reported average bits: 4.13 (λ=0.5) and 3.50 (λ=0.3) in Table 1; 3.45 to 12.12 in Table 4.
- **Granularity of the bit choice**: one bit-width per chunk of 32 tokens, decided in the first block of each group of 3 blocks and reused by the other two (p.7, Figure 4). The first chunk and the tail shorter than one chunk stay FP16 (pp.4-5). Granularity of scales and zero-points: not stated.
- **Calibration data**: fine-tuning uses a subset of the original dataset (p.4), sized at 5% of the full training set (p.7). Which dataset, how many sequences or tokens, the sequence length, and whether routers are trained once per model or once per benchmark are not stated.
- **Optimizer (p.7)**: AdamW, learning rate 3e-4, batch size 8. Steps, epochs, schedule and seeds are not stated.
- **Accuracy benchmarks (p.6)**: WikiText2 perplexity (split not stated). LongBench, eight subsets: Qasper (single-document QA), QMSum and MultiNews (summarization), TREC, TriviaQA and SAMSum (few-shot), LCC and RepoBench-P (code completion). Metrics: F1 for Qasper and TriviaQA, ROUGE for QMSum and MultiNews, similarity for LCC and RepoBench-P, classification score for TREC. No metric is named for SAMSum.
- **Efficiency benchmarks (p.8)**: total memory and decoding latency at context lengths 1024, 2048, 3072, 4096 with batch size 8 (Figures 5-6). Model not named.
- **Baselines (p.7)**, nine, with the paper's own descriptions paraphrased: (1) INT, uniform integer; (2) NF, NormalFloat; (3) KVQuant, outlier values kept at high bit-width, with the 1% suffix described as 1% of tokens kept in FP16; (4) CQ, several key/value channels coupled, CQ-[x]c[y]b meaning x channels per group and y bits per group code; (5) Atom, asymmetric uniform at attention-head granularity; (6) QoQ, scales queries and keys against key outliers; (7) AWQ, described as uniform 4-bit quantization of the KV cache; (8) MiKV, mixed precision from per-token attention-score sums; (9) KIVI, per-channel keys and per-token values, described as assigning per-token bit-width by saliency. The paper classes (3) and (8) as mixed precision and the rest as uniform. The suffix `gs` is the group size; names without it use no grouping.
- **Which baselines appear where [mine]**: Table 1 has (1)-(8) and no KIVI. Table 2 has KIVI-2b, CQ-4c8b and MiKV. Figures 5-6 have KVQuant-4b-1%, Atom-4b-gs128, KIVI-4b and MiKV. Only MiKV is in all three. KIVI is used at 2 bits for accuracy and at 4 bits for efficiency.
- **Sources of baseline numbers**: the Table 1 caption says most of the data is cited from CQ (p.6); which rows are cited and which were run by the authors is not marked. Table 2 and Figures 5-6 give no source.
- **Hardware (p.7)**: one NVIDIA H20-NVLink GPU with 96 GB, a 25-core AMD EPYC 7T83, 100GB RAM. The motivating Figure 1 refers to an A100 with 80GB (p.1).

## Results

### Table 1 (p.6): perplexity, captioned as WikiText2, lower is better

The caption defines AvB as average bit-width and states: "Most of the data is cited from CQ" (MoQAE, Table 1 caption, p.6).

| Bit range | Method | AvB | LLama-7B | LLama-13B | LLama2-7B | LLama2-13B | Mistral-7B |
|---|---|---|---|---|---|---|---|
| 16 | FP16 | 16 | 5.68 | 5.09 | 5.11 | 4.57 | 5.07 |
| 4 to 16 | INT4 (1) | 4.00 | 7.40 | 6.82 | 7.31 | 6.59 | 5.91 |
| | INT4-gs128 (1) | 4.16 | 7.16 | 6.67 | 6.87 | 6.20 | 5.76 |
| | NF4 (2) | 4.00 | 7.27 | 6.74 | 7.09 | 6.45 | 5.85 |
| | NF4-gs128 (2) | 4.16 | 7.16 | 6.66 | 6.86 | 6.20 | 5.77 |
| | KVQuant-4b (3) | 4.00 | 7.13 | 6.65 | 6.70 | 6.11 | 5.75 |
| | KVQuant-4b-1% (3) | 4.32 | 7.09 | 6.62 | 6.65 | 6.06 | 5.72 |
| | CQ-2c8b (4) | 4.00 | 7.11 | 6.64 | 6.67 | 6.09 | 5.74 |
| | Atom-4b-gs128 (5) | 4.00 | 6.16 | 5.46 | 5.98 | 5.26 | 5.67 |
| | QoQ-4b (6) | 4.00 | 5.93 | 5.28 | 5.88 | 5.32 | 5.62 |
| | QoQ-4b-gs128 (6) | 4.00 | 5.89 | 5.25 | 5.89 | 5.24 | 5.66 |
| | AWQ (7) | 4.00 | 6.33 | 5.59 | 6.51 | 5.43 | 6.24 |
| | AWQ-gs128 (7) | 4.00 | 5.93 | 5.36 | 5.92 | 5.27 | 5.66 |
| | MiKV (8) | 5.50 | 6.25 | 5.58 | 5.89 | 5.33 | 5.78 |
| | MoQAE-λ0.5 | 4.13 | **5.76** | **5.15** | **5.22** | **4.65** | **5.14** |
| 2 to 4 | INT2 (1) | 2.00 | 10892 | 100870 | 4708 | 4220 | 477 |
| | INT2-gs128 (1) | 2.14 | 43.49 | 56.25 | 113.49 | 97.04 | 50.73 |
| | NF2 (2) | 2.00 | 2850.1 | 4680.3 | 13081.2 | 4175.6 | 1102.3 |
| | NF2-gs128 (2) | 2.14 | 248.32 | 118.18 | 420.05 | 499.82 | 191.73 |
| | KVQuant-2b (3) | 2.00 | 10.28 | 9.05 | 15.16 | 43.77 | 8.40 |
| | KVQuant-2b-1% (3) | 2.32 | 7.38 | 6.83 | 7.06 | 6.38 | 6.08 |
| | CQ-4c8b (4) | 2.00 | 7.52 | 6.96 | 7.23 | 6.52 | 6.17 |
| | Atom-2b-gs128 (5) | 2.00 | 37.37 | 41.77 | - | - | - |
| | MoQAE-λ0.3 | 3.50 | 8.17 | **6.44** | **6.26** | 7.03 | **6.03** |

Bold as in the paper, which also shades the two MoQAE rows. Only MoQAE cells are bolded; in the 2 to 4 block the two MoQAE-λ0.3 cells that are not best (8.17, 7.03) are left plain and the better baseline cells (KVQuant-2b-1% 7.38 and 6.38) are not bolded either.

Text claims (p.8) against the printed table:

- MoQAE-λ0.5 has the lowest perplexity of the 4 to 16 bit block at a similar average bit-width. True of the printed numbers.
- MoQAE-λ0.5 is 0.08 above FP16 on average. Checks: the five gaps are 0.08, 0.06, 0.11, 0.08, 0.07, mean 0.08 [mine].
- MoQAE-λ0.3 beats the 2 to 4 bit methods on most models. In the printed table it wins three of five columns, at 3.50 bits against baselines at 2.00 to 2.32 bits, and loses LLama-7B and LLama2-13B to KVQuant-2b-1% and CQ-4c8b.

Observations on the printed numbers [mine]:

- Going from 4.13 to 3.50 average bits raises LLama-7B perplexity from 5.76 to 8.17 and LLama2-13B from 4.65 to 7.03. A 0.63-bit cut costs 2.4 perplexity points on two of five models.
- MoQAE-λ0.3 is worse on LLama2-13B (7.03) than on LLama2-7B (6.26), although the FP16 order is the reverse (4.57 against 5.11).
- The three gs128 rows of Atom, QoQ and AWQ are listed at 4.00 bits, while INT4-gs128 and NF4-gs128 are listed at 4.16. Group overhead is counted for some rows and not for others.

### Provenance check of Table 1 [mine]

Compared against CQ (arXiv 2405.03917v1) Table 1 (WikiText-2, its p.8) and Table 2 (C4, its p.9) in `ptq/inbox/text/CoupledQuantization.txt`, and against the KVQuant, Atom and QServe notes of this project.

| MoQAE Table 1 cells | The same numbers appear in | Setting there |
|---|---|---|
| All 70 cells of INT4, INT4-gs128, NF4, NF4-gs128, KVQuant-4b, KVQuant-4b-1%, CQ-2c8b, INT2, INT2-gs128, NF2, NF2-gs128, KVQuant-2b, KVQuant-2b-1%, CQ-4c8b | CQ Table 2, identical digit for digit | **C4** perplexity, KV cache only |
| FP16 row | CQ Table 1 FP16 row in three cells (5.68, 5.09, 4.57); 5.11 against 5.12; Mistral 5.07 against 4.76. No cell matches the C4 FP16 row (7.08, 6.61, 6.63, 6.05, 5.71) | WikiText-2 |
| Atom-2b-gs128 (37.37, 41.77) | CQ Table 1 INT2-gs128; KVQuant's WikiText-2 row ATOM-2bit (KVQuant note, bits 2.14) | WikiText-2, KV cache only |
| Atom-4b-gs128, LLama-7B and 13B (6.16, 5.46) | Atom Table 2, W4A4 (Atom-verified note); QServe Table 2, W4A4 g128 Atom (QServe note) | 4-bit weights and activations plus INT4 KV cache |
| AWQ, LLama-7B and 13B (6.33, 5.59) | QServe Table 2, W4A8KV4 AWQ (QServe note) | 4-bit weights, 8-bit activations, 4-bit KV, context 2048 |
| AWQ-gs128, LLama-7B and 13B (5.93, 5.36) | QServe Table 2, W4A8KV4 g128 AWQ | same |
| QoQ-4b (5.93, 5.28) and QoQ-4b-gs128 (5.89, 5.25), LLama-7B and 13B | within 0.01 to 0.02 of QServe Table 2 W4A8KV4 QoQ (5.92, 5.27; g128 5.88, 5.23, arXiv v3 as read by this project) | same |
| LLama2 and Mistral cells of Atom, QoQ and AWQ; all MiKV cells | no match found in this project's notes | unknown |

Consequences:

1. Rows (1)-(4) are C4 perplexities placed under a WikiText2 caption, next to an FP16 row and MoQAE rows on the WikiText-2 scale. The same quantizer even appears twice on two datasets in the 2 to 4 block: INT2-gs128 (43.49, 56.25, the C4 values) and Atom-2b-gs128 (37.37, 41.77, the WikiText-2 values of uniform int2 with group size 128, which KVQuant labels ATOM).
2. With CQ's WikiText-2 table in place of the copied C4 values, the comparison reverses. Cells are perplexity and, in parentheses, the gap to the FP16 row of the same paper:

| Method, source | Bits | LLaMA-7B | LLaMA-13B | LLaMA-2-7B | LLaMA-2-13B | Mistral-7B |
|---|---|---|---|---|---|---|
| FP16, CQ Table 1 | 16 | 5.68 | 5.09 | 5.12 | 4.57 | 4.76 |
| KVQuant-4b-1%, CQ Table 1 | 4.32-4.35 | 5.70 (+0.02) | 5.11 (+0.02) | 5.14 (+0.02) | 4.59 (+0.02) | 4.78 (+0.02) |
| CQ-2c8b, CQ Table 1 | 4.00 | 5.70 (+0.02) | 5.11 (+0.02) | 5.14 (+0.02) | 4.59 (+0.02) | 4.79 (+0.03) |
| KVQuant-4b, CQ Table 1 | 4.00-4.02 | 5.73 (+0.05) | 5.15 (+0.06) | 5.18 (+0.06) | 4.63 (+0.06) | 4.81 (+0.05) |
| INT4-gs128, CQ Table 1 | 4.16 | 5.77 (+0.09) | 5.16 (+0.07) | 5.32 (+0.20) | 4.71 (+0.14) | 4.82 (+0.06) |
| INT4, CQ Table 1 | 4.00-4.01 | 5.98 (+0.30) | 5.32 (+0.23) | 5.66 (+0.54) | 5.01 (+0.44) | 4.97 (+0.21) |
| CQ-4c8b, CQ Table 1 | 2.00 | 5.97 (+0.29) | 5.32 (+0.23) | 5.42 (+0.30) | 4.81 (+0.24) | 5.11 (+0.35) |
| KVQuant-2b-1%, CQ Table 1 | 2.32-2.35 | 6.06 (+0.38) | 5.40 (+0.31) | 5.50 (+0.38) | 4.92 (+0.35) | 5.16 (+0.40) |
| FP16, MoQAE Table 1 | 16 | 5.68 | 5.09 | 5.11 | 4.57 | 5.07 |
| MoQAE-λ0.5, MoQAE Table 1 | 4.13 | 5.76 (+0.08) | 5.15 (+0.06) | 5.22 (+0.11) | 4.65 (+0.08) | 5.14 (+0.07) |
| MoQAE-λ0.3, MoQAE Table 1 | 3.50 | 8.17 (+2.49) | 6.44 (+1.35) | 6.26 (+1.15) | 7.03 (+2.46) | 6.03 (+0.96) |

   By gap to FP16, MoQAE-λ0.5 at 4.13 bits sits between KVQuant-4b (worse on four models, tied on one) and INT4-gs128 (better on four, worse on one), and is behind KVQuant-4b-1% and CQ-2c8b on all five. MoQAE-λ0.3 at 3.50 bits is behind CQ-4c8b at 2.00 bits and KVQuant-2b-1% at 2.32 to 2.35 bits on all five. This is a cross-paper comparison: the baseline numbers are CQ's (copied there from KVQuant), the Mistral FP16 values differ (4.76 against 5.07), and nothing guarantees identical evaluation code. It still shows that neither Table 1 claim on p.8 follows once the baselines are on the stated dataset.
3. The Atom, QoQ and AWQ rows, where a source can be identified, come from settings that also quantize weights and activations. Their gap to FP16 is not a KV-cache error. Atom's own ablation attributes 0.12 perplexity to the INT4 KV cache on Llama-7B (6.04 to 6.16, Atom Table 3, Atom-verified note), a quarter of the 0.48 gap that MoQAE's table charges to it.
4. I cannot tell from the PDF whether this is a transcription slip confined to the table. The claims on p.8 are worded against the printed numbers.

### Table 2 (p.7): LongBench, higher is better; model not named

| Method | Qasper | QMSum | MultiNews | TREC | TriviaQA | SAMSum | LCC | RepoBench-P |
|---|---|---|---|---|---|---|---|---|
| FP16 | 9.52 | 21.28 | 3.51 | **66.00** | 87.72 | 41.69 | 66.66 | 59.82 |
| KIVI-2b | 9.26 | 20.53 | 0.97 | **66.00** | 87.42 | **42.61** | 66.22 | 59.67 |
| CQ-4c8b | 9.58 | 20.87 | 1.93 | **66.00** | 87.72 | 41.13 | **66.57** | 59.75 |
| MiKV | 9.14 | 20.63 | 0.85 | 65.88 | 87.21 | 41.44 | 66.18 | 59.55 |
| MoQAE | **9.79** | **21.23** | **3.47** | **66.00** | **87.89** | 41.37 | 66.53 | **59.94** |

Bold as in the paper, which also shades the MoQAE row; FP16 is left out of the best-of marking except on TREC (it is higher than every quantized row on QMSum, MultiNews and LCC). The table tags KIVI-2b with (8), the number the baseline list gives to MiKV; KIVI is (9) there.

Text claim (p.8): MoQAE is best on most datasets and slightly behind on SAMSum and LCC. True of the printed numbers among quantized rows: best or tied on six of eight.

Observations [mine]:

- Row averages over the eight tasks: FP16 44.53, KIVI-2b 44.09, CQ-4c8b 44.19, MiKV 43.86, MoQAE 44.53. Most of MoQAE's margin is MultiNews (3.47 against 0.85 to 1.93). Without MultiNews the seven-task averages are FP16 50.38, KIVI-2b 50.24, CQ-4c8b 50.23, MiKV 50.00, MoQAE 50.39.
- The model is probably Llama-2-7B. The FP16 row averages 44.525 and has MultiNews 3.51; KIVI reports 44.52 and 3.51 for Llama2-7B at 16 bits (KIVI note, KIVI Table 4). The KIVI-2b row averages 44.085; KIVI reports 44.08 for KIVI-2 with residual length 32 (KIVI note, KIVI Table 7).
- Bit budgets are not matched. MoQAE here is the default λ=0.5, about 4.13 to 4.2 average bits (Tables 1, 4). KIVI-2b and CQ-4c8b are 2-bit methods; MiKV is listed at 5.50 bits in Table 1. No 4-bit baseline is in the table. KIVI's own paper gives 44.59 for KIVI-4 on Llama2-7B (KIVI note, Table 4), above MoQAE's 44.53; that is a cross-paper comparison.
- MoQAE exceeds FP16 on Qasper (+0.27), TriviaQA (+0.17) and RepoBench-P (+0.12) and trails it on SAMSum (-0.32) and LCC (-0.13). With no seeds or variance, differences of this size cannot be told from noise.
- Where the CQ-4c8b and MiKV LongBench numbers come from is not stated. The CQ version in this project (arXiv v1) has no LongBench table (CoupledQuantization note).

### Memory and latency (Figures 5 and 6, pp.7-8; text p.8)

Setting: context lengths 1024, 2048, 3072, 4096, batch size 8; methods FP16, KVQuant-4b-1%, Atom-4b-gs128, KIVI-4b, MiKV, MoQAE-λ0.5, MoQAE-λ0.1. No bar value is printed. Figure 5's memory axis has ticks from 10 to 50 GB; Figure 6's latency axis has ticks from 40 to 100 ms.

Text claims (p.8): MoQAE-λ0.1 has the lowest memory and decoding latency at every context length; against prior state of the art it saves 0.79GB and 0.44ms on average; MoQAE-λ0.5 is less efficient than λ0.1 but still saves 2.99GB against FP16 on average and beats most baselines on latency.

Visual read, order only [mine]:

- Figure 5: at 1024, 2048 and 3072 the bars order FP16 > MiKV > MoQAE-λ0.5 > the three 4-bit baselines > MoQAE-λ0.1. The three 4-bit baselines are close together, in the order KVQuant-4b-1%, Atom-4b-gs128, KIVI-4b as far as can be seen. At 4096 MiKV is above FP16. MoQAE-λ0.5 is above all three 4-bit baselines at every length, the gap widens with context, and at 3072 and 4096 its bar is close to the FP16 bar.
- Figure 6: FP16 and MiKV rise steeply with context. The other five, both MoQAE settings included, are nearly flat and hard to tell apart. At 1024 FP16 is level with the quantized methods.

So the configuration behind the accuracy tables (λ=0.5) uses more memory than every 4-bit baseline shown, and the configuration behind the efficiency claim (λ=0.1) has no perplexity result and an F1 of 87.32 in Table 4, below FP16 (87.72), CQ-4c8b (87.72) and KIVI-2b (87.42) and above MiKV (87.21) on the matching TriviaQA column of Table 2 [mine].

## Ablations and sensitivity

All three ablations report an F1 score without naming the dataset or model. The FP16 and default-MoQAE values (87.72, 87.89) equal the TriviaQA column of Table 2, so the task is presumably TriviaQA [mine].

**Chunk size (Figure 7 and Table 3, p.8).**

| Chunk size | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Decoding latency (ms) | 24.85 | 24.26 | 23.86 | 23.59 | 23.01 |

Figure 7 plots F1 and training time against chunk size; no values printed. The F1 axis has ticks from 87.65 to 87.95, the training-time axis runs to 600 s. Visual order: training time falls monotonically, steeply at small chunk sizes; F1 falls from the smallest chunk size to a minimum at the second-largest plotted size and rises again at the largest (Table 3 lists the sizes 8 to 128). The authors' explanation (pp.8-9): in larger chunks important tokens are diluted and the chunk may be sent to INT2; at the largest size the FP16 first chunk covers more tokens. [mine] The whole F1 axis spans 0.30 points and there are no seeds, so the non-monotone shape may be noise. Latency moves by 1.84 ms (7.4%) over a 16-fold change in chunk size.

**λ (Table 4, p.9).**

| λ | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| F1 score | 87.32 | 87.64 | 87.89 | 87.91 | 87.92 |
| Average bits | 3.45 | 3.65 | 4.2 | 10.40 | 12.12 |
| Memory usage (GB) | 14.01 | 14.04 | 15.95 | 15.33 | 15.88 |

The text (p.9) says accuracy rises with λ and saturates above 0.5, while average bits and memory fall. [mine] The table shows average bits rising with λ, from 3.45 to 12.12. Memory is not monotone: the largest value is at λ=0.5 (15.95 GB at 4.2 bits), above λ=0.7 (15.33 GB at 10.40 bits) and λ=0.9 (15.88 GB at 12.12 bits). Nearly tripling the average bits, from 4.2 to 12.12, changes memory by -0.07 GB, while going from 3.65 to 4.2 bits adds 1.91 GB. Memory does not track the reported average bits, so one of the two columns does not measure what its label says, or the measurement is dominated by something other than the cache. Average bits for the same λ also differ from Table 1 (3.65 against 3.50 at λ=0.3; 4.2 against 4.13 at λ=0.5), which may be a model or dataset difference. F1 gains 0.03 from λ=0.5 to λ=0.9 for 7.9 more bits.

**RF and RS (Table 5, p.9).** `gs` is the RS group size; the default is 3.

| Method | F1 score | Decoding latency (ms) |
|---|---|---|
| FP16 | 87.72 | 9.7 |
| MoQAE w/o RF | 87.88 | 20.6 |
| MoQAE w/o RS | 87.92 | 31.7 |
| MoQAE (gs=2) | 87.92 | 25.7 |
| MoQAE (gs=4) | 87.81 | 16.1 |
| MoQAE | 87.89 | 20.7 |

The text (p.9): removing RF slightly lowers both accuracy and latency; removing RS raises latency and slightly raises accuracy; larger groups cut latency and slightly cut accuracy. All consistent with the table.

Observations [mine]:

- Every MoQAE row is slower than FP16: 2.1 times at the default, 3.3 times without RS, 1.7 times at gs=4. The paper does not comment. This conflicts with Figure 6, where FP16 is slower than MoQAE from 2048 tokens on, unless Table 5 was measured at a short context or batch size 1; the setting is not given.
- The default configuration reads 20.7 ms here and 23.86 ms in Table 3 (chunk size 32).
- Overhead over FP16 is 22.0, 16.0, 11.0 and 6.4 ms for group sizes 1, 2, 3, 4. If the model has 32 blocks (32, 16, 11, 8 routers) that is 0.7 to 1.0 ms per router per step, far more than a 777-parameter MLP needs, so the cost is elsewhere (quantize and dequantize path, control flow). No breakdown is given.
- RF is worth 0.01 F1 (87.89 against 87.88) and costs 0.1 ms. RS at the default costs 0.03 F1 against no sharing. The MoQAE rows differ by at most 0.11 F1 from each other and by at most 0.20 from FP16; there are no seeds.
- Earlier the paper promises that Sec. 4.3 will show the accuracy loss from sharing is small (p.6). The evidence is this one F1 column on one task.

## Limitations

### Stated by the authors (Sec. 6, p.9)

- The routers add parameters that occupy memory and computation that slows inference; chunked input and routing sharing reduce these overheads but do not remove them.
- Softmax needs high precision, so quantized keys are dequantized to FP16 before the product with the FP16 query, which adds delay.

### Mine

1. **Table 1 mixes datasets.** Fourteen baseline rows are CQ's C4 perplexities under a WikiText2 caption (see the provenance check). On CQ's WikiText-2 table MoQAE-λ0.5 is behind KVQuant-4b-1% and CQ-2c8b on all five models, and MoQAE-λ0.3 at 3.50 bits is behind 2-bit CQ on all five.
2. **Unmatched baselines.** The identifiable Atom, QoQ and AWQ cells are full-model settings (W4A4, W4A8KV4), not KV-only. AWQ is a weight quantizer and is described as a KV-cache quantizer (p.7).
3. **Unmatched bit budgets.** MoQAE-λ0.3 at 3.50 bits is compared with 2.00 to 2.32 bit baselines (Table 1). MoQAE at about 4.13 bits is compared with 2-bit KIVI and CQ on LongBench (Table 2), while the efficiency figures use 4-bit KIVI.
4. **Accuracy and efficiency come from different settings.** Accuracy uses λ=0.5; the lowest memory and latency are claimed for λ=0.1 (p.8), which has no perplexity and the lowest F1 of Table 4. No single configuration is shown to win on both.
5. **The only printed latency comparison with FP16 goes the wrong way.** Table 5: FP16 9.7 ms, MoQAE 20.7 ms. The 0.44 ms average advantage (p.8) rests on unprinted bars.
6. **Memory does not follow average bits** (Table 4), and the text describing Table 4 states the trend backwards.
7. **The loss as printed cannot do what the text says.** Eq. 4 penalises low bit-widths, the same direction as Eq. 3; Eqs. 3-4 have a free index; Eq. 1 does not type-check; no gradient estimator is described (see Mathematics).
8. **No evidence that the router uses token content.** There is no control with a fixed, positional or random allocation at equal average bits. The reported 4.13 bits is what first-chunk-FP16 plus INT4 elsewhere gives. No histogram of selected experts per chunk, layer or position is shown.
9. **No seeds, no variance, anywhere.** MultiNews aside, MoQAE's wins over the best quantized baseline in Table 2 are 0.17 to 0.36 points, and it trails by 1.24 on SAMSum. The MoQAE variants in Table 5 differ by at most 0.11 F1. MoQAE beats FP16 on three LongBench tasks.
10. **Calibration data and possible leakage.** The router is trained on a subset of the original dataset (p.4), 5% of the training set (p.7). The dataset, the split evaluated, and whether routers are retrained per benchmark are not stated. LongBench ships as test data only [FROM MEMORY], so for Table 2 and the ablations either the routers were trained on other data (then the description is incomplete) or on a slice of the evaluation data.
11. **Evaluation scope.** The motivation is 128k-token contexts (Figure 1); perplexity is measured at 2048 to 8192 tokens and efficiency at 1024 to 4096. LongBench is run on one unnamed model. Llama3-8B is listed as a benchmark model (p.6) and has no identifiable result. No retrieval, needle or reasoning task.
12. **Unreported overhead.** No training time in numbers, no latency breakdown, no account of scale and zero-point storage or of the FP16 first chunk and tail in the average bits.
13. **Method under-specified.** Quantizer, expert list, router input, treatment of keys against values, loss aggregation: all missing (see Algorithm).
14. **Routing-freezing evidence is thin.** Figure 3 (p.5) shows 15 positions in four layers of Llama2-7b. In the rendered panels for layers 5 and 10 the high-attention colour is confined to the first column, position 0 (visual read). That supports protecting the first token, not a 32-token chunk. The ablation gain is 0.01 F1.
15. **The search-time premise is not supported.** No search or calibration time is given for any baseline, and several of the KV baselines need none or little (see Relation).
16. **Prior work is misdescribed.** KVQuant's 1% is called 1% of tokens (p.7), against outlier values on p.3 of the same paper. KIVI is said to assign per-token bit-widths by saliency (p.7) and is classed as uniform in the same paragraph. AWQ is said to reorder weights (p.3) and to quantize the KV cache (p.7). SqueezeLLM is described as INT8 on the sparse part with the dense part in FP16 (p.3), the reverse of dense-and-sparse quantization as the KVQuant note describes it.
17. **Smaller inconsistencies.** Sec. 3.2 calls the experts attention-aware once (p.4). The abstract and conclusion present RF as an overhead reduction (p.1, p.9), while pp.2 and 5 motivate it by accuracy and Table 5 shows it adds 0.1 ms. Six models are announced, five appear in Table 1. Table 2 tags KIVI with MiKV's number. A phrase is duplicated at the end of Sec. 4.2 (p.8).

## Relation to other work in this project

- **CoupledQuantization (CQ).** The stated source of Table 1. CQ and KVQuant-4b-1% lose 0.02 to 0.03 perplexity at 4.00 to 4.35 bits on WikiText-2 (CQ Table 1); MoQAE loses 0.06 to 0.11 at 4.13 bits by its own table. CQ spends its effort on the quantizer (coupled channels, Fisher-weighted centroids) with one rate for all tokens; MoQAE spends it on allocation with an unspecified, presumably plain, quantizer. The two are complementary in principle: a router could choose among CQ codebooks of different rates.
- **KVQuant.** Per-channel pre-RoPE keys, non-uniform levels, 1% sparse outliers, and the first token kept in FP16. MoQAE's RF is a 32-token version of that last component, credited to StreamingLLM (p.5), not KVQuant. KVQuant's own ablation shows sink protection matters at 2 bits and not at 4 (nuq2 LLaMA-7B 8.47 to 7.23; nuq4 5.72 to 5.72; KVQuant note, Table 13), which fits MoQAE's 0.01 F1 gain at about 4 bits. KVQuant-3bit-1% at 3.32 to 3.35 bits reads 5.75 / 5.14 / 5.17 / 4.61 / 4.82 on the five models (KVQuant note, Table 1/18); MoQAE-λ0.3 at 3.50 bits reads 8.17 / 6.44 / 6.26 / 7.03 / 6.03. That is the closest matched-bit comparison available here, and it is not close.
- **KIVI.** Tuning-free, no calibration, fixed bit-width with an FP16 window of recent tokens (KIVI note). MoQAE's Table 2 reuses KIVI's Llama2-7B setting by all appearances, and compares against KIVI-2 only. MoQAE's residual is the tail shorter than one chunk, not a sliding window, so recent tokens are quantized as soon as their chunk fills.
- **Atom, QServe (QoQ), AWQ.** MoQAE treats their headline perplexities as KV-cache results. In this project's notes Atom's KV step costs 0.12 perplexity (Atom Table 3) and QServe's 4-bit KV step costs 0.14 on Llama-2-7B before SmoothAttention recovers 0.05 (QServe note, Fig. 16; the step-to-value mapping is inferred in that note). Plain per-head INT4 on the cache is therefore already within about 0.1 to 0.15 of FP16, the same range as MoQAE-λ0.5. AWQ has no KV component at all (AWQ note).
- **KVTuner.** The opposite design choice. KVTuner fixes one key bit-width and one value bit-width per layer offline, argues that token-level online decisions add control flow and do not fit FlashAttention or vLLM, and finds keys usually need more bits than values (KVTuner note, p.2 and p.6 of that paper). MoQAE decides per token chunk online, shares one decision across three blocks, and does not separate keys from values. Its routing sharing assumes neighbouring layers want the same allocation, which is the assumption KVTuner's layer-wise sensitivity results argue against.
- **ZipCache, SKVQ.** The closest token-level competitors, both from 2024 and neither cited. ZipCache gives salient tokens 4 bits and the rest 2, using a normalized attention score estimated from probe tokens, and shows that accumulated attention (as in MiKV and H2O) is biased toward early tokens (ZipCacheKV note). SKVQ keeps a sliding window of recent tokens and a few initial tokens exact and clips per group (SKVQ note). Both need no trained router.
- **KVSink, IntactKV, PrefixQuant.** All three concern the few special tokens at the start. KVSink (later than this paper) argues that preserving the first N tokens is a heuristic that misses sinks at other positions, for example tokens 0 and 14 in LLaMA2-7B on one prompt (KVSink note). IntactKV keeps the KV of [BOS] or the system prompt lossless for weight-quantized models (IntactKV note). PrefixQuant reports two outlier tokens carrying 94.7% of the activation error in Llama-2-7B (PrefixQuant note). RF with a 32-token chunk covers these cases by brute force; none of them suggests that 32 tokens are needed.
- **AMQ.** A weight-side reference point for the search-cost argument: its bit-allocation search takes hours (AMQ note). On the KV side the cost MoQAE objects to is small or absent in the baselines it uses: KIVI has no calibration, KVQuant's per-layer calibration takes 1.9 to 4.5 minutes for LLaMA-65B and at most 6 hours if run sequentially (KVQuant note, Table 16), CQ's centroid learning takes 4 to 94 minutes (CoupledQuantization note, Table 5).
- **MoEQuant.** Name overlap only. MoEQuant quantizes the weights of mixture-of-experts LLMs; MoQAE uses a mixture-of-experts router to pick bit-widths for a dense LLM's cache.
- **Not in this project**: MiKV, the one mixed-precision baseline present in every MoQAE comparison, and Cocktail (Tao et al., 2025b), a chunk-adaptive mixed-precision KV method by an overlapping author group that the paper cites on p.3 and never describes or compares against.

What the paper adds [mine]: the idea of learning a per-chunk bit choice with a router of under a thousand parameters and a single trade-off knob, plus an ablation showing that sharing the choice across three blocks changes F1 by 0.03 on one task (Table 5). What it contradicts [mine]: it claims to beat KVQuant and CQ at about 4 bits and at 2 to 4 bits (p.8), against those papers' own WikiText-2 results; the claim rests on the mislabelled rows of Table 1 and does not survive the cross-check above.

## Open questions and research hooks

1. **Redo Table 1 on one dataset.** Run MoQAE and KV-only baselines (uniform int4 with group size 128, KVQuant, CQ, KIVI) on WikiText-2 at matched average bits and matched context. Prediction from the cross-check: at about 4.1 bits MoQAE lands between KVQuant-4b and int4-gs128; at 3.5 bits it is far behind 3-bit KVQuant.
2. **Is the router content-dependent?** Replace the trained router by (a) first chunk FP16 and INT4 elsewhere, (b) a random allocation with the same expert histogram, (c) a position-only rule. If perplexity and F1 stay within seed noise, the router has learned a constant. Log the expert histogram per layer group and position, and the fraction of chunks whose choice changes across inputs.
3. **Test the threshold rule.** Under the corrected loss the optimum depends only on λ and $L_{nll}$. Sweep λ finely between 0.5 and 0.7, record average bits and the loss value, and check whether the transition sits where $L_{nll}=4(1-\lambda)/\lambda$.
4. **Give the router a real gradient.** Train the same router with a relaxation that passes the loss through the bit choice: a probability-weighted mix of the dequantized tensors of all experts, Gumbel-softmax with straight-through, or a policy gradient with a baseline. Compare allocations and accuracy at equal bits with the paper's surrogate.
5. **Training-free allocation at the same granularity.** Use a per-chunk first-order sensitivity (gradient-squared times quantization error, as in KVQuant's and CQ's Fisher weighting) or ZipCache's normalized attention as the chunk score, with a bit budget solved greedily. This isolates what learning buys over a saliency rule.
6. **Token axis against layer axis.** At equal average bits compare per-chunk routing, KVTuner-style per-layer pairs with separate key and value widths, and both together. Routing sharing across three blocks is a testable claim about how fast sensitivity changes with depth.
7. **First token or first chunk.** Vary the protected prefix over 1, 4, 32 and 128 tokens, and compare with predicted sink positions (KVSink), at 2 bits where sink protection matters.
8. **Where does the latency go?** Decompose decode time into router, quantize, dequantize and attention for FP16 and MoQAE at batch 1 and 8 and contexts from 1k to 32k. Find the context length at which MoQAE breaks even with FP16; Table 5 and Figure 6 disagree on the sign.
9. **Measure cache bytes, not process memory.** Report KV bytes including scales, zero-points, the FP16 first chunk and tail, and reconcile them with average bits; Table 4 shows they do not line up.
10. **Calibration transfer.** Train routers on one dataset and test on another, and across context lengths, since the share of the FP16 first chunk changes with length.
11. **Long contexts.** Evaluate at 32k to 128k tokens with retrieval-style tasks, the regime the paper's Figure 1 is about and where 2-bit schemes are known to fail in this project's notes (KVQuant note, RULER and passkey tables).
12. **Chunk-size curve.** Repeat Figure 7 with several seeds to see whether the dip at 64 and recovery at 128 are real.

## Reproducibility

- **Given (p.7 unless noted)**: chunk size 32; λ 0.5 by default, with 0.3 and 0.1 also reported (Table 1, Figures 5-6); routing-sharing group size 3; router as a 2-layer MLP with hidden width equal to the number of experts, SiLU, top-1; router parameters about 1.6KB; calibration on 5% of the training set; AdamW, learning rate 3e-4, batch size 8; hardware (H20-NVLink 96 GB, 25-core EPYC 7T83, 100GB RAM); maximum contexts 2048 / 4096 / 8192 (pp.6-7); efficiency runs at batch size 8 (p.8).
- **Missing**: code; seeds; steps or epochs, schedule, weight decay; training sequence length; the number and list of experts; the quantizer and its granularity; the router's input tensor; key against value handling; the definition of average bits; model checkpoints; the model behind Table 2, Figures 5-7 and Tables 3-5; the dataset and split behind the calibration set and the perplexity evaluation; LongBench prompting and truncation; settings of the baselines the authors ran themselves (group sizes, KIVI residual length, MiKV ratios); how decoding latency is defined and measured.
- **Runtime**: router training time only as a curve (Figure 7, axis up to 600 s). Decoding latency in Tables 3 and 5; memory in Table 4.
- **Verdict [mine]**: the method cannot be re-implemented from the PDF alone, and the printed loss needs a correction before it can produce the reported behaviour.
