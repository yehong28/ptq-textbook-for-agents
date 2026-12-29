# Attend to Your Own Thoughts: Breaking the Barrier for Post-Training Quantization of Reasoning LLMs through the Lens of 1.58-Bit Quantization

- **PDF**: `ptq/inbox/pdf/ReasoningPTQ.pdf`. The title on p.1 matches the paper named in the task. "ReasoningPTQ" is only the local filename; the paper's own names are **AYOT** (the calibration method) and **ScaleQ-1.58** (AYOT combined with CAT-Q).
- **Authors (p.1)**: Shigeng Wang*, Chao Li*, Yangyuxuan Kang, Jiawei Fan, Anbang Yao† (* equal contribution, Wang as an intern at Intel Labs China; † corresponding author)
- **Affiliations (p.1)**: Intel Labs China
- **Venue / status (p.1 footer)**: "Preprint." No venue printed.
- **arXiv stamp (p.1 margin)**: arXiv:2608.01078v1 [cs.CL], 2 Aug 2026
- **Code (p.1, abstract)**: "Code will be available at https://github.com/IntelChina-AI/BitTern". Announced, not stated as released.

## Read coverage

- 26 pages, all read: main text pp.1-10 (Sections 1-5) in full; references pp.10-14 (74 entries) read through once to resolve citations; appendices A-H pp.15-26 (Tables A-G, Figures A-H) in full. Nothing was skimmed or skipped.
- Read from both sources: the page-marked text for every page, and all nine rendered three-page PDF chunks. Eq. 1 and Eq. 2, Tables 1-8, Tables A-G, Figures 1-4 and the eight qualitative Figures A-H were checked against the rendering. The check-mark layout of Tables 6, 8, B and C, which the text extraction flattens, is taken from the rendered pages.
- Not recovered: point values of the curves in Figure 4 (p.7). Nothing is lost, because the same seven token budgets are printed in Table 2. Figure 1 (p.3) prints its bar labels; they are quoted as printed.
- No text addressed to a reader or agent was found in the PDF.
- [FROM MEMORY] marks anything not in the PDF. "(mine)" marks my own arithmetic or derivation from printed numbers; those values are not printed in the paper.

## Core problem

Ternary weights ($\mathbf W\approx\alpha\mathbf T$, $T_i\in\{1,0,-1\}$) cut memory and replace most floating-point multiplications with integer additions and subtractions (p.2). The paper's reference point for a ternary model that can do mathematics and coding is BitNet b1.58 2B4T, "the first 1.58-bit LLM capable of handling complex reasoning tasks" (p.2). It is a QAT model: 2 billion parameters, trained from scratch on 4 trillion tokens, with two-stage pre-training, supervised fine-tuning and direct preference optimization (p.2). The paper says QAT ternary methods are limited to dense Llama-like architectures and "typically below 10B parameters" (p.2).

What fails without the method: post-training ternarization with the usual calibration data. The authors' own learned ternarizer, CAT-Q, calibrated on C4 or WikiText2, gives Qwen3-4B 0.00 on Math-500, HumanEval+ and MBPP+ (Table 4, p.8), which is below BitNet b1.58 2B4T although Qwen3-4B is twice as large (p.3, Figure 1). The same collapse is shown for Qwen3-30B-A3B (Table A, p.17). By the paper's own account, CAT-Q had until now been evaluated on "much simpler commonsense reasoning rather than challenging reasoning tasks" (p.3).

Diagnosis (p.3): the collapse "is caused by the calibration scheme". Two reasons are given. The assumption that PTQ is robust to the choice of calibration data, which "tends to be valid" at 8/4 bits, is in the paper's words "less effective" at ternary precision. And web text carries "generic local word-to-word relationships but not explicit logical reasoning patterns".

Claimed fix, AYOT (p.5), two design principles:
1. Take calibration prompts from the target domain (MetaMathQA for mathematics, OpenCodeInstruct for coding).
2. Let the full-precision model that is about to be quantized answer each prompt, and calibrate on [question, reasoning traces, generated answer].

ScaleQ-1.58 is CAT-Q run on that data, with "the same hyperparameter settings as in CAT-Q" (p.4). Figure 2 (p.4) draws the two pipelines side by side: original [Q, A] data fed to the pre-trained model, against a pipeline that cuts off the ground-truth answer A, has the pre-trained model generate the trace T and answer A', and feeds [Q, T, A'] to the identical model for ternarization. The contribution is a calibration-data recipe. The quantizer is not new.

## Mathematics

The paper prints two equations and no theorem, lemma or bound. The case for AYOT is entirely empirical (Sec. 2.2, Table 4).

### Hard ternarization (Eq. 1, p.2)

For a linear layer with high-precision weights $\mathbf W$, scaling factor $\alpha$ and weight threshold $\Delta$:

$$\mathbf W\approx\alpha\mathbf T,\qquad T_i=\begin{cases}1, & W_i>\Delta\\ 0, & |W_i|\le\Delta\\ -1, & W_i<-\Delta\end{cases}\tag{1}$$

The paper names three "primitive components" of ternary quantization: how $\alpha$ is estimated, how $\Delta$ is estimated, and how gradients are obtained (p.2). It says all the ternary LLM methods it has listed up to that point (TernaryBERT, the distillation methods [32, 33], the BitNet b1.58 series, TriLM, Tequila, BitNet b1.58 2B4T) set $\alpha$ and $\Delta$ by static statistics and use the straight-through estimator (p.2). The static formulas are not printed.

My derivation, not in the PDF. For a fixed code $\mathbf T$ with $T_i=\mathrm{sign}(W_i)$ on $I_\Delta=\{i:|W_i|>\Delta\}$, the least-squares scale is

$$\alpha^*=\arg\min_\alpha\|\mathbf W-\alpha\mathbf T\|_2^2=\frac{\langle\mathbf W,\mathbf T\rangle}{\langle\mathbf T,\mathbf T\rangle}=\frac{1}{|I_\Delta|}\sum_{i\in I_\Delta}|W_i|,\qquad \|\mathbf W-\alpha^*\mathbf T\|_2^2=\|\mathbf W\|_2^2-\frac{\big(\sum_{i\in I_\Delta}|W_i|\big)^2}{|I_\Delta|},$$

so the best weight-space threshold maximises $\big(\sum_{I_\Delta}|W_i|\big)^2/|I_\Delta|$. [FROM MEMORY] TWN approximates that maximiser by $\Delta\approx0.7\cdot\mathrm{mean}|W|$; BitNet b1.58's absmean rule is equivalent to $\alpha=\mathrm{mean}|W|$, $\Delta=\alpha/2$. These are the "static" rules the paper contrasts with.

### CAT-Q soft ternarization (Eq. 2, p.4)

Weights are first redistributed, then passed through a smooth ternarizer:

$$\hat{\mathbf W}=\frac{\mathbf W-\mu}{\alpha},\qquad T_i=f(\hat W_i;s,t,\Delta)=\frac{\tanh\!\big(ts(\hat W_i-\Delta)\big)+\tanh\!\big(ts(\hat W_i+\Delta)\big)}{2\tanh(ts)}\tag{2}$$

As stated on p.4 and pp.2-3:
- $\mu$ (the "weight mean") and $\alpha$ are learnable; CAT-Q "learns group-wise scaling factors and weight thresholds", so $\Delta$ is learnable too.
- $s$ is a constant sharpness factor; $t\in[0,1]$ is the normalised calibration time step.
- $\mu$ "is used only for weight redistribution and is removed during weight reconstruction". The stored model is $\mathbf W\approx\alpha\mathbf T$, the plain TWN format (p.4; App. C.2, p.16). The paper adds that removing $\mu$ gives "improved performance compared to using it in weight reconstitution" (p.4); no number in this PDF backs that.
- Claimed behaviour: $f$ starts at the identity $f(\cdot)=\hat{\mathbf W}$ and "asymptotically converges to a desired ternary output" as $t$ grows; the denominator $2\tanh(ts)$ progressively bounds the output to $[-1,1]$; $\Delta$ sets the width of the zero-output region.

Assumptions in force: one $(\mu,\alpha,\Delta)$ per weight group, group size $g=128$ (p.16; the paper says "group-wise" only of the scaling factors and thresholds, so a per-group $\mu$ is my assumption); symmetric output levels $\pm\alpha$; the pre-trained weights themselves are not updated ("retraining or fine-tuning is not permitted", p.4); activations stay at 16 bits.

The paper asserts the properties of $f$ without derivation. Filled in below; all of (a)-(e) are mine. Write $a=ts$.

(a) Start of calibration. With $\tanh x=x-x^3/3+O(x^5)$, the numerator is $2a\hat w\,[1-\tfrac{a^2}{3}(\hat w^2+3\Delta^2)]+O(a^5)$ and the denominator is $2a\,[1-\tfrac{a^2}{3}]+O(a^5)$, so

$$f(\hat w)=\hat w\Big[1+\frac{a^2}{3}\big(1-\hat w^2-3\Delta^2\big)\Big]+O(a^4)\ \xrightarrow{\ a\to0\ }\ \hat w .$$

The identity claim holds as a limit for any $\Delta$ (at $t=0$ exactly the expression is $0/0$).

(b) End of calibration. As $a\to\infty$, $f\to\tfrac12\big[\mathrm{sign}(\hat w-\Delta)+\mathrm{sign}(\hat w+\Delta)\big]$, which is Eq. 1 applied to $\hat{\mathbf W}$ (it differs only at $|\hat w|=\Delta$, where it gives $\pm\tfrac12$). Because $t\le1$, the sharpest map actually reached is $a=s$. Exact ternary codes therefore need a final hard projection. That step is not described in this PDF, and the value of $s$ is not given.

(c) Range. $f$ is odd and strictly increasing in $\hat w$, with $\sup_{\hat w}|f|=\coth(ts)$. The bound falls from $+\infty$ at $t\to0$ to $\coth(s)>1$ at $t=1$. "Bounded to $[-1,1]$" is the limit, not a property at finite $s$.

(d) Thresholds in the original weight space. $T_i=+1$ iff $W_i>\mu+\alpha\Delta$, $T_i=-1$ iff $W_i<\mu-\alpha\Delta$, and zero in between. The dead zone is centred at $\mu$, the output levels $\{-\alpha,0,\alpha\}$ stay symmetric. Three scalars per group give three degrees of freedom (two thresholds, one level), and none of them needs storing beyond $\alpha$.

(e) Gradients. I assume the forward weight during calibration is $W_i^q=\alpha f(\hat W_i)$, which is how I read p.4 and p.16. With

$$f'(\hat w)=\frac{ts}{2\tanh(ts)}\Big[\mathrm{sech}^2\big(ts(\hat w-\Delta)\big)+\mathrm{sech}^2\big(ts(\hat w+\Delta)\big)\Big]>0,$$

$$\frac{\partial W_i^q}{\partial\alpha}=f(\hat W_i)-\hat W_if'(\hat W_i),\qquad\frac{\partial W_i^q}{\partial\mu}=-f'(\hat W_i),\qquad\frac{\partial W_i^q}{\partial\Delta}=\frac{\alpha\,ts}{2\tanh(ts)}\Big[\mathrm{sech}^2\big(ts(\hat W_i+\Delta)\big)-\mathrm{sech}^2\big(ts(\hat W_i-\Delta)\big)\Big].$$

Consequences:
- At $t\to0$, $W^q=W-\mu$, so $\partial W^q/\partial\alpha=0$ and $\partial W^q/\partial\mu=-1$. Early on $\alpha$ receives no signal and $\mu$ is a pure shift. The model at the start equals the FP model only if $\mu$ starts at zero. The initialisation of $\mu$, $\alpha$, $\Delta$ is not given in this PDF.
- At large $ts$, $f'$ vanishes except within about $1/(ts)$ of the two thresholds. Then $\partial W^q/\partial\alpha\to T_i$, the usual learned-scale gradient, and $\mu$ and $\Delta$ are driven only by weights near $\mu\pm\alpha\Delta$.
- For $\Delta>0$, $\partial W^q/\partial\Delta$ has the opposite sign to $\hat W_i$: raising $\Delta$ pulls both sides toward zero. This is the differentiable path that replaces the straight-through estimator.

### Reconstruction objective

Not printed. The paper says only that CAT-Q, "instead of the commonly used layer-wise weight reconstruction", "adopts cross-layer output reconstruction based on a sliding window [25]" (p.4), [25] being SliderQuant. A generic form, mine, for a window $\mathcal B$ of consecutive layers with full-precision map $F_{\mathcal B}$ and calibration set $\mathcal C$:

$$\min_{\{\mu_g,\alpha_g,\Delta_g\}_{g\in\mathcal B}}\ \mathbb E_{x\sim\mathcal C}\Big\|F_{\mathcal B}\big(h(x);\mathbf W\big)-F_{\mathcal B}\big(\tilde h(x);\,\alpha f(\hat{\mathbf W};s,t,\Delta)\big)\Big\|^2 .$$

The norm, the window length and stride, whether the student input $\tilde h$ comes from the quantized prefix, the optimizer and the learning rates are all deferred to CAT-Q [47] and are not in this PDF.

### AYOT in symbols (mine)

$$\mathcal C=\Big\{\mathrm{trunc/pad}_L\big([q;\,r;\,a']\big)\ :\ q\sim\mathcal D_{\text{math}}\cup\mathcal D_{\text{code}},\ (r,a')\sim p_\theta(\cdot\mid q)\Big\},\qquad |\mathcal C|=N=2048,\ L=2048,$$

where $p_\theta$ is the full-precision model being quantized. The four schemes of Sec. 2.2 differ only in the continuation after the context: web text with no question; the dataset answer $a$; $(r,a')\sim p_\phi$ with $\phi$ = DeepSeek-R1-671B; $(r,a')\sim p_\theta$. Since the loss is an expectation over hidden states induced by $\mathcal C$, AYOT makes the calibration hidden-state distribution the FP model's own, teacher-forced on its own samples, during reasoning. It is not the rollout distribution of the quantized model, which is what inference actually visits. The paper gives no formal argument for either point.

### Storage (mine)

$\log_23=1.585$ bits per weight. With one $\alpha$ per group of 128 stored at 16 bits, $1.585+16/128=1.71$ bits per weight. The paper reports only the label "W1.58A16" and the file-level memory in Table E; the precision at which $\alpha$ is stored is not stated.

### Headline arithmetic, checked (mine)

- BitNet b1.58 2B4T four-task mean: $(43.40+58.38+38.40+37.03)/4=44.3025$ (Table 1).
- Ternary Qwen3-1.7B: $(38.60+54.35+34.14+33.33)/4=40.105$; $40.105/44.3025=90.525\%$. Matches "over 90.52%" (abstract; p.7).
- Ternary Qwen3-4B: $(58.40+61.56+53.98+39.15)/4=53.2725$; difference $8.97$. Matches the "absolute gain of 8.97%" (abstract; Fig. 1 caption; p.7).
- $4\text{T}/4\text{M}=10^6$, the "1,000,000×" figure. 4M is $2048\times2048=4{,}194{,}304$ tokens (App. C.1, p.16).
- Omni-MATH is left out of the BitNet comparison because BitNet's entry is "-" (Table 1).

## Algorithm

There is no algorithm box. Reconstructed from Sec. 2.1-2.2 (pp.4-6), Sec. 3.1 (p.6) and App. C (p.16). A trailing `?` marks something this PDF does not specify.

```
input : FP model M to be quantized; prompt pools D_math (MetaMathQA), D_code (OpenCodeInstruct)
        N = 2048 samples, L = 2048 tokens, 60 epochs, batch size 3, group size g = 128

# AYOT: build the calibration set
Q <- 1024 random prompts from D_math + 1024 random prompts from D_code     # "no sample overlaps" with the five test sets (p.5)
for q in Q:
    (T, A') <- M.generate(q)             # reasoning trace + final answer from M itself; decoding settings ?
    x_q <- concat(q, T, A')              # prompt template ?
    truncate or pad x_q to L tokens      # pad token, loss masking on padding ?
C <- {x_q}                               # 2048 * 2048 = 4,194,304 tokens, the "4M" budget

# CAT-Q on C, hyperparameters as in CAT-Q [47] (p.4)
for each sliding window of consecutive layers:                 # window length, stride ?
    learnable (mu, alpha, Delta) per weight group of 128       # initialisation ?
    for step in 1 .. 60 * N / 3:                               # 40,960 at the default (mine)
        t     <- step / total                                  # normalised to [0, 1]
        W_hat <- (W - mu) / alpha
        T     <- [tanh(t s (W_hat - Delta)) + tanh(t s (W_hat + Delta))] / (2 tanh(t s))   # Eq. 2; s ?
        W_q   <- alpha * T                                     # mu is not added back (p.4, p.16)
        loss  <- error between the window output with W_q and the FP window output, on a batch of C   # exact loss, student input stream ?
        update mu, alpha, Delta                                # optimizer, learning rates ?
    keep ternary T (Eq. 1 on W_hat) and alpha; discard mu      # final hardening step ?
MoE models: router layers stay in full precision (p.16)
```

Cost:
- Steps = epochs × samples / batch (mine). Table 3 supports this reading: if "256K" is 128 samples of 2048 tokens (262,144 tokens), then $60\times128/3=2560$, which is exactly the smallest "#Iterations" value in Table 3, on the row that repeats Table 2's 256K row. The default is then 40,960 steps and the 16M budget 163,840. Whether the count is per window or in total is not stated.
- Wall clock: 4 h (Qwen3-1.7B) to 240 h (Qwen3-235B-A22B) on one server with 8 × A100-80G, at 60 epochs and 4M tokens (Table D, p.18; p.4).
- Not reported: GPU memory, how many of the eight GPUs a run occupies, the cost of generating the traces (including the DeepSeek-R1-671B traces of the comparison scheme), and the cost at 8M or 16M tokens or at 4096-token sequences.

## Experimental setup

- **Models (p.6)**: Qwen3 dense 1.7B, 4B, 8B, 14B, 32B; Qwen3 MoE 30B-A3B and 235B-A22B; DeepSeek-R1-Distill-Llama-70B. All ablations are on Qwen3-4B (p.7), plus one appendix check on Qwen3-30B-A3B (Table A, p.17).
- **Bit widths**: W1.58A16 unless stated (p.6). W2A16 and W4A16 accuracy appears only in Table 5, with SliderQuant as the quantizer. Table E (p.18) reuses the labels W4A16 and W2A16 for llama.cpp Q4_K_M and Q2_K_M builds, described as "standard 4-bit and 2-bit baselines" (p.17) and not as the SliderQuant models of Table 5. W16A16 is the full-precision reference.
- **Tensors quantized**: weights only. Activations stay at 16 bits. The KV cache is not quantized and not mentioned. For MoE models, "we leave the router layers in full precision and quantize the remaining modules" (p.16). That sentence does not settle whether embeddings, the LM head or normalisation parameters are ternarized, and nothing else in the paper does.
- **Granularity**: group-wise with a fixed group size $g=128$; the stored model is $\alpha\mathbf T$ per group, $\mu$ discarded (App. C.2, p.16). The axis along which groups are formed is not stated. Group size or granularity for SliderQuant at W2/W4 is not stated.
- **Calibration data (p.6; App. C.1, p.16)**: 2048 samples, "each truncated or padded to 2048 tokens"; 1024 random MetaMathQA examples and 1024 random OpenCodeInstruct examples; responses generated by the model to be quantized; each prompt concatenated with its reasoning trace and answer. 4M tokens by default, 256K to 16M in Table 2. How the budget is varied is not spelled out. The paper speaks of "calibration set sizes" (Table 3 caption, p.8), which points to the sample count, and 128 to 8192 samples of 2048 tokens would give exactly these seven budgets (mine). 60 epochs, batch size 3.
- **Comparison schemes (p.5, Table 4)**, "using 4M calibration tokens throughout": random C4 or WikiText2 samples (CAT-Q's default); MetaMathQA and OpenCodeInstruct [question, answer] pairs; the same questions with traces and answers from DeepSeek-R1-671B; AYOT.
- **Task-specific variants (App. C.1, p.16)**: one eighth of the mathematics samples replaced by GSM8K-train examples and one eighth of the code samples by MBPP-train examples (Table 6). For ProofWriter, one eighth of each half is replaced by ProofWriter-train examples (Table 7), "256 examples" in total (p.9).
- **Evaluation (p.6)**: Math-500, GSM8K, Omni-MATH; HumanEval+, MBPP+; ProofWriter (reported at depths 1, 2, 3, 5 in Table 7, p.9); perplexity on WikiText2 and C4; commonsense as the mean over PIQA, ARC-e, ARC-c, HellaSwag, Winogrande. Metric: accuracy in percent (Table 1 caption). Test-set sizes are in Tables F and G (p.18): 500, 1319, 4428, 164, 378, and 600 per ProofWriter depth.
- **Baselines and where the numbers come from**: BitNet b1.58 2B4T, "results from its paper [40]" (Table 1 caption, p.6), not re-run. CAT-Q with C4 or WikiText2 (Table 4) and SliderQuant with C4 (Table 5) are the authors' own earlier methods ([47], [25]). No third-party PTQ method is evaluated for accuracy; the llama.cpp Q4_K_M and Q2_K_M builds of Table E are measured for memory and speed only.
- **Hardware**: one server with 8 × A100-80GB for ternarization (p.4; p.17). Deployment numbers use llama.cpp; the CPU and GPU are not named (p.17; Table E, p.18).

## Results

### Table 1 (p.6): models ternarized by ScaleQ-1.58, accuracy (%)

| Model | #Bits | #Tokens | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ |
|---|---|---|---|---|---|---|---|
| BitNet b1.58 2B4T | W1.58A16 | 4T | 43.40 | 58.38 | - | 38.40 | 37.03 |
| Qwen3-1.7B | W16A16 | - | 90.80 | 84.08 | 27.76 | 76.22 | 53.97 |
| | W1.58A16 | 4M | 38.60 | 54.35 | 12.23 | 34.14 | 33.33 |
| Qwen3-4B | W16A16 | - | 96.80 | 88.10 | 34.64 | 85.37 | 61.90 |
| | W1.58A16 | 4M | 58.40 | 61.56 | 14.93 | 53.98 | 39.15 |
| Qwen3-8B | W16A16 | - | 96.80 | 88.85 | 34.67 | 87.20 | 63.49 |
| | W1.58A16 | 4M | 63.00 | 71.72 | 16.96 | 54.88 | 44.71 |
| Qwen3-14B | W16A16 | - | 97.20 | 91.35 | 37.78 | 86.59 | 64.29 |
| | W1.58A16 | 4M | 76.80 | 79.19 | 22.49 | 74.39 | 50.26 |
| Qwen3-32B | W16A16 | - | 96.80 | 93.63 | 44.08 | 87.20 | 66.93 |
| | W1.58A16 | 4M | 85.20 | 87.34 | 28.84 | 84.15 | 54.50 |
| Qwen3-30B-A3B | W16A16 | - | 97.60 | 94.84 | 41.10 | 86.59 | 62.96 |
| | W1.58A16 | 4M | 76.80 | 84.99 | 23.62 | 60.37 | 44.97 |
| DeepSeek-R1-Distill-Llama-70B | W16A16 | - | 96.60 | 93.03 | 44.26 | 88.41 | 61.90 |
| | W1.58A16 | 4M | 87.60 | 88.85 | 30.16 | 85.74 | 56.88 |
| Qwen3-235B-A22B | W16A16 | - | 98.60 | 96.28 | 45.51 | 89.02 | 69.31 |
| | W1.58A16 | 4M | 78.80 | 85.97 | 26.88 | 67.07 | 48.51 |

Five-task means and the share of FP16 accuracy kept (all mine, from Table 1):

| Model | FP16 mean | W1.58 mean | Kept | Omni-MATH kept |
|---|---|---|---|---|
| Qwen3-1.7B | 66.57 | 34.53 | 51.87% | 44.1% |
| Qwen3-4B | 73.36 | 45.60 | 62.16% | 43.1% |
| Qwen3-8B | 74.20 | 50.25 | 67.73% | 48.9% |
| Qwen3-14B | 75.44 | 60.63 | 80.36% | 59.5% |
| Qwen3-32B | 77.73 | 68.01 | 87.49% | 65.4% |
| Qwen3-30B-A3B | 76.62 | 58.15 | 75.90% | 57.5% |
| DeepSeek-R1-Distill-Llama-70B | 76.84 | 69.85 | 90.90% | 68.1% |
| Qwen3-235B-A22B | 79.74 | 61.45 | 77.05% | 59.1% |

What the table shows:
- Within the dense Qwen3 models the ternary mean rises with size (34.53, 45.60, 50.25, 60.63, 68.01, mine). The paper's reading: "smaller models are more sensitive to quantization than larger ones, and under comparable parameter counts, MoE models exhibit higher sensitivity than dense ones" (p.7).
- The largest model is not the best ternary model. Ternary Qwen3-235B-A22B is below ternary dense Qwen3-32B on all five tasks (78.80 vs 85.20, 85.97 vs 87.34, 26.88 vs 28.84, 67.07 vs 84.15, 48.51 vs 54.50). Its five-task mean is close to dense 14B (61.45 vs 60.63, mine). The best ternary model on all five tasks is DeepSeek-R1-Distill-Llama-70B (five-task mean 69.85, mine), the only model outside the Qwen3 family.
- The MoE shortfall is concentrated on code: HumanEval+ keeps 69.7% (30B-A3B) and 75.3% (235B-A22B) of FP16, against 96.5% for dense 32B (mine).
- Against BitNet b1.58 2B4T (2B parameters): ternary Qwen3-1.7B is below it on all four shared tasks (38.60 vs 43.40, 54.35 vs 58.38, 34.14 vs 38.40, 33.33 vs 37.03); ternary Qwen3-4B is above it on all four.
- Omni-MATH keeps the smallest share of FP16 accuracy in seven of the eight models, 43.1% to 68.1% (mine). The exception is Qwen3-1.7B, where Math-500 keeps 42.5% against 44.1% for Omni-MATH (mine). In absolute accuracy Omni-MATH is the lowest column in every row, FP16 included.

### Table A (p.17): calibration scheme on Qwen3-30B-A3B, W1.58A16 with CAT-Q

| Calibration scheme | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ |
|---|---|---|---|---|---|
| CoT-agnostic: generic-text (C4) | 0.00 | 16.45 | 5.69 | 0.00 | 0.00 |
| AYOT (CoT-aware: self-generated) | 76.80 | 84.99 | 23.62 | 60.37 | 44.97 |

### Table 2 (p.7) and Figure 4 (p.7): calibration token count, Qwen3-4B, W1.58A16

| #Tokens | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ | Mean (mine) |
|---|---|---|---|---|---|---|
| W16A16 | 96.80 | 88.10 | 34.64 | 85.37 | 61.90 | 73.36 |
| 256K | 20.90 | 15.84 | 7.90 | 27.44 | 30.95 | 20.61 |
| 512K | 38.60 | 34.53 | 9.89 | 35.37 | 32.01 | 30.08 |
| 1M | 47.60 | 46.50 | 12.74 | 45.73 | 34.66 | 37.45 |
| 2M | 55.20 | 55.72 | 13.60 | 49.34 | 36.51 | 42.07 |
| 4M (default, underlined) | 58.40 | 61.56 | 14.93 | 53.98 | 39.15 | 45.60 |
| 8M | 62.31 | 65.34 | 15.67 | 56.71 | 43.65 | 48.74 |
| 16M | 66.20 | 70.96 | 16.80 | 58.45 | 47.35 | 51.95 |
| BitNet b1.58 2B4T, 4T | 43.40 | 58.38 | - | 38.40 | 37.03 | |

- Every task rises monotonically with the budget. The paper: "the trend does not appear to plateau" (p.7). Figure 4 plots the same seven budgets.
- Gain in the five-task mean per doubling: +9.47, +7.37, +4.63, +3.53, +3.13, +3.22 (mine). From 2M on it is roughly +3.1 to +3.5 points per doubling, with 21.41 points still missing at 16M (73.36 vs 51.95, mine).
- On the four tasks shared with BitNet, ternary Qwen3-4B averages 43.62 at 1M and 49.19 at 2M against BitNet's 44.30 (mine). It needs at least 2M calibration tokens to pass BitNet.
- The routine PTQ budget the paper itself cites, "128 or 256 samples" of 2048 tokens (p.10), is 262,144 to 524,288 tokens, i.e. the 256K and 512K rows. The default 4M is 16 times the smaller one (mine).

### Figure 1 (p.3): printed bar labels, Qwen3-4B, W1.58

| Scheme | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ |
|---|---|---|---|---|---|
| CoT-agnostic: generic-text (C4) | 0.0 | 14.5 | 2.7 | 0.0 | 0.0 |
| CoT-agnostic: domain-specific | 24.2 | 28.7 | 5.0 | 17.9 | 11.5 |
| CoT-aware: stronger-LLM-generated | 31.8 | 30.8 | 7.0 | 16.5 | 14.3 |
| CoT-aware: self-generated | 58.4 | 61.6 | 14.9 | 54.0 | 39.2 |
| BitNet b1.58 2B4T | 43.4 | 58.4 | N/A | 38.4 | 37.0 |

These are Table 4 rounded to one decimal, except MBPP+ under domain-specific: 11.5 in the figure, 11.38 in Table 4.

### Table D (p.18): ternarization time, 60 epochs, 4M tokens, 8 × A100-80G

| Model | Training time (h) |
|---|---|
| Qwen3-1.7B | 4 |
| Qwen3-4B | 8 |
| Qwen3-8B | 20 |
| Qwen3-14B | 32 |
| Qwen3-32B | 65 |
| Qwen3-30B-A3B | 56 |
| DeepSeek-R1-Distill-Llama-70B | 128 |
| Qwen3-235B-A22B | 240 |

If all eight GPUs are busy this is 32 to 1,920 A100-hours (mine); the paper does not say how many GPUs each run uses.

### Table E (p.18): Qwen3-4B in llama.cpp, batch size 1, 512 generated tokens

| Deployment format | CPU memory (GB) | CPU tokens/s | GPU memory (GB) | GPU tokens/s |
|---|---|---|---|---|
| W4A16 (Q4_K_M) | 2.32 | 19.31 | 2.32 | 225.91 |
| W2A16 (Q2_K_M) | 1.55 | 23.84 | 1.55 | 268.51 |
| ScaleQ-1.58 (TQ1_0 on CPU / TQ2_0 on GPU) | 1.01 | 37.35 | 1.17 | 320.34 |

Ratios (mine): CPU throughput 1.93× the 4-bit build and 1.57× the 2-bit build; GPU 1.42× and 1.19×; CPU memory 0.44× and 0.65×; GPU memory 0.50× and 0.75×. No accuracy is reported for any of the three deployed files. At a nominal 4 × 10⁹ parameters and 10⁹ bytes per GB, the four memory figures come to about 4.6 (Q4_K_M), 3.1 (Q2_K_M), 2.0 (TQ1_0) and 2.3 (TQ2_0) bits per parameter (mine). The paper gives neither the exact parameter count nor what the memory figure includes, so these are rough.

## Ablations and sensitivity

All on Qwen3-4B, W1.58A16, unless stated.

### Data versus optimization steps (Table 3, p.8)

| #Tokens | #Iterations | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ | Mean (mine) |
|---|---|---|---|---|---|---|---|
| 256K | 2560 | 20.90 | 15.84 | 7.90 | 27.44 | 30.95 | 20.61 |
| 256K | 5120 | 27.40 | 22.74 | 8.99 | 29.27 | 31.75 | 24.03 |
| 256K | 10240 | 31.20 | 26.54 | 9.71 | 30.49 | 32.54 | 26.10 |
| 2M | 2560 | 36.80 | 30.17 | 9.96 | 36.59 | 33.60 | 29.42 |
| 2M | 5120 | 48.40 | 36.77 | 11.88 | 44.51 | 34.92 | 35.30 |
| 2M | 10240 | 52.80 | 50.42 | 13.03 | 47.56 | 35.98 | 39.96 |

- Paper's numbers, both reproduced: at 256K, 2560 to 10240 iterations adds 5.49 on the five-task mean; at 10240 iterations, 256K to 2M adds 13.86 (p.8). Conclusion drawn: "data diversity, not just the number of optimization iterations, drives the performance improvement" (p.8).
- At matched iterations the gain from eight times more data is +8.82, +11.27, +13.86 at 2560, 5120, 10240 (mine). Quadrupling the iterations is worth +5.49 with 256K tokens and +10.53 with 2M (mine). Data and steps reinforce each other.
- The 2M rows stop at 10240 iterations. Table 2's 2M row is the same budget at the default 60 epochs, which is 20,480 iterations (mine), and it is higher still (55.20 / 55.72 / 13.60 / 49.34 / 36.51).

### Calibration scheme (Table 4, p.8), CAT-Q, 4M tokens

| Calibration scheme | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ | Mean |
|---|---|---|---|---|---|---|
| CoT-agnostic: generic-text (Wikitext2) | 0.00 | 2.65 | 0.43 | 0.00 | 0.00 | 0.62 (mine) |
| CoT-agnostic: generic-text (C4) | 0.00 | 14.48 | 2.71 | 0.00 | 0.00 | 3.44 (mine) |
| CoT-agnostic: domain-specific | 24.20 | 28.65 | 5.04 | 17.88 | 11.38 | 17.43 (p.5) |
| CoT-aware: stronger-LLM-generated | 31.80 | 30.78 | 6.98 | 16.46 | 14.29 | 20.06 (p.5) |
| AYOT (CoT-aware: self-generated) | 58.40 | 61.56 | 14.93 | 53.98 | 39.15 | 45.60 (p.5) |

- Domain prompts with dataset answers lift the mean from near zero to 17.43. Adding a stronger model's traces adds 2.63 more (to 20.06). Swapping those for the target model's own traces adds 25.54 (p.5).
- The stronger model's traces are worse than plain question-answer pairs on HumanEval+ (16.46 vs 17.88). Reasoning traces as such are not what helps; whose traces they are is.
- The authors' explanation for the weak stronger-LLM result is a conjecture ("This is likely because"): the ternary model cannot mimic "a significantly larger and stronger LLM, due to differences in architecture and model scale" (p.5). No experiment tests it.

### Other bit widths (Table 5, p.8)

| #Bits | Calibration and quantizer | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ | Mean (mine) |
|---|---|---|---|---|---|---|---|
| W1.58A16 | CoT-agnostic: generic-text (C4) | 0.00 | 14.48 | 2.71 | 0.00 | 0.00 | 3.44 |
| W1.58A16 | AYOT+CAT-Q | 58.40 | 61.56 | 14.93 | 53.98 | 39.15 | 45.60 |
| W2A16 | CoT-agnostic: generic-text (C4) | 1.40 | 16.48 | 3.39 | 1.22 | 0.79 | 4.66 |
| W2A16 | AYOT+SliderQuant | 60.20 | 68.39 | 16.30 | 54.27 | 42.59 | 48.35 |
| W4A16 | CoT-agnostic: generic-text (C4) | 92.80 | 78.47 | 29.92 | 80.49 | 60.85 | 68.51 |
| W4A16 | AYOT+SliderQuant | 95.00 | 83.02 | 33.33 | 83.54 | 63.49 | 71.68 |

FP16 reference from Table 1: 96.80 / 88.10 / 34.64 / 85.37 / 61.90 (mean 73.36, mine).

- AYOT minus C4 on the five-task mean: +42.17 at W1.58, +43.69 at W2, +3.17 at W4 (mine). At W4 the per-task gains are +2.20 / +4.55 / +3.41 / +3.05 / +2.64 (mine).
- W2 with AYOT is only slightly above ternary with AYOT: +1.80 / +6.83 / +1.37 / +0.29 / +3.44 (mine). The large step is between W2 and W4 (Math-500 60.20 to 95.00).
- At W4 with AYOT, MBPP+ is 63.49, above the FP16 value 61.90. With 378 problems that is six more solved (mine). It gives a floor for the run-to-run noise that the paper never reports.
- The W1.58 rows use CAT-Q and the W2/W4 rows use SliderQuant, so the table does not separate bit width from quantizer.

### Sequence length and task-specific data (Table 6, p.9)

| Task-specific | SeqLen | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ | Mean (mine) |
|---|---|---|---|---|---|---|---|
| no | 2048 | 58.40 | 61.56 | 14.93 | 53.98 | 39.15 | 45.60 |
| yes | 2048 | 59.40 | 70.45 | 15.21 | 55.37 | 43.65 | 48.82 |
| no | 4096 | 68.60 | 62.33 | 18.11 | 64.63 | 42.06 | 51.15 |
| yes | 4096 | 68.80 | 73.62 | 18.77 | 66.46 | 45.24 | 54.58 |

GSM8K and MBPP+ are the shaded target columns. Task-specific data keeps the total at 4M tokens (caption).

- Task-specific data: GSM8K +8.89 and MBPP+ +4.50 at 2048; +11.29 and +3.18 at 4096; other tasks +0.20 to +1.83 (mine). One eighth of 1024 is 128 examples per benchmark (mine).
- Length 2048 to 4096: Math-500 +10.20, HumanEval+ +10.65, Omni-MATH +3.18, MBPP+ +2.91, GSM8K +0.77 (mine). The paper's reading: "longer context captures more complete reasoning traces" (p.9).
- The 4096 run beats the 16M-token run of Table 2 on Math-500 (68.60 vs 66.20), Omni-MATH (18.11 vs 16.80) and HumanEval+ (64.63 vs 58.45), and loses on GSM8K (62.33 vs 70.96) and MBPP+ (42.06 vs 47.35) (mine, across tables). Starting from the default, moving to 4096-token sequences gains more on those three tasks than moving to 16M tokens at 2048.
- The sample count at 4096 tokens is not given. The caption fixes the total at 4M tokens when task-specific data is introduced, which read literally makes the task-specific 4096 row 1024 samples. Nothing is said for the plain 4096 row, so 2048 samples (8M tokens) is not excluded. If it is 8M, the fair comparison is Table 2's 8M row, and the pattern is the same: ahead on Math-500 (68.60 vs 62.31), Omni-MATH (18.11 vs 15.67) and HumanEval+ (64.63 vs 56.71), behind on GSM8K (62.33 vs 65.34) and MBPP+ (42.06 vs 43.65) (mine).

Context lengths of the FP Qwen3-4B on the evaluation sets, question plus trace plus answer (Tables F and G, p.18):

| Dataset | #Samples | Min | Max | Avg. |
|---|---|---|---|---|
| Math-500 | 500 | 1024 | 30045 | 5188.34 |
| Omni-MATH | 4428 | 61 | 9611 | 7013.57 |
| GSM8K | 1319 | 547 | 4576 | 1484.81 |
| HumanEval+ | 164 | 406 | 32760 | 3358.81 |
| MBPP+ | 378 | 372 | 32760 | 3277.46 |
| ProofWriter depth = 1 | 600 | 265 | 4421 | 1518.42 |
| ProofWriter depth = 2 | 600 | 388 | 4405 | 1883.96 |
| ProofWriter depth = 3 | 600 | 507 | 4432 | 2275.15 |
| ProofWriter depth = 5 | 600 | 569 | 4424 | 2674.88 |
| ProofWriter (all depths) | 2400 | 265 | 4432 | 1911.34 |
| PIQA | 3084 | 9 | 244 | 35.43 |
| ARC-e | 2376 | 9 | 169 | 31.42 |
| ARC-c | 1172 | 10 | 179 | 36.63 |
| HellaSwag | 10042 | 17 | 147 | 78.41 |
| Winogrande | 1267 | 16 | 37 | 21.97 |

- Average contexts exceed the 2048-token calibration length on four of the five reasoning tasks; GSM8K (1484.81) is the exception and is the task that gains least from 4096 (mine).
- Commonsense contexts are 21.97 to 78.41 tokens on average, two orders of magnitude shorter. The paper: "Complex reasoning tasks have much longer contexts than commonsense reasoning tasks" (p.18).
- These statistics are for the evaluation sets. The length distribution of the calibration traces, and so the share cut off at 2048 tokens before the final answer, is not reported.

### ProofWriter (Table 7, p.9)

| #Bits | Calibration data domains | Depth=1 | Depth=2 | Depth=3 | Depth=5 | Average |
|---|---|---|---|---|---|---|
| W16A16 | - | 92.83 | 89.33 | 84.83 | 72.67 | 84.92 |
| W1.58A16 | Mathematics, Code | 47.33 | 42.33 | 36.00 | 32.33 | 39.50 |
| W1.58A16 | Mathematics, Code, ProofWriter | 91.33 | 85.83 | 80.00 | 71.67 | 82.21 |

Replacing 256 of the 2048 samples with ProofWriter-train examples moves the average from 39.50 to 82.21. Without them, depth 5 is 32.33, about what guessing among the three labels (true, false, unknown; p.16) gives if labels are balanced, which is not stated.

### Calibration mixture (Table 8, p.9; detail in Tables B and C, p.17)

G = Generic (C4), MC = Math/Code (MetaMathQA, OpenCodeInstruct), S = Scientific (ProofWriter), TS = Task-specific (GSM8K, MBPP).

| Mixture | Math-500 | GSM8K | Omni-MATH | HumanEval+ | MBPP+ | LM PPL avg | Commonsense avg | ProofWriter avg |
|---|---|---|---|---|---|---|---|---|
| G | 0.00 | 14.48 | 2.71 | 0.00 | 0.00 | 25.40 | 58.17 | 1.38 |
| MC (default) | 58.40 | 61.56 | 14.93 | 53.98 | 39.15 | 35.34 | 53.23 | 39.50 |
| G + MC | 57.60 | 60.80 | 14.89 | 53.65 | 40.74 | 28.18 | 57.27 | 47.46 |
| G + MC + S | 58.00 | 64.37 | 15.11 | 53.05 | 41.27 | 28.64 | 57.05 | 83.92 |
| G + MC + S + TS | 59.10 | 70.36 | 16.71 | 54.27 | 42.06 | 33.14 | 52.81 | 83.54 |

Table B (p.17), perplexity and commonsense accuracy:

| #Bits | Mixture | WikiText2 | C4 | PIQA | ARC-e | ARC-c | HellaSwag | Winogrande | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| W16A16 | - | 13.67 | 16.53 | 75.19 | 78.32 | 53.84 | 68.41 | 65.51 | 68.25 |
| W1.58A16 | G | 26.40 | 24.40 | 71.44 | 64.19 | 38.93 | 55.26 | 61.04 | 58.17 |
| W1.58A16 | MC | 39.23 | 31.45 | 64.17 | 58.22 | 37.48 | 49.64 | 56.62 | 53.23 |
| W1.58A16 | G + MC | 29.74 | 26.61 | 68.77 | 63.83 | 38.23 | 54.79 | 60.75 | 57.27 |
| W1.58A16 | G + MC + S | 30.10 | 27.17 | 70.61 | 63.87 | 36.58 | 54.54 | 59.67 | 57.05 |
| W1.58A16 | G + MC + S + TS | 37.38 | 28.89 | 66.59 | 54.76 | 34.39 | 48.15 | 60.14 | 52.81 |

Table C (p.17), ProofWriter by depth:

| #Bits | Mixture | Depth=1 | Depth=2 | Depth=3 | Depth=5 | Average |
|---|---|---|---|---|---|---|
| W16A16 | - | 92.83 | 89.33 | 84.83 | 72.67 | 84.92 |
| W1.58A16 | G | 1.67 | 1.17 | 1.33 | 1.33 | 1.38 |
| W1.58A16 | MC | 47.33 | 42.33 | 36.00 | 32.33 | 39.50 |
| W1.58A16 | G + MC | 57.67 | 51.67 | 42.50 | 38.00 | 47.46 |
| W1.58A16 | G + MC + S | 92.50 | 88.67 | 80.33 | 74.17 | 83.92 |
| W1.58A16 | G + MC + S + TS | 92.83 | 87.17 | 80.00 | 74.17 | 83.54 |

- The paper's summary: "data from each domain most benefits its corresponding tasks. Mixing data from multiple domains yields balanced performance across tasks" (p.9).
- The C4-calibrated ternary model looks usable on the usual PTQ metrics (perplexity 26.40 / 24.40, commonsense 58.17) and scores 0.00 on Math-500, HumanEval+ and MBPP+ and 1.38 on ProofWriter. Perplexity and multiple-choice accuracy do not detect the collapse of long-form generation. In my view this is the most transferable finding in the paper; the authors do not draw it out.
- The default math/code-only model pays for its reasoning accuracy: perplexity 39.23 / 31.45 against 13.67 / 16.53 for FP16 (2.87× and 1.90×, mine) and commonsense 53.23 against 68.25. It is worse on both than the C4-calibrated model.
- Adding generic text to math/code (G + MC) restores perplexity to 28.18 and commonsense to 57.27 with no loss on math and code (five-task mean 45.54 vs 45.60, mine). The mixing proportions for Table 8 are not given.
- Adding task-specific data (last row) raises GSM8K to 70.36 but lowers commonsense from 57.05 to 52.81, the lowest of all rows, with ARC-e 63.87 to 54.76 and WikiText2 perplexity 30.10 to 37.38. The text does not mention or explain this.
- With ProofWriter in the mix, depth 5 reaches 74.17, above the FP16 value 72.67 (nine more of 600 solved, mine).

### Qualitative samples (Figure 3, p.5; Figures A-H, pp.19-26)

- Nine prompts, each with outputs under the four schemes: one in Figure 3, four Math-500 and four HumanEval+ in Figures A-H. They are selected examples ("we select", p.18). Only Figure 3 marks outputs right or wrong.
- Under C4 calibration every example degenerates: repetition ("30. 30. 30." in Figure 3, "332. 332. 332." in Figure A, "the the the" in Figures F and G), or nothing but four `</think>` tokens (Figure E). Stray `</think>` tokens also open the C4 outputs in Figures B, C, D and H.
- Several non-AYOT failures are failures to stop or to format, not to reason (my reading). Figure B, domain-specific: derives 33, then repeats "33". Figure D, stronger-LLM: boxes the correct 9/19, then counts "79 80 81". Figure D, domain-specific: derives 9/19, then boxes 99.
- Tag structure is broken in non-AYOT panels: two think blocks, one of them empty, under stronger-LLM calibration (Figure 3; Figures C, F, H) and once under domain-specific calibration (Figure B). Figure G's stronger-LLM panel also has two think blocks, both with text, which makes five of the nine stronger-LLM panels. As printed, the domain-specific panels of Figure 3 and Figures D, E, G and H show no think block at all; those of Figures A, C and F open with an elision, so nothing can be said about them. Every AYOT panel has exactly one well-formed think block.
- In Figure F the domain-specific model writes the same function as the AYOT model, line for line.

### Not ablated

Group size, the role of $\mu$, the sharpness $s$, the math/code split, the trace-generation settings, filtering of wrong self-generated answers, epochs at the default budget, and any quantizer other than CAT-Q and SliderQuant.

## Limitations

### Stated by the authors (App. A, p.15)

- The llama.cpp deployments "are still not fully optimized". Public 1.58-bit CPU/GPU kernels from the BitNet b1.58 authors "mainly support its own model family", and kernel support for other 1.58-bit LLMs "remains limited".
- "there is still considerable room to further reduce the performance gap to the FP16 baseline, especially on complex reasoning tasks".
- In the main text: smaller models and MoE models are more sensitive (p.7).

### Mine

1. **Unmatched and narrow baselines.**
   - BitNet b1.58 2B4T is copied from its own paper (Table 1 caption), so prompts, decoding and scoring are not shown to match. It is a 2B model. The 8.97-point gain comes from a model twice its size; at the nearest size, Qwen3-1.7B, ScaleQ-1.58 loses on all four shared tasks (Table 1).
   - [FROM MEMORY] BitNet b1.58 2B4T uses 8-bit activations (W1.58A8). Table 1 lists it as W1.58A16. Worth checking against [40], along with the four copied numbers. [FROM MEMORY] I recall [40]'s benchmark table carrying HumanEval+, GSM8K and MATH-500 but no MBPP+ row. If that is right, the 37.03 is not from [40] and its source is unstated. Not verified.
   - "1,000,000× fewer" compares calibration tokens with from-scratch training tokens. The pre-training of the FP Qwen3 model that ScaleQ-1.58 starts from is not counted, and each calibration token is visited 60 times (60 epochs, p.16).
   - No third-party PTQ method is run under either C4 or AYOT. The claim that the collapse "is caused by the calibration scheme" (p.3) is shown for the authors' two quantizers only. There is no static TWN or RTN ternary row to show what CAT-Q's learning adds.
2. **No seeds, variance or intervals anywhere.** Calibration prompts are one random draw (p.16). Two results give a noise floor: W4A16 above FP16 on MBPP+ (63.49 vs 61.90, Tables 5 and 1) and ternary above FP16 on ProofWriter depth 5 (74.17 vs 72.67, Table C). Differences of one to three points, such as the non-target columns of Table 6 or rows 2-4 of Table 8, cannot be judged.
3. **Evaluation protocol is not described.** For the accuracy numbers, no decoding settings, thinking mode, maximum generation length, answer extraction, harness or number of samples per problem appear in the paper.
   - Fifteen printed accuracies cannot be a single-run fraction of the stated test-set sizes, allowing for rounding or truncation to two decimals (mine). Math-500 (500 problems, step 0.20): 20.90, 62.31, 59.10. HumanEval+ (164, step 0.61): 53.98, 85.74, 49.34, 58.45, 17.88, 55.37. MBPP+ (378, step 0.26): 48.51. GSM8K (1319, step 0.076): 79.19, 34.53, 46.50, 16.48, 70.45. Three further values miss an attainable value by 0.01 and are not counted: GSM8K 62.33 and 65.34, and the copied BitNet HumanEval+ 38.40 (63/164 is 38.41). The headline Qwen3-4B HumanEval+ value 53.98 is one of the fifteen (it would need 88.53 problems). Either some entries are averages over repeated runs that the paper does not mention, or they are transcription errors. Every other printed value on these four benchmarks in Tables 1-8 and A, and every ProofWriter entry (600 per depth), is consistent with a single run.
   - Added in verification (all mine). (i) The tolerance above is generous. Where rounding and truncation give different two-decimal values, the authors' own entries on GSM8K, HumanEval+, MBPP+, Omni-MATH and ProofWriter fit rounding in 72 cases and truncation alone in 9: GSM8K 15.84, 28.65, 54.35, 88.85, 91.35, 96.28; HumanEval+ 34.14, 53.65; Omni-MATH 16.30. Rounding is evidently the rule, and by it these nine are also off, each printed 0.01 below the rounded fraction. On the four benchmarks that makes 25 distinct values that are not rounded single-run fractions: the fifteen, the two GSM8K near-misses, and eight of the nine. The copied BitNet MBPP+ value 37.03 likewise fits only as a truncation (140/378 rounds to 37.04). (ii) Of the fifteen, the three Math-500, six HumanEval+ and one MBPP+ values miss by 0.05 to 0.28. The five GSM8K values miss by 0.02 to 0.03, against a largest possible miss of about 0.04. (iii) Omni-MATH (4428 problems, step 0.023) was outside the test above: five of its printed values (12.23, 14.89, 15.21, 26.88, 30.16) fit neither rule, each by 0.01. (iv) In Table B the four FP16 entries on PIQA, ARC-e, ARC-c and Winogrande are all fractions of the Table G sample counts, so those counts are the evaluated sets. Of the 20 ternary entries on the same four tasks, 13 are not, under either rule (misses of 0.01 to 0.03). Seven fits in twenty is about what arbitrary two-decimal numbers would give (six expected). On Math-500, GSM8K, HumanEval+, MBPP+ and ProofWriter, by contrast, 83% to 100% of the distinct values fit, against chance rates of 2% to 20%. The ternary commonsense accuracies were therefore not produced as single-run fractions of those sample counts. The paper gives no hint why. HellaSwag (10042 samples, step 0.01) cannot be tested this way.
   - In Table F the maximum context is 32760 on both HumanEval+ and MBPP+, and the Omni-MATH mean (7013.57) is 73% of its maximum (9611). Both look like generation caps, and different ones per benchmark (my reading). None is stated.
4. **The central ablation (Table 4) is confounded.**
   - Real token count. All schemes use 4M tokens with samples truncated or padded to 2048 (p.5, p.16). How a short [question, answer] pair fills 2048 tokens is not said. If it is padded, the schemes differ in non-padding tokens and in effective context length, not only in content.
   - Format. Self-generated traces carry the target model's own template and think-tag conventions. How the DeepSeek-R1-671B traces were wrapped is not stated, and the stronger-LLM-calibrated model emits two think blocks in five of the nine examples (one of them empty in four). "Self versus stronger" may be partly "matching versus mismatching format".
   - Missing controls: traces from a different model of similar size; the model's own traces under a perturbed template; correct versus incorrect self-generated answers; length-matched traces; unprompted text sampled from the target model, which is the self-calibration recipe of [67].
   - Prior work on self-generated calibration data is cited and not run. The paper's own summary of [67] is that model-generated text helped the two pruning methods, while the two 4-bit PTQ methods were "much less sensitive to the choice of calibration data" (p.10). It then sets itself apart from all the calibration studies it lists in one sentence ("differs from them substantially in focus and method formulation", p.10). How much of AYOT's gain needs the domain prompts and the trace format, over plain self-generated text, is not measured.
5. **Token budget is only partly isolated.** Table 2's caption says the design isolates the token budget, but equal epochs means steps grow with tokens, from 2,560 at 256K to 163,840 at 16M (mine). The authors raise this themselves ("any concern that this gain might be due solely to more iterations", pp.7-8) and answer it with Table 3, which does show a data effect at matched steps. That control stops at 2M tokens and 10,240 steps, a quarter of the default. There is no matched-step control from 4M to 16M.
6. **"Generalization" depends on in-domain or in-task calibration data.**
   - ProofWriter goes from 39.50 to 82.21 only after 256 ProofWriter-train examples enter the calibration set (Table 7; p.9). The paper says so openly ("when using task-specific calibration data", p.9); the objection is to calling the result generalization. GSM8K gains 8.89 from GSM8K-train examples making up one eighth of the mathematics half (Table 6; p.16), which is 128 examples (mine).
   - [FROM MEMORY] MetaMathQA is built by rewriting GSM8K and MATH training questions, so GSM8K and Math-500 are in-family for the default calibration set. Omni-MATH is the out-of-family mathematics benchmark and keeps the least (43.1% for Qwen3-4B, mine).
   - No test-item leakage is evident. The paper states there is no sample overlap with the five test sets (p.5) and that MBPP-train does not overlap MBPP+ (p.16), but describes no check.
7. **General-language cost is reported for one model only.** Perplexity and commonsense numbers exist for Qwen3-4B (Tables 8, B). The other seven ternary models in Table 1 were calibrated on math and code only and have no general-language numbers.
8. **Claims stronger than the tables.**
   - "performance improving as model scale increases (up to 235B parameters)" (abstract): true within dense Qwen3 and between the two MoE models, false across them (235B-A22B below dense 32B on all five tasks).
   - "performs consistently well across all models and tasks" (pp.6-7): Math-500 falls by 52.20 points on Qwen3-1.7B and 38.40 on Qwen3-4B.
   - "strong generalization across tasks" (abstract): see items 6 and 7; no single calibration mix in Table 8 is best on all four task groups.
   - "strong generalization ability across other quantization bit-widths" (abstract): one model, two extra bit widths, one further quantizer from the same group (Table 5).
   - "including Qwen and Llama families" (p.6): the Llama family is one model, DeepSeek-R1-Distill-Llama-70B.
9. **Overhead.** No GPU memory for the ternarization run, no trace-generation cost, no timing beyond the default budget. $\alpha$ storage is not counted in "1.58" (about 1.71 bits per weight with 16-bit $\alpha$ per 128 weights, mine). Up to 240 hours on eight A100-80GB is closer to light training than to the minutes-to-hours cost usually meant by PTQ; Table D itself is headed "Training Time".
10. **Deployment evidence is thin (Table E).** One model (the "two real deployment cases" of p.15 are its CPU and GPU runs), unnamed hardware, no accuracy for the deployed files. The 4-bit and 2-bit rows are llama.cpp builds labelled Q4_K_M and Q2_K_M, not the SliderQuant models of Table 5.
    - [FROM MEMORY] llama.cpp's TQ1_0 and TQ2_0 are about 1.69 and 2.06 bits per weight and keep one 16-bit scale per block of 256 weights. If so, the learned per-128 $\alpha$ of the evaluated model cannot be carried over exactly, and the GPU build is a 2-bit file. The paper does not say how the conversion was done.
    - [FROM MEMORY] llama.cpp's 2-bit k-quant types are Q2_K and Q2_K_S; I do not recall a "Q2_K_M". The project note `BrokenOnArrival.md` records a Q2_K file at 2.96 bits per weight, so the "W2A16" row is probably near 3 bits. Table E's own memory figure points the same way: 1.55 GB at a nominal 4 × 10⁹ parameters is about 3.1 bits per parameter (mine).
11. **Not reproducible from this PDF.** Apart from group size, epochs and batch size (App. C, p.16), every quantizer hyperparameter is deferred to CAT-Q [47]: sharpness $s$, loss, optimizer, learning rates, window, initialisation, which layers are ternarized.

Internal inconsistencies:
- p.5 says AYOT is "depicted in Figure 1"; the schematic is Figure 2.
- Figure 1 prints 11.5 for MBPP+ under domain-specific calibration; Table 4 prints 11.38.
- App. B describes MMLU (p.15); no MMLU result appears anywhere.
- Table F: the four ProofWriter depth rows (600 samples each) average 2088.10 (mine); the "all depths" row prints 1911.34.
- Table 8's caption says the table reports the "average accuracy of Math-500, GSM8K, Omni-MATH, HumanEval+ and MBPP+" (p.9); the table prints the five columns and no average.
- p.2 puts [33] among "all aforementioned ternarization methods" that set $\alpha$ and $\Delta$ statically, and in the next sentence cites [33] among the "learning-based quantization methodologies" that CAT-Q extends.

## Relation to other work in this project

- **`FragCal.md`** is the closest note. It finds that task-informed calibration matters only below 4 bits and mainly for iterative quantizers: OmniQuant (LWC) +1.78 pp and SignRound V2 +1.83 pp at W2G128 on a ten-task average of mostly multiple-choice tasks, every method within ±0.08 pp at W4, and GSM8K slightly worse under its recipe at W2 (.058 to .048). This paper agrees on direction and adds three things: generation tasks with long reasoning traces, where the effect is tens of points; self-generated continuations in place of dataset text; and a reported gain at W4A16 (+2.20 to +4.55 per task, Table 5). FragCal's wrong-answer control kept 90.0% of its gain, which points to format and distribution exposure. This paper has no such control (limitation 4). Both studies include Qwen3-1.7B and Qwen3-8B.
- **`CalibrationOutliers.md`** (reference [69] here) finds no significant gain from content-specific calibration at W4 with GPTQ and AWQ, even when calibrating on test data, and tests nothing below 4 bits. This paper supplies low-bit evidence. Its W4A16 gain is in tension with [69] and with [26], which the paper itself cites for "the domain of calibration data has little effect on the tested quantization methods, except for GPTQ" (p.10). The paper does not reconcile them; different quantizer, different tasks, no variance.
- **`ZipCal.md`** (W4A16) and reference [68] report that short calibration sequences are as good as or better than 2048 tokens. Table 6 here shows the opposite at 1.58 bits on long-trace tasks. The paper cites [68] (p.10) without comment.
- **`LLM-QAT-verified.md`**: data-free QAT on text sampled from the FP model, where sampled self-generated data beat C4 and WikiText (zero-shot average 63.1 vs 61.5 and 58.1 at W4A6). AYOT is the PTQ analogue, conditioned on domain prompts and applied to window reconstruction with frozen weights. The paper cites self-calibration [67] but not LLM-QAT.
- **`SelfCalibration.md`** (reference [67] here): calibration text sampled from the model itself, starting from the beginning-of-sequence token with no prompt, tested with off-the-shelf AWQ and GPTQ at 4-bit weights and with SparseGPT and Wanda. That note records that the gains are in pruning and that quantization is less sensitive to the source. AYOT adds domain prompts, keeps the model's reasoning trace and answer, and works at 1.58 bits, where the effect is tens of points. The paper cites [67] (p.10) and does not run it as a baseline (limitation 4).
- **`OmniQuant.md`**: same family (learn a few quantization parameters by SGD on reconstruction, weights frozen). OmniQuant reported convergence "with as few as 16 samples" (perplexity flat from 16 to 256 samples at W3A16) and 1.1 h for a 7B model on one A100. Here accuracy keeps rising up to the 16M budget and the 4B model takes 8 h on a server with eight A100s. At ternary precision with generation tasks the "few samples suffice" result does not carry over.
- **`AQLM.md`**: extreme-bit PTQ already uses millions of calibration tokens (8M; 128 to 4096 sequences worth 0.727 perplexity at 2.3 bits). The 4M to 16M budgets here are in that class. The paper's "only 4M calibration tokens" (abstract) is small next to QAT and 16 times the GPTQ default of 128 × 2048 tokens (mine).
- **`TaskStratifiedScaling.md`**: GPTQ on the same Qwen3 family, C4 calibration. Calibration size barely matters in its main fit, which excludes 2-bit (exponent -0.032), matters much more at 2 bits (about -0.58), and the reasoning tier collapses at 2 bits whatever the group size or calibration size. This paper agrees that data volume matters most at the lowest bits and contradicts the pessimistic part: reasoning is partly recoverable once the calibration data are reasoning traces and the quantizer is learned.
- **`EvaluatingQuantizedLLMs.md`**: GSM8K at W2 is 0.00 to 1.90 for LLaMA2 under RTN and AWQ. The C4 rows here (GSM8K 14.48 at W1.58, 16.48 at W2) are the same kind of failure; the AYOT rows (61.56, 68.39) are far above anything in that note at 2 bits.
- **`BiLLM.md`**, **`GPTQ.md`**: earlier 1-bit and ternary PTQ results are judged by perplexity and multiple-choice accuracy only. Table 8 row 1 shows why that is not enough.
- **`ScaleSensitivity.md`**: on a symmetric grid W2 is ternary, the relative-scale curvature is highest there (1.01 vs 0.182 at W4), and per-channel GPTQ with C4 calibration is badly degraded. CAT-Q learning $\alpha$ and $\Delta$ per group is consistent with scale being the critical parameter at ternary precision.
- **`BF16Tradeoffs.md`**: W4A16 GPTQ keeps 93.5% to 99.5% on DeepSeek-R1-Distill reasoning benchmarks. The W4A16 rows here agree: Math-500 keeps 95.9% with C4 and 98.1% with AYOT (mine).
- **`AdaRound.md`**: CAT-Q's time-sharpened tanh is temperature-style annealing of a soft quantizer. AdaRound found plain temperature annealing worse and noisier than an explicit regulariser (65.22 ± 0.67 vs 66.56 ± 0.12). Whether that holds for CAT-Q is untested here.
- **`BrokenOnArrival.md`**: uncalibrated low-bit llama.cpp builds can be non-functional on code tasks. Table E reports speed and memory for such builds with no accuracy.
- **`QuantizationSurvey.md`** names RECAP (historical context in calibration for reasoning models) and OnQ (distillation on the quantized model's own trajectories) as neighbouring ideas. AYOT uses the FP model's trajectories.

## Open questions and research hooks

1. **Format or content?** Calibrate Qwen3-4B on (a) its own traces, (b) its own traces with think tags stripped or altered, (c) stronger-LLM traces rewrapped in the exact Qwen3 template and length-matched, (d) its own traces with sentences shuffled, (e) only correct versus only incorrect self-answers. If (c) closes most of the 25.54-point gap, the effect is format.
2. **Match real tokens.** Rerun Table 4 with equal non-padding token counts and equal length histograms across schemes.
3. **Matched-step control at scale.** Extend Table 3 to 4M, 8M and 16M at a fixed 40,960 steps, and run 256K for 40,960 steps. This separates data diversity from step count where the paper's headline numbers live.
4. **On-policy calibration for the student.** Inference visits the quantized model's own rollouts. Test iterated calibration: generate with the partly ternarized model, take FP targets on those contexts, repeat.
5. **Does AYOT help other quantizers?** GPTQ, AWQ, OmniQuant, AQLM or QuIP# at 2 bits on the same five tasks, C4 versus AYOT. FragCal predicts a response from iterative methods and little from single-pass ones.
6. **How much of the collapse is a stopping failure?** Rescore all Table 4 outputs with first-boxed-answer extraction and a forced stop; measure end-of-sequence probability, repetition rate and tag well-formedness.
7. **Length versus count at fixed tokens.** 512 × 8192, 1024 × 4096, 2048 × 2048 at 4M tokens. Table F suggests matching the calibration length to the test context (Omni-MATH averages 7013.57).
8. **Which positions carry the gain?** Restrict the reconstruction loss to question tokens, trace tokens, or answer tokens.
9. **Mixture as a variable.** Sweep the generic share from 0 to 50%. G + MC already restores perplexity and commonsense at no reasoning cost in Table 8; find the smallest share that does, and explain the drop when task-specific data is added.
10. **Why do MoE models keep less, mostly on code?** [FROM MEMORY] Qwen3 MoE routes each token to 8 of 128 experts, so each expert sees a small part of 4M tokens. Count calibration tokens per expert; scale the budget until per-expert coverage matches a dense model; check whether routing shifts once experts are ternary.
11. **Seeds.** Three to five calibration draws for Qwen3-4B at the default setting would say whether the one-to-three point differences in Tables 6 and 8 are real.
12. **A cheap collapse detector.** The C4-calibrated model has perplexity 26.40 and 0.00 on Math-500. Find a proxy that predicts generation collapse, for example KL to the teacher along long self-generated rollouts.
13. **Scaling law.** The mean rises about 3.2 points per doubling from 4M to 16M (mine). Does it continue to 64M or 256M, and where does the cost meet a short distillation run with weights unfrozen?
14. **Higher bits, single-pass methods.** Repeat the W3 and W4 comparison with GPTQ and AWQ on these tasks to settle the conflict with [26] and [69].
15. **Activations.** W1.58A8 would match BitNet's setting [FROM MEMORY] and test whether self-generated traces also stabilise activation ranges.

## Reproducibility

- **Code**: a repository URL is announced as "will be available" (p.1). No release is stated.
- **Given (App. C, p.16; p.6)**: 2048 samples; 2048 tokens each, truncated or padded; 1024 MetaMathQA + 1024 OpenCodeInstruct, randomly sampled; responses generated by the model being quantized; 60 epochs; batch size 3; group size 128; $\mu$ discarded at reconstruction; MoE routers in full precision; one-eighth replacement for task-specific data; all other settings "follow CAT-Q [47]".
- **Not given**: seeds; the sampling procedure; generation settings and prompt template for the traces; evaluation harness, decoding and answer extraction; every CAT-Q hyperparameter ($s$, loss, optimizer, learning rates, window, initialisation); SliderQuant settings at W2 and W4; the generic share in the Table 8 mixtures; the sample count at 4096 tokens; hardware, llama.cpp version and conversion procedure for Table E.
- **Data**: all source datasets are public. The self-generated calibration sets and the DeepSeek-R1-671B traces are not stated as released.
- **Runtime**: Table D, 4 to 240 hours on 8 × A100-80G at the default budget. Nothing for other budgets.
- **Verdict**: the AYOT data recipe is simple enough to rebuild. The quantizer, the evaluation protocol and the reported numbers cannot be reproduced from this PDF alone.

## Verification log

Independent check by a second reader, 2026-12-25, against the page-marked text and all nine rendered three-page chunks (26 pages, appendices included). Eq. 1, Eq. 2, every table and every figure were read on the rendered pages.

### What was checked

About 890 claims.

- 483 transcribed cells: every number in the note's copies of Tables 1-8, Tables A-G and the Figure 1 bar labels, compared cell by cell with the rendered pages. No transcription error.
- About 155 derived "(mine)" values, recomputed by script: row means, shares kept, differences, ratios, step and token counts, the 90.52% / 8.97 / 1,000,000× arithmetic, and the test of which printed accuracies can be single-run fractions. All figures reproduce. One conclusion drawn from them was wrong (correction 1).
- About 250 statements: 41 quotations checked word for word; page, table, figure and equation references; models, bit widths, calibration set and size, baselines; both equations symbol by symbol; derivations (a)-(e) reworked by hand; every statement of what the authors claim; every "not stated" claim, searched for in the text; the descriptions of Figures 2, 3 and A-H; each limitation, for fairness.
- [FROM MEMORY] audit: seven tagged items, eight with the one added here. All concern things outside the PDF. Two deliberately disagree with labels the paper prints (BitNet as "W1.58A16" in Table 1, "Q2_K_M" in Table E) and say so. One untagged piece of outside knowledge was found (correction 12).
- Ledger `ptq/research_notes/ledger/ReasoningPTQ.csv`: present, parses as one row with the eight columns of `AWQ.csv`, and agrees with the read coverage above (26 pages, 1-26, appendices A-H, Figure 4 curve values not read off). Left unchanged.

### Corrections

| # | Location | The note said | The paper says | Page |
|---|---|---|---|---|
| 1 | Results, Table 1 bullets | "Omni-MATH is the weakest task everywhere: 43.1% to 68.1% of FP16 kept" | Qwen3-1.7B: Math-500 38.60 of 90.80 (42.5% kept), Omni-MATH 12.23 of 27.76 (44.1%). Omni-MATH keeps least in seven of eight models. It is the lowest column in absolute accuracy in every row | p.6 |
| 2 | Experimental setup, Bit widths | "W2A16 and W4A16 appear only in Table 5" | Table E also has rows labelled "W4A16 (Q4_K_M)" and "W2A16 (Q2_K_M)" | p.18 |
| 3 | Qualitative samples; limitation 4, Format | Two think blocks under stronger-LLM calibration in Figure 3 and Figures C, F, H; "four of the nine examples" | Figure G's stronger-LLM panel also has two think blocks, both non-empty: five of nine | p.25 |
| 4 | Table 6 bullets | "Whether the 4096 runs use 1024 samples (4M tokens) or 2048 samples (8M tokens) is not stated" | Caption: task-specific data is swapped in "while keeping total budget fixed at 4M tokens". Read literally this covers the task-specific 4096 row. The plain 4096 row is not covered | p.9 |
| 5 | Experimental setup, Calibration data | "How the budget is varied is not stated" | Table 3 caption: "different calibration set sizes and training iterations"; paragraph heading "Calibration Set Size vs. Quantization Budget". The sample count is what varies | pp.7-8 |
| 6 | Core problem, diagnosis | Robustness to calibration data "does not hold at ternary precision" | "it is less effective in the case of ternary quantization" | p.3 |
| 7 | Limitation 11 | "Every quantizer hyperparameter is deferred to CAT-Q [47]" | App. C gives group size 128, 60 epochs and batch size 3; "Other implementation details follow CAT-Q [47]" | p.16 |
| 8 | Experimental setup, Baselines | "No third-party PTQ method is evaluated" | Table E profiles llama.cpp Q4_K_M and Q2_K_M builds ("standard 4-bit and 2-bit baselines") for memory and throughput. None is evaluated for accuracy | pp.17-18 |
| 9 | Limitation 9 | "No memory" | Table E reports CPU and GPU memory of the deployed files. What is missing is the memory of the ternarization run | p.18 |
| 10 | Mathematics, assumptions | One $(\mu,\alpha,\Delta)$ per weight group, given as fact | "learns group-wise scaling factors and weight thresholds"; the granularity of $\mu$ is not stated | pp.2-3, p.16 |
| 11 | Limitation 5 (softened) | Heading "Token budget is not isolated in Table 2", with no credit to the authors | The authors raise the concern themselves ("that this gain might be due solely to more iterations") and run Table 3 as a matched-iteration control, up to 2M tokens | pp.7-8 |
| 12 | Limitation 10 | Table E's 4-bit and 2-bit rows "are llama.cpp k-quant builds" (outside knowledge, untagged) | Only the labels "W4A16 (Q4_K_M)" and "W2A16 (Q2_K_M)" and the phrase "standard 4-bit and 2-bit baselines" | pp.17-18 |

### Added

1. Core problem: CAT-Q's earlier evaluation was limited to commonsense reasoning (p.3).
2. Mathematics: the paper's unsupported claim that dropping $\mu$ improves performance (p.4).
3. Table 1 bullets: the best ternary model on all five tasks is DeepSeek-R1-Distill-Llama-70B, not a Qwen3 model.
4. Table E: rough bits per parameter from the printed memory figures (mine).
5. Table 6: the 4096-token row compared with Table 2's 8M row, in case the run used 8M tokens.
6. Qualitative samples: domain-specific panels without any think block; all nine AYOT panels well-formed.
7. Limitation 1: a [FROM MEMORY] doubt about the source of BitNet's MBPP+ value.
8. Limitation 3: rounding against truncation (25 values off under rounding alone), size of the misses, Omni-MATH, and the ternary commonsense entries of Table B (13 of 20 off, the FP16 row exact).
9. Limitation 4: prior self-generated calibration data [67] is cited and not run as a baseline (p.10).
10. Limitation 6: the paper is open that ProofWriter needs task-specific data (p.9).
11. Limitation 8: "Qwen and Llama families" rests on one Llama-based model (p.6).
12. Limitation 10: Table E's own memory figure puts the "W2A16" build near 3 bits.
13. Internal inconsistencies: Table 8's caption promises an average the table does not print (p.9).
14. Internal inconsistencies: [33] is cited as both static and learning-based (p.2).
15. Relation to other work: `SelfCalibration.md`, the project note on reference [67].

### Could not verify

- The four BitNet b1.58 2B4T numbers and its activation bit width. They come from [40], which is not in the PDF, and no web source was used.
- Anything inside CAT-Q [47] or SliderQuant [25]: sharpness $s$, loss, window, optimizer, initialisation. The algorithm reconstruction and derivations (a)-(e) rest on Eq. 2 and the surrounding text alone. The derivations are correct as mathematics; whether the implementation matches them is unknown.
- Why 25 printed accuracies on the four generation benchmarks, and 13 of the 20 ternary commonsense entries in Table B, are not rounded single-run fractions. Repeated runs, a different evaluation pipeline and transcription slips all fit; the PDF does not say.
- The [FROM MEMORY] items: TWN and BitNet threshold rules, MetaMathQA's sources, llama.cpp's TQ1_0, TQ2_0 and Q2_K layouts, Qwen3 MoE routing, [40]'s table. None can be checked offline.
- Figure 4 point values. They can only be read by eye; by eye they agree with Table 2, including the GSM8K and Math-500 curves crossing near 2M.
- Statements about other project notes. These are outside the paper and were only spot-checked: 26 facts were searched for in `FragCal.md`, `CalibrationOutliers.md`, `ZipCal.md`, `LLM-QAT-verified.md`, `OmniQuant.md`, `AQLM.md`, `TaskStratifiedScaling.md`, `ScaleSensitivity.md`, `BF16Tradeoffs.md`, `AdaRound.md`, `BrokenOnArrival.md` and `QuantizationSurvey.md`, and the numbers searched for were all found there. The sentences on `EvaluatingQuantizedLLMs.md`, `BiLLM.md` and `GPTQ.md` were not checked beyond one matching table row.

### Verdict

Sound after fixes. The transcription is clean. The twelve corrections are one wrong derived conclusion, one undercount in the figures, and ten overstatements or imprecise wordings. None changes the note's reading of the paper.
