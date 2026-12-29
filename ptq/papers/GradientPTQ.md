# Gradient-Based Post-Training Quantization: Challenging the Status Quo

- **Title check (p.1)**: the title printed on page 1 is the heading above. It matches the paper named in the task (arXiv 2308.07662) and the filename `GradientPTQ.pdf`.
- **PDF**: `ptq/inbox/pdf/GradientPTQ.pdf` (10 pages)
- **Authors (p.1)**: Edouard Yvinec (1, 2), Arnaud Dapogny (2), Kevin Bailly (1, 2)
- **Affiliations (p.1)**: 1 Sorbonne Université, CNRS, ISIR, Paris, France; 2 Datakalab, Paris, France
- **Venue / status (p.1)**: no venue is printed. A footnote on the first page marks the paper as a pre-print.
- **arXiv stamp (p.1 margin)**: arXiv:2308.07662v1 [cs.LG], 15 Aug 2023
- **Code**: none. No repository or project URL appears on any of the 10 pages; the only URLs are inside reference entries (p.8).
- **Acronym warning**: in this paper "GPTQ" means *gradient-based post-training quantization*, the AdaRound / BRECQ / QDrop / PD-Quant family that learns the rounding of each weight by gradient descent on a small calibration set (pp.1-2). It is **not** the GPTQ of Frantar et al. (`GPTQ.md`), which this paper does not cite (reference list, pp.8-9). This note writes **GB-PTQ** for the paper's "GPTQ" and keeps "GPTQ" for Frantar et al.
- **Scope warning for an LLM project**: there is no language-model experiment. Every number is ImageNet classification accuracy on ResNet 50, MobileNet v2 or ViT b16 (Sec. 2, p.2). LLMs appear only as motivation (abstract, p.1; p.2) and in the limitations (pp.7-8). No perplexity, no sequence length, no KV cache.

## Read coverage

- 10 pages. Read in full: pp.1-8 (Sections 1-5, Tables 1-10, Figure 1, the limitations ending at the top of p.8) and p.10 (Appendices A and B). Skimmed: the reference list, pp.8-9, checked for specific entries (NUPES, PowerQuant, torchvision) and for the absence of GPTQ, AWQ and SmoothQuant.
- Read three ways. (1) The page-marked text `ptq/inbox/text/GradientPTQ.txt`. (2) All four rendered PDF chunks (pp.1-3, 4-6, 7-9, 10), so every equation, every table and the one figure were seen as typeset. (3) A read-only scan of the content streams of `ptq/inbox/pdf/GradientPTQ.pdf` itself, used to confirm the page count and the page-1 title, to re-extract the table numbers independently, to establish which table cells are set in the bold font, and to recover the bracket glyphs of Eqs. 2, 3, 9 and of the bit-width formula, which the text extraction drops.
- Every number in Tables 1-9 agrees across the three readings. In Table 10 the baseline, gain and fp32 values agree across all three; the post-recipe values agree between text and page image and equal baseline plus gain. Bold marks are taken from the font of each cell in the PDF, not judged by eye.
- Not recoverable: Figure 1 (p.7) prints no values, only bars on a logarithmic axis. I take no number from it. The only duration stated in the prose is the one for ViT h14 (p.7).
- Absent from the PDF: code, learning rates, seeds, per-cell standard deviations, and the definitions of several quantities the experiments depend on (listed under Reproducibility).
- No text addressed to an automated reader was found in the PDF.
- [FROM MEMORY] marks anything that is not in the PDF. Items labelled "mine" are my own derivations, checks and arithmetic on the printed numbers.

## Core problem

GB-PTQ is placed between two extremes (pp.1-2): data-free quantization, which is cheap but loses too much at high compression, and QAT, which is accurate but adds heavy training cost (up to 10 times the time and compute for binary networks, p.1). GB-PTQ learns, on about a thousand calibration examples, whether each weight rounds up or down, one layer or block at a time (pp.1-2).

What the paper says is wrong: the GB-PTQ recipe was fixed by AdaRound and inherited with little scrutiny. The defaults are an l2 reconstruction loss, Adam, a rounding variable confined to [0;1], un-augmented in-distribution calibration data, one bit-width for all layers except the first and last, every weight optimised, biases left alone (Sec. 2, pp.2-3; the bias default is stated in Sec. 3.6, p.5). Under those defaults the paper's own W4/A4 baselines sit far below full precision: AdaRound reaches 61.318 on ResNet 50 against 76.150, and 31.256 on ViT b16 against 80.978 (Table 10, p.7).

The claimed fix is a recipe, not a new algorithm. One design choice at a time is perturbed on AdaRound and BrecQ, and each is filed as:

- does not matter, leave it alone: selecting weights by ambiguity or by magnitude, feature augmentation, the calibration distribution (Secs. 3.2-3.5);
- matters, keep the default: l2 loss, no bias learning (Secs. 3.1, 3.6);
- matters, change it: Adam to Adamax (Sec. 3.7); let the rounding variable range over all reals with a soft rounding, which also makes non-uniform grids usable (Sec. 3.8); assign per-neuron bit-widths from gradient statistics (Sec. 3.9).

Applied together (Sec. 4, p.7) the recipe raises all nine method-by-model cells of Table 10, by +0.623 to +6.819 points. The paper presents this as a step toward scalable quantization of large models, LLMs included (abstract, p.1; p.7), but tests none.

## Mathematics

The paper proves nothing and derives little. Its formal content is the reconstruction objective, the layer parametrisation, a memory count, the bit-allocation rule and two appendix sketches. Bracket notation changes between pages: on p.3 $\lceil\cdot\rfloor$ is round-to-nearest and $\lfloor\cdot\rfloor$ is floor; on p.6 $\lfloor\cdot\rceil$ is defined as rounding toward zero; on p.10 $\lfloor\cdot\rceil$ is used, without definition, for ordinary rounding. Each equation below keeps its printed brackets.

### Objective (Sec. 2, pp.2-3)

A trained network $F$ has $L$ layers $(f_l)$ with weights $(W_l)$. GB-PTQ splits it into groups $B_1,\dots,B_N$ optimised one after another: $B_i=f_l$ and $N=L$ for AdaRound; bottleneck or transformer blocks for BrecQ (p.2). $X$ is the raw input of block $B_n$, in-distribution and un-augmented (p.2):

$$\min_{\epsilon}\ \mathbb{E}_X\Big[\big\|B_n(X)-B_n^{Q}\big\|_2\Big] \tag{1}$$

As printed (p.3), $B_n^Q$ carries no argument (read $B_n^Q(X)$) and the norm is not squared. Eq. 1 uses one $X$ for both branches. The limitations add that a layer is optimised on the inputs it will see at test time, that is, the outputs of the already-quantized prefix (p.7). Whether the full-precision target is computed from full-precision-prefix features, as in AdaRound's asymmetric form, is not stated.

### Layer parametrisation (Eq. 2, p.3)

$$f_l^{Q}(X)=\left\lceil\frac{X}{s_X}\right\rfloor s_X\times\left(\left\lfloor\frac{W_l}{s_{W_l}}\right\rfloor+\epsilon\right)s_{W_l} \tag{2}$$

- $\lceil\cdot\rfloor$ rounds to nearest and $\lfloor\cdot\rfloor$ floors (p.3). The layer input is quantized by plain rounding; only the weights carry a learnable $\epsilon$.
- $s_X$ and $s_{W_l}$ are never defined. I read them as activation and weight step sizes. How they are fitted is not stated. Eq. 2 shows no clipping to the $b$-bit range and no zero-point.
- Initialisation (p.3): $\epsilon$ is chosen so that $\big(\lfloor W_l/s_{W_l}\rfloor+\epsilon\big)\,s_{W_l}=W_l$. Mine: this is $\epsilon_0=W_l/s_{W_l}-\lfloor W_l/s_{W_l}\rfloor\in[0,1)$, the fractional part, so the optimisation starts from the full-precision weights applied to quantized inputs.
- Constraint (p.3): $\epsilon\in[0;1]$ as in AdaRound, justified as keeping weights near their original values and limiting overfitting. The authors themselves call it debatable for non-uniform grids.
- Mine: once hardened to $\epsilon\in\{0,1\}$ each weight is $s(\lfloor W/s\rfloor+\epsilon)$, its floor or ceil neighbour, so a layer has $2^{\#W_l}$ candidate roundings.
- Not in the PDF: AdaRound's rectified-sigmoid parametrisation and the regulariser that pushes $\epsilon$ to $\{0,1\}$. They are in `AdaRound.md` (Eqs. 21-25 of that paper). Whether the runs here use them is not stated.
- The authors note that Eq. 2 takes into account neither the rounding error of each weight (its ambiguity) nor its magnitude (p.3). Sections 3.4 and 3.5 test whether using either helps.
- The sentence that introduces $\epsilon$ on p.3 breaks off mid-clause in the PDF, so the intended scope of the rounding variable is not fully recoverable from that passage.

### Memory footprint (p.3)

$$\#X\times 32\;+\;2\times\#W_l$$

$\#A$ is the number of scalars in $A$, 32 is the batch size, and the factor 2 counts $W_l$ and $\epsilon$. Mine: optimizer state is left out. [FROM MEMORY] Adam and Adamax each keep two extra buffers per learnable scalar, which adds another $2\times\#W_l$.

### Quantities given in words only (Secs. 3.1-3.7)

- **Loss alternatives (Sec. 3.1, p.3)**: l1, cosine dissimilarity, KL divergence, l2. No formulas. How a feature map is turned into a distribution for the KL term is not said.
- **Feature augmentation (Sec. 3.2, p.3)**: dropout, mix-up, cut-out and noise applied to intermediate features, described as a finer-grained QDrop that drops the quantization of some features instead of whole layers. No rates or noise levels.
- **Weight ambiguity (Sec. 3.4, p.4)**: the distance between the scaled weight and its rounded value. As a formula (mine): $a(w)=\big|\,w/s_W-\lceil w/s_W\rfloor\,\big|\in[0,\tfrac12]$. A mask lets only the most ambiguous (or only the least ambiguous) weights be optimised and freezes the rest (p.4). What value the frozen weights take is not stated.
- **Magnitude mask (Sec. 3.5, p.5)**: the same with weights ranked by magnitude.
- **Bias (Sec. 3.6, p.5)**: a learned $\epsilon_b\in\,]-\alpha|b|;\alpha|b|[$, with $\alpha=0$ the baseline. Mine: presumably the bias becomes $b+\epsilon_b$. How the open interval is enforced is not stated.
- **Optimizer (Sec. 3.7, p.5)**: AdaMax normalises by the infinity norm of past gradients where Adam uses their L2 norm. [FROM MEMORY] (Kingma and Ba 2015) $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $u_t=\max(\beta_2u_{t-1},|g_t|)$, $\theta_t=\theta_{t-1}-\frac{\alpha}{1-\beta_1^t}\frac{m_t}{u_t}$. Mine: $|m_t/u_t|$ stays at about 1 or below for the default betas, so each step is bounded by roughly the learning rate, close to a sign update.

### Unbounded rounding variable and non-uniform grids (Sec. 3.8, pp.5-6)

The argument is verbal. Optimising $\epsilon\in[0;1]$ assumes that a small change of $\epsilon$ changes the information by the same amount whatever the weight's magnitude. That holds on a uniform grid and fails on a non-uniform one (p.5). NUPES's answer for power quantization is to optimise $\epsilon\in\mathbb{R}$ with a soft approximation of rounding (Gong et al. 2019) whose steepness is a parameter $\beta$ (p.5). Values used: $\beta=20$ for power, 30 for low-bit float, 50 for log; the best value lies between 20 and 50, and 50 is said to be near-optimal as a default; the less uniform the grid, the steeper the approximation should be (p.6).

No formula is printed for the soft rounding or for any of the three non-uniform grids (log, 4-bit float, power).

Mine, the step the paper skips. Write a grid as $w=g(k)$ for an integer code $k$. One unit of $\epsilon$ moves the weight by $g(k+1)-g(k)\approx g'(k)$: a constant $s$ on the uniform grid $g(k)=sk$; $2^{k}=|w|$ on the logarithmic grid $g(k)=2^{k}$; $\tfrac{s}{a}(sk)^{1/a-1}$ on the power grid $g(k)=(sk)^{1/a}$. A fixed interval for $\epsilon$ therefore gives small and large weights very different freedom in weight space.

Mine: this does not by itself explain why bounded $\epsilon$ collapses to chance on the log grid (Table 8). On any grid $\epsilon\in[0;1]$ still reaches both neighbours of every weight. The collapse looks more like an optimisation or initialisation failure of the bounded variant than a search-space limit. The paper does not investigate.

[FROM MEMORY] Differentiable soft quantization (Gong et al. 2019) replaces the staircase, inside each quantization interval $P_i$ with midpoint $m_i$ and width $\Delta$, by $\varphi(x)=\tanh\!\big(k(x-m_i)\big)/\tanh(0.5k\Delta)$; a larger $k$ is closer to hard rounding. Here $\beta$ would play the role of $k$. [FROM MEMORY] PowerQuant quantizes $\mathrm{sign}(w)|w|^{a}$ uniformly and inverts with the power $1/a$.

### Appendix A (p.10): why the box $[0;1]$ can be too small

The appendix title prints "QPTQ" for GPTQ. Setting: $W\in\mathbb{R}^{n\times m}$, $X\in\mathbb{R}^{m}$, activation $\sigma$. Simulated quantized inference:

$$\left(\left\lfloor\frac{W}{s_W}\right\rceil\times\left\lfloor\frac{X}{s_X}\right\rceil\right)_i=\sum_j\left(\left\lfloor\frac{W}{s_W}\right\rceil\right)_{i,j}\times\left(\left\lfloor\frac{X}{s_X}\right\rceil\right)_j \tag{3}$$

Assumption: all scales equal 1. Then

$$\big(\lfloor W\rceil\times\lfloor X\rceil\big)_i=\sum_j\big(\lfloor W\rceil\big)_{i,j}\times\big(\lfloor X\rceil\big)_j \tag{4}$$

$$\mathcal{L}_{\text{adaround}}(W,X)=\big\|\sigma(W\times X)-\sigma\big(\lfloor W\rceil\times\lfloor X\rceil\big)\big\| \tag{5}$$

With $W=\lfloor W\rfloor+\epsilon_W$ and $X=\lfloor X\rfloor+\epsilon_X$ (floor brackets here), the error of the product is

$$\epsilon_{W\times X}=\epsilon_W\times\lfloor X\rfloor+\lfloor W\rfloor\times\epsilon_X+\epsilon_W\times\epsilon_X \tag{6}$$

Derivation (mine; Eq. 6 is stated without steps): $WX=(\lfloor W\rfloor+\epsilon_W)(\lfloor X\rfloor+\epsilon_X)=\lfloor W\rfloor\lfloor X\rfloor+\epsilon_W\lfloor X\rfloor+\lfloor W\rfloor\epsilon_X+\epsilon_W\epsilon_X$; subtracting $\lfloor W\rfloor\lfloor X\rfloor$ leaves Eq. 6. It is exact when the quantized product uses the same floors. The appendix writes that product with rounding brackets, so the identity as printed mixes two conventions.

Claim (p.10): the box $\epsilon_W\in[0;1]^{n\times m}$ always contains an optimum of Eq. 5 if and only if $n=m=1$. Example with $n=1$, $m=2$:

$$(4.1\ \ 3.2)\times\begin{pmatrix}6.4\\2.4\end{pmatrix}=33.92 \tag{7}$$

$$(5\ \ 2)\times\begin{pmatrix}6\\2\end{pmatrix}=34 \tag{8}$$

which needs $\epsilon_W=(1\ \ {-1})\notin[0;1]^{n\times m}$, the inputs being rounded as usual.

Checks (all mine):

1. Arithmetic holds: $4.1\cdot6.4+3.2\cdot2.4=26.24+7.68=33.92$ and $5\cdot6+2\cdot2=34$, an error of 0.08.
2. Inside the box, with floors (4, 3), the four corners give 30, 36, 32 and 38. The best is 32, an error of 1.92. So the example does show the box excluding a better rounding.
3. The appendix calls (5, 2) the only solution. It is not: $6a+2b=34$ also holds for (4, 5) and (6, −1). (5, 2) is the solution nearest to $W$.
4. The "if" half of the claim fails once inputs are rounded. Scalar case $W=10.1$, $X=1.4$: $WX=14.14$, the rounded input is 1, the best integer weight is 14, so $\epsilon_W=4$; the box allows only 10 or 11 (errors 4.14 and 3.14).
5. The example has one input vector and two weights, so it is under-determined. Even with unrounded inputs, (3, 6) gives $3\cdot6.4+6\cdot2.4=33.6$ (error 0.32) against 32.8 (error 1.12) for the best in-box choice (4, 3). Fitting one sample by moving far from $W$ is the overfitting the box guards against. Over a calibration set the cost is $\Delta W\,\mathbb{E}[xx^\top]\,\Delta W^\top$ (`AdaRound.md`, Eq. 19 of that paper), which punishes large moves in every direction the data spans. The appendix motivates a larger search space; it does not establish that one helps on a real calibration set.

### Mixed precision (Sec. 3.9, p.6)

For each neuron $n_i$ a gradient $g_i$ taken with respect to the model outputs serves as a sensitivity estimate. With $\mu$, $\sigma$ the mean and standard deviation of the $g_i$ and $b$ the target average bit-width:

$$b_i=b+\left\lfloor\frac{g_i-\mu}{\sigma}\right\rceil$$

Here $\lfloor\cdot\rceil$ rounds toward zero; the printed examples are 0.9 to 0, −0.9 to 0 and 2.1 to 2 (p.6). The $b_i$ are then normalised so that their average equals $b$ exactly (p.6).

Not specified: what $g_i$ is exactly (gradient of which scalar, with respect to the neuron's activation or its weights, how it is aggregated over calibration samples, signed or absolute); the population over which $\mu$ and $\sigma$ are taken (the introduction says bit-widths are assigned across the whole network, p.2); the normalisation rule; any clamp on $b_i$; whether the bit-width covers the neuron's weights only or its activation too; whether the average is over neurons or weighted by parameter count.

Mine: if the $g_i$ were Gaussian, the offset would be 0 for 68.3% of neurons ($|z|<1$), $\pm1$ for 13.6% on each side, $\pm2$ for 2.1% on each side, and larger for the remaining 0.3%; by symmetry the average would already be $b$. Gradient magnitudes are more likely skewed and heavy-tailed, in which case the truncated z-scores do not average to zero and the unspecified normalisation does real work. With $b=4$ a neuron at $z\le-4$ would get zero or negative bits before normalisation, and nothing bounds the high side.

### Appendix B (p.10): learned rounding for activations (sketch only)

A layer $W\times X$ is simulated in research code as

$$Q^{-1}(\hat W\times\hat X)=(s_Ws_X)\times\hat W\times\left\lfloor\frac{X}{s_X}\right\rceil \tag{9}$$

with $s_W$, $s_X$ held in 16- or 32-bit floating point. In an inference engine the scale product becomes an integer multiplier followed by a bit-shift, and the next layer receives an already-quantized input:

$$Q^{-1}(\hat W\times\hat X)=2^{-e}M\times\hat W\times\hat X \tag{10}$$

To encode rounding up versus down on activations, an additive binary mask $\mathcal{M}$ is proposed:

$$Q^{-1}(\hat W\times\hat X)=2^{-e}M\times\hat W\times\hat X+\mathcal{M} \tag{11}$$

The text describes this as a bias with the shape of the inputs, costing one binary value per activation element (p.10). $M$ and $e$ are not defined; I read $s_Ws_X\approx2^{-e}M$. Mine: a fixed 0/1 offset per position turns floor into ceil at that position for every input, so it is a static per-position bias, not an input-dependent decision, and it presumes a fixed activation shape. No experiment accompanies it.

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 2 (pp.2-3), Secs. 3.7-3.9 (pp.5-6), Sec. 4 (p.7) and the limitations (p.7):

```
inputs: FP model (torchvision), 1024 ImageNet-train images, target setting (W4/A4 or W4/A8)

# step 0, new in this paper (Sec. 3.9): per-neuron bit-widths
g_i <- gradient-based sensitivity of each neuron n_i            # exact definition not given
b_i <- b + trunc((g_i - mean(g)) / std(g))                      # trunc = round toward zero
b_i <- renormalise so that mean(b_i) == b                       # rule not given

# step 1: sequential reconstruction, first group to last (p.2, p.7)
for group B_n in order:      # one layer (AdaRound) or one bottleneck / transformer block (BrecQ)
    X   <- inputs of B_n produced by the already-quantized prefix (p.7)
    eps <- frac(W / s_W)     # so that (floor(W/s_W) + eps) * s_W == W at the start (p.3)
    repeat 10K times, batch 32:
        loss <- || B_n(X) - B_n^Q(X) ||_2                       # Eq. 1; l2 kept (Sec. 3.1)
        step on eps with Adamax, default hyper-parameters       # Sec. 3.7 (baseline: Adam)
        # eps unconstrained, soft rounding of steepness beta    # Sec. 3.8 (baseline: eps in [0;1])
    harden the rounding
    # by recommendation, NOT done: weight masks (3.4, 3.5), feature augmentation (3.2),
    # non-standard calibration data (3.3), learning the biases (3.6; usual bias correction only)
```

Cost, as far as the paper gives it:

- **Iterations**: 10K with batch 32 over 1024 examples (p.2). The paper does not say whether that is per group or in total; following AdaRound it is per group (my reading). Per group that is 320,000 sample passes, or 312.5 passes over the calibration set (mine).
- **Memory**: $\#X\times32+2\times\#W_l$ (p.3), optimizer state excluded.
- **Wall-clock**: Figure 1 (p.7) plots minutes for 10K steps on one A100 with all data preloaded on the GPU, for ResNet 18/34/50/101/152 and ViT b16/b32/l16/l32/h14. No values are printed. The prose says the duration already exceeds 10 hours for ViT h14, a model it sizes at 600M parameters (p.7).
- **Mixed precision**: adds 3.2% processing time on average (p.6). The introduction describes it as coming at practically no computational cost (p.2).
- No asymptotic complexity is stated.

## Experimental setup

- **Task and metric**: ImageNet classification (p.2). Accuracy in percent; the paper never says top-1, I assume it.
- **Models**: ResNet 50, MobileNet v2, ViT b16 from torchvision (p.2 and all tables). Figure 1 also times ResNet 18/34/101/152 and ViT b32/l16/l32/h14 (p.7); no accuracy is reported for those.
- **Bit-widths**: W4/A4 for ResNet 50 and ViT b16, W4/A8 for MobileNet v2 (Table 4 caption, p.4; Table 10 row labels, p.7). The captions of Tables 1, 2, 3, 5, 7 and 8 say they reuse the Table 4 setting; Tables 6 and 9 do not say, but their baseline cells are the same numbers. No table covers any other bit-width; one W4/A8 ResNet result is mentioned in prose only (p.4).
- **Tensors quantized**: weights and layer inputs, per Eq. 2 (p.3). Activation rounding is fixed, never learned (p.7). KV cache: not applicable.
- **Granularity**: not stated. Nothing on per-tensor versus per-channel scales, symmetric versus asymmetric grids, or how scales are fitted. For the first and last layers the text says GB-PTQ traditionally treats them differently (p.2) and uses a W8/A8 first layer as an example in the limitations (p.7), but never says what its own runs do.
- **Calibration**: 1024 examples, batch 32, 10K iterations, following AdaRound (p.2). The data are un-augmented samples of the ImageNet training set (pp.2-3; the ImNet (train) column of Table 3 equals the baseline in every row). A second calibration set of unstated size and source was used to tune the two mask percentages (pp.4-5).
- **Calibration sets compared (Table 3 caption, p.4)**: a subset of the ImageNet evaluation set, the training set, natural adversarial examples (Hendrycks et al. 2021), out-of-distribution images (Srivastava et al. 2022, whose title names ImageNet-O, p.8), MNIST rescaled to 224 × 224, white noise.
- **Methods perturbed**: AdaRound (layer-wise) and BrecQ (block-wise) in Tables 1-7 and 9; NUPES only in Table 10. Table 8 carries no method label; its uniform, bounded column equals the AdaRound baselines, so I read it as AdaRound (mine).
- **Where baseline numbers come from**: the paper does not say. No published number is quoted for AdaRound, BrecQ or NUPES. Since the same baseline cells recur in every ablation they must be the authors' own runs (mine). Full-precision references are 76.150, 72.074 and 80.978 (Table 10, p.7).
- **Repeats**: 8 runs per result (p.2). Table 10 says 10 runs with every standard deviation below 0.5% accuracy (p.7). No per-cell deviation is printed anywhere, and what varies between runs is not stated.
- **Hardware and software**: one A100 GPU; Torch and torchvision (p.2).

## Results

Accuracy in percent. Bold marks improvements over the baseline, as in the PDF.

**Table 1 (p.3): reconstruction loss.**

| Method | Architecture | l1 | cosine | KL | baseline: l2 |
|---|---|---|---|---|---|
| AdaRound | ResNet 50 | 42.716 | 16.398 | 59.738 | 61.318 |
| AdaRound | MobileNet v2 | **65.630** | 0.100 | 0.100 | 65.314 |
| AdaRound | ViT b16 | **34.460** | 0.100 | **38.714** | 31.256 |
| BrecQ | ResNet 50 | 46.586 | 25.864 | 60.818 | 63.644 |
| BrecQ | MobileNet v2 | 49.932 | 0.100 | 0.100 | 50.130 |
| BrecQ | ViT b16 | 57.400 | 0.100 | **60.524** | 57.952 |

Authors' reading (p.3): l2 is the most consistent; l1 and KL can win, mostly on ViT, but are unreliable, notably on ResNet 50. Mine: l2 is best in three of six rows and is the only loss that never collapses. 0.100 is chance level for 1000 classes.

**Table 2 (p.3): augmentation of intermediate features.** No baseline column is printed; the baselines are the l2 column of Table 1.

| Method | Architecture | + Dropout | + Mix-up | + Cut-out | + Noise |
|---|---|---|---|---|---|
| AdaRound | ResNet 50 | **61.632** | 60.336 | 61.306 | 55.316 |
| AdaRound | MobileNet v2 | 65.178 | **65.788** | **65.864** | 62.506 |
| AdaRound | ViT b16 | 29.780 | 30.422 | 29.874 | **31.364** |
| BrecQ | ResNet 50 | **63.689** | 62.396 | **63.843** | 57.870 |
| BrecQ | MobileNet v2 | **50.321** | **50.151** | **51.052** | 46.974 |
| BrecQ | ViT b16 | 56.331 | 57.453 | 56.161 | 57.944 |

Authors' reading (p.3): no stable gain; dropout and cut-out do best and can be seen as sparse, layer-local versions of QDrop.

**Table 3 (p.4): calibration set.**

| Method | Architecture | ImNet (val) | ImNet (train) | ImNet (adv) | ImNet (ood) | Mnist | White Noise |
|---|---|---|---|---|---|---|---|
| AdaRound | ResNet 50 | 62.908 | 61.318 | 64.174 | 66.030 | 18.118 | 6.944 |
| AdaRound | MobileNet v2 | 66.428 | 65.314 | 67.068 | 67.084 | 37.494 | 33.466 |
| AdaRound | ViT b16 | 33.258 | 31.256 | 27.262 | 26.740 | 12.762 | 29.974 |
| BrecQ | ResNet 50 | 64.996 | 63.644 | 66.644 | 68.476 | 20.939 | 8.987 |
| BrecQ | MobileNet v2 | 51.200 | 50.130 | 51.888 | 51.940 | 22.071 | 18.071 |
| BrecQ | ViT b16 | 60.006 | 57.952 | 54.249 | 53.047 | 39.308 | 56.391 |

Authors' reading (p.4): (1) calibrating on evaluation images helps marginally, by fitting those images and not by better generalisation; (2) natural out-of-distribution images do not hurt and harder examples even help, except on ViT, for which they say these examples are not hard; (3) MNIST and white noise fail at W4/A4 but are said to be acceptable in easier settings. For (3) the only evidence is a prose statement that AdaRound on ResNet at W4/A8 loses 1.243 points and lands 7 points above a data-free baseline (p.4); no table, no reference point for the drop, and it is not said which of the two extreme sets was used.

**Table 4 (p.4): optimise only the 0.5% least ambiguous or the 0.5% most ambiguous weights.** The caption also fixes the bit-widths for the whole paper: W4/A4 for ResNet 50 and ViT, W4/A8 for MobileNet v2.

| Method | Architecture | non-ambiguous | ambiguous | baseline |
|---|---|---|---|---|
| AdaRound | ResNet 50 | 61.002 | 60.452 | 61.318 |
| AdaRound | MobileNet v2 | 64.547 | 64.712 | 65.314 |
| AdaRound | ViT b16 | 31.103 | 31.045 | 31.256 |
| BrecQ | ResNet 50 | 62.972 | 62.808 | 63.644 |
| BrecQ | MobileNet v2 | 49.761 | 50.002 | 50.130 |
| BrecQ | ViT b16 | 57.904 | 56.180 | 57.952 |

Authors' reading (p.4): no significant benefit in accuracy or convergence speed (no convergence data are shown). The 0.5% was tuned on a second calibration set.

**Table 5 (p.5): optimise only the 10% smallest or the 10% largest weights.**

| Method | Architecture | low values | high values | baseline |
|---|---|---|---|---|
| AdaRound | ResNet 50 | 60.402 | 59.481 | 61.318 |
| AdaRound | MobileNet v2 | 64.836 | 64.119 | 65.314 |
| AdaRound | ViT b16 | 30.614 | 30.166 | 31.256 |
| BrecQ | ResNet 50 | 63.216 | 62.515 | 63.644 |
| BrecQ | MobileNet v2 | 50.077 | 49.653 | 50.130 |
| BrecQ | ViT b16 | 57.090 | 56.991 | 57.952 |

Authors' reading (p.5): weight magnitude is not a useful indicator under uniform quantization. The text speaks of masking 10% of the values while the caption speaks of optimising 10% of them.

**Table 6 (p.5): learning the biases within** $\pm\alpha|b|$.

| Method | Architecture | baseline | α = 0.33 | α = 0.66 | α = 1 |
|---|---|---|---|---|---|
| AdaRound | ResNet 50 | 61.318 | 30.423 | 0.100 | 0.100 |
| AdaRound | MobileNet v2 | 65.314 | 11.612 | 0.100 | 0.100 |
| AdaRound | ViT b16 | 31.256 | 9.742 | 0.100 | 0.100 |
| BrecQ | ResNet 50 | 63.849 | 26.836 | 0.100 | 0.100 |
| BrecQ | MobileNet v2 | 50.130 | 5.010 | 0.100 | 0.100 |
| BrecQ | ViT b16 | 57.952 | 7.930 | 0.100 | 0.100 |

Authors' reading (p.5): biases must not be learned; with so little data the optimisation overfits. The BrecQ ResNet 50 baseline is printed as 63.849 here and in Table 9, but as 63.644 in Tables 1, 3, 4, 5, 7 and 10. 63.849 is the AdamW cell of Table 7.

**Table 7 (p.6): optimizer, default hyper-parameters for each.**

| Method | Architecture | SGD | Nesterov | Adam | AdamW | Adamax | AdaGrad | AdaDelta | RMSProp |
|---|---|---|---|---|---|---|---|---|---|
| AdaRound | ResNet 50 | 60.616 | 60.384 | 61.318 | **61.434** | **62.830** | **62.102** | 49.984 | 61.924 |
| AdaRound | MobileNet v2 | 38.430 | 31.962 | 65.314 | **65.374** | **65.824** | 14.232 | 1.304 | **66.236** |
| AdaRound | ViT b16 | 8.326 | 8.530 | 31.256 | 30.462 | **39.234** | 9.916 | 4.654 | 30.328 |
| BrecQ | ResNet 50 | 62.653 | 62.428 | 63.644 | **63.849** | **65.374** | **64.677** | 53.293 | 63.625 |
| BrecQ | MobileNet v2 | 22.807 | 17.014 | 50.130 | **50.279** | **50.616** | 0.100 | 0.100 | **50.184** |
| BrecQ | ViT b16 | 34.849 | 35.516 | 57.952 | 56.804 | **59.325** | 36.627 | 31.517 | 56.274 |

Authors' reading (p.5): AdaMax beats Adam and every other optimizer systematically, which they attribute to the infinity-norm normalisation being robust to small gradient perturbations caused by quantization. Mine: Adamax beats Adam in all six rows, but RMSProp beats Adamax on AdaRound MobileNet v2 (66.236 against 65.824). The AdaRound ResNet 50 RMSProp cell (61.924) exceeds the Adam baseline and is not bold in the PDF, against the caption's own rule.

**Table 8 (p.6): bounded versus unbounded rounding variable, uniform and non-uniform grids.**

| Architecture | [0;1] uniform | [0;1] log | [0;1] float | [0;1] power | R uniform | R log | R float | R power |
|---|---|---|---|---|---|---|---|---|
| ResNet 50 | 61.318 | 0.304 | 45.758 | 74.892 | 61.396 | 60.688 | 60.170 | 68.546 |
| MobileNet v2 | 65.314 | 0.100 | 22.134 | 0.788 | 64.790 | 64.866 | 65.028 | 66.014 |
| ViT b16 | 31.256 | 0.138 | 6.056 | 77.214 | 33.018 | 35.364 | 32.082 | 79.578 |

Authors' reading (p.6): non-uniform grids need the unbounded variable; log goes from chance to roughly the uniform level and beyond it on the transformer; low-bit float also benefits. The caption proposes using the unbounded form for uniform grids too, citing memory-footprint benefits that the paper neither quantifies nor explains. Mine: on ResNet 50 with the power grid the bounded variant is 6.346 points better than the unbounded one (74.892 against 68.546). The text does not mention this cell.

**Table 9 (p.6): mixed precision, 4 bits on average.**

| Architecture | AdaRound fixed | AdaRound mixed | BrecQ fixed | BrecQ mixed |
|---|---|---|---|---|
| ResNet 50 | 61.318 | **64.675** | 63.849 | **66.181** |
| MobileNet v2 | 65.314 | **67.402** | 50.130 | **56.756** |
| ViT b16 | 31.256 | **35.179** | 57.952 | **59.000** |

Authors' reading (p.6): on ResNet 50, AdaRound with mixed precision beats BrecQ with fixed precision.

**Table 10 (p.7): the whole recipe.** Caption: averages over 10 runs, all standard deviations below 0.5% accuracy.

| Model (setting) | AdaRound | BrecQ | NUPES | fp32 |
|---|---|---|---|---|
| ResNet 50 (W4/A4) | 61.318 → 65.107 (**+3.789**) | 63.644 → 66.253 (**+2.609**) | 68.546 → 70.298 (**+1.752**) | 76.150 |
| MobileNet v2 (W4/A8) | 65.314 → 68.380 (**+3.066**) | 50.130 → 56.756 (**+6.626**) | 66.014 → 67.344 (**+1.330**) | 72.074 |
| ViT b16 (W4/A4) | 31.256 → 38.075 (**+6.819**) | 57.952 → 59.895 (**+1.943**) | 79.578 → 80.201 (**+0.623**) | 80.978 |

The recipe (Sec. 4, p.7): no weight selection, no feature augmentation, standard calibration set, l2 loss, no bias optimisation, Adamax, unbounded rounding variable, gradient-based mixed precision. The NUPES baselines equal the unbounded power column of Table 8. All nine printed gains equal the difference of the printed endpoints (checked).

Distance to full precision after the recipe (mine): ResNet 50 −11.043 / −9.897 / −5.852; MobileNet v2 −3.694 / −15.318 / −4.730; ViT b16 −42.903 / −21.083 / −0.777, for AdaRound / BrecQ / NUPES.

**Figure 1 (p.7): optimisation time.** Bar chart, minutes for 10K steps on one A100, logarithmic axis with ticks at 1, 5, 10, 50, 100, 500, ten architectures. No values are printed. In the rendered figure ViT h14 is the tallest bar, consistent with the prose figure of more than 10 hours (p.7). Nothing else is read from it.

**Appendix results**: the appendices contain no experiments. Their only numbers are the worked example of Eqs. 7-8.

## Ablations and sensitivity

The paper is itself an ablation study. This section is my arithmetic across its tables. "Cells" are the six method-by-model rows; deltas are against the l2 / Adam / fixed baseline of the same row.

| Factor (table) | Cells improved, of 6 | Best delta | Worst delta |
|---|---|---|---|
| l1 loss (T1) | 2 | +3.204 | −18.602 |
| cosine loss (T1) | 0 | −31.156 (already a collapse to chance) | −65.214; chance (0.100) in 4 cells, −44.920 and −37.780 on ResNet 50 |
| KL loss (T1) | 2 | +7.458 | chance (0.100) on MobileNet v2, both methods |
| + Dropout (T2) | 3 | +0.314 | −1.621 |
| + Mix-up (T2) | 2 | +0.474 | −1.248 |
| + Cut-out (T2) | 3 | +0.922 | −1.791 |
| + Noise (T2) | 1 | +0.108 | −6.002 |
| calibrate on eval subset (T3) | 6 | +2.054 | +1.070 |
| calibrate on adversarial set (T3) | 4 | +3.000 | −3.994 |
| calibrate on OOD set (T3) | 4 | +4.832 | −4.905 |
| calibrate on MNIST (T3) | 0 | −18.494 | −43.200 |
| calibrate on white noise (T3) | 0 | −1.282 | −54.657 |
| only 0.5% least ambiguous (T4) | 0 | −0.048 | −0.767 |
| only 0.5% most ambiguous (T4) | 0 | −0.128 | −1.772 |
| only 10% smallest (T5) | 0 | −0.053 | −0.916 |
| only 10% largest (T5) | 0 | −0.477 | −1.837 |
| learn bias, α = 0.33 (T6) | 0 | −21.514 | −53.702 |
| learn bias, α = 0.66 or 1 (T6) | 0 | chance (0.100) in all 12 cells | |
| SGD (T7) | 0 | −0.702 | −27.323 |
| Nesterov (T7) | 0 | −0.934 | −33.352 |
| AdamW (T7) | 4 | +0.205 | −1.148 |
| Adamax (T7) | 6 | +7.978 | +0.486 |
| AdaGrad (T7) | 2 | +1.033 | −51.082 |
| AdaDelta (T7) | 0 | −10.351 | −64.010 |
| RMSProp (T7) | 3 | +0.922 | −1.678 |
| mixed precision (T9) | 6 | +6.626 | +1.048 |

The BrecQ ResNet 50 deltas for T6 and T9 use the baseline printed in those tables (63.849).

**Only three changes help in every cell**: Adamax, mixed precision, and calibrating on evaluation images. The last is leakage, not a method.

**The pieces do not add up.**

| Cell | Baseline | Adamax only (T7) | Unbounded only (T8) | Mixed only (T9) | Full recipe (T10) | Recipe minus mixed only |
|---|---|---|---|---|---|---|
| AdaRound ResNet 50 | 61.318 | 62.830 | 61.396 | 64.675 | 65.107 | +0.432 |
| AdaRound MobileNet v2 | 65.314 | 65.824 | 64.790 | 67.402 | 68.380 | +0.978 |
| AdaRound ViT b16 | 31.256 | 39.234 | 33.018 | 35.179 | 38.075 | +2.896 |
| BrecQ ResNet 50 | 63.644 | 65.374 | not reported | 66.181 | 66.253 | +0.072 |
| BrecQ MobileNet v2 | 50.130 | 50.616 | not reported | 56.756 | 56.756 | 0.000 |
| BrecQ ViT b16 | 57.952 | 59.325 | not reported | 59.000 | 59.895 | +0.895 |

- On AdaRound ViT b16, the headline cell, the full recipe (38.075) is 1.159 below Adamax alone (39.234).
- On BrecQ MobileNet v2 the full recipe equals mixed precision alone to three decimals (56.756), although Adamax alone added +0.486 in Table 7.
- Mixed precision alone accounts for most of the Table 10 gain: 3.357 of 3.789, 2.088 of 3.066, 3.923 of 6.819, 2.537 of 2.609 (2.332 against the 63.849 baseline of Table 9), 6.626 of 6.626, and 1.048 of 1.943. It is also the least specified component.
- Beyond mixed precision, the rest of the recipe adds between 0.000 and 2.896; three of the six increments (0.000, 0.072, 0.432) are inside the paper's own 0.5 deviation bound.

**Options the recipe rejects sometimes beat it.**

- KL loss alone on ViT b16: 38.714 (AdaRound) and 60.524 (BrecQ), against 38.075 and 59.895 for the full recipe.
- OOD calibration alone on ResNet 50: 66.030 (AdaRound) and 68.476 (BrecQ), against 65.107 and 66.253 for the full recipe.
- Bounded power quantization on ResNet 50: 74.892 (Table 8), against 70.298 for NUPES with the full recipe (Table 10). This is the best ResNet 50 number in the paper and sits in a configuration the paper argues against.
- No combination of these with Adamax or mixed precision is tried.

**Architecture dependence.** The convolutional models and the transformer often move in opposite directions. KL helps ViT (+7.458, +2.572) and destroys MobileNet v2. Adversarial and OOD calibration help both CNNs (+1.754 to +4.832) and hurt ViT (−3.703 to −4.905). White noise is nearly harmless for ViT (−1.282, −1.561), less harmful than the natural OOD sets, and catastrophic for ResNet 50 (6.944 and 8.987). The paper does not comment on the white-noise result for ViT.

**Calibration leakage, quantified.** Calibrating on evaluation images gains +1.590, +1.114, +2.002, +1.352, +1.070 and +2.054. Mine: assume the evaluation set is the standard 50,000 images [FROM MEMORY] and the calibration subset is a random 1024 of them. Turning every misclassified calibration image into a correct one would then add about $0.02048\times(100-\text{accuracy})$ points: 0.792, 0.710, 1.408, 0.745, 1.021 and 0.861 for the six rows. The absolute ceiling, if all 1024 images started wrong, is 2.048. Every observed gain exceeds its expected headroom, and the BrecQ ViT b16 gain reaches the absolute ceiling. Part of the gain must therefore come from something other than fitting the calibration images, for example held-out images giving activation statistics closer to test time than training images do. The authors' explanation (p.4) is at best partial. The margins for the two MobileNet v2 rows are inside the 0.5 deviation bound.

**Masks.** Optimising 0.5% of the weights, at either end of the ambiguity ranking, stays within 0.048 to 0.866 of optimising all of them in eleven of twelve cells (the exception is −1.772). Optimising the 10% smallest weights is better than the 10% largest in all six rows, though both trail the baseline.

**Not varied anywhere**: calibration-set size, iteration count, batch size, learning rate, weight bit-width (always 4), scale granularity, the steepness $\beta$ on uniform grids, the sensitivity measure used for bit allocation.

## Limitations

### Stated by the authors

1. **Scalability (p.7)**. Optimisation time grows with model size, from a ResNet 50 at 25M parameters to a ViT h14 at 600M. The timings assume all data preloaded on the GPU, which they say is not feasible for LLMs and diffusion models. ViT h14 already takes more than 10 hours. Their conclusion is that GB-PTQ should aim to shorten the optimisation.
2. **Weights only (p.7)**. The rounding of activations is never learned, although activation quantization can cost a great deal. Implementations of AdaRound and BrecQ differ in whether layer inputs are quantized or only outputs, which with skip connections changes the effective activation precision and can shift accuracy by more than 10 points. LLMs are named as very sensitive to activation quantization because of outliers (Dettmers et al. 2022), and EfficientNets likewise. Appendix B sketches a remedy.
3. **Sequential, DAG-only design (pp.7-8)**. Layer-by-layer optimisation assumes each layer's quantized input is what it will see at test time. The authors say this holds for directed acyclic graphs and that diffusion models and LLMs are not DAGs, so some assumptions fail there. They hypothesise, without evidence, that adapting GB-PTQ to such models will bring large gains (p.8).
4. In passing: the box constraint on the rounding variable is debatable (p.3); calibrating on evaluation data is fitting to it (p.4); MNIST and white noise fail at W4/A4 (p.4).

### Mine

1. **No LLM evidence.** The abstract and conclusion frame the work as relevant to LLM quantization (pp.1, 7). The largest model with an accuracy number is ViT b16; the largest model at all is ViT h14, in the timing figure only.
2. **Baselines far below the original papers.** Per `BRECQ.md` (that paper's Table 3, p.7), BRECQ reports 75.05 ± 0.09 on ResNet-50 and 66.57 ± 0.67 on MobileNetV2 at W4/A4, from full-precision 77.00 and 72.49, with first and last layers at 8 bits and 20k iterations. Here BrecQ gets 63.644 on ResNet 50 at W4/A4 and 50.130 on MobileNet v2 at the easier W4/A8. Per `AdaRound.md` (that paper's Table 7, p.8), AdaRound reports 69.25 ± 0.06 on MobileNetV2 at W4/A8 with CLE, from 71.72; here it is 65.314 from 72.074. Checkpoints and conventions differ, and the authors' remark on input quantization (p.7) is the likely cause, but the paper never says which convention it uses beyond Eq. 2. The gains are measured from a low base, and after the full recipe ResNet 50 (65.107, 66.253) is still about 9 to 10 points under the published BRECQ figure.
3. **BrecQ is worse than AdaRound on MobileNet v2** in every table (50.130 against 65.314), which contradicts the introduction's statement that block reconstruction systematically beats AdaRound (p.2) and is not discussed.
4. **No nearest-rounding row and no data-free row.** Nothing shows how much the learned rounding itself contributes in this benchmark. Table 4 makes the question pressing: optimising 0.5% of the weights does about as well as optimising all of them.
5. **The benchmark is probably activation-limited.** AdaRound's own ResNet50 result at W4/A8 is 75.01 (`AdaRound.md`), against 61.318 here at W4/A4. If 4-bit activations dominate the loss, then weight-rounding choices would be expected to matter little, which is what Tables 2, 4 and 5 show, and the authors' second limitation says as much. This is an inference across two papers with different setups.
6. **Selection on the evaluation set.** Every design choice is judged by ImageNet evaluation accuracy and the final recipe is assembled from the winners, with no separate model-selection split. Table 3 shows this benchmark is sensitive to that kind of leakage.
7. **Variance.** No per-cell deviation, no seeds, 8 runs in Sec. 2 against 10 runs in the Table 10 caption, and only an upper bound of 0.5. Many bolded improvements are far inside that bound (+0.021, +0.045, +0.054, +0.060, +0.116, +0.149).
8. **Optimizer comparison confounded with step size.** Each optimizer runs at its library default (Table 7 caption, p.6), and the values are not printed. [FROM MEMORY] PyTorch defaults differ: 1e-3 for Adam and AdamW (AdamW also applies weight decay 1e-2), 2e-3 for Adamax, 1e-2 for Adagrad and RMSprop, 1.0 for Adadelta. Adamax may be winning partly through a learning rate twice Adam's. There is no learning-rate sweep, and the noise-robustness explanation (p.5) is not tested.
9. **The bias collapse looks like divergence, not overfitting.** Accuracy falls to exactly chance in all twelve cells for α of 0.66 and above. Overfitting 1024 images would degrade accuracy, not erase it. Bias correction is the minimiser of the same squared error over the bias (`AdaRound.md`, Eq. 26 of that paper), so a well-behaved optimiser of that loss should not do worse than it. The feasible set only grows with α, so the best attainable calibration loss cannot be worse than the baseline's. The biases are also far fewer than the rounding variables, which are fitted to the same 1024 images without collapsing, so they are the less likely place for overfitting. No calibration-loss or held-out-loss curve is shown.
10. **Claims the tables do not support.**
    - AdaMax outperforming every other optimizer systematically (p.5): false for AdaRound MobileNet v2, where RMSProp is higher.
    - Feature augmentation not significantly affecting performance (p.3): noise costs up to 6.002 points and ViT loses 1.4 to 1.8 with dropout or cut-out.
    - Robustness to the calibration distribution (p.4): OOD sets cost ViT 3.7 to 4.9 points, and MNIST or white noise cost the CNNs 27.820 to 54.657 points. The prose defence that the extreme sets are acceptable at W4/A8 is contradicted by the paper's own MobileNet v2 rows, which are W4/A8 and lose 27.820 to 32.059.
    - Weight magnitude not affecting GB-PTQ (p.5): the largest-weights mask is worse than the smallest-weights mask in six of six rows.
    - The necessity of an unbounded variable for non-uniform grids (p.6): the bounded variant wins by 6.346 on ResNet 50 with the power grid, and the unbounded variant loses 0.524 on MobileNet v2 with the uniform grid.
    - A massive improvement over prior state of the art for W4/A4 ViT (p.7): no prior number is given, and of the final 80.201 the recipe contributes +0.623; the rest is NUPES itself.
11. **Mixed precision is under-specified and its comparison may be unfair.** The gradient, the normalisation, the clamp, and whether the 4-bit average is taken over neurons or over parameters are not given. Model size in bits is not reported, so fixed and mixed may not have the same footprint. There is no comparison with any other allocation rule, not even a random one, and no discussion of hardware support for per-neuron bit-widths. The statement that mixed precision had not been integrated into GB-PTQ (p.6) overlooks BRECQ, which this paper cites and which has its own mixed-precision search (`BRECQ.md`, Sec. 2.6).
12. **One bit-width per model, one task.** No W3 or W2, no detection or segmentation, no second dataset.
13. **Appendix A overstates.** See the checks under Mathematics: the solution is not unique, the equivalence claim fails in the scalar case, and the single-sample example cannot show that a larger search space generalises better.
14. **The DAG argument is loose.** One forward pass of a decoder-only transformer is a DAG. What loops is autoregressive decoding, and iterative denoising in diffusion, where the model's own quantized outputs return as inputs. The third limitation is better read as calibration on fixed inputs not covering that feedback.
15. **Editorial state.** The PDF contains a truncated sentence (p.3), unrendered LaTeX in the running text (p.6), an inconsistent baseline (63.849 against 63.644), inconsistent bracket notation and a misspelt appendix title. It is a v1 pre-print; treat single cells with care. The 74.892 cell of Table 8 may be an error.

## Relation to other work in this project

- **`GPTQ.md` (Frantar et al.)**. Same four letters, different method: one-shot, closed-form, second-order weight updates with no gradient descent. That note records the claim that AdaRound and BRECQ stop scaling near 100M parameters. This paper's Figure 1 and first limitation agree from the inside: the 10K-step optimisation already exceeds 10 hours at 600M parameters.
- **`AdaRound.md`**. This paper keeps AdaRound's protocol (1024 training images, 10K iterations, batch 32, Adam) and then questions it. Three points of contact. (a) AdaRound reports that learning weights with a straight-through estimator and no floor/ceil restriction is worse than the bounded relaxation (66.63 against 68.60). Here an unbounded variable with soft rounding is a wash on uniform grids (+0.078, −0.524, +1.762), so the two papers disagree only mildly, and the mechanisms differ. (b) AdaRound reports under 0.2% average loss from similar-domain out-of-distribution calibration images. Table 3 agrees for natural images on CNNs and shows where it stops: ViT, MNIST, noise. (c) AdaRound treats bias correction as the same objective over a smaller variable; Table 6 says learning the bias by gradient descent destroys the model, which needs an explanation the paper does not give.
- **`BRECQ.md`**. BRECQ argues block reconstruction beats layer reconstruction, most at 2 bits. Here block (BrecQ) wins on ResNet 50 and ViT b16 and loses badly on MobileNet v2, at W4. BRECQ already has mixed precision (a genetic search over 2, 4 and 8 bits per layer under a hardware budget), which this paper does not compare against. BRECQ uses squared gradients to weight the reconstruction error; this paper uses gradients to assign bits. BRECQ finds calibration data matter little at 4 bits and a lot at 2; the only bit-width here is 4.
- **`OmniQuant.md`**. OmniQuant is gradient-based PTQ scaled to LLMs by learning a few clipping and scaling parameters per block instead of one rounding variable per weight, with AdamW and no optimizer or learning-rate ablation. The Adamax finding here is an untested, cheap variation for that family. OmniQuant's calibration table shows in-distribution calibration winning on its own test set, the same direction as the evaluation-subset column here.
- **`AWQ.md`**. AWQ dismisses AdaRound and BRECQ for LLMs because they need back-propagation, and argues mixed precision is hardware-unfriendly; both points bear on this recipe. AWQ's Table 1 finds weight magnitude no better than random for picking important weights, in line with Table 5 here.
- **`SelfCalibration.md`, `CalibrationOutliers.md`**. On recent LLMs at 4-bit weight-only, random tokens or punctuation cost little under AWQ and GPTQ; the older OPT models are reported as more sensitive. Table 3 here gives the vision counterpart with learned rounding at W4/A4: noise is ruinous for CNNs and mild for the transformer. The transformer result matches the LLM notes; the quantizers differ, so this is suggestive only.
- **`LLM-FP4.md`**. That paper makes 4-bit floating point work for transformers by searching the format and clipping range. Here 4-bit float fails with a bounded rounding variable (45.758, 22.134, 6.056) and reaches the uniform level with an unbounded one. The format (exponent and mantissa split) is not given here.
- **`AMQ.md`, `LLM-Mixed.md` (QUIK), `GuidedQuant.md`**. Other ways to spend precision where it matters: per-layer bit search under a memory budget, full-precision outlier columns, and end-loss gradients weighting a layer objective at fixed bits. The rule here is the simplest of these (a truncated z-score per neuron) and the least controlled.
- **What this paper adds to the project**: a catalogue of design knobs for learned-rounding PTQ with mostly negative results; evidence that the optimizer is a first-order choice for rounding learning; a one-line bit-allocation rule; a measured size for calibration-on-test leakage; and an explicit scalability warning from within the gradient-based camp. **What it does not add**: anything measured on a language model.

## Open questions and research hooks

1. **Is the Adamax gain an optimizer effect or a step-size effect?** Sweep the learning rate for Adam and Adamax on the same rounding problem and add a pure sign-update baseline. For LLMs, swap AdamW for Adamax in block-wise learned PTQ (`OmniQuant.md` has no optimizer ablation). [FROM MEMORY] SignRound (Cheng et al. 2023) learns LLM weight rounding with signed gradient descent, the same bounded-step idea; it is not among this project's notes.
2. **How much does learned rounding buy in an activation-limited setting?** Add the missing rows: nearest rounding with the same activation quantizer, a random 0.5% mask, and a mask-fraction sweep (0, 0.5, 5, 50, 100%). If rounding matters, accuracy should rise with the fraction; Table 4 predicts a nearly flat curve.
3. **Divergence or overfitting in bias learning?** Log calibration loss and held-out loss, sweep the bias learning rate, and compare with closed-form bias correction. Overfitting predicts low calibration loss with high held-out loss; divergence predicts both high.
4. **Does a wider rounding range help uniform LLM quantization at 2-3 bits?** Let codes move by up to ±k steps under soft rounding and compare with floor/ceil-only learned rounding and with GPTQ, whose error compensation already moves weights before they are rounded. Table 8 says it is a wash for uniform W4.
5. **Truncated z-score bit allocation on LLMs.** Apply $b_i=b+\mathrm{trunc}(z_i)$ per output channel or per layer with the budget matched by parameter count, against search-based allocation (`AMQ.md`) and against end-loss weighting at fixed bits (`GuidedQuant.md`). Report the histogram of $b_i$ and the clamp.
6. **Why is white noise nearly free for ViT and fatal for ResNet 50?** Test whether the difference is BatchNorm-folded convolution statistics against LayerNorm. Then run random-token calibration for gradient-based LLM PTQ at W4A4; the existing LLM evidence is weight-only (`SelfCalibration.md`).
7. **Held-out versus training-set calibration.** The evaluation-subset gain exceeds the memorisation headroom computed above. Repeat with a held-out split disjoint from the scored images. If the gain persists, data the model has not memorised calibrate better. The LLM analogue is calibration text inside versus outside the pretraining corpus.
8. **Harder calibration examples.** Adversarial and OOD images beat in-distribution ones by 1.8 to 4.8 points on the CNNs (Table 3). Test loss-ranked or margin-ranked calibration selection for LLM PTQ against random samples.
9. **Distribution-matching losses for transformers.** KL gives +7.458 and +2.572 on ViT b16 and chance on MobileNet v2 (Table 1). Define the KL precisely (which axis is normalised) and test a KL term in LLM block reconstruction.
10. **Factorial design.** Run {Adam, Adamax} × {bounded, unbounded} × {fixed, mixed} on every cell with per-cell deviations, to explain why the full recipe underperforms Adamax alone on AdaRound ViT b16 (38.075 against 39.234).
11. **Appendix B is untested.** A static 0/1 rounding offset per activation position. For sequence models the offset would have to be per channel, not per position (mine); a learned per-channel rounding offset for W4A4 activations is a cheap experiment.

## Reproducibility

- **Given**: 10K iterations, batch 32, 1024 calibration examples from the ImageNet training set, one A100, Torch and torchvision (p.2); W4/A4 for ResNet 50 and ViT b16, W4/A8 for MobileNet v2 (p.4); default optimizer hyper-parameters (p.6); mask fractions 0.5% (p.4) and 10% (p.5); bias ranges α of 0.33, 0.66 and 1 (p.5); steepness β of 20, 30 and 50, with 50 as the suggested default (p.6); 8 runs per result (p.2), 10 for Table 10 (p.7).
- **Missing**: learning rates; the regulariser and its schedule; how scales are fitted; per-tensor or per-channel; symmetric or asymmetric; first and last layer precision; whether inputs come from the quantized or the full-precision prefix for the target; formulas for the four losses; augmentation strengths; the soft-rounding function; the float format; the power exponent; the definition of the neuron gradient and the bit-width normalisation; the size and source of the second calibration set; the evaluation-set size; what differs between runs.
- **Seeds**: none reported.
- **Code**: none.
- **Runtime**: Figure 1 without printed values; more than 10 hours for ViT h14 (p.7); +3.2% for the mixed-precision step (p.6).
- **Checkpoints**: torchvision models, version and weight set not stated. The cited torchvision entry (p.8) points to the mlverse project, [FROM MEMORY] which is the R port. [FROM MEMORY] The torchvision documentation lists 76.130 for ResNet-50 (V1 weights), 71.878 and 72.154 for MobileNetV2 (V1, V2) and 81.072 for ViT-B/16; the paper's fp32 column reads 76.150, 72.074 and 80.978, so the evaluation pipeline is not identifiable from these alone. Not verified here.
- **Verdict**: not reproducible from the PDF. The tables can be used as relative evidence within the paper; none of the absolute numbers can be lined up against published AdaRound or BRECQ tables.
