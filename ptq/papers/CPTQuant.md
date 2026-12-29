# CPTQuant - A Novel Mixed Precision Post-Training Quantization Techniques for Large Language Models

- **PDF**: `ptq/inbox/pdf/CPTQuant.pdf` (11 pages). The title on p.1 is the one above. It matches the paper named for this note (arXiv 2412.03599) and the filename.
- **Authors (p.1)**: Amitash Nanda, Sree Bhargavi Balija, Debashis Sahoo
- **Affiliations (p.1)**: UC San Diego, ECE (Nanda, Balija); UC San Diego, CSE (Sahoo); La Jolla, CA, USA
- **Venue / status**: no venue is printed on any of the 11 pages; arXiv preprint. The two-column layout with unnumbered Limitations and Ethical Impact sections (p.9) resembles an ACL-style template. That is my inference, not a statement in the PDF.
- **arXiv stamp (p.1 margin)**: arXiv:2412.03599v1 [cs.CL], 3 Dec 2024
- **Code**: none printed. The text refers to a CPTQuant package (p.2, p.3) but gives no URL or repository on any page.
- **Kind of paper**: three heuristics for scoring per-layer sensitivity, each followed by a three-way 16/8/4-bit assignment and min-max rounding. No theorem, no new quantizer, no baseline other than FP16.

## Read coverage

- 11 pages total (count confirmed with PyPDF2), all read in full, two ways: the page-marked text (`ptq/inbox/text/CPTQuant.txt`) and all four rendered chunks (`p001-003.pdf` to `p010-011.pdf`). pp.1-8 main text (Secs. 1-5, Algorithms 1-3, Tables 1-2, Figs. 1-8); pp.8-9 Acknowledgments, Limitations, Ethical Impact; pp.9-11 references (read as a list, used to check citations); p.11 Appendix A.1 (CCA, Eqs. 13-14) and Appendix B (hardware, Fig. 9). Nothing was skimmed.
- Equations 1-14, Algorithms 1-3 and Tables 1-2 were checked on the rendered pages. Figures 1-9 and Table 1 were also viewed as magnified crops of the PDF pages.
- Not recoverable: plot values that are not printed. That covers the per-layer points and bars of Figs. 2-4, the bars of Figs. 5-7 and 9, the markers of Fig. 8, and the heights of the dashed 4/8/16-bit lines in Figs. 2-4. I quote only printed tick labels, legends and titles. Statements about where a marker or bar sits are labelled *visual*; they are qualitative readings, not numbers.
- Missing from the paper itself, which is not a reading gap: every absolute accuracy and perplexity, the definitions of accuracy drop, perplexity drop, speedup and efficiency, the calibration set, and every hyperparameter (see Reproducibility).
- No text addressed to an automated reader was found in the PDF.
- Tags: [FROM MEMORY] = recalled, not in the PDF. *Mine* = my own derivation, arithmetic or judgement.

## Core problem

What the paper says fails: PTQ below 8 bits often loses substantial accuracy, and in some cases even higher precision is needed (p.2). Mixed-precision PTQ for LLMs is described as under-explored (p.2) and rare (p.3). The stated hardware premise is that current hardware offers 16-, 8- and 4-bit data types (p.2).

Claimed fix (pp.2-3): score each layer's sensitivity with a cheap probe on a small calibration set, then give the most sensitive layers 16 bits, the middle group 8 bits and the least sensitive 4 bits (Sec. 3.1, p.3). Three interchangeable probes are proposed:

- **CMPQ** (Sec. 3.2, p.4): canonical correlation between layer outputs. Low correlation is read as high sensitivity.
- **PMPQ** (Sec. 3.3, pp.4-5): accuracy lost when one layer is magnitude-pruned.
- **TDMPQ** (Sec. 3.4, p.5): loss after Gaussian noise is added to one weight tensor of the layer.

Weights are then rounded with a per-layer min-max uniform quantizer (Eq. 1, p.3).

Headline claims (abstract, p.1): up to 4x compression and a 2x gain in efficiency with a small accuracy drop relative to Hugging Face FP16; PMPQ compresses 11% more than the other two on classification; TDMPQ compresses 30% more on language modelling; the first and last 30% of layers are more sensitive than the rest.

*Mine*: the paper never shows the failure it sets out to fix. No table has a uniform 8-bit or uniform 4-bit row, so the need for mixed precision on these models is asserted, not measured. The only baseline is FP16 (Table 2, p.8).

## Mathematics

The paper prints 14 equations and no theorem or proof. Each is given below with what it leaves out. Steps marked *mine* are not in the paper.

### Notation and quantizer (Sec. 3.1, p.3; Eq. 1)

Network $M$ with $L$ layers, weights $W_l$, sensitivities $S_l$ (the paper writes $W_L$ and $S_L$). A $b$-bit target range $[-2^{b-1},\,2^{b-1}-1]$ is mapped from the layer's own $[\min W_l,\ \max W_l]$ (p.3).

$$Q(x)=\left\lfloor\frac{x-\min(x)}{\text{scale}}\right\rfloor+q_{\min},\qquad \text{scale}=\frac{\max(x)-\min(x)}{q_{\max}-q_{\min}}\qquad(\text{Eq. 1, p.3})$$

The bracket is typeset as a floor, but the text defines it as rounding to the nearest integer (p.3). The examples given for a $b$-bit integer format are int8 and float16 (p.3). float16 is not an integer format, and the paper never says whether its 16-bit class is INT16 through Eq. 1 or plain FP16.

Not printed: dequantization, clipping, zero-point, and whether the range is per tensor or per channel. *Mine*, with $q_{\min}=-2^{b-1}$ and $q_{\max}=2^{b-1}-1$:

$$\text{scale}=\frac{\max(x)-\min(x)}{2^{b}-1},\qquad \hat x=(Q(x)-q_{\min})\cdot\text{scale}+\min(x),\qquad |x-\hat x|\le\tfrac12\,\text{scale}.$$

This is asymmetric min-max round-to-nearest with no clipping search: $Q(\min x)=q_{\min}$ and $Q(\max x)=q_{\max}$, so nothing saturates and the step is set by the two extreme weights. Under the usual uniform-error model the per-weight MSE is $\text{scale}^2/12$. Moving a layer from 16 to 8 bits multiplies the step by $(2^{16}-1)/(2^{8}-1)=257$ and the MSE by $257^2\approx6.6\times10^{4}$. From 8 to 4 bits the step grows by $255/15=17$ and the MSE by $289$. The three classes are very unevenly spaced in error terms.

### Memory metrics (Eqs. 2-3, p.3)

$$\mathrm{FPR}=100\times\left(1-\frac{M_O}{M_Q}\right)\quad(\text{Eq. 2}),\qquad \mathrm{CR}=\frac{M_Q}{M_O}\quad(\text{Eq. 3})$$

$M_O$ is the total original memory and $M_Q$ the total quantized memory (p.3). As printed both are inverted: $M_Q<M_O$ gives a CR below 1 and a negative FPR, while Table 2 reports ratios from 2x to 4.55x. The intended definitions must be $\mathrm{CR}=M_O/M_Q$ and $\mathrm{FPR}=100\,(1-M_Q/M_O)=100\,(1-1/\mathrm{CR})$ (*mine*). FPR is never reported.

*Mine*, CR as a function of the allocation. Let layer $l$ hold $n_l$ weights at $b_l\in\{4,8,16\}$ bits, let $b_0$ be the reference precision, and ignore the two range values stored per layer:

$$\mathrm{CR}=\frac{b_0\sum_l n_l}{\sum_l n_l b_l}\in\left[\frac{b_0}{16},\ \frac{b_0}{4}\right].$$

Against FP16 ($b_0=16$) CR cannot exceed 4. Table 2 prints 4.25x, 4.33x, 4.53x and 4.55x, and prints FP16 itself as 2x in the WikiText column, so the reference has to be FP32. On that reading the average precision is $32/\mathrm{CR}$ bits: the extremes among the CPTQuant entries, 2.17x and 4.55x, are 14.7 and 7.0 bits per weight, and the best case relative to FP16 is $4.55/2\approx2.28$x. What $M_O$ and $M_Q$ count (embeddings, heads, LayerNorm, biases) is not stated.

### Stated objective (Sec. 3.1.2, Eqs. 4-5, pp.3-4)

$$\hat w=\arg\min_w\,(A+\lambda B)\quad(\text{Eq. 4}),\qquad A=L(Q(w),D),\quad B=R(w,Q(w))\quad(\text{Eq. 5})$$

$L$ is the task loss on dataset $D$, $R$ a norm of the difference between $w$ and $Q(w)$, and $\lambda$ a trade-off weight (p.3). Nothing in the paper solves this problem. None of Algorithms 1-3 updates $w$, $\lambda$ is never given a value, and the norm in $R$ is not named. *Mine*: minimising over $w$ with the loss evaluated at $Q(w)$ would be quantization-aware training, not PTQ, and the objective has no bit-width variable and no memory constraint, so it does not express the mixed-precision choice the paper is about. Treat Eqs. 4-5 as motivation only.

### Bit assignment (Sec. 3.1, p.3; Sec. 3.2, p.4)

Layers are split into three groups by sensitivity: highest to 16 bits, middle to 8, lowest to 4 (p.3). For CMPQ the split is K-means clustering (p.4). For PMPQ and TDMPQ the grouping rule is not stated; Figs. 3-4 only draw dashed lines labelled with bit-widths. The introduction says an integer program allocates the bit-widths (p.2). No integer program appears anywhere in the paper.

*Mine*, the clustering written out, since no formula is printed:

$$\min_{G_1,G_2,G_3}\ \sum_{k=1}^{3}\sum_{l\in G_k}(S_l-\mu_k)^2,\qquad \mu_k=\frac{1}{|G_k|}\sum_{l\in G_k}S_l,$$

with the groups ordered by centroid and mapped to 4, 8 and 16 bits. Consequences:

1. There is no budget. The compression ratio is an output of the clustering and differs by probe, model and dataset.
2. Layer sizes $n_l$ do not enter.
3. One outlying score can take a cluster for itself, which leaves two clusters for all other layers.
4. The result does not change if the scores are shifted or rescaled, but it does change under a monotone transform such as a logarithm. The paper does not say on which scale it clusters.

### CMPQ (Sec. 3.2, p.4; App. A.1, p.11; Eqs. 13-14)

Printed: for feature matrices $X$ and $Y$ from two layers, find $w_X$, $w_Y$ that maximise $\mathrm{corr}(Xw_X,\ Yw_Y)$:

$$\max_{w_X,w_Y}\ w_X^\top C_{XY}w_Y\quad(\text{Eq. 13})\qquad\text{s.t.}\quad w_X^\top C_{XX}w_X=1,\quad w_Y^\top C_{YY}w_Y=1\quad(\text{Eq. 14})$$

$C_{XY}$ is the cross-covariance; $C_{XX}$ and $C_{YY}$ are the covariances (p.11). Only the first canonical pair is formulated and no solution is given.

*Mine*, the missing steps. Lagrangian:

$$\mathcal L=w_X^\top C_{XY}w_Y-\tfrac{\lambda_X}{2}\left(w_X^\top C_{XX}w_X-1\right)-\tfrac{\lambda_Y}{2}\left(w_Y^\top C_{YY}w_Y-1\right).$$

Stationarity:

$$C_{XY}w_Y=\lambda_X C_{XX}w_X,\qquad C_{YX}w_X=\lambda_Y C_{YY}w_Y.$$

Left-multiplying by $w_X^\top$ and $w_Y^\top$ and using the constraints gives $\lambda_X=\lambda_Y=\rho:=w_X^\top C_{XY}w_Y$. Eliminating $w_Y=\rho^{-1}C_{YY}^{-1}C_{YX}w_X$:

$$C_{XX}^{-1}C_{XY}C_{YY}^{-1}C_{YX}\,w_X=\rho^{2}w_X,$$

so the canonical correlations $\rho_1\ge\rho_2\ge\dots$ are the singular values of $C_{XX}^{-1/2}C_{XY}C_{YY}^{-1/2}$. This needs $C_{XX}$ and $C_{YY}$ to be invertible.

Assumption the paper does not state (*mine*): CCA is informative only when the number of samples $n$ is well above the feature dimensions. The centred columns of $X$ and $Y$ span subspaces of an $(n-1)$-dimensional space. If $\mathrm{rank}(X)+\mathrm{rank}(Y)>n-1$ the subspaces intersect, and at least $\mathrm{rank}(X)+\mathrm{rank}(Y)-(n-1)$ canonical correlations equal 1 whatever the layers compute. With hidden size $d$ on both sides, at least $2d+1$ token vectors are needed before the largest correlation can fall below 1. The paper gives neither $n$, nor the number of components, nor any regularisation.

Left unspecified (p.4; Alg. 1): which pairs of layers are compared (adjacent, all pairs, layer against output), how many canonical components are kept, how correlations become a sensitivity (the text says only that lower correlation means higher sensitivity, and Alg. 1 takes a mean), and whether features are per token or pooled.

*Mine*: the premise that a layer weakly correlated with the others is hurt more by weight rounding is asserted, not tested. The score is computed on the full-precision model and never involves a quantized weight.

### PMPQ (Sec. 3.3, pp.4-5; Eqs. 6-8)

$$\text{mask}_i=\begin{cases}1&\text{if }|w_i|>\text{threshold}\\0&\text{otherwise}\end{cases}\quad(\text{Eq. 6}),\qquad \text{threshold}=\mathrm{quantile}(|w|,\ \text{sparsity level})\quad(\text{Eq. 7})$$

$$\text{Accuracy}=\frac1N\sum_{i=1}^{N}(\hat y_i==y_i)\quad(\text{Eq. 8})$$

$w$ is the flattened weight tensor of a layer. $N$ is defined as the number of batches, so Eq. 8 is a mean over batches of a per-batch comparison (p.5). The sensitivity is base accuracy minus the accuracy with the layer pruned (Alg. 2, line 8). In my notation:

$$S_l(s)=\mathrm{Acc}(M)-\mathrm{Acc}\big(M^{(l,s)}\big),$$

where $M^{(l,s)}$ is the model with layer $l$ masked at sparsity $s$.

Not stated: the sparsity level or levels, how scores from several levels are combined, which of a block's weight tensors are pruned, and what accuracy means on WikiText (p.4 names language modelling on WikiText as the example task).

*Mine*, why the response to pruning need not track the response to rounding. Magnitude pruning removes the smallest weights, $\|\Delta w\|^2=\sum_{i:\,|w_i|\le\tau_s}w_i^2$, a perturbation that is zero on large weights. Min-max rounding moves every weight by up to scale/2, with $\|\Delta w\|^2\approx n\,\text{scale}^2/12$ and the scale set by the two extreme weights. A layer with a few large weights and many small ones is close to immune to pruning at moderate sparsity and is badly served by a min-max grid. The paper gives no evidence that the two rankings agree.

### TDMPQ (Sec. 3.4, p.5; Eqs. 9-12)

$$W'_{\text{param}}=W_{\text{param}}+\epsilon\quad(\text{Eq. 9}),\qquad \mathrm{TV}=\sum_{\text{batch}\in\text{Dataloader}}L(\text{model}(X_{\text{batch}}))\quad(\text{Eq. 10})$$

$$S_l=\frac{\text{Total Variation}}{N}\quad(\text{Eq. 11}),\qquad W_{\text{param}}\leftarrow W_{\text{original}}\quad(\text{Eq. 12})$$

$W_{\text{param}}$ is the first parameter of the layer, $\epsilon$ is Gaussian noise of the same shape, and $N$ is the number of samples (p.5).

The prose describes first-order derivatives of the output with respect to the inputs (p.5). The equations instead perturb a weight tensor and run forward passes. No derivative and no Taylor expansion is printed. Eq. 10 is the summed loss of the perturbed model, not a difference from the unperturbed loss. *Mine*: subtracting the base loss would not change the ranking, because it is the same for every layer. The mean and variance of $\epsilon$, the number of draws (Alg. 3 implies one) and the normalisation named in Alg. 3, line 6 are not given. Some shift or rescaling must be applied: Fig. 4 has a bar close to zero (*visual*), which a mean of positive losses cannot produce.

*Mine*, the expansion the name refers to. For the perturbed tensor, with gradient $g$ and Hessian $H$ of the dataset loss:

$$L(W+\epsilon)=L(W)+g^\top\epsilon+\tfrac12\,\epsilon^\top H\epsilon+O(\|\epsilon\|^3).$$

With $\epsilon\sim\mathcal N(0,\sigma^2 I)$:

$$\mathbb E\,[L(W+\epsilon)]-L(W)=\frac{\sigma^2}{2}\,\mathrm{tr}(H)+O(\sigma^4),\qquad \mathrm{Var}\approx\sigma^2\|g\|^2+\tfrac12\,\sigma^4\|H\|_F^2 .$$

So the probe is a zeroth-order estimate of the Hessian trace of one tensor, scaled by $\sigma^2/2$. The first-order term has zero mean and contributes only noise, which a single draw does not average out. An antithetic pair removes it exactly:

$$\tfrac12\left[L(W+\epsilon)+L(W-\epsilon)\right]-L(W)=\tfrac12\,\epsilon^\top H\epsilon+O(\|\epsilon\|^4).$$

Link to quantization (*mine*). Rounding noise with step $\Delta$ has variance $\Delta^2/12$ per weight, so under the same expansion

$$\mathbb E\,[\Delta L_l(b)]\approx\frac{\Delta_l(b)^2}{24}\,\mathrm{tr}(H_l),\qquad \Delta_l(b)=\frac{\max W_l-\min W_l}{2^{b}-1}.$$

A score that predicts quantization loss needs the layer's curvature, its weight range and the candidate bit-width. TDMPQ uses one noise scale for all layers, so at best it ranks $\mathrm{tr}(H)$ of one tensor per block and ignores the range term. [FROM MEMORY] Curvature-times-perturbation criteria of this form are the HAWQ line of mixed-precision work; the paper does not cite it.

What the 4/8/16 ladder implies (*mine*). If the layer loss behaves as $c_l\,2^{-2b_l}$ with $c_l=(\max W_l-\min W_l)^2\,\mathrm{tr}(H_l)/24$, then minimising $\sum_l c_l 2^{-2b_l}$ under $\sum_l n_l b_l\le B$ gives $b_l=C+\tfrac12\log_2(c_l/n_l)$. This is the form of rule derived in `BAQ.md` (its Eq. 6, per weight) and `Q-Palette.md` (its Theorem 3.1, per layer with the layer size in the denominator). Two layers then differ by

$$b_i-b_j=\tfrac12\log_2\frac{c_i/n_i}{c_j/n_j}\ \text{bits}.$$

A 4-bit gap (4 against 8) is optimal only for a per-weight sensitivity ratio of $2^{8}=256$, an 8-bit gap (8 against 16) for $2^{16}=65{,}536$, and 4 against 16 for $2^{24}\approx1.7\times10^{7}$. Nothing in the paper suggests ratios of that size. The 16-bit class follows from the available data types (p.2), not from any loss argument.

## Algorithm

The pipeline, reconstructed from Sec. 3 and Algorithms 1-3 (pp.3-6). Lines marked `?` are not specified in the paper.

```
input : pretrained model M with L transformer layers, task dataset D (IMDB or WikiText),
        probe in {CMPQ, PMPQ, TDMPQ}

# 1. score layers
CMPQ  (Alg. 1, p.4)
    run tokenized D through M, keep every layer's output
    for each layer i:
        CCA between its output and other layers' outputs      # ? which pairs, components, n
        S_i <- mean of the resulting scores                   # ? map: low correlation -> high S_i
PMPQ  (Alg. 2, p.5)
    acc0 <- accuracy(M, D)
    for each sparsity level s:                                # ? which levels
        for each layer l:
            M' <- clone(M)
            zero the weights of layer l with |w| <= quantile(|w|, s)   # Eqs. 6-7; ? which tensors
            S_l <- acc0 - accuracy(M', D)                     # ? aggregation over s
TDMPQ (Alg. 3, p.6)
    for each layer i:
        save state
        add Gaussian noise to the first parameter tensor of the layer  # Eq. 9; ? noise scale
        S_i <- (sum over batches of loss) / N                 # Eqs. 10-11
        restore state                                         # Eq. 12
    normalise S                                               # ? how

# 2. assign bits (p.3; K-means for CMPQ, p.4)
split S_1..S_L into three groups: highest -> 16 bit, middle -> 8 bit, lowest -> 4 bit

# 3. quantize
for each layer l: W_l <- Q(W_l) with Eq. 1 at b = b_l          # ? INT16 or FP16 for the top class

# 4. evaluate
report accuracy drop (IMDB), perplexity drop (WikiText), CR   # ? reference model, units
```

Notes on the boxes as printed:

- Alg. 2 places the sensitivity computation and the output of layer $l$'s score after the end of the inner loop over layers (lines 8-9, p.5), where $l$ is no longer bound. I read this as a typesetting slip and moved both lines inside the loop.
- Alg. 2 iterates over the layers of an OPT model, and p.4 calls them encoder layers. [FROM MEMORY] OPT is decoder-only.
- Alg. 3 perturbs only the first parameter of each layer (line 3, p.6; text p.5). [FROM MEMORY] In the Hugging Face OPT decoder layer the first registered parameter is the key-projection weight of self-attention. If the code walks parameters in registration order, a whole block is judged by noise on one attention matrix. The PDF does not say which tensor it is.
- Alg. 1, line 1 defines the quantized model, Cr and accuracy drop before any sensitivity is computed. The order of operations is loose.
- The introduction announces a three-stage pipeline (p.2) without naming the stages.

Cost. The paper reports no complexity, runtime or memory for any probe and no calibration size. *Mine*, counted in passes over the dataset:

| Probe | Forward passes | Backward passes | Extra memory |
|---|---|---|---|
| CMPQ | 1 | 0 | L cached feature matrices of size n by d; CCA costs O(n d^2 + d^3) per layer pair |
| PMPQ | 1 + (number of sparsity levels) x L | 0 | one cloned model |
| TDMPQ | L (L + 1 if the base loss is subtracted) | 0 | one saved tensor |

For OPT-350M, L = 24 (Figs. 2-4). The quantization step is one min/max and one rounding pass per layer.

## Experimental setup

- **Models (Table 2, p.8)**: BERT base, BERT large, BERT multilingual base, OPT-125M, OPT-350M, OPT-1.3B, OPT-2.7B. Fig. 9 (p.11) labels the BERT models as uncased base, uncased large and cased multilingual base, and adds a BioBert group that appears nowhere else in the paper. Checkpoint sources and task heads are not stated. p.2 speaks of models trained on IMDB and WikiText, and p.6 and p.11 mention training as well as inference, but no fine-tuning recipe is given.
- **Bit-widths**: 16, 8 or 4 per layer (p.3).
- **Tensors quantized**: weights only (Sec. 3.1, p.3). Activations and KV cache are not quantized and not discussed. Embeddings, heads, LayerNorm and biases are not mentioned.
- **Granularity**: one bit-width per layer, where a layer is a transformer block (Figs. 2-4 index `layer_0` to `layer_23` for OPT-350M). The quantizer range is the min and max of the layer's weights (p.3). Per-channel quantization is mentioned only as something hardware supports (p.2).
- **Calibration data**: described only as small (p.2). Size, source, sequence length and split are not given. Algorithms 1-3 load the task dataset, so the scores appear to be computed on IMDB or WikiText themselves.
- **Evaluation data (Sec. 4.1, p.6)**: WikiText, described as having over 100 million tokens, and IMDB, a binary sentiment task. The WikiText variant is not named. [FROM MEMORY] The token count matches WikiText-103, not WikiText-2. Splits and sample counts are not stated.
- **Metrics (Sec. 4.2, p.6)**: compression ratio (Cr), accuracy drop (Ad), perplexity drop (Pd). No formula is given for Ad or Pd and the reference model is not named.
- **Baseline**: FP16 only, described as Hugging Face FP16 (p.1, p.9). The source of the FP16 numbers is not stated; presumably the authors' own runs. Sec. 4.2 says the methods are compared with previous state-of-the-art methods (p.6), but no other method appears in any table or figure.
- **Hardware (Sec. 4.3, p.6; App. B, p.11)**: BERT on 4 Nvidia GeForce GTX 1080 cards. OPT on an Amazon SageMaker g4dn.12xlarge instance: 48 vCPUs, 192.0 GiB memory, Intel Xeon, 2.5 GHz, 4 GPUs, 64 GB video memory. Total AWS spend about 200 USD (p.11).
- **Sensitivity plots**: Figs. 2-4 show OPT-350M only and do not say which dataset the scores come from.

## Results

### Table 2 (p.8): accuracy drop, perplexity drop and compression ratio

Numbers as printed. Model labels are shortened (the PDF prints BERT base model, BERT large model, BERT multilingual base model). The OPT-350M CMPQ entry 2.81 has no trailing x in the PDF.

| Model | Method | IMDB accuracy drop | IMDB Cr | WikiText perplexity drop | WikiText Cr |
|---|---|---|---|---|---|
| BERT base | CMPQ | 0.03 | 2.18x | 5 | 3.019x |
| | PMPQ | 0.03 | 4x | 4 | 3.21x |
| | TDMPQ | 0.12 | 3.2x | 8 | 3.644x |
| | FP16 | 0.9 | 3.2x | 12 | 2x |
| BERT large | CMPQ | 0.0036 | 3.2x | 2 | 3.055x |
| | PMPQ | 0.1 | 2.9x | 7 | 3.45x |
| | TDMPQ | 0.0084 | 2.45x | 6 | 3.7x |
| | FP16 | 0.38 | 2x | 12 | 2x |
| BERT multilingual base | CMPQ | 0.01 | 3.1x | 10 | 3.33x |
| | PMPQ | 0.00136 | 2.29x | 5 | 2.17x |
| | TDMPQ | 0.0172 | 2.67x | 7 | 3.85x |
| | FP16 | 0.345 | 2x | 12 | 2x |
| OPT-125M | CMPQ | 0.002 | 3.05x | 6 | 2.91x |
| | PMPQ | 0.00184 | 3.59x | 6 | 3.89x |
| | TDMPQ | 0.00184 | 3.15x | 3 | 2.86x |
| | FP16 | 0.4 | 2.5x | 12 | 2x |
| OPT-350M | CMPQ | 0.004 | 2.81 | 7 | 4.33x |
| | PMPQ | 0.002 | 2.60x | 6 | 3.85x |
| | TDMPQ | 0.002 | 3.25x | 8 | 3.14x |
| | FP16 | 0.3 | 2.5x | 10 | 2x |
| OPT-1.3B | CMPQ | 0.02 | 2.57x | 7 | 4.33x |
| | PMPQ | 0.01681 | 2.60x | 8 | 3.85x |
| | TDMPQ | 0.017 | 4.53x | 9 | 3.14x |
| | FP16 | 0.4 | 2.35x | 12 | 2x |
| OPT-2.7B | CMPQ | 0.0176 | 2.4x | 6 | 4.25x |
| | PMPQ | 0.014 | 2.43x | 5 | 3.88x |
| | TDMPQ | 0.015 | 4.55x | 4 | 3.34x |
| | FP16 | 0.3 | 2.5x | 10 | 2x |

Means over the seven models (*my arithmetic*, not in the paper):

| Method | Mean IMDB accuracy drop | Mean IMDB Cr | Mean WikiText perplexity drop | Mean WikiText Cr |
|---|---|---|---|---|
| CMPQ | 0.0125 | 2.76 | 6.14 | 3.60 |
| PMPQ | 0.0237 | 2.92 | 5.86 | 3.47 |
| TDMPQ | 0.0259 | 3.40 | 6.43 | 3.38 |
| FP16 | 0.432 | 2.44 | 11.43 | 2.00 |

Highest Cr per model (*mine*). IMDB: PMPQ on BERT base and OPT-125M; CMPQ on BERT large and multilingual; TDMPQ on OPT-350M, 1.3B and 2.7B. WikiText: TDMPQ on the three BERT models; PMPQ on OPT-125M; CMPQ on OPT-350M, 1.3B and 2.7B.

Every CPTQuant entry has a smaller accuracy drop and a smaller perplexity drop than the FP16 row of the same model. The compression ratios of the three probes differ on every model and dataset, so no two probes are ever compared at a matched budget.

### Table 1 (p.7): per-segment spread of sensitivity

The caption names the quantity "Average Standard Deviation from Mean Sensitivity" (Table 1 caption, p.7) and lists four model sizes (125M, 350M, 1.3B, 2.7B). The table has three columns; there is no 2.7B column.

| Segment | OPT 125M | OPT 350M | OPT 1.3B |
|---|---|---|---|
| First 30% layers | 3.573 | 4.108 | 7.681 |
| Mid 30% layers | 3.183 | 3.451 | 5.724 |
| Remaining layers | NaN | 3.662 | 3.662 |

Which probe produced the sensitivities is not stated. The quantity is not defined. The OPT-125M entry for the remaining layers is NaN, and the OPT-350M and OPT-1.3B entries for that segment are identical.

### Results stated in prose

- OPT-1.3B: CMPQ accuracy drop 0.02 against 0.4 for FP16 (Sec. 4.4, pp.6-7). Matches Table 2.
- TDMPQ compression ratio 4.53 on OPT-1.3B against 2.35 for FP16, attributed to WikiText (Sec. 4.5, p.7). Table 2 lists both numbers in the IMDB column.
- OPT-2.7B on WikiText: PMPQ perplexity drop 5 against 10 for FP16 (Sec. 4.6, p.7). Matches Table 2. TDMPQ is lower still at 4.
- PMPQ compresses a model 4X with an accuracy drop of 0.3 (Sec. 3.3, p.4). Table 2's only 4x entry is PMPQ on BERT base, with a drop of 0.03.

### Figures

| Figure | Page | Content | Printed values |
|---|---|---|---|
| 1 | p.1 | model sizes by year, with a GPU-count curve | model labels from Transformer 0.065 B to GPT-4o 4000 B |
| 2 | p.4 | CMPQ sensitivity per layer, OPT-350M | y ticks 0.000000 to 0.002548; dashed lines labelled 4, 8, 16 bit |
| 3 | p.5 | PMPQ sensitivity per layer, OPT-350M | y ticks 0.0595 to 0.0601; dashed lines labelled 8 bit and 16 bit only |
| 4 | p.6 | TDMPQ sensitivity per layer, OPT-350M | y ticks 0.00 to 2.00; dashed lines labelled 4, 8, 16 bit |
| 5 | p.6 | accuracy drop, three BERT models, log axis | ticks 10^-3 to 10^0 |
| 6 | p.6 | accuracy drop, four OPT models, log axis | ticks 0.0001 to 1.0000 |
| 7 | p.7 | compression ratio, BERT panel and OPT panel | ticks 0.0 to 4.5 and 0 to 5 |
| 8 | p.7 | scatter of `Speedup (x times)` against `Efficiency` | ticks 2.0 to 4.5 and 2.00 to 4.00 |
| 9 | p.11 | three bar panels over 8 models by 4 methods | ticks 0.00 to 1.25, 0 to 4, 0 to 4 |

No figure prints a data value. The observations below are *visual* and qualitative.

- Figs. 2 and 3 order the x-axis as text (`layer_0`, `layer_1`, `layer_10`, ..., `layer_19`, `layer_2`, ...), so the curves do not run in depth order. Fig. 4 is in numeric order.
- Fig. 2 (CMPQ): `layer_0` sits at the bottom of the axis, far below every other layer. `layer_2` is the highest point, on the top tick, followed by `layer_5`. Layers 1, 3, 4 and 6 to 12 lie between the 8-bit and 16-bit lines. Layers 13 to 23 lie between the 4-bit and 8-bit lines, with `layer_22` on the 4-bit line. Under this probe the second half of the network scores lower than the first half.
- Fig. 3 (PMPQ): the 24 points fall on two levels only. The upper level coincides with the 16-bit line and holds layers 0 to 4, 6, 9, 13 and 20 to 23. The lower level lies just under the 8-bit line and holds the other twelve. The whole printed y-range spans 0.0006.
- Fig. 4 (TDMPQ): `layer_23` is the tallest bar and touches the 16-bit line, followed by `layer_21` and `layer_0`. `layer_14` is close to zero. Layers 10, 11, 12 and 14 are below the 4-bit line.
- The paper does not say whether the dashed lines are cluster centres or thresholds, and it prints no per-layer bit assignment for any model. Table 2's compression ratios therefore cannot be re-derived.
- Figs. 5 and 6 agree with the IMDB accuracy-drop column of Table 2. Fig. 7 agrees with the IMDB Cr column except for two FP16 bars (see check 6 below).
- Fig. 8: four markers per method, not labelled by model. Most markers sit on round grid positions. Neither axis is defined anywhere in the paper.

### Appendix results

Appendix B (p.11) adds only the hardware description and Fig. 9. Fig. 9 repeats Table 2 as bar charts and adds four BioBert bars per panel with no numbers and no discussion. Appendix A (p.11) is the CCA formulation and contains no results.

### Consistency checks (*mine*)

1. **FP16 is the worst row.** Table 2 gives FP16 an accuracy drop of 0.3 to 0.9 and a perplexity drop of 10 to 12 on every model. Every mixed 4/8/16-bit model is reported as better, by a factor of 3.8 (BERT large, PMPQ: 0.38 / 0.1) to 254 (BERT multilingual, PMPQ: 0.345 / 0.00136) on accuracy drop. The paper does not explain why a half-precision model loses anything, and the reference against which drops are measured is not named. If the 16-bit class is FP16, a CPTQuant model is the FP16 model with some layers rounded further, so its error should not be systematically smaller than FP16's.
2. **FP16 compression ratio is not constant.** FP16 is 2x for all models in the WikiText column and 3.2x, 2x, 2x, 2.5x, 2.5x, 2.35x, 2.5x in the IMDB column. A float16 copy of a float32 model is exactly 2x, and a storage format cannot depend on the evaluation dataset.
3. **Units of accuracy drop.** Not stated, and neither reading works. As a fraction, FP16's 0.9 on BERT base leaves at most 0.1 accuracy on a two-class task, worse than flipping every prediction. As percentage points, the smallest entries (0.00136 and 0.00184) are fractions of 1.36e-5 and 1.84e-5, less than one example in the IMDB test set of 25,000 reviews [FROM MEMORY for the set size].
4. **Perplexity drop.** Every entry is an integer and FP16 is always 10 or 12. No definition, no baseline perplexity. BERT's own reference title describes it as bidirectional (p.9); how a perplexity is computed for it is not described.
5. **Fig. 9 against Table 2 and Fig. 5 (visual).** In the accuracy-drop panel of Fig. 9 the BERT-base TDMPQ bar is the tallest in the panel, above the 1.00 tick and above the FP16 bar, and the CMPQ and PMPQ bars rise just above the 0.25 tick. Table 2 prints 0.12, 0.03 and 0.03 for these, and Fig. 5 agrees with Table 2. The p.4 sentence that gives PMPQ a drop of 0.3 at 4X agrees with Fig. 9. I cannot tell from the PDF which set is right. A bar above 1.00 also rules out a fraction as the unit.
6. **Fig. 7 against Table 2 and Fig. 9 (visual).** In Fig. 7 the FP16 bars for BERT large and BERT multilingual stand above the 2.5 gridline. Table 2 prints 2x for both, and in Fig. 9 the same bars sit on the 2 tick.
7. **Third panel of Fig. 9.** It is titled as the WikiText perplexity drop, but its printed ticks stop at 4 while Table 2's perplexity drops reach 12. Visually every fourth bar (FP16) sits on the 2 tick and the other bars follow the pattern of Table 2's WikiText Cr column. The panel appears to plot compression ratio under a perplexity title. The BioBert group has no visible bars in this panel.
8. **Duplicates in Table 2.** OPT-350M and OPT-1.3B share all three WikiText Cr values (4.33x, 3.85x, 3.14x) and the PMPQ IMDB Cr (2.60x). PMPQ and TDMPQ have identical accuracy drops on OPT-125M (0.00184) and OPT-350M (0.002) despite different compression ratios. [FROM MEMORY] Both OPT-350M and OPT-1.3B have 24 layers, so equal class counts could give equal ratios, but three coincidences deserve a check.
9. **Table 1 scale.** A standard deviation cannot exceed half the range of the data. The largest printed tick in any OPT-350M sensitivity plot is 2.00 (Fig. 4), and visually no bar goes far beyond it, yet Table 1's OPT-350M entries are 3.451 to 4.108. A z-score reading fails as well: over 24 layers the squared z-scores sum to 24, so the seven or eight layers of a 30% segment cannot average more than about 1.9 in absolute value. The table must be on some other scale (a percentage, for instance), which the paper does not give.
10. **Introduction (p.1).** The text gives GPT-4 about 1 trillion parameters; Fig. 1 labels it 1500 B. The text says GPT-4 needs at least 2TB in FP16 and, a few lines later, 350 GB in FP16 after fine-tuning. 350 GB is 175 B parameters at 2 bytes, which is Fig. 1's GPT-3 label.
11. **References.** The entry cited for AWQ (Lin et al., 2023; p.3) is printed with the title Smoothquant and arXiv:2306.00978 (p.10). `AWQ.md` records that author list and arXiv id as AWQ. The same entry is cited on p.2 as an example of quantization during training. GPTQ is listed twice under two titles (Frantar et al. 2022a and 2022b, p.9) [FROM MEMORY that both are the same paper].
12. **Acknowledgments (p.9)** thank the third author for feedback on an early draft.

## Ablations and sensitivity

There are no ablations. Nothing is varied: not the number of bit classes, the bit-width set, the calibration size, the sparsity level, the noise scale, the number of CCA components, the clustering rule, or the seed. No uniform 4-bit, 8-bit or 16-bit integer model is reported.

The only sensitivity material is Figs. 2-4 (one model, OPT-350M) and Table 1.

- The three probes are never compared with each other or with a direct measurement. No rank correlation is reported. *Visual*: on OPT-350M they disagree. `layer_0` is the lowest layer under CMPQ, on the upper level under PMPQ, and third highest under TDMPQ. `layer_23` is in the low group under CMPQ, on the upper level under PMPQ, and the highest under TDMPQ. `layer_5` is second highest under CMPQ and on the lower level under PMPQ.
- PMPQ on OPT-350M separates layers into just two levels inside a printed y-range of 0.0006 (Fig. 3), with no error bars. *Mine*: the two levels differ by less than that range. Read as a fraction of accuracy, 0.0006 is at most 15 examples on a 25,000-review test set [FROM MEMORY for the set size], so the 8-bit against 16-bit split of this model rests on very little signal.
- The abstract's depth claim (first and last 30% of layers more sensitive, p.1) has no direct support. Table 1 reports a spread, not a level, and uses a 30/30/40 split. *Visual*: the claim fits the PMPQ and TDMPQ profiles of OPT-350M and does not fit the CMPQ profile, where the last layers score low and `layer_0` scores lowest.
- Table 2 implies that the allocation depends on the dataset, since the same model and probe have different Cr on IMDB and WikiText (for example BERT base CMPQ, 2.18x against 3.019x). The paper does not comment on this or test transfer between datasets.

## Limitations

### Stated by the authors

- Experiments use only public datasets; larger language-modelling datasets are left for later (p.9).
- No results on Llama 2 7B, 13B or 70B, for computational reasons (p.9).
- Future work: large vision models (VILA-2.7B is named), Llama-3 and Gemini 1.5, and fine-tuning after quantization with differential learning rates, described as mitigating accuracy loss from quantizing the heads (p.9). Quantizing heads is not part of the method as described in Sec. 3.
- TDMPQ may need further optimisation for complex models; Llama-7B and OPT-2.7B are named (p.8).

### Mine

1. **Unmatched baseline.** FP16 is the only comparison. There is no RTN, uniform INT8 or INT4, GPTQ, AWQ, SmoothQuant or LLM.int8() row, although the related-work section discusses the last four (pp.2-3). On the FP32 reading of Cr, uniform 8-bit weights give 4x, which is more than 36 of the 42 CPTQuant entries in Table 2.
2. **Unmatched budgets.** Compression is an outcome of the clustering, so the three probes are compared at different ratios on every model. No accuracy-against-size curve is given.
3. **No absolute numbers.** Baseline accuracy and perplexity are never reported, only drops, with units and reference undefined (checks 3 and 4).
4. **The FP16 rows are not credible as printed** (checks 1 and 2), and every headline comparison is against them.
5. **No seeds, variance or repeats.** TDMPQ depends on one random draw and K-means on its initialisation. Table 2 gives single values to five decimals.
6. **Possible calibration/test leakage.** The paper never separates a calibration split from the evaluation split, and Algorithms 1-3 score layers on the task dataset. PMPQ's score is task accuracy itself. If scoring and reporting use the same split, the bit allocation is tuned on the test data. The paper does not say either way.
7. **Narrow evaluation.** One classification set and one perplexity set. No generation, reasoning or zero-shot task. Models stop at 2.7B parameters.
8. **Unreported overhead.** No runtime or memory for the probes; PMPQ needs one full evaluation per layer per sparsity level. Speedup and efficiency (abstract; Fig. 8) are never defined, and no kernel, packing format or inference path for mixed 4/8/16-bit weights is described. As described the method is weight-only, which by `LLM-Mixed.md` (QUIK, its Sec. 2) lowers memory traffic but not compute.
9. **Probe validity untested.** No experiment relates any score to the loss caused by actually quantizing that layer.
10. **Block-level granularity.** One bit-width for a whole transformer block ignores differences between the matrices inside it, and TDMPQ probes one tensor per block.
11. **Under-specified method.** See Reproducibility. The paper cannot be re-implemented without guessing.
12. **Claims the tables do not support:**
    - Outperforming state-of-the-art PTQ (p.2, p.8): no such method is measured.
    - More than double the compression of earlier techniques at similar accuracy (p.3): none is measured.
    - Top results for 8-bit quantization on OPT-1.3B and BERT base (p.2): no 8-bit result exists in the paper.
    - Serving OPT-1.3B and OPT-2.7B with half the GPUs of FP16 (p.2): no memory or GPU measurement. By Table 2's own convention the best ratio against FP16 is about 2.28x, and on OPT-2.7B (IMDB) CMPQ at 2.4x and PMPQ at 2.43x are below the FP16 row's 2.5x. The instance has 64 GB over 4 GPUs (p.11), so 16 GB each; OPT-2.7B in FP16 is about 5.4 GB of weights (2.7e9 parameters at 2 bytes) and already fits on one.
    - Higher compression than FP16 (Sec. 4.5, p.7): three IMDB entries are below the FP16 row (BERT base CMPQ 2.18x against 3.2x, and the two OPT-2.7B entries above).
    - PMPQ 11% more compression on classification (p.1, p.8): over the seven models PMPQ's mean IMDB Cr (2.92) is 5.7% above CMPQ (2.76) and 14% below TDMPQ (3.40). The closest I can get to 11% is the BERT models alone, PMPQ 3.06 against TDMPQ 2.77 (+10.5%).
    - TDMPQ 30% more compression on language modelling (p.1, p.8): TDMPQ has the lowest mean WikiText Cr of the three (3.38 against 3.60 and 3.47). It leads only on the BERT models, by 19% over CMPQ and 27% over PMPQ. Its large margins are on OPT in the IMDB column (3.87 against 2.71 and 2.81, +43% and +38%).
    - First and last 30% of layers more sensitive (p.1): not shown by Table 1, and visually contradicted by Fig. 2.
    - OPT-1.3B has a larger spread than the smaller models in all segments (p.8): true for two of the three segments in Table 1; the third is a tie with OPT-350M and NaN for OPT-125M.
    - Versions for convolutional as well as transformer models (p.8): no convolutional experiment.
    - TDMPQ struggling on Llama-7B and OPT-2.7B (p.8): there is no Llama result, and on OPT-2.7B TDMPQ has the lowest perplexity drop (4) and the highest IMDB Cr (4.55x) of the three.
    - Maintaining or even improving accuracy (p.2): every entry in Table 2 is a positive drop.
    - Less overfitting than existing approaches (p.2) and suitability for TensorRT-LLM (p.4): no experiment.

## Relation to other work in this project

Bit allocation across layers:

- **`AMQ.md`**: picks 2, 3 or 4 bits per linear layer under a fixed memory budget, with a search (NSGA-II) scored by JSD on real quantized models. Its sensitivity is measured by actually setting one layer to 2 bits. CPTQuant has no budget, no search and no direct measurement. `AMQ.md` also records that one-shot rank-and-assign allocation from the same sensitivities fails against search (its Table 12); CPTQuant's rule is of that one-shot kind.
- **`BAQ.md`, `Q-Palette.md`**: closed-form allocation from a loss model $c\,2^{-2b}$, giving bits proportional to half the log of per-weight sensitivity. CPTQuant has no error model, and by that rule its 4/8/16 ladder would need sensitivity ratios of $2^{8}$ to $2^{24}$ (my derivation above).
- **`AlphaQ.md`**: an explicit integer program over bit-widths 1 to 4 with a global budget (its Eq. 5). CPTQuant's introduction mentions integer programming (p.2) but the method is clustering.
- **`SliMLLM.md`**: mixed precision at group level with the average held at N bits by pairing (N+1)-bit and (N-1)-bit groups. The budget is fixed by construction; CPTQuant's floats.
- **`KVTuner.md`**: a per-layer precision table chosen offline, for the KV cache. It shares CPTQuant's deployment argument (uniform precision inside a layer keeps kernels simple) but gets the table from a search on task accuracy, and it concludes there is no depth heuristic for sensitivity (its p.19), unlike CPTQuant's first-and-last-30% claim.
- **`AWQ.md`**: rejects keeping individual salient weights in FP16 as hardware-unfriendly (its Sec. 3.1). Layer-level mixing avoids that objection in principle, but CPTQuant does not demonstrate an inference path.
- **`LLM-Mixed.md`** (QUIK): mixed INT4/INT8/FP16 with real GPU kernels and measured speedups, assigning precision by layer role. CPTQuant reports speedup with no kernel and no protocol.

Sensitivity and perturbation:

- **`PerturbationStudy.md`**: treats quantization as a perturbation and finds that the kind of perturbation matters (noise that scales with a value's magnitude is tolerated best, clipping is very harmful). TDMPQ's isotropic Gaussian noise on one tensor and PMPQ's pruning are both different perturbations from rounding.
- **`FirstOrderError.md`** (FOEM): works with the same Taylor expansion, written out, and argues about when the first-order term can be dropped. TDMPQ invokes the expansion by name only.
- **`SignalNoisePTQ.md`**: finds that 4-bit weights mostly preserve quality, 2-bit mostly break it, and 3-bit is where settings separate. CPTQuant's lowest class is 4 bits, so it never enters the regime where allocation matters most.

Baseline practice and numbers:

- **`GPTQ.md`** and **`AWQ.md`** use FP16 as the lossless reference row. CPTQuant's FP16 row has the largest drops in its table.
- **`SmoothQuant.md`** reports the halving of GPUs as a measurement (its Table 10, latency and memory for FP16 on 16 GPUs against INT8 on 8) and cites prior work that INT8 or even INT4 weights do not degrade accuracy (its Sec. 3). `LLM-int8.md` records about 50% memory saved against 16-bit. CPTQuant's half-the-GPUs sentence (p.2) has no measurement behind it, and a plain INT8 baseline is missing.
- Indicative comparison with `GPTQ.md` (GPTQ Table 3, WikiText2, uniform 4-bit, a nominal 8x against FP32). CPTQuant's WikiText variant, split and definition of perplexity drop are unknown, so this is not a matched comparison.

| OPT size | FP16 PPL (`GPTQ.md`) | RTN 4-bit increase | GPTQ 4-bit increase | CPTQuant perplexity drop, CMPQ / PMPQ / TDMPQ | CPTQuant WikiText Cr |
|---|---|---|---|---|---|
| 125M | 27.65 | +9.63 | +3.47 | 6 / 6 / 3 | 2.91x / 3.89x / 2.86x |
| 350M | 22.00 | +3.94 | +2.24 | 7 / 6 / 8 | 4.33x / 3.85x / 3.14x |
| 1.3B | 14.63 | +33.54 | +0.84 | 7 / 8 / 9 | 4.33x / 3.85x / 3.14x |
| 2.7B | 12.47 | +4.45 | +0.40 | 6 / 5 / 4 | 4.25x / 3.88x / 3.34x |

If the units are comparable, every CPTQuant variant reports a larger increase than uniform 4-bit GPTQ on three of the four sizes, at roughly half the compression. The exception is TDMPQ on OPT-125M (3 against 3.47). Against 4-bit RTN, CPTQuant is worse on OPT-350M, better on OPT-125M and OPT-1.3B, and mixed on OPT-2.7B (TDMPQ 4 is below 4.45; PMPQ 5 and CMPQ 6 are above).

What the paper adds to this project: a catalogue of three forward-only layer-scoring probes (representation similarity, pruning response, weight-noise response) and one observation worth testing, that sensitivity may be higher at the two ends of the network. It adds no reliable number. What it contradicts: the standard use of FP16 as the lossless reference, without explanation.

## Open questions and research hooks

1. **Do the probes predict anything?** For OPT-125M to 2.7B and one Llama-class model, measure ground-truth layer sensitivity by quantizing one block at a time with Eq. 1 at 4 and 8 bits and recording the perplexity or JSD change (the `AMQ.md` protocol). Report Spearman correlation of that ranking with the CCA score, the pruning score at several sparsities, and the noise score at several $\sigma$. Hypothesis: the noise score with $\sigma$ matched to the layer's quantization step correlates best, and CCA worst.
2. **Matched-budget test.** At fixed average bits (8, 6, 5), does any 4/8/16 allocation beat uniform INT8, uniform 4-bit RTN or GPTQ? The $2^{-2b}$ argument predicts that a {3,...,8} ladder dominates {4, 8, 16} at every budget.
3. **Reproduce the FP16 rows.** Evaluate FP32 against FP16 on the same checkpoints. The expected difference is near zero. Until the reported 0.3 to 0.9 accuracy drop and 10 to 12 perplexity drop are explained, Table 2 cannot be used.
4. **CCA degeneracy.** Plot the CMPQ ranking against the number of token vectors $n$ relative to the hidden size $d$. Check whether scores collapse towards zero for $n<2d+1$, and whether the near-zero score of `layer_0` in Fig. 2 is an artefact. Compare with CKA or regularised CCA. [FROM MEMORY] SVCCA, PWCCA and CKA were designed for this sample-size problem.
5. **Resolution of the pruning probe.** How many evaluation examples are needed before PMPQ separates 24 layers into more than two levels? Does replacing accuracy by loss help? Does the pruning ranking agree with the min-max rounding ranking, or invert for heavy-tailed layers as argued above?
6. **Better noise probe.** Use antithetic pairs and several draws, set $\sigma_l$ from the layer's own step $\Delta_l(b)$, perturb all matrices of a block, and compare the result with a Hutchinson estimate of $\mathrm{tr}(H_l)$.
7. **Granularity.** Compare per-block allocation with per-matrix allocation. `AMQ.md` and `LLM-Mixed.md` both find that a few specific projections dominate sensitivity.
8. **Transfer of the allocation.** Score on IMDB, evaluate on WikiText and the reverse. Table 2 suggests the allocation is dataset-dependent.
9. **Depth profile.** Test the first-and-last-30% claim with a direct sensitivity measurement across model sizes, and compare with the opposite conclusion `KVTuner.md` reaches for the KV cache.
10. **Is a 16-bit class ever needed for weights?** Count how often a budget-optimal allocation over {4, 8, 16} selects 16 bits for any layer when uniform INT8 is already close to lossless.

## Reproducibility

- **Code**: none. No repository, no URL, no package name beyond CPTQuant (p.2, p.3).
- **Seeds**: none reported. No variance, no repeated runs.
- **Hyperparameters missing**: calibration set, its size and sequence length; batch size; CCA layer pairs, number of components and sample count; the map from correlation to sensitivity; sparsity levels and their aggregation; the mean and variance of the TDMPQ noise and the number of draws; the normalisation in Alg. 3; the clustering rule for PMPQ and TDMPQ and the K-means initialisation; the per-layer bit assignment for every model; whether the 16-bit class is INT16 or FP16; per-tensor or per-channel ranges; which tensors are quantized; what the memory counts include; model checkpoints, task heads and any fine-tuning; the WikiText variant and all splits; the definitions and units of accuracy drop, perplexity drop, speedup and efficiency; how the FP16 baseline was produced.
- **Hardware**: stated (p.6, p.11; see Experimental setup).
- **Runtime**: none. The only cost figure is about 200 USD of AWS usage for the whole project (p.11).
- **Verdict (*mine*)**: no number in the paper can be reproduced from the PDF. The three probes can be re-implemented only by choosing every missing detail oneself, and such a re-implementation would test the ideas, not the reported results.
