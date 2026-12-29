# AdaRound — Up or Down? Adaptive Rounding for Post-Training Quantization

- **Title (p.1, verified):** "Up or Down? Adaptive Rounding for Post-Training Quantization". Matches filename `AdaRound.pdf`.
- **Authors (p.1):** Markus Nagel*, Rana Ali Amjad*, Mart van Baalen, Christos Louizos, Tijmen Blankevoort (* equal contribution).
- **Affiliation (p.1):** Qualcomm AI Research (an initiative of Qualcomm Technologies, Inc.).
- **Venue/date (p.1):** Proceedings of the 37th ICML, Vienna, PMLR 119, 2020. arXiv:2004.10568v2 [cs.LG], 30 Jun 2020.
- **Read coverage:** 12/12 pages read in full from pypdf text extraction (main text pp.1-9, references pp.9-10, Appendix A p.11, Appendix B pp.11-12). Figures 1-4 are images: only captions and the prose describing them were read, so no numbers were taken from the plots themselves. Tables 1-10 extracted cleanly, except that Table 6 row labels were garbled (norm symbols run into the numbers; values are still unambiguous, see below). Equations extracted in broken layout; LaTeX below is my reconstruction of the printed equations.
- **Scope caveat for this sprint:** this is a CNN / vision paper (ResNet18/50, InceptionV3, MobileNetV2, DeeplabV3+). No LLMs, no transformers, no perplexity. Only 4-bit weights (plus 8-bit as a quoted baseline) are evaluated.

## 1. Core problem

Round-to-nearest (RTN) minimises per-weight error but ignores how weight perturbations interact in the task loss. The paper asks: given a fixed grid (scale $s$ fixed beforehand), which of the two neighbours (floor or ceil) should each weight go to so the task loss rises least? Posed as a binary optimisation, then made tractable (pp.1-3).

Motivating evidence (Table 1, p.3; 4-bit, first layer of ResNet18 only, ImageNet top-1): Nearest 52.29; Ceil 0.10; Floor 0.10; Stochastic rounding 52.06 ± 5.52 (100 samples); best of 100 stochastic samples 63.06. Text p.2: 48 of the 100 stochastic samples beat RTN.

## 2. Mathematics

**Grid (Eq. 1, p.1):** $\hat{w} = s\cdot\mathrm{clip}(\lfloor w/s \rceil, n, p)$.

**Taylor expansion (Eqs. 2-6, p.2):**
$$\mathbb{E}[L(x,y,w+\Delta w)-L(x,y,w)] \approx \Delta w^\top g^{(w)} + \tfrac12 \Delta w^\top H^{(w)} \Delta w,$$
with $g^{(w)}=\mathbb{E}[\nabla_w L]$, $H^{(w)}=\mathbb{E}[\nabla^2_w L]$. Gradient term dropped assuming convergence. Toy Example 1 (Eqs. 7-8, p.2): $H=\begin{bmatrix}1&0.5\\0.5&1\end{bmatrix}$ gives $\Delta w_1^2+\Delta w_2^2+\Delta w_1\Delta w_2$; the cross term rewards opposite-sign perturbations, which RTN cannot exploit.

**Binary search space (Eqs. 9-10, p.3):** $\hat{w}^{(\ell)}_i\in\{w^{(\ell),\text{floor}}_i, w^{(\ell),\text{ceil}}_i\}$.

**Per-layer QUBO (Eqs. 11-13, p.3):** ignoring cross-layer weight interactions means assuming a block-diagonal $H^{(w)}$ with one block per layer, giving
$$\arg\min_{\Delta w^{(\ell)}} \mathbb{E}\big[\Delta w^{(\ell)\top} H^{(w^{(\ell)})} \Delta w^{(\ell)}\big]. \tag{13}$$
Two obstacles (p.3): cost/memory of $H$, and NP-hardness.

**From Hessian to local MSE (Eqs. 14-20, p.4).** For a fully connected layer $z^{(\ell)}=W^{(\ell)}x^{(\ell-1)}$:
$$\frac{\partial^2 L}{\partial W^{(\ell)}_{i,j}\partial W^{(\ell)}_{m,o}} = \frac{\partial^2 L}{\partial z^{(\ell)}_i\partial z^{(\ell)}_m}\, x^{(\ell-1)}_j x^{(\ell-1)}_o,$$
$$H^{(w^{(\ell)})}=\mathbb{E}\big[x^{(\ell-1)}x^{(\ell-1)\top}\otimes\nabla^2_{z^{(\ell)}}L\big]. \tag{16}$$
Assumption 1: $\nabla^2_{z^{(\ell)}}L$ is diagonal (Eq. 17; note the resulting $H$ is *not* diagonal). The problem then decouples per output row $k$:
$$\arg\min_{\Delta W_{k,:}}\mathbb{E}\big[\nabla^2_{z}L_{k,k}\cdot\Delta W_{k,:}\,x x^\top \Delta W_{k,:}^\top\big]. \tag{18}$$
Assumption 2: $\nabla^2_z L_{i,i}=c_i$, constant across data samples. Then
$$\arg\min_{\Delta W_{k,:}} \Delta W_{k,:}\,\mathbb{E}[xx^\top]\,\Delta W_{k,:}^\top \;=\; \arg\min_{\Delta W_{k,:}}\mathbb{E}\big[(\Delta W_{k,:}x)^2\big]. \tag{19-20}$$
So the layer-wise pre-activation MSE objective falls out of the task-loss Taylor expansion. Paper's claim (p.4): this is "the best we can do" with no knowledge of the network past the current layer. Eq. 19 is the same $\mathbb{E}[xx^\top]$ quadratic form that later layer-wise LLM PTQ uses as its proxy Hessian [FROM MEMORY: OBQ/GPTQ use $H=2XX^\top$].

**Continuous relaxation (Eqs. 21-24, pp.4-5):**
$$\arg\min_V \|Wx-\tilde{W}x\|_F^2+\lambda f_{reg}(V),\qquad \tilde{W}=s\cdot\mathrm{clip}\big(\lfloor W/s\rfloor+h(V),\,n,\,p\big),$$
$$h(V_{i,j})=\mathrm{clip}\big(\sigma(V_{i,j})(\zeta-\gamma)+\gamma,\,0,\,1\big),\quad \zeta=1.1,\ \gamma=-0.1,$$
$$f_{reg}(V)=\sum_{i,j}\big(1-|2h(V_{i,j})-1|^{\beta}\big),$$
with $\beta$ annealed high to low (free movement early, pushed to $\{0,1\}$ late; Fig. 2, p.5). Rectified sigmoid from Louizos et al. 2018, chosen for non-vanishing gradients near 0/1. Described as an instance of Hopfield methods (p.5).

**Asymmetric reconstruction (Eq. 25, p.5), the final objective:**
$$\arg\min_V \big\|f_a(Wx)-f_a(\tilde{W}\hat{x})\big\|_F^2+\lambda f_{reg}(V),$$
where $\hat{x}$ is the layer input with all preceding layers already quantized, and $f_a$ the activation function. The target uses FP weights on FP input $x$; the quantized layer sees quantized-path input $\hat x$.

**Bias-correction link (Eq. 26, p.8):** $\mathbb{E}[Wx]-\mathbb{E}[\hat{W}x]=\arg\min_{\hat b}\mathbb{E}\|Wx-(\hat{W}x+\hat b)\|_F^2$, i.e. bias correction minimises the same MSE over a far smaller variable.

**Appendix B (pp.11-12, Eqs. 27-37):** same derivation for conv layers. With $\partial^2L/\partial z_{i,j,c^o_1}\partial z_{k,m,c^o_2}=c_{c^o_1}$ iff $i=k,j=m,c^o_1=c^o_2$ else 0 (Eq. 30), the QUBO becomes $\mathbb{E}\big[\sum_{c^o}c_{c^o}\|\Delta W_{:,:,:,c^o}*x\|_F^2\big]$ (Eq. 35), separable per output channel (Eq. 37). Note the constant is per output channel and shared across spatial positions.

## 3. Algorithm (pseudocode, assembled from pp.4-6)

```
Input: pretrained FP net (BN folded), calibration set of unlabelled images, bit-width b
for each layer l in order (first to last):
    s_l <- argmin_s || W_l - RTN(W_l; s) ||_F^2          # grid fixed before rounding (p.6)
    x     <- FP input to layer l (FP network)
    x_hat <- input to layer l with layers 1..l-1 already quantized
    V <- init                                             # init value NOT stated in the paper
    for it in 1..10k (20k for Table 7):                   # Adam, default hyper-params, batch 32
        W_soft = s_l * clip(floor(W_l/s_l) + h(V), n, p)
        loss = || f_a(W_l x) - f_a(W_soft x_hat) ||_F^2 + lambda * f_reg(V; beta)
        anneal beta high -> low
        V <- Adam step
    W_hat_l = s_l * clip(floor(W_l/s_l) + 1[h(V) >= 0.5], n, p)   # hardening rule not stated;
                                                                  # paper says h converges to 0/1 (Fig. 3)
```
Not given in the PDF: $\lambda$, the $\beta$ schedule endpoints, initialisation of $V$, learning rate beyond "default". These exist in later public implementations [FROM MEMORY: AIMET/BRECQ code uses beta 20 -> 2, lambda 0.01, warm-up 20%]; do not cite them to this paper.

## 4. Experimental setup (p.6)

- BN folded into adjacent layers. Symmetric 4-bit weights, **per-layer** scale, scale set by weight-MSE under RTN. Activations FP32 unless stated. First and last layer are quantized (p.8 contrasts with competitors that skip them).
- ResNet18 from torchvision, FP baseline 69.68%. Mean ± std over 5 seeds, ImageNet val top-1.
- **Calibration:** 1024 unlabelled images from the ImageNet *training* set, Adam default hyper-params, 10k iterations, batch 32. Table 7 uses 2048 images and 20k iterations (p.8). DeeplabV3+ uses 512 images because inputs are larger (p.8).
- **Compute:** ResNet18 takes "only 10 minutes on a single Nvidia GTX 1080 Ti" (p.6). Relaxation vs cross-entropy QUBO solver: "several hours to a few minutes" (p.6). Full-Hessian objective on all layers: N/A, computationally infeasible (Table 2).

## 5. Empirical numbers (all 4-bit weights, ImageNet top-1 %, ResNet18 unless noted)

**Table 2 (p.6), approximation ladder** — First layer / All layers:
- Nearest: 52.29 / 23.99
- $H^{(w)}$ task loss (Eq. 13): 68.62 ± 0.17 / N/A
- Local MSE loss (Eq. 20): 69.39 ± 0.04 / 65.83 ± 0.14
- Continuous relaxation (Eq. 21): 69.58 ± 0.03 / 66.56 ± 0.12

Note: local MSE beats the task-loss Hessian objective on the first layer (69.39 vs 68.62). The paper reads this as "does not degrade"; both QUBOs are solved by the cross-entropy method, so solver quality is confounded with objective quality.

**Table 3 (p.7), design choices** — First layer / All layers:
- Sigmoid + T annealing: 69.31 ± 0.21 / 65.22 ± 0.67
- Sigmoid + $f_{reg}$: 69.58 ± 0.03 / 66.25 ± 0.15
- Rect. sigmoid + $f_{reg}$: 69.58 ± 0.03 / 66.56 ± 0.12

**Table 4 (p.7), reconstruction target:** Layer-wise (Eq. 21) 66.56 ± 0.12; Asymmetric 68.37 ± 0.07; Asymmetric + ReLU 68.60 ± 0.09.

**Table 5 (p.7), STE vs AdaRound on Eq. 25:** Nearest 23.99; STE 66.63 ± 0.06; AdaRound 68.60 ± 0.09. STE run has no $f_{reg}$ and lets weights move beyond floor/ceil; authors attribute the gap to biased STE gradients (stated as belief, not tested).

**Table 6 (p.7), grid choice** — Nearest / AdaRound (row labels garbled in extraction; order is as described in the text p.7):
- Min-Max: 0.23 / 61.96 ± 0.04
- $\|W-\bar{W}\|_F^2$: 23.99 / 68.60 ± 0.09
- $\|Wx-\bar{W}\hat{x}\|_F^2$: 42.89 / 68.62 ± 0.08

**Table 7 (p.8), literature comparison** — ResNet18 / ResNet50 / InceptionV3 / MobileNetV2:
- Full precision 32/32: 69.68 / 76.07 / 77.40 / 71.72
- DFQ 8/8: 69.7 / - / - / 71.2
- Nearest 4/32: 23.99 / 35.60 / 1.67 / 8.09
- OMSE+opt 4*/32: 67.12 / 74.67 / 73.66 / -
- OCS 4/32: - / 66.2 / 4.8 / -
- **AdaRound 4/32: 68.71 ± 0.06 / 75.23 ± 0.04 / 75.76 ± 0.09 / 69.78 ± 0.05†**
- DFQ (our impl.) 4/8: 38.98 / 52.84 / - / 46.57
- Bias corr (Banner) 4*/8: 67.4 / 74.8 / 59.5 / -
- **AdaRound w/ act quant 4/8: 68.55 ± 0.01 / 75.01 ± 0.05 / 75.72 ± 0.09 / 69.25 ± 0.06†**

(* per-channel quantization; † uses CLE preprocessing.) Activation quantizer: 8-bit, min/max range (p.8).

**Table 8 (p.8):** Nearest 23.99; empirical bias correction 38.87; AdaRound 68.60 ± 0.09.

**Table 9 (p.9), DeeplabV3+ (MobileNetV2 backend), Pascal VOC mIOU:** FP 72.94; DFQ 8/8 72.33; Nearest 4/8 6.09; DFQ (our impl.) 4/8 14.45; AdaRound 4/32 70.89 ± 0.33; AdaRound 4/8 70.86 ± 0.37.

**Table 10 (Appendix A, p.11), QUBO solvers, first layer:** Nearest 52.29; cross-entropy method 68.62 ± 0.17; qbsolv 41.98 ± 3.04.

**Figure 1 (p.3):** scatter of Eq. 13 cost vs accuracy for 100 stochastic roundings of layer 1; "clear correlation" (no coefficient reported). **Figure 3 (p.5):** $h(V)$ before vs after optimisation; all converge to 0 or 1, with many flipped relative to RTN (no flip fraction reported).

## 6. Calibration sensitivity

Only evidence is Figure 4 (p.8) and its prose (p.7), "Optimization robustness to data":
- Varies number of calibration images and the source dataset (ImageNet, Pascal VOC, MS COCO).
- "Even with as little as 256 images" the model is within 2% of FP32 accuracy.
- Out-of-distribution but similar-domain unlabelled images (VOC, COCO): "less than 0.2% degradation on average".
- Authors' reading: calibration data need not be fully representative of the training set.
- Exact per-point values are in the plot only and were not extractable; x-axis range not recoverable from text.
- Not studied: variance across different calibration *subsets* of the same size (the ± is over seeds; not stated whether seeds resample the images), overfitting of the rounding to the calibration set, or calibration/test gap. 1024 vs 2048 images and 10k vs 20k iterations are changed together between ablations and Table 7 (68.60 vs 68.71 on ResNet18), so their effects cannot be separated.

## 7. 2 / 3 / 4-bit behaviour

**Nothing at 2 or 3 bits.** Every AdaRound number is 4-bit weights (W4/A32 or W4/A8). 8-bit appears only as quoted DFQ baselines. The Taylor/QUBO approximation is justified "even for 4 bit" via Fig. 1 (p.3), with the explicit caveat that dropping higher-order terms holds "as long as $\Delta w$ is not too large" (p.2). No claim is made below 4 bits; the restriction of the search space to floor/ceil and the second-order argument are both untested there. [FROM MEMORY: BRECQ and later work report AdaRound degrading sharply at 2-bit; not in this PDF.]

## 8. Cross-layer error and error propagation

- **Cross-layer Hessian terms are dropped by assumption** (p.3): block-diagonal $H^{(w)}$, one block per layer. No experiment measures what this costs; the full-network Hessian objective is "N/A" in Table 2.
- **Within-layer:** $\nabla^2_z L$ assumed diagonal and data-independent, so output units/channels decouple (Eq. 18, Eq. 37). Cross-output-channel interaction inside a layer is therefore also dropped.
- **Error accumulation is addressed only through the input side:** Eq. 25 feeds the quantized-path input $\hat x$ while matching the FP output $f_a(Wx)$. Stated motivation (p.5): plain layer-by-layer optimisation "does not account for the quantization error introduced due to the previous layers".
- **Size of the effect (Table 4, p.7):** 66.56 -> 68.37 (+1.81) from asymmetric reconstruction, -> 68.60 (+0.23) from including ReLU. This is the paper's only quantitative evidence on cross-layer error, and it is the largest single gain after the move away from RTN.
- First-layer-only vs all-layers gap: RTN 52.29 -> 23.99; relaxation 69.58 -> 66.56 (Table 2), i.e. per-layer errors compound even when each layer is individually near-lossless.
- No downstream-aware term: later layers cannot compensate for earlier ones except by seeing $\hat x$; no block-wise or end-to-end objective.

## 9. Hidden assumptions and implementation tricks

- Network trained to convergence, so the gradient term vanishes (p.2-3). Not verified.
- Scale $s$ fixed before rounding; joint step-size and rounding optimisation is declared "non-trivial" because changing $s$ changes the QUBO (p.7).
- Search restricted to floor/ceil. Clipped weights still follow Eq. 22's clip.
- Cross-entropy-method QUBO solver is initialised near RTN via stochastic-rounding probabilities (p.6, App. A); qbsolv without that initialisation is *worse than RTN* (41.98 vs 52.29, Table 10). Authors attribute this to initialisation ("we believe"), so the first-layer Hessian result depends on a good starting point.
- MobileNetV2 results need CLE preprocessing (Table 7 dagger).
- Competitor rows marked * use per-channel quantization, and some skip first/last layers (p.8); AdaRound is per-layer and quantizes all layers, so the comparison is conservative for AdaRound.
- Footnote 1 (p.3): method is "equally applicable" to per-channel quantization; not shown.
- Explicit regulariser lowers variance vs temperature annealing (Table 3: ±0.67 -> ±0.15 all layers).

## 10. Buried in appendices

- App. A: an off-the-shelf QUBO solver loses to RTN; random rounding choices are on average much worse than choices near RTN, so the neighbourhood of RTN is where good solutions live.
- App. B: for conv layers the curvature constant is per output channel and shared across spatial positions (Eq. 30), a stronger assumption than the FC case states.

## 11. Contradictions with other work, as stated in the paper

- Against the field's default: RTN "is not the best we can do" (abstract, p.1).
- Bias correction (Banner et al. 2019; Finkelstein et al. 2019; Nagel et al. 2019) treats only "a specific symptom" of RTN error; under an identical setup it reaches 38.87 vs 68.60 (Table 8, pp.7-8).
- Prior layer-wise MSE work (Zhang et al. 2016; He et al. 2017; Wang et al. 2018; Stock et al. 2020; Choukroun et al. 2019) used the same objective without the task-loss derivation (p.4).
- Classical Hopfield temperature annealing underperforms the explicit regulariser "even after an extensive hyper-parameter search" (p.6).
- STE-based optimisation, despite a larger search space, loses to AdaRound (Table 5).
- DFQ "drastically drops" at 4-bit weights (p.8; 38.98 on ResNet18, 14.45 mIOU on DeeplabV3+).

## 12. Limitations and open questions

- 4-bit only; no 2/3-bit, no mixed precision (explicitly left out, p.6).
- CNNs only; no attention/transformer layers, no language tasks.
- Cost of the block-diagonal and diagonal-$\nabla^2_zL$ assumptions is never isolated at full-network scale.
- Calibration sensitivity is shown for count and dataset source only, in one figure, on one model.
- $\lambda$, $\beta$ schedule and $V$ initialisation are not reported, so the paper alone is not reproducible.
- Activation quantization is plain min/max 8-bit; no interaction study between activation quantization and rounding.
- Open for LLM PTQ: whether the constant-diagonal $\nabla^2_z L$ assumption and the input-only treatment of propagated error (Eq. 25) hold at transformer depth and at 2-3 bits.
