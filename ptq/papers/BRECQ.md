# BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction

- **PDF**: `ptq/inbox/pdf/BRECQ.pdf` (title on p.1 matches the filename)
- **Authors (p.1)**: Yuhang Li (1,2, equal contribution), Ruihao Gong (2, equal contribution), Xu Tan (2), Yang Yang (2), Peng Hu (2), Qi Zhang (2), Fengwei Yu (2), Wei Wang (no affiliation superscript survives in the extracted text), Shi Gu (1, corresponding author)
- **Affiliations (p.1)**: 1 University of Electronic Science and Technology of China; 2 SenseTime Research
- **Venue / date / id (p.1)**: "Published as a conference paper at ICLR 2021"; arXiv:2102.05426v2 [cs.LG], 25 Jul 2021
- **Code (p.1)**: https://github.com/yhhhli/BRECQ
- **Read coverage**: all 16 pages of pypdf-extracted text, read in full. Main text pp.1-9, references pp.10-12, Appendix A (proof) p.12, Appendix B (B.1-B.4.4) pp.13-16. Figures were read only through their captions and the numeric data labels that survive text extraction (Fig. 2, 3, 4); curve shapes were not seen. No instructions addressed to the reader were found in the PDF.
- **Scope warning for the LLM sprint**: this is a CNN paper (ImageNet classification, MS COCO detection). There are no transformers, no language models, no perplexity numbers, and no sequence length anywhere in it. Everything below about "blocks" refers to CNN residual/bottleneck blocks.

## 1. Core problem

PTQ with layer-wise reconstruction (AdaRound, AdaQuant, Bit-Split) works at 4 bits but fails at 2-bit weights. The paper's diagnosis (p.1, p.3): layer-wise reconstruction rests on a layer-diagonal Hessian, and "when Δw grows higher, the former assumptions do not hold" - cross-layer dependency in the Hessian can no longer be ignored. The opposite extreme, reconstructing the final network output, models all dependencies but overfits the ~1024 calibration samples. BRECQ picks an intermediate unit, the block, and weights the block-output error with a diagonal Fisher approximation.

## 2. Mathematics

### 2.1 Setup (p.2)

Forward pass, Eq. (1): $x^{(\ell+1)} = h(z^{(\ell)}) = h(W^{(\ell)}x^{(\ell)} + b^{(\ell)})$, $h$ = ReLU. Bias analysis is omitted.

Uniform symmetric grid: $Q^{u,sym}_b = s \times \{-2^{b-1},\dots,0,\dots,2^{b-1}-1\}$. Eq. (2) is the parameter-space objective $\min \|\hat w - w\|_F^2$; Eq. (3) is the real target $\min \mathbb{E}[L(\hat w)]$.

Taylor expansion (Eq. 4, from Nagel et al. 2020):
$$\mathbb{E}[L(w+\Delta w)] - \mathbb{E}[L(w)] \approx \Delta w^T \bar g(w) + \tfrac12 \Delta w^T \bar H(w)\Delta w ,$$
with $\bar g \approx 0$ at a converged minimum.

AdaRound's two assumptions, as restated on p.3:
1. Layers are mutually independent, so the Hessian is layer-diagonal and Kronecker-factored: $\bar H(w^{(\ell)}) = \mathbb{E}[x^{(\ell)}x^{(\ell),T} \otimes H(z^{(\ell)})]$.
2. $H(z^{(\ell)}) = c \cdot I$, independent of the data.

Together these give layer-wise MSE reconstruction of $z = Wx$. (Footnote 1, p.3: the paper says "layer-diagonal Hessian" for what is normally called block-diagonal, because "block" here means a CNN building block.)

### 2.2 Cross-layer dependency and Theorem 3.1 (pp.3, 12)

With network output $z^{(n)} = f(\theta) \in \mathbb{R}^m$ and $\theta = \mathrm{vec}[w^{(1),T},\dots,w^{(n),T}]^T$, Eq. (5):
$$\frac{\partial^2 L}{\partial\theta_i\partial\theta_j} = \sum_{k=1}^m \frac{\partial L}{\partial z^{(n)}_k}\frac{\partial^2 z^{(n)}_k}{\partial\theta_i\partial\theta_j} + \sum_{k,l=1}^m \frac{\partial z^{(n)}_k}{\partial\theta_i}\frac{\partial^2 L}{\partial z^{(n)}_k\partial z^{(n)}_l}\frac{\partial z^{(n)}_l}{\partial\theta_j}.$$
At convergence $\nabla_{z^{(n)}}L \approx 0$, so the first term is dropped and the Hessian becomes the Gauss-Newton matrix, Eq. (6):
$$H(\theta) \approx G(\theta) = J_{z^{(n)}}(\theta)^T H(z^{(n)}) J_{z^{(n)}}(\theta).$$

**Theorem 3.1 (Eq. 7).** For an n-layer feedforward ReLU network with all weights quantized,
$$\arg\min_{\hat\theta} \Delta\theta^T \bar H(\theta)\Delta\theta \approx \arg\min_{\hat\theta} \mathbb{E}\big[\Delta z^{(n),T} H(z^{(n)}) \Delta z^{(n)}\big].$$

Derivation (Appendix A.1, p.12, Eqs. 12-15):
1. Expand the quadratic form: $\Delta\theta^T H \Delta\theta = \sum_{i,j}\Delta\theta_i\Delta\theta_j \,\partial^2L/\partial\theta_i\partial\theta_j$ (Eq. 12).
2. Substitute the GN term (Eq. 13) and reorder sums (Eqs. 14a-14c):
$$= \sum_{k,l}\frac{\partial^2 L}{\partial z^{(n)}_k \partial z^{(n)}_l}\Big(\sum_i \Delta\theta_i \frac{\partial z^{(n)}_k}{\partial\theta_i}\Big)\Big(\sum_j \Delta\theta_j\frac{\partial z^{(n)}_l}{\partial\theta_j}\Big) = (J\Delta\theta)^T H(z^{(n)}) (J\Delta\theta).$$
3. First-order Taylor of the output change (Eq. 8 / 15): $\Delta z^{(n)} = \hat z^{(n)} - z^{(n)} \approx J_{z^{(n)}}(\theta)\Delta\theta$. Substituting gives $\Delta z^{(n),T}H(z^{(n)})\Delta z^{(n)}$.

Printed typos in the appendix, as extracted: Eq. (13) has $\partial z_k/\partial\theta_l$ where $\theta_i$ is meant, and the second factor of Eq. (14c) has $z_k$ where $z_l$ is meant. The reordered form above is my corrected reading.

Remark 3.1 (p.3): the same transformation holds for activation quantization with $\Delta\gamma = \mathrm{vec}[\Delta x^{(1),T},\dots,\Delta x^{(n),T}]^T$.

Two approximations are stacked here: GN (drops the term with $\nabla_z L$) and linearisation of the output in $\Delta\theta$. The second is the same kind of small-perturbation assumption the paper criticises layer-wise methods for at 2 bits; the paper does not discuss this tension.

### 2.3 Block-diagonal Hessian (p.4)

If layers $k..\ell$ form a block with $\tilde\theta = \mathrm{vec}[w^{(k),T},\dots,w^{(\ell),T}]^T$:
$$\Delta\tilde\theta^T \bar H(\tilde\theta)\Delta\tilde\theta = \mathbb{E}\big[\Delta z^{(\ell),T}H(z^{(\ell)})\Delta z^{(\ell)}\big].$$
This keeps intra-block off-diagonal terms and drops inter-block ones. Four granularities are defined (p.4): layer, block, stage, network; Fig. 1b (p.4) pictures them as nested sub-blocks of the Hessian.

### 2.4 Fisher approximation of the pre-activation Hessian (p.5)

Instead of $H(z^{(\ell)}) = cI$, use the diagonal Fisher Information Matrix. Eq. (9): $\bar F(\theta) = \mathbb{E}[\nabla_\theta\log p_\theta(y|x)\nabla_\theta\log p_\theta(y|x)^T] = -\mathbb{E}[\nabla^2_\theta \log p_\theta(y|x)]$. The diagonal of the pre-activation FIM is the squared gradient, giving the working objective, Eq. (10):
$$\min_{\hat w}\ \mathbb{E}\Big[\Delta z^{(\ell),T}\,\mathrm{diag}\Big(\big(\tfrac{\partial L}{\partial z^{(\ell)}_1}\big)^2,\dots,\big(\tfrac{\partial L}{\partial z^{(\ell)}_a}\big)^2\Big)\,\Delta z^{(\ell)}\Big].$$
Outputs with larger gradient magnitude get more weight in the reconstruction. The paper concedes the Hessian = FIM identity needs the model distribution to match the data distribution, and says "this is the best we can do" (p.5).

### 2.5 Optimiser parameterisation (Appendix B.4.1, pp.14-15)

Weights use AdaRound, Eq. (16): $\hat w = s \cdot \mathrm{clip}(\lfloor w/s\rfloor + \sigma(v), n, p)$, with objective Eq. (17):
$$\arg\min_v\ \mathbb{E}\big[\Delta z^{(\ell),T}\mathrm{diag}((\partial L/\partial z^{(\ell)}_i)^2)\Delta z^{(\ell)}\big] + \lambda\sum_i\big(1 - |2\sigma(v_i)-1|^\beta\big),$$
$\beta$ annealed downward so $\sigma(v)$ becomes binary.

Activations use learned step size (LSQ), Eq. (18), p.15: $\partial L_q/\partial s = \partial L_q/\partial\hat x$ if $x > n$; $\partial L_q/\partial\hat x\,(\hat x/s - x/s)$ if $0 \le x < \alpha$; $0$ if $x \le 0$. The bounds are printed inconsistently ($n$ in one branch, $\alpha$ in the other). All step sizes in the block are optimised.

### 2.6 Mixed precision (p.6)

Eq. (11): $\min_c L(\hat w, c)$ s.t. $H(c) \le \delta$, $c \in \{2,4,8\}^n$, where $H(\cdot)$ here is a hardware cost function (symbol reused). The loss is split into diagonal (per-layer) and off-diagonal (cross-layer) sensitivity. Off-diagonal terms are restricted to within a block, and only 2-bit permutations are examined because "4-bit and 8-bit quantization nearly do not drop the final accuracy". Search is a genetic algorithm (Algorithm 2, p.15).

## 3. Algorithm

Algorithm 1 (p.5), with details from B.4.4 (p.16):

```
Input: pretrained FP model (BN folded, BN stats frozen), calibration set, iterations T
for block i = 1..N of the FP model:
    collect block input x(i), FP block output z(i), gradient g(z(i)) = dL/dz(i)
    for j = 1..T:                                  # T = 2e4, batch 32
        zq = quantized block output;  dz = z(i) - zq
        loss = E[ dz^T diag(g^2) dz ] + lambda * sum(1 - |2 sigma(v) - 1|^beta)   # Eq. 10 / 17
        update rounding variables v of ALL weights in the block (Eq. 16), Adam, lr 1e-3
        if activation quantization enabled:
            update activation step sizes in the block (Eq. 18), Adam, lr 4e-5
    after optimisation: store per-layer sensitivity; for 2-bit also intra-block (pairwise) sensitivity
return quantized model, sensitivity lookup table
```

Algorithm 2 (p.15), genetic mixed-precision search: population 50, 100 iterations, mutation probability 0.1, initial population Gaussian samples rounded to {0,1,2} -> {2,4,8} bits; each iteration keeps TopK by fitness (Eq. 11), fills S/2 by crossover and S/2 by mutation, rejecting candidates that violate $H(c) < \delta$; then run a full block reconstruction on the best configuration. Fitness and hardware cost come from the lookup table; the search takes "about 3 seconds" (p.16).

Algorithm 1 as printed does not say whether the block input $x(i)$ is taken from the FP model or from the already-quantized prefix. The text never resolves this. [FROM MEMORY] The released code feeds quantized-prefix inputs and FP-model targets; verify against the repository before citing.

## 4. Empirical numbers

All ImageNet top-1 (%). First and last layer kept at 8-bit unless stated (p.7). "*" = the BRECQ authors' own implementation of the baseline.

### Table 1 (p.6) - reconstruction granularity, 2-bit weights, FP activations

| Model | Layer | Block | Stage | Net |
|---|---|---|---|---|
| ResNet-18 | 65.19 | 66.39 | 66.01 | 54.15 |
| MobileNetV2 | 52.13 | 59.67 | 54.23 | 40.76 |

### Table 2 (p.7) - weight-only quantization (activations FP)

| Method | W/A | ResNet-18 | ResNet-50 | MobileNetV2 | RegNet-600MF | RegNet-3.2GF | MnasNet-2.0 |
|---|---|---|---|---|---|---|---|
| Full precision | 32/32 | 71.08 | 77.00 | 72.49 | 73.71 | 78.36 | 76.68 |
| Bias Correction* | 4/32 | 50.43 | 64.64 | 62.82 | 67.09 | 71.73 | 72.31 |
| OMSE | 4/32 | 67.12 | 74.67 | - | - | - | - |
| AdaRound | 4/32 | 68.71 | 75.23 | 69.78 | 71.97* | 77.12* | 74.87* |
| AdaQuant | 4/32 | 68.82 | 75.22 | 44.78 | - | - | - |
| Bit-Split | 4/32 | 69.11 | 75.58 | - | - | - | - |
| **BRECQ** | 4/32 | 70.70±0.07 | 76.29±0.04 | 71.66±0.04 | 73.02±0.09 | 78.04±0.04 | 76.00±0.02 |
| Bias Correction* | 3/32 | 12.85 | 7.97 | 10.89 | 28.82 | 17.95 | 40.72 |
| AdaRound* | 3/32 | 68.07 | 73.42 | 64.33 | 67.71 | 72.31 | 69.33 |
| AdaQuant* | 3/32 | 58.12 | 67.61 | 12.56 | - | - | - |
| Bit-Split | 3/32 | 66.75 | 73.24 | - | - | - | - |
| **BRECQ** | 3/32 | 69.81±0.05 | 75.61±0.09 | 69.50±0.12 | 71.48±0.07 | 77.22±0.04 | 74.58±0.08 |
| Bias Correction* | 2/32 | 0.13 | 0.12 | 0.14 | 0.18 | 0.11 | 0.11 |
| AdaRound* | 2/32 | 55.96 | 47.95 | 32.54 | 25.66 | 24.70 | 30.60 |
| AdaQuant* | 2/32 | 0.30 | 0.49 | 0.11 | - | - | - |
| **BRECQ** | 2/32 | 66.30±0.12 | 72.40±0.12 | 59.67±0.13 | 65.83±0.13 | 73.88±0.14 | 67.13±0.13 |

### Table 3 (p.7) - fully quantized, 4-bit activations

| Method | W/A | ResNet-18 | ResNet-50 | MobileNetV2 | RegNet-600MF | RegNet-3.2GF | MNasNet-2.0 |
|---|---|---|---|---|---|---|---|
| ACIQ-Mix | 4/4 | 67.0 | 73.8 | - | - | - | - |
| ZeroQ* | 4/4 | 21.71 | 2.94 | 26.24 | 28.54 | 12.24 | 3.89 |
| LAPQ | 4/4 | 60.3 | 70.0 | 49.7 | 57.71* | 55.89* | 65.32* |
| AdaQuant | 4/4 | 67.5 | 73.7 | 34.95* | - | - | - |
| Bit-Split | 4/4 | 67.56 | 73.71 | - | - | - | - |
| **BRECQ** | 4/4 | 69.60±0.04 | 75.05±0.09 | 66.57±0.67 | 68.33±0.28 | 74.21±0.19 | 73.56±0.24 |
| ZeroQ* | 2/4 | 0.08 | 0.08 | 0.10 | 0.10 | 0.05 | 0.12 |
| LAPQ* | 2/4 | 0.18 | 0.14 | 0.13 | 0.17 | 0.12 | 0.18 |
| AdaQuant* | 2/4 | 0.21 | 0.12 | 0.10 | - | - | - |
| **BRECQ** | 2/4 | 64.80±0.08 | 70.29±0.23 | 53.34±0.15 | 59.31±0.49 | 67.15±0.11 | 63.01±0.35 |

There is no 3/4 row; 3-bit appears only in the weight-only Table 2.

### Table 4 (p.7) - comparison with QAT

| Model | Method | W/A | Acc. | Size | Training data | GPU hours |
|---|---|---|---|---|---|---|
| ResNet-18 (FP 71.08) | ZeroQ | 4/4 | 21.20 | 5.81 MB | 0 | 0.008 |
| | BRECQ | 4/4 | 69.60 | 5.81 MB | 1024 | 0.4 |
| | BRECQ w/ distilled data | 4/4 | 69.32 | 5.81 MB | 0 | 0.4 |
| | PACT | 4/4 | 69.2 | 5.81 MB | 1.2 M | 100 |
| | DSQ | 4/4 | 69.56 | 5.81 MB | 1.2 M | 100 |
| | LSQ | 4/4 | 71.1 | 5.81 MB | 1.2 M | 100 |
| MobileNetV2 (FP 72.49) | BRECQ | 4/4 | 66.57 | 2.26 MB | 1024 | 0.8 |
| | PACT | 4/4 | 61.40 | 2.26 MB | 1.2 M | 192 |
| | DSQ | 4/4 | 64.80 | 2.26 MB | 1.2 M | 192 |
| | BRECQ | Mixed/8 | 70.74 | 1.38 MB | 1024 | 3.2 |
| | HAQ | Mixed/8 | 70.90 | 1.38 MB | 1.2 M | 384 |

ZeroQ ResNet-18 4/4 is 21.20 here and 21.71 in Table 3 (the paper does not comment). LSQ at 71.1 is still above BRECQ at 69.60, so "on a par with QAT" holds against PACT/DSQ, not LSQ.

### Table 5 (p.8) - MS COCO box mAP, 8-bit activations

| Detector | Backbone | FP 32/32 | BiasCorr* 8/8 | BiasCorr* 4/8 | AdaRound* 4/8 | AdaRound* 2/8 | ZeroQ 4MP/8 | BRECQ 8/8 | BRECQ 4/8 | BRECQ 2/8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Faster RCNN | ResNet-18 | 34.55 | 34.30 | 0.84 | 33.96 | 23.01 | - | 34.53 | 34.34 | 31.82 |
| | ResNet-50 | 38.55 | 38.25 | 0.25 | 37.58 | 19.63 | - | 38.54 | 38.29 | 34.23 |
| | MobileNetV2 | 33.44 | 33.24 | 18.39 | 32.77 | 16.35 | - | 33.40 | 33.18 | 27.54 |
| RetinaNet | ResNet-18 | 33.20 | 33.00 | 0.04 | 32.59 | 19.93 | - | 33.14 | 33.01 | 31.42 |
| | ResNet-50 | 36.82 | 36.68 | 0.07 | 36.00 | 19.97 | 33.7 | 36.73 | 36.65 | 34.75 |
| | MobileNetV2 | 32.63 | 32.60 | 18.47 | 31.89 | 14.10 | - | 32.57 | 32.31 | 27.59 |

Column assignment is reconstructed from a two-row header that extraction flattened ("32/32 8/8 4/8 4/8 2/8 4MP/8 8/8 4/8 2/8"); it is consistent with the text on p.8 (0.21 mAP drop for 4-bit ResNet-18 Faster RCNN: 34.55 -> 34.34; "outperforms ... ZeroQ by 3% mAP": 36.65 vs 33.7).

### Table 6 (p.13) - first/last layer, activations 8-bit

The check/cross marks in the "No Quantization: First / Last" columns were lost in extraction. Row meanings below are **inferred** from size and latency (the last FC layer dominates size; in ResNet-18 the first layer dominates latency) and from Table 2 (66.30 = first and last at 8-bit). Treat the row labels as unverified.

| Model | Inferred config | 4/8 Acc | 4/8 Size | 4/8 Latency | 2/8 Acc | 2/8 Size | 2/8 Latency |
|---|---|---|---|---|---|---|---|
| ResNet-18 | first+last 8-bit | 70.76 | 5.81 MB | 70.72 ms | 66.30 | 3.15 MB | 59.84 ms |
| | last only 8-bit | 70.66 | 5.81 MB | 53.76 ms | 65.95 | 3.15 MB | 31.20 ms |
| | first only 8-bit | 70.64 | 5.57 MB | 70.08 ms | 64.87 | 2.79 MB | 58.72 ms |
| | neither | 70.58 | 5.56 MB | 53.28 ms | 64.53 | 2.78 MB | 30.88 ms |
| MobileNetV2 | row 1 | 71.80 | 2.26 MB | 32.80 ms | 59.59 | 1.74 MB | 30.40 ms |
| | row 2 | 71.69 | 2.26 MB | 32.64 ms | 59.13 | 1.74 MB | 30.24 ms |
| | row 3 | 71.42 | 1.65 MB | 31.52 ms | 56.29 | 0.83 MB | 28.48 ms |
| | row 4 | 71.42 | 1.65 MB | 31.36 ms | 55.58 | 0.82 MB | 28.32 ms |
| RegNet-600MF | row 1 | 72.98 | 3.19 MB | 31.84 ms | 65.66 | 1.84 MB | 23.20 ms |
| | row 2 | 72.89 | 3.19 MB | 31.68 ms | 65.83 | 1.85 MB | 22.88 ms |
| | row 3 | 72.69 | 2.94 MB | 31.20 ms | 62.93 | 1.47 MB | 22.40 ms |
| | row 4 | 72.73 | 2.94 MB | 31.04 ms | 63.08 | 1.47 MB | 22.08 ms |

Text on p.13: at 4 bits neither layer costs more than about 0.2%; at 2 bits the last FC layer matters far more than the first. All-4-bit ResNet-18 runs at 53.3 ms versus 59.8 ms for 2-bit with 8-bit first/last, and is "even 4% higher" in accuracy.

### Figures 2 and 4 (pp.8, 14) - mixed precision

Only the point labels survive, without a reliable mapping to curves or x-positions:
- Fig. 2 (p.8), model-size panels: ResNet-18 66.09, 67.99, 68.82, 69.53, 70.13, 70.53; MobileNet-V2 63.73, 67.4, 68.99, 70.28, 71.39; RegNetX_600MF 65.58, 68.36, 69.62, 71.39, 71.88, 72.68.
- Fig. 2 (p.8), FPGA-latency panels (same model order): 66.49, 68.9, 70.25, 70.37, 70.5; 66.35, 67.47, 68.63, 70.47, 71.4, 71.54; 66.61, 68.73, 69.43, 71.3, 72.07, 72.53.
- Fig. 4 (p.14), ARM CPU latency: ResNet-18 66.65, 67.89, 69.36, 70.04, 70.43; ResNet-50 71.92, 73.57, 74.8, 75.71, 76.32.
- Text claim (p.9): mixed precision gives "up to 10% accuracy increase with the same latency as the 2-bit model". ResNet-50 gains less; the authors attribute this to layer sensitivities that are "not distinct" (p.14).

## 5. Calibration setup and calibration sensitivity

- **ImageNet (B.4.4, p.16)**: 1024 training images, 224x224, standard preprocessing. Batch 32, 2x10^4 iterations per block, Adam, lr 10^-3 for rounding and 4e-5 for activation step size, AdaRound's $\beta$ schedule, no LSQ gradient scale.
- **COCO (p.16)**: 256 training images; resolution 800 (max 1333) for ResNet-18/50 backbones, 600 (max 1000) for MobileNetV2.
- **Sequence length**: not applicable (vision).
- **Variance**: Tables 2-3 report ± over repeated runs; the number of runs and what is varied (seed vs calibration subset) is not stated anywhere in the PDF.

**Calibration-size and data-source evidence (B.2 p.13, Fig. 3 p.14), ResNet-18.** Series assignment follows the legend order (ImageNet first, distilled second) and the text; the plot was not seen.

| # data points | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| 4-bit, ImageNet data | 70.4 | 70.49 | 70.55 | 70.63 | 70.7 |
| 4-bit, distilled data | 70.1 | 70.32 | 70.28 | 70.34 | 70.33 |
| 2-bit, ImageNet data | 61.11 | 63.15 | 64.72 | 65.65 | 66.39 |
| 2-bit, distilled data | 58.22 | 59.17 | 60.03 | 60.67 | 60.94 |

- At 4 bits the calibration set barely matters: 0.3 points from 64 to 1024 real images, and distilled data are within about 0.4.
- At 2 bits it matters a lot: +5.28 points from 64 to 1024 real images, still rising at 1024 (+0.74 for the last doubling), so the curve has not saturated. The paper's wording is "the accuracy increases 5%" (p.13).
- Distilled (ZeroQ-style, BN-statistics) data at 2 bits trail real data by 5.45 points at 1024 and gain only 2.72 from 64 to 1024. The authors' explanation: distilled samples share one objective and have low diversity (p.13).
- The 2-bit Fig. 3 value at 1024 (66.39) equals the Table 1 block entry, not the Table 2 mean (66.30±0.12).
- Overfitting to the calibration set is the paper's stated reason that net-wise reconstruction fails (p.4); no train/held-out reconstruction-loss curves are shown to support it directly.

## 6. 2 vs 3 vs 4 bits

Drop from FP for BRECQ, weight-only (computed from Table 2, p.7):

| Bits | ResNet-18 | ResNet-50 | MobileNetV2 | RegNet-600MF | RegNet-3.2GF | MnasNet-2.0 |
|---|---|---|---|---|---|---|
| 4 | 0.38 | 0.71 | 0.83 | 0.69 | 0.32 | 0.68 |
| 3 | 1.27 | 1.39 | 2.99 | 2.23 | 1.14 | 2.10 |
| 2 | 4.78 | 4.60 | 12.82 | 7.88 | 4.48 | 9.55 |

- 4-bit: all reconstruction methods are close (AdaRound within 1-2 points of BRECQ on ResNets). The regime is not discriminating.
- 3-bit: the gap opens on compact models. AdaRound* loses 8.2 on MobileNetV2 and 7.35 on MnasNet versus BRECQ's 3.0 and 2.1. AdaQuant* collapses on MobileNetV2 (12.56).
- 2-bit: layer-wise methods break. AdaRound* gets 55.96 / 47.95 / 32.54 / 25.66 / 24.70 / 30.60; AdaQuant* and bias correction are at chance. BRECQ is "within 5%" on ResNets (p.7) but loses 8-13 points on MobileNetV2, RegNet-600MF and MnasNet. "Without significant accuracy loss" (p.2) is true for ResNets only.
- Depthwise/compact architectures are consistently the hard case at every bit-width, and the granularity effect is largest there (Table 1: block beats layer by 7.54 on MobileNetV2 versus 1.20 on ResNet-18).
- Adding 4-bit activations costs little at W4 on ResNets (70.70 -> 69.60, 76.29 -> 75.05) but about 5 points on MobileNetV2 (71.66 -> 66.57) and RegNet-600MF (73.02 -> 68.33). At W2 the extra A4 cost is 1.5 (ResNet-18) to 6.7 (RegNet-3.2GF) points.
- Variance grows with harder settings: ±0.02-0.09 at W4/A32, ±0.12-0.14 at W2/A32, up to ±0.67 (MobileNetV2 W4/A4).
- Calibration-size sensitivity is a 2-bit phenomenon (Section 5).
- Detection (Table 5): BRECQ 4/8 loses at most 0.32 mAP; 2/8 loses 1.78-5.9 mAP, with MobileNetV2 backbones again worst (27.54 vs 33.44).
- Mixed-precision search only models cross-layer sensitivity for 2-bit assignments because 4- and 8-bit "nearly do not drop the final accuracy" (p.6).

## 7. Cross-layer / cross-block error interaction

- **Central claim (p.4)**: the dominant off-diagonal Hessian mass sits inside a building block; inter-block terms are "small and can be ignored". This is asserted and supported only indirectly by Table 1. No Hessian or Fisher off-diagonal is measured anywhere in the paper.
- **Residual shortcuts** are suggested as a reason for strong intra-block dependency (p.5), without evidence.
- **Trade-off framing (p.4)**: layer-wise ignores dependency but regularises ("matching each layer's output distribution"); net-wise captures everything but overfits 1024 samples. Table 1 is the whole empirical basis: net-wise is the worst option by far (54.15 / 40.76), below layer-wise; stage-wise sits between block and layer.
- **The paper explicitly disclaims optimality (p.5)**: "our analysis does not give the optimal configuration of the reconstruction granularity. The choice of block-wise optimization comes from our experiments".
- **Error propagation across blocks is not analysed.** Blocks are optimised sequentially and independently; there is no discussion of accumulated upstream error, of which input (FP or quantized) feeds the block, or of any correction for it. The only coupling to the rest of the network is through the squared gradient $(\partial L/\partial z^{(\ell)})^2$, which is computed on the FP model (Algorithm 1 collects "its gradient" alongside the FP output) and is not updated as earlier blocks are quantized.
- **No ablation of the Fisher weighting.** The paper says the $cI$ choice would "lose too much information" (p.5) but never reports block reconstruction with plain MSE versus Fisher-weighted. The contribution of the two ingredients (block unit, Fisher weight) cannot be separated from the PDF.
- **Mixed precision** is the second place cross-layer interaction appears: pairwise intra-block sensitivity is stored for 2-bit only (p.6, p.16), and layer-wise additive sensitivity (HAWQ, ZeroQ, AdaQuant) is criticised as missing the off-diagonal loss.
- **Layers outside any block** (first conv, last FC, last conv in MobileNetV2; FPN and heads in detectors) get plain layer reconstruction (p.16).

## 8. Compute cost

- ResNet-18 quantized "within 20 minutes on a single GTX 1080TI" (p.6).
- Table 4 (p.7): 0.4 GPU hours ResNet-18 4/4, 0.8 MobileNetV2 4/4, 3.2 for mixed-precision MobileNetV2 (covers three unified runs at 2, 4, 8 bits plus the lookup-table search, p.8). QAT baselines: 100 / 192 / 384 GPU hours.
- The abstract's "240x faster" matches 192 / 0.8 (my arithmetic; the paper does not show the derivation).
- Genetic search: about 3 seconds (p.16).
- Per block: 20,000 Adam steps at batch 32 over 1024 images, i.e. 625 passes over the calibration set. Memory cost and the cost of the gradient collection pass are not reported.

## 9. Hidden assumptions and implementation tricks

- First and last layers at 8-bit in all headline tables (p.7); Appendix B.1 then argues this is unnecessary at 4 bits but shows it is worth 1.4-4 points at 2 bits (Table 6).
- BN folded into convolutions and BN statistics frozen before PTQ (p.16).
- The Fisher weight needs labels (or at least a task loss) and a backward pass through the FP network on calibration data, so the method is not label-free. The loss $L$ used for the gradient is stated to be cross-entropy in the proof (p.12). How it is obtained for the distilled-data and detection runs is not specified.
- The simulator's accelerator "supports the per-channel quantization parameter" (p.15), but whether the reported accuracies use per-channel or per-layer weight step sizes is never stated in the PDF. [FROM MEMORY] The released code uses channel-wise weight quantization by default; verify.
- How the weight step size $s$ is initialised (MSE, min-max) is not stated.
- No LSQ gradient scaling for activation step size (p.16).
- Converged-minimum assumption used twice: zero gradient in Eq. (4) and PSD Hessian / zero output-gradient for GN (p.3).
- ReLU-only analysis (Theorem 3.1); bias omitted.
- "No hyper-parameters included" is claimed for the block choice (p.5), but what counts as a block is an architecture-specific definition.
- Several baseline rows are the authors' own re-implementations (marked *), including every 2-bit and most 3-bit baselines, so the size of the 2-bit gap depends on those re-runs.
- Latency numbers come from a self-developed cycle-accurate FPGA accelerator simulator and a low-bit GEMM on a Raspberry Pi 3B (pp.15-16), not from commodity inference stacks.

## 10. Findings buried in the appendices

- Calibration size matters at 2 bits and not at 4 (B.2, Fig. 3) - Section 5 above.
- Zero-shot BRECQ with distilled data: 69.32 at 4/4 (Table 4) and about 70.3 at 4/32, but only 60.94 at 2-bit versus 66.39 with real data (Fig. 3).
- Last FC layer is far more sensitive than the first conv at 2 bits (B.1).
- All-4-bit ResNet-18 beats 2-bit-with-8-bit-ends on both latency and accuracy (B.1) - a bit-allocation argument rather than a reconstruction argument.
- Eq. (18) and the proof contain index typos (Sections 2.2, 2.5).
- Related work is in Section 5 although p.6 calls it "Appendix 5".

## 11. Contradictions with other work stated by the paper

- Against AdaRound, AdaQuant, Bit-Split: the layer-diagonal Hessian assumption fails for large perturbations; these methods "failed to quantize weights to INT2" (p.3).
- Against distillation / net-wise objectives: theoretically the right second-order target (Theorem 3.1) but worse than layer-wise in practice with 1024 samples (p.4, Table 1). This contradicts the naive reading of the paper's own theorem, and the paper says so.
- Against layer-additive mixed-precision sensitivity (HAWQ, ZeroQ, AdaQuant integer programming): ignores off-diagonal loss (p.6).
- Against the common practice of keeping first/last layers at 8-bit: "unnecessary" (p.13), while the main tables still do it.
- LAPQ is acknowledged as considering dependency, but without second-order information (p.3).
- AdaQuant numbers on MobileNetV2 (44.78 at 4/32, 34.95* at 4/4) are far below AdaRound and BRECQ; the paper reports them without explanation.

## 12. Limitations and open questions

- CNN-only, ReLU-only. Nothing on transformers, attention, LayerNorm or language modelling; transfer of the "block" argument to LLM decoder blocks is not established here.
- The key structural claim (off-diagonal mass concentrated within blocks) is never measured.
- No ablation separating Fisher weighting from block granularity; no ablation of block size other than the four fixed granularities.
- No analysis of error accumulation across sequentially optimised blocks, nor of FP-input versus quantized-input calibration.
- Generalisation-error argument is qualitative; no calibration-versus-validation loss curves.
- 2-bit results on compact networks remain 8-13 points below FP, and the 2-bit calibration curve is unsaturated at 1024 samples, so the reported 2-bit numbers are data-limited.
- Variance protocol unspecified (number of runs, source of randomness).
- Gradient/Fisher weights are computed once on the FP model and are stale with respect to upstream quantization.
- 3-bit is evaluated only weight-only; no 3/4 or 3/8 results, and 3-bit is excluded from mixed precision as "unfriendly to the hardware" (p.9).
