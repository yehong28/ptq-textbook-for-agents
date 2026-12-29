# OBC — Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning

- **PDF**: `ptq/inbox/pdf/OBC.pdf` (20 pages). Title on page 1 matches the filename.
- **Authors / affiliations (p.1)**: Elias Frantar (IST Austria, corresponding), Sidak Pal Singh (ETH Zurich), Dan Alistarh (IST Austria & Neural Magic).
- **Venue / id (p.1 footer)**: 36th Conference on Neural Information Processing Systems (NeurIPS 2022). arXiv:2208.11580v2 [cs.LG], 8 Jan 2023.
- **Code (p.2)**: https://github.com/IST-DASLab/OBC
- **Read coverage**: all 20 pages read in full from pypdf-extracted text: main text pp.1-10, references pp.11-13, appendix A.1-A.11 pp.14-20. Figures were read only through captions/axis labels (plot curves are not recoverable from text): Fig. 1 (p.5), Fig. 2 (p.9), Fig. 3 (p.10), Fig. 4 (p.17), Figs. 5-7 (p.20). All tables (1-12) extracted cleanly; header rows are flattened onto one line but the numbers are unambiguous.
- **Relevance note**: this is the direct predecessor of GPTQ [FROM MEMORY]. The paper itself contains NO LLM-scale experiments; the largest language model is BERT-base on SQuAD. Large language models are named only as future work (Sec. 7, p.10).

## 1. Core problem

One-shot / post-training compression: given a trained model and a small calibration set, compress with no retraining (p.1). The global task is split into layer-wise subproblems (Eq. 1-2, p.4):

$$\arg\min_{\hat W_\ell} \; \lVert W_\ell X_\ell - \hat W_\ell X_\ell \rVert_2^2 \quad \text{s.t.}\quad \mathcal C(\hat W_\ell) > C$$

with $W_\ell \in \mathbb R^{d_{row}\times d_{col}}$ and $X_\ell \in \mathbb R^{d_{col}\times N}$ (for conv layers, $d_{col}$ is the number of weights in one filter, after unfolding). Stated as NP-hard for sparsity or quantization constraints (p.2, citing [2, 31]). Claim: existing layer-wise solvers leave significant room; exact greedy OBS on this objective is feasible after algorithmic reductions, and extends to quantization (OBQ).

## 2. Mathematics

### 2.1 OBS (Eq. 3, p.4)
For Hessian $H$ at a point with negligible gradient, the weight to prune and the compensating update:

$$w_p = \arg\min_{w_p} \frac{w_p^2}{[H^{-1}]_{pp}}, \qquad \delta_p = -\frac{w_p}{[H^{-1}]_{pp}}\, H^{-1}_{:,p}$$

Because the layer-wise loss (2) is exactly quadratic and the dense weights attain loss 0, the OBS assumptions hold exactly; iterated OBS is an exact greedy solver (not globally optimal) (p.4).

### 2.2 Row decomposition (p.5)
$$\lVert WX-\hat WX\rVert_2^2=\sum_{i=1}^{d_{row}}\lVert W_{i,:}X-\hat W_{i,:}X\rVert_2^2$$
Removing $[W]_{ij}$ affects only output row $i$, so there is no Hessian interaction between rows. Each row is a least-squares problem with the same Hessian
$$H = 2XX^\top \in \mathbb R^{d_{col}\times d_{col}}$$
independent of the weights. For a pruning mask $M$, $H_M$ is just the sub-matrix of $H$, but $(H_M)^{-1}\neq (H^{-1})_M$.

### 2.3 Lemma 1, row and column removal (Eq. 4, p.5; proof A.1, p.14)
$$H^{-1}_{-p} = \Big(H^{-1} - \frac{1}{[H^{-1}]_{pp}}\, H^{-1}_{:,p} H^{-1}_{p,:}\Big)_{-p}$$
i.e. one step of Gaussian elimination of row/column $p$ in $H^{-1}$, cost $\Theta(d_{col}^2)$. Proof sketch (A.1): apply the equivalent row/column transformations to both sides of $H^{-1}H=I$; this yields a block equation $AB=C$ (Eq. 8) in which the eliminated row/column of $A$ is zero except the diagonal, so the remaining $A_i$ blocks must be the inverse of the $B_i$ blocks, which is $H_{-p}$'s inverse. Implementation: do not resize; the eliminated row/column are zero and never accessed again.

### 2.4 Complexity
- Naive OBS: $H$ is $d\times d$ with $d=d_{row}d_{col}$; $O(d)$ steps each $\Theta(d^3)$, total $O(d^4)$ (p.4).
- ExactOBS: $O(d_{row}\cdot d_{col}^3)$ time, $\Theta(d_{col}^2)$ memory (p.4). The contribution paragraph writes this as $O(d\cdot d_{col}^2)$ (p.2), which is the same quantity. Per step $\Theta(d_{col}^2)$; pruning $k$ weights of a row $\Theta(k\,d_{col}^2)$ (p.5).

### 2.5 Global mask across rows (p.6; Alg. 2, p.14)
Since rows do not interact, the final weights of a row depend only on how many weights were pruned in it, and the within-row pruning order is fixed. Process each row independently, record the loss change $\delta L_p = w_p^2/[H^{-1}]_{pp}$ for every step, then select globally the lowest values; $\Theta(d)$ extra memory. Reconstruction of remaining weights given per-row mask $M_i$ uses the group OBS formula
$$\delta_{M_i} = H^{-1}_{:,M_i}\big((H^{-1})_{M_i}\big)^{-1} w_{M_i}$$
(printed without a minus sign on p.6, whereas Eq. 5 has one), or reload from a stored full pruning trace costing $O(d_{row}\cdot d_{col}^2)$ CPU memory (Fig. 1, p.5: "less memory" vs "less compute").

### 2.6 Block / group OBS (Eq. 5, p.6)
$$w_P = \arg\min_{w_P} w_P^\top\big((H^{-1})_P\big)^{-1}w_P, \qquad \delta_P = -H^{-1}_{:,P}\big((H^{-1})_P\big)^{-1}w_P$$
Extra $O(c^2 d_{col}^2)$ overhead for block size $c$; asymptotic runtime unchanged.

### 2.7 OBQ derivation (Eq. 6-7, p.7)
OBS as a constrained quadratic problem with Lagrangian
$$L(\delta_p,\lambda)=\delta_p^\top H\delta_p+\lambda\big(e_p^\top\delta_p-(-w_p)\big)$$
Derivation (standard; the paper refers to [13, 39] for it): $\partial L/\partial\delta_p=2H\delta_p+\lambda e_p=0 \Rightarrow \delta_p=-\tfrac{\lambda}{2}H^{-1}e_p$. Substituting into the constraint $e_p^\top\delta_p=-w_p$ gives $\lambda = 2w_p/[H^{-1}]_{pp}$, hence $\delta_p=-\frac{w_p}{[H^{-1}]_{pp}}H^{-1}_{:,p}$ and loss increase $\delta_p^\top H\delta_p = w_p^2/[H^{-1}]_{pp}$. For quantization, replace the constraint target $-w_p$ by $\mathrm{quant}(w_p)-w_p$; since it is a constant throughout, substitute in the result:

$$w_p=\arg\min_{w_p}\frac{(\mathrm{quant}(w_p)-w_p)^2}{[H^{-1}]_{pp}}, \qquad \delta_p=-\frac{w_p-\mathrm{quant}(w_p)}{[H^{-1}]_{pp}}\,H^{-1}_{:,p}$$

Pruning is the special case $\mathrm{quant}(\cdot)\equiv 0$. Point made on p.7: the selection metric changes only the order, not the grid; the gain comes from updating the remaining unquantized weights after each step, which changes what they later round to.

## 3. Algorithms

Algorithm 1 (p.5), prune $k\le d_{col}$ weights from row $w$, $H^{-1}=(2XX^\top)^{-1}$:
```
M = {1..d_col}
for i = 1..k:
    p    <- argmin_{p in M}  w_p^2 / [H^-1]_pp
    w    <- w - H^-1[:,p] * w_p / [H^-1]_pp
    H^-1 <- H^-1 - H^-1[:,p] H^-1[p,:] / [H^-1]_pp
    M    <- M - {p}
```
Algorithm 3 (OBQ, p.15), identical with
```
    p <- argmin_{p in M} (q(w_p) - w_p)^2 / [H^-1]_pp
    w <- w - H^-1[:,p] * (w_p - q(w_p)) / [H^-1]_pp
```
plus the outlier heuristic (p.7): any weight whose quantization error exceeds $\Delta/2$ is quantized immediately when it appears.

Algorithm 2 (global mask, p.14): $P$ = per-row prune order, $L$ = matching loss changes; keep $Q=\{(i,0)\}$, $k$ times pop the row with smallest next loss $[L]_{i(j+1)}$ and advance its counter (min-heap). Simply taking the $k$ smallest entries of $L$ gives essentially the same result because loss changes generally increase monotonically.

Model-level pipeline (p.8): build a "model database" of every layer independently compressed at every level; for joint sparse+quantized entries, sparsify first then quantize the remaining weights; compute layer-wise calibration losses with exactly one layer compressed; solve the AdaQuant-form constrained problem with the SPDY dynamic program; stitch layers; apply statistics correction.

N:M sparsity (p.6): choose the lowest-loss weight among blocks with fewer than N pruned weights (as printed); no global step needed.

## 4. Calibration setup and sensitivity

- **Calibration data (p.8)**: 1024 random training samples for every task. ImageNet: about 0.1% of the training data, with flip/crop augmentation expanding it 10x. Other tasks: no augmentation. **Sequence length for BERT/SQuAD is not stated anywhere in the PDF.**
- **Statistics correction (p.8)**: ResNets: batchnorm statistics reset using 100 batches of 128 calibration samples with augmentation. YOLO/BERT: mean and variance correction after all normalization layers on a single batch of 128 (YOLO) or 512 (BERT) samples. Exact procedure in A.4 (p.15), Eq. 9: $Y^\ell=\frac{\sigma^\ell_{dense}}{\sigma^\ell_{comp}}(X^\ell-\mu^\ell_{comp}+\mu^\ell_{dense})$, merged into the normalization affine parameters. Stated as critical: apply the correction already while collecting compressed statistics, to account for compounding distribution shift.
- **Quantization grids (p.9)**: OBQ and AdaRound use the LAPQ [34] procedure also used by BRECQ. Table 4: asymmetric per-channel weights. GPU mixed scenario: symmetric per-channel weights, asymmetric per-tensor activations (p.9). Activation quantization (A.4, p.15): scale and zero point fitted on one input batch per layer, independently per layer.
- **Hessian invertibility (p.6, A.9 p.18)**: non-invertible $H$ arises from too few samples or dead/linearly dependent inputs; remedies are augmentation and a small diagonal dampening term. Augmentation is used mainly so that the 2048x2048 Hessian of ResNet50's FC layer is full rank, which is not the case with only 1024 images.
- **Calibration-sensitivity evidence**:
  - Augmentation ablation (Table 11, p.19), no augmentation with dampening $\lambda=1$ on ResNet50's last layer:

    | | RN18 4b | RN18 3b | RN18 2b | RN50 4b | RN50 3b | RN50 2b |
    |---|---|---|---|---|---|---|
    | OBQ | 69.56 | 68.69 | 64.04 | 75.72 | 75.24 | 70.71 |
    | OBQ no aug | 69.59 | 68.51 | 63.87 | 75.87 | 75.06 | 70.51 |

    Paper's reading: about 0.1-0.2% difference. Note that at 4 bits no-aug is marginally higher on both models.
  - Seeds (Table 12, p.19), 5 seeds: ResNet18 4bit symmetric per-channel 69.28 ± 0.07; ResNet50 2:4 74.74 ± 0.05. ExactOBS is deterministic for a fixed calibration set; randomness comes from calibration sampling, augmentation, and batchnorm-tuning batches (A.10).
  - **No experiment varies the number of calibration samples, the calibration distribution, or measures seed variance at 2 or 3 bits.** Seed variance is reported only at 4 bits.

## 5. Empirical results (exact numbers)

**Table 4 (p.9)** — asymmetric per-channel weight quantization of all layers, top-1. Lw. = layer-wise, Ind. = independent.

| Method | Lw. | Ind. | RN18 4b | RN18 3b | RN18 2b | RN50 4b | RN50 3b | RN50 2b |
|---|---|---|---|---|---|---|---|---|
| Dense | | | 69.76 | | | 76.13 | | |
| AdaRound | yes | no | 69.34 | 68.37 | 63.37 | 75.84 | 75.14 | 71.58 |
| AdaQuant | yes | no | 68.12 | 59.21 | 00.10 | 74.68 | 64.98 | 00.10 |
| BRECQ | no | no | 69.37 | 68.47 | 64.70 | 75.88 | 75.32 | 72.41 |
| OBQ | yes | yes | 69.56 | 68.69 | 64.04 | 75.72 | 75.24 | 70.71 |

**Table 9 (p.18)** — symmetric per-channel, "raw" (no statistics correction), independent methods.

| Method | RN18 4b | 3b | 2b | RN34 4b | 3b | 2b | RN50 4b | 3b | 2b |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 69.76 | | | 73.31 | | | 76.13 | | |
| BitSplit | 67.58 | 59.25 | 07.36 | 71.63 | 64.91 | 26.62 | 74.94 | 71.76 | 07.31 |
| AdaQuant | 65.45 | 49.29 | 00.87 | 69.49 | 56.10 | 00.84 | 72.79 | 53.06 | 00.13 |
| OBQ | 69.18 | 67.14 | 48.34 | 72.85 | 71.01 | 51.62 | 75.50 | 73.61 | 46.33 |

**Table 10 (p.18)** — ResNet18, setup of Table 4: OBQ + BNT 69.56 / 68.69 / 64.04; OBQ sequential 69.56 / 68.68 / 64.93 (4/3/2 bit). Baseline rows repeat Table 4.

**Table 1 (p.9)** — unstructured pruning at FLOP reduction 2x / 3x / 4x.

| Method | RN50 (76.13) | YOLOv5l (66.97 mAP@0.5) | BERT (88.53 F1) |
|---|---|---|---|
| GMP | 74.86 / 71.44 / 64.84 | 65.83 / 62.30 / 55.09 | 65.64 / 12.52 / 09.23 |
| L-OBS | 75.48 / 73.73 / 71.24 | 66.21 / 64.47 / 61.15 | 77.67 / 3.62 / 6.63 |
| AdaPrune | 75.53 / 74.47 / 72.39 | 66.00 / 64.88 / 62.71 | 87.12 / 70.32 / 18.75 |
| ExactOBS | 75.64 / 75.01 / 74.05 | 66.14 / 65.35 / 64.05 | 87.81 / 85.87 / 82.10 |

**Table 2 (p.9)** — N:M pruning + batchnorm tuning, all layers except first and last: ResNet18 dense 69.76, AdaPrune 4:8 68.63, ExactOBS 2:4 68.81, 4:8 69.18. ResNet34 73.31 / 72.36 / 72.66 / 72.95. ResNet50 76.13 / 74.75 / 74.71 / 75.20.

**Table 3 (p.9)** — 2:4 pruning, all layers except embeddings (F1): BERT3 dense 84.66, AdaPrune 82.75, ExactOBS 83.54; BERT6 88.33 / 85.02 / 86.97; BERT 88.53 / 85.24 / 86.77.

**Table 5 (p.9)** — BERT with global AdaPrune (gAP) post-processing, 3x / 4x: gAP + AdaPrune 86.99 / 84.10; gAP + ExactOBS 87.57 / 86.42.

**Table 8 (p.17)** — BERT at uniform 75% sparsity, F1 drop: ExactOBS -7.69; AdaPrune 1x -61.54, 2x -31.67, 4x -19.73, 8x -18.16, 16x -14.89. Sixteen iterations have runtime comparable to ExactOBS.

**Compound compression (pp.9-10, Fig. 3; A.11 Figs. 5-7 p.20)**: at about 2.5% relative drop, 12-14x BOP reduction for ResNets and 7-8x for YOLO and BERT (relative to compute in compressible layers). ResNet18 4w4a + 2:4 post-training: 67.20%, versus 67.33% reported by [3] with 90 epochs of sparse QAT (stated as not perfectly comparable). CPU (DeepSparse, 12-core Xeon Silver 4214, batch 64, block size 4, 8-bit): dense 8-bit base about 2.7x; 4x and 5x speedup at 1% and 2% accuracy loss for ResNet50. OBC is a consistent 0.5-1.5 points above the AdaPrune+AdaQuant baseline in the highlighted ranges (A.11, p.19); curve values are figure-only and not extractable.

**Figure 2 (p.9)**: layer-wise squared error on ResNet18's first layer versus sparsity; ExactOBS lowest, then AdaPrune, then L-OBS and GMP. Values are figure-only.

## 6. 2 vs 3 vs 4 bits

- 4 and 3 bits: independent OBQ with batchnorm tuning matches or slightly beats sequential methods on ResNet18 (69.56 / 68.69 vs BRECQ 69.37 / 68.47) and is within 0.16 / 0.08 of BRECQ on ResNet50 (Table 4).
- 2 bits: independent OBQ falls behind block-wise/sequential methods: ResNet18 64.04 vs BRECQ 64.70; ResNet50 70.71 vs BRECQ 72.41 and AdaRound 71.58 (Table 4). The paper's text claims parity only "for 4 and 3 bits" (p.9).
- Sequential OBQ recovers the 2-bit gap on ResNet18 (64.93 vs BRECQ 64.70) while leaving 4 and 3 bits unchanged (69.56, 68.68) (Table 10). No sequential ResNet50 result is given.
- Statistics correction matters far more at 2 bits. Tables 4 and 9 differ in grid (asymmetric vs symmetric) as well as in correction, so the comparison is confounded, but raw 2-bit OBQ is 48.34 (RN18) and 46.33 (RN50) versus 64.04 and 70.71 with BN tuning and asymmetric grids. At 4 bits the corresponding gap is 69.18 vs 69.56 and 75.50 vs 75.72.
- At 2 bits without correction, OBQ is the only independent method that does not collapse (BitSplit 07.36 / 26.62 / 07.31; AdaQuant below 1%) (Table 9).
- AdaQuant collapses at 2 bits even sequentially (00.10) (Table 4).

## 7. Cross-layer / cross-block error interaction

- OBC deliberately compresses each layer independently against dense inputs so layers can be stitched from a database for mixed-precision search (p.3). The paper states that AdaRound, AdaQuant and BRECQ quantize sequentially so that later layers compensate errors accumulated earlier, and that this "significantly improves performance" at the cost of flexibility (p.3).
- Cross-layer error is handled only through first/second-moment correction after stitching (batchnorm reset or mean/variance correction), with the correction applied progressively to account for compounding shift (A.4, p.15).
- Sequential variant (A.8, p.18): computing the Hessian on compressed-model inputs $X_{comp}$ breaks the zero-gradient assumption, because the dense weights are no longer a minimizer. Fix: first refit the dense weights by closed-form regression $W^\top=(XX^\top)^{-1}XY^\top$ on the new inputs, then run OBQ. $XY^\top$ ($d_{col}\times d_{row}$) is accumulated over batches like the Hessian.
- Evidence that cross-layer error matters mainly at low bit-width: Table 10, sequential helps only at 2 bits (64.04 to 64.93). The authors call a deeper investigation of this an interesting direction for future work (p.18).
- BRECQ (block reconstruction with second-order information) remains best at ResNet50 2-bit (72.41), i.e. the layer-wise independent objective is the limiting factor there (Table 4). The paper does not analyse why.
- No direct measurement of error propagation across layers (no per-layer error-growth plots).

## 8. Compute cost

All on one NVIDIA RTX 3090, PyTorch (A.5, p.16).
- Table 6, ResNet50 to 4 bits: BitSplit 124m, AdaRound 55m, AdaQuant 17m, BRECQ 53m, OBQ 65m.
- Table 7, ExactOBS runtimes (Quant / Unstr / 4-block / 2:4 / Quant of 2:4): ResNet50 65m / 64m / 61m / 31m / 35m; YOLOv5s 7m / 6m / 10m / 3m / 4m; BERT 111m / 103m / 142m / 51m / 56m.
- Cubic in $d_{col}$: about 75% of ResNet50 runtime is spent in the three 3x3 convolutions of the last block ($d_{col}\approx 4500$ unfolded); most earlier layers finish in seconds (Fig. 4, p.17).
- "Essentially perfectly parallelizable" across GPUs (p.16). An entire database of pruning levels costs about one run with the "less compute" trace variant.
- Suggested but not implemented: periodically shrink the Hessian by dropping finished rows/columns; use a cheaper method on the few bottleneck layers (p.16).

## 9. Hidden assumptions and implementation tricks

- Exactness holds only for the layer-wise squared-error proxy with dense inputs; the starting point must be a zero-gradient minimizer (hence the refit step in A.8).
- Greedy, one weight at a time; no global optimality guarantee (p.4).
- The Hessian is shared by all rows; row independence is what makes the global mask cheap. Each row nevertheless needs its own evolving $H^{-1}$ because the elimination order differs per row, which is the source of the $d_{row}\cdot d_{col}^3$ cost.
- Outlier heuristic (error > $\Delta/2$ quantized immediately) is needed with clipping grids such as LAPQ; outliers otherwise get quantized last with few weights left to compensate, and intermediate updates can push weights further off-grid (p.7).
- Augmented samples only need to be accumulated into the Hessian once, so augmentation is nearly free, unlike methods that store activations or rerun inference (A.9).
- GPU implementation batches many rows to avoid many small CUDA calls (p.6).
- For already-sparse matrices, work on the dense sub-problem of non-zeros; cost scales cubically with row density (p.6).
- Baselines were rerun by the authors on Torchvision ResNets with the authors' implementations (p.9).
- First and last layers are excluded in the N:M experiments (Table 2); the first layer is kept dense in the 4w4a + 2:4 comparison (p.9). BOP reductions are relative to compressible layers only.
- Sparsity grid for the database: $s_i = 1-(1-\delta)^i$ (Eq. 10, p.15). The text says "$\delta = 0.9$, which corresponds to pruning 10% of the remaining weights"; these are inconsistent as printed (10% of the remaining weights implies $\delta = 0.1$ in Eq. 10).

## 10. Appendix-only findings

- Sequential OBQ and the regression refit (A.8); benefit only at 2 bits.
- Raw (uncorrected) independent quantization comparison including ResNet34 (A.7, Table 9).
- Augmentation is mainly a rank fix, not an accuracy lever (A.9).
- Seed variance below 0.1% at 4 bits (A.10).
- Runtime concentration in three layers (A.5, Fig. 4).
- Iterated AdaPrune converges slowly toward ExactOBS (A.6, Table 8).
- Compound baseline AdaPruneQuant comparisons (A.11).

## 11. Contradictions / tensions stated by the paper

- Prior work holds that sequential quantization is significantly better than independent; the paper reports independent OBQ with statistics correction is on par at 4 and 3 bits, described as surprising (pp.3, 9).
- L-OBS prunes all weights from a single Hessian computation and is approximate; exact recomputation gives much better results (Table 1, Fig. 2).
- AdaPrune's single-step prune-then-reoptimize is far from the one-weight-at-a-time limit (Table 8).
- Post-training compound compression (67.20%) is close to a 90-epoch QAT result (67.33%) from [3], with the stated caveats (p.9).

Internal inconsistencies noticed in the PDF (reported, not corrected): BitSplit is cited as [6] on pp.3 and 17 but [6] in the reference list is L-OBS and BitSplit is [42]; SPDY and global AdaPrune are cited as [10] on pp.8, 10, 15, 17 while the reference list has SPDY as [9] and M-FAC as [10]; "Figure 2d" on p.10 refers to Figure 3(d); the OBS framework is attributed to LeCun et al. 1990 in the abstract (Optimal Brain Damage) alongside Hassibi and Stork.

## 12. Limitations and open questions

- No LLM or decoder-only experiments; no perplexity results; quantization results are ImageNet ResNets only (BERT appears only in pruning and mixed BOP experiments, with no pure k-bit BERT table).
- Cost cubic in $d_{col}$ and per-row inverse Hessians make it impractical for very wide layers; the paper flags the bottleneck (Fig. 4) but offers only suggestions. [FROM MEMORY] GPTQ addresses this by fixing a common quantization order across rows, lazy batched updates and a Cholesky formulation.
- Weakest at 2 bits in the independent setting; no explanation of why sequential helps only there.
- No study of calibration set size or distribution; calibration is drawn from training data.
- Dependence on the grid-selection procedure (LAPQ) and on statistics correction is not separately ablated; Tables 4 and 9 change two factors at once.
- Activation quantization is a simple per-layer fit; weights are not re-optimized for quantized inputs (A.4).
- Future work named by the authors: structured pruning, very large-scale language models (p.10).
