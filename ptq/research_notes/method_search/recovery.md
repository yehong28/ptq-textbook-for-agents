# Cheap recovery after low-bit quantization

Cutoff 26 December 2026. Literature and algorithm design only. The thresholds below are proposed decisions. Every reported result is from a cited source. No experiments were run.

**Best experiment.** Give an already packed W2 or W3 model two adjacent residual blocks of calibration replay. Reconsider the earlier block's integer choices while analytically eliminating the *later* block's existing scale variables. Test whether this changes which early decisions survive. The baseline has to fit the same scales and search the same integer candidates independently. This design needs activation storage, batched small solves and short forward passes. It could avoid the thousand optimizer steps per block used by the latest strong prefix-correction method.

**Why now.** In [ReCast](https://arxiv.org/pdf/2612.19368) Table 7 adding prefix rescaling gains 7.32 points on Llama-3.1-8B at W2g128 in its joint shaping recipe. In [G²PTQ](https://arxiv.org/pdf/2609.31009) Table 16, blockwise compensation raises Qwen3-30B-A3B W2A16 seven-task mean from 53.47 to 61.84 and refreshing four times reaches 62.61. Those results make a strong case for preserving the *interaction between blocks*. They do not establish that an inexpensive local solver can reproduce it. Build a test where the hypothesis can fail quickly.

**A second result is worth pursuing independently.** Estimate which ordinary asymmetric corrections reproduce on disjoint documents and propagate only those modes. Sparse expert traffic makes this unusually important. [DRQ](https://arxiv.org/pdf/2610.11226) App. D.3 reports 4,794 of 18,624 Qwen3-30B linear layers with fewer than 1,024 input samples, including 201 with none.

## Read the benchmark by the unit of comparison

### No extra weights required

| Primary evidence | What was actually changed | Matched observation and caveat |
|---|---|---|
| [GPTQ, also called OPTQ](https://arxiv.org/pdf/2210.17323) §3, Tables 5 and 7 | Sequential inverse-Hessian feedback to unrounded columns using a shared column order. | OPT-175B WikiText-2 PPL 9.58 / 9.18 / 8.94 at 2-bit groups 128 / 64 / 32, vs FP16 8.34. Finer grouping spends metadata. Quantizer choice, group size and ordering remain mandatory controls. |
| [QEP](https://arxiv.org/pdf/2504.09629) Eq. 6, §6, Tables 1–3 | Correct the floating weights using the cross-moment of teacher minus student inputs with student inputs, then apply the host PTQ. Default propagation 0.5, except **zero for Llama-2-70B MLPs**. Correction uses 128 × 2048 C4. | Per-channel INT2 QuIP on Llama-2-70B goes 6.536 → 5.869 WikiText-2 PPL and 66.28 → 69.98 on the three-task mean. QuIP on 7B goes 65.593 → 11.972. GPTQ on 13B instead worsens 1301.395 → 2782.353. Table 3 times 70B QEP+RTN at 1.7 h vs GPTQ 2.9 h on V100. No guarantee for a better host. |
| [GPTAQ, formerly GPTQv2](https://arxiv.org/pdf/2504.02692) §§3–4, Tables 3–4 | Asymmetric calibration propagates teacher/student mismatch through the sequential solver. Symmetric W3g128, activation order, 128 C4 examples. | Llama-3-8B-Instruct WikiText-2 / C4 PPL 9.04 / 14.01 → 8.86 / 13.84 vs GPTQ, eight-task mean 62.5 → 63.8. Llama-2-13B PPL moves only 5.42 → 5.41. The 405B W4A4 Table 4 entry is 3.48, whereas adjacent text gives 4.32. Avoid using that number as a target. |
| [Qronos](https://arxiv.org/pdf/2505.11695) Eqs. 17–18, §4.1, Tables 1–2 and 5 | Uses a teacher target and student inputs in sequential rounding, with a block reset. Llama3 foundation comparison uses Hadamard preprocessing and MagR with a scaled asymmetric per-channel grid. Qwen3 instruction models use Hadamard and grid search. | Llama3 8B W2 PPL 10.4 OPTQ, 9.6 GPTAQ, 9.3 Qronos. At 1.58 it is 43.3, 35.3, 18.0, but even Qronos accuracy is only 37.8 vs BF16 74.4. On Qwen3-32B W2 the gains are smaller, OPTQ 12.8 → 12.0 and 47.0 → 48.0, at 8.7% extra calibration time on MI325X. |
| [FOEM](https://arxiv.org/pdf/2507.11017) Table 5 and [ResComp](https://arxiv.org/pdf/2604.07955) Tables 2 and 4 | FOEM adds a first-order correction. ResComp explicitly accounts for the shift of compensated weights from the original teacher during sequential updates. | Llama3-70B W3 FOEM WikiText-2 5.36 vs GPTAQ 5.41 and GPTQ 5.37. At rotated symmetric W2g128A16 on Llama3-70B, GPTAQ + ResComp improves 11.0 → 10.5 and 58.3 → 59.0. Llama-3.1-8B-Instruct held-out C4 worsens 33.6 → 34.2 despite improved task mean. |
| [G²PTQ](https://arxiv.org/pdf/2609.31009) Tables 1, 4–5 and 16, Apps. D.4, E.2 | Exact gradient of block MSE, final KL, curvature refresh and trust scaling. Per-channel symmetric weights, Hadamard, clipping and activation order. The star variant refreshes before each of four within-block stages. | On Qwen3-30B W2 WikiText-2 PPL 20.13 GPTQ → 13.89 plain → 12.73 star. At W3 plain wins QA 71.39 vs star 70.73. On Qwen3-0.6B W3 removing trust scaling sends mean PPL from 16.12 to 1.29 × 10¹². Dense calibration uses 1,024 × 2048 and MoE 8,192 × 2048. The 125B run uses 8 accelerators for 20.30 hours vs 7.98 for GPTQ. |
| [ReQuant](https://arxiv.org/pdf/2608.07019) Algorithm 1, Tables 2–4 | Bounded discrete coordinate sweeps on an existing grid using student-input covariance and a teacher mismatch term. Scales, zero points and grid layout fixed. | Llama-3-8B W4A16 GPTQ+QuaRot at 0 / 2 / 8 sweeps has WikiText-2 KL 0.054 / 0.043 / 0.040, accuracy 65.16 / 65.66 / 65.49 and total time 31.62 / 70.86 / 209.57 min. Two sweeps are a stronger cost control than converging the local objective. |
| [DRQ](https://arxiv.org/pdf/2610.11226) Tables 1–2, App. D.3 | Fixed-grid integer changes scored against a constrained worst-case activation distribution. g128, 128 WikiText-2 windows, 64 Pile validation samples. | On Qwen3-30B W3A16 with experts and attention quantized, routers fixed, GPTQ improves 9.29 → 9.20 WikiText-2 and 72.12 → 72.90 QA. On Llama-3.1-70B W2 it improves 13.92 → 12.48 and 48.23 → 54.56. Most headroom is in the weakest cases. |
| [JointQ](https://arxiv.org/pdf/2611.20384) §§3–4, main and W2G32 tables | Start from rowwise choice of GPTQ and clipped weights. Score integer switches with the affected scale analytically refit, then solve all scales in the row jointly. | Qwen3-8B-Base W3g128 PPL 11.75 → 11.50, six-task mean 69.19 → 72.50. Per-channel PPL instead worsens 19.55 → 22.11 as accuracy rises. W2g32 still has PPL 45.98. Vanilla GPTQ here has min–max scales and no activation order. Match the stronger Appendix E baselines. |
| [LAQuant](https://arxiv.org/pdf/2605.08755) Eq. 7 and Table 1a | Layerwise QAT evaluates one additional teacher layer, inducing a local Jacobian metric. | On Qwen3-1.7B W3g128 it gets 36.60 vs 34.54 for data-matched ParoQuant++ on six reasoning tasks. Lookahead alone is prior work. |
| [ReCast](https://arxiv.org/pdf/2612.19368) Tables 1–2 and 6–9 | Shapes current float weights with token-balanced loss and grid attraction, rescales a two-block quantized prefix, then rounds. 1,000 Adam steps per block. | Llama-3.1-70B Instruct, five tasks, g128, before end-to-end tuning. At 2.125 bpw ReCast+GPTQ 75.60 vs SignRoundV2 75.45. At asymmetric 2.25 it gets 76.98. Ternary ReCast+SRV2 73.21 vs SRV2 70.95 at reported 1.71. A100 80GB timings for 8B / 70B are 5.1 / 31.6 h. The strongest W2 gain is against weak initialization. |

The [G²PTQ implementation](https://github.com/G2PTQ/G2PTQ) documents `--true_sequential_ratio 0.0` and `1.0` for the plain and star variants. Its shared harness includes GPTAQ and GuidedQuant, plus CPU offload, Triton kernels and CUDA graph support. Port the reference numerical path first. A block with four refreshes and 16.8 million calibration tokens on MoE is a high-compute challenger.

### Recovery with side information or extra training

| Work | Result and limitation |
|---|---|
| [ZeroQuant-V2 / LoRC](https://arxiv.org/pdf/2303.08302), Tables 7–8 | Rank-8 low-rank residual with INT8 factors. For OPT-66B W4A16 coarse quantization, mean PPL 10.34 vs 10.31 with FP16 factors. Cheap factor encodings deserve their own baseline. |
| [QERA, inspected v1](https://arxiv.org/pdf/2410.06040v1), Table III and PTQ appendix | Full activation second-moment whitening and truncated SVD vs diagonal approximation. Llama-3.1-8B MXINT3 block 32, 3.25 weight bits plus rank 64. PPL 18.96 weight-only, 19.29 ZeroQuant-V2, 11.86 LQER, 11.73 approximate and 11.39 exact. On Phi-3.5 exact loses to approximate 20.37 vs 17.99. |
| [Preserve-Then-Quantize](https://arxiv.org/pdf/2602.02001), Table 1 | Splits the rank budget before and after rounding. On Llama-3.1-70B MXINT3 at rank 64 QERA-exact improves 6.55 → 6.46. Fixed rank does not equal fixed total bytes across layers of different shapes. |
| [Align, Then Correct](https://arxiv.org/pdf/2610.08164), Eqs. 11–13 and Tables 1 and 5 | Fisher-weighted asymmetric regression, followed by a rank-constrained natural-gradient step. On Qwen3-8B W2 QuIP# plus rank 64 per linear, first stage C4 PPL 19.33 → 17.17 after stage two. QERA 18.97, LQ-LoRA 17.95. Uses 128 × 2048 plus 16 × 512 calibration tokens. A first-order update on a paid low-rank branch is already covered. |
| [BiLoCo](https://arxiv.org/pdf/2610.32243), Tables 1 and 3–4 | Under NVFP4 weights and activations, binary rank 512 vs BF16 rank 32 at equal vector storage. Qwen2.5-72B mean FineWeb KL is worse 0.0515 vs 0.0497 while p99 improves 0.1937 vs 0.2097. Check scales and kernel padding alongside vector payloads. |
| [ResCom](https://arxiv.org/pdf/2610.35955), Tables 1 and 5 | A correction reads the activation residual discarded by W4A4. Llama-3-8B PPL 7.708 → 7.147 over SERQ, nominal 4.24 → 4.30 bits. This side input vanishes in ordinary W2A16 weight-only PTQ. |
| [Cross-layer compensation](https://arxiv.org/pdf/2607.14630), §4.1, Tables 1–2 | Qwen2.5-1.5B binary g128, 4.1M training tokens. Relative PPL 9.56 with accumulated-error loss, 11.50 when adding feature-statistics matching. At INT4 both get 1.060. Matching more moments can hurt. |
| [Beyond 4 Bits](https://arxiv.org/pdf/2610.28537), Tables 4–7 | Qwen3-30B web-calibrated 2-bit YAQA plus codebook-only recovery changes QA 66.0 → 67.8, HumanEval 34.1 → 45.1 and IFEval 24.4 → 22.0. Lock calibration mixtures and generations before selection. The paper's best-by-metric comparison can select different recipes. |

For a linear of shape m by d, a rank-r residual at b bits per factor entry costs at least `b r (m+d)/(m d)` extra bpw. At 4096 square and rank 64 this is 0.5 bpw for BF16 factors. A fixed-byte comparison has to spend those bits on the alternative codec too.


## Candidate updates worth testing

Each proposal keeps tensor shapes, code alphabets and metadata counts fixed. Measure improvement after rounding the scales to their stored type and decoding exactly as deployed. All thresholds are deliberately falsifiable pilot gates.

### A. Score integer moves after eliminating the next block's writable scales

Use the attention output and MLP down projection as a first pair, then consecutive down projections. Both write to the same residual stream. For a shortlist of legal earlier code changes, replay the **quantized** intervening path to the input of the later writer. Its output is linear in the later writer's scales, even when the earlier move changes attention or routing. This removes the need to approximate the entire intervening computation by an identity or a Jacobian.

For one output row with group codes `c_j`, existing scales `s0` and proposal `i`, set `A_i[t,j] = c_jᵀ h_it[j]` including the actual fixed zero point in `c_j`. For an MoE include the route coefficient. Let `b_i` be the residual bypass plus all frozen contributions, `y` the teacher stream after this write, and `r_i = y − b_i − A_i s0`. The following gives the exact continuous optimum within the selected columns for fixed proposal i.

```
G_i = A_iᵀ W A_i + λ I
u_i = A_iᵀ W r_i
δ_i = solve(G_i, u_i)
bound_i = r_iᵀ W r_i − u_iᵀ δ_i
```

Include i=0, meaning no earlier code edit with the same scale fit. Select the best two or three candidates by this regularized bound on a fit fold. Project scales to legal values and compare actual stream error on disjoint documents, then accept only if free-running KL on a small validation panel is improved. Generate a proposal as a batch of coordinated edits from a ReQuant sweep or a JointQ warm start, so one replay tests many code changes together. Reuse a baseline design for coarse screening, then recompute the changed design for each finalist.

* **Prior collision.** JointQ eliminates scales within the same linear. LAQuant uses a subsequent teacher layer. ReCast revises previous scales during shaping. [PATCH](https://openreview.net/forum?id=W2dZ0aHjGg) regulates fitted correction directions across layers. Test whether *conditional reranking induced by future writable scales* matters once all arms receive the same final scale fit.
* **Disproof.** Compare identical early proposals scored locally, after the next block with frozen scales, and with the conditional solve. Give every arm the downstream refit and equal replay allowance. If the selected action differs on fewer than 15% of tested pairs, or held-out teacher-to-student KL fails to fall by at least 3% versus the best matched arm, stop. Distinguish better optimization from an effect that arises entirely from added calibration.
* **Scale.** For 16 selected groups per row and 128 rows, the FP32 Gram batch uses 128 KiB. The cost is the replay and design formation. Limit initial screening to four candidates per selected block pair and cache 32K tokens. Automate row orientation and bypass tests, quantized scale feasibility, and comparisons against exhaustive tiny cases.

### B. Estimate a separate propagation strength for each input-error mode

QEP Eq. 6 applies an adjustable scalar to a matrix correction. For a fitted student input matrix `X` and teacher features `X*`, the desired linear-layer correction target is `R = W(X*−X)`. If revisiting a finished grid, instead use the total residual `R = W X*−Q X` and center the edit at Q. A local solve on sparse routed samples can memorize rare directions. Measure the transfer of each direction *before* it is allowed to change integer codes.

1. Split by document into A and B. Use an unlabeled pilot to build 16–64 orthonormal directions V from the student covariance or a sketched cross-moment. Compute `Z_f = Vᵀ X_f` and `D_f = R_f Z_fᵀ (Z_f Z_fᵀ + λI)⁻¹` for each fold f.
2. For direction k form the cross-prediction `P_k = concat(D_B[:,k] Z_A[k,:], D_A[:,k] Z_B[k,:])`, where each product is an outer product. Fit `a ∈ [0,1]^r` minimizing `||[R_A,R_B] − Σ a_k P_k||² + η||a||²`. Compute inner products as products of row and column dot products. This avoids materializing r full prediction matrices.
3. Refit D on both folds. Quantize the shifted target `W + D diag(a) Vᵀ` using the original student Hessian and exactly the same grid search, or use `Q + D diag(a) Vᵀ` for the total-residual variant. The low-rank term exists only at calibration. Freeze unsupported directions, then check on a third set.

* **Prior collision.** [Generalization behavior of OPTQ](https://arxiv.org/pdf/2609.31560), Eq. 35 and Figs. 1–3, already recommends stronger regularization under sparse sampling, with synthetic evidence. QERA already whitens residuals and DRQ already tests robustness. Compare the same rank with a cross-validated scalar, tuned ridge, eigenvalue-only shrinkage and randomized V. If one scalar performs equally well, drop the mode claim.
* **Gate.** Test the lowest-coverage quartile first. Require at least 5% lower held-out output MSE there, ≤1% regression elsewhere and ≥2% lower model KL versus tuned scalar propagation. Skip zero-traffic experts. Vary fold assignment across three seeds.
* **Scale.** A 4096-by-32 basis is 0.5 MiB in FP32. Form `R Zᵀ` as `W((X*−X) Zᵀ)` where possible. Stream token panels and batch same-shaped experts. Automate a no-drift identity test, independent-fold noise injection and an explicit-vs-factored Gram check.

### C. Fit a small correction across blocks using measured finite differences on packed models

Fix a post-PTQ checkpoint. Obtain two legal correction candidates per selected block, for example a conservative GPTAQ proposal and a local scale-only refit. Evaluate their actual effects on a *common later anchor*, four blocks ahead, with the intervening model quantized. Let `r` be the baseline student-minus-teacher anchor error. For each proposal record its difference `d_i` from the unchanged student anchor on the same examples. Keep a common sample of token rows and a deterministic random projection of the hidden dimension. Search one choice per block with the no-change option available.

```
score(S) = ||r||² + Σ_i∈S (2〈r,d_i〉 + ||d_i||²)
                   + 2 Σ_i<j∈S 〈d_i,d_j〉
```

The score is exact only for additive changes. For the two most consequential interactions, additionally replay the pair, measure the difference between true and predicted pair loss and add that scalar to every compatible set. For four blocks and two options plus no change, enumerate 81 assignments in the small Gram system. Validate the two best on actual student replay and commit the earliest block only, then slide. Reuse singleton results only when their input prefixes remain unchanged.

* **Prior collision.** [Revisiting Error Feedback](https://arxiv.org/pdf/2610.18139) §5.2 Table 3 already uses downstream Jacobian-derived metrics. On Qwen3-8B at eight levels the objective-aware RHT + feedback gives PPL 16.118 vs local 16.485. [ReAlignQ](https://openreview.net/forum?id=qc0IiOjoyz) uses sample-gradient Gram interactions for sparse code changes. [RampQ](https://openreview.net/forum?id=IQIVM8DEHx) already allocates bits after low-rank recovery. The proposed test uses *finite packed alternatives*, including their discontinuities, and measured pair corrections across blocks.
* **Disproof and cost.** Compare to a diagonal score, an equal-replay greedy search and direct random combinations with the same number of evaluations. On a single four-block window enumerate all 81 once as an oracle. Proceed only if the surrogate recovers ≥80% of oracle improvement using at most 12 candidate replays and beats greedy on at least 8 of 12 windows. A 2,048-token by 256-direction BF16 sketch is 1 MiB per candidate. Cache anchor states and replay only selected windows. If route changes swamp the pair model, shorten the window or terminate the line.

## How to decide what to scale

Use a W3g128 dense pilot where ordinary GPTQ works, a W2 checkpoint with strong initialization, and then Qwen3-30B-A3B and one large 70B/80B model. Keep embedding, router, attention and head precision fixed within each comparison. A dense 4096-square block with W2 and one FP16 scale per 128 weights costs 2.125 bpw before padding. An affine zero point stored at 16 bits raises this to 2.25. A method that adds even a tiny factor must win against a comparator that spends the same bytes on its host.

Use two independent calibration budgets, 32K and 256K tokens, with exactly the same documents for every method within a budget. Cache teacher and quantized-prefix outputs separately. Generate automated checks for stale activations, free-running and teacher-fixed route differences, exact legal packed values and error after decoding. Track calibration wall time, forward-equivalent token count, memory and estimated operations separately. Keep an explicit high-compute comparison when trying to reproduce G²PTQ or ReCast.

For promotion, require paired document-level KL improvements on two held-out domains, then at least one point of task-mean gain with a paired 95% interval excluding zero or ≥5% fewer weight bytes within a 0.5-point noninferiority margin. Evaluate generation, instruction following and exact-format failures alongside likelihood. Flag any method that beats a weak host but fails against the best equal-budget solver. The objective is an improved quality–storage curve at tolerable calibration cost.

The ICLR 2027 submissions linked above were screened from the [public metadata snapshot](https://github.com/papercopilot/paperlists/blob/c9e8ea38d659b1bac5afd31e1c21d8054ec6d4f9/iclr/iclr2027.json) at abstract level. Additional collision checks are [JARQ](https://openreview.net/forum?id=9lEvG6Tfku), joint group scales and multi-code proposals, and [NormSub](https://openreview.net/forum?id=rwRyrGOG1L), normalization-affine adaptation before and after PTQ. The proposals are research hypotheses and should be screened against the full submissions before a novelty claim.

