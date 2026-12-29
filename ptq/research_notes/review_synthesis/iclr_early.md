# What reviewers wanted to see in large-model quantization

These 16 ICLR 2024–2026 submissions carry the inventory (workspace file `ptq/research_notes/iclr_inventory/submissions.csv`) priority flag for an LLM, PTQ and a model-size mention. A size mention may concern a baseline. The flag does not establish the largest checkpoint that the authors quantized.

**The most useful new experiment would test whether the ranking survives equal engineering effort.** In FlatQuant, kernel fusion changes the ordering of a speed comparison in the rebuttal. BASE-Q shows why comparing against one expensive method can leave the novelty question open. In SAGE-PTQ, the treatment of grouping metadata determines whether the near-binary claim matters to a deployment.

## How to read the evidence

The [public review archive](https://github.com/qhjqhj00/iclr-openreview-reviews/releases/tag/v1.0) contains 67 official reviews, 175 author comments, 50 other comments, 13 chair reports and 13 decision notes for these forums. The collector (workspace file `ptq/tools/collect_reviews_early.py`) retains each reply's parent. Author comments include requests for feedback and follow-ups. Their count gives no measure of how many concerns were resolved.

I checked the available paper text for each thread against its abstract and the review discussion. Published PDFs may include revisions made after review. A response that promises an experiment is separate from a reported result.

The source snapshot (workspace file `ptq/research_notes/iclr_inventory/sources.json`) supplies submission abstracts and inventory statuses. The review archive reports five rejections and eight acceptances. Two of those five rejection notes coexist with a withdrawal label in the inventory. Three further withdrawals have no decision here. The archive cautions that 2026 outcomes may be incomplete. An absent reply means none in the captured note types. No inference about other venues or subsequent revisions follows from these decisions.

The links below select particularly informative notes. Numbers distinguish notes within their type in archive order. They do not identify reviewers. Proposed experiments are my interpretation of the unresolved question. Timings and measurements come from the authors unless otherwise stated.

## Negative results worth testing first

These are **subjective planning estimates**, conditional on reproducing the named control. They are not empirical probabilities or claims about acceptance. For each bet, “stays negative” means every allowed tweak misses the stated threshold on a locked test set. The first two rows test narrower follow-up ideas prompted by rejected papers. Their authors did not report these particular tests. Time ranges are rough compute budgets with weights, evaluation data and working kernels already local. They exclude downloads, implementation and debugging. If a control cannot be reproduced, the result is inconclusive.

| First test | Estimated chance it stays negative | Cheapest useful check | When to stop |
|---|---:|---|---|
| [BASE-Q](https://openreview.net/forum?id=hZEp4WvoX7) with learned bias versus a scaled mean | **70%** | One 16 GB GPU, about 15–45 minutes for eight isolated blocks | A full bias vector adds less than 2% median relative reconstruction improvement. |
| [FRTQ](https://openreview.net/forum?id=mUB2N8L0vD) using activation flatness to select rotations | **65%** | One 24 GB GPU, about 20–60 minutes with cached activations | Selection by the activation metric saves less than 5% relative output error against a random draw. |
| [Quamba](https://openreview.net/forum?id=mnna9LUg7P) with W4A4 everywhere | **85%** | One 24 GB GPU, about 30–90 minutes for a short quality screen | Neither clipping nor a new rotation closes most of the gap. |
| [CBQ](https://openreview.net/forum?id=eW4yh6HKz4) at equal fitting cost | **60%** | One 48 GB GPU, about 5–8 GPU-hours for two full fits and evaluation | Overlap saves less than 0.25 WikiText perplexity against the repeated control. |
| [QERA](https://openreview.net/forum?id=LB5cKhgOTu) exact versus approximate on Phi | **70%** | One 24 GB GPU with layer streaming, about 1–3 GPU-hours for a small paired screen | The exact fit fails to beat the approximation by at least 0.5 perplexity. |

### BASE-Q — is a full learned bias buying anything?

This is the cheapest test I would run first. Reuse Qwen2.5-3B blocks 0–7 from the Table 12 comparison. The reported cosines between the channel mean and optimized bias are 0.976–0.997 in blocks 1–7, but only 0.556 in block 0. Directional agreement can hide large magnitude errors. Fit one scalar multiplying the mean vector in each layer as the strongest cheap control. Compare that against learning every bias component while keeping the rotation, scale, clipping and optimization budget fixed. Use 32 calibration sequences and a disjoint 32 for evaluation, each 512 tokens. Try the original learning rate and half of it, selecting on calibration data.

Score the held-out reduction in squared output error relative to the scaled-mean control. A median improvement of **at least 2% across blocks 1–7** overturns the negative bet. Report block 0 separately. If only block 0 benefits, fitting that block alone is a cheaper and more specific contribution. Reproducing the published cosine pattern is a prerequisite.

### FRTQ — can the cheaper proxy actually select a good rotation?

The paper’s Figure 1 and Table 3 relate grid coarseness to quantization error. The harder question is whether that metric can save a search over joint weight and activation error. Cache the inputs to one projection in each of eight evenly spaced LLaMA-3-8B blocks. Rotate inputs and counter-rotate weights to preserve the unquantized product. Try 16 signed Hadamard rotations per block, then apply the same W4A4 quantizers. Choose by the calibration mean or 95th percentile of the activation grid ratio. Compare held-out output error with the mean over all 16 candidates, the expected error of random selection. Also record the best held-out candidate as an unattainable reference.

Count success if a rule chosen before testing reduces median relative output error by **at least 5% across blocks**. The proxy omits the weight side, and correlated channels can amplify errors after projection. If even the best candidate cannot clear 5%, the candidate family lacks headroom. If it can and the proxy fails, the more interesting problem is a joint proxy. This experiment tests rotation selection alone.

### Quamba — can small tuning changes rescue fully 4-bit inference?

Start with Mamba-2.8B. Reproduce W8A8 and W4A4 with the same harness, then try a fixed grid of three nearby clipping percentiles and two rotation seeds. Screen on 64 examples per task from the same six tasks, disjoint from the final evaluation. Keep the two best candidates for a fresh matched comparison. Success requires a six-task mean within **5 percentage points of the rerun W8A8**. Using Table 13 as a reference, that requires moving from 29.3% to at least 57.2%. A second W4A4 method also missed badly. That shared failure drives the high negative estimate. If the confidence interval on the gap crosses five points, extend the evaluation. If the gap persists, change the precision of a single scan path as the next diagnostic, outside this bet.

### CBQ — do overlapping windows beat spending the same time twice?

Use the W2A16 LLaMA-7B setting of Table 9. Hold the window at two blocks and preserve the 21 GB memory limit. Compare one pass at overlap one with two successive optimization passes at overlap zero, carrying the previously fitted parameters into the second pass. Match total update count and token exposures as closely as possible, and record elapsed time separately. The published costs of 3.02 versus 1.50 hours make this a natural control. First measure paired held-out reconstruction error on several boundaries before committing to a full fit. Allow one change in the second-pass learning rate selected on a separate calibration split. Success requires **at least 0.25 lower WikiText perplexity** for overlap at comparable cost. The published 0.47 gain could survive because different boundary pairs share information, but the table leaves twice as much fitting time as a plausible explanation.

### QERA — does a better fit on calibration data transfer?

Use Phi-3.5-3.8B, rank 64 and the paper’s 3.25-bit base configuration. Cache the same quantized weights for both variants. Fit full and diagonal input statistics on identical calibration tokens, then repeat with twice the sample count and one fresh sample seed. Keep the residual rank and storage identical. Compute paired held-out WikiText loss by document before converting to perplexity. The exact method wins this test only if its perplexity is **at least 0.5 lower** on a locked split. The original 2.38-point disadvantage makes a reversal sizeable, though more calibration data could reduce covariance noise. If the exact solution improves calibration error alone, test shrinkage as a separate method and distinguish it from the original exact estimator.

**A cheaper arithmetic check comes first for PTQTP.** For an n-by-d matrix, the two planes in the [submission](https://openreview.net/pdf?id=0mqsIlMtfm) cost nd/2 bytes and two row-scale vectors cost 4n bytes in FP16. That is 4 + 32/d bits per weight before padding or group metadata. At d = 4,096 the cost is 4.0078125. The fixed layout cannot beat a raw 4-bit payload on storage. No probability estimate or GPU is needed for this conclusion. A different packing scheme or a quality advantage at equal total bytes would change the question.

## Rejection decisions

### [FlatQuant](https://openreview.net/forum?id=pxGucWt9vM) · ICLR 2025

Rejection recorded · 5 reviews · 28 author comments · [Paper](https://openreview.net/pdf?id=pxGucWt9vM)

Learned invertible transforms, Kronecker factors and clipping reduce low-bit reconstruction error while fused kernels limit online cost. One reviewer gave a counterexample to a simple flatness–error link. Others asked whether rotation baselines got equal optimization effort and what clipping contributed.

The authors supplied clipping and decomposition ablations, seed checks and timing tables. One supporter stayed positive. Another reviewer lowered their score after reading objections to the comparison. The chair credited quality but found the mechanism, novelty and cost comparisons unresolved. An author timing table gives 2.11× without fusion and 2.30× with fusion for FlatQuant, straddling 2.21× for SpinQuant. That reversal makes implementation parity central to the speed claim. The [local paper notes](../../papers/FlatQuant.md) describe the actual block-output loss. This decision concerns the ICLR submission only.

**What could change the assessment?** Cross transform choice with kernel fusion and equal tuning time. Test whether flatness predicts held-out errors after controlling for clipping and scale.

[Review 3](https://openreview.net/forum?id=pxGucWt9vM&noteId=eSg1bZBP5V) · [Review 4](https://openreview.net/forum?id=pxGucWt9vM&noteId=tXmoUvNuKP) · [Reply 23](https://openreview.net/forum?id=pxGucWt9vM&noteId=SZzQYdk1CR) · [Reply 12](https://openreview.net/forum?id=pxGucWt9vM&noteId=mkuvCecdne) · [Reply 10](https://openreview.net/forum?id=pxGucWt9vM&noteId=E2ECnJSBz4) · [Discussion 1](https://openreview.net/forum?id=pxGucWt9vM&noteId=Vu95TNITwy) · [Discussion 2](https://openreview.net/forum?id=pxGucWt9vM&noteId=KGz97ufp5P) · [Decision](https://openreview.net/forum?id=pxGucWt9vM&noteId=wkDlgZuQPN) · [Chair report](https://openreview.net/forum?id=pxGucWt9vM&noteId=BZ51nPnxQF)

### [BASE-Q](https://openreview.net/forum?id=hZEp4WvoX7) · ICLR 2026

Rejection recorded · 4 reviews · 9 author comments · [Paper](https://openreview.net/pdf?id=hZEp4WvoX7)

A fixed global rotation plus block-level bias and asymmetric scale corrections targets channel offsets and energy lost to clipping. Reviewers liked the deployment results but asked which part survives comparison with existing shifted, scaled or rotated methods.

The authors contrasted their blockwise fit with SpinQuant, reported a 70B fit on one 40 GB GPU and expanded comparisons. One reviewer explicitly kept the original score. The chair credited clarifications and new data but found the novelty case too dependent on SpinQuant. Table 12 shows close agreement between initialized and optimized bias directions in most blocks. Showing cheaper fitting than one expensive baseline does little to distinguish the new idea from cheaper prior combinations. Host memory, checkpoint traffic and calibration time are needed to interpret the 40 GB claim.

**What could change the assessment?** Cross fixed rotation, bias and asymmetric scale under identical calibration. Include rotation plus OmniQuant and Outlier Suppression++ as nearest controls.

[Review 2](https://openreview.net/forum?id=hZEp4WvoX7&noteId=S9YnYe1AKx) · [Review 4](https://openreview.net/forum?id=hZEp4WvoX7&noteId=MyXBJ7XnaY) · [Reply 8](https://openreview.net/forum?id=hZEp4WvoX7&noteId=aUF9z0FIXz) · [Reply 7](https://openreview.net/forum?id=hZEp4WvoX7&noteId=O2FW3nKbQP) · [Reply 5](https://openreview.net/forum?id=hZEp4WvoX7&noteId=LCXp2TDc5O) · [Discussion 1](https://openreview.net/forum?id=hZEp4WvoX7&noteId=92S5LGf7jm) · [Decision](https://openreview.net/forum?id=hZEp4WvoX7&noteId=JCAC8aS7ta) · [Chair report](https://openreview.net/forum?id=hZEp4WvoX7&noteId=XJIbAneCM2)

### [FRTQ](https://openreview.net/forum?id=mUB2N8L0vD) · ICLR 2026

Rejection recorded · 4 reviews · 4 author comments · [Paper](https://openreview.net/pdf?id=mUB2N8L0vD)

A grid-step-to-standard-deviation ratio guides activation rotation and truncated-SVD weight preconditioning for W4A4. Reviewers questioned whether the proxy extends beyond a toy distribution and asked for harder baselines, deeper-layer evidence and actual inference measurements.

The authors clarified the distributional argument and reported fitting an 8B model in about ten minutes on an H20. FlatQuant and DuQuant experiments were deferred. The chair valued the metric but cited modest gains over DFRot, missing baselines and unclear exposition. Model preparation time cannot answer the runtime question. The stronger scientific contribution would be a reliable rule for deciding which transformations to attempt.

**What could change the assessment?** Test the proxy as an add-on to FlatQuant and DuQuant. Predict which layers improve on another model family before tuning, then measure held-out quality and latency.

[Review 2](https://openreview.net/forum?id=mUB2N8L0vD&noteId=gfZy3aN2jT) · [Review 3](https://openreview.net/forum?id=mUB2N8L0vD&noteId=9mtAJ4Iq2l) · [Review 1](https://openreview.net/forum?id=mUB2N8L0vD&noteId=WVZaZzAP1j) · [Reply 4](https://openreview.net/forum?id=mUB2N8L0vD&noteId=TiwbevHhD5) · [Reply 1](https://openreview.net/forum?id=mUB2N8L0vD&noteId=uzebY1GHgZ) · [Reply 3](https://openreview.net/forum?id=mUB2N8L0vD&noteId=FzjwYF9lcl) · [Reply 2](https://openreview.net/forum?id=mUB2N8L0vD&noteId=Zyv8joxG5L) · [Decision](https://openreview.net/forum?id=mUB2N8L0vD&noteId=rwk97EBch6) · [Chair report](https://openreview.net/forum?id=mUB2N8L0vD&noteId=q3Yih4cURl)

### [SAGE-PTQ](https://openreview.net/forum?id=MxFZ57x7Gl) · ICLR 2026

Rejection recorded · 4 reviews · 11 author comments · [Paper](https://openreview.net/pdf?id=MxFZ57x7Gl)

A saliency split, graph clustering and shared scales compress inliers while preserving selected weights at higher precision. The trade-off depends on the cost of group assignment, graph building and irregular fetches. Reviewers also asked whether simpler grouping achieves the same gain.

The authors described a lookup table, parallel graph construction, sensitivity tests and higher-bit comparisons. A rejection note survives alongside the withdrawal label. The chair acknowledged engineering gains but still saw a collection of heuristics and incomplete comparisons. Figure 12 varies lookup-table width. The reply places a group-restoration step on the CPU. A decisive test should report cold load, persistent GPU allocation and steady-state decoding separately so the cost of assignments cannot disappear between phases.

**What could change the assessment?** Fix the outlier mask and total serialized bytes. Compare random, contiguous, k-means and graph groups with the same kernel, including lookup traffic and host allocations.

[Review 1](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=LK1v1QvZtp) · [Review 4](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=kXCqZ34j0D) · [Review 3](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=6ud5dGQc6m) · [Reply 8](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=aCo9PX6HYa) · [Reply 10](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=yHDuvLHnB8) · [Reply 9](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=KgKnp0jqSm) · [Decision](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=88pSaIzjuR) · [Chair report](https://openreview.net/forum?id=MxFZ57x7Gl&noteId=uJDWxz1U4N)

### [k-Odd One Clear](https://openreview.net/forum?id=OioOio3bmx) · ICLR 2025

Rejection recorded · 3 reviews · 0 author comments · [Paper](https://openreview.net/pdf?id=OioOio3bmx)

A fused GPU implementation accelerates the search for exceptional GPTQ groups, with a separate proposal for comparing compressed precision. The panel wanted modern models, zero-shot accuracy, hardware profiling and competitive low-bit baselines. A faster search leaves mixed-precision decoding cost unknown.

The chair records no author rebuttal. The program snapshot marks withdrawal, while a rejection note and chair report survive. Table 2 reports up to 9× on smaller models and 4× on larger ones in the single-flow setting. The chair credited the perplexity and speed gains but found limited evidence of generality. The most useful experiment would locate the number of generated tokens at which faster conversion stops paying for a more expensive inference path.

**What could change the assessment?** Compare both time to build and time to serve at the same packed bytes. Profile occupancy, registers and shared memory against a tuned implementation.

[Review 1](https://openreview.net/forum?id=OioOio3bmx&noteId=BP4AXvFrCJ) · [Review 2](https://openreview.net/forum?id=OioOio3bmx&noteId=XmlAUrOlzb) · [Review 3](https://openreview.net/forum?id=OioOio3bmx&noteId=magMfXm4IB) · [Decision](https://openreview.net/forum?id=OioOio3bmx&noteId=uKuSQ3AiqX) · [Chair report](https://openreview.net/forum?id=OioOio3bmx&noteId=AEnD0VvR24)

## Withdrawals without a decision in the archive

### [CrossQuant](https://openreview.net/forum?id=igiQUYs53F) · ICLR 2025

Withdrawal in inventory · 4 reviews · 0 author comments · [Paper](https://openreview.net/pdf?id=igiQUYs53F)

Row and column maxima shrink the set of activations rounded to zero. The authors associate that set with INT8 quality. A column-dependent scale can sit inside the GEMM reduction. A reviewer also questioned whether the table supports the proposed relationship between scale and zeros.

Four reviews appear without a rebuttal or decision in this archive. The abstract suggests thresholds of 19% for OPT and 1% for LLaMA. A correlation across families cannot establish that preserving nonzeros causes the gain. A decisive result would predict quality within a family and recover the benefit after paying for the column reduction.

**What could change the assessment?** Hold output MSE fixed and vary the zero fraction. Time a fused implementation against per-token INT8 across batch sizes.

[Review 3](https://openreview.net/forum?id=igiQUYs53F&noteId=ETIU4DEIYK) · [Review 4](https://openreview.net/forum?id=igiQUYs53F&noteId=v5QcLpRSv2) · [Review 2](https://openreview.net/forum?id=igiQUYs53F&noteId=Vwr3PfkMnN) · [Review 1](https://openreview.net/forum?id=igiQUYs53F&noteId=NCyxe8Abxd)

### [BDQ](https://openreview.net/forum?id=0y3aHkDw6Q) · ICLR 2026

Withdrawal in inventory · 4 reviews · 0 author comments · [Paper](https://openreview.net/pdf?id=0y3aHkDw6Q)

Optimized diagonal transformations spread weight and activation outliers across dimensions to improve a flatness criterion. Reviewers questioned the scope of the optimum, noise assumptions, inconsistent 70B averages and whether one scaling operation could actually be fused.

Four reviews appear without a rebuttal or decision in this archive. The claimed optimum is meaningful only within its stated feasible set. One reviewer contrasted a normal-error assumption with uniform-noise reasoning. Another could not reconstruct how the first diagonal in equation 19 disappears. Reconciling Tables 2 and 6 is a prerequisite to attributing the reported gains.

**What could change the assessment?** Specify tensor axes and show the fusion algebra. Test the optimum against matched DuQuant and a wider transform family, including examples where flatness and output error disagree.

[Review 1](https://openreview.net/forum?id=0y3aHkDw6Q&noteId=qmxq954ZWH) · [Review 2](https://openreview.net/forum?id=0y3aHkDw6Q&noteId=McMZNsIOPo) · [Review 3](https://openreview.net/forum?id=0y3aHkDw6Q&noteId=VHkxpiNcmJ) · [Review 4](https://openreview.net/forum?id=0y3aHkDw6Q&noteId=w1B3HiV3nO)

### [PTQTP](https://openreview.net/forum?id=0mqsIlMtfm) · ICLR 2026

Withdrawal in inventory · 4 reviews · 0 author comments · [Paper](https://openreview.net/pdf?id=0mqsIlMtfm)

Two learned ternary planes approximate each weight, seeking higher expressiveness with inexpensive arithmetic. Reviewers challenged the implied bit rate, row-scale arithmetic, weak reasoning baselines and timing of isolated operators.

Four reviews appear without a rebuttal or decision in this archive. The separate versioned paper notes describe both planes. Two unrestricted ternary symbols give nine possible pairs. The nominal equal-probability information count is log₂ 9 ≈ 3.17 bits. The submission’s Table 4 and accompanying text use nd/2 bytes for both planes, or 4 bits per weight before the FP16 scales. It reports 3.51 GB without grouping and 3.69 GB with grouping on LLaMA-7B. This makes a packed 4-bit baseline particularly useful. See the [versioned reading](../fast_methods/PTQTP.md).

**What could change the assessment?** Reconcile the nominal symbol rate with measured bytes for both planes and scales. Compare exact-rate baselines and matched prompts with timed prefill and decode.

[Review 1](https://openreview.net/forum?id=0mqsIlMtfm&noteId=rAXXETjyPS) · [Review 2](https://openreview.net/forum?id=0mqsIlMtfm&noteId=TYpnyNmDgZ) · [Review 4](https://openreview.net/forum?id=0mqsIlMtfm&noteId=8wPLajCjNh)

## Accepted papers and the remaining questions

### [LeanQuant](https://openreview.net/forum?id=ISqx8giekS) · ICLR 2025

Poster · 6 reviews · 9 author comments · [Paper](https://openreview.net/pdf?id=ISqx8giekS)

Learns affine or nonuniform grids from inverse Hessian diagonals before iterative weight compensation. The authors report quantizing Llama 3.1 405B in 21 hours on two 48 GB GPUs. Reviewers saw overlap with GPTQ range search and SqueezeLLM clustering. They asked for peak memory, comparison with rotations and evidence that sub-4-bit weights improve decoding.

The authors added QuaRot comparisons, explained both grid procedures and reported L40S decoding benchmarks. One reviewer raised their score to 6, while another retained novelty concerns. The chair valued low-bit results and practical scaling but questioned whether competing algorithms inherently fail to scale. Table 4 reports 65.4 GB of peak GPU memory for the 405B run. Table 5 separately isolates kernel acceleration on 8B. A matched loader is needed to distinguish algorithmic scaling from differences in memory management.

**What could change the assessment?** Run the same streaming implementation with three interchangeable grid objectives. Log bytes read, peak host and GPU memory, throughput and held-out error.

[Review 5](https://openreview.net/forum?id=ISqx8giekS&noteId=NyeXUEblue) · [Review 3](https://openreview.net/forum?id=ISqx8giekS&noteId=Nepn06gtYA) · [Review 4](https://openreview.net/forum?id=ISqx8giekS&noteId=prrTZw9GOL) · [Reply 7](https://openreview.net/forum?id=ISqx8giekS&noteId=XaCo9jC7Nc) · [Reply 4](https://openreview.net/forum?id=ISqx8giekS&noteId=adrRjw2bjz) · [Reply 6](https://openreview.net/forum?id=ISqx8giekS&noteId=bVBOXGJKz9) · [Discussion 3](https://openreview.net/forum?id=ISqx8giekS&noteId=keuH0pHGEG) · [Discussion 4](https://openreview.net/forum?id=ISqx8giekS&noteId=0VgvswjJeF) · [Decision](https://openreview.net/forum?id=ISqx8giekS&noteId=KRn0gEDuxD) · [Chair report](https://openreview.net/forum?id=ISqx8giekS&noteId=YO7irY47iB)

### [CBQ](https://openreview.net/forum?id=eW4yh6HKz4) · ICLR 2025

Spotlight · 5 reviews · 10 author comments · [Paper](https://openreview.net/pdf?id=eW4yh6HKz4)

Calibrates overlapping blocks jointly and learns intralayer rounding to address dependencies across quantization errors. Reviewers asked whether overlap simply buys more optimization, what happens to memory and latency, and whether comparisons against AWQ and newer models change the result.

The authors added comparisons, timing and overlap ablations. The chair reports three score increases and gave little weight to a very short enthusiastic review. The ablation is unusually informative. In the W2A16 experiment of Table 9, switching two-block windows from zero overlap to one improved WikiText perplexity from 9.34 to 8.87 at 21 GB, while fitting time rose from 1.50 to 3.02 hours. Doubling the work is a plausible competing explanation.

**What could change the assessment?** Match compute by repeating nonoverlapping fits. Test whether overlap still helps and whether measured boundary error can identify the few blocks worth revisiting.

[Review 3](https://openreview.net/forum?id=eW4yh6HKz4&noteId=TOyWr1Z2jf) · [Review 1](https://openreview.net/forum?id=eW4yh6HKz4&noteId=Y5wgLWaEZr) · [Reply 7](https://openreview.net/forum?id=eW4yh6HKz4&noteId=iOfv7Rdw26) · [Reply 10](https://openreview.net/forum?id=eW4yh6HKz4&noteId=KvQyGDIVhO) · [Discussion 1](https://openreview.net/forum?id=eW4yh6HKz4&noteId=O1Y10mqh1q) · [Decision](https://openreview.net/forum?id=eW4yh6HKz4&noteId=2OORH5XJEZ) · [Chair report](https://openreview.net/forum?id=eW4yh6HKz4&noteId=xyJTlJcGEA)

### [QERA](https://openreview.net/forum?id=LB5cKhgOTu) · ICLR 2025

Poster · 5 reviews · 28 author comments · [Paper](https://openreview.net/pdf?id=LB5cKhgOTu)

Solves a low-rank correction problem for a fixed quantized matrix using input statistics and offers a cheaper approximation. A reviewer identified a near-identical lemma in CALDERA. Others questioned baseline settings and the leap from minimizing layer error to improving model quality.

The authors acknowledged the overlap, distinguished precision constraints and added analyses. The reviewer who raised the overlap credited the experiments and raised their score to 6. The chair specifically requested attribution of the concurrent result. Appendix A.3 now explains the relationship. The [versioned paper notes](../fast_calibration/QERA.md) record a useful negative result. At 3.25 reported weight bits and rank 64 on Phi-3.5-3.8B, the exact variant has worse WikiText perplexity than the approximation, 20.37 versus 17.99.

**What could change the assessment?** Fix the quantized base, residual bytes and calibration sample. Test exact, diagonal and shrunk covariance fits on unseen domains before claiming any one is best.

[Review 1](https://openreview.net/forum?id=LB5cKhgOTu&noteId=jFYgY7zxuT) · [Review 3](https://openreview.net/forum?id=LB5cKhgOTu&noteId=ro1pYOLePN) · [Discussion 2](https://openreview.net/forum?id=LB5cKhgOTu&noteId=Sxa5obLvKP) · [Reply 24](https://openreview.net/forum?id=LB5cKhgOTu&noteId=zPJT8DTtQc) · [Reply 1](https://openreview.net/forum?id=LB5cKhgOTu&noteId=lWUkTjMkAn) · [Discussion 1](https://openreview.net/forum?id=LB5cKhgOTu&noteId=z3iQ3SJaXr) · [Decision](https://openreview.net/forum?id=LB5cKhgOTu&noteId=EjJr2bFWpc) · [Chair report](https://openreview.net/forum?id=LB5cKhgOTu&noteId=j3Wnl54D6g)

### [QLLM](https://openreview.net/forum?id=FIplmUWdm3) · ICLR 2024

Poster · 4 reviews · 18 author comments · [Paper](https://openreview.net/pdf?id=FIplmUWdm3)

Splits outlier channels, merges similar channels to restore width and fits a low-rank correction for low-bit inference. Reviewers questioned the cost of reassembly around nonlinear operations and how much quality came from extra fitting rather than the channel change.

The authors supplied Triton measurements, component ablations and corrected perplexity figures. Two reviewers explicitly raised their scores to 6. The chair cited implementation evidence despite doubts about generality. Table 3 reports 6,385 versus 6,667 tokens/s on one RTX 3090 for 7B, about 4.2% less throughput than plain W4A4 on a 2,048-token segment. It leaves decode at short batch sizes open. The [local paper notes](../../papers/QLLM.md) distinguish the exact split from approximate merging.

**What could change the assessment?** Measure reassembly and low-rank fitting independently, including single-token latency. Compare with a matched-cost escape path for the same outlier channels.

[Review 3](https://openreview.net/forum?id=FIplmUWdm3&noteId=tVUFCMjEfF) · [Review 2](https://openreview.net/forum?id=FIplmUWdm3&noteId=XHJ5cQRnhR) · [Reply 14](https://openreview.net/forum?id=FIplmUWdm3&noteId=IutDbA9iuc) · [Reply 15](https://openreview.net/forum?id=FIplmUWdm3&noteId=EAhhqiEdCr) · [Reply 6](https://openreview.net/forum?id=FIplmUWdm3&noteId=3qEZP3gWrv) · [Discussion 5](https://openreview.net/forum?id=FIplmUWdm3&noteId=PExity92vq) · [Discussion 7](https://openreview.net/forum?id=FIplmUWdm3&noteId=gDl1X8ibCD) · [Decision](https://openreview.net/forum?id=FIplmUWdm3&noteId=slse1vrFle) · [Chair report](https://openreview.net/forum?id=FIplmUWdm3&noteId=HgCzl5BdmD)

### [LQ-LoRA](https://openreview.net/forum?id=xw29VvOMmU) · ICLR 2024

Poster · 4 reviews · 7 author comments · [Paper](https://openreview.net/pdf?id=xw29VvOMmU)

Initializes a trainable low-rank residual and a quantized base by iterative reconstruction, then allocates precision under a memory constraint. Reviewers asked whether QLoRA or GPTQ plus an adapter already delivers the gain, and whether rank should be optimized with precision.

The authors distinguished explicit joint initialization from later adaptation and identified LREC as the GPTQ-plus-LoRA control. One reviewer raised their score while retaining reservations. The chair credited the initialization procedure and cross-task evidence while asking for cleaner attribution. The text preceding Table 2 gives a useful accounting example. A 2.75-bit target becomes 2.85 bits on 70B and 2.95 bits on 7B once the adapter is counted. The table includes an 8-bit representation of the low-rank components.

**What could change the assessment?** Give the same byte and update budget to rank selection, Fisher weighting and better base quantization in turn. Include the unadapted checkpoint.

[Review 2](https://openreview.net/forum?id=xw29VvOMmU&noteId=KiRVKvlyeg) · [Review 4](https://openreview.net/forum?id=xw29VvOMmU&noteId=mNxDn8kZuD) · [Reply 6](https://openreview.net/forum?id=xw29VvOMmU&noteId=WFIsO2FJWc) · [Reply 4](https://openreview.net/forum?id=xw29VvOMmU&noteId=q3e7Yf87dW) · [Discussion 4](https://openreview.net/forum?id=xw29VvOMmU&noteId=Xtw6Q5UXVz) · [Discussion 2](https://openreview.net/forum?id=xw29VvOMmU&noteId=0RgH4I3bTs) · [Decision](https://openreview.net/forum?id=xw29VvOMmU&noteId=alXy3w32jy) · [Chair report](https://openreview.net/forum?id=xw29VvOMmU&noteId=ky897Y0U5O)

### [SeedLM](https://openreview.net/forum?id=u3TL0qxLWf) · ICLR 2025

Poster · 3 reviews · 14 author comments · [Paper](https://openreview.net/pdf?id=u3TL0qxLWf)

Stores seeds and coefficients that regenerate weight blocks at inference without calibration examples. Reviewers questioned missing GPTQ and fine-tuned baselines, disputed reference perplexities, and asked whether seed search and reconstruction were practical on GPUs.

The authors added GPTQ results and said both SeedLM and AWQ could compress Llama 2 7B in under 20 minutes on the same A100. A reviewer cited that comparison when raising their score to 6. The chair credited a distinct representation and FPGA evaluation while acknowledging GPU and reproducibility gaps. Table 4 reports 120,105 total FPGA lookup tables for SeedLM versus 20,800 for the reference. An offline A100 compression result cannot establish the online throughput of that hardware design.

**What could change the assessment?** Measure packed 4-bit reads against in-register regeneration for a single matched matrix. Vary batch size until the extra computation outweighs any bandwidth benefit.

[Review 3](https://openreview.net/forum?id=u3TL0qxLWf&noteId=kEudpy1aW5) · [Review 2](https://openreview.net/forum?id=u3TL0qxLWf&noteId=iuPhJqHchE) · [Review 1](https://openreview.net/forum?id=u3TL0qxLWf&noteId=LxwVSFoxXf) · [Reply 14](https://openreview.net/forum?id=u3TL0qxLWf&noteId=7QAopIBvaf) · [Reply 3](https://openreview.net/forum?id=u3TL0qxLWf&noteId=CbG4XrRaN0) · [Discussion 1](https://openreview.net/forum?id=u3TL0qxLWf&noteId=FapqI9FOe6) · [Reply 10](https://openreview.net/forum?id=u3TL0qxLWf&noteId=I6q9GdndHa) · [Decision](https://openreview.net/forum?id=u3TL0qxLWf&noteId=Z3nu7RioHS) · [Chair report](https://openreview.net/forum?id=u3TL0qxLWf&noteId=W5dEqYEicv)

### [Quamba](https://openreview.net/forum?id=mnna9LUg7P) · ICLR 2025

Poster · 4 reviews · 20 author comments · [Paper](https://openreview.net/pdf?id=mnna9LUg7P)

Clips activations entering a selective state space model and rotates outputs for static 8-bit quantization. Reviewers asked what was specific to selective scans, how the latency comparison worked and whether a scalar stability argument extended to matrices.

The authors clarified the Mamba-Had baseline, added optimized clipping, detailed timings and extended the proof. The chair reports three score increases. The chair valued measured latency and the revised baseline. Table 13 also shows a sharp negative result on Mamba-2.8B. Across six zero-shot tasks, FP16 gives 63.1%, Quamba W8A8 gives 62.2%, and W4A4 gives 29.3%. Mamba-Had W4A4 also collapses to 30.2%. This makes a better global rotation alone a weak first bet.

**What could change the assessment?** At W4A4, isolate the scan input, recurrent state and output path one at a time. Test whether selectively restoring one path to 8 bits recovers long-sequence accuracy.

[Review 3](https://openreview.net/forum?id=mnna9LUg7P&noteId=xcxBvshcwv) · [Review 4](https://openreview.net/forum?id=mnna9LUg7P&noteId=JnLjYarPrj) · [Reply 8](https://openreview.net/forum?id=mnna9LUg7P&noteId=dtZXPsprDO) · [Discussion 3](https://openreview.net/forum?id=mnna9LUg7P&noteId=F0pmeaRz3D) · [Reply 5](https://openreview.net/forum?id=mnna9LUg7P&noteId=MejyPRBSsd) · [Discussion 2](https://openreview.net/forum?id=mnna9LUg7P&noteId=IsJL6zL0y3) · [Decision](https://openreview.net/forum?id=mnna9LUg7P&noteId=9uKdanLVSK) · [Chair report](https://openreview.net/forum?id=mnna9LUg7P&noteId=V4V35JZlNI)

### [SpikeLLM](https://openreview.net/forum?id=ZadnlOHsHv) · ICLR 2025

Poster · 4 reviews · 17 author comments · [Paper](https://openreview.net/pdf?id=ZadnlOHsHv)

Uses saliency to assign longer or shorter spike representations, aiming to concentrate computation on the most sensitive channels. Reviewers asked whether modern rotation methods already remove the problem, how costs were counted and how much of the gain followed from extra training.

The authors added comparisons within QuaRot and GPTQ pipelines and expanded training experiments. A follow-up corrected a visualization and located the salient layers in value and output projections. The chair credited comparisons with recent methods and the complexity discussion. Equation 12 motivates a bit-operation accounting model. A lower operation count alone leaves the cost of memory traffic and irregular scheduling unresolved. The corrected layer selection also narrows the most informative ablation.

**What could change the assessment?** Fix the training tokens and representation budget. Compare saliency routing with random routing and conventional mixed precision on the same layers, including measured energy per token.

[Review 1](https://openreview.net/forum?id=ZadnlOHsHv&noteId=VUizPtToz5) · [Review 3](https://openreview.net/forum?id=ZadnlOHsHv&noteId=PrdUjNUag3) · [Review 4](https://openreview.net/forum?id=ZadnlOHsHv&noteId=jr4ZgA0c5D) · [Reply 3](https://openreview.net/forum?id=ZadnlOHsHv&noteId=xnOBDcnAZd) · [Reply 10](https://openreview.net/forum?id=ZadnlOHsHv&noteId=K8hzdWooDU) · [Discussion 3](https://openreview.net/forum?id=ZadnlOHsHv&noteId=Hpd0ftTns9) · [Reply 1](https://openreview.net/forum?id=ZadnlOHsHv&noteId=MQIJXioEVE) · [Decision](https://openreview.net/forum?id=ZadnlOHsHv&noteId=6jl6KWkdTn) · [Chair report](https://openreview.net/forum?id=ZadnlOHsHv&noteId=KaniKnTR83)
