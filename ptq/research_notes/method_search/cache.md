# Recurrent state and KV quantization for hybrid LLMs

Research memo, December 26, 2026. Results below are from primary papers. Proposed algorithms, thresholds and cost calculations are my own. No experiments run.

**First bet** — keep a strong state bit allocator fixed, change the *joint decisions for the integer codes* so that errors cancel along directions that future tokens will read. The primary rate target is about 4.75 actual bits per recurrent-state entry, after scales and exceptions. Try Qwen3.5-4B first, confirm on Qwen3.5-9B and make Qwen3.6-35B-A3B the main result if it survives. Keep attention KV, weights and convolution buffers at baseline precision first. Add quantized KV as a transfer test. A pure KV method is a separate, lower-conviction project.

The vulnerability is repeated low-precision writeback during **generation**, particularly on small and MoE Gated DeltaNet (GDN) models. Several recent methods nearly saturate the larger dense models at nominal 4 or 6 bits. A paper just adding another head ranking, a protected window, or unrestricted feedback has formidable prior art.

## Benchmarks to beat

### A stronger comparator than STEPQuant alone

[Global Gradient-aware Allocation and Pure-Write Sliding Windows (GGA+PW), Table 1](https://arxiv.org/pdf/2610.39931#page=10), [Table 3](https://arxiv.org/pdf/2610.39931#page=19) and [Table 7](https://arxiv.org/pdf/2610.39931#page=22). Seven-task macro-average in percent and authors' equivalent bits per state entry, including pivots, scales and queues. BF16 weights, 24 GDN layers × 32 heads × 128 × 128, 32 calibration segments of 2,048 WikiText-2 tokens. @4 candidates include 2/4/6/8-bit integer heads and 32 FP16 heads. PW-S8 separately carries eight recent writes as pairs of compressed vectors and evolves them under the transition.

| Qwen3.5 | FP32 | STEP@4 | GGA@4 | GGA@5 | STEP@4+PW8 | GGA@4+PW8 | GGA@6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B score | 75.54 | 31.44 | **50.92** | 67.23 | 63.67 | **69.83** | 71.83 |
| 4B bits | 32 | 4.758 | 4.753 | 5.678 | 5.790 | 5.784 | 6.573 |
| 9B score | 79.95 | 37.42 | **67.26** | 78.22 | 70.02 | **78.63** | 79.22 |
| 9B bits | 32 | 4.755 | 4.749 | 5.679 | 5.786 | 5.780 | 6.573 |

The strong control at 5.78 bits is a wider base state too. On 9B the queue wins only 0.41 points over GGA@5 despite 0.101 more bits, though it shortens mean output from 26.78K to 23.89K tokens. On 4B it wins 2.60 points. In the 4B @4 setting the GGA AIME26/HMMT scores are 30.67/17.58 vs FP32 86.67/63.64, improving to 74.00/57.58 with the queue. The room for improvement is substantial *if* these control runs reproduce. The paper's [Appendix D, Table 8](https://arxiv.org/pdf/2610.39931#page=22) makes stop reasons important outcomes. A broken model can terminate quickly or run to the cap.

### The large-model target

[STEPQuant, archived submission](https://openreview.net/forum?id=OoetS6pSkM) identified by title in the local ICLR archive. All following numbers use the [public paper, Tables 1–4](https://arxiv.org/pdf/2609.38169#page=7). STEP combines gate-derived lifetime and distortion allocation, protected FP16 pivots, row sensitivity and fitting scales along both axes. Long reasoning uses LCB v6, EvalPlus, AIME26, MATH-500, HMMT Feb26, GPQA-D and IFBench, with 5/5/64/4/64/8/4 samples per prompt, up to 65,536 generated tokens, temperature 1, top-k 20, top-p .95. Do not combine with GGA's different evaluation, which includes HumanEval+ and a different sampling protocol. In particular, the reported STEP@4 9B means differ by 23.73 points.

| Model | FP32 state | Uniform INT8 | STEP@6 | STEP@4 | Reason to test |
|---|---:|---:|---:|---:|---|
| Qwen3.6-35B-A3B | 70.16 | 36.49 | 71.03 | **54.09** | largest useful @4 gap here |
| Qwen3.5-9B | 66.39 | 53.08 | 66.64 | 61.15 | check protocol sensitivity |
| Qwen3.6-27B | 71.72 | 68.55 | 72.72 | 71.63 | try a lower rate |
| Qwen3.8-27B | 80.60 | 71.86 | 80.59 | 80.51 | saturation check |
| Kimi-Linear-48B-A3B-Instruct | 61.52 | 56.02 | 61.47 | 58.52 | key-wise decay (KDA) transfer |

35B-A3B @4 drops from 77.08 to 33.33 on AIME26, 52.84 to 22.92 on HMMT and 68.06 to 50.24 on LCB. Uniform INT4 averages just 7.26. No GGA number is established here. **Rebuild GGA on this model before treating the gap as available.** STEP Table 3 also gives Kimi AWQ weights 58.95 with FP32 state vs 56.66 @4. Table 5 Kimi RULER at 128K scores 99.53 vs 99.50. Retrieval alone would miss much of the failure.

[STEP Appendices C–E](https://arxiv.org/pdf/2609.38169#page=24) matter for replication. Table C3 emits the current output before storing the compressed state. Table D4 counts **4.621** packed bits at @4 on Qwen3.8-27B, with 32 of 2,304 heads FP16. The 6.361 @6 and Kimi 4.300/6.300 entries are analytical compact layouts. Kimi protects 512 of 81,920 key rows, with .25 bits for dual-axis scales and .05 pivot overhead over the replaced 8-bit choices. Compute new counts for 35B. Table E8's uniform four-bit dual-axis ablation improves three-task mean from 66.00 to 73.95 on Qwen3.8 and 31.97 to 38.89 on Kimi by including row importance. Replacing an unweighted fit is an easy win already established.

### Other collisions and controls

| Primary source | Result or constraint |
|---|---|
| [Low-Bit Recurrent States in Hybrid Language Models, §5 Tables 2–3](https://arxiv.org/pdf/2609.30950#page=6) | Decay and range proxy for future observability, with variable widths. At per-token writeback, 4.5 bits total on Qwen3.6-35B-A3B, excess WikiText NLL +.086 vs +1.15 range-only and +2.41 fitted INT group 32. Qwen3.8-27B +.015 vs +.024 and +.293. Expert-pruned Kimi-REAP-35B at 4.156 bits +.040 vs +.047. Eight 2K windows overlap rule selection, simulated quantization. At 64-token write intervals on Qwen3.6, 2.5 bits +.057 **ties** plain block INT. A chunked run cannot validate decoding. |
| [When Dynamic Scaling Fails, Tables 2 and 4](https://arxiv.org/pdf/2610.15139#page=7) | Dynamic INT4 excess NLL on Qwen3.5-0.8B/2B and Mamba-2-1.3B 5.39/6.21/7.22 is worse than zero state 3.05/4.08/3.19. On the two Qwens first three layers INT8, rest INT2 ties optimized assignment at 1.58/2.00 vs MSE-ranked 3.24/3.43. Include static scales, a fixed early-layer allocation and an ablated state. |
| [Quantizing Recurrent Language Models Is Easier Than You Think, Tables 7–8](https://arxiv.org/pdf/2611.01864#page=8) | INT8 stochastic rounding with value vs key grouping gives median excess cross-entropy .0001 vs .8767 on Qwen3.5 and .0001 vs 6.5132 on Nemotron-H. Kimi AIME avg@32 62.6 vs 63.6 with FP32 state. Axis, scale policy and rounding must be crossed in controls. |
| [DAMP, Table 1](https://arxiv.org/pdf/2608.27513#page=7) | 35B Qwen3.6 AIME26 FP32 85.46, INT8 at 9 bits 18.48, scaling and reordering at 9 bits 63.98, DAMP at 9.9 bits 83.82. Higher rate reference. STEP Table 1's 6.38-bit DAMP only gets 33.93/38.82 macro on Qwen3.8/Kimi. |
| [LeapQuant, Tables 2–3](https://arxiv.org/pdf/2609.38166#page=9) | 9B Qwen3.5 AIME 7.1 at per-step INT8 → 82.4 with window 16 → 86.6 adding four compensator tokens → 87.9 with smoothing. Charge pending updates and compensator storage. |
| [Preserving Updates, Table 2](https://arxiv.org/pdf/2610.15709#page=7) | Low-Rank Bypass buffers small updates. Bounded Directional Rounding avoids reversing update signs. 1.3B GDN WikiText-103 8K PPL 79.76 at INT4/4.50 bits, 26.85 at 5.25 bits vs FP32 24.19. Directional rounding alone is a cheap challenger. |
| [ReplaySSM, Table 2](https://arxiv.org/pdf/2610.13778#page=9) | Separate read state and update checkpoint with a 16-step replay buffer. Across four models including Nemotron-3 Super 120B and Qwen3.5-122B-A10B, mean GPQA loss 13.05 points shared NVFP4 with stochastic rounding vs 1.77 with NVFP4 read and FP8 stochastic update. Track bytes resident separately from bytes touched. |
| [DASC, Table 2](https://arxiv.org/pdf/2608.30386#page=8) | Prefix replay only. Kimi AIME26 60.65 dense vs 53.98 W64 and 51.53 random. Separate prefix checkpoints from active decode storage. |

## Why dense error feedback is an unfair memory comparison

[Joint KV-Cache and Recurrent-State Quantization, §§3–4, 6–7 and Eq. 11](https://arxiv.org/pdf/2611.38968) and [authors' code and raw results](https://github.com/skytinstone/hybridquant) give a useful independent yardstick. Qwen3.5-4B has 16,384 KV entries per token and 12,582,912 state entries per sequence. Equal precision crossover is 768 tokens. The paper's grouped asymmetric simulation quantizes after prefill, then every decode token. On 200 GSM8K questions, cap 4,096, BF16 .600, KV4+S6 .100 → .555 with feedback, S8 alone .345 → .600, S4 alone .045 → .345 with repetition still .375. The joint NLL interaction at 4/4 is +.029 [.009,.049] on 0.8B and −.002 [−.009,.005] on 9B. Do not rely on a large systematic interaction.

My payload accounting for *active* requests, before metadata. KV4 costs 8 KiB per token. S6 costs 9 MiB, while full feedback adds 24 MiB per request. Thus KV4+S6 with feedback crosses over at **4,224** tokens. At length 512 it uses 4+9+24 = 37 MiB vs BF16 16+24 = 40 MiB. Without feedback the 13 MiB figure is attractive but belongs to a different quality regime. Compute idle prefix, active request, decode bytes transferred and temporary peak independently. At 32K KV4 costs 256 MiB, so saving another 1.5 MiB per state chiefly matters for full-state traffic each step, high concurrency with short prompts and checkpointing.

## Proposed methods

### 1. Round a column jointly to protect future readouts

Let the exact next state computed from the stored predecessor be \(X_t=F_t\hat S_{t-1}+\beta_t k_t v_t^\top\), \(F_t=(I-\beta_t k_tk_t^\top)D_t\). Emit \(q_t^\top X_t\) first. A write error \(E_t=\hat S_t-X_t\) reaches read \(t+j\) along \(a_{tj}=F_{t+1}^\top\cdots F_{t+j}^\top q_{t+j}\) for fixed inputs. Estimate \(M= \mathbb E_t\sum_{j=1}^{H} w_j a_{tj}a_{tj}^\top\) per head from **calibration only**, using sampled horizons 1, 2, 4, 8, 16, 32, 128 and declared weights. Include post-gate readout strength if useful. Approximate \(M\) by a nonnegative diagonal plus \(UU^\top\) of rank 1, 2 or 4, with shrinkage. This first-order surrogate ignores trajectory changes in the rest of the model. Verify by closed-loop decode.

Freeze GGA or STEP allocation, scales and protected entries. For each value column minimize \(e^\top M e\) over the two bracketing codes per key coordinate, with \(e=\hat x-x\). Write \(M\approx B+UU^\top\), where \(B\) is diagonal. Initialize nearest, cache \(z=U^\top e\), score a move of size \(\delta_i\) to the other bracket using

\[
\Delta_i=2\delta_i(B_{ii}e_i + U_{i:}z)+\delta_i^2(B_{ii}+\|U_{i:}\|^2).
\]

Take the most negative move, update \(z\), stop after one or two flips. Test an alternate four-row block search with 16 patterns as an offline upper bound per block. For a parallel kernel, avoid applying all individually good flips simultaneously since their cross-terms can reverse the gain. Use one winner per column, or reevaluate the summed change. Sensitive heads only if reductions dominate. No extra request state. At rank 2, FP16 bases for 768 heads cost 384 KiB shared, plus diagonals. Report these bytes at batch 1 and amortized.

**Why this could be distinct.** Observability-based allocation and gradient-ranked heads are taken. Here a positive error in one key coordinate intentionally cancels a negative error elsewhere at *fixed codes per head and fixed scales*. Diagonal sensitivity alone cannot choose such a swap at fixed scales. Test diagonal-only, random directions, current-query PCA, no transitions, sign-preserving rounding, unbiased stochastic rounding, and full-matrix greedy on a few heads. If a static orthogonal basis change with independent rounding ties, prefer the simpler result. A useful mechanism check is that a sign-scrambled \(U\) preserving row norms should destroy the benefit.

### 2. Carry a compressed residual through the next transition

If readouts concentrate but one-shot rounding fails, retain only \(R_t=Q_8(U^\top(X_t-\hat S_t))\) with orthonormal basis \(U\) and restore \(F_{t+1}U R_t\) at the next update, including the read. This cancels the projected write error before the next read, up to sketch rounding. It differs from simply adding a residual after the transition when decay or overwrite is strong. In calibration optimize the basis against residuals, minimizing \(\mathbb E\|M^{1/2}(I-UU^\top)E_t\|_F^2\) over small candidate bases. Compare future-read eigenvectors, residual PCA and state PCA first.

At 128×128, rank two INT8 plus one FP16 scale per retained row costs \(2(128·8+16)/128^2=.127\) bits per state entry before alignment. At 4.75 total, lower base allocation by this amount, or show the whole curve. Compare giving those bytes to more pivots, higher base precision, a shorter PW window, compressed updates, rank-matched residual SVD and direct storage of protected projections. Algebraically this is also a low-rank correction to a quantized matrix. A broad claim of inventing low-rank state storage would be weak. The testable contribution is the choice of residual subspace and its cost vs buffering recent writes. A dense residual is only a diagnostic upper reference. Two rank-\(r\) multiplies per update add roughly \(4r\) floating operations per state entry plus reductions. Drop if a byte-matched change in precision ties.

### 3. Compensate key rounding with value rounding at write time

Lower priority, usable on the attention layers alone. [Locating the Errors That Matter, Tables 6 and 10–13](https://arxiv.org/pdf/2612.38796#page=8) finds Qwen2.5-7B BF16 175/200 GSM8K, full FP8 9, keep first-layer keys 169, reconstruction-based selection 8. A separate vLLM run gets 82/100 at 57,344 bytes/token, 4 at 28,672, 85 at 29,184 protecting layer-0 keys. [PRO-KV, Table 3](https://arxiv.org/pdf/2612.19709#page=6) restores INT4 GSM8K from 0 to 80.4 vs 80.2 full precision via pre-RoPE offset handling. These pathologies have cheap remedies. [Output-Aware Rotation, Table 1](https://arxiv.org/pdf/2608.02691#page=5) already reaches 65.68 vs BF16 65.66 on Qwen3-8B at 2.32 bits with OSCAR+OptR. Qwen3-4B-Thinking reaches 65.38 vs 67.58, Phi4-14B-reasoning-plus 55.60 vs 58.57. Include these strong controls.

For a stored token \(i\), one query's first-order attention output error is \(p_i[\delta v_i+(v_i-o)q^\top\delta k_i/\sqrt d]\). Gather calibration query/head and relative-position buckets with prototypes for future queries and attention outputs. Given a candidate key rounding error, choose the value grid point nearest

\[
v_i-\frac{\sum_b w_b(v_i-o_b) q_b^\top \delta k_i}{\sqrt d\sum_b w_b},
\qquad w_b\approx\Pr(b\mid k_i,v_i,\text{prefix})\,\mathbb E[p_i^2\mid b].
\]

Sum over grouped query heads in the same coordinates, include relative RoPE phase, cap the correction to a fraction of a value grid step, and test two to four candidate key roundings. Fit bucket statistics on disjoint calibration traces, use only past observations online. Keep the cache layout unchanged and report shared prototype storage. The specific bet is the K–V **cross-term** after strong separate rotations. Compare with zero and shuffled cross-term, cross-term from an oracle future trace for diagnosis only, layer-0 protection, centering and putting the same bytes into keys. Stop if even the oracle fails to lower held-out attention-output loss by 10% or if causal buckets capture less than a quarter of that gain. Higher-order terms and cancellation across tokens can defeat the approximation.

## Smallest decisive search

1. Reproduce two budget points on Qwen3.5-4B. Use identical prompts, tokenizer, thinking mode, seed policy, sampling, cap, stop logic, state order, accumulation and graders. Freeze a packed byte ledger and CPU reference tests. Check chunk size one against an explicit loop. Verify same FP32 baseline before interpreting any paper-to-paper gap.
2. Replay cached local transitions per head on separate GPUs. Screen by held-out 1–128-step readout loss and the fraction of that loss attributable to off-diagonal terms. Discard method 1 if full-matrix greedy cannot reduce readout loss by 10% on sensitive heads on two domains. Replay is a screen only. Electronically log calibration cost, seeds, bit maps, padded bytes and code hashes.
3. On survivors require at least 15% lower *excess* NLL over the best matched comparator across two held-out domains at 2K and 8K decode, with no worse long-tail repetition or cap rates. Skip ratios near zero. Then require a meaningful paired generation gain, provisionally three macro points on 4B with a positive problem-bootstrap lower bound, or equal quality at least .4 bits cheaper. Retest on 9B and then 35B. Freeze settings before final benchmark prompts. Bootstrap problems rather than treating many samples per question as independent.
4. Use spare HBM to replicate independent trajectories and retain reference traces. Use PyTorch XPU tensor operations for initial scoring and validate packed storage separately. Long sequential generation and repeated reductions, especially at 65K, are the risk on older Intel GPUs. Measure one matched decode batch before budgeting the full suite. Limit engineering to a fused read/write implementation of the winner if quality survives. An agent can automate trace generation, shape checks, sweeps and paired reports. Human review should focus on baseline parity, causality, rate accounting and final protocol. Keep simulated accuracy and measured runtime claims separate.

These are proposed stop rules. The public literature establishes the competing methods and scores, while the novelty and efficacy of the three proposals remain hypotheses.
