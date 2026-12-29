# Weight rounding that preserves when a model changes its mind

**A higher-cost alternative if the intended benchmark is long-form reasoning.** Try preserving the change in closing-token preference between two points of the same solution. A model should be able to continue at an earlier boundary and commit at a later one. Minimizing the difference between teacher and student *changes* is an offline quantization criterion. There is no new decoding rule. Free-generation accuracy is the deciding result.

## Where the benchmark leaves room

| Observation | Why it changes the method |
|---|---|
| [FisherQuant Table 1](https://arxiv.org/html/2612.33476) reports 65.42 → 80.42 AIME pass@1 on Qwen3.5-35B-A3B, with truncation 34.6% → 17.1% on a 4.00-bpw affine INT3 grid. On Qwen3-8B the analogous scores are 34.17 → 62.29. | The unweighted MSE comparison lacks the trajectory calibration of the new method. Beat a strong calibrated quantizer before attributing gains to any trajectory objective. Group metadata consumes a full bit on these affine rows. |
| [FisherQuant Appendix C.2](https://arxiv.org/html/2612.33476#A3.SS2) reports 3.59-bpw Qwen3-8B GPTQ vs Fisher-GPTQ. Prefix KL improves .0398 → .0338, but AIME pass@1 falls 69.17 → 63.33, and truncation rises 6.3% → 16.9%. Both use target-domain AIME calibration. | Keep the original rounding pass intact. Apply constrained edits afterwards with a separate validation pass. Use nonbenchmark prompts and report the calibration domain. |
| [FisherQuant Table 3](https://arxiv.org/html/2612.33476) starts with a collapsed symmetric INT3 model on the 35B hybrid. Restoring 4.07% dense weights by whole projection gives 82.08 at 4.03 bpw. Restoring 3.87% routed weights by element gives 25.83 at 4.01 bpw. | Test the small resident projections first when compressing the whole model. The two restorations also differ in granularity. This says much less about routed-only compression that already retains dense weights in high precision. |
| [ConciseQuant Table 1](https://arxiv.org/html/2612.24291) reports Qwen3.5-9B W4A4 MATH-500 strict/permissive accuracy 48.2/64.8 → 56.4/69.6. Rotation alone at α=.75 gets 54.6/64.4. Tokens per strict solve fall from 15,680 to 12,678 with both stages. | The first-stage strict benefit can coexist with a small loss under permissive extraction. Track both, plus missing delimiters and truncated reasoning. The method penalizes excess projection onto a reflection direction. |
| [RECAP Table 2](https://arxiv.org/html/2610.15259) at 8K prefix, R1-Distill-Qwen-1.5B W4A4KV4, reports 77.2 → 78.2 MATH500 and 14.4 → 16.7 AIME-120. Mean MATH generation falls from 8,862 to 7,816 tokens. | A competing explanation for long-form failure is the history the quantized model reads. Use 16-bit KV first, then replay with the deployed KV. The 12K comparison has a decoding caveat in the paper. |
| [RTAQ §§3–4](https://arxiv.org/pdf/2611.37751#page=5) privileges experts used immediately before a closing token. [QDA §4.3](https://arxiv.org/html/2611.23388) finds a recipe where lower KL coexists with four times as many capped answers. | Changes in the weight code should improve meaningful decisions under a fixed generation budget. Include expert protection and early-closure diagnostics. |

### Other methods that bound the claim

* [OnPTQ](https://arxiv.org/abs/2609.36828) already compares full and low-precision predictions on student prefixes, samples alternatives and values their consequences in multimodal models. [On-policy distillation, Table 2](https://arxiv.org/html/2609.26708) takes Qwen3-0.6B W2.79 from 10.4 to 24.2 on MATH-500 after an initial distillation phase. That is extra training on a small model. Use its calibration idea without conflating the budgets.
* [QuantLRM](https://arxiv.org/abs/2602.02581) uses information from a prior fine-tuning step. [LAQuant](https://arxiv.org/abs/2605.08755) includes the next layer in a training objective. [ScaleQ-1.58](https://arxiv.org/abs/2608.01078) addresses calibration for ternarized reasoning models. They make a general claim about “reasoning-aware” data or reconstruction too broad.
* [Lotfi et al.](https://arxiv.org/abs/2606.00206) and [RATIO](https://arxiv.org/abs/2609.39801) apply inference-time token penalties. Include a cheap decoding adjustment as a separate control if committing earlier is the main effect. [Low-bit failure recovery](https://arxiv.org/abs/2606.02011) also explores high-precision planning and repetition rescue. Account for repeated tokens and auxiliary model memory.
* [Two-pass Trajectory Calibration](https://arxiv.org/abs/2612.37417) uses the sequence of compensated weight values encountered by a quantization engine. That use of “trajectory” is distinct from a model-generated reasoning trace.

## Proposed operator

Use a checkpoint with an explicit, single-token thinking delimiter. Build a small prompt bank outside the evaluation sets. Save teacher and current student rollouts, including failed or truncated ones. On a fixed prefix at each selected boundary compute

    m(t) = logit(close) − logsumexp(logits of all other tokens)
    δ(t) = m_student(t) − m_teacher(t)

For two endpoints p and q from a single **identical token history** choose p near a genuine continuation and q at the later pre-closing position, or choose two continuing positions. On unfinished traces include late continuing pairs. Never pair logits from diverged prefixes. Stratify by teacher margin and elapsed length. Use the teacher scores to define strata, without assuming every sampled teacher close was correct. A paired error δ(q)−δ(p) isolates distortion in the relative preference for stopping. Alone it is blind to a common shift. Retain an absolute term.

    L = L_block + λ mean_pairs (δ(q)−δ(p))²
                + μ mean_endpoints δ(t)²

**The term that must earn its place is −2 δ(p) δ(q).** Use the same endpoints, normalization and gradients with that term omitted as a control. Include random endpoint pairing matched on length and margin. Equally weighted pairs with repeated endpoints require repeating their diagonal contributions in the control.

### Making this a quantizer

Start from an ordinary calibrated packed grid. Limit changes to existing group-scale choices or shortlisted legal code edits in a few layers. Keep the rest of the inference graph fixed. For an edit j let h_tj be the directional derivative of the endpoint margin with respect to its decoded weight change at the current student. With current pair residual r_i = δ(q)−δ(p) and d_ij = h_qj−h_pj, score

    ΔL_j ≈ exact local ΔL_block,j
          + λ mean_i (2 r_i d_ij + d_ij²)
          + μ mean_t (2 δ(t) h_tj + h_tj²)

For each accepted edit update r and δ, then rescore. This accounts for signed interaction with already selected edits within the local linear approximation. A scale candidate changes a weight group, so h is the inner product of that group's **actual rounded** change and the corresponding margin gradient. Keep signed responses only for shortlisted candidates, avoiding a dense endpoint-by-parameter array. For 256 endpoint pairs and 16,384 edit candidates the FP32 difference table is 16 MiB. The reverse passes and activations can cost much more.

Start on a late dense projection and 16 pairs. An endpoint derivative is a vector–Jacobian product through the suffix, including dependencies on earlier positions. A gradient of summed endpoint scores is insufficient to recover all individual signed rows. Measure time before expanding. Refresh the approximation after a small batch of accepted edits and check exact teacher-forced logits on fresh examples. Roll back steps that violate the reconstruction budget or fail to improve the exact surrogate. For a hard MoE router the derivative assumes fixed support and can be misleading. Use exact replay for finalists.

### Decide whether it deserves the expensive runs

1. Challenge an identically calibrated strong baseline, Fisher-style diagonal weighting, ordinary endpoint matching, paired matching and shuffled pairs. Include additional calibration at the same time cost. On a routed-only checkpoint include a termination-expert budget control.
2. Compare paired strict correctness under the same decoding, prompts, random seeds and token limits. Separately measure permissive correctness, missing close token, premature close when an earlier valid correction was still needed, repetition and total generated tokens divided by strict successes. Preserve all failures in the denominator of accuracy and the numerator of cost.
3. Use a broad disjoint development set before a small AIME test. A single question contributes 1.67 points to an unweighted 60-question mean. Multiple completions reduce sampling noise but do not add independent questions. Hold out a coding or science suite.
4. Stop if endpoint matching without the cross term ties, or if the apparent gain vanishes under strict grading, actual generation or an equal compute control. If only duration improves, state the actual tradeoff. A method requiring many full-trace backpropagations would be a poor first choice on low-FLOP hardware.

[Task-wise reanalysis](benchmarks.md) · [Older reasoning-cost calculations](../../research_opportunities/reasoning/explorer.html) · [Index](README.md)
