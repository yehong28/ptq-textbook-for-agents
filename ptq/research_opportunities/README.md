# Twelve PTQ experiments worth running

**Start with the calibration weighting experiment.** It has a reproducible synthetic effect, a counterexample to a tempting explanation, and a direct test on cached model activations. If the immediate goal is a low-cost paper correction, start with the byte accounting in experiment 3 instead.

These are research proposals, ranked by how sharply the first test could change a conclusion, how much existing evidence can be reused, and the cost of a negative result. Novelty remains open. The budgets specify pilot workloads. They are not estimates for a complete paper. All proposed checkpoint runs remain unexecuted.

| Rank | Question | Smallest informative first step |
|---:|---|---|
| 1 | Does length weighting help because it changes the domain mix? | Run the [cached-activation test](pilot/cached_fits.md) and compare with the [32-seed pilot](pilot/README.md). |
| 2 | Does task-style calibration work after removing overlap? | [Screen for matching questions and completions](overlap/README.md) before fitting any weights. |
| 3 | Do reported gains survive a byte-matched comparison? | Count packed bytes and run the [two-plane file test](storage/README.md). |
| 4 | Which reconstruction measure predicts transfer? | Rescore the same stored candidates on three probe corpora. |
| 5 | Does correcting upstream error require a layer-specific rule? | Compare four targets on frozen input pairs. |
| 6 | Which TesseraQ decisions should harden first? | Verify the five-entry example, then fit a single block. |
| 7 | When do deferred updates change an exported GPTQ model? | Compare grouped nearest rounding with the three grid policies. |
| 8 | Is asymmetric calibration benefiting from the solver or the operation order? | Recompute the interaction from the published four cells. |
| 9 | Does a cache flush alter the current answer? | Replay a single attention head at lengths around the boundary. |
| 10 | Can a faster model take longer to reach a correct answer? | [Explore decode-rate thresholds](reasoning/explorer.html) for 96 task comparisons and 16 pooled panels. |
| 11 | Does balancing expert coverage protect rare routes? | Replay a fixed routing trace before refitting the experts. |
| 12 | Can FP4 scale scoring predict gains at fixed search cost? | Score the same scale candidates with and without local replay. |

## 1. Separate token weighting from length and topic

**Evidence.** [MaCa, Tables 1 and 3](../research_notes/discovery/MaCa.md) changes sequence lengths and the contribution of individual sequences to a Gram matrix. [COLA, Figure 2](https://arxiv.org/pdf/2510.10618v1#page=4) compares lengths across capabilities. [Calibration execution, Table 4](../research_notes/discovery/calibration-execution.md) shows why changing a backend can change a length contrast. The [synthetic controls](pilot/controls.md) show a further possibility. Equal document weights can improve short-domain error even if no activation vector changes. When both domains have matched length distributions, the advantage disappears in this simulation.

**Test.** Cache activations once from a small frozen model. Sample two topics, each with short and long documents. Construct paired views from the same token rows so the short group contains either mostly A, mostly B or equal proportions. Compute a token-weighted Gram, a document-weighted Gram and a partially normalized Gram. Use the same damped W3G32 solver and fixed grids throughout. Keep an untouched validation set per topic. Then repeat the best and worst contrasts with fresh attention passes, fixed masks and inspected kernel selection.

**Budget and decision.** Three layers × three assignments × three weightings × three streams is 81 layer fits. Use 128 × 1,024 total calibration positions per stream, with no repeated model forward for reweighting. Compare per-topic loss, equal-topic loss and deployment-weighted loss. If benefits follow the short group when topics swap, coverage is a plausible driver. If a benefit persists after topic balancing only with fresh forward passes, test positions and attention separately. If it survives neither control, avoid a general length recommendation.

## 2. Distinguish format, content and answer exposure

**Evidence.** [FragCal Tables 6–7](https://arxiv.org/pdf/2611.11079v1#page=7) retain answer options even when the designated answer is wrong. The [figure reading](../research_notes/evidence/FragCal-p007.md) shows that its comparison group includes tasks represented in calibration. [Table 59](https://arxiv.org/pdf/2611.11079v1#page=44) motivates item-level filtering. The [reanalysis](fragcal/README.md) finds all 20 displayed SR-V2 seed pairs positive in the five-model W2 panel, but the shared-W3 contrast between method groups is close to zero.

**Test.** Build five pools from training data. Use generic prose, a matched question shell with unrelated facts, task questions without options, the same questions with shuffled options and no designation, and complete correctly designated examples. Deduplicate by stem and option set against every test item, then manually audit a sample of near matches. Equalize processed tokens, sequence lengths, updates and topic proportions where possible. Use held-out tasks from both the same and a new family.

**Budget and decision.** Fifteen W2 SR-V2 builds on a small model for five arms and three calibration streams. Add only the two most informative arms for RTN-opt at the same group width. On the paper’s separate 7B setup, 15 × approximately 35 minutes would be 8.75 PVC tile-hours for SR-V2 alone, before evaluation, according to [Appendix F.4](https://arxiv.org/pdf/2611.11079v1#page=23). This is a scenario. If the shell recovers the full effect, the format is sufficient in this setting. If only the complete examples help and gains vanish after deduplication, transfer to unseen content is unsupported.

## 3. Charge every stored byte

**Evidence.** [PTQTP’s stated packing](../research_notes/reviews/opportunities.md) gives 4.25 bits per weight at group size 128. [BAQ Figure 2](../research_notes/evidence/BAQ-p008.md) implies about 2.01 bits by rectangle height, versus 1.92 in the table. [TurboQuant §4.3](../research_notes/discovery/TurboQuant.md) lists a channel split whose payload computes to 2.25 bits against a stated 2.5. These are distinct discrepancies. Adding metadata cannot lower BAQ’s histogram mean.

**Test.** Reconcile the denominator first. Save an inventory of covered tensors, logical elements, groups, payload, scales, zeros, sparse indices, centroids and padding. Compare serialized size with live allocations after warm-up. Verify round-trip logits. For weights, compare PTQTP g128 with symmetric GPTQ W4 g64 and an FP16 scale per group, each at 4.25 planned bits. For caches, use the same context length, anchor set and precision window.

**Budget and decision.** The [CPU packing test](storage/round_trip.py) verified 2,228,224 bytes for 4,194,304 synthetic weights, including both scale arrays. Follow it with three layers, three formats and three calibration streams, 27 layer fits. Require measured byte totals within 1% for an equal-budget claim. If a method loses its advantage, reframe the result as a trade-off curve. If it wins, profile unpacking and memory traffic before making a latency claim.

## 4. Compare reconstruction proxies on unseen inputs

**Evidence.** In the [29 FragCal comparisons](fragcal/reconstruction.csv), 16 combine higher fixed-reference MSE with higher task accuracy. Seed coverage differs. [HIGGS §6.1](../research_notes/discovery/HIGGS.md) identifies a lower-precision limit to a small-error approximation. [DRQ Table 8](../research_notes/discovery/DRQ.md) improves GPTQ substantially but leaves it behind a stronger unrefined initializer in the same table.

**Test.** Store candidates from GPTQ and a strong tuned initializer. Score identical edits with relative weight error, activation-weighted output error, and a penalty on poorly observed directions. Use held-out generic, task-style and out-of-domain probes. Compare rank correlation and regret from selecting a checkpoint before opening final task labels. Fit any per-layer weights on a different model family.

**Budget and decision.** Two initializers × three widths × four saved candidates yields 24 checkpoints or layer substitutes, each rescored on three 64-sequence probes. Start with one layer and advance only if rankings split. If all proxies fail on large W2 edits, test the small-perturbation assumption. If rankings depend mostly on probe domain, report the reference distribution with every loss claim.

## 5. Shrink or redirect upstream corrections

**Evidence.** [QEP pp.5–8](https://arxiv.org/pdf/2504.09629v3#page=5) changes the weight target before quantization. [CoreQ Appendix C.2](../research_notes/discovery/CoreQ.md) reports a setting where full correction gives 10.40 perplexity against 9.36 uncorrected, 8.91 with a quarter correction and 8.41 with its adaptive rule. [Chapter 6](../textbook/ch06-cross-layer-error.md) includes a three-layer counterexample to the claim that every local improvement benefits the final output.

**Test.** Save identical original and quantized-prefix activation pairs. Compare no correction, one constant selected on a separate validation stream, the layer-adaptive rule and direction-dependent ridge shrinkage. Match the mean amount of shrinkage and the search budget. Keep quantization order and scales fixed for the first pass.

**Budget and decision.** Four rules × three depths × two calibration sizes × three streams is 72 local fits. Evaluate at 16 and 128 sequences and include a held-out logit loss. Reject a claim for adaptivity if a validated scalar matches it across depths and streams. Prefer direction-specific shrinkage only if it also reduces downstream error when the local fit improves.

## 6. Resolve progressive rounding order

**Evidence.** The [TesseraQ source check](../research_notes/discovery/TesseraQ.md) finds opposite choices in the paper and a pinned implementation for the first entries to freeze. The [archived review](../research_notes/reviews/reconciled.csv) requests a comparison against straight-through estimation. Table 6 separates scale tuning and progressive rounding but leaves that comparison open.

**Test.** From the same AWQ checkpoint, harden uncertain entries first, confident entries first, a random fraction or all entries under a straight-through estimator. Cross each with scales fixed versus trainable. Match hardening fractions within the three schedules, resolve ties deterministically and log the fitted mask after every round.

**Budget and decision.** One block × four policies × two scale settings × three seeds gives 24 fits. Test immediately after each freeze and after recovery on disjoint documents. If the policies differ only during training, document the implementation choice and its convergence cost. If the final advantage survives scale controls, replicate at early and late layers before a model run.

## 7. Trace a grid change all the way to export

**Evidence.** The [GPTQ code audit](../research_notes/paper_code_discrepancies.md) identifies a dynamic group fit that reads weights from the start of a compensation block. The [synthetic pilot](pilot/README.md) moves 12–14% of G32 codes when the fit is refreshed, with little change in mean held-out loss. The nearest-rounding path in the same OPT script omits grouping, and a grouped tensor may need more scale information than its example packer records.

**Test.** Compare block sizes 32 and 128 under G32. At block size 128 fit on the outer tensor, the compensated group and a static grid. Include a grouped nearest baseline with that static grid. Repeat the two dynamic fits with G128 as a negative control. Compare unpacked weights, integer codes, scales, output error and logits before and after serialization.

**Budget and decision.** Seven variants × three calibration streams is 21 fits on one saved layer. If only the reloaded model differs, investigate packing. If code differences leave task and logit losses unchanged within a predeclared tolerance, log the algorithm version and avoid claiming an accuracy improvement.

## 8. Decompose solver and activation order

**Evidence.** [GPTAQ Table 6](https://arxiv.org/pdf/2504.02692v3#page=9) already contains the four cells below. Lower WikiText-2 perplexity and higher task accuracy are better. The order can change the size of the apparent solver gain.

| Llama-3-8B with QuaRot | GPTQ perplexity | GPTAQ perplexity | GPTQ accuracy | GPTAQ accuracy |
|---|---:|---:|---:|---:|
| Weight then activation | 7.80 | 7.68 | 67.1% | 69.2% |
| Activation then weight | 7.78 | 7.36 | 68.6% | 69.6% |

At fixed order, the solver improves perplexity by 0.12 or 0.42 and accuracy by 2.1 or 1.0 points. Comparing the diagonal gives 0.44 and 2.5 points. These are distinct questions. [FOEM Table 8](https://arxiv.org/pdf/2507.11017v2#page=7) adds a cost comparator in a separate setup.

**Test.** Repeat the 2 × 2 design over three paired calibration draws. Use the same rotation, clipping settings, checkpoint and token stream. Add FOEM only after reproducing the original four cells. Report model-level interactions rather than pooling tasks as independent replications.

**Budget and decision.** Twelve builds. Taking [GPTAQ Table 2](https://arxiv.org/pdf/2504.02692v3#page=7) as a rough one-A100 scenario gives 3 × 2 × (0.2 + 0.3) = 3 A100-hours, excluding evaluation and assuming comparable time at each order. If the interaction changes sign across streams, report the four conditions instead of proposing an order rule.

## 9. Identify the first step where cache compaction matters

**Evidence.** [KIVI Algorithm 1](https://arxiv.org/pdf/2402.02750v2#page=12) and the [Llama path in the release](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L121-L187) differ in whether attention sees entries before or after compaction. [Numerical test 14](../research_notes/check_ptq_math.py) gives attention weights 0.040910 and 0.047519 in a constructed head. [AnTKV Table 1](../research_notes/discovery/AnTKV.md) illustrates why the protected tokens and their actual storage matter.

**Test.** Force the same token IDs for both cache paths at R−1, R, R+1 and 2R. Cross key and value compaction independently. Log current attention probabilities, persisted cache state, next-step logits, resident bytes and peak temporary buffers. Then run free decoding with a retrieval target inserted just inside or outside the window.

**Budget and decision.** Four paths × four lengths × eight fixed prompts is 128 head traces. Use R=32 first. If the current-step logit difference disappears after forcing the next token and persisted states agree, classify this as a boundary effect. If the cache states diverge, investigate layout or eviction before interpreting generation quality.

## 10. Price additional reasoning tokens

**Completed calculation.** The [scenario explorer](reasoning/explorer.html) and [worked derivation](../textbook/ch23-cost-per-correct-answer.md) separate time per prompt from cost per correct answer. Inspect [task thresholds](reasoning/task_thresholds.csv) and [pooled results](reasoning/panel_thresholds.csv) before choosing a target rate. The numbers describe reasoning spans under assumed speeds.

**Evidence.** In the [96 matched task cells](../research_notes/discovery/reasoning-cost.md), 10 of the 20 with absolute accuracy within one point of BF16 require over 10% more reasoning tokens. On MBPP the example length ratio is 5,114 / 3,330 = 1.536. That is the throughput multiplier needed just to tie reasoning-span time under a constant token rate. [DLLMQuant Table 4](../research_notes/reviews/DLLMQuant.md) independently illustrates why speedups should be recomputed from the underlying rates.

**Test.** Use one reasoning model at BF16 and two quantized precisions, 100 fixed prompts per task on two tasks and two output caps. Keep decoding and server configuration fixed. Measure end-to-end seconds summed over all prompts divided by the number correct. Also report the joint-correct length ratio, failures, truncation, prefill and decode rates at matched concurrency.

**Budget and decision.** This is 1,200 requests. Reuse saved generations for the first length analysis. Treat cap hits as censored and show their frequency. A higher rate with unchanged or worse seconds per correct answer weakens a deployment claim. If token inflation disappears on jointly correct answers, failure behavior deserves separate treatment.

## 11. Balance rare routes without losing common ones

**Evidence.** [MoEQuant §3](https://arxiv.org/pdf/2505.03804v1#page=4) balances calibration exposure and uses token–expert affinity. [EAQuant pp.3–4](https://arxiv.org/pdf/2506.13329v3#page=3) uses expert-aware data handling. [AlphaQ pp.3–4](https://arxiv.org/pdf/2606.04980v1#page=3) provides a weight-based allocation alternative. These methods change more than sampling.

**Test.** Freeze routing on the original checkpoint and replay the saved inputs. Compare uniform sampling, equal expert exposure and capped inverse-frequency weights using the same solver and total token budget. Then release the routes and measure top-k agreement, task loss and per-expert conditional loss on generic and specialist traffic. Keep the allocation fixed initially. Introduce a weight-only allocation in a separate comparison.

**Budget and decision.** Start with two MoE blocks, three exposure policies and three samples each, 18 block fits. Report both a traffic-weighted mean and the worst expert decile, together with counts in that decile. If rare experts improve only under forced routes and runtime routing changes erase the gain, work on router stability before adding more calibration examples.

## 12. Separate candidate scoring from FP4 replay

**Evidence.** [H-Scale Eq. 6 and Table 6](https://arxiv.org/pdf/2608.28113v1#page=4) search representable local scales using curvature. [Schur Replay Appendix B](../research_notes/discovery/Schur-Replay.md) varies scoring and replay in a factorial comparison. [FOCUS Table 6](https://arxiv.org/pdf/2608.01847v1#page=7) gives a memory-intensive alternative. A difference in the candidate set could masquerade as an objective gain.

**Test.** Fix candidate E4M3 scales, the FP32 global scale and group size 16. Compare Euclidean and conditional scores, each with frozen versus replayed within-group errors. Evaluate on held-out activations shared across methods. Repeat with a matched elapsed-time budget, allowing the cheaper method to test more candidates. Report task-macro and item-micro scores separately.

**Budget and decision.** Four arms × three layer types × three draws gives 36 fits per budget. Track candidate counts and time in the inner loop. If the scoring change captures the quality gain and replay adds negligible value under both budgets, simplify the implementation. If rankings reverse only with item weighting, the difference depends on the intended task mixture.

## How to turn a pilot into a comparison

Record the checkpoint revision, tokenizer, calibration and test IDs, masks, seeds, code commit, actual command and resolved flags. Save byte totals, device model, peak memory, clock boundaries and any missing costs. Predeclare one primary endpoint and an equivalence margin appropriate to the use case. Stop or revise the hypothesis when a negative control fails. Check concurrent work before making a novelty claim.

[Compute guide](../research_notes/compute_guide.md) · [Byte accounting](storage/README.md) · [Three review-led experiments](../research_notes/reviews/opportunities.md) · [Implementation audit](../research_notes/paper_code_discrepancies.md) · [Literature index](../../paper-index.html)
