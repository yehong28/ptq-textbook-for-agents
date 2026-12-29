# 2 · What can an experienced reviewer predict?

A researcher disables one expert in a mixture of experts and watches accuracy collapse. Should that expert get more bits than the others? A reviewer immediately sees a reason to hesitate.

**The experiment measures the cost of losing an expert. The engineer needs the benefit of upgrading it.** Those interventions can produce different rankings. The reviewer has given us a prediction we can carry into pruning, cache compression and even the choice of a training objective.

The ten numbered exchanges come from the ICLR 2027 quantization catalog. Seven papers were rejected and three accepted. Additional cases below come from the expanding paper-by-paper study. The quotations reproduce the text posted under each reviewer account. The [human-led estimates](reviewer-evidence.md) address how much of the reasoning a person may have supplied. Some reviewers made a forecast. Others asked a question, in which case I spell out the prediction that would separate two possible answers. The evidence links distinguish the manuscript from results added during discussion.

## What changes when we act on an importance score?

### 1. An indispensable component can be easy to compress

> An expert may be robust to low-bit quantization yet highly sensitive to being masked.

[Reviewer oRAr, Owen-MoE](https://openreview.net/forum?id=Hyo9CqELcu&noteId=psqTquf8qO) · [Rejected](https://openreview.net/forum?id=Hyo9CqELcu&noteId=ekNL3FmmOZ) · [Human-led estimate 80% · substantive](readings/b/Hyo9CqELcu.md#reviewer-evidence)

Imagine two experts. One supplies the entire answer on a class of prompts, but its weights already lie almost exactly on the two-bit grid. The other supplies a small correction whose sign disappears at two bits. Dropping the first would be catastrophic. Upgrading the second could be the better use of memory.

The [authors measured individual upgrades](https://openreview.net/forum?id=Hyo9CqELcu&noteId=0T1HBN2Xrr). Among 32 sampled high-scoring Qwen3 experts, 13 reduced layer reconstruction error by at most 1% when upgraded from two to four bits. The median within-layer rank correlation between availability score and upgrade benefit was 0.29 across eight sampled layers. The [reviewer remained skeptical](https://openreview.net/forum?id=Hyo9CqELcu&noteId=plA2ntB0Oa) about interpreting the score as sensitivity.

The score could still make useful decisions. In [96 selected cases](https://openreview.net/forum?id=Hyo9CqELcu&noteId=tUbRIDnwta) where two rules disagreed over a frequently coactivated pair, the Owen choice gave lower all-token reconstruction error in 75. These selected disagreements say little about arbitrary pairs.

**Match the intervention.** Ask which two states the score compares. A removal score might work well when compression effectively silences a component. When it preserves the component, evaluate the swaps that would actually change the deployed model.

### A system that ignores bad advice can look more robust than it is

> I like the idea that preserving per-call model fidelity does not necessarily preserve the marginal utility of inter-agent communication.

[Reviewer gktL, Quantize the Team](https://openreview.net/forum?id=RNiZTqGvp7&noteId=SYbOs20m25) · [Rejected](https://openreview.net/forum?id=RNiZTqGvp7&noteId=z17sYoY8kh) · [Human-led estimate 60% · substantive](readings/batch-004/RNiZTqGvp7.md#reviewer-evidence)

Give a solver advice from the wrong problem. It loses 2.7 points at full precision but just 1.7 after quantization. It is tempting to say it learned to ignore distractions. Now give it advice from the right problem. Its gain fell from 7.6 to 3.0. The difference in response to helpful and mismatched advice shrank from **10.3 to 4.7**. Reduced sensitivity to both explains the apparent robustness.

The [authors’ diagnostic](readings/batch-004/RNiZTqGvp7.md) reuses identical messages across readers, matches role and length, and measures changes from each reader’s own no-message score. The companion experiment changes the author of a message and freezes the reader. A test writer’s standalone contribution changes by only .4 point, yet what it adds beside two other agents falls from 4.7 to 1.7. Individual quality and complementarity come apart.

**Try the three inputs together.** Give a retrieval model the right document, an equally plausible wrong document and no document. Apply the same test to a hint, a tool result or a cached passage. If resistance to distraction goes up while benefit from good evidence goes down, measure discrimination before claiming robustness. These are proposed extensions. The [chair](https://openreview.net/forum?id=RNiZTqGvp7&noteId=r8l8o3oG8u) highlighted the narrow evidence for the full six-agent deployment.

### 2. A factor can predict damage and still change almost no decisions

> My guess is most of the gain comes from plain error-based mixed-precision channel protection

[Reviewer Zs9z, DAMP](https://openreview.net/forum?id=uo5OpAXPn0&noteId=wN9Gakllti) · [Rejected](https://openreview.net/forum?id=uo5OpAXPn0&noteId=jZ8JecgP5k) · [Human-led estimate 80% · substantive](readings/d/uo5OpAXPn0.md#reviewer-evidence)

In a recurrent model, an error that survives many updates can influence many future outputs. DAMP uses that persistence to help decide which channels stay in high precision. The reviewer noticed a constraint. Each head already had a fixed quota of protected channels. Multiplying every score within a head by the same positive retention factor preserves their order.

The [reviewer’s account of the new results](https://openreview.net/forum?id=uo5OpAXPn0&noteId=Ps9SLS7QbF) reports that on Qwen3.6 AIME, switching from random protection to error ranking added 15.5 points. Decay weighting then added 1.7. The authors’ reply is missing from this archive, so the follow-up is the source for these numbers. The reviewer remained positive and questioned how uncertainty was estimated over just 30 problems. The [chair](https://openreview.net/forum?id=uo5OpAXPn0&noteId=0KSwRQaMI9) considered the incremental benefit modest.

**Check the ranking.** Before debating whether an importance factor is accurate, count how many allocations it can change. Shared decay can matter if heads compete for the same slots. It can also alter within-head rankings if it weights different time steps differently and channels make errors at different times. The invariance holds only for a common multiplier applied to the finished scores.

**What the formula really does.** In [DAMP, Eq. 15 and Appendix D](readings/d/uo5OpAXPn0.md), the authors do the multiplication **before** averaging. In a GDN head, each row sees the same retention weight *w* at a given time. For local error energies *e*, the weighted mean equals `mean(w) × mean(e) + covariance(w, e)`. The covariance is the only part that can reverse the order here. A row with errors (4, 0) beats a row with errors (0, 3) on raw mean. With shared time weights (1.1, 2) it loses, 2.2 to 3.0. Shuffle the time weights within a head to test whether matching the right errors to the right times matters. A different architecture in the same paper, KDA, also varies decay across rows.

The diagnostic is valuable even before choosing a remedy. On Qwen3.6 the authors' scaled and reordered INT8 state stays within 0.13 point of FP32 on RULER out to 128K tokens, yet loses over 20 points on both AIME and LiveCodeBench. Prefill requantizes the state between chunks. Generation rewrites it every step. Test long inputs and long outputs independently. Setting the two lengths equal need not make the numerical exposure comparable.

### 3. The optimizer can find exactly the combinations where a prediction fails

> An optimizer exploiting an additive model will pick moves whose effects overlap

[Reviewer wMgF, Contextual Utility](https://openreview.net/forum?id=W7ENwItdpD&noteId=CMlxWDDHA1) · [Rejected](https://openreview.net/forum?id=W7ENwItdpD&noteId=WiAoyfezs5) · [Human-led estimate 80% · substantive](readings/c/W7ENwItdpD.md#reviewer-evidence)

Suppose a model has 0.10 units of divergence left to remove. Three edits each save 0.06 in isolation. A sum promises 0.18. An optimizer searching for the largest promised saving favors combinations like this. We can predict large errors on selected sets even if the individual measurements are exact.

In the [authors’ three-bit Llama-3.2-3B experiment](https://openreview.net/forum?id=W7ENwItdpD&noteId=ba2BlwsK09), the predicted change in divergence over ARC answer options missed by 1.268 for 134 selected edits. The mean absolute miss across 32 random sets of the same size was 0.0735. Fitting a saturating curve to separate random sets removed 83–92% of the selected error on 3B and 87–98% on the activation-ordered 1B model. A strictly increasing recalibration can still leave the chosen set unchanged. The [reviewer accepted the explanation](https://openreview.net/forum?id=W7ENwItdpD&noteId=DCgcYcwsFc) and kept their score. The [authors agreed](https://openreview.net/forum?id=W7ENwItdpD&noteId=GgyUf3uT7N) that downstream gains did not replicate consistently. [The full exchange](readings/c/W7ENwItdpD.md) also separates the 1B rerun from an older setup whose original weights could no longer be reconstructed.

**Evaluate after selection.** Test a predictor on the outputs of the search that will use it. Then ask whether a more accurate prediction could change the chosen set. A strictly increasing transformation of a total score preserves its ranking. It can help decide whether to accept a proposal under a threshold, even when it cannot select a better winner.

## What else moved when the budget stayed fixed?

### 4. Random help can recover a surprising share of the loss

> A random-correction baseline with the same token-replacement rate would better isolate the effect of the directional rule.

[Reviewer BM7w, Beyond Full Imitation](https://openreview.net/forum?id=L9KtDDbUfr&noteId=2ebsYbveim) · [Rejected](https://openreview.net/forum?id=L9KtDDbUfr&noteId=LSwelSkkUD) · [Human-led estimate 70% · substantive](readings/b/L9KtDDbUfr.md#reviewer-evidence)

A quantized model sometimes shifts a token’s probability back toward the base model, undoing a shift introduced by fine-tuning. DQ-OPD uses this direction to decide where to intervene. An alternative explanation for its decoding demonstration is that occasional help from a stronger model is valuable almost anywhere.

The [authors’ decoding experiment](https://openreview.net/forum?id=L9KtDDbUfr&noteId=4XFWYs4ZIR) used Qwen3-8B with four-bit weights and activations on 30 HMMT problems, sampled four times each.

| Decoding policy | Teacher replacement rate | Accuracy |
|---|---:|---:|
| Quantized alone | 0% | 43.33% |
| Random help | 4.41% | 47.50% |
| Directional help | 4.76% | 53.33% |
| Full-precision teacher alone | — | 52.50% |

Random help recovered roughly 45% of the accuracy gap to the teacher. Directional help produced seven more correct samples than random help, and one more than the teacher. Repeated samples share problems and replacement rates differ slightly. There is little evidence here of superiority over the teacher.

**Separate the competing explanations.** A better selector may be finding uncertain steps, early steps or large disagreements. Branch from the same prefix and compare interventions matched on those properties. If the advantage disappears, an uncertainty estimate might suffice. Also distinguish the fraction of tokens replaced from the fraction on which a teacher must run to make the decision.

### Give the incumbent the same training on its own inputs

> How much of the +3.27 pt survives against the same CE + distillation head on the native final [CLS] embedding

[Reviewer GzY7, early readout in quantized CLIP](https://openreview.net/forum?id=SvI6SwedKB&noteId=Qg3oP295FB) · [Rejected](https://openreview.net/forum?id=SvI6SwedKB&noteId=CYXHIiM2sc) · [Human-led estimate 80% · substantive](readings/batch-004/SvI6SwedKB.md#reviewer-evidence)

A reader of the original ablation might conclude the authors had already tried this. They had trained a classifier on the final layer with four times more images. But the new classifier averaged image patches. CLIP's native classifier uses a distinct summary token, CLS. The reviewer predicted that giving the native representation the same opportunity to learn could change the ordering.

The [authors reran the comparison](https://openreview.net/forum?id=SvI6SwedKB&noteId=7NXRHji0Cu) with a larger training set. Here is the resulting accuracy on ViT-B/32 with dynamic INT8.

| Final classifier | Always use the final layer | Allow early exits | Gain from early exits |
|---|---:|---:|---:|
| Native | 57.38% | 60.86% | +3.48 points |
| Trained on CLS | 62.32% | 63.13% | +.81 point |

**The baseline improved enough to overtake the original proposal.** Adding the new method on top still helps, and removes 7.9% of transformer block operations. [Another reviewer](https://openreview.net/forum?id=SvI6SwedKB&noteId=QbMTGex0pB) asked which explanation now carried more weight. [The authors agreed](https://openreview.net/forum?id=SvI6SwedKB&noteId=vrspdU6GKm) that adapting the readout explained more of the accuracy. The [chair](https://openreview.net/forum?id=SvI6SwedKB&noteId=EtERV6JNTQ) pointed out that the new timing evidence used a different configuration.

**Before trying it elsewhere**, identify what each system naturally reads, what it learns from, and how much supervision it receives. Keep the first specific to the system and equalize the others. Give the incumbent this treatment both alone and in combination with the proposed intervention. If it wins alone, it may be the first thing worth deploying. [Original ablation, precision corrections and later controls](readings/batch-004/SvI6SwedKB.md)

### 5. A memory system can store more and read less

> Neither quantization error nor window coverage explains this ordering.

[Reviewer pqJY, QEvict](https://openreview.net/forum?id=igRGXSgcwT&noteId=9N9f8UQzBc) · [Rejected](https://openreview.net/forum?id=igRGXSgcwT&noteId=F9Jcf9rnlZ) · [Human-led estimate 70% · substantive](readings/c/igRGXSgcwT.md#reviewer-evidence)

The [reviewer originally asked](https://openreview.net/forum?id=igRGXSgcwT&noteId=zGQbtSlwOI) whether higher precision could compensate for keeping fewer windows of past tokens. The [authors’ sweep](https://openreview.net/forum?id=igRGXSgcwT&noteId=Y8oWu4Zel8) on Llama-3.1-8B-Instruct at a 5% cache budget produced a puzzle. The INT8 hybrid did worse than keeping a smaller history entirely in FP16. The quotation above comes from the follow-up, where the reviewer raised their score but questioned this ordering.

The [authors then counted token-level reads](https://openreview.net/forum?id=igRGXSgcwT&noteId=QwbLjfgJkC). The hybrid reads only a quarter of the windows in its quantized tier at token resolution. The ratios below use the FP16-only history at the same budget as the reference.

| Historical storage | Windows retained | Token-level reads | LongBench mean |
|---|---:|---:|---:|
| FP16 only | 1.00× | 1.00× | 38.79 |
| Hybrid with INT8 | 1.40× | 0.57× | 23.65 |
| Hybrid with INT4 | 2.11× | 0.75× | 39.52 |
| Hybrid with INT2 | 2.96× | 0.97× | 42.00 |

**Count reads as well as bytes.** Separate what is stored, what is read and what influences the answer. The new column makes the INT8 deficit plausible. It cannot establish its cause because coverage and precision moved too. A decisive prediction is that increasing the read fraction on the same INT8 cache should recover quality. For a decoder that reads every retained token, this particular explanation disappears.

### 6. A memory saving can decide whether training gets past step two

> no provided case shows that MOSES enables training which a reasonably configured baseline Muon cannot do

[Reviewer Mb2u, MOSES](https://openreview.net/forum?id=PAquDumY4i&noteId=nEpY7LERm4) · [Rejected](https://openreview.net/forum?id=PAquDumY4i&noteId=G0c1IQQW1x) · [Human-led estimate 70% · substantive](readings/b/PAquDumY4i.md#reviewer-evidence)

MOSES compresses optimizer state during training. The [initial reply](https://openreview.net/forum?id=PAquDumY4i&noteId=tFoNcGNjXr) reported peak memory with activation checkpointing enabled. The reviewer wanted a situation where a baseline really could not fit and pointed out that a smaller microbatch with gradient accumulation might solve the same problem.

The [authors disabled checkpointing](https://openreview.net/forum?id=PAquDumY4i&noteId=elxOJSbc1i) on a 13B model with eight sequences per microbatch on each rank. MOSES reached steady training at 58.39 GiB allocated per GPU. Muon and Adam ran out of memory on the second step. The [reviewer acknowledged the edge case](https://openreview.net/forum?id=PAquDumY4i&noteId=aCVhFvTXGn) and noted that the cause of the transient peak was unclear. The reported process memory at failure and peak allocated memory during a successful run measure different things.

**Find the limiting allocation.** Identify which claim a single example can settle. The result establishes feasibility for one fixed configuration. A more flexible baseline might fit by trading time for space. For PTQ, the same distinction applies when a calibration job fits only after a change to the solver. Measure the largest temporary allocation, then compare time to the same quality after both methods are allowed to adapt.

## Which explanation should survive a change of setting?

### 7. Find the next model by tracing how an error reaches the output

> a similar structure with multiplicative scaling of the output predicted from a single token which should satisfy the criteria.

[Reviewer Heny, Rotation Is Token-Blind](https://openreview.net/forum?id=xtMGsGokzG&noteId=MzqBBjnjAG) · [Accepted](https://openreview.net/forum?id=xtMGsGokzG&noteId=2baDpaLlem) · [Human-led estimate 70% · substantive](readings/d/xtMGsGokzG.md#reviewer-evidence)

The reviewer nominated MoGe-2 before seeing the extra results. In MapAnything a single token helps set the global scale of a depth map. A small bias in that token can distort every pixel. MoGe-2 updates the token in every encoder block and uses a nonlinear scale head, yet preserves the same route from one representation to many outputs.

On [462 MoGe-2 images](https://openreview.net/forum?id=xtMGsGokzG&noteId=UuVQN7rLfS), adding a correction for that token to the four-bit baseline lowered mean absolute log-scale drift from 0.137 to 0.076 across three calibration seeds. The [reviewer accepted this transfer](https://openreview.net/forum?id=xtMGsGokzG&noteId=xAzHtJpy3j) and asked whether an existing smoothing method already solved the problem. In the [combination experiment](https://openreview.net/forum?id=xtMGsGokzG&noteId=rU6Ajbbv5Y), adding the correction to QuantVGGT lowered scale relative error from 0.14945 to 0.13766. The [authors’ two negative cases](https://openreview.net/forum?id=xtMGsGokzG&noteId=uTjVQSDmEY), VGGT and DA3, provide an even better control when read alongside Table 5. On **the same ETH3D pose measure** the correction gives +3.2 points on MapAnything, −0.02 on VGGT and +0.04 on DA3. Only MapAnything had extra gradient refinement. The [reviewer-requested ablation](https://openreview.net/forum?id=xtMGsGokzG&noteId=iTYL2VoKQ6) shows that the correction still helps without refinement in a separate indoor-to-outdoor test, by 1.04 points versus 2.46 with refinement.

The [manuscript’s held-out test](readings/d/xtMGsGokzG.md) explains why a cheaper screen could miss the problem. Fitting the correction on different scenes reduced mean squared error on that one token by 34.2%. Across the block the reduction was 0.010%. Even the final evaluation can erase the error if it first aligns the reconstruction to the right scale.

**Predict transfer.** Draw the path from a small error to the final prediction. Choose a second architecture that preserves that path while changing an incidental feature. Also choose a case where the path is absent. A token called special is a poor basis for transfer if it does not control the quantity being measured.

### 8. A general response to noise can look specific to quantization

> whether counteraction reflects a general ability to suppress input perturbations or depends on the specific structure of quantization-induced errors.

[Reviewer b3Yh, Why does Post-Training Quantization Work?](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=PrzB1iGm3b) · [Accepted](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=c4G4JwFuCK) · [Human-led estimate 70% · substantive](readings/a/8qOKRk4Hvt.md#reviewer-evidence)

If a trained residual block counters only the characteristic distortions of rounding, rotating the error into a random direction of equal length should weaken the effect. The [authors injected both directions](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=BNDPkdySPJ) into an unquantized block of OLMo3-7B. They measured the reduction in error norm compared with the norm expected if the incoming error and the block’s response were perpendicular.

At block 16 on 16 C4 texts, the reduction was 13.67% along the actual quantization error and 16.51% along a random direction of equal length. The reduction in the randomly initialized block was near zero in both cases. At ten times the perturbation size the trained block’s figures fell to 5.83% and 6.70%. The trained block suppressed both kinds of error. The [reviewer maintained a positive assessment](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=ORErLJHyx3).

A [second reviewer](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=pXVEwx6tK9) noticed that two three-bit formats had nearly equal cancellation ratios but very different losses. In the [authors’ reply](https://openreview.net/forum?id=8qOKRk4Hvt&noteId=Jrh23HHub2), block 16 canceled 10.83% with a scale per group of 128 and 10.73% with a scale per channel, yet the remaining error norms were 77.77 and 126.77.

**Track what remains.** Test specificity by preserving size and changing direction. For prediction, retain both the incoming magnitude and the fraction canceled. Partial cancellation relative to perpendicular addition can still leave a larger error than the one entering the block.

### 9. The direction of a reversal is easier to predict than its location

> the experiments are not in the regime the theorems describe, and the claimed agreement is only qualitative.

[Reviewer t9vt, Understanding the Weight Averaging Mechanism](https://openreview.net/forum?id=GYZUysAiKG&noteId=UbrFNVmOWD) · [Accepted](https://openreview.net/forum?id=GYZUysAiKG&noteId=h5bJiP20OR) · [Human-led estimate 70% · substantive](readings/b/GYZUysAiKG.md#reviewer-evidence)

Averaging training checkpoints smooths noise but leaves the model behind its latest updates. Favoring the newest checkpoints can help when quantization is mild and hurt when quantization is coarse. The reviewer asked a sharper question. Could the paper’s theory locate the bit width at which that preference flips?

The [authors repeated GPTQ across four seeds](https://openreview.net/forum?id=GYZUysAiKG&noteId=98MPF4wqWo) with the training checkpoints and evaluation data fixed. On held-out RefinedWeb, changing the averaging parameter from zero to 0.008 reduced mean negative log likelihood by 0.00291 at four bits and increased it by 0.05517 at two bits. Each of the four seeds agreed on both signs. These were repeated quantization runs on the same training trajectory.

**Held out from what?** In a [later clarification](https://openreview.net/forum?id=GYZUysAiKG&noteId=hw6BbLdSo0), the authors say the same RefinedWeb data served for choosing the averaging parameter and reporting perplexity. The six subsequent zero-shot tasks did not enter that choice. Repeating quantization on the validation set checks seed variation. It cannot tell us how much the selected setting benefited from searching that set.

A [different reply](https://openreview.net/forum?id=GYZUysAiKG&noteId=EwYvUPNTZh) gives an economical way to test transfer. The authors used ten public Olmo 3 7B checkpoints from steps 26,000 to 35,000 to replay the averaging experiment. At 0.008, the GPTQ loss differences were −0.00449 and +0.04125 at four and two bits. The signs transfer across model families. The experiment does not separate the effects of scale, training stage and architecture.

The authors did not estimate the theoretical threshold for practical groupwise GPTQ from their global-scale model. Their [additional measurements](https://openreview.net/forum?id=GYZUysAiKG&noteId=u0TPvz7QIJ) support a trend in the group scales. Even in that sweep, perplexity sometimes moved in the opposite direction over adjacent settings. [Manuscript and all review threads](readings/b/GYZUysAiKG.md)

**Locate the reversal.** Ask what the theory can set before running the experiment. Predicting the direction can narrow a sweep. Claiming to replace the sweep needs a numerical prediction on a held-out model. For example, predict which averaging rule will win at three bits on a new model before measuring it.

### 10. A fragile behavior can disappear without any selective mechanism

> I would expect very similar analysis to hold for general PTQ-induced degradation.

[Reviewer sjGk, How Much do Language Models Regurgitate under Post-Training Quantization?](https://openreview.net/forum?id=TDcosiMqmF&noteId=5owcFDhT2a) · [Rejected](https://openreview.net/forum?id=TDcosiMqmF&noteId=gVpfjuVAaW) · [Human-led estimate 70% · substantive](readings/c/TDcosiMqmF.md#reviewer-evidence)

Counting exact continuations can make a small general decline look like a dramatic loss of memorization. As a toy calculation, suppose every next token matches a target with conditional probability 0.99 as long as the prefix is still correct. The probability of an exact 100-token match is about 37%. At 0.98 per token it falls to about 13%. That drop requires no special change in memory.

The reviewer proposed learning two bit allocations under the same budget, one to protect memorized passages and one to protect ordinary language modeling. The [chair reported no author response](https://openreview.net/forum?id=TDcosiMqmF&noteId=h9aZIbVaTi) on the selection concerns. All full-precision Pythia models in the experiment already reproduced every chosen passage. That measures survival on a selected set. The prediction of general degradation remains open.

**Look for specialization.** Match passages for length and initial predictability. Evaluate each allocation on both held-out groups. A particularly revealing result would be a crossover, with each allocation winning on its own group. Identical allocations are inconclusive when the budget is so tight that both objectives have only one reasonable choice.

### 11. When a reviewer sees the opposite result, identify the regime both sides left implicit

> In my own experiments, QK quantization has a comparatively small effect.

[Reviewer KvUW, FreeAttn](https://openreview.net/forum?id=20mdu1pwMq&noteId=t6tQSkX8MK) · [Human-led estimate 70% · substantive](readings/batch-008/20mdu1pwMq.md#reviewer-evidence)

This is an unusually useful disagreement. The reviewer tells us what to hold equal. The [paper's original decomposition](https://openreview.net/pdf?id=20mdu1pwMq#page=16) compares **four-bit QK with eight-bit PV**. On six captured inputs, improving the format for the weighted value sum nearly halves its isolated error but barely moves the whole result. Is the earlier score calculation intrinsically more sensitive, or did the experiment assign it fewer bits?

The [matched-width reply](https://openreview.net/forum?id=20mdu1pwMq&noteId=GDIif0qucP) varies a second factor. With Gaussian inputs at four bits, isolated QK error is about 3.3–3.4% against 13.8–15.0% for PV. On an uncorrected Qwen layer at four bits the order reverses, 25.9% against 8.3%. On that layer with eight-bit E3 the QK-to-PV error ratio falls from about 8.3 to 1.5 after the respective corrections. These are isolated errors under specified controls. The ratio does not allocate shares of total error. We do not know what inputs KvUW used.

**A cheap way to exploit disagreement.** Ask the reviewer’s observation to predict an ordering on the *same* layer before and after centering, then after adding a controlled shared offset back to the keys. An offset common to every key shifts each query's scores by a constant, preserving exact probabilities. A shared quantization scale can still change dramatically. Freeze values and precision, sweep the offset, and predict the crossover from the fraction of energy in the shared mean. If removing the offset fails to move the ordering, test outlier channels separately. This isolates a cause that changing from Gaussian inputs to a real model could only suggest.

## How to test a proposed early warning

> Also, the paper does not consider or compare methods exploiting the gradient or the internal activations of the model to detect training divergences.

[Reviewer 9xNk, To FP8 and Back Again](https://openreview.net/forum?id=pNgyXuGcx4&noteId=CMKzi4OQha) · [Rejected](https://openreview.net/forum?id=pNgyXuGcx4&noteId=42HVqLEFRm) · [Human-led estimate 60% · substantive](readings/d/pNgyXuGcx4.md#reviewer-evidence)

An alarm that rises when training fails can still be useless. How much time did it buy? How many healthy runs would it have interrupted? Could a cheaper observation have done as well? These questions matter even when the reviewer likes the signal. Here the reviewer credited an early warning on a 7B run whose loss had **yet to diverge when observation ended**. The [authors' precision switch](https://openreview.net/forum?id=pNgyXuGcx4&noteId=CQ5xIap0AO) brought the indicator down. It did not tell us how that same run would have evolved without a switch.

**A control we can build from the formula.** The [paper's diagnostic](readings/d/pNgyXuGcx4.md) perturbs each last-token logit independently by up to ε times one plus its absolute value. For ordinary one-hot cross-entropy, the worst corner lowers the target and raises all competitors. Take two identical logits and ε = 0.0005. Changing both logits from zero to 100 leaves the probability of each class at one half. The worst allowed gap grows from 0.001 to 0.101. The alarm can rise with unchanged predictions. Absolute scale may itself be useful for numerical stability. Test that possibility by comparing the alarm with a centered version and the raw logit offset. The [worked check](../checks/research.py) needs no training.

**Evaluate the decision.** Fit thresholds on complete past runs. Test on held-out runs, counting alarms early enough to act, needless precision switches and missed failures. Report runs that end before the prediction window closes separately. To measure the value of acting on an alarm, branch the same checkpoint and compare interventions at equal eventual quality.

## Could your selection rule have guaranteed your discovery?

> Since the dominant direction is extracted from an uncentered second-moment matrix, it may largely reflect the activation mean at sites satisfying the CV gate.

[Reviewer D2Cy, PSG](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=N6kydbUJ81) · [Human-led estimate 70% · substantive](readings/batch-012/ZCJ8N4y9BC.md#reviewer-evidence)

A new direction looks stable across images. The method identifies it by an eigendecomposition and activates the correction only where the projected signal has a low coefficient of variation. What would a much cheaper method have found on those same sites?

The [authors' answer](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=levLOTjVfT) turns the reviewer's intuition into a bound. Let μ be the activation mean, v the leading unit eigenvector of the uncentered second moment and c the projection onto v. Evaluating the matrix on the direction of μ gives at least ‖μ‖², so its largest eigenvalue is at least that much. The same eigenvalue equals the mean square of c. For a nonzero projected mean this is (vᵀμ)² times one plus the squared coefficient of variation. A gate at 0.1 therefore forces the absolute cosine with μ to be at least 1/√1.01, about 0.995, ignoring a numerical stabilizer. The reported cosines are 0.9995 to 0.9999.

[Another reviewer, 2JMm, read this answer and held their rating](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=wduM2w4oC4). This is useful evidence for one exchange of ideas. It would be double counting to describe two reviewers independently discovering the same objection.

**What remains open.** The authors still report gains of 0.050 to 0.663 dB over subtracting the mean. That comparison changes both direction and *how far to move*. Substitute the normalized mean for the eigenvector while keeping the projected range adjustment, shift compensation, gate decisions and refinement fixed. Report the change on the few sites where directions differ most. Then let each variant make its own gating decisions. If the tie survives, the stable-direction finding can still stand and the eigensolve can go. [Full reading](readings/batch-012/ZCJ8N4y9BC.md).

## Does the scoring signal have a second route into the answer?

> The alignment representation both conditions the gate and enters the final classification representations directly through Eq. 12.

[Reviewer WrmL, SAFE-Align](https://openreview.net/forum?id=CnG68VRdPZ&noteId=HsXiznlWHY) · [Rejected](https://openreview.net/forum?id=CnG68VRdPZ&noteId=OgqdZIXxJS) · [Human-led estimate 80% · substantive](readings/batch-032/CnG68VRdPZ.md#reviewer-evidence)

Suppose you claim the model uses a similarity score to choose which evidence matters. A reviewer [credits the original comparison](https://openreview.net/forum?id=CnG68VRdPZ&noteId=3dhUefNeLj) against an unconditioned gate. WrmL follows the variable through [the classifier](https://openreview.net/pdf?id=CnG68VRdPZ#page=5). The model can also feed the score straight into its prediction. Turning the entire feature off needlessly bundles two interventions together.

The [response](https://openreview.net/forum?id=CnG68VRdPZ&noteId=et8PJjWl0l) crosses the two pathways with three matched seeds. Without conditional routing, giving the classifier the score directly changes mean average precision from 88.69 to 87.93. With routing, the same addition takes it from 89.01 to 89.63. The marginal effect changes sign. The difference of these differences is 1.38 points. A claim of reliable interaction still needs paired variability.

The [full reading](readings/batch-032/CnG68VRdPZ.md) also checks an inconsistency the reviewer spotted, then applies a related check to the authors' new table. This is the habit to take away. Draw every path from a statistic to the outcome, then ask which ones each ablation disables. For a saliency estimate used both to pick high-precision channels and to weight reconstruction, switch those two uses independently. Keep the actual number of protected channels fixed.

## Which version of the system earned each number?

> the method as run seems to send more data in total than EF21-Muon, and with the proposed broadcast change only somewhat less.

[Reviewer kkxr, AdaSC-Muon, follow-up](https://openreview.net/forum?id=D0VShthCdd&noteId=jDYzHrmrEM) · [Rejected](https://openreview.net/forum?id=D0VShthCdd&noteId=Cc9v78BNwB) · [Human-led estimate 80% · substantive](readings/batch-032/D0VShthCdd.md#reviewer-evidence)

The reviewer raises their score after seeing matched tuning and better profiling. They also notice that the paper charges workers for the data they upload while the server distributes the shared representation for free. [The authors](https://openreview.net/forum?id=D0VShthCdd&noteId=RbapzLp2Ti) explain how to send only the small update in that representation. Their response tabulates the baseline and this proposed change. **Fill in the missing row for the implementation that actually ran.**

| Per worker and step, hidden matrices | Upload MiB | Return traffic MiB | Total MiB |
|---|---:|---:|---:|
| Baseline | 36.4 | 324.0 | 360.4 |
| Training protocol used for the speed result | 24.7 | 469.8 | 494.4 |
| Proposed smaller broadcast | 24.7 | 276.9 | 301.6 |

The [reconstruction](readings/batch-032/D0VShthCdd.md) counts the dense update or its smaller replacement plus both bases once every three steps. Totals use unrounded quantities. As run, the protocol increases this measure of traffic by 37.2%. The proposed modification would reduce it by 16.3%. Neither payload calculation measures link occupancy. The faster training run is real evidence about one node. A revised broadcast needs its own timing.

For a low-bit model, repeat this check whenever a new kernel or representation appears in a reply. Write the exact configuration next to the memory, speed and accuracy measurements. If the three descriptions differ, the experiment you need is the missing row.

## Imagine the finding under the simplest process that could produce it

> What do the noise shares of the learned codecs reveal beyond what any fine quantizer of a noisy signal would produce?

[Reviewer 1qbp, TokAudit](https://openreview.net/forum?id=Dfyko0EHBp&noteId=2f7T1HbVEx) · [Rejected](https://openreview.net/forum?id=Dfyko0EHBp&noteId=vjFr0sBiI4) · [Human-led estimate 80% · substantive](readings/batch-032/Dfyko0EHBp.md#reviewer-evidence)

If noise moves observations across many quantization bins, averaging the rounded values over noise realizations can already approximate the clean signal. Finer bins then mostly help reproduce the particular observation. The [paper](readings/batch-032/Dfyko0EHBp.md) has a telling control. All 42 capacity increases in an untrained scalar quantizer put more than half the reconstruction gain on the noise side.

**Separate a common effect from a learned difference.** The [authors](https://openreview.net/forum?id=Dfyko0EHBp&noteId=nKCdX9NVQ5) report that only one of 54 transitions in a deterministic uniform quantizer selected to match occupancy falls below the stochastic reference, compared with 51 of 54 learned transitions. This answers the argument that determinism alone explains the pattern. It leaves [the reviewer's other question](https://openreview.net/forum?id=Dfyko0EHBp&noteId=km4ByJzBpr) open. Would a researcher actually choose a different configuration?

Write three distinct predictions before collecting data. The untrained control should reproduce a signature of the measurement procedure. Two trained models matched on customary diagnostics should separate under the proposed measure. Selecting on that difference should change a held-out outcome. A project can succeed on the first two and fail on the third. Such a project can still explain why two diagnostics disagree.

## When the proxy improves on unseen data and the model gets worse

> Could the authors compare the reconstruction error and downstream performance with and without explicitly optimizing this term?

[Reviewer gTZR, CoBIT](https://openreview.net/forum?id=nEuM4oO9hI&noteId=bc2GaXnKqY) · [Rejected](https://openreview.net/forum?id=nEuM4oO9hI&noteId=Usyv0j4syr) · [Human-led estimate 70% · substantive](readings/batch-040/nEuM4oO9hI.md#reviewer-evidence)

The subtle word is **and**. The authors drop a weight–activation interaction because its calibration statistics transfer poorly. That observation leaves three questions. How large is the term? Does optimizing it improve reconstruction on new examples? Would a better reconstruction help the final model?

The [authors' experiment](https://openreview.net/forum?id=nEuM4oO9hI&noteId=pvlVVtdNFh) separates all three. The magnitude is under 5% in the reported ranges. With upstream errors included, optimizing it improves held-out reconstruction on Wiki2 (0.01439 → 0.01435) and C4 (0.01193 → 0.01161). Forward KL worsens from 0.545 to 0.584. Both perplexities rise. Individual task changes have mixed signs. With only local errors, even held-out reconstruction gets worse.

Overfitting to calibration data is an incomplete explanation of the first pattern. The direction of the proxy improvement generalizes to both evaluation corpora, but the decision to spend effort improving it still looks poor. Before enlarging a calibration set, ask whether the proxy orders candidate interventions correctly on the output you care about. Evaluate the *change caused by optimizing the term*. Its absolute share of total error cannot answer that.

The [same paper](readings/batch-040/nEuM4oO9hI.md) shows why attribution needs a separate experiment. Transplant a familiar codebook while keeping the transforms and assignments fixed. [At A4W2 on Qwen3-8B](https://openreview.net/forum?id=nEuM4oO9hI&noteId=G4RjA1r002), task means of 64.2% and 64.3% leave little evidence for a large independent accuracy contribution from the codebook, while forward KL still favors the new one. One may value that increment for a different use. Name the use before making the comparison.

## What machine would have to be running this experiment?

> Please confirm the token budgets, dataset versions and passes implied by App. F, and the number of independent runs behind each result.

[Reviewer EDPS, SCAPE](https://openreview.net/forum?id=FIS8CBDssc&noteId=8ZS6wCOijr) · [Rejected](https://openreview.net/forum?id=FIS8CBDssc&noteId=GxoXRM9NMO) · [Human-led estimate 80% · substantive](readings/batch-032/FIS8CBDssc.md#reviewer-evidence)

Before asking for a larger experiment, reconstruct the one already run. Multiply steps by sequences per step by tokens per sequence. The answer is 419 billion tokens for a corpus named SlimPajama-6B. The authors [confirm roughly 70 passes](https://openreview.net/forum?id=FIS8CBDssc&noteId=cHvubD3C21). On new data without reuse, 99% sparsity runs stably but loses quality at both tested scales. Data source and budget changed as well, leaving the cause open.

The reviewer also reconstructed the transport. A 1.8B-parameter model exchanging four-byte gradients and two-byte weights across 64 workers implies about 10.63 GB sent per worker under the proposed ring accounting. At 3.1 seconds, that is roughly 27 Gbit/s. The facility advertises a 400 Gbit/s interconnect. The [authors confirm TCP sockets at about 27 Gbit/s per GPU](https://openreview.net/forum?id=FIS8CBDssc&noteId=Hf49YP1O3R). This is an excellent setting for studying compression on slow links. It changes which deployments should expect the measured gain.

Combine the two checks. At the most aggressive setting, [dense training reaches the sparse endpoint in about half the steps](https://openreview.net/forum?id=FIS8CBDssc&noteId=u0Ymdm6emu). A twofold step speedup would only break even. The 32-GPU time estimate reverses, while larger worker counts still benefit. The [reading](readings/batch-032/FIS8CBDssc.md) keeps the original profiles separate from those using new machines and a changed implementation.

## Which question did the selector see?

> Can every method use q1 when it selects or quantizes the cache? Please report turn 1 separately from later turns on the retrieval tasks.

[Reviewer DPdR, Don’t Drop Tokens, Dim Them](https://openreview.net/forum?id=FThYK1pTZc&noteId=binfSSYz4a) · [Rejected](https://openreview.net/forum?id=FThYK1pTZc&noteId=VTlgHiraIP) · [Human-led estimate 70% · substantive](readings/batch-032/FThYK1pTZc.md#reviewer-evidence)

The first question is a valuable signal about what to save. The paper wants a cache that will also answer questions that have yet to be asked. Those two objectives reward different behavior. An impressive mean could come entirely from retrieving evidence for the visible question. The [chair](https://openreview.net/forum?id=FThYK1pTZc&noteId=TCZXfCCDII) reports that a correction reduced the later-turn margin over the uniform coder on one Llama retrieval task from 16 points to 6.2. The surviving lead could matter. We lack the revised table to check the decomposition.

There is also a budget problem. A fixed 4,096 tokens at an average length of 98,000 implies about 24-fold compression, against a label of 5.2-fold. [A second reviewer](https://openreview.net/forum?id=FThYK1pTZc&noteId=WbtJrlpmwi) flags it too. [The authors](https://openreview.net/forum?id=FThYK1pTZc&noteId=9NoPDAGPbn) attribute it to obsolete text. Arithmetic can refute the compatibility of two descriptions while leaving open which one ran.

A clean experiment uses the same history twice. In one copy ask later about the fact the first question pointed to. In the other ask about a fact the first question never mentioned. Hold bytes fixed, log every question available before each decision and prohibit refreshing only one arm. Report the difference in the method’s advantage across the two histories. The same design tests a data selector trained on a public task before it sees a private one. [Full reading](readings/batch-032/FThYK1pTZc.md)

## What result would you still want to publish if it were negative?

> even if the shared backbone does not bring measurable empirical advantages over separate task-specific models.

[Reviewer HsNm, Asset Foundation Model, follow-up](https://openreview.net/forum?id=CHFrIMDr4Z&noteId=6DZnSXwDoD) · [Rejected](https://openreview.net/forum?id=CHFrIMDr4Z&noteId=rfDBUwpxF7) · [Human-led estimate 80% · substantive](readings/batch-044/CHFrIMDr4Z.md#reviewer-evidence)

The [initial review](https://openreview.net/forum?id=CHFrIMDr4Z&noteId=9G1ECaK5rb) asks what sharing buys across forecasting, anomaly detection and answering event queries. The authors have an operational reason to maintain one system. The reviewer wants the missing table anyway. Predict the direction of the score change before reading on.

In [the revised comparison](https://openreview.net/pdf?id=CHFrIMDr4Z#page=18) **every predictive column goes the wrong way**. Forecast MAE rises from 0.342 to 0.361, MSE from 0.701 to 0.744. Detection F1 falls from 0.78 to 0.76 and event accuracy from 0.83 to 0.80. The shared system takes 42% of the training time and 55% of the GPU memory. The [authors narrow their argument](https://openreview.net/forum?id=CHFrIMDr4Z&noteId=kkwPjyeyxc). The [reviewer raises the score](https://openreview.net/forum?id=CHFrIMDr4Z&noteId=neR2i8ZhhT). Neither the final number nor the separate effect of sharing at matched capacity is known. The [chair](https://openreview.net/forum?id=CHFrIMDr4Z&noteId=Uii9ewZalm) still doubts practical advantage.

The reviewer was buying information that could make the system **less** attractive to one reader and **more** attractive to another. To transfer this to PTQ, imagine one calibration run serving five deployment sizes. Report the worst quality gap relative to fitting each separately, the total cost of fitting all five, and the cost for someone needing only one. State the largest tolerable gap before seeing it. A single table then tells two users whether to share, even when every individually fitted model wins.

[Full case and checks on the remaining claims](readings/batch-044/CHFrIMDr4Z.md)

## When does a tie change the answer?

> Its strength lies in maintaining performance without a decrease in speed.

[Reviewer zDjf, MQuant, follow-up](https://openreview.net/forum?id=2veex1oOtc&noteId=qB5u5m1Ghy) · [Rejected](https://openreview.net/forum?id=2veex1oOtc&noteId=ExpxrK2aAa) · [Human-led estimate 70% · substantive](readings/batch-053/2veex1oOtc.md#reviewer-evidence)

The [first review](https://openreview.net/forum?id=2veex1oOtc&noteId=nJJwyvWkwF) treats a negligible speed advantage over per-tensor static quantization as a weakness. The [reply](https://openreview.net/forum?id=2veex1oOtc&noteId=qMZn6Q9Vz0) adds the missing column. These are Qwen2-VL-7B linear-layer **prefill** times for the timing workload, placed beside the corresponding configuration's TextVQA score.

| Configuration | Seconds | TextVQA |
|---|---:|---:|
| Dynamic per token | 1.253 | 84.32 |
| Static per tensor | 1.016 | 40.20 |
| Static per modality | 1.085 | 84.32 |
| Static per modality with token regrouping | 1.017 | 84.32 |

Three comparisons answer three questions. Separate scales recover 44.12 points. Regrouping saves 68 ms on that path. The bundle comes within 1 ms of the fast baseline at the displayed quality of the slow one. The reviewer corrects the initial description and raises the score to six while retaining an originality objection. The [chair](https://openreview.net/forum?id=2veex1oOtc&noteId=MBN39HeiHG) still cites parity with static speed as a weakness. The numbers support the reviewer's revised interpretation for this workload. Timing noise, end-to-end latency and the cost of preserving token positions still matter. [Full MQuant reading](readings/batch-053/2veex1oOtc.md).

### A year later the baseline changes roles

> Is the W4A4 reported in the article static quantization or dynamic quantization? If it is dynamic quantization, comparing it with MQuant may be unfair.

[Reviewer By4A, Modality-Aware Quantization](https://openreview.net/forum?id=n0pSH3hOJA&noteId=igp4ewlJMS) · [Rejected](https://openreview.net/forum?id=n0pSH3hOJA&noteId=fDZ8Etqk1b) · [Human-led estimate 80% · substantive](readings/batch-051/n0pSH3hOJA.md#reviewer-evidence)

MQuant has become the comparator. On a **different model**, Qwen-VL-Chat, the [new submission](https://openreview.net/pdf?id=n0pSH3hOJA) reports a zero for MQuant versus 55.72 TextVQA. By4A reports having obtained usable results with the language part at four bits. That does not replicate a full vision-and-language run. It motivates the exact question above.

The [authors’ like-for-like activation test](https://openreview.net/forum?id=n0pSH3hOJA&noteId=5hlK8BVNxi) gives MQuant dynamic scales. It scores 51.08, leaving **4.64 points**. On MME it leads 1360 to 1322. The [original static run remains disputed](https://openreview.net/forum?id=n0pSH3hOJA&noteId=m40tQVCi3P). The smaller difference belongs to the whole recipe. Its attribution to modality weighting still needs the same transform, normalization, rounding and optimizer in each arm. [Full MAQ reading](readings/batch-051/n0pSH3hOJA.md).

The general rule is to put the old method in the table twice. Preserve its intended deployment contract in one row. Let it use the new method’s budget and privileges in the other. The first row asks what to install today. The second asks which remaining difference is worth studying. When the intervention itself changes a privilege, such as computing scales online, include its measured cost.

## What got shorter when the sequence got shorter?

> your contribution of managing to reduce the token rate is important, and increasing the latent dimension is a good idea.

[Reviewer DEaa, LatentLM](https://openreview.net/forum?id=YSLFKaVTWL&noteId=mo5tbvFAfG) · [Rejected](https://openreview.net/forum?id=YSLFKaVTWL&noteId=BB8JrKzcsL) · [Human-led estimate 80% · substantive](readings/batch-048/YSLFKaVTWL.md#reviewer-evidence)

This is an unusually generous criticism. The reviewer identifies a valuable result while objecting to the very unit used to sell it. Compute what crosses each boundary for one second of speech using [Table 5](https://openreview.net/pdf?id=YSLFKaVTWL#page=9).

| Backbone calls per second of speech | Coordinates per vector | Coordinates per second | Raw bits per second at 16 bits each |
|---:|---:|---:|---:|
| 15 | 32 | 480 | 7,680 |
| 7.5 | 64 | 480 | 7,680 |
| 3.75 | 128 | 480 | 7,680 |

One resource falls fourfold. Another stays exactly flat. A third depends on how many iterations the small diffusion head spends on each vector. The [authors agree to change the label](https://openreview.net/forum?id=YSLFKaVTWL&noteId=3ChUZtHlbz). There is a real capability here for someone constrained by context length. A link constrained by bandwidth calls for a different measurement.

**Try it on your own result.** Draw the boundary around the loop, then around the device. At each boundary multiply events per request by payload per event, and identify which events can overlap. For a KV cache, a reduction in retained positions can buy longer context while wider summaries, indices and scales absorb the byte savings. Ask which resource the proposed user has actually run out of. [Full reading and quality tradeoff](readings/batch-048/YSLFKaVTWL.md).

## Where did the thirteen tokens go?

> If it is sent to GPU0, the total workload becomes 31 tokens, exceeding the original maximum of 30 tokens.

[Reviewer Dy55, Replicate and Quantize, follow-up](https://openreview.net/forum?id=0wfmHoKQX6&noteId=IHOSZgMZvj) · [Rejected](https://openreview.net/forum?id=0wfmHoKQX6&noteId=QgVuIeD0Zp) · [Human-led estimate 80% · substantive](readings/batch-053/0wfmHoKQX6.md#reviewer-evidence)

The [original question](https://openreview.net/forum?id=0wfmHoKQX6&noteId=VnF9TqwRmp) asks where experts live. The [authors' example](https://openreview.net/forum?id=0wfmHoKQX6&noteId=G00tzGp78B) divides a busy expert between two copies. Start with four devices handling 18, 30, 25 and 7 tokens. Divide 30 into 17 and 13. Has the maximum fallen to 25?

| Location of the extra copy | Work per device | Peak |
|---|---|---:|
| A fifth device | 18, 17, 25, 7, 13 | 25 |
| With the least busy expert | 18, 17, 25, 20 | 25 |
| With the first expert | 31, 17, 25, 7 | 31 |

Even under the friendly assumptions of equal linear cost and serial work within a device, placement decides the sign. The last two rows have **identical per-expert loads**. Moreover, if we count physical experts, the ratio of peak to mean rises from 30/20 = 1.5 to 25/16 = 1.5625. This statistic would be worse even in the second row.

A stronger question than asking for latency is to name two deployments the proposed statistic rates identically and the user experiences differently. Then time both. In this case, include communication and the actual precision of each copy. Placement precedes routing, so a policy that moves the copy to yesterday's least busy device deserves a test on tomorrow's traffic. [Paper, simulation disclosures and exchange](readings/batch-053/0wfmHoKQX6.md).

## Which direction does the certificate protect?

> How robust is the “stable Hessian null space” assumption across layers, models, and domains? Any quantitative measures (e.g., principal angles) across batches?

[Reviewer 2RrR, OSAQ](https://openreview.net/forum?id=poUpBxZtms&noteId=v9hQvKrswo) · [Rejected](https://openreview.net/forum?id=poUpBxZtms&noteId=7NjgYRMyKr) · [Human-led estimate 70% · substantive](readings/batch-051/poUpBxZtms.md#reviewer-evidence)

An offline edit can move expensive weight outliers in directions the calibration examples barely use. The bet is that tomorrow's examples also ignore the edit. The [authors' batch test](https://openreview.net/forum?id=poUpBxZtms&noteId=DIjh5hjhDT) reports maximum singular values of 0.965–0.981. [Another reply](https://openreview.net/forum?id=poUpBxZtms&noteId=Dk0wrjH2yt) finds similarly high numbers across corpora.

Suppose one batch permits edits along the first and second coordinate axes and another along the first and third. The matrix of pairwise inner products of their orthonormal bases is diag(1,0). Its maximum singular value is 1. An edit along the second axis has **zero** overlap with the second safe space. Even perfect agreement on the reported statistic could conceal complete disagreement where it matters.

The reviewer proposed a useful test. The statistic chosen in reply answers the easiest version of it. The largest singular value asks if **any** unit direction transfers well. The smallest, for equal dimensions, asks whether **every** direction transfers well. The mean squared singular value describes the expected retained energy of an isotropic unit direction. The actual edit need follow none of those distributions. Apply that edit to held-out activations and measure its output energy directly. The [paper reading](readings/batch-051/poUpBxZtms.md) gives a bound and shows why changing the quantization group size can change the apparent prize from 539 → 8.82 to 6.66 → 6.49 perplexity.

## What must still work at the advertised speed?

> whenever we claim pplx drop is reasonable (or comparing it to a different axis of speedup) we ought to show the numbers of downstream

[Reviewer 3hGB, ASTRA, follow-up](https://openreview.net/forum?id=rpblsD3eXG&noteId=o81fEsNvPI) · [Rejected](https://openreview.net/forum?id=rpblsD3eXG&noteId=bpLBmgtsgl) · [Human-led estimate 80% · substantive](readings/batch-052/rpblsD3eXG.md#reviewer-evidence)

The [first response](https://openreview.net/forum?id=rpblsD3eXG&noteId=W3sW4kK7xu) scales a distributed inference method up to 8B parameters. The [next response](https://openreview.net/forum?id=rpblsD3eXG&noteId=hNi7cyfHu8) narrows the perplexity gap. The reviewer still wants the missing link. Does the change matter to someone using this system?

Choose a requirement **before** ranking speeds. As an illustration, allow at most two percentage points of accuracy loss on *each* of the four tasks in the [last reply](https://openreview.net/forum?id=rpblsD3eXG&noteId=1GlqLDqxjH). Here are the [timings in seconds](https://openreview.net/forum?id=rpblsD3eXG&noteId=Rc8eNgzWK0) and the largest accuracy losses.

| Groups | Largest loss | 10 Mbps | 200 Mbps | Eligible? |
|---:|---:|---:|---:|---|
| 1 | 8.81 points | 1.563 | 1.541 | No |
| 16 | 2.96 points | 1.661 | 1.559 | No |
| 32 | 1.67 points | 1.940 | 1.603 | Yes |

Against the faster block baseline at 4.642 and 1.586 seconds, the qualifying configuration wins by 2.39× on the slower link and loses narrowly on the faster one. Check timing variability before treating the latter ordering as settled. A one-point limit disqualifies all three. A three-point limit admits 16 groups and changes the faster-link ordering. These are illustrative constraints applied to reported point estimates. Confirm baseline accuracy as well before deploying.

The [reading](readings/batch-052/rpblsD3eXG.md) checks what was simulated, how the codebook changes the storage calculation, and why replicas sharing the same rounding errors can defeat a variance argument. The reviewer's judgment about which result matters survives a separate mistake in endorsing the proof.

## What would you learn if the reviewer were wrong?

> it seemed as their gradient norms were **many orders of magnitude less** then the direct gradients.

[Reviewer rpsn, MQ-VAE](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=5P6RBrmCQa) · [Rejected](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=Hjy4KSnI7k) · [Human-led estimate 80% · substantive](readings/batch-057/ZVe2k7mNAP.md#reviewer-evidence)

The reviewer was reporting experience in another application. The new method differentiates through a provisional training step. Its cost buys an indirect gradient that might be too small to change anything. This is a precise reason to doubt the method and an unusually cheap one to investigate.

The [authors’ measurement](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=ChOmNgGJr0) places the indirect norm around one quarter of the direct norm on CIFAR100. Some directions oppose one another. [The reviewer withdrew the prediction](https://openreview.net/forum?id=ZVe2k7mNAP&noteId=HdrV8iBWYU) and kept the score. That is consistent. A gradient with relative magnitude 0.25 could simply scale the update to 0.75 or 1.25 of its old length. Even if it is perpendicular, the direction changes by about 14 degrees. Whether this helps depends on the loss ahead.

[The revised comparisons](readings/batch-057/ZVe2k7mNAP.md) give reconstruction FID of 81.8 for plain VQ-VAE, 55.3 after alternating and synchronizing updates, and 53.5 for MQ. The middle recipe accounts for 26.5 of the 28.3 points of improvement by endpoint subtraction. That leaves 1.8 points to investigate. The gap is no clean estimate of what the gradient alone buys. The paper reports 3.95× training time at equal iteration count for the full approach. Measure three interventions.

1. Remove the indirect term without changing the rest of the recipe.
2. Give the cheaper update the same step length as the full one on saved batches. Compare directions and loss after one step.
3. Give the cheaper training run the same elapsed time, including its tuning allowance, then compare final outputs.

A wrong forecast produced a useful measurement. A correct measurement left a hard decision. The most informative sentence to save from the exchange is the one that could have been refuted.

## Can two fair comparisons give different advice?

> I ran SpinQuant's original code two months ago and can get a similar performance in its paper.

[Reviewer wxS8, TesseraQ, follow-up](https://openreview.net/forum?id=GTe9PDhm8v&noteId=u8O86ril0L) · [Rejected](https://openreview.net/forum?id=GTe9PDhm8v&noteId=TdOrF8ZYqc) · [Human-led estimate 80% · substantive](readings/batch-055/GTe9PDhm8v.md#reviewer-evidence)

Here is a particularly strong reason to investigate a weak baseline. The reviewer reports prior experience, checks rotation names against multiple versions and predicts where the result should land. The [authors](https://openreview.net/forum?id=GTe9PDhm8v&noteId=WaS6UF0rxo) have a defense worth taking seriously. They applied both finishing methods to the same starting point. That holds the starting point fixed *within* each comparison.

Follow one Llama 3 8B W4A4KV16 result through the responses. Lower WikiText perplexity is better.

| Starting implementation | SpinQuant | Add GPTQ | Add TesseraQ | Advantage over GPTQ |
|---|---:|---:|---:|---:|
| [Initial port](https://openreview.net/forum?id=GTe9PDhm8v&noteId=izSl3ONuYM) | 24.26 | 8.68 | 8.29 | 0.39 |
| [Weight symmetry changed](https://openreview.net/forum?id=GTe9PDhm8v&noteId=UTj9BHXJK1) | 8.45 | 7.60 | 7.25 | 0.35 |
| [Numerics and activation settings aligned](https://openreview.net/forum?id=GTe9PDhm8v&noteId=l287yuAwSf) | 7.71 | 7.09 | 6.98 | 0.11 |

The sign survives. The estimated advantage falls by roughly 72%. A shared flaw need not cancel in a paired comparison. A method designed to repair errors may benefit most when the starting implementation makes more of them. The shift of 0.28 measures the difference between two observed advantages. Multiple implementation details changed, so attributing that shift to a single flag would require another control.

Before transferring the result, ask **what is the strongest starting point that the intended user would actually have?** Preserve the weaker one as a deliberate stress test. If gains concentrate there, the question becomes which defects the method repairs. [The full reading](readings/batch-055/GTe9PDhm8v.md) also separates the low-bit weight-only case, where the evidence for further work is stronger.

## What must move when the winner changes?

> In case of LLM, can best quantized models be different between prefill and decode stages?

[Reviewer mBvS, MoQE](https://openreview.net/forum?id=xNF9f5ZszL&noteId=r5ZOIwFGnb) · [Rejected](https://openreview.net/forum?id=xNF9f5ZszL&noteId=4ugostYdfY) · [Human-led estimate 70% · substantive](readings/batch-052/xNF9f5ZszL.md#reviewer-evidence)

The router chooses among different quantizations of one model. The reviewer's question predicts an opportunity that a single choice for the whole request would miss. In the [answer](https://openreview.net/forum?id=xNF9f5ZszL&noteId=dkTB2sqiwq), selecting twice improves eight-bit perplexity from 15.97 to 15.86 and four-bit perplexity from 20.44 to 20.38. The authors also say their implementation would have to recompute the prefix cache.

**Before asking how to improve the router, ask what the next computation inherits.** Write down the producer of each cached tensor, its representation, and whether the next consumer expects the same numerical state. A buffer with the right dimensions may still contain the history of the wrong model. Run one request four ways. Stay with A, stay with B, switch and reuse, switch and rebuild. Compare the two switched continuations at fixed tokens. Matching after rebuild alone makes the cost of rebuilding part of the method.

An [additional scale test](https://openreview.net/forum?id=xNF9f5ZszL&noteId=Uh76qLRJf4) puts routing and switching at 1,655 ms against 37,236 ms of expert work. The overhead can be a small share of elapsed time and still consume more than a second before useful output. The [chair](https://openreview.net/forum?id=xNF9f5ZszL&noteId=yrjdCE5zgV) asks what happens to batching, time to first token and intervals between tokens. Report these for both repeated and alternating destinations. [Full reading](readings/batch-052/xNF9f5ZszL.md)

## Does the constant you just optimized appear anywhere else?

> This choice ignores their appearance in the Lyapunov function.

[Reviewer gPkf, EF21-P](https://openreview.net/forum?id=Qv9TG9yDG0&noteId=gmT7bUpvX9) · [Rejected](https://openreview.net/forum?id=Qv9TG9yDG0&noteId=lQhZ0uyp86) · [Human-led estimate 80% · substantive](readings/batch-056/Qv9TG9yDG0.md#reviewer-evidence)

[The reply](https://openreview.net/forum?id=Qv9TG9yDG0&noteId=eHd78e2Zv6) argues that minimizing B minimizes the bound. Start at the last line of the theorem. The bound depends on B times the initial potential V₀. Follow the tuning parameter λ into *both*. For a legal compressor setting and two unit squared distances, the formulas reduce to B = 1 + λ + 1/λ and V₀ = 1 + 2/λ. Minimizing B gives λ = 1 and a product of 9. At λ = 2, B is worse but the product is 7.

Now try to defeat the reviewer's criticism. Initialize the two model copies identically as in the experiments. The second term in V₀ vanishes. Minimizing B works again. This is a good model for handling a technical objection. Exhibit the failure, find the condition under which it disappears and ask which case the paper needs. [Derivation and experimental initialization](readings/batch-056/Qv9TG9yDG0.md)

## Who gets equal odds when sampling is uniform?

> You can make samples uniform over subnets or subnet mean widths, not both.

[Reviewer D3na, LLM-QFA](https://openreview.net/forum?id=RdG7LVGnQi&noteId=nbxtosNSZs) · [Rejected](https://openreview.net/forum?id=RdG7LVGnQi&noteId=nV9yajBIfm) · [Human-led estimate 80% · substantive](readings/batch-056/RdG7LVGnQi.md#reviewer-evidence)

Give each of two equal-sized layers a choice of 2, 3 or 4 bits. There are nine equally likely networks. Count the ways to reach mean widths 2, 2.5, 3, 3.5 and 4. You get **1, 2, 3, 2, 1**. A customer who can afford exactly two bits gets one chance in nine. Pick a mean uniformly and then a network within it, and that customer gets one in five. Each of the three networks averaging three bits now gets one in fifteen. Neither distribution is inherently fair. Who is waiting for a model?

With 32 layers the independent sampler has mean-width standard deviation 0.144 bits. Yet each layer still gets its two-bit adapter updated a third of the time. The [authors’ explanation](https://openreview.net/forum?id=RdG7LVGnQi&noteId=zYqdRbRx6C) turns on which *other* adapters are active during those updates. [D3na’s follow-up](https://openreview.net/forum?id=RdG7LVGnQi&noteId=67OBd8dvbu) accepts this as a hypothesis. Here is a test. Prebuild a matrix of choices, one row per training step and one column per layer. Shuffle each column independently. Each adapter keeps its exact update count while the concentration of simultaneous two-bit choices changes. Shuffle within short time windows too if curriculum order matters. Measure losses across held-out budgets and then weight them by actual requests. With unequal layers or metadata, count packed bytes. [What the authors actually sampled and what the timing buys](readings/batch-056/RdG7LVGnQi.md)

## Which curve would you draw before seeing the ablation?

> While the setting of [3] is more mathematically idealized than yours, I wonder if your architecture might exhibit a similar phenomenon.

[Reviewer oj6X, Zebra](https://openreview.net/forum?id=TyycdsNeeg&noteId=cG1x1kWqcw) · [Rejected](https://openreview.net/forum?id=TyycdsNeeg&noteId=8DvtYhAMxt) · [Human-led estimate 80% · substantive](readings/batch-056/TyycdsNeeg.md#reviewer-evidence)

The reviewer had seen a U-shaped test-error curve for spatial discretization in a simpler equation. Zebra compresses physical states into tokens and predicts future tokens from examples. A larger vocabulary can represent the present more faithfully. If it also divides similar transitions among many rare symbols, the predictor could have a harder job. **Predict two curves before reading on.** Which ought to turn first?

| Codes | Error reconstructing a state | Error forecasting a trajectory from one example |
|---:|---:|---:|
| 32 | 0.0087 | 0.116 |
| 64 | 0.0043 | 0.097 |
| 128 | 0.0024 | 0.124 |
| 256 | 0.0019 | 0.163 |
| 512 | 0.0015 | 1.093 |

The [authors ran the requested experiment](https://openreview.net/forum?id=TyycdsNeeg&noteId=W20OtCO7dM). These are Burgers results within Table 11. Choosing on reconstruction alone would select the worst forecast. Even ignoring the extreme endpoint, the reversal is visible at 128. [The reviewer raised their score](https://openreview.net/forum?id=TyycdsNeeg&noteId=35B5GZK14h).

The analogy earned a test. The mechanism still needs one. Compare held-out next-token errors by training frequency, then repeat the sweep with a larger prediction budget. If data scarcity explains the turn, the optimum should move. Score an oracle sequence of true codes through each decoder to isolate its contribution. Use the same runs for both curves. The 256-code results elsewhere differ. [Full case including the independent context experiment](readings/batch-056/TyycdsNeeg.md)

## Which idea stops working as soon as training resumes?

> It seems that using decoupled step sizes for weights can also generalize to quantization-aware training, have the authors experimented with this?

[Reviewer RfJv, Decouple Quantization Step and Outlier-Migrated Reconstruction for PTQ](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=YkfxY7gJFU) · [Rejected](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=6AtFKpHedH) · [Human-led estimate 70% · substantive](readings/batch-061/ZtlcdjE1K3.md#reviewer-evidence)

**Why expect transfer?** A grid that better fits weights today seems like a good starting point tomorrow. [The experiment](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=jHUPLEZGEa) gives a clean reason to hesitate. Adding the proposed step-size procedure to LSQ training takes W2A2 from 66.50 to 62.57 and W3A3 from 69.57 to 68.95. The reviewer [remained borderline positive](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=wGdvseW1cJ). A useful intuition can predict the wrong sign.

The distinction worth carrying forward is between fitting a fixed distribution and tracking a moving one. Log the fraction of weights changing bins, clipping at a boundary, and remaining near a threshold. Compare a fixed grid, periodic refitting and the ordinary learned step at equal training cost. If the damage appears before any weights move, a stale fit is a poor explanation. If refitting restores performance, test whether it merely supplied extra search. [Full exchange and the separate channel-splitting question](readings/batch-061/ZtlcdjE1K3.md)

## Would the unfashionable alternative benefit from your best ingredient?

> Have you experimented with combining a uniform quantization scheme with the sparse decomposition concept?

[Reviewer U5Sb, SqueezeLLM](https://openreview.net/forum?id=pZhdz4oyzo&noteId=S8sMKYJ8H4) · [Rejected](https://openreview.net/forum?id=pZhdz4oyzo&noteId=5B9FmjEFCw) · [Human-led estimate 80% · substantive](readings/batch-061/pZhdz4oyzo.md#reviewer-evidence)

Two improvements can look indispensable when each is tried first. The reviewer asks to give a rival the same escape route for difficult weights. Combine the [reply](https://openreview.net/forum?id=pZhdz4oyzo&noteId=eZLXpG0kXz) with [supplementary Table A.2](readings/batch-061/pZhdz4oyzo.md). Lower C4 perplexity is better here.

| Three-bit LLaMA-7B | Dense | Sparse exceptions | Reduction from exceptions |
|---|---:|---:|---:|
| Uniform | 28.26 | 9.25 | 19.01 |
| Unweighted clustering | 18.08 | 7.61 | 10.47 |
| Sensitivity-weighted clustering | 7.75 | 7.56 | 0.19 |

Read down the final two rows. With dense weights, weighting the centroid fit buys 10.33 perplexity units. With exceptions it buys 0.05. These are differences on the reported perplexity scale. The test isolates the marginal value of weighting the fit only to the degree that the exception rule stays fixed. Sensitivity can still be valuable for **selecting** the exceptions.

Before implementing an ambitious scoring rule everywhere, put it into selection alone, fitting alone, both and neither. Freeze the number of exceptional entries and their storage format. Within each selected set use precisely the same entries for both fits. A signal that is redundant in one place may be decisive in another. [What the same reviewer found in the curvature argument](https://openreview.net/forum?id=pZhdz4oyzo&noteId=8ZpSB3DxUT)

## Is the model learning a skill or learning to expect a cue?

> it is recommended to perform the Compresso without prompting on both training and inference.

[Reviewer FZK6, Compresso](https://openreview.net/forum?id=ktiikNTgK5&noteId=aybpHM9uiV) · [Rejected](https://openreview.net/forum?id=ktiikNTgK5&noteId=26O4WcrrkX) · [Human-led estimate 70% · substantive](readings/batch-061/ktiikNTgK5.md#reviewer-evidence)

The reviewer wants the seemingly dullest condition. Omit the special prefix twice. With that one cell restored, [the answer](https://openreview.net/forum?id=ktiikNTgK5&noteId=YCTCHL5Ybx) allows two different stories to compete.

| Commonsense reasoning | No prefix at inference | Prefix at inference |
|---|---:|---:|
| Train without | 57.09 | 57.36 |
| Train with | 56.07 | 60.09 |
| Effect of training with the prefix | −1.02 | +2.73 |

If prefix training simply produced a better pruned model, we might expect the advantage to survive removal of the prefix. Here 3.75 points separate the two effects. On MMLU they differ by only 0.21. The same procedure could teach a persistent skill on one task and create a dependence on a cue on another. [The reviewer raised the rating](https://openreview.net/forum?id=ktiikNTgK5&noteId=J7EcPSlYXT).

Try a paraphrase, an unrelated prefix of equal length and a prefix with the opposite instruction. Then freeze the learned mask and refit only the adapters. This distinguishes sensitivity to position, sensitivity to content and a change in which parameters survive. [What the original ablations leave unresolved](readings/batch-061/ktiikNTgK5.md)

## What to write down before reading the reply

Take one of the reviewer’s intuitions and finish three sentences. For Owen-MoE they might read as follows.

1. **I expect** some of the most indispensable experts to gain almost nothing from an upgrade.
2. **I would change my mind if** removal and upgrade rankings agreed closely on held-out experts, especially near the allocation cutoff.
3. **Even then I would still need to know** whether the upgrades help when made together.

That third sentence is how separate reviews become useful together. The first experiment measures individual sensitivity. The Contextual Utility exchange predicts where relying on those measurements could fail. The DAMP exchange asks whether the score changes any feasible allocation in the first place. Together they suggest an order for a new investigation. Check which choices are possible, measure the effect of the actual intervention, then evaluate the combination selected for deployment.

[Research guide](../details/research.md) · [Previous · research taste](taste.md) · [Next · cheap tests](kill-tests.md)
