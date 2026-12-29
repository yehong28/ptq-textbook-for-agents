# 5 · What kind of progress did the evidence establish?

A reviewer can learn something, become convinced that it is true, and still recommend rejection. Each step answers a separate question. Read the discussion in that order. The useful output is a short statement of what a skeptical reader now believes, the reason they believe it, and what that belief changes.

## One discovery, two standards

In [The Super Weight](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=92gomx5hZI), the originality objection was substantive. People already knew that certain activations were unusually large. [The authors' answer](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=uHdCMWs7SL) distinguished detecting an outlier from identifying an individual weight that causes it. [One reader](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=dDsJqGz5Ha) raised the rating to 6 because of what this taught them about LLMs. [Another](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=sYtgi5cyQL) still required better perplexity or hardware efficiency. The [chair](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=9tCo14UeDJ) recorded the resolved originality concern alongside limited improvements and open questions about the analysis.

The discovery and its application make different predictions. An extreme intervention such as deleting a coordinate can establish dependence. Rounding the same coordinate may barely change its value. To justify spending bits, the relevant evidence is the effect of an attainable precision change under the target budget. To justify a discovery, show how the dependency arises, a selective intervention that reproduces it, and a condition where it disappears. A method appendix can be useful while remaining insufficient evidence for the latter.

## Compare cases with the same archived ratings

Of 265 decided submissions in the catalog with both LLM and PTQ labels, 46 had the three archived ratings 2, 3 and 3. **26 were accepted and 20 rejected.** These are final visible values in a single cycle. The [complete distribution](screen.md) includes every rating profile. The comparisons below hold the profile fixed within each pair. They do not hold reviewers, difficulty, quality, novelty or subject matter fixed. I selected the pairs for the contrast in reasoning. No causal estimate of acceptance follows.

### Pair A · A useful limit on deployment versus an unresolved use case

**BitNest, accept.** A [reviewer updated their recommendation](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=IKw7N2zx6I) after the authors showed why a draft model embedded in the target's stored bits was useful under memory constraints. A [different reviewer](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=2m7C4ODHCf) saw a combination of known ingredients. The [chair](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=WvD2MWwU7H) credited the low-precision draft's ability to skip refinement traffic, measurements on edge devices and an autoregressive comparator at matched precision. The value of a measured system remained legible despite disagreement about originality.

The matched comparison changes the size of that contribution. On [LLaMA-3 GSM8K](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=Op9G0hdFOb), the system goes from 39.1 to 47.2 tokens per second by moving to the quantized target, then to 60.5 by turning on speculation. The two ratios multiply. Attributing the full 1.55× to speculation would overstate its 1.28× increment. A [robot-action transfer test](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=H9OJkLqMvA) even reverses the sign at the user boundary. Faster generation of six tokens saves 34.8 ms, while processing the new input takes 45.8 ms longer. Total median action latency rises from 201.5 to 212.7 ms. [Which parts of the evidence transfer](readings/d/z8Y4Oua8RH.md)

**ReplaySSM, reject.** [One reviewer](https://openreview.net/forum?id=8bCJW8E9CL&noteId=ES4LUBc5Bt) maintained a positive assessment and [another](https://openreview.net/forum?id=8bCJW8E9CL&noteId=JunJYiOkRa) reported their concerns addressed. The [chair](https://openreview.net/forum?id=8bCJW8E9CL&noteId=wrGFwI6prM) remained concerned about speed outside large, bandwidth-bound batches, and diminishing value when attention traffic dominates. The same mechanism can make a compelling case for stability while leaving a broad serving claim exposed.

**Question to ask early.** Who would deploy this even if the method lost everywhere outside its best regime? Give that user a workload distribution, hardware and a tuned alternative. A narrow result can be decisive if that workload is consequential. End-to-end measurements may also reveal that the interesting result belongs in a different kind of paper.

### Pair B · A rare causal failure versus a broad reliability framework

**One Token Owns the Calibration Hessian, accept.** A [reviewer](https://openreview.net/forum?id=nsIAFF5JI9&noteId=DxXrUvV1VR) recognized a failure that ordinary quality checks could miss. The [chair](https://openreview.net/forum?id=nsIAFF5JI9&noteId=LQ5zqfrHYI) describes re-rounding one matrix, transferring errors, and evaluating simpler controls. Despite limited coverage of failures and no public reviewer follow-up after rebuttal, the chair saw a practical warning and a causal account.

**The Butterfly Effect, reject.** A [request for actual error directions](https://openreview.net/forum?id=5oSJKHhm1N&noteId=4fw2UlUlTQ) and a [request to score changed outputs](https://openreview.net/forum?id=5oSJKHhm1N&noteId=zHivd1xitF) led to substantive new evidence. The [chair](https://openreview.net/forum?id=5oSJKHhm1N&noteId=TS5it4qv7g) still found it difficult to isolate the contribution amid the diagnostics, technical framework and methods, and judged the incremental advance limited. The paired results remain informative in their own right.

**A writing test with scientific consequences.** Give someone one input, one predicted failure and one intervention, then ask what result would disprove the explanation. If the answer depends on learning several new quantities first, show what each quantity distinguishes on that same example. A complete explanation of one failure can teach more than a collection of correlated diagnostics.

### Pair C · When a score of 2 from every reviewer still leaves a decision open

**BitLift, accept.** The [chair](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=CeUecJAAcL) acknowledged unresolved fairness and batch-one concerns yet saw technical merit in the combination of caching and expert precision under constrained memory. This is an important counterexample to a universal rule demanding extensive batching before acceptance.

**NormFix, reject.** The [chair](https://openreview.net/forum?id=HOyAPHHe3q&noteId=dj2hQRSC7e) credited the technical response. Yet keeping keys in BF16 was faster and more accurate in the cited comparison. A gain relative to a damaged low-bit setting left the reason to enter that setting unclear.

The remaining uncertainties differ. One concerns the extent of a potential advantage. The other concerns whether the intended user should adopt the underlying constraint at all. Check whether an incumbent dominates the proposed deployment point before you optimize it. Treat BitLift as a borderline judgment. In this subset, only one of 28 submissions with three 2s was accepted.

### Pair D · Three favorable scores can leave an essential comparison unanswered

**CAJQuant, reject, ratings 3, 3, 4.** A [reviewer](https://openreview.net/forum?id=2hbehF9EBG&noteId=rtJ7coYPk3) asked for a comparison that isolates compensation awareness and uncertainty on small gains. The [chair](https://openreview.net/forum?id=2hbehF9EBG&noteId=QOrOf5oylx) saw an interesting problem and strong 2-bit results. The missing direct NeUQI comparison and an incomplete account of related grid selection methods limited the claim.

**The Compression Square, accept, ratings 3, 3, 4.** The [chair](https://openreview.net/forum?id=QlvNqskhdY&noteId=J3tNoVVGpX) recorded what reviewers learned from transferring which cache entries were kept between models. The authors also reported a failed same-cost repair and limits to the mechanism's predictive reach. The chair remained ambivalent about practical guidance despite the [positive decision](https://openreview.net/forum?id=QlvNqskhdY&noteId=1XPDQQm31X). Acceptance does not imply that every reader found the work actionable.

**Ask which missing observation could still reverse the conclusion.** A missing comparator that could explain the entire advantage threatens a method claim. A failed fix may leave an independently established measurement intact.

## A missing comparison can hide inside a table with the right name

The [PiSO chair](https://openreview.net/forum?id=nS6Whua0UL&noteId=dHmzmDDSPS) describes all three final assessments as borderline weak accepts and recommends [rejection](https://openreview.net/forum?id=nS6Whua0UL&noteId=Ex92oR7aXK). PiSO fits a scale to output error on real inputs. It also finds the best scale for a particular rounding rule by enumerating the intervals between code changes. Those are separable contributions.

| Comparison | What is varied | What remains unknown |
|---|---|---|
| Against a scale from the maximum absolute weight | Data, objective and solver | How much a better objective alone buys |
| [Table 8 grid search](readings/batch-006/nS6Whua0UL.md) | Search for small weight error without activation data | Whether a small grid works on the proposed data-aware objective |
| [Rebuttal grid search](https://openreview.net/forum?id=nS6Whua0UL&noteId=lRcc80oIIE) | A two-group reference with GPTQ error correction | Whether exact search matters under the original rounding rule |
| Missing control | Change only exact versus finite search on Equation 5 | Directly measures the value of exactness |

**Write the experiment as a substitution.** Replace one solver call. Preserve the data, objective, domain, rounding rule, order of groups, downstream correction and stored scale precision. Plot held-out error against search time. If a small grid matches the sweep, the exact solver can still serve as a reference for measuring how far cheaper searches fall short. The [review discussion](https://openreview.net/forum?id=nS6Whua0UL&noteId=nc9VcUlQRT) shows why favorable opinion on one contribution need not resolve another.

## Check novelty and usefulness independently

A [Kron-LoRA reviewer](https://openreview.net/forum?id=x5HDAixMaK&noteId=yUhnkierbC) believes that combining a Kronecker product with a low-rank update is original. [Another reviewer](https://openreview.net/forum?id=x5HDAixMaK&noteId=u1tr1BShOA) wants to know why one cannot just resize the simpler Kronecker adapter. These are different tests. You can perform the first before spending anything on the second.

Write the claimed primitive without its application name. Here it is a matrix update of the form A ⊗ (B₁B₂). Look for that operation in the adjacent literature, including optional modes. In the earlier [LyCORIS paper on image generation, page 4](https://www.cyber-meow.com/assets/file/LyCORIS.pdf#page=4), LoKr already permits a low-rank decomposition of the right Kronecker factor. This removes the broad first-use claim. It leaves room for evidence about which shapes work for language models, how training changes or what fits in memory.

Now run the reviewer's test. The [three Mistral results](readings/batch-052/x5HDAixMaK.md) use 2.28M, 5.74M and 21.26M trainable parameters. Giving both parent techniques the middle budget asks whether the hybrid changes what one can buy. A repeatable advantage would be useful even with priority settled against the broad claim. A tie would still leave a possible contribution if a measured advantage appears when many adapters must be stored or switched. Specify that workload before looking at the outcome.

## If the steps are familiar, test the order

In ARSO, [one reader](https://openreview.net/forum?id=SoTY9ukdnI&noteId=8F0b9pWQ3l) valued the insight that fitting a scale turns rounding into a question about direction. [Another](https://openreview.net/forum?id=SoTY9ukdnI&noteId=aI8kD0gxT6) identified a close antecedent for exactly that step. [A third](https://openreview.net/forum?id=SoTY9ukdnI&noteId=a1d7LLCxGp) asked whether fitting scales repeatedly during quantization beats fitting them once afterward. This last question gives the authors a way to preserve an original result even if earlier papers supplied every individual operation.

**Replay the decisions.** End both runs with the same exact scale fit. First freeze the integer codes. With the same calibration data, unique optimum and identical arithmetic, fitting scales earlier cannot change the final weights. Then free the codes. Every earlier scale update can change the error sent forward and thus the choices available to later groups. Count how often those decisions actually change and how much held-out loss they save. Report the extra time per layer.

[The paper's ablation](readings/batch-004/SoTY9ukdnI.md) makes this a meaningful risk. Repeated fitting improves two-bit perplexity and hurts four-bit perplexity before the final rounding modification. The [chair](https://openreview.net/forum?id=SoTY9ukdnI&noteId=IMBKWEVf7D) found the novelty case insufficient. The transferable question is whether **when you act** creates a measurable opportunity that a final cleanup cannot recover.

## Follow belief updates separately from votes

| What changed? | Evidence in the discussion | How to use it |
|---|---|---|
| A skeptic accepted a narrower explanation and kept the score | [Contextual Utility](https://openreview.net/forum?id=W7ENwItdpD&noteId=DCgcYcwsFc) accepted concentration of error under selection while raising nonreplication and reconstruction concerns. | Preserve the finding and state exactly which downstream claim failed. |
| A reader asked for a control that weakens exclusivity, then raised the rating | In [When Quantization Helps](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=sheZWnTemf), a reviewer requested random noise and [raised their score](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=Fyueg0glw9). The [chair](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=cBq4DgrtdD) credited evidence about beneficial perturbations despite limited specificity to quantization. | Test a broader cause. [Each perturbation selected its own corrected examples](readings/b/GYm4mg9yGQ.md), so recurrence is informative even though the rates do not estimate a difference on common inputs. The brief follow-up gives no single reason for the increase. |
| Controlled comparisons helped without resolving generality | A [DQ-OPD reviewer](https://openreview.net/forum?id=L9KtDDbUfr&noteId=dFdkJlewaw) still doubted transfer between post-training procedures and the size of gains at scale. | A test of confounding and a test of scope answer different questions. |
| A credible answer still leaves simplification possible | The [Disaggregated Quantization chair](https://openreview.net/forum?id=pBIUl16cPA&noteId=Y1vfxp7AH2) accepted the overall contribution while noting unresolved incremental value of QADD. | Separate the idea that opens a choice from the recipe used to exploit it. |

### One corrected experiment can change a score, a confidence level and neither

In [FreeAttn](readings/batch-008/20mdu1pwMq.md), several reviewers wondered why well-controlled component tests had failed to yield a convincing model-level advantage. [The authors traced the model runs to an older branch](https://openreview.net/forum?id=20mdu1pwMq&noteId=HEtGqVVhMv). The replacement used different block scaling **and** fused corrections. Only the new [four-way comparison](https://openreview.net/forum?id=20mdu1pwMq&noteId=ztPo4nblaw) separates the format and the corrections within the revised implementation. On Qwen3-8B the improvement from switching E4 to E3 shrinks from .0412 KL without corrections to .0046 with them. The two gains overlap.

[CTtQ raised the score](https://openreview.net/forum?id=20mdu1pwMq&noteId=J5EV7iyTNE) explicitly on the new evidence. [MgRX increased confidence](https://openreview.net/forum?id=20mdu1pwMq&noteId=p3AqiQok1U) while keeping the score. [vsqB now supported acceptance](https://openreview.net/forum?id=20mdu1pwMq&noteId=6k8OrgILmf) subject to workload-specific reporting. [e3CT](https://openreview.net/forum?id=20mdu1pwMq&noteId=LRr3KuzKm9) considered the questions answered and the contribution incremental. The [chair](https://openreview.net/forum?id=20mdu1pwMq&noteId=Q5CVNymZTF) still struggled with how much to credit the implementation itself. The remaining judgment is easier to understand from [Table R4](https://openreview.net/forum?id=20mdu1pwMq&noteId=bowe46bJ6V). Against Sage2++ F16 the 8B attention time fell from .278 to .245 s, about 12%. Time to first token fell from 1.49 to 1.46 s, about 2%. The better evidence supported a real distinction in precision while leaving the value of switching systems debatable. The last comment from e3CT gives no explicit score update.

**How to read such a thread.** Keep separate columns for the experimental version, factual conclusion, confidence, score and practical importance. Fill only the cells each person actually updates. Counting unanswered objections from the initial review would miss the repaired experiment. Counting favorable closing messages would miss the remaining judgment.

### A chair can be right about significance and wrong about a result

[LoadMatch](readings/batch-015/tyokGv9qrV.md) asked why two useful accelerations, weight compression and speculative decoding, disappointed in combination. Faster target verification changes how many drafts are worth proposing. [Table 9](https://openreview.net/pdf?id=tyokGv9qrV#page=9) showed that retuning helped. [Reviewer 8q8n](https://openreview.net/forum?id=tyokGv9qrV&noteId=eUDHT2fzql) asked whether the proposed way of tuning bought anything beyond trying five reasonable counts with the same drafter, CUDA Graphs and data.

[The answer](https://openreview.net/forum?id=tyokGv9qrV&noteId=0F4vr0DrKJ) was identical chosen counts and identical reported throughput on both models. Tuning fell from 23 to 8.3 minutes and from 47 to 16.5 minutes. The residual claim concerns **how often the search must be repeated**. If you tune once, serving more tokens never increases those time savings. If workloads drift and require recalibration, the value grows with the number of retunings. A useful next result would predict when to recalibrate.

The [chair](https://openreview.net/forum?id=tyokGv9qrV&noteId=FdzwuLIhRK) recognized this distinction but reported a slowdown from pruning the draft vocabulary. Look at the [Swahili row](https://openreview.net/forum?id=tyokGv9qrV&noteId=SpdNE3rqqj). Tokens committed per round fell from 5.74 to 4.12, down 28%. The reported speedup **rose** from 5.85× to 7.48×, up 28%. The other five comparisons favor pruning on speed too. A shorter round can pay for fewer committed tokens. Keep the chair’s argument about incremental value and discard the alleged empirical contradiction. A decision records a judgment. For a quantitative claim, return to the column heading and denominator.

## A repair can strengthen a paper while narrowing its claim

Three reviewers of Looped Latent Attention started at 2 and questioned prefill. A method that compressed the recurrent cache took 109 seconds to start a 64k context versus 6.1 for the teacher. A [new implementation](https://openreview.net/forum?id=JcQlSCOUlH&noteId=i6AmxJkgAK) accumulated linear contributions during the forward pass. Now it took 6.23 versus 6.01 seconds, or 12.3 with an extra pass. Which part of the paper should change in light of that result?

A [second control](https://openreview.net/forum?id=JcQlSCOUlH&noteId=Lkv22zTFIH) changed the answer. With batch 32 and a 4k prompt the ordinary teacher path took 180 ms, the latent path 162, and a full cache through the same fused kernel 126. The apparent 10% saving against the ordinary path becomes a 29% cost against the kernel control. In another measurement with graph replay, 128 simultaneous sequences with compression and 32 without produced nearly the same aggregate throughput, 525 and 526 tokens/s. More simultaneous sequences, faster individual requests and more tokens per second are three different contributions.

| What changed in the discussion | What the reviewer did |
|---|---|
| A large obstacle to serving was repaired and the kernel contribution became measurable. | [gujv announced a move to 3](https://openreview.net/forum?id=JcQlSCOUlH&noteId=Pxq2Wr6A6a). |
| The startup evidence improved while small-batch cost and standalone competitiveness remained live issues. | [asQG retained 2](https://openreview.net/forum?id=JcQlSCOUlH&noteId=JvKGsTZIzu). A [later answer](https://openreview.net/forum?id=JcQlSCOUlH&noteId=iKrpZtgbJq) measured the cheaper path's accuracy. |
| The specific questions were answered while the novelty judgment stayed unfavorable. | [AbkY retained 2](https://openreview.net/forum?id=JcQlSCOUlH&noteId=pqQN19yNSI). |

The [chair](https://openreview.net/forum?id=JcQlSCOUlH&noteId=19VpzNUNBX) credited the repairs and found the contribution too close to existing work. [Full case and reviewer estimates](readings/batch-034/JcQlSCOUlH.md). When reading a review exchange, record separately whether the factual premise changed, whether the new evidence covers the intended use and whether solving the revised problem would be important. A stationary rating tells you none of these by itself.

## What would make an expensive recipe a discovery?

The [MXFP4-MARS paper](readings/batch-008/18UVn4y0SO.md) trained a 7B model on 640B tokens. [FUFq](https://openreview.net/forum?id=18UVn4y0SO&noteId=nZ9injbPfH) liked the insight about sharing a more precise scale across blocks. [K2xm](https://openreview.net/forum?id=18UVn4y0SO&noteId=ri1bjq9x4Z) saw an assembly of familiar parts. Both were interested in an experiment that would tell them *why* the combination worked.

**First put the claims on comparable terms.** The headline 171-fold reduction divided a prior paper's 36% extra tokens by this study's .21% average over perplexity targets it had reached. [A new run](https://openreview.net/forum?id=18UVn4y0SO&noteId=I5SfTCvF6f) instead continued training to the same final NVFP4 target on the same model and data. The older scaling recipe needed 42.42% extra tokens, smaller blocks with improved scale selection needed 19.62%, and adding the macro scale cut the overhead to 1.33%. This is strong evidence for a recipe decision. [Measured 7B steps](https://openreview.net/forum?id=18UVn4y0SO&noteId=lHT0hT0TZZ) still took 2844 ms against 2633 for rotated NVFP4. Token efficiency alone cannot establish the faster training route.

**Then look for a prediction the parts alone would miss.** The most interesting table is on the smaller model. Reconstruct it from [Figure 3a and Appendix E](https://openreview.net/pdf?id=18UVn4y0SO#page=6). Each loss gap below is relative to BF16.

| Gradient rounding | Without macro scale | With macro scale | Change in loss gap | Change in gradient RMSE |
|---|---:|---:|---:|---:|
| Nearest | 6.88% | 8.54% | +1.66 points | −45.65% |
| Stochastic | 6.47% | 5.12% | −1.35 points | −42.46% |

Adding scale precision reduced gradient error under both rules. It **hurt training with one and helped with the other**. [The authors](https://openreview.net/forum?id=18UVn4y0SO&noteId=NjVpl0BFfD) point to a larger cumulative signed error under nearest rounding. The signed mean over an entire network can hide cancellation across parameters. [K2xm's final comment](https://openreview.net/forum?id=18UVn4y0SO&noteId=ueSPrXvae7) and [the chair](https://openreview.net/forum?id=18UVn4y0SO&noteId=oTqisBz03J) ask how the observation relates to existing bias analyses and forward-backward alignment.

A stronger contribution would predict when that reversal should recur. Repeat the four cells with backward computation using either the high-precision input or the actual forward-rounded input. [The added alignment test](https://openreview.net/forum?id=18UVn4y0SO&noteId=K3tcuSBbt7) improves all three complete recipes but leaves this interaction open. Before each training run, estimate the systematic error **along the intended update** at a fixed checkpoint and minibatch. Publish the predicted sign of each loss change. The next group could use a successful prediction to avoid an expensive run.

## When is a negative result important?

In [the token-placement study](readings/batch-032/DVoL8ayhwA.md), [one reviewer](https://openreview.net/forum?id=DVoL8ayhwA&noteId=IBWBOdYHxt) sees a valuable correction to the way researchers compare adaptive methods. [Another](https://openreview.net/forum?id=DVoL8ayhwA&noteId=LH4n14Cdmd) wants to know who currently relies on the assumption under test. Both questions matter. A diagnostic needs a clean contrast and a reason someone would act differently after seeing it.

The designers ask whether visual tokens should cluster around locations with large feature norms. At fixed solver, switching from a constant density to feature norms improves reconstruction in **23 of 24** settings. Against a reusable layout optimized with Lloyd's algorithm and no image information, the adaptive method wins **one of 24**, by .02% with an interval spanning zero. In [Table 14](https://openreview.net/pdf?id=DVoL8ayhwA#page=18), a different weighted clustering procedure has a better mean than uniform Lloyd on all eight budgets for two backbones and a worse mean on all eight for the third. These budgets reuse the same images. An entire family of negative results could reflect one interaction between representation and solver.

Imagine your proposed PTQ saliency score beats random allocation. A strong static schedule beats both. Have you learned anything? Give the new score to the strongest available allocator. If the effect returns, the first solver had obscured useful information. If a layer-only prior matches it, you can stop collecting example-level scores in that setting. Predict which outcome to expect on a withheld architecture. A decision about what work to skip gives a negative finding an audience.

## What remains if we give the rival the same idea?

Start with the strongest version of the competitor that a reviewer can describe in a paragraph. Three exchanges in 2024 each turn an impressive lead into a much more precise question.

| What changed | Read the result in order | What is left to claim? |
|---|---|---|
| [DjvC asked about simpler alternatives](https://openreview.net/forum?id=99hq9VMkbg&noteId=jV7pFfkoJn) to category-aware detection. | [Deformable DETR, Table 3](readings/batch-059/99hq9VMkbg.md) moves from uniform 28.9 to general Fisher 42.7 to category-specific Fisher 43.1 on the transformed Person objective, which includes a pooled class. | Only 0.4 of 14.2 points comes at the targeting step. A strong allocation result can coexist with weak evidence that priorities must be customized. |
| [yeXC challenged the treatment of a single layer type](https://openreview.net/forum?id=ykhRO1mAg3&noteId=N13d3rcQE9). | [FPTQ's new experiment](https://openreview.net/forum?id=ykhRO1mAg3&noteId=WLKZqfN2tB) moves from 17.02 to 55.60 to 71.53 to 72.48 on LAMBADA. | The last 0.95 concerns the final method. Much of the recovery was available through [granularity and dynamic activation choices](readings/batch-062/ykhRO1mAg3.md). Their individual effects still need separation. |
| [dtJe questioned the surprisingly weak baseline](https://openreview.net/forum?id=mDBsBB1enO&noteId=FRhnJ7e4oN). | [Changing GPTQ calibration from C4 to task-matched examples](https://openreview.net/forum?id=mDBsBB1enO&noteId=gpo2DNKnQ1) takes 60.9 to 63.8 against LLM-QAT at 64.4. | The 3.5-point lead becomes 0.6. [Access to task information](readings/batch-061/mDBsBB1enO.md) has changed. The large gap may still matter for someone who lacks that access. |

These are conditional differences. Reordering the interventions can change how much credit each gets. A competitor given unavailable information is a useful diagnostic but a poor buying recommendation. Report what the practitioner can buy today and which additional privilege would change that choice.

### Even algebraic equivalence can leave an important discovery

An [accepted training paper](readings/batch-021/P5WG3ugXiS.md) faced an especially strong version of this objection. [gXBd](https://openreview.net/forum?id=P5WG3ugXiS&noteId=npkDsCXtCm) reassociated the products to recover an existing correction adapted to the same setting. That weakens priority for the ideal equation. The reviewer [pressed for implementation](https://openreview.net/forum?id=P5WG3ugXiS&noteId=wfr9AtCh3Q) after the initial cost argument.

The [result](https://openreview.net/forum?id=P5WG3ugXiS&noteId=bZly4xt13a) identifies a difference that ideal arithmetic hides. An error source assigned only 8.9% of the residual variance contributes 118.8% of the net push on one outlier statistic because other terms push back. Restarting the same checkpoint and optimizer, increased precision in an auxiliary product still allowed growth. Randomizing the error signs or enforcing the matched computation reversed it over two short windows. [The reviewer raised the score](https://openreview.net/forum?id=P5WG3ugXiS&noteId=4oOuHUTieu).

The reusable test is to find a quantity the ideal algorithms both preserve. Measure its violation in each implementation. Reset the training state before changing just that violation. A large effect of a small signed error can be more informative than a global norm or peak-throughput comparison. Longer-horizon behavior and fully matched kernel costs remain open.

## Decide what must stand alone

Write the central claim twice, once with the benchmark table removed and once with all theoretical language removed. Choose the strongest surviving sentence. Then fill out its row.

| Claim you intend to defend | Smallest persuasive evidence | What still fails to establish it |
|---|---|---|
| A phenomenon exists | Repeatable observation, measurement null and failure boundary | An anecdote selected from many unchecked cases |
| An explanation is correct | Opposing predictions, selective intervention, rescue and negative control | A proxy correlated with size, layer depth or position |
| A method improves decisions | Closest attainable alternative with the same starting point, data and budget | Isolated ablations of every component inside the winning pipeline |
| A system changes what fits or runs | Real resident bytes, competing workload curves and end-to-end timing at matched quality | A peak kernel number attached to a different quality configuration |
| A rule transfers | Frozen decision procedure evaluated on unseen families or tasks, including misses | Fresh tuning on each demonstration |

These are design recommendations drawn from the debates. A reader might accept a useful contribution with less evidence, or ask for a stronger test. Their point is to make the next experiment decide something.

[Research guide](../details/research.md) · [Previous · open needs](demand.md) · [Next · contrarian questions](contrarian.md)
