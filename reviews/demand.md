# 4 · What do reviewers keep wishing someone could tell them?

Imagine two papers both receive requests for another model. One reader wants to know if the sign of an effect transfers. Another needs a rule for deciding **before spending the compute** which recipe to run. A benchmark on the extra model can answer the first question and leave the second untouched. The missing research contribution is often the decision for which the experiment was requested.

I used the [survey of reviewer questions](screen.md) to find candidate threads, then looked for the same decision in different settings. Each section below ties at least two submissions together. These are recurring requests in this sample. Whether practitioners would pay for an answer is a separate question.

Two checks prevent overcounting. In the [cross-year comparisons](paired-readings.md), a repeated experiment is one observation even if different panels interpret it. In the [overlap check](reviewer-evidence.md#when-two-reports-use-the-same-words), a benchmark request appears three times in two reports. Count the argument once when evaluating how many distinct reasons support a test.

## 1. Can I tell in advance which recipe will win?

In 2026 a [GEMQ reviewer](https://openreview.net/forum?id=wAc718O8UM&noteId=Pxrj6UMDOj) wanted a mathematical way to tell whether a bit budget justified progressive updates. In 2027 a [CurveTQ reviewer](https://openreview.net/forum?id=5n4xeaG7bM&noteId=9xslH7Cild) wanted a measurable property that picks between native weighting and rotation.

The [GEMQ authors](https://openreview.net/forum?id=wAc718O8UM&noteId=4zFS8ZWJNO) give a rare direct answer. The budget alone cannot tell them in advance. Before final router tuning, progressive estimates buy 0.29, 0.49 and 1.63 points on Mixtral as the budget falls from 2.5 through 2 to 1.5 bits. On DeepSeekV2-Lite the gains are 0.11, 0.32 and 0.34. Suppose half a point pays for the extra step. A rule that turns it on below two bits makes the right choice on Mixtral and buys too little on DeepSeek. That threshold is an illustrative preference. Real users would need the extra cost and the gains **after** final tuning. [What the router controls establish](readings/d/wAc718O8UM.md)

The [CurveTQ response](https://openreview.net/forum?id=5n4xeaG7bM&noteId=XT0A0sTEo3) contains a particularly useful admission. Across matrices, a statistic had Spearman correlations of 0.67–0.99 with the benefit of weighting over unweighted search. Across models, the authors lacked a reliable predictor of whether weighting beats rotation. In fact, the rotated search led by 0.07–1.10 points on all six reported checkpoints. Native weighting instead offered a decoder without the extra transform. A proxy for improvement over a weak option may miss precisely what separates two good ones.

**What would answer both readers?** Given two recipes A and B, predict the signed difference between them from information available before the expensive step. Evaluate on a held-out architecture. Compare the total cost and lost quality of always A, always B, the predictor, and trying both. If one recipe always wins within the deployment tolerance, recommend the constant policy. A choice rule needs consequential reversals to exploit.

## 2. How much does choosing the wrong candidate cost?

A [Config-Owen reviewer](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=B6En9XidXR) asked whether summing expert utilities predicts the final mixed model. A [Compress Locally reviewer](https://openreview.net/forum?id=34VlQmtqkM&noteId=Op6yJ0iP92) explicitly asked for prospective selection regret and cost under matched caching. The latter is a useful standard for the former.

The [first response](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=sQ8cG9zdOM) reports rank correlation 0.861 and seven common top-ten entries among 40 configurations at 2.30 bits. The [second](https://openreview.net/forum?id=34VlQmtqkM&noteId=328d9G7XcR) chose a configuration before compressed-model evaluation, reporting 69.12% versus 66.11% for evolutionary search at similar wall time. Its zero regret was measured against the best **measured** candidate. The space contained billions of possibilities.

[Another reviewer](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=ZojTqRKs5o) asked a more basic question. Did the chosen model even use the new options? Config-Owen allows three matrices inside each expert to have different bit widths. If every expert ends up entirely low or entirely high, the extra choices went unused. The [authors' allocation table](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=dTwLG1bTXC) labels its frequencies and correlations as simulated. That illustrates what to measure. Only the saved allocation could tell us how often the real optimizer split an expert. [Full discussion and the algebra of this test](readings/d/nVAjpjQ5y1.md)

**A reusable benchmark.** Provide the same cache, candidate set and validation budget to every search procedure. Hide test labels. Report the best measured quality minus the selected quality, the number of models materialized, and preprocessing cost. Include deliberately near-tied alternatives. Global rank correlation can be excellent while all important decisions are wrong. Repeat for a second requested budget to expose what search work can actually be reused.

## 3. What exactly survives a change of calibration data?

A [UniQL reviewer in 2026](https://openreview.net/forum?id=iOGu4wtDTF&noteId=Z0gPddUpja) asked about the choice of data. A [CAPQuant reviewer](https://openreview.net/forum?id=0AcdxhyVou&noteId=KgcVtGw6XV) separated the stability of the ordering from the improvement in accuracy. A [TAQI reviewer](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=CBcHpTnDtg) asked whether the very same backbone could serve another task.

These are three standards of reuse. [CAPQuant's authors](https://openreview.net/forum?id=0AcdxhyVou&noteId=xSbyeo9gxd) report better five-seed mean perplexity than contiguous grouping across their comparisons. The [detailed response](https://openreview.net/forum?id=0AcdxhyVou&noteId=CSvRKJBVmt) measures grouping stability too. Adjusted Rand index is 1 for identical partitions and about 0 for chance agreement. It was only 0.03–0.15 across two-window seeds and 0.16–0.32 between the 8- and 64-window partitions. Different channel groupings can deliver similar perplexity. These results support stability of the measured benefit, while providing little reason to treat one fitted grouping as uniquely important. The [TAQI transfer experiment](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=nYa4x2aV2i) fixed the two-bit Qwen3.5-0.8B backbone and trained a new adapter. On TAT-QA, F1 scores were 45.150 after MedQA initialization and 44.586 after QASPER, against 48.190 for task-specific initialization.

**Minimal experiment.** Build twice from different draws of one domain and once from a second domain. Cross-evaluate the three artifacts on both domains. Save the selected indices. Report variation in quality, overlap of decisions and loss from reusing an artifact separately. Low overlap with equal quality can mean many equivalent solutions. If the same solution must be shipped to many users, test that frozen artifact explicitly.

## 4. What does eliminating a resource actually buy?

A [SoloQ reviewer](https://openreview.net/forum?id=QPdhwnOh9a&noteId=wLkTgcWJUJ) asked what eliminating calibration buys beyond sample collection. A [reviewer of data-free prompting](https://openreview.net/forum?id=28zRRzqKQA&noteId=DQlSVcQaXL) asked where three tuning decisions came from without validation data. A [TIGER-Q reviewer](https://openreview.net/forum?id=PTL1u5Zn05&noteId=UmMY0uc0um) doubted that lack of data was a binding constraint at all.

In [SoloQ's controlled reply](https://openreview.net/forum?id=QPdhwnOh9a&noteId=uIOSPvN7Yr), increasing stratified GPTQ calibration from 32 to 512 sequences on Fast-dLLM v2 increased GSM8K from 74.00 to 76.80 while IFEval moved from 48.98 to 48.80. The data distribution and the objective matter alongside sample count.

**Better deliverable.** Draw separate resource curves for zero target data, a tiny generic set and a tiny in-domain set. Record whether the base checkpoint, a second model, task labels, held-out validation or preselected constants were used. On a 100 GB–1 TB job, even acquiring another full checkpoint can change the value of a data-free method. Record bytes transferred alongside GPU time. Name the user for whom the constraint actually binds.

## 5. Where does nominal compression become usable capacity?

[ThriftAttention's reviewer](https://openreview.net/forum?id=8LqHKWRyvw&noteId=UeNTKUr6dU) wanted to know what two caches do to batch capacity at fixed GPU memory. [SealKV's reviewer](https://openreview.net/forum?id=6ge2NdeE7W&noteId=ZI9SZBc8Jh) asked about heterogeneous arrivals. [FLASHLight's reviewer](https://openreview.net/forum?id=LoTA2X1BKF&noteId=nrL42tIRwW) asked when native low-bit execution beats the existing weight-only backend.

Two distinct effects can produce a crossover. The [SealKV reply](https://openreview.net/forum?id=6ge2NdeE7W&noteId=ghkpQ69DtQ) reports median time to first token of 35.7 s for BF16 versus 1.75 s for SealKV on H200 with 150 requests arriving at 0.5 requests per second on average. The authors describe queuing when BF16 cannot keep up. This ratio cannot be applied to single-request compute. In [FLASHLight](https://openreview.net/forum?id=LoTA2X1BKF&noteId=OsjFBnmGvu), a kernel change on the same checkpoint moved batch-one throughput from 697.0 to 781.8 tokens/s while the comparator moved from 710.0 to 772.8. The order reversed.

**What to report.** Fix the hardware and quality floor. First hold concurrency fixed to measure work per request. Then hold memory and arrivals fixed to measure usable capacity. Sweep the arrival rate around saturation and report queueing, service time, tail latency and failures separately. A very real capacity win might vanish at low traffic. That boundary is the answer.

## 6. Who gets harmed by a small average change?

A [Butterfly Effect reviewer](https://openreview.net/forum?id=5oSJKHhm1N&noteId=zHivd1xitF) asked how often divergent text remained successful. A [Rescue Vector reviewer](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=AIYcTSzd9R) requested both directions of change. A [μ-Zero reviewer](https://openreview.net/forum?id=CQDc2CcjFm&noteId=FL1M7XP7hQ) asked for uncertainty at the problem level.

For Qwen2.5-3B-Instruct, the [paired reply](https://openreview.net/forum?id=5oSJKHhm1N&noteId=bLLQNlz0Yt) gives percentages from which we can reconstruct the integer counts below. They compare GPTQ W4 with full precision.

| Test | Both pass | Full precision only | W4 only | Neither | Net W4 |
|---|---:|---:|---:|---:|---:|
| IFEval | 255 | 64 | 59 | 163 | −5 |
| HumanEval | 89 | 34 | 7 | 34 | −27 |

A five-answer net loss hides 123 changes in success status. On the other task, losses dominate. In a different comparison, [Rescue Vector's authors](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=cVcfwoKU24) report 322 repairs and 211 regressions relative to unsteered FP4. A [μ-Zero response](https://openreview.net/forum?id=CQDc2CcjFm&noteId=8lF18vZqCF) resamples 30 AIME problems instead of treating the 360 generated responses as independent problems.

Give one repair a value of 1 and one regression a cost of c. Rescue Vector's net benefit on those examples is 322 − 211c. It turns negative above **1.53**. Even this threshold varies by workload. On StrategyQA it is 58/49 ≈ 1.18, while on ARC-Challenge it is 63/20 = 3.15. At a cost of two, the aggregate and StrategyQA favor leaving the model alone, while ARC-Challenge favors intervention.

Before assigning a cause, check how often an unchanged baseline flips. A [later Rescue Vector reply](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=uw8DqBdAUH) attributes flips to generation seeds alone. [The manuscript and discussion](readings/a/9RG3pdm8Zw.md) leave this unresolved. Appendix A specifies greedy decoding without sampling and says the data seed affects sampling and ordering. Repeat with identical example IDs, order, batch shape and decoding flags before interpreting the reported flips as ordinary generation variability.

**Missing measurement.** Which apparent rescues recur across seeds, equivalent prompts and quantization builds? Save item IDs and raw outputs. Compare against the changes between two runs of the same precision. Estimate the fraction that repeats on independent draws. A stable gain on one kind of input calls for a different intervention from instability on ambiguous questions. See [paired evaluation](../details/evaluation.md).

### What if an answer must also be usable?

[Reviewer 1hQe](https://openreview.net/forum?id=TzQfv3ingA&noteId=RLKPPI8XpN) asked for before-and-after responses to the **same questions**, restricted to answers that stayed right. That is stronger evidence about lost formatting than comparing two populations of correct outputs. We can still recover joint success from [the submitted Table 7](https://openreview.net/pdf?id=TzQfv3ingA#page=16).

| Phi-3 Mini, 3,150 generations at each precision | FP16 | q4_K_M |
|---|---:|---:|
| Answer judged correct | 34.4% | 37.3% |
| Passed the one-line format check | 338 | 174 |
| Accuracy among those passes | 34.3% | 44.8% |
| Both correct and compliant, reconstructed | **116** | **78** |
| Both as a fraction of all generations | **3.68%** | **2.48%** |

The denominators and rounded percentages admit exactly those integer counts. Both accuracy measures improve while the number of usable answers falls. The math cannot tell us which previously correct answers changed their format. For that, cross the four states at full precision with the same four after compression. Retain item IDs for resampling because 21 prompt and temperature combinations reuse each question.

Even the word *usable* depends on the consumer. The [format check](https://openreview.net/pdf?id=TzQfv3ingA#page=15) accepts an explanation appended on the same line, and [TVQe](https://openreview.net/forum?id=TzQfv3ingA&noteId=XwCG0IFpEu) asks whether the model received the system instruction at all. The paper flags this check as outstanding. For a service, pass the original text through the actual parser. For an instruction-following claim, inspect the rendered inputs, change where the instruction appears and vary which constraints apply. [What this study can establish](readings/batch-004/TzQfv3ingA.md)

## 7. Does the intervention need to know what is happening?

In ACU-RL, [one reviewer](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=XjK8JBx8lF), [a second](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=qTh0oNTXCO) and [a third](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=Ksx57DBJmx) ask for separate tests of two responses to instability and transfer of those responses to existing algorithms. This is one observation about demand. All three read a paper whose main ablation enables both responses together. Even with fully independent reviewers, the same conspicuous gap can generate the same question.

The portable question is more interesting. A controller changes **what happens**, **how much** and **when**. A comparison with no intervention changes all three. The [submission and reviews](readings/batch-032/AXq5Lx2rOG.md) give a concrete control problem. Shrinking updates and adding a drift penalty together stabilize one interval, but the average improvement over ordinary correction depends on one benchmark. Removing that benchmark changes a 1.86-point mean win to a 0.44-point mean loss. The [chair](https://openreview.net/forum?id=AXq5Lx2rOG&noteId=jYZ4g22wNe) reports no rebuttal.

Before collecting more workloads, compare these rivals.

| Rival | What it can explain |
|---|---|
| Constant intervention matched on cumulative dose | The amount was sufficient. |
| A schedule learned on other runs, matched by training step | Ordinary phase changes were predictable without a diagnostic. |
| The same feedback rule attached to the strongest existing method | The rule travels independently of the new base algorithm. |
| Feedback with one actuator at a time | A cheaper intervention may already suffice. |

Match actual exposure after clipping, abstention and caps. Applying identical settings to two trajectories need not create identical exposure. In a cache policy, repeat this exercise with the number of refreshes. In a search algorithm, use the number of full evaluations. In each case the decisive outcome is whether the diagnostic buys a better decision **at the same cost**.

## 8. What would make an operator switch?

A request for fair comparison often hides a demand for help with a choice. Several reviewers of accepted papers made this especially clear. Consider three different choices an operator might face.

**I can already afford the expensive option.** In [ApexQuant](readings/batch-018/mte3AkyV9U.md), two separately stored artifacts take 21.76 ms versus 13.95 ms for a mixed batch with a shared representation in a linear-layer benchmark. [PAgs](https://openreview.net/forum?id=mte3AkyV9U&noteId=ZFQepg5DVW) noticed the all-premium option. Its time is 14.02 ms. Before implementing a precision policy, run every request at the highest available tier. [The authors acknowledge](https://openreview.net/forum?id=mte3AkyV9U&noteId=f8dQzLyCAD) why one would choose that when it fits. The remaining case concerns settings where a tier genuinely cannot be served. Measure how often those settings arise.

**I can store extra parameters but cannot afford to activate them all.** In [DyMPQ](readings/batch-020/LLnTvYzOq0.md), a dynamic method selects among six stored groups of 128 channels. A static baseline with 128 channels matches active width. A static baseline using all 768 matches storage. The [equal-storage comparison](https://openreview.net/forum?id=LLnTvYzOq0&noteId=3J2Du0Fho2) shrinks the Base quality lead from 2.26 to 0.52 points while making the static linear layers 22% slower. On Turbo the static option edges ahead in quality at a 9% latency premium for those layers. Ask for both constraints, then measure end-to-end time at the requested operating point.

**I need the same answer for each request.** [HorizonKV](readings/batch-020/FMWoUsitKJ.md) and plain HeatKV can obtain the same FID of 2.71 at different allowances. On [5,000 matched pairs](https://openreview.net/forum?id=FMWoUsitKJ&noteId=P5v8CjUoC6), HeatKV is closer by LPIPS on 86.88%. A different experiment answers a different question. [SaJD](https://openreview.net/forum?id=FMWoUsitKJ&noteId=Ksyk8puhNa) requested a stronger control. Once the two ranking rules share the same three states, solver, prefix, examples, codec and bytes, [the proposed ranking](https://openreview.net/forum?id=FMWoUsitKJ&noteId=Iad5SUxnW3) improves LPIPS from 0.199 to 0.118 at 1% history. [Batch-one timings](https://openreview.net/forum?id=FMWoUsitKJ&noteId=tEtUFt7KXW) differ by a millisecond. This is considerably better evidence for the ranking rule than the headline comparison.

A research group can make its next result more useful by recording the fallback available to each user, the first constraint that binds and the unit of quality that matters. Reviews motivate these measurements. They cannot tell us how many paying users have each constraint.

## How I would prioritize these requests

For expensive PTQ jobs, I would first pursue advance prediction and regret. Together they force a test of whether any decision can be improved before paying to read or rebuild the whole model. For a broadly useful measurement project, I would choose artifact reuse and paired reliability. They require preserving outputs we already generate. For serving research, I would want the capacity experiment before training a new quantizer. These priorities are judgments about research leverage. The submission counts measure reviewer language only.

[Research guide](../details/research.md) · [Previous · cheap tests](kill-tests.md) · [Next · contribution standards](contributions.md)
