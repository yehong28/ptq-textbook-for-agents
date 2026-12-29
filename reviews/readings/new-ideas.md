# What was new after the strongest objection?

[Research judgment](../../core/research.md) · [Choosing questions](../taste.md) · [Review confidence](../reviewer-evidence.md) · [All rejection guides](coverage.md)

The original “new ideas” note linked eleven rejected papers. This chapter returns to **every one** of them. Its standard was demanding but practical. Can you explain the idea in one sentence? Does it change a choice the algorithm can make? Does it leave an interesting question behind if the implementation loses? Here we add one further test from the reviews. **What would someone who already knows the closest alternative decide differently?**

There are 299 extracted pages, 38 official reviews and 174 other archived notes behind these examples. Each title opens the full reading, including source links and a separate judgment for every reviewer. The broader sweep includes even papers excluded from the original list. The distinctions below are judgments about what is worth learning. Establishing historical priority would require a different investigation.

## 1. When the teacher and the student disagree, who gets corrected?

**[Beyond Full Imitation](b/L9KtDDbUfr.md).** A teacher moved a probability from .10 to .40 during post-training. A student at .20 has lost some of that movement. A student at .50 has continued it. Treating those two disagreements differently is a new decision available to the training rule. The second student could also be overconfident.

BM7w asked for random help during **decoding**. The paper already had random masks in **training**. Those experiments address different explanations. Of 120 samples, directional decoding recovered seven more correct samples than random help, but only one more than the teacher. The interventions had slightly different frequencies and the samples came from just 30 problems. In the separate training sweep, the largest apparent benefit came as the unmasked alternative deteriorated at high reward strength. A robust correction may be worth having even if the special direction never identifies a superior answer.

**[TIGER-Q](b/PTL1u5Zn05.md).** This uses the difference between two sets of weights to infer which directions to protect when calibration examples are unavailable. Q6Cx questioned why a practitioner could not simply collect 128 samples. The authors distinguished a publisher distributing a checkpoint from a service operator observing real inputs. That is a concrete way to decide whether the constraint is genuine. A promising setting for the publisher still needs a hyperparameter rule chosen without seeing task results.

**[LFQ](batch-043/25B8Se2kH1.md).** Instead of changing which disagreements count, change where they are measured. Pass the final block through its frozen output head. Two reviewers mistakenly thought the head itself was quantized. One also questioned why the supporting ablation had used a different model. The matched Qwen experiment separated two supposed ingredients. On IFEval the head alone moved 69.50 to 71.35 and the extra loss added nothing. On MATH500 the head alone went from 72.6 to 71.4 and the loss then lifted it to 73.4. Even a mistaken account of the method can contain a good request.

**Transfer.** Separate the information used, the point at which it acts and the objective it serves. Compare the real information with a plausible counterfeit of equal strength. For a direction, shuffle signs within magnitude bins. For a task-specific basis, substitute another task's update. For a final readout, shift the same number of optimized blocks one position earlier. A lead over doing nothing cannot choose between these accounts.

## 2. Can an error affect today's answer without becoming tomorrow's state?

**[ReplaySSM](a/8bCJW8E9CL.md).** Retaining a checkpoint and recent inputs lets a model use a cheap state for reads and recalculate updates from a better copy. The mean GPQA loss drops from 13.05 to 2.36 points under the reported split. This is strong evidence for a distinction between reading and feeding back an approximation. Whether it speeds deployment is a different question. The main speed tests used FP32 state. Batch-one ratios were 0.96–0.99× against 1.20–1.47× at batch 256. And a very long input followed by a short answer can exercise the rounded recurrence only a handful of times. Count the events alleged to cause damage before calling an example difficult.

**[NormFix](b/HOyAPHHe3q.md).** Here the state update itself changes when a supposedly unit key has squared norm s. The familiar normalized update can fix the local multiplier. The diagnosis earns separate credit. Reviewer 2MhC asked to fuse the rival correction too. Its overhead fell from 7.4% to 4.0%, close to 3.6% for the proposed fix. Now the interesting comparison concerns what gets written. Two repairs can have the same erase term and different write magnitudes. Local overshoot, propagation through a decaying system and damage to a task are three different outcomes.

**Transfer.** Take one clean state. Corrupt just the current read, just the saved state, or just the update. Let the following steps run cleanly. Then repeat the disturbance and compare to a fresh disturbance on every step with the same immediate effect. The [accepted recursion study](batch-020/9fAgUx2f15.md) illustrates why both experiments are needed. Under different corruption schedules, practically equal final distances accompanied 83.9% and 12.9% solved. A scalar endpoint missed the history that produced it.

## 3. When is an individually good change a bad next change?

**[Beyond Shadow Weights](c/VQXQTBmP5X.md).** Moving a floating parameter less often changes the probability of a code jump. It need not shrink the jump when it occurs. This observation survives even if conventional training ties a new optimizer. The reviewers pulled apart three questions. Did the methods start with the same codes? Did they make the same number of jumps? Did a familiar stochastic update already save the memory? With a matched GPTQ start, ordinary training reached C4 loss 3.291 against 3.297 on the small Qwen example. A useful theory of jumps remains. Universal optimizer superiority does not follow.

**[Contextual Utility](c/W7ENwItdpD.md).** The sum of measured benefits from 134 individual changes would drive a nonnegative divergence below zero. Even exact single changes can therefore lead the search astray. Reviewer wMgF predicted that optimizing the sum would actively select overlapping benefits. The selected residual was 17.2 times the mean absolute residual for random sets of the same size. Yet a floor at zero explained much of it. A monotone recalibration can fit better while recommending exactly the same winners. Look at close choices where two rules disagree and ask what the extra measurement buys there.

**Transfer.** Log attempted moves, accepted moves, and the value of each move after the others have been made. Matching the average count does not match the locations. Matching the average prediction error does not match the chosen set. A useful comparison hands every optimizer the same initial state, the same budget and a fresh judge for the returned candidate.

## 4. What is the unit of a decision?

**[BMoEQ](c/c3FJN8d9Wz.md).** Multiply each candidate expert's score by the same positive token norm. As kcYr recognized, no expert can overtake another for that token. What can change is how many cross a common threshold. At 50% reduced precision, fixed top-k gave perplexity 12.09 versus 12.11 for the norm rule. At 87.5% the norm rule beat routing alone, 14.63 versus 15.17. The idea worth preserving is the freedom to move budget **between tokens**. Verify it by holding within-token order fixed.

**[Config-Owen](d/nVAjpjQ5y1.md).** Here the unknown is whether three projection precisions should be valued together. A reviewer asked which combinations the solver actually selected. The offered frequency table was simulated. Another obtained a correlation of 0.861 between predicted and measured rankings across 40 allocations at one budget. Seven of the ten best were shared. Neither fact tells us how costly the final selection was.

**Transfer.** Write a pair of inputs where the new policy can make different decisions and the old one is forced to make the same decision. Log how often such pairs occur. Force the old constraint back on with equal total resources. If quality survives, any benefit likely comes from somewhere else in the pipeline.

## 5. How much credit should a diagnosis get?

**[PatternKV](batch-051/mzLJ1XVNNj.md).** Reviewer 2ewL asked how often the learned representation is actually used. Increasing reported value-pattern use from 94.72% to 97.17% coincides with GSM8K falling from 76.87 to 10.01. This makes the escape route look indispensable. A different comparison in Table 3 gives 74.60 with value patterns disabled versus 75.58 with gating. The gate prevents a disaster the method can create. The benefit of introducing the method is much smaller. Keep the two comparisons separate because they come from different tests.

**[The Super Weight](a/0Ag8FQ5Rr3.md).** Earlier methods already protected unusually important values. Reviewer zzW7 still raised the rating for identifying a possible cause of an activation. DNuv asked for magnitude controls within the affected layer. On Llama-7B deleting one candidate takes perplexity from 5.67 to 1,211.11. Deleting 7,000 other large weights gives 6.08. Restoring the associated activation with the weight still absent gives 720.57. The first result supports dependence. The last result limits how much of the mechanism the identified activation can explain.

**Transfer.** First ask how much harm the proposed safeguard prevents inside its own method. Then ask how much it improves on the best system that never needed it. For a causal claim, remove the suspected source and independently restore its purported mediator. A dramatic failure coupled with a weak rescue is a reason to keep investigating.

## Which conclusions depend on trusting a reviewer?

Of the 38 reports, 30 contain a consequential observation. The [stricter reading rule](../reviewer-evidence.md) leaves 17 reports across ten papers. ReplaySSM loses every reviewer under this rule. Its experiment still separates cheap reads from damaged recurrence. The claim that specialists broadly expect a particular serving crossover deserves much less confidence. The same distinction applies to all eleven cases. The new idea can be a choice, a diagnosis, or a way of separating explanations. Measure demand for it separately from whether it works.

Try this exercise with an unfamiliar submission. Write a prediction you can make using the nearest existing idea. Give the new idea the same data, budget and implementation advantages. Find an input where the predictions diverge, estimate how often that input occurs, and specify what you would keep if the old idea won. This last sentence is often the most valuable paragraph of the review.
