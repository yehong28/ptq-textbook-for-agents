# What changed when the same idea came back?

[Research guide](../core/research.md) · [Review evidence](reviewer-evidence.md) · [Title pairs](readings/same-title.tsv) · [Passage overlaps](readings/overlap.tsv)

A repeated paper offers a way to check what a second set of readers does with roughly the same idea. A new review can identify a real omission even when an older rebuttal addressed it. It can also ask the old question again because the new manuscript drops the answer. **Check the versions before counting independent demand.**

We looked for all pairs from different years in the 2,020 forums with the same title after lowercasing and retaining English letters and digits, and a rejection in at least one year. There are eight pairs, including five from 2026 and 2027. The [screen](readings/overlap.py) misses renamed work and cannot establish author identity. Each comparison below checks the substantive overlap separately. An acceptance after a rejection cannot tell us which change mattered. A different panel, a changing field and different accessible replies are alternative explanations.

## A better comparator can shrink an effect without making the system useless

[Panorama, 2026](readings/batch-044/D60hnNQl0Z.md) and [PANORAMA, 2027](readings/batch-009/B6oc904vwC.md) share an idea. Stop scoring a search candidate as soon as a lower bound exceeds the current cutoff. Order the coordinates so that many candidates can be dismissed early. The first paper learned a rotation on top of PCA. The second uses PCA and includes a separate scorer for binary codes.

In 2026 [6PQd](https://openreview.net/forum?id=D60hnNQl0Z&noteId=jMqJsQ030t) could see the whole system getting faster and still wanted to know how much came from the bound. In 2027 [5QTo](https://openreview.net/forum?id=B6oc904vwC&noteId=4OAFoVlenR) describes the missing control precisely. Keep the same ordering, stream of candidates, checkpoints, layout and implementation. Remove just the term accounting for the remaining coordinates. That term is the square of the difference between two norms. The [reply](https://openreview.net/forum?id=B6oc904vwC&noteId=o4W0jHdK0W) reports median norm ratios of 1.00–1.02. The term saves only 0.5–2% of coordinate work in strict mode, with speed factors of 1.006–1.026. This measurement can coexist with much larger gains over a pointwise implementation.

Now follow the cost question separately. A [2026 correction](https://openreview.net/forum?id=D60hnNQl0Z&noteId=1uhfRBtJ3f) repairs a 100-fold mistake in charging for the rotation. The [2027 measurements](https://openreview.net/forum?id=B6oc904vwC&noteId=pdItVkFjCo) put one Ada query at 38 microseconds batched and 300 microseconds individually. Correct units are only the first step. Specify which batch the application can actually supply.

**General test.** Put the familiar algorithm in the proposed system's fastest implementation. If it catches up, report which implementation decision mattered. If the gap survives, change the data statistic the new term uses and predict when it vanishes.

## Read the previous rebuttal before concluding that a control never existed

[AMS-Quant, 2026](readings/batch-043/4vXNp4wujY.md) and [2027](readings/batch-013/dZVIGLXkqO.md) share all four original model blocks of accuracy data in Table 2. One mantissa bit is shared across several weights. The later paper adds a fifth model, clarifies the bit choice and reports more kernel detail. Several useful measurements survive only in the older discussion.

| Question | What the earlier record contains | What remains for the later claim |
|---|---|---|
| How much of a fast kernel reaches decoding? | In a [shorter stack](https://openreview.net/forum?id=4vXNp4wujY&noteId=7uBRi9aIeH) with the same layer shapes, the 4.25-bit speedup on the 8B proxy falls from 1.70× at batch one to 1.22× at eight. | The later 3.30× peak describes a memory-bound projection. The proxy and a full serving run answer different questions. |
| Does sharing outperform an existing format at equal cost? | [5aq1](https://openreview.net/forum?id=4vXNp4wujY&noteId=9sNSxnlXvx) prompted a [microscaling comparison](https://openreview.net/forum?id=4vXNp4wujY&noteId=Nr1d3Zh1kU). Four bits plus eight scale bits per 32 values gives 4.25. The reported alternatives used 4.5 and 5.33. | [UxKM](https://openreview.net/forum?id=dZVIGLXkqO&noteId=lXuzm9R3ac) still needs an equal-storage test. Include scales on both sides. |
| Does the encoder use its own format well? | The encoder fixes high bits before deciding on a common low bit. | [JbTQ](https://openreview.net/forum?id=dZVIGLXkqO&noteId=gE3PcAnenj) identifies a better comparison. Re-round each weight on each permitted grid, then pick a grid for the group. [6cNC](https://openreview.net/forum?id=dZVIGLXkqO&noteId=cYmXkVij7J) adds a separate question about correlated inputs. |

The [later chair](https://openreview.net/forum?id=dZVIGLXkqO&noteId=vETQeH7IsY) sees too narrow an accuracy baseline. Some comparisons exist in the [earlier reply](https://openreview.net/forum?id=4vXNp4wujY&noteId=SMnjYuM87R) and still leave rates unmatched. A strong review separates an absent result in this version from a missing experiment across all available versions.

## Repeated objections can name different costs

[ASAF, 2026](readings/batch-049/erGq3kjCmy.md) and [2027](readings/batch-012/Ydv8uEEheu.md) optimize sparsity across groups of consecutive layers. The [2026 chair](https://openreview.net/forum?id=erGq3kjCmy&noteId=JQxSnuH0lh) raised a procedural issue involving [another document](readings/batch-091/h17M5TP0Sg.md). Keep that decision out of any argument about the technical merit of this idea. The third forum has an ASAF PDF and reviews of an N:M method. No judgment about reviewer diligence follows from that mismatch.

A [2026 reviewer](https://openreview.net/forum?id=erGq3kjCmy&noteId=nMCEhCFada) asks for a search-time-matched heuristic and end-to-end performance. The [separate supplement](https://openreview.net/attachment?id=erGq3kjCmy&name=supplementary_material#page=27) already identifies the 3.63× result as one block during prefill. Against the quantized baseline the increment is about 6–8%. At 80 layers and 29 possible sparsities, exhaustive profiling of every contiguous span means 93,960 settings. If every setting gets all 640 examples, a [reported 2.6 GPU-hours](https://openreview.net/forum?id=erGq3kjCmy&noteId=AnaUqe3pfy) would allow 0.156 ms per example per setting. That is an implied workload, conditional on no shortcuts.

The [2027 questions](https://openreview.net/forum?id=Ydv8uEEheu&noteId=je5Zs268pi) put the table-building work in focus. A [later cost estimate](https://openreview.net/forum?id=Ydv8uEEheu&noteId=vOPlGHFit1) counts 68,420 GPU-hours in one full-forward scenario. Do not divide the estimate by the earlier timing. First resolve which cells were measured, how many examples each received, what was reused, and whether one number covers only the search over a precomputed table. [The other crucial control](https://openreview.net/forum?id=Ydv8uEEheu&noteId=BT7l77MTGA) removes a group-count dimension from the simpler search. Much of the apparent advantage then disappears.

**General test.** Price producing the optimization inputs, solving the optimization, and executing the resulting model separately. A saving on one of those lines says nothing about the other two.

## When the task changes, carry forward the question that remains answerable

[Simplex vertices, 2026](readings/batch-045/Ia0EZQgalH.md) and [2027](readings/batch-041/twWzyI8ALZ.md) both bring soft assignments close to each one-hot code. All assignments could be uniform, or each assignment could be sharp with codes evenly used. Both would maximize entropy of the average assignment. The [earlier response](https://openreview.net/forum?id=Ia0EZQgalH&noteId=Ee5gD8pR4Y) supplies a useful distinction. For 1,024 codes, the 75th percentile of individual perplexity is 910.40 with a mean-perplexity objective and 1.18 with one local neighbor and cross-entropy.

The [earlier chair](https://openreview.net/forum?id=Ia0EZQgalH&noteId=PoiaEnjSzQ) wanted downstream evidence, including the usefulness of learned representations. The later submission concentrates on images. [8VZU](https://openreview.net/forum?id=twWzyI8ALZ&noteId=c5PNXKHrKi) asks for an objective that rewards both sharpness and broad usage under the same implementation. [Dual entropy](https://openreview.net/forum?id=twWzyI8ALZ&noteId=Xju3FNibUz) reportedly fixes both proxy metrics too. The [later chair](https://openreview.net/forum?id=twWzyI8ALZ&noteId=xrq75ez51O) sets aside a demand for five codebook sizes and asks for functioning alternatives. The chair discloses help preparing the synthesis. The direct reports and experiments can be checked separately.

One goal survives both cycles. At fixed total rate, count convergence failures, then compare the downstream quality of successful runs. If grouping raises the storage from 10 to 80 bits per position, the comparison cannot isolate the loss. If a baseline collapses on almost every seed, report that risk separately from quality conditional on training success.

## What survives if every number is exactly representable?

[Binary Hyperbolic Embeddings, 2024](readings/batch-059/7QncaLObzi.md) and [2025](readings/batch-055/KmdwGYbMv0.md) both seek fast retrieval with compact codes. A first reader [questions the sign convention](https://openreview.net/forum?id=7QncaLObzi&noteId=9QaqT8Gj25). Another [asks for approximation bounds](https://openreview.net/forum?id=7QncaLObzi&noteId=QMbCiNjy4Q). The later manuscript clarifies the convention, adds conditions for ranking equivalence and changes the weights on individual bit planes. The question about the actual code survives.

Consider a unit disk with three bits per coordinate. An integer k represents (2k−7)/7. Take query (3,2) and candidates (4,2) and (2,3). Both candidates have squared radius 10/49, so radial normalization cannot change their relative order. Their squared distances to the query are 4/49 and 8/49. The first is closer. But changing 3 to 4 flips every bit, while swapping 2 and 3 flips just the low bit twice.

| Score minimized | First | Second | Winner |
|---|---:|---:|---|
| Squared distance on the decoded grid | 4/49 | 8/49 | First |
| Weighted bit mismatches, weights 1, 2, 4 | 7 | 2 | Second |
| Weighted bit mismatches, weights 1, 4, 16 | 21 | 2 | Second |

This is our check, with zero rounding error. An identity about an ideal encoding cannot settle what the code does. Both candidates could share a class, leaving label precision untouched. Count rank reversals and relevance separately.

The [later discussion](https://openreview.net/forum?id=KmdwGYbMv0&noteId=roiz9nXKo0) supplies an equally cheap check of the systems comparison. One cached FP16 norm costs two bytes per item. The [final answer](https://openreview.net/forum?id=KmdwGYbMv0&noteId=z06tBGBwkI) prices an entire vector. Before claiming that simplifying the old method would erase the space saving, write down how many actual scalars the shortcut stores.

## A result can survive the better baseline and still need a different explanation

[Robust Training, 2025](readings/batch-057/i880EAXJ2x.md) proposes to shrink the regression slope used to decode each block of quantized numbers. At one bit an intervention can be valuable simply because it lets training finish. [gmQa](https://openreview.net/forum?id=i880EAXJ2x&noteId=o97WeS2kn0) counts only one external comparison at the hardest setting. Look at the regularization sweep. No penalty leads to an undefined result, 0.01 gives translation quality of 21.42 BLEU and 1 gives 5.83. A procedure that converges to the block mean can throw away almost all the useful signal.

The [2026 poster](readings/batch-072/e6nZrzSccj.md) adds trajectories and a larger language-model study. Then [BVSw](https://openreview.net/forum?id=e6nZrzSccj&noteId=HokCsxLliA) asks whether one side of the comparison alone enjoys an affine grid. [Removing the offset](https://openreview.net/forum?id=e6nZrzSccj&noteId=w4emDhdBd5) still gives validation loss near 2.1 on Shakespeare versus above 5 for the linear straight-through baseline. Restoring the offset brings it to roughly 1.9. The [chair](https://openreview.net/forum?id=e6nZrzSccj&noteId=3N6MRbIvmu) specifically credits this comparison. That is stronger evidence about what the chair valued than the decision on its own.

But [w4VP](https://openreview.net/forum?id=i880EAXJ2x&noteId=pFCTBcmPqy) in 2025 and [Rrwh](https://openreview.net/forum?id=e6nZrzSccj&noteId=KCk9p2C7Md) in 2026 point to a second issue. Both implementations detach the rounding residual. The code still uses a straight-through derivative at rounding. Fitting the reconstruction changes what happens around that step. To identify which part of the improvement comes from gradients, keep the forward outputs identical and turn gradients through the fit on and off. Report the fraction of runs that finish and loss conditional on finishing.

One small repair is independently verifiable. A group of four weights with one signed nonzero needs two bits for its location and one for its sign. The later paper includes the sign, moving the cost from 0.50 to 0.75 bits per weight before scales.

For a worked example outside this pair, see the [logic-gate study](readings/batch-036/Xra0cAevjO.md). A [reviewer](https://openreview.net/forum?id=Xra0cAevjO&noteId=AvxBM20a7i) elicited a [hybrid experiment](https://openreview.net/forum?id=Xra0cAevjO&noteId=x0eI0GY92l) that used the new forward values with the old gradient. On CIFAR-10, 2.48 of the 2.93 points appeared on changing the derivative at fixed forward computation. On MNIST the same fraction was one half. This is what a convincing answer to the attribution question can look like.

## PRISM | What changes when the guarantee has to be paid for?

The [2024 rejection](readings/batch-062/y5e9fvvBUz.md) and [2025 poster](readings/batch-075/B9kUJuWrYC.md) share the signed random generator, feature matching and stochastic masking. [pni9](https://openreview.net/forum?id=y5e9fvvBUz&noteId=prxAthH82B) asks what FedPM left to invent. [xZ6u](https://openreview.net/forum?id=y5e9fvvBUz&noteId=NylCIkPhUQ) asks which part protects data when the sampling probabilities depend on the data themselves. The second objection changes how to read the first. An application of an existing method can be new if it meets an additional constraint. That constraint has to be active when utility is measured.

In the first discussion, [adding noise](https://openreview.net/forum?id=y5e9fvvBUz&noteId=CHqNRaUkac) and [reporting ε = 9.8](https://openreview.net/forum?id=y5e9fvvBUz&noteId=6y8bKKcdzd) puts the IID MNIST FID at 59.45. The attractive 8.78 comes from a different setting. Lower is better. The poster distinguishes the two settings, credits the inherited mechanism and adds an adaptive server update. Removing just the update now leaves a meaningful baseline. The printed pseudocode still merits a check of which variable is sampled. Neither decision verifies the accounting.

[NWco](https://openreview.net/forum?id=B9kUJuWrYC&noteId=46XKECH6dr) then asks what the update solves. A general improvement would help on both homogeneous and heterogeneous data. A specific remedy for heterogeneity should cut the *extra* cost of differing client distributions. Subtract the improvements. On MNIST, the reduction in FID is 15.42 with heterogeneous clients versus 21.26 with homogeneous ones. That difference of −5.84 goes against the [general explanation](https://openreview.net/forum?id=B9kUJuWrYC&noteId=yZOi2teLxD), although two other datasets support it. Keep the update and qualify the mechanism. Whenever the motivation says “especially under X,” put this difference in the main table.

## LoPRo | Which result survives a new explanation?

Follow the same four numbers through the [2026 rejection](readings/batch-048/YEgnvoxZLq.md) and [2027 acceptance](readings/batch-023/utXuOW0dBw.md). On LLaMA-2 7B, doing nothing after the decomposition gives 8.4 perplexity. Full rotation hurts at 9.49. Permutation and selective rotation help at 7.39. The final 6.53 also changes the quantizer. Only the first three compare rotation choices with the same scalar optimizer. The scientific surprise is that an ordinarily helpful operation can undo an earlier intervention.

[K8Ze](https://openreview.net/forum?id=YEgnvoxZLq&noteId=rGLwIjZiL7) requests QTIP. The [2026 response](https://openreview.net/forum?id=YEgnvoxZLq&noteId=SRTsWVHHSg) supplies a comparison that LoPRo loses in seven of eight WikiText cells. [Two](https://openreview.net/forum?id=YEgnvoxZLq&noteId=H9METB0yUL) [reviewers](https://openreview.net/forum?id=YEgnvoxZLq&noteId=NihRoxbni3) indicate score increases. The [chair](https://openreview.net/forum?id=YEgnvoxZLq&noteId=4tktIR6xjm) still cites missing QTIP. Those comparisons reappear in [2027 Table 12](https://openreview.net/pdf?id=utXuOW0dBw#page=26). A negative result can be worth carrying into the paper. It narrows where to look for value and makes the claim checkable without a discussion archive.

The early paper's universal assurance about rotation gives way to an argument about the cost of mixing important directions with large residuals. The later version adds a simulation, adjusts average bits from 2.17/3.17 to 2.19/3.19 and reconciles accuracy entries. [Rbaa](https://openreview.net/forum?id=utXuOW0dBw&noteId=WSINCz6tjq) still sees an important gap. Sorting by a ratio cannot keep both parts of that ratio close. The pairs (1, 1) and (100, 100) tie. [Gkm9](https://openreview.net/forum?id=utXuOW0dBw&noteId=d8LY730WzI) notes that an upper bound allowing peaks to increase cannot establish a decrease. The [chair](https://openreview.net/forum?id=utXuOW0dBw&noteId=KzuQ6nea3b) reports later discussion that is missing here.

**Try a prediction before explaining the win.** Estimate which held-out layers should lose from full rotation. Record the forecast before testing, then separate order from protection with random, unsorted and score-sorted blocks at matched storage. An experiment that predicts the sign of the failure could outlast both versions of the theorem.

## Did the newer reviewers do less useful work on the same topic?

Restrict the [title matches](readings/same-title.tsv) to the four submissions rejected in both 2026 and 2027. Each cell reports substantive reviews over all reviews, followed in parentheses by the number surviving the [stricter rule](reviewer-evidence.md). These panels cover the same general idea across years. The texts, reviewers and available exchanges can all change.

| Pair | 2026 | 2027 | What would be lost by reading one panel? |
|---|---|---|---|
| Panorama | [2/4 (1)](readings/batch-044/D60hnNQl0Z.md) | [2/3 (2)](readings/batch-009/B6oc904vwC.md) | The earlier code inspection tests the workload. The later prefix-only control tests what the extra pruning bound buys. |
| ASAF | [3/3 (0)](readings/batch-049/erGq3kjCmy.md) | [2/3 (2)](readings/batch-012/Ydv8uEEheu.md) | Early questions on grouping and total cost remain relevant despite low confidence. Later ones ask which optimization dimension the competitor really needs. |
| AMS-Quant | [3/4 (1)](readings/batch-043/4vXNp4wujY.md) | [3/3 (2)](readings/batch-013/dZVIGLXkqO.md) | One panel prices building and moving the format. The next asks whether its encoder even finds the best available codeword. |
| Simplex vertices | [4/4 (2)](readings/batch-045/Ia0EZQgalH.md) | [2/3 (1)](readings/batch-041/twWzyI8ALZ.md) | The earlier batch-splitting experiment isolates candidate population. The later rate calculation tests what a reported token count actually costs. |

Here the substantive share is 12/15 in the earlier year and 9/12 in the later year, while the strict counts move from 4 to 7. The broad [all-rejections comparison](readings/reviewers.md#do-this-years-reviewers-raise-less-useful-objections) gives a different ordering for the substantive share. One differently assessed report could reverse the ordering in this small group. Matching by title selects a particular kind of returning project. Neither table identifies who wrote the reports. The useful check is whether a second reader can name the additional decision each panel made possible.

## How to check a pair

1. Find an objective, table or experiment shared across the versions. Count one observation when the data are reused.
2. Mark each requested control as visible in the first paper, introduced in discussion, carried into the later version, or still absent. A new dataset can remove the relevance of an old request.
3. Substitute the strongest surviving control from either version. Ask what claim it actually tests and which mechanism survives.
4. Read the two chairs last. A change of decision can be informative about the evidence each chair valued. It cannot identify the cause of acceptance or authenticate a report.

The title index is a census of matches under the stated rule. Comparisons are added after both manuscript readings are available. [Check current reading coverage](readings/coverage.md).
