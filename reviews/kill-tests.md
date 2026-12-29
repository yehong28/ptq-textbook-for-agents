# 3 · How to kill our own ideas cheaply

The first thing to try to kill is the **explanation**. A working method can survive the loss of its explanation. It might even get cheaper. Suppose we get a large improvement from searching more scales and scoring them with a clever statistic. If the same search with an ordinary statistic matches it, we can ship the simpler search and stop spending time explaining the clever statistic.

Before booking a large run, finish this sentence on paper.

*Given the same [resource], our intervention changes [decision], which should improve [metric] by at least [margin]. If [simpler control] also works, we will drop the claim that [ingredient] is necessary.*

Fill the first blank with the resource the alternative explanation exploits. That could be a better starting checkpoint, a larger search, an extra forward pass, labels or a second copy of the weights. Put an observable decision in the second blank. Which scale wins? Which expert receives more bits? Which answer gets repaired? A score that moves without changing a decision has no route to improve that decision.

## Pick the cheapest test that could change your plans

| What the idea depends on | First thing to inspect | What to postpone |
|---|---|---|
| A better score or adaptive policy | 1–3. Recompute decisions from cached inputs and audit what they can see | Training a replacement predictor |
| A better solver or training rule | 4–7. Match the start, work, search and information | A model-size sweep |
| Finding where precision matters | 8–9. Change the background or hold the text fixed | A causal story about the whole network |
| A small but consistent improvement | 10–11. Repeat the baseline and score every finalist on fresh examples | Adding benchmarks to rescue a mean |
| A faster or smaller system | 12–13. Price the operating point and bound the time available for overhead | Writing a fused kernel |

Use the relevant rows. The [source index](../papers/research.md) identifies the rejected submissions and acceptance comparisons. Each quoted line comes from a reviewer. The linked papers and replies supply the measurements. The proposed tests are ways to reuse those arguments in another project.

## Stage A. Can the proposed mechanism change the result?

### 1. Reduce the score to its simplest equivalent

> A comparison with prior activation-based weighting under identical scale candidates, calibration data, and compensation remains necessary.

[Reviewer XbHx, H-Scale](https://openreview.net/forum?id=ypARYhkNKF&noteId=DbA1iZaKTM) · [Rejected](https://openreview.net/forum?id=ypARYhkNKF&noteId=zXA7HvTzlB) · [Human-led estimate 80% · substantive](readings/d/ypARYhkNKF.md#reviewer-evidence)

Suppose a scale search weights squared errors by the diagonal of an activation Gram matrix. Let X contain n token columns. For channel j,

`(XXᵀ)ⱼⱼ = Σₜ Xⱼₜ² = n × meanₜ Xⱼₜ².`

If all candidates see the same tokens, weighting by that diagonal and by mean squared activation gives the same ordering in exact arithmetic. This says nothing about mean **absolute** activation, a different statistic. Nor does it settle which scales are legal in a packed format.

**Test on one saved group.** Export the actual representable scales, residuals after rounding and tie rule. Score the identical list three ways using uniform weights, mean squared activation and the proposed rule. Count unique scales *after* casting. Count changed winners. For a disagreement, print the score margin and rerun at higher precision with the same packed candidates.

**Decision.** Algebraic identity rules out a new ranking from that substitution. A finite sample with zero changes only bounds the opportunity in that sample. If the new grid finds better candidates, keep investigating the grid. In the [H-Scale reply](https://openreview.net/forum?id=ypARYhkNKF&noteId=UHXr7Vvxuf), the Qwen3.8-27B average rose from 59.57 to 60.57 with uniform search and to 61.01 with weighting. The second comparison establishes the observed difference from uniform, leaving the reviewer's requested comparison against prior activation weighting open.

**Make the paper's own example take the test.** H-Scale Table 12 gives three rounded weight vectors and two input rows. Call the weight residual e. Compute the plain squared length of e, the diagonal score that sums each squared input-times-residual term, then the true output error that sums those terms *before* squaring within each input row.

| Candidate from Table 12 | Plain weight error | Diagonal score | Full output error |
|---|---:|---:|---:|
| Range fit | 0.573 | **1.974** | 3.928 |
| Weight search | **0.558** | 2.029 | 3.440 |
| Output search | 0.819 | 2.830 | **0.079** |

Each objective picks a different winner. The last vector succeeds through cancellation that the diagonal approximation discards. The appendix illustrates why one might want to minimize output error. It gives no demonstration that **this shortcut** finds the same solution. These are recalculations from the printed vectors, with small rounding differences. The actual 16-weight scale search and the layer experiments deserve separate evaluation. [Recompute all three](../checks/research.py) · [Paper, replies and the comparison still missing](readings/d/ypARYhkNKF.md)

The same habit works at the task level. The five differences behind the 0.44-point average are −0.22, −0.21, +2.50, −0.28 and +0.41. Dropping AIME25 as a sensitivity check leaves −0.075. Keep all five in the reported result. Use the concentration to decide where more replication is most valuable.

### Try the setting where the mechanism should disappear

> If A16 retains floating-point activations, scaling and rescaling cancel for fixed weights, so routing should not change the output.

[Reviewer YoJT, TRAQ](https://openreview.net/forum?id=mJmUiHJyf9&noteId=EGIdEVYYDt) · [Rejected](https://openreview.net/forum?id=mJmUiHJyf9&noteId=izDLaYh6Qn) · [Human-led estimate 80% · substantive](readings/d/mJmUiHJyf9.md#reviewer-evidence)

TRAQ divides a token by a chosen vector, quantizes the result and multiplies the scale back in. Replace that middle operator by the identity. With one fixed weight matrix the scale disappears in exact arithmetic. Yet the largest reported gain, 7.7 OCR points, is at W4A16. Which assumption failed?

The [author clarification](https://openreview.net/forum?id=mJmUiHJyf9&noteId=KzZrJGPl1u) changes the comparison. A16 uses two weight grids and mixes two outputs. The result can be real and still tell us very little about the single-grid activation method used at A8. [YoJT's follow-up](https://openreview.net/forum?id=mJmUiHJyf9&noteId=birrr8RSBg) asks what one eight-bit copy would buy for roughly the same weight payload. Also compare the two grids with constant mixing to isolate the choice of mixture. Neither control answers both questions.

**Test before benchmarking.** Hold all fitted parameters fixed and bypass the operator being repaired. Change only the router. If the outputs still move beyond roundoff, trace the first differing tensor and inventory all the paths that feed it. Conversely, check whether the score can change while the decoded output stays still. For a dynamic max-based per-token grid, doubling every coordinate of one anchor halves the normalized activation and its step together. The codes and restored output coincide even as the magnitude cost halves. [Numerical example](../checks/research.py) · [Paper and discussion](readings/d/mJmUiHJyf9.md)

### 2. Separate who gets the resource from how much is available

> For the same token, the hidden-state norm does not change the relative ranking of experts determined by their routing scores.

[Reviewer kcYr, BMoEQ](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=j2wCPzDA0F) · [Rejected](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=CVtzVZc32I) · [Human-led estimate 70% · substantive](readings/c/c3FJN8d9Wz.md#reviewer-evidence)

BMoEQ scores expert e on token t by multiplying the routing score by the token's input norm. Multiplying by a shared positive number leaves the expert order unchanged. It can change how many experts clear a threshold. For routing scores 0.6, 0.3 and 0.1 at a threshold of 0.5, doubling the norm from one to two upgrades a second expert. The top expert stays the same.

**Test on a routing trace.** Save each token's ordered experts and number of upgrades. Replay the original choices. Then permute only the counts among tokens in the same layer and batch with equal costs and equal numbers of eligible experts. Assign each token its own best experts up to its borrowed count. This preserves the count histogram and total nominal spend. Separately shuffle the expert order while preserving each token's count.

**Decision.** Losing quality only when counts move supports token budgeting. Losing it only when order changes supports ranking. Neither comparison isolates the norm itself. For that, match the layer budget and remove the norm. In the [Qwen3-30B-A3B ablation](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=zyN3a3TO8p) at three bits and 87.5% low-precision execution, perplexity was 15.49 with fixed top-k, 10.11 with a router threshold and 10.06 with the norm added. The large difference is already present before adding the norm. Test 12 checks whether nominal spend translates into actual loads.

### 3. Try to change the past by changing the future

> A causal attention mask alone would not prevent this.

[Reviewer SwPQ, TTQ](https://openreview.net/forum?id=klXcnEEMjl&noteId=KSmikf2SnH) · [Rejected](https://openreview.net/forum?id=klXcnEEMjl&noteId=equO18BR58) · [Human-led estimate 70% · substantive](readings/d/klXcnEEMjl.md#reviewer-evidence)

TTQ uses the current prompt to fit quantized weights. Attention can obey its mask while a statistic computed outside attention sees every answer token. The authors say they used past information throughout. The review raises a possibility the experiment can check.

**Test with two continuations.** Keep the prompt, seeds and sequence lengths identical. Replace the unseen continuation with unrelated tokens. Compare the fitted scales, packed weights and first continuation logits. Also repeat the untouched input to detect nondeterminism. For a method that updates during decoding, extend the common prefix one token at a time and compare the state immediately before the first changed token.

**Decision.** A reproducible dependence on future text invalidates an online evaluation. Freeze the fit at the prefix boundary and rescore only later tokens. A surviving advantage at long prefixes can justify narrowing the use case. In the [three-bit SmolLM2-135M test](https://openreview.net/forum?id=klXcnEEMjl&noteId=sZEpyLbv30), for 128 scored tokens TTQ lost to AWQ after a 32-token prompt, 34.85 versus 34.19 perplexity, and won after 512 tokens, 23.47 versus 24.65. Compare methods **within** a row. Longer prefixes also change how hard prediction is.

The authors gave the same prefix experiment to three reviewers. That supplies one small-model control. It leaves the token boundaries in the original evaluation unverified. [Read the manuscript and follow-ups together](readings/d/klXcnEEMjl.md).

### Apply the rebuttal to the theorem everyone likes

> Would allowing signed 1-bit weights {−1, +1} restore universal approximation, or does the expressive-collapse phenomenon persist under that setting?

[Reviewer bWbs, On the Expressive Power of Weight Quantization in Deep Neural Networks](https://openreview.net/forum?id=PtCebqZFtC&noteId=q5FEoViiFp) · [Rejected](https://openreview.net/forum?id=PtCebqZFtC&noteId=KcNzNlmv8E) · [Human-led estimate 70% · substantive](readings/batch-047/PtCebqZFtC.md#reviewer-evidence)

The reviewer accepted the positive theorem for two or more bits. The question concerned the *negative* theorem for one bit. The [reply](https://openreview.net/forum?id=PtCebqZFtC&noteId=XOojmALPzX) explains why changing the sign convention is insufficient. An integer input remains integer after an affine map with integer weights and biases and after a ReLU.

**Our check goes one step further.** Look up every alphabet in [§2.2](https://openreview.net/pdf?id=PtCebqZFtC#page=4). Increasing the named bit width expands the integer range. It never provides a fraction. Try to approximate the constant ½ on [−1, 1]. At zero, every layer preserves integrality, including the identity readout used in the separate proof. The uniform error is at least ½, regardless of width or depth. This refutes [Theorem 3](https://openreview.net/pdf?id=PtCebqZFtC#page=5) as written. A fractional scale or unrestricted output layer would change the question. The [full reading and proof supplement](readings/batch-047/PtCebqZFtC.md) trace where additional operations enter.

When a response finds a property that explains a failure, ask which winning settings share the same property. The quickest test can cost one input, even when the claimed result covers every continuous function.

### Change the units of an exact optimization

> Sufficient solving details and optimality justifications are missing for allocation groups of varying sizes.

[Reviewer Hw7C, PACE](https://openreview.net/forum?id=QwpFlHjX2g&noteId=ixWBZdk7YZ) · [Rejected](https://openreview.net/forum?id=QwpFlHjX2g&noteId=iWAXiaV9LZ) · [Human-led estimate 70% · substantive](readings/batch-004/QwpFlHjX2g.md#reviewer-evidence)

An upgrade for a stripe spanning many output rows buys more weights than one for a narrower projection. Sorting by raw benefit works when each upgrade costs the same. To test the general solver, include tiny instances where only an awkward combination fills the budget exactly. Include budgets that cannot be filled at all. Enumerate the solutions independently. Then multiply every cost by a common positive factor and repeat. Exact arithmetic preserves the set of optima. Solver tolerances need not.

The [authors reported](https://openreview.net/forum?id=QwpFlHjX2g&noteId=XCLt2pir7K) numerical deviations on 37 cases resolved by rescaling. They then matched independent optima on 211 feasible cases and identified all 113 infeasible ones. Such a test isolates a defect in the solved assignment even when every sensitivity estimate is accurate. If several allocations tie, compare feasibility and achieved cost before comparing identities. [What the loss predictor itself got right](readings/batch-004/QwpFlHjX2g.md)

### Break a guarantee with two unequal allowances

> Does the row-wise averaged factor still satisfy the loss-change bound in Equation (50)?

[Reviewer WfFJ, G²PTQ](https://openreview.net/forum?id=SHyLNNoz46&noteId=mGoyFw33vr) · [Rejected](https://openreview.net/forum?id=SHyLNNoz46&noteId=pxonhDTTXM) · [Human-led estimate 70% · substantive](readings/batch-004/SHyLNNoz46.md#reviewer-evidence)

A derivation gives each coordinate its own safe scaling factor. The fast version shares their mean. **Pick one coordinate already on the grid and one far enough off it to allow a full step.** The first has zero allowance under this rule. Any positive average spends more than zero if a free gradient remains.

For a concrete check take identity curvature, gradient (.1, 1), rounding displacements (0, .1) and budget multiplier 1. The two factors from the individual problems are 0 and 1. At the first update, scaling the free gradient by their mean .5 changes the quadratic by −.5 + .5²/2 = −.375. The permitted magnitude is zero. A decrease can violate a bound on **magnitude**. This example says nothing about whether the shared step hurts accuracy.

[The authors confirmed the gap](https://openreview.net/forum?id=SHyLNNoz46&noteId=791zL1Qw3m) and reported similar empirical performance in early trials. For shared clipping limits, step sizes or error budgets, check which quantity the proof constrains. A bound on the sum, a bound for every item and a bound in expectation require different tests. [Derivation, ablations and final discussion](readings/batch-004/SHyLNNoz46.md)

### Check a physical ceiling with a pencil

> The full-model throughput results raise serious concerns regarding their reported orders of magnitude.

[Reviewer KqYZ, TTQ](https://openreview.net/forum?id=klXcnEEMjl&noteId=9vVW9j8tiD) · [Human-led estimate 70% · substantive](readings/d/klXcnEEMjl.md#reviewer-evidence)

Multiply the claimed rate by a rough cost per token. For a dense eight-billion-parameter model, two operations per active weight times 8.2 million tokens per second gives about 131 quadrillion operations per second. Even the generous device peak quoted by the reviewer was about 3.35 quadrillion. This estimate ignores details of attention, sparsity and numerical format. A fortyfold mismatch warrants checking units before refining it.

The [authors confirmed a factor of 1,000](https://openreview.net/forum?id=klXcnEEMjl&noteId=g9dcXrdY03) from confusing seconds and milliseconds. On Qwen3-8B their corrected TTQ and AWQ decode rates are 142.2 and 142.7 tokens per second. Prefill runs at 8,200 and 10,100. The correction preserves the relative rates. A remaining question is how much accuracy the extra prefill time buys **at the same precision and workload**. Pair those measurements before extrapolating to a whole request.

### Can any arm of the experiment do the job?

> Metrics such as FID would help establish whether the improvement reflects better image quality.

[Reviewer BRim, ReLog](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=WaJ6Q5F1k0) · [Human-led estimate 70% · substantive](readings/batch-012/W1nwTn1Nsu.md#reviewer-evidence)

A request from a reviewer reporting **confidence 1** changed what hundreds of runs meant. [Table 4](https://openreview.net/pdf?id=W1nwTn1Nsu#page=8) compared four activations at three precisions with 20 seeds per cell at the chosen learning rate. All nine comparisons favored ReLog. The [authors’ correction](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=65pkiulFYF) changed “training” to best-epoch validation noise MSE. Even after recomputation, all nine wins held. **All four models generated noise.** FID was about 445.

Here is a test you could run on paper. The model sees each noisy patch only through a fixed width-384 linear projection of 16 × 16 × 3 = 768 coordinates. Split the independent unit Gaussian target noise into the row space and its orthogonal complement. The latter is independent of the projected input, the clean image and the noise on other patches. Even an oracle given the clean image cannot infer it. With no other input path, its expected squared error contributes at least (768 − 384)/768 = 0.50 per coordinate. The zero predictor scores 1. The reported FP32 winner scored 0.5060. Differences just above that floor could be reliable. The floor alone does not prove generation failed. Inspecting samples established that.

With 4 × 4 patches and a lower image resolution the models generated structure. Three seeds per activation gave FID 145.3 for ReLog and 133.5 for GELU, with no difference resolved after multiple-comparison correction. Both resolution and patch size changed. This leaves a small effect open. [BRim was satisfied](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=tUbqfHmNt6). The [chair](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=NB9j6Q9UER) credited the withdrawal of the claim and retained concerns about efficiency and alternative nonlinearities.

**Try the same test when a *lower* rate is desirable.** [DuraBench, Appendix A](https://openreview.net/pdf?id=1ivz5AasHb#page=13) reports a target rate of 3% after an edit in FP32, 3% at group INT8 and 2% at channel INT4. Run the unedited control. Its rates are 80%, 78% and 12%. The apparent improvement from 3% to 2% accompanies a collapse in the control's ability to express the target. Bit width and scale granularity both changed. [Reviewer i4Gp](https://openreview.net/forum?id=1ivz5AasHb&noteId=Evbe8DGp3c) separately asks whether the paper's deliberate partial reversal experiment captures a practical risk. Ordinary compression and deliberate reversal call for different controls.

**Before adding seeds**, inspect one output batch per arm, score a trivial predictor, and identify information the input path discards. When success means suppressing something, show that the matched untreated arm can still produce it. If it cannot, change the setup or restrict the claim to the measured surrogate.

## Stage B. Give the simple method every incidental advantage

### 4. Reproduce step zero

> QAT starts from pretrained shadow weights while DQT/QAR start from GPTQ endpoints

[Reviewer aa1C, Beyond Shadow Weights](https://openreview.net/forum?id=VQXQTBmP5X&noteId=0PQLo7kBlz) · [Rejected](https://openreview.net/forum?id=VQXQTBmP5X&noteId=m6dpTR5YEy) · [Human-led estimate 70% · substantive](readings/c/VQXQTBmP5X.md#reviewer-evidence)

With four-bit Qwen2.5-0.5B, the [authors' three-seed rerun](https://openreview.net/forum?id=VQXQTBmP5X&noteId=4c6Iyif39t) moved conventional quantization-aware training from 3.350 C4 loss to 3.291 merely by initializing its floating-point shadow weights at the GPTQ solution. [QAR reached 3.297](https://openreview.net/forum?id=VQXQTBmP5X&noteId=C1aKbdUvZM). An apparent 0.053 advantage became a 0.006 disadvantage in the reported means. The result hardly moved on larger models. Neither observation proves the two methods equivalent.

**Test before training.** Record initial decoded weights, scales, code histograms, logits and loss on one fixed batch. Start both methods from the same decoded checkpoint. Give each its own equally sized learning-rate search with identical data order and update count. If two methods need different internal state, document it. Shadow weights at the center and edge of a rounding cell can produce identical initial logits yet cross a boundary on different updates.

**Decision.** If matching the start removes the useful gain, credit initialization. Compare memory separately. Here direct quantized training already avoids storing a shadow copy, so the incremental benefit of changing *which* codes move must be measured against that competitor. An advantage over conventional training can still matter to someone running out of memory.

### 5. Give the baseline more steps than you used

> The two-pass Sequential-CBQ baseline is a strong control and resolves my concern that ICBQ’s gains could be explained by additional optimisation.

[Reviewer pYLd, Interleaved Cross-Block PTQ](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=3VkyopmdTx) · [Rejected](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=eJDZtLm7uy) · [Human-led estimate 70% · substantive](readings/a/BidbgdJ7Vv.md#reviewer-evidence)

Interleaved cross-block quantization refines earlier blocks before quantizing later ones. A second sequential pass is a deliberately generous control. It revisits every adjacent pair twice, while the interleaved method revisits only some boundaries. In the [authors' seven-model comparison](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=Km6UfrklmD), interleaving still won all seven C4 perplexity comparisons under the low-bit DBF quantizer. On Mistral-7B, one pass gave 31.10, two gave 27.10 and interleaving gave 16.80. Interleaving without the extra boundary revisit gave 16.95.

**Test on a short stack of adjacent blocks.** Cache the input once. Use the same data, local objective and initial fits. Compare refining after all blocks are quantized, refining early with refreshed downstream inputs, and refining early while deliberately reusing the old inputs. Score the stack output on separate inputs. Log optimizer steps, extra forwards and elapsed time.

**Decision.** If a second ordinary pass catches up, first optimize the amount of work. If refreshing inputs matters, test whether decisions in later blocks actually change. The reviewer accepted the answer about extra optimization. [Another reviewer](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=exzNdwdp2T) correctly left matched elapsed time open. The small boundary effect also limits what a proof about boundary revisits can explain.

### 6. Cross the two ingredients and look for a reversal

> The ablation study in Table 8 indicates that most improvements originate from clipping-range search.

[Reviewer x6Zb, QUASAR](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=wzh9R5h7Kz) · [Rejected](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=bDWlnxSEYH) · [Human-led estimate 60% · substantive](readings/b/Dhg6TEC1WG.md#reviewer-evidence)

Measure four conditions. One-at-a-time additions to a growing pipeline reveal only one route through the table. In [new QUASAR experiments](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=mTJUennwwf), the authors reported these percentage reductions in held-out KL divergence from ordinary quantization-aware training on Qwen3-4B. Larger reductions are better.

| Fit | INT2 | INT4 |
|---|---:|---:|
| Ordinary | 0 | 0 |
| Importance weighting only | 7.7 | 11.3 |
| Clipping search only | 34.7 | 8.1 |
| Both | 35.3 | 13.8 |
| Increment from weighting once search is present | 0.6 | 5.7 |

The last row subtracts two percentages of the **same baseline KL**. At INT2 the incremental reduction from weighting is 0.6 percentage points of baseline KL. Its standalone effect was 7.7. The two ingredients overlap substantially on this metric. The ordering of their standalone benefits reverses at INT4.

**Test.** Use the same clipping grid and frequency in both search arms, the same training batches in all four arms and two precision settings where the bottleneck might differ. Measure the expensive ingredient's incremental effect given everything you would already run. If it buys too little at the intended bit width, omit it there. A reversal elsewhere is a reason to study when the bottleneck changes.

**When a signal appears twice, remove one use at a time.**

> Query weighting is not isolated from the rotation.

[Reviewer wkUb, QuMix](https://openreview.net/forum?id=lNkc5LGSt4&noteId=xYORaFlGJQ) · [Human-led estimate 70% · substantive](readings/d/lNkc5LGSt4.md#reviewer-evidence)

The paper used queries to construct a basis and to allocate bits. Switching to ordinary channels cost 24.3 TriviaQA points at a tight budget. The reviewer asked for a transformed basis built without queries, keeping query-aware allocation. In the [authors’ new comparison](https://openreview.net/forum?id=lNkc5LGSt4&noteId=C4zrsuhZnc), ordinary key PCA actually raised the SDAR ten-task average from 39.1 to 43.0 at 1.55 bits. The original ablation showed the cost of losing a transform. It never established the value of query weighting **inside** the transform. Compare the same task, precision and metadata format within each test. [The two ablations use different outcomes](readings/d/lNkc5LGSt4.md).

### Train a hybrid you would never deploy

> Is there an ablation that can separate these effects?

[Reviewer 9qrh, Fitting Multilinear Polynomials for Logic Gate Networks](https://openreview.net/forum?id=Xra0cAevjO&noteId=AvxBM20a7i) · [Rejected](https://openreview.net/forum?id=Xra0cAevjO&noteId=SIg2zTOkwS) · [Human-led estimate 80% · substantive](readings/batch-036/Xra0cAevjO.md#reviewer-evidence)

The proposed method changed both the value seen by the next layer and the derivative sent back to the previous one. The diagram had two arrows. The table had one comparison. The reviewer asked for a third row that kept the new forward pass and restored the old straight-through gradient.

| Accuracy in the [reply](https://openreview.net/forum?id=Xra0cAevjO&noteId=x0eI0GY92l) | Hard forward, old gradient | Soft forward, old gradient | Soft forward, new gradient | Change at fixed soft forward |
|---|---:|---:|---:|---:|
| MNIST | 98.09 | 98.20 | 98.31 | +0.11 |
| SVHN | 66.69 | 67.77 | 68.91 | +1.14 |
| CIFAR-10 | 56.02 | 56.47 | 58.95 | +2.48 |

The total CIFAR-10 gain of 2.93 points now has a useful decomposition. Along this path, 0.45 points come from changing the forward pass and 2.48 from changing the gradient. On MNIST each change contributes half. These are differences of three-seed means. The missing fourth cell prevents an interaction estimate. The last contrast tests the whole derivative. To credit a particular coupling inside it, keep the forward values identical and remove just that coupling. The [paper reading](readings/batch-036/Xra0cAevjO.md) also gives a simple case where unequal gate weights still cancel.

### Run the familiar component by itself

> What are the separate effects of the rotation, vulnerability-guided scale and clipping, CVaR, and progressive calibration on final scores?

[Reviewer gtWa, TempoQuant](https://openreview.net/forum?id=RlWsMbYAy8&noteId=vIt0gFIKTj) · [Rejected](https://openreview.net/forum?id=RlWsMbYAy8&noteId=fzUVDcLgxK) · [Human-led estimate 60% · substantive](readings/batch-004/RlWsMbYAy8.md#reviewer-evidence)

When the pipeline fails without a familiar component, it is easy to conclude that every component works together. That conclusion requires another row. The [reply to ore8](https://openreview.net/forum?id=RlWsMbYAy8&noteId=h6ucQfdjM9) showed that removing a rotation dropped seven-task accuracy from 50.88 to 36.52. The [reply to gtWa](https://openreview.net/forum?id=RlWsMbYAy8&noteId=j6cuMoxDzc) supplied **rotation alone, 52.06**. In this run the pipeline depended heavily on the rotation and the rotation did better without the rest.

The authors’ diagnostic still predicted channel distortion better than temporal variation did. Within the complicated pipeline, using the prediction to relax regularization improved accuracy by .39 over matched uniform regularization. [avU5 welcomed the additional test](https://openreview.net/forum?id=RlWsMbYAy8&noteId=TBwHVkpkP4). [ore8 used the row in another thread](https://openreview.net/forum?id=RlWsMbYAy8&noteId=FEuybgRAp0) to question whether the extra calibration was worth doing at all.

**Carry the new winner forward.** The [new generation comparison](https://openreview.net/forum?id=RlWsMbYAy8&noteId=7axFb0qg9s) shows 24.79 versus 4.70 on GSM8K. It omits rotation alone, so the stronger result on a more relevant task leaves the decisive question open. [Why conditional scoring and generation differ here](readings/batch-004/RlWsMbYAy8.md)

### Let the baseline buy precision directly

> Does the trade-off results in a strictly better solution then just having a finer quantization grid for the activations?

[Reviewer oTTA, OptQuant](https://openreview.net/forum?id=R8W4EfG54g&noteId=IeWWn8dIYx) · [Rejected](https://openreview.net/forum?id=R8W4EfG54g&noteId=jYiDmkFJi2) · [Human-led estimate 70% · substantive](readings/batch-004/R8W4EfG54g.md#reviewer-evidence)

The authors wanted to move rounding errors into directions the next matrix suppresses. A second way to protect the signal is to reduce the size of the rounding errors. The [reply](https://openreview.net/forum?id=R8W4EfG54g&noteId=W6eixYhU8p) makes it possible to try both. Here is Llama-2-7B perplexity with four-bit weights and cache. Lower is better.

| Activation grid | Plain rounding | With error feedback | Gain from feedback |
|---|---:|---:|---:|
| Uniform four bits, one scale per token | 6.06 | 5.82 | .24 |
| Uniform four bits, scales every 128 channels | 5.80 | 5.70 | .10 |
| Nonuniform four bits, scales every 128 channels | 5.79 | 5.69 | .10 |
| Uniform five bits, scales every 128 channels | 5.65 | unreported | — |

Two different claims survive. Feedback helps within each four-bit row. Finer scales alone get to 5.80, already close to 5.82 with feedback on the coarse grid. With group size held fixed, the change to nonuniform levels buys .01. The authors corrected the credit previously given to those levels. At two bits on **weights**, the same family of nonuniform levels rescued a failing run. [The separate ablations](readings/batch-004/R8W4EfG54g.md) explain why a global verdict on this component would be misleading.

[W5HM](https://openreview.net/forum?id=R8W4EfG54g&noteId=MpYWXT0gRO) also asked how much the correction costs. The authors withdrew a 16.5% overhead estimate. In the reply, relocation alone on B200 took 3.9–6.7 times a layer's FP16 matrix multiply at 8k prefill and 9–30 times at batch-one decode. These are component ratios. Compare actual supported kernels, including extra scales and factors, before claiming an advantage at equal latency. A machine that only supports four bits changes which alternatives are feasible.

### 7. Destroy information while preserving the intervention

> The authors should compare against tuned ordinary damping and shuffled Fisher scores under the same data and search budgets.

[Reviewer 1jfn, FR-PTQ](https://openreview.net/forum?id=FZvhlChEep&noteId=YkOkgtaItG) · [Rejected](https://openreview.net/forum?id=FZvhlChEep&noteId=qxnh7p2loF) · [Human-led estimate 70% · substantive](readings/b/FZvhlChEep.md#reviewer-evidence)

A diagonal penalty may help because it stabilizes an ill-conditioned solve or because the weights identify important channels. Zeroing the penalty changes both.

**Test on a saved calibration matrix.** First check how many independent sequences contributed. The [FR-PTQ correction](https://openreview.net/forum?id=FZvhlChEep&noteId=xQtlREPrjV) disclosed that only one actually contributed in some GPTQ runs. Normalize the proposed diagonal to mean one. Compare it with all ones and several within-layer permutations of the same values. Keep total diagonal mass, data, validation criterion and number of strengths tried fixed. Permutation preserves the value distribution while destroying the channel assignment. The uniform rule preserves the mass alone.

On corrected INT3 Llama-3-8B, [reported perplexity](https://openreview.net/forum?id=FZvhlChEep&noteId=eqyQAADWYK) favored Fisher weighting at 27.72 over uniform damping at 36.85 and shuffled weights at 40.43. Six-task multiple-choice accuracy favored uniform damping at 47.07% versus 46.49% for Fisher. A combination reached 47.25% after searching nine pairs instead of three strengths.

**Decision.** If permutations match the real assignment within a useful margin, stop paying to estimate channel identities for that metric. If the ordering depends on the metric, keep the endpoint specified before running. The [reviewer's follow-up](https://openreview.net/forum?id=FZvhlChEep&noteId=WZYAoRxE3g) makes clear why a perplexity advantage did little to settle an accuracy claim.

## Stage C. Intervene in both directions

### 8. Separate the source of an error from the place to fix it

> The restoration probe does not uniquely identify where quantization damage originates.

[Reviewer VnmZ, The Misallocation of Precision](https://openreview.net/forum?id=FvwT42QPDE&noteId=2S9AKZJiYC) · [Rejected](https://openreview.net/forum?id=FvwT42QPDE&noteId=e9oGoIatZq) · [Human-led estimate 70% · substantive](readings/b/FvwT42QPDE.md#reviewer-evidence)

Let F be the floating-point model, Q its quantized version and L a loss on fixed examples. For a candidate layer i measure both differences.

- **Isolated damage** equals `L(F with only i quantized) − L(F)`.
- **Conditional repair** equals `L(Q) − L(Q with only i restored)`.

Use the very same quantized tensor in both interventions. Recalibrating all later layers would test a different procedure. On a small set of candidates, two shared reference runs plus two interventions per candidate suffice.

| Isolated damage | Conditional repair | What to try next |
|---|---|---|
| Large | Large | Protect it, then verify the combined allocation |
| Large | Small | Restore a second layer alongside it to test whether another error masks recovery |
| Small | Large | Vary the upstream error and see whether the same location repairs several perturbations |
| Small | Small | Spend the next probe elsewhere unless a specific interaction is predicted |

In [the authors' second experiment](https://openreview.net/forum?id=FvwT42QPDE&noteId=iZ6a0PnEm8), 24 sublayers were ranked under four altered backgrounds. Mean rank correlation with the original was 0.762. Overlap with the original top six ranged from three to five. The authors withdrew a stronger localization claim.

**Decision.** A consistent repair location can be valuable even when the original damage came from elsewhere. If the budget buys six restorations, measure all six together against an equal-byte control with the same mix of attention and feed-forward layers. Global rank correlation cannot tell you the cost of choosing the wrong sixth layer.

### 9. Keep the words identical before comparing representations

> Under teacher forcing with identical questions and continuation text, do BF16–FP4 representation differences retain the directional consistency shown in Figure 2?

[Reviewer V4Rc, Rescue Vector](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=csArNbAJHV) · [Rejected](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=CReUS6CsJw) · [Human-led estimate 70% · substantive](readings/a/9RG3pdm8Zw.md#reviewer-evidence)

Suppose the full model answers *Paris* and the quantized model answers *London*. Subtracting hidden states after those answers mixes the effect of quantization with the effect of reading different words. A shared direction could reflect the content of the examples selected.

**Test with four forward passes per prompt.** Replay the floating-point answer through both models. Replay the quantized answer through both models. Align token positions *within* each replay. Compare the two estimates of the displacement due to quantization. Construct a correction from each on a development split and inject it into fresh, freely generated answers. Give both the same search over layers and intervention strengths. Include a vector from examples both models already answer correctly.

The [authors tested a shared correct continuation](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=86M7xrwY2F). On Llama-3.2-3B-Instruct PIQA, accuracy was 73.88% for FP4, 76.02% with a vector built from identical text and 76.12% with the original vector. The both-correct control scored 74.75%. This provides evidence against differing answer text being necessary for the gain. The shared wrong continuation above is an additional test.

**Decision.** If the effect follows the answer supplied to both models, narrow the claim to steering toward a type of response. If directions agree, require a held-out intervention benefit before interpreting geometric alignment as a repair.

### Give the score a budget before declaring it better

> Could the authors provide stronger evidence that it correlates with the reconstruction capacity actually needed by each layer and precision?

[Reviewer kQSE, PrismQ](https://openreview.net/forum?id=sF70kBTBO3&noteId=O61MFl9bld) · [Rejected](https://openreview.net/forum?id=sF70kBTBO3&noteId=che3EZo6rk) · [Human-led estimate 70% · substantive](readings/d/sF70kBTBO3.md#reviewer-evidence)

In [the authors' diagnostic](https://openreview.net/forum?id=sF70kBTBO3&noteId=EyfigCYL4n), take 28 layers, each at three precisions. Fit each at seven candidate ranks. For each pair find the smallest rank that comes within a fixed tolerance of its best validation loss. Which score predicts that rank? Singular-value mass alone wins or ties all nine within-precision rank correlations across three seeds.

Now spend the same total parameter budget using each score. See how far each gets from uniform allocation toward a validation-selected oracle on **held-out** reconstruction error. Multiplying mass by a rank statistic wins all six seed–budget comparisons, closing 85.29–91.81% of that gap. The [chair](https://openreview.net/forum?id=sF70kBTBO3&noteId=FX6pspnKV2) still saw a gap in the justification for sharing across precisions. A good spending rule does not establish which layers can share a correction. [Paper and review record](readings/d/sF70kBTBO3.md)

**Why the result can flip.** A proportional allocation cares how far apart the scores are. With twelve spare units and scores (2, 1), the split is (8, 4). Square both scores and the same perfect ordering now gives (9.6, 2.4) before rounding. Which is better depends on the two loss curves near the cutoff. A rule buying a fixed number of equal-cost items by rank alone would be unaffected.

The converse can happen too. A different ordering may move many assignments while barely touching the important ones. In [Role-Aware Quantization](readings/batch-003/MLakehNzt0.md) the authors [remeasured sensitivity after smoothing](https://openreview.net/forum?id=MLakehNzt0&noteId=tR4E7dAS2A). At a six-bit average, 55 of 252 Qwen2.5-7B assignments changed. Yet 93.58% of summed isolated four-bit risk lay at sites with unchanged allocations. Sites that stayed at the eight-bit ceiling alone accounted for 81.85%. The measured loss advantage of remeasurement was larger at five bits on all four models tested. The four-bit risk sum is a diagnostic, not an additive decomposition of final model loss.

**Before buying a better estimator**, report the actual decisions that change, where the remaining error lies, how much risk is already at the ceiling and the resulting held-out gain. If most risk is locked at a bound, try improving the representation at fixed bits. In [a Mistral pilot](https://openreview.net/forum?id=MLakehNzt0&noteId=QRSEtbTu1Q), a restoration test selected one site already at eight bits. Smoothing that site alone cut the worst held-out block's excess loss from 5.7339 to 0.6050 nats per token. The [follow-up](https://openreview.net/forum?id=MLakehNzt0&noteId=LOjJP47Mu2) distinguishes an unusually large activation upstream from the site where a repair worked.

### Repeat the four cells where the headline was earned

> What is the contribution of each component under the main experimental settings in Table 1?

[Reviewer oJor, OScaR](https://openreview.net/forum?id=UkH0vfqnDF&noteId=EqthCFONc5) · [Rejected](https://openreview.net/forum?id=UkH0vfqnDF&noteId=0gCkwVqlPe) · [Human-led estimate 70% · substantive](readings/batch-004/UkH0vfqnDF.md#reviewer-evidence)

The paper already contained the right design. It tested plain compression, rotation, scaling and both. The reviewer noticed that the ablation changed the model, tasks and group size. Does the explanation travel to the setting where the method is supposed to win?

| Effect of adding scaling | Without rotation | With rotation | Difference |
|---|---:|---:|---:|
| [WorldSense, Qwen2.5-Omni-7B, groups of 128](readings/batch-004/UkH0vfqnDF.md) | −4.40 | +1.26 | +5.66 |
| [LongBench-E rerun, Qwen3-8B, groups of 32](https://openreview.net/forum?id=UkH0vfqnDF&noteId=hi33Jin7zy) | +.18 | +.12 | −.06 |

Use all four cells from the rerun, including 48.45 for the combination. Substituting its original score of 48.74 would change the sign of the small interaction. The scores in these rows come from different tasks. The comparison tests whether the proposed pattern recurs. It cannot tell us which change erased it.

All three reviewers leaned toward acceptance. The [chair](https://openreview.net/forum?id=UkH0vfqnDF&noteId=eDOwEmYl4l) explicitly relied on the new .12-point increment and a same-backend speed comparison in recommending rejection. A single run leaves uncertainty about the size of that increment. Calling it zero would require further evidence.

**Decision.** If the original interaction is large and its replication is small, first find where the mechanism should be active. Here, stratify examples by the spread of token norms and the concentration of channel energy **before** intervening. Preserve task, model and group size while varying one suspected moderator. A strong interaction confined to a predictable subset can support a targeted intervention.

### Recheck the rankings after turning on the other changes

> Does the ranking of candidate transformations by local reconstruction loss change when inputs are recollected with BTT enabled?

[Reviewer 6rwN, BTT](https://openreview.net/forum?id=SycfZ4UmJD&noteId=y6IjgbCavg) · [Rejected](https://openreview.net/forum?id=SycfZ4UmJD&noteId=4I5u6OyZ5N) · [Human-led estimate 70% · substantive](readings/batch-004/SycfZ4UmJD.md#reviewer-evidence)

On Dream HumanEval, transforming feed-forward outputs alone raises 37.80 to 41.46. Transforming attention outputs alone raises it to 43.90. Their union gets 32.93. The [authors confirmed](https://openreview.net/forum?id=SycfZ4UmJD&noteId=a18MiXnmf8) that the combined model used the same choices. The paired interval for its difference from baseline crosses zero. A negative point estimate motivates a test, and the mechanism remains open.

**Cheap test.** Collect two sets of inputs to a late projection on the same examples, one before and one after changing upstream modules. Score the same candidates, including doing nothing, on both. Record the new rank of the old winner, its loss relative to the new winner and whether either beats doing nothing. If the old choice becomes costly, refresh the choices in just the affected region and rerun the joint model. If the old ranking holds, investigate whether the local metric rewards changes that hurt the task.

The [fallback experiment](https://openreview.net/forum?id=SycfZ4UmJD&noteId=SVDw7Ezf6d) shows why to log the actual actions. The same rule activated all 60 eligible feed-forward projections across two DuQuant models and just one of 60 with QuaRot. On QuaRot the forced-on variant had the higher mean in both models. Calibration differed across quantizers. [What the search, benchmarks and timings actually measured](readings/batch-004/SycfZ4UmJD.md)

## Stage D. Check whether a real improvement matters

### 10. Measure an unchanged rerun and keep a fallback

> Can the authors explain 1) why the iterative process sometimes yields worse results and 2) how this can be prevented?

[Reviewer AJv4, Two-pass Trajectory Calibration](https://openreview.net/forum?id=m8YL42U0m0&noteId=f6i9EHEJ2M) · [Accepted](https://openreview.net/forum?id=m8YL42U0m0&noteId=1NPFBZuuxp) · [Human-led estimate 50% · mixed](readings/d/m8YL42U0m0.md#reviewer-evidence)

In the [accepted two-pass calibration paper](https://openreview.net/forum?id=m8YL42U0m0&noteId=1NPFBZuuxp), fitting a codebook again after error compensation sometimes looked slightly worse. The [authors' response](https://openreview.net/forum?id=m8YL42U0m0&noteId=qYFoQpVLul) put the small four-bit reversals at 0.04% or less and measured 0.1–0.15% variation on identical reruns. Check what a number bounds before using it. In [the archived paper](readings/d/m8YL42U0m0.md), one model mean rises from 7.064 to 7.068, about 0.057%, and the largest adverse individual QuIP pair in Table 4 is +0.21%. The paired mean interval spans zero. At group size 128 the average instead worsens consistently. The authors also reported lower local reconstruction error in 99.4% of 31,248 layer measurements. [The reviewer raised their score](https://openreview.net/forum?id=m8YL42U0m0&noteId=fI9bc5dN0z).

**Test.** Repeat an unchanged run with the same calibration sample, hardware settings and seed. Separately vary the calibration sample. These estimate different sources of variation. For a proposed second pass, cache the first output residual R and correction D, where D is the new output minus the old one. The new residual is R − D. The exact squared-error reduction on those inputs is

`‖R‖² − ‖R − D‖² = 2⟨R,D⟩ − ‖D‖².`

A correction pointing in the right direction can still overshoot. Keep the first pass whenever this reduction is negative, then test on untouched inputs.

**Decision.** This rule protects the measured local objective. It cannot guarantee downstream accuracy or recover the time spent fitting the second candidate. If saving time is the goal, a skip decision must use information available **before** the second fit. Compare it with skipping the same number of randomly chosen, cost-matched fits.

### Put the baseline through the proposed execution path

> given the stated default of greedy decoding, could the authors explain these differences?

[Reviewer ZwAF, BitNest](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=TofwR1bQJx) · [Accepted](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=hOMtmt7qda) · [Human-led estimate 60% · substantive](readings/d/z8Y4Oua8RH.md#reviewer-evidence)

A greedy verifier should decide the next token regardless of who drafted it. Why, then, did three versions with the same nominal target score 82.4%, 82.2% and 81.6%? The [authors pinned kernel choices](https://openreview.net/forum?id=z8Y4Oua8RH&noteId=5iVDI3jfSH) and sent ordinary autoregressive decoding through the five-position verification pass. Now it reproduced both speculative versions token for token on 500/500 prompts for each of two models. A one-position invocation still differed. The draft had changed the arithmetic shape of verification.

**How much disagreement can a stable score hide?** In two separate ordinary runs, 282 of 500 completions differed. Only 24 flipped correctness, 13 down and 11 up. That is 56.4% string disagreement, 4.8% correctness disagreement and a net loss of 0.4 percentage points. Report all three. At the first diverging token inspect the top-two margin and replay the identical prefix with the same kernel configuration, shape and precision. An output guarantee must specify the computation it refers to. [Full reading](readings/d/z8Y4Oua8RH.md)

### 11. Require the selector to win on its own target first

> At 6 bits the matched controls actually score slightly higher on chrF, and at 7 bits the differences are small.

[Reviewer 1zFC, Qwen2-Audio quantization case study](https://openreview.net/forum?id=v5Z8GhEgnv&noteId=fuq5k1BqK4) · [Rejected](https://openreview.net/forum?id=v5Z8GhEgnv&noteId=30TyT5yGPy) · [Human-led estimate 80% · substantive](readings/d/v5Z8GhEgnv.md#reviewer-evidence)

A model selected for translation may lose the ability to recognize emotion in speech. Before saying the selector traded one skill for another, establish whether it bought any translation advantage.

The [Qwen2-Audio reply](https://openreview.net/forum?id=v5Z8GhEgnv&noteId=XKDsX8qnoI) describes choosing among seven plans on 387 development utterances and comparing them with simpler allocations on 508 held-out English-to-German utterances. At six bits the controls beat the selected plan by a reported 0.079 chrF with a paired 95% interval from 0.004 to 0.179. At seven bits the difference was −0.021 with an interval from −0.108 to 0.053. Higher chrF indicates closer character-level agreement with reference translations.

The [later breakdown](https://openreview.net/forum?id=v5Z8GhEgnv&noteId=PSDpkkeIrU) changes two plausible explanations. Every allocation kept the entire audio tower and projector at eight bits. In the expanded emotion test, every output was a valid label. Fourteen fewer correct fearful answers and ten fewer correct neutral answers account for a net loss of 23 across all eight classes. The other six classes together gained one. The expanded set includes the original 16 actors. It cannot count as a second independent experiment. [Reconstruct the speaker-level test and follow the discussion](readings/d/v5Z8GhEgnv.md)

**Test.** Freeze the winning configuration before inspecting held-out results. Evaluate it and a uniform or otherwise simple matched-budget plan on the original target and a second capability. Resample paired examples, clustering by speaker if the intended inference concerns new speakers. Track the cost of selecting a plan too.

**Decision.** If the data rule out a useful gain on either target, retire the selector for that use. If translation stays stable while emotion accuracy falls, translation is an inadequate diagnostic for that second skill. A deliberate trade-off requires evidence of gain on one axis and loss on the other. The diagnostic observation can stand on its own.

## Stage E. Test the hardware story before optimizing the kernel

### Does the budget ever change a decision?

> Appendix C.6.2 and Table 16 state that storage-only and storage-plus-decode optimization return the same assignments at all K-quant budgets.

[Reviewer grCy, Hardware-Aware Language Model Quantization](https://openreview.net/forum?id=gpqH98THyv&noteId=bMNcfoXQz4) · [Rejected](https://openreview.net/forum?id=gpqH98THyv&noteId=fTOE707n5A) · [Human-led estimate 70% · substantive](readings/batch-005/gpqH98THyv.md#reviewer-evidence)

In six comparisons, an accelerator really decoded faster. Removing the new latency constraint gave exactly the same choices. The useful discovery here is that [two 4.5-bit formats](readings/batch-005/gpqH98THyv.md) took nearly identical time to fetch, yet 106 versus 153 microseconds in the full kernel. The hardware study helped choose the menu. The six speedups cannot measure the extra value of a constraint that changed no orders.

1. Remove the constraint, compare actual assignments and find a tighter budget where they differ. At one such budget [the authors measured](https://openreview.net/forum?id=gpqH98THyv&noteId=8gy5aIFGcE) 9.90 tokens/s without the constraint and 10.91 with it. The target was 11.90. Here the constraint **helped and missed**.
2. Check prediction errors specifically on the formats the solver chose. If two equally good formats really take 10 ms and are priced at 9 and 11 ms, mean error is zero. Optimizing for speed picks the 9 ms estimate and inherits a full millisecond of optimism. In [a measured projection](https://openreview.net/forum?id=gpqH98THyv&noteId=P1BjEeWAwP), embedding a kernel in the running model reversed the ordering.
3. After fixing the predictor, repeat on fresh workloads. [A follow-up](https://openreview.net/forum?id=gpqH98THyv&noteId=GKUguVRW1e) elicited [three models by five length settings](https://openreview.net/forum?id=gpqH98THyv&noteId=NKrkwhbdvX). All fifteen throughputs remained below target by 1.6–3.5%. Seven of fifteen missed by more than 3% using the printed rates. These settings share models and allocations, so they are not fifteen independent replications.

Keep three columns in any optimization paper. How often did the new rule change a choice? How much did it improve the outcome where it changed one? How often did the selected solution actually meet its promise?

### 12. Charge for every resident byte and every shared read

> Under the same total resident-memory limit, where does IncMoE offer a better quality-latency trade-off than fixed-precision deployment?

[Reviewer XP1A, IncMoE](https://openreview.net/forum?id=DIQey66k9W&noteId=T05EpgiKFB) · [Rejected](https://openreview.net/forum?id=DIQey66k9W&noteId=XbOkAT9BoG) · [Human-led estimate 70% · substantive](readings/b/DIQey66k9W.md#reviewer-evidence)

A representation that executes at four bits on average may require an eight-bit parent plus indexing data in memory. The [IncMoE Mixtral measurements](https://openreview.net/forum?id=DIQey66k9W&noteId=RUkMaIaCl1) make two useful comparisons. At a four-bit execution budget, dynamic allocation improved perplexity from 5.84 to 5.68 over uniform truncation of the same representation. Fixed GPTQ-4 delivered 5.60 at 36.18 ms/token versus 37.62 for IncMoE-4. The latter still had a small lead in the six-task average, 63.54 versus 63.30.

**Test from recorded requests.** Keep separate totals for resident bytes, requested bit planes and distinct planes that must be loaded. If two tokens request two and four nested planes from one shared tile, the sum of requests is six. Serving both at the longer prefix fetches four distinct planes once if reuse is perfect, but performs eight token-plane operations. The [authors reported](https://openreview.net/forum?id=DIQey66k9W&noteId=JQmlwpptKx) that promotion to the longest requested prefix raised four target bits to 4.24–4.32 executed bits at batch sizes four and eight on Mixtral.

**Decision.** For one operating point, compare with a fixed checkpoint under the same memory ceiling and quality requirement. For multiple operating points, replay the actual sequence of requests and charge the fixed alternatives for any switching or extra copies they require. Flexibility earns its keep only if demand uses it.

### 13. Calculate the overhead that would erase the gain

> Please measure unpacking, dispatch, refinement, and storage-access costs, and compare the additional overhead with the reported break-even allowances.

[Reviewer MhwE, BitLift](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=i51OS6SS2p) · [Accepted](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=nS6E5yz2DS) · [Human-led estimate 70% · substantive](readings/c/dMu09wVQ9Y.md#reviewer-evidence)

In [accepted BitLift](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=nS6E5yz2DS), experts can be fetched from slower storage. An inexpensive feasibility calculation uses the **exposed** transfer time, the part that blocks progress. Under serialized transfer, saving ΔB bytes per token at bandwidth b can spare `ΔB / b` seconds. If transfers overlap compute, measure the exposed difference directly.

The [BitLift reply](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=puZGF8M1NK) reports 141.6 versus 115.7 MB/token, including metadata. At an imposed 4 GB/s with decimal units, that saves about 6.48 ms/token in the serialized model. The measured whole-model difference was 42.15 − 35.80 = 6.35 ms/token. At 2 GB/s it grew to 13.08 ms/token. This was batch-one decoding on an A100 with rate-limited host transfers. Physical flash behavior and larger batches remain separate tests.

**Test.** On a trace, count transfer bytes including misses, indices and padding. Time the unavoidable added dispatch and unpack work on representative shapes. Vary the imposed transfer rate. If the mechanism is saved traffic, latency savings should broadly follow inverse bandwidth while transfers dominate. A gap that stays flat calls for a different explanation.

**Decision.** If unavoidable *extra* work on the critical path exceeds the best plausible saving from that traffic reduction, stop optimizing for that workload. A prototype slower than the bound is weaker evidence because some of its overhead might be removable. Compare with test 12. A representation can lose when all weights fit and win when storage transfers dominate.

## Before calling it a replication, test the shared code

> A control that uses the same layer replacement but keeps the original weights would test that step, and a BF16 arm would test the reference.

[Reviewer j4Lc, frozen-candidate verification](https://openreview.net/forum?id=34MhzBZmew&noteId=78vYApin7p) · [Rejected](https://openreview.net/forum?id=34MhzBZmew&noteId=eY7fzqNzBZ) · [Human-led estimate 70% · substantive](readings/batch-001/34MhzBZmew.md#reviewer-evidence)

Three quantizers appeared to damage a model's ability to judge proposed answers. The authors had fixed the candidates, repeated the test across implementations and bootstrapped whole problems. The confidence interval excluded zero. All three paths still shared a scorer. The [chair](https://openreview.net/forum?id=34MhzBZmew&noteId=wMnnKYXj19) reports that correcting verifier scoring eliminated the central 7B result. The available notes do not identify the exact defect or which check exposed it. [What survived the correction](readings/batch-001/34MhzBZmew.md)

**Use one example as a control.** Save the original tokens, the exact candidate strings, raw logits at the scored positions, winner and label. Run those through the evaluation path with the original model, then with the new layer wrappers and untouched weights, then with quantization enabled. Independently compute one winner from the raw logits. A mismatch before quantization localizes a broken control. A change only under compression still needs a check that the new winner changes correctness.

**When fixing a bug, rerun the explanation too.** In [One Token Owns the Calibration Hessian](readings/d/nsIAFF5JI9.md), removing stale cache entries left the headline collapse intact. Yet a suspect matrix transplanted into a previously healthy checkpoint changed from 56.7 to 17.4 on IFEval. The old run had suggested the receiving network tolerated the damage. Saving the headline while retaining its old explanation would have taught the wrong lesson.

## Tests you can run from the published table

### When the rows barely move, identify a term that has to move

> Table 3 is nearly constant across bit widths (W3 11.86/11.97, INT4 GPTQ 12.21/12.33, FP8 11.64/11.72), although the mask share scales with $1/b$.

[Reviewer MJAW, PICO](https://openreview.net/forum?id=CzIctGOUNV&noteId=snvYnd9prI) · [Rejected](https://openreview.net/forum?id=CzIctGOUNV&noteId=1sRLZRfqKd) · [Human-led estimate 80% · substantive](readings/batch-002/CzIctGOUNV.md#reviewer-evidence)

Suppose an encoder stores half the original bits plus one mask bit per weight. Before charging any corrections, it can save at most `1/2 − 1/b` of a dense b-bit checkpoint. Changing from three to eight bits moves that ceiling from 16.67% to 37.50%. Equal realized savings are possible. They require the remaining overhead to absorb almost 21 percentage points. Ask for its components.

The [authors' response](https://openreview.net/forum?id=CzIctGOUNV&noteId=bRPljXGg07) resolves two surprises in opposite ways. At 60% sparsity the apparent violation of the ceiling disappeared when they specified a different code width. At 50% sparsity, the near invariance exposed an export bug. Accuracy used the intended models, but the storage code got four-bit indices for both W3 and FP8. With the corrected export, Qwen3-32B with ALPS went from 11.97% to **4.16%** savings at W3 and from 11.83% to **26.29%** at FP8. [The paper and the rest of the exchange](readings/batch-002/CzIctGOUNV.md) also show why a smaller file can require a larger decoder.

**Try it on your own data.** Pick two deliberately distant settings. Predict how one mandatory cost should change between them. Inspect a serialized example from each run, then reconcile the observed total with its components. A correct accuracy table can sit beside an incorrect storage table if the two programs read different files.

### Give an alternative explanation the largest effect the data allow

> 1-bit quality improvement may be confused by generation length and truncation rate

[Reviewer NhdJ, Disaggregated Quantization](https://openreview.net/forum?id=pBIUl16cPA&noteId=EQQoPvPasx) · [Accepted](https://openreview.net/forum?id=pBIUl16cPA&noteId=R1S7tfxZYp) · [Human-led estimate 70% · substantive](readings/d/pBIUl16cPA.md#reviewer-evidence)

On 1,730 visual questions, a new prompt processor raised accuracy from 24.39% to 59.65% with the same decoder. Could it just have rescued answers that previously hit the length cap? [Tables 5 and 8](readings/d/pBIUl16cPA.md) give an unusually useful answer. The baseline truncated on 24.57% of questions. Even if every affected answer changed from wrong to right, it could contribute at most 425 of the 610 net additional successes. **At least 185 net successes came from other questions.** The remaining effect could still involve better answer formatting, different stopping behavior below the cap or sampling variation.

Why avoid simply subtracting the two truncation rates? We do not know which questions hit the cap in both runs. The next table should cross the two outcomes for each question, distinguishing truncation, failed extraction, a wrong answer and a correct answer. Keep the same items in the denominator. Dropping all failed parses from each arm would change who gets evaluated.

**General rule.** For binary accuracy, an explanation that can affect only a fraction *f* of the items can buy at most *f* of the absolute gain. Apply the bound to the actual evaluation weights. On an average of task means, an item in a small task can count far more than an item in a large one.

### Recompute the winner, including the sign of the penalty

> How is the complexity penalty defined?

[Reviewer WdNX, Elucidating the Design Space of FP4 Training](https://openreview.net/forum?id=OEXOAMvsc6&noteId=tLtFJaQGps) · [Rejected](https://openreview.net/forum?id=OEXOAMvsc6&noteId=0nPuQMseB4) · [Human-led estimate 60% · substantive](readings/b/OEXOAMvsc6.md#reviewer-evidence)

The [reply](https://openreview.net/forum?id=OEXOAMvsc6&noteId=dpTQpCDu90) specifies the full-precision validation loss as the reference. Try the formula on a run that loses to the reference. If the relative gain is −.10, dividing by one plus a cost of four produces −.02. The expensive run beats an otherwise identical free run when larger scores win. Splitting positive and negative rows still leaves the reversal among the negative ones.

Then check two actual rows. The submitted file ends at the references. The [authors’ preprint, Table 4](readings/b/OEXOAMvsc6.md) gives two 1B runs of the same format and optimizer with BF16 reference loss 3.487.

| Run | Loss | Cost points | Printed score | From the printed equation |
|---|---:|---:|---:|---:|
| Without stochastic rounding | 3.620 | 1.5 | **−.057** | −.0153 |
| With stochastic rounding | 3.608 | 2 | −.069 | **−.0116** |

The equation selects the other run. Multiplying relative gain by the cost points reproduces those printed scores. We cannot tell from two rows which rule actually pruned the sweep. This discrepancy is our calculation, separate from the reviewer's question.

**Test a decision rule before using it to discard experiments.** Give it two equal-quality candidates with unequal costs on both sides of the reference. Then reproduce a real near-tie. If the choice changes, preserve raw quality and measured cost separately until the discrepancy is explained.

### Could the reported metric have occurred?

> The reported 0.7611 is not a possible AUROC with 8 positive and 15 negative patients, since attainable values are multiples of 1/240.

[Reviewer NcXz, Temporal Structure in Contrastive EEG Representation Learning](https://openreview.net/forum?id=GXwXAz1F9u&noteId=U1tgwN87tc) · [Human-led estimate 80% · substantive](readings/batch-010/GXwXAz1F9u.md#reviewer-evidence)

The authors wanted to improve a representation by giving less weight to nearby windows from the same person as negative examples. A secondary experiment reported very little loss after quantization. [Table 11 and the review record](readings/batch-010/GXwXAz1F9u.md) put the original score at 0.7667 and the compressed one at 0.7611. Before asking whether the gap matters, try to construct either number from the stated experiment.

There are 8 × 15 = 120 positive-negative pairs. A win contributes one, a tie one half. On one unweighted split, doubling the numerator gives an integer and the denominator becomes 240. The original score can be 184/240. The neighboring values around the compressed score are 182/240 = 0.75833 and 183/240 = 0.76250. Neither rounds to 0.7611.

**What to request.** Ask for the 23 scores, the grouping rule for windows and the number of models being averaged. A mean over seeds or a weighted metric can leave this grid. The [chair reports that the authors withdrew the INT8 results](https://openreview.net/forum?id=GXwXAz1F9u&noteId=zbMxVCx5Df). The underlying self-audit is unavailable here. The arithmetic supports a reconciliation request. It cannot identify what the authors did.

The same test works for success fractions, exact-match counts and paired win rates. Include ties, macro-averaging, exclusions and the displayed rounding convention. If a table falls outside the feasible set, stop interpreting differences until the unit of aggregation is known.

## When the evaluator is the contribution, try breaking a pass

> The contracts are tested much less for false acceptance than for false rejection.

[Reviewer Wsiv, QKernelBench](https://openreview.net/forum?id=TwxNTmH7Fu&noteId=qsFD4LRDrS) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/batch-004/TwxNTmH7Fu.md#reviewer-evidence)

Start with the authors' [three-number example](https://openreview.net/pdf?id=TwxNTmH7Fu#page=3). Divide 0.5, 1.5 and 127 by one and round ties to even. The codes are 0, 2 and 127. The contract also allows a scale one float32 step above one. Now 1.5 lands just below the tie, so 0, 1 and 127 are correct. Take these last codes and return them with the original scale. Separate tests that accept those codes and the reference scale must pass this **wrong pairing**. Recomputing the codes at the submitted scale catches it. This is a useful result even if the benchmark rankings never generalize.

Now apply the same skepticism to the proposed judge. On the same 527 kernels, [Appendix K.6](https://openreview.net/pdf?id=TwxNTmH7Fu#page=31) changes the apparent number of wrong kernels that a competing rule accepted from **30 to five**. The other 25 had been wrongly rejected by the new judge. The investigators read failures, reconstructed lawful alternatives, and repaired the contracts. No change revoked a pass. Freezing the repaired contracts and reading every failure in a fresh round is valuable. A too-permissive judge could still sail through this check.

**The smallest new test.** Give someone who did not write the rules a random sample of passes, including cases on which both judges agree. Have them derive a check from the user requirement before seeing the verdicts. Also ask for a deliberately wrong output that fits inside a declared tolerance. Keep this stress test out of the estimate of how frequently genuine outputs fail.

[Reviewer igUF](https://openreview.net/forum?id=TwxNTmH7Fu&noteId=cpdaR28zHM) asks a third question. Do the observed disagreements hurt users? In [Table 6](https://openreview.net/pdf?id=TwxNTmH7Fu#page=19) a deliberate change from rounding to truncation sent perplexity from 11.398 to 6648.1. The two observed clamp and tie defects changed it by zero and .003. Skipping quantization entirely gave the best perplexity. Demonstrating that a mistake is possible, estimating its prevalence and measuring its consequences require different examples. [Paper and reviews](readings/batch-004/TwxNTmH7Fu.md)

## How well would a perfect answer score?

> What are the chance-level and maximum achievable scores for each metric?

[Reviewer dteT, Retrieving by Frequency](https://openreview.net/forum?id=a5346D02pA&noteId=glDJZFNXbG) · [Rejected](https://openreview.net/forum?id=a5346D02pA&noteId=Hyz768wuSm) · [Human-led estimate 80% · substantive](readings/batch-037/a5346D02pA.md#reviewer-evidence)

A language model reads a block that encodes categorical facts on different frequencies. It must emit 32 extra fields in a fixed order. It gets almost all fields right individually and almost never gets the whole record right. Errors cluster on the highest frequencies. Before proposing a better encoder, notice what else increases with frequency. **Those fields are printed last.**

The reviewer reports tokenizing the correct outputs for LFM2.5. They need 256–289 tokens. The experiment stops at 250. Truncate a perfect response and run the released scorer. The reviewer predicted about 93% per field and 2% jointly. The scorer could accept bare values, so losing part of a field did not automatically rule out a pass.

| Same checkpoint and 500 samples | Per field | All 32 |
|---|---:|---:|
| [Rerun at 250 tokens](https://openreview.net/forum?id=a5346D02pA&noteId=JBBw59GXEd) | 93.0% | 2.2% |
| At 512 tokens | 100.0% | 100.0% |
| Without the memory block, across four models under strict scoring | 25.0–27.5% | 0% |

The model does use the block. The original curve gives little reason to blame high frequencies. To distinguish the encoding from ordinary position effects, vary the order of printed fields independently of the frequency assignment. [The authors left shuffling open](https://openreview.net/forum?id=a5346D02pA&noteId=g4Vry2rOdF).

**The reviewer predicted a second failure before the authors reran it.** Five-hop questions consult 4,825 values, yet their references state only 4,015 of them. Even reproducing the reference exactly would state only 83.2% of what the metric looks for. A model could add unstated values, so this is a reference score, not an absolute maximum over every possible string. The [authors' LFM2.5 recount](https://openreview.net/forum?id=a5346D02pA&noteId=q2M2TQfoL0) gives 82.9% on all consulted values and 99.3% on the ones the reference states. The higher score says nothing direct about the 810 omitted intermediates. To test their use, change one intermediate at a time so the correct final answer changes.

**Run this before interpreting a capability cliff.** Feed the reference through the actual tokenizer, stop rules, truncation, decoding and parser. Score a copy of the question and a wrong answer with the right format. Plot the resulting curves alongside the model's curve. Investigate any failure you can predict without using a model. [Full paper, control experiments and code discrepancies reported during review](readings/batch-037/a5346D02pA.md).

## When a baseline collapses, change the wrapper

> Do the conclusions change with neuron permutation alignment before merging, or with in-domain calibration for REAP?

[Reviewer TXTu, Compress for Recoverability](https://openreview.net/forum?id=xP0AsDPofp&noteId=eGaNrg6xXK) · [Human-led estimate 80% · substantive](readings/batch-015/xP0AsDPofp.md#reviewer-evidence)

The authors ask which compressed model can be repaired most effectively with a limited number of weights streamed from the host. A simpler alternative just removes experts and transfers nothing. At 16× compression the simple method appears to collapse on math. The [authors’ new comparison](https://openreview.net/forum?id=xP0AsDPofp&noteId=SjRvqt5o4a) changes which experts are kept by changing what the pruning method sees during calibration.

| Inputs used to select experts | Bare pruned model on GSM8K |
|---|---:|
| Plain C4 text | 15.6% |
| Math training problems as plain text | 41.8% |
| The same problems in the evaluation chat format | 80.6% |

The final formatting change buys 38.8 points, more than the 26.2 points from changing content first. The streamed method's stacked result is 83.2%. Yet the recalibrated pruning list gives up 4.8 points on an eight-task average and trails by 8.9 points on instruction following. These are reported point estimates. They leave room for a single versatile checkpoint and for a deployment that can afford no transfer traffic.

[TXTu raised soundness and held the overall rating](https://openreview.net/forum?id=xP0AsDPofp&noteId=Tw5Xvqcriq). The comparison was informative precisely because it narrowed the claim. The [paper and discussion](readings/batch-015/xP0AsDPofp.md) also contain a separate test of causal selection. Keep it separate from this baseline correction.

**The missing fourth cell.** Apply the chat wrapper to the generic corpus too, then compare content and formatting within each condition. Use the same calibration token budget and track truncation, special-token frequency and the selected expert sets. A change in expert identity gives a mechanism to test. A matched budget tells you whether the formatting benefit was purchased by seeing more tokens.

## Multiply by the number of predictions

> can you report held-out total AR loss per image, including prefix cost, and no-CFG gFID at temperature 1?

[Reviewer J56n, Autoregressive Visual Generation Needs a Prologue](https://openreview.net/forum?id=g6w4ffwXA6&noteId=YiQae3gITG) · [Rejected](https://openreview.net/forum?id=g6w4ffwXA6&noteId=1g4yNCUqXN) · [Human-led estimate 70% · substantive](readings/batch-039/g6w4ffwXA6.md#reviewer-evidence)

The [paper](readings/batch-039/g6w4ffwXA6.md) adds 16 learned symbols ahead of an image's 256 visual tokens. The frozen variant keeps the visual tokenizer fixed, making it possible to price the extra information directly. The [answer](https://openreview.net/forum?id=g6w4ffwXA6&noteId=NHkrVEMstH) gives nats per token on 50,000 validation images. The reviewer asked for nats per image.

| Predicted sequence | Mean nats per token | Tokens | Approximate nats per image |
|---|---:|---:|---:|
| Frozen visual codes | 7.73 | 256 | 1,978.88 |
| Prefix, same visual codes and end token | 7.31 | 273 | 1,995.63 |

**The apparent saving becomes a cost of roughly 16.75 nats per image.** Even allowing half a hundredth of rounding on each mean changes the difference by at most 2.645 nats. The visual predictions save about 256 × (7.73 − 7.54) = 48.64 nats. The prefix alone costs 16 × 4.10 = 65.60. These are rounded component estimates. Avoid treating the small discrepancy as a measured negative end-token cost.

At temperature one without guidance, generation FID improves from 27.68 to 18.51. Keep that result. The total above measures the observed joint code, while image likelihood would have to account for alternative prefixes. Decide which outcome matters before declaring a winner. For a quantizer, multiply each rate by its own symbol count and include scales, index streams and exceptions. Separately measure the quality that extra information buys.

## Find the setting where the competitor becomes your method

> According to the paper’s cost formula, SQKR with k=1 requires only 17/19 bits, which is lower than SSTQ’s 20/22 bits.

[Reviewer nG6R, SSTQ](https://openreview.net/forum?id=W8MNmj29ws&noteId=duqUYavKZA) · [Rejected](https://openreview.net/forum?id=W8MNmj29ws&noteId=c4MdUYMYDN) · [Human-led estimate 80% · substantive](readings/batch-036/W8MNmj29ws.md#reviewer-evidence)

The [study](readings/batch-036/W8MNmj29ws.md) pays for an address every time a client sends a coordinate. The comparison pays four addresses for the baseline, one for the new method. Set both counts to one and use a single sign bit. Given a coordinate y bounded by B, both first choose the positive endpoint with probability (1 + y/B)/2 and then randomize the label in the same way. The [reply](https://openreview.net/forum?id=W8MNmj29ws&noteId=wIrI4eADR9) confirms identical message distributions at that setting. There goes any claim that the new method *inherently* needs fewer bits than this competitor.

Now spend **one** extra bit on a more precise value. When every update hits the clipping boundary, Fashion-MNIST accuracy goes from 62.87 to 62.69%. A second experiment with looser clipping **and** recentered inputs gives 64.37 to 67.63%. Holding the input pipeline constant and measuring the share of updates at the boundary would help identify which change makes extra precision pay. The [fixed user-budget study](https://openreview.net/forum?id=W8MNmj29ws&noteId=qg85Tommjy) also favors different widths at different privacy settings.

For any new coding scheme, find the smallest setting shared with an established one. Check that the two implementations agree there, then price one extra index, level or exception at a time. A useful contribution can survive as a prediction of when to pay for it.

## Check feasibility before debating overfitting

> Freezing a candidate before it is evaluated does not fix this.

[Reviewer jik3, AutoCache](https://openreview.net/forum?id=DMUfRers4X&noteId=TMJq6gMT1t) · [Rejected](https://openreview.net/forum?id=DMUfRers4X&noteId=4u9Y06x0t6) · [Human-led estimate 70% · substantive](readings/batch-032/DMUfRers4X.md#reviewer-evidence)

The [controller](https://openreview.net/pdf?id=DMUfRers4X#page=6) freezes each program, scores it on validation data and passes aggregate scores to later proposers. The search still learns from those examples. Freeze the winner and evaluate it once against baselines on the same untouched requests. If you use that result to pick another winner, reserve another test set.

Before running anything, check the literal 95% retention target. On [Qwen](https://openreview.net/pdf?id=DMUfRers4X#page=21) the 291.7× row reports 91.7 and the matching uncompressed subset 97.2. Giving the compressed score every rounding advantage yields 91.75 / 97.15, about **94.44%**. On [Nemotron](https://openreview.net/pdf?id=DMUfRers4X#page=22) the corresponding favorable ratio is 92.35 / 97.25, about **94.96%**. Both fall short. The [appendix](https://openreview.net/pdf?id=DMUfRers4X#page=20) acknowledges retained accuracies below the advertised floor. This is a separate issue from optimism about unseen prompts.

For a more revealing second test, check whether the target even depends on what you compressed. In [the recurrent-state experiment](readings/batch-032/DMUfRers4X.md), zeroing an entire component changes Ling's RULER score by +.01 and its MRCR score by −.20. A codec that preserves the first score has passed a much weaker test of that component. Always include the zero-information endpoint.

## Subtract the speedup from the speedup

> the 15.5 s saving is larger than the 6 to 8 s saved on the glasses and the difference is not explained.

[Reviewer 7shF, SAGE, follow-up](https://openreview.net/forum?id=ECMhMhrx4X&noteId=SQ2VmlqA81) · [Rejected](https://openreview.net/forum?id=ECMhMhrx4X&noteId=cXvSrHxUM1) · [Human-led estimate 80% · substantive](readings/batch-032/ECMhMhrx4X.md#reviewer-evidence)

A practical first check on a systems claim takes one subtraction. Ask where the rest of the time went. The authors had improved a visual encoder and compressed a network message. It would be tempting to credit the extra saving to the network.

The [breakdown on the same requests](https://openreview.net/forum?id=ECMhMhrx4X&noteId=zgL2a22q4q) puts 6.563 of 15.549 seconds in inference and 8.108 seconds inside a host process interval outside the native timer. Retrieval saves just 0.182 seconds. The authors leave the process difference unattributed. [Crossing the two interventions](https://openreview.net/forum?id=ECMhMhrx4X&noteId=K9NSaqgMRu) reveals that adding the codec actually **costs** 0.315 seconds of device computation on the common low-resolution grid. It saves bytes. Reducing resolution supplies the compute gain.

There is another free check on the *same* result. In one branch the [device accuracy table](https://openreview.net/forum?id=ECMhMhrx4X&noteId=8AAivcZG6z) describes 617 images. In another [it describes 335](https://openreview.net/forum?id=ECMhMhrx4X&noteId=CX2s31IFXU). At one hit or miss per image, 55.52% is possible as 186/335. At 617, 342 hits give 55.43% and 343 give 55.59%. The [reading](readings/batch-032/ECMhMhrx4X.md) checks all five rates. This is our observation. Ask which cases reached the scorer, whether any had extra weight, and whether that subset also defines the latency workload.

Use means of disjoint intervals over the same requests for subtraction. Medians of different runs need not add up. An unexplained saving belongs in the total users experienced under that protocol. It supplies no evidence for the proposed mechanism until a controlled test assigns it.

## Turn a negligible cost into a workload

> That fraction would imply that HNSW performs on the order of $> n$ distance computations per query, which seems implausible.

[Reviewer 6PQd, Panorama, follow-up](https://openreview.net/forum?id=D60hnNQl0Z&noteId=XSpet7H0AL) · [Rejected](https://openreview.net/forum?id=D60hnNQl0Z&noteId=jrnXEyW2bz) · [Human-led estimate 80% · substantive](readings/batch-044/D60hnNQl0Z.md#reviewer-evidence)

The [first answer](https://openreview.net/forum?id=D60hnNQl0Z&noteId=T7uvYLgGX8) put a dense rotation at just 0.0047% of search time. Grant that it costs only as much as 100 vector comparisons. At that fraction, the implied total is about 2.13 million comparisons' worth of time, on a database of **one million vectors**. Graph traversal has other costs, so this is a diagnostic. It suffices to ask for the two numbers used in the division.

[The correction](https://openreview.net/forum?id=D60hnNQl0Z&noteId=1uhfRBtJ3f) identifies a single query in the numerator and a hundred-query batch in the denominator. Now 0.47% implies about 21,300 comparison equivalents. The [paper record](readings/batch-044/D60hnNQl0Z.md) checks what applying that same correction does to the rest of the table.

The [same reviewer](https://openreview.net/forum?id=D60hnNQl0Z&noteId=jMqJsQ030t) acknowledges missing the residual norms in another objection. Weight each check separately. The successful timing check does not make the geometric objection right. The mistaken example does not undo a factor of a hundred.

## Can the proposed cause ever turn on?

> Since the relative-error assumption implies $Q(0)=0$, the stated updates appear to keep them at zero.

[Reviewer t7ve, On the Convergence of Low-Precision LoRA Training](https://openreview.net/forum?id=F00jJY7VNn&noteId=PpuOQI6ZZj) · [Rejected](https://openreview.net/forum?id=F00jJY7VNn&noteId=DS39O3WY3b) · [Human-led estimate 80% · substantive](readings/batch-032/F00jJY7VNn.md#reviewer-evidence)

The authors observe more error with wider adapters. They explain it as rounding error accumulating in spare directions. Start with the initialization. In the stated noiseless problem, every spare column of one factor and its paired row of the other start at zero. Each side supplies the multiplier for the other's update. Quantization preserves zero, so neither can move. A loose bound allowing extra error is compatible with a trajectory in which the proposed cause stays off forever.

We [tested the recurrence](readings/zero_directions.py) on a small problem. Two widths give identical products at every step even though both experience rounding error. Changing one spare entry on just one side preserves the initial product and allows the trajectories to separate. This positive control demonstrates that the test can register the difference.

Before buying another training run, log the proposed cause at initialization and one step later. Check the initial singular values before taking square roots. Then deliberately make the path active without changing the initial prediction. The [full reading](readings/batch-032/F00jJY7VNn.md) distinguishes what follows by induction from possible explanations of the published figure. There is no archived author reply resolving that discrepancy.

## Replay the result you most believe

> How does the Appendix C configuration differ from these runs, particularly in its amplitude schedule and training protocol, and are the seeds matched?

[Reviewer reun, Stable-LoRA+](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=hCtoC94QBj) · [Rejected](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=eSCLzaP00a) · [Human-led estimate 80% · substantive](readings/batch-041/t1JWQsnZ6C.md#reviewer-evidence)

The reviewer praised the 7B ablation. The added penalty appeared to help in every seed, by 1.36 percentage points on average. Then a simpler appendix row scored 82.94%, a little above the full recipe at 82.89%. Why was disabling the penalty in the main table so much worse at 81.53%?

The seeds matched. So did training precision. The [authors traced launch flags](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=IXkjLOkuIM) and noticed the disabled arm took more than twice as long to evaluate. It alone used NF4 for scoring. Replaying the same adapters in BF16 added about 1.30 points at 7B. The evaluator also loaded an old scaling coefficient. [Matching precision and restoring the final scale](https://openreview.net/forum?id=t1JWQsnZ6C&noteId=X2Gord23VD) leaves +0.08 points under NF4 and −0.05 under BF16. The authors withdrew both the claimed effect and its apparent dependence on model size. The mismatch mattered less at 14B.

**A repeated bias can win every paired seed.** Start with the cheapest existing asset, a saved checkpoint. Run it through both evaluation commands. Check the loaded configuration, prediction differences per example and wall time. Only then repeat training. The [full reading](readings/batch-041/t1JWQsnZ6C.md) follows the authors' subsequent attempt to make the penalty exert a measurable force and distinguishes the change in geometry from the change in accuracy.

## Did the proposed intervention actually run?

> Was the Section 4 lambda-W bias actually integrated into Qwen2-VL?

[Reviewer RDST, Bridging Shannon Surprisal and Latent Geometry](https://openreview.net/forum?id=G1TNQTH7F1&noteId=yM9ZrZ7CHT) · [Rejected](https://openreview.net/forum?id=G1TNQTH7F1&noteId=KTa01w3bOm) · [Human-led estimate 80% · substantive](readings/batch-032/G1TNQTH7F1.md#reviewer-evidence)

A new score is used to describe three decisions. Assigning 5% of the vectors 16 bits, 55% eight and 40% four produces the promised 57.5% nominal saving for **any permutation** of the scores. The example in which a model notices a red light uses the score to select seven frames before inference. Neither observation tells us whether the proposed change inside the attention layers helps.

[The reply](https://openreview.net/forum?id=G1TNQTH7F1&noteId=utBiUMeKFA) confirms the example used frame selection alone. Then the authors do the much more interesting test. Hold 4,608 visual tokens fixed. Replay the question with the bias turned off and check that logits match the original within 0.0002. Turn it on at layer 14. Out of 224 scenes, 38 answers improve and 15 deteriorate. The net gain is 10.27 percentage points. For that comparison the paired probability under equal odds of improvement and deterioration is 0.00219.

[The follow-up](https://openreview.net/forum?id=G1TNQTH7F1&noteId=WVFbHY6YEG) accepts that gain. It also asks what the particular geometry bought. The task has one evidence pair among 127 repeated background pairs. Frequency weighting scores 72.77%, against 71.88% for the static proposal. Distinguish three questions. Can changing attention help? Does this score exploit anything beyond repetition? Does it preserve quality when precision actually falls? Only the first has a clear positive answer here.

**Before scaling a unified method, test its three decisions separately.** Shuffle the precision assignments at fixed bytes. Compare selectors on independently labeled clips with identical token counts. Replay internal weighting with identical inputs. A good theory could make a common prediction about which examples should benefit in all three tests. [The full reading](readings/batch-032/G1TNQTH7F1.md) proposes one way to check it.

## Give the competitor the ordinary version of the trick

> If gradient checkpointing is applied to other reference methods, e.g. QA-LoRA, in a similar way, what would be the memory consumption?

[Reviewer XqgE, EQuA](https://openreview.net/forum?id=SYRtf6TQot&noteId=20zZ7o6C17) · [Rejected](https://openreview.net/forum?id=SYRtf6TQot&noteId=bnYz4d4eyo) · [Human-led estimate 70% · substantive](readings/batch-047/SYRtf6TQot.md#reviewer-evidence)

A large frozen branch can still cost a lot during the backward pass. The authors split off the trainable channels and calculate selected input gradients directly. The reviewer suspects ordinary checkpointing explains the reduced peak. Separate the question about **cause** from the question about **choice**. The same [response](https://openreview.net/forum?id=SYRtf6TQot&noteId=vuNmLiAzkl) answers both.

At fixed 29.9M trainable parameters, retaining the usual backward graph costs 67.6 GB. Excluding the broad branch cuts this to 18.6 GB, with the Kvasir score falling from .918 to .881. Adding back selected derivatives keeps 18.6 GB and recovers .910. The split really does save memory. Now change the comparison.

| Method | Peak GB | Hours per epoch | Kvasir score |
|---|---:|---:|---:|
| QA-LoRA | 68.9 | 0.55 | .923 |
| QA-LoRA with ordinary checkpointing | 16.4 | 0.83 | .923 |
| EQuA | 18.5 | 0.52 | .915 |

With a 17 GB budget only one fits. With 20 GB and 0.6 hours per epoch only a different one fits. With 20 GB and a .920 quality floor the answer switches back. These choices use the reported peaks, so leave headroom on a real device. The proposed speed benefit under a memory limit survives even though the claim to the lowest memory fails. A reviewer can have an incorrect causal suspicion and propose exactly the comparison that matters.

[Full case, including the two saved masks and the cost of recovering gradients](readings/batch-047/SYRtf6TQot.md)

## Ask for the two numbers that would reverse the story

> For example, results for XCodec2 with a 16,384-sized codebook and XCodec2+SG with a 65,536-sized codebook would offer a fuller view

[Reviewer wwUD, Self-Guidance](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=CuEQr5vbHi) · [Rejected](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=laOu5atuRS) · [Human-led estimate 70% · substantive](readings/batch-050/lCaU7NlZ1I.md#reviewer-evidence)

The original comparison cut word error by 5.01 points. It also changed the vocabulary. Here are the [two missing measurements the authors supplied](https://openreview.net/forum?id=lCaU7NlZ1I&noteId=pNK7cZATdz), in bold. Lower word error is better.

| Audio vocabulary | Ordinary training | Add self-guidance | Effect of guidance |
|---:|---:|---:|---:|
| 65,536 | 33.03 | **35.07** | +2.04 |
| 16,384 | **28.78** | 28.02 | −0.76 |

Read the diagonal by both paths. Shrink the vocabulary first and you recover 4.25 points before guidance does anything. Add guidance first and you *lose* 2.04, then recover 7.05 by shrinking the vocabulary. A statement that vocabulary explains 85% of the gain would silently choose one path. The difference between the two guidance effects is 2.80 points. With this interaction, report both conditional effects. Ask for paired uncertainty before declaring a population reversal.

**Keep the other metrics in view.** The automatic speech-quality score improves with guidance in both rows, by 0.06 and 0.07. The smaller vocabulary with guidance is still an attractive operating point. The lesson is about an explanation that fails while the product choice survives. [Paper, other reviewers and mechanism check](readings/batch-050/lCaU7NlZ1I.md).

## Rebuild the evaluator from the shape of its input

> For results on EMOTIC, why mAP is so high while the recall and F1 are modest?

[Reviewer Z2WH, CAREFL](https://openreview.net/forum?id=Zj6lH9ICjP&noteId=YIpdTTkV8I) · [Rejected](https://openreview.net/forum?id=Zj6lH9ICjP&noteId=g2gYRKtcDY) · [Human-led estimate 70% · substantive](readings/batch-048/Zj6lH9ICjP.md#reviewer-evidence)

The reported mean average precision is 96.49%, recall 35.95% and F1 50.36%. The model emits a list of labels. The [reply](https://openreview.net/forum?id=Zj6lH9ICjP&noteId=aOvAXNE0F2) points to class imbalance and says the most common label appears in half the samples. Before asking for more runs, ask what went into the metric.

**If the scores were binary**, there are only two groups per class. Admit the predicted positives and cover a fraction R of the actual positives at precision P. Admit everyone else and cover the remaining 1 − R at the class prevalence π. The noninterpolated average precision is

**AP = RP + (1 − R)π.**

Suppose prevalence is at most half in every test class, and both reports average equally over the same classes. Even with P = 1, mean AP cannot exceed 0.5 + 0.5 × 0.3595 = **67.975%**. Under these assumptions the reported combination is impossible.

**If there were continuous scores**, give three positives scores .99, .70 and .60 and three negatives .30, .20 and .10. A threshold of .90 gives one-third recall and F1 of one-half, yet AP is perfect. Identical prevalence, very different conclusion.

The [paper and exchange](readings/batch-048/Zj6lH9ICjP.md) leave the score representation and averaging unresolved. This is the difference between identifying an undocumented choice and establishing a wrong result. Request one small export with raw predictions, decoded labels, ground truth and the actual function arguments. Repeat this check whenever an output is converted into a decision before it reaches an evaluator.

## Remove the input at the point where it is supposed to help

> a core ablation should construct the fused representation X using only the discrete or only the continuous representation

[Reviewer LGZf, DCTS](https://openreview.net/forum?id=m4t7rpjUEs&noteId=m0fYXeoVYV) · [Rejected](https://openreview.net/forum?id=m4t7rpjUEs&noteId=lYXhuh0P1t) · [Human-led estimate 70% · substantive](readings/batch-050/m4t7rpjUEs.md#reviewer-evidence)

A forecasting model combines continuous measurements with discrete representations of recurring conditions. Dropping its entire continuous module hurts badly. The paper takes this as evidence of lost numerical detail. The reviewer notices that the deletion also removes a frequency-domain forecast and the machinery for combining signals. The [authors rerun the test](https://openreview.net/forum?id=m4t7rpjUEs&noteId=k3pw3jWQmJ) at the input to fusion.

| Dataset | Original MSE | Delete continuous module | Remove continuous input at fusion | Remove discrete representation at fusion |
|---|---:|---:|---:|---:|
| ETTh1 | .445 | .542 | .446 | .450 |
| ETTh2 | .379 | .425 | .383 | .397 |
| ETTm1 | .385 | .504 | .386 | .394 |
| ETTm2 | .278 | .316 | .279 | .283 |

In all four rows the ranking changes. The [whole-module comparison](https://openreview.net/pdf?id=m4t7rpjUEs#page=7) makes the continuous side look more important than the discrete side. At the fusion input the discrete contribution looks larger. On ETTm1 the apparent continuous penalty goes from .119 to .001. The direct low-pass forecast still has access to the original measurements. Continuous information can be essential to the forecast and nearly redundant *at that junction*. These are reported differences without paired uncertainty.

**Your test.** Draw the two routes into the prediction. Ask whether deleting a module simultaneously removes a signal, a computation and a bypass. Keep the computation and the bypass. Replace just the signal with a matched constant or shuffled counterpart, then check how well the model can learn again without it. A rerun after retraining answers a different question from a sudden outage. [Paper and discussion](readings/batch-050/m4t7rpjUEs.md).

## Give the theorem a one-level quantizer

> Please make sure to fix your quantizer or say that you use a sub-optimal quantizer.

[Reviewer BTWr, Pyramid Vector Quantization, follow-up](https://openreview.net/forum?id=ZBlfjXubgG&noteId=L5uvkhSZCm) · [Rejected](https://openreview.net/forum?id=ZBlfjXubgG&noteId=sZrivaXalT) · [Human-led estimate 80% · substantive](readings/batch-057/ZBlfjXubgG.md#reviewer-evidence)

The [defense](https://openreview.net/forum?id=ZBlfjXubgG&noteId=ZYJU1XXVqS) says that equal probability mass with centers chosen at quantile midpoints minimizes squared error for a Beta-distributed amplitude. Set the number of bins to one. Take a Beta(2,1) variable with density 2x on [0,1]. Its median is √½ ≈ 0.7071. Its mean is ⅔. The quantile rule picks the former. The latter minimizes mean squared error because every reconstruction value c costs the variance plus (c − ⅔)². Changing only the reconstruction value saves about 0.00164. For multiple fixed bins, repeat the argument conditionally in each bin. The example refutes optimality without establishing a large practical loss.

[BTWr presses again](https://openreview.net/forum?id=ZBlfjXubgG&noteId=YwXEUlokBT). The [authors concede](https://openreview.net/forum?id=ZBlfjXubgG&noteId=zjVRYxbWaG) and retain a cheap search-free rule. The reviewer [raises the rating](https://openreview.net/forum?id=ZBlfjXubgG&noteId=a3dcktlbOC). A correction can make a paper easier to recommend even when the method itself stays the same.

A second review offers a different way to reduce cost.

> The easiest solution is to quantize the instruction-tuned Llama3.1-8b model via the proposed PVQ using RedPajama as a calibration dataset.

[Reviewer T3cg, Pyramid Vector Quantization, follow-up](https://openreview.net/forum?id=ZBlfjXubgG&noteId=z5uSdAcZAa) · [Rejected](https://openreview.net/forum?id=ZBlfjXubgG&noteId=sZrivaXalT) · [Human-led estimate 80% · substantive](readings/batch-057/ZBlfjXubgG.md#reviewer-evidence)

Move the new method to the published competitor's setup. [The closing note](https://openreview.net/forum?id=ZBlfjXubgG&noteId=SHmUEM9vxI) reports a Llama 3 rerun using RedPajama with QTIP ahead, 0.70 versus 0.68 at four bits. Verify the exact checkpoint and scoring protocol before calling it a matched replication. The comparison weakens a weight-only superiority claim. A shared integer scheme for both weights and activations still merits a separate test. The [reading](readings/batch-057/ZBlfjXubgG.md) locates the unresolved abstract claim and the mixed-precision control.

## Can the missing comparison reverse the sign?

> Could you add a direct comparison against an FP16 CM (same architecture, same number of steps/resolution/batch) in terms of latency and throughput

[Reviewer 7FYm, CMQuant](https://openreview.net/forum?id=cNn18vs23o&noteId=5Fo599HaLI) · [Rejected](https://openreview.net/forum?id=cNn18vs23o&noteId=LuOc38Ktdh) · [Human-led estimate 70% · substantive](readings/batch-048/cNn18vs23o.md#reviewer-evidence)

A faster image generator changes the number of steps and their precision. The [authors add timings](https://openreview.net/forum?id=cNn18vs23o&noteId=4xQJWDQLt5). Interpret the numbers as seconds per image from the prose and speed ratios, despite a conflicting table header.

| FLUX setting | 20 steps | 4 steps |
|---|---:|---:|
| FP16 | 74.33 | ? |
| CMQuant W4A4 | 48.50 | 21.68 |

The 3.43× overall speedup factors into 1.53× and 2.24× along the observed path. That calculation can feel like a complete explanation. Put 19 seconds in the blank. Quantizing at four steps now slows deployment. Put 25 seconds there and it speeds deployment. Neither completion changes a published number. The missing cell determines whether to fund a fast four-bit kernel or deploy an existing four-step model. Specify a matched four-step consistency model, its output quality and the actual computation used. Changing the training recipe between cells would still limit attribution.

A second check takes seconds. The [reading](readings/batch-048/cNn18vs23o.md) shows 18 entries repeated under changed model, method and axis labels in Tables 3 and 4. Request the underlying run IDs before treating the second table as independent evidence of robustness to step count.

## Would a reader of the input already know the answer?

> supported data formats are usually pre-known (also included in authors’ prompt) and easily obtainable

[Reviewer 1qQf, From Bits to Chips](https://openreview.net/forum?id=sYxct6G8Ut&noteId=HQ0imdHBdh) · [Rejected](https://openreview.net/forum?id=sYxct6G8Ut&noteId=l0hevF4VoE) · [Human-led estimate 70% · substantive](readings/batch-052/sYxct6G8Ut.md#reviewer-evidence)

The agent suggested eight bits on a phone where four bits ran slower. That looks like a discovery about hardware until you read [the prompt](https://openreview.net/pdf?id=sYxct6G8Ut#page=19). It already specifies that four bits require emulation via eight. Good advice to a novice can still have value. To learn what produced it, write the shortest rule that exploits what the agent was told. Let both the rule and the agent use the same measurements.

| Comparison | What a win would buy |
|---|---|
| Give both the support table and no timing runs | Better use of supplied knowledge |
| Mask the hardware name and support table, allow two timing runs | Better exploration under uncertainty |
| Include a workload where a supported format loses despite native instructions | Evidence that measured feedback can overturn the obvious prior |
| Time every feasible format once and repeat the winners | A cost ceiling for how much a chooser is worth on that particular menu |

These are proposed experiments. [The paper and reviews](readings/batch-052/sYxct6G8Ut.md) also illustrate why the number of rounds is a poor budget. Two adjacent training configurations in the worked example differ by 2.5× in nominal examples per device. Charge for what the chooser executes.

## When can a score move every round without changing who gets picked?

> The diversity claim through perplexity is explained clearly with proofs.

[Reviewer WdAB, ActivePrune](https://openreview.net/forum?id=jBatISjqSn&noteId=yIaI2uxFrO) · [Rejected](https://openreview.net/forum?id=jBatISjqSn&noteId=jLbNHgkE9i) · [Human-led estimate 70% · substantive](readings/batch-057/jBatISjqSn.md#reviewer-evidence)

The reviewer also challenged whether diversity in this score would mean useful examples. That is a good question. There is a prior one that even an engaged [follow-up](https://openreview.net/forum?id=jBatISjqSn&noteId=gs4GkX0Jem) left open. **Can the proposed update change the ordering at all?**

[Equation 2](https://openreview.net/pdf?id=jBatISjqSn#page=5) subtracts β times the mean absolute distance from the latest labeled scores. Call that mean distance A(p). For two candidates p > q, moving from q to p changes the distance to each fixed label by at most p−q. The average obeys the same bound. Therefore

    (p − β A(p)) − (q − β A(q)) ≥ (1 − β)(p − q).

At β = 0.1, at least 90% of every positive gap survives each step. Scores 10 and 20 measured against a label at 5 become 9.5 and 18.5. Reapply the argument after every round, even when the reference set changes. Candidates can advance because others were removed. Among survivors, no strict rank can reverse under the stated update using current scores. This applies to a fixed rank cutoff in exact arithmetic. Absolute thresholds, different score histories, rounding ties or sampling by magnitude need separate tests.

Yet [the ablation](readings/batch-057/jBatISjqSn.md) reports 30.85 versus 30.34 ROUGE-L. Replay from identical labels and random states. Ask for the first differing candidate ID, the two scores and the line that made the decision. Only then investigate downstream quality. This is our check on the paper. Its transfer to quantization is direct. Before training a model to validate a new sensitivity correction, check whether the correction can move any block across the budget cutoff.

## Cross the two tables the paper keeps separate

> For instance, what are the generalization results (as in Table 3) for the configurations shown in Table 2?

[Reviewer AxzS, DGC](https://openreview.net/forum?id=vrUqxxnU9A&noteId=gM3pYhz9yH) · [Rejected](https://openreview.net/forum?id=vrUqxxnU9A&noteId=wJrIcci3Q5) · [Human-led estimate 70% · substantive](readings/batch-052/vrUqxxnU9A.md#reviewer-evidence)

> apply CoreSet to embeddings from OF-SQAE

[Reviewer ij42, DGC](https://openreview.net/forum?id=vrUqxxnU9A&noteId=E3i3QTMkpo) · [Rejected](https://openreview.net/forum?id=vrUqxxnU9A&noteId=wJrIcci3Q5) · [Human-led estimate 70% · substantive](readings/batch-052/vrUqxxnU9A.md#reviewer-evidence)

The paper improves its representation score from .3486 to .9028 on synthetic data. Its full method also beats an active learner by about eleven accuracy points on a low-budget natural image task. The two reviewers suggest complementary ways to find out what those eleven points paid for. [Read the training and selection protocols.](readings/batch-052/vrUqxxnU9A.md)

| On one target pool | Standard selection rule | Proposed selection rule |
|---|---|---|
| Common encoder | Reference | Is the new rule useful on ordinary features? |
| Proposed encoder | How much does the old rule inherit? | Full system |

Start with one pool, a common seed subset, one label budget and one evaluator. First compare the two bottom cells. If they tie, the selector has no demonstrated incremental value there. If the bottom right wins, finish the top row. Subtract the top-row gain from the bottom-row gain. A positive difference identifies a benefit of pairing the new parts on this pool. Compare that difference with variation over paired draws before generalizing. Repeat on another evaluator if transfer matters.

For calibration selection, replace the encoder by the activation representation and the rule by the way examples are chosen. Measure downstream quantized loss in **every** cell. Improved diversity is useful evidence about the intermediary. It earns no points twice.

## Did the answer change one letter?

> The fact that layers are quantized independently does not intuitively imply that the product of errors equals zero.

[Reviewer qybZ, BLOB-Q](https://openreview.net/forum?id=xjWxWFYxzA&noteId=eqaUAJ0v0X) · [Rejected](https://openreview.net/forum?id=xjWxWFYxzA&noteId=HRDbFOtjF7) · [Human-led estimate 70% · substantive](readings/batch-052/xjWxWFYxzA.md#reviewer-evidence)

Draw two independent fair signs X and Y. Their product is always +1 or −1. It averages to zero, its absolute value averages to one, and the product of their squares is always one. Which quantity did the derivation discard? Which one did the empirical test estimate?

[The reviewer then specified](https://openreview.net/forum?id=xjWxWFYxzA&noteId=HygSHv5L5t) a weight error in layer i times an **activation** error in layer j, relative to a squared weight error. [The authors](https://openreview.net/forum?id=xjWxWFYxzA&noteId=twxAsDi4DR) report a small signed aggregate compared with the diagonal (2.76 against 319.13 on four-bit ViT-B). Then the question changes to a product of two **weight** errors. [Another table](https://openreview.net/forum?id=xjWxWFYxzA&noteId=KOYaoBxOET) examines weight–activation products within one layer. You can answer both substitute questions correctly while the original one stays open.

Before running anything, copy the discarded term onto the results sheet. Preserve the indices, factors, powers, averaging operation and denominator. For an allocator, finish with the decision that depends on the approximation. Evaluate two nearly tied allocations directly on held-out examples and ask whether restoring the missing term changes their order. [Paper, proof and thread](readings/batch-052/xjWxWFYxzA.md)

## Ask for the fourth cell

> Why aren't experiments with local optimization conducted under the Uniform quantizer setting?

[Reviewer T5JN, LG-QEC](https://openreview.net/forum?id=zcK14OnlcK&noteId=hH2pqvlEQ1) · [Rejected](https://openreview.net/forum?id=zcK14OnlcK&noteId=Urdsa3D37v) · [Human-led estimate 70% · substantive](readings/batch-052/zcK14OnlcK.md#reviewer-evidence)

[The reply](https://openreview.net/forum?id=zcK14OnlcK&noteId=idIDgUVrVS) supplies a result more useful than another model size. Read the 16M rows for Llama-3-8B.

| Base quantizer | MMLU without local training | With local training | Change |
|---|---:|---:|---:|
| Uniform | 40.17 | 39.27 | −0.90 |
| Vector | 55.06 | 55.65 | +0.59 |

The extra stage changes sign. The two effects differ by 1.49 points. The base change alone buys 14.89 points. This narrows the plausible claim to a conditional benefit. There are no paired error bars here, the uniform implementation uses simple rounding, and [the timing reply](https://openreview.net/forum?id=zcK14OnlcK&noteId=oWsgVFpY3O) counts the two training phases differently from one of the manuscript's descriptions.

[Reviewer guY5](https://openreview.net/forum?id=zcK14OnlcK&noteId=SIuL3LdXp5) proposes a sharper next test. One explanation favors the base with better initial quality. Another favors the base whose weights stay closer to their original values during tuning. Pick a pair for which those criteria disagree. Freeze the selection rule before seeing the final results. [The second reply](https://openreview.net/forum?id=zcK14OnlcK&noteId=6nuPSizn74) compares different training regimes and leaves this question open. [All six reports, time and memory arithmetic](readings/batch-052/zcK14OnlcK.md)

## Which parent did the combined method beat?

> Can you provide examples illustrating why inter-layer methods are orthogonal to intra-layer methods?

[Reviewer KtMT, SimLayerKV](https://openreview.net/forum?id=UjSmUlUU6y&noteId=TrGcsNrzyQ) · [Rejected](https://openreview.net/forum?id=UjSmUlUU6y&noteId=FiYlaF64BK) · [Human-led estimate 70% · substantive](readings/batch-056/UjSmUlUU6y.md#reviewer-evidence)

The first method drops most of the cache in selected layers. The second trims what remains inside layers. [The authors' combination](https://openreview.net/forum?id=UjSmUlUU6y&noteId=N1AQffBmWB) on Qwen scores 37.6 at 1.7× compression, compared to 36.5 at 1.2× with SnapKV. This is a promising improvement for someone already using SnapKV.

Now restore the other row from [Table 7, p. 17](readings/batch-056/UjSmUlUU6y.md). SimLayerKV alone gives 37.7 at 1.7×. Someone already using SimLayerKV has little reason to add SnapKV on those averages. The reported precision gives no basis for treating the tenth of a point as a reliable loss either.

**Cheap test.** Put the two original systems on either side of the combination. Read the differences in both directions. Distinct implementation stages establish that two interventions can coexist. The missing comparison determines which practitioner should adopt the combination. When the compression ratios differ, retune both parents to the same budget before claiming complementarity.

## Count the outputs of the deployed operation

> What is the critical difference between OMR and OCS?

[Reviewer wiuF, Outlier-Migrated Reconstruction, follow-up](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=gkCR03XtZw) · [Rejected](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=6AtFKpHedH) · [Human-led estimate 70% · substantive](readings/batch-061/ZtlcdjE1K3.md#reviewer-evidence)

Two identical rounded halves cannot recover an odd integer by addition. An unequal split sometimes can. The [authors' example](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=SXTsXHoZht) makes this distinction clear. The [reviewer raised the score](https://openreview.net/forum?id=ZtlcdjE1K3&noteId=nPmX28PKh2). Now check the stronger claim about obtaining a full extra bit.

Two unsigned two-bit codes each range from 0 to 3. With the same step and duplicated downstream coefficients, the sum takes seven distinct values from 0 through 6. The reply's eight-level illustration adds 0.4 only on the upper segment. That produces a different decoder. Where is the information identifying that segment, and which operation applies the offset?

**Cheap test.** Enumerate every encoded pair and group them by the output actually passed downstream. Count distinct results after all shared scales and tied coefficients. If a worked example yields more, look for conditional logic, unequal coefficients or an extra flag. The [supplement](readings/batch-061/ZtlcdjE1K3.md) settles a clipping identity. It leaves this implementation question open. [Executable enumeration](../checks/research.py)

## On how many disagreements does the theorem decide the winner?

> it does not measure how often these conditions are actually satisfied.

[Reviewer yQhT, Inverse Affine Rectification, follow-up](https://openreview.net/forum?id=6WATgwTWK8&noteId=k8mNG16mbu) · [Accepted](https://openreview.net/forum?id=6WATgwTWK8&noteId=RFG2tyKd19) · [Human-led estimate 80% · substantive](readings/batch-019/6WATgwTWK8.md#reviewer-evidence)

Two ways of fitting a correction to a quantized classifier often predict the same class. A new [sufficient condition](https://openreview.net/forum?id=6WATgwTWK8&noteId=W1vILfHnT1) identifies a situation where one preserves the original winner and the other changes it. Evaluate the condition on the disagreements. The [answer](https://openreview.net/forum?id=6WATgwTWK8&noteId=9cl9hr3RbF) is 1,625 of 536,885, or 0.30%. Even if all 1,625 favored one method on the true labels, they could contribute at most 0.303 percentage points to its advantage **among disagreements**. The guaranteed target was agreement with the original model. That model can itself be wrong.

A low coverage certificate can coexist with a widespread mechanism. Sharing a contraction factor across classes reduces the accuracy gap from 2.41 to 0.29 points. Sharing class means leaves 2.03. These interventions also affect errors, so they are leads about mechanism. The number to publish alongside a sufficient condition is the fraction of the decisions of interest it actually settles. [Full case including the cost of folding the correction into the model](readings/batch-019/6WATgwTWK8.md)

## Encode the number just below a boundary

> Applying Equations (4)–(7) to Figure 3’s 4-bit codebook maps normalized input 0.49 to magnitude 0.375, although 0.5 is representable and closer.

[Reviewer QmcC, Prefix-Point](https://openreview.net/forum?id=QJTmwyJziM&noteId=aD8HamqMmw) · [Accepted](https://openreview.net/forum?id=QJTmwyJziM&noteId=EpA1LJsDaF) · [Human-led estimate 80% · substantive](readings/batch-021/QJTmwyJziM.md#reviewer-evidence)

This is a particularly informative use of one number. The codeword allocates bits between an exponent prefix and a mantissa. Rounding within the current interval hits a ceiling. Allowing a carry into the next one reaches 0.5. Which rule did the experiments use?

[The authors confirmed](https://openreview.net/forum?id=QJTmwyJziM&noteId=HdJBck53oP) that calibration, inference and hardware used the carry. The printed rule suggested clamping. In a 50-step W4A6 image test they report FID 44.67 with clamping and 9.82 with the carry. [The reviewer kept the score](https://openreview.net/forum?id=QJTmwyJziM&noteId=l9oHZmE9AL). A technically decisive correction need not change a vote.

For a new representation, generate the last value in each interval, the first in the next, their midpoint and a tiny offset either way. Check the objective used by the optimizer, the reference decoder and the kernel separately. Here the adjacent endpoint has zero mantissa, so it can remain fixed while prefix lengths vary. In a different design the endpoint might depend on the neighbor's allocation. Then optimizing each interval independently could be the next bug. [Complete case](readings/batch-021/QJTmwyJziM.md)

## What earns the next run?

Separate the decision to spend compute from the strength of the scientific conclusion.

| Evidence | Action | Claim you can defend |
|---|---|---|
| A proof shows the new score always makes the same choice | Stop the ranking project | That substitution cannot change the specified decision |
| A simpler control accounts for the useful gain | Retain the simpler method | The extra ingredient was unnecessary in the tested setting |
| A proposed mechanism survives its direct control but the endpoint barely moves | Check available headroom and cost | The mechanism operates locally. Its practical value remains open |
| A small pilot cannot resolve an effect large enough to matter | Improve measurement or defer | The pilot was inconclusive |
| The matched gain exceeds the useful margin and survives a predicted failure case | Replicate on a fresh model or workload | The narrower prediction earned an independent test |

For example, suppose a slower solver needs at least **one accuracy point** to justify its cost. Define the gain as new minus baseline and use paired results on held-out problems. A suitably constructed interval from −0.2 to +0.4 points would rule out the required gain for that population at the chosen confidence level. An interval from −2 to +3 would leave the decision unresolved. Both include zero. Only the first supports dropping the solver on grounds of insufficient benefit. These are illustrative numbers, not measurements from the papers.

Before scaling, write down the simplest surviving alternative explanation and the one setting where its prediction differs most from yours. Spend the next run there.

[Research guide](../details/research.md) · [Previous · expert intuitions](intuition.md) · [Next · recurring questions](demand.md)
