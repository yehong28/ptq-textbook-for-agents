# The papers a strict reviewer filter would hide

[How we estimated human involvement](../reviewer-evidence.md) · [All ratings and threshold counts](reviewers.md) · [Which reports have documented concerns?](provenance.md)

Take all 610 rejected submissions in the ICLR 2027 inventory. Keep a review if it contains a consequential judgment, we put human-led reasoning at 70% or higher, and no documented exclusion applies. This leaves 1,113 reports. **These 22 papers lose every review.** They should still contribute to the textbook wherever a result can be checked without treating the reviewer as an authority.

Each link leads to the manuscript pages, author replies where available, and the three assessments that dropped out. These are checks on the argument and reported numbers. We did not rerun the training experiments.

## Five papers disappear only when we exclude sources with reported concerns or assistance

| Paper | What remains after hiding the reviews | What to test next |
|---|---|---|
| [351 · PROTOQUANT](batch-014/qUpUiOSDpP.md) | The integer path and idealized simulation differ by 10.32 accuracy points on SST-2. Only one example pairs actual two-party execution with simulation. | Put the same difficult examples through both paths before comparing training objectives. |
| [372 · ViGuardQ](batch-015/yY5TDfUS8V.md) | The reported phone result beats full precision but takes 90 ms versus 80 for BRECQ. AUC is where the proposed method gains. | Name the competing deployment point and compare quality at the same latency. |
| [726 · SuBitKV](batch-033/I9sF2v1sOi.md) | A refinement allowance of 0.2 and an observed compression of 21.42× correspond to different quantities. The latter implies 0.747 bits per original FP16 element. | Test late revisits at the stated total rate. A failure report on two clips is inadequate to estimate frequency. |
| [812 · Decodable But Not Detachable](batch-037/aJHDXSNKV8.md) | The union of four top-2% sets can cover at most 8% of a common population. The reported 12–21% requires another denominator. | Publish the actual selected IDs and count changed weights. |
| [818 · JPEG evaluation](batch-038/bgjT8XlYOl.md) | Authors reconcile 79.67% as 98 of 123 time steps. The unit is smaller than a completed task. | Recount at the task level and report uncertainty over independent runs. |

In the first two cases the exclusions remove an otherwise eligible named review. In the other three the provenance issue is unattributed, so this especially conservative check removes the entire forum. This does not assign a suspicion to each reviewer.

## Two other papers already lose all substantive reviews before the confidence cutoff

| Paper | Recoverable evidence | Unwarranted inference |
|---|---|---|
| [745 · Outfit retrieval](batch-034/LeP7I1JSPm.md) | Removing distractors can improve correct-item recall beyond exhaustive search. The result for shoes is 104.8% relative to exhaustive retrieval. | A hit-rate ratio does not measure how well the approximate search reproduces the original ranking. |
| [843 · Exact-entity generation](batch-039/h67v30Z5SL.md) | The authors report that for 99.4–99.9% of test windows, every future day appeared among same-user training targets. Under chronological evaluation, repeating the previous week beats all learned generators on the composite. | Do not teach the withdrawn causal attribution to the latent representation. Changing the readout also changed results. |

## No report was rated fully substantive

| Paper | A result worth keeping | Practical check |
|---|---|---|
| [296 · ReLU rounding](batch-012/TI7DwVcwBN.md) | All twelve paired cases improve bias, yet three worsen total loss. | Decompose the errors before investing in a better bias correction. |
| [679 · Detection limits](batch-031/6banCM00vU.md) | A change in the measured event rate from 0.469 to 0.211 coexists with a drop in correct benign answers from 323 to 240 out of 373. | Compare the operational event, the observer's information and normal utility separately. |
| [774 · State abstraction](batch-035/RAULpdQ0Km.md) | Adding the same offset to every key can preserve current softmax outputs for all queries. Appending an unshifted key exposes the difference. | Require equivalence to survive extension of the sequence. |

## The other twelve have a substantive report, but none reaches 70%

There is no documented concern about how these reviews were prepared. Our uncertainty alone removes the reports. What would we lose by ignoring the papers too?

| Paper | Observation worth checking | General lesson |
|---|---|---|
| [11 · ReplaySSM](a/8bCJW8E9CL.md) | A 128K prompt can still cause at most five rounded state flushes in the short-answer test. | Count how often the proposed failure can occur. Long input is a poor substitute for many updates. |
| [78 · Activation sparsity](batch-001/2JHUz2a27I.md) | Replaying the same decisions reduces 14.163 ms/token to 11.992, almost the 11.996 of the path without gates. | Replay precomputed decisions to isolate the cost of making them. |
| [178 · MaskAhead](batch-006/jnPNPh46Zk.md) | End storage reaches 0.107 of dense while peak reaches 0.999 in the ordinary prefill path. | Plot allocation over time. A late saving need never lower the capacity needed to start. |
| [245 · Robust encoding](batch-009/9LOd0o5L5x.md) | A code nearly optimal at a chosen contamination level retains only 0.00001707 of information in its worst tested setting. A reusable design retains 0.96362. | Specify which uncertainty resolves after encoding. Test against an alternative specialized for one plausible future. |
| [263 · Cache adaptation](batch-010/FYmK6zNgGt.md) | Closing 99.823% of a perplexity gap still gives only 11–12 correct retrievals in 180 attempts against 170 for the floating cache. | Name the deployed task and state absolute residual harm after recovery. |
| [325 · QAttrib](batch-013/dCi1PXcCQT.md) | 63 of 64 prompts yield different exact prefixes at 256 tokens. One early change suffices to make every later prefix different. | Compare parsed actions following changed text. Cumulative disagreement cannot establish amplification. |
| [362 · Megrez](batch-015/v2s01DQuOl.md) | Unconstrained alignment erases 84.6% of a state discrepancy but moves logits 45.01%. Two constraints cut the latter to 0.048%. | Test invariance before asking whether the new target is easier to imitate. |
| [706 · Spatial assignment](batch-032/DVoL8ayhwA.md) | The score helps in 23 of 24 settings inside one optimizer. The full approach leads a cached layout on just one point estimate, by 0.02%. | Test a signal inside a fixed solver and a whole system against the best simple alternative. |
| [763 · Rotation theory](batch-035/PL1K8viGcc.md) | A symmetric one-bit centroid on a scaled circular coordinate gives distortion 1−8/π² ≈ 0.1894, below the 0.25 lower bound used for a relative comparison. | Check the denominator of a corollary independently of the main absolute bound. |
| [771 · Optimizer states](batch-035/QztV2AB7oQ.md) | A rule beats the default six times, yet picks the best option just once. A quarter-training pilot wins all six. | Measure the cost of picking, the cost of making the default and regret against the whole candidate set. |
| [862 · TopAct](batch-040/mXgwCt8t7X.md) | Two reports concern a page limit. In one policy task token accuracy rises 13.95% → 26.33% while task success slips 29.8% → 29.0%. | Separate technical judgments from procedural votes. Check whether the proxy predicts task success on independent states. |
| [869 · CroGen](batch-040/o2wbM8RqOQ.md) | One path through the ablation goes from 59.0 to 59.6 to 65.4 F1 with a distance map and then packing. | Pack the original point map too. Without the fourth cell we cannot tell how much the map buys under the winning interface. |

**A check on this exercise.** The eight papers with no eligible report even before applying a confidence cutoff consist of the three with no fully substantive report, all four forums with an unattributed concern, and the outfit paper with a notice on every review. Two further papers lose their only high-rated source to a named exclusion. The remaining twelve depend solely on the threshold. Nothing in that arithmetic tells us whether an objection was machine-generated.
