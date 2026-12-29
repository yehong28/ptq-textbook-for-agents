# Quantize the Team · Does an impressive message still add anything?

ICLR 2027 · [Q-RoR](https://openreview.net/pdf?id=RNiZTqGvp7#page=1) · [Reject](https://openreview.net/forum?id=RNiZTqGvp7&noteId=z17sYoY8kh) · All 21 archived pages, three reviews, chair and decision. No reply.

## The result worth separating from the method

The authors want to preserve *what another call contributes*. Their [edge value](https://openreview.net/pdf?id=RNiZTqGvp7#page=3) is the score change when replacing a message with a no-message marker and regenerating downstream outputs. Sender, reader and other parents can all affect that difference. A good answer by a sender in isolation says little about the value of paying for that sender alongside other agents.

[Figure 2](https://openreview.net/pdf?id=RNiZTqGvp7#page=4) and [Appendix A](https://openreview.net/pdf?id=RNiZTqGvp7#page=13) hold a full-precision reader fixed on 301 MBPP problems. A test writer helps by about seven points when alone, with only a .4-point difference between full precision and shared W4A8. Add the same role to a specification checker and an algorithm designer. Its incremental benefit falls from 4.7 to 1.7 points under shared quantization. Per-role models bring it back to 4.0, at the price of storing different weights. This changes calibration as well as sharing. It establishes the possibility of rescue, leaving the precise cause open.

For the reader experiment the authors reuse the identical full-precision text. Each reader gets its own no-message baseline and an equal-length message from the same role on a different task. Helpful text improves performance by 7.6 points in full precision and 3.0 after quantization. Mismatched text costs 2.7 and 1.7. **Both** movements are toward indifference. Comparing only the harm from the wrong message could have suggested the low-bit reader became more discerning. The helpful-minus-mismatched contrast fell from 10.3 to 4.7. This measures sensitivity on the chosen probes. It cannot distinguish every explanation for weaker responsiveness.

## What the repair actually optimizes

[Pages 5–7](https://openreview.net/pdf?id=RNiZTqGvp7#page=5) fit complete full-precision transcripts from both ordinary and message-removed workflows. For bounded utility, the edge-value discrepancy is at most the sum of two square roots of half the respective transcript KLs. [Appendix B.1](https://openreview.net/pdf?id=RNiZTqGvp7#page=14) explicitly restricts this to temperature-one sampling on a common task distribution. A greedy decision can flip under arbitrarily small KL near a tie. The score tables are greedy and three of the test tasks calibrate on DROP. Neither transfer follows from the bound. Within the schedule, the original graph receives √5 times the weight of each of five ablations.

The local Fisher proxy uses 128 sampled calls with one auxiliary label draw per prediction. Centered scores explain why cross terms between independent label draws vanish. Dropping cross-position effects on a shared output requires a further approximation. [Page 15](https://openreview.net/pdf?id=RNiZTqGvp7#page=15) gives a four-value clipping search with group-128 GPTQ, then activation clipping by transcript KL. [Table 4](https://openreview.net/pdf?id=RNiZTqGvp7#page=20) separates the two contributions. With uniform reconstruction, adding ablations reduces edge drift from 2.1 to 1.4 points. With sensitivity weighting it drops from 1.7 to 1.2. Sensitivity alone improves MBPP by .7 but slightly hurts HotpotQA.

[Sender repair](https://openreview.net/pdf?id=RNiZTqGvp7#page=16) aligns groups across roles and uses a shared random phase with role-specific offsets. Under uniform subtractive dithering without saturation, the expected squared error per group stays fixed while error covariance changes. Specifically, the error in a role difference has mean square E‖e₁‖² + E‖e₂‖² − 2E⟨e₁,e₂⟩. A stateless hash, one phase per group, the actual fraction passing the all-phases range check and a finite dev set matter in deployment. A useful missing comparison would keep enablement and individual errors fixed and scramble only cross-role phase sharing. [Receiver repair](https://openreview.net/pdf?id=RNiZTqGvp7#page=17) adjusts segment biases and attention temperature. It requires 90% restoration of useful response, allowing up to .5 point of additional harm from a mismatch.

## How stable is the topology claim?

The real search space is a six-node directed tree with one successor per nonterminal role. There are [seven reassignments and two swaps](https://openreview.net/pdf?id=RNiZTqGvp7#page=19). Q-RoR tries up to three candidate recalibrations. An eligible edge for repair, one for rerouting and one called contracted have different definitions. On the **60** in-domain calibration problems, binary pass@1 changes by 1.67 points per net solve. A 2.5-point usefulness threshold needs two net solves, a value below one point means at most zero, and the one-point singleton tolerance allows no whole net loss if evaluated on that same binary score. Resample tasks and report how often an edge switches status.

In [Figure 5a](https://openreview.net/pdf?id=RNiZTqGvp7#page=9) the initialized original graph beats the planner/verifier swap 66.3 to 66.0. With separate recalibration, the swap reaches 66.7. These correspond to 283, 282 and 285 correct of 427 if rounded as described. A reversal of ordering is possible. Confidence in that ordering needs paired outcomes. [Table 5](https://openreview.net/pdf?id=RNiZTqGvp7#page=21) also gives SERQ its own per-graph recalibration. Its average rises from 69.4 to 70.0 against 70.5 for Q-RoR. On HumanEval 82.3 to 82.9 means **one** net program out of 164. Every ranking eventually gets the same result at nine candidates. The ranking claim concerns early stopping.

## Where the reviews land

* [dwUP](https://openreview.net/forum?id=RNiZTqGvp7&noteId=B3pTlZ9VpD) found the terminology hard to follow, wanted the chosen graphs for every setting, broader workflows and the offline search cost. The serial and star graphs in the diagnostics answer real questions but do not extend the full six-call method evaluation. Only Qwen’s selected edit is explicitly identified.
* [VKc8](https://openreview.net/forum?id=RNiZTqGvp7&noteId=EllprtXNpJ) distinguished lowering execution cost per call from reducing tokens, agents or communication. They requested measured savings against full precision and related efficiency methods. [Table 6](https://openreview.net/pdf?id=RNiZTqGvp7#page=21) gives 11.1 seconds versus 10.8 GPTQ and 11.6 SERQ on MBPP, serial on an A6000. It omits the full-precision reference, memory and offline costs. The introduction is sparse on citations even though §2 discusses related optimization methods.
* [gktL](https://openreview.net/forum?id=RNiZTqGvp7&noteId=SYbOs20m25) liked the distinction between single-call fidelity and marginal communication value. Both gktL and VKc8 reported missing implementation files despite the [availability statement](https://openreview.net/pdf?id=RNiZTqGvp7#page=10). That is evidence about what they could inspect then. We cannot infer intent or the current repository contents.

The [chair](https://openreview.net/forum?id=RNiZTqGvp7&noteId=r8l8o3oG8u) cites the single workflow, unclear motivation and exposition, missing deployment evidence and code availability. No author answer is archived.

**Transfer.** Evaluate a component alone and added to the current team. Then freeze its output, change only its consumer, and give that consumer an absent, helpful and plausible-but-wrong input. A change in the response to wrong information means something different depending on the response to good information.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [dwUP](https://openreview.net/forum?id=RNiZTqGvp7&noteId=B3pTlZ9VpD) | 50 | mixed | Requests concrete graphs and search cost alongside broad terminology and coverage comments. Limited process evidence. |
| [VKc8](https://openreview.net/forum?id=RNiZTqGvp7&noteId=EllprtXNpJ) | 70 | substantive | Separates cost per call from reductions in calls, tokens and communication. This distinction changes the system comparison. |
| [gktL](https://openreview.net/forum?id=RNiZTqGvp7&noteId=SYbOs20m25) | 60 | substantive | Distinguishes fidelity of one model from the marginal value of a message to a recipient. Implementation availability remains disputed. |

<!-- checked pages=1-21 reviews=all discussion=all -->
