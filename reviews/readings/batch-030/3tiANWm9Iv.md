# Certified Stopping for Fixed-Codebook Quantization

Coverage | Paper: pp. 1–49, all extracted text including references, through Appendix Z. Separate artifact and late rebuttal runs were not independently executed. Two earlier replies referenced by other participants are absent | Reviews: 3/3 | Discussion: 3/3 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 3tiANWm9Iv](https://openreview.net/pdf?id=3tiANWm9Iv) · [Reject](https://openreview.net/forum?id=3tiANWm9Iv&noteId=xaa7f8kJxq)

## A stopping certificate must change a decision

The object is one reconstruction quadratic on a fixed product of finite grids. Holding other entries still fixes their contribution to the pair gradient. Dropping it can turn a local improvement into a global increase [Appendix B.2](https://openreview.net/pdf?id=3tiANWm9Iv#page=13). [Theorems 1–2](https://openreview.net/pdf?id=3tiANWm9Iv#page=3) keep a feasible pair and lower bounds on unvisited choices. A convex pair can use two ordered streams, so k exact branch scores require at most k + 2 bound evaluations, capped at grid size. The count excludes the center solve, residuals and movement. [Table 5](https://openreview.net/pdf?id=3tiANWm9Iv#page=28) shows why. Compiled lazy search beats sorting yet trails a direct conditional scan at three bits, 0.910 versus 0.858 ms. Four ordinary double-precision lower bounds slightly exceed the exact optimum. The exact replay and the timed implementation establish different properties.

[Theorem 3](https://openreview.net/pdf?id=3tiANWm9Iv#page=5) needs a block-diagonal curvature whose remainder is positive semidefinite before local lower bounds can certify the joint problem. [Proposition 4](https://openreview.net/pdf?id=3tiANWm9Iv#page=15) identifies the optimized signed family with a block-moment relaxation under positive definiteness and full affine span. [Eq. 10](https://openreview.net/pdf?id=3tiANWm9Iv#page=6) separates a computable certificate width U − L into restricted solver error and incomplete finite separation. U upper-bounds the relaxation value, whereas a feasible codeword's loss B upper-bounds the finite optimum. Small U − L says how little the current certificate can still improve. B − L controls finite suboptimality.

On the first QKV row, no change within any selected pair helps, yet changing coordinates in **different** pairs gains 2.81 × 10⁻⁵. Another 5.49 × 10⁻⁵ of the apparent gap is relaxation error. [Table 1](https://openreview.net/pdf?id=3tiANWm9Iv#page=7) establishes the distinction by enumerating eight six-coordinate restrictions. It leaves most of each row fixed [Appendix F](https://openreview.net/pdf?id=3tiANWm9Iv#page=26).

## What the reviewers actually saw

[a5ti](https://openreview.net/forum?id=3tiANWm9Iv&noteId=5aQFrI2Hcw) liked the verification but wanted more scale and clarity on whether pair refinement was new. [The authors](https://openreview.net/forum?id=3tiANWm9Iv&noteId=LfBGenBiQc) distinguish existing block-coordinate search from a budgeted oracle with a valid conditional interval. They report that pair bounds beat scalar bounds on seven of eight cases and merging improves three of four with positive relaxation gaps. On one attention-output restriction, merging changes the decision at tolerance 10⁻⁸.

[eH4A](https://openreview.net/forum?id=3tiANWm9Iv&noteId=v1EEKpRaTK) asks why compare against weaker bounds already nested in the proposed family. Optimize scalar moments, merge blocks, normalize by row loss, test rounding against a feasible incumbent, and time a case enumeration cannot solve. The reviewer also identifies prior work on semidefinite bounds and layer-level quantization. The downstream skepticism is supported. [Table 6](https://openreview.net/pdf?id=3tiANWm9Iv#page=29) gives worse perplexity than GPTQ in all four three-bit runtime-target comparisons. [Tables 9–10](https://openreview.net/pdf?id=3tiANWm9Iv#page=33) show that changing target can reverse this, but the [replications](https://openreview.net/pdf?id=3tiANWm9Iv#page=35) do not uniformly beat three scalar sweeps. Better reconstruction or a narrower interval has no automatic model-quality implication.

In a [follow-up](https://openreview.net/forum?id=3tiANWm9Iv&noteId=v73WC4qJRl), eH4A retracts the claim that only the ordinary gap test survives without a known optimum. The reviewer credits the merge result and retains the score because enumeration is still cheap. **A later [author reply](https://openreview.net/forum?id=3tiANWm9Iv&noteId=BT4uYUwGks) changes the evidence.** At 24 and 32 active entries in eight rows, using a tolerance of 0.5% of initial full-row loss, authors report 5/16 scalar stops versus 9/16 joint stops, skipping actual subsequent work. Median controller time is 7.71 seconds. At matched 17-candidate budgets, moment rounding improves four cases, tying twelve. In 15 cases a merged lower bound exceeds the pair upper bound. Their difference certifies a positive relaxation gap even without enumeration. These are reported partial-row results. Net savings versus continuing search, memory and full-row scaling remain open. No archived reviewer reaction follows this experiment.

[x5qZ](https://openreview.net/forum?id=3tiANWm9Iv&noteId=oWjB6yClCw) found the uncited introduction and transitions between optimization targets too difficult to assess. The [chair](https://openreview.net/forum?id=3tiANWm9Iv&noteId=vcAmuKbGyM) agrees and criticizes the handling of this objection. The referenced reply is absent here, as is the initial direct response implied by eH4A's follow-up. [Page 10](https://openreview.net/pdf?id=3tiANWm9Iv#page=10) discloses extensive author use of Codex across hypotheses, proofs, design, implementation, analysis and writing.

## What to carry forward

Lead with the decision and show the incumbent, tolerance, work skipped and cost of making the decision. If B − U already exceeds tolerance, optimizing the same relaxation cannot certify that incumbent. Change the incumbent or the relaxation. Compare end-to-end cost against simply doing the skipped work. Check the saved weights too. [Appendix U](https://openreview.net/pdf?id=3tiANWm9Iv#page=41) traces a first decision flip to differences outside an unchanged pair.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer a5ti](https://openreview.net/forum?id=3tiANWm9Iv&noteId=5aQFrI2Hcw) | 60 | mixed | Asks which part of pair refinement is established and flags the six-coordinate restriction. The scale criticism only fits the global certificates. |
| [Reviewer eH4A](https://openreview.net/forum?id=3tiANWm9Iv&noteId=v1EEKpRaTK) | 80 | substantive | Cross-checks controls, prior work and effect scales, then explicitly retracts one inference while keeping a decision-level test. The largest experiment arrived later. |
| [Reviewer x5qZ](https://openreview.net/forum?id=3tiANWm9Iv&noteId=oWjB6yClCw) | 50 | mixed | Locates two real navigation problems and acknowledges inability to evaluate the rest. Offers little technical evidence either way. |

<!-- checked pages=1-49 reviews=all discussion=all -->
