# Owen-Value-Guided Mixed-Precision Quantization for Mixture-of-Experts Models

Coverage | Paper: pp. 1–32, all extracted text including proofs, tables and references. Numerical comparisons below use the submitted tables or separately linked response | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Hyo9CqELcu](https://openreview.net/pdf?id=Hyo9CqELcu) · [Reject](https://openreview.net/forum?id=Hyo9CqELcu&noteId=ekNL3FmmOZ)

## Which expert deserves the next two bits?

The intuition is that several experts jointly produce a token's output. [Equation 2, p. 3](https://openreview.net/pdf?id=Hyo9CqELcu#page=3) exhibits cross terms in reconstruction error at fixed routing. [Appendix A.7, p. 18](https://openreview.net/pdf?id=Hyo9CqELcu#page=18) constructs a three-expert case where protecting the largest diagonal term loses to eliminating an interaction. This establishes a reason to investigate joint effects.

The implementation makes three further choices. It masks experts, lets the router substitute among remaining experts, and measures calibration language-model loss. It groups experts by pooled output similarity, then samples whole groups and members within groups in random order, averaging each expert's **signed** marginal loss reduction. Finally, [Equation 7, p. 5](https://openreview.net/pdf?id=Hyo9CqELcu#page=5) allocates four bits to higher-value coalitions and protects influential members of some lower-value coalitions. Near cancellation of positive and negative contributions can make the ratio arbitrarily large. [Appendix A.6, p. 17](https://openreview.net/pdf?id=Hyo9CqELcu#page=17) assigns zero at exact cancellation.

The bridge from theory to the experiment matters. [Proposition 6, p. 16](https://openreview.net/pdf?id=Hyo9CqELcu#page=16) proves every pairwise dividend receives the same allocation under Owen and flat Shapley. Differentiation requires higher-order interactions distributed unevenly across blocks. The quadratic counterexample alone cannot explain an Owen advantage. The game's transfer guarantee also assumes a uniform proxy error small compared with the score margin. The experiments never establish that bound.

## Three tests prompted by review

**[AFni](https://openreview.net/forum?id=Hyo9CqELcu&noteId=zay3Od8dtr)** saw a compelling accuracy result but questioned the novelty of adapting Owen values and why output similarity should capture relevant interactions. The [reply](https://openreview.net/forum?id=Hyo9CqELcu&noteId=ORzwmnx1Q3) illustrates how a three-expert dividend split two against one can push the singleton across a quota boundary. Randomizing memberships while preserving group sizes costs 0.33 and 0.81 points on Qwen3 at 2.50 and 2.25 expert bits under direct selection. With a common constrained clustering algorithm, output beats coactivation by 0.24 and 0.44. These point estimates support some value in membership. No measured decomposition attributes the accuracy gap to particular dividends. [AFni stayed positive](https://openreview.net/forum?id=Hyo9CqELcu&noteId=s4ciO4oJxO).

**[b896](https://openreview.net/forum?id=Hyo9CqELcu&noteId=Ve9ap2gyGw)** wanted the allocation rule isolated and a consequence of the prefix diagnostic. [Table 7, p. 23](https://openreview.net/pdf?id=Hyo9CqELcu#page=23) compares the full Owen map to flat Shapley, giving +1.78 and +2.58 points. The [response](https://openreview.net/forum?id=Hyo9CqELcu&noteId=VuALxcqvDp) applies identical top-quota selection to both scores and gets +1.47 and +2.20. Keep these comparisons separate. The Shapley means also change between tables. [Table 11, p. 25](https://openreview.net/pdf?id=Hyo9CqELcu#page=25) reports that prefixes with fewer than eight predecessors contribute median absolute shares of 57.2% in failed choices and 14.9% in successful ones. Removing their contributions improves direct ranking by 0.76 points at 2.50 bits and **costs 0.66** at 2.25. A marker of failures can be useful for triage while making a poor universal filter.

**[oRAr](https://openreview.net/forum?id=Hyo9CqELcu&noteId=psqTquf8qO)** challenged the proxy, complete-system baselines, throughput, features, calibration and scale. [Tables 9–10, p. 24](https://openreview.net/pdf?id=Hyo9CqELcu#page=24) find 75 wins among 96 selected high-coactivation disagreements against Router-norm with round-to-nearest. Eight of ten stratified rechecks win with AutoRound. The [individual-upgrade response](https://openreview.net/forum?id=Hyo9CqELcu&noteId=0T1HBN2Xrr) gives a different picture. Among 32 sampled high-score experts, 13 reduce MSE by at most 1% on upgrade, with median within-layer correlation 0.29 across eight layers. [The reviewer](https://openreview.net/forum?id=Hyo9CqELcu&noteId=plA2ntB0Oa) accepted the measurement while questioning reliability. The [clarification](https://openreview.net/forum?id=Hyo9CqELcu&noteId=tUbRIDnwta) identifies the second corpus as C4 and distinguishes direct selection from the full policy. Input features beat outputs by 0.82 points at 2.50 bits and trail by 0.04 at 2.25.

The [other reply](https://openreview.net/forum?id=Hyo9CqELcu&noteId=wIaW9Ry68b) and [follow-up questions](https://openreview.net/forum?id=Hyo9CqELcu&noteId=O2lMKk6w7O) elicited [exact map counts and timing](https://openreview.net/forum?id=Hyo9CqELcu&noteId=3Hyx8W1iql). Allowing Router-norm to spend its 1,536 four-bit slots globally at 2.50 bits raises its mean from 62.11 to 64.80 against Owen's 67.57. At 2.25 bits the remaining gap is 3.54. The byte counts exclude metadata and non-experts. Direct Owen beats PEU on seven of eight tasks at each budget. Attribution on Qwen3 required 11,306 seconds including setup on two A100s. Larger within-family scaling, MODE and a matched Jetson speed comparison remain open. Tiny beat MoPEQ on four of nine tasks at 2.367 GB. The [closing note](https://openreview.net/forum?id=Hyo9CqELcu&noteId=IvphN8EhW3) proposes limiting claims accordingly.

## What survives the rejection

The [chair](https://openreview.net/forum?id=Hyo9CqELcu&noteId=spTuabbpca) doubted proxy motivation and coverage of recent methods. Keep the textbook's distinction between deletion and upgrading, with an extra check. Sample near-cutoff swaps in proportion to their actual frequency, measure loss with routing intact under the final quantizer, and stratify by small-prefix dependence. Report both the chosen set's regret and isolated sensitivity. A weak individual proxy can still select a useful set, and imposing its layer quotas on every competitor can exaggerate its margin.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [oRAr](https://openreview.net/forum?id=Hyo9CqELcu&noteId=psqTquf8qO) | 80 | substantive | Distinguishes masking from upgrading an expert and pursues unresolved issues in the follow-up. The numerical comparison can be checked separately. |
| [b896](https://openreview.net/forum?id=Hyo9CqELcu&noteId=Ve9ap2gyGw) | 70 | substantive | Requests an isolated allocation control and a decision that the prefix analysis would change. |
| [AFni](https://openreview.net/forum?id=Hyo9CqELcu&noteId=zay3Od8dtr) | 60 | substantive | Separates empirical gains from priority for the allocation method. The acknowledgment offers little new evidence. |

<!-- checked pages=1-32 reviews=all discussion=all -->
