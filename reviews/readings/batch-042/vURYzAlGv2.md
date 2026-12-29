# The Price of Compressing Preferences — Sharp Regret Bounds and Cycle Certificates for Mechanism-Ready Representations

Coverage | Paper: pp. 1–56, all extracted text including references, through Appendix B.5.4 | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · vURYzAlGv2](https://openreview.net/pdf?id=vURYzAlGv2) · [Reject](https://openreview.net/forum?id=vURYzAlGv2&noteId=2Tz1Wb8gQI)

## What must be sent before prices arrive?

An encoder sees an agent's full valuation over finite outcomes. It sends one label. A later decision maker sees that label and any feasible subset with unrestricted prices. To preserve the best choice at every possible price, only differences in value matter. [Theorem 2.3](https://openreview.net/pdf?id=vURYzAlGv2#page=3) identifies the sharp worst regret from a surrogate with the range of the valuation error. An offset added to every entry costs nothing.

[Theorem 3.1](https://openreview.net/pdf?id=vURYzAlGv2#page=4) has two distinct achievements. For a group sharing one label, the largest required relative advantage for each pair defines a graph. The minimum uniform slack making those differences consistent is the largest mean weight around a cycle. More interestingly, [pp. 31–32](https://openreview.net/pdf?id=vURYzAlGv2#page=31) turn that cycle into **one priced menu** that defeats *every* deterministic decoder at that radius. Which valuation witnesses the loss may depend on the chosen action. In the [three-outcome example](https://openreview.net/pdf?id=vURYzAlGv2#page=37), any zero-price choice costs one of the three agents 2, even though half their pairwise diameter is only 1.5. A [two-type example](https://openreview.net/pdf?id=vURYzAlGv2#page=38) shows why randomizing can halve the worst expected loss. One cannot quietly enlarge the decoder class.

## How three readers located the missing argument

- [R3ju](https://openreview.net/forum?id=vURYzAlGv2&noteId=0Y6dmy2DAm) recognizes the deterministic converse and asks for a direct mapping from known graph conditions for implementability to what this witness adds. Move the three-outcome case forward and demote routine corollaries. More seriously, what warrants all-menu coverage when valuations are estimated from behavior? [Propositions 6.1–6.2](https://openreview.net/pdf?id=vURYzAlGv2#page=8) give conditional perturbation bounds and an independent validation bound on the population **mean**. The [finite-net extension](https://openreview.net/pdf?id=vURYzAlGv2#page=55) needs a support coverage radius supplied from elsewhere. None estimates it from ordinary observations.
- [PJCd](https://openreview.net/forum?id=vURYzAlGv2&noteId=nXhiEqNEew) gives credit for unfavorable results, asks for an application diagram, separates the clustering algorithm from a neural encoder and requests paired comparisons. On [Table 1](https://openreview.net/pdf?id=vURYzAlGv2#page=9) concentrated bundle data, minimax lowers the average test maximum from 0.681 to 0.515 versus anchored K-means, while mean distortion rises from 0.075 to 0.120 and average welfare loss from 0.032 to 0.070. The medoid wins on maximum distortion for [uniform bundles](https://openreview.net/pdf?id=vURYzAlGv2#page=15). Report paired seed differences, since [p. 13](https://openreview.net/pdf?id=vURYzAlGv2#page=13) shares data and profiles. A neural encoder would still need a specified transmission budget. The reviewer acknowledges limited proof checking.
- [ZDn3](https://openreview.net/forum?id=vURYzAlGv2&noteId=EoKPNQVSmZ) presses the cost model. Why compress already known three- or four-dimensional parameters so aggressively? Why protect against every price? The [message count](https://openreview.net/pdf?id=vURYzAlGv2#page=6) excludes elicitation, codebook storage and interactive protocols. The reviewer also questions the extent of disclosed manuscript generation, identifying unclear transitions. [Page 10](https://openreview.net/pdf?id=vURYzAlGv2#page=10) discloses author AI use for language, code, computational workflows and checking derivations. Style cannot resolve the disclosure question. No reply is archived.

The [chair](https://openreview.net/forum?id=vURYzAlGv2&noteId=gl1LKQc6H3) credits a novel, clean formulation and finds the motivation, depth, experiments and exposition insufficient. This decision contains no finding about AI use. One minor independent proof repair on [p. 45](https://openreview.net/pdf?id=vURYzAlGv2#page=45) is to use total boundedness of a bounded finite-dimensional set. Compactness of the projected support was never assumed.

## Transfer to quantization

This is preference coding, outside direct model PTQ. Borrow the idea of fixing what information reaches the decoder and when. If claiming worst-case preservation, construct a single allowed downstream problem on which every decoder fails once distinct inputs share a code. If that problem cannot occur in deployment, the theorem may be exact for a budget and adversary nobody faces.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer R3ju](https://openreview.net/forum?id=vURYzAlGv2&noteId=0Y6dmy2DAm) | 70 | substantive | Distinguishes familiar difference constraints from the stronger decoder converse and identifies the best appendix example. Gives no finite-sample replacement. |
| [Reviewer PJCd](https://openreview.net/forum?id=vURYzAlGv2&noteId=nXhiEqNEew) | 60 | substantive | Checks an unfavorable control and identifies shared seeds as a pairing opportunity. Explicitly limits the depth of proof review. |
| [Reviewer ZDn3](https://openreview.net/forum?id=vURYzAlGv2&noteId=EoKPNQVSmZ) | 60 | mixed | Connects the low-dimensional generators to the unexplained bit budget. Manuscript AI concerns are unverified and do not evaluate the converse. |

<!-- checked pages=1-56 reviews=all discussion=all -->
