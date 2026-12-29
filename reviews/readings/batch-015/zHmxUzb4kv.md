# Decentralized Personalized Federated Learning with Compressed Messages via Finite-Time Quantized Coordination
Coverage | Paper: archived extracted text pp. 1–33 of 33 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=zHmxUzb4kv) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=zHmxUzb4kv&noteId=S5NXTkS64x)

## A common answer can still be biased

[Equations 2–6 and Algorithm 1, pp. 3–5](https://openreview.net/pdf?id=zHmxUzb4kv#page=3) separate a personalized local predictor from the reference that every node must share. A proximal penalty pulls each local predictor toward that reference. Repeated approximate local solves yield an update for the Moreau envelope. A peer-to-peer integer protocol then replaces the server's average and the nodes take a common, possibly over-relaxed step. This is a study of quantization during distributed training. It offers no direct evidence about post-training model compression.

[Algorithm 2, p. 14](https://openreview.net/pdf?id=zHmxUzb4kv#page=14) splits integer mass into tokens, routes them randomly and uses extrema to decide when to stop. The target floors each input in units of Δ, averages those integers and floors again. Even exact agreement permits two downward rounding errors. For inputs 0.9Δ and 1.9Δ, every node should obtain zero although the unrounded mean is 1.4Δ. [Equations 22–30, pp. 23–24](https://openreview.net/pdf?id=zHmxUzb4kv#page=23) isolate the benefit. If the protocol works as intended and nodes start together, reference disagreement vanishes at round boundaries. The global step still contains an error bounded in norm by 2β√nΔ.

[Table 1, p. 8](https://openreview.net/pdf?id=zHmxUzb4kv#page=8) reports close personalized accuracy to centralized pFedMe, including 78.00 versus 78.03 on CIFAR-10 shards. [Table 2, p. 9](https://openreview.net/pdf?id=zHmxUzb4kv#page=9) reports 63.31 mean and 43.90 worst-decile accuracy for CIFAR-100 on both directed topologies, reaching 50% in 90 rounds. Matching predictions across topologies is plausible when the output is the same deterministic aggregate. Matching elapsed times to the hundredth of a second needs a separate explanation.

## Three objections with different force

- [sLi3, 1](https://openreview.net/forum?id=zHmxUzb4kv&noteId=tCPB7OhDEY) wanted a sharper novelty claim than convergence to a neighborhood, corrections to neighbor notation and definitions, and comparisons with quantized, sparse and event-triggered alternatives across connectivity and heterogeneity. The reviewer challenged singular denominators and the interpretation of the stopping bound. Some concerns narrow on inspection. In [Lemma 1, p. 6](https://openreview.net/pdf?id=zHmxUzb4kv#page=6), λ approaching L removes the available lower curvature bound for the nonconvex local solve. Theorem 2 imposes a stronger condition ensuring λ² exceeds 8L². Theorem 3 needs to state its own parameter regime clearly. An upper bound on a stopping time does not imply success at every smaller time.
- [ZFKx, 1](https://openreview.net/forum?id=zHmxUzb4kv&noteId=PSqUVemoRs) identified a stronger timing objection. [Appendix C.1, p. 16](https://openreview.net/pdf?id=zHmxUzb4kv#page=16) gives the ring diameter as 99. Algorithm 2 can first stop after 99 steps, yet [Table 3, p. 20](https://openreview.net/pdf?id=zHmxUzb4kv#page=20) reports an average of 10. Lines 18–20 propagate two full monitoring vectors every step. [Appendix B.2, p. 15](https://openreview.net/pdf?id=zHmxUzb4kv#page=15) charges for them only every diameter. The reviewer also flagged a possible loss of absolute values around equations 50–51 and the substitution of expected initial dispersion into an unspecified probability guarantee in [Appendix D.6, pp. 32–33](https://openreview.net/pdf?id=zHmxUzb4kv#page=32). A bound on expected input dispersion alone cannot certify a high-probability termination deadline. [Page 28](https://openreview.net/pdf?id=zHmxUzb4kv#page=28) optimizes the strongly convex error bound without treating a step below the required positive minimum as Δ shrinks.
- [RBxJ, 2](https://openreview.net/forum?id=zHmxUzb4kv&noteId=RhM433kbSm) recognized substantial analysis but asked which advance requires combining pFedMe with Rikos et al.'s consensus routine. The proposed step-size counterexample can be made consistent with the manuscript's Moreau parameters. Set λ and local strong convexity μ both to one and β to one. Then L_F is one, μ_F is one half and κ_F is two. [Theorem 1, p. 6](https://openreview.net/pdf?id=zHmxUzb4kv#page=6) requires an effective step at least 0.8 and at most 1/1542. No such step exists in this example. The reviewer also asked for conventional and quantized gossip under the same personalization objective, client-count and graph sweeps, and timing inclusive of synchronization. On the exponential graph, reported traffic is 39.86 TB versus 10.29 for D-PSGD.

## Textbook verdict

The [chair](https://openreview.net/forum?id=zHmxUzb4kv&noteId=w57WYtMPDD) recorded unanimous rejection and no author reply. Preserve the per-message result and label total cost unresolved. [Tables 5–6, p. 21](https://openreview.net/pdf?id=zHmxUzb4kv#page=21) show how the distinction changes the conclusion. At Δ = 10⁻⁵ on CIFAR-10, both personalized methods take eight rounds to 50%. Quantization cuts each payload from 250.40 to 140.85 KB but the reported aggregate rises from 78.25 to 8,994.56 MB.

For the ring, even the monitoring traffic alone under the printed algorithm would be at least 90 × 99 × 100 × 2 × 11,220,132 × 21 bits, about 47.7 TiB using the paper's fixed-width assumption. This conditional calculation cannot be reconciled with 1.24 TB without changing the counting convention or implementation. Log executed steps, routed tokens, extrema broadcasts and synchronization time separately. Then compare exact and early-stopped consensus at fixed total bytes and report both worst-client accuracy and residual reference disagreement.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sLi3](https://openreview.net/forum?id=zHmxUzb4kv&noteId=tCPB7OhDEY) | 60 | substantive | Distinguishes convergence to a neighborhood from the advertised claim amid notation and comparison requests. |
| [ZFKx](https://openreview.net/forum?id=zHmxUzb4kv&noteId=PSqUVemoRs) | 80 | substantive | Calculates the earliest allowable stopping step from the ring diameter and directly checks the reported average against it. |
| [RBxJ](https://openreview.net/forum?id=zHmxUzb4kv&noteId=RhM433kbSm) | 60 | substantive | Locates the integration question in two specific predecessors. The suggested step-size counterexample needs qualification. |

<!-- checked pages=1-33 reviews=all discussion=all -->
