# SSN++ — Layerwise Subspace Networks for Low-Bandwidth Pipeline Training

Coverage | Paper: pp. 1–57, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · N7pHNz2agR](https://openreview.net/pdf?id=N7pHNz2agR) · [Accept](https://openreview.net/forum?id=N7pHNz2agR&noteId=naYld4Clw4)

## Which part of the headline survives a missing baseline?

SSN++ asks whether sending just k coefficients forces every local computation to use the same k directions. [Equations 2–6](https://openreview.net/pdf?id=N7pHNz2agR#page=4) let groups of attention heads and MLP units write into their own spaces. An orthogonal Procrustes transform preserves coefficient norms. A learned gate merges outputs, then three causal filters decode the current and preceding eight compressed tokens at the receiver. [Appendix E](https://openreview.net/pdf?id=N7pHNz2agR#page=32) matters here. Orthogonal transport is invertible in coefficient space, ambient vectors can change greatly, aggregation is many-to-one and integer transmission adds rounding. The [chair's](https://openreview.net/forum?id=N7pHNz2agR&noteId=yhhtjyZDgy) reference to a norm-preserving penalty is imprecise. The transform is built in.

At 1B, [Tables 1–3](https://openreview.net/pdf?id=N7pHNz2agR#page=7) give dense, matched SSN, SSN++ and INT8/INT4 SSN++ C4 losses of 3.1227, 3.5102, 3.3824 and 3.2677. The two BF16 subspace models use k = 40 and 160 bytes per token both directions combined. Matching the nonlinear values and embedding factorization leaves a 0.1278 nat advantage at essentially equal trainable counts. [Appendix F.1](https://openreview.net/pdf?id=N7pHNz2agR#page=36) shows that spending those same bytes on rank 104 raises the count to 1093.35M from 1077.80M. Holding rank fixed in the shorter [Table 8 study](https://openreview.net/pdf?id=N7pHNz2agR#page=44), quantization actually costs 0.0063 nats. Its value is the rank one can buy.

## Three readings of the evidence

[EvSN](https://openreview.net/forum?id=N7pHNz2agR&noteId=yXfF1UNO1Z) backs the architectural result but asks to give ordinary SSN the same 8/4 format and extra rank. Table 9 bundles grouping and gating, then adds all three decoders together. A trained network's response to disabling a module cannot answer what it would learn without that module. Retrain with identical decoder weights in number and shape, feeding all nine taps current activations instead of history. That controls additional transformations while changing information access.

[WHTP](https://openreview.net/forum?id=N7pHNz2agR&noteId=Bb7PEJR1Nj) makes the numerical consequence precise. Fixed-rank architecture closes 33.0% of the gap. The 62.6% includes rank expansion. Without the other high-rank cell we cannot rank the two sources of improvement. The reviewer also challenges [ResBM optimizer parity](https://openreview.net/pdf?id=N7pHNz2agR#page=37) because only MAPL has an explicit exception to common AdamW, and catches a coordinate error in [J.5](https://openreview.net/pdf?id=N7pHNz2agR#page=54). Haar row squared norms equal k/d in expectation. Even a diffuse expanded vector can come from a one-hot coefficient vector. Measure tails in the actual wire coordinates, or randomize the invertible transport at fixed function and measure rounding error. [J.6](https://openreview.net/pdf?id=N7pHNz2agR#page=54) already supports empirical tolerance under the tested basis.

[2F75](https://openreview.net/forum?id=N7pHNz2agR&noteId=NZ67oojnbY) sees a coherent mechanism and proposes predicting where separation helps using local geometry. [Table 10](https://openreview.net/pdf?id=N7pHNz2agR#page=47) is a useful failed prediction. Moving from shared to per-layer subspaces improves Welch ratio from 1.33 to 1.25 while loss moves from 3.539 to 3.549. Splitting attention from MLP then reaches 3.422. [Equation 34](https://openreview.net/pdf?id=N7pHNz2agR#page=23) gives equal expected error for partitions of fixed targets under independent random orientations, further limiting claims from optimal projection theory alone. Test the proposed predictor against retrained layer subsets. [J.7](https://openreview.net/pdf?id=N7pHNz2agR#page=56) shows why naive interventions mislead. Projecting ambient MLP outputs leaves cached group coefficients intact, so the all-layer loss cost of 0.1803 matches the final compressed layer alone.

## Verdict and scope

The [chair](https://openreview.net/forum?id=N7pHNz2agR&noteId=yhhtjyZDgy) accepts the BF16 result despite the missing rank baseline and decoder controls. No author discussion is archived to verify further resolutions. Separate per-update speed from time to quality. [Appendix F.5](https://openreview.net/pdf?id=N7pHNz2agR#page=38) times short pipeline runs with emulated serial 200 Mb/s links, then maps separately trained trajectories onto those times. At 1B, 486.1 versus 20.3 seconds per update becomes roughly 1161 versus 113 hours to the same C4 loss. Dense wins on one node. [Page 10](https://openreview.net/pdf?id=N7pHNz2agR#page=10) discloses AI-assisted drafting and editing by authors.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer EvSN](https://openreview.net/forum?id=N7pHNz2agR&noteId=yXfF1UNO1Z) | 60 | substantive | Identifies the missing factorial cell and a capacity-matched current-token decoder. Does not resolve which mechanism dominates. |
| [Reviewer WHTP](https://openreview.net/forum?id=N7pHNz2agR&noteId=Bb7PEJR1Nj) | 70 | substantive | Reconciles gap percentages, checks a baseline optimizer and locates a mathematical issue in J.5. The actual optimizer exception remains unverified. |
| [Reviewer 2F75](https://openreview.net/forum?id=N7pHNz2agR&noteId=NZ67oojnbY) | 60 | substantive | Uses the geometry and loss dissociation to propose a layer-level predictor. Does not test whether that predictor works. |

<!-- checked pages=1-57 reviews=all discussion=all -->
