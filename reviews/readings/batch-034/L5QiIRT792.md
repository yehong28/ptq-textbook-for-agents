# FlowCoMotion — Text-to-Motion Generation via Token–Latent Flow Modeling

Coverage | Paper: pp. 1–24, all extracted text including references, through Appendix E.5. Some diagram symbols are garbled in extraction | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · L5QiIRT792](https://openreview.net/pdf?id=L5QiIRT792) · [Reject](https://openreview.net/forum?id=L5QiIRT792&noteId=PrKUgI21HY)

## What a mixed representation buys

FlowCoMotion asks whether a discrete motion stream can preserve action identity while a continuous one retains precise dynamics. A 64-dimensional multiscale residual quantizer shares a codebook across temporal resolutions, and a 192-dimensional continuous stream receives multi-view teacher supervision. After reconstruction learning and decoder-only kinematic training, a text-conditioned flow learns the joint endpoint. [§§3–4, pp. 3–7](https://openreview.net/pdf?id=L5QiIRT792#page=3) and [Appendix E, pp. 21–23](https://openreview.net/pdf?id=L5QiIRT792#page=21) specify 40 Euler steps, guidance scale two and benchmark use of reference durations.

[Tables 3–4](https://openreview.net/pdf?id=L5QiIRT792#page=8) justify trying the representation. At matched total width, switching from continuous to hybrid improves HumanML3D top-three retrieval from 0.796 to 0.832 and FID from 0.087 to 0.061 with flow. With diffusion the FID improvement shrinks to 0.003. Even the direction of the comparison between generators depends on representation. With continuous features alone diffusion has better FID (0.078 vs 0.087). On SnapMoGen the hybrid improves generation yet slightly worsens reconstruction joint error versus the continuous arm (4.4234 vs 4.3650).

## Three distinct missing comparisons

- [Teko](https://openreview.net/forum?id=L5QiIRT792&noteId=xsblA5t1Jj) credits broad testing but asks for the precise fusion operator, three-stage training cost and demonstration videos. [Eq. 4](https://openreview.net/pdf?id=L5QiIRT792#page=4) names a network, p. 5 calls the endpoint concatenated, and [Appendix D.3](https://openreview.net/pdf?id=L5QiIRT792#page=20) offers possible residual networks. These leave materially different implementations open. [Figure D](https://openreview.net/pdf?id=L5QiIRT792#page=16) times inference over 100 samples on one 2080 Ti. A fast deployed model alone cannot establish how much generation amortizes extra training.
- [eiqx](https://openreview.net/forum?id=L5QiIRT792&noteId=8KWAmS38xU) identifies CODA and DC-Motion as precedents, asks for current competitors, a distillation ablation and plain concatenation, linear and attention controls. The missing comparisons matter, though the blanket performance objection overreaches. [Table 2](https://openreview.net/pdf?id=L5QiIRT792#page=8) does beat StableMoFusion on SnapMoGen top-one and FID, while MoMask++ wins top-one. Resolve [§3.3](https://openreview.net/pdf?id=L5QiIRT792#page=4) describing KL versus [Appendix E.1](https://openreview.net/pdf?id=L5QiIRT792#page=21) describing squared loss before replicating distillation.
- [9PAY](https://openreview.net/forum?id=L5QiIRT792&noteId=LlT9BbIRk9) asks for KIT and challenges the division of labor. [Table B](https://openreview.net/pdf?id=L5QiIRT792#page=17) finds semantic mAP 0.40 vs 0.33 for tokens versus continuous PCA features, while speed and jerk prediction favor continuous features. A downstream generator can ignore readable information. The reviewer proposes exchanging branches, a direct test also relevant to the broad claim that discrete features lose details.

[The chair](https://openreview.net/forum?id=L5QiIRT792&noteId=4r7wXBscIF) confirms there was no rebuttal. Component isolation and novelty remain open.

## How to test the explanation

Hold motion duration and skeleton fixed. Pair the same action at two speeds, then opposite turns at matched speed. Decode original, single-branch and joint swaps. Score direction, degrees turned, root speed and jerk separately. Include same-condition donor swaps to detect off-distribution seams. Apply the same design to PTQ when attributing different skills to a quantized stream and a residual correction.

[Proposition D.1](https://openreview.net/pdf?id=L5QiIRT792#page=19) orders expected optimal risks for nested information. Its proof wrongly orders conditional variances almost surely. A rare subgroup can have higher variance than the full population. The theorem also compares a pair to its own constituents, leaving capacity-reallocated baselines unconstrained. [D.2](https://openreview.net/pdf?id=L5QiIRT792#page=20) assumes tighter endpoint dispersion and orders upper bounds. Neither result validates the claimed mechanism.

[The authors describe LLM polishing](https://openreview.net/pdf?id=L5QiIRT792#page=13) and exclude experimentation in that statement. [Appendix E.5](https://openreview.net/pdf?id=L5QiIRT792#page=24) separately uses DeepSeek-R1 to select the diagnostic test subset.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Teko](https://openreview.net/forum?id=L5QiIRT792&noteId=xsblA5t1Jj) | 60 | substantive | Points to the undefined coupling operation and separates inference from three-stage cost. Does not reconcile the concatenation description. |
| [Reviewer eiqx](https://openreview.net/forum?id=L5QiIRT792&noteId=8KWAmS38xU) | 60 | mixed | Names comparable methods and inexpensive fusion controls. The StableMoFusion comparison fails against the submitted SnapMoGen table. |
| [Reviewer 9PAY](https://openreview.net/forum?id=L5QiIRT792&noteId=LlT9BbIRk9) | 70 | substantive | Reads Table B against the central claim and proposes branch interventions to discriminate accessibility from use. Gives no actual swap results. |

<!-- checked pages=1-24 reviews=all discussion=all -->
