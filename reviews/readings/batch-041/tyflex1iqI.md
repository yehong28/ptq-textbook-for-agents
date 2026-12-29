# Discovering Parameterized Motor Skills for Vision-Language-Action Models

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 16 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=tyflex1iqI#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=tyflex1iqI) · [Chair](https://openreview.net/forum?id=tyflex1iqI&noteId=JS97tDIBdZ) · [Reject](https://openreview.net/forum?id=tyflex1iqI&noteId=eZJEEzDRJa)

## Three different meanings of transfer

PlugVLA extracts recurring short patterns in end-effector position, orientation and gripper commands using separate vector quantizers. The sixteen most frequent patterns each get a low-rank adapter around a supervised policy. A router can bypass these adapters or choose one per action chunk. Its main target is the lowest flow-matching loss among the seventeen alternatives, with a smaller incentive to match the discovered pattern (Eqs. 4–11, pp. 5–6, Appendix D, pp. 17–18). Hence a skill name, an activation and a successful action are three different observations.

| Evaluation | What saw the target task? | Evidence |
| --- | --- | --- |
| RoboTwin Hard transfer, Tables 1–2, p. 7 | Base policy and router trained on target demonstrations. Only the source bank stays frozen. | +6.4 and +0.9 points over the adapted base depending on direction. |
| [RoboTwin Easy transfer](https://openreview.net/forum?id=tyflex1iqI&noteId=CvZtEiXMbD) | Base policy trained on target demonstrations. Bank and router stay frozen. | +2.1 and +1.4 points. The difficulty changes alongside router training. |
| [Real robot](https://openreview.net/forum?id=tyflex1iqI&noteId=aeWMXhUK43) | Training uses only A and B at every stage. | In ten trials each, held-out yellow bag onto green box improves from 3 to 7 successes. Both policies fail all 30 unseen left-goal trials. |

Appendix E.4 (p. 18) acknowledges router adaptation. The [stage-specific clarification](https://openreview.net/forum?id=tyflex1iqI&noteId=Ki8nzBVbIn) adds target exposure in base training. The real-robot reply appears to swap training task letters relative to Appendix G (p. 20), preserving the same held-out combination.

## How to tell whether the bank earns its keep

[29BG](https://openreview.net/forum?id=tyflex1iqI&noteId=dIgfV3a2rB) questions generalization beyond the simulator, adaptation cost, latent conditioning and redundant supervision. [Mixed labels](https://openreview.net/forum?id=tyflex1iqI&noteId=KF6kNpXRaB) beat minimum-loss labels alone 32.9 to 29.3 on RoboTwin8 Hard. [Capacity-matched latent modulation](https://openreview.net/forum?id=tyflex1iqI&noteId=tIfSHfIWtl) reaches 27.0 with different active compute. Bank fitting, scoring and router training add 11.3 A100 hours over 54 for base tuning, excluding any separate discovery cost. [LIBERO-Plus](https://openreview.net/forum?id=tyflex1iqI&noteId=8gMI43zQph) moves from 84.6 to 85.1 frozen and 87.3 with router adaptation. [29BG correctly locates most observed improvement](https://openreview.net/forum?id=tyflex1iqI&noteId=4YO2pNKS95) in that last step. [Added adaptation baselines](https://openreview.net/forum?id=tyflex1iqI&noteId=TqaXBAgjvM) strengthen the practical result. Whether an adapted router would also exploit an arbitrary source bank remains open.

[ierx](https://openreview.net/forum?id=tyflex1iqI&noteId=ee5ce6MWcm) reports missing tables in their view, though p. 7 and the [reposted tables](https://openreview.net/forum?id=tyflex1iqI&noteId=1KHOw6Tpis) contain them. [Three evaluation seeds](https://openreview.net/forum?id=tyflex1iqI&noteId=yTKgk3Dxcw) yield +1.06 points on transfer to eight tasks using fixed checkpoints. The reviewer also catches that joint-space discovery changes the input. [Holding end-effector inputs fixed](https://openreview.net/forum?id=tyflex1iqI&noteId=9IfFSpaFSB) gives 33.00 versus 30.26 with a monolithic codebook. Sensitivity sweeps use just 20 trials per setting on one task.

[TYMh](https://openreview.net/forum?id=tyflex1iqI&noteId=zWJIiZuTEE) separates extra capacity from motion grouping. Against [random data partitions](https://openreview.net/forum?id=tyflex1iqI&noteId=4WUWQPgy1a), gains rise from 2.8 points on Easy to [7.1 on Hard](https://openreview.net/forum?id=tyflex1iqI&noteId=uAyhwhvjoQ). [Label agreement](https://openreview.net/forum?id=tyflex1iqI&noteId=Y82KZ0iNEw) falls from 81.65% on assigned demonstration segments to 60.78% matching routed and executed motion under deployment, a different comparison. [TYMh maintains rejection](https://openreview.net/forum?id=tyflex1iqI&noteId=PgENrVpFLg) despite broader coverage. Switching routes at 63.13% of adjacent replans coexists with smoother average commands. Neither that average nor [cross-bank replacements](https://openreview.net/forum?id=tyflex1iqI&noteId=AiD91nPqTX) averaging 63% against 70% original isolates unnecessary switches. Compare retaining the prior choice against switching from identical states near a routing tie. The [chair rejects](https://openreview.net/forum?id=tyflex1iqI&noteId=JS97tDIBdZ) on limited broad reuse and unresolved switching. Page 10 discloses LLM editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [29BG](https://openreview.net/forum?id=tyflex1iqI&noteId=dIgfV3a2rB) | 70 | substantive | Isolates how much benefit follows target router adaptation and requests latent controls. The initial summary reverses the action-fit criterion, which minimizes loss. |
| [ierx](https://openreview.net/forum?id=tyflex1iqI&noteId=ee5ce6MWcm) | 60 | mixed | Requests a monolithic end-effector control and stage-specific exposure. The reviewer reports incomplete table access and lacks direct numerical appraisal of those rows. |
| [TYMh](https://openreview.net/forum?id=tyflex1iqI&noteId=zWJIiZuTEE) | 80 | substantive | Proposes matched random partition and continued tuning controls, then distinguishes unnecessary switches and cross-bank use from within-bank substitution. The switch counterfactual remains unspecified. |

<!-- checked pages=1-23 reviews=all discussion=all -->
