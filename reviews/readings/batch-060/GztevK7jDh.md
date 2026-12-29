# Constructing Informative Subtask Representations for Multi-Agent Coordination

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 6 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=GztevK7jDh#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=GztevK7jDh) · [Chair](https://openreview.net/forum?id=GztevK7jDh&noteId=YxQlgS7CVl) · [Reject](https://openreview.net/forum?id=GztevK7jDh&noteId=2sbhPSakhg)

## When does a discrete role help a team?

LSVQ tackles the risk that agents sharing parameters all choose similar behavior. A nearest-code lookup on each current observation assigns a role, a decoder reconstructs the global state from all role vectors together and a hypernetwork turns each role into weights for a policy or value head. The policy has recurrent history. The selector in Eq. 3 does not, despite the broader history-based definition on p. 2. Reinforcement learning gradients stop at the role learner (§3, pp. 3–6). This is representation learning via vector quantization.

[E766](https://openreview.net/forum?id=GztevK7jDh&noteId=IhqRvHUL0E) asks why a single deterministic assignment from current local data suffices for sustained skills and whether the choice of QMIX limits the result. The [authors](https://openreview.net/forum?id=GztevK7jDh&noteId=DCIwhcXpMP) motivate the code through joint state information and attribute weaker LDSA scores to game engine 4.6.2 versus 4.10. Nearest-neighbor lookup explains determinism but cannot ensure all codes are used or prevent flipping near a boundary. [E766](https://openreview.net/forum?id=GztevK7jDh&noteId=kXyGCUYKKB) slightly increases the score while questioning the gains for MADDPG, football and SMACv2.

[J7bq](https://openreview.net/forum?id=GztevK7jDh&noteId=sIbi3hXD2z) distinguishes deterministic projections from general stochastic observations, questions unequal episode-step budgets, weaker QMIX results and missing context on grouping and attention. The [reply](https://openreview.net/forum?id=GztevK7jDh&noteId=ImJSGq3LGe) accepts imperfect reconstruction and appeals to usual training horizons. Extrapolating learning curves requires longer runs. The [unchanged assessment](https://openreview.net/forum?id=GztevK7jDh&noteId=R2jRG10qO6) predates the [authors' progress note](https://openreview.net/forum?id=GztevK7jDh&noteId=Ve9TPNvLgk) and [uploaded revisions](https://openreview.net/forum?id=GztevK7jDh&noteId=0YJ6Jy78WK). Appendices A and D.2 now include related methods and SMACv2. Random starting positions and team compositions provide a meaningful stress test but leave observation noise as a separate question.

[qmnG](https://openreview.net/forum?id=GztevK7jDh&noteId=Wsv6AHJecO) asks about HSL, stronger algorithms, scaling the proposed model down, football losses and identical agents. The [response](https://openreview.net/forum?id=GztevK7jDh&noteId=edE4xoUXMT) contrasts HSL's skill ID objective with global reconstruction, defends a shared mixer and reveals that observations contain **agent IDs**. IDs resolve symmetry but also permit a fixed division of labor. Figure 6 enlarges QMIX only. The football exception in D.1 remains unexplained. [FTem](https://openreview.net/forum?id=GztevK7jDh&noteId=tklKXrPcNo) asks about disentanglement and tuning. The [reply](https://openreview.net/forum?id=GztevK7jDh&noteId=EbufSj7CYu) leaves disentanglement open and describes a common eight-code setting (Table 2, p. 14). Only two scenarios receive the code-count sweep.

## Test local usefulness independently of joint reconstruction

The [chair](https://openreview.net/forum?id=GztevK7jDh&noteId=YxQlgS7CVl) sees progress and wants broader tests. Even perfect reconstruction from all agents' codes can coexist with one agent knowing nothing about a teammate's state. Compare ID-only roles, randomly permuted IDs per episode and observation-based roles under identical budgets. Hold the local view fixed while varying hidden conditions. If the needed action changes, the selector needs history or communication. A t-SNE cluster for dead agents (§4.3) demonstrates a recognizable state, a much weaker claim than coordinated specialization.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [E766](https://openreview.net/forum?id=GztevK7jDh&noteId=IhqRvHUL0E) | 70 | substantive | Checks the assignment assumption and reevaluates specific revised figures. Does not quantify the apparent small gains. |
| [J7bq](https://openreview.net/forum?id=GztevK7jDh&noteId=sIbi3hXD2z) | 70 | substantive | Distinguishes observation laws and challenges training horizons. The follow-up predates the new experiments. |
| [qmnG](https://openreview.net/forum?id=GztevK7jDh&noteId=Wsv6AHJecO) | 70 | substantive | Constructs an identical-agent counterexample that exposes use of IDs. The suggested alternative capacity match is untested. |
| [FTem](https://openreview.net/forum?id=GztevK7jDh&noteId=tklKXrPcNo) | 60 | mixed | Asks about tuning and disentanglement. The latter needs a definition of which factors to separate. |

<!-- checked pages=1-16 reviews=all discussion=all -->
