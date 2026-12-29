# Dual-Process Atomic Skill Learning — Decoupling Semantic Reasoning and Real-Time Control

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 16 author replies and 7 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=YJ8Ar8qmTF#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=YJ8Ar8qmTF) · [Chair](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=rZl48sJEEI) · [Reject](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=bJILXLWGvf)

## What does a code actually do?

DASL tries to learn discrete skills from language and trajectories without subtask annotations. An Option Transformer selects a code every I steps. The controller adds the repeated skill embedding to each new observation and predicts actions. Training also denoises fused trajectories conditioned on the skills, discarding the denoiser during execution (pp. 3–6, Algorithm 1, p. 13). Table 5 (p. 8) makes the central ambiguity visible. Variant A uses all 20 codes at 28.34% LOReL state success, while DASL uses 19 at 58.49%. These are single-seed results. Pages 14 and 17 distinguish task and wording averages and identify borrowed baseline results.

## What the controls reveal

[3Kpt](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=XCPs9sScpf) asks what the horizon H actually controls in Variant B, which disables diffusion. [The answer](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=6x9vodcZ8V) is nothing once I and inference history are fixed. Training consumes full trajectories. H bounds the denoiser input. The A-to-B change shortens I from five to two on LOReL state inputs. The [three-seed diagnostics](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=o6q0Qc4PHW) even reverse the ordering by language association and success between B and the restricted-gradient model. The reviewer [accepts the explanation](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=gLlteOS57S).

[X4WN](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=vwpfsaMV8z) traces Equation 6 to ordinary backpropagation through repeated inputs, notes prior training-only diffusion, questions shrinkage of learned representations, and requests rescaling, common protocols and actual selector timing. [The authors](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=aPrg1bWUn4) confirm that later losses can still reach the first retained input through causal attention. Restricting paths gives 45.92% versus 54.22% full success. Multiplying retained gradients by interval length recovers 51.67%, leaving a much smaller gap. [Across benchmarks](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=Ei0dYQ6DtA), equal intervals and horizons do better in Kitchen and CALVIN, shorter intervals in BabyAI. [Profiling](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=CtDXlahIDq) reveals the original selector ran every step. Caching raises mean frequency from 13.61 to 17.37 Hz, distinct from CUDA optimizations on p. 31. The reviewer [credits improved reliability](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=64LiBw6z8g) but [maintains the novelty objection](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=ghDTIyASNR) after [further clarification](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=7OBY8LPAsF). The authors [defend the combination](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=kSjBS1z00a).

[yxBC](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=MtERg9KeJv) requests matching duration, history and tuning, isolating conditioning, and varying observation sampling separately from skill duration. [Three matched timing settings](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=4csvp5oKGd) improve success successively from 39.35% to 47.04% to 54.22%. [Removing explicit conditioning](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=g8TQtuWrDH) gives 47.07% versus 39.58% without diffusion. Full and no-diffusion models average 19 active codes each. [Matched LISA](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=sO1MU3VFfS) still collapses, yielding 17.63% across five wording categories. Its original seen-state reproduction here is 12.78% against a cited 66.7%. The reviewer [accepts the internal gains](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=deB6CQ034N) but still wants a functioning comparator. [Other failed reproductions](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=mV2WZ0jnSo) establish precedent without closing the gap.

[BKXh](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=cvxZsuIEtV) points out that the physical composites had demonstrations (Table 25, p. 28). The [authors agree](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=09u47OIG9F) that Kitchen gains concern partial execution. Completion of all four unseen subtasks is zero in both modalities and two held-out sequences share substantial training prefixes (pp. 15, 20).

## Which claim survives?

The [chair](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=rZl48sJEEI) weighs the [additional controls](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=oelxVwbHd7) against standard gradients, uneven baselines and limited reuse evidence. The defensible result is a gain in action performance at similar code coverage. A stronger reuse test would measure success specifically after the first unfamiliar transition and intervene on the selected code there. Page 10 discloses AI-assisted editing and formatting.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [yxBC](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=MtERg9KeJv) | 70 | substantive | Separates sampling frequency from skill duration and revises the live concern to a functioning codebook. The original LISA discrepancy remains unexplained. |
| [BKXh](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=cvxZsuIEtV) | 60 | substantive | Connects demonstration availability and the four-step completion column to the exact generalization claim. No follow-up weighs the remaining LOReL evidence. |
| [X4WN](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=vwpfsaMV8z) | 80 | substantive | Traces gradient paths through the algorithm, requests a rescaling control and checks selector cost. Multiple follow-ups separate reliability from novelty, with limited discussion of the combined effect. |
| [3Kpt](https://openreview.net/forum?id=YJ8Ar8qmTF&noteId=XCPs9sScpf) | 70 | substantive | Identifies that the nominal horizon can disappear from a specific ablation. Accepts the clarification without probing whether changing the interval is itself novel. |

<!-- checked pages=1-31 reviews=all discussion=all -->
