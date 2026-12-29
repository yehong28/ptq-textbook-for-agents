# OPQ — On-Policy Quantization for Low-Bit Large Language Models

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 13 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=91Q3RaHTYz#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=91Q3RaHTYz) · [Chair](https://openreview.net/forum?id=91Q3RaHTYz&noteId=HLEkVCMexR) · [Reject](https://openreview.net/forum?id=91Q3RaHTYz&noteId=mUbvs2ramy)

## Which part of recovery depends on the training trajectory?

Even a small change in the next token can take the low-bit model to a prefix the teacher seldom visits. OPQ lets that student generate fresh responses, then trains it on distributions from a frozen teacher. A floating copy of the current student supplies a second reference. When quantization drops tokens carrying substantial teacher probability from the leading set, the training objective gives forward KL more weight. A separate term penalizes differences in attention keys and values between the student's two views. Dense master weights are updated, so this is quantization-aware distillation (pp. 5–6, Algorithm 1 and Eq. 4). The sequence KL identity in Appendix C, pp. 14–16, explains why prefixes matter. Its expectation over changing student trajectories introduces a dependence that the sampled update ignores.

The largest headline gap, 56.05 against 46.56 on Qwen3-8B W2 (Table 1, p. 8), compares entire training recipes. For trajectory choice alone, compare 70.71 on fixed teacher responses with 72.31 on student responses using reverse KL in both runs (Qwen3.5-4B W3, Fig. 1 and Table 3, pp. 2, 9). Adding K/V alone reaches 72.96, dynamic mixing alone 73.20 and both 73.60. Figure 4 also gives an intriguing caution. With queries fixed, substituting teacher values alone slightly worsens teacher KL, yet substituting values alongside keys improves over substituting keys alone. An intervention on one member of a pair can misrepresent its joint contribution.

## What does the proof actually distinguish?

[oGLi](https://openreview.net/forum?id=91Q3RaHTYz&noteId=2sG6KK0wBi) identified two exceptions to the argument from Lemma 1. Any fixed positive forward weight gives the corrective gradient. Moving probability around within an unchanged top set leaves the adjustment blind. The [reply](https://openreview.net/forum?id=91Q3RaHTYz&noteId=t63SxsfuDT) accepts both points. Reverse KL still acts on the whole vocabulary when adjustment is zero. A correlation of 0.73 before training and 0.55 afterward between the proposed signal and extra KL supports diagnosis. It cannot tell us which intervention would help that token.

The same reviewer asked about prior reinforcement learning work and uneven data exposure. The [prompt control](https://openreview.net/forum?id=91Q3RaHTYz&noteId=ty6l0cLJEM) distinguishes distillation from reward-based optimization and raises BitDistiller from 55.52 to 57.50 on Qwen3.5-4B W2, against OPQ at 63.27.

[p1h9](https://openreview.net/forum?id=91Q3RaHTYz&noteId=T9KXw0eeIj) independently requested fixed mixtures and comparable timing. The [comparison](https://openreview.net/forum?id=91Q3RaHTYz&noteId=IMujrkYphn) puts equal mixing at 63.03, just 0.24 points behind dynamic mixing with K/V held fixed. On the same A800 host, W2 quantization takes 2.79 versus 0.75 hours for BitDistiller, with closely matched decode costs. The W3 runs on different machines in Table 6 (p. 14) cannot settle that ordering. The [reviewer remained unconvinced](https://openreview.net/forum?id=91Q3RaHTYz&noteId=lAxzxLbODT). The [authors](https://openreview.net/forum?id=91Q3RaHTYz&noteId=7bgXiMos7Y) redirected attention to trajectories and larger gains on particular tasks.

[4uAi](https://openreview.net/forum?id=91Q3RaHTYz&noteId=IfvcsECZW3) [maintained weak acceptance](https://openreview.net/forum?id=91Q3RaHTYz&noteId=2Eaa70oSdC) after [larger and cross-family models plus additional vision tests](https://openreview.net/forum?id=91Q3RaHTYz&noteId=rOLbjiN7vm). The vision components remain high precision. The [chair](https://openreview.net/forum?id=91Q3RaHTYz&noteId=HLEkVCMexR) recommended rejection over mechanism, component gains and coverage. Correct one point in that report. Tables 1–2 already include an integer adaptation of BitDistiller, and the [revision summary](https://openreview.net/forum?id=91Q3RaHTYz&noteId=gAz6qV0Moo) updates it.

## The next prediction

Shuffle the token assignments of the dynamic coefficients while preserving their distribution. Compare against both equal mixing and the intact rule over repeated runs. This separates a preference for a particular average weighting from evidence that the signal picks the right tokens.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [oGLi](https://openreview.net/forum?id=91Q3RaHTYz&noteId=2sG6KK0wBi) | 70 | substantive | Gives two constructions that limit the lemma, including redistribution within a fixed top set. Both can be checked on paper. |
| [p1h9](https://openreview.net/forum?id=91Q3RaHTYz&noteId=T9KXw0eeIj) | 70 | substantive | Requests fixed mixing and comparable timing, then judges the incremental effect after receiving those comparisons. |
| [4uAi](https://openreview.net/forum?id=91Q3RaHTYz&noteId=IfvcsECZW3) | 60 | substantive | Reassesses the transfer experiments after the response. The acknowledgment leaves the high-precision vision component unresolved. |

<!-- checked pages=1-16 reviews=all discussion=all -->
