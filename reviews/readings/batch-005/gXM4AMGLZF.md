# RATIO — Reasoning Analysis and Token-level Inference Optimization for Quantized Reasoning Models

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 30 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=gXM4AMGLZF#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=gXM4AMGLZF) · [Chair](https://openreview.net/forum?id=gXM4AMGLZF&noteId=lk9yAYzWvV) · [Reject](https://openreview.net/forum?id=gXM4AMGLZF&noteId=UdSo8zXriy)

## A reply changes the question

RATIO tries to remove unproductive deliberation induced by quantization. It compares quantized and full-precision models on identical prefixes, then checks tokens favored by both AWQ and GPTQ against actual rollouts, correctness, repetition and context. A static penalty subtracts the smaller of the two median positive log-odds shifts, normalized by the median across selected tokens (pp. 4–6, Appendix C, pp. 14–21). Equation 67 derives exact probability matching for a **single** logit with all others fixed. Applying several normalized penalties together is a heuristic. Context enters offline selection, never the decision to penalize a particular occurrence.

[3ANa](https://openreview.net/forum?id=gXM4AMGLZF&noteId=QgVdDN61Cz) asked whether the intervention helps near full precision. The [8-bit result](https://openreview.net/forum?id=gXM4AMGLZF&noteId=I5xbD1QaJz) on Qwen-1.5B seemed favorable. Mean accuracy rose 57.54% to 58.31% and reasoning length fell 9.37k to 6.83k tokens. Then the [reviewer noticed](https://openreview.net/forum?id=gXM4AMGLZF&noteId=1cPRZnflMi) that BF16 already generated **more** tokens than untreated W8, 9.46k. Could this simply be a general shortening technique?

Applying the [same penalties to BF16](https://openreview.net/forum?id=gXM4AMGLZF&noteId=1wmVH3SbtZ) shortened reasoning to 8.85k but cut accuracy from 60.98% to 57.08%. The response to suppression depends on numerical precision in this comparison. The mechanism remains open. Aggregate inflation cannot explain the W8 effect by itself. A decisive next experiment would branch from the same prefix, allow or suppress the candidate token, and measure whether an existing wrong answer gets corrected or a correct one gets lost.

## Which intervention earned the gain?

[kujV](https://openreview.net/forum?id=gXM4AMGLZF&noteId=I5vNjgN2Ms) asked for fixed-size selection ablations, transfer, shuffled assignments and evidence that the markers represent inefficient thought. In the [17-token comparison](https://openreview.net/forum?id=gXM4AMGLZF&noteId=OeVWF0fWvK), contextual review alone nearly matches the full procedure on Qwen-7B GPTQ, 64.63% versus 64.81% and 10.67k versus 10.59k. Cross-model transfer works partially but moves both tokens and penalties. The [authors acknowledge](https://openreview.net/forum?id=gXM4AMGLZF&noteId=bxkFociwNd) the static rule can also discourage useful verification. The [shuffle control](https://openreview.net/forum?id=gXM4AMGLZF&noteId=ws2c0uoSw9) changes Qwen-7B GPTQ accuracy by only 0.02 points, against 1.60 points for AWQ. [Independent calibration](https://openreview.net/forum?id=gXM4AMGLZF&noteId=aiI6rq6LaG) even edges shared penalties on both metrics for Qwen-1.5B GPTQ.

[pfyz](https://openreview.net/forum?id=gXM4AMGLZF&noteId=PZGjNbOsmP) identified a counterexample already in Table 2 (p. 9). A uniform unit penalty beats the full method on both axes under 1.5B GPTQ. A [broader sweep at 7B](https://openreview.net/forum?id=gXM4AMGLZF&noteId=vgVEYLAnXK) favors tailored penalties. [QwQ-32B](https://openreview.net/forum?id=gXM4AMGLZF&noteId=FRba9MQWke) gets roughly 8–9% shorter traces with average accuracy changes under 0.1 point against the untreated quantizers. [pfyz maintained the rating](https://openreview.net/forum?id=gXM4AMGLZF&noteId=0zJV6IdKIA) before a [further 14B sweep](https://openreview.net/forum?id=gXM4AMGLZF&noteId=oqdHy5DwPd).

## Fix the denominator before using the headline

[rbq3](https://openreview.net/forum?id=gXM4AMGLZF&noteId=QBSbuLhaLi) flagged inconsistent gains and overlap. The [authors confirmed](https://openreview.net/forum?id=gXM4AMGLZF&noteId=WU76hyobdC) counting 50 calibration questions each from AIME and GPQA in the evaluation, then rescored existing outputs on 70 and 148 remaining questions. Use the [corrected 1.5B AWQ figures](https://openreview.net/forum?id=gXM4AMGLZF&noteId=OeVWF0fWvK), +10.16 points and −54.84% length, in place of +9.78 and −51.34% in Table 1 (p. 7). [Extra seeds](https://openreview.net/forum?id=gXM4AMGLZF&noteId=gE3sLw2zlc) support the small-model gains. [LiveCodeBench transfer and seven of eight repeated review decisions](https://openreview.net/forum?id=gXM4AMGLZF&noteId=IuFDNGxChE) provide partial reassurance. [rbq3 remained borderline](https://openreview.net/forum?id=gXM4AMGLZF&noteId=RfS1qbzN6B) about domain sensitivity.

[Calibration](https://openreview.net/forum?id=gXM4AMGLZF&noteId=1pychIT8oa) involves a 63-word recovery list, external model review, human decisions and 25 GPU-hours. [Measured time savings](https://openreview.net/forum?id=gXM4AMGLZF&noteId=LY7slkAOn7) imply roughly eleven comparable evaluation workloads to recover this cost against untreated GPTQ. [Further ablations](https://openreview.net/forum?id=gXM4AMGLZF&noteId=QJgJoOWqXv) and the BF16 control resolved [3ANa’s empirical objections](https://openreview.net/forum?id=gXM4AMGLZF&noteId=YriEnkl5Bd). The remaining objection was novelty. The [chair](https://openreview.net/forum?id=gXM4AMGLZF&noteId=lk9yAYzWvV) reported reservations about the reviews but recommended rejection.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [pfyz](https://openreview.net/forum?id=gXM4AMGLZF&noteId=PZGjNbOsmP) | 70 | substantive | Finds a uniform penalty winning on both axes and revisits the claim after a broader sweep. A direct challenge to adaptivity. |
| [rbq3](https://openreview.net/forum?id=gXM4AMGLZF&noteId=QBSbuLhaLi) | 80 | substantive | Spots evaluation overlap and follows the exclusion of calibration questions through rescoring to a qualified final judgment. |
| [3ANa](https://openreview.net/forum?id=gXM4AMGLZF&noteId=QgVdDN61Cz) | 70 | substantive | Uses near-full precision to test whether the intervention is quantization-specific and returns to the interpretation in discussion. |
| [kujV](https://openreview.net/forum?id=gXM4AMGLZF&noteId=I5vNjgN2Ms) | 70 | substantive | Specifies size-matched and shuffled markers and asks whether they actually identify inefficient thought. The controls attack distinct alternatives. |

<!-- checked pages=1-21 reviews=all discussion=all -->
