# Auditing the Auditors: Validating Automatic Evaluation in Multi-Model LLM Consensus Systems
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=QOJ0esFEmi) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=QOJ0esFEmi&noteId=fNXSl7Imk4)

## Which answers can affect the comparison?

[Sections 3.1–3.2](https://openreview.net/pdf?id=QOJ0esFEmi#page=4) isolate a routing decision in a pipeline of 4-bit models. Llama 3.1 8B answers. Qwen 2.5 7B and Gemma 2 9B independently review. Llama revises. Keep the original when mean reviewer endorsement falls below .5 and the primary's historical accuracy exceeds the reviewer average. The deployed v3 prompt also provides historical scores. To isolate routing, [Algorithm 1](https://openreview.net/pdf?id=QOJ0esFEmi#page=5) replays cached unconditional v1 revisions on every non-bypass. The same text on both sides contributes exactly zero to the accuracy difference even if its correctness is unknown.

This makes a complete paired audit affordable. [Section 3.7](https://openreview.net/pdf?id=QOJ0esFEmi#page=8) covers all 24 changed questions among 200, plus three unchanged controls. In the first slice six definite losses and two pairs with an incorrect gate answer and unresolved revision imply six to eight net losses. The other slice loses four. The combined five-to-six-point loss measures residual **label ambiguity** on this fixed set. The automatic judge had estimated 7.5 points lost. The first assisted annotation pass suggested only 2.5–3.5. A confidence interval for sampling different questions would answer another question.

## Three limits the reviews catch

[tVXe](https://openreview.net/forum?id=QOJ0esFEmi&noteId=lLBCZxFUa5) reports reproducing the automatic result in the supplement and notes the historical accuracies are constants, .66 versus .41 and .385. On those figures the second condition always passes. The whole experiment is about ignoring negative reviews. The supplement itself is outside this reading. More important for an evaluation audit, the review flags the [p. 10 disclosure](https://openreview.net/pdf?id=QOJ0esFEmi#page=10) claiming only language and grammar assistance. [Section 3.5](https://openreview.net/pdf?id=QOJ0esFEmi#page=6) says AI suggested verdicts on 22 of 54 records and guided interpretation on six. The abstract acknowledges the first annotator's assistance. The second annotator was blinded. This inconsistency concerns annotation provenance in the study. It gives no evidence about whether the conference reviewers used AI.

[PvHk](https://openreview.net/forum?id=QOJ0esFEmi&noteId=0mAQG84vjP) credits disclosure of failed tests but questions the significance of this custom gate, narrow model and benchmark scope, and proliferating terms. Calling the original v3 and isolated gate different things has a substantive basis because the prompt changes. The request for clearer definitions stands. [Table 3](https://openreview.net/pdf?id=QOJ0esFEmi#page=13) documents 4-bit GGUF inference. No corresponding full-precision comparison isolates a quantization effect.

[KmT6](https://openreview.net/forum?id=QOJ0esFEmi&noteId=n5Gji1tJhY) identifies the scientific question the audit stops short of answering. Accuracy when generating an answer need not predict accuracy at detecting a wrong answer, especially conditional on disagreement. Which rejected reviews actually contained usable corrections? The review also catches the announced v4 without corresponding results, the absent calibration details in the PDF and the limits of the other audits. [Table 4](https://openreview.net/pdf?id=QOJ0esFEmi#page=15) shows the automatic primary-to-synthesis gain shrinking from 13 to three points on a prespecified second slice, p = .664 there. [Appendix 10](https://openreview.net/pdf?id=QOJ0esFEmi#page=16) selects 15 automatic disagreements in 20 questions, so its positive adjudicated range cannot validate the entire comparison.

## What survives

No author response is archived. The [chair](https://openreview.net/forum?id=QOJ0esFEmi&noteId=pk81ltDne5) rejects on scope, motivation and significance. Two additional checks are worth keeping. [Section 3.6.2](https://openreview.net/pdf?id=QOJ0esFEmi#page=8) achieves 50/50 format compliance after a repair while still accepting an answer contradicting the reference. [Appendix 8](https://openreview.net/pdf?id=QOJ0esFEmi#page=14) finds only 15/30 human–machine agreements for semantic voting, with three dependent pairs per question. Despite the reference line in Figure 4, chance performance for these three labels was never established.

For a PTQ fallback rule, cache the two candidate outputs and audit every actual switch. Estimate the verifier's precision at detecting a *repairable* error on disputed items separately from its own standalone accuracy. Then compare that estimate with a rule based on average model accuracy at the same fallback rate. This tests the reviewer’s mechanism while preserving the original experiment's efficient paired design.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [tVXe](https://openreview.net/forum?id=QOJ0esFEmi&noteId=lLBCZxFUa5) | 70 | substantive | Reports an independent supplement check, simplifies the gate using actual constants and cross-checks conflicting AI disclosures. The supplement was unavailable for independent verification here. |
| [PvHk](https://openreview.net/forum?id=QOJ0esFEmi&noteId=0mAQG84vjP) | 50 | mixed | Identifies the restricted benchmark and model coverage. Treating v3 and the isolated gate as synonyms overlooks the prompt intervention. |
| [KmT6](https://openreview.net/forum?id=QOJ0esFEmi&noteId=n5Gji1tJhY) | 70 | substantive | Separates error recognition from answer generation conditional on rejection and traces the distinct limits of the pilot and gate audit. The missing diagnostic remains a proposal. |

<!-- checked pages=1-17 reviews=all discussion=all -->
