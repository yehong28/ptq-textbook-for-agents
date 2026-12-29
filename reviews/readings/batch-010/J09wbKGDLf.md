# Quantization Can Preserve Verification While Degrading Self-Generated Supervision

Coverage | Paper: pp. 1–44, all extracted text including references and appendices. Separate evidence files and raw artifacts outside this reading | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · J09wbKGDLf](https://openreview.net/pdf?id=J09wbKGDLf) · [Reject](https://openreview.net/forum?id=J09wbKGDLf&noteId=yoCa0qOBS7)

## Separate the judge, the writer and the student

The practical question is whether a quantized model can select good answers yet produce poor training data. [Figure 2 and §2, pp. 2–3](https://openreview.net/pdf?id=J09wbKGDLf#page=2) fix Q8 candidates while varying a one-token Yes/No judge, then cross the precision of the generator and adapter learner at the same underlying checkpoint. A final-answer oracle labels solutions. SFT imitates every retained solution token. A third experiment crosses prefix source with the model writing the rest.

All nine registered Level-5 judge contrasts on Gemma 4 12B and Qwen3.6-35B-A3B meet the ±0.025 AUROC criterion [Table 1, p. 4](https://openreview.net/pdf?id=J09wbKGDLf#page=4). But 79% and 98% of wrong Q8 MATH answers respectively are truncated. On the hard tier with 64 attempts per problem the 12B BF16 judge scores 0.935 overall, 0.843 on completed attempts and only 0.573 among completed alternatives for the same question, versus 0.880 for majority agreement [Appendix K, pp. 25–26](https://openreview.net/pdf?id=J09wbKGDLf#page=25). The within-question tolerance widens to ±0.05 by design. The NF4 interface fails its probability-mass check there. Even preserved ranking can move the operating point. Q3 calls 60% of completed hard errors correct versus 27% at BF16 [p. 5](https://openreview.net/pdf?id=J09wbKGDLf#page=5).

## Why the training comparison matters

The primary test deliberately selects 300 questions the BF16 model solved one to three times in four. For Gemma, matched BF16 solutions cover 477 rows on 272 problems versus 483 on 275 for NF4. They are 88.6% versus 83.0% correct. On this holdout the NF4 learner gains 21.4 versus 2.5 points. The BF16 learner gains 0.6 versus losing 21.7. Source advantages shrink to 4.6 and 4.9 points on MATH-500 [§4, p. 6](https://openreview.net/pdf?id=J09wbKGDLf#page=6), [Tables 35–36, pp. 38–39](https://openreview.net/pdf?id=J09wbKGDLf#page=38). The BF16 learner trained on completed NF4 rows increases truncation by 24.7 points. On SmolLM3 the post hoc contrast of 38%-correct BF16 versus 74%-correct NF4 sets favors BF16 by 1.9 and 3.6 points on the selected endpoint. The smaller model already loses NF4 verification quality [Table 41, p. 41](https://openreview.net/pdf?id=J09wbKGDLf#page=41). The two headlines cannot be combined into one model-level demonstration.

## How reviewers narrowed the inference

- [vNir](https://openreview.net/forum?id=J09wbKGDLf&noteId=3HNfDbXh0w) praised the crossing and reciprocal continuation, criticized fragmented presentation and asked which textual property could be corrected. The summary goes beyond the data on intermediate reasoning. [Appendix O.2, p. 37](https://openreview.net/pdf?id=J09wbKGDLf#page=37) selects by likelihood differences at fixed correctness, moving only an eighth of the source gap on Gemma. No clear recovery at that dose leaves the mediator unresolved.
- [nrpp](https://openreview.net/forum?id=J09wbKGDLf&noteId=w60crlJU6r) valued reverse transfer but asked for inference calibrated against the authors' own null. [Page 14](https://openreview.net/pdf?id=J09wbKGDLf#page=14) reports rejection at 0.158 and 0.09 at five and twelve seeds under a nominal 0.05 Gaussian seed-only simulation. These are diagnostic rates. Revisit small contrasts and equivalence decisions first. The reviewer also wants source-specific clipping after 2,048-token serialization, training with endings intact, a longer evaluation budget and the main source comparisons rerun without near duplicates. [Page 40](https://openreview.net/pdf?id=J09wbKGDLf#page=40) checks a different loop. The 12 MATH-500 exclusions there also need reconciling with 4 and 6 near matches in [Table 47, p. 44](https://openreview.net/pdf?id=J09wbKGDLf#page=44).
- [7cDS](https://openreview.net/forum?id=J09wbKGDLf&noteId=CKfvb886SR) distinguished off-policy transfer to BF16 from actual NF4 self-training, which still improves here. A weaker generator could teach less for many reasons. Stable discrimination among unrelated problems gives little assurance about selecting one solution from several. The [chair](https://openreview.net/forum?id=J09wbKGDLf&noteId=qZNnIIzrUf) endorsed these limits and explicitly records no rebuttal.

**Use the reciprocal swap twice.** [Table 25, p. 31](https://openreview.net/pdf?id=J09wbKGDLf#page=31) shows a 49.3-point excess truncation from switching the continuing model on eligible departed 2-bit prefixes, versus −0.3 points from changing prefixes under BF16. That localizes a generation failure. To explain learning, cross source with preserved versus clipped endings at matched problem, answer class and token exposure, then score truncation and accuracy separately across budgets. Include a full-precision generator degraded to similar accuracy. Keep the source effect even if a stopping intervention erases it, and narrow the explanation accordingly.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vNir](https://openreview.net/forum?id=J09wbKGDLf&noteId=3HNfDbXh0w) | 60 | mixed | Praises reciprocal continuation and asks what property of the generated text can be corrected. Some concerns address organization. |
| [nrpp](https://openreview.net/forum?id=J09wbKGDLf&noteId=w60crlJU6r) | 70 | substantive | Checks the stated test against its own elevated null rejection rates. This directly limits the inferential claim. |
| [7cDS](https://openreview.net/forum?id=J09wbKGDLf&noteId=CKfvb886SR) | 70 | substantive | Separates teaching a BF16 recipient from actual self-training at lower precision and proposes competing explanations. |

<!-- checked pages=1-44 reviews=all discussion=all -->
