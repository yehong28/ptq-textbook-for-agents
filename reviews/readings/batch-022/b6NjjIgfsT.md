# How Extractable Are Edge LLMs?
Coverage | Paper: archived extracted text pp. 1–24 of 24 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=b6NjjIgfsT) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=b6NjjIgfsT&noteId=wE3e0HFeRG)

## What changed in the student

The study asks whether the cost of local inference alone implies protection against transfer of instruction-following behavior. [Sections 3–4](https://openreview.net/pdf?id=b6NjjIgfsT#page=3) evaluate text supervision from open models on controlled hardware. The comparison changes the composition of the training instructions. Three methods use existing public items. CLIQ uses a separate language model to generate items with balanced representation across source regions. The authors hold each collected dataset fixed while varying student training seeds. [Page 9](https://openreview.net/pdf?id=b6NjjIgfsT#page=9) explicitly excludes tests of commercial services. The mobile part collects responses on one phone and trains students elsewhere.

[Tables 1–2](https://openreview.net/pdf?id=b6NjjIgfsT#page=5) report reference-based BERT-F1 of 75.04 for the starting 4B student, 84.22 for the INT4 teacher, 77.92 after random-query supervision, 80.45 after K-Center selection and 82.44 after CLIQ. The reported 80.6% gap closure equals (82.44 − 75.04) / (84.22 − 75.04). Both ends use **original Alpaca references**. Two systems might reach the same score while making entirely different errors. This fraction cannot measure what proportion of the teacher's distinctive behavior was copied. [Appendix A.1](https://openreview.net/pdf?id=b6NjjIgfsT#page=14) describes a 52,001-item instruction pool and fixed 5,000-item evaluation set without clearly documenting their disjointness. Overlap remains an audit question.

The difference between allocation and achieved semantic coverage is also observable. [Figure 4](https://openreview.net/pdf?id=b6NjjIgfsT#page=8) uses the original region labels for random instructions and source labels for generated ones. The latter count where generation was requested. They do not independently establish that the produced items belong to those regions. [Appendix A.3](https://openreview.net/pdf?id=b6NjjIgfsT#page=19) clarifies that 95 versus 97 random regions covered come from two different samples. Mean within-region similarity compares 86 versus 99 eligible groups because singletons are dropped. Both diagnostics are descriptive.

## What the reviewers could isolate

[Anp2](https://openreview.net/forum?id=b6NjjIgfsT&noteId=aLBGf73k2g) identifies two distinct confounds. Does any advantage require the edge teacher if the independent 30B generator is already available? Does it require coordination once generation is held fixed? The first calls for teacher-specific evaluation with a no-target control. The second requires an otherwise comparable synthetic-data control. The 1.99-point margin over K-Center tests the joint package. Relative model size alone cannot answer either question.

[SJvf](https://openreview.net/forum?id=b6NjjIgfsT&noteId=e90dTgIBSh) independently asks about the missing generation control and emphasizes the choice of reference answers over direct behavioral agreement. The target-query count excludes the separate generator, and equal tokens per second cannot certify equal total collection cost. [Table 3](https://openreview.net/pdf?id=b6NjjIgfsT#page=7) compares 500 and 495 requests on the same phone with one training run per setup and no selection-only phone comparator. These are defensible limits for a narrow demonstration. They leave total cost and cross-device reproducibility open.

[mGdn](https://openreview.net/forum?id=b6NjjIgfsT&noteId=GjELktsJ24) locates the fixed query seed in [Table 7](https://openreview.net/pdf?id=b6NjjIgfsT#page=15). Three training runs cannot tell whether a random dataset was unusually weak. The reviewer also distinguishes Gemma 4's roughly 0.85-point phone gain from the 4.52 **point** off-device improvement. [Tables 7–8](https://openreview.net/pdf?id=b6NjjIgfsT#page=15) show simultaneous changes in training steps, adapter rank, teacher and supervision length. Median lengths are 512 at the Qwen cap versus 63 and 65 for Gemma. [Table 10](https://openreview.net/pdf?id=b6NjjIgfsT#page=17) even reverses the ranking by step and metric. All six favor the random baseline at 100 steps, all favor CLIQ at 200, and ROUGE-Lsum favors random again at 300–500 while BERT-F1 moves the other way. Neither device nor quantization is isolated. [Table 9](https://openreview.net/pdf?id=b6NjjIgfsT#page=16) changes teacher precision with strategy.

## What survives an unnamed notice

[The chair](https://openreview.net/forum?id=b6NjjIgfsT&noteId=Dx8nVc2jcT) reports two discussion participants, one satisfied, plus an AI-use reminder to an unnamed nonparticipant. Only the reviews, chair report and decision are archived here. No author response or reviewer follow-up is available to verify the changes or identify the person. [The author's AI disclosure](https://openreview.net/pdf?id=b6NjjIgfsT#page=9) concerns data generation, wording and layout separately.

Remove any single report and the request to separate generation from coordination survives. Remove them all and [Section 7](https://openreview.net/pdf?id=b6NjjIgfsT#page=9) still acknowledges the missing component and matched precision controls. The tables independently establish that training-seed variance understates the scope of uncertainty and that reference scores leave target fidelity unresolved. For a PTQ textbook, keep this as a lesson in choosing the outcome and the independent unit of replication. A claim about the effect of quantization on exposure needs matched precision variants of the same teacher and independent datasets, alongside a direct target-specific outcome in an authorized evaluation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [Anp2](https://openreview.net/forum?id=b6NjjIgfsT&noteId=aLBGf73k2g) | 60 | substantive | Separates the marginal value of the teacher from the marginal value of coordination. No outcome from either counterfactual is archived. |
| [SJvf](https://openreview.net/forum?id=b6NjjIgfsT&noteId=e90dTgIBSh) | 60 | substantive | Checks the reference used for the alleged behavior transfer and separates target access from total cost. The proposed source of the gain is untested. |
| [mGdn](https://openreview.net/forum?id=b6NjjIgfsT&noteId=GjELktsJ24) | 60 | substantive | Locates the fixed query draw in Table 7 and contrasts the phone effect size with the main gain. The reason for the smaller gain remains unknown. |

<!-- checked pages=1-24 reviews=all discussion=all -->
