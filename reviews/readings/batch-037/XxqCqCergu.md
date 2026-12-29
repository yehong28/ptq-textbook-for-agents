# Semantic ID Learning for Safe Medication Recommendation

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 0 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=XxqCqCergu#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=XxqCqCergu) · [Chair](https://openreview.net/forum?id=XxqCqCergu&noteId=dKp3Og3uSQ) · [Reject](https://openreview.net/forum?id=XxqCqCergu&noteId=iIg3kK2K95)

## A codebook needs a measurable job

SID-MedRec encodes concept descriptions with BioBERT, compresses 768 coordinates to 32, and applies three rounds of residual quantization. The default has 32 entries per round. Separate learned embedding tables feed the resulting indices into attention over each visit and recurrent models across visits. Current medications are masked for prediction (pp. 3–5, Equations 1–11). A sigmoid gate mixes prediction losses with a penalty for co-predicting listed interacting pairs (p. 6). The target is agreement with recorded prescriptions alongside this interaction proxy.

Against DAI-Net, Jaccard rises by 0.0135 on MIMIC-III and 0.0173 on MIMIC-IV (Table 2, p. 7). Against the authors’ own learned-embedding variant, the increases fall to 0.0019 and 0.0002. On MIMIC-IV, dropping semantic IDs actually raises precision-recall area from 0.7649 to 0.7735 and reduces the reported interaction rate from 0.0718 to 0.0691 (Table 3, p. 8).

## Which changes deserve credit?

[8aa3](https://openreview.net/forum?id=XxqCqCergu&noteId=qJqZs786PJ) asks whether the ablation retains biomedical pretraining, whether complete code tuples collide, and what compression or rare-concept benefit can be demonstrated. Under Equation 7, two concepts in one modality with identical tuples receive identical input vectors. The 96 code vectors and high first-level cluster agreement on p. 9 reveal little about those collisions. The reviewer asks how this differs from SCQMed and why several discussed baselines were omitted. [After receiving no reply](https://openreview.net/forum?id=XxqCqCergu&noteId=iPm0stLdIu), the reviewer maintains the score, emphasizing the missing accuracy comparison at matched interaction rates. SafeDrug reports 0.0655 versus 0.0803 on MIMIC-III and 0.0604 versus 0.0718 on MIMIC-IV.

[rWyz](https://openreview.net/forum?id=XxqCqCergu&noteId=ttEImKda89) catches a positioning problem. Page 2 already credits SafeDrug with an interaction loss. There is no direct comparison against filtering, and a soft penalty cannot enforce the introduction’s hard constraint. The reviewer raises possible selection on test data. The record does not establish that it occurred.

[erPk](https://openreview.net/forum?id=XxqCqCergu&noteId=PycTrA7Hl0) observes that even the weakest variant retains a Jaccard lead over the listed external baselines. The reviewer asks about patient filtering, transfer beyond the shared data source and mixed categories. A sharper check concerns Equation 14. For finite logits, each sigmoid probability lies strictly between zero and one. The hinge argument one minus a positive-class probability plus a negative-class probability is always positive, so the clipping branch is idle. Report whether the implementation really uses this linear difference.

## A useful comparison

Keep the temporal model, representation width and pretrained inputs fixed. Compare continuous, random-tuple and learned codes for rare-concept accuracy and collisions, then compare accuracy at overlapping interaction rates. The [chair](https://openreview.net/forum?id=XxqCqCergu&noteId=dKp3Og3uSQ) records unanimous concerns and absent rebuttal before [rejection](https://openreview.net/forum?id=XxqCqCergu&noteId=iIg3kK2K95). Reviewer 8aa3 flags a missing AI disclosure. None appears in the archived text, which leaves actual use unknown.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [8aa3](https://openreview.net/forum?id=XxqCqCergu&noteId=qJqZs786PJ) | 70 | substantive | Identifies complete-tuple collisions and the nonzero interaction penalty at zero observed rate. The follow-up prioritizes two concerns without new experiments. |
| [rWyz](https://openreview.net/forum?id=XxqCqCergu&noteId=ttEImKda89) | 60 | mixed | Uses the paper’s own SafeDrug description to challenge the filtering comparison. The suggestion of test-set selection lacks direct evidence. |
| [erPk](https://openreview.net/forum?id=XxqCqCergu&noteId=PycTrA7Hl0) | 70 | substantive | Checks the hinge domain mathematically and notices the weakest variant still wins on Jaccard. No implementation response confirms the intended loss. |

<!-- checked pages=1-11 reviews=all discussion=all -->
