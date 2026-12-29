# Coverage-Aware Reasoning with Medical Tokens for Diagnosis Prediction

Coverage | Paper: pp. 1–26, all extracted text including references, through Appendix E.6 | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · cDX4HofspM](https://openreview.net/pdf?id=cDX4HofspM) · [Reject](https://openreview.net/forum?id=cDX4HofspM&noteId=c7EtU3utnY)

## What a set reward buys

CARing predicts an unordered set of codes for a future visit. [§§3.1–3.4](https://openreview.net/pdf?id=cDX4HofspM#page=3) compress names and ontology paths into triples of tokens, teach a language model six translation and prediction tasks and supply narratives generated with a teacher. [Eqs. 1–5](https://openreview.net/pdf?id=cDX4HofspM#page=5) assign each correct sampled answer the reciprocal of its frequency in the group. Three copies of one hit earn one unit in total. Two different hits earn two. [Appendix D](https://openreview.net/pdf?id=cDX4HofspM#page=23) correctly limits the result to raw rewards. Within-group normalization gives zero advantages both when every output repeats the same correct answer and when each is a distinct correct answer. The second loss therefore matters. It retains each reasoning prefix, rotates in positive labels and supervises only the answer tokens.

[Table 1](https://openreview.net/pdf?id=cDX4HofspM#page=7) shows strong recall across the two datasets. DeepSeek has the best weighted F1 overall. CARing leads among models trained on the records. The most useful comparison is inside [Figures 3–4](https://openreview.net/pdf?id=cDX4HofspM#page=8) on MIMIC-III. Starting from S4 and using the thinking protocol, recall at 30 is 39.47. Ordinary exact-match reward takes it down to 34.67. Coverage alone takes it up to 40.27. Adding positive supervision gives 46.04. The 5.60-point improvement over exact match includes avoiding a 4.80-point regression. The incremental improvement over the starting point is 0.80 before adding supervision. [Figure 5](https://openreview.net/pdf?id=cDX4HofspM#page=9) shows the corresponding drop in distinct correct sampled labels under ordinary reward, from 2.86 at step 30 to 1.52 at step 100 versus 2.89 for coverage at step 100.

## Which questions the design can answer

[Y2X1](https://openreview.net/forum?id=cDX4HofspM&noteId=1xMRgxsOjG) traces much of the pipeline to recommendation, medical tokenizers and prior frequency-based rewards. They ask for MERA or EHR-R1, an identical raw-code pipeline, costs and low-data or rare-label splits. The teacher-driven activation step alone increases direct weighted F1 from 20.64 to 25.09. This is a plausible alternative source of the advantage. Comparing that delta to another checkpoint under a different decoder cannot allocate credit. A separate interpretability concern survives. [Prompt P2](https://openreview.net/pdf?id=cDX4HofspM#page=22) privately supplies the target at training time and [Eq. 4](https://openreview.net/pdf?id=cDX4HofspM#page=6) subsequently permits the answer to change while retaining the rationale. Neither fact demonstrates test leakage. Both weaken any inference from accuracy to faithful explanations.

[8aPj](https://openreview.net/forum?id=cDX4HofspM&noteId=h6xX9yQgcK) proposes GAPO and SetPO at equal budget, plain and atomic encodings, multiple seeds, models and cohorts, and two important missing cells. Run positive supervision alone and alongside ordinary reward. The published sequence cannot establish whether coverage still matters once all positives are supervised. Likewise compare direct and thinking inference on the same checkpoint. At **S4**, direct recall is 43.85, already above thinking at 39.47. The S7 direct result is missing.

[QuXw](https://openreview.net/forum?id=cDX4HofspM&noteId=OZrk0Ax3GZ) credits the repetition curves while questioning whether valid-output enforcement explains part of the advantage. [Appendix E.2](https://openreview.net/pdf?id=cDX4HofspM#page=24) filters a free-text list after generation, while [E.5](https://openreview.net/pdf?id=cDX4HofspM#page=25) restricts every output prefix. Measure valid unique list lengths at equal budget. Compare random triples, text-only T4, raw codes, simple history reuse and frequency ranking. The review also raises visit spacing, transfer, missing chain count, beam width and fusion constant, training hours and how the teacher and baseline processed records. The hosting and data-handling question remains unanswered. The note provides no finding of misuse.

## What transfers to PTQ

The [chair](https://openreview.net/forum?id=cDX4HofspM&noteId=lcgFGbmF3x) accepts the improvement over ordinary reward while leaving both representation and novelty unresolved. No response is archived. [Table 3](https://openreview.net/pdf?id=cDX4HofspM#page=15) shows cleaner semantic groups, but [Table 2](https://openreview.net/pdf?id=cDX4HofspM#page=8) compares two learned encodings. To isolate learned structure, randomly reassign the existing triples to labels while preserving the catalog, length and decoder. If gains survive scrambling, investigate the constrained output space before assigning them to what the quantizer learned.

[Authors](https://openreview.net/pdf?id=cDX4HofspM#page=10) disclose AI polishing and code assistance. Teacher-generated supervision is separately part of the method.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Y2X1](https://openreview.net/forum?id=cDX4HofspM&noteId=1xMRgxsOjG) | 70 | substantive | Connects a specific prior pipeline to several stages and identifies a rationale–answer mismatch in the second loss. Stage comparisons span different decoding conditions. |
| [Reviewer 8aPj](https://openreview.net/forum?id=cDX4HofspM&noteId=h6xX9yQgcK) | 60 | substantive | Names two missing factorial cells and a same-checkpoint test. Generalization and significance concerns remain unquantified. |
| [Reviewer QuXw](https://openreview.net/forum?id=cDX4HofspM&noteId=OZrk0Ax3GZ) | 70 | substantive | Pairs a random triple control with an audit of unequal decoding and asks about processing records. Hosting is unresolved and no breach is established. |

<!-- checked pages=1-26 reviews=all discussion=all -->
