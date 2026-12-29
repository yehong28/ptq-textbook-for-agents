# TopAct — Topology-Aware Action Tokens for Autoregressive Robot Policies

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=mXgwCt8t7X#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=mXgwCt8t7X) · [Chair](https://openreview.net/forum?id=mXgwCt8t7X&noteId=MP3T24Ucev) · [Reject](https://openreview.net/forum?id=mXgwCt8t7X&noteId=ziCrj2qZVr)

## A procedural rejection with one scientific report

[9ByB](https://openreview.net/forum?id=mXgwCt8t7X&noteId=6PhbfSNq3P) locates the conclusion on page 10 and explicitly declines technical assessment pending a ruling. Its earlier query to the chair is outside this archive. [f3x3](https://openreview.net/forum?id=mXgwCt8t7X&noteId=cdzjcDfp3b) repeats the length objection across the substantive fields. The [chair](https://openreview.net/forum?id=mXgwCt8t7X&noteId=MP3T24Ucev) applies a nine-page main-body limit and reports no rebuttal. Section 5 continues and Section 6 appears on page 10, before the AI and reproducibility statements. This is a useful case for counting how many independent technical judgments a rejection contains. Here the count is one.

[VVZB](https://openreview.net/forum?id=mXgwCt8t7X&noteId=6jDoyMgtFm) likes comparing reconstruction, generation and task success. The objections concern a single training seed, a small OpenVLA improvement, the lack of matched comparisons with OAT, FAST and VQVLA, and the need for success curves on independent states. The distinction between the last two requests matters. Adding competitors can establish relative performance while leaving the evidence for faster policy learning unchanged.

## What the internal comparison can teach

TopAct uses four ordered scalar-quantized registers with 1,125 possible symbols each to encode 16 actions. Every prefix decodes a complete trajectory. Symmetric KL aligns soft neighborhoods in normalized action space with those in register coordinates, both before and after rounding, at every prefix. The two arms share initialization, data order and a fixed final codec checkpoint. Only one includes the neighborhood loss (pp. 3–7, 13).

Stronger final geometry survives rounding. Table 1 raises post-rounding Spearman correlation from 0.6569 to 0.9245. The actual drop through rounding is larger in TopAct, 0.0198 versus 0.0095. Reconstruction worsens across all 18 data sources (pp. 7–8, 15–16). Both codecs use every symbol but the effective first-register vocabulary falls from 484.4 to 354.6. Compare the improvement over a predictor using only previous symbols, then measure the extra information obtained from observations. A more concentrated target distribution can itself increase prediction accuracy.

## The comparison worth repeating

With OpenVLA, feeding reference symbols to the decoder gives worse MSE for TopAct, 0.003702 versus 0.002355. Feeding policy predictions reverses the ordering, 0.042330 versus 0.046713 (Table 4, p. 9). The compact policy on Object also cautions against equating token accuracy with behavior. Accuracy rises from 13.95% to 26.33% while success slips from 29.8% to 29.0% (Table 2, p. 8).

OpenVLA checkpoint selection repeatedly uses 50 states also included in the 500 official episodes. Selected steps 2,700 and 8,400 need independent evaluation to support a time-to-success claim. The 111 versus 97 discordant successes yield a paired interval of −2.8 to +8.4 points (pp. 13–15). This establishes neither superiority nor equivalence across training seeds. Keep the codec and policy errors separate when repeating the test.

Page 10 discloses author AI use for manuscript editing, figure and table scripts, and auditing numbers against saved artifacts. The separate scripts and run records were outside the PDF reading.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [f3x3](https://openreview.net/forum?id=mXgwCt8t7X&noteId=cdzjcDfp3b) | 50 | superficial | Only the procedural objection is given. Repeated form fields offer no basis for a claim about provenance. |
| [VVZB](https://openreview.net/forum?id=mXgwCt8t7X&noteId=6jDoyMgtFm) | 60 | substantive | Connects the single-seed OpenVLA result to the need for an independent checkpoint trajectory. Does not analyze the target entropy shift. |
| [9ByB](https://openreview.net/forum?id=mXgwCt8t7X&noteId=6PhbfSNq3P) | 60 | superficial | Checks the exact section and page, describes an escalation and expressly withholds scientific assessment. The earlier comment is unavailable. |

<!-- checked pages=1-16 reviews=all discussion=all -->
