# UniAudio — An Audio Foundation Model Toward Universal Audio Generation

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=nhgTmx1TZJ#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=nhgTmx1TZJ) · [Chair](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=dHU7PuIzke) · [Reject](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=tynCFz2XoK)

The archived revised PDF ends with references. Appendices A–F mentioned in the text were unavailable in this extraction and a search for the corresponding OpenReview attachment. I checked the [revision summary](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=4b7cUEpls7) and individual replies, without access to the separate response PDF or demos.

## A reviewer proposes a different use of the same resources

UniAudio asks whether one network can handle speech, sound, singing and music. It predicts sequences of residual vector quantizer codes. A global Transformer handles frames and a local one handles the codes inside a frame. Seven tasks share initial training, then four more are introduced through fine-tuning (§2, Tables 1–3, pp. 3–7). This is a case about quantizing audio representations. The reviews test a broader inference about learning from several domains.

[dsre](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=FemtiwPq0R) asks a sharper question than whether the unified network beats a small specialist. Would speech still help music if abundant **unlabeled music** were available? The authors' [unlabeled-data experiment](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=MKEQyYGhYl) and [domain comparison](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=KVa1HlHHww) supply several plausible alternatives to the same starting point.

| Training alongside labeled music | Audio distance, lower better | Overall listener score | Relevance |
| --- | ---: | ---: | ---: |
| Nothing | 5.24 | 64.4 | 66.2 |
| Speech synthesis | 4.66 | 64.9 | 67.6 |
| Sound | 4.35 | 65.8 | 66.5 |
| Unlabeled music prediction | 3.95 | 65.4 | 68.8 |
| Sound and speech tasks | 3.65 | 67.9 | 70.0 |

The music-only auxiliary task beats speech synthesis on all three point estimates. Reported uncertainty intervals for listener scores overlap, and KL divergence worsens versus the starting point for every addition. The decisive cell remains absent. Add speech to the system already trained with unlabeled music and hold compute fixed. The effect could persist, disappear or reverse. That question survives the [chair's rejection](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=dHU7PuIzke) for unproven benefits of this task mix.

## Long token sequences and long musical structure

The [reply on context](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=TRmQu3nOyB) points out that a speaker prompt can matter throughout an utterance. But the authors also acknowledge truncating training targets to 20 seconds. Table 4 compares three codes per frame on speech. Global plus local attention reduces memory from 36.7 to 19.4 GB and training time from 1.63 to 0.73 seconds per iteration versus flattening, with similar listener scores. This establishes a practical reduction in token processing cost. Long-range coherence requires a separate test.

[EAVx](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=R8nZGZXl50) reports skipped words and challenges the data, architecture and codec controls. The [authors](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=caGfVjQG07) acknowledge errors and differing labeled music budgets, then [describe](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=AkzoyE2oZs) added comparisons and a proposed codec option. [kfiC](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=ih66iSoj8e) questions novelty and calls absent prior experiments a misleading basis for claiming missing capability. The authors [defend the formulation](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=gFSyJUTXNA) and [remove the original table](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=lewDaY8DlD). Revised Table 1 now specifies sequence formats. [gngw](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=Ff1TtcnAsI) strongly favors breadth but asks why the four tasks were held out, about expert raters and whether fixed inputs constrain transfer. The [answer](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=OWfsK7hPlN) clarifies that these small tasks reuse known modalities. Adding new modalities remains untested, and §7 says checkpoints will be withheld.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [dsre](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=FemtiwPq0R) | 70 | substantive | Separates missing labels from scarce audio and suggests an in-domain alternative. Full compute-matched transfer remains untested. |
| [EAVx](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=R8nZGZXl50) | 70 | substantive | Reports an observed speech failure and names an alternative codec. Neither observation measures population error. |
| [kfiC](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=ih66iSoj8e) | 60 | mixed | Identifies a real inference error in a comparison table. The blanket dismissal of ablations requires attention to manuscript version. |
| [gngw](https://openreview.net/forum?id=nhgTmx1TZJ&noteId=Ff1TtcnAsI) | 60 | mixed | Asks how the split and fixed representation restrict reuse. Infers cross-domain gains too readily and assumes easy access to a model for fine-tuning. |

<!-- checked pages=1-15 reviews=all discussion=all -->
