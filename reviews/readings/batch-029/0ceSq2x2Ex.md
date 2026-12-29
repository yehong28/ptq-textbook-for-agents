# LEXIS — Latent Proximal Interaction Signatures for 3D HOI from an Image

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 0 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0ceSq2x2Ex#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0ceSq2x2Ex) · [Chair](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=776CBqshvK) · [Reject](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=fiwnV0d7kN)

## Can a code describe what its encoder never sees?

The motivation is unusually clear in Fig. 2 (p. 2). During a bench press the hands stay on the same grips, while the distances from the weights to the torso change. LEXIS-Net learns quantized tokens from articulation and canonical object features, supervised by pose and by nearest-surface distance and direction fields. A flow model estimates the tokens and spatial placement jointly from an image given a supplied object shape. During sampling, gradients encourage agreement with both the field implied by the current geometry and the object mask (pp. 4–6).

Table 1 (p. 7) provides direct evidence for keeping richer fields. In the generative setting on Open3DHOI, object Chamfer distance falls from 49.11 to 32.01 cm relative to thresholding the fields. Refinement with text reaches 20.06 cm against 30.11 for InteractVLM++ under common initialization (Table 2, pp. 8, 18–19). The original InteractVLM row uses a different initialization. The 0.7 seconds on p. 21 covers refinement after about ten seconds of initialization.

## What the reviews isolate

[MeCi](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=mg1EKXawEC) holds the two inputs of Eq. 1 fixed and moves the object. Two targets change under an identical encoder input. Unless an unreported coordinate transform transmits placement, the tokens can predict a typical interaction, with the separate pose stream resolving the instance. Figure S.2 (p. 20) explicitly interpolates placement separately. The reviewer also identifies inconsistent apparent text effects in Tables 3 and S.1, questions whether unequal human and object scaling precedes contact evaluation (p. 18), and asks for a matched continuous autoencoder on the downstream task. Table 4 only evaluates decoded fields.

[svxg](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=9GH2g6nSrY) observes that fields alone reach 8.20 cm and 77.5% stability on BEHAVE, slightly behind HOI-TG on both metrics. The reviewer asks for an in-the-wild decomposition, distinguishes the contribution from ARCTIC, questions indirect exposure to BEHAVE through ProciGen and requests sensitivity to the 5 cm proximity rule in the static equilibrium proxy (p. 19). Dataset ancestry alone would not establish test leakage. The [follow-up](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=mfj5p43seY) reports a rating adjustment.

[77Bi](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=3eYhJN081J) asks when sampling bounds or rounds its intermediate states before the frozen decoder. Like MeCi, this reviewer requests the missing distance-plus-mask control. Table 5 (p. 9) shows 76.3% to 77.5% stability when direction enters without a mask. The much larger 71.2% to 88.5% comparison adds every guidance term. The [follow-up](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=HGNkn8TWG0) maintains the rating. Both follow-ups and the chair refer to responses absent from the archive. Their experiments cannot be checked here. The supplementary video on p. 21 is also outside the text extraction.

## Which parts of a dense representation matter?

The [chair](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=776CBqshvK) considers the rebuttal sufficient on the original concerns but recommends [rejection](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=fiwnV0d7kN) over PICO, a localized dense correspondence comparator. Thresholding changes both the area covered and the information retained per point. Vary the radius of the supervised and guided region while keeping the full vector signal inside it. A plateau near contact would favor localized guidance even if binary contact loses. This is a distinct question from the usefulness of direction within that region.

The authors disclose AI assistance with training code and figure scripts (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [MeCi](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=mg1EKXawEC) | 70 | substantive | Constructs a fixed-input counterexample and checks the reported text effect across tables. The unarchived rebuttal may clarify coordinate conventions. |
| [svxg](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=9GH2g6nSrY) | 60 | substantive | Compares the field-only ablation with a competing model and probes the stability threshold. The follow-up does not identify which tests changed the assessment. |
| [77Bi](https://openreview.net/forum?id=0ceSq2x2Ex&noteId=3eYhJN081J) | 60 | substantive | Identifies a missing conditional comparison and the ambiguity in rounding intermediate states. The follow-up gives no reasoning about the added experiments. |

<!-- checked pages=1-23 reviews=all discussion=all -->
