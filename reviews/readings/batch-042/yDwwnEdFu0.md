# MoTween — In-Betweening for Part-wise Text-to-Motion Generation

Coverage | Paper: pp. 1–23, all extracted text including references, through Appendix L and figures on pp. 22–23. An earlier rebuttal mentioned in discussion is absent | Reviews: 3/3 | Discussion: 2/2 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · yDwwnEdFu0](https://openreview.net/pdf?id=yDwwnEdFu0) · [Reject](https://openreview.net/forum?id=yDwwnEdFu0&noteId=izBB00aj5B)

## Which part of a sparse schedule does the work?

[Sections 3.1–3.2, pp. 3–6](https://openreview.net/pdf?id=yDwwnEdFu0#page=3) divide motion into six part-specific codebooks informed by three overlapping body groups. Predict transitions between seven direction or idle labels from text, generate anchors at these transitions, then interpolate and refine jointly. [Algorithm 1 and Appendix C, p. 15](https://openreview.net/pdf?id=yDwwnEdFu0#page=15) explain why the six slots have stable identities. They have fixed routing and separate supervision. This alone says little about whether changing one leaves the other five intact. The 25% parameter saving in [Figure 6, p. 8](https://openreview.net/pdf?id=yDwwnEdFu0#page=8) compares codebook entries times width. It excludes the nine separate encoders and does not establish savings in total model size or tokens per pose.

## How the argument separated

- [AxZj](https://openreview.net/forum?id=yDwwnEdFu0&noteId=R2NWX0XGe0) values the full autoregressive control, long-sequence reruns and oracle positions. The same reviewer reconstructs a potentially deterministic generation rule from Eq. 3 and argmax selection, asks for repeated samples per prompt and identifies unresolved conditioning on length, temporal downsampling and true versus predicted anchors during training. Overall diversity across random motion pairs in [§4.1, p. 7](https://openreview.net/pdf?id=yDwwnEdFu0#page=7) cannot answer the within-prompt question. [Tables 5–8, p. 16](https://openreview.net/pdf?id=yDwwnEdFu0#page=16) explicitly identify the test set and report 95.8% event accuracy and 82.8% transition F1 within five frames. Missing class frequencies, a trivial predictor and event density still matter. Moving to oracle transitions changes FID from 0.031 to 0.030. This is a small remaining improvement under that definition of transition.
- AxZj also asks whether each attention query sees more than one key. A softmax over a single group vector is identically one. Time-spanning keys could resolve this, but the axis matters. The reviewer asks for preservation error on unedited joints because attention exchanges information after slot assignment. [Appendix I, p. 19](https://openreview.net/pdf?id=yDwwnEdFu0#page=19) offers examples only. Benchmark intervals overlap for some MoGenTS comparisons, and published SALAD Top-1 is 0.581 against 0.537 here and 0.525 in the local SALAD reproduction.
- [HpJx](https://openreview.net/forum?id=yDwwnEdFu0&noteId=PiHquTFT22) asks where compound actions get their threshold category, requests MotionHiFlow and points out that skeletons can obscure contact. In the [follow-up](https://openreview.net/forum?id=yDwwnEdFu0&noteId=tbHzaEfUvT) the reviewer revisits surface rendering and presentation. The [authors](https://openreview.net/forum?id=yDwwnEdFu0&noteId=XVCjd0sB42) withdraw the general leadership claim, acknowledge MotionHiFlow's 0.563 Top-1 and report 0.240 versus 0.812 seconds and better contact metrics. These are response results. In [Table 14, p. 20](https://openreview.net/pdf?id=yDwwnEdFu0#page=20) two other comparators already run faster than MoTween.
- [ocNA](https://openreview.net/forum?id=yDwwnEdFu0&noteId=F1Hy7WRCDt) offers a concrete path to a higher score. Match parameters against flat attention or simple fusion. Hold the tokenizer, interpolation, compute and per-part anchor counts fixed while comparing event placement against uniform and random positions. [Tables 9–11, p. 17](https://openreview.net/pdf?id=yDwwnEdFu0#page=17) give useful reconstruction, coordination and full autoregression controls, but deleting attention changes capacity. [Table 2, p. 9](https://openreview.net/pdf?id=yDwwnEdFu0#page=9) replaces interpolation with masking, leaving anchor retention unclear. The SALAD reproduction gap also needs an explanation.

## Why the labels matter

[Table 4, p. 14](https://openreview.net/pdf?id=yDwwnEdFu0#page=14) changes threshold policy. Global thresholds give FID 0.072, worse than the submitted masking ablation's 0.042. Action-aware thresholds give 0.031. The [chair](https://openreview.net/forum?id=yDwwnEdFu0&noteId=YRh6EetjxF) says the rebuttal addressed diverse sampling and strengthened ablations, yet global thresholds still lost to a matched masked baseline. Only one author follow-up is archived. The earlier reply it cites, the matched baseline values and the sampling fix cannot be verified here. [Page 10](https://openreview.net/pdf?id=yDwwnEdFu0#page=10) discloses author LLM writing and formatting assistance, with translation inapplicable.

For PTQ, compare an adaptive placement rule to random and uniform placement at identical counts per layer. Then freeze every threshold across workloads. A reversal separates a useful tuned policy from a transferable selector and identifies the annotation or tuning budget to report.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer AxZj](https://openreview.net/forum?id=yDwwnEdFu0&noteId=R2NWX0XGe0) | 70 | substantive | Cross-checks thresholds against a different ablation, works through the attention axis and proposes a within-prompt test. Some questions such as the split already have answers. |
| [Reviewer HpJx](https://openreview.net/forum?id=yDwwnEdFu0&noteId=PiHquTFT22) | 60 | substantive | Pursues a specific omitted comparison and asks how compound actions are labeled. The follow-up narrows attention to rendering and figures. |
| [Reviewer ocNA](https://openreview.net/forum?id=yDwwnEdFu0&noteId=F1Hy7WRCDt) | 70 | substantive | Specifies equal-count scheduling and matched fusion controls while recognizing prior inpainting. The archive cannot show judgment on later ablations. |

<!-- checked pages=1-23 reviews=all discussion=all -->
