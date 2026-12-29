# Edge-Avatar — Pose-Controlled Real-Time Speech-to-Video on a Single Consumer GPU

Coverage | Paper: pp. 1–37, all extracted text including references, through Appendix F.7. Revision tables and videos are discussed from the replies only | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Kk6NB1uleZ](https://openreview.net/pdf?id=Kk6NB1uleZ) · [Reject](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=uQJUqip8Hw)

## What happens at an interruption

Edge-Avatar aims to animate a person at 25 fps on one RTX 5090 while allowing a gesture to start partway through speech. A 2B diffusion transformer shortens the conditioning history to two latent frames, then learns a three-step sampler through distribution matching on its own rollouts. Training changes where pose is available, adds noise to the carried history and earlier weights face loss by inverse area. [§§3–4, pp. 3–7](https://openreview.net/pdf?id=Kk6NB1uleZ#page=3) distinguish dense within-chunk attention from cross-chunk recurrence. [Tables 1–2](https://openreview.net/pdf?id=Kk6NB1uleZ#page=8) time denoising and decoding after warmup at 0.98 s per 1.28 s chunk. [Table 17](https://openreview.net/pdf?id=Kk6NB1uleZ#page=36) prices FP8, sparse attention and the decoder together at 0.005 identity and 0.10 sync confidence. It cannot assign either cost to FP8 alone.

## A reviewer gets a much better experiment

[5Etx](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=GqMjzBsong) identifies two ways [Table 15](https://openreview.net/pdf?id=Kk6NB1uleZ#page=35) could mislead. The same trained model receives pose earlier or later, and fewer abrupt changes could mean failure to move. [The first reply, R3–R5](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=dUasyhgNWG) retrains without partial spans. Compare each model's motion spike at the same frame under switched versus always-on conditioning. The increment falls from +0.86 to +0.06 on 25 clips. With continuous conditioning, hand accuracy is identical (0.912) and relative amplitude similar (1.00 vs 1.02). With late entry, completion rises from 83.3% to 96.9% on 30 clips. That directly supports the training change. Amplitude specifically after late entry remains worth measuring.

[The second reply, R1–R2 and R6](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=XL8VE0LfFL) distinguishes first-frame compute (942 ms per-chunk SD) from waiting for live speech (2.11 s total) and preserving block context (4.15 s with pre-roll). The faster encoding yields just 0.606 cosine to released features and its video quality is untested. Smooth pose entry costs roughly another second of reaction versus boundary entry. The authors report no dropped clips. The size-stratified base runs improve framing, but [Table 14](https://openreview.net/pdf?id=Kk6NB1uleZ#page=34) starts from an already adapted base and neither comparison carries both arms through final distillation.

## Which skeptical readings hold up

- [V4uN](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=3wRtvVdUwy) asks what a reader can transfer from an engineering recipe whose central comparisons are buried. [The authors](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=DHfkB4clia) reorganize and show that noise-trained memory served clean scores 0.6312 on two-minute identity, below clean training at 0.7447 and matched low-noise serving at 0.8286. [The follow-up](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=oD8FRLJ3NW) credits presentation fixes, disputes noisy-history priority and presses for training controls and temporal evidence. [The authors concede the precedent](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=xfmaFE8arF) and explain that copying its step-matched levels would apply at least 0.617 noise to memory trained only through 0.1. Removing background loss increases background drift from 1.04 to 1.75 while removing latent regression leaves it at 1.04. [The preference reply](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=xPrVGLSjHw) reports intervals and videos. In lip sync, 32 wins to 2 losses coexist with 66 ties. Account for repeated raters and clips before treating 100 judgments as independent.
- [LbBV](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=Xhs45HXe2m) correctly finds several individual metric losses and sparse examples. [The answer](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=wwrvfvxS6n) correctly points out that the universal lead on [p. 9](https://openreview.net/pdf?id=Kk6NB1uleZ#page=9) concerns sync confidence. [Tables 9–12](https://openreview.net/pdf?id=Kk6NB1uleZ#page=32) support that reading. One illustrated person gives weak visual evidence of breadth, yet cannot establish overfitting given [identity exclusions](https://openreview.net/pdf?id=Kk6NB1uleZ#page=22) and multi-clip evaluations.

After [chair prompting](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=QMLtCzg2D1) and [two](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=meNYokk39u) [revision notices](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=OTOsXJ9hg5), the [chair](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=9Ug0anNSNH) retains novelty, breadth and margin concerns without reconciling the pose control. Carry that experiment into PTQ. Test both calibration recipes with and without an abrupt change in input distribution. Check whether a smoother response still completes the newly requested task.

[Authors disclose](https://openreview.net/pdf?id=Kk6NB1uleZ#page=10) LLM use for writing, literature search and schematics. The [data pipeline](https://openreview.net/pdf?id=Kk6NB1uleZ#page=21) separately describes model-generated bilingual captions despite the statement excluding data generation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 5Etx](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=GqMjzBsong) | 70 | substantive | Finds inherited treatment in the face-loss ablation and independently identifies the alternative that poor motion tracking can appear smooth. No follow-up assessing the controls. |
| [Reviewer V4uN](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=3wRtvVdUwy) | 80 | substantive | Checks Live Avatar’s deliberate corruption against the first answer, credits revisions selectively and elicits loss ablations. Its preferred noise schedule would need retraining here. |
| [Reviewer LbBV](https://openreview.net/forum?id=Kk6NB1uleZ&noteId=Xhs45HXe2m) | 70 | mixed | Inspects the example repository and cross-checks several per-set rankings. Misreads the referent of the across-benchmark claim and overinterprets limited examples. |

<!-- checked pages=1-37 reviews=all discussion=all -->
