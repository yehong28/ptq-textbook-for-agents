# Vector Quantized Representations for Efficient Hierarchical Delineation of Behavioral Repertoires

Coverage | Paper: pp. 1–23, all extracted text including references, through Appendix A.5 and captions on pp. 18–23. Pose images and separate videos were not assessed | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · uiFuqvkpAt](https://openreview.net/pdf?id=uiFuqvkpAt) · [Reject](https://openreview.net/forum?id=uiFuqvkpAt&noteId=KXGKcZMumX)

## The promise behind the codes

A scientist wants to see which behavioral subtypes change across conditions without manually grouping hundreds of motion clusters. [Sections 3.1–3.3, pp. 4–5](https://openreview.net/pdf?id=uiFuqvkpAt#page=5) learn a discrete sequence from pose time series. Eight top codes are supposed to carry coarse classes and sixteen bottom codes the finer kinematics. The two operate on the same time grid of roughly 320 ms. [Section 5, p. 9](https://openreview.net/pdf?id=uiFuqvkpAt#page=9) acknowledges the fixed timescale. [Figure 2 and §4.1, pp. 6–7](https://openreview.net/pdf?id=uiFuqvkpAt#page=6) illustrate head-angle changes, common motifs and shifts in locomotion and rearing, with 63 ms per recording to assign codes versus four seconds for KPMS excluding preprocessing and initialization. These are relevant preliminary results.

## What the new comparisons answer

- [pCfH](https://openreview.net/forum?id=uiFuqvkpAt&noteId=Ab7Uurn3f7) wanted the intuition for Eq. 3, sensitivity to granularity and a quantitative KPMS comparison. [The reply](https://openreview.net/forum?id=uiFuqvkpAt&noteId=hLauIsAqNE) says a moving average replaces the explicit embedding update, commitment constrains the encoder and the number of codes is tuned empirically. [The shared reply](https://openreview.net/forum?id=uiFuqvkpAt&noteId=HIChMEPspK) adds usage entropy and subtype divergence. [Appendix A.4, pp. 16–17](https://openreview.net/pdf?id=uiFuqvkpAt#page=16) shows perplexity 57.87 versus 56.23 for flat VQ and at most 16.63 for KPMS. More even code usage does not establish more meaningful boundaries. For high versus low rearing, flat VQ actually separates subtypes more by JS divergence, 0.748 versus 0.610 for the default hierarchy. The hierarchy may still simplify grouping.
- [sPmp](https://openreview.net/forum?id=uiFuqvkpAt&noteId=doW6XxUasi) brought relevant work on robotics and latent motor primitives, questioned venue fit and thought entire trajectories were reduced to one code. [The authors](https://openreview.net/forum?id=uiFuqvkpAt&noteId=Pv35mfR5x1) defended the scientific application and added stronger synthesis controls. [Their clarification](https://openreview.net/forum?id=uiFuqvkpAt&noteId=VOXTRXphQa) disposes of the single-code objection. A sequence of short codes represents a long trajectory.
- [1QG3](https://openreview.net/forum?id=uiFuqvkpAt&noteId=JNnrqtaYo6) asked what disappears if quantization is removed. [The answer](https://openreview.net/forum?id=uiFuqvkpAt&noteId=6zpvmVYsX1) specifies zero initialization and moving averages, but both announces a hierarchical continuous comparison and describes its results as unshown. Tables 2–3 contain flat VQ and KPMS controls. [The continuation](https://openreview.net/forum?id=uiFuqvkpAt&noteId=sIVnCWOQWn) estimates an order-of-magnitude reduction in human effort without timing annotators.
- [wDjx](https://openreview.net/forum?id=uiFuqvkpAt&noteId=2Z0Xp6xQaz) requested stronger baselines, ablations and a clearer novelty claim. [The response](https://openreview.net/forum?id=uiFuqvkpAt&noteId=dzqgaLXPJT) moves related work earlier, emphasizes automatic type/subtype structure and adds generation comparisons. [Table 1, p. 8](https://openreview.net/pdf?id=uiFuqvkpAt#page=8) reports generation FID of 1.717 with downsampling 16 versus 2.839 for MotionDiffuse. The role of the hierarchy in a scientist's decision remains a separate question.

[The chair](https://openreview.net/forum?id=uiFuqvkpAt&noteId=5FeOHi5knY) acknowledged substantial improvements but judged the central utility claim unproved, leading to [rejection](https://openreview.net/forum?id=uiFuqvkpAt&noteId=KXGKcZMumX). Read that narrowly. The manuscript already contains the behavioral examples above. The chair's criticism of integration is stronger than a literal claim that behavioral analysis is absent. Check also the 12 rats on p. 5 versus six in [Appendix A.1, p. 14](https://openreview.net/pdf?id=uiFuqvkpAt#page=14), and distinguish the 144-pair mirror experiment in [Table 4, p. 17](https://openreview.net/pdf?id=uiFuqvkpAt#page=17) from the 128-pair default.

## Transfer

Decide who should save work before choosing the benchmark. Give blinded analysts an identical question on held-out subjects using each interface. Count minutes through consensus, interventions needed to label subtypes, agreement on the direction of the group effect and replication on a second recording. A speedup in code assignment, better synthesis and less expert time are three independently valuable outcomes. Only one directly tests the promised labor saving.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer pCfH](https://openreview.net/forum?id=uiFuqvkpAt&noteId=Ab7Uurn3f7) | 60 | substantive | Asks for the role of the objective terms and a concrete external comparison. Leaves the endpoint open. |
| [Reviewer sPmp](https://openreview.net/forum?id=uiFuqvkpAt&noteId=doW6XxUasi) | 70 | substantive | Brings named neighboring literature and identifies the imbalance of evidence. Misreads the temporal granularity. |
| [Reviewer 1QG3](https://openreview.net/forum?id=uiFuqvkpAt&noteId=JNnrqtaYo6) | 60 | substantive | Requests the direct continuous counterpart needed to isolate quantization. Does not specify how to measure interpretation time. |
| [Reviewer wDjx](https://openreview.net/forum?id=uiFuqvkpAt&noteId=2Z0Xp6xQaz) | 50 | mixed | Flags insufficient component attribution and positioning. Does not nominate a specific baseline or utility test. |

<!-- checked pages=1-23 reviews=all discussion=all -->
