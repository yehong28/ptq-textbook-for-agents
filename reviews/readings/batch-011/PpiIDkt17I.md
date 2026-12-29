# MonoVoc: Efficient Object-Centric Open-Vocabulary 3D Gaussian Mapping from Monocular Video
Coverage | Paper: archived extracted text pp. 1–65 of 65 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=PpiIDkt17I) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=PpiIDkt17I&noteId=ewOfibIsAG)

## Scope and object of quantization

This is a retrieval hit on **semantic color quantization** in a 3D map. It supplies no evidence on post-training network weight or activation precision. The transferable problem is how to validate a discrete assignment when the observations used to calibrate it are mixtures.

The input includes a monocular walkthrough **and** segmentation masks with consistent identities. [Sections 3.1–3.5](https://openreview.net/pdf?id=PpiIDkt17I#page=3) first spread the arbitrary RGB labels apart with a greedy palette construction. A modified HI-SLAM2 pipeline optimizes three semantic coefficients per Gaussian alongside reconstruction. Recovery then fixes geometry, opacity and depth order. For each Gaussian it accumulates background-subtracted semantic observations, weighted by that Gaussian’s alpha-compositing contribution, in capped windows around its projections. [Algorithms 1–2](https://openreview.net/pdf?id=PpiIDkt17I#page=20) initialize the nearest palette entry and freeze a confidence combining the margin, view votes and effective number of supporting frames. Sequential label updates trade color cost against disagreements on a neighborhood graph. An unsupported Gaussian stays unassigned. A supported one with zero confidence retains its initial label because its costs all tie.

[Section 3.6](https://openreview.net/pdf?id=PpiIDkt17I#page=6) selects up to ten complementary views and masks per object for a Gemini description, embedded with LLaMA 3 8B and shared across its Gaussians. This saves language storage whenever object count is much smaller than Gaussian count. [Appendix C](https://openreview.net/pdf?id=PpiIDkt17I#page=17) explicitly concedes that alternative compact identity codes could support the same sharing. Searching the palette still takes order NK comparisons.

## Which part of the argument is identified?

[Appendix M, Theorems 6–9](https://openreview.net/pdf?id=PpiIDkt17I#page=60) gives an immediate counterexample to exact color recovery. A single unoccluded contributor with constant weight a below one produces background-subtracted color a times its coefficient. The weighted average returns that attenuated color even with arbitrarily many views. Transparency normalization removes that term under the model but amplifies observation noise at low opacity and leaves mixing between labels. [Theorem 13](https://openreview.net/pdf?id=PpiIDkt17I#page=63) also distinguishes dividing by summed weights from dividing by squared weights in the diagonal approximation to the global inverse. Pairwise color separation cannot rule out one label falling near a mixture of two others.

[Appendix F](https://openreview.net/pdf?id=PpiIDkt17I#page=19) compares 608 configurations across four settings plus historical variants. [Table 8](https://openreview.net/pdf?id=PpiIDkt17I#page=29) gives best instance all-pixel error 5.498% with palette transformation versus 5.694% without, selecting settings separately. The semantic difference is only 0.065 percentage points. This one-scene sweep uses point rendering. [Eq. 51](https://openreview.net/pdf?id=PpiIDkt17I#page=27) excludes white rendered pixels from mismatch counts while retaining them in the all-pixel denominator. Simply withholding hard predictions could improve that number. [Table 1](https://openreview.net/pdf?id=PpiIDkt17I#page=8) instead reports Gaussian-rendered label fidelity under ground-truth mask supervision, including Replica mIoU 91.65.

## Reading the reviews

- [HUVp](https://openreview.net/forum?id=PpiIDkt17I&noteId=fu4DIOreUg) values the overlap analysis, assignment procedure and compact object-level map. They narrow novelty to recovery and grouping after prior object-based mapping, asking whether projection plus majority vote suffices, whether each confidence factor matters and what resources are actually needed. Geometry is fixed at recovery, after the semantic learning stage. [Section 4.2](https://openreview.net/pdf?id=PpiIDkt17I#page=7) gives 7,772 MiB average VRAM for the conservative recovery batch and 75,850 MiB for the fastest listed configuration. The roughly 14 MB stored map answers a different question.
- [G9J6](https://openreview.net/forum?id=PpiIDkt17I&noteId=Kyy77FiE3y) challenges the use of arbitrary colors when discrete IDs are already supplied, and asks for predicted masks, complete timing and downstream ablations holding geometry fixed. [Appendix L](https://openreview.net/pdf?id=PpiIDkt17I#page=54) proposes corruption tests but reports no measured sensitivity. The reported 13–13.5 minutes cannot establish runtime starting from raw video with automatic identity association.
- [jk2Q](https://openreview.net/forum?id=PpiIDkt17I&noteId=wi6Eu4VbVn) asks for matched comparison to LUDVIG’s weighted lifting, compact identity features and ConceptGraphs-style descriptions. Persistent wrong labels can receive high confidence. [Appendices H–I](https://openreview.net/pdf?id=PpiIDkt17I#page=33) and [Tables 14–18](https://openreview.net/pdf?id=PpiIDkt17I#page=46) describe 630 queries and 630 questions on 42 objects. Differences in masks, candidate representation and language models complicate attributing 84% Top-1 or 86% QA accuracy to the Gaussian assignment. [Table 21](https://openreview.net/pdf?id=PpiIDkt17I#page=54) also shows the human-rating advantage over ObjectGS depends on the paired test. ObjectGS leads the [removal metrics](https://openreview.net/pdf?id=PpiIDkt17I#page=9).

[The chair](https://openreview.net/forum?id=PpiIDkt17I&noteId=1krnQGfts4) and HUVp mention a rebuttal, but the archive contains no response text. The chair reports unchanged ratings and concerns over novelty, attribution and robustness.

**Transferable experiment.** Hold objects, geometry, captions and candidate count fixed. Switch a controlled fraction of identities either independently across frames or consistently for entire tracks. Compare confidence calibration, held-out label accuracy at equal coverage and retrieval. Consistent errors can look more trustworthy as the observation count grows.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [HUVp](https://openreview.net/forum?id=PpiIDkt17I&noteId=fu4DIOreUg) | 60 | substantive | Separates grouping and recovery from earlier object-level mapping. Little evidence of an independent test. |
| [G9J6](https://openreview.net/forum?id=PpiIDkt17I&noteId=Kyy77FiE3y) | 70 | substantive | Identifies supplied identity information as an alternative to learning arbitrary colors and asks for a predicted-mask comparison. |
| [jk2Q](https://openreview.net/forum?id=PpiIDkt17I&noteId=wi6Eu4VbVn) | 60 | substantive | Names specific competing lifting and compact feature choices. The suggested matched comparison remains unverified. |

<!-- checked pages=1-65 reviews=all discussion=all -->
