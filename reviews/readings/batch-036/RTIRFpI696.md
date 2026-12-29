# OpenWan-Light: High-Quality Data Enhancing and Accelerating Video Generation
Coverage | Paper: archived extracted text pp. 1–14 of 14 through references. Cited appendices absent from archived PDF. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=RTIRFpI696) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=RTIRFpI696&noteId=XF6Uj8d12y)

## Which part of acceleration needs the data?

This is adjacent evidence for compression research. [The abstract and overview, pp. 1–2](https://openreview.net/pdf?id=RTIRFpI696#page=1) explicitly exclude quantization and sparse attention. The proposal is to select real clips with complex subject motion and accurate captions, then preserve those actions under a drastic reduction in resolution and sampling steps.

[Table 1 and §3, pp. 3–5](https://openreview.net/pdf?id=RTIRFpI696#page=4) trace 1,186,172 videos through formatting and quality checks to 4,549,824 candidates and 450,613 selected clips. A vision-language model reviews timestamped frames for quality, motion and cuts, captions accepted clips and checks spatial or directional claims. The final distribution changes dramatically by source. Pexels supplies 967,544 of the candidates and 382,062 of the selected clips, roughly 21% and 85%. [Figure 2, p. 5](https://openreview.net/pdf?id=RTIRFpI696#page=5) shows a much smaller movement in median per-clip mean RAFT flow from 3.28 to 3.36. The authors themselves explain why apparent displacement can come from camera motion. Neither aggregate identifies improved subject movement.

[Sections 4.2–4.3, pp. 6–7](https://openreview.net/pdf?id=RTIRFpI696#page=6) fine-tune the high-noise expert at low resolution, then combine distribution matching and consistency training. The low-noise expert sees boundary states from the frozen high-noise student. The refiner uses the broader candidate set. A clean clip is downsampled, noised near the last denoising boundary and passed through one step of the deployed student to produce a paired degradation. The learned refiner is distilled and adversarially trained. These two uses of student outputs are the most transferable parts of the design.

[Table 2, p. 8](https://openreview.net/pdf?id=RTIRFpI696#page=8) reports five evaluations and 4.9 seconds on a single H100 for five seconds of 480p video versus 372.5 seconds for the teacher. VBench totals are 84.20 against 83.96 for the teacher and 84.09 for LightX2V, which wins on semantics. The complete systems differ in many ways. The salsa and BMX examples compare adaptation to an unadapted teacher. The reported local detail comparison in Figure 5 holds the input and backbone fixed and is a closer control for refiner training.

## Three ways to isolate the claim

- [c1rk](https://openreview.net/forum?id=RTIRFpI696&noteId=RsdjFBLqvB) asks for equal numbers of clips and training budgets, direct fine-tuning before distillation, and clarification of baseline retraining. The reviewer reports Dynamic Degree of 71.94 versus teacher 77.22, LightX2V 75.56 and TurboDiffusion 88.06. Treat those as reviewer-reported numbers. The cited Appendix G is absent here. Segmenting subjects and measuring locomotion across successive stages would distinguish camera motion from actual action and locate any loss.
- [Cc1C](https://openreview.net/forum?id=RTIRFpI696&noteId=L4bI8FcbBN) proposes a random same-pool subset, OpenVid or Pexels before semantic filtering, plus blinded preference and model–human screening agreement. The claimed preference lead has no study in the archived text. Figure 1 includes T5 in the 4.9 seconds while Figure 3 already allocates 1.0 + 2.7 + 1.2. Ask where text encoding, memory movement and guidance fit. The ethics flag raises redistribution rights, faces, speech and access terms. [Page 10](https://openreview.net/pdf?id=RTIRFpI696#page=10) promises academic access review and states provenance is retained. That leaves source-level authorization unresolved. It also discloses author AI use including translation, data preparation, analysis, code and drafting.
- [WxJQ](https://openreview.net/forum?id=RTIRFpI696&noteId=iEooMCG9r6) identifies FlashVideo and Imagen Video as precedents, asks what generator-specific degradation adds, and calls for identical low-resolution inputs across refiners alongside a quality-matched data control. This separates the utility of motion curation from the originality of the cascade.

There is no archived reply. The [chair](https://openreview.net/forum?id=RTIRFpI696&noteId=cnrJY7imBY) credits speed and the refiner intuition while rejecting the attribution to motion selection. The PDF ends with references, leaving cited Appendices A–G and separate implementation material unavailable here.

## Transfer to PTQ

Hold source, visual quality, semantic class, token budget and caption pipeline fixed before varying motion selection. Independently vary whether a downstream corrector sees full-precision or actual compressed predecessor outputs. Evaluate controlled subject motion before and after each stage, including static scenes. The analogous PTQ experiment crosses calibration-set selection with the source of intermediate activations. If gains survive only under student-generated inputs, the useful intervention was matching the errors seen at deployment.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [c1rk](https://openreview.net/forum?id=RTIRFpI696&noteId=RsdjFBLqvB) | 70 | substantive | Contrasts aggregate performance with a specific motion subscore and proposes tracking subjects. The per-dimension appendix needed for verification is missing here. |
| [Cc1C](https://openreview.net/forum?id=RTIRFpI696&noteId=L4bI8FcbBN) | 70 | substantive | Checks the latency arithmetic, source mixture and low-resolution confound. Source permissions remain questions pending documentation. |
| [WxJQ](https://openreview.net/forum?id=RTIRFpI696&noteId=iEooMCG9r6) | 60 | substantive | Identifies a close refiner precedent and asks for identical inputs. The report leaves the precise difference in degradation generation to be tested. |

<!-- checked pages=1-14 reviews=all discussion=all -->
