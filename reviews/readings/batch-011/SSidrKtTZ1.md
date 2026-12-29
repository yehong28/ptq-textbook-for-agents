# Bi-IISR: Binarized One-Step Diffusion for Infrared Image Super-Resolution
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=SSidrKtTZ1) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=SSidrKtTZ1&noteId=lqTTR4jhP9)

## What was actually compressed?

Bi-IISR starts with a pretrained SinSR one-step student, a frozen ResShift teacher and VQ-GAN latent reconstruction. [Sections 3–4](https://openreview.net/pdf?id=SSidrKtTZ1#page=4) describe training for 200,000 iterations, using sign weights and activations in the main student layers with full-precision head and tail. This is adjacent evidence from trained binarization. It cannot establish the gains available to an inference-only PTQ correction.

The proposed changes target three different failures. Directional depthwise filters estimate stripe artifacts. A spatial gate controls subtraction, followed by high-pass compensation initialized from a Laplacian. Both residual strengths start at zero. Channel shifts before sign projection and gains after binary convolution address collapse and attenuation. Training also matches normalized squared feature tensors at multiple depths. This signal preserves relative energy while discarding sign and much global magnitude information. The teacher's latent target and a focal frequency loss remain part of the objective ([Eqs. 1–9](https://openreview.net/pdf?id=SSidrKtTZ1#page=5)).

[Table 1](https://openreview.net/pdf?id=SSidrKtTZ1#page=7) gives the complete system 33.473 versus ReActNet's 32.615 dB on M³FD and 30.796 versus 30.241 on HM-TIR. Both use the same synthetic degradation family. [Table 2](https://openreview.net/pdf?id=SSidrKtTZ1#page=8) extends the comparison to 42.04 detection mAP and 41.24 segmentation mIoU. The best other binary methods reach 39.19 and 39.30 respectively. These useful results still leave open whether the gain reflects a specific protection against binarization, generic input cleanup, or changes to the surrounding implementation.

## Three checks prompted by the reviews

- [fYNx](https://openreview.net/forum?id=SSidrKtTZ1&noteId=53if403wIR) asks for BiMaCoSR under matched data, degradation and training, and established alternatives in place of removing components. A directional filter tested on trained-for stripe noise could simply invert the generator. Hold out sensors and stripe orientations. Include scenes where a genuine thermal boundary is parallel to the artifact, and count erasure of true boundaries alongside noise suppression. The reviewer also wants actual storage, peak memory and end-to-end latency.
- [wmvu](https://openreview.net/forum?id=SSidrKtTZ1&noteId=ZUlcuXkleE) recognizes existing SinSR–ResShift distillation, ReActNet-like adjustment and energy transfer, requests Bi-DiffSR and BiMaCoSR comparisons, and finds a decisive clue in [Appendix A, Table 4](https://openreview.net/pdf?id=SSidrKtTZ1#page=14). The base already costs 1.8295 G versus 1.8301 G complete. Thus the three changes can buy quality cheaply, yet they cannot explain the claimed decrease from the 5.83 G common among other SinSR implementations. The reviewer wants common counting rules, throughput and real or unseen degradations.
- [TXAd](https://openreview.net/forum?id=SSidrKtTZ1&noteId=nBaU1LOBCA) credits the downstream gains and requests the precision map and exact counting boundary for every baseline, including conditioning, attention, normalization and the codec. The reviewer identifies BiMaCoSR as already near 1.83 G and asks for care with multi-step Bi-DiffSR. The stated 80/20 splits give no scene or sequence separation. The paper says YOLO and SegFormer are trained, leaving open whether one evaluator is shared, how FMB is processed and what changes if each reconstruction gets a separately adapted evaluator.

No author reply is archived. [The chair](https://openreview.net/forum?id=SSidrKtTZ1&noteId=aFLNqpByuO) cites the missing closest comparators, limited novelty and unresolved deployment benefit.

## Keep the denominators separate

The published calculation is reproducible from its stated components. The full model uses 1.0477 G floating operations plus 50.0706 G binary operations divided by 64. The floating part alone is about 57% of that total. Likewise 5.01 M is a 32-bit-equivalent parameter count. Neither is a measurement of runtime. Recount all baselines from the same graph, publish the retained precision per layer, and time preprocessing through decoding.

A second opportunity hides in [§5](https://openreview.net/pdf?id=SSidrKtTZ1#page=9). Removing Shift alone reportedly costs 2.323 dB on M³FD, more than the 0.841 dB drop from removing the whole shift-gain module using the matching Table 3 endpoint. Verify the run identities. If these are matched, the gain may be harmful without a shifted threshold. Cross both switches and report channel sign occupancy, boundary errors and pre/post-convolution energy. That tests a causal interaction that removal from the complete model alone obscures.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [fYNx](https://openreview.net/forum?id=SSidrKtTZ1&noteId=53if403wIR) | 70 | substantive | Insists on matching degradation, data and training and proposes replacing blocks with credible alternatives rather than deleting them. |
| [wmvu](https://openreview.net/forum?id=SSidrKtTZ1&noteId=ZUlcuXkleE) | 60 | substantive | Traces individual ingredients to prior methods and identifies concrete competitors. No independent rerun. |
| [TXAd](https://openreview.net/forum?id=SSidrKtTZ1&noteId=nBaU1LOBCA) | 60 | substantive | Asks for precision and counting boundaries including conditioning and attention. This checks what the total cost covers. |

<!-- checked pages=1-14 reviews=all discussion=all -->
