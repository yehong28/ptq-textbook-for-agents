# Optimization Is Part of the Codec — Training Compressible Implicit Neural Video Representations

Coverage | Paper: pp. 1–26, all extracted text including references, through Appendix H. Figures 12–13 are available here as captions only | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · ug2ONLMU65](https://openreview.net/pdf?id=ug2ONLMU65) · [Reject](https://openreview.net/forum?id=ug2ONLMU65&noteId=HWfpbNAlmu)

## What the optimizer changes

An implicit video codec fits a network to each sequence and transmits compressed parameters. The best dense checkpoint might be a poor encoder. [§2, p. 3](https://openreview.net/pdf?id=ug2ONLMU65#page=3) reports a widening PSNR deficit when checkpoints receive pruning and Q6 without recovery training. [Eqs. 6–8](https://openreview.net/pdf?id=ug2ONLMU65#page=4) explain why the amount of discarded weight energy alone misses the damage. Layer output energy depends on how the weights align with high-variance input directions. The same reciprocal alignment factor enters the *expected* quantization loss under the [isotropic row-noise approximation](https://openreview.net/pdf?id=ug2ONLMU65#page=13). This distinction matters for a deterministic quantizer.

SpecFit raises the dense learning rate and adds moderate decoupled decay. On BasketballDrive the [four-way experiment](https://openreview.net/pdf?id=ug2ONLMU65#page=9) gives Q6 PSNR of 26.79, 26.65, 27.13 and 27.75 dB for baseline, learning rate alone, decay alone and both. The interaction estimate is +0.76 dB. Of the combined 0.96 dB advantage, 0.56 is already present at full precision. The compression deficit shrinks from 0.48 to 0.08. [Table 8](https://openreview.net/pdf?id=ug2ONLMU65#page=17) isolates one vulnerable layer, S0-B2-fc1, whose pruning cost falls from 4.33 to 0.53 dB at nearly identical sparsity.

## Three separate challenges

- [TkX3](https://openreview.net/forum?id=ug2ONLMU65&noteId=DRvoFEr5cC) asks why weakly excited directions should carry much energy. In [Eq. 11](https://openreview.net/pdf?id=ug2ONLMU65#page=5) their small denominator competes with squared target cross-covariance. Set the latter proportional to squared input eigenvalues and the unregularized endpoint has uniform shares. [Appendix B](https://openreview.net/pdf?id=ug2ONLMU65#page=14) shows divergent allocations, but does not validate the fixed scalar approximation to adaptive AdamW on evolving features. Log both spectra and projected targets at checkpoints and test predictions for held-out layers. This reviewer also requests the missing unregularized NVRC-net under identical stages.
- [oiU3](https://openreview.net/forum?id=ug2ONLMU65&noteId=bK3gmoSCst) questions the same linearization and whether sensitivity stays fixed through recovery training. The precise immutability claim on p. 5 conditions on fixed weights. [Fig. 6](https://openreview.net/pdf?id=ug2ONLMU65#page=16) shows persistence of the *performance ordering* through pruning and QAT. Recompute alignment and perturbation terms across the stage boundaries before inferring fixed sensitivity.
- [teQE](https://openreview.net/forum?id=ug2ONLMU65&noteId=NVgL0MHnVI) recognizes the encoding insight but points to prior scheduled regularization in NVRC. [Table 12](https://openreview.net/pdf?id=ug2ONLMU65#page=21) tests coupled penalties on a single video and even the weakest has lower dense PSNR than zero. Search the interval down to zero. The reviewer also reconstructs an ambiguity across [Fig. 3](https://openreview.net/pdf?id=ug2ONLMU65#page=7) and [Table 3](https://openreview.net/pdf?id=ug2ONLMU65#page=8). Panel a reports MSNeRV, panels b and c and timings use NVRC-net. Model decoding accelerates about 66×, while full single-GPU throughput changes from 3.08 to 19.75 FPS. Parallel frame reconstruction leaves NVRC model decoding nearly unchanged. Reproduce each plotted point with its exact backbone, size, training schedule, entropy model, pruning, precision, GPU work split, anchor and dataset. Explain the VTM GOP setting and DCVC comparisons. The six-dataset gains in [Table 14](https://openreview.net/pdf?id=ug2ONLMU65#page=22) use each pipeline's own baseline, including NeuroQuant on HiNeRV. They cannot certify a common external ranking.

The [chair](https://openreview.net/forum?id=ug2ONLMU65&noteId=rLHbexn5WR) cites unresolved curve provenance and backbone discrepancies after a rebuttal absent from the archive. No author clarification can be checked here. The [AI statement](https://openreview.net/pdf?id=ug2ONLMU65#page=10) concerns author assistance with writing, search, tables and plots.

## What transfers

Budget four small fits and compare the dense advantage, immediate compression shock and advantage remaining after equal recovery. Save the actual bitstream and identify its checkpoint in every quality and timing plot. Keep the interaction as a testable hypothesis. The record cannot establish the advertised combination of codec speed and quality for a single implementation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer TkX3](https://openreview.net/forum?id=ug2ONLMU65&noteId=DRvoFEr5cC) | 70 | substantive | Identifies the missing cross-covariance condition in Eq. 11 and requests a specific control. No independent fit verifies the dynamics. |
| [Reviewer oiU3](https://openreview.net/forum?id=ug2ONLMU65&noteId=bK3gmoSCst) | 60 | substantive | Separates dense fitting from ongoing weight updates. The fixed-weight qualifier limits the objection. |
| [Reviewer teQE](https://openreview.net/forum?id=ug2ONLMU65&noteId=NVgL0MHnVI) | 70 | substantive | Cross-checks several figures, timings and the zero-penalty endpoint. Some inferred baseline identities and dataset choices remain conditional. |

<!-- checked pages=1-26 reviews=all discussion=all -->
