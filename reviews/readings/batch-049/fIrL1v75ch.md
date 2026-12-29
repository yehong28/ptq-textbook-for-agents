# ExGS — Extreme 3D Gaussian Compression with Diffusion Priors

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=fIrL1v75ch#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=fIrL1v75ch) · [Chair](https://openreview.net/forum?id=fIrL1v75ch&noteId=VR655e5XuR) · [Reject](https://openreview.net/forum?id=fIrL1v75ch&noteId=VmfFCH8Mui)

## Separating a small file from a convincing rendered view

ExGS targets a scene already represented by 3D Gaussians when the original photographs are unavailable. UGC scores visibility across camera poses, supplements global selections within voxels and learns to enlarge surviving primitives. It also removes higher spherical harmonics, converts remaining parameters to FP16 and applies lossless LZMA (§4.1). GaussPainter uses the opacity mask and latent supervision to train a one-step image restorer (§4.2). This can improve a view without recovering the deleted scene parameters. The 107.2× Replica figure in Table 2 compares 354.77 MB with a 3.31 MB scene payload at 10% primitive retention. It presumes a shared decoder.

## Which contribution transfers?

[cbmy](https://openreview.net/forum?id=fIrL1v75ch&noteId=u0XAlsRx9E) asks to put the restorer on another compressor, compare against the feed-forward FCGS, add rate curves and explain unusually weak LightGS results. [The authors](https://openreview.net/forum?id=fIrL1v75ch&noteId=6Tcvxlsj7Z) attribute the latter to missing photographs for optimization and extreme pruning. Their extra ScanNet++ comparison at 30% retention improves LightGS PSNR from 27.55 to 28.31 dB and MaskGaussian from 25.87 to 26.56. The same response mentions ground-truth optimization for Figure 13. Keep this test separate from Table 1's 23.45 dB for LightGS with harmonics at 30% until input access and optimization are aligned. The results make a case for a transferable restorer while leaving FCGS untested.

[YHsN](https://openreview.net/forum?id=fIrL1v75ch&noteId=dmAtaf6tEx) asks about training overlap, freezing and unseen environments. The [response](https://openreview.net/forum?id=fIrL1v75ch&noteId=YI7wARWQTf) and Appendices A.2–A.5 describe joint training on DL3DV and ScanNet++ with full U-Net updates and decoder adapters. UGC includes a learned predictor despite requiring no per-scene refit. On two held-out Tanks & Temples scenes the authors report that UGC alone sometimes wins when enough primitives survive. This suggests testing a rule to bypass enhancement on less damaged inputs. Two scenes cannot set the rule across domains.

[WcrA](https://openreview.net/forum?id=fIrL1v75ch&noteId=Wq83yOmHDZ) asks for the storage effect of precision and harmonic removal, the cost of scoring and the data needed. [The authors](https://openreview.net/forum?id=fIrL1v75ch&noteId=l15HjqHwAy) require poses and report 25.7 s to score 300 views. The 2.13 s compression figure given to cbmy needs separate timing boundaries. Table 4c times generative inference at 65.85 ms on an A100 at 512², about 15 frames/s before other stages. The harmonic ablation compares 23.01 with 22.93 dB and supplies neither bytes saved nor a separate FP16 control.

## Make each side of the comparison observable

Despite the [author summary](https://openreview.net/forum?id=fIrL1v75ch&noteId=5KZryRvogZ) and [chair invitation](https://openreview.net/forum?id=fIrL1v75ch&noteId=ZQw9nRdH7G), the [meta-review](https://openreview.net/forum?id=fIrL1v75ch&noteId=VR655e5XuR) keeps the storage question and absent FCGS comparison decisive. Different primitive counts are precisely why a common file-size budget helps. Plot quality against transmitted bytes, marking the number of primitives and time to a complete frame separately. Table 4a already suggests caution about synergy. Adding GaussPainter raises PSNR by 3.53 dB without UGC and 2.56 with it. The best combination can still have diminishing returns. Page 15 discloses author use of ChatGPT for language, formatting and figure layout.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [cbmy](https://openreview.net/forum?id=fIrL1v75ch&noteId=u0XAlsRx9E) | 70 | substantive | Pairs a missing peer method with a backbone swap that isolates the restorer. The anomalous LightGS comparison needs matched protocols. |
| [YHsN](https://openreview.net/forum?id=fIrL1v75ch&noteId=dmAtaf6tEx) | 60 | substantive | Calls for unseen datasets over a compression range and obtains a failure regime. Calling UGC training-free overlooks joint optimization. |
| [WcrA](https://openreview.net/forum?id=fIrL1v75ch&noteId=Wq83yOmHDZ) | 70 | substantive | Follows the ray score back to hidden input requirements and asks for the storage contribution of each transformation. The apparent all-pairs cost is a concern rather than a measured fact. |

<!-- checked pages=1-16 reviews=all discussion=all -->
