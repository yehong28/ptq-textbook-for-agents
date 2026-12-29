# QuHIC — Quantization-Consistent Multi-Prior Unrolled Reconstruction for Hyperspectral Image Compression

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7hRDluQdRc#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=7hRDluQdRc) · [Chair](https://openreview.net/forum?id=7hRDluQdRc&noteId=OSZAn8E76c) · [Accept](https://openreview.net/forum?id=7hRDluQdRc&noteId=donnT7SxoG)

## How close to consistent is a soft penalty?

QuHIC shifts computation from airborne hyperspectral acquisition to ground reconstruction. A learned encoder feeds a fixed uniform quantizer. Equations 1–7 on pp. 3–5 alternate correction of out-of-bin re-encodings with refinement from spectral and spatial features. Appendix C, pp. 14–15 distinguishes raw wavelength curvature from latent channel variation. Table 1 on p. 7 reports 41.97 versus BTC-Net V2's 40.93 dB on AVIRIS at 8 bits. Appendix D.3 on p. 16 computes nominal rate from dimensions. The authors disclose AI language editing on p. 10. Extra visuals mentioned on p. 16 beyond the archived text were not assessed.

[Cptx](https://openreview.net/forum?id=7hRDluQdRc&noteId=Mt1oErGH6g) recognizes improved quality down to 4 bits but spots two moving parts in Table 3, p. 9. The 28.35 to 37.02 dB jump adds both unrolling and correction. The [new comparison](https://openreview.net/forum?id=7hRDluQdRc&noteId=LIal9IZVQf) changes those endpoints to 29.77 and 37.55 without reconciling them. In the full nine-stage architecture, disabling correction yields 39.76, correcting to the center 41.43 and correcting to the interval 41.97. Only the last 0.54 dB isolates the interval choice. A [separate author reply](https://openreview.net/forum?id=7hRDluQdRc&noteId=8Y5bqKnjay) discloses checkpoint selection by highest average PSNR on the five test images for **all** Table 3 variants. Its parent iIik05Rozq is absent from the archive. A common selection rule still exposes test outcomes. Repeat with untouched scenes after validation selection. The [new 8-bit regional results](https://openreview.net/forum?id=7hRDluQdRc&noteId=nA83o4DMXe) trail the method’s own 32-bit reference by 0.41 dB on unseen AVIRIS.

[E5TB](https://openreview.net/forum?id=7hRDluQdRc&noteId=p99iPJtv3I) traces the penalty to D³ and spots the omitted sigmoid derivative in Eq. 19. The authors [narrow novelty](https://openreview.net/forum?id=7hRDluQdRc&noteId=ZyXBVKPjXe), concede [no guaranteed descent](https://openreview.net/forum?id=7hRDluQdRc&noteId=U4h9mYa6xn), and [measure violations](https://openreview.net/forum?id=7hRDluQdRc&noteId=BREdD3SUP6). At stage nine the share falls from 0.33% to 0.03% after correction, jumps to 16.66% with raw refinement and ends at 0.29% after fusion. Check the delivered state. [Figure 6](https://openreview.net/forum?id=7hRDluQdRc&noteId=SoC2dI4v1N) also needed the actual scene score of 40.80 in place of 41.97.

[zYhq](https://openreview.net/forum?id=7hRDluQdRc&noteId=WNyGNTRjuN) requests [coded rates](https://openreview.net/forum?id=7hRDluQdRc&noteId=1w9XSQkgU7) and [costs](https://openreview.net/forum?id=7hRDluQdRc&noteId=rJtNKtd7pn), then [holds negative](https://openreview.net/forum?id=7hRDluQdRc&noteId=9yzjLwkK9u). [Six-bit QuHIC](https://openreview.net/forum?id=7hRDluQdRc&noteId=lGyU4sxSUr) beats eight-bit BTC by 0.28 dB at 0.049 versus 0.064 bits per pixel per band but costs 55% more FLOPs. BTC’s lower-bit pairs are borrowed. The [five-stage win](https://openreview.net/forum?id=7hRDluQdRc&noteId=P4ylxYD0Re) at lower compute uses floating-point latents, so the two advantages remain unverified together. The [chair](https://openreview.net/forum?id=7hRDluQdRc&noteId=OSZAn8E76c) reports unchanged ratings and doubts breadth. Acceptance does not resolve these issues.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Cptx](https://openreview.net/forum?id=7hRDluQdRc&noteId=Mt1oErGH6g) | 70 | substantive | Designs three matched correction arms and distinguishes shift under quantization from floating-point generalization. No subsequent judgment is visible. |
| [zYhq](https://openreview.net/forum?id=7hRDluQdRc&noteId=WNyGNTRjuN) | 70 | substantive | Rechecks provenance of points on the new curve and locates a missing low-rate cost comparison. The headline FLOPs obscure the lightweight encoder. |
| [E5TB](https://openreview.net/forum?id=7hRDluQdRc&noteId=p99iPJtv3I) | 70 | substantive | Cross-checks scene labels against Table 1 and predicts that the learned prior may undo projection. Does not reproduce the model. |

<!-- checked pages=1-20 reviews=all discussion=all -->
