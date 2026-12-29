# PSG — Preserving Activation Structure for Low-Bit Image Restoration

Coverage | Paper: pp. 1–18, all extracted text including references and appendices. Revision notices concern a later copy, so new tests are attributed to the replies | Reviews: 3/3 | Discussion: 14/14 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · ZCJ8N4y9BC](https://openreview.net/pdf?id=ZCJ8N4y9BC) · [Reject](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=3n0fsHILbZ)

## Which part of a discovered direction is new?

PSG studies image restoration where clipping just 0.14% of activations costs 2.86 dB on one MambaIR setting [Table 6, p. 13](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=13). Estimate the leading eigenvector of the uncentered second moment. At sites whose projections have coefficient of variation at most 0.1, shift by their midrange along this vector, then add the original full-precision weight times that offset in the bias. GRILL alternates grid assignments and least-squares fits of the bounds, with a Gram-weighted fit for weights. [Eqs. 5–10, pp. 5–6](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=5) give conditional minimizers. The final model also uses 4,000 distillation iterations. The fold is exact for linear layers and approximate at padded convolution borders [Appendix C, p. 14](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=14). The [W4A16 engine, pp. 8–9](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=8) tests a different precision from the headline 2-bit accuracy.

The scientific observation is stronger than a range histogram. At gated sites, replacing token coefficients by their within-image mean costs only 0.014 dB jointly. Yet removing the actual error parallel to that direction restores 53.3% of lost fidelity despite accounting for just 2.67% of distortion [§3, p. 4](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=4), [Table 7, p. 14](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=14). A nearly constant signal can be indispensable.

## What the reviewers extracted

* [WKAV](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=1hDsnrHi8x) liked the mechanism and would consider raising for broader intervention tests and an explanation of SPR²Q beating its own 4-bit version at 3 bits throughout one [Table 8 panel, p. 16](https://openreview.net/pdf?id=ZCJ8N4y9BC#page=16). The [new interventions](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=MSKjZ1foRC) find SwinIR McMaster loses 0.027 dB replacing gated sites and 4.785 dB replacing all sites. On MaIR BSD68, removing orthogonal error actually worsens fidelity. Error recovery fractions need not add. The [baseline investigation](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=c6vv4b59fp) finds similar relative weight changes move 24.2% of 4-bit weights across levels versus 10.9% at 3 bits. Cutting learning rates tenfold restores the ordering on all five datasets, hurts lower bits and leaves PSG ahead. This resolves a valuable anomaly. No subsequent public WKAV verdict appears.
* [D2Cy](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=N6kydbUJ81) asked for channel means and DFQ-style absorption. The [authors' derivation and results](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=levLOTjVfT) change the interpretation. With nonzero mean and negligible stabilizer, the leading eigenvalue is at least the squared mean norm. It is also the squared projected mean times one plus squared CV. Thus the gate alone implies absolute cosine with the mean of at least 0.995. Measured cosines are 0.9995–0.9999 and stability comparable. Gains over mean shifting range from 0.050 to 0.663 dB. A [sign-symmetric empirical DFQ variant](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=61XRGLvXf4) trails by 0.165–1.827 dB. Its margin and channel selection also differ.
* [2JMm](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=Kh3QRiKG4i) accepted the diagnostic and questioned attribution. Clipping cannot distinguish two compensated shifts. [Matched GRILL and distillation](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=tKaTqkpkkt) give the pedestal at most 0.241 dB over an OS+-style shift in seven setting averages. [Individual results](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=QJn0569q4n) even reverse on SwinIR ×3 W3A3 Set5. The [held-out sweep](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=vY1CNYFN2E) supports the gate on two more models. The [reproduction account](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=glR2mgas9n) separates released settings from shared scope, final checkpoint and calibration adaptations. Its large MambaIR W2A2 ablation compares to zero shift, leaving the decisive matched OS+ arm missing there. [2JMm held](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=wduM2w4oC4) after reading the answer to D2Cy. [Authors defended the combined contribution](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=fucxxGXrim). The [chair](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=NecCJG8xVi) saw most empirical concerns resolved but limited novelty. Only the chair reports the positive reviewer declining to champion.

## A diagnostic for the next idea

Derive what selection itself forces before celebrating a correlation. At exactly the same sites on MambaIR ×2 W2A2, cross mean versus leading direction with mean versus midrange projected amplitude. Include OS+-style channel shifts, identical compensation, calibration and refinement. If the normalized mean plus projected midrange ties the eigenvector, keep the sensitivity finding and drop the eigensolve. If a gap survives, report where those directions disagree most and whether those sites drive the gain.

Additional thread records · [Authors 12](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=iVt3wvA06u) · [Authors 13](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=7TODWt63Wr) · [Authors 14](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=kh3CmpzDe8) · [Authors 15](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=hZpqKD2j0b)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [WKAV](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=1hDsnrHi8x) | 60 | substantive | Identifies a counterintuitive bit ordering in one table and specifies the evidence that might change the assessment. |
| [2JMm](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=Kh3QRiKG4i) | 70 | substantive | Incorporates another reviewer's mean-direction objection after seeing the reply and distinguishes evidence for clipping from evidence for a specific shift. |
| [D2Cy](https://openreview.net/forum?id=ZCJ8N4y9BC&noteId=N6kydbUJ81) | 70 | substantive | Recognizes that an uncentered matrix and the gate may recover the mean. Proposes a concrete direction comparison before the authors derive the bound. |

<!-- checked pages=1-18 reviews=all discussion=all -->
