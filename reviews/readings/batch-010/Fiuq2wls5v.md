# Layerwise Error Attribution for Fast and Robust Mixed-Precision Post-Training Quantization

Coverage | Paper: pp. 1–34, all extracted text including references, proofs and appendices. Figure evidence here uses extracted labels and captions | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Fiuq2wls5v](https://openreview.net/pdf?id=Fiuq2wls5v) · [Reject](https://openreview.net/forum?id=Fiuq2wls5v&noteId=76XLwZVYX9)

## When does variation across examples deserve its own penalty?

The intended objective is a high quantile of network output error at a weight-memory ceiling [Eq. 3, p. 4](https://openreview.net/pdf?id=Fiuq2wls5v#page=4). For a fixed allocation, [Theorem 1, p. 5](https://openreview.net/pdf?id=Fiuq2wls5v#page=5) combines conditional moments of propagated and local perturbations including covariance. [Algorithm 1, p. 6](https://openreview.net/pdf?id=Fiuq2wls5v#page=6) instead measures local weight error on full-precision inputs, sums layer norms by block, and scores each choice by its sample mean plus sample standard deviation divided by √0.05. Greedily spend the least extra score per bit saved. This gives a reusable table. The score coefficient has no confidence interpretation. Even the [single-observation sensitivity result, p. 20](https://openreview.net/pdf?id=Fiuq2wls5v#page=20) allows movement around 0.49 times the range at 256 samples. It says little about changing every image or crossing a discrete allocation threshold.

With the same W3/W4/W8 candidates, clean four-bit DRUNet PSNR is 34.4081 versus CLADO's 34.4089 dB. Mask half the calibration pixels, hold test inputs fixed, and those become 34.4081 and 27.8235 [Table 8, p. 22](https://openreview.net/pdf?id=Fiuq2wls5v#page=22). Selection takes 8.66 seconds on one A100 versus 6 h 11 min on two [Table 9, p. 23](https://openreview.net/pdf?id=Fiuq2wls5v#page=23). This is time to choose bits. Finer grouping itself improves the authors' clean 3.5-bit result by 0.78 dB [Table 13, p. 34](https://openreview.net/pdf?id=Fiuq2wls5v#page=34).

## Three different judgments about the same control

- [m1Uc](https://openreview.net/forum?id=Fiuq2wls5v&noteId=Hp8bQsojjD) valued the matching and speed and offered a specific route toward acceptance. Hold local perturbations, greedy rule and budget fixed and vary only the statistic. The paper's output-SQNR control changes the error being summarized. [The authors](https://openreview.net/forum?id=Fiuq2wls5v&noteId=SbUvw1vWdk) found that mean, maximum and combined scores each preserve their clean allocation over ten DRUNet corruptions at four bits. Dispersion alone changes up to eight blocks. The combined score beats the mean by 4.7 dB on FFDNet at 3.5 bits, but that is one seed with 112 underexposed, 16 normal and one strongly interfered image. The diffusion difference is 0.16 dB on 250 pairs. They agreed to remove the causal robustness claim. No follow-up from m1Uc appears.
- [Bukf](https://openreview.net/forum?id=Fiuq2wls5v&noteId=VSntSr905k) wanted evidence that ignoring propagation and using full-precision inputs works at low bits, plus other shifts and diffusion models. [The reply](https://openreview.net/forum?id=Fiuq2wls5v&noteId=ErX0mKwgdZ) reports at most 0.02 dB change after recomputing scores below six and 4.5 bits. Pairwise ranking agrees 82–91% with an output test quantizing one block at a time. Cross-dataset changes stay within 0.05 dB, and 32 pixel-space DDPM samples favor local scoring over weight-only error. [Bukf maintained weak acceptance](https://openreview.net/forum?id=Fiuq2wls5v&noteId=qCTpgXJAd0). The recomputation checks a decision outcome. Single-block agreement leaves interactions unresolved.
- [bhLJ](https://openreview.net/forum?id=Fiuq2wls5v&noteId=kQxnb9cFS6) suspected weight error might dominate, asked for actual bound values, milder corruption and verified diffusion pairing. [The authors](https://openreview.net/forum?id=Fiuq2wls5v&noteId=qbSAQP2O8w) report bounds roughly 10⁸ to 10⁴¹ times the error, a CLADO drop from 34.41 to 28.15 dB at just 10% masking and identical initial noise and first U-Net input for 1,000 pairs. That resolves pairing for a subset of [Table 10's 50,000, p. 28](https://openreview.net/pdf?id=Fiuq2wls5v#page=28). [bhLJ accepted this correction](https://openreview.net/forum?id=Fiuq2wls5v&noteId=srm4UJb3mR) but held rejection over attribution, simultaneous quantization and an unsuspected comparison problem.

## The decisive missing control

CLADO measures damage against the clean target when given a corrupted input. The local method needs no target. Have CLADO imitate the floating model **on that same corrupted input**, alongside its original task-loss version. If the gap collapses, a mismatch between calibration target and input can explain the apparent robustness advantage. If it persists, separate local scoring from the dispersion term with repeated heterogeneous sets and paired allocations. Track realized cost, directions of changed choices and final loss.

[The chair](https://openreview.net/forum?id=Fiuq2wls5v&noteId=WoVYenLYHf) endorsed that test and the speed contribution while recommending rejection. The general lesson is to ask what each competitor is being optimized to reproduce after an intervention, even when architectures, data, candidate sets and timing are carefully matched.

Additional thread records · [Area Chair rRs9 7](https://openreview.net/forum?id=Fiuq2wls5v&noteId=zaxQrLhfV2)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [bhLJ](https://openreview.net/forum?id=Fiuq2wls5v&noteId=kQxnb9cFS6) | 70 | substantive | Poses weight damage as an alternative and revisits whether the bound measures the intended effect after additional tests. |
| [Bukf](https://openreview.net/forum?id=Fiuq2wls5v&noteId=VSntSr905k) | 70 | substantive | Questions using clean inputs at low precision and revisits the propagation issue after evidence under new shifts. |
| [m1Uc](https://openreview.net/forum?id=Fiuq2wls5v&noteId=Hp8bQsojjD) | 70 | substantive | Specifies which perturbations, budget and greedy rule must remain fixed to isolate the claimed ranking contribution. |

<!-- checked pages=1-34 reviews=all discussion=all -->
