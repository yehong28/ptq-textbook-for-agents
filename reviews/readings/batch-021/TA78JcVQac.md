# I-DiT — Integer-Only Quantization for Diffusion Transformers

Coverage | Paper: pp. 1–33, all extracted text including references, including extracted captions only for image comparisons | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · TA78JcVQac](https://openreview.net/pdf?id=TA78JcVQac) · [Accept](https://openreview.net/forum?id=TA78JcVQac&noteId=krfT2WaSH6)

## Find the extra bits hiding inside two nominally matched methods

The authors want to run a denoiser without a floating-point datapath. [Sections 4.1–4.3, pp. 4–6](https://openreview.net/pdf?id=TA78JcVQac#page=4) adjust a calibrated shift by integer occupancy, keep an exponential scale fixed across attention tiles and split the scale matrix into two sequential multiply-shifts. [Algorithms 1–2, p. 16](https://openreview.net/pdf?id=TA78JcVQac#page=16) still round the state update. Constant scale prevents compounding while leaving finite precision error. [Listing 1, p. 33](https://openreview.net/pdf?id=TA78JcVQac#page=33) splits attention weights into two bytes to exploit narrow products. W8A8 alone does not specify that precision.

[Table 2, p. 7](https://openreview.net/pdf?id=TA78JcVQac#page=7) suggests three additive improvements. [Table 8, p. 22](https://openreview.net/pdf?id=TA78JcVQac#page=22) changes the interpretation. On PixArt-Σ, Dynafit alone worsens FID from 50.40 to 52.12, and adding it to online softmax without fine granularity takes 29.44 to 63.45. Once grouped finely, adding it takes 20.71 to 17.92. On SD3, even Dynafit alone helps. [Table 7, p. 21](https://openreview.net/pdf?id=TA78JcVQac#page=21) shows another distinction on PixArt-α. Q-DiT wins COCO FID 30.80 to 40.77, while I-DiT wins paired LPIPS 0.41 to 0.58. [The authors disclose AI assistance, p. 10](https://openreview.net/pdf?id=TA78JcVQac#page=10) including translation, implementation, experiment design or feedback, interpretation, literature work and drafting.

## How the baselines changed

- [vAqD](https://openreview.net/forum?id=TA78JcVQac&noteId=nVIY9Oc8KW) challenged novelty, the interaction above and the conversion of floating-point competitors. [Authors](https://openreview.net/forum?id=TA78JcVQac&noteId=VyHnxwyRRp) suggest outlier-driven expansion sacrifices ordinary values at coarse granularity. [Restoring floating-point nonlinearities and attention](https://openreview.net/forum?id=TA78JcVQac&noteId=nBSuIii9qI) moves Q-DiT from 51.02 to 16.46 FID and I-DiT from 17.92 to 16.01. The original large separation measures survival under the integer adaptation. [A QFlash comparison](https://openreview.net/forum?id=TA78JcVQac&noteId=154NdKIoDp) credited wider exponential weights for accuracy. [vAqD pressed again](https://openreview.net/forum?id=TA78JcVQac&noteId=cLwuGZXpck) for matched weights and a check on a suspicious DI-MatMul reproduction. [With both at eight bits](https://openreview.net/forum?id=TA78JcVQac&noteId=VnUpGnkG8e) SD3 NMSE remains 0.48% versus QFlash 9.99%, yet QFlash is faster at 1.45 versus 2.34 seconds. Re-deriving the rival scale formula reduces PixArt-Σ NMSE from 752.04% to 17.07%, still far above Dynafit's 0.62%. This checks against a stated objective, with no external confirmation of equivalence. [vAqD explicitly raised to 3](https://openreview.net/forum?id=TA78JcVQac&noteId=vvGQcaD1ZK).
- [mcqe](https://openreview.net/forum?id=TA78JcVQac&noteId=Q08c3KT6ej) identifies a scheduling dependency. [Before narrowing](https://openreview.net/forum?id=TA78JcVQac&noteId=TBzF90bz9D), one 4,608-channel row requires 18 KiB of accumulator space, with spill or recomputation if it cannot fit. Residual additions and modulation also use 16-bit activations. [Fixing granularity and comparing merged versus factored](https://openreview.net/forum?id=TA78JcVQac&noteId=rNm0rx5rxY) cuts PixArt mean incremental layer peak from 0.19 to 0.10 GB for a 0.01-point NMSE difference. That differs from the full peak in Table 2, which increases with granularity.
- [SPnG](https://openreview.net/forum?id=TA78JcVQac&noteId=DFDEi1va9T) requested practical motivation and transfer to different samplers. [Holding the calibration fixed](https://openreview.net/forum?id=TA78JcVQac&noteId=EIzKsRgxzt) gives 17.92–18.54 FID over three samplers on PixArt-Σ. A static-only control would isolate what Dynafit adds to transfer. [Brief acknowledgment](https://openreview.net/forum?id=TA78JcVQac&noteId=4CV2tpz296) gives no further judgment.

[The chair](https://openreview.net/forum?id=TA78JcVQac&noteId=l06qfCzu8k) records three weak accepts before [acceptance](https://openreview.net/forum?id=TA78JcVQac&noteId=krfT2WaSH6). Preserve the narrower hardware claim. [Appendices J–K, pp. 26–28](https://openreview.net/pdf?id=TA78JcVQac#page=27) cover device-resident FPGA attention, exclude host transfer, and leave encoder and decoder outside the integer backbone. [Authors acknowledge](https://openreview.net/forum?id=TA78JcVQac&noteId=nBSuIii9qI) substantial GPU simulation in FP32. Always separate the arithmetic specification, its emulation and the portion actually deployed.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer SPnG](https://openreview.net/forum?id=TA78JcVQac&noteId=DFDEi1va9T) | 60 | substantive | Identifies the sampling trajectory as an independent transfer test. No detailed appraisal of the resulting comparison. |
| [Reviewer vAqD](https://openreview.net/forum?id=TA78JcVQac&noteId=nVIY9Oc8KW) | 80 | substantive | Recognizes the first reply changed internal precision, pursues a surprising reproduction and explicitly updates after both controls. No outside check of the reimplementation. |
| [Reviewer mcqe](https://openreview.net/forum?id=TA78JcVQac&noteId=Q08c3KT6ej) | 70 | substantive | Traces the maximum reduction to live buffer size and identifies the intermediate rounding issue. Does not reassess realized hardware costs. |

Additional thread records · [Authors 4](https://openreview.net/forum?id=TA78JcVQac&noteId=uS0Kxd3KHy)

<!-- checked pages=1-33 reviews=all discussion=all -->
