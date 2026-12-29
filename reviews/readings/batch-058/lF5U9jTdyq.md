# Temporal Distribution-aware Quantization for Diffusion Models

Coverage | Paper: pp. 1–14, all extracted text including references. Figure content is limited to extracted text, captions and reported numerical results | Reviews: 5/5 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · lF5U9jTdyq](https://openreview.net/pdf?id=lF5U9jTdyq) · [Reject](https://openreview.net/forum?id=lF5U9jTdyq&noteId=KmJ7cYPjWI)

## Which error is being reduced?

DAQ targets two problems in a repeatedly called denoiser. Individual modules can need different amounts of reconstruction work, and earlier perturbations can change the inputs seen later. [Figures 1–2, p. 5](https://openreview.net/pdf?id=lF5U9jTdyq#page=5) motivate unequal calibration. [Section 3.2, pp. 6–7](https://openreview.net/pdf?id=lF5U9jTdyq#page=6) selects modules in the top 10% by range or with relative error above 20%, adjusts scale and zero point, introduces a temporal multiplier and uses the full-precision network as a reference. Merging scale and offset into the inference quantizer is described. Equation 8 leaves open how a timestep selects the multiplier. The teacher comparison also needs to specify whose incoming trajectory is used.

[Section 4.1](https://openreview.net/pdf?id=lF5U9jTdyq#page=8) and [Table 6](https://openreview.net/pdf?id=lF5U9jTdyq#page=14) clarify that 256 images across 20 times give 5,120 calibration inputs. More reconstruction can hurt. W4A8 DDIM CIFAR-10 FID goes from 4.76 at 20k iterations to 4.02 at 40k and 5.65 at 60k. [Table 4](https://openreview.net/pdf?id=lF5U9jTdyq#page=10) shows W6A6 baseline 9.19, distribution-aware tuning 6.75, temporal tuning 8.10 and combined 4.61. At W8A8 the first alone worsens FID from 3.75 to 3.85 despite the favorable prose. The table lacks the W4A8 ablation discussed in text.

## Why a paired comparison matters

[Reviewer mDZ9](https://openreview.net/forum?id=lF5U9jTdyq&noteId=EHfSNm82kG) questioned Figure 2, selective wins, single-dataset plugin tests, fine-tuned competitors and GPU cost. The [authors](https://openreview.net/forum?id=lF5U9jTdyq&noteId=i3d76GrhZn) explained the choice of FID alone for single-class LSUN and claimed negligible overhead from freezing weights, without a timing breakdown. After the [reviewer maintained the rating](https://openreview.net/forum?id=lF5U9jTdyq&noteId=hr3SDlOKJ3), the [second answer](https://openreview.net/forum?id=lF5U9jTdyq&noteId=WeErk9wwD2) clarified that competitor figures in Tables 1–2 came from publications and only a subset was reproduced for Tables 3 and 5. This changes the interpretation materially. For W4A8 CIFAR-10, TFMQ-DM has FID 4.78 in [Table 1](https://openreview.net/pdf?id=lF5U9jTdyq#page=8) and 7.68 in [Table 5](https://openreview.net/pdf?id=lF5U9jTdyq#page=14). Adding DAQ improves the reproduction to 6.79. The 0.89 within-run gain is smaller than the 2.90 discrepancy between baselines. Both values should accompany the claim.

[Reviewer c5vr](https://openreview.net/forum?id=lF5U9jTdyq&noteId=dXz9n65bGT) asked whether eventual convergence in Figure 1 really implies different optimal stopping points and how the temporal parameter generalizes. The [answer](https://openreview.net/forum?id=lF5U9jTdyq&noteId=xfGySr48YL) identifies different convergence speeds and initialization at one. It gives no mapping for unseen sampling times. Learnability alone cannot establish transfer.

[Reviewer jhNV](https://openreview.net/forum?id=lF5U9jTdyq&noteId=NkGUy1P7Tg) identified precedents for learned offsets, timestep dependence and teacher matching, then proposed a particularly diagnostic stress test. Does the effect persist in one to eight steps, where accumulation has less opportunity? The [authors](https://openreview.net/forum?id=lF5U9jTdyq&noteId=CoMPaAkKhQ) located their contribution in selective tuning and dynamic iterations, with no new few-step or Transformer results.

[Reviewer VC9H](https://openreview.net/forum?id=lF5U9jTdyq&noteId=25xGGm6KvV) sought a mechanism, clearer implementation and device measurements across domains. The [answer](https://openreview.net/forum?id=lF5U9jTdyq&noteId=Va0rhAfgxA) repeats the module imbalance explanation and compatibility claim. No device benchmark resolves it. [Reviewer 4JD3](https://openreview.net/forum?id=lF5U9jTdyq&noteId=I5sQmlfzw1) recommended diagrams, then [acknowledged](https://openreview.net/forum?id=lF5U9jTdyq&noteId=niD2msTvI4) the [promise to revise](https://openreview.net/forum?id=lF5U9jTdyq&noteId=ltc86wMYgU). The [chair](https://openreview.net/forum?id=lF5U9jTdyq&noteId=gVSdEBWyYK) judged the contribution insufficiently distinguished and cited experimental and presentation problems in rejecting.

## A transferable test

Freeze seeds and scheduler. At each time compare teacher and student on the *same* incoming state, then compare free-running trajectories. Repeat with the same total calibration work assigned uniformly, to selected modules, and to random matched modules. If only same-input error improves, claim local reconstruction. Evidence for accumulated-error suppression requires a change in trajectory divergence, ideally with a predictable dependence on chain length.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 4JD3](https://openreview.net/forum?id=lF5U9jTdyq&noteId=I5sQmlfzw1) | 50 | superficial | Suggests explanatory figures and acknowledges the reply. Does not assess any mechanism or competing measurement. |
| [Reviewer VC9H](https://openreview.net/forum?id=lF5U9jTdyq&noteId=25xGGm6KvV) | 50 | mixed | Recognizes that deployment and reconstruction error are distinct. Gives little direction on which configuration could falsify the explanation. |
| [Reviewer mDZ9](https://openreview.net/forum?id=lF5U9jTdyq&noteId=EHfSNm82kG) | 70 | substantive | Pursues competing scores through a second exchange that exposes mixed provenance. The request for another single-class metric is less decisive. |
| [Reviewer c5vr](https://openreview.net/forum?id=lF5U9jTdyq&noteId=dXz9n65bGT) | 70 | substantive | Distinguishes convergence from optimal stopping and identifies an undefined dependence on the schedule. No follow-up test is reported. |
| [Reviewer jhNV](https://openreview.net/forum?id=lF5U9jTdyq&noteId=NkGUy1P7Tg) | 70 | substantive | Connects specific components to prior work and proposes a short-chain intervention on the stated mechanism. Hardware and tuning costs are left open. |

Additional thread records · [Area Chair Zxgh 12](https://openreview.net/forum?id=lF5U9jTdyq&noteId=1Vh8LLobGA)

<!-- checked pages=1-14 reviews=all discussion=all -->
