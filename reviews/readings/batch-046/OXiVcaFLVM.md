# UniSpike — Boosting the Performance of Spiking Neural Network with Hybrid Training

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix A3. Several diagram labels are garbled. The chair mentions a fourth reviewer without an archived report | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · OXiVcaFLVM](https://openreview.net/pdf?id=OXiVcaFLVM) · [Reject](https://openreview.net/forum?id=OXiVcaFLVM&noteId=YIHB6VdP0D)

## Which checkpoint earns the comparison

The design goal is an accurate spiking transformer that can produce a result at each tick with mostly additions. Train an ANN from the outset with clipped affine substitutes for normalization, attention softmax and GeLU. Quantize activations with a constrained scale. Convert to bipolar integrate-and-fire neurons with spike tracers, then optimize through time [Figure 1, p. 3](https://openreview.net/pdf?id=OXiVcaFLVM#page=3), [Eqs. 5–9](https://openreview.net/pdf?id=OXiVcaFLVM#page=4), [§4.3](https://openreview.net/pdf?id=OXiVcaFLVM#page=6). The claimed correspondence is between a **quantized substitute and accumulated spikes** under conditions. A clipped attention entry does not normalize a row. Equality to the original operator or accurate inference at a fixed four ticks needs separate evidence.

[Table 2, p. 7](https://openreview.net/pdf?id=OXiVcaFLVM#page=7) and the [conversion response](https://openreview.net/forum?id=OXiVcaFLVM&noteId=cXfCyb6WJu) give a particularly useful sequence on ImageNet. The ANN gets 83.30%, the activation-quantized ANN 81.63%, the converted SNN at four steps 62.22%, and the fine-tuned SNN 80.83%. The last stage rescues 18.61 points. The final score varies slightly across the abstract, body and table. [Figure 7 discussion, p. 9](https://openreview.net/pdf?id=OXiVcaFLVM#page=9) reports two-step accuracy improving from 16.2 to 73.8 while sixteen-step accuracy falls from 82.0 to 78.7. The method specializes to a latency budget.

## What survives the reviews

- [XRYA, 6](https://openreview.net/forum?id=OXiVcaFLVM&noteId=MqbWIEdews) spots the wrong SDFormer V2 shortcut and asks why pay for hybrid training when asynchronous hardware could run E-SpikeFormer. Authors [correct the shortcut to MS](https://openreview.net/forum?id=OXiVcaFLVM&noteId=wlDP8Rz2xY), [distinguish early output from throughput](https://openreview.net/forum?id=OXiVcaFLVM&noteId=ouwkxAlVn1) and [identify the modified Swin family](https://openreview.net/forum?id=OXiVcaFLVM&noteId=q3XoR9hfQr). A causal stream can require predictions before future events arrive. That justifies the constraint. The DAVIS examples on [p. 8](https://openreview.net/pdf?id=OXiVcaFLVM#page=8) leave a deployed stopping policy and its error rate open.
- [h7XN, 2](https://openreview.net/forum?id=OXiVcaFLVM&noteId=F1phUHWHWB) questions 620 epochs, conversion loss, operator novelty, the baseline normalization and charging residual streams as multiplies. [Table A2](https://openreview.net/pdf?id=OXiVcaFLVM#page=15) specifies 300 + 40 + 10 epochs for ImageNet. The 620 total belongs to [CIFAR10-DVS](https://openreview.net/pdf?id=OXiVcaFLVM#page=16). [Rebuttal Tables R2.1–2](https://openreview.net/forum?id=OXiVcaFLVM&noteId=3UyBsv1D5Y) show 65 hours on eight GPUs compared to 70.36 for a normalization/softmax variant. At hour 30 the plotted model is still an ANN. [R2.3–4](https://openreview.net/forum?id=OXiVcaFLVM&noteId=cXfCyb6WJu) report a larger ECMT loss than the reviewer cites for the selected four-step transformer, and 18 versus 15.13 mJ for a lower-accuracy QKFormer. [R2.5–6](https://openreview.net/forum?id=OXiVcaFLVM&noteId=6TO2RRUoKF) instead count events for a **65M** QKFormer vs 66.5M UniFormer, 44.17 versus 19.97 GACs. Residual values can exceed one but hardware may process repeated additions. Publish both cost models for the very same checkpoints. [The design defense](https://openreview.net/forum?id=OXiVcaFLVM&noteId=kHbEasaZUS) supports a joint architecture/training contribution and [the normalization correction](https://openreview.net/forum?id=OXiVcaFLVM&noteId=V9iipMZ89L) is conceded.
- [f9dh, 6](https://openreview.net/forum?id=OXiVcaFLVM&noteId=cOonsAtKaZ) distinguishes the trainable ANN substitute from ST-BIF and requests equal ticks on CIFAR. [The initialization response](https://openreview.net/forum?id=OXiVcaFLVM&noteId=3MkEE9owba) clarifies gradient access. [At four steps](https://openreview.net/forum?id=OXiVcaFLVM&noteId=uGoc4ew9q3), gains over QKFormer persist at 0.26 and 0.68 points, smaller than the six-versus-four comparison. This is a successful matched check, with uncertainty still unreported.

## Audit the decision record

[The author summary](https://openreview.net/forum?id=OXiVcaFLVM&noteId=XdhyYv6GuN) reports revisions. [The chair](https://openreview.net/forum?id=OXiVcaFLVM&noteId=j5gmKY26fm) rejects over efficiency, novelty and apparent table conflicts, but treats the 30-hour ANN as the finished artifact and describes broad reviewer opposition despite two sixes and one two. It also mentions a formatting objection from ZHzt. No such official report appears among these archived notes. Keep that claim chair-only. Appendix A1 [p. 14](https://openreview.net/pdf?id=OXiVcaFLVM#page=14) describes a normal surrogate while §4.3 specifies sigmoid. Reproduction requires resolving this too.

Compare time to the **first deployable checkpoint** reaching the target at fixed ticks. Report conversion gap, training GPU-hours, test-time event counts and energy on the chosen device independently. None substitutes for the others.

[Appendix A3](https://openreview.net/pdf?id=OXiVcaFLVM#page=16) discloses LLM help with grammar and spelling.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer XRYA](https://openreview.net/forum?id=OXiVcaFLVM&noteId=MqbWIEdews) | 60 | substantive | Catches a specific baseline shortcut and considers real asynchronous hardware. The architecture question is partly answered in the paper. |
| [Reviewer h7XN](https://openreview.net/forum?id=OXiVcaFLVM&noteId=F1phUHWHWB) | 70 | substantive | Identifies a real choice in pricing residual spikes, checks baseline normalization and requests source-to-target losses. Misapplies the 620-epoch total if intended for ImageNet. |
| [Reviewer f9dh](https://openreview.net/forum?id=OXiVcaFLVM&noteId=cOonsAtKaZ) | 60 | substantive | Requests a precise equal-tick experiment that materially changes the size of the reported advantage. The wider efficiency claim goes unchecked. |

<!-- checked pages=1-16 reviews=all discussion=all -->
