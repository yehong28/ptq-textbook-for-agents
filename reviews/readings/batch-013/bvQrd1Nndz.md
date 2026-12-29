# QSpan — Training-Aware Low-Rank Quantization Error Compensation for Fully Quantized LoRA Fine-tuning

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 17 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=bvQrd1Nndz#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bvQrd1Nndz) · [Chair](https://openreview.net/forum?id=bvQrd1Nndz&noteId=iWrV4RpuJE) · [Reject](https://openreview.net/forum?id=bvQrd1Nndz&noteId=Gl4hkYdOVc)

## A better adapter and a better training system

QSpan starts from the weight error of a frozen quantized backbone. An adapter with limited rank should recover directions both exposed by inputs and important to training. The authors weight the residual on opposite sides by square roots of damped second moments of quantized gradients and inputs, truncate its singular value decomposition and transform back (pp. 4, 15–16). This exactly minimizes a surrogate for the ideal adapter product. The executed factors undergo further quantization. The fraction of squared singular values left beyond a reference rank sets each layer’s quota (pp. 5–6, Algorithm 1, p. 20). Relative tail size can favor a small, diffuse residual over a large one with a more valuable next direction.

A separate engineering contribution packs projection operands in both branches, shares buffers and recomputes selected attention operations. Accumulation, optimizer updates and other boundaries retain higher precision (pp. 14–15). The distinction becomes central during review.

## Three disputes resolved to different degrees

[e71h](https://openreview.net/forum?id=bvQrd1Nndz&noteId=adRcFfUCak) asks about prior Fisher weighting, omitted first-order loss variation and unequal parameter budgets. The [new bound](https://openreview.net/forum?id=bvQrd1Nndz&noteId=RlEfFyyuQZ) retains the linear term using a dual norm and assumes curvature domination for a smooth loss. Its constants may be loose. This protects a surrogate argument without demonstrating candidate loss rankings.

Moving one rank into wider projections costs more parameters. The authors add [Fisher and activation-only controls](https://openreview.net/forum?id=bvQrd1Nndz&noteId=oQ0FDNHksy) and a variant matching uniform LoRA’s parameter count. [Qwen3 commonsense](https://openreview.net/forum?id=bvQrd1Nndz&noteId=ee12k8sRcf) drops from 83.90 at 77.30M parameters to 83.77 at 66.06M, still ahead of activation-only RA-EoRA at 83.40 with 69.05M. [Gemma](https://openreview.net/forum?id=bvQrd1Nndz&noteId=i5xLpLv0in) actually improves from 74.07 to 74.17. The [summary](https://openreview.net/forum?id=bvQrd1Nndz&noteId=6JniZ6kerM) acknowledges missing repeated runs for these controls. A [clarification](https://openreview.net/forum?id=bvQrd1Nndz&noteId=Dh2nNSoE3U) defines the randomized gradient basis, scaling and damping.

After a [second audit](https://openreview.net/forum?id=bvQrd1Nndz&noteId=FopsrhcpoN), the authors [narrow the budget claim](https://openreview.net/forum?id=bvQrd1Nndz&noteId=APo1DDluzy) and [compare quantized with BF16 calibration gradients](https://openreview.net/forum?id=bvQrd1Nndz&noteId=Nw2xdvyZGI). At fixed rank Qwen3 gains 0.03 and Qwen3.5 loses 0.04. With allocation the gains are 0.58 and 0.36. The authors also correct the reference-gradient notation on pp. 5 and 21. The [reviewer](https://openreview.net/forum?id=bvQrd1Nndz&noteId=6LmiDntpPx) accepts these controls but retains concerns about novelty and unmatched personalization budgets.

[FEv9](https://openreview.net/forum?id=bvQrd1Nndz&noteId=fwCrNzR81a) asks about uncertainty and calibration. [Five seeds](https://openreview.net/forum?id=bvQrd1Nndz&noteId=zFqOv7jFOz) favor original QSpan over EoRA on Qwen3, 83.86 ± 0.26 versus 83.32 ± 0.19. They also replicate better subject fidelity with worse text alignment on FLUX.2, correcting the broad claim on p. 22. [Setup](https://openreview.net/forum?id=bvQrd1Nndz&noteId=IVIY9U1I5U) takes 10.1 seconds and 38.2 GB on Qwen3, exceeding the 27.375 GB training peak in Table 11. [Changing sample count](https://openreview.net/forum?id=bvQrd1Nndz&noteId=Y817dWawto) leaves the ordering intact. The [reviewer](https://openreview.net/forum?id=bvQrd1Nndz&noteId=0HBsReCSIu) and [authors](https://openreview.net/forum?id=bvQrd1Nndz&noteId=iF3Jc3fqjD) leave source sensitivity and fidelity-matched comparisons open.

[HkBM](https://openreview.net/forum?id=bvQrd1Nndz&noteId=3aw5KmqmZb) requests checkpointed baselines and longer inputs. The [response](https://openreview.net/forum?id=bvQrd1Nndz&noteId=2CHd8X0B7t) adds [B200 timings](https://openreview.net/forum?id=bvQrd1Nndz&noteId=HBoUFZBElK), [HotpotQA](https://openreview.net/forum?id=bvQrd1Nndz&noteId=hCWHVXc8Wu) and [implementation details](https://openreview.net/forum?id=bvQrd1Nndz&noteId=K93FdMwxu5). After [follow-up](https://openreview.net/forum?id=bvQrd1Nndz&noteId=mhQ7E96HiB), the [clarification](https://openreview.net/forum?id=bvQrd1Nndz&noteId=dKeKgreW0U) separates QSpan’s 23.247 GB and 0.62 seconds per Llama update from checkpointed NF4/BF16’s 20.42 GB and 1.40 seconds. Uniform NVFP4 already achieves 0.62. Only 6% of examples span 2K–4K tokens. Padding measures execution cost better than long-input accuracy. The [reviewer](https://openreview.net/forum?id=bvQrd1Nndz&noteId=r4gjZumPsw) moves from 2 to 3 for the pipeline.

## What survives

The [chair](https://openreview.net/forum?id=bvQrd1Nndz&noteId=iWrV4RpuJE) credits the system and cites limited methodological novelty and gains in the [rejection](https://openreview.net/forum?id=bvQrd1Nndz&noteId=Gl4hkYdOVc). To isolate the remaining idea, swap calibration gradients separately in initialization and allocation under fixed parameter counts, then repeat those very runs across seeds. Evidence for repeatability and evidence for equal capacity currently come from different comparisons.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [e71h](https://openreview.net/forum?id=bvQrd1Nndz&noteId=adRcFfUCak) | 70 | substantive | Checks the missing linear term and unequal parameter budgets and distinguishes those fixes from evidence of novelty. |
| [HkBM](https://openreview.net/forum?id=bvQrd1Nndz&noteId=3aw5KmqmZb) | 80 | substantive | Rechecks checkpointed timing and longer inputs through multiple replies, marking exactly which concern changed the score. |
| [FEv9](https://openreview.net/forum?id=bvQrd1Nndz&noteId=fwCrNzR81a) | 70 | substantive | Checks small margins against newly reported seeds and preserves a separate reservation about generality. |

<!-- checked pages=1-23 reviews=all discussion=all -->
