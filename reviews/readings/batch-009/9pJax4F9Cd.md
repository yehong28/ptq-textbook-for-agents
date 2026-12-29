# Beyond Rotations — AuroOFT for Expressive Quantized Orthogonal Fine-Tuning

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 20 archived author replies, one reviewer follow-up, chair report and decision. HJD3 response part W1.1 is referenced but absent. The revised PDF mentioned in the final summary is absent from this extraction

[Manuscript](https://openreview.net/pdf?id=9pJax4F9Cd#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9pJax4F9Cd) · [Chair](https://openreview.net/forum?id=9pJax4F9Cd&noteId=Dqj3vdTqtS) · [Reject](https://openreview.net/forum?id=9pJax4F9Cd&noteId=RbbNflDWYH)

## Which part of a successful combination earns the credit?

QOFT learns approximate rotations before frozen four-bit projections. AuroOFT adds a parallel low-rank path that can vary its correction with the token, using a gate and nonlinear functions of the projected activation (pp. 4–6). Zeroing the up projection initially recovers QOFT. This also exposes a problem in Remark 2 on p. 16. A varying hidden Jacobian can have no effect on the residual’s input derivative when the output projection is zero. The capacity to change a prediction later is separate from an active correction now.

On Qwen2.5-3B Base, Table 1 (p. 7) gives 34.63 for QLoRA, 42.55 for QOFT and 45.25 for the combined system on the equal-weight mean of six math benchmarks. QOFT already supplies 7.92 points of the 10.62-point margin. Tables 3 and 17 (pp. 9, 20) put the identity control 2.05 points behind the full system on 3B Base, but level or ahead on both smaller instruction-tuned models. At 7B both models lose to QOFT, particularly on AQUA. Table 20 (p. 22) reports 32% higher token latency on 3B-Instruct. The authors [distinguish this Lite profile](https://openreview.net/forum?id=9pJax4F9Cd&noteId=sVcCmfy9sm) from the Enhanced configuration.

## Reconstruct the comparisons, including which runs belong together

[4RWx](https://openreview.net/forum?id=9pJax4F9Cd&noteId=1vjM3Po19S) asks which mistakes orthogonality caused, which disappear with extra linear capacity, and [under what conditions](https://openreview.net/forum?id=9pJax4F9Cd&noteId=RhEAi45JT3) nonlinear corrections earn their keep. The [recovered predictions](https://openreview.net/forum?id=9pJax4F9Cd&noteId=QDke2nlL2Q) for an older 3B-Instruct Lite model show 140 corrections and 102 regressions across 2,226 items. GaoKao contributes 30 versus 14, AMC23 two versus six. These are scored answers. The requested three-way audit of reasoning, formatting and truncation remained [in preparation](https://openreview.net/forum?id=9pJax4F9Cd&noteId=B4C58zv7jI).

[HJD3](https://openreview.net/forum?id=9pJax4F9Cd&noteId=mVLSZYbBIZ) separates three questions. Does adding a branch help? Does the nonlinear basis matter? Why preserve a rotation when the combined function loses the geometry? The [control definition](https://openreview.net/forum?id=9pJax4F9Cd&noteId=L5vqLIvlDm) matters. Replacing the basis leaves RMS normalization and gating, so the branch can still be nonlinear. A plain linear branch changes several ingredients. HJD3 also presses for the missing task cells, execution records and legible exhibits. The authors provide [new integer counts](https://openreview.net/forum?id=9pJax4F9Cd&noteId=EkgBMQ9rlx), [protocol details](https://openreview.net/forum?id=9pJax4F9Cd&noteId=gOgcI1ltzr) and report [figure](https://openreview.net/forum?id=9pJax4F9Cd&noteId=dcaUcE9wDB) and [caption](https://openreview.net/forum?id=9pJax4F9Cd&noteId=elNw6EPB3w) revisions. The reruns double the residual learning rate from Table 6 (p. 13). Keep them separate from the original three seeds (p. 20).

[QPvt](https://openreview.net/forum?id=9pJax4F9Cd&noteId=wOUxCA6RME) grants the consistency checks on 3B Base but questions novelty and scale dependence. The authors [concede](https://openreview.net/forum?id=9pJax4F9Cd&noteId=P05LFomeDG) the structural properties are elementary and [retain the negative results](https://openreview.net/forum?id=9pJax4F9Cd&noteId=HqgSVwGW5m). [QPvt maintains rejection](https://openreview.net/forum?id=9pJax4F9Cd&noteId=4UvlvstZ9X). The subsequent [matched rerun](https://openreview.net/forum?id=9pJax4F9Cd&noteId=m3HXaOdEdB) gives a genuine lead across six tasks at seed 43, 38.83 versus 35.05. On the five tasks available for all three models, however, the displayed scores average 37.68 for QOFT, 41.18 with the basis replaced and 41.74 with Enhanced. That leaves just 0.56 points between the two augmented systems on common support.

## What survives

The [final author summary](https://openreview.net/forum?id=9pJax4F9Cd&noteId=B4C58zv7jI) reports 42.88, 41.39 and 35.28 respectively on 3B-Instruct. It identifies the 39.18 linear-branch result as using LoRA. Its 4.63-point advantage over a branch alone cannot establish a need for orthogonality. The [chair](https://openreview.net/forum?id=9pJax4F9Cd&noteId=Dqj3vdTqtS) rejects on novelty and unresolved attribution, naming 4RWx as unsatisfied. The visible follow-up is by QPvt.

For a future study, cross each starting adapter with absent, plain linear, basis-replaced and full branches. Compare differences **within** each adapter first. The interaction tests whether the nonlinear basis especially helps rotations. A gain over rotations alone leaves that question open.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [4RWx](https://openreview.net/forum?id=9pJax4F9Cd&noteId=1vjM3Po19S) | 70 | substantive | Separates correction of orthogonality failures from added linear capacity and asks when nonlinearity is needed. |
| [QPvt](https://openreview.net/forum?id=9pJax4F9Cd&noteId=wOUxCA6RME) | 60 | substantive | Credits the small-model checks while retaining concerns about scale and significance after the response. |
| [HJD3](https://openreview.net/forum?id=9pJax4F9Cd&noteId=mVLSZYbBIZ) | 70 | substantive | Separates branch capacity, nonlinear basis and the geometric rationale for retaining a rotation. A specific attribution test. |

<!-- checked pages=1-23 reviews=all discussion=all -->
