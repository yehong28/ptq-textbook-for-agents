# QCache-VLA — Quantization and Diffusion Cache for Efficient Vision-Language-Action Policy Inference

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=RIg5yH0tIs#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=RIg5yH0tIs) · [Chair](https://openreview.net/forum?id=RIg5yH0tIs&noteId=vQfgApaneU) · [Accept](https://openreview.net/forum?id=RIg5yH0tIs&noteId=8xe86HYaYt)

## What if the adaptive rule always makes the same choice?

QCache-VLA tackles two costs in a robot policy. In the vision-language backbone, random projections estimate how quantization changes predicted velocity. This ranks smoothing candidates without building the downstream Jacobian. Separate image and text activation statistics guide weight reconstruction (Eqs. 2–14, pp. 4–5). The action expert gets ordinary smoothing and GPTQ reconstruction (p. 13). At each denoising step, its first layer supplies a residual. If little has changed, the model reuses the cached deep residual, scaled by the ratio of consecutive shallow residual norms (pp. 6–7, Algorithm 3 on p. 17).

The first and last steps always run the full expert. Table 3(b) on p. 9 reports 2.0 full evaluations at the default threshold. The minimum possible average tells a reader something stronger than the success rate. There is almost no room for the gate to be making input-dependent decisions.

## Where the credit moved

[Unx3](https://openreview.net/forum?id=RIg5yH0tIs&noteId=IhapeCe2Fc) asks for the rejection rate, the same checkpoint across caches and the same candidate set across losses. The [authors](https://openreview.net/forum?id=RIg5yH0tIs&noteId=n1lHNlgZVz) confirm effectively zero intermediate rejections by default, versus 37.81% on π0.5 at threshold 0.2. [Matched W8A8 on GR00T](https://openreview.net/forum?id=RIg5yH0tIs&noteId=hLSeD19ssg) gives 93.10% success against DiCache’s 93.05%. This cannot explain the huge RoboTwin gap in Table 5 (p. 18), where checkpoint quantization differs. With [identical candidates](https://openreview.net/forum?id=RIg5yH0tIs&noteId=iIxVXC4GeL), action-aware selection reduces final-action MSE by 8.68% relative to block MSE and raises LIBERO-Long success from 91.8% to 92.4%.

[GKU5](https://openreview.net/forum?id=RIg5yH0tIs&noteId=dYNmvlbuOI) questions memory arithmetic, coverage, QVLA and direct two-step sampling. The [memory control](https://openreview.net/forum?id=RIg5yH0tIs&noteId=A0CN6Wzc7h) reveals FP32 baseline storage with BF16 autocast. Holding Triton fixed, changing FP16 to INT8 saves 1.92 GiB of peak allocation. Figure 4’s 37% reduction (p. 6) bundles other changes. The [four-step architecture](https://openreview.net/forum?id=RIg5yH0tIs&noteId=BoWgWAjMyg) and [QVLA comparison](https://openreview.net/forum?id=RIg5yH0tIs&noteId=cX5nancajP) help persuade [GKU5](https://openreview.net/forum?id=RIg5yH0tIs&noteId=pC7DlzNvdF) to raise the rating, retaining concerns about variability and direct sampling.

[ujSu](https://openreview.net/forum?id=RIg5yH0tIs&noteId=MbfM58FGpK) asks which backend produced the success rates. [Actual INT8](https://openreview.net/forum?id=RIg5yH0tIs&noteId=pzezbwSib9) reaches 96.5% LIBERO versus 96.6% simulated and ran the small physical trials. [Two full evaluations](https://openreview.net/forum?id=RIg5yH0tIs&noteId=Hn6cSgH4US) still involve ten integration steps on π0.5. After [initial controls](https://openreview.net/forum?id=RIg5yH0tIs&noteId=iHF7QL3zWq), the [reviewer](https://openreview.net/forum?id=RIg5yH0tIs&noteId=gc7476rQUY) asks to change only the scale factor. [Table R8](https://openreview.net/forum?id=RIg5yH0tIs&noteId=hVUmDpNcIO) fixes checkpoint, schedule and cache operations. Rescaling alone raises RoboTwin success from 73.0% to 78.3% easy and 51.7% to 54.0% hard.

## What survived acceptance

The [same-backend comparison](https://openreview.net/forum?id=RIg5yH0tIs&noteId=00cPhjmgCG) gives 46.67 ms for ten full steps and 37.76 ms with reuse. Direct two-step sampling takes 36.75 ms, with corresponding success unreported. The 168-to-38 ms whole-system comparison answers a different question. The [chair](https://openreview.net/forum?id=RIg5yH0tIs&noteId=vQfgApaneU) credits rescaling and candidate selection while leaving gating unresolved. Test gating where it actually switches, against a fixed schedule spending equal time. Measure how often it identifies the particular steps where recomputation prevents a downstream error.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Unx3](https://openreview.net/forum?id=RIg5yH0tIs&noteId=IhapeCe2Fc) | 70 | substantive | Identifies three separable comparisons, including whether the nominal rejection mechanism ever fires. |
| [ujSu](https://openreview.net/forum?id=RIg5yH0tIs&noteId=MbfM58FGpK) | 70 | substantive | Asks which backend supplied the success rates and revisits the remaining attribution problem after an actual INT8 result. |
| [GKU5](https://openreview.net/forum?id=RIg5yH0tIs&noteId=dYNmvlbuOI) | 70 | substantive | Questions the memory denominator and follows the precision correction through to a qualification of the claims. |

<!-- checked pages=1-24 reviews=all discussion=all -->
