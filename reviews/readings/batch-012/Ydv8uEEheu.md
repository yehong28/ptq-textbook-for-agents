# Layer-wise Sensitivity-aware Sparsity Allocation for Efficient LLM Inference

Coverage | Paper: pp. 1–43, all extracted text including references and appendices. The later marked revision mentioned in discussion is outside this copy | Reviews: 3/3 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Ydv8uEEheu](https://openreview.net/pdf?id=Ydv8uEEheu) · [Reject](https://openreview.net/forum?id=Ydv8uEEheu&noteId=PN7AtQPtuE)

## Separate the allocator, the guarantee and the deployment

ASAF asks where an already quantized model can shed compute within a quality budget. For each consecutive run of layers and 29 rates from 1% through 15%, it stores nominal FLOPs and the perplexity change from pruning just that run on 640 WikiText-2 windows. A coarse pass picks the group count and rate intervals. A second pass jointly picks boundaries and rates with an additive budget. See [Algorithms 1–2, pp. 4–6](https://openreview.net/pdf?id=Ydv8uEEheu#page=4) and [Algorithm 5 and Eq. A17, p. 29](https://openreview.net/pdf?id=Ydv8uEEheu#page=29).

On Llama-2-7B the paper reports QuaRot to ASAF perplexity 6.10 to 6.14 and six-task average 65.64 to 65.01 [Tables 1–2, p. 6](https://openreview.net/pdf?id=Ydv8uEEheu#page=6). The 3.63× over FP16 is one 70B block at prefill, where QuaRot achieves 3.36×. End-to-end gains of 1.2–3.5% concern 7B and 13B [Tables 3–4 and §5.3, p. 7](https://openreview.net/pdf?id=Ydv8uEEheu#page=7). The [general reply](https://openreview.net/forum?id=Ydv8uEEheu&noteId=bB0Xlwyo46) describes a different revision. Its tables and marked pages extend beyond this 43-page copy. Keep the revised figures separate.

## Three routes to the same score

* [6Z6g](https://openreview.net/forum?id=Ydv8uEEheu&noteId=oaIonyWKf5) valued the objective but challenged consecutive grouping, absent matched alternatives, feasible partitions, interactions and how magnitude pruning shrinks dense GEMMs. The [allocation reply](https://openreview.net/forum?id=Ydv8uEEheu&noteId=BT7l77MTGA) reports 7B FLOP fractions 0.9269 for ASAF, 0.9408 per layer and 0.9542 greedy. Full-grid single-stage DP edges ASAF on FLOPs (0.9261), test degradation (0.79% versus 0.82%) and accuracy (65.10 versus 65.08). Dropping group count gives an estimated 2.970 million transitions versus 2.942 million for ASAF, eliminating nearly all the claimed search advantage. Adding ASAF to SpinQuant demonstrates portability while leaving the joint compression frontier open. The [continuation](https://openreview.net/forum?id=Ydv8uEEheu&noteId=Pga8djDGNP) specifies 128-input-channel blocks and reports joint versus summed calibration degradation of 0.986% versus 0.995%. [6Z6g raised to 2](https://openreview.net/forum?id=Ydv8uEEheu&noteId=hwrKBCoyIP), the archived rating. [Authors acknowledged](https://openreview.net/forum?id=Ydv8uEEheu&noteId=3GznOgq5SK).
* [wAi4](https://openreview.net/forum?id=Ydv8uEEheu&noteId=je5Zs268pi) credited direct sensitivity measurement and wanted matched sparsity, BESA, transfer, decode and actual cost. Contrary to the memory-only characterization, [Table A6, p. 38](https://openreview.net/pdf?id=Ydv8uEEheu#page=38) includes Llama-3 accuracy. The [reply](https://openreview.net/forum?id=Ydv8uEEheu&noteId=moVOnwYlPH) improves on [Table A7, p. 39](https://openreview.net/pdf?id=Ydv8uEEheu#page=39) by matching on ASAF's own groups. At 7.5% uniform versus 7.3% adaptive, test perplexity increases 1.21% versus 0.82%. Replacing WikiText tabulation with C4 retains 0.82%. A per-layer DP leaves BESA untested. Revised end-to-end gains of 0.7–1.5% are modeled with unchanged decode, where gathers may offset smaller reads. [Cost estimates](https://openreview.net/forum?id=Ydv8uEEheu&noteId=vOPlGHFit1) and [closing response](https://openreview.net/forum?id=Ydv8uEEheu&noteId=lKHKsuuuFt) drew no archived reviewer verdict.
* [rauB](https://openreview.net/forum?id=Ydv8uEEheu&noteId=d6Sm86uS3l) found a clear design but asked if the benefit survives long reasoning, routed experts and profiling. The [reply](https://openreview.net/forum?id=Ydv8uEEheu&noteId=oyX0OBdwWZ) adds Mixtral prefill at 1.034× and MATH-500 down 0.40 points within 4,096 total tokens, short of the requested generation lengths. [rauB held](https://openreview.net/forum?id=Ydv8uEEheu&noteId=Amx1tSFtNn) because the incremental benefit remained small. [Authors restated constrained FLOPs](https://openreview.net/forum?id=Ydv8uEEheu&noteId=irdqLKnqI6). The [chair](https://openreview.net/forum?id=Ydv8uEEheu&noteId=bZ6RsbS2Ot) recognized innovation and rejected on deployment value.

## What to carry into another search project

First enumerate a tiny model. [Page 36](https://openreview.net/pdf?id=Ydv8uEEheu#page=36) gives two budget units and about eight groups. [Page 6](https://openreview.net/pdf?id=Ydv8uEEheu#page=6) rounds each positive cost up, so with nonnegative costs at most two groups can incur a positive charge. [Eq. A17](https://openreview.net/pdf?id=Ydv8uEEheu#page=29) uses absolute perplexity while the budget is reported in percent. Demand a worked trace with units, rounding and coverage. A layer index in the fine pass cannot recover options excluded upstream. Joint checks on four chosen schedules support those points only.

Then price the gain. The [authors estimate](https://openreview.net/forum?id=Ydv8uEEheu&noteId=vOPlGHFit1) 1,115 GPU-hours just for 7B sensitivity forward passes at an assumed 70 TFLOP/s. With their [modeled 7B speedups](https://openreview.net/forum?id=Ydv8uEEheu&noteId=moVOnwYlPH) of 1.007–1.009, equivalent GPU cost and equal quality utility, break-even baseline service time is 1,115 divided by (1−1/S), roughly 125,000–160,000 GPU-hours. Measure the gather, end-to-end time and reuse volume before refining the DP.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [6Z6g](https://openreview.net/forum?id=Ydv8uEEheu&noteId=oaIonyWKf5) | 70 | substantive | Computes the incremental gain over QuaRot and asks for alternate allocators on the same partitions before reassessing. |
| [rauB](https://openreview.net/forum?id=Ydv8uEEheu&noteId=d6Sm86uS3l) | 70 | substantive | Returns to the speed and quality trade after the MoE prefill result. Distinguishes incremental acceleration from the headline. |
| [wAi4](https://openreview.net/forum?id=Ydv8uEEheu&noteId=je5Zs268pi) | 70 | mixed | Separates block from whole-system gains and requests a matched sparsity allocator. The memory-only characterization is too broad. |

<!-- checked pages=1-43 reviews=all discussion=all -->
