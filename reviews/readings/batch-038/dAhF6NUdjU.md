# CARE-VLA — Capacity Allocation via Response Evaluation for 1-Bit VLA Quantization

Coverage | Paper: pp. 1–30, all extracted text including references, through Appendix F. The referenced first part of the rebuttal is missing from this discussion snapshot | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · dAhF6NUdjU](https://openreview.net/pdf?id=dAhF6NUdjU) · [Reject](https://openreview.net/forum?id=dAhF6NUdjU&noteId=uOaB0HcuBC)

## The unit of sensitivity is a proposed change

A sensitive region deserves an extra bit only if its available reconstruction removes consequential errors. CARE-VLA fixes two trellis reconstructions per stripe of 16 output rows. [Appendix B.1](https://openreview.net/pdf?id=dAhF6NUdjU#page=16) makes clear that the higher-rate path is selected separately. It need not improve a lower-rate path in every direction. [Eqs. 4–9](https://openreview.net/pdf?id=dAhF6NUdjU#page=4) score the difference in candidate error through component responses, estimate scales by changing one component's rate with all others at full precision, shrink scale ratios and allocate by positive gain per bit. The later search checks complete policies on separate contexts and uses held-out contexts to select how many exchanges to keep [§C.3](https://openreview.net/pdf?id=dAhF6NUdjU#page=20).

The [unbiased identity](https://openreview.net/pdf?id=dAhF6NUdjU#page=13) precedes removal of token and block interactions. The [dual certificate](https://openreview.net/pdf?id=dAhF6NUdjU#page=18) applies to a frozen additive surrogate on one instance. Neither proves optimal action fidelity. [Table 27](https://openreview.net/pdf?id=dAhF6NUdjU#page=28) offers a revealing diagnostic. The proxy's rank correlation with success falls from 0.800 over nine configurations to 0.371 among the six from calibration onward. A proxy that separates broken from competent models may do little to choose among finalists.

## Where the evidence is strongest

[9XFc](https://openreview.net/forum?id=dAhF6NUdjU&noteId=VBgjVpRawk) credits the fixed candidates but reconstructs exactly what each control preserves. On π₀.₅, [Table 3](https://openreview.net/pdf?id=dAhF6NUdjU#page=8) shows calibrated local scoring at 62.2% versus native response at 91.1%. Even uniform one-bit gets 64.0%. The [shuffle](https://openreview.net/pdf?id=dAhF6NUdjU#page=23) preserves component capacity and bytes but can move bits between matrices. Its 65.9% shows identity matters somewhere inside components. Test prior action-based scores on this bank and shuffle **within each matrix** to isolate finer selection. [Table 16](https://openreview.net/pdf?id=dAhF6NUdjU#page=24) does fix matrix quotas for an isotropic comparator, a different control.

Direction alone adds much less. [Tables 20–21](https://openreview.net/pdf?id=dAhF6NUdjU#page=26) favor isotropic scoring numerically at quarter and half extra capacity. [Table 22](https://openreview.net/pdf?id=dAhF6NUdjU#page=27) includes zero at both and favors native response at the full target, where a separate matched closed-loop comparison gives +1.05 points [0.65, 2.95]. The intervals describe fixed policies. The reviewer also asks why Long changes from 77.2 to 79.0 between banks, how local allocation can underperform uniform, why adapted QVLA scores zero, and for seeds, rates, timing and transfer. The [available answer](https://openreview.net/forum?id=dAhF6NUdjU&noteId=Q8KiAKIMQf) refers to another part absent here. [No further questions](https://openreview.net/forum?id=dAhF6NUdjU&noteId=0kZTOssAOD) and the [acknowledgment](https://openreview.net/forum?id=dAhF6NUdjU&noteId=PtRBiC35jY) establish neither a score change nor a resolution of those missing controls.

## Deployment changes the comparison

[81Yw](https://openreview.net/forum?id=dAhF6NUdjU&noteId=jqwVW6Pfsk) asks why complex correction buys only 0.3 points while Spatial falls 97.6 to 96.8, seeks results on other architectures and asks for lightweight alternatives. [S7YQ](https://openreview.net/forum?id=dAhF6NUdjU&noteId=6WrN1OJpvJ) seeks matched HB-VLA budgets, edge energy, transfer and real hardware. Both catch the [OpenVLA-OFT Long reversal](https://openreview.net/pdf?id=dAhF6NUdjU#page=7), 76.2 versus HB-VLA's 85.8. The available reply says HB-VLA was taken from the literature. The gap's cause is open.

The [reported additions](https://openreview.net/forum?id=dAhF6NUdjU&noteId=Q8KiAKIMQf) change four interpretations.

- Final linear storage is 388,425,201 bytes, 1.09988 BPW, conventionally **1.10**. This exceeds the reported static comparison cap by 70,954 bytes. Reconcile the two budgets before treating the final correction as byte-identical.
- The complete model compresses 3.79× versus 14.5× for the linear subset. Desktop 2.09× compares custom kernels and CUDA Graph against eager BF16.
- Jetson median latency drops 367 to 235 ms. Franka success is 44/60 versus 48/60 for full precision.
- Outside-simulator calibration lowers CogACT VM/VA from 69.7/53.2 to 62.4/43.4. Equal trajectory and context counts are unspecified.

The [chair](https://openreview.net/forum?id=dAhF6NUdjU&noteId=WOVMFpIoFT) still wants more robot trials and reproducibility detail. [Authors](https://openreview.net/pdf?id=dAhF6NUdjU#page=10) report no AI use. Retain the case as a hierarchy of tested effects. The large response-versus-local gain, small direction benefit and uncertain marginal value of refinement deserve different confidence.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 81Yw](https://openreview.net/forum?id=dAhF6NUdjU&noteId=jqwVW6Pfsk) | 60 | substantive | Contrasts average improvement with a specific suite regression and requests evidence across architectures. Does not quantify whether the small difference is resolved. |
| [Reviewer 9XFc](https://openreview.net/forum?id=dAhF6NUdjU&noteId=VBgjVpRawk) | 70 | substantive | Separates matrix from stripe effects and checks discrepant banks, serialized sizes and timing. The final acknowledgment does not explain which concerns changed. |
| [Reviewer S7YQ](https://openreview.net/forum?id=dAhF6NUdjU&noteId=6WrN1OJpvJ) | 60 | substantive | Checks scope of the compression denominator and Long reversal and asks for transfer and hardware. No follow-up assesses the new results. |

Additional thread records · [Authors 5](https://openreview.net/forum?id=dAhF6NUdjU&noteId=lbQHaRAm3u) · [Authors 6](https://openreview.net/forum?id=dAhF6NUdjU&noteId=hV2NvpXXtZ) · [Authors 7](https://openreview.net/forum?id=dAhF6NUdjU&noteId=l7AsWOwDnw)

<!-- checked pages=1-30 reviews=all discussion=all -->
