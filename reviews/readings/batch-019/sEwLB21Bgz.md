# DISTRIQUANT: BEYOND RECONSTRUCTION FOR ROBUST BINARY LLMS
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=sEwLB21Bgz) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=sEwLB21Bgz&noteId=toNtjEGcyH)

## Which directions survive a new distribution?

[Equations 1–4](https://openreview.net/pdf?id=sEwLB21Bgz#page=3) expose a calibration preference in mean square reconstruction. Apart from the mean term, the penalty for weight error along an input eigenvector scales with its eigenvalue. Relative enrichment measures how that direction's variance share changes from C4 to math or code. Survival compares the quantized and floating variance shares on the same distribution. A small share can grow by a large multiple. Neither ratio measures task utility directly.

[Sections 4–5](https://openreview.net/pdf?id=sEwLB21Bgz#page=5) use projected outputs in a different basis. A fixed rank-128 random projection and separate covariance whitening score candidate splits along a Hessian-based column ranking. Hierarchical splitting produces four masks with extra binary components for salient weights. Effective budgets reach 1.08 or 1.11 bits in [Table 1](https://openreview.net/pdf?id=sEwLB21Bgz#page=7). [Figure 3a](https://openreview.net/pdf?id=sEwLB21Bgz#page=8) correlates enriched-direction preservation with shifted reconstruction using disjoint subsets and **80%** of columns quantized at the chosen layer. [Table 3](https://openreview.net/pdf?id=sEwLB21Bgz#page=9) raises Qwen3 GSM8K from 14.18 to 39.65 with ARB-RC plus this allocation. [Appendix A](https://openreview.net/pdf?id=sEwLB21Bgz#page=13) gives 1.5 vs 1 hour offline and Table 5 reports CPU throughput. The authors disclose AI support for implementation, language and visualization on p.10.

## What survives the counterexample?

- [Fudj](https://openreview.net/forum?id=sEwLB21Bgz&noteId=ZFURqPWylp) supplies a falsifying case. Rescale one principal component while keeping its token pattern. Independent ideal whitening cancels that change even as variance shares move. Proposition 1 on [p.6](https://openreview.net/pdf?id=sEwLB21Bgz#page=6) bounds survival deviation for **shared** FP whitening with global rescaling. [Authors](https://openreview.net/forum?id=sEwLB21Bgz&noteId=RlGXqblUts) concede the surrogate gap. Matching candidates and budgets, the reported eight-task means are 54.60 for CBA, 51.73 for unwhitened alignment, 51.46 for shared FP whitening, 50.28 diagonal and 47.04 CKA. Thus unwhitened alignment already slightly exceeds the theoretically motivated comparator. [Three seeds](https://openreview.net/forum?id=sEwLB21Bgz&noteId=RQnCtnbhrD) reinforce gains across C4 and WikiText calibration on both Llama and Qwen. The unusual Llama2 PTB spread remains untested by those two models.
- [DWLy](https://openreview.net/forum?id=sEwLB21Bgz&noteId=1wlHRNfIZr) requested downstream linkage, larger models and separation of input and projected directions. [Authors](https://openreview.net/forum?id=sEwLB21Bgz&noteId=3N7V2I3tuO) supply OPT-30B C4 13.36 → 12.75 and correlations between survival deviation and final MMLU accuracy of −0.630 in the highest enrichment group vs −0.401 and −0.425 elsewhere. Revised Figures 4–5 cited there are absent from the archived submission. The coefficients are reportable, their sampling uncertainty remains unknown.
- [U9G8](https://openreview.net/forum?id=sEwLB21Bgz&noteId=kywoDqclVU) requested mask and token sweeps and direct surrogate agreement. [Authors](https://openreview.net/forum?id=sEwLB21Bgz&noteId=poBTopT7pX) show OPT gains down to 32 sequences and separately 1.04 bits. The 128-sequence results differ slightly from Table 7, so avoid pooling them. [Follow-up](https://openreview.net/forum?id=sEwLB21Bgz&noteId=OJRi1h2nru) accepts the robustness checks while retaining the narrow MMLU caveat.

The [chair](https://openreview.net/forum?id=sEwLB21Bgz&noteId=JUPgY2fYqs) recommends acceptance with all three ratings steady at 3. Preserve the empirical selector and the counterexample together. To isolate mechanism, pair fully quantized candidates at equal C4 error and cost, then test whether enriched-direction preservation predicts additional shifted accuracy beyond preservation in matched low-enrichment bins.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [DWLy](https://openreview.net/forum?id=sEwLB21Bgz&noteId=1wlHRNfIZr) | 70 | substantive | Distinguishes the two bases and uses the weaker theorem-linked ablation to challenge attribution. Requested scale evidence covers one larger model. |
| [Fudj](https://openreview.net/forum?id=sEwLB21Bgz&noteId=ZFURqPWylp) | 70 | substantive | Constructs an explicit failure of separate whitening and specifies simpler matched controls. The causal explanation remains open. |
| [U9G8](https://openreview.net/forum?id=sEwLB21Bgz&noteId=kywoDqclVU) | 70 | substantive | Reassesses the added sensitivity sweeps while isolating the narrow MMLU validation. No independent shift experiment. |

<!-- checked pages=1-15 reviews=all discussion=all -->
