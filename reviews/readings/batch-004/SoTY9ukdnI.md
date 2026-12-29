# ARSO · Can the order of familiar operations be the contribution?

ICLR 2027 · [Submission](https://openreview.net/pdf?id=SoTY9ukdnI#page=1)

A standard affine representation can keep its packed format even when the real scale used for reconstruction differs from the scale that generated the codes. This paper asks how much accuracy remains recoverable inside that constraint. The authors claim **one discrete pass**. They solve continuous systems repeatedly.

## Which variables are free at each step?

* [Equation 11](https://openreview.net/pdf?id=SoTY9ukdnI#page=4) is least squares in the group scales for fixed centered integer codes. Each column of the design matrix is the calibration output of one coded group. Correlated group outputs couple the scales. The ridge used in practice changes the optimum slightly. The paper handles a negative coefficient by reflecting both codes and zero point. A group of all zero centered codes makes the unregularized direction score undefined and needs its own branch.
* [Equations 12–17](https://openreview.net/pdf?id=SoTY9ukdnI#page=5) eliminate one free scale. The best line through the origin captures the largest squared projection. Opposite integer directions can tie because the fitted scale is unrestricted. [Appendix A](https://openreview.net/pdf?id=SoTY9ukdnI#page=14) first minimizes over *continuous* future coefficients, giving a Schur complement. A future quantized group may not be able to supply that adjustment. The score is exact under this relaxation. A single sweep of two candidates per coordinate need not find the best integer direction.
* [Algorithm 1](https://openreview.net/pdf?id=SoTY9ukdnI#page=6) then refits every processed scale with the prefix blocks of the original metric. For that fixed prefix the [next-group update](https://openreview.net/pdf?id=SoTY9ukdnI#page=16) equals the corresponding part of the continuous suffix optimum. [Appendix B.2](https://openreview.net/pdf?id=SoTY9ukdnI#page=17) explains why earlier GPTQ cross terms cancel. ARSO changes the fixed prefix itself and omits GPTQ's within-group compensation.
* These exact steps concern **different conditional problems**. In particular, minimizing prefix-only error with H_PP and minimizing after eliminating the suffix with H_PP − H_PU H_UU⁻¹ H_UP can give different scales. Take H_PP = I₂, H_PU = (.8, 0)ᵀ and H_UU = 1. For prefix target (1, 0) and code (1, 1), scale fitting gives .5 in the first case and .36/1.36 ≈ .265 in the second. Both metrics are positive definite. A useful test is to log which subsequent codes change under these two fits.

## What the tables actually separate

[The evaluation](https://openreview.net/pdf?id=SoTY9ukdnI#page=7) uses 128 sequences, split 43/43/42 across three corpora at one seed, across six checkpoints up to 14B. SpinQuant has incomplete coverage. Of 36 perplexity cells I count 30 outright minima plus two ties at printed precision. The ties are W4 Llama-2-13B WikiText at 4.96 and W4 Llama-2-7B C4 at 7.11. The reported 32 includes them. [Table 2](https://openreview.net/pdf?id=SoTY9ukdnI#page=8) supports the six W2 task-average wins. The mean gain over the strongest competitor with complete coverage shrinks from 6.14 points at W2 to .55 and .12. [Appendix C](https://openreview.net/pdf?id=SoTY9ukdnI#page=18) shows specific reversals. On W4 Llama-2-7B the task mean is 65.76 versus GPTQ 66.06 and SpinQuant 66.08.

[Table 3](https://openreview.net/pdf?id=SoTY9ukdnI#page=9) starts with a sequential RTN baseline, not the published GPTQ row. On Qwen3-8B W2 WikiText, 64.920 falls to 18.736 with scale fitting alone, 17.978 with repeated prefix optimization and 17.092 after changing rounding. The first step accounts for 96.6% of the displayed perplexity decrease, a path-dependent fraction on a nonlinear scale. At W4, prefix refitting **hurts**, 9.898 to 10.034, then rounding recovers 9.884. On the supplied 8B timing, W2 costs 1,460 versus 733 seconds for GPTQ on one A6000. Unchanged affine decoding does not identify scale storage precision.

## Four reviews locate different boundaries

* [PzB4](https://openreview.net/forum?id=SoTY9ukdnI&noteId=a1d7LLCxGp) praised W2 and practical cost, then distinguished a new solution procedure from a new objective. The reviewer identified fixed-code fitting in Two-Stage Grid Optimization and conditional curvature in STLA. The specific question is whether repeated refitting changes future integer decisions enough to beat a single final refit.
* [AvMm](https://openreview.net/forum?id=SoTY9ukdnI&noteId=IrAveYG9PI) found the setup credible and asked which operations remain after GPTQ or LDLQ feedback and COMQ fitting. This reader also requested ADMM-Q, a clearer flow diagram and a direct comparison of updates. Speculation about writing style carries no evidence about mathematical originality. The authors disclose their use of assistance on [page 10](https://openreview.net/pdf?id=SoTY9ukdnI#page=10).
* [rj78](https://openreview.net/forum?id=SoTY9ukdnI&noteId=8F0b9pWQ3l) valued the directional interpretation and W2 efficiency. The cost question can be sharpened. With m groups per row, dense refactorization at every prefix costs a sum of cubes, order m⁴. A bordered Cholesky update can reduce the factorization work to a sum of squares if earlier entries are unchanged. Context length affects construction of the Gram matrix, while layer width and group size set the prefix system dimension. A rotation interaction test remains open.
* [S8uV](https://openreview.net/forum?id=SoTY9ukdnI&noteId=aI8kD0gxT6) liked the derivation and identified decoupleQ and Beacon as neighbors. The reviewer asked for a local H_GG score instead of conditional curvature, and GPTQ with the same scale treatment. For a code change d on coordinate t, the unsquared numerator updates by d(Mw)ₜ and denominator by 2d(Mu)ₜ + d²Mₜₜ using the old code. The paper mentions incremental evaluation without spelling out this update. Other requests concern scale precision, matched stored bits for FP4, 70B and generation. Relative improvement leaves sizeable absolute W2 losses.

There is no archived author response. The [chair](https://openreview.net/forum?id=SoTY9ukdnI&noteId=IMBKWEVf7D) emphasized missing antecedents for both fitting and eliminating the scale. [Reject](https://openreview.net/forum?id=SoTY9ukdnI&noteId=Al3ayizdH0). The named antecedents are reviewer comparisons. The references on [pages 10–13](https://openreview.net/pdf?id=SoTY9ukdnI#page=10) omit those specific comparisons. Their absence does not establish that another paper implemented the entire schedule.

**Experiment to keep.** Cross local versus conditional scoring with prefix versus final-only refitting. End every arm with the same joint fit. Count changed integer decisions, final held-out reconstruction, task accuracy and time. Replay a frozen integer trace as a control. If the final system and codes are identical, exact final refitting must erase any earlier scale advantage. Any surviving difference then points to solver, regularization or storage details. The possible novelty is the path by which refitting changes later discrete choices.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [PzB4](https://openreview.net/forum?id=SoTY9ukdnI&noteId=a1d7LLCxGp) | 70 | substantive | Identifies a prior fixed-code optimization and separates novelty of the optimization problem from novelty of its solver. |
| [AvMm](https://openreview.net/forum?id=SoTY9ukdnI&noteId=IrAveYG9PI) | 70 | substantive | Maps two update equations to existing feedback and fitting procedures and asks which operation remains distinct. |
| [rj78](https://openreview.net/forum?id=SoTY9ukdnI&noteId=8F0b9pWQ3l) | 60 | substantive | Locates the prefix solve whose dimension grows toward the end of wide layers. The detailed complexity calculation is additional editorial analysis. |
| [S8uV](https://openreview.net/forum?id=SoTY9ukdnI&noteId=aI8kD0gxT6) | 70 | substantive | Compares equations across papers and proposes replacing conditional curvature with a local score under the same scale refinement. |

<!-- checked pages=1-18 reviews=all discussion=all -->
