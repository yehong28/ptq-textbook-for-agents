# GIFT — Geometry-Informed Low-Precision Gradient Communication for LLM Pretraining

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=sJ7KUx26PC#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=sJ7KUx26PC) · [Chair](https://openreview.net/forum?id=sJ7KUx26PC&noteId=pOHy1XRdCv) · [Reject](https://openreview.net/forum?id=sJ7KUx26PC&noteId=KpJ5UhA3Im)

## The right coordinates for which error?

GIFT changes how distributed workers communicate gradients before a standard Muon update. Mapping parameter perturbations to a Euclidean representation of a K-FAC metric determines a dual map preserving the gradient’s action (pp. 4–5, 17–19). The practical method uses only the input factor, approximated by a rank-32 component plus a positive diagonal. A separate 200-step profile identifies sensitive MLP projections. Their transforms refresh every 50 steps, when the local FP8 error feedback resets (Algorithm 1, p. 7 and pp. 21–22). Preserving a pairing before quantization does not prove smaller reconstruction error after the inverse map.

[9XQf](https://openreview.net/forum?id=sJ7KUx26PC&noteId=I4sUI2DGrK) pinpoints that gap. The 52.7% relative error improvement comes from five projections at initialization (pp. 19–20). The [authors](https://openreview.net/forum?id=sJ7KUx26PC&noteId=22m7EiNipt) add a rank-32 PCA baseline with downstream mean 0.4990 versus GIFT’s 0.5213 on 600M. This leaves feedback matching and actual distributed errors over training unclear. Only seven of thirteen initially selected layers recur at both steps 1,000 and 5,000. Recomputing transforms on a fixed set leaves the value of reselection unanswered.

## The proposed comparison changes the headline

[nQ82](https://openreview.net/forum?id=sJ7KUx26PC&noteId=0wua9lUrIy) questions the influence of small tasks and asks for the missing geometry-without-feedback run. The [new 600M ablation](https://openreview.net/forum?id=sJ7KUx26PC&noteId=1tbPjXXCQL) reports 0.5281 without feedback versus direct FP8’s 0.5220 across twelve tasks. For 2B the authors remove CB and WSC, run two extra GIFT seeds and report 0.5399 ± 0.0022. All three runs beat the one Euclidean FP8 run (0.5330) and trail the one FP32 run (0.5474). The original fourteen-task mean placed GIFT above both.

[9XQf](https://openreview.net/forum?id=sJ7KUx26PC&noteId=I4sUI2DGrK) independently identifies BoolQ and CB. Removing **those** two from Table 7 (p. 25) gives approximately 0.5412 versus 0.5469 for Euclidean FP8, reversing that comparison too. Both exclusions are sensitivity analyses. A persuasive replication would pair seeds across methods on a fixed suite, reporting per-task differences and training variation separately.

## How much geometry can the system afford?

[nA9x](https://openreview.net/forum?id=sJ7KUx26PC&noteId=jUd7tC5T9w) compares plain FP8 and a cheap rotation. The [authors](https://openreview.net/forum?id=sJ7KUx26PC&noteId=QOh0LeIZzR) identify HS-FP8 as Hadamard smoothing, with the same 8/14 task count and worse mean on 600M. The 1.8× slowdown concerns their PyTorch implementation. Both scales lose to FP32 at 16 GPUs. At 64, GIFT cuts 2B step time 17.05% versus 18.60% for direct FP8 and uses 92.86 versus 83.60 GiB (Tables 8–9). The [timing clarification](https://openreview.net/forum?id=sJ7KUx26PC&noteId=22m7EiNipt) covers two complete refresh cycles. Excluding refresh steps moves 17.05% to 18.53%. Dense Cholesky and triangular solves remain despite rank truncation. The [chair](https://openreview.net/forum?id=sJ7KUx26PC&noteId=pOHy1XRdCv) rejects over complexity and limited gains. Page 10 discloses AI assistance with code, figures and editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [nA9x](https://openreview.net/forum?id=sJ7KUx26PC&noteId=jUd7tC5T9w) | 60 | mixed | Checks FP8 against FP8 at fixed cluster size, catching the lack of a speed win. The smoothing baseline already uses the requested rotation. |
| [9XQf](https://openreview.net/forum?id=sJ7KUx26PC&noteId=I4sUI2DGrK) | 70 | substantive | Traces dense operations inside the approximation and identifies two influential scores. The refreshed layer overlap leaves late training unresolved. |
| [nQ82](https://openreview.net/forum?id=sJ7KUx26PC&noteId=0wua9lUrIy) | 70 | substantive | Infers the missing ablation from the poor feedback-only control and flags the large CB spread. Only the proposed method gets repeated runs. |

<!-- checked pages=1-25 reviews=all discussion=all -->
