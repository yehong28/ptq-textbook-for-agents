# HSA — Hierarchical Sensitivity-Aware Quantization for Resource-Constrained Embodied Models

Coverage | Paper: pp. 1–10, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · DzzRKx58pI](https://openreview.net/pdf?id=DzzRKx58pI) · [Reject](https://openreview.net/forum?id=DzzRKx58pI&noteId=ba8aKPw73W)

## What gets the credit for recovery?

HSA tries to keep an embodied policy inside a GPU memory budget while preserving task completion. [Equations 1–8, pp. 2–3](https://openreview.net/pdf?id=DzzRKx58pI#page=3) retain a W4 AWQ backbone and add selected blocks of 64 BF16 weight residuals. The local score multiplies a scale-weighted reconstruction term by a channel’s sensitivity to continuous actions, using inverse action variance and squared Jacobians. Selection first limits layers to 10%, then channels to 3%, then retains one block per selected channel. The authors acknowledge global Top-K optimizes their proxy for equal costs. The intended role of hierarchy is to concentrate execution.

Separate three contrasts. [Table 2, p. 6](https://openreview.net/pdf?id=DzzRKx58pI#page=6) reports that restricting W4 AWQ to the vision-language stack raises VLA-Adapter success from 77.55% to 94.65% compared with all eligible modules. That is a 17.10-point scope effect. [Tables 1 and 3, pp. 5–6](https://openreview.net/pdf?id=DzzRKx58pI#page=5) report another 2.55 points from HSA over the restricted AWQ model. WeightErr-R alone gains 1.95 of those points at the same residual budget. The remaining 0.60 points cannot be assigned to Jacobians unless WeightErr-R uses otherwise identical selection. [Figure 2(c), p. 7](https://openreview.net/pdf?id=DzzRKx58pI#page=7) compares the same score and 2,334 blocks, showing concentration into 38 versus 225 linear layers. Execution time for that comparison is missing.

## Three independent checks on one table

- [DE8r](https://openreview.net/forum?id=DzzRKx58pI&noteId=Rt33fLlzOu) credited cross-model recovery, honest latency reporting and the attempt to isolate residual capacity. They requested matched memory and scope against QVLA and QuantVLA, independent runs and replication of the small selector gain on other backbones. [Table 5, p. 8](https://openreview.net/pdf?id=DzzRKx58pI#page=8) reports 20/20 real pickups for each of the original and HSA policies. A harder task with AWQ would show whether the residual correction was ever needed.
- [XiPM](https://openreview.net/forum?id=DzzRKx58pI&noteId=4WovZETBi6) questioned the arithmetic of the protocol. A single 500-episode suite yields multiples of 0.2 points. OpenVLA AWQ’s 82.3 and 50.7 require another denominator or aggregation. The reviewer also recognized published original rows and estimated independent sampling error comparable to the selector margin. These observations motivate checking counts, harness and seeds. They do not prove mixed protocols. XiPM requested a hierarchy with action weight exponent zero, signed repair correlations, a GPTQ backbone, matched sparse and action-aware comparators, hardware and calibration details, budget sweeps and timing against global selection. Their reading of Figure 2(b) found little score trend and larger vision repairs despite a shift toward language. The caption matters here. The repair base quantizes the action head while the deployed policy keeps it at checkpoint precision, and ranks are local to components. [Section 4.1, p. 5](https://openreview.net/pdf?id=DzzRKx58pI#page=5) also includes gripper coordinates for guidance but excludes them from diagnostic MSE.
- [9oGx](https://openreview.net/forum?id=DzzRKx58pI&noteId=onWWezP5Ac) separately flagged an apparent match between the row labeled W4 and QVLA’s W8A16 numbers. This is an unresolved provenance question. The reviewer would reconsider given comparable actual memory against close alternatives, clarification of the WeightErr-R selector, uncertainty and measured latency against global Top-K.

[The chair](https://openreview.net/forum?id=DzzRKx58pI&noteId=R0jVVbihZC) confirms there was no rebuttal. The archived manuscript ends with references, so the model-specific appendices cited in the paper and review cannot be independently checked here.

## A reusable order of operations

First reconstruct each success rate from per-seed counts and confirm the artifact precision. Next cross score choice with hierarchy on identical residual budgets and paired episode starts. Compute repair rankings on the deployed scope. Time both allocators. [Table 4, p. 8](https://openreview.net/pdf?id=DzzRKx58pI#page=8) supports a peak-memory result on VLA-Adapter, 2,002 vs 4,278 MB, with latency rising from 78.560 to 87.055 ms. A memory-saving implementation, a causal explanation for its accuracy and an efficient allocation algorithm each require their own comparison.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [DE8r](https://openreview.net/forum?id=DzzRKx58pI&noteId=Rt33fLlzOu) | 60 | substantive | Requests a matched-memory comparison with QVLA and acknowledges what the residual controls already test. Missing appendices limit verification. |
| [XiPM](https://openreview.net/forum?id=DzzRKx58pI&noteId=4WovZETBi6) | 70 | substantive | Checks the score increments possible in 500 trials and identifies two entries requiring a different denominator. |
| [9oGx](https://openreview.net/forum?id=DzzRKx58pI&noteId=onWWezP5Ac) | 70 | substantive | Identifies a possible cross-precision match with prior reported results. Provenance still needs reconciliation. |

<!-- checked pages=1-10 reviews=all discussion=all -->
