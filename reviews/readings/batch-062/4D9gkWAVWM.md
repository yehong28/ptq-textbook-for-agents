# EvoWorld — Evolving Gaussians for 4D Occupancy Forecasting and Motion Planning

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix F. The reported revision through H is outside this copy | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 4D9gkWAVWM](https://openreview.net/pdf?id=4D9gkWAVWM) · [Accept](https://openreview.net/forum?id=4D9gkWAVWM&noteId=k3EtKWHe2s)

## When the same task allows different inputs

EvoWorld predicts a set of 4D Gaussian primitives from historical cameras and vehicle states. At any requested time each center translates linearly, keeps its 3D covariance and contributes according to temporal support. A shared scene velocity plus a semantically gated object residual encodes apparent motion. A detached planner attends to these features and anchors before rendering occupancy [Eqs. 1–4](https://openreview.net/pdf?id=4D9gkWAVWM#page=4), [Eqs. 8–10](https://openreview.net/pdf?id=4D9gkWAVWM#page=6). [Appendix A](https://openreview.net/pdf?id=4D9gkWAVWM#page=15) constructs an equivalent joint Gaussian for unrestricted velocity. The proposed advantage concerns learning and explicit motion constraints. The planar restriction loses a degree of freedom.

[Tables 1–2](https://openreview.net/pdf?id=4D9gkWAVWM#page=7) show average camera-only nuScenes mIoU 13.60 versus SparseWorld 13.20 and open-loop collision 0.16% versus 0.29%. At 3 seconds semantic mIoU is 11.46 versus 11.51. [Table 5](https://openreview.net/pdf?id=4D9gkWAVWM#page=9) gives 227.48 ms and 6.38 GiB for 25,600 primitives versus 158.95 ms and 2.67 GiB. Halving the count brings latency to 154.02 ms with 4.40 GiB. The case for direct queries concerns the ability to choose timestamps after construction. [Tables 12–14](https://openreview.net/pdf?id=4D9gkWAVWM#page=20) separate that from full inference time.

## What each reviewer elicited

- [z2ab](https://openreview.net/forum?id=4D9gkWAVWM&noteId=ZfcnRWp9U1) asks for two omitted systems, counterfactual actions and a simple bridge from discrete displacements to continuous time. The [reply](https://openreview.net/forum?id=4D9gkWAVWM&noteId=WqocGwKJa8) explains that ego motion is an output here. Supplying predicted inputs to I²-World and GenieDrive with their forecasting weights unchanged produces average mIoU 9.10 and 12.69 against 13.62 for EvoWorld-12.8k. GenieDrive leads at one second. Including the upstream perception stage reverses the apparent latency advantage of the adapted forecasting components. Distribution shift from replacing privileged inputs remains possible. A better isolated test predicts displacement at 1, 2 and 3 seconds and interpolates between them, reaching 12.44 versus 13.62. The scored times are the knots themselves, so this tests parameterization without resolving interpolation accuracy between knots. [z2ab objects again](https://openreview.net/forum?id=4D9gkWAVWM&noteId=6rbJTD7XWE) to manuscript coverage. The authors [acknowledge](https://openreview.net/forum?id=4D9gkWAVWM&noteId=aqn50Neamg) and [report revision](https://openreview.net/forum?id=4D9gkWAVWM&noteId=sbcUX9Jyi0). Intentional avoidance is unsubstantiated.
- [jhDp](https://openreview.net/forum?id=4D9gkWAVWM&noteId=0iYqiEh0uv) separates planning-only cost, the role of future supervision and the need to retain the full representation in deployment. [Authors report](https://openreview.net/forum?id=4D9gkWAVWM&noteId=OYnRj8a6QQ) 95.2 ms for planning at 12.8k, including 75.1 ms for Gaussian state construction and about 1 ms for the head. Changing only occupancy supervision to the current frame worsens trajectory error from 0.28 to 0.32 m. A 15M student reports 0.262 versus 0.264 m at 2.84 ms, though it uses current images versus the teacher’s history and lacks a directly supervised matched student. [jhDp retains a positive rating](https://openreview.net/forum?id=4D9gkWAVWM&noteId=TqjLkBIiBt).
- [Mk5Q](https://openreview.net/forum?id=4D9gkWAVWM&noteId=3XSCbhzjpm) requests seeds, dominant-class breakdowns, an image-only planning baseline, matched primitive counts, schedule provenance, intermediate times and alternative motion statistics. [Three 12.8k seeds](https://openreview.net/forum?id=4D9gkWAVWM&noteId=4WOBhnGhv7) average 13.54 ± 0.09 against one SparseWorld result. The image planner gives 0.35 m. Waymo L2 remains worse at both counts despite fewer collisions. [Additional tests](https://openreview.net/forum?id=4D9gkWAVWM&noteId=Sr0C7DtvME) show sensible 0.1-second queries between 0.5-second labels and consistent displacement ordering across four aggregation and association choices. All four use ground-truth boxes. The authors reproduced the baseline’s own schedule without testing equal schedules.

## What survives excluding both flagged reviews

The [chair](https://openreview.net/forum?id=4D9gkWAVWM&noteId=96QF3gLHGU) reports flags on both positive reviews, one denial and one changed disclosure, with no individual mapping. The chair’s remark about no reply is accurate only after the later manuscript update. The [recorded decision](https://openreview.net/forum?id=4D9gkWAVWM&noteId=k3EtKWHe2s) is acceptance. The [manuscript disclosure](https://openreview.net/pdf?id=4D9gkWAVWM#page=10) separately reports author AI assistance including coding, data preparation, interpretation, literature and drafting, with translation excluded.

Discard both positive reports and their branches. The input audit, interpolation control, forecasting versus counterfactual distinction and the measured memory tradeoff survive in the remaining exchange and submission. The student, seed study and quantitative off-grid test above are author reports in the excluded branches. Avoid counting them as independent reviewer corroboration.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer z2ab](https://openreview.net/forum?id=4D9gkWAVWM&noteId=ZfcnRWp9U1) | 70 | substantive | Requests an interpolation baseline and follows the missing comparisons into revision. The allegation of intent goes beyond the record. |
| [Reviewer jhDp](https://openreview.net/forum?id=4D9gkWAVWM&noteId=0iYqiEh0uv) | 50 | substantive | Separates current-only supervision from planner inference cost and proposes distillation. The acknowledgment is brief and the reported flag has no individually attributable resolution. |
| [Reviewer Mk5Q](https://openreview.net/forum?id=4D9gkWAVWM&noteId=3XSCbhzjpm) | 50 | substantive | Separates primitive counts, time grids and object aggregation in testable requests. There is no follow-up judgment or individually attributable resolution of the reported flag. |

Additional thread records · [Authors 4](https://openreview.net/forum?id=4D9gkWAVWM&noteId=VXMi6I4DKV) · [Authors 13](https://openreview.net/forum?id=4D9gkWAVWM&noteId=2kLzolmvdx)

<!-- checked pages=1-22 reviews=all discussion=all -->
