# LayerShield-QAT — Accuracy-Preserving Integer Quantization for Physics-Grounded Edge Regression

Coverage | Paper: pp. 1–8, all extracted text including references. Figures are represented by their extracted captions, with embedded image values unavailable in this reading | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · nzAHo1Cp7l](https://openreview.net/pdf?id=nzAHo1Cp7l) · [Reject](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=au3O96hApu)

## Four simultaneous changes

The engineering problem is unusually well specified at the output. Eleven detector-window measurements must predict five formation and mud properties. Error on formation density needs to stay below 0.001 g/cm³ and on formation photoelectric factor below 0.01 for the respective examples to count as successful. [Table 1 and §4, p. 4](https://openreview.net/pdf?id=nzAHo1Cp7l#page=4) describe 100,000 synthetic combinations and an 80/20 split. Compared with a conventional MLP, the multi-task model raises the two tolerance rates from 23.61% to 89.53% and 19.82% to 88.15%. That comparison supports investigating the entire modeling recipe. It contains no separate precision axis.

The recipe includes shared features with two prediction heads, a weighted normalized quadratic loss, synthetic count and calibration perturbations, and INT8 quantization-aware training for the hidden trunk. [Sections 3.1–3.4, pp. 2–3](https://openreview.net/pdf?id=nzAHo1Cp7l#page=2) motivate sharing through physical coupling. The loss contains target scales and weights. The equations describing attenuation and density do not appear as constraints in this objective. The proposed layer diagnostic is the activation RMSE divided by the quantization step. [Section 5.2, p. 5](https://openreview.net/pdf?id=nzAHo1Cp7l#page=5) gives 0.49, 0.16 and 0.78 at the input, hidden and output transformations for the photoelectric target. The authors retain higher precision at both boundaries and claim more than 50% less quantization-induced error on key outputs.

## What is missing from those comparisons?

* [15GM](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=Hn2CLwVRmV) saw an interesting geology application and a familiar boundary-layer rule. They wanted a floating-point baseline and separate first- and last-layer ablations. Switching from legacy C to a new model on another processor confounds the precision comparison. They also criticized legibility and raised a submission-quality concern. That judgment supplies no evidence about the layer rule.
* [GinF](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=HHWOMttutm) requested quantitative tables for the alternatives listed in §4, hardware cost and reproducibility details. Their suggestion to examine local Jacobians asks how an activation change propagates to a physical output. That is a more specific link to the application than inserting physical quantities into the introduction. They also caught a reporting conflict. The [abstract, p. 1](https://openreview.net/pdf?id=nzAHo1Cp7l#page=1) and [§5.3, p. 6](https://openreview.net/pdf?id=nzAHo1Cp7l#page=6) say 23× NPU acceleration over legacy C, while the contribution list on p. 2 says 17×. The difference is unresolved.
* [i1R1](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=RgpUYejOL9) valued the task-specific criteria, field curves and edge demonstration. They asked which precision actually executes on which processor, which metric and denominator generate the 50% claim, and whether distortion predicts task damage. Their test would quantize one layer at a time and compare the predicted ranking with observed errors across all five targets. They also asked to match parameters, data and tuning budgets, isolate branching and loss weighting, and remove each noise component separately. [Section 3.3, p. 3](https://openreview.net/pdf?id=nzAHo1Cp7l#page=3) gives roughly 1% systematic noise but insufficient detail to reconstruct Gaussian and count perturbations or their relation to field measurements. Section 5.3 attributes a field offset to missing temperature compensation without a controlled correction.

## Textbook consequence

The [chair](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=OBPSim9ulz) records three negative recommendations. No archived reply resolves these questions. A useful experiment starts with one trained model and records, for each target, which previously acceptable predictions cross the tolerance and which failures recover. Do this for full precision, INT8 PTQ, full QAT and input-only, output-only and joint protection. Compare the local ranking with net crossings and with drift against the same FP reference. A boundary rule that works even when the ranking fails is useful engineering. A diagnostic earns separate credit when it predicts a different allocation that improves held-out performance at matched cost.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [15GM](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=Hn2CLwVRmV) | 60 | substantive | Proposes separating both boundary layers against floating point to test the familiar rule. |
| [GinF](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=HHWOMttutm) | 60 | substantive | Links the alternatives in the paper to a missing comparison and a local sensitivity test. |
| [i1R1](https://openreview.net/forum?id=nzAHo1Cp7l&noteId=RgpUYejOL9) | 70 | substantive | Traces execution precision to the actual processor and asks which denominator gives the reported saving. |

<!-- checked pages=1-8 reviews=all discussion=all -->
