# Beyond Suppression · What decision would the robustness curve change?

[The motivating experiment](https://openreview.net/pdf?id=1ivz5AasHb#page=3) asks whether ordinary quantization undoes an edit. [Appendix A](https://openreview.net/pdf?id=1ivz5AasHb#page=13) contains a particularly good negative control. The unedited and edited rates are 80% and 3% at FP32, 78% and 3% with group INT8, 12% and 2% with channel INT4. The last pair loses much of the base capability. Both bit width and grouping change. The shared-grid, unclipped signed expectation in [Appendix B](https://openreview.net/pdf?id=1ivz5AasHb#page=14) cannot explain away independently fitted grids or imply a behavioral guarantee.

The paper pivots to a distinct question. [DuraBench](https://openreview.net/pdf?id=1ivz5AasHb#page=6) describes 14 checkpoints under deliberate partial reversal in **floating point**. MACE reaches the estimated midpoint later by fraction than EAP (34.03% versus 14.83%) yet much earlier by count (6.52M versus 127.42M). [Appendix C](https://openreview.net/pdf?id=1ivz5AasHb#page=15) estimates a first crossing on an 11-point grid with matched prompts and seeds. Fractions have checkpoint-specific denominators and crossings can reverse. Even fully restored means within a restricted parameter scope. The [training ablation](https://openreview.net/pdf?id=1ivz5AasHb#page=9) on RECE matters. Dropping response matching under perturbation leaves the initial rate low but changes the rate at the tested budget from 2% to 22%.

[fwKY](https://openreview.net/forum?id=1ivz5AasHb&noteId=8G1s1LNTNJ) wants a random-order comparison and questions the opening frame. [ojz7](https://openreview.net/forum?id=1ivz5AasHb&noteId=2eo1EYCj4R) credits the ablation while separating two generalization tests. The [constructed edits](https://openreview.net/pdf?id=1ivz5AasHb#page=16) change norm, eligibility and initial behavior together, with two donors screened out. The [trained defense](https://openreview.net/pdf?id=1ivz5AasHb#page=17) uses the same ten prompts as the benchmark. An operator change between training and testing leaves prompt overlap intact. [i4Gp](https://openreview.net/forum?id=1ivz5AasHb&noteId=Evbe8DGp3c) asks what a party with the required resources gains over using its existing alternative. The [chair](https://openreview.net/forum?id=1ivz5AasHb&noteId=ifaqwr0EIf) gives this question decisive weight despite positive assessments, describing a customized-model scenario as untested. No author response is in this archive. [Rejected](https://openreview.net/forum?id=1ivz5AasHb&noteId=AButHioCSF).

**Portable lesson.** Give a diagnostic and a deployment benchmark different success criteria. A curve that separates two equal-start models can be useful for studying redundancy. To recommend a model from that curve, name the asset that would be lost by taking the obvious alternative, compare on preservation of that asset, and test whether the ordering survives new inputs and equal absolute budgets.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [fwKY](https://openreview.net/forum?id=1ivz5AasHb&noteId=8G1s1LNTNJ) | 60 | substantive | Requests a random-order control and questions how the problem is framed. Limited evidence of independent testing. |
| [i4Gp](https://openreview.net/forum?id=1ivz5AasHb&noteId=Evbe8DGp3c) | 60 | substantive | Identifies the alternative already available to the intended user. The chair's endorsement does not establish provenance. |
| [ojz7](https://openreview.net/forum?id=1ivz5AasHb&noteId=2eo1EYCj4R) | 70 | substantive | Distinguishes two transfer claims and asks which changes in the controlled edits support each. |

<!-- checked pages=1-17 reviews=all discussion=all -->
