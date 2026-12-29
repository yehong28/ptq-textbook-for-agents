# Multimodal scaling | How many sites made the elbow?

[Submission](https://openreview.net/pdf?id=zkwxFCsQJO#page=1) · [Rejected](https://openreview.net/forum?id=zkwxFCsQJO&noteId=sXbkPD5XQi) · 7 extracted pages

[The experiment](https://openreview.net/pdf?id=zkwxFCsQJO#page=2) varies the size of a contrastive image tower at fixed pretraining data and metadata captions, fits a logistic probe on the second source cohort, and applies it to five external cohorts. Compression appears in [future implications](https://openreview.net/pdf?id=zkwxFCsQJO#page=6). There is no compressed model. [The protocol](https://openreview.net/pdf?id=zkwxFCsQJO#page=3) reads sensitivity at 5% false positives from each target ROC. That estimates ranking performance at a chosen rate. A single threshold fixed on the source could give very different rates elsewhere. Also clarify how the distinct checkpoint averaging rule for VinDr was selected.

[DMcL](https://openreview.net/forum?id=zkwxFCsQJO&noteId=FCzqMxp8Cy) separates the relative jump from an external mean AUROC of 0.522. Recompute [the low-FPR result](https://openreview.net/pdf?id=zkwxFCsQJO#page=5) leaving out KAU-BCMD. Mean normalized partial AUC on the four other sites goes from 0.0395 to 0.0525. The diagonal ROC gives 0.05 (area 0.005 divided by 0.10). KAU alone accounts for 0.169 of the summed 0.221 increase, about 76%. Use paired patient-level resampling, repeat training seeds, and fit intermediate sizes before claiming a change of regime.

[WLQS](https://openreview.net/forum?id=zkwxFCsQJO&noteId=AGd4VSupP0) asks about label harmonization, exam views and resolution. The paper specifies individual views with exam labels broadcast where needed. The observational unit remains important for uncertainty. [jNMR](https://openreview.net/forum?id=zkwxFCsQJO&noteId=d1nDqvglFn) asks for intervals and a no-caption ablation but assigns the source dataset’s 22k patients and 480k images to the external cohorts. [QfPS](https://openreview.net/forum?id=zkwxFCsQJO&noteId=EObMDGOrAw) asks what ethnicity and manufacturer contribute. [6oXi](https://openreview.net/forum?id=zkwxFCsQJO&noteId=YGFu3AfSkH) would compare label-based and self-supervised pretraining. To find an interaction with weak text, compare slopes with and without it. [The chair](https://openreview.net/forum?id=zkwxFCsQJO&noteId=A6XNu1nLsa) records no rebuttal. The [template text](https://openreview.net/pdf?id=zkwxFCsQJO#page=7) is real and less consequential than the unresolved site dependence.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [DMcL](https://openreview.net/forum?id=zkwxFCsQJO&noteId=FCzqMxp8Cy) | 60 | mixed | Checks absolute performance and proposes a normal-class explanation, but supplies no discriminating test and takes scale isolation for granted. |
| [WLQS](https://openreview.net/forum?id=zkwxFCsQJO&noteId=AGd4VSupP0) | 70 | substantive | Connects imaging resolution, diagnostic mix and annotation granularity to possible confounding. Misses the per-image statement and overstates the need for separate encoders. |
| [QfPS](https://openreview.net/forum?id=zkwxFCsQJO&noteId=EObMDGOrAw) | 50 | mixed | Identifies a plausible metadata shortcut. Dismisses scaling as obvious without addressing the specific low-FPR claim and gives the wrong model size. |
| [jNMR](https://openreview.net/forum?id=zkwxFCsQJO&noteId=d1nDqvglFn) | 50 | substantive | Useful uncertainty and language ablations coexist with an incorrect assignment of the source totals to external cohorts. No follow-up to clarify. |
| [6oXi](https://openreview.net/forum?id=zkwxFCsQJO&noteId=YGFu3AfSkH) | 70 | substantive | Names a supervised source comparator and alternative self-supervision to test the value of text. The supervised comparator changes label access too. |

<!-- checked pages=1-7 reviews=all discussion=all -->
