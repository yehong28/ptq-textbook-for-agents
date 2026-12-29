# SAFE-Align | Follow the same signal down every path

[Submission](https://openreview.net/pdf?id=CnG68VRdPZ#page=1) · [Rejected](https://openreview.net/forum?id=CnG68VRdPZ&noteId=OgqdZIXxJS) · Read the extracted text of all 19 pages including figure captions, three reviews and all 16 other notes. The illustrated regions and revised manuscript were not independently inspected.

## Where a useful signal enters twice

News images may weakly match truthful captions or strongly match manipulated ones. SAFE-Align predicts whether the pair was altered and what changed. It uses image–text cosine similarity and an embedding of its bin to decide how to combine global, local and text support. A separate patch–token branch provides spatial and token localization. The original four-bin configuration beats two, six and eight bins on DGM4. The paper acknowledges that the component ablations do not match parameter counts, baselines come from other publications and grounding improves unevenly. [Method](https://openreview.net/pdf?id=CnG68VRdPZ#page=4) · [Tables 1–4](https://openreview.net/pdf?id=CnG68VRdPZ#page=7)

[gkee](https://openreview.net/forum?id=CnG68VRdPZ&noteId=3dhUefNeLj) sees the learned gate comparison as isolating the prior. [WrmL](https://openreview.net/forum?id=CnG68VRdPZ&noteId=HsXiznlWHY) follows the variable to [Eq. 12](https://openreview.net/pdf?id=CnG68VRdPZ#page=5). Even if a gate never consulted alignment, the classifier could consume it directly through a residual connection. The 1.97-point difference between the full and unconditioned gate rows is difficult to assign without specifying that path.

The [new three-seed comparison](https://openreview.net/forum?id=CnG68VRdPZ&noteId=et8PJjWl0l) switches each pathway separately.

| Direct input to classifier | No routing by alignment | With routing by alignment | Change in AUC / mAP |
|---|---:|---:|---:|
| Off | 94.25 / 88.69 | 94.92 / 89.01 | +0.67 / +0.32 |
| On | 94.66 / 87.93 | 95.63 / 89.63 | +0.97 / +1.70 |

The interaction in mean mAP is **1.38 points**. Adding alignment directly hurts by .76 without routing and helps by .62 with it. This is more informative than claiming both components help. Neither the original 1.97 nor a single replacement number describes all interventions. Paired differences across the three seeds are missing. Marginal standard deviations alone cannot establish uncertainty in the difference. In a single other comparison, continuous-only, discrete-only and combined inputs give 93.73, 94.23 and 95.13 AUC. The response specifies a frozen pretrained similarity encoder and fixed train quantiles. [Original training pseudocode](https://openreview.net/pdf?id=CnG68VRdPZ#page=14) made the separation from trainable projections difficult to reconstruct.

## Which remaining requests changed the assessment?

- [H4Ua](https://openreview.net/forum?id=CnG68VRdPZ&noteId=xdFnZ14ifg) asks for the two populations used to motivate the method. In [one run](https://openreview.net/forum?id=CnG68VRdPZ&noteId=AVFX39j8xr) with direct injection held on, true negative rate on weakly aligned genuine pairs increases from 73.13 to 80.50. True positive rate on 104 strongly aligned manipulated pairs increases from 40.38 to 68.27, consistent with 42 versus 71 correct. This last contrast warrants paired errors and replication. The recent MaLSF comparison leaves only a .03 AUC lead. The reply labels 84.88 as CF1, while the submitted table assigns that number to OF1 and reports 83.69 for CF1. Check the revised columns before reusing the class-wise margin.
- [WrmL asks again for actual gate weights](https://openreview.net/forum?id=CnG68VRdPZ&noteId=GSs9jMjDsz). Branch accuracy alone cannot reveal how much the gate uses it. Across [22,126 test samples](https://openreview.net/forum?id=CnG68VRdPZ&noteId=TbMxMUlaYE) text weight falls from 30.97 to 10.07% between the extreme bins as local weight rises from 11.32 to 23.02%. Global remains the largest. These are associations. Measure the loss when switching gates between matched cases to investigate whether the allocation is helpful. [WrmL raises the score](https://openreview.net/forum?id=CnG68VRdPZ&noteId=tDWWpqhd9Y).
- [gkee's error analysis request](https://openreview.net/forum?id=CnG68VRdPZ&noteId=3dhUefNeLj) yields [3,427 failures at IoU .75](https://openreview.net/forum?id=CnG68VRdPZ&noteId=6fblZBRkcF). Small regions occur in 65.80%, partial coverage in 46.13%, with overlap. These are fractions of errors. To infer that small regions are harder, divide errors on small regions by all small regions. To explain a competitor gap, compare matched predictions. The authors explain why faithful reproductions of two systems were unavailable. [gkee holds](https://openreview.net/forum?id=CnG68VRdPZ&noteId=OoTWhWmDZZ) pending another dataset.
- [H4Ua proposes dropping unsupported heads](https://openreview.net/forum?id=CnG68VRdPZ&noteId=vCyDBWS0xM) to test classification elsewhere. The [plan](https://openreview.net/forum?id=CnG68VRdPZ&noteId=QzhzQfBpk3) includes a routing ablation. The [late result](https://openreview.net/forum?id=CnG68VRdPZ&noteId=qH21KeTNcd) and [parallel reply](https://openreview.net/forum?id=CnG68VRdPZ&noteId=FJZJcvEDdv) report a Weibo17 system comparison. That leaves the proposed routing toggle on this second dataset unreported. There is no visible later assessment from the two negative reviewers. The [chair](https://openreview.net/forum?id=CnG68VRdPZ&noteId=VwlBIat1Tv) acknowledges the narrower binary test and cites reliability, novelty, generalization and mixed grounding.

## Check the correction too

WrmL noticed the original precision 76.45 and recall 74.48 imply a harmonic mean of 75.45, below the printed F1 of 75.73. Averaging per-run F1 can differ from computing F1 from averages, but it cannot exceed even the arithmetic mean of precision and recall under the same weights. The [correction](https://openreview.net/forum?id=CnG68VRdPZ&noteId=et8PJjWl0l) gives 76.51, 74.48 and 75.48.

An additional check of the new Weibo17 table finds 94.2 accuracy with class F1s 93.5 and 93.7. For a single pooled binary test, weighting each class F1 by its actual plus predicted class count gives accuracy. A weighted average cannot exceed both entries. Different aggregation across runs could matter. Request the confusion matrices and averaging rule. These figures cannot all describe the same pooled predictions.

For PTQ, trace a saliency statistic into both allocation and reconstruction, cross those uses and evaluate the examples used to motivate it. A second benchmark with the feature always enabled tests the resulting system. Toggling it again tests whether its benefit travels.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [H4Ua](https://openreview.net/forum?id=CnG68VRdPZ&noteId=xdFnZ14ifg) | 70 | substantive | Asks for the two counterintuitive strata and follows up with a concrete reduction to another dataset's annotation scheme. No assessment of the late comparison is visible. |
| [WrmL](https://openreview.net/forum?id=CnG68VRdPZ&noteId=HsXiznlWHY) | 80 | substantive | Traces Eq. 12, catches the F1 inconsistency and distinguishes gate weights from branch quality after seeing the first answer. The final score explanation is terse and process remains unknown. |
| [gkee](https://openreview.net/forum?id=CnG68VRdPZ&noteId=3dhUefNeLj) | 60 | substantive | Requests specific localization error categories and later separates that answered question from remaining external validity. Overcredits the original gate ablation. The final concern draws on other reviews. |

<!-- checked pages=1-19 reviews=all discussion=all -->
