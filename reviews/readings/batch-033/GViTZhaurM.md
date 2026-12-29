# Coded Computation — Perceptual-Semantic Acceleration for Video Diffusion

Coverage | Paper: pp. 1–32 of 32 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=GViTZhaurM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=GViTZhaurM) · [Chair](https://openreview.net/forum?id=GViTZhaurM&noteId=XbYtnDimrq) · [Reject](https://openreview.net/forum?id=GViTZhaurM&noteId=y7kof0JN8I)

## Which component deserves credit for reconstruction?

The authors ask how to distribute computation when a learned predictor can recover some of the skipped work. After ten dense steps, a fixed set of candidate tokens becomes eligible for intermittent refresh. Fresh observations affect scheduling inside the set. A predicted clean endpoint supplies both the final values outside the set and full attention context inside it. The latter requires an extra dense reference pass and interpolation of cached keys and values at the evolving noise level (pp. 5–6, 18–21).

The two attribution experiments differ crucially. Table 3 replays identical masks while varying the decoder. Replacing its learned endpoint with fixed extrapolation only for state recovery raises LPIPS from 0.0330 to 0.1456. Replacing it only for context gives 0.1046. Table 2 fixes refresh counts but changes rules as well as cues when moving from history coverage to the complete router (pp. 8–9, 25, 29–30). Only the first experiment directly isolates its named components.

## What survives the new comparisons

[jFhm](https://openreview.net/forum?id=GViTZhaurM&noteId=FuBsoPhqiy) distinguishes fixed extrapolation from a competitive online forecaster and spots LTX calibration from an older model version (p. 25). The [new Wan test](https://openreview.net/forum?id=GViTZhaurM&noteId=7gjxjsk7iR) reports 0.0330 versus TaylorSeer’s 0.4478 LPIPS at 37.55 versus 36.67 seconds. Against [recalibrated LTX SenCache](https://openreview.net/forum?id=GViTZhaurM&noteId=NieW89looZ), Mid cuts latency 4.85% and LPIPS 50.26%. The reviewer also asks about training prompts and costs. After [details](https://openreview.net/forum?id=GViTZhaurM&noteId=emyXGB15UC) and a [reminder](https://openreview.net/forum?id=GViTZhaurM&noteId=wvkWxKGHBC), the [reviewer](https://openreview.net/forum?id=GViTZhaurM&noteId=xUTK1UAgkE) credits multiple controls and maintains the rating. The [authors acknowledge](https://openreview.net/forum?id=GViTZhaurM&noteId=9mj3j8SAUN).

[2AsZ](https://openreview.net/forum?id=GViTZhaurM&noteId=rPjbaYmwG0) asks what the coding analogy guarantees and why stable overall VBench obscures color and spatial regressions. The [reply](https://openreview.net/forum?id=GViTZhaurM&noteId=qWcueMiHZs) concedes heuristic routing and reports a single-prompt sensitivity study. Wan High saves only about 3.5% latency over SenCache while worsening LPIPS. The [three matched seeds](https://openreview.net/forum?id=GViTZhaurM&noteId=evUHruAit3) all lose over three points on color, while the spatial change varies in sign. The [reviewer](https://openreview.net/forum?id=GViTZhaurM&noteId=L4u3yH9qNv) increases confidence without changing score, followed by [thanks](https://openreview.net/forum?id=GViTZhaurM&noteId=L7Nr8FWqcQ).

[X9ET](https://openreview.net/forum?id=GViTZhaurM&noteId=FJUs1V9VbQ) distinguishes static cues from dynamic refreshes. [Recomputing cues](https://openreview.net/forum?id=GViTZhaurM&noteId=ARoEGdxcWg) adds latency without improving average fidelity. [Longer warm-up](https://openreview.net/forum?id=GViTZhaurM&noteId=VY2fVi9ADS) improves fidelity at additional cost, and some boundaries retain excess temporal error. [Reopening membership](https://openreview.net/forum?id=GViTZhaurM&noteId=Wq1ONeu6eD) helps excluded regions while hurting overall fidelity. Removing semantic guidance improves global LPIPS from 0.0479 to 0.0454 while worsening subject LPIPS from 0.0486 to 0.0495. These smaller experiments differ from Table 2. [Resource disclosure](https://openreview.net/forum?id=GViTZhaurM&noteId=h0cptZw5Xg) puts Wan peak memory at 58.78 versus 24.02 GiB on one sample and offline cost at least 84.59 A800-hours. No further response to the [request for feedback](https://openreview.net/forum?id=GViTZhaurM&noteId=u826Ppnxr9) appears.

## What changed the decision

The [chair](https://openreview.net/forum?id=GViTZhaurM&noteId=XbYtnDimrq) weighs the new costs, router attribution and reused evaluation prompts in recommending [rejection](https://openreview.net/forum?id=GViTZhaurM&noteId=y7kof0JN8I). Wan teacher data use 946 records with 944 distinct texts and different seeds. The [authors’ control](https://openreview.net/forum?id=GViTZhaurM&noteId=emyXGB15UC) detects no additional advantage on previously seen texts for two newly trained decoders. Both share earlier auxiliary models and only endpoint prediction is tested. A genuine transfer test must hold prompts out throughout the pipeline and measure final videos. Retain the decoder finding separately.

The [revision summary](https://openreview.net/forum?id=GViTZhaurM&noteId=CJzjAYum0D) refers to added tables outside the archived submission. The authors disclose AI use for prose, numerical checks and formatting (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [X9ET](https://openreview.net/forum?id=GViTZhaurM&noteId=FJUs1V9VbQ) | 70 | substantive | Separates admission from refresh and asks for entrance-specific training when varying warm-up. No follow-up appraises the new regional trade-offs. |
| [2AsZ](https://openreview.net/forum?id=GViTZhaurM&noteId=rPjbaYmwG0) | 60 | substantive | Checks dimension-specific regressions against the aggregate and asks for paired variability. The initial PSNR example blurs backbone and comparator differences in Table 1. |
| [jFhm](https://openreview.net/forum?id=GViTZhaurM&noteId=FuBsoPhqiy) | 70 | substantive | Finds an older calibration version and distinguishes the internal substitution from an online forecast. The follow-up credits the corrections without weighing the newly disclosed memory cost. |

<!-- checked pages=1-32 reviews=all discussion=all -->
