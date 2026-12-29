# An $\alpha$-Law for Scale Multipliers in Low-Bit Post-Training Quantization

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. The chair describes a rebuttal, rewrite and reviewer follow-up that are absent from the archived notes. All revision details below are secondhand

[Manuscript](https://openreview.net/pdf?id=ZQepYgzoGR#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ZQepYgzoGR) · [Chair](https://openreview.net/forum?id=ZQepYgzoGR&noteId=YXQ7TQpFWU) · [Reject](https://openreview.net/forum?id=ZQepYgzoGR&noteId=LEdSZ7idFc)

## How much of a scaling law could be built into the units?

The paper asks whether very different quantizers choose a predictable amount of clipping. Normalize a group’s grid spacing by multiplying it by its largest positive code q and dividing by the largest absolute reference weight M. The authors fit a single constant c per method and configuration to predict the typical resulting multiplier α as q/(q + c). At two, three and four bits q is 1, 3 and 7. Across seven models the fits for AutoRound, GPTQ and AWQ originally explain over 97% of the variation (pp. 3–5, Figure 2). Fitting AutoRound on three and four bits predicts two-bit medians within 0.0155 on those models (Table 18, p. 24).

[AVpD](https://openreview.net/forum?id=ZQepYgzoGR&noteId=Gf5cA3Y99A) sketches a powerful null model. If a symmetric implementation sets spacing to 2M divided by the number of intervals, then the formula holds **exactly with c = 0.5** before any optimization. The fitted GPTQ value is 0.486. The documented negative-half convention for naive rounding at 70B likewise gives c = 1, whereas the smaller panel’s convention gives c = 0 (p. 21, footnote 1). The same simple baseline can switch apparent families. The paper specifies symmetry in §K.1 but the archive does not settle the exact scale routine or whether a further search runs. Compare each optimized grid with the unoptimized grid under the same export convention.

The reviewer also asked why all seven saved AWQ two-bit multipliers equal 0.750 and whether repeated 0.500 values for AR0 reflected search boundaries. The [chair](https://openreview.net/forum?id=ZQepYgzoGR&noteId=YXQ7TQpFWU) reports that the authors confirmed an AWQ measurement error and corrected the value to about **0.40**. Retire the original AWQ fit as evidence until recomputed. The archive gives no corresponding resolution of the AR0 question.

## What else survived review?

[GuQ9](https://openreview.net/forum?id=ZQepYgzoGR&noteId=ITMKVDGvaK) credited the holdouts and challenged the quantitative explanation. The symmetric Gaussian approximation gives c of 1.29, 1.34 and 1.00 across the three widths. Fitting a different penalty on rounding can approximate AutoRound, but the actual two-bit grid assigns an extra endpoint to one tail (pp. 18–19, 26). The separate activation-patching study only found a consistent excess above calibration-seed variation for GPTQ at three bits. Table 6’s peak-layer test is unadjusted for choosing that layer (p. 14).

[QThs](https://openreview.net/forum?id=ZQepYgzoGR&noteId=MrCJmAptzg) wanted a prediction that saves computation or changes a decision. The chair reports that a new scale search without iterative updates improved three models and hurt two, and that the rewrite cut the taxonomy and calibration-patching contribution. Rejection followed.

## A useful failure of prediction

The original 70B AutoRound and AR0 sampled medians are 0.377 and 0.372, yet the methods retain 91% and 45% of the full-precision ten-task score (Tables 2–3, pp. 7–8). The summary misses important structure. AVpD’s attribution to rounding alone goes further than the experiment permits. Matched groups differ in scale magnitude by a median 3.81–3.88% across two runs. The 70B medians also pool filtered groups from nine layers, while the smaller panel averages matrix medians (p. 21). To isolate rounding, freeze each group’s scale and compare the integer assignments on identical calibration data.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [QThs](https://openreview.net/forum?id=ZQepYgzoGR&noteId=MrCJmAptzg) | 60 | substantive | Asks whether clipping conventions explain the stability and what decision a forecast would change. Only chair-reported new evidence. |
| [GuQ9](https://openreview.net/forum?id=ZQepYgzoGR&noteId=ITMKVDGvaK) | 70 | substantive | Checks the Gaussian coefficient against the range of fitted values and challenges a universal interpretation. |
| [AVpD](https://openreview.net/forum?id=ZQepYgzoGR&noteId=Gf5cA3Y99A) | 80 | substantive | Derives the law with a specific constant from standard scale construction alone and asks for the exact setting needed to test this null. |

<!-- checked pages=1-26 reviews=all discussion=all -->
