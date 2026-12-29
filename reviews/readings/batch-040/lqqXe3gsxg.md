# VQ-LLMTS — Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=lqqXe3gsxg#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=lqqXe3gsxg) · [Chair](https://openreview.net/forum?id=lqqXe3gsxg&noteId=XVlsnKymIs) · [Reject](https://openreview.net/forum?id=lqqXe3gsxg&noteId=xTKyUMi4Uu)

## A forecast that reads the future

VQ-LLMTS uses two 512-entry residual codebooks at each time step and adds both kinds of tokens to Qwen’s vocabulary. A single autoregressive head can generate text and temporal symbols. The strongest numerical results often come from a second version adapted for regression (pp. 4–8). The distinction matters when assigning credit to shared generation.

In Experiments A and B, four models receive text computed from the target window. That text reveals direction, fluctuations and approximate extrema locations (pp. 16–17). Withholding the numerical trajectory leaves plenty of future information. Fourteen competitors lack this input. The separate understanding test uses new samples from the training generator. On CiK, the best reported context-enabled score is 0.2730. Comparing that model with itself without context gives an improvement of 0.00894 whose paired task-bootstrap interval spans zero (pp. 9, 26).

## The reviewer who supplied a feasible source of context

[LgVB](https://openreview.net/forum?id=lqqXe3gsxg&noteId=aalNw9ELSk) proposes obtaining a forecast from history, applying the same rules to it and comparing the two-stage system with that forecaster alone. The [global reply](https://openreview.net/forum?id=lqqXe3gsxg&noteId=CktKOOoUdp) uses PatchTST. [Table R4](https://openreview.net/forum?id=lqqXe3gsxg&noteId=iDBsKQVeZp) reports M4 weighted OWA of 0.9794 for PatchTST, 0.8685 for regression without future text and 0.8485 after describing the PatchTST prediction at moderate detail. The [authors](https://openreview.net/forum?id=lqqXe3gsxg&noteId=1YcFuTtXo1) acknowledge only ETTh1 and ILI improve on both error measures across the other eight datasets.

[Table R7](https://openreview.net/forum?id=lqqXe3gsxg&noteId=zcEA3oeFie) shows the danger of selecting detail after inspection. The most detailed predicted text raises M4 Hourly OWA from 0.8769 to 27.8049. Just 414 of 100,000 series contribute about 0.111 of the overall deterioration of 0.147. [Table R5](https://openreview.net/forum?id=lqqXe3gsxg&noteId=Z6eFRphHHE) finds even highly detailed true-future descriptions perform poorly there. Preselect detail on validation data, compare against simply passing the numerical prediction, and report group losses alongside the mean. Also include the newer competitors. [Table R2](https://openreview.net/forum?id=lqqXe3gsxg&noteId=Vz06GBOwNU) reports 0.6944 for history-only TOTEM, omitted from the fifteen-method R4 comparison.

## The unresolved question concerns the second codebook

[JCz5](https://openreview.net/forum?id=lqqXe3gsxg&noteId=QZKbv7sQr0) asks whether discretization helps over continuous input and whether residual coding adds anything to one codebook. [The comparison](https://openreview.net/forum?id=lqqXe3gsxg&noteId=VWsEW4wVlR) favors the regression system over a continuous variant on many forecasts despite worse reconstruction. [JCz5 remains unconvinced](https://openreview.net/forum?id=lqqXe3gsxg&noteId=iZSvzvrhSb) by novelty. [The authors](https://openreview.net/forum?id=lqqXe3gsxg&noteId=0xhndrg3FS) emphasize the flexible interface.

[dfgS](https://openreview.net/forum?id=lqqXe3gsxg&noteId=rRx7pdy6SG) returns after the [initial reply](https://openreview.net/forum?id=lqqXe3gsxg&noteId=Se3OECUGLB) to [pinpoint the missing downstream comparison](https://openreview.net/forum?id=lqqXe3gsxg&noteId=5Aiy8GFL86). [The clarification](https://openreview.net/forum?id=lqqXe3gsxg&noteId=kkD5fyQVbt) confirms LoRA and projector updates but again gives reconstruction MAE of 0.5796 versus 0.1344. Table R1 doubles bitrate from nine to eighteen bits per step. Test forecasts with the same language model, adaptation and information, including a rate-matched alternative. [dfgS holds](https://openreview.net/forum?id=lqqXe3gsxg&noteId=FOphXmE5hI) and the [chair](https://openreview.net/forum?id=lqqXe3gsxg&noteId=XVlsnKymIs) rejects on attribution and novelty. The [revision request for feedback](https://openreview.net/forum?id=lqqXe3gsxg&noteId=T8nwqcdR8Y) and [chair reminder](https://openreview.net/forum?id=lqqXe3gsxg&noteId=ADz2HcDbhb) yield no archived LgVB update. The promised expanded tables are absent from the extracted PDF.

Page 9 discloses AI language editing by the authors. Two official reviews share an identical 722-character summary. This limits the independence of their summaries. Their subsequent technical judgments differ, and the shared text alone cannot identify its origin.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [LgVB](https://openreview.net/forum?id=lqqXe3gsxg&noteId=aalNw9ELSk) | 70 | substantive | Specifies a practical replacement for privileged inputs, its comparator and the remaining attribution test. No assessment of the resulting experiments is archived. |
| [dfgS](https://openreview.net/forum?id=lqqXe3gsxg&noteId=rRx7pdy6SG) | 70 | substantive | Despite a duplicated summary, returns to R3, separates LoRA adaptation from frozen weights and identifies the missing comparison after a large response. |
| [JCz5](https://openreview.net/forum?id=lqqXe3gsxg&noteId=QZKbv7sQr0) | 50 | substantive | The summary exactly matches dfgS. Distinguishes continuous, one-level and residual alternatives but gives little reasoning when maintaining the score. |

<!-- checked pages=1-27 reviews=all discussion=all -->
