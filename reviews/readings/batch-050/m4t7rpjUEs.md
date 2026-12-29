# DCTS — Fusing Discrete and Continuous Information for Time Series Forecasting

Coverage | Paper: pp. 1–13, all extracted text including references, through Appendix A.4. The supplementary code mentioned on p. 10 is outside this file | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · m4t7rpjUEs](https://openreview.net/pdf?id=m4t7rpjUEs) · [Reject](https://openreview.net/forum?id=m4t7rpjUEs&noteId=lYXhuh0P1t)

## The ablation that changes the interpretation

The authors want a forecast that recognizes recurring regimes without losing numerical detail. Their example is rush hour on a workday versus a weekend. [Figures 1–2 and Eq. 1, pp. 2–4](https://openreview.net/pdf?id=m4t7rpjUEs#page=4) encode each variable’s history, select a nearest vector in each of several parallel codebooks and combine the vectors linearly. [Section 3.2, p. 5](https://openreview.net/pdf?id=m4t7rpjUEs#page=5) merges the decoded output with raw observations and pools across variables. A separate low-pass Fourier forecast reaches the output too. This is a study of discrete representations during training.

[Table 3, p. 7](https://openreview.net/pdf?id=m4t7rpjUEs#page=7) looks decisive. Removing the continuous module raises ETTm1 mean MSE from 0.385 to 0.504. [LGZf](https://openreview.net/forum?id=m4t7rpjUEs&noteId=m0fYXeoVYV) noticed this also deletes forecasting machinery and proposed changing only what enters the fused representation. The [resulting ablation](https://openreview.net/forum?id=m4t7rpjUEs&noteId=k3pw3jWQmJ) puts ETTm1 at **0.386** without the continuous representation there. The same pattern appears on ETTh1, where whole-module deletion gives 0.542 and the narrower intervention gives 0.446 against 0.445 intact. Retaining the frequency pathway leaves continuous information elsewhere. What shrank from 0.119 to 0.001 is the apparent contribution of that specific fusion input. The narrower codebook removal gives 0.394 on ETTm1. The architecture remains useful, with markedly asymmetric evidence for its two fusion inputs.

## The rest of the exchange

- [LGZf](https://openreview.net/forum?id=m4t7rpjUEs&noteId=m0fYXeoVYV) also points out that cyclic features already handle the Sunday–Monday boundary and that multiple codebooks have precedents. [Authors](https://openreview.net/forum?id=m4t7rpjUEs&noteId=8bqGOsLq2f) distinguish parallel from sequential residual assignments and learned patterns from a calendar, add TimeKAN and DUET, and [extend the module tests](https://openreview.net/forum?id=m4t7rpjUEs&noteId=k3pw3jWQmJ) beyond [Table 4, p. 8](https://openreview.net/pdf?id=m4t7rpjUEs#page=8). Parallel selection still permits statistically redundant codes. Measure joint occupancy against the product of marginal counts.
- [mLa9](https://openreview.net/forum?id=m4t7rpjUEs&noteId=MARcEDcw3F) challenges the short fixed history, earlier VQ work, dead codes, competing patch or identity representations and the motivating traffic story. The [reply](https://openreview.net/forum?id=m4t7rpjUEs&noteId=fnPKFBUS42) adds TimeXer, Leddam and PEMS and directs readers to [Appendix A.2–4](https://openreview.net/pdf?id=m4t7rpjUEs#page=12) for sizes, lookbacks and usage. Codebook removal leaves the replacement feature comparison open. PEMS averages do not identify sudden-event behavior. Separate recurring peaks from genuine surprises and test whether codes add information after controlling for weekday and hour.
- [bN1W](https://openreview.net/forum?id=m4t7rpjUEs&noteId=AxdY7RDNwf) was favorable to the combination but sought clearer writing, current competitors and a credible discrete baseline. [The first reply](https://openreview.net/forum?id=m4t7rpjUEs&noteId=QAvE6jxHb1) adds CycleNet and Sparse-VQ. Verify target and scaling before comparing. ETTh1 at horizon 96 is 0.056 for DCTS there versus 0.377 in [Table 2, p. 6](https://openreview.net/pdf?id=m4t7rpjUEs#page=6) and the [subsequent SDFormer comparison](https://openreview.net/forum?id=m4t7rpjUEs&noteId=0spylZJdtm). The latter gives roughly 1.1 for SDFormer across horizons, worth checking against a simple forecast and the adaptation settings.
- [eEgj](https://openreview.net/forum?id=m4t7rpjUEs&noteId=fKovdOrBeu) supported the submission but asked about phase shifts, warping cost, missingness and spikes. [Authors](https://openreview.net/forum?id=m4t7rpjUEs&noteId=KltQg7ZJGs) report 17,145 seconds per epoch for dynamic time warping versus seconds for Euclidean search for a shift from 0.377 to 0.376 MSE. This discourages that implementation. A controlled phase shift with code retention and forecast error would test the actual weakness.

The [authors](https://openreview.net/forum?id=m4t7rpjUEs&noteId=1jDnlmBrtM) call the concerns resolved. The [chair](https://openreview.net/forum?id=m4t7rpjUEs&noteId=1DWWy1gGYP) credits stronger tests yet sees modest gains and limited differentiation. No reviewer follow-up confirms a score change. [Appendix A.1](https://openreview.net/pdf?id=m4t7rpjUEs#page=12) discloses author writing assistance and a generated cat illustration.

## Rule to carry forward

Draw all routes into the predictor before deleting any. Pair a whole-module deletion with an intervention at the claimed junction, then compare equally sized continuous, discrete and calendar features under matched seeds. A large deletion effect and a tiny junction effect tell us where to stop making claims about necessity.

**Check the added average.** The [SOFTS comparison](https://openreview.net/forum?id=m4t7rpjUEs&noteId=k3pw3jWQmJ) lists .325, .275, .405, .466 for ETTm1. Their mean .36775 would beat the augmented .390, reversing the reported comparison. [Table 2](https://openreview.net/pdf?id=m4t7rpjUEs#page=6) has .375 at the second horizon, which gives .39275 and explains the printed .393. A single transcription error is plausible. The separate intervention at fusion does not use this cell.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer bN1W](https://openreview.net/forum?id=m4t7rpjUEs&noteId=AxdY7RDNwf) | 60 | substantive | Separates current forecasting competition from an adapted discrete baseline. No assessment of the adaptation itself. |
| [Reviewer mLa9](https://openreview.net/forum?id=m4t7rpjUEs&noteId=MARcEDcw3F) | 70 | substantive | Connects opening traffic example to event prediction and proposes concrete encoding substitutes. Event surprise and predictable regimes need separation. |
| [Reviewer LGZf](https://openreview.net/forum?id=m4t7rpjUEs&noteId=m0fYXeoVYV) | 70 | substantive | Specifies exactly which representation to change while retaining both modules. No later comment interpreting the striking result. |
| [Reviewer eEgj](https://openreview.net/forum?id=m4t7rpjUEs&noteId=fKovdOrBeu) | 50 | mixed | Requests a useful timing comparison but mostly reprises the paper’s phase-shift limitation. No concrete anomaly protocol. |

<!-- checked pages=1-13 reviews=all discussion=all -->
