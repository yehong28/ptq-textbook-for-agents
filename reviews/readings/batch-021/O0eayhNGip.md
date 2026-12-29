# FastKron — Efficient Quantization with Kronecker-Factored Hessians

Coverage | Paper: pp. 1–16, all extracted text including references | Reviews: 3/3 | Discussion: 8/8 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · O0eayhNGip](https://openreview.net/pdf?id=O0eayhNGip) · [Accept](https://openreview.net/forum?id=O0eayhNGip&noteId=XK5BI2j15y)

## A schedule can be valuable even if accuracy is unchanged

FastKron seeks to accelerate the same two-sided adaptive rounding used in earlier work. [Algorithm 2](https://openreview.net/pdf?id=O0eayhNGip#page=3) extends the input curvature of GPTQ by an output factor. A rounded entry affects only entries weakly below and to its right. Anti-diagonals therefore expose parallel work. [Algorithm 6](https://openreview.net/pdf?id=O0eayhNGip#page=5) also defers propagation between recursive ranges and [Appendix C](https://openreview.net/pdf?id=O0eayhNGip#page=12) restricts matrix products to needed entries. This is how the authors claim cubic work for square matrices while retaining linear sequential stages in a model counting a matrix product as one stage.

[Table 2](https://openreview.net/pdf?id=O0eayhNGip#page=7) measures just the core. At width 8192 the anti-diagonal implementation takes 23,084 ms, FastKron 250 and recursive one-sided GPTQ 59. Common [Triton tile and precision choices](https://openreview.net/pdf?id=O0eayhNGip#page=13) aid comparison but cannot establish the fastest implementation. Separately, [Table 3](https://openreview.net/pdf?id=O0eayhNGip#page=9) trades roughly logarithmic recomputation and extra host storage for keeping a single layer's curvature on the device under the simplified network assumptions.

## Rebuttal as a cost audit

[2Nz7](https://openreview.net/forum?id=O0eayhNGip&noteId=wjvHVFyWXF) asks why this phase limits useful work and requests four wall-clock shares. The [authors](https://openreview.net/forum?id=O0eayhNGip&noteId=TB5VvWTvgf) model one curvature iteration with 524,288 calibration tokens. Their Llama-3-8B example assigns 20 minutes to propagation plus accumulation and 30 to earlier rounding, falling to under 30 seconds for FastKron rounding. On those assumptions, ignoring other costs and holding the rest fixed, even free rounding caps the total speedup at 2.5×. The [authors' own caveat](https://openreview.net/forum?id=O0eayhNGip&noteId=34KpFYTRkl) is decisive. YAQA's actual larger calibration set and extra iterations could make rounding a small fraction already. [2Nz7](https://openreview.net/forum?id=O0eayhNGip&noteId=h7SPdTOWZB) accepts the motivation and estimates but notices inversion remains missing. The [reply](https://openreview.net/forum?id=O0eayhNGip&noteId=tiIuLgkWDx) asserts it is negligible without timing it.

[U4cK](https://openreview.net/forum?id=O0eayhNGip&noteId=IdZQfRyDlv) asks for direct comparison with concurrent cubic GPTQ-2D and measured end-to-end cost. The [reply](https://openreview.net/forum?id=O0eayhNGip&noteId=R1WJrAix8d) references new Appendix F and Table 4, absent from this submission extract. [U4cK](https://openreview.net/forum?id=O0eayhNGip&noteId=o71DMgsYlS) credits algorithmic clarification, retains the score and notes the rival may have a better constant. [Authors](https://openreview.net/forum?id=O0eayhNGip&noteId=WqeOvQkttd) say they validated their cost model on real runs and emphasize independent discovery. The actual timing and peak-memory table remains unavailable.

[HUty](https://openreview.net/forum?id=O0eayhNGip&noteId=AIB44zbN7v) asks about downstream quality under a fixed quantizer, relevant bit range and estimator choice. [Authors](https://openreview.net/forum?id=O0eayhNGip&noteId=hXOskwPPTR) correctly distinguish acceleration from choosing curvature and direct readers to earlier work, qualifying the cited estimator comparison as using unbounded integers. Logical equivalence can spare a full benchmark suite once implementation parity is demonstrated.

## A small check worth adding

[Appendix A](https://openreview.net/pdf?id=O0eayhNGip#page=11) overstates the order condition. Cross-half pairs can be incomparable. It suffices that no later entry must precede an earlier one. More consequentially, Algorithm 6 needs the first child to expose each **local rounding error**. If a reader evaluates V minus the original untouched block, prior compensation can be counted again. For a one-row four-column test take the first three values 0.40, 0.10, 0.45 and unit lower triangular factor with only two off-diagonal entries L₂₁ = 0.5 and L₃₂ = 1. Sequential rounding moves entry two to −0.10, giving error +0.10 and entry three 0.55. Subtracting the untouched second value instead gives −0.10 and entry three 0.35, changing the rounded integer. An in-place buffer retaining each pre-round compensated value avoids this ambiguity. Test parity on such cases before assuming identical downstream tables in floating point.

The [chair](https://openreview.net/forum?id=O0eayhNGip&noteId=trQB1Dct3f) accepts the algorithmic contribution while explicitly retaining the hardware gap. [Page 10](https://openreview.net/pdf?id=O0eayhNGip#page=10) discloses AI assistance in code, literature search, conceptual discussion and polishing.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer U4cK](https://openreview.net/forum?id=O0eayhNGip&noteId=IdZQfRyDlv) | 70 | substantive | Revisits the new appendix and separates an alternative construction from a practical advantage. No direct timing. |
| [Reviewer 2Nz7](https://openreview.net/forum?id=O0eayhNGip&noteId=wjvHVFyWXF) | 80 | substantive | Checks which cost terms remain absent in both worked examples and explicitly separates resolved from unresolved questions. Does not measure their shares. |
| [Reviewer HUty](https://openreview.net/forum?id=O0eayhNGip&noteId=AIB44zbN7v) | 60 | mixed | Names bit range and curvature estimator as interacting factors. A broad accuracy suite is secondary to parity for a rescheduling claim. |

<!-- checked pages=1-16 reviews=all discussion=all -->
