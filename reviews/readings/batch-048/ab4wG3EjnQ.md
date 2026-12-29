# ALS-LoRA | An activation-aware objective can still return the wrong direction

[Submission](https://openreview.net/pdf?id=ab4wG3EjnQ#page=1) · [Rejected](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=xSXUvDakc2) · 11 extracted pages. No rebuttal in the archive.

The aim is to recover low-bit weight accuracy without whole-model fine-tuning. [Algorithm 1](https://openreview.net/pdf?id=ab4wG3EjnQ#page=4) rescales the range, alternates quantization and weight-error SVD, then [Algorithm 2](https://openreview.net/pdf?id=ab4wG3EjnQ#page=5) fits rank-r factors against calibration outputs. Layerwise tuning can follow. [eGAU](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=hOddN6OGOL) asks what remains deployed and whether ALS recovers the known output-space optimum. Rescaling the extrema can change code decisions even if the new scale fits in the old storage. Conversely, recombining the low-rank product at full precision would change the cost comparison. With a separate FP16 rank-32 branch on a 4096-square matrix the factors alone cost 0.25 bits per original weight.

**A two-coordinate test for eGAU's question.** Hold Q fixed, write E = W − Q and take rank one. For Eq. 1 interpreted in squared Frobenius norm, fitting the best rank-one approximation to EX is feasible. Its right singular vector for any nonzero singular value lies in the row space of X, so one can implement that approximation as ABᵀX. With E = diag(2,1) and X = diag(1,3), weight SVD selects the first coordinate. Both alternating updates preserve that axis, since all relevant operators are diagonal. Without regularization the residual squared error stays **9**, while correcting the second coordinate gives **4**. Additional iterations do not repair an invariant initialization. Regularization changes the objective but preserves the invariant axis.

There is a separate stopping problem. Algorithm 2 initializes the best error to zero, requires a positive best value to improve and breaks when current MSE is at least the best. Hence it stops after the first sweep as printed. Compare actual logs and use a finite first evaluation or a corrected comparison. In Eq. 4 take traces of the two regularizers separately because the displayed matrices are m × m and r × r.

[waPS](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=jpBCu2qy6a) rightly challenges competitive standing and runtime. But [p. 2](https://openreview.net/pdf?id=ab4wG3EjnQ#page=2) does mention GPTAQ. [Table 2](https://openreview.net/pdf?id=ab4wG3EjnQ#page=8) already gives Llama 3.1 8B three-bit WikiText perplexities 750.7 → 13.93 with η → 7.10 with the package. At rank 16, [Table 4](https://openreview.net/pdf?id=ab4wG3EjnQ#page=9) isolates fine-tuning 7.89 → 7.34. Rank-16 three-bit C4 differs from Table 3 (13.08 vs 12.73). Compare weight SVD, activation-weighted SVD and ALS on the same quantized matrix and rank, then repeat with equal adaptation, total bits and calibration time. [7X15](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=cmvqVQMUhR) also requests cost. [Chair](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=7EHIt7rRqo) prioritizes the baseline gap. Neither the chair rating forecasts nor agreement on that gap establish that every detail of the harsh critique was right.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [7X15](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=cmvqVQMUhR) | 50 | mixed | Correctly asks for actual savings but offers no specific comparator or independent test. |
| [eGAU](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=hOddN6OGOL) | 70 | substantive | Connects a malformed update and deployment ambiguity to an optimal-solver question. Underestimates the effect of changing the grid and overgeneralizes adapter merging. |
| [waPS](https://openreview.net/forum?id=ab4wG3EjnQ&noteId=jpBCu2qy6a) | 50 | mixed | Relevant cost and comparator challenges, but misses the existing scaling and tuning rows and a named citation. No follow-up to assess. |

<!-- checked pages=1-11 reviews=all discussion=all -->
