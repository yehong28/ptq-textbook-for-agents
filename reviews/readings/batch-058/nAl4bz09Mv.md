# DilateQuant — Accurate and Efficient Diffusion Quantization via Weight Dilation

Coverage | Paper: pp. 1–19, all extracted text including references, through Appendix I. Figure text only. The separately linked overall rebuttal PDF and supplementary code are outside the archived notes | Reviews: 4/4 | Discussion: 22/22 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · nAl4bz09Mv](https://openreview.net/pdf?id=nAl4bz09Mv) · [Reject](https://openreview.net/forum?id=nAl4bz09Mv&noteId=bPGctCxGVm)

## Does the original idea still matter once the other fixes work?

The authors want the quality of training with the resource demands of calibration. In [§4.1, pp. 5–6](https://openreview.net/pdf?id=nAl4bz09Mv#page=5) an input channel can grow until one of its weights hits an existing output-channel extremum. The corresponding activation shrinks by the same factor. This weight dilation (WD) leaves channels that already set extrema alone. [§§4.2–4.3](https://openreview.net/pdf?id=nAl4bz09Mv#page=6) add time-indexed activation quantization parameters trainable on mixed timesteps (TPQ) and block distillation updating both weights and quantizer parameters (BKD). The full system uses weight training on generated samples. [Appendix B](https://openreview.net/pdf?id=nAl4bz09Mv#page=12) keeps endpoints at eight bits, excludes the decoder and modifies competitors. [Table 7](https://openreview.net/pdf?id=nAl4bz09Mv#page=14) usefully repeats the comparison under each rival's original precision choices on LSUN-Church.

The key is [the archived Table 3, p. 9](https://openreview.net/pdf?id=nAl4bz09Mv#page=9), which now contains all eight CIFAR-10 cells. Compute the W4A4 FID reduction from adding WD under all four conditions.

| Existing machinery | Without WD | With WD | Reduction |
|---|---:|---:|---:|
| PTQ baseline | 120.24 | 26.26 | 93.98 |
| TPQ | 31.49 | 16.27 | 15.22 |
| BKD | 18.45 | 9.66 | 8.79 |
| BKD and TPQ | 9.63 | 9.13 | 0.50 |

Both sides were right about different applications. WD rescues a failing cheap baseline. Its marginal contribution in the final system warrants repeated seeds to resolve. The [norm bound, p. 12](https://openreview.net/pdf?id=nAl4bz09Mv#page=12) does not prove monotonic improvement. Unchanged extrema can keep step sizes fixed while moving individual weights relative to rounding thresholds. [Table 8](https://openreview.net/pdf?id=nAl4bz09Mv#page=15) itself reports ratios of weight scales around 1.01–1.02.

## Which requests changed the evidence?

* [umqh](https://openreview.net/forum?id=nAl4bz09Mv&noteId=ZpmVZA2QWl) derived a failure case. What fraction of damaging activations fall on channels already locked by weight extrema? [The response](https://openreview.net/forum?id=nAl4bz09Mv&noteId=nhJcAhv2Nk) reports channels scaled and aggregate clipping reduction. Neither estimates the requested conditional fraction. [More details](https://openreview.net/forum?id=nAl4bz09Mv&noteId=58x0nWuuve) distinguish generated samples from original data and add numerical safeguards. After [challenging OS+, ZeroQuant and parallelism](https://openreview.net/forum?id=nAl4bz09Mv&noteId=2hJX63siJE), the reviewer got [code-level distinctions](https://openreview.net/forum?id=nAl4bz09Mv&noteId=m9vVIhfBm2) but [still saw an implementation change](https://openreview.net/forum?id=nAl4bz09Mv&noteId=IMCo5JAkd6). The [last reply](https://openreview.net/forum?id=nAl4bz09Mv&noteId=QyJ8sqtIlF) distinguishes a scalar step counter from per-example indexing. A decisive test would vectorize the predecessor with identical scales, timestep draws and optimization budget, then compare wall time and FID.
* [8d1A](https://openreview.net/forum?id=nAl4bz09Mv&noteId=F3SQtDLYuO) questioned scaling novelty and its marginal impact, requested activation ratios, six-bit controls, stronger PTQ comparisons, block boundaries and 1024² images. [The authors](https://openreview.net/forum?id=nAl4bz09Mv&noteId=doIi0ZNcOA) differentiate pruning and indexed training but defer higher resolution. [The new comparisons](https://openreview.net/forum?id=nAl4bz09Mv&noteId=MIHFYOvBhu) show WD winning among tested scalings. TFMQ-DM actually has lower six-bit FID than the full system, 7.83 versus 8.25. The response's 258.81 comparator is ImageNet per [the parallel reply](https://openreview.net/forum?id=nAl4bz09Mv&noteId=58x0nWuuve), so comparing it to WD alone at 26.26 on CIFAR-10 is invalid.
* [1M4q](https://openreview.net/forum?id=nAl4bz09Mv&noteId=v3D0ay6JN6) separated the new idea from distillation, challenged the meaning of ubiquitous outliers and sought transformers. [The response](https://openreview.net/forum?id=nAl4bz09Mv&noteId=cxaPHbf6lw) describes rare events within each channel and reports DiT-XL/2 at W4A4 reaching 56.83 FID versus 256.80 for PTQ4DiT. That supports portability of the package. A matched DiT run without WD remains missing.
* [sQQb](https://openreview.net/forum?id=nAl4bz09Mv&noteId=Md9wHa2BqE) requested missing cells, an AWQ comparison and updated resource accounting. [The reply](https://openreview.net/forum?id=nAl4bz09Mv&noteId=lfuZIEjm5n) concedes training is required and gives 6.56 versus 15.25 hours against modified QuEST. [The reviewer raised their score](https://openreview.net/forum?id=nAl4bz09Mv&noteId=TKWUT2Uiza). Use 18.45 for BKD alone from Table 3, corroborated by [the other reply](https://openreview.net/forum?id=nAl4bz09Mv&noteId=doIi0ZNcOA), versus 18.26 in this one.

[The chair](https://openreview.net/forum?id=nAl4bz09Mv&noteId=qm6PGayfg2) recognized the split and rejected on novelty and validation. Preserve the conditional value of the original component. For accuracy audits, [Table 6](https://openreview.net/pdf?id=nAl4bz09Mv#page=14) lists COCO FID 42.97, whereas [Table 2](https://openreview.net/pdf?id=nAl4bz09Mv#page=8) and [the response](https://openreview.net/forum?id=nAl4bz09Mv&noteId=58x0nWuuve) put 44.82 under FID and 42.97 under sFID. [Appendix I](https://openreview.net/pdf?id=nAl4bz09Mv#page=18) uses an aesthetic predictor. Human votes and measured deployment speed remain distinct questions.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer umqh](https://openreview.net/forum?id=nAl4bz09Mv&noteId=ZpmVZA2QWl) | 80 | substantive | Derives the locked-channel counterexample and revisits the implementation distinction after code references. Treating generated calibration samples as zero overlooks their acquisition cost. |
| [Reviewer 8d1A](https://openreview.net/forum?id=nAl4bz09Mv&noteId=F3SQtDLYuO) | 70 | substantive | Specifies a missing activation ratio, other precision and nearest temporal comparator. Conflates the input transform with output-channel quantizer scales. |
| [Reviewer 1M4q](https://openreview.net/forum?id=nAl4bz09Mv&noteId=v3D0ay6JN6) | 70 | substantive | Connects a marginal difference with a specific architecture transfer test and presses on the definition of outliers. The cited 9.63 cell also includes TPQ. |
| [Reviewer sQQb](https://openreview.net/forum?id=nAl4bz09Mv&noteId=Md9wHa2BqE) | 60 | substantive | Requests specific missing cells and links efficiency to the right baseline family. Confirms a score change without detailing which test persuaded them. |

Additional thread records · [Authors 9](https://openreview.net/forum?id=nAl4bz09Mv&noteId=gs1Fy65NOj) · [Authors 12](https://openreview.net/forum?id=nAl4bz09Mv&noteId=3EVBbJzdX2) · [Authors 13](https://openreview.net/forum?id=nAl4bz09Mv&noteId=QwEhG5rC1H) · [Authors 14](https://openreview.net/forum?id=nAl4bz09Mv&noteId=EL7h7WHSQ5) · [Authors 15](https://openreview.net/forum?id=nAl4bz09Mv&noteId=cLIIHqwRlB) · [Authors 18](https://openreview.net/forum?id=nAl4bz09Mv&noteId=2SyOkqBMnA) · [Authors 19](https://openreview.net/forum?id=nAl4bz09Mv&noteId=1JnfAvrHiA) · [Authors 20](https://openreview.net/forum?id=nAl4bz09Mv&noteId=3XjCXMOih3) · [Authors 21](https://openreview.net/forum?id=nAl4bz09Mv&noteId=hdvUqh0tI2) · [Area Chair v3dp 22](https://openreview.net/forum?id=nAl4bz09Mv&noteId=YZmveUVqBj) · [Authors 24](https://openreview.net/forum?id=nAl4bz09Mv&noteId=oqgQSyC2Ov)

<!-- checked pages=1-19 reviews=all discussion=all -->
