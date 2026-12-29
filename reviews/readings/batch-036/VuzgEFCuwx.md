# Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=VuzgEFCuwx) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=VuzgEFCuwx&noteId=twiB0QpYeh)

## A changed conclusion after all 480 runs were replaced

The [revision summary](https://openreview.net/forum?id=VuzgEFCuwx&noteId=9gcOjtTUor) is essential. The authors say the original LoRA training and validation paths omitted the next-token shift in cross-entropy. **All 480 submitted runs were affected.** They report repeating all 16 conditions with 30 runs each. Use the archive to understand the design and the discussion for the corrected estimates. The replacement manuscript and run logs have not been independently checked here.

[Sections 2–3](https://openreview.net/pdf?id=VuzgEFCuwx#page=2) measure variation when rerunning hyperparameter search, distillation, GPTQ and evaluation with frozen synthetic data. Each run provides paired pre- and post-quantization outcomes. The question is whether changing optimizer moves this gap enough to distinguish the change from rerun variability. [Table 4](https://openreview.net/pdf?id=VuzgEFCuwx#page=14) concerns full-precision accuracy. Its dispersion is a different quantity from the uncertainty of a paired gap.

| Quantity | Submitted | Author correction |
| --- | --- | --- |
| Across-condition ratio of full-precision standard deviations | 13.2× after removing the widest condition, 105× including it | 3.7×, range 0.086–0.318 points |
| Estimated optimizer effect on the gap relative to noise | 0.22, permutation p = 0.43 | 0.20, p = 0.48, reported 95% upper bound 0.51 |
| Correlation of optimized loss with accuracy | +0.276, interpreted as reversed | +0.075, reversed interpretation withdrawn |
| Five-run Welch versus best tested valid e-process at half an SD | 0.170 versus 0.048 power | 0.180 versus 0.099 with a stronger comparator |
| Corrected sequential rule supplied a three-run scale estimate | 16/16 conditions inflated | 11/16, mean false acceptance 0.064 |

## The questions that made the recommendation narrower

[knFb](https://openreview.net/forum?id=VuzgEFCuwx&noteId=7xGYFtbKVv) asks for a true equal-mean null with different variances. [Section 5](https://openreview.net/pdf?id=VuzgEFCuwx#page=5) chiefly shifts one empirical pool, preserving its shape and variance. The separate real optimizer comparisons allow unequal variances but also different means. The [response](https://openreview.net/forum?id=VuzgEFCuwx&noteId=LBMsEQ96wR) centers two observed pools separately. At five draws per side, the same-task false acceptance rate averages 0.047 but reaches 0.073 and exceeds 0.05 significantly in seven of sixteen directed comparisons. Across all ordered pairs the worst is 0.095. Gaussian controls suggest distribution shape matters. The new scale-free sequential alternatives have relatively low power over eight pairs. A short, predetermined horizon is an essential qualifier.

The reviewer also checks [Table 7](https://openreview.net/pdf?id=VuzgEFCuwx#page=19). The authors withdraw the claim that no surveyed system lets a noise estimate reach selection. One prompt explicitly tells the agent to use it. The defensible finding is that none of the 18 surveyed deployed loops enforces such a check in code. Actual prompt compliance was never observed.

[v56p](https://openreview.net/forum?id=VuzgEFCuwx&noteId=6xTydUjMrj) asks whether a bootstrap or permutation threshold rescues the non-normal conditions behind [Table 3](https://openreview.net/pdf?id=VuzgEFCuwx#page=7). The [reply](https://openreview.net/forum?id=VuzgEFCuwx&noteId=vwys8afiMD) gives a bootstrap-t average false acceptance of 0.038 but a worst case of 0.096. With exchangeability, permutation yields 0.035 average, 0.048 worst and power 0.223 versus 0.129 for the calibrated t threshold. With unequal variances the five-run permutation worst case rises to 0.071. Under the authors' new 100-decision null replay, even Welch lets 53% of loops accept at least one false improvement. That is a simulation result under their decision process, not a general multiple-testing rate.

[ym3X](https://openreview.net/forum?id=VuzgEFCuwx&noteId=g9NevdUKOJ) recognizes the measurement effort but questions breadth, novelty of recommending Welch and confusing hardware claims. The [reply](https://openreview.net/forum?id=VuzgEFCuwx&noteId=aWnvvVWXoX) adds a Gemma replication with median post-GPTQ standard deviation 0.52 points versus Llama's 0.55. Teacher, data provenance and evaluation backend differ. A second pipeline using a wall-clock budget shifts by 0.0037 bits per byte on the same H100 when hardware contention changes. Equal elapsed time allowed different amounts of training. The [chair](https://openreview.net/forum?id=VuzgEFCuwx&noteId=RHa3FjmxWE) cites the vote and insufficient conviction, with no technical adjudication of the corrected runs.

## What survives for a PTQ research agent

- A reused noisy incumbent creates dependence. In the submitted test, subtracting the same m-run control mean at each of t looks gives normalized sum variance t + t²/m under independent equal-variance arms. The response still reports false acceptance climbing from 0.038 to 0.280 as the horizon grows from 8 to 128. This diagnoses a particular implementation, with no blanket result against sequential inference.
- [Section 6](https://openreview.net/pdf?id=VuzgEFCuwx#page=8) and [Tables 11–12](https://openreview.net/pdf?id=VuzgEFCuwx#page=23) use frozen weights independently of the training error. On one L4 ARC-Easy arm, unbatching stabilized the count at 1,520, outside all 87 batched runs at 1,512–1,518. Two individually stable Gemma HellaSwag arms differ by 20 correct answers across cards. Repeatability and cross-configuration agreement are separate tests.
- Separate search from confirmation. In the revised simulations single-run selection can yield more true improvement while exaggerating it about 4.6-fold. Freeze the chosen configuration, then compare against the baseline on fresh runs with pinned hardware, batch policy and training budget. Record item-level gains and losses. Five runs are a cost choice, with only 0.18 reported power at half an SD. [Page 10](https://openreview.net/pdf?id=VuzgEFCuwx#page=10) discloses AI assistance for implementation, analysis scripts, drafting and manuscript generation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [ym3X](https://openreview.net/forum?id=VuzgEFCuwx&noteId=g9NevdUKOJ) | 60 | substantive | Distinguishes one pipeline repeated extensively from generalization to other pipelines and locates confusing claims. No independent diagnostic of the loss error. |
| [knFb](https://openreview.net/forum?id=VuzgEFCuwx&noteId=7xGYFtbKVv) | 70 | substantive | Separates equal-mean calibration from real unequal-variance comparisons and catches a prompt exception. The ensuing empirical rates are still specific to the sampled pools. |
| [v56p](https://openreview.net/forum?id=VuzgEFCuwx&noteId=6xTydUjMrj) | 70 | substantive | Identifies a precise worst-case calibration failure and requests two distinct alternatives. The permutation result depends on exchangeability. |

<!-- checked pages=1-23 reviews=all discussion=all -->
