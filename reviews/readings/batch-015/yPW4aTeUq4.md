# GraphPTQ: Post-Training Quantization for Graph Models, Memory Savings and Generalization
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=yPW4aTeUq4) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=yPW4aTeUq4&noteId=ZoLis5gb6m)

## Two experiments were being asked to explain too much

[Sections 3–4](https://openreview.net/pdf?id=yPW4aTeUq4#page=3) combine a calibration-free evaluation of eight graph models with a proposed screen for out-of-distribution risk. For a fixed quantizer the screen computes the absolute Hessian quadratic along the actual rounding displacement on in-distribution data. Across 15 GOOD task and architecture combinations the authors expect it to rank the magnitude of accuracy change, increasingly well at lower weight precision. A separate first-order argument attributes the sign of the change to an interaction between shifted features and rounding.

A second explanation concerns peak reserved GPU memory and accuracy. [Appendices A–E](https://openreview.net/pdf?id=yPW4aTeUq4#page=14) distinguish weight and activation bottlenecks. At large batch, W8A16 saves 39.0% on VGIN versus 37.8% for W8A8. The large message buffer remains outside quantized linear layers. GPS instead goes from 42.6% to 60.2% savings. [Appendix E](https://openreview.net/pdf?id=yPW4aTeUq4#page=16) associates the reported 71.1% TGT saving with fused **W4A8**, even though [the conclusion](https://openreview.net/pdf?id=yPW4aTeUq4#page=9) associates up to 71% with W4A16. GraphGPT's apparent accuracy advantage for the fused path is confounded by quantization granularity and coverage, acknowledged in [Appendix K](https://openreview.net/pdf?id=yPW4aTeUq4#page=22).

## How three objections changed the experiment

* [hbuY](https://openreview.net/forum?id=yPW4aTeUq4&noteId=KgDn0Z2biD) checked the headline statistics against [Table 8](https://openreview.net/pdf?id=yPW4aTeUq4#page=21). OOD Spearman is .15 at W4A16 and .34 at W4A4. Only W4A8 reaches nominal significance among five modes. The same four-bit weight vector scores all three four-bit-weight modes. [Authors](https://openreview.net/forum?id=yPW4aTeUq4&noteId=CD1R8qu6RM) report a follow-up with four seeds per configuration. At fixed activation precision the change in correlation from eight to four weight bits is +.14 with interval [−.13,.38] for A16 and −.01 for A8. The trend was withdrawn. More dramatically, matching head and coverage puts per-channel and grouped GraphGPT MAE changes at +4.9% and +4.6%. Changing **just the head** from protected to quantized moves +5.1% to +161.9%. The original accuracy explanation based on fusion was withdrawn.
* hbuY also caught a denominator problem. [Table 6](https://openreview.net/pdf?id=yPW4aTeUq4#page=18) gives GIMLET HIV .662 to .375, a loss of 28.7 percentage points or about 43.4% relative. The W4A16 change to .566 gives 9.6 points or 14.5% relative. The authors' statement that both original numbers were mislabeled absolute changes still leaves the original 13.2 unexplained. Their new aggregate uses a different recipe.
* [NmmM](https://openreview.net/forum?id=yPW4aTeUq4&noteId=6REgrbNkHk) asked for plain ID evaluation, random directions, multiple testing, seeds, headroom above chance, activation effects, calibrated baselines and savings relative to BF16. The [response](https://openreview.net/forum?id=yPW4aTeUq4&noteId=1Y0Yy83u1N) concedes overlapping signal with ID drop, comparable ranking by random directions and only one of five GOOD correlations surviving configuration-level Holm correction in the expansion. BF16 already saved 33.3% versus 33.9% for W8A16 in the original aggregate. The new method loses the original W4A4 ordering of ID and OOD damage. Comparing on the same shifted input cancels the pure shift term in Equation 2. The weight-by-activation error product remains even without shift.
* [AV36](https://openreview.net/forum?id=yPW4aTeUq4&noteId=drO90OyxBV) requested a contribution beyond AdaRound and controlled tests connecting ID curvature with OOD derivatives. [Authors](https://openreview.net/forum?id=yPW4aTeUq4&noteId=2jrIg53P5T) vary rounding at fixed model and data. At four bits the first-order OOD term reportedly explains median R² .83–.84 of variation between roundings. It fails at three bits. Estimated aligned shares of that term are .20 on GOOD and .75 on DrugOOD. The ID-best of 16 random roundings improves OOD in 66% and 88% of cases respectively. [The sign check](https://openreview.net/forum?id=yPW4aTeUq4&noteId=CD1R8qu6RM) falls from 100/120 on the measured split to 69/120 on held-out OOD data. Access to OOD gradients makes this an explanation after measurement.

The [common response](https://openreview.net/forum?id=yPW4aTeUq4&noteId=NRMDIUxOSJ) describes a substantially changed recipe with node-specific scaling, selected eight-bit exceptions, rotations, GPTQ and new Triton kernels. Its W4A4 label therefore needs a coverage statement. The graph-specific lead is [degree manipulation](https://openreview.net/forum?id=yPW4aTeUq4&noteId=2jrIg53P5T). Raising degree at fixed graph size raises outliers in 16/16 tests. Replacing sum with mean or max removes an eight-bit failure in one GIN setting. The [chair](https://openreview.net/forum?id=yPW4aTeUq4&noteId=PuKALWbExf) found the revised novelty and evidence insufficient, with no further reviewer assessment.

## Textbook correction

Keep the empirical case for validating shifted inputs. Test a proposed risk score against direct ID loss, equal-norm random directions and activation-only perturbations at fixed head policy. Report separately the ability to rank magnitude across models, select a rounding within one model and predict its signed effect on fresh data. The first cannot establish the other two.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [hbuY](https://openreview.net/forum?id=yPW4aTeUq4&noteId=KgDn0Z2biD) | 70 | substantive | Checks the correlations across five modes against the headline and identifies the shared weight vector. |
| [AV36](https://openreview.net/forum?id=yPW4aTeUq4&noteId=drO90OyxBV) | 70 | substantive | Asks for a controlled perturbation linking the in-distribution quantity to out-of-distribution derivatives. |
| [NmmM](https://openreview.net/forum?id=yPW4aTeUq4&noteId=6REgrbNkHk) | 60 | substantive | Proposes random directions and checks multiplicity and headroom, among wider requests. |

<!-- checked pages=1-23 reviews=all discussion=all -->
